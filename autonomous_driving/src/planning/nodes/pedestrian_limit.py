#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""pedestrian_limit : 보행자 때문에 허용되는 최대 속도를 낸다.

  /perception/pedestrians (PedestrianTrackArray) ─┐
  /odom                                          ├─> /speed_limit/pedestrian (Float64, m/s)
  /lattice_path (짧거나 없으면 /local_path)        ─┘

사용법
  rosrun autonomous_driving pedestrian_limit.py
  rosrun autonomous_driving pedestrian_limit.py _risk_speed:=5.5 _stop_margin:=2.0
"""
import math
import os
import sys
import threading

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import rospy
from nav_msgs.msg import Odometry, Path
from std_msgs.msg import Bool, Float64
from morai_msgs.msg import PedestrianTrackArray

from lib.path_conflict import NO_LIMIT, EgoPath, build_ego_path
from lib.ped_model import PedBank, PedParams, ped_speed_limit
from lib.ped_input import ego_pose_from_odom, measurements

PUBLISH_HZ = 10.0
INPUT_TIMEOUT = 1.0     # [s]
MIN_USABLE_LEN = 8.0    # [m] lattice_path 가 이보다 짧으면 local_path 를 쓴다 (예전 40m: 느릴 때 엉뚱한 기준선을 봤다)
EXTEND_TO = 60.0        # [m] 경로가 이보다 짧으면 끝을 곧게 늘린다
ZONE_TIMEOUT = 1.0      # [s] /zone/unlimited 가 이 시간 안에 와야 고속도로 판정을 믿는다


def _fresh(stamp, now):
    return stamp is not None and (now - stamp).to_sec() <= INPUT_TIMEOUT


class PedestrianLimit(object):
    def __init__(self):
        self.pm = PedParams()
        self.pm.risk_speed = rospy.get_param('~risk_speed', self.pm.risk_speed)
        self.pm.stop_margin = rospy.get_param('~stop_margin', self.pm.stop_margin)
        self.pm.a_brake = rospy.get_param('~a_brake', self.pm.a_brake)
        self.pm.react_s = rospy.get_param('~react_s', self.pm.react_s)
        self.pm.ego_half_len = rospy.get_param('~ego_half_len', self.pm.ego_half_len)
        self.bank = PedBank(self.pm)
        self.lock = threading.Lock()
        self.release_ticks = max(1, int(math.ceil(self.pm.react_s * PUBLISH_HZ)))
        self.recent = []
        self.odom = self.lattice = self.local = None
        self.odom_t = self.lattice_t = self.local_t = self.ped_t = None

        self.pub = rospy.Publisher('/speed_limit/pedestrian', Float64, queue_size=1)
        rospy.Subscriber('/odom', Odometry, self.odom_cb, queue_size=1)
        rospy.Subscriber('/lattice_path', Path, self.lattice_cb, queue_size=1)
        rospy.Subscriber('/local_path', Path, self.local_cb, queue_size=1)
        rospy.Subscriber('/perception/pedestrians', PedestrianTrackArray, self.ped_cb, queue_size=1)
        # 고속도로 안에서는 보행자가 나올 수 없다(대회 시나리오). 그 구간에서는 제한을 끄고 "제한 없음"을 계속 발행한다.
        # (2026-10-26 hw_1.bag: PC 가 잠깐 멈춰 인지가 2~6초 끊기자 pedestrian_limit 발행이 멈췄고, behavior_fsm 이
        #  끊김으로 보고 27.5km/h 를 걸었다. 보행자가 없는데 브레이크를 밟은 것이다.)
        # 고속도로 판정은 speed_zone_limit.py 의 /zone/unlimited. 이 신호가 끊기면 평소처럼 동작한다.
        self.highway_off = rospy.get_param('~highway_off', True)
        self.in_highway = False
        self.zone_t = None
        rospy.Subscriber('/zone/unlimited', Bool, self.zone_cb, queue_size=1)
        rospy.Timer(rospy.Duration(1.0 / PUBLISH_HZ), self.tick)
        rospy.loginfo('[pedestrian_limit] 시작 - /perception/pedestrians -> /speed_limit/pedestrian')

    def odom_cb(self, msg):
        self.odom, self.odom_t = msg, rospy.Time.now()

    def lattice_cb(self, msg):
        self.lattice, self.lattice_t = msg, rospy.Time.now()

    def local_cb(self, msg):
        self.local, self.local_t = msg, rospy.Time.now()

    def zone_cb(self, msg):
        self.in_highway, self.zone_t = bool(msg.data), rospy.Time.now()

    def ped_cb(self, msg):
        now = rospy.Time.now()
        self.ped_t = now
        if self.odom is None:
            return
        ms = measurements(msg.pedestrians, ego_pose_from_odom(self.odom), self.pm)
        with self.lock:
            self.bank.update(now.to_sec(), ms)

    def ego_path(self, now):
        """lattice 경로를 짧아도 그대로 쓰고(끝을 곧게 연장), 없거나 낡았을 때만 local_path (lib.build_ego_path 참고)."""
        ex = self.odom.pose.pose.position.x
        ey = self.odom.pose.pose.position.y
        lat = loc = None
        if _fresh(self.lattice_t, now) and self.lattice is not None:
            lat = [(p.pose.position.x, p.pose.position.y) for p in self.lattice.poses]
        if _fresh(self.local_t, now) and self.local is not None:
            loc = [(p.pose.position.x, p.pose.position.y) for p in self.local.poses]
        return build_ego_path(lat, loc, ex, ey, MIN_USABLE_LEN, EXTEND_TO)

    def tick(self, _event):
        now = rospy.Time.now()
        # 고속도로 안: 보행자 제한을 끄고 "제한 없음"을 계속 발행한다 (인지가 끊겨도 보수 대체값이 걸리지 않게).
        if self.highway_off and self.in_highway and _fresh(self.zone_t, now):
            self.recent = []
            self.pub.publish(Float64(data=NO_LIMIT))
            return
        # 입력이 끊기면 발행을 멈춘다 - behavior_fsm 이 stale 로 보고 보수 주행한다
        if not (_fresh(self.odom_t, now) and _fresh(self.ped_t, now)):
            return
        path = self.ego_path(now)
        if path is None:
            return
        with self.lock:
            for f in self.bank.filters.values():
                f.predict(now.to_sec())
            ests = list(self.bank.estimates())
        tw = self.odom.twist.twist.linear
        limit, blocker = ped_speed_limit(path, math.hypot(tw.x, tw.y), ests, self.pm)
        # 거는 건 즉시, 푸는 건 반응 시간만큼 늦게
        self.recent = (self.recent + [limit])[-self.release_ticks:]
        out = min(self.recent)
        self.pub.publish(Float64(data=out))
        if blocker is not None:
            rospy.loginfo_throttle(0.5, '[pedestrian_limit] id=%s s=%.0fm 통로 진입까지 %.1fs -> %.1f km/h',
                                   blocker[0], blocker[1], blocker[2], out * 3.6)


def main():
    rospy.init_node('pedestrian_limit')
    PedestrianLimit()
    rospy.spin()


if __name__ == '__main__':
    main()
