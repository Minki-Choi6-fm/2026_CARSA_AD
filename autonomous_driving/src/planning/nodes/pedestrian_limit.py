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
from std_msgs.msg import Float64
from morai_msgs.msg import PedestrianTrackArray

from lib.path_conflict import EgoPath
from lib.ped_model import PedBank, PedParams, ped_speed_limit
from lib.ped_input import ego_pose_from_odom, measurements

PUBLISH_HZ = 10.0
INPUT_TIMEOUT = 1.0     # [s]
MIN_PATH_LEN = 40.0     # [m]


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
        rospy.Timer(rospy.Duration(1.0 / PUBLISH_HZ), self.tick)
        rospy.loginfo('[pedestrian_limit] 시작 - /perception/pedestrians -> /speed_limit/pedestrian')

    def odom_cb(self, msg):
        self.odom, self.odom_t = msg, rospy.Time.now()

    def lattice_cb(self, msg):
        self.lattice, self.lattice_t = msg, rospy.Time.now()

    def local_cb(self, msg):
        self.local, self.local_t = msg, rospy.Time.now()

    def ped_cb(self, msg):
        now = rospy.Time.now()
        self.ped_t = now
        if self.odom is None:
            return
        ms = measurements(msg.pedestrians, ego_pose_from_odom(self.odom), self.pm)
        with self.lock:
            self.bank.update(now.to_sec(), ms)

    def ego_path(self, now):
        ex = self.odom.pose.pose.position.x
        ey = self.odom.pose.pose.position.y
        for stamp, msg, need_len in ((self.lattice_t, self.lattice, MIN_PATH_LEN),
                                     (self.local_t, self.local, 0.0)):
            if not _fresh(stamp, now) or msg is None or len(msg.poses) < 3:
                continue
            pts = [(p.pose.position.x, p.pose.position.y) for p in msg.poses]
            i0 = min(range(len(pts)), key=lambda i: (pts[i][0] - ex) ** 2 + (pts[i][1] - ey) ** 2)
            path = EgoPath(pts[i0:])
            if path.length >= need_len:
                return path
        return None

    def tick(self, _event):
        now = rospy.Time.now()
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
