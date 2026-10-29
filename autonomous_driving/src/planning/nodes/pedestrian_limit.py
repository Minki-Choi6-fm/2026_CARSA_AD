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
from morai_msgs.msg import Detection2DArray, PedestrianTrackArray

from lib.path_conflict import NO_LIMIT, EgoPath, build_ego_path
from lib.ped_model import PedBank, PedParams, ped_speed_limit, tunnel_ped_cap
from lib.ped_input import camera_hazard_trigger, camera_person_trigger, ego_pose_from_odom, measurements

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
        # 터널 전용: 사람이 앞 tunnel_ped_range_m, 옆 tunnel_ped_lat_m 안에 있으면 tunnel_ped_cap_kph 이하로 (0 이면 끔). ped_speed_limit 값과 min.
        self.tunnel_cap_mps = rospy.get_param('~tunnel_ped_cap_kph', 15.0) / 3.6
        self.tunnel_range = rospy.get_param('~tunnel_ped_range_m', 25.0)
        self.tunnel_lat = rospy.get_param('~tunnel_ped_lat_m', 5.0)
        self.in_tunnel = False
        rospy.Subscriber('/localization/gps_shadow', Bool, lambda m: setattr(self, 'in_tunnel', bool(m.data)), queue_size=1)
        # 터널 전용: 카메라 사람 검출만으로 상한을 건다 (융합/트랙을 기다리지 않는다). 한 번 걸리면 tunnel_cam_hold_s 동안 유지(래치) -
        # 브레이크로 차체가 기울면 카메라 지면 투영이 틀어지기 때문이다. tunnel_ped_cap_kph 가 0 이면 꺼진다.
        self.cam_range = rospy.get_param('~tunnel_cam_range_m', 35.0)
        self.cam_lat = rospy.get_param('~tunnel_cam_lat_m', 5.0)
        self.cam_min_conf = rospy.get_param('~tunnel_cam_min_conf', 0.4)
        self.cam_hold = rospy.get_param('~tunnel_cam_hold_s', 1.5)
        self.cam_trigger_t = None
        # 터널 바리케이드 (2026-10-29): 카메라가 barricade 를 보면 속도를 tunnel_barricade_cap_kph 이하로 낮춘다(0 이면 끔). 트래킹 없음. 사람과 달리 회피 억제는 안 한다 -
        # 정적 장애물처럼 lattice 가 피해 간다(/tunnel/ped_alert 도 내지 않는다). 지나가는 동안 투영 범위(앞 3 m) 밖으로 사라지므로 래치를 길게(3초) 둔다.
        self.barr_class = rospy.get_param('~barricade_class', 'barricade')
        self.barr_cap_mps = rospy.get_param('~tunnel_barricade_cap_kph', 25.0) / 3.6
        self.barr_range = rospy.get_param('~tunnel_barricade_range_m', 40.0)
        self.barr_lat = rospy.get_param('~tunnel_barricade_lat_m', 5.0)
        self.barr_min_conf = rospy.get_param('~tunnel_barricade_min_conf', 0.4)
        self.barr_hold = rospy.get_param('~tunnel_barricade_hold_s', 3.0)
        self.barr_trigger_t = None
        rospy.Subscriber('/camera1/detections', Detection2DArray, self.cam_cb, queue_size=1)
        # 터널 "사람 경보": 카메라 트리거나 터널 상한이 걸려 있는 동안 True (+ alert_hold_s). lattice_planner 가 이 동안 사람 크기의 작은 물체로는
        # 회피를 시작/유지하지 않는다 (ped_tunnel_2128: 사람의 라이다 조각이 별도 장애물로 남아 정지 중에 3.51 m 회피가 고정되고 사람이 걸어간 쪽으로 꺾었다).
        self.alert_hold = rospy.get_param('~tunnel_alert_hold_s', 1.0)
        # 터널 전용: 이만큼 측정이 없으면 그 사람의 필터를 지운다(0 이면 끔). 기본 필터는 안 보여도 불확실성을 키우며 약 2~3초 남아서, 사람이 지나간 뒤에도
        # 유령이 통로 안으로 번져 정지가 이어졌다 (ped_tunnel_2132).
        self.tunnel_forget = rospy.get_param('~tunnel_ped_forget_s', 0.4)
        self.alert_until = None
        self.alert_pub = rospy.Publisher('/tunnel/ped_alert', Bool, queue_size=1)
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

    def cam_cb(self, msg):
        if not self.in_tunnel:
            return
        if self.barr_cap_mps > 0.0:
            bhit = camera_hazard_trigger(msg.detections, self.barr_class, self.barr_min_conf, self.barr_range, self.barr_lat)
            if bhit is not None:
                if self.barr_trigger_t is None or (rospy.Time.now() - self.barr_trigger_t).to_sec() > self.barr_hold:
                    rospy.loginfo('[pedestrian_limit] 터널: 카메라 바리케이드 검출 앞 %.0f m 옆 %+.1f m -> %.0f km/h 상한 (%.1f초 유지)',
                                  bhit[0], bhit[1], self.barr_cap_mps * 3.6, self.barr_hold)
                self.barr_trigger_t = rospy.Time.now()
        if self.tunnel_cap_mps <= 0.0:
            return
        hit = camera_person_trigger(msg.detections, self.cam_min_conf, self.cam_range, self.cam_lat)
        if hit is not None:
            if self.cam_trigger_t is None or (rospy.Time.now() - self.cam_trigger_t).to_sec() > self.cam_hold:
                rospy.loginfo('[pedestrian_limit] 터널: 카메라 사람 검출 앞 %.0f m 옆 %+.1f m -> %.0f km/h 상한 (%.1f초 유지)',
                              hit[0], hit[1], self.tunnel_cap_mps * 3.6, self.cam_hold)
            self.cam_trigger_t = rospy.Time.now()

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
            self.alert_pub.publish(Bool(data=False))
            self.pub.publish(Float64(data=NO_LIMIT))
            return
        # 입력이 끊기면 발행을 멈춘다 - behavior_fsm 이 stale 로 보고 보수 주행한다
        if not (_fresh(self.odom_t, now) and _fresh(self.ped_t, now)):
            return
        path = self.ego_path(now)
        if path is None:
            return
        with self.lock:
            if self.in_tunnel and self.tunnel_forget > 0.0:
                for fid in [k for k, f in self.bank.filters.items() if now.to_sec() - f.last_update > self.tunnel_forget]:
                    del self.bank.filters[fid]
            for f in self.bank.filters.values():
                f.predict(now.to_sec())
            ests = list(self.bank.estimates())
        tw = self.odom.twist.twist.linear
        limit, blocker = ped_speed_limit(path, math.hypot(tw.x, tw.y), ests, self.pm)
        cap_active = False
        if self.in_tunnel and self.tunnel_cap_mps > 0.0:
            cap = tunnel_ped_cap(path, ests, self.tunnel_cap_mps, self.tunnel_range, self.tunnel_lat)
            if cap < NO_LIMIT:
                limit = min(limit, cap)
                cap_active = True
            if self.cam_trigger_t is not None and (now - self.cam_trigger_t).to_sec() <= self.cam_hold:
                limit = min(limit, self.tunnel_cap_mps)
                cap_active = True
        if self.in_tunnel and self.barr_cap_mps > 0.0 and self.barr_trigger_t is not None \
                and (now - self.barr_trigger_t).to_sec() <= self.barr_hold:
            limit = min(limit, self.barr_cap_mps)           # 바리케이드: 상한만 건다 (사람 경보/회피 억제 없음)
        if cap_active:
            self.alert_until = now
        alert = self.alert_until is not None and (now - self.alert_until).to_sec() <= self.alert_hold
        self.alert_pub.publish(Bool(data=bool(alert)))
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
