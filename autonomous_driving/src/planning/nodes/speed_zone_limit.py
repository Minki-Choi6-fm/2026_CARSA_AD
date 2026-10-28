#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""구간별 속도 제한 -> /speed_limit/zone (Float64, m/s).

  고속도로 구간(config/speed_zone_table.csv)은 제한 없음, 그 밖은 일반 제한(기본 60km/h).
  고속도로 끝에서는 일반 제한 속도가 되도록 미리 감속한다. 변환 규칙은
  lib/speed_zone.py (ROS 없이 test/test_speed_zone.py 로 검증).

  구간 좌표는 MGeo 링크 A2256W000411 시작점 ~ A2256W000153 끝(톨게이트 직전)이다.
  경로위치(s)는 lane_table.csv 점들의 누적거리라 lattice_planner(lane_merge)와 같은 기준이다.

⚠️ 이 노드가 죽으면 behavior_fsm 의 "zone" 슬롯이 끊겨서 일반 제한(기본 60km/h)으로 보수
   주행한다(behavior_fsm 이 stale 정책을 그렇게 잡았다). 끊겼다고 무제한이 되면 안 되므로
   위치를 모를 때(odom 끊김, 경로에서 20m 이상 벗어남)에도 일반 제한을 낸다.

사용법 (autonomous_driving.launch 가 acc:=true 일 때 같이 띄운다)
  rosrun autonomous_driving speed_zone_limit.py _default_limit_kph:=55
"""
import csv
import os
import sys

import numpy as np

# lib/ 는 planning/ 바로 밑에 있다 (nodes/ 의 부모).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import rospy
from nav_msgs.msg import Odometry
from std_msgs.msg import Bool, Float64

from lib.pkg_paths import package_root
from lib.speed_zone import NO_LIMIT, UnlimitedZone, ZoneParams, zone_limit

PUBLISH_HZ = 20.0
ODOM_TIMEOUT = 1.0     # [s] 이보다 오래 odom 이 안 오면 위치를 모르는 것으로 본다
MAX_OFF_PATH = 20.0    # [m] 전역경로에서 이보다 멀면 위치를 모르는 것으로 본다


class SpeedZoneLimit(object):
    def __init__(self):
        root = package_root(__file__)
        lane_csv = os.path.join(root, 'map', 'lane_table.csv')
        zone_csv = rospy.get_param('~table', os.path.join(root, 'config', 'speed_zone_table.csv'))

        xs, ys = [], []
        with open(lane_csv) as f:
            for row in csv.DictReader(f):
                xs.append(float(row['x']))
                ys.append(float(row['y']))
        self.xy = np.stack([np.array(xs), np.array(ys)], axis=1)
        seg = np.hypot(np.diff(self.xy[:, 0]), np.diff(self.xy[:, 1]))
        self.cum = np.concatenate([[0.0], np.cumsum(seg)])

        self.params = ZoneParams(
            default_limit_kph=rospy.get_param('~default_limit_kph', 60.0),
            brake_accel=rospy.get_param('~brake_accel', 2.0))

        # 터널(GPS 음영) 전용 제한 (2026-10-27). 0 이하면 일반 제한을 그대로 쓴다. 일반 제한보다 높게 줘도 일반 제한을 넘지 않는다.
        tunnel_kph = rospy.get_param('~tunnel_limit_kph', 0.0)
        self.tunnel_limit_mps = (min(tunnel_kph, self.params.default_limit_mps * 3.6) / 3.6
                                 if tunnel_kph > 0.0 else self.params.default_limit_mps)

        self.zones = []
        with open(zone_csv) as f:
            for row in csv.DictReader(f):
                r = float(row.get('match_r') or 5.0)
                i0, d0 = self._nearest(float(row['start_x']), float(row['start_y']))
                i1, d1 = self._nearest(float(row['end_x']), float(row['end_y']))
                if d0 > r or d1 > r:
                    rospy.logerr('[speed_zone] zone %s: lane_table 에서 못 찾음 '
                                 '(start %.1fm, end %.1fm 떨어짐) - 건너뜀', row['zone_id'], d0, d1)
                    continue
                z = UnlimitedZone(float(self.cum[i0]), float(self.cum[i1]))
                self.zones.append(z)
                rospy.loginfo('[speed_zone] %s: s=%.0f~%.0f (%.0fm) 제한 없음, 그 밖 %.0fkm/h',
                              row['zone_id'], z.s0, z.s1, z.s1 - z.s0,
                              self.params.default_limit_mps * 3.6)

        self.odom = None
        self.odom_stamp = None
        self.last_logged = None
        self.pub = rospy.Publisher('/speed_limit/zone', Float64, queue_size=1)
        # 제한 없는 구간(고속도로) 안인가. acc_planner 가 이 안에서는 곡률 제한을 풀 때 쓴다.
        self.pub_free = rospy.Publisher('/zone/unlimited', Bool, queue_size=1)
        rospy.Subscriber('/odom', Odometry, self.odom_cb, queue_size=1)
        # GPS 음영구간(터널): 위치와 상관없이 일반 제한(기본 60km/h)을 건다 (2026-10-01). 경로 위치로만 정하면
        # 터널이 무제한 구간(고속도로) 안이거나 위치 판정이 틀릴 때 60 이 안 걸린다.
        self.in_shadow = False
        rospy.Subscriber('/localization/gps_shadow', Bool, self.shadow_cb, queue_size=1)
        rospy.Timer(rospy.Duration(1.0 / PUBLISH_HZ), self.tick)

    def _nearest(self, x, y):
        d2 = (self.xy[:, 0] - x) ** 2 + (self.xy[:, 1] - y) ** 2
        i = int(np.argmin(d2))
        return i, float(np.sqrt(d2[i]))

    def shadow_cb(self, msg):
        if msg.data != self.in_shadow:
            rospy.loginfo('[speed_zone] GPS 음영구간 %s -> 일반 제한 %.0f km/h %s',
                          '진입' if msg.data else '이탈', self.params.default_limit_mps * 3.6,
                          '적용' if msg.data else '해제')
        self.in_shadow = msg.data

    def odom_cb(self, msg):
        self.odom = msg
        self.odom_stamp = rospy.Time.now()

    def tick(self, _event):
        s = None
        fresh = (self.odom_stamp is not None and
                 (rospy.Time.now() - self.odom_stamp).to_sec() <= ODOM_TIMEOUT)
        if fresh:
            p = self.odom.pose.pose.position
            i, dist = self._nearest(p.x, p.y)
            if dist <= MAX_OFF_PATH:
                s = float(self.cum[i])

        limit = zone_limit(s, self.zones, self.params)
        free = s is not None and any(z.s0 <= s <= z.s1 for z in self.zones)
        if self.in_shadow:
            limit = min(limit, self.tunnel_limit_mps)   # 음영구간은 무제한 구간 안이어도 터널 제한(기본은 일반 제한)
            free = False
        self.pub.publish(Float64(data=limit))
        self.pub_free.publish(Bool(data=free))

        label = 'none' if s is None else ('free' if limit >= 40.0 else '%.0f' % (limit * 3.6))
        if label != self.last_logged and (label == 'none' or label == 'free' or
                                          self.last_logged in (None, 'none', 'free')):
            rospy.loginfo('[speed_zone] s=%s limit=%s', 'unknown' if s is None else '%.0f' % s,
                          label if label in ('none', 'free') else '%s km/h' % label)
            self.last_logged = label


def main():
    rospy.init_node('speed_zone_limit')
    SpeedZoneLimit()
    rospy.spin()


if __name__ == '__main__':
    main()
