#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""속도 제약 진단 기록기. "차가 왜 느린가"를 주행 뒤에 바로 볼 수 있게 한다 (2026-10-01).

behavior_fsm 은 /speed_limit/* 제약들의 min() 으로 /target_velocity 를 낸다. 팬텀 브레이킹이 나면
어느 제약이 이겼는지가 원인이라 그것을 10Hz 로 CSV 한 줄씩 남긴다.

  logs/speed_limits.csv:
    t, s, v_kph, target_kph, active, gps_shadow, acc, traffic_light, pedestrian, intersection, avoid, zone,
    roundabout, interrupt   (제약은 km/h, 무제한은 빈 칸)

s 는 map/lane_table.csv 기준 경로위치(m) - 고속도로는 약 1119~1737.
기록은 노드가 뜰 때마다 새 파일(기존 파일은 .prev 로 보존).
"""
import csv
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import rospy
from nav_msgs.msg import Odometry
from std_msgs.msg import Bool, Float64, String
from morai_msgs.msg import EgoVehicleStatus

from lib.pkg_paths import package_root

NAMES = ['acc', 'traffic_light', 'pedestrian', 'intersection', 'avoid', 'zone', 'roundabout', 'interrupt']
FREE = 1e5


class SpeedLimitLogger(object):
    def __init__(self):
        root = package_root(__file__)
        xs, ys = [], []
        with open(os.path.join(root, 'map', 'lane_table.csv')) as f:
            for row in csv.DictReader(f):
                xs.append(float(row['x']))
                ys.append(float(row['y']))
        self.xy = np.stack([np.array(xs), np.array(ys)], axis=1)
        self.cum = np.concatenate([[0.0], np.cumsum(
            np.hypot(np.diff(self.xy[:, 0]), np.diff(self.xy[:, 1])))])

        out = rospy.get_param('~out', os.path.expanduser('~/catkin_ws/logs/speed_limits.csv'))
        os.makedirs(os.path.dirname(out), exist_ok=True)
        if os.path.exists(out):
            os.replace(out, out + '.prev')
        self.f = open(out, 'w', newline='')
        self.w = csv.writer(self.f)
        self.w.writerow(['t', 's', 'v_kph', 'target_kph', 'active', 'gps_shadow'] + NAMES)
        self.t0 = rospy.Time.now().to_sec()

        self.vals = {n: None for n in NAMES}
        self.target = None
        self.active = ''
        self.shadow = False
        self.odom = None
        self.ego_kph = None     # /ego_status 속도(시뮬 기준 실제 차속) [km/h]
        self.ego_time = 0.0
        for n in NAMES:
            rospy.Subscriber('/speed_limit/' + n, Float64, self._lim_cb, callback_args=n, queue_size=1)
        rospy.Subscriber('/target_velocity', Float64, lambda m: setattr(self, 'target', m.data), queue_size=1)
        rospy.Subscriber('/speed_limit/active', String, lambda m: setattr(self, 'active', m.data), queue_size=1)
        rospy.Subscriber('/odom', Odometry, lambda m: setattr(self, 'odom', m), queue_size=1)
        rospy.Subscriber('/ego_status', EgoVehicleStatus, self._ego_cb, queue_size=1)
        rospy.Subscriber('/localization/gps_shadow', Bool, lambda m: setattr(self, 'shadow', m.data), queue_size=1)
        rospy.Timer(rospy.Duration(0.1), self.tick)
        rospy.on_shutdown(self.f.close)
        rospy.loginfo('[speed_limit_logger] -> %s', out)

    def _ego_cb(self, msg):
        self.ego_kph = math.hypot(msg.velocity.x, msg.velocity.y)
        self.ego_time = rospy.Time.now().to_sec()

    def _lim_cb(self, msg, name):
        self.vals[name] = (msg.data, rospy.Time.now().to_sec())

    def tick(self, _):
        if self.odom is None:
            return
        p = self.odom.pose.pose.position
        d2 = (self.xy[:, 0] - p.x) ** 2 + (self.xy[:, 1] - p.y) ** 2
        s = float(self.cum[int(np.argmin(d2))])
        tw = self.odom.twist.twist.linear
        now = rospy.Time.now().to_sec()

        def kph(v):
            if v is None or v[0] >= FREE or now - v[1] > 1.0:
                return ''
            return '%.1f' % (v[0] * 3.6)

        self.w.writerow(['%.2f' % (now - self.t0), '%.0f' % s, '%.1f' % (self.ego_kph if (self.ego_kph is not None and now - self.ego_time <= 0.5) else math.hypot(tw.x, tw.y) * 3.6),
                         '' if self.target is None else '%.1f' % (self.target * 3.6), self.active,
                         int(self.shadow)]
                        + [kph(self.vals[n]) for n in NAMES])


def main():
    rospy.init_node('speed_limit_logger')
    SpeedLimitLogger()
    rospy.spin()


if __name__ == '__main__':
    main()
