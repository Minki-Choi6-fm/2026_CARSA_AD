#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""교차로 접근 시 종방향 속도를 서행 수준으로 제한한다 (신호 색과 무관).

    /odom (Odometry)  ─>  /speed_limit/intersection (Float64, m/s)

왜 이 노드가 필요한가
  behavior_fsm 헤더 주석의 LIM_INTERSECTION("교차로 접근 감속. 신호등 담당자가
  발행, 2026-08-10 인계")에 생산자가 없었다. 초록불이어도 교차로는 옆에서
  끼어들 수 있고 회전 반경이 좁아, 크루즈 속도 그대로 진입하면 위험하다.

  변환 규칙 자체는 lib/intersection_limit.py 에 있고 ROS 없이 테스트된다
  (test/test_intersection_limit.py). 이 파일은 배선만 한다.

traffic_light_limit.py 와의 차이
  traffic_light_limit 은 config/stopline_table.csv 의 enforce_stop=True 인
  4개(우리 경로가 실제로 정지해야 하는 곳)만 쓰고, STOP/WAIT 일 때만 제약을
  걸며 0까지 내린다. 이 노드는 5개 전부(우회전 전용인 550.6m 포함)를 쓰고,
  신호 색과 무관하게 항상 서행 상한(min_speed 하한)을 건다. 즉 신호등이 아직
  안 뜬 상태에서도, 초록불일 때도 이 노드는 계속 작동한다.

거리를 왜 경로위치(s)로 재나 / 판정이 끊기면 어떻게 하나
  traffic_light_limit.py 상단 주석과 동일한 이유 - PathManager 로 단조증가
  인덱스를 유지하고, odom 이 끊기면(stale) 발행을 멈춰 behavior_fsm 이 이
  제약을 빼도록 한다.
"""
import csv
import math
import os
import sys

# lib/ 는 planning/ 바로 밑에 있다 (nodes/ 의 부모).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import rospy
from nav_msgs.msg import Odometry
from std_msgs.msg import Float64

from lib.intersection_limit import LimitParams, allowed_speed, next_intersection
from lib.path_manager import PathManager
from lib.pkg_paths import config_path, global_path_csv
from lib.point import Point
from lib.traffic_light_limit import NO_LIMIT
from lib.vehicle_state import VehicleState

PUBLISH_HZ = 20.0
LOCAL_PATH_SIZE = 140      # PathManager 생성자용. 이 노드는 local path 를 안 쓴다
ODOM_TIMEOUT = 1.0         # [s] 이보다 오래 odom 이 안 오면 stale 로 본다


def _load_intersection_s(start_file):
    """config/stopline_table.csv 의 경로위치[m] 전부(우회전 전용 포함)를 읽는다.

    traffic_light_limit.py 는 enforce_stop=True 인 4개만 쓰지만, 여기는 신호
    색과 무관하게 회전 지오메트리 때문에 서행해야 하므로 5개 전부를 쓴다.
    """
    with open(config_path(start_file, 'stopline_table.csv')) as f:
        return [float(row['route_pos_m']) for row in csv.DictReader(f)]


class IntersectionLimit(object):
    def __init__(self):
        csv_path = global_path_csv(__file__)
        self.path = self._load_path(csv_path)
        rospy.loginfo('[intersection_limit] global path: %s (%d points)',
                      csv_path, len(self.path))

        # 경로 시작부터의 누적거리. 최근접 인덱스를 s[m] 로 바꾸는 데 쓴다.
        self.cum = [0.0] * len(self.path)
        for i in range(1, len(self.path)):
            self.cum[i] = self.cum[i - 1] + math.hypot(
                self.path[i].x - self.path[i - 1].x,
                self.path[i].y - self.path[i - 1].y)
        self.loop_length = self.cum[-1]

        self.intersection_s = rospy.get_param(
            '~intersections', _load_intersection_s(__file__))
        self.params = LimitParams(
            brake_accel=rospy.get_param('~brake_accel', 2.0),
            min_speed=rospy.get_param('~min_speed', 2.0),
            lookahead=rospy.get_param('~lookahead', 60.0))

        self.path_manager = PathManager(self.path, True, LOCAL_PATH_SIZE)

        self.odom_stamp = None
        self.s_ego = None

        self.pub = rospy.Publisher('/speed_limit/intersection', Float64, queue_size=1)
        rospy.Subscriber('/odom', Odometry, self.odom_cb, queue_size=1)
        rospy.Timer(rospy.Duration(1.0 / PUBLISH_HZ), self.tick)

        rospy.loginfo('[intersection_limit] started. %d intersections, brake=%.1f m/s^2, '
                      'min_speed=%.1f m/s, lookahead=%.1f m, loop=%.1f m',
                      len(self.intersection_s), self.params.brake_accel,
                      self.params.min_speed, self.params.lookahead, self.loop_length)

    @staticmethod
    def _load_path(csv_path):
        points = []
        with open(csv_path) as f:
            reader = csv.reader(f)
            next(reader)                       # 헤더(x,y,z)
            for row in reader:
                points.append(Point(float(row[0]), float(row[1])))
        return points

    def odom_cb(self, msg):
        p = msg.pose.pose.position
        vs = VehicleState(x=p.x, y=p.y)
        idx, dist = self.path_manager.find_nearest_waypoint(vs)
        if idx is None:
            return

        # 다음 탐색을 이 근처로 좁힌다 (traffic_light_limit.py 와 같은 이유 -
        # 안 넣으면 매번 전역 탐색이라 겹침 구간에서 엉뚱한 인덱스가 잡힌다).
        self.path_manager.current_waypoint = idx
        self.s_ego = self.cum[idx]
        self.odom_stamp = rospy.Time.now()

        if dist > 10.0:
            rospy.logwarn_throttle(
                5.0, '[intersection_limit] %.1f m off the global path - distance to '
                     'intersection may be wrong', dist)

    def _fresh(self, now):
        return self.odom_stamp is not None and (now - self.odom_stamp).to_sec() <= ODOM_TIMEOUT

    def tick(self, _event):
        now = rospy.Time.now()
        if not self._fresh(now):
            rospy.logwarn_throttle(2.0, '[intersection_limit] stale odom - not publishing')
            return

        i, dist = next_intersection(self.s_ego, self.intersection_s, self.loop_length)
        limit = allowed_speed(dist, self.params)
        self.pub.publish(Float64(data=limit))

        rospy.loginfo_throttle(
            1.0, '[intersection_limit] s=%.1f next intersection #%s at %.1f m -> %.2f m/s%s',
            self.s_ego, i, dist if dist is not None else -1.0, limit,
            ' (no limit)' if limit >= NO_LIMIT else '')


def main():
    rospy.init_node('intersection_limit')
    IntersectionLimit()
    rospy.spin()


if __name__ == '__main__':
    main()
