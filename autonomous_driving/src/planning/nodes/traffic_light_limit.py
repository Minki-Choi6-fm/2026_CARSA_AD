#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""신호등 판정을 종방향 속도 제약으로 바꾼다.

    /traffic_light_decision (String)  ─┐
                                       ├─> /speed_limit/traffic_light (Float64, m/s)
    /odom (Odometry)                  ─┘

왜 이 노드가 필요한가
  인지(traffic_light_decision)는 "STOP"/"GO_STRAIGHT"/"TURN_LEFT"/"WAIT" 라는
  행동 이름을 낸다. planning 의 behavior_fsm 은 /speed_limit/* 슬롯에 들어온
  허용속도(m/s)들의 min() 을 쓴다. 둘 사이가 비어 있어서, 신호등 인지가
  붙어 있어도 차는 신호를 무시하고 달렸다. 이 노드가 그 사이를 잇는다.

  변환 규칙 자체는 lib/traffic_light_limit.py 에 있고 ROS 없이 테스트된다
  (test/test_traffic_light_limit.py). 이 파일은 배선만 한다.

거리를 왜 경로위치(s)로 재나
  정지선까지의 유클리드 직선거리는 커브에서 실제 주행거리보다 짧게 나온다.
  경로를 따라간 거리로 재야 감속 프로파일이 맞는다. 그리고 PathManager 가
  최근접 인덱스를 단조증가로 유지해줘서(직전 위치 근처만 탐색) 겹침 구간에서
  남은 거리가 튀지 않는다 - docs/51 2절이 경고하는 그 문제다.

판정이 끊기면 발행을 멈춘다
  behavior_fsm 은 stale 된 제약을 무시한다(보행자만 예외). 즉 인지가 죽으면
  차는 신호를 무시하고 간다. 멈춰서 완주를 못 하는 것보다 낫다는 판단이다.
  ⚠️ 바꾸려면 behavior_fsm 의 limits_[LIM_TRAFFIC_LIGHT].on_stale 을 손대야 한다.
"""
import csv
import math
import os
import sys

# lib/ 는 planning/ 바로 밑에 있다 (nodes/ 의 부모).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import rospy
from nav_msgs.msg import Odometry
from std_msgs.msg import Float64, String

from lib.path_manager import PathManager
from lib.pkg_paths import config_path, global_path_csv
from lib.point import Point
from lib.traffic_light_limit import (
    NO_LIMIT, LimitParams, allowed_speed, next_stop_line,
)
from lib.vehicle_state import VehicleState


def _load_stop_line_s(start_file):
    """config/stopline_table.csv 에서 enforce_stop=True 인 정지선의 경로위치[m]만 뽑는다.

    이 좌표는 light_index_locator.py(perception) 도 light_index 판별에 쓴다 -
    예전엔 두 파일에 따로 하드코딩돼 있어 경로가 바뀌면 한쪽만 갱신되는 위험이
    있었다 (2026-09-09 정리, CSV 하나로 통합).

    ⚠️ 550.6m (C1256W000123) 는 enforce_stop=False 다. 그 교차로에서 우리 경로는
    직진이 아니라 우회전이다 (MGeo related_signal=right_unprotected, 경로도
    정지선 부근에서 -90.6deg 꺾임). 직진 초록을 기다리게 하면 신호 주기만큼
    서 있게 되고 완주 시간을 잃는다. 인지 쪽(traffic_light_decision)은 여기서도
    STOP 을 내지만, enforce_stop=False 면 우리가 그 자리에 제약을 걸지 않는다.
    """
    rows = []
    with open(config_path(start_file, 'stopline_table.csv')) as f:
        for row in csv.DictReader(f):
            rows.append(row)
    return [float(row['route_pos_m']) for row in rows
            if row['enforce_stop'].strip().lower() == 'true']

PUBLISH_HZ = 20.0
LOCAL_PATH_SIZE = 140      # PathManager 생성자용. 이 노드는 local path 를 안 쓴다


class TrafficLightLimit(object):
    def __init__(self):
        csv_path = global_path_csv(__file__)
        self.path = self._load_path(csv_path)
        rospy.loginfo('[tl_limit] global path: %s (%d points)', csv_path, len(self.path))

        # 경로 시작부터의 누적거리. 최근접 인덱스를 s[m] 로 바꾸는 데 쓴다.
        self.cum = [0.0] * len(self.path)
        for i in range(1, len(self.path)):
            self.cum[i] = self.cum[i - 1] + math.hypot(
                self.path[i].x - self.path[i - 1].x,
                self.path[i].y - self.path[i - 1].y)
        self.loop_length = self.cum[-1]

        self.stop_s = rospy.get_param('~stop_lines', _load_stop_line_s(__file__))
        self.params = LimitParams(
            brake_accel=rospy.get_param('~brake_accel', 2.0),
            stop_margin=rospy.get_param('~stop_margin', 3.0),
            lookahead=rospy.get_param('~lookahead', 60.0))
        self.timeout = rospy.get_param('~decision_timeout', 1.0)

        self.path_manager = PathManager(self.path, True, LOCAL_PATH_SIZE)

        self.decision = None
        self.decision_stamp = None
        self.odom_stamp = None
        self.s_ego = None

        self.pub = rospy.Publisher('/speed_limit/traffic_light', Float64, queue_size=1)
        rospy.Subscriber('/traffic_light_decision', String, self.decision_cb, queue_size=1)
        rospy.Subscriber('/odom', Odometry, self.odom_cb, queue_size=1)
        rospy.Timer(rospy.Duration(1.0 / PUBLISH_HZ), self.tick)

        rospy.loginfo('[tl_limit] started. %d stop lines, brake=%.1f m/s^2, '
                      'margin=%.1f m, lookahead=%.1f m, loop=%.1f m',
                      len(self.stop_s), self.params.brake_accel,
                      self.params.stop_margin, self.params.lookahead, self.loop_length)

    @staticmethod
    def _load_path(csv_path):
        points = []
        with open(csv_path) as f:
            reader = csv.reader(f)
            next(reader)                       # 헤더(x,y,z)
            for row in reader:
                points.append(Point(float(row[0]), float(row[1])))
        return points

    def decision_cb(self, msg):
        self.decision = msg.data
        self.decision_stamp = rospy.Time.now()

    def odom_cb(self, msg):
        p = msg.pose.pose.position
        vs = VehicleState(x=p.x, y=p.y)
        # (인덱스, 그 점까지 거리) 를 돌려준다.
        idx, dist = self.path_manager.find_nearest_waypoint(vs)
        if idx is None:
            return

        # 다음 탐색을 이 근처로 좁힌다. PathManager 는 이 값을 스스로 갱신하지
        # 않는다 - get_local_path 를 쓰는 path_tracker 와 달리 우리는
        # find_nearest_waypoint 만 부르므로 여기서 직접 넣어줘야 한다.
        # 안 넣으면 매번 전역 탐색이라 겹침 구간에서 엉뚱한 인덱스가 잡힌다.
        self.path_manager.current_waypoint = idx
        self.s_ego = self.cum[idx]
        self.odom_stamp = rospy.Time.now()

        if dist > 10.0:
            rospy.logwarn_throttle(
                5.0, '[tl_limit] %.1f m off the global path - distance to stop line '
                     'may be wrong', dist)

    def _fresh(self, stamp, now):
        return stamp is not None and (now - stamp).to_sec() <= self.timeout

    def tick(self, _event):
        now = rospy.Time.now()

        # 판정이나 위치 중 하나라도 끊기면 발행을 멈춘다. behavior_fsm 이
        # stale 로 보고 이 제약을 빼준다 (모듈 파일 상단 주석 참고).
        if not self._fresh(self.decision_stamp, now) or not self._fresh(self.odom_stamp, now):
            rospy.logwarn_throttle(
                2.0, '[tl_limit] stale input (decision=%s odom=%s) - not publishing',
                self._fresh(self.decision_stamp, now), self._fresh(self.odom_stamp, now))
            return

        i, dist = next_stop_line(self.s_ego, self.stop_s, self.loop_length)
        limit = allowed_speed(self.decision, dist, self.params)
        self.pub.publish(Float64(data=limit))

        rospy.loginfo_throttle(
            1.0, '[tl_limit] s=%.1f next stop #%s at %.1f m, decision=%s -> %.2f m/s%s',
            self.s_ego, i, dist if dist is not None else -1.0, self.decision,
            limit, ' (no limit)' if limit >= NO_LIMIT else '')


def main():
    rospy.init_node('traffic_light_limit')
    TrafficLightLimit()
    rospy.spin()


if __name__ == '__main__':
    main()
