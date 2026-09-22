#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""전역경로(/local_path) + 차선인지(/lane_lines) 융합 -> /local_path_corrected.

    /local_path (Path, map)            ─┐
    /lane_lines (LaneLineArray, base_link) ├─> lane_path_fusion ─> /local_path_corrected (Path, map)
    /odom (Odometry)                    │
    /localization/gps_shadow (Bool)    ─┘

배선만 한다 - 실제 융합 규칙(모드판정/차선중앙/좌표변환/이어붙이기)은 ROS 없이
테스트되는 lib/lane_fusion.py 에 있다(test/test_lane_fusion.py).

이 노드가 필요한 이유
  차선인지만 믿으면 교차로/오검출에서 위험하고, 전역경로만 믿으면 GPS 음영구간의
  추측항법 드리프트가 그대로 조향에 실린다. 평소엔 차선 우선, 교차로는 전역경로만,
  GPS 음영구간은 반대로 전역경로를 끄고 차선만(2026-09-15 논의 결론,
  lib/lane_fusion.py 상단 주석 참고).

⚠️ 꺼져 있으면(launch 인자 lane_centering:=false, 기본값) 이 노드 자체가 안 뜨고
   lattice_planner/acc_planner는 원래대로 /local_path를 직접 본다 - 회귀 위험 0.
   켜져 있을 때만 launch가 그 둘의 구독을 /local_path_corrected로 remap한다.

교차로 등 차선인지를 끄는 구간(LANE_CENTERING_DISABLE_ZONES)은 아직 실측/지도
대조로 값을 안 뽑았다 - 지금은 빈 리스트(=항상 NORMAL 취급)로 시작한다.
traffic_light_limit.py의 STOP_LINE_S를 뽑은 것과 같은 방식으로 나중에 채울 것.
"""
import csv
import math
import os
import sys

# lib/ 는 planning/ 바로 밑에 있다 (nodes/ 의 부모).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import rospy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path
from std_msgs.msg import Bool
from morai_msgs.msg import LaneLineArray, LaneLine

from lib.lane_fusion import select_mode, build_corrected_path
from lib.path_manager import PathManager
from lib.pkg_paths import global_path_csv
from lib.point import Point
from lib.vehicle_state import VehicleState

# 교차로 등 차선인지 비활성 구간 [(s_start, s_end), ...] - 위 모듈 docstring 참고.
# 비워두면 항상 NORMAL(교차로에서도 차선인지를 켜고 달림) - 값 채우기 전엔 위험할
# 수 있으니, 실측/지도 대조 전까지는 교차로 근처에서 이 노드를 끈 채로 테스트할 것.
LANE_CENTERING_DISABLE_ZONES = []

LANE_LINES_TIMEOUT = 0.3   # /lane_lines가 이보다 오래 안 오면 안 믿음(전역경로 폴백)
ODOM_TIMEOUT = 0.3
LOCAL_PATH_SIZE = 140      # PathManager 생성자용 (path_tracker.py와 동일값)


def _yaw_from_quat(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class LanePathFusion(object):
    def __init__(self):
        csv_path = global_path_csv(__file__)
        self.path = self._load_path(csv_path)
        rospy.loginfo('[lane_path_fusion] global path: %s (%d points)', csv_path, len(self.path))

        self.path_manager = PathManager(self.path, True, LOCAL_PATH_SIZE)

        # 경로 시작부터의 누적거리 - 최근접 인덱스를 s[m]로 바꾸는 데 쓴다.
        # PathManager엔 이게 없어서(cte/최근접 인덱스만 관리) traffic_light_limit.py와
        # 동일하게 직접 만든다.
        self.cum = [0.0] * len(self.path)
        for i in range(1, len(self.path)):
            self.cum[i] = self.cum[i - 1] + self.path[i].distance(self.path[i - 1])

        self.disable_zones = rospy.get_param('~disable_zones', LANE_CENTERING_DISABLE_ZONES)
        self.lane_timeout = rospy.get_param('~lane_lines_timeout', LANE_LINES_TIMEOUT)
        self.odom_timeout = rospy.get_param('~odom_timeout', ODOM_TIMEOUT)
        self.min_gap = rospy.get_param('~stitch_min_gap', 1.0)
        self.near_extrapolate_m = rospy.get_param('~near_extrapolate_m', 5.0)

        self.s_ego = None
        self.ego_x = self.ego_y = self.ego_yaw = 0.0
        self.odom_stamp = None

        self.gps_shadow = False

        self.left_line = None
        self.right_line = None
        self.lane_stamp = None

        self.pub = rospy.Publisher('/local_path_corrected', Path, queue_size=1)
        rospy.Subscriber('/odom', Odometry, self.odom_cb, queue_size=1)
        rospy.Subscriber('/lane_lines', LaneLineArray, self.lane_cb, queue_size=1)
        rospy.Subscriber('/localization/gps_shadow', Bool, self.shadow_cb, queue_size=1)
        rospy.Subscriber('/local_path', Path, self.local_path_cb, queue_size=1)

        rospy.loginfo('[lane_path_fusion] started. disable_zones=%s, lane_timeout=%.2fs',
                      self.disable_zones, self.lane_timeout)

    @staticmethod
    def _load_path(csv_path):
        points = []
        with open(csv_path) as f:
            reader = csv.reader(f)
            next(reader)  # 헤더(x,y,z)
            for row in reader:
                points.append(Point(float(row[0]), float(row[1])))
        return points

    # ── 콜백 ──────────────────────────────────────────────────────────
    def odom_cb(self, msg):
        p = msg.pose.pose.position
        self.ego_x, self.ego_y = p.x, p.y
        self.ego_yaw = _yaw_from_quat(msg.pose.pose.orientation)
        self.odom_stamp = rospy.Time.now()

        vs = VehicleState(x=p.x, y=p.y)
        idx, dist = self.path_manager.find_nearest_waypoint(vs)
        if idx is None:
            return
        self.path_manager.current_waypoint = idx  # traffic_light_limit.py와 동일 이유(단조탐색 유지)
        self.s_ego = self.cum[idx]
        if dist > 10.0:
            rospy.logwarn_throttle(
                5.0, '[lane_path_fusion] %.1f m off the global path - s_ego may be wrong', dist)

    def lane_cb(self, msg):
        left = right = None
        for line in msg.lines:
            if line.side == LaneLine.SIDE_LEFT:
                left = line
            elif line.side == LaneLine.SIDE_RIGHT:
                right = line
        self.left_line = left
        self.right_line = right
        self.lane_stamp = rospy.Time.now()

    def shadow_cb(self, msg):
        self.gps_shadow = msg.data

    def _fresh(self, stamp, timeout, now):
        return stamp is not None and (now - stamp).to_sec() <= timeout

    def local_path_cb(self, msg):
        now = rospy.Time.now()
        local_points = [(p.pose.position.x, p.pose.position.y) for p in msg.poses]

        if not self._fresh(self.odom_stamp, self.odom_timeout, now):
            # 위치를 모르면 모드판정도 좌표변환도 못 함 - 원본을 그대로 통과시킨다
            # (이 노드가 죽은 것처럼 보이는 것보다, 최소한 지금까지 하던 대로
            # 전역경로 추종이라도 계속되는 게 낫다).
            self.pub.publish(self._to_path_msg(local_points))
            return

        mode = select_mode(self.gps_shadow, self.s_ego, self.disable_zones)

        left = right = None
        if self._fresh(self.lane_stamp, self.lane_timeout, now):
            left, right = self.left_line, self.right_line

        result = build_corrected_path(
            mode, local_points, left, right, self.ego_x, self.ego_y, self.ego_yaw,
            min_gap=self.min_gap, near_extrapolate_m=self.near_extrapolate_m)

        rospy.loginfo_throttle(
            2.0, '[lane_path_fusion] mode=%s lane=%s points=%d',
            mode, 'O' if (left and right) else 'x', len(result))

        self.pub.publish(self._to_path_msg(result))

    def _to_path_msg(self, points):
        # path_tracker.py::_to_path_msg와 동일 포맷(map 프레임, position만 채움,
        # orientation 항등) - 다운스트림(lattice_planner/acc_planner)이 그대로 받게.
        msg = Path()
        msg.header.stamp = rospy.Time.now()
        msg.header.frame_id = 'map'
        for x, y in points:
            ps = PoseStamped()
            ps.header = msg.header
            ps.pose.position.x = x
            ps.pose.position.y = y
            ps.pose.orientation.w = 1.0
            msg.poses.append(ps)
        return msg


def main():
    rospy.init_node('lane_path_fusion')
    LanePathFusion()
    rospy.spin()


if __name__ == '__main__':
    main()
