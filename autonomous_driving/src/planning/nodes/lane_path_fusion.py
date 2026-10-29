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
from geometry_msgs.msg import Point as GPoint, PoseStamped
from nav_msgs.msg import Odometry, Path
from std_msgs.msg import Bool, Int32
from visualization_msgs.msg import Marker, MarkerArray
from morai_msgs.msg import LaneLineArray, LaneLine

from lib.lane_display_smooth import LineSmoother
from lib.lane_fusion import select_mode, build_corrected_path, base_link_to_map, eval_poly
from lib.lane_select import (LaneProfileTable, SelectParams, WidthEstimator, current_lane,
                             lane_offset_for_path, pick_boundaries)
from lib.path_manager import PathManager
from lib.pkg_paths import global_path_csv, package_root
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


class _DispLine(object):
    """표시용 선 (평활화한 계수/범위). _line_marker 가 .coeff/.x_min/.x_max 만 쓴다."""
    def __init__(self, coeff, x_min, x_max):
        self.coeff, self.x_min, self.x_max = coeff, x_min, x_max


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
        # 차선 중앙 구간과 전역경로를 이을 때 어긋남을 줄여가는 길이[m]. 0 이면 예전처럼 그냥 이음.
        self.seam_blend_m = rospy.get_param('~seam_blend_m', 30.0)

        # 2026-10-01: /lane_lines_all(검출 선 전부)에서 "기준경로 양옆" 선만 골라 쓴다.
        # False 면 예전처럼 /lane_lines 의 (자차에 가장 가까운) 좌/우 1개씩.
        self.use_all_lines = rospy.get_param('~use_all_lines', True)
        self.sel = SelectParams()
        self.sel.lane_width = rospy.get_param('~lane_width', self.sel.lane_width)
        self.sel.tol = rospy.get_param('~lane_tol', self.sel.tol)
        # ~lane_width 는 처음 값(측정이 쌓이기 전)일 뿐이다. 두 선이 다 보이면 실제 폭을 따라간다.
        self.width_est = WidthEstimator(default=self.sel.lane_width)
        # 고속도로 차로별 측량 중앙선. 없으면(파일 없음) 기준경로 = 전역경로.
        self.profile = LaneProfileTable()
        profile_csv = rospy.get_param(
            '~lane_profile', os.path.join(package_root(__file__), 'map', 'lane_profile.csv'))
        if self.profile.load(profile_csv):
            rospy.loginfo('[lane_path_fusion] lane_profile: %s', profile_csv)
        else:
            rospy.logwarn('[lane_path_fusion] lane_profile 없음(%s) - 기준경로는 전역경로', profile_csv)
        # lattice 와 같은 s 기준(lane_table 누적거리)으로 지금 차로를 알아낸다.
        self._load_lane_table()
        self.prev_lane = None
        self.all_lines = []
        self.disp_all = LineSmoother()
        self.disp_chosen = LineSmoother(alpha=0.35)
        self.target_lane = 0
        self.target_stamp = None

        self.s_ego = None
        self.ego_x = self.ego_y = self.ego_yaw = 0.0
        self.odom_stamp = None

        self.gps_shadow = False

        self.left_line = None
        self.right_line = None
        self.lane_stamp = None
        self.lane_all_stamp = None

        # 2026-10-10: 차선 중앙보정 디바운스. pick_boundaries()는 틱마다 다시 고르다보니
        # (히스테리시스 없음) 양쪽 선이 한 틱만 안 보여도 그 즉시 전역경로로 꺼지고, 다음
        # 틱에 다시 보이면 차선중앙으로 돌아오는 식으로 매 틱 번갈아 - 터널 출구 등에서
        # 실측(2026-10-10 tunnel_exit_behavior.bag)으로 확인: /local_path_corrected 헤딩이
        # -140~-167도 사이를 틱마다 오가며 조향이 요동침. 최근 hold_duration 안에 유효하게
        # 찾은 left/right가 있으면 이번 틱에 못 찾아도 그걸 그대로 재사용해 짧은 끊김을 덮는다.
        self.lane_hold_duration = rospy.get_param('~lane_hold_duration', 0.5)
        self._held_left = None
        self._held_right = None
        self._held_stamp = None

        # 터널(GPS 음영, mode=shadow)에서만 쓰는 안정화. 터널 밖 동작은 그대로다.
        # 음영에서는 전역경로가 추측항법으로 1~2 m 어긋나 있는데 선 선택이 그 전역경로 기준 +-tol 창이라, 실제 차로 중앙이 창 경계에
        # 걸리거나 회피로 차가 옆으로 벗어나면 틱마다 선택이 뒤집혀 경로 중앙이 1~2.5 m 점프한다 (2026-10-29 터널 bag 15~16초).
        # 그래서 음영 중에는 직전에 낸 차선 중앙 경로를 선 선택 기준으로 삼아 같은 차로를 계속 따르고, 선이 안 보이는 틱에는
        # 마지막 차선 경로(map 좌표)를 차 앞쪽만 잘라 쓴다. 터널의 차선 중앙점은 곧 경로 전체라서 간격도 0.5 m 로 촘촘히 한다.
        self.shadow_ref_continuity = rospy.get_param('~shadow_ref_continuity', True)
        self.shadow_ref_timeout = rospy.get_param('~shadow_ref_timeout', 1.0)
        self.shadow_center_step_m = rospy.get_param('~shadow_center_step_m', 0.5)
        self._prev_center = None          # (stamp, [(x, y)...] map) - 음영 중 마지막 차선 기반 경로

        self.pub = rospy.Publisher('/local_path_corrected', Path, queue_size=1)
        # RViz: 검출된 선 전부(보라) / 채택한 경계(청록, 가정한 선은 자홍) / 기준경로(흰색) / 상태 글자
        # (노랑/주황/초록/빨강/회색은 다른 표시(객체, lattice 후보)가 이미 써서 피했다)
        self.marker_pub = rospy.Publisher('/lane_fusion/markers', MarkerArray, queue_size=1)
        rospy.Subscriber('/odom', Odometry, self.odom_cb, queue_size=1)
        rospy.Subscriber('/lane_lines', LaneLineArray, self.lane_cb, queue_size=1)
        rospy.Subscriber('/lane_lines_all', LaneLineArray, self.lane_all_cb, queue_size=1)
        rospy.Subscriber('/lane_merge/target_lane', Int32, self.target_lane_cb, queue_size=1)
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

    def _load_lane_table(self):
        self.lt_xy = []
        self.lt_cum = []
        path = os.path.join(package_root(__file__), 'map', 'lane_table.csv')
        try:
            with open(path) as f:
                rows = list(csv.DictReader(f))
            self.lt_xy = [(float(r['x']), float(r['y'])) for r in rows]
            self.lt_cum = [0.0]
            for i in range(1, len(self.lt_xy)):
                self.lt_cum.append(self.lt_cum[-1] + math.hypot(
                    self.lt_xy[i][0] - self.lt_xy[i - 1][0], self.lt_xy[i][1] - self.lt_xy[i - 1][1]))
        except (IOError, OSError, KeyError, ValueError):
            rospy.logwarn('[lane_path_fusion] lane_table 없음 - 고속도로 차로 기준 비활성')
            self.lt_xy = []

    def _s_and_d(self, x, y):
        """lane_table 기준 (s, d[좌+]) 또는 None (전역경로에서 20m 넘게 떨어짐)."""
        if not self.lt_xy:
            return None
        best, bd = 0, 1e18
        for i, (px, py) in enumerate(self.lt_xy):
            d2 = (px - x) ** 2 + (py - y) ** 2
            if d2 < bd:
                bd, best = d2, i
        if bd > 400.0:
            return None
        a, b = max(0, best - 1), min(len(self.lt_xy) - 1, best + 1)
        tx, ty = self.lt_xy[b][0] - self.lt_xy[a][0], self.lt_xy[b][1] - self.lt_xy[a][1]
        tl = math.hypot(tx, ty) or 1.0
        dx, dy = x - self.lt_xy[best][0], y - self.lt_xy[best][1]
        return self.lt_cum[best], (tx / tl) * dy - (ty / tl) * dx

    def _reference_path(self, local_points):
        """기준경로 = 전역경로(local_path) + 지금 차로의 측량 중앙 오프셋(고속도로 안).
        차로를 못 정하면 전역경로 그대로. 반환 (점들, 차로 또는 None)."""
        sd = self._s_and_d(self.ego_x, self.ego_y)
        if sd is None or not self.profile.curves:
            self.prev_lane = None
            return list(local_points), None
        s_ego, d_ego = sd
        lane = current_lane(self.profile, s_ego, d_ego, self.prev_lane)
        self.prev_lane = lane
        if lane is None:
            return list(local_points), None
        # 옆 차로로 넘어가는 중이면 그 옆 차로를 기준으로 삼는다(lattice 가 /lane_merge/target_lane 로 알려줌).
        # 기준이 옆 차로 중앙이 되면 차선 선택이 그 차로의 양옆 선 - "내 차로의 왼쪽 선이 새 차로의
        # 오른쪽 선" - 을 골라서 차선을 가운데 낀 채 가지 않고 새 차로 중앙으로 간다.
        now = rospy.Time.now()
        if (self.target_stamp is not None and (now - self.target_stamp).to_sec() <= 0.5
                and self.target_lane in (1, 2, 3, 4) and abs(self.target_lane - lane) == 1
                and self.profile.has(self.target_lane, s_ego)):
            lane = self.target_lane
        ref = []
        s = s_ego
        for i, (x, y) in enumerate(local_points):
            if i > 0:
                s += math.hypot(x - local_points[i - 1][0], y - local_points[i - 1][1])
            a, b = max(0, i - 1), min(len(local_points) - 1, i + 1)
            tx, ty = local_points[b][0] - local_points[a][0], local_points[b][1] - local_points[a][1]
            tl = math.hypot(tx, ty) or 1.0
            off = lane_offset_for_path(self.profile, lane, s)
            ref.append((x - ty / tl * off, y + tx / tl * off))   # 왼쪽 법선 = (-ty, tx)
        return ref, lane

    def _map_to_base_link(self, pts):
        c, sn = math.cos(self.ego_yaw), math.sin(self.ego_yaw)
        out = []
        for x, y in pts:
            dx, dy = x - self.ego_x, y - self.ego_y
            out.append((c * dx + sn * dy, -sn * dx + c * dy))
        return out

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

    def target_lane_cb(self, msg):
        self.target_lane = msg.data
        self.target_stamp = rospy.Time.now()

    def lane_all_cb(self, msg):
        self.all_lines = list(msg.lines)
        self.lane_all_stamp = rospy.Time.now()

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

        ref_points, lane = self._reference_path(local_points)

        sel_ref = ref_points          # 선 선택에만 쓰는 기준. 폴백 경로(ref_points)는 그대로 둔다
        if mode != 'shadow':
            self._prev_center = None
        elif (self.shadow_ref_continuity and self._prev_center is not None
                and self._fresh(self._prev_center[0], self.shadow_ref_timeout, now)):
            sel_ref = self._prev_center[1]

        left = right = None
        info = {}
        if self.use_all_lines:
            if self._fresh(self.lane_all_stamp, self.lane_timeout, now):
                ref_bl = self._map_to_base_link(sel_ref)
                self.sel.lane_width = self.width_est.value
                left, right, info = pick_boundaries(self.all_lines, ref_bl, self.sel)
                self.width_est.update(info.get('width'))
        elif self._fresh(self.lane_stamp, self.lane_timeout, now):
            left, right = self.left_line, self.right_line

        lane_ok = left is not None and right is not None
        if mode != 'shadow':
            # 터널 밖: 예전 동작 (직전 선을 짧게 재사용)
            if lane_ok:
                self._held_left, self._held_right = left, right
                self._held_stamp = now
            elif self._fresh(self._held_stamp, self.lane_hold_duration, now):
                left, right = self._held_left, self._held_right

        held_used = False
        result = None
        if mode == 'shadow' and not lane_ok and self._prev_center is not None \
                and self._fresh(self._prev_center[0], self.lane_hold_duration, now):
            held = self._prev_center[1]
            k = min(range(len(held)), key=lambda i: (held[i][0] - self.ego_x) ** 2 + (held[i][1] - self.ego_y) ** 2)
            if len(held) - k >= 3:
                result = held[k:]
                held_used = True
        if result is None:
            # 차선을 못 쓰면 기준경로로 폴백한다 (고속도로 안이면 지금 차로의 측량 중앙선,
            # 그 밖이면 전역경로 그대로).
            result = build_corrected_path(
                mode, ref_points, left, right, self.ego_x, self.ego_y, self.ego_yaw,
                min_gap=self.min_gap, near_extrapolate_m=self.near_extrapolate_m,
                blend_m=self.seam_blend_m,
                step=self.shadow_center_step_m if mode == 'shadow' else 2.0)
        if mode == 'shadow' and lane_ok and len(result) >= 3 and result != local_points:
            self._prev_center = (now, result)

        status = 'mode=%s lane=%s L=%s R=%s w=%.1f%s' % (
            mode, lane, self._tag(left), self._tag(right), self.width_est.value, ' HELD' if held_used else '')
        rospy.loginfo_throttle(2.0, '[lane_path_fusion] %s offsets=%s points=%d',
                               status, info.get('offsets'), len(result))
        self._publish_markers(ref_points, left, right, status)

        self.pub.publish(self._to_path_msg(result))

    @staticmethod
    def _tag(line):
        if line is None:
            return 'x'
        return 'assumed' if getattr(line, 'synthesized', False) else 'O'

    def _line_marker(self, mid, ns, line, rgba, width):
        m = Marker()
        m.header.frame_id = 'map'
        m.header.stamp = rospy.Time(0)
        m.ns, m.id, m.type, m.action = ns, mid, Marker.LINE_STRIP, Marker.ADD
        m.scale.x = width
        m.color.r, m.color.g, m.color.b, m.color.a = rgba
        m.pose.orientation.w = 1.0
        m.lifetime = rospy.Duration(0.5)
        x = max(0.0, line.x_min)
        xs = []
        while x <= line.x_max + 1e-9:
            xs.append(x)
            x += 2.0
        pts_bl = [(x, eval_poly(line.coeff, x)) for x in xs]
        for mx, my in base_link_to_map(pts_bl, self.ego_x, self.ego_y, self.ego_yaw):
            m.points.append(GPoint(mx, my, 0.1))
        return m

    def _publish_markers(self, ref_points, left, right, status):
        arr = MarkerArray()
        # 표시 전용 평활화: 차가 피치/롤을 타면 선이 늘었다 줄었다 흔들려 보이므로
        # 계수/범위를 시간 평균해서 그린다(제어에 쓰는 값은 건드리지 않는다).
        now = rospy.get_time()
        sm_all = self.disp_all.update(self.all_lines, now)
        for i, (c, x0, x1) in enumerate(sm_all):
            arr.markers.append(self._line_marker(i, 'all', _DispLine(c, x0, x1),
                                                 (0.6, 0.4, 1.0, 0.7), 0.08))
        chosen = [(mid, ln) for mid, ln in ((0, left), (1, right)) if ln is not None]
        sm_ch = self.disp_chosen.update([ln for _, ln in chosen], now)
        for (mid, ln), (c, x0, x1) in zip(chosen, sm_ch):
            col = (1.0, 0.0, 1.0, 1.0) if getattr(ln, 'synthesized', False) else (0.0, 1.0, 1.0, 1.0)
            arr.markers.append(self._line_marker(mid, 'chosen', _DispLine(c, x0, x1), col, 0.18))
        self.marker_pub.publish(arr)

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
