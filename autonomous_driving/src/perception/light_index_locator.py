#!/usr/bin/env python3
"""
light_index_locator.py
------------------------
/odom(nav_msgs/Odometry, GPS+IMU를 EKF로 융합한 위치 정보)을 구독해서,
미리 알고 있는 신호등 좌표에 가까워지면 자동으로 /light_index 파라미터를
설정한다. 더 이상 수동으로 'rosparam set /light_index N' 안 해도 됨.

※ MORAI가 UDP로 직접 주는 EgoVehicleStatus.position은 팀에서 위치 정보로
쓰지 않음 (GPS+IMU 기반 EKF 융합 결과인 /odom을 공식 위치 소스로 사용).
localization_node(EKF)가 먼저 켜져 있어야 /odom이 발행됨.

중복 쌍(같은 permit을 가진 신호등 2개, light_index=3)은
Planning 팀의 permit 표(2026-08) 재확인으로 정정됨:
  436.8m(C1256W000016)와 550.6m(C1256W000123)가 permit={GREEN, GREEN_ARROW_LEFT}로
  동일 - 둘 다 light_index=3으로 매핑됨.
  609.9m(C1256W000052)는 permit={GREEN_ARROW_LEFT}만 허용(GREEN 단독은 정지)이라
  서로 다른 신호이므로 독립된 light_index=4.
  (처음엔 550.6m/609.9m가 직선거리 52m로 제일 가까운 쌍이라 같은 교차로로 추측했었으나,
  permit 표 기준으로는 틀린 추측이었음 - 물리적 거리가 아니라 permit 일치 여부가 기준.)

light_index 1~4의 실제 판단 규칙(permit)은 이 파일이 아니라
traffic_light_decision.py에 실측으로 검증된 내용 그대로 사용함.
"""
import csv
import math
import os
import rospy
from nav_msgs.msg import Odometry


def _package_root(start_file):
    """start_file 이 속한 catkin 패키지의 루트. package.xml 을 찾을 때까지 위로 올라간다.

    planning/lib/pkg_paths.py 의 package_root() 와 동일한 방식 - perception/ 은
    planning/ 과 다른 서브트리라 그 모듈을 직접 import 하지 않고 여기 그대로 둔다
    (이 함수 자체는 레이아웃에 안 흔들리는 일반 유틸이라 복붙 비용이 싸다).
    """
    d = os.path.dirname(os.path.abspath(start_file))
    while True:
        if os.path.exists(os.path.join(d, 'package.xml')):
            return d
        parent = os.path.dirname(d)
        if parent == d:
            raise FileNotFoundError(
                'package.xml 을 못 찾았다 (%s 에서 위로 탐색)' % start_file)
        d = parent


def _load_stop_lines():
    """config/stopline_table.csv 에서 (경로위치, 신호등 ID, x, y) 전부를 읽는다.

    planning 쪽 traffic_light_limit.py 와 좌표를 공유한다 - 예전엔 두 파일에 따로
    하드코딩돼 있어 경로가 바뀌면 한쪽만 갱신되는 위험이 있었다 (2026-09-09 정리).
    enforce_stop 열은 여기서는 안 쓴다 - 정지 여부와 무관하게 신호등이 어디 있는지
    (light_index 판별)는 알아야 하기 때문. 정지 여부 필터링은 traffic_light_limit.py 몫.
    """
    csv_path = os.path.join(_package_root(__file__), 'config', 'stopline_table.csv')
    rows = []
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            rows.append((float(row['route_pos_m']), row['tl_id'],
                         float(row['x']), float(row['y'])))
    return rows


# (경로 위치, 신호등 ID, x, y) - config/stopline_table.csv 가 원본
STOP_LINES = _load_stop_lines()

# 정정됨: 550.6m(C1256W000123)와 609.9m(C1256W000052)는 permit이 서로 달라서
# 중복이 아니었음. 실제 중복(같은 permit={GREEN, GREEN_ARROW_LEFT})은
# 436.8m(C1256W000016)와 550.6m(C1256W000123) 쌍임 - 가까운 436.8m(=3번) 하나만
# 인식하면 됨. 609.9m(C1256W000052)는 permit이 다른({GREEN_ARROW_LEFT}만) 독립된
# 4번 신호등.
DUPLICATE_PAIR = ("C1256W000123", "C1256W000016")

# STOP_LINES 순서(경로 위치 오름차순) 기준으로, 중복 쌍을 하나의 light_index로 묶어서
# 1, 2, 3, 4로 매핑. 중복 쌍이 아닌 지점은 순서대로 번호 매김.
def build_light_index_map():
    mapping = {}
    idx = 1
    seen_duplicate = False
    for route_pos, tl_id, x, y in STOP_LINES:
        if tl_id in DUPLICATE_PAIR:
            if not seen_duplicate:
                mapping[tl_id] = idx
                seen_duplicate = True
                dup_idx = idx
                idx += 1
            else:
                mapping[tl_id] = dup_idx
        else:
            mapping[tl_id] = idx
            idx += 1
    return mapping


LIGHT_INDEX_MAP = build_light_index_map()

APPROACH_RADIUS = 20.0   # 이 거리(m) 안으로 들어오면 해당 신호등 구간으로 진입한 것으로 판단
LEAVE_RADIUS = 30.0      # 이 거리보다 멀어지면 그 구간을 벗어난 것으로 판단 (진동 방지용 hysteresis)


class LightIndexLocator:
    def __init__(self):
        self._current_light_index = None
        self._active_tl_id = None
        self.sub = rospy.Subscriber('/odom', Odometry, self._on_odom, queue_size=1)
        rospy.loginfo(f"[light_index_locator] started (odom 기반). light_index 매핑: {LIGHT_INDEX_MAP}")

    def _on_odom(self, msg):
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y

        # 이미 어떤 구간에 진입해 있으면, 그 구간을 벗어났는지만 확인 (hysteresis)
        if self._active_tl_id is not None:
            _, _, sx, sy = next(s for s in STOP_LINES if s[1] == self._active_tl_id)
            dist = math.hypot(x - sx, y - sy)
            if dist > LEAVE_RADIUS:
                self._active_tl_id = None  # 구간 벗어남, 다시 탐색 가능
            return

        # 새로 진입한 구간이 있는지 탐색
        for route_pos, tl_id, sx, sy in STOP_LINES:
            dist = math.hypot(x - sx, y - sy)
            if dist <= APPROACH_RADIUS:
                new_index = LIGHT_INDEX_MAP[tl_id]
                self._active_tl_id = tl_id
                if new_index != self._current_light_index:
                    self._current_light_index = new_index
                    rospy.set_param('/light_index', new_index)
                    rospy.loginfo(f"### 신호등 구간 진입: {tl_id} (경로위치={route_pos}m) "
                                   f"-> light_index={new_index} 자동 설정")
                return


def main():
    rospy.init_node('light_index_locator')
    LightIndexLocator()
    rospy.spin()


if __name__ == '__main__':
    main()
