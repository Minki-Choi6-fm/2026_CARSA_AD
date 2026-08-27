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

중복 쌍(같은 정보를 표시하는 신호등 2개, light_index=4)은
Planning 팀이 정리한 좌표표(경로 위치 기준)로 확정됨:
  550.6m(C1256W000123)와 609.9m(C1256W000052)는 같은 교차로,
  둘 다 light_index=4로 매핑됨. (직선거리 52m로 다른 쌍보다 압도적으로 가까움)

light_index 1~4의 실제 판단 규칙(permit)은 이 파일이 아니라
traffic_light_decision.py에 실측으로 검증된 내용 그대로 사용함.
"""
import math
import rospy
from nav_msgs.msg import Odometry

# (경로 위치, 신호등 ID, x, y) - Planning 팀 좌표표와 동일
STOP_LINES = [
    (208.5, "C1256W000077", -93.97, -255.75),
    (315.9, "C1256W000091", -59.83, -155.39),
    (436.8, "C1256W000016", -60.16, -34.51),
    (550.6, "C1256W000123", -60.88, 79.31),
    (609.9, "C1256W000052", -12.69, 98.93),
]

# 확정됨: 550.6m(C1256W000123)와 609.9m(C1256W000052)가 같은 교차로의 중복 신호등
DUPLICATE_PAIR = ("C1256W000123", "C1256W000052")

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
