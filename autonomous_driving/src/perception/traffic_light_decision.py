#!/usr/bin/env python3
"""
traffic_light_decision.py
--------------------------
/traffic_light_active 를 구독해서, 지금 테스트 중인 신호등 번호(1~4)에 맞는
규칙으로 "차가 어떻게 행동해야 하는지"를 판단하고 로그로 남긴다.
아직 실제 차량을 제어하지는 않고, 판단 결과만 기록/발행한다.

신호등별 규칙 (Planning 팀 permit 표 기준, 2026-08 최종 확정)
  1, 2번: permit={GREEN}. GREEN이면 GO_STRAIGHT, 아니면 STOP
  3번   : permit={GREEN, GREEN_ARROW_LEFT}. 원이든 화살표든 초록 계열이면 그대로
          GO_STRAIGHT (화살표 유무 신경 안 씀). RED/YELLOW -> STOP
  4번   : permit={GREEN_ARROW_LEFT}만 허용, GREEN 단독은 정지 유지(Planning 명시).
          화살표(GREEN_ARROW_LEFT) 있으면 -> TURN_LEFT (빨간불과 동시 가능)
          GREEN(원)만 켜짐 -> WAIT (좌회전 지점인데 직진 신호라 대기)
          RED/YELLOW -> STOP

  ※ 이전에 신호등 물리적 개수(1개/2개)로 3번·4번을 추정해서 한 번 스왑했었으나,
  Planning의 상세 permit 표(2026-08)로 재확인한 결과 원래(스왑 전) 규칙이 맞았음.
  물리적으로 신호등이 몇 개 보이는지는 이 판단과 무관 - permit 표가 기준.

light_index_locator.py가 좌표 기반으로 자동 설정해주므로, 이제 수동으로
'rosparam set /light_index N' 안 해도 됨 (직접 테스트 시에는 여전히 사용 가능).

발행:
  /traffic_light_decision  (std_msgs/String) - "STOP" / "GO_STRAIGHT" / "TURN_LEFT" / "WAIT" / "NONE"
  ("NONE" = 색이 하나도 안 잡힘. 신호등이 없는 것처럼 무시한다 - lib/traffic_light_limit.py
   의 GO_DECISIONS 에 포함되어 있어 속도 제한이 걸리지 않는다.)
"""
import rospy
from std_msgs.msg import String

# True: 매 프레임마다 로그 (실시간으로 다 보임, 로그 많이 쌓임)
# False: 판단이 바뀔 때만 로그 (깔끔하지만 반응이 느려 보일 수 있음)
LOG_EVERY_FRAME = True


class TrafficLightDecision:
    def __init__(self):
        self.decision_pub = rospy.Publisher('/traffic_light_decision', String, queue_size=1)
        self.sub = rospy.Subscriber('/traffic_light_active', String, self._on_active, queue_size=1)
        self._last_logged = None  # (light_index, decision) 중복 로그 방지용
        rospy.loginfo("[traffic_light_decision] started. "
                       "테스트할 신호등 번호는 'rosparam set /light_index N' 으로 바꿔주세요 (기본값 1)")

    def _on_active(self, msg):
        light_index = rospy.get_param('/light_index', 1)
        active = set(msg.data.split(',')) if msg.data and msg.data != "NONE" else set()

        decision = self._decide(light_index, active)

        key = (light_index, decision)
        if LOG_EVERY_FRAME or key != self._last_logged:
            rospy.loginfo(f"[light_index={light_index}] active={sorted(active) or ['NONE']} "
                           f"-> DECISION: {decision}")
            self._last_logged = key

        self.decision_pub.publish(String(data=decision))

    @staticmethod
    def _decide(light_index, active):
        # 색이 하나도 안 잡히면(NONE) 신호등 자체가 없는 것처럼 무시한다.
        # light_index 가 뭐든 상관없이 여기서 먼저 끊는다.
        if not active:
            return "NONE"

        if light_index in (1, 2):
            return "GO_STRAIGHT" if "GREEN" in active else "STOP"

        elif light_index == 3:
            # permit={GREEN, GREEN_ARROW_LEFT} - 원이든 화살표든 초록 계열이면 직진 허용
            if "RED" in active:
                return "STOP"
            if "YELLOW" in active:
                return "STOP"
            if "GREEN" in active or "GREEN_ARROW_LEFT" in active:
                return "GO_STRAIGHT"
            return "STOP"  # 아무것도 인식 안 되면 안전하게 정지

        elif light_index == 4:
            # permit={GREEN_ARROW_LEFT}만 허용. 화살표(좌회전 허용)는 빨간불과
            # 동시에 켜질 수 있는 정상 상태이므로 그것부터 우선 확인.
            if "GREEN_ARROW_LEFT" in active:
                return "TURN_LEFT"
            if "RED" in active:
                return "STOP"
            if "YELLOW" in active:
                return "STOP"
            if "GREEN" in active:
                return "WAIT"  # GREEN 단독은 정지 유지(Planning 명시) - 좌회전 지점인데 직진 신호라 대기
            return "STOP"

        else:
            rospy.logwarn_throttle(5, f"알 수 없는 light_index={light_index}, 안전하게 STOP 처리")
            return "STOP"


def main():
    rospy.init_node('traffic_light_decision')
    TrafficLightDecision()
    rospy.spin()


if __name__ == '__main__':
    main()
