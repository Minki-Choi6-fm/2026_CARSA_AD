# -*- coding: utf-8 -*-
"""신호등 판정(문자열) -> 허용속도(m/s) 변환. ROS 를 안 쓰는 순수 로직이다.

왜 이 변환이 필요한가
  인지 쪽 traffic_light_decision 은 "STOP" / "GO_STRAIGHT" / "TURN_LEFT" /
  "WAIT" 라는 **행동 이름**을 낸다. 그런데 planning 의 behavior_fsm 은
  /speed_limit/* 슬롯에 들어온 **허용속도(m/s)** 들의 min() 을 쓴다
  (docs/22, docs/51 의 속도 제약 토픽 규약). 그 사이가 비어 있어서 지금까지
  신호등 인지가 차를 세우지 못했다.

왜 sqrt(2*a*d) 인가
  "이제 감속을 시작해야 한다" 를 따로 판단하지 않기 위해서다. 남은 거리에서
  정지 가능한 속도를 그대로 상한으로 내면, 멀 때는 값이 커서 behavior_fsm 의
  min() 에서 자연히 무시되고 가까워질수록 저절로 낮아진다. acc_planner 의
  곡률 감속(curvatureSpeedLimit)이 쓰는 것과 같은 꼴이다.

⚠️ 정지선을 이미 지났으면 제한을 걸지 않는다.
  교차로 한복판에서 서는 것이 신호 위반보다 위험하다. 노랑에서 이미 진입한
  경우가 여기 해당한다(딜레마 존).
"""
import math

# behavior_fsm 의 behavior::kNoLimit 과 같은 값이어야 한다.
# 무한대를 쓰면 min() 뒤 계산에서 NaN 이 생긴다 (docs/51 5절).
NO_LIMIT = 1e6

# 통행이 허용되는 판정. 이 목록에 없는 문자열은 전부 정지로 친다
# (모르는 값을 만났을 때 가는 쪽으로 붙으면 안 된다).
# 'NONE' 은 "알 수 없는 판정"이 아니라 "색이 하나도 안 잡힘"이라는 명시적 신호라서
# 예외로 여기 포함한다 - 신호등이 없는 것처럼 무시(제한 없음)한다.
GO_DECISIONS = ('GO_STRAIGHT', 'TURN_LEFT', 'NONE')


class LimitParams(object):
    def __init__(self,
                 brake_accel=2.0,
                 stop_margin=3.0,
                 lookahead=60.0):
        # 감속도 [m/s^2]. acc_planner 의 brake_accel 과 같은 값을 쓴다 -
        # 같은 차가 같은 이유로 서는데 기준이 둘이면 어느 쪽도 못 믿는다.
        self.brake_accel = brake_accel

        # 정지선 앞 여유 [m]. 차 앞부분과 위치추정 종방향 오차(실측 +0.31m)를
        # 합쳐 잡았다. 이 값만큼 앞에서 속도가 0 이 된다.
        self.stop_margin = stop_margin

        # 이 거리보다 먼 정지선은 아예 보지 않는다 [m].
        # 60m 에서 sqrt(2*2*57) = 15.1 m/s 라 크루즈(15.3)와 거의 같다.
        # 즉 이보다 멀면 어차피 min() 에서 무시되므로 계산할 이유가 없다.
        self.lookahead = lookahead


def next_stop_line(s_ego, stop_s, loop_length):
    """자차 경로위치 s_ego 앞의 가장 가까운 정지선.

    반환 (인덱스, 남은거리[m]). 경로가 폐루프라 마지막 정지선을 지나면
    다음 바퀴의 첫 정지선을 본다. stop_s 가 비어 있으면 (None, None).
    """
    if not stop_s:
        return None, None

    best_i, best_d = None, None
    for i, s in enumerate(stop_s):
        d = s - s_ego
        if d < 0.0:
            d += loop_length          # 다음 바퀴
        if best_d is None or d < best_d:
            best_i, best_d = i, d
    return best_i, best_d


def allowed_speed(decision, distance, params):
    """정지선까지 distance[m] 남았을 때 허용되는 최대속도 [m/s]."""
    if decision in GO_DECISIONS:
        return NO_LIMIT

    if distance is None:
        return NO_LIMIT

    # 이미 지났다. 교차로 안에서 세우면 안 된다.
    if distance < 0.0:
        return NO_LIMIT

    # 너무 멀다. 어차피 min() 에서 무시된다.
    if distance > params.lookahead:
        return NO_LIMIT

    d = distance - params.stop_margin
    if d <= 0.0:
        return 0.0
    return math.sqrt(2.0 * params.brake_accel * d)
