# -*- coding: utf-8 -*-
"""교차로 접근 감속 순수 로직. ROS 를 안 쓰는 순수 로직이다 (traffic_light_limit.py 와 같은 이유).

왜 신호등 제약(traffic_light_limit)과 따로 있나
  신호등 제약은 STOP/WAIT 판정일 때만 걸리고 GO_STRAIGHT/TURN_LEFT 면 무제한이다.
  그런데 초록불이어도 교차로는 옆에서 끼어들 수 있고 회전 반경이 좁아, 크루즈
  속도 그대로 진입하면 위험하다. 이 모듈은 신호 색과 무관하게 모든 교차로
  접근 시 서행 상한을 건다. behavior_fsm 이 이 값과 traffic_light 값의 min() 을
  쓰므로, 빨간불이면 신호등 제약이(더 낮으므로) 이기고 초록불이면 이 서행
  상한이 이긴다.

왜 정지가 아니라 서행인가 (min_speed 하한)
  신호등 제약과 달리 여기는 0 까지 내리지 않는다 - 교차로를 통행 중(초록불)
  에도 걸리는 제약이라 완전히 세우면 안 되기 때문. acc_core.hpp 의
  curve_min_speed(헤어핀에서 0 방지)와 같은 이유로 하한을 둔다.

속도 프로파일
  traffic_light_limit 의 sqrt(2*a*d) 는 d=0 에서 속도 0(정지)을 목표로 한다.
  여기는 d=0 에서 min_speed 를 목표로 해야 하므로 sqrt(min_speed^2 + 2*a*d) 를
  쓴다 - 등가속도 운동에서 "속도 min_speed 로 거리 d 를 남기고 도달"하는 식이다.
"""
import math

# next_stop_line 은 "경로위치 s_ego 앞의 가장 가까운 지점까지 남은 거리" 를
# 계산하는 일반 유틸이라 신호등 전용이 아니다 - 그대로 재사용한다.
from lib.traffic_light_limit import NO_LIMIT, next_stop_line  # noqa: F401  (재수출)

next_intersection = next_stop_line


class LimitParams(object):
    def __init__(self,
                 brake_accel=2.0,
                 min_speed=2.0,
                 lookahead=60.0):
        # 감속도 [m/s^2]. acc_planner/traffic_light_limit 과 같은 값을 쓴다 -
        # 같은 차가 같은 이유로 느려지는데 기준이 여럿이면 어느 것도 못 믿는다.
        self.brake_accel = brake_accel

        # 서행 하한 [m/s]. acc_core 의 curve_min_speed 와 같은 개념 - 완전정지 방지.
        self.min_speed = min_speed

        # 이 거리보다 먼 교차로는 아예 보지 않는다 [m]. traffic_light_limit 과
        # 같은 60m 을 기본값으로 쓴다 (brake_accel=2, min_speed=2 면
        # sqrt(4+2*2*57)=15.1 로 크루즈 55km/h=15.3 과 거의 같아, 이보다 멀면
        # 어차피 min() 에서 무시된다).
        self.lookahead = lookahead


def allowed_speed(distance, params):
    """교차로까지 distance[m] 남았을 때 허용되는 최대속도 [m/s]."""
    if distance is None:
        return NO_LIMIT

    # 이미 지났다. 신호등 제약과 달리 여기선 이론상 next_intersection 이 항상
    # 폐루프로 감아 양수를 주지만, 직접 호출하는 테스트/호출자를 위해 방어한다.
    if distance < 0.0:
        return NO_LIMIT

    # 너무 멀다. 어차피 min() 에서 무시된다.
    if distance > params.lookahead:
        return NO_LIMIT

    return math.sqrt(params.min_speed ** 2 + 2.0 * params.brake_accel * distance)
