# -*- coding: utf-8 -*-
"""구간별 속도 제한(고속도로 무제한 / 그 밖 일반 제한). ROS 를 안 쓰는 순수 로직.

배경 (2026-10-01)
  코스는 대부분 일반 제한속도(규정 60km/h)인데, 고속도로 구간(MGeo 링크 A2256W000411 시작
  ~ A2256W000153 끝)만 제한이 없다. 그래서 기본 속도 상한(크루즈/하드캡)은 고속도로 최고속도로
  올려 두고, **고속도로 밖에만** 일반 제한을 건다. behavior_fsm 이 /speed_limit/* 슬롯들의
  min() 을 쓰므로 이 제한도 슬롯 하나("zone")로 넣는다.

일반 제한 (기본 60km/h, 2026-10-01 사용자 결정)
  규정 상한이 60 이다. 다만 예전에 target 60 으로 달리면 실측이 60.1~60.2 로 넘어가 패널티
  (15초 + 3초당 15초)를 받을 수 있어 팀이 55 를 썼다(acc_planner.cpp 주석, 2026-09-06).
  60 을 쓰면 그 오버슈트 여유가 없다. 문제가 되면 default_limit_kph 를 55 로 내리면 된다.

고속도로 끝(톨게이트)에서는 일반 제한으로 "미리" 줄여야 한다. 끝 지점에서 일반 제한 속도가
되도록 sqrt(v_limit^2 + 2*a*d) 상한을 쓴다 - traffic_light_limit.py::allowed_speed 와 같은
방식이라 "이제 감속 시작" 판단이 따로 필요 없다(멀면 값이 커서 무시되고 가까울수록 낮아진다).
"""
import math

# behavior_fsm 의 behavior::kNoLimit 과 같은 값이어야 한다 (docs/51 5절: inf 쓰면 NaN).
NO_LIMIT = 1e6


class ZoneParams(object):
    def __init__(self, default_limit_kph=60.0, brake_accel=2.0):
        self.default_limit_mps = default_limit_kph / 3.6   # 고속도로 밖 일반 제한
        self.brake_accel = brake_accel                     # [m/s^2] 구간 끝 감속에 쓸 감속도


class UnlimitedZone(object):
    """제한이 없는 구간 [s0, s1] (전체경로 누적거리 m)."""
    def __init__(self, s0, s1):
        self.s0, self.s1 = (s0, s1) if s0 <= s1 else (s1, s0)


def zone_limit(s, zones, p):
    """경로위치 s[m] 에서의 허용속도 상한 [m/s].

    ⚠️ 고속도로 안에서 나오는 큰 값(수십 m/s)은 "그 속도로 달린다" 가 아니다. "끝에서 일반 제한
    속도가 되려면 지금 이 속도까지는 괜찮다" 는 감속 상한이라 끝에서 멀면 값이 크다. 실제 속도는
    기본 속도 상한(top_speed_kph)과 다른 제한들 중 제일 낮은 값으로 정해진다.

    s 가 None(위치를 모름)이면 일반 제한을 낸다 - 고속도로 안인지 모를 때 무제한으로 가는 쪽이
    더 위험하다.
    """
    if s is None:
        return p.default_limit_mps

    for z in zones:
        if z.s0 <= s <= z.s1:
            # 구간 안. 끝(z.s1)에서 일반 제한 속도가 되도록 미리 줄이는 상한.
            d_end = z.s1 - s
            v = math.sqrt(p.default_limit_mps ** 2 + 2.0 * p.brake_accel * d_end)
            return min(v, NO_LIMIT)

    return p.default_limit_mps
