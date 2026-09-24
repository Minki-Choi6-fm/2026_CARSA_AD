#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""intersection_limit 단위 테스트. ROS 도 시뮬도 없이 돈다 (순수 파이썬).

교차로까지 남은 거리를 서행 상한(m/s)으로 바꾸는 로직만 검증한다. 이 변환이
틀리면 초록불 교차로에 크루즈 속도로 진입하거나, 반대로 불필요하게 서행한다.

next_intersection 은 traffic_light_limit.py 의 next_stop_line 을 그대로 재사용한
것이라 그 폐루프/최근접 탐색 로직 자체는 test_traffic_light_limit.py 가 이미
검증한다. 여기서는 재수출이 깨지지 않았는지만 가볍게 확인하고, 이 모듈 고유의
allowed_speed(정지가 아니라 서행 - min_speed 하한)를 집중적으로 검증한다.

실행:
  rosrun autonomous_driving test_intersection_limit.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lib.intersection_limit import LimitParams, NO_LIMIT, allowed_speed, next_intersection

# config/stopline_table.csv 전부 (traffic_light_limit 과 달리 우회전 전용인
# 550.6m 도 포함 - 신호 색과 무관하게 회전 지오메트리 때문에 서행해야 한다).
INTERSECTIONS = [208.5, 315.9, 436.8, 550.6, 609.9]
LOOP = 2184.2   # path_smooth_closed.csv 전체 길이


def check(name, cond):
    print(('  PASS  ' if cond else '  FAIL  ') + name)
    return cond


def near(a, b, tol=1e-6):
    return abs(a - b) < tol


def main():
    ok = True
    p = LimitParams()

    # --- next_intersection: traffic_light_limit.next_stop_line 재수출 확인 ----
    i, d = next_intersection(200.0, INTERSECTIONS, LOOP)
    ok &= check('바로 앞 교차로를 고른다 (재수출 확인)', i == 0 and near(d, 8.5))

    # --- allowed_speed: 교차로 코앞이면 min_speed (0 이 아니다) ----------------
    ok &= check('교차로 코앞(d=0)이면 min_speed - 정지가 아니다',
                near(allowed_speed(0.0, p), p.min_speed))

    # --- allowed_speed: sqrt(min_speed^2 + 2*a*d) 프로파일 ---------------------
    d = 20.0
    expect = (p.min_speed ** 2 + 2.0 * p.brake_accel * d) ** 0.5
    ok &= check('20m 앞이면 sqrt(min_speed^2 + 2*a*d) 프로파일',
                near(allowed_speed(d, p), expect, 1e-9))

    # --- allowed_speed: 멀면 제한이 커져서 min() 에서 자연히 무시된다 ----------
    far = allowed_speed(58.0, p)
    ok &= check('lookahead 부근이면 크루즈(15.3m/s)보다 커서 무시된다', far > 15.3)

    # --- allowed_speed: 가까울수록 단조 감소, 바닥은 min_speed ------------------
    seq = [allowed_speed(x, p) for x in (60.0, 40.0, 20.0, 10.0, 0.0)]
    ok &= check('가까워질수록 단조 감소', all(a > b for a, b in zip(seq, seq[1:])))
    ok &= check('바닥은 0 이 아니라 min_speed', near(seq[-1], p.min_speed))

    # --- allowed_speed: 이미 지났으면(음수) 제한 없음 --------------------------
    ok &= check('이미 지났으면(음수) 제한 없음 - 통행 중인 교차로에서 세우면 안 된다',
                allowed_speed(-1.0, p) == NO_LIMIT)

    # --- allowed_speed: 감지 범위 밖 / 거리 모름 -------------------------------
    ok &= check('감지 범위 밖이면 제한 없음',
                allowed_speed(p.lookahead + 1.0, p) == NO_LIMIT)
    ok &= check('거리를 모르면(None) 제한 없음',
                allowed_speed(None, p) == NO_LIMIT)

    print('\n' + ('전부 통과' if ok else '실패 있음'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
