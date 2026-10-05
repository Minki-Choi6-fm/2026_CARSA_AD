#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""traffic_light_limit 단위 테스트. ROS 도 시뮬도 없이 돈다 (순수 파이썬).

신호등 판정(문자열)을 허용속도(m/s)로 바꾸는 로직만 검증한다. 이 변환이
틀리면 차가 신호를 무시하거나 엉뚱한 곳에서 선다.

실행:
  rosrun autonomous_driving test_traffic_light_limit.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lib.traffic_light_limit import (
    LimitParams, NO_LIMIT, next_stop_line, allowed_speed,
)

# 실제 코스의 신호등 정지선 5개 (docs/52-stopline_table.txt, 이격 0.00 = 우리 차선)
STOPS = [208.5, 315.9, 436.8, 550.6, 609.9]
LOOP = 2184.2   # path_smooth_closed.csv 전체 길이


def check(name, cond):
    print(('  PASS  ' if cond else '  FAIL  ') + name)
    return cond


def near(a, b, tol=1e-6):
    return abs(a - b) < tol


def main():
    ok = True
    p = LimitParams()

    # --- next_stop_line: 앞에 있는 가장 가까운 정지선 -------------------------
    i, d = next_stop_line(200.0, STOPS, LOOP)
    ok &= check('바로 앞 정지선을 고른다', i == 0 and near(d, 8.5))

    i, d = next_stop_line(0.0, STOPS, LOOP)
    ok &= check('출발점에서는 첫 정지선까지', i == 0 and near(d, 208.5))

    i, d = next_stop_line(209.0, STOPS, LOOP)
    ok &= check('막 지난 정지선은 안 고른다', i == 1 and near(d, 106.9))

    # 폐루프: 마지막 정지선을 지나면 다음 바퀴 첫 정지선을 본다
    i, d = next_stop_line(700.0, STOPS, LOOP)
    ok &= check('마지막을 지나면 다음 바퀴 첫 정지선', i == 0 and near(d, LOOP - 700.0 + 208.5))

    # --- allowed_speed: 통행 허용 ---------------------------------------------
    ok &= check('GO_STRAIGHT 는 제한 없음',
                allowed_speed('GO_STRAIGHT', 10.0, p) == NO_LIMIT)
    ok &= check('TURN_LEFT 도 제한 없음',
                allowed_speed('TURN_LEFT', 10.0, p) == NO_LIMIT)

    # --- allowed_speed: 정지 ---------------------------------------------------
    # 정지선 여유(stop_margin) 안쪽이면 완전 정지
    ok &= check('정지선 코앞이면 0', allowed_speed('STOP', p.stop_margin, p) == 0.0)
    ok &= check('정지선을 지났으면(음수) 0 이 아니라 제한 없음 - 교차로에 서면 안 된다',
                allowed_speed('STOP', -1.0, p) == NO_LIMIT)

    # sqrt(2*a*d) 프로파일
    d = 20.0
    expect = (2.0 * p.brake_accel * (d - p.stop_margin)) ** 0.5
    ok &= check('20m 앞이면 sqrt(2*a*d) 프로파일',
                near(allowed_speed('STOP', d, p), expect, 1e-9))

    ok &= check('WAIT 도 STOP 과 같은 프로파일',
                near(allowed_speed('WAIT', d, p), allowed_speed('STOP', d, p), 1e-9))

    # 멀면 제한이 커져서 min() 에서 자연히 무시된다
    far = allowed_speed('STOP', 200.0, p)
    ok &= check('200m 앞이면 크루즈(15.3m/s)보다 커서 무시된다', far > 15.3)

    # 가까울수록 단조 감소
    seq = [allowed_speed('STOP', x, p) for x in (60.0, 40.0, 20.0, 10.0, 5.0)]
    ok &= check('가까워질수록 단조 감소', all(a > b for a, b in zip(seq, seq[1:])))

    # --- 모르는 판정 -----------------------------------------------------------
    ok &= check('모르는 문자열은 안전하게 정지 취급',
                allowed_speed('WHAT_IS_THIS', 20.0, p) == allowed_speed('STOP', 20.0, p))
    ok &= check('NONE(색 인식 안 됨)은 신호등 없는 것처럼 무시 - 제한 없음',
                allowed_speed('NONE', 20.0, p) == NO_LIMIT)

    # --- 정지선이 너무 멀면 아예 관심 밖 ----------------------------------------
    ok &= check('감지 범위 밖이면 제한 없음',
                allowed_speed('STOP', p.lookahead + 1.0, p) == NO_LIMIT)

    print('\n' + ('전부 통과' if ok else '실패 있음'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
