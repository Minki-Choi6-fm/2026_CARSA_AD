#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""speed_zone 단위 테스트. ROS 도 시뮬도 없이 돈다 (순수 파이썬).

실행:  python3 test_speed_zone.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lib.speed_zone import NO_LIMIT, UnlimitedZone, ZoneParams, zone_limit


def check(name, cond):
    print(('  PASS  ' if cond else '  FAIL  ') + name)
    return cond


def main():
    ok = True
    p = ZoneParams(default_limit_kph=55.0, brake_accel=2.0)
    v_gen = 55.0 / 3.6
    hw = [UnlimitedZone(1119.0, 1737.0)]
    top = 100.0 / 3.6

    ok &= check('고속도로 밖은 일반 제한(55km/h)', abs(zone_limit(500.0, hw, p) - v_gen) < 1e-9)
    ok &= check('고속도로 시작 직전도 일반 제한', abs(zone_limit(1118.0, hw, p) - v_gen) < 1e-9)
    ok &= check('고속도로 시작 직후 제한이 최고속도(100km/h)보다 훨씬 크다 = 무제한',
                zone_limit(1120.0, hw, p) > top * 1.5)
    ok &= check('고속도로 한복판(끝에서 337m)도 100km/h 를 안 누른다 = 사실상 무제한',
                zone_limit(1400.0, hw, p) > top)
    ok &= check('고속도로 밖(끝 뒤)은 다시 일반 제한', abs(zone_limit(1800.0, hw, p) - v_gen) < 1e-9)

    # 끝에서 일반 제한 속도가 되도록 미리 감속
    ok &= check('끝 지점에서는 정확히 일반 제한 속도', abs(zone_limit(1737.0, hw, p) - v_gen) < 1e-9)
    seq = [zone_limit(1737.0 - d, hw, p) for d in (400.0, 200.0, 100.0, 50.0, 20.0, 5.0)]
    ok &= check('끝에 가까워질수록 단조 감소', all(a > b for a, b in zip(seq, seq[1:])))

    # 100km/h 에서 55km/h 로 줄이는 데 필요한 거리(약 (27.8^2-15.3^2)/(2*2)=134m) 안에서는 제한이 100 밑
    d_need = (top ** 2 - v_gen ** 2) / (2.0 * p.brake_accel)
    ok &= check('감속 시작 거리(%.0fm) 밖에서는 100km/h 를 안 누른다' % d_need,
                zone_limit(1737.0 - d_need - 5.0, hw, p) >= top)
    ok &= check('감속 시작 거리 안쪽에서는 100km/h 보다 낮게 누른다',
                zone_limit(1737.0 - d_need + 20.0, hw, p) < top)

    ok &= check('위치를 모르면(None) 일반 제한 - 무제한으로 가면 안 된다',
                abs(zone_limit(None, hw, p) - v_gen) < 1e-9)
    ok &= check('구간이 없으면 항상 일반 제한', abs(zone_limit(1400.0, [], p) - v_gen) < 1e-9)
    ok &= check('무한대를 쓰지 않는다(NaN 방지)', zone_limit(1120.0, hw, p) <= NO_LIMIT)

    ok &= check('기본 일반 제한은 60km/h', abs(ZoneParams().default_limit_mps - 60.0 / 3.6) < 1e-9)
    ok &= check('고속도로 밖 기본값으로 60', abs(zone_limit(500.0, hw, ZoneParams()) - 60.0 / 3.6) < 1e-9)

    print('\n' + ('전부 통과' if ok else '실패 있음'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
