#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""roundabout_yield 순수 로직 테스트 (roscore 불필요).  python3 test_roundabout_yield.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lib.roundabout_yield import (Npc, Polyline, RoundaboutParams, evaluate,
                                  stop_limit, time_to_travel)


def check(name, cond):
    print('  %s  %s' % ('PASS' if cond else 'FAIL', name))
    return bool(cond)


def main():
    ok = True
    p = RoundaboutParams()
    # 링 접근선: x=-60 -> 0 (합류점 (0,0)), +x 방향으로 흐른다.
    ring = Polyline([(-60.0 + i * 2.0, 0.0) for i in range(31)])
    merge = (0.0, 0.0)
    # 우리: 합류점까지 20m, 정지 상태.
    D = 20.0

    ok &= check('Polyline 길이/투영', abs(ring.length - 60.0) < 1e-9 and
                abs(ring.project(-30.0, 1.0)[0] - 30.0) < 1e-9)
    ok &= check('time_to_travel: 정지에서 출발이 더 오래 걸린다',
                time_to_travel(20.0, 0.0, p) > time_to_travel(20.0, 5.0, p))

    o, why = evaluate(D, 0.0, merge, [ring], [], p)
    ok &= check('차 없음 -> 진입', o)

    o, why = evaluate(D, 0.0, merge, [ring], [Npc(-15.0, 0.0, 6.0, 0.0)], p)
    ok &= check('링 차가 15m 앞에서 6m/s 로 접근 -> 대기 (%s)' % why, not o)

    o, why = evaluate(D, 0.0, merge, [ring], [Npc(-50.0, 0.0, 5.0, 0.0)], p)
    ok &= check('링 차가 50m 밖(10초)이면 우리가 먼저 지나간다 -> 진입 (%s)' % why, o)

    o, why = evaluate(D, 0.0, merge, [ring], [Npc(4.0, 0.0, 6.0, 0.0)], p)
    ok &= check('상대가 이미 합류점을 지나갔다 -> 진입 (%s)' % why, o)

    # 상대가 지나간 뒤 도착: 상대가 5m 앞에서 6m/s(곧 통과), 우리는 멀다
    o, why = evaluate(60.0, 0.0, merge, [ring], [Npc(-5.0, 0.0, 6.0, 0.0)], p)
    ok &= check('우리가 멀어서 상대가 먼저 지나간다 -> 진입 (%s)' % why, o)

    o, why = evaluate(D, 0.0, merge, [ring], [Npc(-4.0, 0.0, 0.0, 0.0)], p)
    ok &= check('정지한 차가 합류점 4m 앞 -> 대기 (%s)' % why, not o)

    o, why = evaluate(D, 0.0, merge, [ring], [Npc(-30.0, 0.0, 0.0, 0.0)], p)
    ok &= check('정지한 차가 30m 밖 -> 무시 (%s)' % why, o)

    o, why = evaluate(D, 0.0, merge, [ring], [Npc(-15.0, 0.0, -6.0, 0.0)], p)
    ok &= check('반대 방향으로 가는 차는 무시 (%s)' % why, o)

    o, why = evaluate(D, 0.0, merge, [ring], [Npc(-15.0, 10.0, 6.0, 0.0)], p)
    ok &= check('링에서 10m 떨어진 차(다른 도로)는 링 흐름으로 안 본다 (%s)' % why, o)

    o, why = evaluate(D, 0.0, merge, [ring], [Npc(1.0, 3.0, 0.0, 0.0)], p)
    ok &= check('링 밖이지만 합류점 3m 안에 있는 차 -> 대기 (%s)' % why, not o)

    # 이미 달리고 있으면 더 빨리 도착 -> 같은 상대에도 통과 가능
    npc = [Npc(-30.0, 0.0, 6.0, 0.0)]
    o_stop, _ = evaluate(D, 0.0, merge, [ring], npc, p)
    o_run, _ = evaluate(D, 10.0, merge, [ring], npc, p)
    ok &= check('같은 상대: 정지에서는 대기, 10m/s 로 달리면 먼저 통과', (not o_stop) and o_run)

    ok &= check('stop_limit: 멀수록 크다', stop_limit(40.0, p) > stop_limit(10.0, p) > 0.0)
    ok &= check('stop_limit: 정지선 앞 margin 이내면 0', stop_limit(0.5, p) == 0.0)

    print('\n전부 통과' if ok else '\n실패 있음')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
