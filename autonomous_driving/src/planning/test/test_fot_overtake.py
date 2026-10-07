#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""lib/fot 단위 테스트 (원본 해시, FOT 시간 동기 관문, 추월 판단). ROS 불필요, numpy/scipy 필요.

실행:  python3 test_fot_overtake.py
"""
import hashlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from lib.fot.decision import CHANGE, KEEP, NO_LIMIT, LaneObject, OvertakeDecision  # noqa: E402
from lib.fot.fot import DT, Box, FotPlanner, HighwayLanes, output_path  # noqa: E402
from lib.lane_select import LaneProfileTable  # noqa: E402

W = 3.5
VENDOR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      'lib', 'fot', '_vendor', 'frenet_planner_rev0_static.py')
SHA256 = '47d0d3d489293cbecca0fb13b78946dac286d268a76f9a6b867ed0573c8a203d'


def check(name, cond):
    print(('  PASS  ' if cond else '  FAIL  ') + name)
    return bool(cond)


def lanes_of(table, length=3000.0):
    """table: lane -> (끝 s, 오프셋). 전역경로 = x 축."""
    prof = LaneProfileTable()
    prof.curves = {l: ([0.0, end], [off, off]) for l, (end, off) in table.items()}
    xs = np.arange(0.0, length, 0.5)
    return HighwayLanes(xs, np.zeros_like(xs), prof)


def car(x0, d, v, length=4.6, width=1.9):
    t = np.arange(32) * DT
    return Box(x0 + v * t, np.full_like(t, d), np.zeros_like(t), length, width)


def test_fot():
    ok = True
    L = lanes_of({1: (3000.0, 2 * W), 2: (3000.0, W), 3: (3000.0, 0.0)})
    ref3, ref2 = L.centerline(3, 0.0, 1000.0), L.centerline(2, 0.0, 1000.0)
    ego, ego20 = (100.0, 0.0, 0.0, 22.0), (100.0, 0.0, 0.0, 20.0)

    def plan(e, ref, boxes, v, key):
        return FotPlanner().plan(0.0, e, ref, boxes, v, key)

    xy, _, _ = plan(ego, ref3, [], 22.0, 3)
    ok &= check('빈 도로: 차로 유지, 중앙 0.4 m 안', xy is not None and np.max(np.abs(xy[1])) < 0.4)
    xy, _, _ = plan(ego, ref2, [], 22.0, 2)
    ok &= check('빈 도로: 왼쪽 차로로 변경, 끝 = 3.5 +-0.4', xy is not None and abs(xy[1][-1] - W) < 0.4)
    ok &= check('같은 차로 앞차가 같은 속도로 멀어짐: 유지 가능', plan(ego, ref3, [car(125, 0, 22)], 22, 3)[0] is not None)
    ok &= check('(원본 관문처럼 그 차가 서 있다고 보면 막힌다)', plan(ego, ref3, [car(125, 0, 0)], 22, 3)[0] is None)
    xy, _, rej = plan(ego20, ref2, [car(75, W, 26)], 20, 2)
    ok &= check('rear_left: 왼쪽 25 m 뒤 26 m/s -> 변경 거절 (seoyoung 실험 충돌 장면)',
                xy is None and rej.get('collision'))
    ok &= check('(원본 관문처럼 서 있다고 보면 허락 = 충돌 원인)', plan(ego20, ref2, [car(75, W, 0)], 20, 2)[0] is not None)
    ok &= check('옆 차로 바로 옆 같은 속도 -> 그 차로 못 감', plan(ego, ref2, [car(102, W, 22)], 22, 2)[0] is None)
    ok &= check('  지금 차로 유지는 됨', plan(ego, ref3, [car(102, W, 22)], 22, 3)[0] is not None)
    cone = car(140, 0, 0, 1.0, 1.0)
    ok &= check('콘이 차로를 막음: 유지 불가, 왼쪽으로는 피함',
                plan(ego, ref3, [cone], 22, 3)[0] is None and plan(ego, ref2, [cone], 22, 2)[0] is not None)
    xy, _, _ = plan(ego, ref2, [], 22.0, 2)
    px, py = output_path(ref2, ego, xy)
    ok &= check('출력 경로: 0.5 m 간격, 자차 뒤에서 시작, 앞으로 >= 160 m (22 m/s x 8 s)',
                np.max(np.hypot(np.diff(px), np.diff(py))) <= 0.5 + 1e-6 and px[0] < 100.0 and px[-1] - 100.0 >= 160.0)
    return ok


def test_decision():
    ok = True
    three = {1: (5000.0, 2 * W), 2: (5000.0, W), 3: (5000.0, 0.0)}

    def run(table, s, d, v, objs, dec=None, now=0.0):
        dec = dec or OvertakeDecision(_StraightLanes(table))
        return dec, dec.update(now, s, d, v, objs)

    def veh(s, d, v, known=True):
        return LaneObject(s, d, v, speed_known=known)

    _, r = run(three, 1000, W, 25, [])
    ok &= check('빈 도로: 유지, 순항 = v_des, 상한 없음', r.state == KEEP and abs(r.v_cruise - 27.8) < 1e-9 and r.deadline_limit == NO_LIMIT)
    _, r = run(three, 1000, W, 25, [veh(1040, W, 15)])
    ok &= check('느린 앞차 + 양옆 빔: 추월, 순항은 목표 차로 기준', r.state == CHANGE and r.v_cruise > 20)
    _, r = run(three, 1000, W, 25, [veh(1040, W, 15), veh(1050, 2 * W, 16)])
    ok &= check('왼쪽도 느림 -> 오른쪽 추월', r.state == CHANGE and r.target_lane == 3)
    _, r = run(three, 1000, W, 25, [veh(1040, W, 15), veh(975, 0, 33)])
    ok &= check('오른쪽 뒤 빠른 차 -> 왼쪽', r.state == CHANGE and r.target_lane == 1)
    _, r = run(three, 1000, W, 25, [veh(1040, W, 15), veh(975, 0, 33), veh(1003, 2 * W, 25)])
    ok &= check('양쪽 위험 -> 유지, 순항이 앞차 쪽으로', r.state == KEEP and r.v_cruise < 20)
    _, r = run(three, 1000, W, 25, [veh(1040, W, 15), veh(990, 0, 0, False), veh(1003, 2 * W, 25)])
    ok &= check('속도 모르는 물체 옆 -> 안 감', r.state == KEEP)
    _, r = run(three, 1000, W, 27, [veh(1100, W, 27)])
    ok &= check('이득 작음 -> 유지', r.state == KEEP)
    dec, r = run(three, 1000, W, 25, [veh(1040, W, 15), veh(1050, 2 * W, 16)])
    _, r = run(three, 1012, W - 0.5, 25, [veh(1047, W, 15), veh(990, 0, 34)], dec, 0.5)
    ok &= check('변경 초반(0.5 m)에 뒤차 등장 -> 원래 차로로', r.state == KEEP and r.target_lane == 2 and 'abort' in r.reason)
    dec, r = run(three, 1000, W, 25, [veh(1040, W, 15), veh(1050, 2 * W, 16)])
    _, r = run(three, 1050, 1.0, 25, [veh(1070, W, 15), veh(1020, 0, 34)], dec, 2.0)
    ok &= check('2.5 m 넘어간 뒤면 계속 간다', r.state == CHANGE and r.target_lane == 3)
    _, r = run(three, 1075, 0.0, 25, [veh(1085, 0, 15)], dec, 3.0)
    ok &= check('변경 완료 -> 쉬는 시간 동안 다시 안 바꿈', r.state == KEEP and r.cur_lane == 3)
    merge = {2: (3000.0, 2 * W), 3: (3000.0, W), 4: (1300.0, 0.0)}
    _, r = run(merge, 1000, 0.0, 25, [])
    ok &= check('4차로 끝까지 300 m: 유지 + 마감 상한', r.state == KEEP and r.deadline_limit < NO_LIMIT)
    _, r = run(merge, 1150, 0.0, 25, [])
    ok &= check('150 m: 이득 없어도 3차로로', r.state == CHANGE and r.target_lane == 3)
    _, r = run(merge, 1250, 0.0, 20, [veh(1250, W, 20)])
    ok &= check('3차로 막힘 -> 유지, 상한 sqrt(2*4.5*47)=20.6',
                r.state == KEEP and abs(r.deadline_limit - 20.57) < 0.05)
    funnel = {1: (1600.0, 2 * W), 2: (1597.0, W), 3: (1602.0, 0.0)}
    _, r = run(funnel, 1520, W, 25, [veh(1560, W, 15)])
    ok &= check('깔때기 80 m 전: 새 변경 금지, 상한 없음', r.state == KEEP and r.deadline_limit == NO_LIMIT)
    _, r = run(funnel, 1300, W, 25, [veh(1340, W, 15)])
    ok &= check('깔때기 300 m 전: 추월 가능', r.state == CHANGE)
    _, r = run({2: (3000.0, 2.0), 3: (3000.0, 0.0)}, 1000, 0, 25, [veh(1040, 0, 15)])
    ok &= check('합쳐지는 중인 두 차로(간격 2 m): 안 바꿈', r.state == KEEP)
    return ok


class _StraightLanes(object):
    def __init__(self, t):
        self.t = t

    def lanes(self):
        return sorted(self.t)

    def has(self, lane, s):
        return lane in self.t and 0.0 <= s <= self.t[lane][0]

    def offset(self, lane, s):
        return self.t[lane][1]

    def end_s(self, lane):
        return self.t[lane][0]


def main():
    with open(VENDOR, 'rb') as f:
        ok = check('원본 FOT 파일 그대로 (sha256)', hashlib.sha256(f.read()).hexdigest() == SHA256)
    print('[FOT]')
    ok &= test_fot()
    print('[추월 판단]')
    ok &= test_decision()
    print('ALL PASS' if ok else 'SOME FAILED')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
