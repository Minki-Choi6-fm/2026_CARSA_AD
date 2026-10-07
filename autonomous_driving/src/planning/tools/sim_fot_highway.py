#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""오프라인 폐루프 시뮬: 실제 고속도로 지도(map/lane_table.csv + lane_profile.csv) 위에서 FOT 추월과
"추월 끔"(차로 유지 + 앞차 추종)을 비교한다. ROS 불필요. 판단/FOT 는 노드와 같은 lib/fot/fot.py::HighwayPlanner.

믿으면 안 되는 것: 자차는 낸 경로를 오차 없이 따라가고 속도는 IDM(ACC 흉내)이다. NPC 는 자기 차로를 IDM 으로
달리고 차로를 안 바꾼다. 인지/위치추정 오차, MORAI 동역학이 없어서 실제 여유는 여기보다 작다.
FOT 실패 시에는 lattice 대신 지금 차로 중앙선을 따라간다.

  python3 sim_fot_highway.py                # 정해진 시나리오
  python3 sim_fot_highway.py --random 30    # 무작위 교통
"""
import argparse
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from lib.fot.decision import DecisionParams  # noqa: E402
from lib.fot.fot import HighwayLanes, HighwayPlanner, Obj, load_fot  # noqa: E402
from lib.pkg_paths import package_root  # noqa: E402

DT, LEN, WID, S_END = 0.05, 4.6, 1.9, 1600.0


def idm(v, v0, gap, dv, a=2.0, b=3.0, T=1.0, s0=5.0):
    if gap is None:
        return a * (1.0 - (v / max(v0, 0.1)) ** 4)
    s_star = s0 + max(0.0, v * T + v * dv / (2.0 * math.sqrt(a * b)))
    return a * (1.0 - (v / max(v0, 0.1)) ** 4 - (s_star / max(gap, 0.1)) ** 2)


def run(L, lane0, s0, v0, npcs, overtake=True, v_des=27.8, t_max=60.0):
    """npcs: [[차로, s, v, v_des]] (바뀐다). -> 결과 dict."""
    fot = load_fot()
    dp = DecisionParams(v_des=v_des, change_gain=2.0 if overtake else 1e9)   # 끔 = 끝나는 차로에서만 나간다
    hp = HighwayPlanner(L, dp)
    x, y = L.to_xy(s0, L.offset(lane0, s0))
    yaw, v, path, limit, s = L.heading(s0), v0, None, 1e6, s0
    r = dict(collide=0, clear=1e9, change=0, fail=0, yld=0)
    k = 0
    while k * DT < t_max and s < S_END:
        pose = [(L.to_xy(n[1], L.offset(n[0], n[1])), L.heading(n[1])) for n in npcs]
        if k % 2 == 0:                                    # 계획 10 Hz
            objs = [Obj(p[0], p[1], h, n[2] * math.cos(h), n[2] * math.sin(h), LEN, WID, 'vehicle')
                    for n, (p, h) in zip(npcs, pose)]
            out = hp.step(k * DT, (x, y, yaw, v), objs)
            limit, s = out.limit, out.s
            r['change'] += out.dec.reason.startswith(('overtake', 'lane '))
            r['fail'] += out.status == 'fail'
            r['yld'] += out.status == 'yield'
            if out.path is None:
                ref = L.centerline(hp.decider.cur, s - 5.0, s + 150.0)
                path = (ref.p[:, 0], ref.p[:, 1])
            else:
                path = out.path
        px, py = path
        gap, v_lead = None, 0.0                           # 경로 통로 안 앞차 (ACC 흉내)
        for n, (p, h) in zip(npcs, pose):
            ahead = (p[0] - x) * math.cos(yaw) + (p[1] - y) * math.sin(yaw)
            if ahead > 0 and np.min(np.hypot(px - p[0], py - p[1])) < WID + 0.2:
                g = math.hypot(p[0] - x, p[1] - y) - LEN
                if gap is None or g < gap:
                    gap, v_lead = g, n[2]
        a = idm(v, min(v_des, limit), gap, v - v_lead)
        if v > limit:
            a = min(a, -6.0)
        v = max(0.0, v + max(-7.0, min(3.0, a)) * DT)
        cum = np.r_[0.0, np.cumsum(np.hypot(np.diff(px), np.diff(py)))]
        q = cum[int(np.argmin(np.hypot(px - x, py - y)))] + v * DT
        x, y = np.interp(q, cum, px), np.interp(q, cum, py)
        j = min(int(np.searchsorted(cum, q)), len(px) - 1)
        yaw = math.atan2(py[j] - py[j - 1], px[j] - px[j - 1]) if j > 0 else yaw
        s_e, d_e = L.project(x, y, s)
        for n in npcs:                                    # NPC: 자기 차로 IDM (자차가 그 차로면 자차도 앞차)
            ahead = [(m[1] - n[1] - LEN, m[2]) for m in npcs if m is not n and m[0] == n[0] and m[1] > n[1]]
            if s_e > n[1] and abs(d_e - L.offset(n[0], s_e)) < WID + 0.3:
                ahead.append((s_e - n[1] - LEN, v))
            g, vl = min(ahead) if ahead else (None, 0.0)
            n[2] = max(0.0, n[2] + max(-7.0, min(2.0, idm(n[2], n[3], g, n[2] - vl))) * DT)
            n[1] += n[2] * DT
        ego_c = fot.get_box_corners((x, y), yaw, (4.635, 1.892))
        for p, h in pose:
            if math.hypot(p[0] - x, p[1] - y) < 12.0:
                c = fot.get_box_corners(p, h, (LEN, WID))
                hit = fot.check_obb_collision(ego_c, c)
                r['collide'] += hit
                r['clear'] = min(r['clear'], 0.0 if hit else fot.get_obb_min_distance(ego_c, c))
        k += 1
    r.update(time=k * DT, done=s >= S_END)
    return r


def fmt(r):
    return '%5.1f s%s | 충돌 %d | 최소여유 %s | 변경 %d 양보 %d 실패 %d' % (
        r['time'], '' if r['done'] else '(미완)', r['collide'],
        '%.2f m' % r['clear'] if r['clear'] < 1e8 else '-', r['change'], r['yld'], r['fail'])


SCENARIOS = [  # (이름, 자차 차로, s, v, NPC [차로, s, v])  고속도로 진입 ~1119, 4차로 끝 1292, 깔때기 ~1600
    ('느린 앞차 (진입 직후 4->3 + 추월)', 4, 1125.0, 22.0, [[3, 1200.0, 16.0], [1, 1150.0, 24.0]]),
    ('오른쪽 추월 (2차로·1차로 느림)', 2, 1300.0, 22.0, [[2, 1335.0, 15.0], [1, 1345.0, 16.0]]),
    ('왼쪽 뒤 빠른 차 + 오른쪽 옆 차', 2, 1180.0, 20.0, [[2, 1220.0, 14.0], [1, 1145.0, 30.0], [3, 1183.0, 20.0]]),
    ('양옆 막힘 (추월하면 안 됨)', 2, 1300.0, 20.0, [[2, 1335.0, 15.0], [1, 1300.0, 15.0], [3, 1298.0, 15.0]]),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--random', type=int, default=0)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    root = package_root(__file__)
    L = HighwayLanes.from_files(os.path.join(root, 'map', 'lane_table.csv'), os.path.join(root, 'map', 'lane_profile.csv'))
    cases = [(n, l, s, v, [p + [p[2]] for p in npc]) for n, l, s, v, npc in SCENARIOS]
    if a.random:
        rng = random.Random(a.seed)
        cases = []
        for i in range(a.random):
            npc, want = [], rng.randint(5, 9)
            while len(npc) < want:
                p = [rng.choice((1, 2, 3)), rng.uniform(1150.0, 1500.0), rng.uniform(12.0, 26.0)]
                if all(m[0] != p[0] or abs(m[1] - p[1]) > 25.0 for m in npc):
                    npc.append(p + [p[2]])
            cases.append(('#%02d' % i, 4, 1125.0, rng.uniform(18.0, 24.0), npc))
    res = []
    for name, lane, s, v, npc in cases:
        on = run(L, lane, s, v, [list(p) for p in npc], True)
        off = run(L, lane, s, v, [list(p) for p in npc], False)
        res.append((on, off))
        print('[%s]\n  추월 켬 %s\n  추월 끔 %s' % (name, fmt(on), fmt(off)))
    for i, name in ((0, '추월 켬'), (1, '추월 끔')):
        rs = [x[i] for x in res]
        print('%s: 완주 %d/%d, 평균 %.2f s, 충돌 판 %d, 최소여유 %.2f m' % (
            name, sum(r['done'] for r in rs), len(rs), np.mean([r['time'] for r in rs]),
            sum(r['collide'] > 0 for r in rs), min(r['clear'] for r in rs)))
    gain = [off['time'] - on['time'] for on, off in res]
    print('줄어든 시간: 평균 %.2f s, 최대 %.2f s, 최소 %.2f s' % (np.mean(gain), max(gain), min(gain)))


if __name__ == '__main__':
    main()
