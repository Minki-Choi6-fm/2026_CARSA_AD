#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""build_lane_profile : 차로별 실측 주행 CSV 를 "경로위치(s)별 차로 오프셋" 표로 가공한다.

  map/lane_survey/4차로.csv, 3차로.csv, 2차로.csv, 1차로.csv, 버스전용경계.csv
      (lane_survey.py 로 직접 몰면서 찍은 /odom 좌표)
  map/lane_table.csv   (전역경로 좌표 - lattice_planner 가 런타임에 s 를 구하는 기준과 같다)
        │
        └─> map/lane_profile.csv   (s 5m 구간별 각 차로의 평균 횡 오프셋)

왜 이렇게 하는가 (2026-10-01)
  처음엔 "LANE_WIDTH(3.51m) x 칸수" 라는 상수로 목표 오프셋을 계산했는데, 실측해보니
  콘 구간 중간에서 차로 하나가 물리적으로 사라져 기준선이 통째로 한 칸 밀린다.
  구간(zone)/칸수(lane_steps) 같은 추상화를 따로 만들 필요 없이, 실측한 차로별
  경로 자체를 기준으로 삼는다:
    - 그 차로가 실제로 존재하는 s 범위 = 그 차로 CSV 가 커버하는 범위
    - 그 차로가 끝나는 지점(마지막 s) = 그 차로를 벗어나 있어야 하는 마감선
    - 목표 오프셋 = 그 차로 실측값을 그 s 에서 그대로 보간

s 는 lane_table.csv 의 점들 위 누적거리다 - lattice_planner 가 런타임에 쓰는 full_cum_
과 같은 기준이어야 해서, path_smooth_closed.csv 가 아니라 이 표를 기준으로 투영한다.

사용법
  rosrun autonomous_driving build_lane_profile.py
  rosrun autonomous_driving build_lane_profile.py --bin 5.0
"""
import argparse
import collections
import csv
import math
import os
import sys

LANES = [
    ('lane4', '4차로.csv'),
    ('lane3', '3차로.csv'),
    ('lane2', '2차로.csv'),
    ('lane1', '1차로.csv'),
    ('bus',   '버스전용경계.csv'),
]


def load_lane_table(path):
    pts = []
    with open(path) as f:
        r = csv.DictReader(f)
        for row in r:
            pts.append((float(row['x']), float(row['y'])))
    cum = [0.0] * len(pts)
    for i in range(1, len(pts)):
        cum[i] = cum[i - 1] + math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1])
    return pts, cum


def load_survey(path):
    pts = []
    with open(path) as f:
        r = csv.DictReader(f)
        for row in r:
            pts.append((float(row['x']), float(row['y'])))
    return pts


def project(gp, cum, x, y):
    """(경로 누적거리 s, 부호 있는 횡오프셋 d[좌측+]). lattice_planner::lateralAndS 와 같은 규약."""
    best, bd = 0, 1e18
    for i, (gx, gy) in enumerate(gp):
        d = (gx - x) ** 2 + (gy - y) ** 2
        if d < bd:
            bd, best = d, i
    a, b = max(0, best - 1), min(len(gp) - 1, best + 1)
    tx, ty = gp[b][0] - gp[a][0], gp[b][1] - gp[a][1]
    tl = math.hypot(tx, ty) or 1.0
    dx, dy = x - gp[best][0], y - gp[best][1]
    return cum[best], (tx / tl) * dy - (ty / tl) * dx


def build(map_dir, bin_m):
    gp, cum = load_lane_table(os.path.join(map_dir, 'lane_table.csv'))
    survey_dir = os.path.join(map_dir, 'lane_survey')

    per_lane = {}
    for name, fname in LANES:
        path = os.path.join(survey_dir, fname)
        if not os.path.exists(path):
            sys.stderr.write('[build_lane_profile] 없음: %s\n' % path)
            return 1
        pts = load_survey(path)[::3]   # 20~30Hz 라 3개마다 1개로 충분
        bins = collections.defaultdict(list)
        for x, y in pts:
            s, d = project(gp, cum, x, y)
            bins[int(s // bin_m)].append(d)
        per_lane[name] = {k: sum(v) / len(v) for k, v in bins.items() if len(v) >= 2}

    all_bins = sorted(set(k for d in per_lane.values() for k in d))
    out = os.path.join(map_dir, 'lane_profile.csv')
    with open(out, 'w') as f:
        w = csv.writer(f)
        w.writerow(['s'] + [name for name, _ in LANES])
        for k in all_bins:
            row = ['%.1f' % ((k + 0.5) * bin_m)]
            for name, _ in LANES:
                v = per_lane[name].get(k)
                row.append('%.3f' % v if v is not None else '')
            w.writerow(row)

    print('[build_lane_profile] %s (%d행, bin %.1fm)' % (out, len(all_bins), bin_m))
    for name, _ in LANES:
        ks = sorted(per_lane[name])
        print('  %-6s s=%.0f ~ %.0f' % (name, (ks[0] + 0.5) * bin_m, (ks[-1] + 0.5) * bin_m))
    return 0


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument('--map-dir', default=os.path.join(here, '..', '..', '..', 'map'))
    ap.add_argument('--bin', type=float, default=5.0)
    a = ap.parse_args()
    return build(os.path.normpath(a.map_dir), a.bin)


if __name__ == '__main__':
    sys.exit(main())
