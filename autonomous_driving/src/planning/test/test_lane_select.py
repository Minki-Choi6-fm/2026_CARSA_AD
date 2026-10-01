#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""lane_select 순수 로직 테스트 (roscore 불필요)."""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lib.lane_select import (LaneProfileTable, Line, SelectParams, WidthEstimator, current_lane,
                             lane_offset_for_path, pick_boundaries)


def check(name, cond):
    print('  %s  %s' % ('PASS' if cond else 'FAIL', name))
    return bool(cond)


def line(y, x0=2.0, x1=30.0, slope=0.0):
    return Line([y, slope, 0.0, 0.0], x0, x1)


def main():
    ok = True
    p = SelectParams()
    ref = [(float(x), 0.0) for x in range(0, 41, 2)]      # 기준경로: 곧은 직선 y=0

    L, R, info = pick_boundaries([line(1.8), line(-1.7), line(5.4), line(-5.3)], ref, p)
    ok &= check('4개 중 기준경로 좌/우 경계(+1.8, -1.7)만 고른다',
                L is not None and R is not None and abs(L.coeff[0] - 1.8) < 1e-9
                and abs(R.coeff[0] + 1.7) < 1e-9 and not L.synthesized and not R.synthesized)

    L, R, _ = pick_boundaries([line(1.8), line(-0.2), line(-2.0), line(-4.2)], ref, p)
    ok &= check('사이에 선이 끼면 건너뛰지 않고 이웃한 선끼리 고른다(+1.8, -0.2)',
                L is not None and R is not None and abs(L.coeff[0] - 1.8) < 1e-9
                and abs(R.coeff[0] + 0.2) < 1e-9)

    L, R, _ = pick_boundaries([line(-1.7)], ref, p)
    ok &= check('오른쪽만 보이면 왼쪽을 lane_width 옆에 가정한다',
                L is not None and L.synthesized and abs(L.coeff[0] - (-1.7 + 3.5)) < 1e-9
                and R is not None and not R.synthesized)

    L, R, _ = pick_boundaries([line(1.9)], ref, p)
    ok &= check('왼쪽만 보이면 오른쪽을 가정한다',
                R is not None and R.synthesized and abs(R.coeff[0] - (1.9 - 3.5)) < 1e-9)

    L, R, _ = pick_boundaries([line(5.4), line(-5.3)], ref, p)
    ok &= check('옆 차로 선만 보이면(기대 위치 밖) 아무것도 안 쓴다', L is None and R is None)

    L, R, _ = pick_boundaries([line(1.8, slope=0.15)], ref, p)
    ok &= check('기준경로와 나란하지 않게(점점 벌어지는) 가는 선은 제외', L is None and R is None)

    L, R, _ = pick_boundaries([], ref, p)
    ok &= check('선이 없으면 None', L is None and R is None)

    # 기준경로가 왼쪽 차로 중앙(y=+3.6)이면 그 양옆은 +5.4 / +1.8
    ref2 = [(float(x), 3.6) for x in range(0, 41, 2)]
    L, R, _ = pick_boundaries([line(1.8), line(5.4), line(-1.7), line(9.0)], ref2, p)
    ok &= check('기준경로가 옆 차로 중앙이면 그 차로의 경계를 고른다(+5.4, +1.8)',
                L is not None and R is not None and abs(L.coeff[0] - 5.4) < 1e-9
                and abs(R.coeff[0] - 1.8) < 1e-9)

    # 좁은 차로 (폭 2.8m): 두 선이 다 보이면 폭을 측정하고, 이후 한쪽만 보이면 그 폭으로 긋는다
    est = WidthEstimator()
    p2 = SelectParams()
    for _ in range(12):
        _, _, info = pick_boundaries([line(1.4), line(-1.4)], ref, p2)
        p2.lane_width = est.update(info['width'])
    ok &= check('폭 2.8m 를 측정해서 따라간다 (%.2f)' % est.value, abs(est.value - 2.8) < 0.1)
    L, R, _ = pick_boundaries([line(-1.4)], ref, p2)
    ok &= check('좁은 차로에서 한쪽만 보이면 측정 폭만큼 옆에 긋는다 (중앙 오차 < 0.1m)',
                L is not None and abs(L.coeff[0] - (-1.4 + est.value)) < 1e-9 and abs((L.coeff[0] + R.coeff[0]) / 2) < 0.1)
    ok &= check('이상한 측정값(8m)은 무시', abs(WidthEstimator().update(8.0) - 3.5) < 1e-9)

    # 측량 프로파일
    f = tempfile.NamedTemporaryFile('w', suffix='.csv', delete=False)
    f.write('s,lane4,lane3,lane2,lane1,bus\n')
    for s in range(0, 101, 10):
        f.write('%d,%s,3.6,7.2,10.8,14.4\n' % (s, '0.0' if s <= 50 else ''))
    f.close()
    prof = LaneProfileTable()
    ok &= check('프로파일 로드', prof.load(f.name))
    ok &= check('4차로는 s=50 까지만 있다', prof.has(4, 50) and not prof.has(4, 60))
    ok &= check('보간', abs(prof.at(3, 25.0) - 3.6) < 1e-9)
    ok &= check('d=3.4 이면 3차로', current_lane(prof, 30.0, 3.4, None) == 3)
    ok &= check('d=0.2, s=30 이면 4차로', current_lane(prof, 30.0, 0.2, None) == 4)
    ok &= check('4차로가 끝난 뒤(s=70)에는 후보에서 빠진다', current_lane(prof, 70.0, 0.2, None) == 3)
    ok &= check('차로 사이(d=5.4)에서는 직전 차로를 유지(히스테리시스)',
                current_lane(prof, 30.0, 5.4, 3) == 3 and current_lane(prof, 30.0, 5.4, 2) == 2)
    ok &= check('범위 밖 s 는 None', current_lane(prof, 500.0, 0.0, None) is None)
    ok &= check('차로 오프셋: 없으면 0', lane_offset_for_path(prof, None, 30.0) == 0.0 and
                abs(lane_offset_for_path(prof, 2, 30.0) - 7.2) < 1e-9)
    os.unlink(f.name)

    print('\n전부 통과' if ok else '\n실패 있음')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
