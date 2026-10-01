#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""lane_fusion 단위 테스트. ROS 도 시뮬도 없이 돈다 (순수 파이썬).

모드판정(음영구간/교차로/일반) + 차선중앙 계산 + 좌표변환 + 경로 이어붙이기만
검증한다. 이게 틀리면 차가 차선/전역경로 중 하나를 엉뚱한 순간에 안 믿는다.

실행:
  rosrun autonomous_driving test_lane_fusion.py
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lib.lane_fusion import (
    MODE_SHADOW, MODE_INTERSECTION, MODE_NORMAL,
    select_mode, eval_poly, lane_center_points, base_link_to_map,
    stitch_path, build_corrected_path,
)


class _Line(object):
    """LaneLine 더미(테스트용) - coeff/x_min/x_max만 있으면 lane_fusion엔 충분."""
    def __init__(self, coeff, x_min, x_max):
        self.coeff = coeff
        self.x_min = x_min
        self.x_max = x_max


def check(name, cond):
    print(('  PASS  ' if cond else '  FAIL  ') + name)
    return cond


def near(a, b, tol=1e-6):
    return abs(a - b) < tol


def main():
    ok = True

    # --- select_mode ------------------------------------------------------
    ok &= check('음영구간이면 무조건 SHADOW(교차로 안이어도)',
                select_mode(True, 100.0, [(90.0, 110.0)]) == MODE_SHADOW)
    ok &= check('교차로 구간 안이면 INTERSECTION',
                select_mode(False, 100.0, [(90.0, 110.0)]) == MODE_INTERSECTION)
    ok &= check('교차로 구간 밖이면 NORMAL',
                select_mode(False, 100.0, [(200.0, 210.0)]) == MODE_NORMAL)
    ok &= check('s_ego를 아직 모르면(None) 구간 밖과 동일하게 NORMAL',
                select_mode(False, None, [(90.0, 110.0)]) == MODE_NORMAL)
    ok &= check('구간 경계값(양끝 포함)도 INTERSECTION',
                select_mode(False, 90.0, [(90.0, 110.0)]) == MODE_INTERSECTION
                and select_mode(False, 110.0, [(90.0, 110.0)]) == MODE_INTERSECTION)

    # --- eval_poly ----------------------------------------------------------
    ok &= check('eval_poly: 3차 다항식',
                near(eval_poly([1.0, 2.0, 3.0, 4.0], 2.0), 1 + 2*2 + 3*4 + 4*8))
    ok &= check('eval_poly: x=0이면 c0만',
                near(eval_poly([5.0, 1.0, 1.0, 1.0], 0.0), 5.0))

    # --- lane_center_points ---------------------------------------------------
    # 좌우 평행한 직선 차선(y=+1.75, y=-1.75, 차로폭 3.5m), x=[0,20] 겹침
    left = _Line([1.75, 0, 0, 0], 0.0, 20.0)
    right = _Line([-1.75, 0, 0, 0], 0.0, 20.0)
    pts = lane_center_points(left, right, step=5.0)
    ok &= check('평행한 좌우 차선의 중앙은 y=0', all(near(y, 0.0) for x, y in pts))
    ok &= check('중앙점 x 범위가 겹치는 구간과 일치',
                near(pts[0][0], 0.0) and near(pts[-1][0], 20.0))

    # 겹치는 구간이 너무 짧으면(< step) 빈 리스트
    short_left = _Line([1.75, 0, 0, 0], 0.0, 1.0)
    ok &= check('겹치는 구간이 너무 짧으면 빈 리스트',
                lane_center_points(short_left, right, step=5.0) == [])

    # 겹치지 않는(왼쪽이 훨씬 뒤쪽에서 끝) 경우
    no_overlap_left = _Line([1.75, 0, 0, 0], 0.0, 3.0)
    no_overlap_right = _Line([-1.75, 0, 0, 0], 10.0, 20.0)
    ok &= check('겹치는 구간이 없으면 빈 리스트',
                lane_center_points(no_overlap_left, no_overlap_right, step=5.0) == [])

    # near_extrapolate_m: 관측 시작점(8m)이 차와 멀면, 그만큼(최대 5m) 당겨서 시작
    far_left = _Line([1.75, 0, 0, 0], 8.0, 20.0)
    far_right = _Line([-1.75, 0, 0, 0], 8.0, 20.0)
    default_pts = lane_center_points(far_left, far_right, step=4.0, near_extrapolate_m=0.0)
    ok &= check('near_extrapolate_m=0이면 관측된 시작점(8m)부터',
                near(default_pts[0][0], 8.0))
    pulled_pts = lane_center_points(far_left, far_right, step=4.0, near_extrapolate_m=5.0)
    ok &= check('near_extrapolate_m=5이면 3m부터(8-5) 당겨짐',
                near(pulled_pts[0][0], 3.0))
    clipped = lane_center_points(_Line([1.75, 0, 0, 0], 2.0, 20.0),
                                  _Line([-1.75, 0, 0, 0], 2.0, 20.0),
                                  step=4.0, near_extrapolate_m=5.0)
    ok &= check('당겨도 x=0(차 앞범퍼) 밑으로는 안 내려감(2-5=-3 -> 0)',
                near(clipped[0][0], 0.0))

    # --- base_link_to_map -----------------------------------------------------
    # 차가 map(10,10)에 있고 정북(yaw=90deg)을 보고 있을 때, base_link (5,0)(전방
    # 5m)은 map에서 (10, 15)여야 한다.
    out = base_link_to_map([(5.0, 0.0)], 10.0, 10.0, math.pi / 2.0)
    ok &= check('전방 오프셋이 헤딩 방향으로 회전됨(북쪽 보고 전방 5m -> map y+5)',
                near(out[0][0], 10.0, 1e-9) and near(out[0][1], 15.0, 1e-9))

    # yaw=0(동쪽)이면 그냥 x,y 평행이동
    out2 = base_link_to_map([(3.0, 2.0)], 0.0, 0.0, 0.0)
    ok &= check('yaw=0이면 base_link=map(평행이동만)',
                near(out2[0][0], 3.0) and near(out2[0][1], 2.0))

    # --- stitch_path ------------------------------------------------------------
    near_pts = [(0.0, 0.0), (5.0, 0.0), (10.0, 0.0)]
    far_pts = [(2.0, 0.0), (6.0, 0.0), (10.0, 0.0), (15.0, 0.0), (20.0, 0.0)]
    stitched = stitch_path(near_pts, far_pts, min_gap=1.0, blend_m=0.0)
    ok &= check('near 뒤에 far의 뒷부분만 붙는다(되돌아가는 점 없음)',
                stitched == near_pts + [(15.0, 0.0), (20.0, 0.0)])
    ok &= check('near가 비어있으면 far 그대로', stitch_path([], far_pts) == far_pts)
    ok &= check('far가 비어있으면 near 그대로', stitch_path(near_pts, []) == near_pts)

    # 이음매 연속성: 차선 중앙이 전역경로보다 3.7m 옆이면 꼬리가 그 어긋남을 이어받아
    # 서서히 줄어든다(점프 없음).
    near2 = [(0.0, 3.7), (10.0, 3.7), (20.0, 3.7)]
    far2 = [(float(x), 0.0) for x in range(0, 101, 2)]
    st2 = stitch_path(near2, far2, min_gap=1.0, blend_m=30.0)
    seam = st2[len(near2)]
    ok &= check('이음매 첫 꼬리점이 near 끝에서 안 튄다(횡 < 0.5m)', abs(seam[1] - 3.7) < 0.5)
    ok &= check('blend 길이 뒤에는 전역경로로 복귀', abs(st2[-1][1]) < 1e-9)
    max_step = max(abs(st2[i + 1][1] - st2[i][1]) for i in range(len(st2) - 1))
    ok &= check('경로 전체에서 횡 점프 없음(점간 횡변화 < 0.5m)', max_step < 0.5)
    ok &= check('blend_m=0 이면 예전처럼 그냥 이음', stitch_path(near2, far2, blend_m=0.0)[len(near2)][1] == 0.0)

    # --- build_corrected_path --------------------------------------------------
    local_path = [(0.0, 0.0), (10.0, 0.0), (30.0, 0.0), (60.0, 0.0)]

    ok &= check('INTERSECTION 모드는 차선 정보 상관없이 전역경로 그대로',
                build_corrected_path(MODE_INTERSECTION, local_path, left, right,
                                      0.0, 0.0, 0.0) == local_path)

    ok &= check('둘 중 하나라도 없으면(None) 전역경로 폴백',
                build_corrected_path(MODE_NORMAL, local_path, left, None,
                                      0.0, 0.0, 0.0) == local_path)

    result_normal = build_corrected_path(MODE_NORMAL, local_path, left, right,
                                          0.0, 0.0, 0.0)
    ok &= check('NORMAL 모드는 차선구간 + 전역경로 뒷부분이 이어붙음(전역경로보다 김)',
                len(result_normal) > 0 and result_normal[0] == (0.0, 0.0)
                and result_normal[-1] == (60.0, 0.0))

    result_shadow = build_corrected_path(MODE_SHADOW, local_path, left, right,
                                          0.0, 0.0, 0.0)
    ok &= check('SHADOW 모드는 전역경로 뒷부분이 안 섞임(차선 구간까지만)',
                result_shadow[-1][0] <= 20.0)

    print('\n' + ('전부 통과' if ok else '실패 있음'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
