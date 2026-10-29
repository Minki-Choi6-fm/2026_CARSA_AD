#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""path_conflict 순수 로직 테스트 (roscore 불필요)."""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lib.path_conflict import (ConflictParams, EgoPath, Obj, Track, align_parallel, build_ego_path, drop_side_lanes,
                               extend_straight, first_conflict, predict, safe_speed)


def check(name, cond):
    print('  %s  %s' % ('PASS' if cond else 'FAIL', name))
    return bool(cond)


def main():
    ok = True
    p = ConflictParams()
    path = EgoPath([(float(x), 0.0) for x in range(0, 201, 2)])   # +x 로 곧게 200m

    # 예측
    x, y, th = predict(0, 0, 10, 0, 0.0, 2.0)
    ok &= check('직진 예측', abs(x - 20) < 1e-9 and abs(y) < 1e-9)
    x, y, th = predict(0, 0, 10, 0, 0.5, math.pi / 0.5)   # 반원
    ok &= check('회전 예측: 반바퀴 돌면 지름(=2v/w=40m)만큼 옆, 반대 방향', abs(x) < 1e-6 and abs(y - 40.0) < 1e-6)

    # 회전율 추정: 반지름 20m, 속도 10m/s 면 w=0.5
    tr = Track()
    for k in range(11):
        t = k * 0.1
        th = 0.5 * t
        tr.update(t, 10 * math.cos(th), 10 * math.sin(th), p)
    ok &= check('회전율 추정 ~0.5 rad/s', abs(tr.omega - 0.5) < 0.15)
    tr2 = Track()
    for k in range(11):
        tr2.update(k * 0.1, 10.0, 0.0, p)
    ok &= check('직진이면 회전율 0', abs(tr2.omega) < 1e-6)

    # 아무도 없음
    v, b = safe_speed(path, 8.0, [], p)
    ok &= check('물체 없음 -> 제한 없음(v_cap)', abs(v - p.v_cap) < 1e-9 and b is None)

    # 옆 차로 차 (경로에서 4m 옆, 나란히 달림) - 무시
    side = Obj(1, 20.0, 4.0, 8.0, 0.0, 4.4, 1.9)
    v, b = safe_speed(path, 8.0, [side], p)
    ok &= check('나란히 달리는 옆 차로 차는 방해 안 함', abs(v - p.v_cap) < 1e-9)

    # 가로질러 오는 차: 우리 경로(x=60)를 y=+30 에서 -6m/s 로 가로지른다. 도착 5초.
    cross = Obj(2, 60.0, 30.0, 0.0, -6.0, 4.4, 1.9)
    v_hit = first_conflict(path, 8.0, 8.0, [cross], p)
    ok &= check('우리가 8m/s 로 가면 교차점(60m)에 7.5초에 도착, 차는 5초에 지나감 -> 이미 지나가서 안전',
                v_hit is None)
    cross2 = Obj(3, 60.0, 21.0, 0.0, -6.0, 4.4, 1.9)   # 3.5초 뒤 교차점
    v, b = safe_speed(path, 15.0, [cross2], p)
    ok &= check('우리가 15m/s 로 가면 4초에 교차점 -> 겹침, 허용속도가 v_cap 보다 낮다 (%.1f)' % v,
                v < p.v_cap and b is not None)
    # 더 느리게 가서 지나가기를 기다리면 안전
    ok &= check('그 허용속도로 가면 실제로 충돌 없음', first_conflict(path, 15.0, v, [cross2], p) is None)

    # 앞에서 더 느린 차 (같은 경로, 같은 방향)
    lead = Obj(4, 40.0, 0.0, 5.0, 0.0, 4.4, 1.9)
    v, b = safe_speed(path, 12.0, [lead], p)
    ok &= check('느린 앞차를 6초 안에 따라잡으면 허용속도가 현재(12)보다 내려간다 (%.1f)' % v, 3.0 <= v < 11.0)

    # 정지한 차가 경로 위
    stopped = Obj(5, 30.0, 0.0, 0.0, 0.0, 4.4, 1.9)
    v, b = safe_speed(path, 6.0, [stopped], p)
    ok &= check('정지한 차가 30m 앞 경로 위: 시간 안에 닿지 않는 속도까지만 허용 (%.1f)' % v, v < p.v_cap)

    # 회전교차로식: 원을 도는 차가 우리 경로로 접근
    ring = Obj(6, 40.0, -25.0, 0.0, 8.0, 4.4, 1.9, omega=0.0)
    v, b = safe_speed(path, 8.0, [ring], p)
    ok &= check('아래에서 8m/s 로 올라오는 차(40m 지점 통과 ~3초) -> 8m/s 로 가면 겹쳐서 제한 (%.1f)' % v,
                (b is not None))

    # 이미 우리 앞(0m)에 겹쳐 있는 차: 어느 속도도 안전하지 않음
    on_us = Obj(7, 1.0, 0.0, 0.0, 0.0, 4.4, 1.9)
    v, b = safe_speed(path, 3.0, [on_us], p)
    ok &= check('이미 겹쳐 있으면 0', v == 0.0)

    # --- 2026-10-04: 헤딩/회전율 안정화 ---
    import random
    rnd = random.Random(7)
    # 고속 직진 차: 속도 방향이 노이즈로 흔들려도 회전율은 0, 부드러운 횡속도는 원래 노이즈(0.8)보다 훨씬 작다
    rms = 0.0
    omega_max = 0.0
    for seed in range(30):
        rr = random.Random(seed)
        tr = Track()
        for k in range(25):
            tr.update(k * 0.1, 27.0 + rr.gauss(0, 0.4), rr.gauss(0, 0.8), p, 10 + 2.7 * k, 3.6 + rr.gauss(0, 0.3))
        rms += tr.smoothed(p)[1] ** 2
        omega_max = max(omega_max, abs(tr.omega))
    rms = math.sqrt(rms / 30)
    ok &= check('고속 직진 + 속도 노이즈 0.8m/s: 회전율 0 (최대 %.3f)' % omega_max, omega_max < 1e-6)
    ok &= check('부드러운 횡속도 RMS %.2f m/s (원래 노이즈 0.8, 이론 0.8/sqrt(15)=0.21)' % rms, rms < 0.35)
    # 진짜 회전은 따라간다 (회전교차로 반지름 18m, 7m/s -> 0.39 rad/s)
    tr = Track()
    for k in range(25):
        th = (7.0 / 18.0) * k * 0.1
        tr.update(k * 0.1, 7 * math.cos(th) + rnd.gauss(0, 0.3), 7 * math.sin(th) + rnd.gauss(0, 0.3), p)
    ok &= check('진짜 회전(0.39 rad/s)은 추정한다 (%.2f)' % tr.omega, 0.25 < tr.omega < 0.5)
    # 회전율 상한: 고속에서는 차선 변경 정도(a_lat 1 m/s^2)까지만
    from lib.path_conflict import max_omega
    ok &= check('회전율 상한: 7m/s 에서 0.7 이상, 27m/s 에서 0.04 이하 (%.2f, %.3f)' % (max_omega(7, p), max_omega(27, p)),
                max_omega(7, p) > 0.7 and max_omega(27, p) < 0.04)
    # 평행 주행 규칙
    path2 = EgoPath([(float(x), 0.0) for x in range(0, 401, 2)])
    side2 = Obj(10, 30.0, 3.6, 27.0, 0.4, 4.4, 1.9)             # 옆 차선, 횡속도 0.4 (노이즈)
    align_parallel([side2], path2, p)
    ok &= check('옆 차선 차의 횡속도 0.4m/s 는 평행으로 정렬된다', abs(side2.vy) < 1e-9 and abs(side2.vx - 27.0) < 0.1)
    lc = Obj(11, 30.0, 3.6, 27.0, -1.2, 4.4, 1.9)                # 내 차선 쪽으로 차선 변경 (1.2m/s)
    align_parallel([lc], path2, p)
    ok &= check('차선 변경(횡속도 1.2m/s)은 그대로 둔다', abs(lc.vy + 1.2) < 1e-9)
    cr = Obj(12, 60.0, 20.0, 0.0, -8.0, 4.4, 1.9)               # 가로지르는 차
    align_parallel([cr], path2, p)
    ok &= check('가로지르는 차는 그대로 둔다', abs(cr.vy + 8.0) < 1e-9)
    far = Obj(13, 30.0, 40.0, 27.0, 0.4, 4.4, 1.9)               # 경로에서 12m 넘게 떨어진 차
    align_parallel([far], path2, p)
    ok &= check('경로에서 멀리 떨어진 차는 건드리지 않는다', abs(far.vy - 0.4) < 1e-9)
    # 평행 정렬한 옆 차선 차는 노이즈 속도로도 방해 안 함
    v, b = safe_speed(path2, 25.0, [side2], p)
    ok &= check('정렬된 옆 차선 차는 방해 안 함', b is None)


    # ---- 2026-10-26: 경로가 짧을 때 엉뚱한 기준선(local_path)을 보던 문제 (hw_1.bag id138) ----
    # 내 차는 1차로(전역 기준선에서 왼쪽으로 6.7m), lattice 경로는 곧게 23m. 전역 기준선(local_path)은 오른쪽 6.7m 를 지난다.
    ex, ey = 0.0, 6.7
    lat = [(float(x), 6.7) for x in range(0, 24, 2)]                      # 내 경로 23m
    loc = [(float(x), 0.0) for x in range(-4, 200, 2)]                    # 전역 기준선 (오른쪽 차로)
    ext = extend_straight(lat, 60.0)
    length = sum(math.hypot(ext[i][0] - ext[i - 1][0], ext[i][1] - ext[i - 1][1]) for i in range(1, len(ext)))
    ok &= check('짧은 경로는 끝을 곧게 60m 까지 늘린다', length >= 60.0 - 1e-6 and abs(ext[-1][1] - 6.7) < 1e-9)
    ok &= check('이미 충분히 긴 경로는 그대로 둔다', extend_straight(loc, 60.0) == [(float(x), float(y)) for x, y in loc])
    mine = build_ego_path(lat, loc, ex, ey)
    ok &= check('lattice 가 23m 로 짧아도 내 경로(1차로)를 쓴다', mine is not None and abs(mine.at(10.0)[1] - 6.7) < 1e-6)
    fallback = build_ego_path(None, loc, ex, ey)
    ok &= check('lattice 가 없으면 local_path 로 대체한다', fallback is not None and abs(fallback.at(10.0)[1]) < 1e-6)
    ok &= check('쓸 경로가 없으면 None', build_ego_path(None, None, ex, ey) is None)
    ok &= check('너무 짧은 lattice(<8m)는 쓸 수 없다고 보고 local_path 로 대체한다',
                abs(build_ego_path([(0.0, 6.7), (2.0, 6.7), (4.0, 6.7)], loc, ex, ey).at(10.0)[1]) < 1e-6)
    # id138: 내 오른쪽 6.5m 차로를 같은 방향으로 8m/s 평행 주행 (옆 방향 속도 -0.3 이하의 노이즈)
    npc = Obj(138, 25.0, 0.2, 8.0, -0.3, 4.4, 1.9)
    v_old, b_old = safe_speed(build_ego_path(None, loc, ex, ey), 10.0, [npc], p)     # 예전: 기준선을 봄
    v_new, b_new = safe_speed(mine, 10.0, [npc], p)                                    # 지금: 내 경로를 봄
    ok &= check('옆 두 차로 떨어진 평행 주행 차는 내 경로에서는 방해 안 함', b_new is None and v_new >= p.v_cap - 1e-6)
    ok &= check('(참고) 예전 기준선 경로로 보면 같은 차가 방해로 판정됨', b_old is not None)
    # 같은 경로로 내 앞에 끼어드는 차는 여전히 막는다
    cutin = Obj(139, 22.0, 3.0, 8.0, 3.5, 4.4, 1.9)   # 내 오른쪽에서 내 차로(y=6.7)로 들어오는 방향(+y)
    v_c, b_c = safe_speed(mine, 10.0, [cutin], p)
    ok &= check('내 경로로 끼어드는 차는 여전히 제한한다', b_c is not None and v_c < p.v_cap)


    # 2026-10-29: 1차로에서는 정면의 차만 본다 (drop_side_lanes)
    print('\n[1차로 정면만]')

    class FakeMember(object):
        """y(왼쪽 +) 로 차로를 정한다: 1차로 |y|<1.75, 2차로 오른쪽(-1.75~-5.25), 3차로 -5.25~-8.75."""
        def lane_of(self, x, y):
            if x > 500:
                return None
            if abs(y) < 1.75:
                return 1
            if -5.25 <= y < -1.75:
                return 2
            if -8.75 <= y < -5.25:
                return 3
            return None

    class Stable(object):
        def __init__(self, v): self.v = v
        def stable(self, now): return self.v

    straight = EgoPath([(float(x), 0.0) for x in range(0, 200, 2)])
    cars = [Obj(1, 30.0, 0.2, 10.0, 0.0, 4.5, 1.8), Obj(2, 20.0, -3.5, 10.0, 0.0, 4.5, 1.8), Obj(3, 15.0, -7.0, 10.0, 0.0, 4.5, 1.8),
            Obj(4, 40.0, 0.0, 10.0, 0.0, 4.5, 1.8)]
    kept = drop_side_lanes(list(cars), straight, FakeMember(), Stable(True), 0.0)
    ok &= check('1차로 직진: 2·3차로 차는 빼고 1차로 차만 남는다', sorted(o.id for o in kept) == [1, 4])
    ok &= check('최근 합류가 있으면(stable=False) 아무것도 안 뺀다', len(drop_side_lanes(list(cars), straight, FakeMember(), Stable(False), 0.0)) == 4)
    ok &= check('merge=None 이어도 동작한다', sorted(o.id for o in drop_side_lanes(list(cars), straight, FakeMember(), None, 0.0)) == [1, 4])
    ok &= check('차로를 모르는 차(None)는 남긴다', len(drop_side_lanes([Obj(9, 600.0, 0.0, 0.0, 0.0, 4.5, 1.8)], straight, FakeMember(), Stable(True), 0.0)) == 1)
    curve_to_lane2 = EgoPath([(float(x), -0.1 * x) for x in range(0, 100, 2)])      # 앞쪽에서 2차로로 옮겨 간다
    ok &= check('경로가 다른 차로로 옮겨 가는 중이면 아무것도 안 뺀다', len(drop_side_lanes(list(cars), curve_to_lane2, FakeMember(), Stable(True), 0.0)) == 4)
    ok &= check('2차로를 달리는 중이면(keep_lane 1 아님) 아무것도 안 뺀다', len(drop_side_lanes(list(cars), EgoPath([(float(x), -3.5) for x in range(0, 200, 2)]), FakeMember(), Stable(True), 0.0)) == 4)

    print('\n전부 통과' if ok else '\n실패 있음')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
