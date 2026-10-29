# -*- coding: utf-8 -*-
"""보행자 추정기/속도 제한(lib/ped_model) 테스트 + 센서 노이즈를 넣은 폐루프 시뮬레이션 (roscore 불필요).

실행: python3 test/test_ped_limit.py   (planning/ 에서)
"""
import math
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lib import camera_ground  # noqa: E402
from lib.path_conflict import ClusterMotionTracker, EgoPath  # noqa: E402
from lib.ped_model import (NO_LIMIT, PedBank, PedParams, TrackPlausibility, camera_sigma, measurement_cov, ped_speed_limit,  # noqa: E402
                           reach_distance, stop_speed, time_to_reach, tunnel_ped_cap)

P = PedParams()
PATH = EgoPath([(float(x), 0.0) for x in range(0, 301, 2)])


def check(name, cond):
    print('  %s  %s' % ('PASS' if cond else 'FAIL', name))
    return bool(cond)


class Est(object):
    """판단식만 따로 시험하려고 만든 가짜 추정 (위치, 속도, 불확실성)."""
    def __init__(self, x, y, vx=0.0, vy=0.0, sp=0.05, sv=0.05, pid=1):
        self.id, self.x = pid, np.array([x, y, vx, vy], dtype=float)
        self.P = np.diag([sp * sp, sp * sp, sv * sv, sv * sv])


def baseline_policy(ctx):
    """기존 pedestrian_limit: 보행자가 내 통로(|d| <= 1.75) 안이고 앞 40m 이내면 0."""
    if 0 <= ctx['ped_x'] - ctx['ego_x'] <= 40.0 and abs(ctx['ped_y']) <= 1.75:
        return 0.0
    return 1e6


def simulate(kind, v0, trig, d0=3.5, v_ped=2.8, sensor_lag=0.25, dt=0.02, a_brake=9.5, a_acc=2.5, cmd_delay=0.2,
             T=14.0, s_ped=40.0, seed=0, cam_range=45.0):
    """킨메틱 폐루프. kind='base' 는 이상적 인식 + 기존 규칙, 'kf' 는 노이즈/지연 있는 측정 + 칼만 추정 + 새 규칙.
    보행자는 d0 에서 서 있다가 차가 trig[m] 안에 오면 경로를 가로질러 뛴다. 반환 (충돌, 보행자가 경로 안일 때 차 앞과의 최소 거리, 통과 시간)."""
    rnd = random.Random(seed)
    bank = PedBank(P)
    t = x = 0.0
    v = v0
    py = d0
    dash = None
    cmds = []
    hist = []                       # (t, py) 센서 지연용
    gap = 1e9
    hit = False
    t_pass = None
    next_lidar, next_cam = rnd.uniform(0, 0.1), rnd.uniform(0, 0.05)
    while t < T:
        if dash is None and (s_ped - x) <= trig:
            dash = t
        if dash is not None and py > -d0:
            py -= v_ped * dt
        hist.append((t, py))
        if kind == 'base':
            seen = dash is not None and (t - dash) >= 0.4
            lim = baseline_policy(dict(ped_x=s_ped, ego_x=x, ped_y=py))
        else:
            ms = []
            delayed = next((h[1] for h in reversed(hist) if h[0] <= t - sensor_lag), d0)
            ahead = s_ped - x
            if t >= next_lidar:
                next_lidar += 0.1
                if 3.0 < ahead < 40.0:
                    r = measurement_cov((P.sigma_lidar, P.sigma_lidar), 0.0, v, P)
                    z = np.array([s_ped + rnd.gauss(0, P.sigma_lidar), delayed + rnd.gauss(0, P.sigma_lidar)])
                    ms.append((z, r))
            if t >= next_cam:
                next_cam += 0.05
                if 3.0 < ahead < cam_range:
                    sd, sl = camera_sigma(ahead, P)
                    r = measurement_cov((sd, sl), 0.0, v, P)
                    z = np.array([s_ped + rnd.gauss(0, math.sqrt(r[0, 0])), delayed + rnd.gauss(0, sl)])
                    ms.append((z, r))
            if ms:
                bank.update(t, ms)
            else:
                for f in bank.filters.values():
                    f.predict(t)
            ego_path = EgoPath([(x + s, 0.0) for s in range(0, 121, 2)])
            lim, _ = ped_speed_limit(ego_path, v, bank.estimates(), P)
            lim = min(lim, baseline_policy(dict(ped_x=s_ped, ego_x=x, ped_y=py)))   # 기존 최후 방어선도 같이 둔다
        cmds.append((t, lim))
        applied = v0
        for ts, l in cmds:
            if ts <= t - cmd_delay:
                applied = l
        target = min(v0, applied)
        v = max(target, v - a_brake * dt) if v > target else min(target, v + a_acc * dt)
        x += v * dt
        t += dt
        if abs(py) <= 0.95 + 0.3:
            gap = min(gap, (s_ped - x) - 2.4 - 0.3)
        if abs(s_ped - x) <= 2.7 and abs(py) <= 1.25:
            hit = True
            break
        if x >= s_ped + 8 and t_pass is None:
            t_pass = t
            break
    return hit, gap, t_pass


def main():
    ok = True
    # --- 물리식 ---
    ok &= check('도달 거리: 정지에서 1초 = 0.5*a (%.2f m)' % reach_distance(1.0, 0.0, 3.0, 4.0), abs(reach_distance(1.0, 0.0, 3.0, 4.0) - 1.5) < 1e-9)
    ok &= check('도달 거리: 최고 속도에 닿으면 vmax 로 계속', abs(reach_distance(3.0, 0.0, 3.0, 4.0) - (4.0 * 4.0 / 3 / 2 * 1 + 4.0 * (3.0 - 4.0 / 3))) < 1e-6)
    for gap, v0 in ((0.5, 0.0), (3.0, 1.0), (6.0, 4.0), (1.0, 2.0)):
        T = time_to_reach(gap, v0, 3.0, 4.0)
        ok &= check('시간 <-> 거리 일관 (gap %.1f, v0 %.1f -> T %.2fs)' % (gap, v0, T), abs(reach_distance(T, v0, 3.0, 4.0) - gap) < 1e-6)
    ok &= check('정지 속도는 남은 거리가 클수록 크다', stop_speed(30, P) > stop_speed(10, P) > stop_speed(2, P) > stop_speed(0, P) == 0.0)

    # --- 판단식: 같은 위치, 속도 불확실성만 다르게 ---
    # 같은 위치에서 속도 불확실성만 바꾸면, 확실할 땐 "먼저 지나간다"로 풀리고 불확실하면 제한이 걸린다 (t_in 이 달라지기 때문)
    lim_known, b = ped_speed_limit(PATH, 10.0, [Est(25.0, 14.0, 0.0, 0.0, sv=0.1)], P)
    lim_unk, b2 = ped_speed_limit(PATH, 10.0, [Est(25.0, 14.0, 0.0, 0.0, sv=1.5)], P)
    ok &= check('속도를 모르면(불확실) 같은 위치에서 더 보수적 (확실: %s, 불확실: %.1f m/s)' % ('제한 없음' if b is None else '%.1f' % lim_known, lim_unk),
                b is None and b2 is not None)
    lim_in, b = ped_speed_limit(PATH, 10.0, [Est(25.0, 0.0)], P)
    ok &= check('경로 위에 서 있으면 설 수 있는 속도로 제한 (%.1f m/s)' % lim_in, b is not None and lim_in < 15.0)
    lim_far, b = ped_speed_limit(PATH, 10.0, [Est(25.0, 16.0)], P)
    ok &= check('멀리(16m 옆) 서 있고 속도가 확실하면 제한 없음', b is None)
    _, b_to = ped_speed_limit(PATH, 10.0, [Est(40.0, 16.0, 0.0, -2.0, sv=0.1)], P)
    _, b_away = ped_speed_limit(PATH, 10.0, [Est(40.0, 16.0, 0.0, +2.0, sv=0.1)], P)
    ok &= check('같은 위치에서 다가오는 사람은 제한되고(%s) 멀어지는 사람은 풀린다(%s)' % (b_to is not None, b_away is None), b_to is not None and b_away is None)
    # 연속성: 속도 추정치를 조금씩 바꿔도 제한이 급변하지 않는다 (임계값 없는 증거)
    lims = []
    for vn in np.linspace(-1.0, 1.0, 21):
        l, _ = ped_speed_limit(PATH, 10.0, [Est(30.0, 5.0, 0.0, vn, sv=0.3)], P)
        lims.append(min(l, 30.0))
    jumps = max(abs(a - b) for a, b in zip(lims, lims[1:]))
    ok &= check('접근 속도 추정을 0.1m/s 씩 바꿔도 허용 속도가 연속적 (최대 변화 %.1f m/s)' % jumps, jumps < 6.0)
    l_fast, bf = ped_speed_limit(PATH, 20.0, [Est(5.0, 4.5)], P)
    ok &= check('내가 아주 빠르고 가까워 먼저 지나가는 경우는 제약 없음', bf is None)
    l, b = ped_speed_limit(PATH, 8.0, [Est(-10.0, 0.0)], P)
    ok &= check('뒤에 있는 보행자는 무시', b is None)
    l, b = ped_speed_limit(PATH, 0.0, [Est(12.0, 3.0)], P)
    ok &= check('정지 출발 때 12m 앞 길가 보행자: 출발은 가능 (%.1f m/s)' % l, l >= 3.0)

    # --- 칼만필터 ---
    rnd = random.Random(1)
    est = None
    errs_k, errs_raw = [], []
    for seed in range(30):
        rr = random.Random(seed)
        bank = PedBank(P)
        for k in range(30):               # 0.1초 간격 3초, 보행자는 경로 쪽(-y)으로 1.4 m/s
            t = k * 0.1
            tx, ty = 40.0, 5.0 - 1.4 * t
            z = np.array([tx + rr.gauss(0, 0.3), ty + rr.gauss(0, 0.3)])
            bank.update(t, [(z, measurement_cov((0.3, 0.3), 0.0, 8.0, P))])
            if k >= 12:
                f = bank.estimates()[0]
                errs_k.append(f.x[3] + 1.4)
    rms_k = math.sqrt(sum(e * e for e in errs_k) / len(errs_k))
    # 위치 차분으로 속도를 구하는 단순 방식 (0.1초 간격)
    for seed in range(30):
        rr = random.Random(seed)
        prev = None
        for k in range(30):
            t = k * 0.1
            ty = 5.0 - 1.4 * t + rr.gauss(0, 0.3)
            if prev is not None and k >= 12:
                errs_raw.append((ty - prev) / 0.1 + 1.4)
            prev = ty
    rms_raw = math.sqrt(sum(e * e for e in errs_raw) / len(errs_raw))
    ok &= check('칼만 속도 추정 오차 RMS %.2f m/s, 위치 차분 방식 %.2f m/s (칼만이 훨씬 작다)' % (rms_k, rms_raw), rms_k < 0.5 * rms_raw and rms_k < 0.5)
    # 센서 노이즈 모델
    d10, l10 = camera_sigma(10.0, P)
    d20, l20 = camera_sigma(20.0, P)
    ok &= check('카메라 깊이 오차는 거리 제곱에 비례 (10m %.2f -> 20m %.2f m, 약 4배)' % (d10, d20), 3.5 < d20 / d10 < 4.5)
    ok &= check('20m 에서 깊이 오차가 실측(0.7m)과 비슷 (%.2f m)' % d20, 0.5 < d20 < 1.0)
    r_slow = measurement_cov((0.3, 0.3), 0.0, 0.0, P)
    r_fast = measurement_cov((0.3, 0.3), 0.0, 15.0, P)
    ok &= check('내 속도가 빠르면 전방 측정 오차가 커진다(시각 어긋남)', r_fast[0, 0] > 4 * r_slow[0, 0])
    # 센서 끊김: 필터가 남아 공분산이 커지고 결국 잊는다
    bank = PedBank(P)
    for k in range(10):
        bank.update(k * 0.1, [(np.array([30.0, 3.3]), measurement_cov((0.3, 0.3), 0.0, 8.0, P))])
    n0 = len(bank.estimates())
    s0 = bank.estimates()[0].pos_std
    bank.update(2.0, [])
    s1 = bank.estimates()[0].pos_std if bank.estimates() else None
    ok &= check('측정이 끊기면 필터가 남고(유령 역할) 불확실성이 커진다 (%.2f -> %s m)' % (s0, '%.2f' % s1 if s1 else '삭제'), n0 == 1 and (s1 is None or s1 > s0))
    bank.update(8.0, [])
    ok &= check('오래 끊기면 잊는다', len(bank.estimates()) == 0)
    # 같은 사람(게이트 안)은 한 필터, 먼 사람은 새 필터
    bank = PedBank(P)
    r = measurement_cov((0.3, 0.3), 0.0, 5.0, P)
    bank.update(0.0, [(np.array([30.0, 3.0]), r)])
    bank.update(0.1, [(np.array([30.1, 3.1]), r), (np.array([31.0, 3.0]), camera_sigma and measurement_cov(camera_sigma(30.0, P), 0.0, 5.0, P))])
    ok &= check('같은 사람의 라이다/카메라 측정은 하나의 필터로 합쳐진다', len(bank.estimates()) == 1)
    bank.update(0.2, [(np.array([30.0, -8.0]), r)])
    ok &= check('멀리 떨어진 다른 사람은 새 필터', len(bank.estimates()) == 2)

    # --- 카메라 박스 -> 지면 위치 ---
    for (x, y) in ((20.0, -3.3), (12.0, 2.0), (30.0, 0.0)):
        px = camera_ground.base_to_pixel(x, y)
        r2 = camera_ground.pixel_to_base(*px)
        ok &= check('박스 바닥 픽셀 -> 지면 위치 왕복 (%.0f, %.1f)' % (x, y), abs(r2[0] - x) < 1e-6 and abs(r2[1] - y) < 1e-6)
    ok &= check('수평선 위 픽셀은 지면에 안 닿아 None', camera_ground.pixel_to_base(640.0, 100.0) is None)
    r2 = camera_ground.pixel_to_base(743.5, 384.0)
    ok &= check('실기록 박스의 추정 위치가 라이다 기준과 맞음 (%.1f, %.1f)' % (r2[0], r2[1]), abs(r2[0] - 22.0) < 1.5 and abs(r2[1] + 3.3) < 0.6)

    # --- 움직이는 작은 라이다 클러스터 승격 ---
    rnd = random.Random(3)

    def run_cluster(fn, frames=20, others=0):
        tr = ClusterMotionTracker()
        promoted_at = None
        for k in range(frames):
            t = k * 0.114
            cl = [fn(t)]
            for j in range(others):
                cl.append((10.0 + 7 * j + rnd.gauss(0, 0.05), -6.0 + rnd.gauss(0, 0.05), 0.3, 0.3, 0.7))
            out = tr.update(t, cl)
            if out and promoted_at is None:
                promoted_at = (k, out[0])
        return promoted_at

    def jitter():
        return rnd.gauss(0, 0.08)
    r3 = run_cluster(lambda t: (30.0 + jitter(), 5.0 - 2.0 * t + jitter(), 0.4, 0.2, 0.9))
    ok &= check('2 m/s 로 걸어가는 작은 클러스터는 승격된다 (프레임 %s)' % (r3[0] if r3 else None), r3 is not None and r3[0] <= 8)
    ok &= check('서 있는 작은 클러스터(가로등/콘)는 승격 안 됨', run_cluster(lambda t: (30.0 + jitter(), 5.0 + jitter(), 0.4, 0.2, 0.9)) is None)
    ok &= check('12 m/s 로 달리는 조각(차량)은 승격 안 됨', run_cluster(lambda t: (30.0 + 12.0 * t, 5.0 + jitter(), 0.4, 0.2, 0.9)) is None)

    # 사람 증거가 없는 센서(클러스터)는 새 보행자를 만들지 못하고, 이미 있는 사람만 갱신한다
    bk = PedBank(P)
    r0 = measurement_cov((0.3, 0.3), 0.0, 5.0, P)
    bk.update(0.0, [(np.array([30.0, 3.0]), r0, 'cluster', False)])
    ok &= check('클러스터만으로는 보행자가 생기지 않는다', len(bk.filters) == 0)
    bk.update(0.1, [(np.array([30.0, 3.0]), r0, 'camera', True)])
    bk.update(0.2, [(np.array([30.0, 3.0]), r0, 'cluster', False)])
    ok &= check('카메라로 생긴 보행자는 클러스터가 갱신한다 (출처 %s)' % sorted(next(iter(bk.filters.values())).sources),
                len(bk.filters) == 1 and 'cluster' in next(iter(bk.filters.values())).sources)

    # 같은 번호의 위치열이 사람 속도로 이어지지 않으면(트래커가 놓친 뒤 날아가는 예측) 측정으로 받지 않는다
    tp = TrackPlausibility(P)
    ok &= check('걷는 속도로 이어지는 위치는 받는다', tp.accept(1, 0.0, (0.0, 0.0), 0.3) and tp.accept(1, 0.1, (0.2, 0.0), 0.3))
    ok &= check('0.1초에 4m 점프(40m/s)는 거부', not tp.accept(1, 0.2, (4.2, 0.0), 0.3))
    ok &= check('거부 뒤에도 같은 번호의 날아가는 위치는 계속 거부', not tp.accept(1, 0.3, (6.2, 0.0), 0.3))
    ok &= check('다른 번호는 영향 없음', tp.accept(2, 0.3, (6.2, 0.0), 0.3))

    # --- 폐루프: 현재 방식(이상적 인식) vs 새 방식(노이즈/지연 있는 센서 + 칼만) ---
    print('\n  [폐루프] 보행자가 옆에서 2.8m/s 로 뛰어든다. 새 방식은 센서 지연 0.25초 + 위치 노이즈 + 카메라 깊이 오차를 넣는다. 제동 지연 0.2초, 감속 9.5')
    cases = [(v0, trig) for v0 in (6.0, 8.0, 10.0, 12.0, 14.0, 16.0) for trig in (30.0, 25.0, 20.0, 15.0, 12.0)]
    tot_b = tot_k = 0
    worst_gap = 1e9
    for d0 in (3.5, 5.0, 6.5, 8.0):
        hb = hk = 0
        for v0, trig in cases:
            hb += simulate('base', v0, trig, d0=d0)[0]
            hit, g, _ = simulate('kf', v0, trig, d0=d0)
            hk += hit
            if not hit and g < 1e8:
                worst_gap = min(worst_gap, g)
        tot_b += hb
        tot_k += hk
        print('    d0=%.1f m: 충돌 %2d/%d (현재 방식) -> %2d/%d (새 방식)' % (d0, hb, len(cases), hk, len(cases)))
    ok &= check('새 방식 충돌 %d/%d, 현재 방식 %d/%d' % (tot_k, 4 * len(cases), tot_b, 4 * len(cases)), tot_k < tot_b)
    ok &= check('새 방식은 보행자가 경로 안에 있는 동안 차 앞과 최소 %.1f m 이상 유지(충돌 안 한 경우)' % worst_gap, worst_gap >= 1.0)
    # 비용: 보행자가 안 뛰고 서 있기만 할 때 최저 속도
    print('\n  [비용] 길가에 가만히 서 있는 보행자 옆을 지날 때 최저 속도 (처음 12 m/s)')
    for d0 in (2.5, 3.5, 5.0, 7.0, 10.0):
        vmin = 12.0
        # 뛰지 않는 보행자: trig 를 아주 작게
        rr = random.Random(5)
        bank = PedBank(P)
        t = x = 0.0
        v = 12.0
        cmds = []
        while x < 55 and t < 20:
            ahead = 40.0 - x
            ms = []
            if int(t * 10) != int((t - 0.02) * 10) and 3.0 < ahead < 40.0:
                ms.append((np.array([40.0 + rr.gauss(0, 0.3), d0 + rr.gauss(0, 0.3)]), measurement_cov((0.3, 0.3), 0.0, v, P)))
            if int(t * 20) != int((t - 0.02) * 20) and 3.0 < ahead < 45.0:
                sd, sl = camera_sigma(ahead, P)
                r = measurement_cov((sd, sl), 0.0, v, P)
                ms.append((np.array([40.0 + rr.gauss(0, math.sqrt(r[0, 0])), d0 + rr.gauss(0, sl)]), r))
            bank.update(t, ms) if ms else [f.predict(t) for f in bank.filters.values()]
            lim, _ = ped_speed_limit(EgoPath([(x + s, 0.0) for s in range(0, 121, 2)]), v, bank.estimates(), P)
            cmds.append((t, lim))
            applied = 12.0
            for ts, l in cmds:
                if ts <= t - 0.2:
                    applied = l
            target = min(12.0, applied)
            v = max(target, v - 9.5 * 0.02) if v > target else min(target, v + 2.5 * 0.02)
            vmin = min(vmin, v)
            x += v * 0.02
            t += 0.02
        print('    옆 %.1f m: 최저 %.0f km/h (%.0f%%)' % (d0, vmin * 3.6, 100 * vmin / 12.0))

    # 2026-10-29 (ped_npc_1837 bag): 차 뒤로 밀려난 유령 보행자 필터가 경로 시작점에 붙어 s=0 이 되는 바람에 통로 안으로 판정돼 0 km/h 를 걸었다.
    print('\n[차 뒤의 보행자는 제한을 걸지 않는다]')
    s_b, d_b, _, _ = PATH.project(-6.0, -0.3, allow_behind=True)
    ok &= check('allow_behind: 경로 시작점 6 m 뒤의 점은 s = -6', abs(s_b + 6.0) < 1e-6 and abs(d_b + 0.3) < 1e-6)
    s_c, d_c, _, _ = PATH.project(-6.0, -0.3)
    ok &= check('기본(allow_behind=False)은 예전 동작: s=0, d=시작점까지 거리', abs(s_c) < 1e-6 and abs(abs(d_c) - math.hypot(6.0, 0.3)) < 1e-6)
    lim_b, _ = ped_speed_limit(PATH, 3.0, [Est(-6.0, -0.3, sp=2.5)], P)
    ok &= check('뒤(6 m)에 있고 불확실성이 큰 유령 -> 제한 없음', lim_b >= NO_LIMIT)
    lim_f, _ = ped_speed_limit(PATH, 3.0, [Est(8.0, 0.0, sp=0.2)], P)
    ok &= check('같은 사람이 앞(8 m)에 있으면 여전히 제한', lim_f < 5.0)

    # 2026-10-29: 터널 전용 보행자 상한 (tunnel_ped_cap)
    print('\n[터널 보행자 상한]')
    cap = 15.0 / 3.6
    ok &= check('앞 20 m, 옆 2.5 m 의 사람 -> 15 km/h 상한', abs(tunnel_ped_cap(PATH, [Est(20.0, -2.5)], cap, 25.0, 5.0) - cap) < 1e-9)
    ok &= check('앞 30 m(범위 밖) -> 상한 없음', tunnel_ped_cap(PATH, [Est(30.0, 0.0)], cap, 25.0, 5.0) >= NO_LIMIT)
    ok &= check('옆 6 m(범위 밖) -> 상한 없음', tunnel_ped_cap(PATH, [Est(10.0, 6.0)], cap, 25.0, 5.0) >= NO_LIMIT)
    ok &= check('차 뒤 8 m -> 상한 없음', tunnel_ped_cap(PATH, [Est(-8.0, 0.0)], cap, 25.0, 5.0) >= NO_LIMIT)
    ok &= check('사람 없음 -> 상한 없음', tunnel_ped_cap(PATH, [], cap, 25.0, 5.0) >= NO_LIMIT)
    ok &= check('여럿 중 하나라도 범위 안이면 상한', abs(tunnel_ped_cap(PATH, [Est(40.0, 0.0), Est(12.0, 3.0)], cap, 25.0, 5.0) - cap) < 1e-9)

    print('\n전부 통과' if ok else '\n실패 있음')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
