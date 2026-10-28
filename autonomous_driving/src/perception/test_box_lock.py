#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""box_lock 단위 테스트 (roscore 불필요). 서 있는 차에 다가가며 박스가 커지고 yaw가 흔들리는 상황을 흉내 낸다."""
import math
import os
import random
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import box_lock  # noqa: E402


def straight_path(yaw, n=200, step=1.0):
    return [(i * step * math.cos(yaw), i * step * math.sin(yaw)) for i in range(n)]


def approach(ego_speed=12.0, dt=0.1, car_len=4.5, car_wid=1.8, car_x=60.0, lat=-2.4, axis=0.3, noise_yaw_deg=25.0, seed=1):
    """축 방향 axis 로 달리는 내가 서 있는 차(앞 car_x m)에 다가간다. 반환: [(측정 중심, 측정 길이/폭/yaw, ego)]."""
    rnd = random.Random(seed)
    u, v = (math.cos(axis), math.sin(axis)), (-math.sin(axis), math.cos(axis))
    rows = []
    t, ex, ey = 0.0, 0.0, 0.0
    while car_x - (ex * u[0] + ey * u[1]) > 6.0:
        a_car = car_x - (ex * u[0] + ey * u[1])      # 내 기준 차 중심 앞 거리
        dist_rear = a_car - car_len / 2.0
        # 멀리서는 뒤쪽 면 일부만 보인다: 보이는 길이는 거리에 반비례해 짧아졌다가 가까워지면 전체가 보인다
        # 20 m 에서 0.8 m 만 보이다가 8 m 에서 전체가 보인다(이 구간에서 박스가 커지며 중심이 앞으로 이동)
        frac = min(1.0, max(0.0, (20.0 - dist_rear) / 12.0))
        seen_len = 0.8 + (car_len - 0.8) * frac
        # 보이는 부분의 중심은 가까운 면 + 보이는 길이/2
        c_a = dist_rear + seen_len / 2.0
        cx = ex + c_a * u[0] + (lat) * v[0]
        cy = ey + c_a * u[1] + (lat) * v[1]
        yaw = axis + math.radians(rnd.uniform(-noise_yaw_deg, noise_yaw_deg))
        sx, sy = seen_len + rnd.uniform(-0.3, 0.3), car_wid + rnd.uniform(-0.2, 0.2)
        rows.append((t, cx, cy, sx, sy, yaw, ex, ey))
        t += dt
        ex += ego_speed * dt * u[0]
        ey += ego_speed * dt * u[1]
    return rows


class BoxLockTest(unittest.TestCase):
    def test_path_axis_yaw(self):
        ax = box_lock.PathAxis(straight_path(0.5))
        self.assertTrue(ax.valid())
        self.assertAlmostEqual(ax.yaw_at(20.0, 20.0 * math.tan(0.5) + 0.0), 0.5, delta=0.01)

    def test_stationary_car_center_is_stable_while_approaching(self):
        axis = 0.3
        rows = approach(axis=axis)
        st = box_lock.LockState()
        raw, locked = [], []
        for t, cx, cy, sx, sy, yaw, ex, ey in rows:
            raw.append((cx, cy))
            lx, ly, ls, lw, ly_yaw = box_lock.lock_measurement(cx, cy, sx, sy, yaw, ex, ey, axis, st)
            locked.append((lx, ly))
        raw, locked = np.array(raw), np.array(locked)

        def apparent_speed(p):
            # 0.5 초 간격 변위로 본 속도(트래커 칼만필터가 하는 평활화를 흉내): 프레임 노이즈가 아니라 체계적 이동을 본다
            k = 5
            d = np.hypot(p[k:, 0] - p[:-k, 0], p[k:, 1] - p[:-k, 1]) / (0.1 * k)
            return d.max()
        # 원본 중심은 다가가는 동안 크게 움직여 보이고, 고정하면 거의 움직이지 않아야 한다(서 있는 차: 5 km/h = 1.4 m/s 미만)
        self.assertGreater(apparent_speed(raw), 0.8)
        self.assertLess(apparent_speed(locked[10:]), 0.7)      # 서 있다고 보는 기준(5 km/h = 1.4 m/s)보다 한참 아래

    def test_locked_center_converges_to_true_center(self):
        axis = 0.3
        rows = approach(axis=axis)
        st = box_lock.LockState()
        u, v = (math.cos(axis), math.sin(axis)), (-math.sin(axis), math.cos(axis))
        for t, cx, cy, sx, sy, yaw, ex, ey in rows:
            lx, ly, ls, lw, _ = box_lock.lock_measurement(cx, cy, sx, sy, yaw, ex, ey, axis, st)
        true_x, true_y = 60.0 * u[0] - 2.4 * v[0], 60.0 * u[1] - 2.4 * v[1]
        self.assertLess(math.hypot(lx - true_x, ly - true_y), 0.9)      # 마지막(가까울 때) 중심 오차
        self.assertAlmostEqual(ls, 4.5, delta=0.8)                      # 저장한 길이가 실제 길이에 근접

    def test_length_cap(self):
        st = box_lock.LockState()
        box_lock.lock_measurement(20.0, 0.0, 12.0, 2.0, 0.0, 0.0, 0.0, 0.0, st)   # 두 물체가 붙은 큰 클러스터
        self.assertLessEqual(st.length, box_lock.MAX_LEN_M + 1e-9)

    def test_side_does_not_flip_when_passing_alongside(self):
        st = box_lock.LockState()
        box_lock.lock_measurement(10.0, -3.0, 4.0, 1.8, 0.0, 0.0, 0.0, 0.0, st)   # 앞
        self.assertEqual(st.side, 1)
        box_lock.lock_measurement(0.5, -3.0, 4.0, 1.8, 0.0, 0.0, 0.0, 0.0, st)    # 나란히(|a| < 3): 유지
        self.assertEqual(st.side, 1)
        box_lock.lock_measurement(-6.0, -3.0, 4.0, 1.8, 0.0, 0.0, 0.0, 0.0, st)   # 뒤로 완전히 지나감
        self.assertEqual(st.side, -1)


if __name__ == '__main__':
    unittest.main()
