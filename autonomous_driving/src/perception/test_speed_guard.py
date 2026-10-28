#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""speed_guard 단위 테스트 (roscore 불필요)."""
import math
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import speed_guard  # noqa: E402

DT = 0.1


def run(guard, samples):
    """samples: [(x, y, raw_vx, raw_vy)] 를 DT 간격으로 넣고 발행 속도 [(vx, vy)] 를 돌려준다."""
    out = []
    for i, (x, y, vx, vy) in enumerate(samples):
        v = guard.update(i * DT, x, y, vx, vy)
        out.append((v[0], v[1]))
    return out


def kmh(v):
    return math.hypot(*v) * 3.6


class SpeedGuardTest(unittest.TestCase):
    def test_stationary_car_with_noisy_speed_is_pinned_to_zero(self):
        rnd = random.Random(3)
        g = speed_guard.SpeedGuard(speed_guard.Params(), 0.0, 0.0)
        # 위치는 0.3 m 안에서 흔들리고 필터 속도는 1~7 km/h 로 튄다
        samples = [(rnd.uniform(-0.15, 0.15), rnd.uniform(-0.15, 0.15), rnd.choice([0.3, 2.0, 0.6, 1.0]), 0.0) for _ in range(60)]
        out = run(g, samples)
        self.assertTrue(g.latched)
        self.assertEqual(max(kmh(v) for v in out[30:]), 0.0)

    def test_spike_is_rate_limited_before_latch(self):
        p = speed_guard.Params()
        g = speed_guard.SpeedGuard(p, 0.0, 0.0)
        # 움직이는 차(5 m/s 이동으로 창 범위가 큼 -> 정지로 고정 안 됨)의 속도가 한 프레임에 5 -> 12 m/s 로 튄다
        samples = [(i * 0.5, 0.0, 5.0, 0.0) for i in range(12)] + [(6.0, 0.0, 12.0, 0.0)] + [(6.5, 0.0, 5.0, 0.0)] * 3
        out = run(g, samples)
        step_up = out[12][0] - out[11][0]
        self.assertLessEqual(step_up, p.a_up * DT + 1e-9)

    def test_fast_new_track_is_not_throttled(self):
        g = speed_guard.SpeedGuard(speed_guard.Params(), 0.0, 0.0)
        out = run(g, [(i * 2.8, 0.0, 28.0, 0.0) for i in range(10)])
        self.assertAlmostEqual(out[3][0], 28.0, places=6)       # 워밍업 동안은 필터 속도 그대로

    def test_start_from_standstill_releases_latch(self):
        g = speed_guard.SpeedGuard(speed_guard.Params(), 0.0, 0.0)
        samples = [(0.0, 0.0, 0.0, 0.0)] * 40
        x, v = 0.0, 0.0
        for _ in range(40):                      # 2 m/s^2 로 출발
            v += 2.0 * DT
            x += v * DT
            samples.append((x, 0.0, v, 0.0))
        out = run(g, samples)
        self.assertGreater(kmh(out[-1]), 10.0)
        self.assertFalse(g.latched)

    def test_braking_follows_quickly(self):
        p = speed_guard.Params()
        g = speed_guard.SpeedGuard(p, 0.0, 0.0)
        samples = [(i * 2.0, 0.0, 20.0, 0.0) for i in range(12)] + [(24.0 + i, 0.0, 10.0, 0.0) for i in range(5)]
        out = run(g, samples)
        drop = out[11][0] - out[12][0]
        self.assertGreater(drop, p.a_up * DT)             # 내려갈 때는 올라갈 때보다 빨리 따라간다
        self.assertLessEqual(drop, p.a_down * DT + 1e-9)


if __name__ == '__main__':
    unittest.main()
