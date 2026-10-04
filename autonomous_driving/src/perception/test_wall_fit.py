#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""wall_fit 단위 테스트 (roscore 불필요). 합성 터널로 e_c/dpsi 복원과 장애물 내성을 본다."""
import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wall_fit  # noqa: E402


def tunnel_points(half_width=3.6, e_c=0.0, dpsi=0.0, noise=0.03, seed=1, left=True, right=True,
                  x_range=(-8.0, 30.0), step=0.25, obstacles=()):
    """차 프레임에서 터널을 만들고 lidar 프레임(x-1.4)으로 내보낸다.
    e_c: 차가 중심선 왼쪽으로 e_c 만큼 떨어져 있음. dpsi: 터널 축이 차 진행방향보다 왼쪽으로 dpsi 틀어짐."""
    rng = np.random.RandomState(seed)
    xs = np.arange(x_range[0], x_range[1], step)
    pts = []
    # 터널 좌표 (u 진행, v 왼쪽) -> 차 좌표: 차는 터널 v = e_c 위치, 축은 dpsi 만큼 회전
    c, s = math.cos(dpsi), math.sin(dpsi)
    for u in xs:
        for sign, on in ((+1, left), (-1, right)):
            if not on:
                continue
            v = sign * half_width - e_c
            x = u * c - v * s
            y = u * s + v * c
            for z in (0.0, 0.8, 1.6):
                pts.append((x, y + rng.randn() * noise, z))
    for (ox, oy, w, l) in obstacles:       # 터널 안의 직사각형 장애물 (차 좌표)
        for x in np.arange(ox, ox + l, 0.2):
            for y in (oy, oy + w):
                pts.append((x, y, 0.5))
        for y in np.arange(oy, oy + w, 0.2):
            pts.append((ox, y, 0.5))
    p = np.array(pts, dtype=np.float64)
    p[:, 0] -= wall_fit.LIDAR_X_FROM_REAR
    return p


class WallFitTest(unittest.TestCase):
    def test_centered(self):
        r = wall_fit.fit_walls(tunnel_points())
        self.assertTrue(r['valid'])
        self.assertEqual(r['sides'], 'both')
        self.assertAlmostEqual(r['e_c'], 0.0, delta=0.05)
        self.assertAlmostEqual(r['dpsi'], 0.0, delta=0.01)
        self.assertAlmostEqual(r['width'], 7.2, delta=0.1)

    def test_offset_and_heading(self):
        for e_c in (-1.2, 0.8, 2.0):
            for dpsi_deg in (-4.0, 0.0, 5.0):
                dpsi = math.radians(dpsi_deg)
                r = wall_fit.fit_walls(tunnel_points(e_c=e_c, dpsi=dpsi))
                self.assertTrue(r['valid'], (e_c, dpsi_deg))
                self.assertAlmostEqual(r['e_c'], e_c, delta=0.10, msg=(e_c, dpsi_deg))
                self.assertAlmostEqual(r['dpsi'], dpsi, delta=0.012, msg=(e_c, dpsi_deg))

    def test_obstacle_in_tunnel_is_ignored(self):
        # 앞 차선에 놓인 차 한 대 (4.5 x 1.9 m) 와 벽 옆에 붙은 콘 줄
        obs = [(12.0, -0.8, 1.9, 4.5)]
        r = wall_fit.fit_walls(tunnel_points(e_c=0.5, obstacles=obs))
        self.assertTrue(r['valid'])
        self.assertAlmostEqual(r['e_c'], 0.5, delta=0.1)

    def test_short_object_alone_is_not_a_wall(self):
        # 벽 없이 차 한 대만 옆에 있다: 짧아서 벽이 아니다
        pts = tunnel_points(left=False, right=False, obstacles=[(6.0, 2.5, 1.9, 4.5)])
        r = wall_fit.fit_walls(pts)
        self.assertFalse(r['valid'])

    def test_one_wall_needs_known_width(self):
        pts = tunnel_points(e_c=1.0, right=False)
        self.assertFalse(wall_fit.fit_walls(pts)['valid'])
        r = wall_fit.fit_walls(pts, known_width=7.2)
        self.assertTrue(r['valid'])
        self.assertEqual(r['sides'], 'left')
        self.assertAlmostEqual(r['e_c'], 1.0, delta=0.1)
        pts = tunnel_points(e_c=-1.4, left=False)
        r = wall_fit.fit_walls(pts, known_width=7.2)
        self.assertTrue(r['valid'])
        self.assertEqual(r['sides'], 'right')
        self.assertAlmostEqual(r['e_c'], -1.4, delta=0.1)

    def test_non_parallel_walls_rejected(self):
        a = tunnel_points(right=False, dpsi=math.radians(0.0))
        b = tunnel_points(left=False, dpsi=math.radians(6.0))
        r = wall_fit.fit_walls(np.vstack([a, b]))
        self.assertFalse(r['valid'])

    def test_empty(self):
        self.assertFalse(wall_fit.fit_walls(np.zeros((0, 3)))['valid'])


class AxisFromPathTest(unittest.TestCase):
    def _path(self, bearing_deg, straight_len, curve_deg_per_m=0.5, curve_len=40.0, lead_curve=0.0):
        """진입 전 곡선(lead_curve m) -> 직선(straight_len) -> 커브, 0.5 m 간격"""
        pts, x, y, h = [], 0.0, 0.0, math.radians(bearing_deg)
        step = 0.5
        L = lead_curve + straight_len + curve_len
        s = 0.0
        while s < L:
            pts.append((x, y))
            if s < lead_curve:
                h += math.radians(-0.4) * step
            elif s > lead_curve + straight_len:
                h += math.radians(curve_deg_per_m) * step
            x += math.cos(h) * step
            y += math.sin(h) * step
            s += step
        return np.array(pts)

    def test_axis_and_end(self):
        P = self._path(-152.0, 110.0)
        ax, end = wall_fit.axis_from_path(P, P[0, 0], P[0, 1], math.radians(-151.0))
        self.assertAlmostEqual(math.degrees(ax), -152.0, delta=0.2)
        self.assertAlmostEqual(end, 110.0, delta=4.0)

    def test_entry_in_curve_before_straight(self):
        P = self._path(-150.0, 105.0, lead_curve=15.0)    # 진입 직후 15 m 는 아직 곡선
        ax, end = wall_fit.axis_from_path(P, P[0, 0], P[0, 1], math.radians(-148.0))
        self.assertIsNotNone(ax)
        self.assertGreater(end, 100.0)

    def test_not_straight(self):
        P = self._path(-152.0, 20.0, curve_len=200.0)     # 직선이 20 m 뿐 - 터널 아님
        ax, end = wall_fit.axis_from_path(P, P[0, 0], P[0, 1], math.radians(-152.0))
        self.assertIsNone(ax)

    def test_wrong_direction_path_ignored(self):
        P = self._path(-152.0, 110.0)
        ax, end = wall_fit.axis_from_path(P, P[0, 0], P[0, 1], math.radians(28.0))   # 반대 방향 주행
        self.assertIsNone(ax)


if __name__ == '__main__':
    unittest.main()
