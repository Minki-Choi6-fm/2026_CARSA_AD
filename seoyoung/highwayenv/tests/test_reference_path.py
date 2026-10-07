import math

import numpy as np
import pytest

from fot_pp_mpc import ReferencePath


def straight():
    x = np.arange(0.0, 50.0, 0.5)
    return ReferencePath(x, np.zeros_like(x))


def circle(radius=20.0, spacing=0.25):
    theta = np.arange(0.0, 2.0 * math.pi, spacing / radius)
    return ReferencePath(radius * np.cos(theta), radius * np.sin(theta), closed=True)


def test_left_of_travel_is_positive_d():
    path = straight()
    assert path.project(10.0, 1.5).d == pytest.approx(1.5)
    assert path.project(10.0, -2.0).d == pytest.approx(-2.0)
    assert path.project(10.0, 1.5).s == pytest.approx(10.0)


def test_open_path_extends_straight_past_both_ends():
    path = straight()
    end = path.length
    assert path.position_at(end + 10.0) == pytest.approx([end + 10.0, 0.0])
    assert path.position_at(-5.0) == pytest.approx([-5.0, 0.0])
    p = path.project(end + 7.0, 0.3)
    assert p.s == pytest.approx(end + 7.0)
    assert p.d == pytest.approx(0.3)


def test_closed_path_wraps():
    path = circle()
    assert path.length == pytest.approx(2.0 * math.pi * 20.0, rel=1e-3)
    assert path.position_at(path.length + 1.0) == pytest.approx(path.position_at(1.0))
    assert path.signed_delta(1.0, path.length - 1.0) == pytest.approx(2.0)
    assert path.signed_delta(path.length - 1.0, 1.0) == pytest.approx(-2.0)


def test_circle_projection_matches_geometry():
    # Counter-clockwise circle: the centre is to the left, so points inside have d > 0.
    path = circle()
    p = path.project(0.0, 18.0)
    assert p.d == pytest.approx(2.0, abs=1e-3)
    assert p.s == pytest.approx(0.25 * path.length, rel=1e-3)


def test_hint_keeps_projection_on_the_nearby_branch():
    # A hairpin: two parallel legs 4 m apart. Without a hint the nearest
    # leg wins; with a hint near the first leg, the first leg is kept.
    leg = np.arange(0.0, 40.0, 0.5)
    x = np.concatenate([leg, 40.0 + 2.0 * np.sin(np.linspace(0, math.pi, 13))[1:-1], leg[::-1]])
    y = np.concatenate([np.zeros_like(leg), 2.0 - 2.0 * np.cos(np.linspace(0, math.pi, 13))[1:-1], np.full_like(leg, 4.0)])
    path = ReferencePath(x, y)
    free = path.project(20.0, 2.6)
    hinted = path.project(20.0, 2.6, s_hint=20.0, fallback_distance_m=5.0)
    assert free.s > 40.0
    assert hinted.s == pytest.approx(20.0)


def test_from_file_skips_header(tmp_path):
    csv = tmp_path / "path.csv"
    csv.write_text("x,y,z,yaw\n0,0,0,0\n1,0,0,0\n2,0,0,0\n")
    path = ReferencePath.from_file(csv)
    assert path.length == pytest.approx(2.0)
