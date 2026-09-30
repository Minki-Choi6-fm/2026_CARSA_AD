"""Closed-loop checks on the offline kinematic plant (examples/kinematic_sim.py)."""

import math

import numpy as np
import pytest

from fot_pp_mpc import ControllerConfig, EgoState, FotPpMpcController, Obstacle, ReferencePath, VehicleConfig
from kinematic_sim import KinematicVehicle, clearance

VEHICLE = VehicleConfig(length_m=4.6, width_m=1.9, wheelbase_m=3.0, max_steer_rad=0.6)
DT = 0.02


def curve_path():
    """30 m straight, then a 90 deg left turn of R = 20 m, then 60 m straight."""

    radius = 20.0
    pts = [(x, 0.0) for x in np.arange(0.0, 30.0, 0.5)]
    pts += [(30.0 + radius * math.sin(a), radius * (1 - math.cos(a))) for a in np.arange(0.0, math.pi / 2, 0.5 / radius)]
    pts += [(50.0, 20.0 + y) for y in np.arange(0.0, 60.0, 0.5)]
    xy = np.asarray(pts)
    return ReferencePath(xy[:, 0], xy[:, 1])


def make(path, speed=0.0, s0=2.0, **config_kwargs):
    controller = FotPpMpcController(ControllerConfig(vehicle=VEHICLE, **config_kwargs), path)
    x, y = path.position_at(s0)
    ego = KinematicVehicle(x=float(x), y=float(y), yaw=path.heading_at(s0), speed=speed,
                           wheelbase_m=VEHICLE.wheelbase_m, max_steer_rad=VEHICLE.max_steer_rad)
    return controller, ego


def drive(controller, ego, duration_s, t0=0.0, obstacles=(), target=None):
    t = t0
    for _ in range(int(round(duration_s / DT))):
        cmd = controller.step(t, ego.state(), obstacles, target_speed_mps=target)
        ego.step(cmd.accel_mps2, cmd.steer_rad, DT)
        t += DT
        for ob in obstacles:
            assert clearance(ego, VEHICLE.length_m, VEHICLE.width_m, ob) > 0.0, f"collision at t={t:.2f}"
    return t


def test_follows_curve_holding_speed():
    # The straight -> R 20 m step in curvature makes Pure Pursuit cut the
    # corner (~0.7 m at 5 m/s with the default 2 s preview); FOT then brings
    # the ego back to the centreline over its 4-5 s lateral horizon.
    path = curve_path()
    controller, ego = make(path, speed=5.0)
    t, max_abs_d = 0.0, 0.0
    for _ in range(18):
        t = drive(controller, ego, 1.0, t0=t)
        max_abs_d = max(max_abs_d, abs(path.project(ego.x, ego.y, ego.yaw).d))
    p = path.project(ego.x, ego.y, ego.yaw)
    assert p.s > 85.0  # through the whole turn
    assert max_abs_d < 1.0
    assert abs(p.d) < 0.3
    assert ego.speed == pytest.approx(5.0, abs=0.3)


def test_avoids_static_obstacle_on_curve_and_returns_to_lane():
    path = curve_path()
    controller, ego = make(path, speed=5.0)
    x, y = path.position_at(45.0)
    obstacle = Obstacle(x=float(x), y=float(y), yaw=path.heading_at(45.0), length=4.6, width=1.9)
    drive(controller, ego, 20.0, obstacles=[obstacle])
    p = path.project(ego.x, ego.y, ego.yaw)
    assert p.s > 90.0
    assert abs(p.d) < 0.3


def test_restarts_when_fot_fails_at_standstill():
    """Reproduces the deadlock the standstill_start branch exists for: the
    last successful plan is a "stay stopped" profile, then FOT fails at
    near-zero speed (as measured on curves at v0 = 0.02 m/s)."""

    path = curve_path()
    controller, ego = make(path)
    controller.fot = _StopsThenFailsBelowSpeed(controller.fot, 0.05)
    controller.plan(0.0, ego.state(), target_speed_mps=5.0)
    assert controller.last_plan.source == "fot"
    assert np.allclose(controller.planned_speed_profile, 0.0)

    drive(controller, ego, 5.0, t0=0.02, target=5.0)
    assert any(info.source == "standstill_start" for info in controller.plan_history)
    assert ego.speed > 1.0
    assert path.project(ego.x, ego.y, ego.yaw).s > 5.0


@pytest.mark.xfail(
    strict=True,
    reason="known limitation: fot_rev0 restarts its longitudinal quartic from zero "
    "acceleration every replan, so speed changes are tracked very slowly (README)",
)
def test_reaches_new_target_speed_within_six_seconds():
    path = curve_path()
    controller, ego = make(path)
    drive(controller, ego, 6.0, target=5.0)
    assert ego.speed > 4.5


def test_standstill_start_does_not_drive_into_a_blocking_obstacle():
    """FOT is made to fail every call; the centreline ramp-up must still
    stop short of an obstacle sitting on the centreline (MPC gap bound)."""

    path = curve_path()
    controller, ego = make(path)
    controller.fot = _AlwaysFailingPlanner()
    x, y = path.position_at(20.0)
    obstacle = Obstacle(x=float(x), y=float(y), yaw=0.0, length=4.6, width=1.9)
    drive(controller, ego, 15.0, obstacles=[obstacle], target=5.0)
    assert controller.last_plan.source in ("standstill_start", "previous_plan_kept")
    assert ego.speed < 0.5
    assert clearance(ego, VEHICLE.length_m, VEHICLE.width_m, obstacle) > 1.0


class _AlwaysFailingPlanner:
    def plan_once_lane_ref(self, **_):
        return None, None, None


class _StopsThenFailsBelowSpeed:
    """First call: the real plan with a "stay stopped" speed profile. Later
    calls: no feasible candidate below ``speed``, the real planner above it."""

    def __init__(self, planner, speed):
        self.planner = planner
        self.speed = speed
        self.calls = 0

    def plan_once_lane_ref(self, **kwargs):
        self.calls += 1
        path_xy, profile, accel = self.planner.plan_once_lane_ref(**kwargs)
        if self.calls == 1:
            return path_xy, np.zeros_like(profile), np.zeros_like(accel)
        if kwargs["v_current"] < self.speed:
            return None, None, None
        return path_xy, profile, accel


def test_speed_target_above_max_speed_is_clipped_with_warning():
    path = curve_path()
    controller, _ = make(path)
    with pytest.warns(UserWarning):
        info = controller.plan(0.0, EgoState(x=2.0, y=0.0, yaw=0.0, speed=0.0), target_speed_mps=50.0)
    assert info.cruise_speed_mps == pytest.approx(controller.config.fot_kwargs["max_speed"])
