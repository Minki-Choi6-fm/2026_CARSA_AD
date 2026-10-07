"""Minimal offline plant for trying the controller without a simulator.

Kinematic bicycle about the geometric centre (rear axle at wheelbase/2
behind it, as Pure Pursuit assumes) plus the same first-order-lag
longitudinal response the MPC models (``a_dot = (K*u - a)/tau``). It is a
sanity-check plant only: no tyre slip, no actuator limits beyond clipping,
and not a stand-in for MORAI's vehicle dynamics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from fot_pp_mpc import EgoState, Obstacle


@dataclass
class KinematicVehicle:
    x: float
    y: float
    yaw: float
    speed: float
    wheelbase_m: float
    max_steer_rad: float
    accel: float = 0.0
    gain_k: float = 1.0
    time_constant_tau_s: float = 1.0

    def step(self, accel_cmd: float, steer_cmd: float, dt: float) -> None:
        steer = float(np.clip(steer_cmd, -self.max_steer_rad, self.max_steer_rad))
        self.accel += (self.gain_k * float(accel_cmd) - self.accel) / self.time_constant_tau_s * dt
        beta = math.atan(0.5 * math.tan(steer))
        self.x += self.speed * math.cos(self.yaw + beta) * dt
        self.y += self.speed * math.sin(self.yaw + beta) * dt
        self.yaw += self.speed * math.sin(beta) / (0.5 * self.wheelbase_m) * dt
        self.speed = max(self.speed + self.accel * dt, 0.0)
        if self.speed == 0.0 and self.accel < 0.0:
            self.accel = 0.0

    def state(self) -> EgoState:
        return EgoState(x=self.x, y=self.y, yaw=self.yaw, speed=self.speed, accel=self.accel)


@dataclass
class PathFollowingVehicle:
    """Another road user moving along a path at a (settable) constant speed
    and lateral offset - e.g. the car being overtaken."""

    path: object
    s: float
    d: float
    speed: float
    length: float
    width: float

    def step(self, dt: float) -> None:
        self.s += self.speed * dt

    def pose(self) -> tuple[float, float, float]:
        heading = self.path.heading_at(self.s)
        x, y = self.path.position_at(self.s)
        return x - self.d * math.sin(heading), y + self.d * math.cos(heading), heading

    def as_obstacle(self) -> Obstacle:
        x, y, heading = self.pose()
        return Obstacle(x=x, y=y, yaw=heading, length=self.length, width=self.width)


def box_corners(x: float, y: float, yaw: float, length: float, width: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    half = np.array([[0.5, 0.5], [0.5, -0.5], [-0.5, -0.5], [-0.5, 0.5]]) * [length, width]
    return np.array([x, y]) + half @ np.array([[c, s], [-s, c]])


def _point_segment_distance(p, a, b) -> float:
    ab = b - a
    t = float(np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-12), 0.0, 1.0))
    return float(np.hypot(*(p - (a + t * ab))))


def _overlap(a: np.ndarray, b: np.ndarray) -> bool:
    for poly in (a, b):
        for i in range(4):
            edge = poly[(i + 1) % 4] - poly[i]
            axis = np.array([-edge[1], edge[0]])
            pa, pb = a @ axis, b @ axis
            if pa.max() < pb.min() or pb.max() < pa.min():
                return False
    return True


def box_clearance(a: np.ndarray, b: np.ndarray) -> float:
    """Distance between two convex quadrilaterals; 0 when they overlap."""

    if _overlap(a, b):
        return 0.0
    a_to_b = min(_point_segment_distance(p, b[i], b[(i + 1) % 4]) for p in a for i in range(4))
    b_to_a = min(_point_segment_distance(p, a[i], a[(i + 1) % 4]) for p in b for i in range(4))
    return min(a_to_b, b_to_a)


def clearance(vehicle: KinematicVehicle, length: float, width: float, obstacle: Obstacle) -> float:
    ego_box = box_corners(vehicle.x, vehicle.y, vehicle.yaw, length, width)
    ob_box = box_corners(obstacle.x, obstacle.y, obstacle.yaw, obstacle.length, obstacle.width)
    return box_clearance(ego_box, ob_box)
