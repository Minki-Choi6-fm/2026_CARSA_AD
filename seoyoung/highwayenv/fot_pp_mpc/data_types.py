"""Simulator-agnostic inputs/outputs. SI units, map frame, yaw CCW from +x."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class EgoState:
    """Ego pose/speed at the vehicle's geometric centre.

    Pure Pursuit derives the rear axle as ``(x, y) - wheelbase/2`` along
    ``yaw``, so ``(x, y)`` must be the centre point, not the rear axle.
    ``accel`` is the measured longitudinal acceleration; it seeds the MPC's
    first-order-lag state.
    """

    x: float
    y: float
    yaw: float
    speed: float
    accel: float = 0.0


@dataclass(frozen=True)
class Obstacle:
    """One obstacle box, treated as *static* for the current planning tick."""

    x: float
    y: float
    yaw: float
    length: float
    width: float


@dataclass(frozen=True)
class ControlCommand:
    accel_mps2: float
    steer_rad: float


@dataclass
class PlanInfo:
    """What the last planning tick did.

    ``source`` is one of:

    - ``"fot"``: FOT found a trajectory; it is now being tracked.
    - ``"previous_plan_kept"``: FOT failed; the last trajectory is kept.
    - ``"fallback_centerline"``: the very first FOT call failed; lane
      centreline at the cruise speed.
    - ``"standstill_start"``: FOT failed while (nearly) stopped; lane
      centreline with a ramp-up speed profile (see ``FotPpMpcController``).
    """

    time_s: float
    source: str
    ego_s: float
    ego_d: float
    cruise_speed_mps: float
    planning_time_ms: float
    n_obstacles: int
    n_feasible: float
    selected_df: Optional[float]
    diagnostics: dict = field(default_factory=dict, repr=False)
