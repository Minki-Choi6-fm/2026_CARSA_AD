"""Controller configuration.

Default values are the ones validated closed-loop in the HighwayEnv
curve-avoidance study (single static obstacle, 3.0-6.5 m/s, 3.5 m lanes).
They are a starting point, not values known to be right for another
simulator or speed range - see README for which ones must be re-derived.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class VehicleConfig:
    """Physical vehicle constants. Deliberately has no defaults: these must
    come from the target vehicle's spec sheet, never from HighwayEnv."""

    length_m: float
    width_m: float
    wheelbase_m: float
    max_steer_rad: float


# The HighwayEnv vehicle the defaults below were validated with. Its
# wheelbase equals its body length because HighwayEnv's bicycle model uses
# Vehicle.LENGTH as the wheelbase - not a realistic car.
HIGHWAY_ENV_VEHICLE = VehicleConfig(
    length_m=5.0, width_m=2.0, wheelbase_m=5.0, max_steer_rad=math.pi / 4.0
)


@dataclass(frozen=True)
class PurePursuitConfig:
    minimum_preview_m: float = 2.0
    preview_ttc_s: float = 2.0
    steering_rate_limit_rad_s: Optional[float] = None
    target_method: str = "circle_intersection"


@dataclass(frozen=True)
class LongitudinalMpcConfig:
    """``gain_k``/``time_constant_tau_s`` are the MPC's plant model
    ``a_dot = (K*u - a)/tau`` (u = commanded acceleration). They must match
    how the target vehicle actually responds to an acceleration command."""

    gain_k: float = 1.0
    time_constant_tau_s: float = 1.0
    prediction_dt_s: float = 0.1
    horizon_steps: int = 20
    acceleration_min_mps2: float = -5.0
    acceleration_max_mps2: float = 5.0
    # fot_rev0 samples its speed profile every 0.2 s (hardcoded inside
    # plan_once_lane_ref); not a tuning knob.
    planner_dt_s: float = 0.2
    # Gap bound handed to the MPC when no front-gap constraint applies.
    inactive_gap_m: float = 80.0


# plan_once_lane_ref keyword arguments. Everything not listed keeps
# fot_rev0's own default.
RECOMMENDED_FOT_KWARGS: dict = {
    "reference_bc_type": "not-a-knot",
    "max_speed": 9.0,
    "d_min": -0.55,
    "d_max": 4.05,
    "n_df": 21,
    "lateral_grid_anchor": "target",
    "collision_margin": 0.8,
    "max_accel": 5.0,
}


@dataclass(frozen=True)
class ControllerConfig:
    vehicle: VehicleConfig
    fot_kwargs: dict = field(default_factory=lambda: dict(RECOMMENDED_FOT_KWARGS))
    planning_frequency_hz: float = 10.0
    control_frequency_hz: float = 50.0
    pure_pursuit: PurePursuitConfig = field(default_factory=PurePursuitConfig)
    longitudinal_mpc: LongitudinalMpcConfig = field(default_factory=LongitudinalMpcConfig)
    # Cruise speed handed to FOT. None keeps the current speed (at least
    # 1 m/s), which is what the validated HighwayEnv expert did. Can also be
    # overridden per call.
    target_speed_mps: Optional[float] = None
    # Local reference polyline handed to FOT: sampled every
    # ``reference_spacing_m`` along the path, long enough to cover the
    # longest FOT horizon plus ``reference_margin_m``.
    reference_spacing_m: float = 1.0
    reference_margin_m: float = 10.0
    # Obstacles passed to FOT: from ``obstacle_behind_m`` behind the ego to
    # ``obstacle_ahead_m`` ahead of it (None = the local reference length),
    # and within ``obstacle_lateral_m`` of the reference path.
    obstacle_behind_m: float = 10.0
    obstacle_ahead_m: Optional[float] = None
    obstacle_lateral_m: float = 10.0
    # Below this speed a failed FOT call switches to a lane-centreline
    # ramp-up instead of keeping the previous plan (see controller docstring).
    restart_speed_floor_mps: float = 0.3

    @property
    def planning_dt_s(self) -> float:
        return 1.0 / self.planning_frequency_hz

    @property
    def control_dt_s(self) -> float:
        return 1.0 / self.control_frequency_hz
