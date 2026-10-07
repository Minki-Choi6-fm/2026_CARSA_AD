"""Rear-axle Pure Pursuit: a thin wrapper around the vendored
``select_lateral_steer(mode="rear_axle_pure_pursuit", ...)``.

The vendored function derives the rear axle from ``wheelbase``, handles an
open path, and applies ``max_steer`` and the optional steering-rate limit
itself; this wrapper only carries ``previous_steer`` between calls.
"""

from __future__ import annotations

from fot_pp_mpc._vendor_loader import load_controllers_module
from fot_pp_mpc.config import PurePursuitConfig, VehicleConfig


class PurePursuitController:
    def __init__(self, config: PurePursuitConfig, vehicle: VehicleConfig) -> None:
        self.config = config
        self.vehicle = vehicle
        self.lateral, _ = load_controllers_module()
        self.previous_steer_rad = 0.0
        self.last_diagnostics: dict = {}

    def reset(self, initial_steer_rad: float = 0.0) -> None:
        self.previous_steer_rad = float(initial_steer_rad)
        self.last_diagnostics = {}

    def compute_steering(
        self, *, x: float, y: float, yaw: float, speed: float, path_x, path_y, control_dt: float
    ) -> float:
        cfg = self.config
        steering, diagnostics = self.lateral.select_lateral_steer(
            "rear_axle_pure_pursuit",
            float(x),
            float(y),
            float(yaw),
            path_x,
            path_y,
            speed=float(speed),
            minimum_preview=cfg.minimum_preview_m,
            preview_ttc=cfg.preview_ttc_s,
            wheelbase=self.vehicle.wheelbase_m,
            max_steer=self.vehicle.max_steer_rad,
            previous_steer=self.previous_steer_rad,
            steering_rate_limit=cfg.steering_rate_limit_rad_s,
            control_dt=control_dt,
            target_method=cfg.target_method,
            return_diagnostics=True,
        )
        self.previous_steer_rad = float(steering)
        self.last_diagnostics = diagnostics
        return float(steering)
