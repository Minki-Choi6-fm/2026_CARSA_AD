"""Longitudinal MPC: a thin wrapper around the vendored
``build_longitudinal_mpc`` / ``build_mpc_speed_accel_refs`` /
``solve_longitudinal_mpc`` (CasADi + IPOPT).

Plant model: state ``[p, v, a]``, ``v_dot = a``, ``a_dot = (K*u - a)/tau``,
discretised exactly (zero-order hold). The FOT speed profile becomes the
``v_ref``/``a_ref`` sequence; the command is the first optimal ``u``.
"""

from __future__ import annotations

from typing import Optional

from fot_pp_mpc._vendor_loader import load_controllers_module
from fot_pp_mpc.config import LongitudinalMpcConfig


class LongitudinalMpcController:
    def __init__(self, config: LongitudinalMpcConfig) -> None:
        self.config = config
        _, self.longitudinal = load_controllers_module()
        self.mpc = self.longitudinal.build_longitudinal_mpc(
            K=config.gain_k,
            tau=config.time_constant_tau_s,
            dt=config.prediction_dt_s,
            N=config.horizon_steps,
            a_min=config.acceleration_min_mps2,
            a_max=config.acceleration_max_mps2,
        )

    def reset(self) -> None:
        for key in ("last_u", "last_X", "last_U"):
            self.mpc[key] = None

    def compute_acceleration(
        self,
        *,
        speed: float,
        actual_acceleration: float,
        speed_profile,
        v_max: float,
        d_safe: Optional[float] = None,
    ) -> float:
        """``d_safe``: how far [m] the ego may still travel (soft constraint);
        None disables it."""

        cfg = self.config
        v_ref, a_ref = self.longitudinal.build_mpc_speed_accel_refs(
            speed_profile,
            planner_dt=cfg.planner_dt_s,
            mpc_dt=cfg.prediction_dt_s,
            N=cfg.horizon_steps,
            fallback_speed=speed,
        )
        return float(
            self.longitudinal.solve_longitudinal_mpc(
                self.mpc,
                v=speed,
                a_actual=actual_acceleration,
                a_ref=a_ref,
                v_ref=v_ref,
                d_safe=cfg.inactive_gap_m if d_safe is None else d_safe,
                v_max=v_max,
            )
        )
