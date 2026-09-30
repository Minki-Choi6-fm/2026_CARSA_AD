"""FOT (10 Hz, cached) -> Pure Pursuit + longitudinal MPC (every call).

Port of the HighwayEnv curve-avoidance ``ExpertPolicy`` with the simulator
coupling removed. With a single obstacle, ``target_speed_mps=None`` and the
HighwayEnv vehicle/obstacle-range settings it issues the same commands as
the original (checked lock-step by the research repo's
``scripts/expert/verify_morai_equivalence.py``). Differences from the
original, none of which change what FOT/PP/MPC themselves compute:

- Any number of obstacles (fot_rev0 takes one box size per call, so the
  largest length/width among them is used for all - conservative).
- A settable cruise speed (the original always held the current speed).
- ``standstill_start``: fot_rev0 intermittently finds no feasible candidate
  at near-zero speed (measured: 0 feasible at v0 = 0.02 m/s on an R=20 m
  curve, feasible again from 0.05 m/s). The original then kept its previous
  plan, which after a stop is a "stay at 0" profile - the vehicle never
  restarts. Here, a failed FOT call below ``restart_speed_floor_mps``
  instead tracks the lane centreline with a speed ramp (at the MPC's
  acceleration limit, capped at the cruise speed), and the MPC's own gap
  constraint (vendored ``compute_front_gap``) keeps the ego short of any
  obstacle sitting on that centreline.
"""

from __future__ import annotations

import threading
import time
import warnings
from collections import deque
from typing import Optional, Sequence

import numpy as np

from fot_pp_mpc._vendor_loader import load_fot_module
from fot_pp_mpc.config import ControllerConfig
from fot_pp_mpc.data_types import ControlCommand, EgoState, Obstacle, PlanInfo
from fot_pp_mpc.longitudinal_mpc import LongitudinalMpcController
from fot_pp_mpc.pure_pursuit import PurePursuitController

# fot_rev0's own default terminal times, used when fot_kwargs does not set
# terminal_time_grid.
_DEFAULT_TERMINAL_TIMES = (4.0, 4.5, 5.0)


class FotPpMpcController:
    """Call ``step()`` once per control tick with a monotonic time ``t`` [s].

    ``step`` replans with FOT when a planning tick is due, then always runs
    Pure Pursuit + MPC on the current plan. ``plan`` and ``control`` can also
    be called from two different threads (e.g. a 10 Hz and a 50 Hz ROS
    timer): FOT runs outside the lock and only the hand-over of the new plan
    is locked, so a slow FOT call does not stall control.
    """

    def __init__(self, config: ControllerConfig, path) -> None:
        self.config = config
        self.path = path
        self.fot = load_fot_module()
        self.pp = PurePursuitController(config.pure_pursuit, config.vehicle)
        self.mpc = LongitudinalMpcController(config.longitudinal_mpc)
        self._ego_size = (config.vehicle.length_m, config.vehicle.width_m)
        self._max_speed = float(config.fot_kwargs.get("max_speed", 9.0))
        self._warned_speed_clip = False
        self._lock = threading.Lock()
        self.plan_history: deque = deque(maxlen=600)
        self.reset()

    def reset(self) -> None:
        self.pp.reset()
        self.mpc.reset()
        self._path_xy: Optional[tuple[np.ndarray, np.ndarray]] = None
        self._speed_profile: Optional[np.ndarray] = None
        self._gap_limit_m: Optional[float] = None
        self._source: Optional[str] = None
        self._next_plan_time: Optional[float] = None
        self._last_plan_time: Optional[float] = None
        # Continuity across FOT replans: the previous plan's lateral quintic
        # (evaluated "now" for d0_dot/d0_ddot) and its selected terminal
        # offset (fot_rev0's own df hysteresis).
        self._previous_lateral_poly: Optional[tuple] = None
        self._previous_poly_time: Optional[float] = None
        self._previous_selected_df: Optional[float] = None
        self._s_hint: Optional[float] = None
        self.last_plan: Optional[PlanInfo] = None
        self.plan_history.clear()

    # ------------------------------------------------------------------
    @property
    def planned_path(self) -> Optional[tuple[np.ndarray, np.ndarray]]:
        """The ``(x, y)`` trajectory currently tracked (for visualisation)."""

        return self._path_xy

    @property
    def planned_speed_profile(self) -> Optional[np.ndarray]:
        """Speeds [m/s] every 0.2 s along ``planned_path``."""

        return self._speed_profile

    # ------------------------------------------------------------------
    def step(
        self,
        t: float,
        ego: EgoState,
        obstacles: Sequence[Obstacle] = (),
        target_speed_mps: Optional[float] = None,
    ) -> ControlCommand:
        if self._plan_due(t):
            self.plan(t, ego, obstacles, target_speed_mps)
        return self.control(ego)

    def _plan_due(self, t: float) -> bool:
        if self._path_xy is None or self._next_plan_time is None:
            return True
        if self._last_plan_time is not None and t < self._last_plan_time:
            return True  # clock jumped backwards (e.g. simulator reset)
        return t >= self._next_plan_time

    def control(self, ego: EgoState) -> ControlCommand:
        with self._lock:
            path_xy, speed_profile, gap_limit = self._path_xy, self._speed_profile, self._gap_limit_m
        if path_xy is None:
            raise RuntimeError("plan() must run before control()")
        path_x, path_y = path_xy
        steering = self.pp.compute_steering(
            x=ego.x,
            y=ego.y,
            yaw=ego.yaw,
            speed=ego.speed,
            path_x=path_x,
            path_y=path_y,
            control_dt=self.config.control_dt_s,
        )
        acceleration = self.mpc.compute_acceleration(
            speed=float(ego.speed),
            actual_acceleration=float(ego.accel),
            speed_profile=speed_profile,
            v_max=self._max_speed,
            d_safe=gap_limit,
        )
        return ControlCommand(accel_mps2=acceleration, steer_rad=steering)

    # ------------------------------------------------------------------
    def plan(
        self,
        t: float,
        ego: EgoState,
        obstacles: Sequence[Obstacle] = (),
        target_speed_mps: Optional[float] = None,
    ) -> PlanInfo:
        t = float(t)
        if self._last_plan_time is not None and t < self._last_plan_time:
            self._clear_fot_continuity()

        projection = self.path.project(ego.x, ego.y, ego.yaw, s_hint=self._s_hint)
        self._s_hint = projection.s
        ego_s, ego_d = float(projection.s), float(projection.d)

        fot_kwargs = dict(self.config.fot_kwargs)
        terminal_times = tuple(fot_kwargs.get("terminal_time_grid") or _DEFAULT_TERMINAL_TIMES)
        v_cruise = self._cruise_speed(ego.speed, target_speed_mps)
        window_m = (
            max(float(ego.speed), v_cruise, 1.0) * max(terminal_times)
            + self.config.reference_margin_m
        )
        rx, ry, rs = self._local_reference(ego_s, window_m)
        nearby = self._nearby_obstacles(obstacles, ego, ego_s, window_m)
        obs_frenet, obs_cartesian, obs_size = self._fot_obstacle_inputs(nearby)
        d0_dot, d0_ddot = self._inherited_lateral_state(t)

        start = time.perf_counter()
        path_xy, speed_profile, _ = self.fot.plan_once_lane_ref(
            di=ego_d,
            rx=rx,
            ry=ry,
            rs=rs,
            obs_frenet=obs_frenet,
            obs_cartesian=obs_cartesian,
            ego_heading=float(ego.yaw),
            ego_size=self._ego_size,
            obs_size=obs_size,
            v_current=float(ego.speed),
            v_cruise=v_cruise,
            d0_dot=d0_dot,
            d0_ddot=d0_ddot,
            previous_df=self._previous_selected_df,
            **fot_kwargs,
        )
        planning_time_ms = (time.perf_counter() - start) * 1000.0
        diagnostics = dict(getattr(self.fot.plan_once_lane_ref, "last_diagnostics", {}))

        floor = self.config.restart_speed_floor_mps
        with self._lock:
            if path_xy is not None:
                source = "fot"
                self._path_xy = (np.asarray(path_xy[0]), np.asarray(path_xy[1]))
                self._speed_profile = np.asarray(speed_profile)
                self._gap_limit_m = None
                self._previous_lateral_poly = diagnostics.get("lateral_polynomial")
                self._previous_poly_time = t
                self._previous_selected_df = diagnostics.get("selected_df")
            elif float(ego.speed) < floor and v_cruise > floor:
                source = "standstill_start"
                mpc_cfg = self.config.longitudinal_mpc
                times = np.arange(mpc_cfg.horizon_steps + 1, dtype=np.float64) * mpc_cfg.planner_dt_s
                v0 = max(float(ego.speed), 0.0)
                self._path_xy = (rx, ry)
                self._speed_profile = np.minimum(v0 + mpc_cfg.acceleration_max_mps2 * times, v_cruise)
                self._gap_limit_m = self._centerline_gap_limit(nearby)
                # The lateral quintic continuity only holds between consecutive
                # FOT plans; do not carry it across a non-FOT plan.
                self._clear_fot_continuity()
            elif self._path_xy is None:
                source = "fallback_centerline"
                self._path_xy = (rx, ry)
                self._speed_profile = np.full(1, v_cruise)
            else:
                source = "previous_plan_kept"
                if self._source == "standstill_start":
                    # The gap bound is relative to the ego's current position.
                    self._gap_limit_m = self._centerline_gap_limit(nearby)
            self._source = source if source != "previous_plan_kept" else self._source

        self._last_plan_time = t
        self._next_plan_time = t + self.config.planning_dt_s
        selected_df = diagnostics.get("selected_df")
        info = PlanInfo(
            time_s=t,
            source=source,
            ego_s=ego_s,
            ego_d=ego_d,
            cruise_speed_mps=v_cruise,
            planning_time_ms=planning_time_ms,
            n_obstacles=len(nearby),
            n_feasible=float(diagnostics.get("n_feasible", 0.0)),
            selected_df=None if selected_df is None else float(selected_df),
            diagnostics=diagnostics,
        )
        self.last_plan = info
        self.plan_history.append(info)
        return info

    # ------------------------------------------------------------------
    def _cruise_speed(self, ego_speed: float, target_speed_mps: Optional[float]) -> float:
        target = target_speed_mps if target_speed_mps is not None else self.config.target_speed_mps
        if target is None:
            return max(float(ego_speed), 1.0)
        target = max(float(target), 0.0)
        if target > self._max_speed:
            if not self._warned_speed_clip:
                warnings.warn(
                    f"target speed {target:.2f} m/s exceeds fot_kwargs['max_speed'] "
                    f"({self._max_speed:.2f}); clipping. Raise max_speed to drive faster.",
                    stacklevel=3,
                )
                self._warned_speed_clip = True
            target = self._max_speed
        return target

    def _local_reference(self, start_s: float, window_m: float):
        """Forward polyline starting exactly at the ego's ``s``: every FOT
        candidate starts at longitudinal position 0, i.e. index 0 here."""

        spacing = self.config.reference_spacing_m
        count = max(4, int(round(window_m / spacing)) + 1)
        s_samples = start_s + np.arange(count, dtype=np.float64) * spacing
        points = np.asarray([self.path.position_at(float(s)) for s in s_samples], dtype=np.float64)
        return points[:, 0], points[:, 1], s_samples - s_samples[0]

    def _nearby_obstacles(self, obstacles, ego: EgoState, ego_s: float, window_m: float):
        """``[(ds, d, obstacle)]`` for obstacles in the configured range."""

        cfg = self.config
        ahead = window_m if cfg.obstacle_ahead_m is None else float(cfg.obstacle_ahead_m)
        behind = float(cfg.obstacle_behind_m)
        lateral = float(cfg.obstacle_lateral_m)
        reach = max(ahead, behind) + lateral
        nearby = []
        for ob in obstacles:
            if np.hypot(ob.x - ego.x, ob.y - ego.y) > reach:
                continue
            p = self.path.project(ob.x, ob.y)
            ds = self.path.signed_delta(p.s, ego_s)
            if -behind <= ds <= ahead and abs(p.d) <= lateral:
                nearby.append((float(ds), float(p.d), ob))
        return nearby

    def _fot_obstacle_inputs(self, nearby):
        if not nearby:
            return [], [], self._ego_size
        obs_size = (max(ob.length for _, _, ob in nearby), max(ob.width for _, _, ob in nearby))
        obs_frenet = [(ds, d) for ds, d, _ in nearby]
        obs_cartesian = [((float(ob.x), float(ob.y)), float(ob.yaw)) for _, _, ob in nearby]
        return obs_frenet, obs_cartesian, obs_size

    def _centerline_gap_limit(self, nearby) -> Optional[float]:
        """MPC travel bound to the nearest obstacle overlapping the lane
        centreline ahead (vendored ``compute_front_gap``), or None."""

        margin = float(self.config.fot_kwargs.get("collision_margin", 0.0))
        ego_length, ego_width = self._ego_size
        blocking = [
            (ds, ob)
            for ds, d, ob in nearby
            if ds > 0.0 and abs(d) < 0.5 * (ego_width + ob.width) + margin
        ]
        if not blocking:
            return None
        ds, ob = min(blocking, key=lambda item: item[0])
        return float(self.mpc.longitudinal.compute_front_gap(ds, ego_length, ob.length))

    def _inherited_lateral_state(self, t: float):
        """Previous FOT plan's lateral quintic ``d(t) = a0 + ... + a5 t^5``
        evaluated at the current time, for fot_rev0's d0_dot/d0_ddot."""

        if self._previous_lateral_poly is None or self._previous_poly_time is None:
            return None, None
        elapsed = t - self._previous_poly_time
        if elapsed < 0.0:
            return None, None
        _, a1, a2, a3, a4, a5 = self._previous_lateral_poly
        d_dot = a1 + 2.0 * a2 * elapsed + 3.0 * a3 * elapsed**2 + 4.0 * a4 * elapsed**3 + 5.0 * a5 * elapsed**4
        d_ddot = 2.0 * a2 + 6.0 * a3 * elapsed + 12.0 * a4 * elapsed**2 + 20.0 * a5 * elapsed**3
        return float(d_dot), float(d_ddot)

    def _clear_fot_continuity(self) -> None:
        self._previous_lateral_poly = None
        self._previous_poly_time = None
