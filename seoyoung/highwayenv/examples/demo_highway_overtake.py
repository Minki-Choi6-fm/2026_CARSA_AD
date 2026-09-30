"""Offline check: overtaking a slower lead vehicle on a highway.

The moving vehicles are handed to the controller as their *current* boxes
every tick (a static snapshot) - fot_rev0 has no motion prediction. The
kinematic plant and the vehicle numbers below are illustrative only; they
are not MORAI's vehicle.

Scenarios:
    stopped_car  a stopped car in the ego lane, ego starts from standstill
    lead_only    a slower lead car (14 m/s) in the ego lane
    rear_left    lead_only + a faster car (26 m/s) approaching in the left lane

    python examples/demo_highway_overtake.py --scenario lead_only
    python examples/demo_highway_overtake.py --scenario rear_left --plot out.png
"""

from __future__ import annotations

import argparse
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fot_pp_mpc import (  # noqa: E402
    RECOMMENDED_FOT_KWARGS,
    ControllerConfig,
    FotPpMpcController,
    ReferencePath,
    VehicleConfig,
)
from kinematic_sim import KinematicVehicle, PathFollowingVehicle, clearance  # noqa: E402

LANE_WIDTH_M = 3.5
# Illustrative mid-size car - replace with the real vehicle's spec.
EXAMPLE_VEHICLE = VehicleConfig(length_m=4.6, width_m=1.9, wheelbase_m=2.7, max_steer_rad=0.6)
DT = 0.02


def highway_path(spacing_m: float = 0.5) -> ReferencePath:
    """200 m straight, 300 m left curve (R = 400 m), 500 m straight - right lane centre."""

    radius = 400.0
    points = [(x, 0.0) for x in np.arange(0.0, 200.0, spacing_m)]
    for arc in np.arange(0.0, 300.0, spacing_m):
        theta = arc / radius
        points.append((200.0 + radius * math.sin(theta), radius * (1.0 - math.cos(theta))))
    theta_end = 300.0 / radius
    x0 = 200.0 + radius * math.sin(theta_end)
    y0 = radius * (1.0 - math.cos(theta_end))
    for dist in np.arange(0.0, 500.0, spacing_m):
        points.append((x0 + dist * math.cos(theta_end), y0 + dist * math.sin(theta_end)))
    xy = np.asarray(points)
    return ReferencePath(xy[:, 0], xy[:, 1])


SCENARIOS = ("stopped_car", "lead_only", "rear_left")


def build_scenario(name: str, path: ReferencePath):
    """Returns ``(other road users, ego initial speed)``."""

    if name == "stopped_car":
        return {"lead": PathFollowingVehicle(path, s=90.0, d=0.0, speed=0.0, length=4.6, width=1.9)}, 0.0
    others = {
        "lead": PathFollowingVehicle(path, s=90.0, d=0.0, speed=14.0, length=4.6, width=1.9),
    }
    if name == "rear_left":
        others["rear_left"] = PathFollowingVehicle(
            path, s=5.0, d=LANE_WIDTH_M, speed=26.0, length=4.6, width=1.9
        )
    elif name != "lead_only":
        raise ValueError(name)
    return others, 20.0


def run(scenario: str, duration_s: float = 30.0, target_speed_mps: float = 22.0):
    path = highway_path()
    fot_kwargs = dict(RECOMMENDED_FOT_KWARGS, max_speed=25.0)
    config = ControllerConfig(vehicle=EXAMPLE_VEHICLE, fot_kwargs=fot_kwargs)
    controller = FotPpMpcController(config, path)

    others, initial_speed = build_scenario(scenario, path)
    start = path.position_at(30.0)
    ego = KinematicVehicle(
        x=float(start[0]), y=float(start[1]), yaw=path.heading_at(30.0), speed=initial_speed,
        wheelbase_m=EXAMPLE_VEHICLE.wheelbase_m, max_steer_rad=EXAMPLE_VEHICLE.max_steer_rad,
    )

    log = {"t": [], "s": [], "d": [], "speed": [], "steer": [], "accel": []}
    log.update({f"clear_{k}": [] for k in others})
    log.update({f"ds_{k}": [] for k in others})
    collided_with = None
    t = 0.0
    for _ in range(int(round(duration_s / DT))):
        obstacles = [veh.as_obstacle() for veh in others.values()]
        cmd = controller.step(t, ego.state(), obstacles, target_speed_mps=target_speed_mps)
        ego.step(cmd.accel_mps2, cmd.steer_rad, DT)
        for veh in others.values():
            veh.step(DT)
        t += DT

        p = path.project(ego.x, ego.y, ego.yaw)
        log["t"].append(t)
        log["s"].append(p.s)
        log["d"].append(p.d)
        log["speed"].append(ego.speed)
        log["steer"].append(cmd.steer_rad)
        log["accel"].append(cmd.accel_mps2)
        for key, veh in others.items():
            c = clearance(ego, EXAMPLE_VEHICLE.length_m, EXAMPLE_VEHICLE.width_m, veh.as_obstacle())
            log[f"clear_{key}"].append(c)
            log[f"ds_{key}"].append(veh.s - p.s)
            if c <= 0.0 and collided_with is None:
                collided_with = key
        if collided_with is not None:
            break

    log = {k: np.asarray(v) for k, v in log.items()}
    sources = Counter(info.source for info in controller.plan_history)
    plan_ms = np.asarray([info.planning_time_ms for info in controller.plan_history])
    summary = {
        "scenario": scenario,
        "collided_with": collided_with,
        "end_time_s": round(float(log["t"][-1]), 2),
        **{f"min_clearance_{k}_m": round(float(log[f"clear_{k}"].min()), 3) for k in others},
        "max_abs_d_m": round(float(np.abs(log["d"]).max()), 3),
        "final_d_m": round(float(log["d"][-1]), 3),
        "max_abs_steer_rad": round(float(np.abs(log["steer"]).max()), 3),
        "plan_ms_mean": round(float(plan_ms.mean()), 1),
        "plan_ms_max": round(float(plan_ms.max()), 1),
        "plan_sources": dict(sources),
    }
    # Longitudinal gap to the lead when the ego is back inside its own lane
    # after having passed it (negative ds_lead = lead behind the ego).
    back_in_lane = np.flatnonzero((np.abs(log["d"]) < 0.5 * LANE_WIDTH_M) & (log["ds_lead"] < 0.0))
    if back_in_lane.size:
        i = back_in_lane[0]
        summary["merge_back_t_s"] = round(float(log["t"][i]), 2)
        summary["lead_gap_at_merge_back_m"] = round(
            float(-log["ds_lead"][i]) - EXAMPLE_VEHICLE.length_m, 2
        )  # bumper to bumper
    return summary, log


def plot(log, summary, out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    axes[0].plot(log["t"], log["d"], label="ego d")
    axes[0].axhline(0.5 * LANE_WIDTH_M, color="gray", ls="--", lw=0.8)
    axes[0].set_ylabel("lateral d [m] (+ = left)")
    axes[0].legend()
    for key in [k for k in log if k.startswith("clear_")]:
        axes[1].plot(log["t"], log[key], label=key)
    axes[1].set_ylabel("box clearance [m]")
    axes[1].set_ylim(0, 15)
    axes[1].legend()
    for key in [k for k in log if k.startswith("ds_")]:
        axes[2].plot(log["t"], log[key], label=key + " (other s - ego s)")
    axes[2].axhline(0.0, color="gray", lw=0.8)
    axes[2].set_ylabel("longitudinal gap [m]")
    axes[2].set_xlabel("t [s]")
    axes[2].legend()
    fig.suptitle(f"{summary['scenario']}  collided_with={summary['collided_with']}")
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", choices=SCENARIOS, default="lead_only")
    parser.add_argument("--plot", type=Path, default=None)
    args = parser.parse_args()
    summary, log = run(args.scenario)
    for key, value in summary.items():
        print(f"{key}: {value}")
    if args.plot is not None:
        plot(log, summary, args.plot)


if __name__ == "__main__":
    main()
