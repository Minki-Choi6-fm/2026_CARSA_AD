#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared longitudinal controllers for HighwayEnv planners.

Primary API:
- ``exact_zoh_matrices``
- ``build_mpc_speed_accel_refs``
- ``compute_front_gap``
- ``build_longitudinal_mpc``
- ``solve_longitudinal_mpc``
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import expm

try:
    import casadi as ca
except ImportError:  # pragma: no cover
    ca = None


def exact_zoh_matrices(K, tau, dt):
    """Exact zero-order-hold discretization of 1st-order lag longitudinal plant.

    Continuous-time state x = [p, v, a]^T, input u = a_desired:
        p_dot = v
        v_dot = a
        a_dot = -a/tau + (K/tau) * u
    """
    K = float(K)
    tau = float(tau)
    dt = float(dt)
    if tau <= 0.0 or dt <= 0.0:
        raise ValueError("tau and dt must be positive")

    Ac = np.array(
        [
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0 / tau],
        ],
        dtype=float,
    )
    Bc = np.array([[0.0], [0.0], [K / tau]], dtype=float)
    M = np.zeros((4, 4), dtype=float)
    M[:3, :3] = Ac
    M[:3, 3:4] = Bc
    eM = expm(M * dt)
    Ad = eM[:3, :3]
    Bd = eM[:3, 3:4]
    return Ad, Bd


def build_mpc_speed_accel_refs(
    v_profile,
    planner_dt=0.2,
    mpc_dt=0.1,
    N=20,
    fallback_speed=0.0,
):
    """Build path-speed v_ref / a_ref on the MPC grid via planner-sample ZOH.

    Native FOT samples at ``planner_dt`` (0.2 s). MPC uses ``mpc_dt`` (0.1 s),
    so each planner sample is held for ``planner_dt / mpc_dt`` MPC steps.
    Acceleration references use the same path-speed coordinate:

        a_fot[i] = (v_fot[i+1] - v_fot[i]) / planner_dt

    then the same hold mapping. No interpolation or time-axis warping.
    """
    N = int(N)
    planner_dt = float(planner_dt)
    mpc_dt = float(mpc_dt)
    if planner_dt <= 0.0 or mpc_dt <= 0.0:
        raise ValueError("planner_dt and mpc_dt must be positive")

    hold = int(round(planner_dt / mpc_dt))
    if hold < 1 or abs(hold * mpc_dt - planner_dt) > 1e-9:
        raise ValueError(
            f"planner_dt ({planner_dt}) must be an integer multiple of "
            f"mpc_dt ({mpc_dt})"
        )

    n_mpc = N + 1
    # Samples covering [0, N * mpc_dt]; last MPC node needs one extra fot sample
    # for the final finite-difference when possible.
    n_fot = int(np.ceil(N * mpc_dt / planner_dt)) + 1

    if v_profile is None:
        v_fot = np.full(n_fot, float(fallback_speed), dtype=float)
    else:
        v_arr = np.asarray(v_profile, dtype=float).reshape(-1)
        if v_arr.size == 0:
            v_fot = np.full(n_fot, float(fallback_speed), dtype=float)
        elif v_arr.size == 1:
            v_fot = np.full(n_fot, float(v_arr[0]), dtype=float)
        elif v_arr.size >= n_fot:
            v_fot = v_arr[:n_fot].astype(float, copy=True)
        else:
            v_fot = np.empty(n_fot, dtype=float)
            v_fot[: v_arr.size] = v_arr
            v_fot[v_arr.size :] = v_arr[-1]

    a_fot = np.zeros(n_fot, dtype=float)
    if n_fot >= 2:
        a_fot[:-1] = (v_fot[1:] - v_fot[:-1]) / planner_dt
        a_fot[-1] = a_fot[-2]

    v_ref = np.empty(n_mpc, dtype=float)
    a_ref = np.empty(n_mpc, dtype=float)
    for k in range(n_mpc):
        i = min(k // hold, n_fot - 1)
        v_ref[k] = v_fot[i]
        a_ref[k] = a_fot[i]
    return v_ref, a_ref


def compute_front_gap(
    min_ds_ahead,
    ego_length,
    obs_length,
    safety_margin=3.0,
    blocked=True,
    horizon_distance=80.0,
    lag_buffer=0.25,
):
    """Bumper-based forward travel limit for the longitudinal gap constraint.

    This is the collision bound used as ``p_k <= d_safe`` (same role as the
    reference stack's front-gap / ``s_min``-style safety limit):

    - no relevant front object / not blocked → large ``horizon_distance`` so the
      constraint is inactive
    - otherwise → front-bumper to obstacle-bumper clearance minus margins

    ``lag_buffer`` leaves a little extra room so the 1st-order plant can settle
    without dipping below the planner safety margin.

    TODO(dynamic obstacles): with a moving lead object, ``d_safe`` must become
    a horizon sequence ``d_safe[k]`` from a prediction of the obstacle motion
    relative to ego ``p_k``. Static obstacles keep a constant bound for now.
    """
    if not blocked or not np.isfinite(min_ds_ahead) or min_ds_ahead <= 0.0:
        return float(horizon_distance)

    d_safe = (
        float(min_ds_ahead)
        - 0.5 * float(ego_length)
        - 0.5 * float(obs_length)
        - float(safety_margin)
        - float(lag_buffer)
    )
    return float(max(0.0, d_safe))


def build_longitudinal_mpc(
    K=1.0,
    tau=1.0,
    dt=0.1,
    N=20,
    a_min=-5.0,
    a_max=5.0,
    # Severe fixed weights (vehicle stack used TTC-adaptive R / jerk limits).
    w_a=10.0,
    w_v=1.0,
    w_u=0.1,
    w_du=1.0,
    w_eps=1.0e4,
):
    """Build a CasADi Opti longitudinal MPC once and return reusable handles."""
    if ca is None:
        raise ImportError(
            "CasADi is required for longitudinal MPC. Install with: pip install casadi"
        )

    Ad, Bd = exact_zoh_matrices(K, tau, dt)
    N = int(N)
    opti = ca.Opti()

    X = opti.variable(3, N + 1)  # [p, v, a]
    U = opti.variable(1, N)  # a_desired
    eps_gap = opti.variable()
    eps_v = opti.variable()

    x0 = opti.parameter(3, 1)
    a_ref = opti.parameter(N + 1)
    v_ref = opti.parameter(N + 1)
    d_safe = opti.parameter()
    v_max = opti.parameter()

    opti.subject_to(X[:, 0] == x0)
    opti.subject_to(eps_gap >= 0.0)
    opti.subject_to(eps_v >= 0.0)

    Ad_c = ca.DM(Ad)
    Bd_c = ca.DM(Bd)

    cost = 0
    for k in range(N):
        x_next = Ad_c @ X[:, k] + Bd_c @ U[:, k]
        opti.subject_to(X[:, k + 1] == x_next)

        opti.subject_to(opti.bounded(a_min, X[2, k], a_max))
        opti.subject_to(opti.bounded(a_min, U[0, k], a_max))
        # Soft speed bounds: lag prevents instant braking to a hard v_max.
        opti.subject_to(X[1, k] <= v_max + eps_v)
        opti.subject_to(X[1, k] >= -0.5 - eps_v)
        # Soft upper gap: eps_gap relaxes (not tightens) the bound.
        opti.subject_to(X[0, k] <= d_safe + eps_gap)

        cost += w_a * (X[2, k] - a_ref[k]) ** 2
        cost += w_v * (X[1, k] - v_ref[k]) ** 2
        cost += w_u * U[0, k] ** 2
        if k < N - 1:
            cost += w_du * (U[0, k + 1] - U[0, k]) ** 2

    # Terminal stage constraints / cost
    opti.subject_to(opti.bounded(a_min, X[2, N], a_max))
    opti.subject_to(X[1, N] <= v_max + eps_v)
    opti.subject_to(X[1, N] >= -0.5 - eps_v)
    opti.subject_to(X[0, N] <= d_safe + eps_gap)
    cost += w_a * (X[2, N] - a_ref[N]) ** 2
    cost += w_v * (X[1, N] - v_ref[N]) ** 2
    cost += w_eps * (eps_gap**2 + eps_v**2)

    opti.minimize(cost)
    opti.solver(
        "ipopt",
        {
            "print_time": False,
            "ipopt": {
                "print_level": 0,
                "sb": "yes",
                "max_iter": 80,
                "tol": 1e-4,
                "warm_start_init_point": "yes",
            },
        },
    )

    return {
        "opti": opti,
        "X": X,
        "U": U,
        "eps_gap": eps_gap,
        "eps_v": eps_v,
        "x0": x0,
        "a_ref": a_ref,
        "v_ref": v_ref,
        "d_safe": d_safe,
        "v_max": v_max,
        "Ad": Ad,
        "Bd": Bd,
        "dt": float(dt),
        "N": N,
        "a_min": float(a_min),
        "a_max": float(a_max),
        "last_u": None,
        "last_X": None,
        "last_U": None,
    }


def solve_longitudinal_mpc(
    mpc,
    v,
    a_actual,
    a_ref,
    v_ref,
    d_safe,
    v_max,
):
    """Solve the cached longitudinal MPC and return the first input u0."""
    opti = mpc["opti"]
    N = mpc["N"]
    a_min = mpc["a_min"]
    a_max = mpc["a_max"]

    v = float(v)
    a_actual = float(a_actual)
    d_safe = float(max(0.0, d_safe))
    v_max = float(max(0.1, v_max))

    v_ref_arr = np.asarray(v_ref, dtype=float).reshape(-1)
    a_ref_arr = np.asarray(a_ref, dtype=float).reshape(-1)
    if v_ref_arr.size != N + 1:
        v_ref_arr, _ = build_mpc_speed_accel_refs(
            v_ref_arr if v_ref_arr.size else None,
            mpc_dt=mpc["dt"],
            N=N,
            fallback_speed=min(v, v_max),
        )
    if a_ref_arr.size != N + 1:
        if a_ref_arr.size == 0:
            _, a_ref_arr = build_mpc_speed_accel_refs(
                v_ref_arr,
                mpc_dt=mpc["dt"],
                N=N,
                fallback_speed=min(v, v_max),
            )
        elif a_ref_arr.size == 1:
            a_ref_arr = np.full(N + 1, float(a_ref_arr[0]), dtype=float)
        else:
            _, a_ref_arr = build_mpc_speed_accel_refs(
                v_ref_arr,
                mpc_dt=mpc["dt"],
                N=N,
                fallback_speed=min(v, v_max),
            )
    a_ref_arr = np.clip(a_ref_arr, a_min, a_max)
    # Prefer returning toward v_max when overspeed; do not track runaway speed.
    v_ref_arr = np.minimum(v_ref_arr, v_max)
    if v > v_max:
        # w_a can otherwise keep accelerating while v_max_eff is raised for feasibility.
        a_ref_arr = np.full(
            N + 1,
            float(np.clip((v_max - v) / 1.0, a_min, 0.0)),
            dtype=float,
        )

    x0 = np.array([[0.0], [v], [a_actual]], dtype=float)
    opti.set_value(mpc["x0"], x0)
    opti.set_value(mpc["a_ref"], a_ref_arr)
    opti.set_value(mpc["v_ref"], v_ref_arr)
    opti.set_value(mpc["d_safe"], d_safe)
    opti.set_value(mpc["v_max"], v_max)

    def _set_warm_start(use_previous):
        if (
            use_previous
            and mpc["last_X"] is not None
            and mpc["last_U"] is not None
            and v <= v_max + 0.25
        ):
            opti.set_initial(mpc["X"], mpc["last_X"])
            opti.set_initial(mpc["U"], mpc["last_U"])
        else:
            X0 = np.zeros((3, N + 1), dtype=float)
            U0 = np.asarray(a_ref_arr[:N], dtype=float).reshape(1, N)
            X0[1, :] = v_ref_arr
            X0[1, 0] = v
            X0[2, :] = a_ref_arr
            X0[2, 0] = a_actual
            opti.set_initial(mpc["X"], X0)
            opti.set_initial(mpc["U"], U0)
        opti.set_initial(mpc["eps_gap"], 0.0)
        opti.set_initial(mpc["eps_v"], 0.0)

    _set_warm_start(use_previous=True)
    try:
        sol = opti.solve()
    except Exception:
        # Retry once from a fresh initial guess before falling back.
        _set_warm_start(use_previous=False)
        try:
            sol = opti.solve()
        except Exception:
            # Fallback: hold previous command; if none exists, command zero.
            if mpc["last_u"] is not None:
                return float(np.clip(mpc["last_u"], a_min, a_max))
            return 0.0

    U_sol = np.asarray(sol.value(mpc["U"]), dtype=float).reshape(1, N)
    X_sol = np.asarray(sol.value(mpc["X"]), dtype=float).reshape(3, N + 1)
    u0 = float(np.clip(U_sol[0, 0], a_min, a_max))
    mpc["last_U"] = U_sol
    mpc["last_X"] = X_sol
    mpc["last_u"] = u0
    return u0
