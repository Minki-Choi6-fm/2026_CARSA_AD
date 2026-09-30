#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PythonRobotics-style Frenet Optimal Trajectory planner - Rev 0.

Trajectory candidates use native FOT boundary-value polynomials:

- quartic longitudinal velocity-keeping trajectories,
- quintic longitudinal stopping trajectories,
- quintic lateral trajectories,
- multiple terminal times, speeds/stopping positions, and lateral endpoints.

Candidate selection uses the native FOT jerk/time/terminal-state cost.  The
eight Rev11 costs are evaluated only after selection and exposed through
``plan_once_lane_ref.last_diagnostics`` for an objective-by-objective
comparison; they never affect FOT Rev0's selected trajectory.
"""

import gymnasium as gym
import itertools
import numpy as np
import highway_env  # noqa: F401
import sys
import time
from pathlib import Path
from scipy.interpolate import CubicSpline

_SCRIPT_DIR = Path(__file__).resolve().parent
_COMMON_DIR = _SCRIPT_DIR.parent / "common"
if str(_COMMON_DIR) not in sys.path:
    sys.path.insert(0, str(_COMMON_DIR))
from longitudinal_controllers import (  # noqa: E402
    build_longitudinal_mpc,
    build_mpc_speed_accel_refs,
    compute_front_gap,
    exact_zoh_matrices,
    solve_longitudinal_mpc,
)
import lateral_controllers as LATERAL  # noqa: E402
import frenet_geometry as _FG  # noqa: E402

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))


# 충돌 관문에서 자차 상자를 사방으로 부풀리는 여유 [m].
#
# **계획 시점의 마진이지 판정 기준이 아니다.** 판정은 실제 충돌·이탈만 본다.
#
# **계획 마진과 실현 여유는 다르다.** 계획 경로는 마진을 지키지만 차량은 추종
# 오차만큼 벗어나므로 실제 `min_clearance` 가 그보다 작다. 스윕에서 차이가
# 일정하게 0.2–0.3 m 로 나왔다 (추종 오차 크기와 같은 자릿수다).
#
# | 마진 | 실현 `min_clearance` | 횡방향 참조값 0.5 m |
# |---|---|---|
# | 0.5 | 0.25–0.33 | **미달** |
# | **0.8** | **0.50–0.63** | 충족 |
# | 1.1 | 0.73–0.95 | 충족 (추종 오차가 더 는다) |
#
# 참조값을 충족하는 **가장 작은 값**을 쓴다. 차선 폭 3.5 m 에서 옆 차선으로
# 통과하면 기하학적 여유가 1.5 m 이므로 0.8 m 를 부풀려도 0.7 m 가 남는다.
_DEFAULT_COLLISION_MARGIN = 0.8

# 실행가능성 관문의 상한 3종. **인자로 뺀 것이지 재조정한 값이 아니다** —
# 지금까지 `_native_fot_feasible` 안에 하드코딩돼 있던 값을 그대로 옮겼다.
#
# | 상수 | 값 | 지금 값의 근거 | 언제 다시 보나 |
# |---|---|---|---|
# | `_DEFAULT_MAX_SPEED` | 6.5 m/s | 곡선 기준선에서 Cartesian 속도가 `ṡ` 를 잠깐 넘는다. `v_cruise` 3 위의 여유 | **`v_max` 에서 유도한다** (P-05) |
# | `_DEFAULT_MAX_ACCEL` | 5.0 m/s² | 환경 행동 공간의 가속도 범위 | P-05 |
# | `_DEFAULT_MAX_CURVATURE` | 1.0 1/m | 근거 없음. **차량 운동학 상한은 0.2 1/m** 다 | **P-06** |
#
# 속도 상한은 `blocked` 계획 기아의 직접 원인이다 — 정지 목표가 지평선 밖이면
# 필요 속도가 이 값을 넘어 후보가 전멸한다.
# 종방향 순항 목표를 어느 좌표계의 속도로 읽는가 (P-05 처방 E).
# 초기 조건은 이미 Frenet 으로 환산하는데 종단 목표만 환산하지 않던 것을 맞춘다.
_DEFAULT_LONGITUDINAL_TARGET_FRAME = "frenet"

# 횡방향 후보 격자의 정렬 기준 (P-03 처방 F). `"bounds"` 가 구 동작이다.
_DEFAULT_LATERAL_GRID_ANCHOR = "bounds"

_DEFAULT_MAX_SPEED = 6.5
_DEFAULT_MAX_ACCEL = 5.0
_DEFAULT_MAX_CURVATURE = 1.0

# 횡가속도 관문 [m/s²]. `None` 이면 끈다 (**구 동작**).
#
# **`a_y = v²κ` 는 속도와 곡률의 곱이라 각각의 관문으로는 안 잡힌다.**
#   κ 0.066 ≤ max_curvature 0.2   통과
#   v 4.4   ≤ max_speed      19.4 통과
#   a_y = 4.4² × 0.066 = 1.28 > 1.0  **검사되지 않음**
# 비용에 시간 항이 있어 빠른 후보가 유리하므로 선택은 오히려 초과 쪽으로 기운다.
#
# 원전(Werling)·PythonRobotics 도 `MAX_CURVATURE` 만 두고 `a_y` 게이트가 없다 —
# **승계된 공백**이지 샘플링 방식의 한계가 아니다.
_DEFAULT_MAX_LATERAL_ACCEL = None

# ------------------------------------------------------------------
# 선택 비용의 정규화 (W-1)
#
#   "native"      단위가 다른 항에 가중치를 그냥 곱한다. **구 동작**
#   "normalized"  항을 무차원화하고 **적분 항만** 구간 평균으로 바꾼다
#
# 무차원화 스케일은 **도로와 설정이 스스로 정한다** — 상수로 박지 않는다.
#
# | 항 | 스케일 | 유도 |
# |---|---|---|
# | 횡 jerk | `60·Δd / T³` | 5차 다항식의 3계 미분 첨두 |
# | 종 jerk | `6·v_c / T²` | 4차 다항식의 3계 미분 첨두 |
# | 시간 | `T_max` | 후보 격자의 최대 종단 시간 |
# | offset | `Δd = d_max − d_min` | 샘플링 폭 |
#
# **아래 가중치는 잠정이다.** 정규화가 항의 상대 크기를 바꾸므로 구 가중치가
# 그대로 맞을 이유가 없다. 별도 스윕으로 정한다.
# ------------------------------------------------------------------
_DEFAULT_COST_NORMALIZATION = "native"

# 저속 대체 생성 (W-2). `False` 가 **구 동작**이다.
#
# Werling §IV-B 의 저속 모드는 횡변위를 **호장** `s` 의 5차 다항식으로 만든다.
# 논문도 PythonRobotics 도 **모드 전환을 다루지 않는다** — 논문은 행동 계층에
# 위임하고, 참조 구현은 모듈 상수로 하나를 고른다. CommonRoad 는 저속 모드가 없다.
#
# 그래서 전환 대신 **대체**로 쓴다. 두 모드의 비용은 단위도 뜻도 달라
# (`∫d'''(t)²dt` [m²/s⁵] vs `∫d'''(s)²ds` [m⁻³]) 비교하지 않는다.
_DEFAULT_LATERAL_FALLBACK = False

# 정지 목표를 **`T` 안에 도달 가능한 거리**로 제한한다 (S10 · B안).
# `False` 가 **구 동작**이다.
#
# 지금은 자차와의 거리에 **무관하게** `stop_center` 를 겨냥한다. 정지 5차가
# `T` 안에 그 거리를 커버하려면 중간에 과속해야 하고, 속도 관문이 후보를 전멸시킨다.
# `blocked` 은 자차가 ~35 m 앞에서 출발하므로 **`t = 0` 부터 실패한다** (W2-a ⑥).
#
# 한 번에 정지점까지 계획하려면 `T ≥ 9 s` (등감속이면 `2D/v₀` = 23 s) 가 필요한데
# 2~3 s MPC 와 맞지 않는다. **실차도 35 m 앞 정지선을 한 번에 계획하지 않는다** —
# 도달 가능한 곳까지 감속하고 다음 주기에 또 한다.
_DEFAULT_REACHABLE_STOP = False

# 정지 5차가 **뒤로 가지 않는** 최소 목표 거리의 계수 (W-3b).
#
#     D* = MIN_STOP_DISTANCE_RATIO · v₀ · T
#
# `s̈(T) = 0` 까지 만족하려면 감속 곡선이 완만해야 하는데, 목표가 너무 가까우면
# **지나쳤다가 되돌아오는 것이 유일한 해**가 된다. 그러면 `ṡ < 0` 이라
# 관문(`speed_reverse`)이 후보를 버린다.
#
# 계수는 `v₀` 와 무관하게 **정확히 0.4** 다 — 정규화하면 `ṡ(τ)/v₀` 가
# `r = δ/v₀` 만의 함수가 되어 `r* = −0.6` 에서 중근을 갖는다 (수치 확인 −0.60001587).
# **논문에도 참조 구현에도 이 하한이 없다.**
MIN_STOP_DISTANCE_RATIO = 0.4

# 저속 `d(s)` 5차가 `d′₀` 로 출발하면 **중간이 부푼다** (W-3d).
#
#     부풀음 = LATERAL_BULGE_RATIO · |d′₀| · S      (S 와 무관하게 계수 일정)
#
# `d(0)=d(S)=0` 인데 `d′₀ ≠ 0` 이면 5차가 나갔다 돌아온다. 그 최대값이다.
# 수치로 `d′₀` 0.05~0.5 · `S` 10~20 전 조합에서 **0.19753** 으로 일정함을 확인했다.
#
# **`corner/blocked` 에서 되먹임 고리가 돌았다** — 대체가 발동하면 경로가 부풀고,
# 차량이 `d` 로 밀리면 `Δθ` 가 커지고, `d′₀ = (1−κ_r d)·tan Δθ` 가 더 커진다.
# 실측 `|d′₀|` 최대가 0.2468(대체 끔) → **0.5118**(대체 켬)로 커지고
# `|d|` 가 0.143 → **2.998** 이 됐다.
LATERAL_BULGE_RATIO = 0.19753

# `d(s)` 가 성립하려면 호장 구간이 있어야 한다. 완전 정지 계획은 `s₁ − s₀ → 0` 이라
# 5차 다항식이 퇴화한다. **논문도 참조 구현도 이 경우를 다루지 않는다.**
_MIN_ARC_SPAN_M = 0.5

# `"native"` 용 — 구 값을 그대로 승계한다. **바꾸지 않는다** (기준선이다).
_DEFAULT_COST_WEIGHTS = {
    "k_jerk_lat": 0.1,
    "k_jerk_lon": 0.1,
    "k_time": 0.1,
    "k_offset": 1.0,
    "k_dest": 1.0,
}

# `"normalized"` 용 — **`native` 의 「변별력 균형」을 보존하도록 유도한 값**이다
# (W-1b). 정규화가 항마다 다른 배율로 줄이므로 구 값을 그대로 쓰면 균형이 깨진다.
#
# | 항 | native 변별 비중 | 정규화가 줄인 배율 | 보정 |
# |---|---:|---:|---:|
# | 횡 jerk | 30.7 % | 19배 더 깎임 | `k` × 18.94 |
# | 종 jerk | 0.1 % | 1.27배 | `k` × 1.27 |
# | 시간 | 0.4 % | 0.24배 | `k` × 0.24 |
# | offset | 67.1 % | 기준 | 1.0 |
# | dest | 1.1 % | 0.43배 | `k` × 0.43 |
#
# **횡·종 jerk 배율이 18.9 vs 1.27 로 달라 하나로 못 맞춘다** — 그래서 분리했다.
#
# **여전히 잠정이다.** 이 값은 「구 동작을 보존한다」는 목표에서 나온 것이지
# 「이 균형이 옳다」가 근거가 아니다. 균형 자체를 바꾸려면 별도 설계가 필요하다.
_DEFAULT_COST_WEIGHTS_NORMALIZED = {
    "k_jerk_lat": 1.8944,
    "k_jerk_lon": 0.1265,
    "k_time": 0.0236,
    "k_offset": 1.0,
    "k_dest": 0.4267,
}


class QuinticPolynomial:
    """Fifth-order boundary-value polynomial used by native FOT."""

    def __init__(self, xs, vxs, axs, xe, vxe, axe, duration):
        self.a0 = float(xs)
        self.a1 = float(vxs)
        self.a2 = float(axs) / 2.0
        matrix = np.array(
            [
                [duration**3, duration**4, duration**5],
                [3.0 * duration**2, 4.0 * duration**3, 5.0 * duration**4],
                [6.0 * duration, 12.0 * duration**2, 20.0 * duration**3],
            ],
            dtype=float,
        )
        vector = np.array(
            [
                xe - self.a0 - self.a1 * duration - self.a2 * duration**2,
                vxe - self.a1 - 2.0 * self.a2 * duration,
                axe - 2.0 * self.a2,
            ],
            dtype=float,
        )
        self.a3, self.a4, self.a5 = np.linalg.solve(matrix, vector)

    def point(self, t):
        return (
            self.a0
            + self.a1 * t
            + self.a2 * t**2
            + self.a3 * t**3
            + self.a4 * t**4
            + self.a5 * t**5
        )

    def first(self, t):
        return (
            self.a1
            + 2.0 * self.a2 * t
            + 3.0 * self.a3 * t**2
            + 4.0 * self.a4 * t**3
            + 5.0 * self.a5 * t**4
        )

    def second(self, t):
        return (
            2.0 * self.a2
            + 6.0 * self.a3 * t
            + 12.0 * self.a4 * t**2
            + 20.0 * self.a5 * t**3
        )

    def third(self, t):
        return 6.0 * self.a3 + 24.0 * self.a4 * t + 60.0 * self.a5 * t**2


class QuarticPolynomial:
    """Fourth-order velocity-keeping polynomial used by native FOT."""

    def __init__(self, xs, vxs, axs, vxe, axe, duration):
        self.a0 = float(xs)
        self.a1 = float(vxs)
        self.a2 = float(axs) / 2.0
        matrix = np.array(
            [
                [3.0 * duration**2, 4.0 * duration**3],
                [6.0 * duration, 12.0 * duration**2],
            ],
            dtype=float,
        )
        vector = np.array(
            [
                vxe - self.a1 - 2.0 * self.a2 * duration,
                axe - 2.0 * self.a2,
            ],
            dtype=float,
        )
        self.a3, self.a4 = np.linalg.solve(matrix, vector)

    def point(self, t):
        return (
            self.a0
            + self.a1 * t
            + self.a2 * t**2
            + self.a3 * t**3
            + self.a4 * t**4
        )

    def first(self, t):
        return (
            self.a1
            + 2.0 * self.a2 * t
            + 3.0 * self.a3 * t**2
            + 4.0 * self.a4 * t**3
        )

    def second(self, t):
        return 2.0 * self.a2 + 6.0 * self.a3 * t + 12.0 * self.a4 * t**2

    def third(self, t):
        return 6.0 * self.a3 + 24.0 * self.a4 * t


# 국소 레퍼런스 스플라인의 끝점 경계 조건. **기본은 구 동작(`"natural"`)이다** —
# 바꾸면 FP-01 ~ D96 의 모든 수치가 재기준화 대상이다 (D-97).
_DEFAULT_REFERENCE_BC_TYPE = "natural"


class LocalReferenceSpline:
    """Arc-length parameterized 2-D cubic spline reference."""

    def __init__(self, x, y, bc_type=_DEFAULT_REFERENCE_BC_TYPE):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        chord = np.hypot(np.diff(x), np.diff(y))
        keep = np.concatenate(([True], chord > 1e-6))
        x = x[keep]
        y = y[keep]
        if len(x) < 4:
            raise ValueError("At least four distinct reference points are required")
        self.s = build_s_from_xy(x, y)
        self.s_max = float(self.s[-1])
        # **`bc_type` 이 자차 지점 곡률을 좌우한다** (D-97).
        #
        # `"natural"` 은 끝점에서 **2계 미분을 0 으로 강제**한다. 곡률이
        # `(x'y'' − y'x'')/(…)^1.5` 이므로 **`κ(0) ≡ 0`** 이 된다 (실측 최대 9.4e−16).
        # 플래너는 `reference.curvature(0.0)` 을 **자차 지점 곡률로 쓰므로**,
        # R 12.7 m 코너에서도 「직선」으로 계산한다.
        #
        # | `bc_type` | `\|κ(0) − 참\|` rms | 참 κ rms 대비 |
        # |---|---:|---:|
        # | `"natural"` (구 기본) | **0.04591** | **100 % — 통째로 놓친다** |
        # | **`"not-a-knot"`** | **0.01094** | **24 %** |
        # | `"clamped"` (현 방향) | 0.07624 | 166 % — 잘못된 구속 |
        #
        # `"not-a-knot"` 은 scipy 기본값이고 끝점에 **거짓 0 을 넣지 않는다.**
        bc = str(bc_type)
        self.bc_type = bc
        self.sx = CubicSpline(self.s, x, bc_type=bc)
        self.sy = CubicSpline(self.s, y, bc_type=bc)

    def _valid(self, s):
        return np.asarray(s) >= 0.0, np.asarray(s) <= self.s_max

    def position(self, s):
        if s < 0.0 or s > self.s_max:
            return None
        return float(self.sx(s)), float(self.sy(s))

    def yaw(self, s):
        return float(np.arctan2(self.sy(s, 1), self.sx(s, 1)))

    def curvature(self, s):
        x1, y1 = self.sx(s, 1), self.sy(s, 1)
        x2, y2 = self.sx(s, 2), self.sy(s, 2)
        denominator = max((x1 * x1 + y1 * y1) ** 1.5, 1e-9)
        return float((x1 * y2 - y1 * x2) / denominator)

    def curvature_rate(self, s):
        x1, y1 = self.sx(s, 1), self.sy(s, 1)
        x2, y2 = self.sx(s, 2), self.sy(s, 2)
        x3, y3 = self.sx(s, 3), self.sy(s, 3)
        q = max(x1 * x1 + y1 * y1, 1e-9)
        numerator = x1 * y2 - y1 * x2
        numerator_d = x1 * y3 - y1 * x3
        return float(
            numerator_d / q**1.5
            - 3.0 * numerator * (x1 * x2 + y1 * y2) / q**2.5
        )


class FrenetCandidate:
    """One native FOT trajectory and its Cartesian projection."""

    def __init__(self):
        self.t = None
        self.s = None
        self.s_d = None
        self.s_dd = None
        self.s_ddd = None
        self.d = None
        self.d_d = None
        self.d_dd = None
        self.d_ddd = None
        self.x = None
        self.y = None
        self.yaw = None
        self.curvature = None
        self.native_cost = np.inf
        self.native_terms = {}
        self.terminal_T = None
        self.terminal_d = None
        self.longitudinal_target = None
        # 횡방향 quintic 자체. 호출자가 다음 계획 주기에 **초기 조건을 승계**하려면
        # 이 다항식을 그때의 나이에서 평가해야 한다 (P-02 처방 C).
        self.lateral_polynomial = None


def build_s_from_xy(rx, ry):
    ds = np.hypot(np.diff(rx), np.diff(ry))
    return np.concatenate(([0.0], np.cumsum(ds)))


def normalize_action(value, value_range):
    """Map a physical command to HighwayEnv's normalized [-1, 1] action."""
    low, high = map(float, value_range)
    if high <= low:
        raise ValueError("Action range upper bound must exceed lower bound")
    clipped = np.clip(float(value), low, high)
    return float(2.0 * (clipped - low) / (high - low) - 1.0)


def project_to_polyline(x, y, rx, ry, rs):
    px, py = rx[:-1], ry[:-1]
    qx, qy = rx[1:], ry[1:]

    vx, vy = qx - px, qy - py
    wx, wy = x - px, y - py

    vv = vx * vx + vy * vy + 1e-12
    t = np.clip((wx * vx + wy * vy) / vv, 0.0, 1.0)

    projx = px + t * vx
    projy = py + t * vy

    dx, dy = x - projx, y - projy
    dist2 = dx * dx + dy * dy
    i = int(np.argmin(dist2))

    ref_hdg = float(np.arctan2(vy[i], vx[i]))
    cross = vx[i] * dy[i] - vy[i] * dx[i]
    d = float(np.sign(cross) * np.sqrt(dist2[i]))
    s = float(rs[i] + t[i] * np.sqrt(vv[i]))
    return s, d, ref_hdg


def frenet_to_cartesian(s, d, rx, ry, rs, track_len=None, heading_interp=False):
    """Frenet `(s, d)` → `(x, y, ref_heading)`.

    **구현은 [`common/frenet_geometry.py`](../common/frenet_geometry.py) 가 정본이다.**
    여기서는 둘레만 채워 위임한다 — 예전에 두 모듈이 각자 한 벌씩 갖고 있다가
    한쪽만 고쳐 벤치가 깨졌다 (2026-08-08).
    """
    if track_len is None:
        # 둘레 계약 (07-1b): 주기는 닫는 현을 포함한 둘레다. `rs[-1]` 이 아니다.
        track_len = reference_perimeter(rx, ry)
    return _FG.frenet_to_cartesian_on_polyline(
        s, d, rx, ry, rs, track_len, heading_interp=heading_interp)

def ahead_ds(s_ob, s_ego, track_len):
    """Calculate forward distance between two s coordinates"""
    ds = float(s_ob - s_ego)
    if ds < -0.5 * track_len:
        ds += track_len
    elif ds > 0.5 * track_len:
        ds -= track_len
    return ds


def quintic_smoothstep_profile(start, end, horizon_T, N):
    """Return value and its first three time derivatives."""
    t = np.linspace(0.0, horizon_T, N)
    u = t / max(horizon_T, 1e-6)
    q = 10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5
    q_d = (30.0 * u**2 - 60.0 * u**3 + 30.0 * u**4) / horizon_T
    q_dd = (60.0 * u - 180.0 * u**2 + 120.0 * u**3) / horizon_T**2
    q_ddd = (60.0 - 360.0 * u + 360.0 * u**2) / horizon_T**3
    delta = end - start
    return (
        start + delta * q,
        delta * q_d,
        delta * q_dd,
        delta * q_ddd,
    )


def time_average(values, t):
    """Trapezoidal time average, independent of sample count."""
    if len(values) < 2 or t[-1] <= t[0]:
        return float(np.mean(values)) if len(values) else 0.0
    return float(np.trapz(values, t) / (t[-1] - t[0]))


def road_is_blocked(
    obs_frenet,
    d_min,
    d_max,
    ego_width,
    obs_width,
    safety_margin,
    longitudinal_tolerance=8.0,
):
    """Whether one longitudinal obstacle group blocks every feasible d.

    A single obstacle is deliberately not classified as a full blockage:
    Rev11 should prefer a lateral avoidance candidate whenever one exists.
    """
    if len(obs_frenet) < 2:
        return False

    sorted_obs = sorted(obs_frenet, key=lambda item: item[0])
    groups = []
    for obs in sorted_obs:
        if not groups or abs(obs[0] - groups[-1][-1][0]) > longitudinal_tolerance:
            groups.append([obs])
        else:
            groups[-1].append(obs)

    center_min = d_min + ego_width / 2.0
    center_max = d_max - ego_width / 2.0
    forbidden_half_width = (ego_width + obs_width) / 2.0 + safety_margin

    for group in groups:
        if len(group) < 2:
            continue
        intervals = sorted(
            (
                max(center_min, d - forbidden_half_width),
                min(center_max, d + forbidden_half_width),
            )
            for _, d in group
        )
        covered_until = center_min
        for left, right in intervals:
            if right < center_min or left > center_max:
                continue
            if left > covered_until + 1e-6:
                break
            covered_until = max(covered_until, right)
        if covered_until >= center_max - 1e-6:
            return True
    return False


def clean_reference_polyline(rx, ry, min_gap, max_turn_deg=120.0):
    """전역 reference 의 절점 결함을 제거한다. (07-2 안 A · 정제 cleaning)

    racetrack-v0 차선은 끝점과 다음 차선 시작점이 어긋난다 — 6/9 절점에 합계
    3.0992 m 다. 그 중 5곳은 진행방향 성분이 **음수**여서 짧은 되꺾임 세그먼트를
    남긴다 (EXPERIMENT_LOG B-07e).

    **`min_gap` 이 실질적인 손잡이다.** 결함 세그먼트가 전부 짧기(0.02–0.42 m)
    때문이다. `max_turn_deg` 는 30–120° 어느 값을 줘도 결과가 같다 — 결함의
    꺾임각이 최대 34° 여서 임계에 걸리지 않는다 (B-07f).

    `min_gap` 은 **절대 길이**다. 표본 간격보다 크게 주면 정상 표본까지 지운다.
    호출부에서 `0.5 × step_s` 처럼 간격에 비례해 넘긴다.
    """
    x = np.asarray(rx, dtype=float)
    y = np.asarray(ry, dtype=float)
    if x.size < 3:
        return x, y

    gap = np.hypot(np.diff(x), np.diff(y))
    keep = np.concatenate([[True], gap > float(min_gap)])
    if keep.sum() >= 3:
        x, y = x[keep], y[keep]

    max_turn = np.deg2rad(float(max_turn_deg))
    for _ in range(4):          # 스파이크가 다른 스파이크를 가릴 수 있다
        if x.size < 3:
            break
        heading = np.arctan2(np.diff(y), np.diff(x))
        turn = np.abs((np.diff(heading) + np.pi) % (2.0 * np.pi) - np.pi)
        spike = np.where(turn > max_turn)[0] + 1
        if spike.size == 0:
            break
        keep = np.ones(x.size, dtype=bool)
        keep[spike] = False
        if keep.sum() < 3:
            break
        x, y = x[keep], y[keep]
    return x, y


def resample_reference_uniform(rx, ry, spacing, laps=1):
    """닫힌 reference 를 **호장 등간격**으로 재샘플한다. (07-2b)

    ## 왜 필요한가

    | 이유 | 내용 |
    |---|---|
    | **적합 편향 제거** | 최소제곱 적합은 점을 **개수로** 가중한다. 정제 전 표본 간격이 최소 0.0189 m · 최대 1.0 m 로 **52.9배** 차이 나므로 촘촘한 구간이 적합을 끌어당긴다 |
    | **backward step 제거** | 호장 단조 매개화로 다시 그리므로 되꺾임이 구조적으로 사라진다. 실측에서 정제 없이 재샘플만 해도 2개 → **0개** 가 된다 (B-07f) |
    | 슬라이스 길이 ↔ 점 개수 확정 | 07-1c 의 「20 m → 20점」이 성립한다 |

    ## 간격을 1.0 m 로 둔다

    촘촘하게 재샘플하면 **유한차분 곡률이 나빠진다.** 폴리라인은 조각별 직선이라
    간격을 좁히면 방향 변화가 원래 꼭짓점에 몰려 2차 차분이 커진다. 실측에서
    1.0 → 0.25 m 로 좁히면 곡률 오차 rms 가 0.00935 → 0.04498 [1/m] 로
    **4.8배 커진다** (B-07f). 국소 2차 함수 적합은 여러 점을 평균하므로 거의
    영향을 받지 않지만(1.37배), 1.0 m 가 어느 쪽에도 불리하지 않다.

    Parameters
    ----------
    laps : int
        **몇 바퀴를 펼칠지.** 2 이상이면 같은 루프를 이어 반복한다. 슬라이스가
        루프 끝을 넘어갈 때 「끝 + 시작」을 이어 붙이지 않게 하는 장치다 —
        그 이음 처리가 후퇴 점프를 만들었다 (07-1a). `wrap_station` 과 함께 쓴다.

    Returns
    -------
    (rx, ry, rs, lap_length) : 재샘플 좌표 · 누적 호장 · **한 바퀴 둘레**
    """
    x = np.asarray(rx, dtype=float)
    y = np.asarray(ry, dtype=float)
    spacing = float(spacing)
    if spacing <= 0.0:
        raise ValueError("spacing must be positive")
    laps = int(laps)
    if laps < 1:
        raise ValueError("laps must be >= 1")

    # 닫는 현을 포함해 누적 호장을 만든다 (perimeter contract, 07-1b)
    px = np.append(x, x[0])
    py = np.append(y, y[0])
    seg = np.hypot(np.diff(px), np.diff(py))
    lap_length = float(seg.sum())
    n_per_lap = max(int(round(lap_length / spacing)), 4)
    exact = lap_length / n_per_lap          # 루프가 정확히 닫히도록 미세 조정

    s_closed = np.concatenate(([0.0], np.cumsum(seg)))
    s_targets = np.arange(n_per_lap * laps, dtype=float) * exact
    s_query = np.mod(s_targets, lap_length)
    out_x = np.interp(s_query, s_closed, px)
    out_y = np.interp(s_query, s_closed, py)
    return out_x, out_y, s_targets, lap_length


def wrap_station(s, lap_length):
    """자차 station 을 첫 바퀴 범위로 되돌린다. `laps >= 2` 와 함께 쓴다."""
    return float(s) % float(lap_length)


def extract_single_lane_reference(env, step_s=1.0, max_lanes=120, close_loop=True,
                                  resample_spacing=1.0, laps=1, clean=True):
    """전역 reference 를 만든다.

    파이프라인은 네 단계다.

    1. 차선 그래프를 따라 걸으며 `step_s` 간격으로 좌표를 모은다
    2. `close_loop` — 끝단 overshoot 를 잘라 루프를 닫는다 (07-1a)
    3. `clean` — 절점 결함 세그먼트를 지운다 (07-2 안 A, `min_gap = 0.5 × step_s`)
    4. `resample_spacing` — 호장 등간격으로 다시 그린다 (07-2b)

    `resample_spacing=None` 을 주면 3·4 단계를 건너뛰고 예전 동작을 그대로 낸다.

    Returns
    -------
    (rx, ry, rs) : 좌표와 누적 호장 [m]

    루프 주기가 필요하면 `reference_perimeter(rx, ry)` 를 쓴다. `laps >= 2` 로
    펼친 경우 그 값은 **펼친 전체 길이**이므로 한 바퀴 주기를 따로 받아야 한다 —
    `resample_reference_uniform` 을 직접 호출하면 `lap_length` 를 돌려준다.
    """
    road = env.unwrapped.road
    ego = env.unwrapped.vehicle

    lane_index = road.network.get_closest_lane_index(ego.position, ego.heading)

    pts, visited = [], set()
    start_lane = lane_index

    for _ in range(max_lanes):
        if lane_index in visited:
            break
        visited.add(lane_index)

        lane = road.network.get_lane(lane_index)
        s = 0.0
        while s < lane.length:
            p = lane.position(s, 0.0)
            pts.append([p[0], p[1]])
            s += step_s

        graph = road.network.graph
        fn, tn, lid = lane_index
        if tn not in graph:
            break
        next_tn = list(graph[tn].keys())[0]
        lanes = graph[tn][next_tn]
        next_lid = lid if lid < len(lanes) else 0
        lane_index = (tn, next_tn, next_lid)

        if lane_index == start_lane and len(pts) > 50:
            break

    pts = np.asarray(pts)
    rx, ry = pts[:, 0], pts[:, 1]
    if close_loop:
        # 끝단 overshoot 를 잘라 루프를 닫는다 (07-1a). 랩 이음부의 후퇴 점프를 없앤다.
        rx, ry = close_reference_loop(rx, ry)
    if resample_spacing is None:
        return rx, ry, build_s_from_xy(rx, ry)
    if clean:
        rx, ry = clean_reference_polyline(rx, ry, min_gap=0.5 * float(step_s))
    rx, ry, rs, _ = resample_reference_uniform(rx, ry, resample_spacing, laps=laps)
    return rx, ry, rs


def close_reference_loop(rx, ry):
    """루프 reference 의 끝단 overshoot 를 잘라 닫는다. (07-1a)

    rev11 의 동명 함수와 같은 처방이다. 차선마다 `while s < lane.length` 로 걷기
    때문에 마지막 차선에서 시작점을 지나쳐 버리고, 랩 슬라이스에 후퇴 점프가
    들어온다 (EXPERIMENT_LOG B-07c ③).
    """
    x = np.asarray(rx, dtype=float)
    y = np.asarray(ry, dtype=float)
    keep = x.size
    while keep > 5:
        i = keep - 1
        tangent = np.array([x[i] - x[i - 1], y[i] - y[i - 1]], dtype=float)
        norm = float(np.linalg.norm(tangent))
        if norm <= 1e-12:
            keep -= 1
            continue
        tangent /= norm
        chord = np.array([x[0] - x[i], y[0] - y[i]], dtype=float)
        if float(chord @ tangent) > 0.0:
            break
        keep -= 1
    return x[:keep], y[:keep]


def reference_perimeter(rx, ry):
    """닫힌 reference 의 둘레. 닫는 현을 포함한다. (07-1b)

    루프의 주기는 `rs[-1]` 이 아니라 이 값이다.

    **해석적 둘레 348.2225 m 를 쓰지 말 것 (D-74).** 그 값은 차선 길이의 단순
    합이고, racetrack-v0 차선은 절점에서 겹쳐서 진행방향 성분의 합이 −2.9222 m 다.
    즉 겹친 구간을 두 번 센다. 실 주행 거리는 **345.3004 m** 다
    (EXPERIMENT_LOG B-07f ⑥).
    """
    x = np.asarray(rx, dtype=float)
    y = np.asarray(ry, dtype=float)
    segments = np.hypot(np.diff(x), np.diff(y))
    closing = float(np.hypot(x[0] - x[-1], y[0] - y[-1]))
    return float(segments.sum() + closing)


def slice_local_reference(rx, ry, rs, si, s_window=35.0, track_len=None,
                          anchor="vertex"):
    """전역 reference 에서 국소 슬라이스를 뜬다.

    **구현은 [`common/frenet_geometry.py`](../common/frenet_geometry.py) 가 정본이다.**
    `anchor` 의 뜻은 그쪽 docstring 을 보라 — `"ego"` 로 두면 슬라이스 `s = 0` 이
    자차 station 이 되어 **`Δs` 톱니가 사라진다** (FP-10c).

    `track_len` 은 루프의 **주기**다. `rs[-1]` 이 아니라 닫는 현을 포함한 둘레다
    (07-1b).
    """
    if track_len is None:
        track_len = reference_perimeter(rx, ry)
    return _FG.slice_local_reference_on_polyline(
        rx, ry, rs, si, s_window, track_len, anchor=anchor)

def control_window_length(speed, t_preview=2.0, c_min=2.0, wheelbase=5.0,
                          resample_spacing=1.0, min_points=6, look_ahead=None):
    """제어기 곡률 추정 범위의 길이 `W` [m]. (07-1c)

    `W = v_x · t_preview + c_min` 을 기본으로 하고, 세 하한을 모두 만족시킨다.

    | # | 요건 | 식 |
    |---|---|---|
    | (a) | 전륜 축이 탐색 범위 이내에 있어야 한다 | `W >= wheelbase` |
    | (b) | PP look-ahead 목표점이 탐색 범위 이내에 있어야 한다 | `W >= L_d` |
    | (c) | 2차 함수로 적합(fitting)하는 데 사용할 점이 충분해야 한다 | `W >= min_points * ds` |

    `look_ahead` 를 주지 않으면 (b)를 적용하지 않는다 — PP 가 아닌 제어기에서는
    목표점 탐색이 없다.

    `t_preview` 는 **MPC 예측 구간과 별개다.** 이 환경에는 조향 액추에이터 지연이
    없어(`BicycleVehicle` 이 `delta_f` 를 그대로 쓴다) 보상해야 할 실제 지연이
    60–70 ms 뿐이다. 따라서 `t_preview` 는 사실상 **적합 범위 길이(= 평활 강도)** 로
    작동한다 (D-69).
    """
    width = max(float(speed), 0.0) * float(t_preview) + float(c_min)
    width = max(width, float(wheelbase))                      # (a)
    if look_ahead is not None:
        width = max(width, float(look_ahead))                 # (b)
    width = max(width, int(min_points) * float(resample_spacing))   # (c)
    return float(width)


# ------------------------------------------------- 07-1c slice contract
def rear_axle_center(x, y, yaw, wheelbase=5.0):
    """차량 기준점을 **후륜 축 중심**으로 옮긴다. (07-1c)

    HighwayEnv `Vehicle.position` 은 **CG(무게중심)** 다. `l_r = wheelbase / 2` 만큼
    뒤로 옮기면 후륜 축 중심이다.

    | 기호 | 값 | 의미 |
    |---|---|---|
    | `wheelbase` (`L`) | 5.0 m | `Vehicle.LENGTH`. **실제 차량 제원이 아니다** |
    | `l_r` | 2.5 m | CG → 후륜 축 중심 거리 |

    Returns
    -------
    (x_rear, y_rear) : 후륜 축 중심 좌표 [m]
    """
    l_r = 0.5 * float(wheelbase)
    return (float(x) - l_r * np.cos(float(yaw)),
            float(y) - l_r * np.sin(float(yaw)))


def slice_control_window(rx, ry, rs, x, y, yaw, speed, *,
                         t_preview=2.0, c_min=2.0, wheelbase=5.0,
                         resample_spacing=1.0, min_points=6, look_ahead=None,
                         track_len=None, lap_length=None):
    """제어기용 지역 경로. **후륜 축 중심 원점 · 전방 전용.** (07-1c)

    ## 왜 후륜 축 중심인가

    06단계 결함 1 은 「지역 경로가 차량보다 **앞에서** 시작한다」였다 — 참 횡오차가
    0 인데 투영 거리 p95 가 CG 0.9404 m · 후륜 축 3.4400 m 로 나왔다 (B-06d).

    슬라이스 원점을 후륜 축 중심 투영점에 붙이면 **그 조건이 정의상 성립할 수 없다.**
    후방 여유(margin)로 덮는 처방을 폐기한 이유가 이것이다 (ARCHIVE_NOTES A-39).

    ## 경계 클램프가 정상 동작이 된다

    슬라이스 시작점이 곧 투영점이므로 `project_to_polyline` 의 `t <= 0` 클램프가
    **정상 동작**이다. 결함으로 세지 않는다 — `ratio_saturated_frac` 은 `t >= 1`
    쪽만 본다.

    ## 두 바퀴 펼친 reference 를 받으면 이음 처리를 하지 않는다

    `lap_length` 를 주면 자차 station 만 그 값으로 wrap 하고 슬라이스는 **연속한
    인덱스 구간**으로 자른다. 「끝 + 시작」 이어 붙이기가 사라지므로 07-1a 가 고친
    후퇴 점프가 생길 수 없다 (B-07e ⑥).

    Returns
    -------
    (rx_l, ry_l, rs_l, origin) — `origin` 은 `(x_rear, y_rear, s_rear, d_rear, W)`.
    점이 부족하면 `(None, None, None, None)`.

    `rs_l[0] = 0` 이 **후륜 축 중심 투영점**이다. 플래너·제어기가 쓰는 국소 station 은
    상수로 정해진다 — 후륜 축 0 · CG `l_r` · 전륜 축 `wheelbase`.
    """
    x_rear, y_rear = rear_axle_center(x, y, yaw, wheelbase=wheelbase)
    # **투영은 첫 바퀴에만 한다.** 두 바퀴 펼친 reference 에는 같은 좌표가 두 번
    # 나오므로 전체에 투영하면 최근접 탐색이 **두 번째 바퀴 사본을 고를 수 있다** —
    # 실측에서 station 60.0 m 가 402.8 m 로 잡혔다. 거리가 동률이라 argmin 이
    # 어느 쪽을 고를지 정해지지 않는다.
    if lap_length is not None:
        n_lap = int(np.searchsorted(rs, float(lap_length), side="right"))
        n_lap = int(np.clip(n_lap, 2, rs.size - 1))
        px, py, ps = rx[:n_lap + 1], ry[:n_lap + 1], rs[:n_lap + 1]
    else:
        px, py, ps = rx, ry, rs
    s_rear, d_rear, _hdg = project_to_polyline(x_rear, y_rear, px, py, ps)
    width = control_window_length(
        speed, t_preview=t_preview, c_min=c_min, wheelbase=wheelbase,
        resample_spacing=resample_spacing, min_points=min_points,
        look_ahead=look_ahead,
    )

    if lap_length is None:
        rx_l, ry_l, rs_l = slice_local_reference(
            rx, ry, rs, s_rear, s_window=width, track_len=track_len)
        if rx_l is None:
            return None, None, None, None
        return rx_l, ry_l, rs_l, (x_rear, y_rear, s_rear, d_rear, width)

    # 두 바퀴 펼친 reference — 자차 station 만 첫 바퀴로 되돌린다
    s_start = wrap_station(s_rear, lap_length)

    # **원단을 한 표본 더 가져온다.** `rs <= s_start + width` 로만 자르면 마지막
    # 부분 구간이 빠져 경로 길이가 요청보다 최대 `ds` 짧아진다 — 실측에서 요청
    # 8.00 m 에 실제 7.007 m 였다. 그러면 far-end contract 이 깨져 PP 목표점(L_d)이
    # 경로 밖으로 나간다.
    first = int(np.searchsorted(rs, s_start, side="right"))
    last = int(np.searchsorted(rs, s_start + width, side="left"))
    last = min(last, rs.size - 1)
    if last < first:
        return None, None, None, None

    # **투영점 자체를 첫 표본으로 넣는다.** 그래야 `rs_l[0] = 0` 이 후륜 축 중심
    # 투영점과 정확히 일치한다. 앞 표본을 그대로 쓰면 원점이 최대 `ds` 만큼 앞으로
    # 밀려 국소 station 상수(후륜 0 · CG `l_r` · 전륜 축 `wheelbase`)가 틀린다.
    proj_x = float(np.interp(s_start, rs[:last + 2], rx[:last + 2]))
    proj_y = float(np.interp(s_start, rs[:last + 2], ry[:last + 2]))
    rx_l = np.concatenate(([proj_x], rx[first:last + 1]))
    ry_l = np.concatenate(([proj_y], ry[first:last + 1]))
    rs_l = np.concatenate(([0.0], rs[first:last + 1] - s_start))

    if rx_l.size < int(min_points):
        return None, None, None, None
    return rx_l, ry_l, rs_l, (x_rear, y_rear, s_rear, d_rear, width)


def get_frenet_distance(s1, d1, s2, d2, size1, size2):
    """
    REV5: Frenet-based distance calculation (방안 3-C)
    Fast filtering for collision check
    
    Parameters:
    - s1, d1: Position 1 in Frenet coordinates
    - s2, d2: Position 2 in Frenet coordinates
    - size1: (length, width) of object 1
    - size2: (length, width) of object 2
    
    Returns:
    - Approximate minimum distance
    """
    # Longitudinal and lateral distances
    ds = abs(s1 - s2)
    dd = abs(d1 - d2)
    
    # Safety margins (half sizes)
    s_margin = (size1[0] + size2[0]) / 2.0
    d_margin = (size1[1] + size2[1]) / 2.0
    
    # Collision check
    if ds < s_margin and dd < d_margin:
        return 0.0  # Collision
    
    # Minimum distance calculation
    if ds < s_margin:
        return dd - d_margin
    elif dd < d_margin:
        return ds - s_margin
    else:
        # Diagonal distance
        return float(np.hypot(ds - s_margin, dd - d_margin))


def stop_quintic_peak_speed(v0, delta):
    """정지 5차의 **최대 `ṡ`**. `delta = D/T − v₀` 다.

    `s(0)=0, ṡ(0)=v₀, s̈(0)=0 → s(T)=D, ṡ(T)=0, s̈(T)=0` 인 5차에서
    `Δ = D − v₀T` 로 두면 계수가

        c₃T³ = 10Δ + 4v₀T,  c₄T⁴ = −15Δ − 7v₀T,  c₅T⁵ = 6Δ + 3v₀T

    이고, `τ = t/T` 로 정규화하면 **`ṡ` 가 `(v₀, δ)` 만의 함수**가 된다.

        ṡ(τ) = v₀ + (30δ+12v₀)τ² − (28v₀+60δ)τ³ + (15v₀+30δ)τ⁴

    수치해와 **1e−14** 로 일치함을 확인했다.
    """
    tau = np.linspace(0.0, 1.0, 257)
    v0 = float(v0)
    d = float(delta)
    return float(np.max(v0 + (30.0 * d + 12.0 * v0) * tau**2
                        - (28.0 * v0 + 60.0 * d) * tau**3
                        + (15.0 * v0 + 30.0 * d) * tau**4))


def reachable_stop_distance(v0, terminal_time, speed_limit):
    """`T` 안에 서되 `ṡ` 최대가 `speed_limit` 을 넘지 않는 **최대 거리** [m].

    `ṡ_max` 가 `δ` 에 대해 단조 증가하므로 이분법으로 푼다.
    `v₀ ≥ speed_limit` 이면 애초에 성립하지 않으므로 등감속 거리를 돌려준다.
    """
    v0 = max(float(v0), 0.0)
    T = max(float(terminal_time), 1e-3)
    lim = float(speed_limit)
    if v0 > lim:
        # 이미 관문 위다. 어떤 `D` 로도 `ṡ_max ≥ v₀ > lim` 이라 성립하지 않는다.
        # 즉시 감속하는 등감속 거리를 돌려준다.
        return 0.5 * v0 * T
    # **`δ` 를 음수까지 뒤진다.** `v₀` 가 관문에 가까우면 `δ = 0`(등속 거리)에서
    # 이미 초과한다 — `v₀ = 6.0` · 관문 6.5 에서 `ṡ_max` 가 8.625 다.
    # `δ = −v₀`(`D = 0`) 이면 `ṡ_max = v₀ ≤ lim` 이므로 반드시 해가 있다.
    lo, hi = -v0, -v0
    step = max(v0, 1.0)
    while stop_quintic_peak_speed(v0, hi) <= lim and hi < 1e4:
        lo, hi = hi, hi + step        # 상한을 넓힌다
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if stop_quintic_peak_speed(v0, mid) <= lim:
            lo = mid
        else:
            hi = mid
    return max(T * (v0 + lo), 0.0)


def get_box_corners(pos, heading, size):
    """
    REV5: Get 4 corners of oriented bounding box (방안 3-A)
    
    Parameters:
    - pos: (x, y) center position
    - heading: orientation angle (radians)
    - size: (length, width)
    
    Returns:
    - 4x2 array of corner positions
    """
    x, y = pos
    length, width = size
    
    # Half dimensions
    half_l = length / 2.0
    half_w = width / 2.0
    
    # Local corners (in vehicle frame)
    local_corners = np.array([
        [+half_l, +half_w],  # Front-right
        [+half_l, -half_w],  # Front-left
        [-half_l, -half_w],  # Rear-left
        [-half_l, +half_w],  # Rear-right
    ])
    
    # Rotation matrix
    cos_h = np.cos(heading)
    sin_h = np.sin(heading)
    
    # Transform to global frame
    global_corners = np.zeros((4, 2))
    for i in range(4):
        lx, ly = local_corners[i]
        global_corners[i, 0] = x + cos_h * lx - sin_h * ly
        global_corners[i, 1] = y + sin_h * lx + cos_h * ly
    
    return global_corners


def check_obb_collision(corners1, corners2):
    """
    REV5: Check collision between two OBBs using Separating Axis Theorem (SAT)
    
    Parameters:
    - corners1: 4x2 array of box 1 corners
    - corners2: 4x2 array of box 2 corners
    
    Returns:
    - True if collision, False otherwise
    """
    # Get axes to test (perpendicular to each edge)
    def get_axes(corners):
        axes = []
        for i in range(4):
            p1 = corners[i]
            p2 = corners[(i + 1) % 4]
            edge = p2 - p1
            # Perpendicular axis (2D)
            axis = np.array([-edge[1], edge[0]])
            axis = axis / (np.linalg.norm(axis) + 1e-10)
            axes.append(axis)
        return axes
    
    axes = get_axes(corners1) + get_axes(corners2)
    
    # Test each axis
    for axis in axes:
        # Project corners onto axis
        proj1 = np.dot(corners1, axis)
        proj2 = np.dot(corners2, axis)
        
        # Get min/max projections
        min1, max1 = np.min(proj1), np.max(proj1)
        min2, max2 = np.min(proj2), np.max(proj2)
        
        # Check for separation
        if max1 < min2 or max2 < min1:
            return False  # Separated on this axis
    
    return True  # No separating axis found → collision


def get_obb_min_distance(corners1, corners2):
    """
    REV5: Get minimum distance between two OBBs
    Approximate using corner-to-corner and corner-to-edge distances
    """
    min_dist = np.inf
    
    # Corner to corner distances
    for c1 in corners1:
        for c2 in corners2:
            dist = np.hypot(c1[0] - c2[0], c1[1] - c2[1])
            min_dist = min(min_dist, dist)
    
    # Corner to edge distances (simplified)
    for c1 in corners1:
        for i in range(4):
            p1 = corners2[i]
            p2 = corners2[(i + 1) % 4]
            # Point to line segment distance
            dist = point_to_segment_distance(c1, p1, p2)
            min_dist = min(min_dist, dist)
    
    for c2 in corners2:
        for i in range(4):
            p1 = corners1[i]
            p2 = corners1[(i + 1) % 4]
            dist = point_to_segment_distance(c2, p1, p2)
            min_dist = min(min_dist, dist)
    
    return float(min_dist)


def point_to_segment_distance(point, seg_start, seg_end):
    """Calculate distance from point to line segment"""
    px, py = point
    x1, y1 = seg_start
    x2, y2 = seg_end
    
    dx = x2 - x1
    dy = y2 - y1
    
    if dx == 0 and dy == 0:
        return np.hypot(px - x1, py - y1)
    
    t = ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy)
    t = np.clip(t, 0.0, 1.0)
    
    closest_x = x1 + t * dx
    closest_y = y1 + t * dy
    
    return float(np.hypot(px - closest_x, py - closest_y))


def select_velocity_candidates_adaptive(v_current, min_ds, obs_frenet):
    """
    .. warning::
       **죽은 코드다 — 호출 지점이 없다** (REV8 잔재).
       ``v_current`` 와 ``obs_frenet`` 을 인자로 받고 **쓰지 않으며**,
       속도 후보를 ``[0, 1, 2, 3]`` 으로 **하드코딩**한다.
       `v_cruise != 3.0` 에서 틀린 값을 낸다. **배선하기 전에 다시 쓰라.**

    REV8: Adaptive velocity sampling based on situation
    
    Priority 2: Situation-based sampling
    - Selects appropriate velocity candidates based on distance to obstacle
    - Reduces computation by sampling only relevant velocities
    
    Parameters:
    - v_current: Current velocity
    - min_ds: Minimum distance to closest obstacle
    - obs_frenet: List of obstacle positions in Frenet
    
    Returns:
    - vf_candidates: List of final velocity candidates
    """
    if min_ds < 10.0:
        # Very close to obstacle - must slow down or stop
        return [0.0, 1.0, 2.0]
    elif min_ds < 30.0:
        # Close to obstacle - consider slowing down
        return [1.5, 2.5, 3.0]
    elif min_ds < 50.0:
        # Medium distance - slight adjustment or cruise
        return [2.5, 3.0]
    else:
        # Far from obstacle - cruise only
        return [3.0]


def select_acceleration_candidates_adaptive(v_current, min_ds, obs_frenet):
    """
    .. warning::
       **죽은 코드다 — 호출 지점이 없다** (REV8 잔재).
       ``v_current`` 와 ``obs_frenet`` 을 인자로 받고 **쓰지 않으며**,
       속도 후보를 ``[0, 1, 2, 3]`` 으로 **하드코딩**한다.
       `v_cruise != 3.0` 에서 틀린 값을 낸다. **배선하기 전에 다시 쓰라.**

    REV8: Adaptive acceleration sampling based on situation
    
    Priority 2: Situation-based sampling
    
    Parameters:
    - v_current: Current velocity
    - min_ds: Minimum distance to closest obstacle
    - obs_frenet: List of obstacle positions in Frenet
    
    Returns:
    - a_candidates: List of acceleration candidates
    """
    if min_ds < 10.0:
        # Very close - must brake
        return [-0.8, -0.4, 0.0]
    elif min_ds < 30.0:
        # Close - brake or coast
        return [-0.4, -0.2, 0.0]
    elif min_ds < 50.0:
        # Medium distance - coast or slight accel
        return [-0.2, 0.0, 0.3]
    else:
        # Far - coast or accelerate
        return [0.0, 0.3, 0.6]


def generate_velocity_profile_constant_accel(v_start, v_end, horizon_T, N):
    """Generate a smooth final-velocity trajectory.

    The legacy name is retained for API compatibility.  Unlike Rev10's
    constant acceleration, the quintic transition has zero acceleration at
    both ends and a finite, measurable jerk throughout the maneuver.
    """
    t_array = np.linspace(0, horizon_T, N)
    v_profile, a_profile, _, _ = quintic_smoothstep_profile(
        v_start, v_end, horizon_T, N
    )
    v_profile = np.clip(v_profile, 0.0, None)  # No negative velocity

    dt = horizon_T / max(N - 1, 1)
    s_profile = np.zeros(N)
    if N > 1:
        s_profile[1:] = np.cumsum(
            0.5 * (v_profile[:-1] + v_profile[1:]) * dt
        )
    return s_profile, v_profile, a_profile


def generate_velocity_profile_constant_accel_input(v_start, a_input, horizon_T, N):
    """
    REV7: Generate velocity profile with constant acceleration input
    
    Approach 3: Acceleration sampling
    - Applies constant acceleration throughout horizon
    - Physics: v(t) = v_start + a*t
    
    Parameters:
    - v_start: Initial velocity
    - a_input: Constant acceleration input
    - horizon_T: Time horizon
    - N: Number of points
    
    Returns:
    - s_profile: Position profile [N]
    - v_profile: Velocity profile [N]
    - a_profile: Acceleration profile [N]
    """
    dt = horizon_T / (N - 1)
    
    # Generate profiles
    t_array = np.linspace(0, horizon_T, N)
    v_profile = v_start + a_input * t_array
    v_profile = np.clip(v_profile, 0.0, None)  # No negative velocity
    
    # Position by integration: s(t) = v_start*t + 0.5*a*t^2
    s_profile = v_start * t_array + 0.5 * a_input * t_array**2
    
    # Acceleration (constant)
    a_profile = np.full(N, a_input)
    
    return s_profile, v_profile, a_profile


def _rev11_reference_plan_unused(
    di, rx, ry, rs, obs_frenet, obs_cartesian,
    ego_heading, ego_size, obs_size,
    v_current=3.0,
    min_ds_ahead=np.inf,  # REV10: pass pre-computed distance from main loop
    d_min=-0.55,   # 차선 폭 3.5 m 기준 (구 5 m: -1.3)
    d_max=4.05,    # 차선 폭 3.5 m 기준 (구 5 m:  6.3)
    n_df=21,
    col_r=3.0,
    target_lane_d=0.0,
    w_safety=20.0,
    w_offset=2.0,
    w_jerk_lat=0.01,
    w_jerk_lon=0.2,
    w_accel=0.3,
    w_velocity=10.0,
    w_forward=5.0,
    w_boundary=3.0,
    sigma=20.0,
    safe_dist=25.0,
    safety_margin=3.0,  # NEW: safety distance before obstacle
    horizon_T=2.2,
    N=30,
    v_cruise=3.0,
    control_dt=0.2,
    longitudinal_mode='velocity'  # NEW: 'velocity' or 'acceleration'
):
    """Plan one normalized-cost longitudinal/lateral trajectory."""
    best_cost = np.inf
    best_path = None
    best_v_profile = None
    best_a_planned = None
    best_diagnostics = None

    del ego_heading, col_r  # Retained in the API for comparison compatibility.
    t_array = np.linspace(0.0, horizon_T, N)
    dt_over_T = 1.0 / max(N - 1, 1)
    lane_scale = max(abs(d_max - d_min), 1.0)
    speed_scale = max(v_cruise, 1.0)
    accel_scale = 2.0
    jerk_scale = 4.0
    blocked = road_is_blocked(
        obs_frenet,
        d_min,
        d_max,
        ego_size[1],
        obs_size[1],
        safety_margin,
    )
    obstacle_geometry = [
        (
            obs_pos,
            obs_heading,
            get_box_corners(obs_pos, obs_heading, obs_size),
        )
        for obs_pos, obs_heading in obs_cartesian
    ]

    # REV10: Use pre-computed min_ds_ahead from main loop
    # (This is the correct forward distance, not absolute s coordinate)

    # Lateral samples
    df_candidates = np.linspace(d_min, d_max, n_df)
    
    # REV10: Always provide full velocity candidates
    # (Adaptive filtering was hiding deceleration options)
    if longitudinal_mode == 'velocity':
        if blocked:
            vf_candidates = sorted(
                {0.0, min(1.5, v_current), min(v_cruise, v_current)}
            )
        else:
            vf_candidates = [v_cruise]
    elif longitudinal_mode == 'acceleration':
        a_candidates = [-0.8, -0.2, 0.0, 0.3]
    else:
        raise ValueError(f"Unknown longitudinal_mode: {longitudinal_mode}")
    
    # Soft boundary margins
    d_soft_min = d_min + 0.3
    d_soft_max = d_max - 0.3

    # Iterate over lateral samples
    for df in df_candidates:
        # Iterate over longitudinal samples
        if longitudinal_mode == 'velocity':
            lon_samples = vf_candidates
        else:
            lon_samples = a_candidates
        
        for lon_sample in lon_samples:
            # Generate longitudinal profile
            if longitudinal_mode == 'velocity':
                vf = lon_sample
                lon, v_profile, a_profile = generate_velocity_profile_constant_accel(
                    v_current, vf, horizon_T, N
                )
            else:
                a_input = lon_sample
                lon, v_profile, a_profile = generate_velocity_profile_constant_accel_input(
                    v_current, a_input, horizon_T, N
                )
            
            # Smooth lateral profile with zero endpoint velocity/acceleration.
            lat, lat_speed, lat_accel, lat_jerk = quintic_smoothstep_profile(
                di, df, horizon_T, N
            )
            if np.max(np.abs(lat_speed)) > 2.5 or np.max(np.abs(lat_accel)) > 4.0:
                continue
            lon_jerk = np.gradient(a_profile, t_array, edge_order=2)

            xs, ys = [], []
            headings = []
            J_safety = 0.0
            J_offset = time_average(
                ((lat - target_lane_d) / lane_scale) ** 2, t_array
            )
            J_jerk_lat = time_average((lat_jerk / jerk_scale) ** 2, t_array)
            J_jerk_lon = time_average((lon_jerk / jerk_scale) ** 2, t_array)
            J_accel = time_average((a_profile / accel_scale) ** 2, t_array)
            J_velocity = time_average(
                ((v_profile - v_cruise) / speed_scale) ** 2, t_array
            )
            J_forward = 0.0
            J_boundary = 0.0
            collided = False

            for k, (s, d) in enumerate(zip(lon, lat)):
                integration_weight = dt_over_T
                if k == 0 or k == N - 1:
                    integration_weight *= 0.5

                # Hard boundary constraint
                if d < d_min or d > d_max:
                    collided = True
                    break
                
                # Soft boundary penalty
                if d < d_soft_min:
                    margin = d_soft_min - d
                    J_boundary += (margin / 0.3) ** 2 * integration_weight
                elif d > d_soft_max:
                    margin = d - d_soft_max
                    J_boundary += (margin / 0.3) ** 2 * integration_weight
                
                # 이 함수는 죽은 코드다 (이름 그대로). `heading_interp` 를 인자로
                # 받지 않으므로 **명시적으로 끈다** — 전역 이름을 참조하면 NameError 다
                x, y, ref_heading = frenet_to_cartesian(
                    s, d, rx, ry, rs, heading_interp=False)
                heading = ref_heading + np.arctan2(
                    lat_speed[k], max(v_profile[k], 0.1)
                )
                xs.append(x)
                ys.append(y)
                headings.append(heading)
                ego_corners = None

                # Physics-based braking is active only for a full road blockage.
                if blocked and 0.0 < min_ds_ahead < np.inf:
                    remaining = max(
                        min_ds_ahead
                        - s
                        - ego_size[0] / 2.0
                        - obs_size[0] / 2.0
                        - safety_margin,
                        0.0,
                    )
                    v_safe = min(v_cruise, np.sqrt(2.0 * 0.8 * remaining))
                    speed_excess = max(v_profile[k] - v_safe, 0.0) / speed_scale
                    J_forward += speed_excess**2 * integration_weight

                # Cartesian filter with precise OBB clearance nearby.
                for obs_pos, obs_heading_obs, obs_corners in obstacle_geometry:
                    center_dist = np.hypot(x - obs_pos[0], y - obs_pos[1])
                    bounding_radius = 0.5 * (
                        np.hypot(*ego_size) + np.hypot(*obs_size)
                    )
                    if center_dist > safe_dist + bounding_radius:
                        continue

                    if center_dist < safety_margin + bounding_radius + 2.0:
                        if ego_corners is None:
                            ego_corners = get_box_corners(
                                (x, y), heading, ego_size
                            )
                        if check_obb_collision(ego_corners, obs_corners):
                            collided = True
                            break
                        dist = get_obb_min_distance(ego_corners, obs_corners)
                    else:
                        dist = max(center_dist - bounding_radius, 0.0)

                    # Collision and required clearance are hard feasibility checks.
                    # A small planning buffer covers discrete tracking error.
                    if dist < safety_margin + 0.25:
                        collided = True
                        break

                    # Continuous, dimensionless comfort cost outside the margin.
                    if dist < safe_dist:
                        z = (safe_dist - dist) / max(
                            safe_dist - safety_margin, 1e-6
                        )
                        J_safety += (
                            np.exp(-(dist - safety_margin) / max(sigma, 1e-6))
                            + z * z
                        ) * integration_weight
                
                if collided:
                    break

            if collided:
                continue

            components = {
                "safety": w_safety * J_safety,
                "offset": w_offset * J_offset,
                "jerk_lat": w_jerk_lat * J_jerk_lat,
                "jerk_lon": w_jerk_lon * J_jerk_lon,
                "accel": w_accel * J_accel,
                "velocity": w_velocity * J_velocity,
                "forward": w_forward * J_forward,
                "boundary": w_boundary * J_boundary,
            }
            cost = sum(components.values())

            if cost < best_cost:
                best_cost = cost
                best_path = (xs, ys)
                best_v_profile = v_profile
                # Fixed receding-horizon preview keeps the commanded
                # acceleration comparable at 5 Hz and 10 Hz.
                preview_dt = min(max(0.5, control_dt), horizon_T)
                preview_v = float(np.interp(preview_dt, t_array, v_profile))
                best_a_planned = (preview_v - v_current) / preview_dt
                best_diagnostics = {
                    "total": cost,
                    "blocked": blocked,
                    "target_lane_d": target_lane_d,
                    "selected_df": float(df),
                    "selected_longitudinal_sample": float(lon_sample),
                    **components,
                }

    if best_path is None:
        plan_once_lane_ref.last_diagnostics = {
            "total": np.inf,
            "blocked": blocked,
            "target_lane_d": target_lane_d,
        }
        return None, None, None
    plan_once_lane_ref.last_diagnostics = best_diagnostics
    return best_path, best_v_profile, best_a_planned


def _evaluate_polynomial(poly, t):
    return (
        np.array([poly.point(value) for value in t], dtype=float),
        np.array([poly.first(value) for value in t], dtype=float),
        np.array([poly.second(value) for value in t], dtype=float),
        np.array([poly.third(value) for value in t], dtype=float),
    )


# 곡률을 잴 때 쓰는 **호장 등간격** [m] (D-98).
# 0.1 m 는 최소 회전반경 12.7 m 에서 각도 0.45° 어치라 곡률을 충분히 분해한다.
_CURVATURE_RESAMPLE_M = 0.1

# 호장 재샘플로 만들 최소 점 개수. 이보다 짧은 경로는 재샘플하지 않는다.
_CURVATURE_MIN_POINTS = 5


def _curvature_on_arc_length(x, y, yaw_unwrapped, path_s,
                             spacing=_CURVATURE_RESAMPLE_M):
    """**호장 등간격으로 다시 뽑아** 곡률을 잰다 (D-98).

    곡률은 `κ = dψ/ds` 로 **호장의 함수**인데, 후보는 **시간 등간격**으로
    생성된다. 속도가 변하면 점 간격이 균일하지 않다 — 정지 계획에서는
    첫 간격 0.140 m 가 마지막 **0.0014 m** 로 **100배** 좁아진다.

    그 자리에서 `np.gradient(yaw, path_s)` 를 쓰면 분모가 0 에 가까워
    **마지막 점의 `|κ|` 가 23.8 ~ 1286** 까지 튄다. 게이트가 `np.any` 라
    그 한 점만으로 후보 전체가 탈락하고, 실측에서 **거부된 후보의 97.4 %가
    마지막 점에서 최대**였다 (EXPERIMENT_LOG FP-13a).

    호장 등간격으로 다시 뽑으면 간격을 20배 줄여도 `max|κ|` 가
    **0.44 → 0.48 로 수렴**한다 — 그 값이 참값이다.

    **원래 시간 격자 위치로 되돌려 준다** — 하류(비용·충돌·제어기 전달)가
    시간 격자를 쓰므로 배열 길이를 바꾸지 않는다.
    """
    if float(spacing) <= 0.0:
        # **구 동작** — 시간 격자에서 그대로 잰다
        return np.gradient(yaw_unwrapped, path_s, edge_order=1)
    total = float(path_s[-1])
    n = int(total / float(spacing))
    if n < _CURVATURE_MIN_POINTS:
        # 너무 짧아 재샘플이 무의미하다 — 원래 격자를 쓴다
        return np.gradient(yaw_unwrapped, path_s, edge_order=1)
    grid = np.linspace(0.0, total, n)
    yaw_u = np.interp(grid, path_s, yaw_unwrapped)
    k_u = np.gradient(yaw_u, grid, edge_order=1)
    # 시간 격자 위치로 되돌린다
    return np.interp(path_s, grid, k_u)


def _project_frenet_candidate_scalar(candidate, reference):
    """Original per-point implementation. Kept as the parity reference.

    ~187 scalar CubicSpline calls per candidate; 1.85 M per 20 s run.
    Use _project_frenet_candidate() instead.
    """
    x_values, y_values, yaw_values, speed_values = [], [], [], []
    for s, s_d, d, d_d in zip(
        candidate.s, candidate.s_d, candidate.d, candidate.d_d
    ):
        position = reference.position(float(s))
        if position is None:
            return False
        ref_x, ref_y = position
        ref_yaw = reference.yaw(float(s))
        ref_curvature = reference.curvature(float(s))
        scale = 1.0 - ref_curvature * d
        if abs(scale) < 1e-3:
            return False
        x_values.append(ref_x - np.sin(ref_yaw) * d)
        y_values.append(ref_y + np.cos(ref_yaw) * d)
        d_ds = d_d / max(abs(s_d), 1e-3)
        yaw_values.append(ref_yaw + np.arctan2(d_ds, scale))
        speed_values.append(np.hypot(scale * s_d, d_d))

    candidate.x = np.asarray(x_values)
    candidate.y = np.asarray(y_values)
    candidate.yaw = np.unwrap(np.asarray(yaw_values))
    candidate.speed = np.asarray(speed_values)
    path_s = build_s_from_xy(candidate.x, candidate.y)
    if path_s[-1] <= 1e-6:
        return False
    candidate.curvature = np.gradient(candidate.yaw, path_s, edge_order=1)
    return np.all(np.isfinite(candidate.curvature))


def _project_frenet_candidate(candidate, reference,
                              curvature_resample_m=_CURVATURE_RESAMPLE_M):
    """Frenet -> Cartesian projection, evaluated on the whole candidate at once.

    Identical arithmetic to _project_frenet_candidate_scalar(), but each spline
    is evaluated once on an array instead of once per point.  The scalar form
    dominated planner wall time (74 % of it, 1.85 M CubicSpline calls per 20 s
    run); batching is ~82x faster and changes no result.

    Early-exit differences are cosmetic: the scalar form bails at the first bad
    sample, this one tests all samples first.  Both return False.
    """
    s = np.asarray(candidate.s, dtype=float)
    if s.size == 0:
        return False
    if np.any(s < 0.0) or np.any(s > reference.s_max):
        return False  # scalar form: reference.position() returns None

    s_d = np.asarray(candidate.s_d, dtype=float)
    d = np.asarray(candidate.d, dtype=float)
    d_d = np.asarray(candidate.d_d, dtype=float)

    ref_x = reference.sx(s)
    ref_y = reference.sy(s)
    dx1, dy1 = reference.sx(s, 1), reference.sy(s, 1)
    dx2, dy2 = reference.sx(s, 2), reference.sy(s, 2)

    ref_yaw = np.arctan2(dy1, dx1)
    denominator = np.maximum((dx1 * dx1 + dy1 * dy1) ** 1.5, 1e-9)
    ref_curvature = (dx1 * dy2 - dy1 * dx2) / denominator

    scale = 1.0 - ref_curvature * d
    if np.any(np.abs(scale) < 1e-3):
        return False

    candidate.x = ref_x - np.sin(ref_yaw) * d
    candidate.y = ref_y + np.cos(ref_yaw) * d
    d_ds = d_d / np.maximum(np.abs(s_d), 1e-3)
    candidate.yaw = np.unwrap(ref_yaw + np.arctan2(d_ds, scale))
    candidate.speed = np.hypot(scale * s_d, d_d)

    path_s = build_s_from_xy(candidate.x, candidate.y)
    if path_s[-1] <= 1e-6:
        return False
    # **호장 등간격으로 재서 곡률을 낸다** (D-98). 시간 격자에서 재면 정지 계획의
    # 꼬리에서 `Δs → 0` 이라 `|κ|` 가 1000 대로 튀고 게이트가 후보를 몰살한다.
    candidate.curvature = _curvature_on_arc_length(
        candidate.x, candidate.y, candidate.yaw, path_s,
        spacing=curvature_resample_m)
    return bool(np.all(np.isfinite(candidate.curvature)))


def _build_longitudinal_polynomial(blocked, initial_speed, target, terminal_time,
                                   terminal_accel=0.0):
    """종방향 다항식.

    `blocked` 면 종단 조건이 **위치**(정지 지점)라 5차, 아니면 **속도**라 4차다.
    """
    if blocked:
        return QuinticPolynomial(
            0.0, initial_speed, 0.0, target, 0.0, 0.0, terminal_time
        )
    return QuarticPolynomial(
        0.0, initial_speed, 0.0, target, float(terminal_accel), terminal_time
    )


def _evaluate_longitudinal_hold(poly, t, t_lon):
    """종방향 다항식을 `t_lon` 까지 쓰고 **그 뒤는 등속으로 잇는다**.

    종·횡 `T` 를 분리하면 종방향이 먼저 끝난다. 다항식을 그 밖으로 외삽하면
    4차가 발산해 속도가 터진다 — 종단 조건을 유지하는 것이 물리적으로 맞다
    (`ṡ` 고정 · `s̈ = 0`).
    """
    t = np.asarray(t, dtype=float)
    tl = float(t_lon)
    tc = np.minimum(t, tl)
    s_ = np.array([poly.point(x) for x in tc], dtype=float)
    v_ = np.array([poly.first(x) for x in tc], dtype=float)
    a_ = np.array([poly.second(x) for x in tc], dtype=float)
    j_ = np.array([poly.third(x) for x in tc], dtype=float)
    over = t > tl
    if np.any(over):
        s_end = float(poly.point(tl)); v_end = float(poly.first(tl))
        s_[over] = s_end + v_end * (t[over] - tl)
        v_[over] = v_end
        a_[over] = 0.0
        j_[over] = 0.0
    return s_, v_, a_, j_


def _native_fot_feasible(
    candidate,
    obs_cartesian,
    ego_size,
    obs_size,
    d_min,
    d_max,
    max_speed=_DEFAULT_MAX_SPEED,
    max_accel=_DEFAULT_MAX_ACCEL,
    max_curvature=_DEFAULT_MAX_CURVATURE,
    max_lateral_accel=_DEFAULT_MAX_LATERAL_ACCEL,
    boundary_slack=0.0,
    collision_margin=_DEFAULT_COLLISION_MARGIN,
):
    # Mild lateral overshoot (quintic near d_min/d_max) is common when the ego
    # is already close to the hard wall; a small slack avoids all-reject fails.
    slack = max(float(boundary_slack), 0.0)
    if np.any(candidate.d < d_min - slack) or np.any(candidate.d > d_max + slack):
        return False, "boundary"
    # Cartesian speed can briefly exceed s-dot·cruise on curved references;
    # keep a modest ceiling above v_cruise (=3) rather than a hard 5 m/s wall.
    # **두 조건을 나눠 센다.** 묶어 두면 「속도 초과」와 「계획이 후진」을
    # 구별할 수 없다 — 처방이 완전히 다르다 (W-2 잔여 실패 추적).
    if np.any(candidate.s_d < -1e-3):
        return False, "speed_reverse"
    if np.any(candidate.speed > max_speed):
        return False, "speed_over"
    total_accel = np.hypot(candidate.s_dd, candidate.d_dd)
    if np.any(total_accel > max_accel):
        return False, "accel"
    if np.any(np.abs(candidate.curvature) > max_curvature):
        return False, "curvature"
    # **횡가속도.** 속도·곡률 관문을 각각 통과해도 곱은 넘을 수 있다.
    if max_lateral_accel is not None:
        if np.any(candidate.speed ** 2 * np.abs(candidate.curvature)
                  > float(max_lateral_accel)):
            return False, "lateral_accel"

    # ------------------------------------------------------------------
    # 충돌 관문 — **외접원이 아니라 OBB** 로 판정한다.
    #
    # PythonRobotics 원본은 로봇도 장애물도 원으로 보고 중심 간 거리를 잰다.
    # 그 반지름이 `0.5·(hypot(5, 2) + hypot(5, 2)) = 5.385 m` 인데, 차선 폭이
    # 3.5 m 면 **옆 차선으로 통과해도 중심 간 횡간격이 3.5 m** 라 후보가 전부
    # 기각된다. 실제로 장애물 옆에서 99/99 가 `collision` 으로 걸려 4.4–6.9 s
    # 동안 계획이 나오지 않았다.
    #
    # 차체는 5.0 × 2.0 m 의 **가늘고 긴 상자**라 외접원이 실제 점유 면적의
    # 2.7 배다. 나란히 지나가는 상황에서는 이 과대평가가 전부 횡방향으로 간다.
    # 같은 파일이 비용 계산에서는 이미 정확한 OBB 를 쓰고 있다
    # (`check_obb_collision` · `get_obb_min_distance`) — 관문만 원이었다.
    #
    # `collision_margin` 은 자차 상자를 사방으로 부풀린다. 계획 시점의 여유이지
    # 판정 기준이 아니다 — 판정은 실제 충돌·이탈만 본다.
    # ------------------------------------------------------------------
    margin = max(float(collision_margin), 0.0)
    inflated_ego = (ego_size[0] + 2.0 * margin, ego_size[1] + 2.0 * margin)
    broad_radius = 0.5 * (np.hypot(*inflated_ego) + np.hypot(*obs_size))
    for obs_pos, obs_heading in obs_cartesian:
        distance = np.hypot(
            candidate.x - obs_pos[0], candidate.y - obs_pos[1]
        )
        near = np.flatnonzero(distance <= broad_radius)
        if near.size == 0:
            continue  # 외접원끼리도 안 닿으면 OBB 도 안 닿는다
        obs_corners = get_box_corners(obs_pos, obs_heading, obs_size)
        for k in near:
            ego_corners = get_box_corners(
                (candidate.x[k], candidate.y[k]),
                candidate.yaw[k],
                inflated_ego,
            )
            if check_obb_collision(ego_corners, obs_corners):
                return False, "collision"
    return True, "ok"


def _rev11_cost_diagnostics(
    candidate,
    obs_cartesian,
    ego_size,
    obs_size,
    target_lane_d,
    d_min,
    d_max,
    blocked,
    min_ds_ahead,
    v_cruise,
    safety_margin,
    safe_dist,
    sigma,
    weights,
):
    """Evaluate Rev11's eight costs without affecting FOT selection."""
    t = candidate.t
    lane_scale = max(d_max - d_min, 1.0)
    speed_scale = max(v_cruise, 1.0)
    accel_scale = 2.0
    jerk_scale = 4.0

    j_offset = time_average(
        ((candidate.d - target_lane_d) / lane_scale) ** 2, t
    )
    j_jerk_lat = time_average((candidate.d_ddd / jerk_scale) ** 2, t)
    j_jerk_lon = time_average((candidate.s_ddd / jerk_scale) ** 2, t)
    j_accel = time_average((candidate.s_dd / accel_scale) ** 2, t)
    j_velocity = time_average(
        ((candidate.speed - v_cruise) / speed_scale) ** 2, t
    )
    j_safety = 0.0
    j_forward = 0.0
    j_boundary = 0.0
    rev11_feasible = True
    d_soft_min, d_soft_max = d_min + 0.3, d_max - 0.3
    sample_weight = 1.0 / max(len(t) - 1, 1)
    obstacle_boxes = [
        get_box_corners(pos, heading, obs_size)
        for pos, heading in obs_cartesian
    ]

    for index, (s, d, x, y, yaw, speed) in enumerate(
        zip(
            candidate.s,
            candidate.d,
            candidate.x,
            candidate.y,
            candidate.yaw,
            candidate.speed,
        )
    ):
        weight = sample_weight * (0.5 if index in (0, len(t) - 1) else 1.0)
        if d < d_soft_min:
            j_boundary += ((d_soft_min - d) / 0.3) ** 2 * weight
        elif d > d_soft_max:
            j_boundary += ((d - d_soft_max) / 0.3) ** 2 * weight

        if blocked and np.isfinite(min_ds_ahead) and min_ds_ahead > 0.0:
            remaining = max(
                min_ds_ahead
                - s
                - ego_size[0] / 2.0
                - obs_size[0] / 2.0
                - safety_margin,
                0.0,
            )
            v_safe = min(v_cruise, np.sqrt(2.0 * 0.8 * remaining))
            excess = max(speed - v_safe, 0.0) / speed_scale
            j_forward += excess**2 * weight

        ego_box = None
        bounding_radius = 0.5 * (
            np.hypot(*ego_size) + np.hypot(*obs_size)
        )
        for (obs_pos, _), obs_box in zip(obs_cartesian, obstacle_boxes):
            center_dist = np.hypot(x - obs_pos[0], y - obs_pos[1])
            if center_dist > safe_dist + bounding_radius:
                continue
            if center_dist < safety_margin + bounding_radius + 2.0:
                if ego_box is None:
                    ego_box = get_box_corners((x, y), yaw, ego_size)
                if check_obb_collision(ego_box, obs_box):
                    rev11_feasible = False
                    distance = 0.0
                else:
                    distance = get_obb_min_distance(ego_box, obs_box)
            else:
                distance = max(center_dist - bounding_radius, 0.0)
            if distance < safety_margin + 0.25:
                rev11_feasible = False
            if distance < safe_dist:
                z = (safe_dist - distance) / max(
                    safe_dist - safety_margin, 1e-6
                )
                j_safety += (
                    np.exp(-(distance - safety_margin) / max(sigma, 1e-6))
                    + z**2
                ) * weight

    raw = {
        "safety": j_safety,
        "offset": j_offset,
        "jerk_lat": j_jerk_lat,
        "jerk_lon": j_jerk_lon,
        "accel": j_accel,
        "velocity": j_velocity,
        "forward": j_forward,
        "boundary": j_boundary,
    }
    weighted = {name: weights[name] * value for name, value in raw.items()}
    return weighted, rev11_feasible


# 두 후보가 이보다 가까우면 같은 것으로 본다 [m]. 인접 차선의 세부 후보가 겹친다.
_LANE_GRID_DEDUP_M = 0.05


def _lane_anchored_targets(lane_centers, half_span, n_sub, d_min, d_max):
    """**차선 중심을 기준으로** 횡 종단 후보를 만든다 (D-96).

    `linspace(d_min, d_max, n_df)` 는 주행 가능 범위를 기계적으로 등분한다 —
    **차선과 아무 관계가 없다.** 2차로 rev1 에서 격자가

        -0.55  -0.09  +0.37  ...  +3.59  +4.05

    이라 **차선 중심 0 과 3.5 가 둘 다 빠진다.** 차선 유지도 차선 변경도
    「차선 중심으로」 갈 수 없고 늘 몇 cm 어긋난 곳으로 간다. LQR·MPC 의 실제
    차선 이탈 88 mm 가 그 −0.09 다 (EXPERIMENT_LOG FP-12d ⑥).

    이 함수는 **차선 중심을 반드시 포함**하고 그 주변만 샘플한다.

        d = c_i + k·Δ,   k = −n_sub .. +n_sub,   Δ = half_span / n_sub

    | 인자 | 뜻 |
    |---|---|
    | `lane_centers` | 차선 중심의 횡 오프셋. 벤치의 `LANE_TARGETS` |
    | `half_span` | **차선 내** 편측 여유 `(차선폭 − 차폭)/2` |
    | `n_sub` | 차선당 편측 세부 후보 수. `0` 이면 차선 중심만 |

    **차선 사이 구간은 후보에서 빠진다.** 종단이 차선 경계에 걸치는 것은
    바람직하지 않고, 차선 내 회피는 `half_span` 이, 그 밖은 차선 변경이 담당한다.

    범위를 벗어난 후보는 **버린다 (자르지 않는다)** — 경계로 포화시키면 중복이 생긴다.
    """
    if lane_centers is None or len(lane_centers) == 0:
        raise ValueError("lateral_grid_anchor='lane' 은 lane_centers 가 필요하다")
    n_sub = max(int(n_sub), 0)
    span = float(half_span)
    step = (span / n_sub) if n_sub > 0 else 0.0
    out = []
    for c in np.asarray(lane_centers, dtype=float):
        for k in range(-n_sub, n_sub + 1):
            out.append(float(c) + k * step)
    out = np.array(sorted(out), dtype=float)
    out = out[(out >= d_min - 1e-9) & (out <= d_max + 1e-9)]
    if out.size == 0:
        raise ValueError("차선 기준 후보가 주행 범위 안에 하나도 없다")
    keep = [out[0]]
    for v in out[1:]:
        if v - keep[-1] > _LANE_GRID_DEDUP_M:
            keep.append(v)
    return np.array(keep, dtype=float)


def plan_once_lane_ref(
    di,
    rx,
    ry,
    rs,
    obs_frenet,
    obs_cartesian,
    ego_heading,
    ego_size,
    obs_size,
    v_current=3.0,
    min_ds_ahead=np.inf,
    d_min=-0.55,   # 차선 폭 3.5 m 기준 (구 5 m: -1.3)
    d_max=4.05,    # 차선 폭 3.5 m 기준 (구 5 m:  6.3)
    n_df=21,
    col_r=3.0,
    target_lane_d=0.0,
    w_safety=20.0,
    w_offset=2.0,
    w_jerk_lat=0.01,
    w_jerk_lon=0.2,
    w_accel=0.3,
    w_velocity=10.0,
    w_forward=5.0,
    w_boundary=3.0,
    sigma=20.0,
    safe_dist=25.0,
    safety_margin=3.0,
    horizon_T=2.2,
    N=30,
    v_cruise=3.0,
    control_dt=0.2,
    longitudinal_mode="velocity",
    boundary_slack=0.25,
    collision_margin=_DEFAULT_COLLISION_MARGIN,
    max_speed=_DEFAULT_MAX_SPEED,
    max_accel=_DEFAULT_MAX_ACCEL,
    max_curvature=_DEFAULT_MAX_CURVATURE,
    max_lateral_accel=_DEFAULT_MAX_LATERAL_ACCEL,
    # **곡률 인식 종방향 목표** (S10b).
    #
    # `s` [m, 자차 기준 전방 거리] 를 받아 그 지점의 속도 상한 [m/s] 을 주는
    # 함수. `None` 이면 상수 `v_cruise` 를 쓴다 (**구 동작**).
    #
    # **왜 필요한가.** 종방향 목표가 `v_cruise ± 0.5` 상수라 플래너는
    # 「코너가 오니 늦춘다」는 후보를 **애초에 만들지 않는다.** 그래서 `a_y`
    # 관문을 켜면 후보의 86 % 가 죽고 계획이 무너진다 (S10b-a) —
    # `v` 11.11 · `κ` 0.066 이면 `a_y = v²κ = 8.15` 라 물리적으로 불가능하다.
    #
    # 속도 프로파일을 **사후 보정이 아니라 계획 입력**으로 쓰면 후보가 스스로
    # 감속하고, 관문이 비로소 만족 가능해진다.
    speed_limit_fn=None,
    # **종방향 샘플링 격자** (S10c). `None` 이면 구 동작.
    #
    # 원전 Werling 은 `ṡ(T)` 와 **`T` 를 함께** 샘플링한다. 이 구현은 `T` 를
    # 4~5 s 한 덩어리로 두고 `s̈(T) = 0` 을 박아 두었다. 그 격자에는
    # 「짧게 끊어 감속」·「T 시점에도 계속 감속 중」인 후보가 **아예 없다.**
    #
    # 해석 (S10c-a): `s₀`=42·`v₀`=11.05 에서 현행 격자 최소 `a_y` **2.128**,
    # 확장 격자 **0.316**. 통과 후보의 `T` 가 전부 **1.0~3.0 s** 다.
    terminal_time_grid=None,
    terminal_accel_grid=None,
    # **종방향 `T` 를 횡방향과 분리한다** (S10c ②).
    #
    # 지금은 `T` 가 공용이라 종방향을 짧게 끊으면 **횡 기동도 같이 짧아진다.**
    # 실측 (S10c-a): `T` 를 1.0 s 까지 열자 `a_y` 초과는 26.56 → 16.96 % 로
    # 좋아졌으나 `cte` 가 **2.8 배**(0.043 → 0.121), 최소 여유가
    # 0.806 → **0.168 m** 로 무너졌다. 한 축을 열었는데 두 가지가 바뀐 것이다.
    #
    # 원전에서 `s(t)` 와 `d(t)` 는 **독립 궤적**이라 같은 `T` 를 강제할 이유가 없다.
    # `None` 이면 횡방향과 같은 `T` 를 쓴다 (**구 동작**).
    longitudinal_time_grid=None,

    # 선택 비용 정규화 (W-1). `"native"` 가 **구 동작**이다.
    cost_normalization=_DEFAULT_COST_NORMALIZATION,
    cost_weights=None,
    # 저속 대체 생성 (W-2). `d(t)` 후보가 **전멸한 주기에만** `d(s)` 를 만든다.
    lateral_fallback=_DEFAULT_LATERAL_FALLBACK,
    # 정지 목표를 `T` 안에 도달 가능한 거리로 제한한다 (S10). `False` 가 구 동작.
    reachable_stop=_DEFAULT_REACHABLE_STOP,
    # 정지 목표에 **하한**을 건다 (W-3b). `False` 가 구 동작.
    min_stop_distance=False,
    # 자차의 **현재 전륜 조향각** [rad]. 저속 `d(s)` 의 `d″₀` 를 논문 부록 I
    # 식 (9) 로 얻을 때 `κ_x = tan δ / L` 로 쓴다. `None` 이면 `d″₀ = 0` (구 동작).
    # 저속 `d(s)` 대체를 **후보가 이 개수 미만일 때** 발동한다. `1` 이 구 동작이다.
    fallback_min_candidates=1,
    # 저속 `d(s)` 의 **허용 부풀음** [m]. `None` 이면 상한을 안 건다 (구 동작).
    # 보통 차선 내 편측 여유 `(차선폭 − 자차폭)/2` 를 준다.
    lateral_bulge_allow=None,
    lateral_bulge_action="clip",
    ego_steer=None,
    wheelbase=5.0,
    # P-02 처방 C — 직전 계획의 횡방향 상태를 승계한다. `None` 이면 기본 동작이다.
    d0_dot=None,
    d0_ddot=None,
    # P-05 처방 E — 종방향 순항 목표를 어느 좌표계의 속도로 읽는가.
    #   "frenet"     `ṡ(T) = v_cruise` (구 동작). 바깥에서 실제 속도가 더 빨라진다
    #   "cartesian"  실제 속도가 `v_cruise` 가 되도록 `ṡ` 를 환산한다
    longitudinal_target_frame=_DEFAULT_LONGITUDINAL_TARGET_FRAME,
    # P-03 처방 F — 횡방향 후보 격자를 어디에 정렬하는가.
    #   "bounds"  `linspace(d_min, d_max, n_df)` (구 동작). 목표가 격자에 없을 수 있다
    #   "target"  같은 간격으로 **목표에 정렬** — 목표를 반드시 포함한다
    lateral_grid_anchor=_DEFAULT_LATERAL_GRID_ANCHOR,
    # `lateral_grid_anchor="lane"` 이 쓰는 것들 (D-96)
    lane_centers=None,          # 차선 중심의 횡 오프셋. 벤치의 `LANE_TARGETS`
    lane_half_span=0.75,        # **차선 내** 편측 여유 `(차선폭 − 차폭)/2`
    lane_sub_offsets=2,         # 차선당 편측 세부 후보 수. 0 이면 차선 중심만
    # 국소 레퍼런스 스플라인의 끝점 경계 조건 (D-97). `"natural"` 은
    # **`κ(0) ≡ 0`** 을 강제한다 — `"not-a-knot"` 이 오차를 76 % 줄인다.
    reference_bc_type=_DEFAULT_REFERENCE_BC_TYPE,
    # 곡률을 재는 호장 등간격 [m] (D-98). `0` 이면 **구 동작**
    # (시간 격자에서 그대로 잰다).
    curvature_resample_m=0.0,
    previous_df=None,
    df_hysteresis_m=0.8,
    df_switch_rel_margin=0.15,
):
    """Generate native FOT candidates and select by native FOT cost only.

    ``boundary_slack`` softens hard-wall rejection so near-boundary quintics
    are not all-rejected.  ``previous_df`` / ``df_hysteresis_m`` keep the
    selected terminal offset sticky unless a far candidate improves cost by
    ``df_switch_rel_margin`` (relative).

    ``collision_margin`` inflates the ego box in the OBB feasibility gate.  It
    is a planning-time margin, not a pass/fail criterion.

    ``max_speed`` / ``max_accel`` / ``max_curvature`` are the feasibility gate
    ceilings.  They were hardcoded inside the gate; the values are unchanged.
    """
    del rs, col_r, horizon_T, N
    if longitudinal_mode != "velocity":
        raise ValueError("FOT Rev0 currently supports longitudinal_mode='velocity'")

    try:
        reference = LocalReferenceSpline(rx, ry, bc_type=reference_bc_type)
    except (ValueError, np.linalg.LinAlgError):
        plan_once_lane_ref.last_diagnostics = {"total": np.inf}
        return None, None, None

    blocked = road_is_blocked(
        obs_frenet,
        d_min,
        d_max,
        ego_size[1],
        obs_size[1],
        safety_margin,
    )
    # Plan from a clipped lateral state so out-of-band ego d (controller
    # overshoot) still yields an inward quintic instead of all-reject.
    di_raw = float(di)
    di_plan = float(np.clip(di_raw, d_min, d_max))
    ref_yaw = reference.yaw(0.0)
    heading_error = (ego_heading - ref_yaw + np.pi) % (2.0 * np.pi) - np.pi
    ref_curvature = reference.curvature(0.0)
    scale = max(1.0 - ref_curvature * di_plan, 1e-3)
    initial_s_speed = max(v_current * np.cos(heading_error) / scale, 0.0)
    # ------------------------------------------------------------------
    # 횡방향 초기 조건. **P-02 처방 C 의 개입 지점이다.**
    #
    # 기본(`reset`) — 횡속도는 heading error 에서 측정하고 **횡가속도는 매 주기 0** 이다.
    # 그래서 quintic 의 머리가 매번 평평해지고, 계획의 시작 구간만 반복 실행된다
    # (FP-01a: 실행 비율 0.0225 · 횡방향 진행률 0.011 %).
    #
    # 승계(`inherit`) — 호출자가 직전 계획의 `ḋ`·`d̈` 를 그때의 나이에서 평가해
    # 넘긴다. 그러면 새 quintic 이 **직전 궤적의 접선·곡률을 이어받아** 출발한다.
    # 넘어온 값이 없으면 기본 동작이다 — **하위 호환이다.**
    # ------------------------------------------------------------------
    if d0_dot is None:
        initial_d_speed = v_current * np.sin(heading_error)
    else:
        initial_d_speed = float(d0_dot)
    initial_d_accel = 0.0 if d0_ddot is None else float(d0_ddot)
    # Kill outward lateral speed near the hard walls to limit quintic overshoot.
    edge_margin = 0.5
    if di_plan > d_max - edge_margin and initial_d_speed > 0.0:
        damp = max(0.0, (d_max - di_plan) / edge_margin)
        initial_d_speed *= damp
        initial_d_accel *= damp          # 승계값도 같이 줄인다 — 벽 보호가 목적이다
    elif di_plan < d_min + edge_margin and initial_d_speed < 0.0:
        damp = max(0.0, (di_plan - d_min) / edge_margin)
        initial_d_speed *= damp
        initial_d_accel *= damp

    terminal_times = (np.arange(4.0, 5.01, 0.5) if terminal_time_grid is None
                      else np.asarray(terminal_time_grid, dtype=float))
    # 종단 가속도. 구 동작은 `0.0` 하나다.
    terminal_accels = ([0.0] if terminal_accel_grid is None
                       else [float(a) for a in terminal_accel_grid])

    # --- 비용 정규화 준비 (W-1) -------------------------------------
    _cost_norm = str(cost_normalization)
    if _cost_norm not in ("native", "normalized"):
        raise ValueError(
            'cost_normalization 은 "native" 또는 "normalized" 다: '
            + _cost_norm)
    _kw = dict(_DEFAULT_COST_WEIGHTS if _cost_norm == "native"
               else _DEFAULT_COST_WEIGHTS_NORMALIZED)
    if cost_weights:
        unknown = set(cost_weights) - set(_kw)
        if unknown:
            raise KeyError("모르는 비용 가중치: " + str(sorted(unknown)))
        _kw.update(cost_weights)
    # 샘플링 폭. 0 이면 정규화가 발산하므로 하한을 둔다.
    _lane_span = max(float(d_max) - float(d_min), 1e-3)
    _t_scale = float(terminal_times[-1])

    # --- 저속 대체 준비 (W-2) ---------------------------------------
    _lat_modes = ("time", "arclength") if lateral_fallback else ("time",)
    # **논문 부록 I 식 (6)** — `d' = (1 − κ_r·d)·tan Δθ`.
    # `ḋ/ṡ` 로 구하면 `ṡ→0` 에서 무너진다. 저속 모드를 만든 이유가 그것이므로
    # 기하에서 직접 뽑는다 — **나눗셈이 없고 `v = 0` 에서도 정의된다.**
    _d0_prime = float(scale * np.tan(np.clip(heading_error, -1.4, 1.4)))
    # **부풀음 상한** — 허용 부풀음에서 역산한다 (W-3d). `None` 이면 안 건다.
    #
    #     |d′₀| ≤ 허용 / (LATERAL_BULGE_RATIO · S)
    #
    # **허용은 「추종 오차 허용」이지 차선 여유가 아니다.** 계획이 만드는 부풀음은
    # 정상 추종 오차 수준을 넘으면 안 된다 — 넘으면 그 변위가 다음 주기 `Δθ` 를
    # 키워 되먹임이 돈다. 차선 여유(1.175 m)로 잡으면 **5~10 배 느슨하다**
    # (실측: 상한 1.175 에서 `|d|` 2.281, 0.10 에서 0.180).
    #
    # 참조 크기 — `racetrack` 정상 `|d|` 0.086 · `corner` 대체 끔 `|d|` 0.143.
    #
    # `S` 는 후보마다 다르므로 루프 안에서 다시 잰다 (실측 평균 12.19 · 최대 19.60).
    # 여기서는 상한 계산에 쓸 **분자**만 만든다.
    _bulge_allow = (None if lateral_bulge_allow is None
                    else max(float(lateral_bulge_allow), 0.0))
    # `d''` 는 식 (9) 로 얻을 수 있으나 `κ_r'` 이 필요하다. 기본 재계획 정책이
    # **횡가속도를 매 주기 0 으로 두므로** 같은 규약으로 0 을 쓴다 (W-3 에서 다룬다).
    # `d″₀` — 논문 부록 I 식 (9).
    #
    #   d″ = −(κ_r′·d + κ_r·d′)·tan Δθ
    #        + (1 − κ_r d)/cos²Δθ · [ κ_x·(1 − κ_r d)/cos Δθ − κ_r ]
    #
    # `κ_x` 는 현재 조향각에서 `tan δ / L` 로 얻는다. **나눗셈이 `cos Δθ` 뿐이라
    # `v = 0` 에서도 정의된다** — `ḋ/ṡ` 를 쓰지 않는 것이 요점이다.
    #
    # `ego_steer` 가 없으면 **0 을 쓴다** (구 동작). 기본 재계획 정책이 횡가속도를
    # 매 주기 0 으로 두는 것과 같은 규약이다.
    if ego_steer is None:
        _d0_dprime = 0.0
    else:
        _cos = max(np.cos(np.clip(heading_error, -1.4, 1.4)), 1e-3)
        _tan = np.tan(np.clip(heading_error, -1.4, 1.4))
        _kx = np.tan(float(ego_steer)) / max(float(wheelbase), 1e-3)
        _kr_rate = reference.curvature_rate(0.0)
        _d0_dprime = float(
            -(_kr_rate * di_plan + ref_curvature * _d0_prime) * _tan
            + (scale / _cos**2) * (_kx * scale / _cos - ref_curvature)
        )
    # ------------------------------------------------------------------
    # 횡방향 후보 격자. **P-03 처방 F 의 개입 지점이다.**
    #
    # `linspace(d_min, d_max, n_df)` 는 격자를 **경계에 정렬**한다. 그러면 목표
    # 차선이 격자 위에 없을 수 있고, 그때 플래너는 목표에 **가장 가까운 격자점**을
    # 고른다 — 목표가 아니다.
    #
    #   2차선 (d ∈ [−0.55, 4.05], n_df 11)  간격 0.46 → 목표 0 의 최근접 −0.09
    #   4차선 (d ∈ [−0.55, 11.05], n_df 11) 간격 1.16 → 목표 0 의 최근접 **−0.55 = 하한**
    #
    # 넓은 도로에서 최근접 격자점이 하필 경계라 **경계 주차처럼 보인다.**
    # `"target"` 은 같은 간격을 유지한 채 **목표에 정렬**해 목표를 반드시 포함시킨다.
    # ------------------------------------------------------------------
    anchor = str(lateral_grid_anchor).lower()
    if anchor not in {"bounds", "target", "lane"}:
        raise ValueError(
            "lateral_grid_anchor must be 'bounds', 'target' or 'lane'")
    if anchor == "lane":
        lateral_targets = _lane_anchored_targets(
            lane_centers, lane_half_span, lane_sub_offsets, d_min, d_max)
    elif anchor == "target" and n_df > 1:
        step = (d_max - d_min) / float(n_df - 1)
        k_lo = int(np.floor((target_lane_d - d_min) / step + 1e-9))
        k_hi = int(np.floor((d_max - target_lane_d) / step + 1e-9))
        lateral_targets = target_lane_d + step * np.arange(-k_lo, k_hi + 1)
    else:
        lateral_targets = np.linspace(d_min, d_max, n_df)
    if blocked:
        stop_center = max(
            min_ds_ahead
            - ego_size[0] / 2.0
            - obs_size[0] / 2.0
            - safety_margin,
            1.0,
        )
        if reachable_stop:
            # **`T` 안에 갈 수 있는 곳까지만 겨냥한다** (S10 · B안).
            # 가장 긴 `T` 를 기준으로 잡는다 — 짧은 `T` 후보는 어차피 더 조여진다.
            reach = reachable_stop_distance(
                initial_s_speed, float(terminal_times[-1]), float(max_speed))
            stop_center = max(min(stop_center, reach), 1.0)
        if min_stop_distance:
            # **`D < 0.4·v₀T` 면 5차가 지나쳤다 되돌아와 `ṡ < 0` 이 된다.**
            #
            # 그런데 **목표를 그만큼 밀면 안 된다.** `stop_center` 는 장애물까지의
            # 실제 거리라 정지에 다가갈수록 0 이하로 내려간다. 하한으로 밀면
            # 목표가 **장애물 너머**로 가고, 그러면 「거기 가려면 피해야 한다」가 되어
            # 차선 변경 후보가 선택된다 — 실측에서 `selected_df` 가 −0.09 → 4.05 로
            # 튀고 경로 `κ` 0.88(차량 상한의 4.4배) · `steer_ff` 253° 가 나왔다.
            #
            # **대신 `v₀` 를 낮춘다.** `D ≥ 0.4·v₀T` 를 `v₀` 에 대해 풀면
            # `v₀ ≤ D/(0.4·T)` 다. 종방향 초기 속도를 그 값으로 제한하면
            # 5차가 뒤로 가지 않으면서 목표는 제자리에 있다.
            v_cap = stop_center / (MIN_STOP_DISTANCE_RATIO
                                   * float(terminal_times[0]))
            initial_s_speed = min(initial_s_speed, v_cap)
        longitudinal_targets = sorted(
            {
                max(1.0, stop_center - 1.0),
                stop_center,
                stop_center + 1.0,
            }
        )
    else:
        # **곡률 인식 목표.** 프로파일의 후방 패스가 이미 「코너 앞에서 이만큼
        # 늦춰야 한다」를 담고 있으므로 **현재 station 의 상한**이 곧 지금 내도
        # 되는 속도다. 상수 `v_cruise` 를 그 값으로 갈아 끼운다.
        _v_target = float(v_cruise)
        if speed_limit_fn is not None:
            # **한 점이 아니라 궤적이 덮는 구간 전체**를 본다.
            #
            # 관문은 `np.any` 로 궤적 전체를 검사한다. 현재 station 의 상한만
            # 보면, 아직 램프가 시작되지 않은 직선에서 목표가 `v_cruise` 로
            # 남고 그 궤적이 코너까지 뻗어 전부 거부된다 (S10b-a: 거부 84 %).
            #
            # 구간은 가장 긴 `T` 로 잡는다 — 짧은 `T` 후보는 그 안에 들어간다.
            _span = max(float(v_cruise) * float(terminal_times[-1]), 1.0)
            _probe_s = np.linspace(0.0, _span, 21)
            _lims = []
            for _ds in _probe_s:
                try:
                    _lv = float(speed_limit_fn(float(_ds)))
                except Exception:
                    continue
                if np.isfinite(_lv) and _lv > 0.0:
                    _lims.append(_lv)
            if _lims:
                _v_target = min(_v_target, float(np.min(_lims)))
        longitudinal_targets = [
            max(0.0, _v_target - 0.5),
            _v_target,
            _v_target + 0.5,
        ]

    # ------------------------------------------------------------------
    # 종방향 목표의 좌표계 — **P-05 처방 E 의 개입 지점이다.**
    #
    # 초기 조건은 이미 환산하고 있다:  ṡ(0) = v·cos(ε) / (1 − κ_r·d)
    # 그런데 **종단 목표는 환산하지 않는다.** `ṡ(T) = v_cruise` 로 두므로
    # 바깥쪽(`1 − κ_r·d > 1`)에서는 **실제 속도가 v_cruise 보다 빠른** 계획이 된다.
    # `d = 4.05` · `max|κ_r| = 0.079` 에서 배율이 **1.320** 이다.
    #
    # 결과가 둘이다.
    #   ① 요청하지 않은 가속 — 바깥으로 돌면 32 % 빨라진다
    #   ② 속도 관문(Cartesian 기준)에 **바깥 후보부터 걸린다.** 회피에 필요한 후보다
    #
    # `"cartesian"` 은 종단 목표도 같은 식으로 환산한다. 곡률은 지평선 구간의
    # **평균**을 쓴다 — 후보를 만들기 전이라 종단 station 을 아직 모른다.
    # ------------------------------------------------------------------
    frame = str(longitudinal_target_frame).lower()
    if frame not in {"frenet", "cartesian"}:
        raise ValueError("longitudinal_target_frame must be 'frenet' or 'cartesian'")
    horizon_s = min(max(float(v_cruise), 1.0) * float(terminal_times[-1]),
                    reference.s_max)
    kappa_horizon = float(np.mean([
        reference.curvature(float(sv))
        for sv in np.linspace(0.0, horizon_s, 9)
    ]))

    def _frenet_speed_target(cartesian_target, lateral_target):
        """Cartesian 순항 목표 -> 그 횡오프셋에서의 Frenet `ṡ` 목표."""
        if frame == "frenet" or blocked:
            return float(cartesian_target)
        return float(cartesian_target) / max(
            1.0 - kappa_horizon * float(lateral_target), 1e-3
        )

    feasible_candidates = []
    reject_counts = {
        "boundary": 0,
        "speed_reverse": 0,
        "speed_over": 0,
        "accel": 0,
        "curvature": 0,
        "lateral_accel": 0,
        "collision": 0,
        "projection": 0,
    }
    generated = 0
    slack = max(float(boundary_slack), 0.0)

    # --- 저속 대체 생성 (W-2) ---------------------------------------
    # **경쟁이 아니라 대체다.** `d(t)` 후보가 남아 있으면 그 안에서만 고르고,
    # **전멸했을 때만** `d(s)` 를 만든다. 모드 사이 비용을 비교하지 않으므로
    # 단위 문제(`m²/s⁵` vs `m⁻³`)와 「시간 jerk vs 호장 jerk」 의미 차이를 피한다.
    #
    # `ṡ→0` 인데 `d(t)` 가 계속 진행하면 경로가 제자리에서 감겨 곡률이 발산한다
    # (정지점 참 곡률 1e5 대). 그 주기에는 `d(t)` 후보가 곡률 게이트에 전멸하고,
    # 그때 `d(s)` 가 들어간다 — **문턱이 없다. 관측이 진입 조건이다.**
    for _lat_mode in _lat_modes:
        # **「전멸」은 너무 늦다.** 후보가 1~2 개로 붕괴한 상태도 사실상 실패인데
        # 그 소수의 생존자에 곡률이 큰 것이 섞여 제어기가 45° 로 포화한다
        # (`corner/blocked` 실측 — 붕괴 구간의 `n_feasible` 이 2·1·1·…·0·0).
        # `1` 이 **구 동작**(전멸 시에만)이다.
        if (_lat_mode == "arclength"
                and len(feasible_candidates) >= int(fallback_min_candidates)):
            break                      # `d(t)` 가 충분히 있다. `d(s)` 는 만들지 않는다
        for terminal_time in terminal_times:
            # 3계 미분 첨두의 해석해. `T` 마다 달라지므로 루프 안에서 만든다.
            _d3_scale = max(60.0 * _lane_span / terminal_time**3, 1e-6)
            _s3_scale = max(6.0 * max(float(v_cruise), 1e-3) / terminal_time**2, 1e-6)
            # 종단 비용 스케일 — 정지면 거리, 순항이면 속도다.
            _dest_scale = (max(float(v_cruise) * terminal_time, 1.0) if blocked
                           else max(float(v_cruise), 1e-3))
            dt = 0.2
            t = np.arange(0.0, terminal_time + 0.5 * dt, dt)
            _lon_times = ([float(terminal_time)] if longitudinal_time_grid is None
                          else [float(x) for x in longitudinal_time_grid
                                if float(x) <= float(terminal_time) + 1e-9])
            if not _lon_times:
                _lon_times = [float(terminal_time)]
            for longitudinal_target, _term_accel, _t_lon in itertools.product(
                    longitudinal_targets, terminal_accels, _lon_times):
                # `"frenet"` 이면 목표가 횡오프셋과 무관하므로 **한 번만** 만든다.
                # `"cartesian"` 이면 오프셋마다 환산이 달라 안쪽 반복에서 만든다.
                shared_longitudinal = None
                if frame == "frenet" or blocked:
                    shared_longitudinal = _evaluate_longitudinal_hold(
                        _build_longitudinal_polynomial(
                            blocked, initial_s_speed, longitudinal_target,
                            _t_lon, _term_accel
                        ),
                        t, _t_lon,
                    )

                for lateral_target in lateral_targets:
                    generated += 1
                    if shared_longitudinal is not None:
                        s, s_d, s_dd, s_ddd = shared_longitudinal
                    else:
                        s, s_d, s_dd, s_ddd = _evaluate_longitudinal_hold(
                            _build_longitudinal_polynomial(
                                blocked,
                                initial_s_speed,
                                _frenet_speed_target(longitudinal_target, lateral_target),
                                _t_lon,
                                _term_accel,
                            ),
                            t, _t_lon,
                        )
                    _bulge_pred = 0.0
                    if _lat_mode == "time":
                        # 고속 — **시간** 5차. `d(t)` 와 `s(t)` 가 독립이다.
                        lat_poly = QuinticPolynomial(
                            di_plan,
                            initial_d_speed,
                            initial_d_accel,
                            lateral_target,
                            0.0,
                            0.0,
                            terminal_time,
                        )
                        d, d_d, d_dd, d_ddd = _evaluate_polynomial(lat_poly, t)
                    else:
                        # 저속 — **호장** 5차 `d(s)`. Werling §IV-B.
                        # 종방향이 정한 `[s₀, s₁]` 위에 얹으므로 `ṡ→0` 이어도
                        # `d` 가 앞서 나가지 않는다 — 곡률이 발산하지 않는다.
                        s_span = float(s[-1] - s[0])
                        _bulge_pred = 0.0
                        if s_span < _MIN_ARC_SPAN_M:
                            # **완전 정지 계획.** 호장 구간이 없어 `d(s)` 가 퇴화한다.
                            # 논문도 참조 구현도 안 다룬다 — `d` 를 현재 값으로 고정한다.
                            d = np.full_like(t, di_plan)
                            d_d = np.zeros_like(t)
                            d_dd = np.zeros_like(t)
                            d_ddd = np.zeros_like(t)
                            lat_poly = None
                        else:
                            # **`S` 를 알아야 상한이 정해진다** (부풀음 ∝ `d′₀·S`).
                            _dp0 = _d0_prime
                            # 이 후보가 만들 부풀음. **깎기 전** 값으로 잰다.
                            _bulge_pred = float(
                                LATERAL_BULGE_RATIO * abs(_d0_prime) * s_span)
                            if (_bulge_allow is not None
                                    and lateral_bulge_action == "clip"):
                                # **주의 — 측정값 위조.** `d′₀` 는 자차의 실제
                                # 방위각 오차다. 깎으면 계획의 시작 기울기가
                                # 자차가 향한 방향과 어긋나 이음매에 꺾임이 남고,
                                # 제어기가 그걸 따라잡느라 조향을 더 쓴다
                                # (`racetrack` s0=60 실측: |δ| 21.99→39.67°).
                                # `"reject"` 가 이 부작용이 없는 대안이다.
                                _cap = _bulge_allow / max(
                                    LATERAL_BULGE_RATIO * s_span, 1e-6)
                                _dp0 = float(np.clip(_dp0, -_cap, _cap))
                            lat_poly = QuinticPolynomial(
                                di_plan,
                                _dp0,
                                _d0_dprime,
                                lateral_target,
                                0.0,
                                0.0,
                                s_span,
                            )
                            # **`s − s₀` 로 평가한다.** 결과 배열은 시간 격자 위에
                            # 그대로 남으므로 하류(비용·충돌·제어기)가 안 바뀐다.
                            # **`sigma` 를 쓰지 않는다** — 이 함수의 인자 이름이다
                            # (안전 비용 폭, 기본 20.0). 덮어쓰면 그 값이
                            # `_rev11_cost_diagnostics` 로 배열째 넘어간다.
                            arc_from_start = (np.asarray(s, dtype=float)
                                              - float(s[0]))
                            d, d_d, d_dd, d_ddd = _evaluate_polynomial(
                                lat_poly, arc_from_start)
                    candidate = FrenetCandidate()
                    # **후보 자신의 횡 모드.** 루프 변수 `_lat_mode` 를 나중에
                    # 읽으면 안 된다 — 위 `break` 는 `arclength` 반복의 첫머리에서
                    # 걸리므로, `d(s)` 를 만들지 않고 건너뛴 주기에도 루프 변수는
                    # 이미 `"arclength"` 다. 선택된 후보에 직접 붙여 둔다.
                    candidate.lat_mode = _lat_mode
                    # `d(t)` 후보는 호장 부풀음 개념이 없다 — 0 으로 둔다.
                    candidate.bulge_pred = (
                        _bulge_pred if _lat_mode == "arclength" else 0.0)
                    candidate.lateral_polynomial = lat_poly
                    candidate.t = t
                    candidate.s, candidate.s_d = s, s_d
                    candidate.s_dd, candidate.s_ddd = s_dd, s_ddd
                    candidate.d, candidate.d_d = d, d_d
                    candidate.d_dd, candidate.d_ddd = d_dd, d_ddd
                    candidate.terminal_T = float(terminal_time)
                    candidate.arc_span = float(
                        np.asarray(s, dtype=float)[-1]
                        - np.asarray(s, dtype=float)[0])
                    candidate.terminal_d = float(lateral_target)
                    candidate.longitudinal_target = float(longitudinal_target)

                    if not _project_frenet_candidate(
                            candidate, reference,
                            curvature_resample_m=curvature_resample_m):
                        reject_counts["projection"] += 1
                        continue
                    feasible, reason = _native_fot_feasible(
                        candidate,
                        obs_cartesian,
                        ego_size,
                        obs_size,
                        d_min,
                        d_max,
                        boundary_slack=slack,
                        collision_margin=collision_margin,
                        max_speed=max_speed,
                        max_accel=max_accel,
                        max_curvature=max_curvature,
                        max_lateral_accel=max_lateral_accel,
                    )
                    if not feasible:
                        reject_counts[reason] += 1
                        continue

                    offset_raw = (candidate.d[-1] - target_lane_d) ** 2
                    if blocked:
                        destination_cost = (stop_center - candidate.s[-1]) ** 2
                    else:
                        destination_cost = (v_cruise - candidate.s_d[-1]) ** 2
                    if _cost_norm == "native":
                        # **구 동작** — 단위가 다른 항에 가중치를 그냥 곱한다.
                        lat_terms = (
                            _kw["k_jerk_lat"] * float(np.sum(candidate.d_ddd**2)),
                            _kw["k_time"] * float(terminal_time),
                            _kw["k_offset"] * offset_raw,
                        )
                        lon_terms = (
                            _kw["k_jerk_lon"] * float(np.sum(candidate.s_ddd**2)),
                            _kw["k_time"] * float(terminal_time),
                            _kw["k_dest"] * destination_cost,
                        )
                    else:
                        # **적분 항만 구간 평균으로 바꾼다** (W-1).
                        # `k_t·T` 에 `1/T` 를 걸면 상수가 되어 항의 뜻이 사라진다.
                        #
                        # 시간 격자가 균일하므로 `mean` 이 곧 `(1/T)∫·dt` 다.
                        # **저속 d(s) 모드를 넣으면 `Δs` 가 불균일해지므로
                        # 그때는 `Σ f²Δs / S` 로 바꿔야 한다** (W-2).
                        lat_terms = (
                            _kw["k_jerk_lat"] * float(
                                np.mean((candidate.d_ddd / _d3_scale) ** 2)),
                            _kw["k_time"] * float(terminal_time / _t_scale),
                            _kw["k_offset"] * offset_raw / _lane_span**2,
                        )
                        lon_terms = (
                            _kw["k_jerk_lon"] * float(
                                np.mean((candidate.s_ddd / _s3_scale) ** 2)),
                            _kw["k_time"] * float(terminal_time / _t_scale),
                            _kw["k_dest"] * destination_cost / _dest_scale**2,
                        )
                    lateral_cost = sum(lat_terms)
                    longitudinal_cost = sum(lon_terms)
                    candidate.native_cost = lateral_cost + longitudinal_cost
                    # **항별로 남긴다** (W-0). 합계만 보면 도로가 바뀔 때 어느 항이
                    # 균형을 깨는지 알 수 없다. 여기 담기는 것은 **가중치를 곱한 뒤**의
                    # 값이라 실제로 경쟁하는 크기다.
                    candidate.native_terms = {
                        "lat_jerk": float(lat_terms[0]),
                        "lat_time": float(lat_terms[1]),
                        "lat_offset": float(lat_terms[2]),
                        "lon_jerk": float(lon_terms[0]),
                        "lon_time": float(lon_terms[1]),
                        "lon_dest": float(lon_terms[2]),
                    }
                    feasible_candidates.append(candidate)

    # **부풀음 선호** (`lateral_bulge_action="reject"`).
    # `d′₀` 를 깎지 않고 — 측정값이다 — 부풀음이 허용치 이하인 후보가 하나라도
    # 있으면 그 안에서만 고른다. 하나도 없으면 전체를 쓴다. **굶지 않으므로
    # 게이트가 아니다** — 계획 실패를 만들지 않고 선호만 바꾼다.
    _bulge_preferred = 0
    if (_bulge_allow is not None
            and lateral_bulge_action == "reject"
            and feasible_candidates):
        _low = [c for c in feasible_candidates
                if getattr(c, "bulge_pred", 0.0) <= _bulge_allow]
        if _low:
            _bulge_preferred = len(feasible_candidates) - len(_low)
            feasible_candidates = _low

    best = None
    hysteresis_applied = False
    if feasible_candidates:
        best = min(feasible_candidates, key=lambda c: c.native_cost)
        if (
            previous_df is not None
            and np.isfinite(previous_df)
            and float(df_hysteresis_m) > 0.0
        ):
            prev = float(previous_df)
            near = [
                c
                for c in feasible_candidates
                if abs(c.terminal_d - prev) <= float(df_hysteresis_m)
            ]
            if near:
                best_near = min(near, key=lambda c: c.native_cost)
                margin = min(max(float(df_switch_rel_margin), 0.0), 0.95)
                # Keep sticky df unless a far candidate is clearly cheaper.
                switch_threshold = best_near.native_cost * (1.0 - margin)
                if best.native_cost >= switch_threshold:
                    if best_near is not best:
                        hysteresis_applied = True
                    best = best_near

    if best is None:
        plan_once_lane_ref.last_diagnostics = {
            "total": np.inf,
            "fot_native_cost": np.inf,
            **{f"spread_{k}": float("nan") for k in
               ("lat_jerk", "lat_time", "lat_offset",
                "lon_jerk", "lon_time", "lon_dest")},
            "n_feasible": 0.0,
            **{f"native_{k}": float("nan") for k in
               ("lat_jerk", "lat_time", "lat_offset",
                "lon_jerk", "lon_time", "lon_dest")},
            "blocked": blocked,
            "generated_candidates": generated,
            "di_raw": di_raw,
            "di_plan": di_plan,
            "boundary_slack": slack,
        "collision_margin": float(collision_margin),
        "max_speed": float(max_speed),
        "max_curvature": float(max_curvature),
        "max_lateral_accel": (float("nan") if max_lateral_accel is None
                              else float(max_lateral_accel)),
        "v_target_lon": float(longitudinal_targets[1]) if not blocked
                        else float("nan"),
            **{f"rejected_{key}": value for key, value in reject_counts.items()},
        }
        return None, None, None

    weights = {
        "safety": w_safety,
        "offset": w_offset,
        "jerk_lat": w_jerk_lat,
        "jerk_lon": w_jerk_lon,
        "accel": w_accel,
        "velocity": w_velocity,
        "forward": w_forward,
        "boundary": w_boundary,
    }
    rev11_components, rev11_feasible = _rev11_cost_diagnostics(
        best,
        obs_cartesian,
        ego_size,
        obs_size,
        target_lane_d,
        d_min,
        d_max,
        blocked,
        min_ds_ahead,
        v_cruise,
        safety_margin,
        safe_dist,
        sigma,
        weights,
    )
    # 각 항이 **후보를 얼마나 가르는가** (W-1b). 평균이 커도 후보 간 차이가
    # 없으면 선택에 관여하지 못한다 — 시간 항이 그 경우다.
    _spread = {}
    if len(feasible_candidates) > 1:
        for _k in ("lat_jerk", "lat_time", "lat_offset",
                   "lon_jerk", "lon_time", "lon_dest"):
            _vals = [c.native_terms.get(_k, 0.0) for c in feasible_candidates]
            _spread[f"spread_{_k}"] = float(max(_vals) - min(_vals))
    else:
        _spread = {f"spread_{_k}": float("nan") for _k in
                   ("lat_jerk", "lat_time", "lat_offset",
                    "lon_jerk", "lon_time", "lon_dest")}
    _spread["n_feasible"] = float(len(feasible_candidates))

    preview_time = min(max(0.5, control_dt), best.t[-1])
    preview_speed = float(np.interp(preview_time, best.t, best.speed))
    planned_acceleration = (preview_speed - v_current) / preview_time
    plan_once_lane_ref.last_diagnostics = {
        "d0_prime": float(_d0_prime),
        "arc_span": float(getattr(best, "arc_span", float("nan"))),
        "bulge_pred": float(getattr(best, "bulge_pred", 0.0)),
        "bulge_dropped": float(_bulge_preferred),
        "d0_dprime": float(_d0_dprime),
        # **선택된 후보**의 모드다. 루프 변수가 아니다 (위 주석 참조).
        "lat_mode_used": (1.0 if getattr(best, "lat_mode", "time")
                          == "arclength" else 0.0),
        "total": float(sum(rev11_components.values())),
        "fot_native_cost": float(best.native_cost),
        # 선택된 후보의 **항별 비용** (W-0). 정규화 설계의 근거가 된다.
        **{f"native_{k}": v
           for k, v in getattr(best, "native_terms", {}).items()},
        **_spread,
        "rev11_feasible": bool(rev11_feasible),
        "blocked": blocked,
        "target_lane_d": target_lane_d,
        "selected_df": best.terminal_d,
        "selected_T": best.terminal_T,
        "selected_longitudinal_target": best.longitudinal_target,
        "generated_candidates": generated,
        "di_raw": di_raw,
        "di_plan": di_plan,
        "boundary_slack": slack,
        "collision_margin": float(collision_margin),
        "max_speed": float(max_speed),
        "max_curvature": float(max_curvature),
        "max_lateral_accel": (float("nan") if max_lateral_accel is None
                              else float(max_lateral_accel)),
        "v_target_lon": float(longitudinal_targets[1]) if not blocked
                        else float("nan"),
        "df_hysteresis_applied": bool(hysteresis_applied),
        # P-02 처방 C — 호출자가 다음 주기에 `(a0..a5)` 를 나이에서 평가해 승계한다.
        # **시간 미분이다** (`d(d)/dt`). 호장 미분과 섞지 않는다.
        "lateral_polynomial": (
            None if best.lateral_polynomial is None else (
                float(best.lateral_polynomial.a0), float(best.lateral_polynomial.a1),
                float(best.lateral_polynomial.a2), float(best.lateral_polynomial.a3),
                float(best.lateral_polynomial.a4), float(best.lateral_polynomial.a5),
            )
        ),
        "longitudinal_target_frame": frame,
        "lateral_grid_anchor": anchor,
        "lateral_grid_step": float(lateral_targets[1] - lateral_targets[0])
        if len(lateral_targets) > 1 else 0.0,
        "lateral_grid_has_target": bool(
            np.any(np.isclose(lateral_targets, target_lane_d, atol=1e-6))),
        # 채택 후보의 **Cartesian 최고 속도**. 관문 상한(`max_speed`)과 견줘
        # 여유가 얼마나 필요한지 계측한다.
        "selected_max_speed": float(np.max(best.speed)),
        "selected_max_lateral_speed": float(np.max(np.abs(best.d_d))),
        "kappa_horizon": float(kappa_horizon),
        "d0_dot_used": float(initial_d_speed),
        "d0_ddot_used": float(initial_d_accel),
        "previous_df": (
            float(previous_df)
            if previous_df is not None and np.isfinite(previous_df)
            else np.nan
        ),
        **{f"rejected_{key}": value for key, value in reject_counts.items()},
        **rev11_components,
    }
    return (best.x.tolist(), best.y.tolist()), best.speed, planned_acceleration


def main():
    env = gym.make(
        "racetrack-v0",
        render_mode="human",
        config={
            "action": {
                "type": "ContinuousAction",
                "dynamical": True,
                "acceleration_range": [-5.0, 5.0],
                "steering_range": [-np.pi / 4, np.pi / 4],
                "longitudinal_dynamics": True,
                "longitudinal_dynamics_gain": 1.0,
                "longitudinal_dynamics_time_constant": 1.0,
            },
            "controlled_vehicles": 1,
            "other_vehicles": 0,
            "duration": 400,
        },
    )
    env.reset()

    road = env.unwrapped.road
    ego = env.unwrapped.vehicle

    # Extract global reference line
    rx_g, ry_g, rs_g = extract_single_lane_reference(env)
    # 둘레 계약 (07-1b): 주기는 닫는 현을 포함한 둘레다.
    track_len = reference_perimeter(rx_g, ry_g)

    # REV6: Place 2 static obstacles
    # Obstacle 1: Inner lane (d=0.0m) at s=100m
    # Obstacle 2: Outer lane (d=5.0m) at s=180m
    
    obstacles = []
    obs_configs = [
        {'s': 100.0, 'd': 0.0, 'name': 'Obstacle 1 (Inner)'},
        {'s': 180.0, 'd': 5.0, 'name': 'Obstacle 2 (Outer)'},
    ]
    
    for config in obs_configs:
        s_obs_g = config['s']
        d_obs = config['d']
        
        ox, oy, obs_heading_ref = frenet_to_cartesian(s_obs_g, d_obs, rx_g, ry_g, rs_g)

        try:
            lane_idx = road.network.get_closest_lane_index((ox, oy), obs_heading_ref)
            lane = road.network.get_lane(lane_idx)
            s_lane, d_lane = lane.local_coordinates((ox, oy))
            obs_pos = lane.position(s_lane, d_lane)
            obs_heading = lane.heading_at(s_lane)
        except:
            obs_pos = (ox, oy)
            obs_heading = obs_heading_ref
            lane_idx = ("unknown", "unknown", 0)

        static_obs = ego.__class__(
            road,
            position=np.array(obs_pos, dtype=float),
            heading=float(obs_heading),
            speed=0.0
        )
        road.vehicles.append(static_obs)
        obstacles.append(static_obs)
        
        print(f"[INFO] {config['name']} placed:")
        print(f"  - Position: ({obs_pos[0]:.2f}, {obs_pos[1]:.2f})")
        print(f"  - Frenet: s={s_obs_g:.1f}m, d={d_obs:.1f}m")
        print(f"  - Lane: {lane_idx[2] if isinstance(lane_idx, tuple) else 'N/A'}")

    # Control parameters
    V_CRUISE = 3.0
    TARGET_LANE_D = 0.0  # Mock output of the global route planner.
    V_MIN = 0.0  # CHANGED: Allow full stop
    SLOWDOWN_DIST = 45.0
    # Selected after Lmin sweep at TTC=2.0 s: 1.5–2.0 m both succeed;
    # 2.0 m is smoother than 1.5 m while still completing both scenarios.
    MINIMUM_PREVIEW = 2.0
    # Selected baseline: 2.0 s. Empirically keep TTC in 2–3 s.
    TRACKING_TTC = 2.0
    ACCELERATION_RANGE = (-5.0, 5.0)
    STEER_RANGE = np.pi / 4
    POLICY_DT = 0.2
    previous_steer = 0.0
    # Lateral tracker: reviewed common PP (circle). Stanley available via
    # LATERAL.select_lateral_steer("stanley", ..., stanley_k=0.5).
    LATERAL_MODE = "rear_axle_pure_pursuit"

    # Longitudinal MPC (plant-aware low-level compensation)
    LON_K = 1.0
    LON_TAU = 1.0
    MPC_DT = 0.1
    MPC_N = 20
    MPC_V_MAX = V_CRUISE + 0.5
    SAFETY_MARGIN = 3.0
    longitudinal_mpc = build_longitudinal_mpc(
        K=LON_K,
        tau=LON_TAU,
        dt=MPC_DT,
        N=MPC_N,
        a_min=ACCELERATION_RANGE[0],
        a_max=ACCELERATION_RANGE[1],
    )
    
    # TTC-based planning horizon
    PLANNING_TTC = 5.0  # seconds

    # Vehicle dimensions
    ego_L = float(getattr(ego, "LENGTH", 5.0))
    ego_W = float(getattr(ego, "WIDTH", 2.0))
    ego_size = (ego_L, ego_W)
    obs_size = (ego_L, ego_W)  # Assume same size
    COL_R = 0.55 * float(np.hypot(ego_L, ego_W)) + 0.4

    # Racing-optimized track boundaries
    D_MIN = -1.3
    D_MAX = +6.3

    for _ in range(1200):  # Increased for 2 obstacles
        x, y = ego.position
        yaw = ego.heading
        v = float(ego.speed)

        # Ego Frenet coordinates
        s_ego, d_ego, _ = project_to_polyline(x, y, rx_g, ry_g, rs_g)

        # REV6: Get all obstacles' Frenet coordinates
        obs_frenet = []
        obs_cartesian = []
        min_ds = np.inf
        closest_d_ob = 0.0
        closest_obs_idx = -1
        
        for i, obs in enumerate(obstacles):
            s_ob, d_ob, _ = project_to_polyline(
                obs.position[0], obs.position[1],
                rx_g, ry_g, rs_g
            )
            ds = ahead_ds(s_ob, s_ego, track_len)
            
            obs_frenet.append((s_ob, d_ob))
            obs_cartesian.append(((obs.position[0], obs.position[1]), float(obs.heading)))
            
            # Track closest obstacle for d_ref and speed control
            if 0.0 < ds < min_ds:
                min_ds = ds
                closest_d_ob = d_ob
                closest_obs_idx = i

        # REV7: No longer need V_TARGET here - planner will decide
        # Keep for reference/comparison only
        if 0.0 < min_ds < SLOWDOWN_DIST:
            alpha = np.clip(min_ds / SLOWDOWN_DIST, 0.0, 1.0)
            V_TARGET_OLD = V_MIN + (V_CRUISE - V_MIN) * alpha
        else:
            V_TARGET_OLD = V_CRUISE

        # Variable planning horizon based on speed (TTC-based)
        s_window = max(v, 0.5) * PLANNING_TTC
        s_window = np.clip(s_window, 15.0, 60.0)

        # Extract local reference
        rx, ry, rs = slice_local_reference(rx_g, ry_g, rs_g, s_ego, s_window=s_window)
        if rx is None:
            env.step(np.array([0.0, 0.0], dtype=np.float32))
            continue

        # REV7: Coupled longitudinal-lateral planning
        # Choose longitudinal mode: 'velocity' or 'acceleration'
        LONGITUDINAL_MODE = 'velocity'  # Can be changed for comparison
        
        result = plan_once_lane_ref(
            di=d_ego,
            rx=rx, ry=ry, rs=rs,
            obs_frenet=obs_frenet,
            obs_cartesian=obs_cartesian,
            ego_heading=yaw,
            ego_size=ego_size,
            obs_size=obs_size,
            v_current=v,
            min_ds_ahead=min_ds,  # REV10: pass correct forward distance
            d_min=D_MIN,
            d_max=D_MAX,
            n_df=21,
            col_r=COL_R,
            target_lane_d=TARGET_LANE_D,
            w_safety=20.0,
            w_offset=2.0,
            w_jerk_lat=0.01,
            w_jerk_lon=0.2,
            w_accel=0.3,
            w_velocity=10.0,
            w_forward=5.0,
            w_boundary=3.0,
            sigma=20.0,
            safe_dist=25.0,
            safety_margin=3.0,
            horizon_T=2.2,
            N=30,
            v_cruise=V_CRUISE,
            control_dt=1.0 / env.unwrapped.config["policy_frequency"],
            longitudinal_mode=LONGITUDINAL_MODE
        )

        blocked = road_is_blocked(
            obs_frenet,
            D_MIN,
            D_MAX,
            ego_size[1],
            obs_size[1],
            SAFETY_MARGIN,
        )

        v_profile = None
        if result is not None and len(result) == 3:
            path, v_profile, _a_planned = result
            if path is None:
                path = (rx, ry)
                v_profile = None
        else:
            path = (rx, ry)
            v_profile = None

        v_ref, a_ref = build_mpc_speed_accel_refs(
            v_profile,
            planner_dt=0.2,
            mpc_dt=MPC_DT,
            N=MPC_N,
            fallback_speed=V_CRUISE if v_profile is None else v,
        )
        if v_profile is None:
            if blocked and min_ds < 15.0:
                a_ref = np.full_like(a_ref, -0.8)
            else:
                # Pull speed back toward cruise when the planner drops out.
                a_ref = np.clip((V_CRUISE - v) / 1.0, -5.0, 5.0) * np.ones_like(
                    a_ref
                )
                v_ref = np.full_like(v_ref, V_CRUISE)

        d_safe = compute_front_gap(
            min_ds,
            ego_L,
            obs_size[0],
            safety_margin=SAFETY_MARGIN,
            blocked=blocked,
        )
        a_actual = float(getattr(ego, "actual_acceleration", 0.0))
        requested_acceleration = solve_longitudinal_mpc(
            longitudinal_mpc,
            v=v,
            a_actual=a_actual,
            a_ref=a_ref,
            v_ref=v_ref,
            d_safe=d_safe,
            v_max=MPC_V_MAX,
        )

        # Reviewed common lateral tracker (default: rear-axle PP circle).
        steer = LATERAL.select_lateral_steer(
            LATERAL_MODE,
            x,
            y,
            yaw,
            path[0],
            path[1],
            speed=v,
            minimum_preview=MINIMUM_PREVIEW,
            preview_ttc=TRACKING_TTC,
            wheelbase=ego_L,
            rear_axle_offset=ego_L / 2.0,
            max_steer=STEER_RANGE,
            previous_steer=previous_steer,
            control_dt=POLICY_DT,
            stanley_k=0.5,
            stanley_feedforward=False,
        )
        previous_steer = float(steer)

        steer_norm = np.clip(steer / STEER_RANGE, -1.0, 1.0)
        accel_norm = normalize_action(
            requested_acceleration, ACCELERATION_RANGE
        )
        env.step(np.array([accel_norm, steer_norm], dtype=np.float32))

    env.close()
    time.sleep(0.5)


if __name__ == "__main__":
    main()
