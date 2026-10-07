"""Lateral path-tracking controllers for HighwayEnv-style planners.

Implemented controller modes
----------------------------
- ``rear_axle_pure_pursuit``
- ``rear_axle_pure_pursuit_preview_projection`` (legacy target selection)
- ``stanley`` (optional curvature feedforward; default **off**)
- ``lqr`` (default: online CARE each step; offline speed-grid option)
- ``lqr_gain_scheduled`` / ``lqr_scheduled`` (aliases → ``lqr`` + offline)
- ``lateral_mpc``

Legacy alias ``stanley_feedforward`` still resolves to ``stanley`` with
feedforward enabled.

Conventions
-----------
- Positive path curvature, yaw, yaw rate and steering are counter-clockwise.
- Signed cross-track error is positive to the left of the path tangent.
- The supplied path reference point is explicit: ``"cg"``, ``"front_axle"``
  or ``"rear_axle"``.
- The common external vehicle-state interface uses longitudinal speed ``speed``
  (``v_x``), body-frame lateral speed ``lateral_speed`` (``v_y``), and yaw rate
  ``yaw_rate`` (``gamma``).  No controller accepts ``beta`` as an external state.
- LQR/MPC internally convert ``(v_x, v_y)`` to the CG sideslip angle
  ``beta = atan2(v_y, v_x_model)`` and use the model-state order
  ``[beta, gamma, e_psi, e_y]``.

The module keeps the original function-oriented API where practical, while
adding optional prepared path profiles and mutable search/controller state for
real-time use.  Expensive path smoothing should be performed once when a local
planner publishes a new path, not at every control cycle.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any, Iterable, MutableMapping, Optional, Sequence

import numpy as np
from scipy.interpolate import CubicSpline, LSQUnivariateSpline, UnivariateSpline
from scipy.linalg import expm, solve_continuous_are, solve_discrete_are
from scipy.signal import savgol_filter

try:
    import casadi as ca
except ImportError:  # pragma: no cover - optional dependency
    ca = None

KPH_TO_MPS = 1.0 / 3.6

# H5 (04단계) — 저속 클리핑을 한 값으로 통일한다.
# plant(HighwayEnv ``BicycleVehicle``)는 ``abs(speed) < 1`` m/s에서 kinematic
# 모델로 갈아탄다 (highway_env/vehicle/dynamics.py). 그 아래에서 dynamic
# bicycle 제어 모델은 애초에 유효하지 않으므로, 모델 유효성 하한을 plant의
# 전환점과 같게 둔다. 세 곳(모델 하한 · Stanley 분모 · LQR grid 하한)이 서로
# 다른 값을 쓰면 diagnostics의 ``model_speed``를 해석할 수 없다.
MODEL_VALIDITY_MIN_SPEED = 1.0  # m/s = 3.6 km/h
_DEFAULT_MODEL_MIN_SPEED = MODEL_VALIDITY_MIN_SPEED
_DEFAULT_STANLEY_MIN_SPEED = MODEL_VALIDITY_MIN_SPEED
_DEFAULT_GLOBAL_RESEARCH_DISTANCE = 3.5 * 1.5
# ---------------------------------------------------------------- 조향 기준
# **두 각을 반드시 구분한다.** 섞으면 조향비(steering ratio)배만큼 어긋난다.
#
#   front wheel steering angle  δ    전륜(앞바퀴)이 실제로 꺾인 각
#   steering wheel angle        δ_sw  운전자가 잡는 핸들의 각
#
#   δ_sw = STEERING_RATIO · δ          ·   δ_sw_rate = STEERING_RATIO · δ_rate
#
# **이 파일의 모든 조향 변수는 전륜 기준 δ 다.** `Vehicle.MAX_STEERING_ANGLE`
# 45° 도 전륜 기준이다. 핸들 기준 사양(MDPS 인터페이스 등)을 받으면
# `front_wheel_rate_from_handle()` 로 환산해서 넣는다.
#
# highway-env 의 plant 에는 조향비가 없다. 아래 값은 **사양을 환산하기 위한
# 문서용 상수**이고 plant 거동에는 관여하지 않는다.
STEERING_RATIO = 15.0           # 핸들 각 / 전륜 각. 일반 승용차 14–16:1


def front_wheel_rate_from_handle(handle_rate_deg_s, ratio=STEERING_RATIO):
    """핸들 각속도 [deg/s] → 전륜 각속도 [rad/s].

    사람이 일상 주행에서 핸들을 감는 속도는 **360 deg/s** 수준(1 초에 한 바퀴)이고,
    빠르게 조작하면 500 deg/s 이상이다. 그 값을 그대로 전륜 상한에 넣으면
    조향비배로 과대해진다.

    | 핸들 [deg/s] | 전륜 [deg/s] (15:1) |
    |---|---|
    | 360 (일상) | 24.0 |
    | 500 (빠른 조작) | 33.3 |
    | 900 | 60.0 |
    """
    return float(np.deg2rad(float(handle_rate_deg_s) / float(ratio)))


# 조향 각속도 상한 — **전륜 기준 δ_rate [rad/s]**. 사양은 **핸들 기준**으로 적고
# 조향비로 환산해서 넣는다 (D-77 개정).
#
#   핸들 500 deg/s = 전륜 33.3 deg/s
#
# 사람이 빠르게 조작하는 수준이다 (일상 주행은 360 deg/s ≈ 1 초에 한 바퀴).
#
# 값의 이력:
#   전륜 60 deg/s  = 핸들  900 deg/s — 사람보다 빠르다. 「과하게 조였다」는 판단은
#     이 값을 **핸들 기준으로 잘못 읽어서** 나온 것이었다 (D-77 초판의 오류)
#   전륜 100 deg/s = 핸들 1500 deg/s — 더 풀어 버렸다. 되돌렸다
#
# 16런 스윕 근거 (B-07q) — 전 런 완주 · 이탈 0 · clearance 관문 통과.
# 핸들 900 대비 cte 1.021배(2.1 % 손해) · 조향 총변동 0.849배(15 % 이득).
_DEFAULT_STEERING_RATE_LIMIT = front_wheel_rate_from_handle(500.0)

# 경로가 바뀌면 MPC warm start 를 버릴지 (ALGORITHM §3.5.4 · B-08c).
# False 로 두면 옛 동작 — revision 과 무관하게 이전 해로 seed 한다.
# **A/B 용 손잡이다.** 기본값을 바꾸려면 실측 근거를 함께 남긴다.
_MPC_WARM_START_REVISION_CHECK = True

# 제어 주기 기본값 = 50 Hz (D-39). 이 값은 rate limit · 이전 명령 기준 ·
# LQR 이산 설계에만 쓴다. MPC 예측 주기와 섞지 말 것 (§3.3 감사표).
_DEFAULT_CONTROL_DT = 0.02
# MPC 예측 모델 주기·horizon. 종방향 MPC(0.1 s, N=20)와 맞춘다.
_DEFAULT_MPC_PREDICTION_DT = 0.1
_DEFAULT_MPC_HORIZON = 20
_DEFAULT_MASS = 1.0
_DEFAULT_WHEELBASE = 5.0
_DEFAULT_BODY_WIDTH = 2.0

# HighwayEnv ``BicycleVehicle`` (see highway_env/vehicle/dynamics.py):
#   FRICTION_FRONT/REAR = 15*MASS   →  *per-tire* cornering stiffness [N/rad]
#   nonlinear force:  f_yf = 2 * FRICTION_FRONT * (delta - alpha)
#                     f_yr = 2 * FRICTION_REAR  * ( - alpha)
# so the bicycle-model axle totals that match the *simulated plant* are
#   C_f,axle = 2 * FRICTION_FRONT,  C_r,axle = 2 * FRICTION_REAR.
# (The class LPV ``B`` yaw row omits one factor of 2 and does *not* match the
# nonlinear plant; LQR/MPC here follow the nonlinear convention.)
_HEV_FRICTION_FRONT_PER_TIRE = 15.0 * _DEFAULT_MASS
_HEV_FRICTION_REAR_PER_TIRE = 15.0 * _DEFAULT_MASS
_TIRES_PER_AXLE = 2.0
_DEFAULT_CORNERING_STIFFNESS_FRONT = (
    _TIRES_PER_AXLE * _HEV_FRICTION_FRONT_PER_TIRE
)  # 30 * MASS
_DEFAULT_CORNERING_STIFFNESS_REAR = (
    _TIRES_PER_AXLE * _HEV_FRICTION_REAR_PER_TIRE
)  # 30 * MASS

TRACKER_MODES = (
    "rear_axle_pure_pursuit",
    "rear_axle_pure_pursuit_preview_projection",
    "stanley",
    "lqr",
    "lateral_mpc",
)

# Old mode name → (canonical mode, extra kwargs).  Prefer ``stanley`` +
# ``stanley_feedforward=True|False`` (default False).
TRACKER_MODE_ALIASES: dict[str, tuple[str, dict[str, Any]]] = {
    "stanley_feedforward": ("stanley", {"stanley_feedforward": True}),
    "lqr_gain_scheduled": ("lqr", {"lqr_gain_mode": "offline"}),
    "lqr_scheduled": ("lqr", {"lqr_gain_mode": "offline"}),
}

_LATERAL_MPC_CACHE: Optional[dict[str, Any]] = None
# Offline LQR map: 1 kph … max_speed_kph, 10 linspace points.  Also used as
# the online-CARE fallback.  Always built at least once per weight/vehicle key.
_LQR_OFFLINE_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}

# Bryson-style normalization ceilings for HighwayEnv BicycleVehicle path tracking.
# Used by ``lqr_normalized_weights_to_qr`` so relative simplex weights are
# comparable across states with different units.
# Bryson 분모 — **ODD·차량 제원에서 유도한 설계값**이다 (D-81 · D-82).
# 관측 분포가 아니다: 관측을 쓰면 지금의 결함 상태를 정상으로 선언하게 된다.
# 유도는 ALGORITHM.md §6.5.
#
#   R_min = 15 m (차선 최소 반경) · v_max = 3.5 m/s · l_r = 2.5 m
#
#   beta   atan(l_r / R_min)            기하가 요구하는 최대 횡슬립 = 9.46°
#   gamma  v_max / R_min                기하가 요구하는 최대 yaw rate
#   e_psi  = beta                       정상상태에서 e_psi_ss = -beta_ss 다
#   e_y    0.5 m                        이탈 전 여유
#   u      45°                          액추에이터 물리 상한 (제약이 정한다)
#
# **분모를 기하 요구보다 작게 잡으면 안 된다.** 도달 불가능한 목표가 되어
# 최적화가 다른 항을 희생한다 — e_psi 에 도심 도로 기준 5° 를 넣었더니
# ψ peak 가 27 → 48° 로 악화됐다 (B-06Rc ③).
_LQR_NORM_BETA_MAX = float(np.arctan(2.5 / 15.0))    # rad  (9.46°)
_LQR_NORM_GAMMA_MAX = 3.5 / 15.0                     # rad/s
_LQR_NORM_EPSI_MAX = float(np.arctan(2.5 / 15.0))    # rad  (= beta)
_LQR_NORM_EY_MAX = 0.5                               # m
_LQR_NORM_U_MAX = float(np.pi / 4.0)                 # rad (= max_steer)
_DEFAULT_LQR_MAX_SPEED_KPH = 50.0
_DEFAULT_LQR_GRID_COUNT = 10
# grid 하한도 모델 유효성 하한과 같게 둔다 (H5). 그 아래 속도는 grid 밖이므로
# 양 끝 게인을 재사용한다.  상한(50 km/h)은 grid 범위일 뿐이고, 그 이상에서도
# online ARE로 동작해야 한다.
_DEFAULT_LQR_MIN_GRID_SPEED_KPH = MODEL_VALIDITY_MIN_SPEED / KPH_TO_MPS  # 3.6
_LQR_CARE_R_FLOOR = 1e-12

# LQR 이산 설계 (04단계). ``zoh``는 ``control_dt``로 sample-and-hold 이산화한
# 뒤 DARE를 푼다. ``continuous``는 구 01–11의 CARE 설계이며 비교용으로만 남긴다.
LQR_DISCRETIZATIONS = ("zoh", "continuous")
_DEFAULT_LQR_DISCRETIZATION = "zoh"

# **순수 Bryson (D-82).** 상태 가중치는 전부 1 이고 분모가 스케일을 정한다.
# 마지막 원소가 입력 가중치 스칼라 ``lambda`` 다 — **남은 자유도는 이것 하나**이므로
# 재조정할 때 이 값만 만진다.
#
#   lambda 작다 → 공격적 (추종 좋고 rate limit 에 잘 붙는다)
#   lambda 크다 → 완만  (rate limit 은 피하고 추종이 나빠진다)
#
# 고정 경로 · 장애물 없음 · 랩 전체에서의 스윕 (B-06Rd ③):
#   lambda    0.3     1.0     3.0    10.0    30.0
#   cte rms  0.0556  0.0585  0.0648  0.0825  0.1149
#   near %    25.8    23.2    17.7    15.5    13.6
# 목표 `cte rms < 0.10 m` 을 통과하는 것 중 near 가 가장 낮은 **lambda = 10** 을 쓴다.
#
# 이전 값은 `q_epsi = 0` 이었다 — **방위 오차를 아예 안 벌했다.** 그 상태로는
# 고정 경로 cte rms 0.1254 로 목표를 통과하지 못했다.
#
# **잠정이다.** 플래너 수정 후 lambda 를 재조정한다 (PLANNING §9.2a P-1b · P-1c).
# w = (beta, gamma, epsi, ey, u)
_LQR_LAMBDA = 10.0
_LQR_SOFT_W_ABS = np.array([1.0, 1.0, 1.0, 1.0, _LQR_LAMBDA], dtype=float)
_DEFAULT_LQR_W = _LQR_SOFT_W_ABS / float(np.sum(_LQR_SOFT_W_ABS))
_DEFAULT_LQR_QR = {
    "q_beta": float(_LQR_SOFT_W_ABS[0] / _LQR_NORM_BETA_MAX**2),
    "q_gamma": float(_LQR_SOFT_W_ABS[1] / _LQR_NORM_GAMMA_MAX**2),
    "q_epsi": float(_LQR_SOFT_W_ABS[2] / _LQR_NORM_EPSI_MAX**2),
    "q_ey": float(_LQR_SOFT_W_ABS[3] / _LQR_NORM_EY_MAX**2),
    "r_u": float(max(_LQR_SOFT_W_ABS[4] / _LQR_NORM_U_MAX**2, _LQR_CARE_R_FLOOR)),
    "w_beta": float(_DEFAULT_LQR_W[0]),
    "w_gamma": float(_DEFAULT_LQR_W[1]),
    "w_epsi": float(_DEFAULT_LQR_W[2]),
    "w_ey": float(_DEFAULT_LQR_W[3]),
    "w_u": float(_DEFAULT_LQR_W[4]),
}


# ---------------------------------------------------------------------------
# 확정 default — 11단계 (D-84)
#
# LQR 이 D-82 로 모듈 상수를 갖게 된 것과 같은 방식으로 나머지 3종도 여기에 모은다.
# 벤치(`test_rev11_scenarios.run_case`)는 **이 값을 참조만 한다** — 시그니처에 숫자를
# 다시 적지 않는다. 두 곳에 적으면 갈라진다 (D-82 에서 실제로 갈라졌다).
#
# **스칼라는 전부 잠정이다.** 플래너 재구현(PLANNING §9.2a P-1b·P-1c·P-1d·P-1e) 뒤에
# 다시 맞춘다. 확정된 것은 **구조**다 — 어떤 손잡이가 있고 무엇이 무엇을 참조하는가.
# ---------------------------------------------------------------------------

# 횡 MPC 가중치 (06d · 06R 에서 유지 결정). 정규화하지 않은 절대 가중치다 —
# LQR 과 달리 Bryson 을 적용하지 않았다. 적용안은 D-81 에서 철회했다.
_DEFAULT_MPC_WEIGHTS = {
    "w_beta": 0.0,      # 옆미끄럼각을 벌하지 않는다 (Bryson 미적용)
    "w_gamma": 4.0,
    "w_epsi": 14.0,
    "w_ey": 16.0,
    "w_u": 14.0,
    "w_du": 45.0,       # 입력 변화율 — rate limit 한계주기 억제용으로 가장 크다
}
# 횡 MPC 이산화에 쓰는 속도 모델 (D-105).
#   "profile"  종 MPC 가 푼 `v[k]` 로 horizon 을 **시변**으로 만든다. **기본값**
#   "fixed"    horizon 전체를 현재 속도 하나로 고정한다 (구 동작)
#
# 모델이 `vx` 로 선형화되므로 horizon 안에서 `vx` 가 변하면 뒤쪽 스텝의 모델이
# 틀린다. 그 `v[k]` 는 종 MPC 가 **이미 풀어 놓은 값**이라 새로 추정할 것이 없다.
#
# **측정은 중립이다** — 오라클 −0.4 ~ −0.9 mm 로 문턱 7.5 mm 안이다.
# 모델 오차가 최대 49 % 인 조건에서도 그렇다. receding horizon 이라
# 실제로 적용되는 `u[0]` 은 horizon **앞쪽** 모델에 지배되기 때문이다.
# 정합성을 근거로 채택한다.
_DEFAULT_MPC_SPEED_MODEL = "profile"

# Stanley. `k` 는 횡오차 이득이다. feedforward 는 **끈다** —
# 켜면 성능이 떨어져 철회했다 (A-32).
_DEFAULT_STANLEY_K = 0.5
_DEFAULT_STANLEY_FEEDFORWARD = False

# Pure Pursuit · 공통 전방 주시 (look-ahead). `preview_ttc` 는 시간 기반이고
# `minimum_preview` 가 저속에서의 하한이다.
_DEFAULT_PREVIEW_TTC = 2.0          # s
_DEFAULT_MINIMUM_PREVIEW = 2.0      # m

# 경로 기하. 07단계에서 4종을 비교했고 **기본값은 `finite_difference`** 다
# (B-07 계열). 나머지 3종은 선택지로 남는다.
_DEFAULT_CURVATURE_METHOD = "finite_difference"
CURVATURE_METHODS = ("finite_difference", "savgol", "local_poly", "spline")

# 다중 주기 (03단계 · D-39). control 은 planner 의 배수여야 한다.
_DEFAULT_SIMULATION_FREQUENCY = 100   # Hz — 플랜트 적분 (RK4, 02단계)
_DEFAULT_CONTROL_FREQUENCY = 50       # Hz — 횡·종 저수준 제어
_DEFAULT_PLANNER_FREQUENCY = 10       # Hz — 경로 재계획

# 종방향. **기본을 켠다 (D-84).** 끄면 지연만 빠지는 것이 아니라 속도 조절 전체가
# 빠져 `v_max` 를 무시하고 달린다 (B-10a ②). 켠 조건만 완주한다 (B-10a ③).
_DEFAULT_LONGITUDINAL_DYNAMICS = True
_DEFAULT_LONGITUDINAL_GAIN = 1.0
_DEFAULT_LONGITUDINAL_TIME_CONSTANT = 1.0
_DEFAULT_V_CRUISE = 3.0
_DEFAULT_V_MAX = 3.5


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VehicleParameters:
    """Vehicle parameters used by the dynamic bicycle model.

    ``cornering_stiffness_front`` and ``cornering_stiffness_rear`` are total
    front-axle and rear-axle cornering stiffnesses [N/rad].

    If ``yaw_inertia`` is omitted, a rectangular-body approximation is used
    with the body length defined by the front/rear bumper distances from CG.
    """

    mass: float = _DEFAULT_MASS
    wheelbase: float = _DEFAULT_WHEELBASE
    cg_to_front_axle: Optional[float] = None
    cg_to_rear_axle: Optional[float] = None
    cg_to_front_bumper: Optional[float] = None
    cg_to_rear_bumper: Optional[float] = None
    body_width: float = _DEFAULT_BODY_WIDTH
    yaw_inertia: Optional[float] = None
    cornering_stiffness_front: Optional[float] = None
    cornering_stiffness_rear: Optional[float] = None

    def resolved(self) -> "ResolvedVehicleParameters":
        mass = float(self.mass)
        wheelbase = float(self.wheelbase)
        if mass <= 0.0:
            raise ValueError("mass must be positive")
        if wheelbase <= 0.0:
            raise ValueError("wheelbase must be positive")

        if self.cg_to_front_axle is None and self.cg_to_rear_axle is None:
            lf = lr = 0.5 * wheelbase
        elif self.cg_to_front_axle is None:
            lr = float(self.cg_to_rear_axle)
            lf = wheelbase - lr
        elif self.cg_to_rear_axle is None:
            lf = float(self.cg_to_front_axle)
            lr = wheelbase - lf
        else:
            lf = float(self.cg_to_front_axle)
            lr = float(self.cg_to_rear_axle)
            if not np.isclose(lf + lr, wheelbase, rtol=1e-5, atol=1e-7):
                raise ValueError("cg_to_front_axle + cg_to_rear_axle must equal wheelbase")
        if lf <= 0.0 or lr <= 0.0:
            raise ValueError("CG-to-axle distances must be positive")

        front_bumper = lf if self.cg_to_front_bumper is None else float(self.cg_to_front_bumper)
        rear_bumper = lr if self.cg_to_rear_bumper is None else float(self.cg_to_rear_bumper)
        body_width = float(self.body_width)
        if front_bumper <= 0.0 or rear_bumper <= 0.0 or body_width <= 0.0:
            raise ValueError("body dimensions must be positive")

        if self.yaw_inertia is None:
            body_length = front_bumper + rear_bumper
            iz = mass * (body_length**2 + body_width**2) / 12.0
        else:
            iz = float(self.yaw_inertia)
        if iz <= 0.0:
            raise ValueError("yaw_inertia must be positive")

        # Defaults scale with mass like BicycleVehicle.FRICTION_* = 15*MASS.
        # Axle totals: 2 * 15 * mass (= _DEFAULT_CORNERING_* when mass=1).
        cf = (
            _TIRES_PER_AXLE * 15.0 * mass
            if self.cornering_stiffness_front is None
            else float(self.cornering_stiffness_front)
        )
        cr = (
            _TIRES_PER_AXLE * 15.0 * mass
            if self.cornering_stiffness_rear is None
            else float(self.cornering_stiffness_rear)
        )
        if cf <= 0.0 or cr <= 0.0:
            raise ValueError("cornering stiffnesses must be positive")

        return ResolvedVehicleParameters(
            mass=mass,
            wheelbase=wheelbase,
            lf=lf,
            lr=lr,
            cg_to_front_bumper=front_bumper,
            cg_to_rear_bumper=rear_bumper,
            body_width=body_width,
            yaw_inertia=iz,
            cornering_stiffness_front=cf,
            cornering_stiffness_rear=cr,
        )


@dataclass(frozen=True)
class ResolvedVehicleParameters:
    mass: float
    wheelbase: float
    lf: float
    lr: float
    cg_to_front_bumper: float
    cg_to_rear_bumper: float
    body_width: float
    yaw_inertia: float
    cornering_stiffness_front: float
    cornering_stiffness_rear: float


@dataclass
class PathProfile:
    """Prepared path geometry.

    Arrays include a repeated first point at the end for closed paths.  The
    ``revision`` value is used only to reset a persistent progress index when a
    local planner replaces the path.
    """

    x: np.ndarray
    y: np.ndarray
    s: np.ndarray
    yaw: np.ndarray
    yaw_unwrapped: np.ndarray
    curvature: np.ndarray
    closed: bool = False
    reference_point: str = "cg"
    revision: Any = None
    curvature_method: str = "finite_difference"

    @property
    def segment_count(self) -> int:
        return max(int(self.x.size) - 1, 0)

    @property
    def total_length(self) -> float:
        return float(self.s[-1]) if self.s.size else 0.0


@dataclass
class PathSearchState:
    """Mutable local-search state for a path that may be replaced by a planner."""

    segment_index: Optional[int] = None
    path_revision: Any = None
    path_end_reached: bool = False


# ---------------------------------------------------------------------------
# General helpers
# ---------------------------------------------------------------------------


def wrap_angle(angle: float | np.ndarray) -> float | np.ndarray:
    return (np.asarray(angle) + np.pi) % (2.0 * np.pi) - np.pi


def _as_path_arrays(px: Sequence[float], py: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(px, dtype=float).reshape(-1)
    y = np.asarray(py, dtype=float).reshape(-1)
    if x.size != y.size or x.size < 2:
        raise ValueError("A path requires at least two x/y points of equal length")
    finite = np.isfinite(x) & np.isfinite(y)
    x, y = x[finite], y[finite]
    if x.size < 2:
        raise ValueError("A path requires at least two finite points")
    segment_length = np.hypot(np.diff(x), np.diff(y))
    keep = np.concatenate(([True], segment_length > 1e-8))
    x, y = x[keep], y[keep]
    if x.size < 2:
        raise ValueError("All path points are duplicated")
    return x, y


def _path_s(px: Sequence[float], py: Sequence[float]) -> np.ndarray:
    x = np.asarray(px, dtype=float)
    y = np.asarray(py, dtype=float)
    ds = np.hypot(np.diff(x), np.diff(y))
    return np.concatenate(([0.0], np.cumsum(ds)))


def _path_revision_digest(x: np.ndarray, y: np.ndarray, closed: bool) -> str:
    h = hashlib.blake2b(digest_size=12)
    h.update(np.ascontiguousarray(x, dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(y, dtype=np.float64).tobytes())
    h.update(b"1" if closed else b"0")
    return h.hexdigest()


def _reference_offset(reference_point: str, vehicle: ResolvedVehicleParameters) -> float:
    key = str(reference_point).lower()
    if key in {"cg", "center_of_gravity", "centre_of_gravity"}:
        return 0.0
    if key in {"front_axle", "front", "fa"}:
        return vehicle.lf
    if key in {"rear_axle", "rear", "ra"}:
        return -vehicle.lr
    raise ValueError("path/reference point must be 'cg', 'front_axle', or 'rear_axle'")


def _resolve_vehicle_parameters(
    vehicle: Optional[VehicleParameters | ResolvedVehicleParameters] = None,
    *,
    mass: float = _DEFAULT_MASS,
    wheelbase: float = _DEFAULT_WHEELBASE,
    cg_to_front_axle: Optional[float] = None,
    cg_to_rear_axle: Optional[float] = None,
    cg_to_front_bumper: Optional[float] = None,
    cg_to_rear_bumper: Optional[float] = None,
    body_width: float = _DEFAULT_BODY_WIDTH,
    yaw_inertia: Optional[float] = None,
    cornering_stiffness_front: Optional[float] = None,
    cornering_stiffness_rear: Optional[float] = None,
    # Legacy aliases from the original file:
    length: Optional[float] = None,
    width: Optional[float] = None,
    friction_front: Optional[float] = None,
    friction_rear: Optional[float] = None,
) -> ResolvedVehicleParameters:
    if isinstance(vehicle, ResolvedVehicleParameters):
        return vehicle
    if isinstance(vehicle, VehicleParameters):
        return vehicle.resolved()

    if length is not None:
        wheelbase = float(length)
    if width is not None:
        body_width = float(width)

    # Backward compatibility: HighwayEnv / legacy ``friction_*`` are *per-tire*
    # (BicycleVehicle.FRICTION_*), while this module stores axle totals.
    # Convert with the same factor used in the nonlinear plant force law.
    if cornering_stiffness_front is None and friction_front is not None:
        cornering_stiffness_front = _TIRES_PER_AXLE * float(friction_front)
    if cornering_stiffness_rear is None and friction_rear is not None:
        cornering_stiffness_rear = _TIRES_PER_AXLE * float(friction_rear)

    return VehicleParameters(
        mass=mass,
        wheelbase=wheelbase,
        cg_to_front_axle=cg_to_front_axle,
        cg_to_rear_axle=cg_to_rear_axle,
        cg_to_front_bumper=cg_to_front_bumper,
        cg_to_rear_bumper=cg_to_rear_bumper,
        body_width=body_width,
        yaw_inertia=yaw_inertia,
        cornering_stiffness_front=cornering_stiffness_front,
        cornering_stiffness_rear=cornering_stiffness_rear,
    ).resolved()


def axle_cornering_stiffness_from_highwayenv(
    vehicle: Any = None,
) -> tuple[float, float]:
    """Return (C_f, C_r) axle totals matching HighwayEnv's nonlinear plant.

    ``BicycleVehicle.FRICTION_*`` are per-tire; the simulator applies
    ``F_y = 2 * FRICTION * slip``.  Controllers that use axle-total bicycle
    equations must therefore use ``2 * FRICTION``.
    """
    if vehicle is None:
        cf_tire = _HEV_FRICTION_FRONT_PER_TIRE
        cr_tire = _HEV_FRICTION_REAR_PER_TIRE
    else:
        cf_tire = float(getattr(vehicle, "FRICTION_FRONT", _HEV_FRICTION_FRONT_PER_TIRE))
        cr_tire = float(getattr(vehicle, "FRICTION_REAR", _HEV_FRICTION_REAR_PER_TIRE))
    return _TIRES_PER_AXLE * cf_tire, _TIRES_PER_AXLE * cr_tire


def resample_path_equal_spacing(
    px: Sequence[float], py: Sequence[float], spacing: float = 0.5
) -> tuple[np.ndarray, np.ndarray]:
    """Linearly resample a polyline at approximately uniform arc intervals."""
    if spacing <= 0.0:
        raise ValueError("spacing must be positive")
    x, y = _as_path_arrays(px, py)
    s = _path_s(x, y)
    total = float(s[-1])
    sample_s = np.arange(0.0, total, float(spacing))
    if sample_s.size == 0 or total - sample_s[-1] > 1e-9:
        sample_s = np.append(sample_s, total)
    else:
        sample_s[-1] = total
    return np.interp(sample_s, s, x), np.interp(sample_s, s, y)


def _finite_difference_geometry(
    x: np.ndarray, y: np.ndarray, s: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    edge_order = 2 if x.size >= 3 else 1
    dx = np.gradient(x, s, edge_order=edge_order)
    dy = np.gradient(y, s, edge_order=edge_order)
    ddx = np.gradient(dx, s, edge_order=edge_order)
    ddy = np.gradient(dy, s, edge_order=edge_order)
    yaw_unwrapped = np.unwrap(np.arctan2(dy, dx))
    denom = np.maximum((dx * dx + dy * dy) ** 1.5, 1e-12)
    curvature = (dx * ddy - dy * ddx) / denom
    return yaw_unwrapped, curvature


def _local_poly_geometry(
    x: np.ndarray,
    y: np.ndarray,
    s: np.ndarray,
    *,
    forward_len_m: float = 8.5,
    min_points: int = 6,
    order: int = 2,
    closed: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """차량 좌표계 **전방 다항식 국소 적합(fitting)** 으로 heading·곡률을 낸다.

    실차에서 쓰던 방식이다. spline 보다 가볍고, 상위 플래너의 품질이 받쳐 주면
    잘 동작한다.

    ## 방법

    각 표본 `i` 를 원점으로 삼고, 그 지점의 접선 방향을 국소 `x` 축으로 회전시킨 뒤
    **앞으로 `forward_len_m` 까지의 점만** 써서 최소제곱으로 적합한다.

    ```
    y = c_n·xⁿ + ... + c_2·x² + c_1·x + c_0
    y'(0)  = c_1
    y''(0) = 2·c_2
    κ(0)   = y''(0) / (1 + y'(0)²)^{3/2}
    e_ψ(0) = −atan(y'(0))
    ```

    원점에서의 곡률은 **1차·2차 계수만** 있으면 나온다. 차수를 올리는 것은 더 긴
    구간을 왜곡 없이 담기 위해서다 — 계수 자체가 늘어나는 것이 목적이 아니다.

    ## 차수 선택 (`order`, 2–5)

    | 차수 | 쓸 곳 |
    |---|---|
    | 2 | 짧은 구간 · 곡률이 거의 일정한 구간. 가장 싸다 |
    | 3 | 곡률이 선형으로 변하는 구간 (클로소이드) |
    | 4–5 | 긴 구간을 한 번에 담을 때. 점이 충분해야 한다 |

    `min_points` 는 **`order + 1` 이상**이어야 한다. 모자라면 적합이 불가능하므로
    유한차분으로 떨어진다.

    ## 전방 구간 길이와 차수는 같이 정한다

    구간이 길수록 낮은 차수로는 담기지 않는다. `R` = 15 m 원호에서 20 m 는 76° 라
    2차로 표현할 수 없다 — 2차 기준 실측에서 8.5 m 대비 **6.5배** 나빴다.
    구간을 늘리려면 차수도 같이 올린다.

    기본값 8.5 m 는 `v_cruise` 3 m/s × `t_preview` 2 s + `c_min` 2.5 m 에서 나왔다.

    ## racetrack-v0 에서의 성능은 **상위 경로 품질에 묶여 있다**

    이 트랙에서 `spline` 대비 나쁘게 나오는 것은 방법의 한계가 아니라 **플래너가
    내는 경로의 품질** 때문이다. 품질이 낮은 점열에 낮은 차수를 맞추면 피크만 깎이고
    본체가 커진다 — 실측에서 `|κ|` 피크는 56 % 줄었는데 p99 는 오히려 나빠졌고
    차량 운동학 상한 초과가 2–3배로 늘었다 (B-07n ③).

    **플래너를 고친 뒤 다시 볼 값이 있다.** 옵션으로 남겨 둔다.

    Parameters
    ----------
    forward_len_m : float
        적합에 사용할 **전방** 호장 길이 [m].
    min_points : int
        적합에 사용할 최소 점 개수. `order + 1` 미만이면 그 값으로 올린다.
    order : int
        다항식 차수. 2–5 로 제한한다.
    closed : bool
        닫힌 경로면 앞쪽 점을 wrap 해서 가져온다. 열린 경로면 끝부분에서 점이
        모자라므로 그 구간만 유한차분을 쓴다.

    Returns
    -------
    (yaw_unwrapped, curvature)
    """
    n = int(x.size)
    fd_yaw, fd_curvature = _finite_difference_geometry(x, y, s)
    forward = float(forward_len_m)
    deg = int(np.clip(int(order), 2, 5))
    # `order + 1` 개 미만이면 최소제곱이 불가능하다. 사용자가 낮게 줘도 올린다
    need = max(int(min_points), deg + 1)
    if n < need or forward <= 0.0:
        _local_poly_geometry.last_fit_ratio = 0.0
        return fd_yaw, fd_curvature

    if closed:
        # 닫힌 경로 — 한 바퀴 이어 붙여 앞쪽 점을 wrap 해서 가져온다
        total = float(s[-1])
        px = np.concatenate([x, x])
        py = np.concatenate([y, y])
        ps = np.concatenate([s, s + total])
    else:
        px, py, ps = x, y, s

    curvature = np.array(fd_curvature, dtype=float, copy=True)
    yaw = np.array(fd_yaw, dtype=float, copy=True)
    # **적합 비율.** 점이 모자라면 조용히 유한차분으로 되돌아가므로, 실제로 적합된
    # 표본의 비율을 재지 않으면 「local_poly 를 썼다」는 말이 사실이 아닐 수 있다
    # (A-41 실측 ②: 전방 4.0 m · 간격 1.0 m 에서 적합 비율이 1.2 % 였다).
    fitted = 0

    for i in range(n):
        end = int(np.searchsorted(ps, ps[i] + forward, side="right"))
        end = min(end, i + n)
        if end - i < need:
            continue                       # 점이 부족하다 — 유한차분 값을 유지한다
        # 접선 방향은 유한차분 heading 을 쓴다. 첫 두 점의 현으로 잡으면 표본
        # 간격이 짧은 구간에서 방향이 불안정해진다.
        heading = float(fd_yaw[i])
        cos_h, sin_h = np.cos(-heading), np.sin(-heading)
        qx = px[i:end] - px[i]
        qy = py[i:end] - py[i]
        lx = qx * cos_h - qy * sin_h
        ly = qx * sin_h + qy * cos_h
        try:
            coeffs = np.polyfit(lx, ly, deg)
        except (np.linalg.LinAlgError, ValueError):
            continue                       # 특이 행렬 — 유한차분 값을 유지한다
        # `polyfit` 은 **높은 차수부터** 낸다. 원점(x=0)에서의 미분은 마지막
        # 두 계수만으로 정해진다 — y'(0) = c_1 · y''(0) = 2·c_2
        c1 = float(coeffs[-2])
        c2 = float(coeffs[-3])
        if not (np.isfinite(c1) and np.isfinite(c2)):
            continue
        curvature[i] = 2.0 * c2 / np.power(1.0 + c1 * c1, 1.5)
        yaw[i] = heading + float(np.arctan(c1))
        fitted += 1

    _local_poly_geometry.last_fit_ratio = fitted / float(n) if n else float("nan")
    return np.unwrap(yaw), curvature


def _interior_knots(s: np.ndarray, knot_spacing_m: float, order: int) -> np.ndarray:
    """호장 축에 `knot_spacing_m` 간격으로 내부 knot을 놓는다.

    `LSQUnivariateSpline`은 Schoenberg-Whitney 조건을 요구한다 — 연속한 knot 사이에
    표본이 충분히 있어야 한다. 호장 값을 균일 간격으로 찍으면 표본 간격이 불균일한
    구간(현재 reference는 최소 0.0189 m / 최대 1.0 m)에서 이 조건이 깨지고
    scipy가 `ValueError: ... rejected by fpchec`를 던진다.

    그래서 knot을 **표본 위치 위에** 놓는다. 표본 인덱스를 `step`씩 건너뛰며 고르면
    연속 knot 사이에 항상 `step - 1`개의 표본이 남으므로 조건이 성립한다.
    `step`은 요청한 미터 간격을 표본 간격 중앙값으로 환산해 정하고,
    최소 `order + 1`로 묶는다.

    양 끝 표본은 내부 knot이 될 수 없으므로 제외한다. 놓을 자리가 없으면 빈 배열을
    돌려주고, 호출부가 최소 제곱 평활 spline으로 떨어진다.
    """
    spacing = float(knot_spacing_m)
    n = int(s.size)
    if not np.isfinite(spacing) or spacing <= 0.0 or n < 2 * (order + 2):
        return np.empty(0, dtype=float)
    gaps = np.diff(s)
    median_gap = float(np.median(gaps)) if gaps.size else 0.0
    if median_gap <= 1e-9:
        return np.empty(0, dtype=float)
    step = int(max(order + 1, round(spacing / median_gap)))
    idx = np.arange(step, n - step, step, dtype=int)
    if idx.size == 0:
        return np.empty(0, dtype=float)
    knots = np.asarray(s[idx], dtype=float)
    # 호장이 완전히 같은(간격 0) 표본이 있으면 knot이 중복될 수 있다 — 제거한다.
    knots = np.unique(knots)
    knots = knots[(knots > s[0]) & (knots < s[-1])]
    return knots


def _spline_geometry(
    x: np.ndarray,
    y: np.ndarray,
    s: np.ndarray,
    *,
    closed: bool,
    smoothing: float,
    knot_spacing_m: Optional[float] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """호장 매개 spline으로 heading과 곡률을 구한다.

    평활 강도를 지정하는 방법이 두 가지다.

    - ``knot_spacing_m`` (권장): 내부 knot을 **미터 간격**으로 놓는다.
      물리적 의미가 분명하고, 표본 간격이나 경로 길이에 따라 뜻이 바뀌지 않는다.

      **전제 조건이 있다.** 최소 제곱 적합이므로 폴리라인에 진행방향 반전이나
      접힘이 있으면 적합이 진동한다. 07-2(reference 정제·재생성) 전의 전역
      폐곡선 경로(``closed_path=True``, 352 표본, 반전 2곳)에서 실측한 최대 곡률은
      knot 간격 1–2 m에서 참 상한(0.0667 1/m)의 **3080배**, 5 m에서 780배다.
      10 m 이상에서만 3.6배로 내려온다.
      **지역 창(35 m)에서는 안전하다** — knot 1–10 m 전 구간에서 0.8–1.5배다.
      따라서 07-2 이전에는 지역 창에만 쓴다.

      실효 하한도 있다. knot 간격을 표본 간격 중앙값으로 환산하되 최소
      ``order + 1``(= 4) 표본으로 묶으므로, 표본 간격 1 m 경로에서는 요청값
      1 · 2 · 3 m가 모두 4 m로 같아진다.
    - ``smoothing`` (``spline_smoothing``, 비권장): ``UnivariateSpline``의 잔차 상한이다.
      07-0 배선 게이트에서 두 결함을 확인했다 (EXPERIMENT_LOG B-07a ③).
      ① ``s >= 3`` 부근에서 포화해 값을 더 올려도 결과가 bit-identical이다.
      ② 값을 올리면 최대 곡률이 오히려 **커진다** (0.0731 -> 0.0880 1/m).
      최소 knot 개수로 붕괴한 적합의 2차 미분이 원본보다 크기 때문이다.
      하위 호환을 위해 남겨 두지만 스윕 축으로 쓰지 않는다.

    ``knot_spacing_m``이 주어지면 ``smoothing``은 무시한다.
    """
    if x.size < 4:
        return _finite_difference_geometry(x, y, s)

    use_knots = knot_spacing_m is not None and float(knot_spacing_m) > 0.0
    if closed and np.hypot(x[0] - x[-1], y[0] - y[-1]) <= 1e-7 and not use_knots \
            and smoothing <= 0.0:
        sx = CubicSpline(s, x, bc_type="periodic")
        sy = CubicSpline(s, y, bc_type="periodic")
    elif use_knots:
        order = min(3, x.size - 1)
        knots = _interior_knots(s, float(knot_spacing_m), order)
        if knots.size == 0:
            # knot을 놓을 여유가 없다 — 최소 제곱 평활 spline으로 떨어진다.
            sx = UnivariateSpline(s, x, k=order, s=None)
            sy = UnivariateSpline(s, y, k=order, s=None)
        else:
            try:
                sx = LSQUnivariateSpline(s, x, knots, k=order)
                sy = LSQUnivariateSpline(s, y, knots, k=order)
            except ValueError:
                # Schoenberg-Whitney 조건이 그래도 깨지는 경우가 있다 —
                # 호장이 거의 겹치는 표본이 몰려 있을 때다. 조용히 틀린 곡률을
                # 내놓는 대신 평활 spline으로 떨어진다.
                sx = UnivariateSpline(s, x, k=order, s=None)
                sy = UnivariateSpline(s, y, k=order, s=None)
    else:
        order = min(3, x.size - 1)
        sx = UnivariateSpline(s, x, k=order, s=max(float(smoothing), 0.0))
        sy = UnivariateSpline(s, y, k=order, s=max(float(smoothing), 0.0))
    dx, dy = sx.derivative(1)(s), sy.derivative(1)(s)
    ddx, ddy = sx.derivative(2)(s), sy.derivative(2)(s)
    yaw_unwrapped = np.unwrap(np.arctan2(dy, dx))
    denom = np.maximum((dx * dx + dy * dy) ** 1.5, 1e-12)
    curvature = (dx * ddy - dy * ddx) / denom
    return yaw_unwrapped, curvature


def _savgol_geometry(
    x: np.ndarray,
    y: np.ndarray,
    s: np.ndarray,
    *,
    window_length: int,
    polynomial_order: int,
    window_length_m: Optional[float] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Savitzky-Golay로 좌표를 평활한 뒤 유한차분으로 heading과 곡률을 구한다.

    슬라이스 폭을 지정하는 방법이 두 가지다.

    - ``window_length_m`` (권장): **미터 단위** 물리 폭이다. 표본 간격 중앙값으로
      표본 개수로 환산한다.
    - ``window_length`` (``savgol_window``, 비권장): **표본 개수** 단위다.
      물리 폭이 재샘플링하는 간격과 confounding(교락) 관계에 있다.
      재샘플 축과 같이 스윕하면 두 효과가 커플링되어 어느 쪽이 원인인지
      파악·분석이 어렵게 된다
      (EXPERIMENT_LOG B-07a ⑥ — 창 9개가 재샘플 간격 1.0 / 0.5 / 0.25 m에서
      각각 9.00 / 4.50 / 2.25 m가 된다).

    ``window_length_m``이 주어지면 ``window_length``는 무시한다.
    표본 간격이 불균일하면 중앙값 환산이 국소적으로 틀리므로,
    미터 지정은 **균일 재샘플과 함께** 쓴다.
    """
    if x.size < 5:
        return _finite_difference_geometry(x, y, s)
    if window_length_m is not None and float(window_length_m) > 0.0:
        gaps = np.diff(np.asarray(s, dtype=float))
        spacing = float(np.median(gaps)) if gaps.size else 0.0
        if spacing <= 1e-9:
            window = int(window_length)
        else:
            window = int(round(float(window_length_m) / spacing))
    else:
        window = int(window_length)
    if window % 2 == 0:
        window += 1
    window = min(window, x.size if x.size % 2 == 1 else x.size - 1)
    window = max(window, 3)
    poly = int(np.clip(polynomial_order, 1, window - 1))
    x_smooth = savgol_filter(x, window, poly, mode="interp")
    y_smooth = savgol_filter(y, window, poly, mode="interp")
    return _finite_difference_geometry(x_smooth, y_smooth, s)


def prepare_path_profile(
    px: Sequence[float],
    py: Sequence[float],
    *,
    closed_path: bool = False,
    path_reference_point: str = "cg",
    path_revision: Any = None,
    resample_spacing: Optional[float] = None,
    curvature_method: str = "finite_difference",
    spline_smoothing: float = 0.0,
    spline_knot_spacing_m: Optional[float] = None,
    savgol_window: int = 9,
    savgol_window_m: Optional[float] = None,
    savgol_order: int = 3,
    poly_forward_len_m: float = 8.5,
    poly_min_points: int = 6,
    poly_order: int = 2,
    # 곡률을 이만큼 **앞에서** 읽는다 [m]. `e_y`·`e_ψ` 는 건드리지 않고
    # **곡률 채널만** 당긴다. 지연 보상이 목적이다 (MPC 의 preview 개념).
    #
    # **기본 0 — 이 차량 모델에 조향 액추에이터 지연이 없기 때문이다.**
    # 실차는 모터가 핸들을 돌리고 그 조작이 링크·기어를 타고 전륜에 가는 동안
    # 기구학·모터 추종 지연이 붙는데, MPC 로 보상하기 어려워 preview 로 잡는다.
    # 여기서는 명령한 `δ` 가 그 스텝에 즉시 전륜에 반영된다 —
    # **보상할 지연이 없는데 미리 꺾으면 순수 과잉 선행이다** (FP-12d).
    curvature_preview_m: float = 0.0,
) -> PathProfile:
    """Prepare heading, curvature and arc length once per planner path update.

    ``curvature_method`` — **4종 모두 사용할 수 있다.** 아래는 **구현 난이도 순**이고
    첫 항목이 baseline 이다. **성능 순위가 아니다** — 성능은 제어기·시나리오마다 갈린다
    (B-07o · D-78).

    1. ``"finite_difference"`` (**baseline**): 가장 싸고 가장 쉽다. 매 주기 새 지역
       경로가 오고 캐시가 없을 때 쓴다. 평활이 없어 표본 간격이 좁을수록 잡음이 커진다.
    2. ``"savgol"``: 미분 전에 좌표를 저비용으로 평활한다.
       ``savgol_window_m`` (창 물리 폭 [m]) · ``savgol_order`` 로 조절한다.
    3. ``"local_poly"``: 차량 좌표계 전방 구간을 **다항식으로 적합(fitting)** 한다.
       ``poly_forward_len_m`` [m] · ``poly_order`` (2–5) · ``poly_min_points``.
    4. ``"spline"``: 미분이 매끄럽다. 경로 발행 시점에 한 번 호출하고 결과를
       재사용하는 구조에 맞다. ``spline_knot_spacing_m`` (knot 간격 [m]) 로 조절한다.

    **이 트랙(racetrack-v0)에서의 주의** — 차선이 직선과 원호로만 이루어져 참 곡률이
    계단 함수다. 원호는 곡률이 일정한데 포물선의 곡률은 위치에 따라 변하므로
    ``local_poly`` 는 **모델 불일치**를 갖는다. 이기는 구간 길이가 존재하지 않았고
    표본의 9.68 % 가 참 곡률 상한을 넘었다 (A-41). 클로소이드가 있는 실제 도로에서는
    전제가 달라지므로 재검토 대상이다.

    ``poly_forward_len_m`` 을 너무 짧게 주면 ``poly_min_points`` 를 못 채워
    **조용히 유한차분으로 되돌아간다.** 전방 4.0 m 에서는 표본의 1.2 % 만 실제로
    적합됐다. 스윕을 돌릴 때는 실제 적합 비율을 같이 확인한다.

    .. note::
       이전 판 docstring 에 「유한차분보다 2.6–9.3배 정확하다 (B-07f ⑤)」고 적혀
       있었다. **철회했다** — 유한차분과 2차 적합의 채점 구간이 달라서 나온 수치였다
       (유한차분만 절점 부근을 포함해 채점). 같은 구간으로 다시 재니 순위가 뒤집혔다.

    평활 강도는 **미터 단위 인자**로 지정한다 (07-0 배선 수정, EXPERIMENT_LOG B-07a).

    - ``spline_knot_spacing_m``: spline 내부 knot 간격 [m]. ``spline_smoothing``을 대체한다.
    - ``savgol_window_m``: savgol 창 물리 폭 [m]. ``savgol_window``(표본 개수)를 대체한다.

    구 인자(``spline_smoothing`` · ``savgol_window``)는 하위 호환으로 남겨 두었다.
    미터 인자가 주어지면 구 인자는 무시한다. 구 인자의 결함은 각 helper의 docstring
    참조 — ``spline_smoothing``은 포화하고 효과 방향이 반대이며, ``savgol_window``는
    물리 폭이 재샘플 간격에 종속이다.
    """
    x, y = _as_path_arrays(px, py)
    closed = bool(closed_path)
    if closed and np.hypot(x[0] - x[-1], y[0] - y[-1]) > 1e-7:
        x = np.append(x, x[0])
        y = np.append(y, y[0])
    elif closed:
        # SciPy's periodic spline requires exact endpoint equality, not merely
        # equality within the geometric tolerance used above.
        x[-1] = x[0]
        y[-1] = y[0]

    if resample_spacing is not None:
        x, y = resample_path_equal_spacing(x, y, float(resample_spacing))
        if closed and np.hypot(x[0] - x[-1], y[0] - y[-1]) > 1e-7:
            x = np.append(x, x[0])
            y = np.append(y, y[0])
        elif closed:
            x[-1] = x[0]
            y[-1] = y[0]

    s = _path_s(x, y)
    if s[-1] <= 1e-9:
        raise ValueError("Path length is zero")

    method = str(curvature_method).lower()
    if method == "spline":
        yaw_unwrapped, curvature = _spline_geometry(
            x,
            y,
            s,
            closed=closed,
            smoothing=spline_smoothing,
            knot_spacing_m=spline_knot_spacing_m,
        )
    elif method == "savgol":
        yaw_unwrapped, curvature = _savgol_geometry(
            x,
            y,
            s,
            window_length=savgol_window,
            polynomial_order=savgol_order,
            window_length_m=savgol_window_m,
        )
    elif method == "local_poly":
        yaw_unwrapped, curvature = _local_poly_geometry(
            x,
            y,
            s,
            forward_len_m=poly_forward_len_m,
            min_points=poly_min_points,
            order=poly_order,
            closed=closed,
        )
    elif method == "finite_difference":
        yaw_unwrapped, curvature = _finite_difference_geometry(x, y, s)
    else:
        raise ValueError(
            "curvature_method must be 'finite_difference', 'savgol', "
            "'spline', or 'local_poly'"
        )

    yaw = np.asarray(wrap_angle(yaw_unwrapped), dtype=float)
    revision = path_revision
    if revision is None:
        revision = _path_revision_digest(x, y, closed)

    # Validate reference-point spelling now rather than during control.
    dummy_vehicle = _resolve_vehicle_parameters()
    _reference_offset(path_reference_point, dummy_vehicle)

    # **곡률만 앞에서 읽는다** (FP-12c). `e_y`·`e_ψ` 는 그대로 두고 곡률 배열만
    # `curvature_preview_m` 만큼 **당겨** 놓는다 — 각 지점에서 그만큼 앞의 곡률을
    # 읽게 되어 지연 보상이 된다 (MPC 의 preview 개념).
    #
    # **의도적 선행이라 「자차 지점 곡률 오차」로 판정하면 안 된다.** 폐루프로 본다.
    curvature = np.asarray(curvature, dtype=float)
    if float(curvature_preview_m) > 0.0 and curvature.size > 1:
        s_arr = np.asarray(s, dtype=float)
        curvature = np.interp(
            s_arr + float(curvature_preview_m), s_arr, curvature,
            left=curvature[0], right=curvature[-1])

    return PathProfile(
        x=x,
        y=y,
        s=s,
        yaw=yaw,
        yaw_unwrapped=np.asarray(yaw_unwrapped, dtype=float),
        curvature=curvature,
        closed=closed,
        reference_point=str(path_reference_point).lower(),
        revision=revision,
        curvature_method=method,
    )


def path_heading_and_curvature(
    px: Sequence[float],
    py: Sequence[float],
    *,
    curvature_method: str = "finite_difference",
    spline_smoothing: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compatibility wrapper returning per-point heading and curvature."""
    profile = prepare_path_profile(
        px,
        py,
        curvature_method=curvature_method,
        spline_smoothing=spline_smoothing,
    )
    return profile.yaw.copy(), profile.curvature.copy()


def _coerce_search_state(
    state: Optional[PathSearchState | MutableMapping[str, Any]],
) -> Optional[PathSearchState | MutableMapping[str, Any]]:
    if state is None or isinstance(state, (PathSearchState, MutableMapping)):
        return state
    raise TypeError("path_search_state must be PathSearchState, mutable mapping, or None")


def _state_get(state: Any, key: str, default: Any = None) -> Any:
    if state is None:
        return default
    if isinstance(state, PathSearchState):
        return getattr(state, key, default)
    return state.get(key, default)


def _state_set(state: Any, key: str, value: Any) -> None:
    if state is None:
        return
    if isinstance(state, PathSearchState):
        setattr(state, key, value)
    else:
        state[key] = value


def _candidate_segment_indices(
    segment_count: int,
    previous_index: Optional[int],
    *,
    closed: bool,
    search_window_back: int,
    search_window_forward: int,
) -> np.ndarray:
    if segment_count <= 0:
        return np.empty(0, dtype=int)
    if previous_index is None:
        return np.arange(segment_count, dtype=int)
    i0 = int(np.clip(previous_index, 0, segment_count - 1))
    back = max(int(search_window_back), 0)
    forward = max(int(search_window_forward), 0)
    if not closed:
        lo = max(0, i0 - back)
        hi = min(segment_count, i0 + forward + 1)
        return np.arange(lo, hi, dtype=int)
    offsets = np.arange(-back, forward + 1, dtype=int)
    # Preserve order while removing duplicates when the window exceeds one lap.
    values = ((i0 + offsets) % segment_count).tolist()
    return np.asarray(list(dict.fromkeys(values)), dtype=int)


def project_point_to_path(
    point_x: float,
    point_y: float,
    profile: PathProfile,
    *,
    path_search_state: Optional[PathSearchState | MutableMapping[str, Any]] = None,
    previous_segment_index: Optional[int] = None,
    search_window_back: int = 10,
    search_window_forward: int = 80,
    global_research_distance: float = _DEFAULT_GLOBAL_RESEARCH_DISTANCE,
    path_end_tolerance: float = 0.5,
) -> dict[str, Any]:
    """Project a point onto a polyline with local search and global fallback."""
    state = _coerce_search_state(path_search_state)
    if state is not None and _state_get(state, "path_revision") != profile.revision:
        _state_set(state, "segment_index", None)
        _state_set(state, "path_revision", profile.revision)
        _state_set(state, "path_end_reached", False)

    if previous_segment_index is None:
        previous_segment_index = _state_get(state, "segment_index")

    nseg = profile.segment_count
    candidates = _candidate_segment_indices(
        nseg,
        previous_segment_index,
        closed=profile.closed,
        search_window_back=search_window_back,
        search_window_forward=search_window_forward,
    )
    search_mode = "global" if previous_segment_index is None else "local"

    def evaluate(indices: np.ndarray) -> tuple[int, float, float, float, float]:
        ax, ay = profile.x[indices], profile.y[indices]
        dxs = profile.x[indices + 1] - ax
        dys = profile.y[indices + 1] - ay
        wx, wy = float(point_x) - ax, float(point_y) - ay
        denom = np.maximum(dxs * dxs + dys * dys, 1e-12)
        t_all = np.clip((wx * dxs + wy * dys) / denom, 0.0, 1.0)
        proj_x_all = ax + t_all * dxs
        proj_y_all = ay + t_all * dys
        dist2 = (float(point_x) - proj_x_all) ** 2 + (float(point_y) - proj_y_all) ** 2
        j = int(np.argmin(dist2))
        return (
            int(indices[j]),
            float(t_all[j]),
            float(proj_x_all[j]),
            float(proj_y_all[j]),
            float(dist2[j]),
        )

    i, t, proj_x, proj_y, dist2 = evaluate(candidates)
    threshold = max(float(global_research_distance), 0.0)
    if search_mode == "local" and np.sqrt(dist2) > threshold:
        i, t, proj_x, proj_y, dist2 = evaluate(np.arange(nseg, dtype=int))
        search_mode = "global_fallback"

    yaw_unwrapped = (1.0 - t) * profile.yaw_unwrapped[i] + t * profile.yaw_unwrapped[i + 1]
    ref_yaw = float(wrap_angle(yaw_unwrapped))
    curvature = float((1.0 - t) * profile.curvature[i] + t * profile.curvature[i + 1])
    segment_length = float(profile.s[i + 1] - profile.s[i])
    progress_s = float(profile.s[i] + t * segment_length)
    remaining_s = max(profile.total_length - progress_s, 0.0)
    path_end = bool(
        (not profile.closed)
        and (i == nseg - 1)
        and (remaining_s <= max(float(path_end_tolerance), 0.0))
    )

    _state_set(state, "segment_index", i)
    _state_set(state, "path_end_reached", path_end)

    return {
        "segment_index": i,
        "nearest_index": i,
        "projection_ratio": t,
        "proj_x": proj_x,
        "proj_y": proj_y,
        "distance": float(np.sqrt(dist2)),
        "path_yaw": ref_yaw,
        "curvature": curvature,
        "progress_s": progress_s,
        "remaining_s": remaining_s,
        "path_end_reached": path_end,
        "search_mode": search_mode,
    }


def compute_path_tracking_errors(
    x: float,
    y: float,
    yaw: float,
    px: Optional[Sequence[float]] = None,
    py: Optional[Sequence[float]] = None,
    *,
    path_profile: Optional[PathProfile] = None,
    vehicle: Optional[VehicleParameters | ResolvedVehicleParameters] = None,
    internal_reference_point: str = "cg",
    path_reference_point: str = "cg",
    closed_path: bool = False,
    path_search_state: Optional[PathSearchState | MutableMapping[str, Any]] = None,
    previous_segment_index: Optional[int] = None,
    search_window_back: int = 10,
    search_window_forward: int = 80,
    global_research_distance: float = _DEFAULT_GLOBAL_RESEARCH_DISTANCE,
    path_end_tolerance: float = 0.5,
    curvature_method: str = "finite_difference",
    spline_smoothing: float = 0.0,
    **vehicle_kwargs: Any,
) -> dict[str, Any]:
    """Return internal and evaluation errors from one common path projection.

    The path is projected using the *actual point corresponding to the supplied
    path reference*.  Cross-track errors for CG/front/rear are then evaluated
    at the same path station without shifting the complete path array.
    """
    v = _resolve_vehicle_parameters(vehicle, **vehicle_kwargs)
    if path_profile is None:
        if px is None or py is None:
            raise ValueError("px/py or path_profile must be supplied")
        profile = prepare_path_profile(
            px,
            py,
            closed_path=closed_path,
            path_reference_point=path_reference_point,
            curvature_method=curvature_method,
            spline_smoothing=spline_smoothing,
        )
    else:
        profile = path_profile

    path_offset = _reference_offset(profile.reference_point, v)
    c, s = float(np.cos(yaw)), float(np.sin(yaw))
    query_x = float(x + path_offset * c)
    query_y = float(y + path_offset * s)
    projection = project_point_to_path(
        query_x,
        query_y,
        profile,
        path_search_state=path_search_state,
        previous_segment_index=previous_segment_index,
        search_window_back=search_window_back,
        search_window_forward=search_window_forward,
        global_research_distance=global_research_distance,
        path_end_tolerance=path_end_tolerance,
    )
    ref_yaw = float(projection["path_yaw"])
    tangent = np.array([np.cos(ref_yaw), np.sin(ref_yaw)], dtype=float)
    normal = np.array([-np.sin(ref_yaw), np.cos(ref_yaw)], dtype=float)
    base_projection = np.array([projection["proj_x"], projection["proj_y"]], dtype=float)

    def error_at(reference_name: str) -> tuple[float, float, float, float]:
        control_offset = _reference_offset(reference_name, v)
        current = np.array([x + control_offset * c, y + control_offset * s], dtype=float)
        desired = base_projection + (control_offset - path_offset) * tangent
        e_y = float(normal @ (current - desired))
        return e_y, float(current[0]), float(current[1]), float(np.hypot(*(current - desired)))

    e_cg, cg_x, cg_y, cg_distance = error_at("cg")
    e_front, front_x, front_y, front_distance = error_at("front_axle")
    e_rear, rear_x, rear_y, rear_distance = error_at("rear_axle")
    internal_key = str(internal_reference_point).lower()
    internal_error = {
        "cg": e_cg,
        "center_of_gravity": e_cg,
        "front_axle": e_front,
        "front": e_front,
        "rear_axle": e_rear,
        "rear": e_rear,
    }.get(internal_key)
    if internal_error is None:
        raise ValueError("internal_reference_point must be 'cg', 'front_axle', or 'rear_axle'")

    e_psi = float(wrap_angle(float(yaw) - ref_yaw))
    result = dict(projection)
    result.update(
        {
            "cross_track_error": float(internal_error),  # compatibility alias
            "internal_cross_track_error": float(internal_error),
            "internal_reference_point": internal_key,
            "evaluation_cross_track_error_cg": e_cg,
            "evaluation_cross_track_error_front_axle": e_front,
            "evaluation_cross_track_error_rear_axle": e_rear,
            "evaluation_distance_cg": cg_distance,
            "evaluation_distance_front_axle": front_distance,
            "evaluation_distance_rear_axle": rear_distance,
            "heading_error": e_psi,
            "control_point_cg": (cg_x, cg_y),
            "control_point_front_axle": (front_x, front_y),
            "control_point_rear_axle": (rear_x, rear_y),
            "path_reference_point": profile.reference_point,
        }
    )
    return result


def apply_steering_limits(
    steering_raw: float,
    *,
    max_steer: float,
    previous_steer: Optional[float] = None,
    steering_rate_limit: Optional[float] = None,
    control_dt: Optional[float] = None,
) -> tuple[float, dict[str, Any]]:
    """Apply angle saturation first, then a symmetric slew-rate limit.

    This order lets the command move *away* from a saturated limit immediately
    when the target reverses, while preventing a rate limiter from integrating
    or latching an already saturated target.
    """
    limit = abs(float(max_steer))
    target = float(np.clip(float(steering_raw), -limit, limit))
    amplitude_limited = not np.isclose(target, steering_raw)
    command = target
    rate_limited = False

    previous_is_finite = previous_steer is not None and np.isfinite(previous_steer)
    rate_is_active = (
        steering_rate_limit is not None
        and np.isfinite(steering_rate_limit)
        and float(steering_rate_limit) > 0.0
        and control_dt is not None
        and np.isfinite(control_dt)
        and float(control_dt) > 0.0
        and previous_is_finite
    )
    if rate_is_active:
        previous = float(previous_steer)
        maximum_step = abs(float(steering_rate_limit)) * float(control_dt)
        increment = float(np.clip(target - previous, -maximum_step, maximum_step))
        command = previous + increment
        rate_limited = not np.isclose(command, target)

    # Final safety clipping handles an invalid/out-of-range previous actuator
    # state without changing the normal saturation -> rate-limit ordering.
    command = float(np.clip(command, -limit, limit))
    return command, {
        "steering_raw": float(steering_raw),
        "steering_angle_limited_target": target,
        "steering_command": command,
        "amplitude_limited": bool(amplitude_limited),
        "rate_limited": bool(rate_limited),
        "previous_steer_valid": bool(previous_is_finite),
    }


# ---------------------------------------------------------------------------
# Pure Pursuit target selection
# ---------------------------------------------------------------------------


# 기준점 이동 시 좌표를 **차량 heading** 방향으로 옮길지 여부.
#
# True  = 운동학적으로 맞는 위치. CG 가 반경 R 을 따르면 후륜 축은 sqrt(R^2 - l_r^2).
# False = 원 기준점의 접선 방향으로 옮긴다 (구 동작). 곡률만 해석식으로 바꾼다.
#
# **07-2 뒤에 재판정했고 False 를 유지한다** (2026-07-31, B-07p).
#
# 이 플래그가 실제로 작동하는 제어기는 **`rear_axle_pure_pursuit` 하나**다.
# Stanley · LQR · Lateral MPC 는 CG 기준이라 `_shift_path_reference` 를 아예
# 호출하지 않는다 (`slice_origin` 과 `path_reference_point` 는 다른 손잡이다).
#
# PP 에서 True 는 **추종을 좋게 하고 안전을 나쁘게 한다** —
#   single  cte 0.17783 → 0.11063 인데 clearance 3.6587 → 2.6774 m, 완주 상실
#   double  같은 방향, 완주 상실
#   blocked cte 0.05609 → 0.24560 (4.4배)
# 완주 관문을 잃으므로 채택하지 않는다.
_KINEMATIC_REFERENCE_POSITIONS = False


def _curvature_to_rear_axle(curvature: np.ndarray, offset_from_rear: float) -> np.ndarray:
    """후륜 축에서 heading 방향 `offset_from_rear` 만큼 앞에 있는 점의 곡률 → 후륜 축 곡률.

    자전거 운동학에서 heading은 **후륜 축 경로의 접선**이다. 후륜 축 경로 곡률을 ``k_r``,
    후륜 축에서 heading 방향으로 ``a`` 만큼 앞의 점이 그리는 곡률을 ``k_a`` 라 하면
    정상상태에서

        k_a = k_r / sqrt(1 + a^2 k_r^2)

    이고, 역변환은

        k_r = k_a / sqrt(1 - a^2 k_a^2)      (|a * k_a| < 1)

    이다.

    ``|a * k_a| >= 1`` 은 곡률 반경이 ``a`` 보다 작다는 뜻이고, 그런 점은 후륜 축 경로를
    그릴 수 없다 — **입력이 물리적으로 불가능한 값**이라는 신호다. 참 곡률 상한은
    0.0667 1/m (R = 15 m) 이고 ``a`` 는 최대 2.5 m 이므로 정상 입력에서는
    ``|a * k_a|`` 가 0.167 을 넘지 않는다.

    그래서 **입력 곡률을 운동학적 한계로 먼저 묶는다.** 이렇게 하지 않으면 깨진
    reference 에서 분모가 0 에 붙어 곡률을 임의로 크게 만든다 — 실측에서 CG 곡률
    3.1818 1/m (``a*k`` = 7.95) 이 후륜 축 3181.8 1/m 로 1000배 증폭됐다
    (EXPERIMENT_LOG B-07c). 묶어도 깨진 입력은 깨진 출력을 낸다. 다만 **유한하게**
    낸다. 깨진 곡률의 근본 처방은 07-2(reference 정제·재생성)다.
    """
    a = float(offset_from_rear)
    k = np.asarray(curvature, dtype=float)
    if abs(a) < 1e-12:
        return k.copy()
    # 운동학적 한계 |a*k| < 1 로 입력을 묶는다. 0.95 는 분모가 0.312 이하로
    # 내려가지 않게 하는 여유값이다 (증폭 상한 약 3.2배).
    limit = 0.95 / abs(a)
    k_clamped = np.clip(k, -limit, limit)
    denom_sq = 1.0 - (a * k_clamped) ** 2
    return k_clamped / np.sqrt(denom_sq)


def _curvature_from_rear_axle(
    curvature_rear: np.ndarray, offset_from_rear: float
) -> np.ndarray:
    """후륜 축 곡률 → 후륜 축에서 heading 방향 `offset_from_rear` 앞의 점의 곡률."""
    a = float(offset_from_rear)
    k = np.asarray(curvature_rear, dtype=float)
    if abs(a) < 1e-12:
        return k.copy()
    return k / np.sqrt(1.0 + (a * k) ** 2)


def _shift_path_reference(
    profile: PathProfile,
    *,
    target_reference_point: str,
    vehicle: ResolvedVehicleParameters,
) -> PathProfile:
    """기준점(reference point)을 옮긴 경로 profile을 만든다.

    **폴리라인을 옮긴 뒤 재미분하지 않는다.** 곡률과 heading을 해석적으로 변환한다
    (07-0 배선 수정 4번, [`DECISION_LOG.md`] D-68 · EXPERIMENT_LOG B-07b·B-07c).

    예전 구현은 좌표를 CG 경로의 **접선 방향**으로 옮긴 뒤
    ``curvature_method="finite_difference"`` 로 곡률을 다시 구했다. 결함이 세 가지였다.

    1. **방향이 반대다.** CG가 반경 R 원을 따르면 후륜 축 참 반경은 ``sqrt(R^2 - l_r^2)``
       인데 접선 이동은 ``sqrt(R^2 + l_r^2)`` 를 준다. R = 15 m 에서 참값 14.7902 m
       대신 15.2069 m — 곡률이 CG보다 작아진다 (참값은 커야 한다).
    2. **`dk/ds` 를 증폭한다.** 접선 이동 곡선의 곡률이 원 곡률의 미분에 의존하므로
       참 곡률 계단에서 발산한다. 균일 재샘플을 촘촘히 하면 더 심해진다.
    3. **폴리라인이 접힌다.** 반전이 있는 구간에서 이동 후 접힘이 남고, 그 위의
       유한차분이 곡률을 참 상한의 871.7배까지 만든다.

    해석 변환은 세 결함을 한꺼번에 없앤다. heading은 후륜 축 경로의 접선이므로 순서는

    1. 원 기준점의 접선 방향(``profile.yaw``)에서 **차량 heading** 을 복원한다.
       원 기준점이 후륜 축에서 ``a_s`` 앞에 있으면 그 점의 진행방향은 heading보다
       ``atan(a_s * k_r)`` 만큼 앞선다.
    2. heading 방향으로 좌표를 옮긴다 (접선이 아니라 **heading** 이다).
    3. 곡률은 해석식으로 변환한다.
    """
    source_offset = _reference_offset(profile.reference_point, vehicle)
    target_offset = _reference_offset(target_reference_point, vehicle)
    if abs(target_offset - source_offset) < 1e-12:
        return profile

    # 후륜 축을 기준으로 한 offset. `_reference_offset` 은 CG 기준이므로 l_r 을 더한다.
    a_src = source_offset + vehicle.lr
    a_dst = target_offset + vehicle.lr

    source_curvature = np.asarray(profile.curvature, dtype=float)
    curvature_rear = _curvature_to_rear_axle(source_curvature, a_src)
    target_curvature = _curvature_from_rear_axle(curvature_rear, a_dst)

    # 원 기준점의 진행방향은 heading 보다 atan(a_src * k_r) 앞선다.
    source_yaw_unwrapped = np.asarray(profile.yaw_unwrapped, dtype=float)
    heading_unwrapped = source_yaw_unwrapped - np.arctan(a_src * curvature_rear)
    # 목표점의 진행방향도 같은 관계로 되돌린다.
    target_yaw_unwrapped = heading_unwrapped + np.arctan(a_dst * curvature_rear)

    shift = a_dst - a_src
    if _KINEMATIC_REFERENCE_POSITIONS:
        # 운동학적으로 맞는 위치 — heading 방향으로 옮긴다.
        shift_direction = np.asarray(wrap_angle(heading_unwrapped), dtype=float)
    else:
        # **07-2 까지의 잠정 동작.** 원 기준점의 접선 방향으로 옮긴다 (구 동작).
        #
        # 운동학적으로는 heading 방향이 맞다. 그런데 지금 플래너 경로의 곡률이
        # 최대 3–8 1/m (참 상한 0.0667 의 50–120배) 까지 튀고, heading 보정
        # `atan(a_src * k_r)` 이 그 곡률에 비례해 **이동 방향**을 최대 72도까지 돌린다.
        # 2.5 m 이동에서 방향이 72도 틀리면 위치가 약 2.9 m 어긋난다.
        #
        # 실측 (rev11 · single · 플래너 in the loop · Pure Pursuit · 완주 346.4 m):
        #   구 접선 위치          cte_rms 0.0487 m · peak 0.8478 m · 완주
        #   heading 위치 (무제한)  cte_rms 0.3450 m · peak 1.8568 m · **214.3 m 이탈**
        #   heading 위치 (κ 상한 0.0667) cte_rms 0.1846 m · peak 2.5296 m · 완주
        #   해석 κ + 구 접선 위치   cte_rms 0.0487 m · peak 0.8478 m · 완주 (**baseline과 bit-identical**)
        #
        # 곡률만 해석식으로 바꾸면 폐루프가 baseline과 bit-identical 하다 — 후륜 축 κ 가
        # 조향 명령까지 도달하지 않기 때문이다 (EXPERIMENT_LOG B-07c). 그래서
        # **곡률은 지금 고치고, 위치는 07-2 가 reference 를 정제한 뒤에 켠다.**
        shift_direction = np.asarray(profile.yaw, dtype=float)
    x = np.asarray(profile.x, dtype=float) + shift * np.cos(shift_direction)
    y = np.asarray(profile.y, dtype=float) + shift * np.sin(shift_direction)

    return PathProfile(
        x=x,
        y=y,
        s=_path_s(x, y),
        yaw=np.asarray(wrap_angle(target_yaw_unwrapped), dtype=float),
        yaw_unwrapped=target_yaw_unwrapped,
        curvature=target_curvature,
        closed=profile.closed,
        reference_point=str(target_reference_point).lower(),
        revision=(profile.revision, target_reference_point),
        curvature_method=f"{profile.curvature_method}+analytic_reference_shift",
    )


def _interpolate_path_at_s(profile: PathProfile, target_s: float) -> dict[str, Any]:
    if profile.closed:
        target_s = float(target_s % max(profile.total_length, 1e-12))
    else:
        target_s = float(np.clip(target_s, 0.0, profile.total_length))
    i = int(np.searchsorted(profile.s, target_s, side="right") - 1)
    i = int(np.clip(i, 0, profile.segment_count - 1))
    ds = max(float(profile.s[i + 1] - profile.s[i]), 1e-12)
    t = float(np.clip((target_s - profile.s[i]) / ds, 0.0, 1.0))
    return {
        "target_x": float((1.0 - t) * profile.x[i] + t * profile.x[i + 1]),
        "target_y": float((1.0 - t) * profile.y[i] + t * profile.y[i + 1]),
        "segment": (i, i + 1),
        "projection_ratio": t,
        "target_progress_s": target_s,
        "method_used": "arc_length_fallback",
    }


def _path_end_extension_target(
    profile: PathProfile,
    center_x: float,
    center_y: float,
    radius: float,
    nearest_projection: dict[str, Any],
) -> dict[str, Any]:
    """전방 주시 원이 경로와 만나지 못할 때의 목표점.

    원 교차가 실패하는 주된 이유는 **경로가 전방 주시 거리보다 짧다**는 것이다.
    플래너가 새 경로를 못 내는 동안 자차가 보유 경로를 다 써 버리면 그렇게 된다.

    끝점으로 포화시키면 안 된다 — 자차가 그 점을 지나는 순간 목표점이 **뒤로**
    가서 `α → ±180°`, `δ_raw = atan2(2·L·sin α, D) → ±90°` 로 발산한다.
    그래서 **마지막 구간 방향으로 경로를 연장해** 목표점을 항상 앞쪽
    `radius` 거리에 둔다. 연장 구간에서는 마지막 계획 방향을 그대로 유지한다.
    """
    progress = float(nearest_projection["progress_s"])
    total = profile.total_length
    if profile.closed or profile.x.size < 2 or progress + radius <= total:
        return _interpolate_path_at_s(profile, progress + radius)

    end_x, end_y = float(profile.x[-1]), float(profile.y[-1])
    dx = end_x - float(profile.x[-2])
    dy = end_y - float(profile.y[-2])
    norm = float(np.hypot(dx, dy))
    if norm <= 1e-9:
        return _interpolate_path_at_s(profile, progress + radius)
    ux, uy = dx / norm, dy / norm

    # 자차가 끝점을 이미 지났으면 그만큼 더 나간다. 경로 위에 있으면 0 이다.
    overshoot = max((center_x - end_x) * ux + (center_y - end_y) * uy, 0.0)
    extension = radius - (total - progress) + overshoot
    if extension <= 0.0:
        return _interpolate_path_at_s(profile, progress + radius)
    return {
        "target_x": end_x + ux * extension,
        "target_y": end_y + uy * extension,
        "segment": (profile.segment_count - 1, profile.segment_count),
        "projection_ratio": 1.0,
        "target_progress_s": total + extension,
        "path_extension_m": extension,
        "method_used": "end_extension",
    }


def _forward_segment_order(profile: PathProfile, start_index: int) -> list[int]:
    n = profile.segment_count
    start = int(np.clip(start_index, 0, n - 1))
    if profile.closed:
        return list(range(start, n)) + list(range(0, start))
    return list(range(start, n))


def _circle_intersection_target(
    center_x: float,
    center_y: float,
    radius: float,
    profile: PathProfile,
    nearest_projection: dict[str, Any],
) -> dict[str, Any]:
    start_i = int(nearest_projection["segment_index"])
    start_t = float(nearest_projection["projection_ratio"])
    center = np.array([center_x, center_y], dtype=float)
    for order_index, i in enumerate(_forward_segment_order(profile, start_i)):
        a = np.array([profile.x[i], profile.y[i]], dtype=float)
        d = np.array([profile.x[i + 1] - profile.x[i], profile.y[i + 1] - profile.y[i]], dtype=float)
        aa = float(d @ d)
        if aa <= 1e-14:
            continue
        f = a - center
        bb = 2.0 * float(f @ d)
        cc = float(f @ f - radius * radius)
        discriminant = bb * bb - 4.0 * aa * cc
        if discriminant < -1e-10:
            continue
        root = np.sqrt(max(discriminant, 0.0))
        roots = sorted(((-bb - root) / (2.0 * aa), (-bb + root) / (2.0 * aa)))
        for t in roots:
            if t < -1e-9 or t > 1.0 + 1e-9:
                continue
            t = float(np.clip(t, 0.0, 1.0))
            if order_index == 0 and t <= start_t + 1e-8:
                continue
            progress = float(profile.s[i] + t * (profile.s[i + 1] - profile.s[i]))
            return {
                "target_x": float(a[0] + t * d[0]),
                "target_y": float(a[1] + t * d[1]),
                "segment": (i, i + 1),
                "projection_ratio": t,
                "target_progress_s": progress,
                "method_used": "circle_intersection",
            }
    # 교차점이 없다 — 대부분 **경로가 전방 주시 거리보다 짧기** 때문이다.
    return _path_end_extension_target(
        profile, center_x, center_y, float(radius), nearest_projection
    )


def _preview_projection_target_adjacent(
    preview_x: float,
    preview_y: float,
    profile: PathProfile,
    nearest_projection: dict[str, Any],
    *,
    maximum_forward_segments: int = 200,
) -> dict[str, Any]:
    """Legacy preview-point target, fixed to adjacent segments and [0,1] t."""
    start_i = int(nearest_projection["segment_index"])
    start_t = float(nearest_projection["projection_ratio"])
    preview = np.array([preview_x, preview_y], dtype=float)
    best: Optional[dict[str, Any]] = None
    for order_index, i in enumerate(_forward_segment_order(profile, start_i)[:maximum_forward_segments]):
        a = np.array([profile.x[i], profile.y[i]], dtype=float)
        d = np.array([profile.x[i + 1] - profile.x[i], profile.y[i + 1] - profile.y[i]], dtype=float)
        denom = float(d @ d)
        if denom <= 1e-14:
            continue
        t = float(np.clip(((preview - a) @ d) / denom, 0.0, 1.0))
        if order_index == 0:
            t = max(t, start_t)
        target = a + t * d
        distance = float(np.linalg.norm(target - preview))
        progress = float(profile.s[i] + t * (profile.s[i + 1] - profile.s[i]))
        candidate = {
            "target_x": float(target[0]),
            "target_y": float(target[1]),
            "segment": (i, i + 1),
            "projection_ratio": t,
            "target_progress_s": progress,
            "projection_error": distance,
            "method_used": "preview_projection_adjacent",
        }
        if best is None or distance < best["projection_error"]:
            best = candidate
    if best is not None:
        return best
    fallback = _interpolate_path_at_s(
        profile, float(nearest_projection["progress_s"])
    )
    fallback["projection_error"] = float(
        np.hypot(fallback["target_x"] - preview_x, fallback["target_y"] - preview_y)
    )
    return fallback


# Compatibility function retained with corrected adjacent-segment behavior.
def preview_projection_target(
    preview_x: float,
    preview_y: float,
    path_x: Sequence[float],
    path_y: Sequence[float],
) -> dict[str, Any]:
    profile = prepare_path_profile(path_x, path_y)
    nearest = project_point_to_path(preview_x, preview_y, profile)
    target = _preview_projection_target_adjacent(
        preview_x, preview_y, profile, nearest
    )
    target.setdefault("nearest_index", int(nearest["segment_index"]))
    return target


def pure_pursuit_steer(
    x: float,
    y: float,
    yaw: float,
    px: Sequence[float],
    py: Sequence[float],
    minimum_preview: float,
    speed: float = 0.0,
    preview_ttc: Optional[float] = None,
    wheelbase: float = _DEFAULT_WHEELBASE,
    rear_axle_offset: Optional[float] = None,
    waypoint_spacing: Optional[float] = None,
    max_steer: float = np.pi / 4.0,
    target_method: str = "circle_intersection",
    path_reference_point: str = "cg",
    path_profile: Optional[PathProfile] = None,
    path_search_state: Optional[PathSearchState | MutableMapping[str, Any]] = None,
    previous_steer: Optional[float] = None,
    steering_rate_limit: Optional[float] = None,
    control_dt: Optional[float] = None,
    vehicle: Optional[VehicleParameters | ResolvedVehicleParameters] = None,
    return_diagnostics: bool = False,
    **vehicle_kwargs: Any,
):
    """Rear-axle Pure Pursuit.

    Standard mode uses the forward intersection between the rear-axle-centered
    lookahead circle and the rear-axle reference path.  The optional
    ``preview_projection`` mode preserves the user's previous implementation
    idea, but only projects onto an adjacent forward segment and clamps the
    interpolation ratio to [0, 1].
    """
    v = _resolve_vehicle_parameters(vehicle, wheelbase=wheelbase, **vehicle_kwargs)
    if rear_axle_offset is not None and not np.isclose(float(rear_axle_offset), v.lr):
        # Preserve the old argument by creating a geometry-only local vehicle.
        v = _resolve_vehicle_parameters(
            VehicleParameters(
                mass=v.mass,
                wheelbase=v.lf + float(rear_axle_offset),
                cg_to_front_axle=v.lf,
                cg_to_rear_axle=float(rear_axle_offset),
                cg_to_front_bumper=v.cg_to_front_bumper,
                cg_to_rear_bumper=max(float(rear_axle_offset), 1e-6),
                body_width=v.body_width,
                yaw_inertia=v.yaw_inertia,
                cornering_stiffness_front=v.cornering_stiffness_front,
                cornering_stiffness_rear=v.cornering_stiffness_rear,
            )
        )

    # `waypoint_spacing`은 여기서 profile을 **직접 만들 때만** 쓰인다.
    # `select_lateral_steer`를 거치면 profile이 이미 만들어져 넘어오므로 이 우변이
    # 실행되지 않는다. 그래서 예전에는 `waypoint_spacing=`을 넘겨도 조용히 버려졌다
    # (EXPERIMENT_LOG B-07a ④). 지금은 `select_lateral_steer`가 두 이름을 모두 받아
    # profile 생성 시점에 반영한다 — 여기 인자는 이 함수를 직접 호출할 때만 유효하다.
    profile = path_profile or prepare_path_profile(
        px,
        py,
        path_reference_point=path_reference_point,
        resample_spacing=waypoint_spacing,
    )
    evaluation = compute_path_tracking_errors(
        x,
        y,
        yaw,
        path_profile=profile,
        vehicle=v,
        internal_reference_point="rear_axle",
        path_search_state=path_search_state,
    )
    rear_profile = _shift_path_reference(
        profile, target_reference_point="rear_axle", vehicle=v
    )
    rear_x = float(x - v.lr * np.cos(yaw))
    rear_y = float(y - v.lr * np.sin(yaw))
    nearest_rear = project_point_to_path(
        rear_x,
        rear_y,
        rear_profile,
        previous_segment_index=int(evaluation["segment_index"]),
    )

    lookahead = float(minimum_preview)
    if preview_ttc is not None:
        lookahead += max(float(speed), 0.0) * float(preview_ttc)
    lookahead = max(lookahead, 1e-3)

    method = str(target_method).lower()
    preview_x = float(rear_x + lookahead * np.cos(yaw))
    preview_y = float(rear_y + lookahead * np.sin(yaw))
    if method in {"circle", "circle_intersection", "standard"}:
        target = _circle_intersection_target(
            rear_x, rear_y, lookahead, rear_profile, nearest_rear
        )
        preview_projection_error = np.nan
    elif method in {"preview_projection", "legacy_preview_projection"}:
        target = _preview_projection_target_adjacent(
            preview_x, preview_y, rear_profile, nearest_rear
        )
        preview_projection_error = float(target.get("projection_error", np.nan))
    else:
        raise ValueError("target_method must be 'circle_intersection' or 'preview_projection'")

    dx = float(target["target_x"] - rear_x)
    dy = float(target["target_y"] - rear_y)
    target_distance = max(float(np.hypot(dx, dy)), 1e-3)
    alpha = float(wrap_angle(np.arctan2(dy, dx) - yaw))
    steering_raw = float(
        np.arctan2(2.0 * v.wheelbase * np.sin(alpha), target_distance)
    )
    steering, limit_info = apply_steering_limits(
        steering_raw,
        max_steer=max_steer,
        previous_steer=previous_steer,
        steering_rate_limit=steering_rate_limit,
        control_dt=control_dt,
    )

    diagnostics = dict(evaluation)
    diagnostics.update(
        {
            "lookahead": lookahead,
            "target_distance": target_distance,
            "alpha": alpha,
            "preview_x": preview_x,
            "preview_y": preview_y,
            "target_x": target["target_x"],
            "target_y": target["target_y"],
            "target_segment": target["segment"],
            "target_method_requested": method,
            "target_method_used": target["method_used"],
            "preview_projection_error": preview_projection_error,
            **limit_info,
        }
    )
    return (steering, diagnostics) if return_diagnostics else steering


# ---------------------------------------------------------------------------
# Stanley
# ---------------------------------------------------------------------------


def dynamic_bicycle_steady_state(
    speed: float,
    curvature: float,
    *,
    vehicle: Optional[VehicleParameters | ResolvedVehicleParameters] = None,
    model_min_speed: float = _DEFAULT_MODEL_MIN_SPEED,
    **vehicle_kwargs: Any,
) -> dict[str, float]:
    """Constant-speed/constant-curvature equilibrium of the linear bicycle model.

    The public controller interface supplies ``v_x`` and body-frame ``v_y``.
    ``beta`` is an internal model state, not an external controller input.  For
    the state ``[beta, gamma, e_psi, e_y]``, exact steady path following under
    the small-angle linear model requires

    ``gamma_ss = v_x*kappa`` and ``e_psi_ss = -beta_ss``

    so that ``e_y_dot ~= v_x*(beta + e_psi) = 0``.  The returned steering value
    is the physical steady-state feedforward input ``delta_ss``.
    """
    p = _resolve_vehicle_parameters(vehicle, **vehicle_kwargs)
    model_longitudinal_speed = max(abs(float(speed)), float(model_min_speed))
    curvature = float(curvature)
    cf = p.cornering_stiffness_front
    cr = p.cornering_stiffness_rear
    wheelbase = p.wheelbase

    sideslip_angle_steady_state = curvature * (
        p.lr
        - p.lf * p.mass * model_longitudinal_speed**2 / (cr * wheelbase)
    )
    yaw_rate_steady_state = model_longitudinal_speed * curvature
    heading_error_steady_state = -sideslip_angle_steady_state
    cross_track_error_steady_state = 0.0
    steering_feedforward = curvature * (
        wheelbase
        + p.mass
        * model_longitudinal_speed**2
        / wheelbase
        * (p.lr / cf - p.lf / cr)
    )

    return {
        "model_longitudinal_speed": float(model_longitudinal_speed),
        "sideslip_angle_steady_state": float(sideslip_angle_steady_state),
        "yaw_rate_steady_state": float(yaw_rate_steady_state),
        "heading_error_steady_state": float(heading_error_steady_state),
        "cross_track_error_steady_state": float(cross_track_error_steady_state),
        "steering_feedforward": float(steering_feedforward),
    }


def dynamic_bicycle_curvature_reference(
    speed: float,
    curvature: float,
    *,
    vehicle: Optional[VehicleParameters | ResolvedVehicleParameters] = None,
    model_min_speed: float = _DEFAULT_MODEL_MIN_SPEED,
    **vehicle_kwargs: Any,
) -> dict[str, float]:
    """Compatibility wrapper for the former steady-state helper name.

    New code should call :func:`dynamic_bicycle_steady_state`.  Legacy keys are
    retained here only so existing external scripts do not fail abruptly.
    Internal controller code uses the explicit ``*_steady_state`` names.
    """
    steady_state = dynamic_bicycle_steady_state(
        speed,
        curvature,
        vehicle=vehicle,
        model_min_speed=model_min_speed,
        **vehicle_kwargs,
    )
    return {
        **steady_state,
        "model_speed": steady_state["model_longitudinal_speed"],
        "beta_ref": steady_state["sideslip_angle_steady_state"],
        "gamma_ref": steady_state["yaw_rate_steady_state"],
        "e_psi_ref": steady_state["heading_error_steady_state"],
        "e_y_ref": steady_state["cross_track_error_steady_state"],
        "delta_feedforward": steady_state["steering_feedforward"],
    }


def stanley_steer(
    x: float,
    y: float,
    yaw: float,
    px: Sequence[float],
    py: Sequence[float],
    speed: float = 0.0,
    k: float = 0.5,
    soft_speed: Optional[float] = None,
    min_speed: float = _DEFAULT_STANLEY_MIN_SPEED,
    wheelbase: float = _DEFAULT_WHEELBASE,
    max_steer: float = np.pi / 4.0,
    feedforward_curvature: bool = False,
    feedforward_model: str = "kinematic",
    feedforward_gain: float = 1.0,
    path_reference_point: str = "cg",
    path_profile: Optional[PathProfile] = None,
    path_search_state: Optional[PathSearchState | MutableMapping[str, Any]] = None,
    previous_steer: Optional[float] = None,
    steering_rate_limit: Optional[float] = None,
    control_dt: Optional[float] = None,
    vehicle: Optional[VehicleParameters | ResolvedVehicleParameters] = None,
    return_diagnostics: bool = False,
    **vehicle_kwargs: Any,
):
    """Front-axle Stanley controller with an explicit low-speed denominator.

    Classic Stanley projects the *front axle* onto the reference polyline and
    uses that station for both cross-track and heading error.  When the path is
    a CG locus in world coordinates (``path_reference_point='cg'``), projecting
    the CG and then evaluating the front axle at the same station is *not*
    equivalent on curved paths and was found to crash on FOT ``double`` while
    the direct front-axle projection completes the lap.

    Curvature feedforward is optional via ``feedforward_curvature`` (default
    ``False``).  When enabled, ``u = u_fb + gain * atan(L * kappa)`` (kinematic)
    or the dynamic-bicycle steady-state term.
    """
    p = _resolve_vehicle_parameters(vehicle, wheelbase=wheelbase, **vehicle_kwargs)
    profile = path_profile or prepare_path_profile(
        px, py, path_reference_point=path_reference_point
    )
    # Direct front-axle projection onto the world polyline (Thrun/Stanley).
    # Do not project CG then transfer the station — that mismatches classic
    # Stanley on curved FOT paths and corrupted path_search_state.
    c, s = float(np.cos(yaw)), float(np.sin(yaw))
    front_x = float(x + p.lf * c)
    front_y = float(y + p.lf * s)
    projection = project_point_to_path(
        front_x,
        front_y,
        profile,
        path_search_state=path_search_state,
    )
    ref_yaw = float(projection["path_yaw"])
    e_y = float(
        -np.sin(ref_yaw) * (front_x - projection["proj_x"])
        + np.cos(ref_yaw) * (front_y - projection["proj_y"])
    )
    e_psi = float(wrap_angle(float(yaw) - ref_yaw))
    # CG evaluation CTE: independent projection (do not touch search state).
    cg_projection = project_point_to_path(float(x), float(y), profile)
    cg_yaw = float(cg_projection["path_yaw"])
    e_cg = float(
        -np.sin(cg_yaw) * (float(x) - cg_projection["proj_x"])
        + np.cos(cg_yaw) * (float(y) - cg_projection["proj_y"])
    )
    errors = {
        **projection,
        "cross_track_error": e_y,
        "internal_cross_track_error": e_y,
        "internal_reference_point": "front_axle",
        "evaluation_cross_track_error_cg": e_cg,
        "evaluation_cross_track_error_front_axle": e_y,
        "heading_error": e_psi,
        "path_yaw": ref_yaw,
        "curvature": float(projection["curvature"]),
        "stanley_projection": "front_axle_direct",
    }

    # Requested anti-singularity rule: max(v_x, 1 km/h).  ``soft_speed`` is
    # retained only as a compatibility lower bound, not added to v_x.
    denominator_floor = max(float(min_speed), 0.0)
    if soft_speed is not None:
        denominator_floor = max(denominator_floor, float(soft_speed))
    v_denom = max(abs(float(speed)), denominator_floor, 1e-6)
    u_feedback = float(-e_psi - np.arctan2(float(k) * e_y, v_denom))

    u_feedforward = 0.0
    if feedforward_curvature:
        model = str(feedforward_model).lower()
        if model == "kinematic":
            u_feedforward = float(np.arctan(p.wheelbase * errors["curvature"]))
        elif model == "dynamic":
            u_feedforward = dynamic_bicycle_curvature_reference(
                speed,
                errors["curvature"],
                vehicle=p,
            )["delta_feedforward"]
        else:
            raise ValueError("feedforward_model must be 'kinematic' or 'dynamic'")
        u_feedforward *= float(feedforward_gain)

    steering_raw = u_feedback + u_feedforward
    steering, limit_info = apply_steering_limits(
        steering_raw,
        max_steer=max_steer,
        previous_steer=previous_steer,
        steering_rate_limit=steering_rate_limit,
        control_dt=control_dt,
    )
    diagnostics = dict(errors)
    diagnostics.update(
        {
            "lookahead": 0.0,
            "stanley_k": float(k),
            "stanley_min_speed": denominator_floor,
            "stanley_speed_denominator": v_denom,
            "u_feedback": u_feedback,
            "u_feedforward": u_feedforward,
            "stanley_feedforward": bool(feedforward_curvature),
            "feedforward_curvature": bool(feedforward_curvature),
            "feedforward_gain": float(feedforward_gain) if feedforward_curvature else 0.0,
            "feedforward_model": str(feedforward_model) if feedforward_curvature else "none",
            **limit_info,
        }
    )
    return (steering, diagnostics) if return_diagnostics else steering


# ---------------------------------------------------------------------------
# Dynamic bicycle model: state [beta, gamma, e_psi, e_y]
# ---------------------------------------------------------------------------


def bicycle_beta_gamma_ab(
    speed: float,
    *,
    vehicle: Optional[VehicleParameters | ResolvedVehicleParameters] = None,
    model_min_speed: float = _DEFAULT_MODEL_MIN_SPEED,
    **vehicle_kwargs: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Continuous A,B for state [beta, gamma] and front-wheel angle delta.

    ``cornering_stiffness_*`` on ``vehicle`` are **axle totals** (already
    include the two-tire factor).  Do not multiply by 2 again in this matrix.

    Mapping from HighwayEnv ``BicycleVehicle``:
      FRICTION_* (per tire)  →  C_axle = 2 * FRICTION_*
      nonlinear: F_y = 2*FRICTION*slip = C_axle*slip
    """
    p = _resolve_vehicle_parameters(vehicle, **vehicle_kwargs)
    vx = max(abs(float(speed)), float(model_min_speed))
    m, iz = p.mass, p.yaw_inertia
    lf, lr = p.lf, p.lr
    cf, cr = p.cornering_stiffness_front, p.cornering_stiffness_rear

    a = np.array(
        [
            [
                -(cf + cr) / (m * vx),
                (cr * lr - cf * lf) / (m * vx * vx) - 1.0,
            ],
            [
                (cr * lr - cf * lf) / iz,
                -(cf * lf * lf + cr * lr * lr) / (iz * vx),
            ],
        ],
        dtype=float,
    )
    # Axle-total B: [C_f/(m vx); C_f l_f / I_z]  (== 2*C_tire terms in HEV plant).
    b = np.array([[cf / (m * vx)], [cf * lf / iz]], dtype=float)
    return a, b


def bicycle_lateral_ab(
    speed: float,
    mass: float = _DEFAULT_MASS,
    length: float = _DEFAULT_WHEELBASE,
    width: float = _DEFAULT_BODY_WIDTH,
    friction_front: Optional[float] = None,
    friction_rear: Optional[float] = None,
    **kwargs: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Compatibility wrapper for the original function name.

    Important: the returned state is now ``[beta, gamma]``, not ``[v_y, r]``.
    The legacy ``friction_*`` values are treated as per-tire stiffnesses and
    converted to axle-total cornering stiffness inside the revised model.
    """
    legacy_kwargs = dict(kwargs)
    if friction_front is not None:
        legacy_kwargs["friction_front"] = friction_front
    if friction_rear is not None:
        legacy_kwargs["friction_rear"] = friction_rear
    return bicycle_beta_gamma_ab(
        speed,
        mass=mass,
        length=length,
        width=width,
        **legacy_kwargs,
    )


def path_error_dynamics(
    speed: float,
    kappa: float = 0.0,
    *,
    vehicle: Optional[VehicleParameters | ResolvedVehicleParameters] = None,
    model_min_speed: float = _DEFAULT_MODEL_MIN_SPEED,
    **vehicle_kwargs: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Continuous A,B,F for x=[beta,gamma,e_psi,e_y], u=delta, d=kappa."""
    del kappa  # curvature is represented by the affine F*d term
    vx = max(abs(float(speed)), float(model_min_speed))
    a_lat, b_lat = bicycle_beta_gamma_ab(
        vx,
        vehicle=vehicle,
        model_min_speed=model_min_speed,
        **vehicle_kwargs,
    )
    a = np.zeros((4, 4), dtype=float)
    a[0:2, 0:2] = a_lat
    a[2, 1] = 1.0  # e_psi_dot = gamma - v_x*kappa
    a[3, 0] = vx   # e_y_dot ~= v_x*(beta + e_psi)
    a[3, 2] = vx
    b = np.zeros((4, 1), dtype=float)
    b[0:2, 0:1] = b_lat
    f = np.array([[0.0], [0.0], [-vx], [0.0]], dtype=float)
    return a, b, f


def _zoh_abf(
    a: np.ndarray, b: np.ndarray, f: np.ndarray, dt: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact sample-and-hold discretization of ``x_dot = A x + B u + F d``.

    ``u`` and ``d`` are both held constant over the interval, so one augmented
    matrix exponential gives ``A_d``, ``B_d`` and ``F_d`` at once.  Callers must
    pass the interval that the *held* input actually spans:
    ``control_dt`` for the LQR design, ``prediction_dt`` inside an MPC horizon
    (see the ``dt`` audit table in ``PLANNING_CONTROLLER.md`` §3.3).
    """
    n, m, q = a.shape[0], b.shape[1], f.shape[1]
    augmented = np.zeros((n + m + q, n + m + q), dtype=float)
    augmented[:n, :n] = a
    augmented[:n, n : n + m] = b
    augmented[:n, n + m :] = f
    exp_augmented = expm(augmented * float(dt))
    return (
        exp_augmented[:n, :n],
        exp_augmented[:n, n : n + m],
        exp_augmented[:n, n + m :],
    )


def _lqr_cache_key(
    vehicle: ResolvedVehicleParameters,
    q_beta: float,
    q_gamma: float,
    q_epsi: float,
    q_ey: float,
    r_u: float,
    model_min_speed: float,
    extra: tuple[Any, ...],
) -> tuple[Any, ...]:
    return (
        vehicle,
        float(q_beta),
        float(q_gamma),
        float(q_epsi),
        float(q_ey),
        float(r_u),
        float(model_min_speed),
        *extra,
    )


def _validate_lqr_discretization(
    discretization: Any, control_dt: Any = ...,
) -> str:
    """Resolve the discretization name and, if given, check ``control_dt``.

    Validated at every public entry point rather than only in the solver:
    the offline gain map is built first and turns per-speed exceptions into
    "failed at every schedule speed", which hides the real cause.
    """
    key = str(discretization).strip().lower()
    if key in {"care", "cont"}:
        key = "continuous"
    if key in {"dare", "discrete"}:
        key = "zoh"
    if key not in LQR_DISCRETIZATIONS:
        raise ValueError(
            f"lqr_discretization must be one of {LQR_DISCRETIZATIONS}, "
            f"got {discretization!r}"
        )
    if key == "zoh" and control_dt is not ...:
        if control_dt is None:
            raise ValueError(
                "lqr_discretization='zoh' requires control_dt [s]. Pass the "
                "actual controller period, or use "
                "lqr_discretization='continuous'."
            )
        step = float(control_dt)
        if not np.isfinite(step) or step <= 0.0:
            raise ValueError(
                f"control_dt must be a positive finite time [s], got {control_dt!r}"
            )
    return key


def _solve_continuous_lqr_gain(
    speed: float,
    *,
    vehicle: ResolvedVehicleParameters,
    q_beta: float,
    q_gamma: float,
    q_epsi: float,
    q_ey: float,
    r_u: float,
    model_min_speed: float,
) -> np.ndarray:
    a, b, _ = path_error_dynamics(
        speed, vehicle=vehicle, model_min_speed=model_min_speed
    )
    q = np.diag([q_beta, q_gamma, q_epsi, q_ey]).astype(float)
    r = np.array([[float(r_u)]], dtype=float)
    p = solve_continuous_are(a, b, q, r)
    gain = np.linalg.solve(r, b.T @ p)
    if gain.shape != (1, 4) or not np.all(np.isfinite(gain)):
        raise np.linalg.LinAlgError("CARE produced an invalid gain")
    return np.asarray(gain, dtype=float)


def _solve_discrete_lqr_gain(
    speed: float,
    *,
    vehicle: ResolvedVehicleParameters,
    q_beta: float,
    q_gamma: float,
    q_epsi: float,
    q_ey: float,
    r_u: float,
    model_min_speed: float,
    control_dt: float,
) -> np.ndarray:
    """DARE gain for the ZOH model sampled at ``control_dt`` (04단계, H3).

    The continuous design ignores the sample-and-hold delay of the actual
    controller, so its gain is only right in the limit ``control_dt -> 0``.
    Here the plant is discretized with the interval the command is actually
    held for, then

        K = (R + B_d' P B_d)^-1 B_d' P A_d,   u_k = -K x_k

    Weights are **not** rescaled by ``control_dt``.  The discrete cost
    ``sum(x'Qx + u'Ru)`` approximates the continuous ``integral(...)dt`` up to
    the common factor ``control_dt``, and the ARE gain is invariant when ``Q``
    and ``R`` are scaled together.  So the same ``Q``/``R`` numbers stay
    comparable between the two designs.
    """
    step = float(control_dt)
    if not np.isfinite(step) or step <= 0.0:
        raise ValueError(
            "lqr_discretization='zoh' requires a positive control_dt [s]"
        )
    a, b, f = path_error_dynamics(
        speed, vehicle=vehicle, model_min_speed=model_min_speed
    )
    ad, bd, _ = _zoh_abf(a, b, f, step)
    q = np.diag([q_beta, q_gamma, q_epsi, q_ey]).astype(float)
    r = np.array([[float(r_u)]], dtype=float)
    p = solve_discrete_are(ad, bd, q, r)
    gain = np.linalg.solve(r + bd.T @ p @ bd, bd.T @ p @ ad)
    if gain.shape != (1, 4) or not np.all(np.isfinite(gain)):
        raise np.linalg.LinAlgError("DARE produced an invalid gain")
    return np.asarray(gain, dtype=float)


def _solve_lqr_gain(
    speed: float,
    *,
    vehicle: ResolvedVehicleParameters,
    q_beta: float,
    q_gamma: float,
    q_epsi: float,
    q_ey: float,
    r_u: float,
    model_min_speed: float,
    discretization: str = _DEFAULT_LQR_DISCRETIZATION,
    control_dt: Optional[float] = None,
) -> np.ndarray:
    """Dispatch the LQR gain solver. ``zoh`` needs ``control_dt``."""
    if _validate_lqr_discretization(discretization) == "continuous":
        return _solve_continuous_lqr_gain(
            speed,
            vehicle=vehicle,
            q_beta=q_beta,
            q_gamma=q_gamma,
            q_epsi=q_epsi,
            q_ey=q_ey,
            r_u=r_u,
            model_min_speed=model_min_speed,
        )
    if control_dt is None:
        raise ValueError(
            "lqr_discretization='zoh' requires control_dt [s]. Pass the actual "
            "controller period, or use lqr_discretization='continuous'."
        )
    return _solve_discrete_lqr_gain(
        speed,
        vehicle=vehicle,
        q_beta=q_beta,
        q_gamma=q_gamma,
        q_epsi=q_epsi,
        q_ey=q_ey,
        r_u=r_u,
        model_min_speed=model_min_speed,
        control_dt=control_dt,
    )


def lqr_closed_loop_poles(
    speed: float,
    gain: np.ndarray,
    *,
    control_dt: float,
    vehicle: Optional[VehicleParameters | ResolvedVehicleParameters] = None,
    model_min_speed: float = _DEFAULT_MODEL_MIN_SPEED,
    **vehicle_kwargs: Any,
) -> dict[str, Any]:
    """Discrete closed-loop poles of ``A_d - B_d K`` sampled at ``control_dt``.

    Stability of the *implemented* loop is a discrete question: the gain runs at
    ``control_dt``, so the eigenvalues that matter are those of the sampled
    system.  ``spectral_radius < 1`` means the sampled loop is stable.
    """
    p = _resolve_vehicle_parameters(vehicle, **vehicle_kwargs)
    a, b, f = path_error_dynamics(
        speed, vehicle=p, model_min_speed=model_min_speed
    )
    ad, bd, _ = _zoh_abf(a, b, f, float(control_dt))
    k = np.asarray(gain, dtype=float).reshape(1, 4)
    eigenvalues = np.linalg.eigvals(ad - bd @ k)
    radius = float(np.max(np.abs(eigenvalues)))
    return {
        "eigenvalues": eigenvalues,
        "spectral_radius": radius,
        "stable": bool(radius < 1.0),
        "control_dt": float(control_dt),
        "model_speed": max(abs(float(speed)), float(model_min_speed)),
    }


def build_lqr_speed_schedule(
    speeds: Optional[Sequence[float]] = None,
    *,
    max_speed_kph: float = _DEFAULT_LQR_MAX_SPEED_KPH,
    min_grid_speed_kph: float = _DEFAULT_LQR_MIN_GRID_SPEED_KPH,
    grid_count: int = _DEFAULT_LQR_GRID_COUNT,
    vehicle: Optional[VehicleParameters | ResolvedVehicleParameters] = None,
    q_beta: float = _DEFAULT_LQR_QR["q_beta"],
    q_gamma: float = _DEFAULT_LQR_QR["q_gamma"],
    q_vy: Optional[float] = None,
    q_r: Optional[float] = None,
    q_epsi: float = _DEFAULT_LQR_QR["q_epsi"],
    q_ey: float = _DEFAULT_LQR_QR["q_ey"],
    r_u: float = _DEFAULT_LQR_QR["r_u"],
    model_min_speed: float = _DEFAULT_MODEL_MIN_SPEED,
    lqr_discretization: str = _DEFAULT_LQR_DISCRETIZATION,
    control_dt: Optional[float] = None,
    **vehicle_kwargs: Any,
) -> dict[str, Any]:
    """Precompute LQR gains on a speed grid for interpolation.

    Default offline / fallback map uses ``grid_count`` points from
    ``min_grid_speed_kph`` to ``max_speed_kph``, both of which now sit at or
    above ``model_min_speed`` (1.0 m/s, H5).

    ``lqr_discretization='zoh'`` (default) designs against the sampled plant at
    ``control_dt``; ``'continuous'`` reproduces the legacy CARE design.
    """
    # Compatibility aliases from the original [v_y, r, e_psi, e_y] API.
    # q_vy is mapped to q_beta only to avoid breaking existing call sites; the
    # two states have different units, so the numerical weight should be retuned.
    if q_vy is not None:
        q_beta = float(q_vy)
    if q_r is not None:
        q_gamma = float(q_r)
    discretization = _validate_lqr_discretization(lqr_discretization, control_dt)
    p = _resolve_vehicle_parameters(vehicle, **vehicle_kwargs)
    if speeds is None:
        if grid_count < 2:
            raise ValueError("grid_count must be at least 2")
        if max_speed_kph < min_grid_speed_kph:
            raise ValueError("max_speed_kph must not be below min_grid_speed_kph")
        speed_grid = np.linspace(
            float(min_grid_speed_kph) * KPH_TO_MPS,
            float(max_speed_kph) * KPH_TO_MPS,
            int(grid_count),
        )
    else:
        speed_grid = np.asarray(speeds, dtype=float).reshape(-1)
        if speed_grid.size < 1 or np.any(~np.isfinite(speed_grid)):
            raise ValueError("speeds must contain finite values")
        speed_grid = np.sort(speed_grid)

    gains: list[Optional[np.ndarray]] = []
    failures: list[Optional[str]] = []
    for speed_i in speed_grid:
        try:
            gains.append(
                _solve_lqr_gain(
                    float(speed_i),
                    vehicle=p,
                    q_beta=q_beta,
                    q_gamma=q_gamma,
                    q_epsi=q_epsi,
                    q_ey=q_ey,
                    r_u=r_u,
                    model_min_speed=model_min_speed,
                    discretization=discretization,
                    control_dt=control_dt,
                )
            )
            failures.append(None)
        except Exception as exc:  # pragma: no cover - parameter dependent
            gains.append(None)
            failures.append(f"{type(exc).__name__}: {exc}")

    valid = [i for i, gain in enumerate(gains) if gain is not None]
    if not valid:
        raise RuntimeError(
            f"the LQR Riccati solve ({discretization}) failed at every "
            "schedule speed"
        )
    for i, gain in enumerate(gains):
        if gain is None:
            nearest = min(valid, key=lambda j: abs(float(speed_grid[j] - speed_grid[i])))
            gains[i] = np.asarray(gains[nearest], dtype=float).copy()

    return {
        "speeds": np.asarray(speed_grid, dtype=float),
        "speeds_kph": np.asarray(speed_grid, dtype=float) / KPH_TO_MPS,
        "gains": np.stack([np.asarray(g, dtype=float) for g in gains], axis=0),
        "failures": failures,
        "vehicle": p,
        "weights": {
            "q_beta": float(q_beta),
            "q_gamma": float(q_gamma),
            "q_epsi": float(q_epsi),
            "q_ey": float(q_ey),
            "r_u": float(r_u),
        },
        "model_min_speed": float(model_min_speed),
        "lqr_discretization": discretization,
        "control_dt": None if control_dt is None else float(control_dt),
    }


def _interpolate_lqr_gain(schedule: dict[str, Any], speed: float) -> np.ndarray:
    speeds = np.asarray(schedule["speeds"], dtype=float)
    gains = np.asarray(schedule["gains"], dtype=float)
    v = float(np.clip(abs(float(speed)), speeds[0], speeds[-1]))
    if v <= speeds[0]:
        return gains[0].copy()
    if v >= speeds[-1]:
        return gains[-1].copy()
    i = int(np.clip(np.searchsorted(speeds, v) - 1, 0, speeds.size - 2))
    alpha = (v - speeds[i]) / max(float(speeds[i + 1] - speeds[i]), 1e-12)
    return (1.0 - alpha) * gains[i] + alpha * gains[i + 1]


def lqr_normalization_limits(
    *,
    beta_max: Optional[float] = None,
    gamma_max: Optional[float] = None,
    epsi_max: Optional[float] = None,
    ey_max: Optional[float] = None,
    u_max: Optional[float] = None,
) -> dict[str, float]:
    """Return Bryson ceilings used to map simplex weights → Q,R."""
    return {
        "beta_max": float(_LQR_NORM_BETA_MAX if beta_max is None else beta_max),
        "gamma_max": float(_LQR_NORM_GAMMA_MAX if gamma_max is None else gamma_max),
        "epsi_max": float(_LQR_NORM_EPSI_MAX if epsi_max is None else epsi_max),
        "ey_max": float(_LQR_NORM_EY_MAX if ey_max is None else ey_max),
        "u_max": float(_LQR_NORM_U_MAX if u_max is None else u_max),
    }


def lqr_normalized_weights_to_qr(
    w_beta: float = 0.0,
    w_gamma: float = 0.0,
    w_epsi: float = 0.0,
    w_ey: float = 0.0,
    w_u: float = 0.0,
    *,
    beta_max: Optional[float] = None,
    gamma_max: Optional[float] = None,
    epsi_max: Optional[float] = None,
    ey_max: Optional[float] = None,
    u_max: Optional[float] = None,
    renormalize: bool = True,
) -> dict[str, float]:
    """Map simplex weights (sum→1) to CARE ``Q=diag`` / ``R`` via Bryson scaling.

    ``q_i = w_i / x_i_max^2``, ``r_u = w_u / u_max^2``.  If ``w_u`` is zero after
    renormalization, a tiny CARE floor is applied so ``R`` stays positive.
    """
    limits = lqr_normalization_limits(
        beta_max=beta_max,
        gamma_max=gamma_max,
        epsi_max=epsi_max,
        ey_max=ey_max,
        u_max=u_max,
    )
    raw = np.array(
        [float(w_beta), float(w_gamma), float(w_epsi), float(w_ey), float(w_u)],
        dtype=float,
    )
    if np.any(~np.isfinite(raw)) or np.any(raw < 0.0):
        raise ValueError("LQR simplex weights must be finite and non-negative")
    total = float(np.sum(raw))
    if total <= 0.0:
        raise ValueError("at least one LQR simplex weight must be positive")
    weights = (raw / total) if renormalize else raw
    q_beta = float(weights[0] / limits["beta_max"] ** 2)
    q_gamma = float(weights[1] / limits["gamma_max"] ** 2)
    q_epsi = float(weights[2] / limits["epsi_max"] ** 2)
    q_ey = float(weights[3] / limits["ey_max"] ** 2)
    r_u = float(weights[4] / limits["u_max"] ** 2)
    if r_u < _LQR_CARE_R_FLOOR:
        r_u = _LQR_CARE_R_FLOOR
    return {
        "w_beta": float(weights[0]),
        "w_gamma": float(weights[1]),
        "w_epsi": float(weights[2]),
        "w_ey": float(weights[3]),
        "w_u": float(weights[4]),
        "q_beta": q_beta,
        "q_gamma": q_gamma,
        "q_epsi": q_epsi,
        "q_ey": q_ey,
        "r_u": r_u,
        **limits,
    }


def _default_lqr_qr_from_normalized() -> dict[str, float]:
    """Default CARE weights: equal simplex on ey/epsi/gamma/u, beta=0."""
    return lqr_normalized_weights_to_qr(
        w_beta=0.0,
        w_gamma=1.0,
        w_epsi=1.0,
        w_ey=1.0,
        w_u=1.0,
    )


def get_lqr_offline_schedule(
    *,
    max_speed_kph: float = _DEFAULT_LQR_MAX_SPEED_KPH,
    grid_count: int = _DEFAULT_LQR_GRID_COUNT,
    min_grid_speed_kph: float = _DEFAULT_LQR_MIN_GRID_SPEED_KPH,
    vehicle: Optional[VehicleParameters | ResolvedVehicleParameters] = None,
    q_beta: float = _DEFAULT_LQR_QR["q_beta"],
    q_gamma: float = _DEFAULT_LQR_QR["q_gamma"],
    q_vy: Optional[float] = None,
    q_r: Optional[float] = None,
    q_epsi: float = _DEFAULT_LQR_QR["q_epsi"],
    q_ey: float = _DEFAULT_LQR_QR["q_ey"],
    r_u: float = _DEFAULT_LQR_QR["r_u"],
    model_min_speed: float = _DEFAULT_MODEL_MIN_SPEED,
    lqr_discretization: str = _DEFAULT_LQR_DISCRETIZATION,
    control_dt: Optional[float] = None,
    **vehicle_kwargs: Any,
) -> dict[str, Any]:
    """Build/cache the offline LQR gain map (also the online-solve fallback).

    Speed grid: ``linspace(min_grid_speed_kph, max_speed_kph, 10)`` by default.
    Outside the grid, callers clip speed and reuse the endpoint gains.

    The cache key includes ``lqr_discretization`` and ``control_dt`` — the same
    weights give a different gain map at a different control period, so the two
    designs must not share a cache entry.
    """
    if q_vy is not None:
        q_beta = float(q_vy)
    if q_r is not None:
        q_gamma = float(q_r)
    discretization = _validate_lqr_discretization(lqr_discretization, control_dt)
    p = _resolve_vehicle_parameters(vehicle, **vehicle_kwargs)
    key = _lqr_cache_key(
        p,
        q_beta,
        q_gamma,
        q_epsi,
        q_ey,
        r_u,
        model_min_speed,
        (
            "offline",
            float(max_speed_kph),
            int(grid_count),
            float(min_grid_speed_kph),
            discretization,
            None if control_dt is None else float(control_dt),
        ),
    )
    if key not in _LQR_OFFLINE_CACHE:
        _LQR_OFFLINE_CACHE[key] = build_lqr_speed_schedule(
            max_speed_kph=max_speed_kph,
            min_grid_speed_kph=min_grid_speed_kph,
            grid_count=grid_count,
            vehicle=p,
            q_beta=q_beta,
            q_gamma=q_gamma,
            q_epsi=q_epsi,
            q_ey=q_ey,
            r_u=r_u,
            model_min_speed=model_min_speed,
            lqr_discretization=discretization,
            control_dt=control_dt,
        )
    return _LQR_OFFLINE_CACHE[key]


def get_default_lqr_schedule(
    *,
    max_speed_kph: float = _DEFAULT_LQR_MAX_SPEED_KPH,
    grid_count: int = _DEFAULT_LQR_GRID_COUNT,
    min_grid_speed_kph: float = _DEFAULT_LQR_MIN_GRID_SPEED_KPH,
    vehicle: Optional[VehicleParameters | ResolvedVehicleParameters] = None,
    q_beta: float = _DEFAULT_LQR_QR["q_beta"],
    q_gamma: float = _DEFAULT_LQR_QR["q_gamma"],
    q_vy: Optional[float] = None,
    q_r: Optional[float] = None,
    q_epsi: float = _DEFAULT_LQR_QR["q_epsi"],
    q_ey: float = _DEFAULT_LQR_QR["q_ey"],
    r_u: float = _DEFAULT_LQR_QR["r_u"],
    model_min_speed: float = _DEFAULT_MODEL_MIN_SPEED,
    lqr_discretization: str = _DEFAULT_LQR_DISCRETIZATION,
    control_dt: Optional[float] = None,
    **vehicle_kwargs: Any,
) -> dict[str, Any]:
    """Compatibility alias for :func:`get_lqr_offline_schedule`."""
    return get_lqr_offline_schedule(
        max_speed_kph=max_speed_kph,
        grid_count=grid_count,
        min_grid_speed_kph=min_grid_speed_kph,
        vehicle=vehicle,
        q_beta=q_beta,
        q_gamma=q_gamma,
        q_vy=q_vy,
        q_r=q_r,
        q_epsi=q_epsi,
        q_ey=q_ey,
        r_u=r_u,
        model_min_speed=model_min_speed,
        lqr_discretization=lqr_discretization,
        control_dt=control_dt,
        **vehicle_kwargs,
    )


def get_default_lqr_fallback_schedule(
    *,
    vehicle: Optional[VehicleParameters | ResolvedVehicleParameters] = None,
    q_beta: float = _DEFAULT_LQR_QR["q_beta"],
    q_gamma: float = _DEFAULT_LQR_QR["q_gamma"],
    q_vy: Optional[float] = None,
    q_r: Optional[float] = None,
    q_epsi: float = _DEFAULT_LQR_QR["q_epsi"],
    q_ey: float = _DEFAULT_LQR_QR["q_ey"],
    r_u: float = _DEFAULT_LQR_QR["r_u"],
    model_min_speed: float = _DEFAULT_MODEL_MIN_SPEED,
    max_speed_kph: float = _DEFAULT_LQR_MAX_SPEED_KPH,
    grid_count: int = _DEFAULT_LQR_GRID_COUNT,
    min_grid_speed_kph: float = _DEFAULT_LQR_MIN_GRID_SPEED_KPH,
    lqr_discretization: str = _DEFAULT_LQR_DISCRETIZATION,
    control_dt: Optional[float] = None,
    **vehicle_kwargs: Any,
) -> dict[str, Any]:
    """Online-solve fallback = the offline speed-grid map (always precomputed)."""
    return get_lqr_offline_schedule(
        max_speed_kph=max_speed_kph,
        grid_count=grid_count,
        min_grid_speed_kph=min_grid_speed_kph,
        vehicle=vehicle,
        q_beta=q_beta,
        q_gamma=q_gamma,
        q_vy=q_vy,
        q_r=q_r,
        q_epsi=q_epsi,
        q_ey=q_ey,
        r_u=r_u,
        model_min_speed=model_min_speed,
        lqr_discretization=lqr_discretization,
        control_dt=control_dt,
        **vehicle_kwargs,
    )


def compute_lqr_gain(
    speed: float,
    q_beta: float = _DEFAULT_LQR_QR["q_beta"],
    q_gamma: float = _DEFAULT_LQR_QR["q_gamma"],
    q_epsi: float = _DEFAULT_LQR_QR["q_epsi"],
    q_ey: float = _DEFAULT_LQR_QR["q_ey"],
    r_u: float = _DEFAULT_LQR_QR["r_u"],
    *,
    q_vy: Optional[float] = None,
    q_r: Optional[float] = None,
    vehicle: Optional[VehicleParameters | ResolvedVehicleParameters] = None,
    model_min_speed: float = _DEFAULT_MODEL_MIN_SPEED,
    fallback_schedule: Optional[dict[str, Any]] = None,
    max_speed_kph: float = _DEFAULT_LQR_MAX_SPEED_KPH,
    grid_count: int = _DEFAULT_LQR_GRID_COUNT,
    min_grid_speed_kph: float = _DEFAULT_LQR_MIN_GRID_SPEED_KPH,
    lqr_discretization: str = _DEFAULT_LQR_DISCRETIZATION,
    control_dt: Optional[float] = None,
    return_info: bool = False,
    **vehicle_kwargs: Any,
):
    """Solve the LQR gain at the current speed; interpolate the map on failure."""
    if q_vy is not None:
        q_beta = float(q_vy)
    if q_r is not None:
        q_gamma = float(q_r)
    discretization = _validate_lqr_discretization(lqr_discretization, control_dt)
    p = _resolve_vehicle_parameters(vehicle, **vehicle_kwargs)
    model_speed = max(abs(float(speed)), float(model_min_speed))
    used_fallback = False
    failure_reason: Optional[str] = None
    # Offline map is mandatory: built before the online solve so a failure never
    # leaves the controller without a gain.
    schedule = fallback_schedule or get_lqr_offline_schedule(
        max_speed_kph=max_speed_kph,
        grid_count=grid_count,
        min_grid_speed_kph=min_grid_speed_kph,
        vehicle=p,
        q_beta=q_beta,
        q_gamma=q_gamma,
        q_epsi=q_epsi,
        q_ey=q_ey,
        r_u=r_u,
        model_min_speed=model_min_speed,
        lqr_discretization=discretization,
        control_dt=control_dt,
    )
    try:
        gain = _solve_lqr_gain(
            model_speed,
            vehicle=p,
            q_beta=q_beta,
            q_gamma=q_gamma,
            q_epsi=q_epsi,
            q_ey=q_ey,
            r_u=r_u,
            model_min_speed=model_min_speed,
            discretization=discretization,
            control_dt=control_dt,
        )
    except Exception as exc:  # pragma: no cover - parameter dependent
        used_fallback = True
        failure_reason = f"{type(exc).__name__}: {exc}"
        gain = _interpolate_lqr_gain(schedule, model_speed)
    info = {
        "model_speed": model_speed,
        "used_fallback_gain": used_fallback,
        "care_failure_reason": failure_reason,
        "riccati_failure_reason": failure_reason,
        "lqr_discretization": discretization,
        "lqr_design_dt": None if control_dt is None else float(control_dt),
    }
    return (gain, info) if return_info else gain


def _sideslip_from_lateral_velocity(
    speed: float,
    lateral_speed: float,
    *,
    model_min_speed: float,
) -> tuple[float, float]:
    """Compute internal ``beta`` from the common external ``(v_x, v_y)`` input.

    Returns ``(beta, v_x_model)``.  ``v_x_model`` is clamped to the same positive
    minimum speed used by the LPV bicycle model.  The current implementation is
    intended for forward-driving educational simulations.
    """
    model_longitudinal_speed = max(abs(float(speed)), float(model_min_speed))
    lateral_velocity = float(lateral_speed)
    if not np.isfinite(lateral_velocity):
        raise ValueError("lateral_speed (v_y) must be finite")
    sideslip_angle = float(
        np.arctan2(lateral_velocity, model_longitudinal_speed)
    )
    return sideslip_angle, float(model_longitudinal_speed)


def lqr_steer(
    x: float,
    y: float,
    yaw: float,
    px: Sequence[float],
    py: Sequence[float],
    speed: float = 0.0,
    lateral_speed: float = 0.0,
    yaw_rate: float = 0.0,
    K: Optional[np.ndarray] = None,
    schedule: Optional[dict[str, Any]] = None,
    max_steer: float = np.pi / 4.0,
    wheelbase: float = _DEFAULT_WHEELBASE,
    model_min_speed: float = _DEFAULT_MODEL_MIN_SPEED,
    q_beta: float = _DEFAULT_LQR_QR["q_beta"],
    q_gamma: float = _DEFAULT_LQR_QR["q_gamma"],
    q_epsi: float = _DEFAULT_LQR_QR["q_epsi"],
    q_ey: float = _DEFAULT_LQR_QR["q_ey"],
    r_u: float = _DEFAULT_LQR_QR["r_u"],
    fallback_schedule: Optional[dict[str, Any]] = None,
    lqr_gain_mode: str = "online",
    lqr_discretization: str = _DEFAULT_LQR_DISCRETIZATION,
    max_speed_kph: float = _DEFAULT_LQR_MAX_SPEED_KPH,
    grid_count: int = _DEFAULT_LQR_GRID_COUNT,
    min_grid_speed_kph: float = _DEFAULT_LQR_MIN_GRID_SPEED_KPH,
    path_reference_point: str = "cg",
    path_profile: Optional[PathProfile] = None,
    path_search_state: Optional[PathSearchState | MutableMapping[str, Any]] = None,
    previous_steer: Optional[float] = None,
    steering_rate_limit: Optional[float] = None,
    control_dt: Optional[float] = None,
    vehicle: Optional[VehicleParameters | ResolvedVehicleParameters] = None,
    return_diagnostics: bool = False,
    **vehicle_kwargs: Any,
):
    """Continuous-time LQR about the dynamic-bicycle steady state.

    External state interface
    ------------------------
    ``speed=v_x``, ``lateral_speed=v_y`` and ``yaw_rate=gamma`` are supplied by
    every caller through the common controller interface.  The controller
    internally computes ``beta=atan2(v_y, v_x_model)``.

    Gain modes
    ----------
    - ``lqr_gain_mode="online"`` (default): solve the Riccati equation at the
      current speed.  The offline speed-grid map is always built first and used
      if the online solve fails.
    - ``lqr_gain_mode="offline"``: interpolate the precomputed speed grid
      (10 points by default).  Speeds outside the grid are clipped.

    Discretization
    --------------
    - ``lqr_discretization="zoh"`` (default): design against the plant sampled
      at ``control_dt`` (ZOH + DARE).  This is the loop that actually runs.
    - ``lqr_discretization="continuous"``: legacy CARE design.  It ignores the
      hold interval, so its gain is only correct as ``control_dt -> 0``.

    Control law
    -----------
    The sole curvature treatment is the dynamic-equilibrium formulation

    ``delta = delta_ss - K @ (physical_state - steady_state)``

    with both states ordered as ``[beta, gamma, e_psi, e_y]``.  Consequently the
    feedback vector is ``[e_beta, e_gamma, e_psi_tilde, e_y_tilde]`` rather than
    a second copy of ``e_beta``.
    """
    p = _resolve_vehicle_parameters(vehicle, wheelbase=wheelbase, **vehicle_kwargs)
    profile = path_profile or prepare_path_profile(
        px, py, path_reference_point=path_reference_point
    )
    path_errors = compute_path_tracking_errors(
        x,
        y,
        yaw,
        path_profile=profile,
        vehicle=p,
        internal_reference_point="cg",
        path_search_state=path_search_state,
    )

    curvature = float(path_errors["curvature"])
    sideslip_angle, model_longitudinal_speed = _sideslip_from_lateral_velocity(
        speed,
        lateral_speed,
        model_min_speed=model_min_speed,
    )
    measured_yaw_rate = float(yaw_rate)
    measured_heading_error = float(path_errors["heading_error"])
    measured_cross_track_error = float(path_errors["internal_cross_track_error"])

    physical_state = np.array(
        [
            [sideslip_angle],
            [measured_yaw_rate],
            [measured_heading_error],
            [measured_cross_track_error],
        ],
        dtype=float,
    )

    gain_mode_key = str(lqr_gain_mode).strip().lower()
    if gain_mode_key in {"scheduled", "gain_scheduled"}:
        gain_mode_key = "offline"
    if gain_mode_key not in {"online", "offline"}:
        raise ValueError("lqr_gain_mode must be 'online' or 'offline'")
    discretization = _validate_lqr_discretization(lqr_discretization, control_dt)

    # Offline map is always materialized (fallback for the online solve, or the
    # primary source when offline mode / an explicit schedule is requested).
    offline_schedule = schedule or fallback_schedule or get_lqr_offline_schedule(
        max_speed_kph=max_speed_kph,
        grid_count=grid_count,
        min_grid_speed_kph=min_grid_speed_kph,
        vehicle=p,
        q_beta=q_beta,
        q_gamma=q_gamma,
        q_epsi=q_epsi,
        q_ey=q_ey,
        r_u=r_u,
        model_min_speed=model_min_speed,
        lqr_discretization=discretization,
        control_dt=control_dt,
    )

    gain_info = {
        "model_speed": model_longitudinal_speed,
        "used_fallback_gain": False,
        "care_failure_reason": None,
        "riccati_failure_reason": None,
        "lqr_gain_mode": gain_mode_key,
        "lqr_discretization": discretization,
        "lqr_design_dt": None if control_dt is None else float(control_dt),
    }
    if K is not None:
        gain = np.asarray(K, dtype=float).reshape(1, 4)
        gain_mode = "fixed"
    elif gain_mode_key == "offline" or schedule is not None:
        # H5: index the map with the *clamped* model speed, the same value the
        # dynamics/feedforward use.  Indexing with the raw speed made the gain
        # and the model disagree below model_min_speed.
        gain = _interpolate_lqr_gain(offline_schedule, model_longitudinal_speed)
        gain_mode = "offline"
    else:
        gain, gain_info = compute_lqr_gain(
            speed,
            q_beta=q_beta,
            q_gamma=q_gamma,
            q_epsi=q_epsi,
            q_ey=q_ey,
            r_u=r_u,
            vehicle=p,
            model_min_speed=model_min_speed,
            fallback_schedule=offline_schedule,
            max_speed_kph=max_speed_kph,
            grid_count=grid_count,
            min_grid_speed_kph=min_grid_speed_kph,
            lqr_discretization=discretization,
            control_dt=control_dt,
            return_info=True,
        )
        gain_info["lqr_gain_mode"] = "online"
        gain_mode = (
            "online_dare" if discretization == "zoh" else "online_care"
        )

    # LQR has one curvature treatment only: the full dynamic-bicycle
    # equilibrium.  There is no yaw-rate-only reference mode and no external
    # feedforward switch in the final design.
    dynamic_equilibrium = dynamic_bicycle_steady_state(
        speed,
        curvature,
        vehicle=p,
        model_min_speed=model_min_speed,
    )

    steady_state = np.array(
        [
            [dynamic_equilibrium["sideslip_angle_steady_state"]],
            [dynamic_equilibrium["yaw_rate_steady_state"]],
            [dynamic_equilibrium["heading_error_steady_state"]],
            [dynamic_equilibrium["cross_track_error_steady_state"]],
        ],
        dtype=float,
    )
    tracking_error_state = physical_state - steady_state

    e_beta = float(tracking_error_state[0, 0])
    e_gamma = float(tracking_error_state[1, 0])
    e_psi_deviation = float(tracking_error_state[2, 0])
    e_y_deviation = float(tracking_error_state[3, 0])

    steering_feedforward = float(dynamic_equilibrium["steering_feedforward"])
    steering_feedback = float((-gain @ tracking_error_state).ravel()[0])
    steering_raw = steering_feedforward + steering_feedback

    # --- 진단용 분해 (동작에 영향 없음) ---------------------------------------
    # `steering_feedforward` / `steering_feedback`로는 κ의 기여를 다 볼 수 없다.
    # 피드백 항 -K(x - x_ss)에도 x_ss(v, κ)가 들어 있기 때문이다. 곡률에 의존하는
    # 항 전부를 한쪽에 모으면 정확히 두 조각으로 갈린다:
    #
    #     δ_raw = [δ_ff + K x_ss]  +  [-K x]
    #              곡률 보상 전체        측정 상태 피드백
    #
    # 앞 조각은 κ만의 함수이므로 κ 추정이 흔들리면 그대로 명령이 흔들린다.
    # 뒤 조각은 β·γ·e_ψ·e_y 측정에서 온다. 채널별 기여도까지 같이 낸다.
    curvature_compensation_total = float(
        steering_feedforward + (gain @ steady_state).ravel()[0]
    )
    measured_state_feedback = float((-gain @ physical_state).ravel()[0])
    channel_feedback = (-gain.reshape(4) * tracking_error_state.reshape(4))
    steering, limit_info = apply_steering_limits(
        steering_raw,
        max_steer=max_steer,
        previous_steer=previous_steer,
        steering_rate_limit=steering_rate_limit,
        control_dt=control_dt,
    )

    course_angle_error = sideslip_angle + measured_heading_error
    course_angle_error_steady_state = (
        dynamic_equilibrium["sideslip_angle_steady_state"]
        + dynamic_equilibrium["heading_error_steady_state"]
    )
    course_angle_error_deviation = (
        course_angle_error - course_angle_error_steady_state
    )

    diagnostics = dict(path_errors)
    diagnostics.update(
        {
            "curvature": curvature,
            "longitudinal_speed": float(speed),
            "lateral_speed": float(lateral_speed),
            "model_longitudinal_speed": model_longitudinal_speed,
            "sideslip_angle": sideslip_angle,
            "yaw_rate": measured_yaw_rate,
            "sideslip_angle_source": "atan2(lateral_speed, model_longitudinal_speed)",
            "sideslip_angle_steady_state": dynamic_equilibrium[
                "sideslip_angle_steady_state"
            ],
            "yaw_rate_steady_state": dynamic_equilibrium[
                "yaw_rate_steady_state"
            ],
            "heading_error_steady_state": dynamic_equilibrium[
                "heading_error_steady_state"
            ],
            "cross_track_error_steady_state": dynamic_equilibrium[
                "cross_track_error_steady_state"
            ],
            "e_beta": e_beta,
            "e_gamma": e_gamma,
            "e_psi_deviation": e_psi_deviation,
            "e_y_deviation": e_y_deviation,
            "course_angle_error": course_angle_error,
            "course_angle_error_steady_state": course_angle_error_steady_state,
            "course_angle_error_deviation": course_angle_error_deviation,
            "physical_state_order": ("beta", "gamma", "e_psi", "e_y"),
            "tracking_error_state_order": (
                "e_beta",
                "e_gamma",
                "e_psi_deviation",
                "e_y_deviation",
            ),
            "physical_state": physical_state.ravel().copy(),
            "steady_state": steady_state.ravel().copy(),
            "tracking_error_state": tracking_error_state.ravel().copy(),
            "lqr_gain": gain.copy(),
            "gain_mode": gain_mode,
            "curvature_compensation": "dynamic_bicycle_steady_state",
            "steering_feedforward": steering_feedforward,
            "steering_feedback": steering_feedback,
            # Diagnostics-only decomposition (see the comment at the call site).
            "steering_curvature_total": curvature_compensation_total,
            "steering_measured_state_feedback": measured_state_feedback,
            "feedback_beta": float(channel_feedback[0]),
            "feedback_gamma": float(channel_feedback[1]),
            "feedback_epsi": float(channel_feedback[2]),
            "feedback_ey": float(channel_feedback[3]),
            # Compatibility aliases for existing plotting/logging code.
            "beta": sideslip_angle,
            "gamma": measured_yaw_rate,
            "beta_reference": dynamic_equilibrium[
                "sideslip_angle_steady_state"
            ],
            "gamma_reference": dynamic_equilibrium["yaw_rate_steady_state"],
            "yaw_rate_error": e_gamma,
            "heading_error_reference": dynamic_equilibrium[
                "heading_error_steady_state"
            ],
            "state": physical_state.ravel().copy(),
            "state_reference": steady_state.ravel().copy(),
            "state_error": tracking_error_state.ravel().copy(),
            "u_feedforward": steering_feedforward,
            "u_feedback": steering_feedback,
            **gain_info,
            **limit_info,
        }
    )
    return (steering, diagnostics) if return_diagnostics else steering


# ---------------------------------------------------------------------------
# Lateral MPC
# ---------------------------------------------------------------------------


# MPC inputs are front-wheel angles [rad] and front-wheel angle rates [rad/s].
# These broad sanity ceilings are not actuator limits; they catch the common
# mistakes of passing degrees or steering-wheel angles to a front-wheel model.
_MPC_MAX_ABS_FRONT_WHEEL_ANGLE = float(np.deg2rad(89.0))
_MPC_MAX_FRONT_WHEEL_RATE = float(np.deg2rad(1080.0))
_MPC_CONSTRAINT_TOL = 1e-9
_MPC_APPLIED_INPUT_TOL = 1e-7


def _validate_mpc_weights(
    w_beta: float,
    w_gamma: float,
    w_epsi: float,
    w_ey: float,
    w_u: float,
    w_du: float,
) -> np.ndarray:
    """Validate the non-negative quadratic-cost weights used by lateral MPC."""
    weights = np.asarray(
        [w_beta, w_gamma, w_epsi, w_ey, w_u, w_du], dtype=float
    )
    if np.any(~np.isfinite(weights)):
        raise ValueError("all lateral-MPC weights must be finite")
    if np.any(weights < 0.0):
        raise ValueError("all lateral-MPC weights must be non-negative")
    if not np.any(weights > 0.0):
        raise ValueError("at least one lateral-MPC weight must be positive")
    return weights


def _validate_mpc_angle_bounds(u_min: float, u_max: float) -> tuple[float, float]:
    """Validate asymmetric front-wheel steering bounds expressed in radians."""
    lower = float(u_min)
    upper = float(u_max)
    if not np.isfinite(lower) or not np.isfinite(upper):
        raise ValueError("MPC steering bounds must be finite front-wheel angles [rad]")
    if lower >= upper:
        raise ValueError("u_min must be smaller than u_max")
    if lower > 0.0 or upper < 0.0:
        raise ValueError(
            "MPC steering bounds must include 0 rad so the defined failure "
            "fallback remains feasible"
        )
    if max(abs(lower), abs(upper)) > _MPC_MAX_ABS_FRONT_WHEEL_ANGLE:
        raise ValueError(
            "MPC steering bounds must be front-wheel angles in radians and "
            "within +/-89 deg; check degree/steering-wheel units"
        )
    return lower, upper


def _validate_mpc_rate_limit(
    steering_rate_limit: Optional[float],
) -> Optional[float]:
    """Validate a front-wheel steering-rate limit in rad/s."""
    if steering_rate_limit is None:
        return None
    rate = float(steering_rate_limit)
    if not np.isfinite(rate) or rate <= 0.0:
        raise ValueError("steering_rate_limit must be a positive finite value [rad/s] or None")
    if rate > _MPC_MAX_FRONT_WHEEL_RATE:
        raise ValueError(
            "steering_rate_limit must be a front-wheel rate in rad/s and no "
            "larger than 1080 deg/s; check degree/steering-wheel units"
        )
    return rate


def _validate_mpc_time_step(name: str, value: float) -> float:
    dt_value = float(value)
    if not np.isfinite(dt_value) or dt_value <= 0.0:
        raise ValueError(f"{name} must be a positive finite time in seconds")
    return dt_value


def _validate_mpc_positive_scalar(name: str, value: float, unit: str) -> float:
    scalar = float(value)
    if not np.isfinite(scalar) or scalar <= 0.0:
        raise ValueError(f"{name} must be a positive finite value [{unit}]")
    return scalar


def _validate_mpc_previous_steer(
    value: float,
    *,
    lower_bound: float,
    upper_bound: float,
    source: str,
) -> float:
    """Validate one previous applied front-wheel angle in radians.

    A finite value outside the effective MPC bounds is rejected rather than
    silently clipped.  Clipping such a value can make the first-step rate
    constraint describe a different actuator state from the one actually used.
    """
    try:
        scalar = float(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(
            f"{source} must be a scalar front-wheel steering angle [rad]"
        ) from exc
    if not np.isfinite(scalar):
        raise ValueError(f"{source} must be finite when supplied")
    if abs(scalar) > _MPC_MAX_ABS_FRONT_WHEEL_ANGLE:
        raise ValueError(
            f"{source} must be a front-wheel angle in radians; the supplied "
            "magnitude suggests degree or steering-wheel units"
        )
    tolerance = max(_MPC_CONSTRAINT_TOL, 1e-9 * max(1.0, abs(lower_bound), abs(upper_bound)))
    if scalar < lower_bound - tolerance or scalar > upper_bound + tolerance:
        raise ValueError(
            f"{source}={scalar:.6g} rad is outside the effective MPC steering "
            f"range [{lower_bound:.6g}, {upper_bound:.6g}] rad; check units and "
            "whether this is the actual front-wheel angle"
        )
    return float(np.clip(scalar, lower_bound, upper_bound))


def _effective_mpc_steering_bounds(
    config: MutableMapping[str, Any],
    *,
    max_steer: Optional[float],
) -> tuple[float, float]:
    """Intersect asymmetric MPC bounds with the common symmetric safety limit."""
    lower, upper = _validate_mpc_angle_bounds(config["u_min"], config["u_max"])
    if max_steer is not None:
        symmetric_limit = float(max_steer)
        if not np.isfinite(symmetric_limit) or symmetric_limit <= 0.0:
            raise ValueError("max_steer must be a positive finite front-wheel angle [rad]")
        if symmetric_limit > _MPC_MAX_ABS_FRONT_WHEEL_ANGLE:
            raise ValueError(
                "max_steer must be a front-wheel angle in radians and within 89 deg"
            )
        lower = max(lower, -abs(symmetric_limit))
        upper = min(upper, abs(symmetric_limit))
    return _validate_mpc_angle_bounds(lower, upper)


def _apply_mpc_steering_safety_limits(
    steering_raw: float,
    *,
    lower_bound: float,
    upper_bound: float,
    previous_steer: float,
    steering_rate_limit: Optional[float],
    control_dt: float,
) -> tuple[float, dict[str, Any]]:
    """Safety-check the solver/fallback command using identical MPC limits.

    On a successful solve this operation should be inactive because the same
    asymmetric angle bounds and first-step rate bound are parameters inside the
    optimization problem.  It remains as a final numerical/fallback safeguard.
    """
    raw = float(steering_raw)
    if not np.isfinite(raw):
        raise ValueError("MPC steering output must be finite before safety limiting")
    target = float(np.clip(raw, lower_bound, upper_bound))
    amplitude_limited = not np.isclose(target, raw, rtol=0.0, atol=_MPC_APPLIED_INPUT_TOL)
    command = target
    rate_limited = False
    maximum_step: Optional[float] = None
    if steering_rate_limit is not None:
        maximum_step = float(steering_rate_limit) * float(control_dt)
        increment = float(
            np.clip(target - previous_steer, -maximum_step, maximum_step)
        )
        command = float(previous_steer + increment)
        rate_limited = not np.isclose(
            command, target, rtol=0.0, atol=_MPC_APPLIED_INPUT_TOL
        )
    command = float(np.clip(command, lower_bound, upper_bound))
    return command, {
        "steering_raw": raw,
        "steering_angle_limited_target": target,
        "steering_command": command,
        "amplitude_limited": bool(amplitude_limited),
        "rate_limited": bool(rate_limited),
        "previous_steer_valid": True,
        "steering_lower_bound": float(lower_bound),
        "steering_upper_bound": float(upper_bound),
        "post_safety_rate_maximum_increment": maximum_step,
    }


LATERAL_MPC_SPEED_MODELS = ("fixed", "profile")


def _validate_mpc_speed_model(speed_model: Any) -> str:
    key = str(speed_model).strip().lower()
    if key in {"constant", "single"}:
        key = "fixed"
    if key in {"time_varying", "lpv", "schedule"}:
        key = "profile"
    if key not in LATERAL_MPC_SPEED_MODELS:
        raise ValueError(
            f"speed_model must be one of {LATERAL_MPC_SPEED_MODELS}, "
            f"got {speed_model!r}"
        )
    return key


def build_lateral_mpc_speed_refs(
    longitudinal_solution: Any,
    prediction_dt: float,
    N: int,
    *,
    longitudinal_dt: Optional[float] = None,
    current_speed: Optional[float] = None,
    model_min_speed: float = _DEFAULT_MODEL_MIN_SPEED,
) -> np.ndarray:
    """Resample the longitudinal MPC speed trajectory onto the lateral grid.

    The longitudinal MPC already solves ``v`` over its whole horizon, so the
    lateral model does not have to assume the current speed holds for the next
    two seconds.  ``A(v)`` and ``B(v)`` depend strongly on speed, which makes a
    frozen-speed prediction wrong exactly where it matters — during braking and
    acceleration (see ``PLANNING_CONTROLLER.md`` §3.3).

    Parameters
    ----------
    longitudinal_solution
        One of

        - the dict returned by ``build_longitudinal_mpc`` (its ``last_X`` row 1
          is the predicted speed and ``dt`` its interval),
        - a ``(3, M+1)`` state trajectory (row 1 = speed),
        - a 1-D speed sequence,
        - ``None`` → hold ``current_speed`` over the whole horizon.
    prediction_dt
        Lateral MPC prediction interval [s]. Sample spacing of the returned
        profile — **not** ``control_dt`` (§3.3 audit table).
    longitudinal_dt
        Sample spacing of ``longitudinal_solution``. Required for a bare array;
        read from the dict otherwise.

    Returns
    -------
    ndarray, shape ``(N + 1,)``
        ``v[k] >= model_min_speed`` on the lateral prediction grid. The tail is
        held at the last known value when the longitudinal horizon is shorter.
    """
    horizon = int(N)
    if horizon < 1:
        raise ValueError("N must be a positive integer")
    step = float(prediction_dt)
    if not np.isfinite(step) or step <= 0.0:
        raise ValueError("prediction_dt must be positive [s]")
    floor = float(model_min_speed)

    source_dt = None if longitudinal_dt is None else float(longitudinal_dt)
    speeds: Optional[np.ndarray] = None
    if isinstance(longitudinal_solution, MutableMapping):
        trajectory = longitudinal_solution.get("last_X")
        if trajectory is not None:
            state = np.asarray(trajectory, dtype=float)
            if state.ndim != 2 or state.shape[0] < 2:
                raise ValueError(
                    "the longitudinal state trajectory must be (3, M+1)"
                )
            speeds = state[1, :]
        if source_dt is None and longitudinal_solution.get("dt") is not None:
            source_dt = float(longitudinal_solution["dt"])
    elif longitudinal_solution is not None:
        array = np.asarray(longitudinal_solution, dtype=float)
        if array.ndim == 2:
            if array.shape[0] < 2:
                raise ValueError(
                    "a 2-D longitudinal solution must have speed on row 1"
                )
            speeds = array[1, :]
        else:
            speeds = array.reshape(-1)

    if speeds is None or speeds.size == 0 or not np.all(np.isfinite(speeds)):
        if current_speed is None:
            raise ValueError(
                "current_speed is required when no usable longitudinal "
                "solution is supplied"
            )
        return np.full(horizon + 1, max(abs(float(current_speed)), floor))

    if speeds.size == 1:
        return np.full(horizon + 1, max(abs(float(speeds[0])), floor))
    if source_dt is None or not np.isfinite(source_dt) or source_dt <= 0.0:
        raise ValueError(
            "longitudinal_dt is required to place the speed samples in time"
        )

    # np.interp holds the end values outside the source range, which is the
    # intended behaviour when the longitudinal horizon is the shorter one.
    source_time = np.arange(speeds.size, dtype=float) * source_dt
    target_time = np.arange(horizon + 1, dtype=float) * step
    resampled = np.interp(target_time, source_time, np.asarray(speeds, float))
    if current_speed is not None:
        # k=0 is *now*: use the measurement, not the predicted first node.
        resampled[0] = float(current_speed)
    return np.maximum(np.abs(resampled), floor)


def _zoh_abf_profile(
    speed_profile: np.ndarray,
    prediction_dt: float,
    *,
    vehicle: ResolvedVehicleParameters,
    model_min_speed: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Batched ZOH of ``path_error_dynamics`` at each ``speed_profile[k]``.

    Returns ``(A_d, B_d, F_d)`` stacked on axis 0 with shapes ``(K,4,4)``,
    ``(K,4,1)``, ``(K,4,1)``.  One augmented matrix exponential per step, so a
    single batched ``expm`` call replaces ``K`` scalar ones.
    """
    speeds = np.asarray(speed_profile, dtype=float).reshape(-1)
    count = speeds.size
    augmented = np.zeros((count, 6, 6), dtype=float)
    for k in range(count):
        a, b, f = path_error_dynamics(
            float(speeds[k]), vehicle=vehicle, model_min_speed=model_min_speed
        )
        augmented[k, :4, :4] = a
        augmented[k, :4, 4:5] = b
        augmented[k, :4, 5:6] = f
    try:
        exponential = expm(augmented * float(prediction_dt))
    except Exception:  # scipy < 1.9 has no batched expm
        exponential = np.stack(
            [expm(augmented[k] * float(prediction_dt)) for k in range(count)],
            axis=0,
        )
    exponential = np.asarray(exponential, dtype=float).reshape(count, 6, 6)
    return (
        exponential[:, :4, :4],
        exponential[:, :4, 4:5],
        exponential[:, :4, 5:6],
    )


def build_lateral_mpc(
    speed: float = 3.0,
    dt: float = _DEFAULT_MPC_PREDICTION_DT,
    N: int = _DEFAULT_MPC_HORIZON,
    u_min: float = -np.pi / 4.0,
    u_max: float = np.pi / 4.0,
    w_beta: float = 4.0,
    w_gamma: float = 11.333333333333332,
    w_epsi: float = 11.333333333333332,
    w_ey: float = 11.333333333333332,
    w_u: float = 10.0,
    w_du: float = 15.0,
    *,
    steering_rate_limit: Optional[float] = _DEFAULT_STEERING_RATE_LIMIT,
    w_vy: Optional[float] = None,
    w_r: Optional[float] = None,
    vehicle: Optional[VehicleParameters | ResolvedVehicleParameters] = None,
    model_min_speed: float = _DEFAULT_MODEL_MIN_SPEED,
    speed_model: str = "fixed",
    **vehicle_kwargs: Any,
) -> dict[str, Any]:
    """Build a curvature-aware linear MPC for x=[beta,gamma,e_psi,e_y].

    ``dt`` is the prediction-model interval.  The first move from the previously
    applied steering command uses the actual controller interval supplied later
    to :func:`solve_lateral_mpc`; horizon-internal moves use ``dt``.

    The speed-dependent ``A_d/B_d/F_d`` matrices, steering bounds and first-step
    rate bound are solver parameters.  They are updated at every solve, so the
    prediction model and dynamic-equilibrium reference always use the same
    model speed without rebuilding the CasADi graph.

    ``speed_model``
        - ``"fixed"``: one model speed for the whole horizon (legacy).
        - ``"profile"``: a separate ``A_d/B_d/F_d`` per horizon step, fed from
          the longitudinal MPC speed trajectory via
          :func:`build_lateral_mpc_speed_refs`.  Passing a flat profile to a
          ``"profile"`` graph reproduces the ``"fixed"`` prediction.

    Curvature ``kappa`` stays a single horizon-wide parameter in both cases.
    A time-varying curvature reference makes the prediction depend on planner
    path quality, so that decision is deliberately deferred (§3.3).
    """
    if ca is None:
        raise ImportError("CasADi is required for lateral MPC: pip install casadi")

    prediction_dt = _validate_mpc_time_step("dt", dt)
    try:
        horizon = int(N)
    except (TypeError, ValueError) as exc:
        raise TypeError("N must be a positive integer") from exc
    if horizon < 1 or not np.isclose(float(N), float(horizon)):
        raise ValueError("N must be a positive integer")

    lower_bound, upper_bound = _validate_mpc_angle_bounds(u_min, u_max)
    rate_limit = _validate_mpc_rate_limit(steering_rate_limit)
    minimum_model_speed = _validate_mpc_positive_scalar(
        "model_min_speed", model_min_speed, "m/s"
    )
    speed_model_key = _validate_mpc_speed_model(speed_model)
    initial_speed = float(speed)
    if not np.isfinite(initial_speed):
        raise ValueError("speed must be finite [m/s]")

    # Backward-compatible names from the original [v_y, r, ...] model.
    # w_vy maps to w_beta only for API compatibility and should be retuned.
    if w_vy is not None:
        w_beta = float(w_vy)
    if w_r is not None:
        w_gamma = float(w_r)
    all_weights = _validate_mpc_weights(
        w_beta, w_gamma, w_epsi, w_ey, w_u, w_du
    )
    state_weights = all_weights[:4]

    p = _resolve_vehicle_parameters(vehicle, **vehicle_kwargs)
    model_speed = max(abs(initial_speed), minimum_model_speed)
    a, b, f = path_error_dynamics(
        model_speed, vehicle=p, model_min_speed=minimum_model_speed
    )
    ad, bd, fd = _zoh_abf(a, b, f, prediction_dt)

    opti = ca.Opti()
    X = opti.variable(4, horizon + 1)
    U = opti.variable(1, horizon)
    x0 = opti.parameter(4, 1)
    x_ref = opti.parameter(4, horizon + 1)
    u_ref = opti.parameter(1, horizon)
    kappa = opti.parameter()
    u_prev = opti.parameter()

    # Per-solve LPV/model and actuator parameters.  With speed_model="profile"
    # the model blocks are laid out step-major: columns [4k : 4k+4] hold A_d[k].
    model_steps = horizon if speed_model_key == "profile" else 1
    ad_parameter = opti.parameter(4, 4 * model_steps)
    bd_parameter = opti.parameter(4, model_steps)
    fd_parameter = opti.parameter(4, model_steps)
    u_min_parameter = opti.parameter()
    u_max_parameter = opti.parameter()
    first_step_du_max_parameter = opti.parameter()
    horizon_du_max_parameter = opti.parameter()

    opti.subject_to(X[:, 0] == x0)
    cost = 0
    for k in range(horizon):
        model_index = k if speed_model_key == "profile" else 0
        ad_k = ad_parameter[:, 4 * model_index : 4 * model_index + 4]
        bd_k = bd_parameter[:, model_index]
        fd_k = fd_parameter[:, model_index]
        opti.subject_to(
            X[:, k + 1]
            == ad_k @ X[:, k]
            + bd_k @ U[:, k]
            + fd_k @ kappa
        )
        opti.subject_to(
            opti.bounded(u_min_parameter, U[0, k], u_max_parameter)
        )
        previous = u_prev if k == 0 else U[0, k - 1]
        step_limit = (
            first_step_du_max_parameter if k == 0 else horizon_du_max_parameter
        )
        opti.subject_to(
            opti.bounded(-step_limit, U[0, k] - previous, step_limit)
        )
        state_error = X[:, k] - x_ref[:, k]
        cost += ca.dot(ca.DM(state_weights), state_error**2)
        cost += float(w_u) * (U[0, k] - u_ref[0, k]) ** 2
        cost += float(w_du) * (U[0, k] - previous) ** 2

    terminal_error = X[:, horizon] - x_ref[:, horizon]
    cost += ca.dot(ca.DM(state_weights), terminal_error**2)
    opti.minimize(cost)
    opti.solver(
        "ipopt",
        {
            "print_time": False,
            "ipopt": {
                "print_level": 0,
                "sb": "yes",
                "max_iter": 60,
                "tol": 1e-4,
                "warm_start_init_point": "yes",
            },
        },
    )

    config = {
        "dt": prediction_dt,
        "N": horizon,
        "u_min": lower_bound,
        "u_max": upper_bound,
        "steering_rate_limit": rate_limit,
        "w_beta": float(w_beta),
        "w_gamma": float(w_gamma),
        "w_epsi": float(w_epsi),
        "w_ey": float(w_ey),
        "w_u": float(w_u),
        "w_du": float(w_du),
        "vehicle": p,
        "model_min_speed": minimum_model_speed,
        # ``config`` is replayed verbatim into build_lateral_mpc by
        # rebuild_lateral_mpc_if_needed, so only real build kwargs belong here.
        "speed_model": speed_model_key,
    }
    return {
        "opti": opti,
        "model_steps": int(model_steps),
        "X": X,
        "U": U,
        "x0": x0,
        "x_ref": x_ref,
        "u_ref": u_ref,
        "kappa": kappa,
        "u_prev": u_prev,
        "Ad_parameter": ad_parameter,
        "Bd_parameter": bd_parameter,
        "Fd_parameter": fd_parameter,
        "u_min_parameter": u_min_parameter,
        "u_max_parameter": u_max_parameter,
        "first_step_du_max_parameter": first_step_du_max_parameter,
        "horizon_du_max_parameter": horizon_du_max_parameter,
        "Ad": ad,
        "Bd": bd,
        "Fd": fd,
        "speed": model_speed,
        "last_u": None,
        "last_X": None,
        "last_U": None,
        "config": config,
    }


def rebuild_lateral_mpc_if_needed(
    mpc: Optional[dict[str, Any]],
    speed: float,
    speed_tol: float = 0.35,
    **overrides: Any,
) -> dict[str, Any]:
    """Rebuild only when structural/configuration values change.

    Speed no longer triggers a rebuild: ``A_d/B_d/F_d`` are CasADi parameters
    recomputed at the current speed by :func:`solve_lateral_mpc`.  ``speed_tol``
    is retained as a compatibility argument but is not used for rebuilding.
    Existing custom settings are preserved unless an override is explicitly
    supplied.
    """
    del speed_tol
    current_speed = float(speed)
    if not np.isfinite(current_speed):
        raise ValueError("speed must be finite [m/s]")

    if mpc is None:
        config = dict(overrides)
        return build_lateral_mpc(speed=current_speed, **config)

    old_config = dict(mpc["config"])
    config = dict(old_config)
    config.update(overrides)

    def equivalent(left: Any, right: Any) -> bool:
        if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
            try:
                return bool(np.array_equal(np.asarray(left), np.asarray(right)))
            except Exception:
                return False
        if isinstance(left, (float, int, np.floating, np.integer)) and isinstance(
            right, (float, int, np.floating, np.integer)
        ):
            return bool(np.isclose(float(left), float(right), rtol=1e-12, atol=1e-14))
        return left == right

    config_changed = set(old_config) != set(config) or any(
        not equivalent(old_config.get(key), value) for key, value in config.items()
    )
    if not config_changed:
        # The solve call updates the parameterized model and top-level speed.
        return mpc

    new_mpc = build_lateral_mpc(speed=current_speed, **config)
    previous_applied = mpc.get("last_u")
    if previous_applied is not None and np.isfinite(previous_applied):
        lower, upper = _validate_mpc_angle_bounds(
            new_mpc["config"]["u_min"], new_mpc["config"]["u_max"]
        )
        if lower - _MPC_CONSTRAINT_TOL <= float(previous_applied) <= upper + _MPC_CONSTRAINT_TOL:
            new_mpc["last_u"] = float(np.clip(previous_applied, lower, upper))

    old_x = mpc.get("last_X")
    old_u = mpc.get("last_U")
    expected_x_shape = (4, int(new_mpc["config"]["N"]) + 1)
    expected_u_shape = (1, int(new_mpc["config"]["N"]))
    if (
        isinstance(old_x, np.ndarray)
        and old_x.shape == expected_x_shape
        and np.all(np.isfinite(old_x))
    ):
        new_mpc["last_X"] = old_x.copy()
    if (
        isinstance(old_u, np.ndarray)
        and old_u.shape == expected_u_shape
        and np.all(np.isfinite(old_u))
    ):
        new_mpc["last_U"] = old_u.copy()
    # 해를 이관하면 **그 해를 만든 경로 revision 도 같이 옮긴다.**
    # 빠뜨리면 재구축 직후 warm start 가 항상 거부돼 조용히 성능이 떨어진다
    new_mpc["last_path_revision"] = mpc.get("last_path_revision")
    return new_mpc


def _shift_warm_start(
    x_solution: np.ndarray, u_solution: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    x_guess = np.hstack((x_solution[:, 1:], x_solution[:, -1:]))
    u_guess = np.hstack((u_solution[:, 1:], u_solution[:, -1:]))
    return x_guess, u_guess


def solve_lateral_mpc(
    mpc: dict[str, Any],
    x: float,
    y: float,
    yaw: float,
    px: Sequence[float],
    py: Sequence[float],
    speed: float = 0.0,
    lateral_speed: float = 0.0,
    yaw_rate: float = 0.0,
    previous_steer: Optional[float] = None,
    path_reference_point: str = "cg",
    path_profile: Optional[PathProfile] = None,
    path_search_state: Optional[PathSearchState | MutableMapping[str, Any]] = None,
    max_steer: Optional[float] = None,
    steering_rate_limit: Optional[float] = None,
    control_dt: Optional[float] = None,
    speed_profile: Optional[Sequence[float]] = None,
    return_diagnostics: bool = False,
):
    """Solve MPC from the actual current state; return previous input on failure.

    Units at this interface are ``v_x,v_y`` [m/s], ``gamma`` [rad/s], front-wheel
    steering angle [rad], front-wheel steering rate [rad/s], and time [s].

    ``speed_profile``
        Optional ``v[k]`` over the prediction horizon, from
        :func:`build_lateral_mpc_speed_refs`.  Used only when the controller was
        built with ``speed_model="profile"``; then ``A_d/B_d/F_d``, the
        equilibrium state and ``delta_ss`` all become per-step.  Without it the
        current speed is held over the whole horizon, as before.
    """
    if not isinstance(mpc, MutableMapping) or "config" not in mpc:
        raise TypeError("mpc must be the mutable dictionary returned by build_lateral_mpc")
    config = mpc["config"]
    p: ResolvedVehicleParameters = config["vehicle"]
    model_min_speed = float(config["model_min_speed"])
    prediction_dt = _validate_mpc_time_step("MPC prediction dt", config["dt"])
    controller_dt = prediction_dt if control_dt is None else _validate_mpc_time_step(
        "control_dt", control_dt
    )

    current_speed = float(speed)
    current_yaw_rate = float(yaw_rate)
    if not np.isfinite(current_speed):
        raise ValueError("speed (v_x) must be finite [m/s]")
    if not np.isfinite(current_yaw_rate):
        raise ValueError("yaw_rate (gamma) must be finite [rad/s]")

    profile = path_profile or prepare_path_profile(
        px, py, path_reference_point=path_reference_point
    )
    path_errors = compute_path_tracking_errors(
        x,
        y,
        yaw,
        path_profile=profile,
        vehicle=p,
        internal_reference_point="cg",
        path_search_state=path_search_state,
    )
    curvature = float(path_errors["curvature"])
    if not np.isfinite(curvature):
        raise ValueError("path curvature must be finite [1/m]")

    sideslip_angle, model_longitudinal_speed = _sideslip_from_lateral_velocity(
        current_speed, lateral_speed, model_min_speed=model_min_speed
    )
    measured_heading_error = float(path_errors["heading_error"])
    measured_cross_track_error = float(path_errors["internal_cross_track_error"])
    physical_state = np.array(
        [
            [sideslip_angle],
            [current_yaw_rate],
            [measured_heading_error],
            [measured_cross_track_error],
        ],
        dtype=float,
    )
    if not np.all(np.isfinite(physical_state)):
        raise ValueError("the lateral MPC physical state must contain finite values")

    n = int(config["N"])
    speed_model = _validate_mpc_speed_model(config.get("speed_model", "fixed"))
    model_steps = int(mpc.get("model_steps", 1))

    # v[k] on the prediction grid.  "fixed" holds the current speed; "profile"
    # takes the longitudinal MPC trajectory when one is supplied.
    if speed_model == "profile" and speed_profile is not None:
        horizon_speeds = np.asarray(speed_profile, dtype=float).reshape(-1)
        if horizon_speeds.size < n + 1:
            raise ValueError(
                f"speed_profile must have at least N+1={n + 1} samples, "
                f"got {horizon_speeds.size}"
            )
        horizon_speeds = np.maximum(
            np.abs(horizon_speeds[: n + 1]), float(model_min_speed)
        )
        # k=0 is the current step: keep the measured speed so the applied model
        # and the diagnostics agree.
        horizon_speeds[0] = model_longitudinal_speed
        if not np.all(np.isfinite(horizon_speeds)):
            raise ValueError("speed_profile must contain finite values [m/s]")
    else:
        horizon_speeds = np.full(n + 1, model_longitudinal_speed, dtype=float)

    # Per-step equilibrium: at a different speed the same curvature needs a
    # different steady-state sideslip/yaw rate and a different delta_ss.
    # A flat profile is the common case ("fixed", or "profile" while cruising),
    # so solve the equilibrium once and reuse it rather than N+1 times.
    flat_horizon = bool(
        np.all(np.abs(horizon_speeds - horizon_speeds[0]) < 1e-12)
    )
    if flat_horizon:
        equilibria = [
            dynamic_bicycle_steady_state(
                float(horizon_speeds[0]),
                curvature,
                vehicle=p,
                model_min_speed=model_min_speed,
            )
        ] * (n + 1)
    else:
        equilibria = [
            dynamic_bicycle_steady_state(
                float(horizon_speeds[k]),
                curvature,
                vehicle=p,
                model_min_speed=model_min_speed,
            )
            for k in range(n + 1)
        ]
    dynamic_equilibrium = equilibria[0]
    x_reference = np.array(
        [
            [
                equilibrium["sideslip_angle_steady_state"],
                equilibrium["yaw_rate_steady_state"],
                equilibrium["heading_error_steady_state"],
                equilibrium["cross_track_error_steady_state"],
            ]
            for equilibrium in equilibria
        ],
        dtype=float,
    ).T
    steady_state = x_reference[:, 0:1].copy()
    steering_feedforward = float(dynamic_equilibrium["steering_feedforward"])
    u_reference = np.array(
        [[float(equilibria[k]["steering_feedforward"]) for k in range(n)]],
        dtype=float,
    )

    # 7.1 / 04단계: A/B/F use the same model speed as x_ss and delta_ss at each
    # step.  ``prediction_dt`` (not control_dt) is the hold interval inside the
    # horizon — see the dt audit table in PLANNING_CONTROLLER.md §3.3.
    if flat_horizon:
        # One matrix exponential, then broadcast across the model slots.
        a, b, f = path_error_dynamics(
            float(horizon_speeds[0]),
            vehicle=p,
            model_min_speed=model_min_speed,
        )
        ad, bd, fd = _zoh_abf(a, b, f, prediction_dt)
        ad_values = np.tile(ad, (1, model_steps))
        bd_values = np.tile(bd, (1, model_steps))
        fd_values = np.tile(fd, (1, model_steps))
    else:
        ad_stack, bd_stack, fd_stack = _zoh_abf_profile(
            horizon_speeds[:model_steps],
            prediction_dt,
            vehicle=p,
            model_min_speed=model_min_speed,
        )
        ad, bd, fd = ad_stack[0], bd_stack[0], fd_stack[0]
        ad_values = np.concatenate(list(ad_stack), axis=1)
        bd_values = np.concatenate(list(bd_stack), axis=1)
        fd_values = np.concatenate(list(fd_stack), axis=1)

    tracking_error_state = physical_state - steady_state
    discrete_equilibrium_residual = steady_state - (
        ad @ steady_state
        + bd * steering_feedforward
        + fd * curvature
    )

    # Effective asymmetric bounds are shared by the solver and post-solve safety check.
    effective_lower, effective_upper = _effective_mpc_steering_bounds(
        config, max_steer=max_steer
    )
    configured_rate = _validate_mpc_rate_limit(config.get("steering_rate_limit"))
    effective_rate = (
        configured_rate
        if steering_rate_limit is None
        else _validate_mpc_rate_limit(steering_rate_limit)
    )
    inactive_step_limit = float(effective_upper - effective_lower)
    first_step_maximum_increment = (
        inactive_step_limit
        if effective_rate is None
        else min(inactive_step_limit, effective_rate * controller_dt)
    )
    horizon_maximum_increment = (
        inactive_step_limit
        if effective_rate is None
        else min(inactive_step_limit, effective_rate * prediction_dt)
    )

    # Explicit NaN means "not available", preserving the requested fallback rule.
    previous_input_provided = previous_steer is not None
    previous_input_nan = False
    previous_source = "zero_fallback"
    previous_valid = False
    if previous_steer is not None:
        try:
            previous_scalar = float(previous_steer)
        except (TypeError, ValueError) as exc:
            raise TypeError(
                "previous_steer must be a scalar actual front-wheel angle [rad]"
            ) from exc
        if np.isnan(previous_scalar):
            previous_input_nan = True
        elif not np.isfinite(previous_scalar):
            raise ValueError("previous_steer must be finite or NaN/None when unavailable")
        else:
            u_previous = _validate_mpc_previous_steer(
                previous_scalar,
                lower_bound=effective_lower,
                upper_bound=effective_upper,
                source="previous_steer",
            )
            previous_source = "explicit_previous_steer"
            previous_valid = True

    if not previous_valid:
        cached_previous = mpc.get("last_u")
        if cached_previous is not None and np.isfinite(cached_previous):
            u_previous = _validate_mpc_previous_steer(
                cached_previous,
                lower_bound=effective_lower,
                upper_bound=effective_upper,
                source="mpc['last_u']",
            )
            previous_source = "mpc_last_applied_steer"
            previous_valid = True
        else:
            u_previous = 0.0
            previous_source = "zero_fallback"
            previous_valid = False

    opti = mpc["opti"]
    opti.set_value(mpc["x0"], physical_state)
    opti.set_value(mpc["x_ref"], x_reference)
    opti.set_value(mpc["u_ref"], u_reference)
    opti.set_value(mpc["kappa"], curvature)
    opti.set_value(mpc["u_prev"], u_previous)
    opti.set_value(mpc["Ad_parameter"], ad_values)
    opti.set_value(mpc["Bd_parameter"], bd_values)
    opti.set_value(mpc["Fd_parameter"], fd_values)
    opti.set_value(mpc["u_min_parameter"], effective_lower)
    opti.set_value(mpc["u_max_parameter"], effective_upper)
    opti.set_value(
        mpc["first_step_du_max_parameter"], first_step_maximum_increment
    )
    opti.set_value(
        mpc["horizon_du_max_parameter"], horizon_maximum_increment
    )

    last_x = mpc.get("last_X")
    last_u_sequence = mpc.get("last_U")
    expected_x_shape = (4, n + 1)
    expected_u_shape = (1, n)

    # **경로가 바뀌면 warm start 를 버린다** (ALGORITHM §3.5.4).
    #
    # 이전 해는 **옛 참조로 푼 것**이라 새 경로에서는 유효하지 않다. shape 과
    # finite 만 검사하면 낡은 해로 seed 되고, 그 상태로 rate limit 제약을 만나
    # 조향이 한계에 붙는다.
    #
    # 실측 근거 (B-08b) — 이음부 단차 상위 5 % 에서 near-rate-limit 비율이
    # Lateral MPC 만 **96.2 %** 였다. 다른 제어기는 31.6–53.4 % 다.
    # 직선 구간만 봐도 36.3배로 다른 제어기(2.9–7.6배)와 자릿수가 다르다.
    warm_start_revision = mpc.get("last_path_revision")
    revision_matches = (
        not _MPC_WARM_START_REVISION_CHECK
        or (warm_start_revision is not None
            and warm_start_revision == profile.revision)
    )

    warm_start_used = bool(
        isinstance(last_x, np.ndarray)
        and last_x.shape == expected_x_shape
        and np.all(np.isfinite(last_x))
        and isinstance(last_u_sequence, np.ndarray)
        and last_u_sequence.shape == expected_u_shape
        and np.all(np.isfinite(last_u_sequence))
        and revision_matches
    )
    warm_start_rejected_by_revision = bool(
        _MPC_WARM_START_REVISION_CHECK
        and isinstance(last_x, np.ndarray)
        and isinstance(last_u_sequence, np.ndarray)
        and not revision_matches
    )
    if warm_start_used:
        x_guess, u_guess = _shift_warm_start(last_x, last_u_sequence)
        opti.set_initial(mpc["X"], x_guess)
        opti.set_initial(mpc["U"], u_guess)
    else:
        opti.set_initial(mpc["X"], np.tile(physical_state, (1, n + 1)))
        opti.set_initial(mpc["U"], np.full((1, n), u_previous, dtype=float))

    solver_success = False
    solver_error: Optional[str] = None
    x_solution: Optional[np.ndarray] = None
    u_solution: Optional[np.ndarray] = None
    optimized_steering = np.nan
    try:
        solution = opti.solve()
        u_solution = np.asarray(solution.value(mpc["U"]), dtype=float).reshape(1, n)
        x_solution = np.asarray(solution.value(mpc["X"]), dtype=float).reshape(4, n + 1)
        if not np.all(np.isfinite(u_solution)) or not np.all(np.isfinite(x_solution)):
            raise FloatingPointError("MPC solution contains NaN/Inf")
        optimized_steering = float(u_solution[0, 0])
        steering_raw = optimized_steering
        solver_success = True
    except Exception as exc:  # requested fallback: previous applied value, else zero
        solver_error = f"{type(exc).__name__}: {exc}"
        steering_raw = u_previous if np.isfinite(u_previous) else 0.0

    applied_steering, limit_info = _apply_mpc_steering_safety_limits(
        steering_raw,
        lower_bound=effective_lower,
        upper_bound=effective_upper,
        previous_steer=u_previous,
        steering_rate_limit=effective_rate,
        control_dt=controller_dt,
    )
    optimized_minus_applied = (
        float(optimized_steering - applied_steering)
        if solver_success
        else np.nan
    )
    applied_differs_from_optimized = bool(
        solver_success
        and abs(optimized_minus_applied) > _MPC_APPLIED_INPUT_TOL
    )

    # ``last_u`` is always the actual returned/applied front-wheel command.
    mpc["last_u"] = applied_steering
    mpc["Ad"] = ad
    mpc["Bd"] = bd
    mpc["Fd"] = fd
    mpc["speed"] = model_longitudinal_speed
    warm_start_discarded = False
    if solver_success and x_solution is not None and u_solution is not None:
        if applied_differs_from_optimized:
            # Predictions were generated with U[0], not the altered safety value.
            # Do not use that inconsistent trajectory as the next warm start.
            mpc["last_X"] = None
            mpc["last_U"] = None
            mpc["last_path_revision"] = None
            warm_start_discarded = True
        else:
            mpc["last_X"] = x_solution
            mpc["last_U"] = u_solution
            # **해와 함께 그 해를 만든 경로의 revision 을 같이 저장한다.**
            # 이것이 없으면 다음 주기에 경로가 바뀌었는지 알 수 없다
            mpc["last_path_revision"] = profile.revision

    e_beta = float(tracking_error_state[0, 0])
    e_gamma = float(tracking_error_state[1, 0])
    e_psi_deviation = float(tracking_error_state[2, 0])
    e_y_deviation = float(tracking_error_state[3, 0])
    course_angle_error = sideslip_angle + measured_heading_error
    course_angle_error_steady_state = (
        dynamic_equilibrium["sideslip_angle_steady_state"]
        + dynamic_equilibrium["heading_error_steady_state"]
    )
    course_angle_error_deviation = (
        course_angle_error - course_angle_error_steady_state
    )
    steering_optimization_correction = (
        float(optimized_steering - steering_feedforward)
        if solver_success
        else np.nan
    )

    diagnostics = dict(path_errors)
    diagnostics.update(
        {
            "curvature": curvature,
            "longitudinal_speed": current_speed,
            "lateral_speed": float(lateral_speed),
            "model_longitudinal_speed": model_longitudinal_speed,
            "prediction_model_speed": model_longitudinal_speed,
            "speed_model": speed_model,
            "speed_profile_used": bool(
                speed_model == "profile" and speed_profile is not None
            ),
            "horizon_speed_profile": horizon_speeds.copy(),
            "horizon_speed_range": (
                float(np.min(horizon_speeds)),
                float(np.max(horizon_speeds)),
            ),
            "horizon_speed_spread": float(
                np.max(horizon_speeds) - np.min(horizon_speeds)
            ),
            "steering_feedforward_profile": u_reference.ravel().copy(),
            "sideslip_angle": sideslip_angle,
            "yaw_rate": current_yaw_rate,
            "sideslip_angle_source": "atan2(lateral_speed, model_longitudinal_speed)",
            "sideslip_angle_steady_state": dynamic_equilibrium[
                "sideslip_angle_steady_state"
            ],
            "yaw_rate_steady_state": dynamic_equilibrium[
                "yaw_rate_steady_state"
            ],
            "heading_error_steady_state": dynamic_equilibrium[
                "heading_error_steady_state"
            ],
            "cross_track_error_steady_state": dynamic_equilibrium[
                "cross_track_error_steady_state"
            ],
            "e_beta": e_beta,
            "e_gamma": e_gamma,
            "e_psi_deviation": e_psi_deviation,
            "e_y_deviation": e_y_deviation,
            "course_angle_error": course_angle_error,
            "course_angle_error_steady_state": course_angle_error_steady_state,
            "course_angle_error_deviation": course_angle_error_deviation,
            "physical_state_order": ("beta", "gamma", "e_psi", "e_y"),
            "tracking_error_state_order": (
                "e_beta",
                "e_gamma",
                "e_psi_deviation",
                "e_y_deviation",
            ),
            "physical_state": physical_state.ravel().copy(),
            "steady_state": steady_state.ravel().copy(),
            "tracking_error_state": tracking_error_state.ravel().copy(),
            "discrete_equilibrium_residual": discrete_equilibrium_residual.ravel().copy(),
            "discrete_equilibrium_residual_max_abs": float(
                np.max(np.abs(discrete_equilibrium_residual))
            ),
            "steering_feedforward": steering_feedforward,
            "steering_optimization_correction": steering_optimization_correction,
            "optimized_steering": optimized_steering,
            "applied_steering": applied_steering,
            "optimized_minus_applied": optimized_minus_applied,
            "applied_input_differs_from_optimized": applied_differs_from_optimized,
            "warm_start_used": warm_start_used,
            "warm_start_discarded_due_to_applied_mismatch": warm_start_discarded,
            "warm_start_rejected_by_revision": warm_start_rejected_by_revision,
            "prediction_dt": prediction_dt,
            "control_dt": controller_dt,
            "steering_rate_limit": effective_rate,
            "first_step_rate_maximum_increment": first_step_maximum_increment,
            "horizon_rate_maximum_increment": horizon_maximum_increment,
            "steering_angle_unit": "rad_front_wheel",
            "steering_rate_unit": "rad_per_s_front_wheel",
            "previous_steer_source": previous_source,
            "previous_steer_input_provided": previous_input_provided,
            "previous_steer_input_was_nan": previous_input_nan,
            "previous_steer_used": u_previous,
            "solver_success": solver_success,
            "solver_error": solver_error,
            "fallback_used": not solver_success,
            "fallback_previous_steer_valid": bool(previous_valid),
            "predicted_states": None if x_solution is None else x_solution.copy(),
            "predicted_inputs": None if u_solution is None else u_solution.copy(),
            # Canonical/compatibility aliases used by existing logging code.
            "beta": sideslip_angle,
            "gamma": current_yaw_rate,
            "beta_reference": dynamic_equilibrium[
                "sideslip_angle_steady_state"
            ],
            "gamma_reference": dynamic_equilibrium["yaw_rate_steady_state"],
            "yaw_rate_error": e_gamma,
            "heading_error_reference": dynamic_equilibrium[
                "heading_error_steady_state"
            ],
            "x0_actual": physical_state.ravel().copy(),
            "state": physical_state.ravel().copy(),
            "state_reference": steady_state.ravel().copy(),
            "state_error": tracking_error_state.ravel().copy(),
            "input_reference": steering_feedforward,
            "u_feedforward": steering_feedforward,
            "u_feedback": steering_optimization_correction,
            "u_feedforward_external": 0.0,
            **limit_info,
        }
    )
    return (applied_steering, diagnostics) if return_diagnostics else applied_steering


def get_default_lateral_mpc(speed: float = 3.0, **mpc_kwargs: Any) -> dict[str, Any]:
    global _LATERAL_MPC_CACHE
    _LATERAL_MPC_CACHE = rebuild_lateral_mpc_if_needed(
        _LATERAL_MPC_CACHE, speed, **mpc_kwargs
    )
    return _LATERAL_MPC_CACHE


# ---------------------------------------------------------------------------
# Common dispatcher
# ---------------------------------------------------------------------------


def select_lateral_steer(
    mode: str,
    x: float,
    y: float,
    yaw: float,
    px: Sequence[float],
    py: Sequence[float],
    speed: float = 0.0,
    *,
    lateral_speed: float = 0.0,
    yaw_rate: float = 0.0,
    minimum_preview: float = 2.0,
    preview_ttc: float = 2.0,
    wheelbase: float = _DEFAULT_WHEELBASE,
    max_steer: float = np.pi / 4.0,
    previous_steer: Optional[float] = None,
    steering_rate_limit: Optional[float] = _DEFAULT_STEERING_RATE_LIMIT,
    control_dt: Optional[float] = _DEFAULT_CONTROL_DT,
    path_reference_point: str = "cg",
    closed_path: bool = False,
    path_profile: Optional[PathProfile] = None,
    path_search_state: Optional[PathSearchState | MutableMapping[str, Any]] = None,
    return_diagnostics: bool = False,
    **kwargs: Any,
):
    """Dispatch a steering controller with common path/vehicle/actuator inputs.

    The common dynamic-state interface is ``speed=v_x``,
    ``lateral_speed=v_y`` and ``yaw_rate=gamma``.  LQR/MPC compute ``beta``
    internally; Pure Pursuit and Stanley simply ignore the unused dynamic inputs.

    For an intermittently updated local-planner path, create ``PathProfile``
    once per path revision and reset/update ``PathSearchState`` when the planner
    revision changes.  If raw arrays are passed, this function remains stateless
    unless ``path_search_state`` is also passed.
    """
    mode = str(mode)
    if "sideslip_angle" in kwargs:
        raise TypeError(
            "The common controller interface accepts lateral_speed=v_y, not "
            "sideslip_angle=beta. beta is computed internally."
        )
    if "lqr_curvature_reference_mode" in kwargs:
        raise TypeError(
            "lqr_curvature_reference_mode was removed. LQR now always uses "
            "the full dynamic-bicycle steady-state formulation."
        )
    if "lqr_feedforward_curvature" in kwargs:
        raise TypeError(
            "lqr_feedforward_curvature was removed. LQR feedforward is always "
            "the dynamic-bicycle steady-state steering input delta_ss."
        )
    if mode in TRACKER_MODE_ALIASES:
        mode, alias_kwargs = TRACKER_MODE_ALIASES[mode]
        for key, value in alias_kwargs.items():
            kwargs.setdefault(key, value)
    if mode not in TRACKER_MODES:
        raise ValueError(
            f"Unknown tracker mode {mode!r}. Expected one of {TRACKER_MODES} "
            f"(aliases: {sorted(TRACKER_MODE_ALIASES)})"
        )

    vehicle = kwargs.pop("vehicle_parameters", kwargs.pop("vehicle", None))
    vehicle_kwargs = {
        key: kwargs[key]
        for key in (
            "mass",
            "cg_to_front_axle",
            "cg_to_rear_axle",
            "cg_to_front_bumper",
            "cg_to_rear_bumper",
            "body_width",
            "yaw_inertia",
            "cornering_stiffness_front",
            "cornering_stiffness_rear",
            "friction_front",
            "friction_rear",
            "width",
        )
        if key in kwargs
    }
    p = _resolve_vehicle_parameters(
        vehicle,
        wheelbase=wheelbase,
        **vehicle_kwargs,
    )

    # 재샘플 간격의 이름을 하나로 모은다 (07-0 배선 수정 2번).
    # 예전에는 같은 기능에 이름이 둘이었다 — `path_resample_spacing`은 여기서
    # profile을 만들 때 쓰이고, `waypoint_spacing`은 `pure_pursuit_steer`의
    # `profile = path_profile or prepare_path_profile(...)` 우변에만 있었다.
    # 이 함수가 profile을 **먼저 만들어 넘기므로** 그 우변은 절대 실행되지 않아
    # `waypoint_spacing`이 조용히 버려졌다 (EXPERIMENT_LOG B-07a ④).
    # 두 이름을 모두 받고 `path_resample_spacing`을 우선한다.
    resample_spacing = kwargs.get("path_resample_spacing")
    if resample_spacing is None:
        resample_spacing = kwargs.get("waypoint_spacing")

    profile = path_profile
    if profile is None:
        profile = prepare_path_profile(
            px,
            py,
            closed_path=closed_path,
            path_reference_point=path_reference_point,
            path_revision=kwargs.get("path_revision"),
            resample_spacing=resample_spacing,
            # 기본값 = 유한차분. **구현 난이도 순으로 baseline 을 잡는다** —
            # 유한차분 → savgol → local_poly → spline (D-78).
            # 네 방법 모두 `curvature_method=` 로 선택할 수 있다.
            curvature_method=kwargs.get("curvature_method", "finite_difference"),
            spline_smoothing=kwargs.get("spline_smoothing", 0.0),
            spline_knot_spacing_m=kwargs.get("spline_knot_spacing_m"),
            savgol_window=kwargs.get("savgol_window", 9),
            savgol_window_m=kwargs.get("savgol_window_m"),
            savgol_order=kwargs.get("savgol_order", 3),
            # `local_poly` 인자도 여기서 넘겨야 도달한다. 빠뜨리면 조용히 기본값이
            # 쓰이고 스윕 축이 반응하지 않는다 (dead argument, A-34 · B-07a).
            poly_forward_len_m=kwargs.get("poly_forward_len_m", 8.5),
            poly_min_points=kwargs.get("poly_min_points", 6),
            # 빠뜨리면 조용히 기본값이 쓰이고 스윕 축이 반응하지 않는다 (A-34)
            curvature_preview_m=kwargs.get("curvature_preview_m", 0.0),
            poly_order=kwargs.get("poly_order", 2),
        )

    common = {
        "path_profile": profile,
        "path_search_state": path_search_state,
        "path_reference_point": path_reference_point,
        "previous_steer": previous_steer,
        "steering_rate_limit": steering_rate_limit,
        "control_dt": control_dt,
        "vehicle": p,
        "max_steer": max_steer,
        "return_diagnostics": return_diagnostics,
    }

    if mode in {
        "rear_axle_pure_pursuit",
        "rear_axle_pure_pursuit_preview_projection",
    }:
        target_method = (
            "preview_projection"
            if mode.endswith("preview_projection")
            else kwargs.get("pure_pursuit_target_method", "circle_intersection")
        )
        return pure_pursuit_steer(
            x,
            y,
            yaw,
            px,
            py,
            minimum_preview,
            speed=speed,
            preview_ttc=preview_ttc,
            wheelbase=p.wheelbase,
            rear_axle_offset=kwargs.get("rear_axle_offset"),
            waypoint_spacing=kwargs.get("waypoint_spacing"),
            target_method=target_method,
            **common,
        )

    if mode == "stanley":
        # Default: feedback only.  Enable with stanley_feedforward=True
        # (or feedforward_curvature=True).  Gain/model apply only when on.
        feedforward_on = bool(
            kwargs.get(
                "stanley_feedforward",
                kwargs.get("feedforward_curvature", False),
            )
        )
        return stanley_steer(
            x,
            y,
            yaw,
            px,
            py,
            speed=speed,
            k=kwargs.get("stanley_k", 0.5),
            soft_speed=kwargs.get("stanley_soft_speed"),
            min_speed=kwargs.get("stanley_min_speed", _DEFAULT_STANLEY_MIN_SPEED),
            wheelbase=p.wheelbase,
            feedforward_curvature=feedforward_on,
            feedforward_model=kwargs.get("stanley_feedforward_model", "kinematic"),
            feedforward_gain=kwargs.get("stanley_feedforward_gain", 1.0),
            **common,
        )

    if mode == "lqr":
        model_min_speed = kwargs.get("lqr_model_min_speed", _DEFAULT_MODEL_MIN_SPEED)
        lqr_gain_mode = str(kwargs.get("lqr_gain_mode", "online")).strip().lower()
        if lqr_gain_mode in {"scheduled", "gain_scheduled"}:
            lqr_gain_mode = "offline"
        lqr_weights = {
            "q_beta": kwargs.get("q_beta", _DEFAULT_LQR_QR["q_beta"]),
            "q_gamma": kwargs.get("q_gamma", kwargs.get("q_r", _DEFAULT_LQR_QR["q_gamma"])),
            "q_epsi": kwargs.get("q_epsi", _DEFAULT_LQR_QR["q_epsi"]),
            "q_ey": kwargs.get("q_ey", _DEFAULT_LQR_QR["q_ey"]),
            "r_u": kwargs.get("r_u", _DEFAULT_LQR_QR["r_u"]),
        }
        return lqr_steer(
            x,
            y,
            yaw,
            px,
            py,
            speed=speed,
            lateral_speed=lateral_speed,
            yaw_rate=yaw_rate,
            K=kwargs.get("K"),
            schedule=kwargs.get("schedule"),
            wheelbase=p.wheelbase,
            model_min_speed=model_min_speed,
            fallback_schedule=kwargs.get("fallback_schedule"),
            lqr_gain_mode=lqr_gain_mode,
            lqr_discretization=kwargs.get(
                "lqr_discretization", _DEFAULT_LQR_DISCRETIZATION
            ),
            max_speed_kph=kwargs.get("lqr_max_speed_kph", _DEFAULT_LQR_MAX_SPEED_KPH),
            grid_count=kwargs.get("lqr_grid_count", _DEFAULT_LQR_GRID_COUNT),
            min_grid_speed_kph=kwargs.get(
                "lqr_min_grid_speed_kph", _DEFAULT_LQR_MIN_GRID_SPEED_KPH
            ),
            **lqr_weights,
            **common,
        )

    # lateral_mpc
    mpc = kwargs.get("mpc")

    if mpc is None:
        # New/default controller: materialize the full requested/default config.
        # §3.3: the MPC prediction interval is its own quantity. Deriving it from
        # control_dt tied a 0.1 s prediction model to the 0.02 s control period.
        mpc_build_kwargs = {
            "dt": kwargs.get("mpc_dt", _DEFAULT_MPC_PREDICTION_DT),
            "N": kwargs.get("mpc_horizon", _DEFAULT_MPC_HORIZON),
            "u_min": kwargs.get("mpc_u_min", -abs(max_steer)),
            "u_max": kwargs.get("mpc_u_max", abs(max_steer)),
            "steering_rate_limit": kwargs.get(
                "mpc_steering_rate_limit", steering_rate_limit
            ),
            "w_beta": kwargs.get("w_beta", 0.0),
            "w_gamma": kwargs.get("w_gamma", kwargs.get("w_r", 4.0)),
            "w_epsi": kwargs.get("w_epsi", 14.0),
            "w_ey": kwargs.get("w_ey", 16.0),
            "w_u": kwargs.get("w_u", 14.0),
            "w_du": kwargs.get("w_du", 45.0),
            "vehicle": p,
            "model_min_speed": kwargs.get(
                "mpc_model_min_speed", _DEFAULT_MODEL_MIN_SPEED
            ),
            "speed_model": kwargs.get("mpc_speed_model", "fixed"),
        }
        mpc = get_default_lateral_mpc(speed=speed, **mpc_build_kwargs)
        runtime_rate_override = None
        runtime_max_steer = max_steer
    else:
        # Existing custom MPC: override only values explicitly supplied for MPC.
        # Do not replace its dt/horizon/weights/vehicle with dispatcher defaults.
        mpc_overrides: dict[str, Any] = {}
        explicit_mapping = {
            "mpc_dt": "dt",
            "mpc_horizon": "N",
            "mpc_u_min": "u_min",
            "mpc_u_max": "u_max",
            "mpc_steering_rate_limit": "steering_rate_limit",
            "mpc_model_min_speed": "model_min_speed",
            "mpc_speed_model": "speed_model",
            "w_beta": "w_beta",
            "w_epsi": "w_epsi",
            "w_ey": "w_ey",
            "w_u": "w_u",
            "w_du": "w_du",
        }
        for source_key, config_key in explicit_mapping.items():
            if source_key in kwargs:
                mpc_overrides[config_key] = kwargs[source_key]
        if "w_beta" not in kwargs and "w_vy" in kwargs:
            mpc_overrides["w_beta"] = kwargs["w_vy"]
        if "w_gamma" in kwargs:
            mpc_overrides["w_gamma"] = kwargs["w_gamma"]
        elif "w_r" in kwargs:
            mpc_overrides["w_gamma"] = kwargs["w_r"]
        if vehicle is not None or vehicle_kwargs:
            mpc_overrides["vehicle"] = p

        rebuilt = rebuild_lateral_mpc_if_needed(
            mpc,
            speed,
            speed_tol=kwargs.get("mpc_speed_tolerance", 0.35),
            **mpc_overrides,
        )
        if rebuilt is not mpc:
            # Preserve caller identity even when diagnostics are not requested.
            mpc.clear()
            mpc.update(rebuilt)
        # For an existing controller, its configured rate is preserved unless the
        # caller explicitly supplies the MPC-specific override.
        runtime_rate_override = (
            kwargs["mpc_steering_rate_limit"]
            if "mpc_steering_rate_limit" in kwargs
            else None
        )
        runtime_max_steer = kwargs.get("mpc_runtime_max_steer")

    out = solve_lateral_mpc(
        mpc,
        x,
        y,
        yaw,
        px,
        py,
        speed=speed,
        lateral_speed=lateral_speed,
        yaw_rate=yaw_rate,
        previous_steer=previous_steer,
        path_profile=profile,
        path_search_state=path_search_state,
        path_reference_point=path_reference_point,
        max_steer=runtime_max_steer,
        steering_rate_limit=runtime_rate_override,
        control_dt=control_dt,
        speed_profile=kwargs.get("mpc_speed_profile"),
        return_diagnostics=return_diagnostics,
    )
    if return_diagnostics:
        steering, diagnostics = out
        diagnostics = dict(diagnostics)
        diagnostics["mpc"] = mpc
        return steering, diagnostics
    return out
