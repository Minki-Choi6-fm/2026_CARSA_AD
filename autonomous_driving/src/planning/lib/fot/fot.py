# -*- coding: utf-8 -*-
"""고속도로 추월 FOT: 원본 fot_rev0(_vendor/, 수정 안 함)를 감싼 계획기. ROS 를 안 쓴다.

원본(HighwayEnv 정지 장애물 회피용)과 다른 점 - 원본 파일은 그대로 두고 바깥에서만 바꾼다:
  1. 충돌 관문을 시간 동기로. 원본은 궤적 모든 점을 장애물의 "지금 위치" 와 비교해서, 멀어지는 앞차가
     차로 유지를 막고 뒤에서 빠르게 오는 옆 차로 차는 못 본다(seoyoung 실험 rear_left 충돌). 계획 한 번
     동안 _native_fot_feasible 을 감싸서 운동학 관문은 원본으로, 충돌은 "시각 t 자차 상자 vs 시각 t 예측
     상자" 로 본다(상자 계산은 원본 함수). 장애물마다 자기 크기를 쓴다.
  2. 정지(blocked) 모드를 안 쓴다(obs_frenet=[]). 종방향(추종/정지)은 팀 ACC 가 한다.
  3. 횡 후보를 목표 차로 안으로(기준선 = 목표 차로 측량 중앙선, lateral_grid_anchor='lane').
     어느 차로로 갈지는 decision.py 가 정한다.
설명: autonomous_driving/docs/27-fot_highway_overtake.md
"""
from __future__ import annotations

import importlib
import math
import os
import sys
import threading
import types
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from lib.fot.decision import NO_LIMIT, Decision, DecisionParams, LaneObject, OvertakeDecision
from lib.lane_select import LaneProfileTable

DT = 0.2                     # 원본 FOT 의 궤적 시간 간격 (고정값)
_VENDOR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '_vendor')
_LOCK = threading.Lock()     # 원본 모듈 전역 함수를 잠깐 바꿔 끼우므로 계획은 한 번에 하나
_fot_mod = None


def load_fot():
    """원본 모듈. 원본은 맨 위에서 gymnasium/highway_env/제어기 모듈들을 import 하지만 계획 함수
    plan_once_lane_ref 는 하나도 안 쓴다(파일 안 데모 main() 용). import 하는 동안만 빈 모듈을 끼운다."""
    global _fot_mod
    if _fot_mod is None:
        if not hasattr(np, 'trapz'):           # NumPy 2.x 후반에서 지워짐 (팀 NumPy 1.x 에선 안 탄다)
            np.trapz = np.trapezoid
        if _VENDOR not in sys.path:
            sys.path.insert(0, _VENDOR)
        stub = ('gymnasium', 'highway_env', 'lateral_controllers', 'longitudinal_controllers', 'frenet_geometry')
        added = [n for n in stub if n not in sys.modules]
        for n in added:
            m = types.ModuleType(n)
            for f in ('build_longitudinal_mpc', 'build_mpc_speed_accel_refs', 'compute_front_gap',
                      'exact_zoh_matrices', 'solve_longitudinal_mpc'):
                setattr(m, f, None)
            sys.modules[n] = m
        try:
            _fot_mod = importlib.import_module('frenet_planner_rev0_static')
        finally:
            for n in added:
                sys.modules.pop(n, None)
    return _fot_mod


# ---------------------------------------------------------------------------- 기하
def _smooth(v, n):
    n = max(1, int(n)) | 1
    if n == 1 or len(v) < n:
        return np.asarray(v, dtype=float)
    pad = np.concatenate((np.full(n // 2, v[0]), v, np.full(n // 2, v[-1])))
    return np.convolve(pad, np.ones(n) / n, mode='valid')


class Polyline(object):
    """점열. s = 누적거리, d = 왼쪽 +. 양 끝 밖은 직선으로 잇는다."""

    def __init__(self, x, y):
        p = np.column_stack((x, y)).astype(float)
        p = p[np.r_[True, np.hypot(*np.diff(p, axis=0).T) > 1e-6]]
        seg = np.diff(p, axis=0)
        self.p, self.len = p, np.hypot(seg[:, 0], seg[:, 1])
        self.u = seg / self.len[:, None]
        self.s = np.r_[0.0, np.cumsum(self.len)]

    def _i(self, s):
        i = int(np.clip(np.searchsorted(self.s, s, 'right') - 1, 0, len(self.len) - 1))
        return i, s - self.s[i]

    def xy(self, s):
        i, o = self._i(s)
        return self.p[i] + o * self.u[i]

    def project(self, x, y, s_hint=None, window=200.0):
        rel = np.array([x, y], dtype=float) - self.p[:-1]
        lo, hi = np.zeros(len(self.len)), self.len.copy()
        lo[0], hi[-1] = -np.inf, np.inf
        a = np.clip(np.einsum('ij,ij->i', rel, self.u), lo, hi)
        dist = np.hypot(*(rel - a[:, None] * self.u).T)
        if s_hint is not None:
            far = np.abs(self.s[:-1] + a - s_hint) > window
            if not far.all():
                dist = np.where(far, np.inf, dist)
        i = int(np.argmin(dist))
        return float(self.s[i] + a[i]), float(self.u[i, 0] * rel[i, 1] - self.u[i, 1] * rel[i, 0])


class HighwayLanes(object):
    """전역경로 + map/lane_profile.csv (차로별 측량 오프셋, lattice lane_merge 와 같은 파일) -> 차로 중앙선.

    측량값은 5 m 간격으로 수십 cm 흔들려 25 m 이동평균한다. 기록 경로도 s~1592(톨게이트 앞)에서 4 m 사이
    약 11도 꺾여 10 m 이동평균한다(FOT 기준선 곡률이 튀지 않게). 차로 끝 너머는 끝값으로 잇는다 - 이 코스의
    차로 끝은 모두 옆 차로와 합쳐지는 곳이다(4차로 -> 3차로 s~1292, 1~3차로 -> 하나 s~1600).
    """

    def __init__(self, x, y, profile, smooth_m=25.0, path_smooth_m=10.0):
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        step = float(np.median(np.hypot(np.diff(x), np.diff(y))))
        k = round(path_smooth_m / max(step, 1e-3))
        self.path = Polyline(_smooth(x, k), _smooth(y, k))
        self.curves = {}
        for lane, (xs, ys) in profile.curves.items():
            g = np.arange(xs[0], xs[-1] + 1e-9, 1.0)
            self.curves[lane] = (g, _smooth(np.interp(g, xs, ys), round(smooth_m)))

    @classmethod
    def from_files(cls, lane_table_csv, lane_profile_csv):
        t = np.genfromtxt(lane_table_csv, delimiter=',', names=True, dtype=None, encoding='utf-8')
        prof = LaneProfileTable()
        if not prof.load(lane_profile_csv):
            raise IOError('cannot read ' + lane_profile_csv)
        return cls(t['x'], t['y'], prof)

    def lanes(self):
        return [k for k in sorted(self.curves) if k != 0]     # 0 = 버스전용차로 경계

    def has(self, lane, s):
        return lane in self.curves and self.curves[lane][0][0] <= s <= self.curves[lane][0][-1]

    def end_s(self, lane):
        return float(self.curves[lane][0][-1])

    def offset(self, lane, s):
        return 0.0 if lane is None else float(np.interp(s, *self.curves[lane]))

    def in_range(self, s):
        ls = self.lanes()
        return bool(ls) and min(self.curves[l][0][0] for l in ls) <= s <= max(self.end_s(l) for l in ls)

    def project(self, x, y, s_hint=None):
        return self.path.project(x, y, s_hint)

    def heading(self, s):
        a, b = self.path.xy(s - 1.0), self.path.xy(s + 1.0)
        return math.atan2(b[1] - a[1], b[0] - a[0])

    def to_xy(self, s, d):
        p, h = self.path.xy(s), self.heading(s)
        return float(p[0] - math.sin(h) * d), float(p[1] + math.cos(h) * d)

    def centerline(self, lane, s0, s1):
        pts = [self.to_xy(s, self.offset(lane, s)) for s in np.arange(s0, s1 + 1e-9, 1.0)]
        return Polyline([q[0] for q in pts], [q[1] for q in pts])


# ---------------------------------------------------------------------------- 물체 예측
@dataclass
class Box:
    """예측 상자. k 번째 = 시각 k*DT. s/d 는 차로를 따라 예측한 상자에만 있다."""
    x: np.ndarray
    y: np.ndarray
    yaw: np.ndarray
    length: float
    width: float
    s: Optional[np.ndarray] = None
    d: Optional[np.ndarray] = None


@dataclass
class Obj:
    """map 좌표, SI. kind: 'vehicle' | 'unknown'(차 크기, 속도 모름) | 'static'."""
    x: float
    y: float
    yaw: float
    vx: float
    vy: float
    length: float
    width: float
    kind: str


def classify(src, length, width):
    """lattice lane_merge 와 같은 규칙. src: 'npc' | 'obstacle'. 무시할 것은 None
    (길이 > 6.5 m = 가드레일/벽 조각, 보행자는 pedestrian_limit 몫이라 안 넣는다)."""
    if src == 'npc':
        return 'vehicle'
    ln, wd = max(length, width), min(length, width)
    if ln > 6.5:
        return None
    return 'unknown' if ln >= 2.0 and wd <= 2.8 else 'static'


def predict(objs, lanes, s_ego, v_ego, horizon=6.2, lat_time=1.0, lat_max=1.5):
    """-> [(LaneObject, [Box])]. 직선 등속이 아니라 '자기 차로를 따라' 등속으로 민다:
         s(t) = s0 + v_s t,  d(t) = off_L(s(t)) + (d0 - off_L(s0)) + v_r min(t, lat_time)
    (곡선에서 직선으로 밀면 옆 차로 차가 엉뚱한 차로를 막고, 합쳐지는 차로의 차는 제자리에 있는 것처럼 보인다.)
    속도 모르는 차는 두 가설(서 있다 / 자차 속도로 간다)을 모두 넣는다."""
    t = np.arange(int(round(horizon / DT)) + 1) * DT
    out = []
    for o in objs:
        s0, d0 = lanes.project(o.x, o.y, s_ego)
        if not (-60.0 <= s0 - s_ego <= 160.0 and abs(d0) <= 18.0):
            continue
        h = lanes.heading(s0)
        v_s = math.cos(h) * o.vx + math.sin(h) * o.vy
        v_d = -math.sin(h) * o.vx + math.cos(h) * o.vy
        ln, wd = max(o.length, o.width), min(o.length, o.width)
        known = o.kind != 'unknown'
        lo = LaneObject(s0, d0, v_s if known else 0.0, ln, wd, known, o.kind == 'static')
        still = Box(np.full(len(t), o.x), np.full(len(t), o.y), np.full(len(t), o.yaw), ln, wd)
        if o.kind == 'static':
            boxes = [still]
        else:
            near = [(abs(d0 - lanes.offset(l, s0)), l) for l in lanes.lanes() if lanes.has(l, s0)]
            lane = min(near)[1] if near and min(near)[0] < 2.0 else None
            v = v_s if known else v_ego
            s = s0 + v * t
            if lane is None:
                base, v_r = np.zeros_like(s), v_d if known else 0.0
            else:
                base = np.array([lanes.offset(lane, q) for q in s]) - lanes.offset(lane, s0)
                slope = (lanes.offset(lane, s0 + 2.0) - lanes.offset(lane, s0 - 2.0)) / 4.0
                v_r = (v_d - v_s * slope) if known else 0.0          # 차로가 휘는 만큼은 뺀 횡속도
            d = d0 + base + np.clip(v_r, -lat_max, lat_max) * np.minimum(t, lat_time)
            xy = np.array([lanes.to_xy(a, b) for a, b in zip(s, d)])
            moving = Box(xy[:, 0], xy[:, 1], np.array([lanes.heading(a) for a in s]), ln, wd, s, d)
            boxes = [moving] if known else [still, moving]
        out.append((lo, boxes))
    return out


def merge_limit(scene, lane, lanes, s_ego, v_ego, v_free, ego_len, ego_wid, gap_base=8.0, headway=1.0, accel=1.5):
    """내 차로로 합쳐 들어올 차(차로가 합쳐지는 곳, 끼어들기)와 순서를 정한 속도 상한 (없으면 None).

    ACC 는 그 차가 경로 통로에 들어온 뒤에야 반응해 늦다. 오프라인 시뮬 톨게이트 앞 충돌 2건: (1) 옆 차로 앞의
    느린 차가 차로째 들어옴, (2) 앞차 때문에 감속하는 사이 옆 차로 뒤에서 온 차와 나란히 합쳐짐.
    그 차가 들어오는 시각 t_k 에 자차(v_free 까지 accel 로 가속한다고 봄)가 충분히 앞서 있으면 그냥 간다.
    아니면 t_k 에 그 차 뒤 (gap_base + headway v_o) 에 있도록 평균 속도를 제한한다(뒤에서 오는 차면 먼저 보낸다).
    단, 지금 뒤로 안전거리(3 m + 0.8 s x 그 차 속도, decision.py 뒤차 기준) 밖에 있는 차는 따라오는 차로 본다.
    그 차까지 먼저 보내려다 합류 구간 한가운데서 멈춰 옆을 0.09 m 로 스쳤다(시뮬).
    이미 내 차로에 있는 차는 ACC 몫이라 안 본다."""
    best = None
    for lo, boxes in scene:
        lat, half, mv = 0.5 * (ego_wid + lo.width) + 0.3, 0.5 * (ego_len + lo.length), boxes[-1]
        if lo.static or not lo.speed_known or mv.s is None or abs(lo.d - lanes.offset(lane, lo.s)) < lat:
            continue
        if s_ego - lo.s - half >= 3.0 + 0.8 * max(lo.v_s, 0.0):
            continue
        for k, (s_k, d_k) in enumerate(zip(mv.s, mv.d)):
            if abs(d_k - lanes.offset(lane, s_k)) < lat:
                tk = k * DT
                ta = max(0.0, min(tk, (v_free - v_ego) / accel))
                s_e = s_ego + v_ego * tk + 0.5 * accel * ta * ta + accel * ta * (tk - ta)
                if s_e - s_k - half < gap_base + headway * v_ego:          # 앞서 들어가지 못한다 -> 뒤로
                    v = max(0.0, (s_k - half - gap_base - headway * max(lo.v_s, 0.0) - s_ego) / max(tk, 1.0))
                    best = v if best is None else min(best, v)
                break
    return best


# ---------------------------------------------------------------------------- FOT
@dataclass
class FotParams:
    ego_length: float = 4.635          # Ioniq 5. /odom 위치를 차 중심으로 본다
    ego_width: float = 1.892
    margin_lat: float = 0.5            # 3.5 m 차로에서 옆 차로 차와 나란히 달리는 후보가 살아야 한다
    margin_lon: float = 1.0            # 종 여유 = margin_lon + margin_lon_headway x 자차 속도
    margin_lon_headway: float = 0.3
    terminal_times: tuple = (3.0, 4.0, 5.0)   # 차로 변경 시간. 3 s 에서 3.5 m 변경 횡가속 첨두 ~2.2 m/s^2
    lane_half_span: float = 0.3        # 종단 후보 = 목표 차로 중앙 +-0.3, 0
    d_margin: float = 1.0              # 횡 경계 = [자차 d, 0] +- 이 값
    max_accel: float = 6.0             # hypot(s'', d'') 상한 (계획용). v^2*kappa 관문은 끈다(원본 기본값 None):
    max_curvature: float = 0.25        # 도로 곡률까지 합친 값이라 곡선 감속(ACC 몫)을 경로 거절로 대신하게 된다


class FotPlanner(object):
    def __init__(self, params: Optional[FotParams] = None):
        self.p, self.fot = params or FotParams(), load_fot()
        self.prev = None     # (t, 횡 5차식 계수, 선택 df, 기준 차로)

    def plan(self, t, ego, ref, boxes, v_cruise, key):
        """ego=(x, y, yaw, v), ref: 목표 차로 중앙선. -> (경로 (x, y) 또는 None, 속도 배열, 거절 사유 수)."""
        p, fot = self.p, self.fot
        x, y, yaw, v = ego
        s0, d0 = ref.project(x, y)
        n = int((max(v, v_cruise) + 1.0) * max(p.terminal_times) + 15.0) + 1
        pts = np.array([ref.xy(s0 + i) for i in range(n)])
        d_dot = d_ddot = prev_df = None
        if self.prev is not None:
            e, poly = t - self.prev[0], self.prev[1]
            if poly is not None and 0.0 <= e <= 1.0:      # 직전 횡 궤적을 이어받는다 (원본 P-02 처방 C)
                _, a1, a2, a3, a4, a5 = poly
                d_dot = a1 + 2 * a2 * e + 3 * a3 * e ** 2 + 4 * a4 * e ** 3 + 5 * a5 * e ** 4
                d_ddot = 2 * a2 + 6 * a3 * e + 12 * a4 * e ** 2 + 20 * a5 * e ** 3
            if self.prev[3] == key:                       # 기준 차로가 바뀌면 직전 df 는 다른 기준이다
                prev_df = self.prev[2]
        size = (p.ego_length + 2 * (p.margin_lon + p.margin_lon_headway * v), p.ego_width + 2 * p.margin_lat)
        orig = fot._native_fot_feasible

        def gate(c, _obs, ego_size, obs_size, d_min, d_max, **kw):
            ok, why = orig(c, (), ego_size, obs_size, d_min, d_max, **kw)
            return (False, 'collision') if ok and self._hits(c, boxes, size) else (ok, why)

        with _LOCK:
            fot._native_fot_feasible = gate
            try:
                xy, speed, _ = fot.plan_once_lane_ref(
                    di=d0, rx=pts[:, 0], ry=pts[:, 1], rs=np.arange(n, dtype=float),
                    obs_frenet=[], obs_cartesian=[], ego_heading=yaw,
                    ego_size=(p.ego_length, p.ego_width), obs_size=(p.ego_length, p.ego_width),
                    v_current=v, v_cruise=v_cruise, d_min=min(d0, 0.0) - p.d_margin,
                    d_max=max(d0, 0.0) + p.d_margin, target_lane_d=0.0, lateral_grid_anchor='lane',
                    lane_centers=[0.0], lane_half_span=p.lane_half_span, lane_sub_offsets=1,
                    terminal_time_grid=p.terminal_times, reference_bc_type='not-a-knot',
                    collision_margin=p.margin_lat, max_speed=max(v_cruise, v) + 3.0, max_accel=p.max_accel,
                    max_curvature=p.max_curvature, max_lateral_accel=None,
                    d0_dot=d_dot, d0_ddot=d_ddot, previous_df=prev_df)
            finally:
                fot._native_fot_feasible = orig
        diag = getattr(fot.plan_once_lane_ref, 'last_diagnostics', {}) or {}
        rej = {k[9:]: v_ for k, v_ in diag.items() if k.startswith('rejected_') and v_}
        if xy is None:
            return None, None, rej
        self.prev = (t, diag.get('lateral_polynomial'), diag.get('selected_df'), key)
        return (np.asarray(xy[0]), np.asarray(xy[1])), np.asarray(speed), rej

    def _hits(self, c, boxes, size):
        fot, r = self.fot, 0.5 * math.hypot(*size)
        for b in boxes:
            m = min(len(c.t), len(b.x))
            near = np.flatnonzero(np.hypot(c.x[:m] - b.x[:m], c.y[:m] - b.y[:m]) <= r + 0.5 * math.hypot(b.length, b.width))
            for k in near:
                if fot.check_obb_collision(fot.get_box_corners((c.x[k], c.y[k]), c.yaw[k], size),
                                           fot.get_box_corners((b.x[k], b.y[k]), b.yaw[k], (b.length, b.width))):
                    return True
        return False


def output_path(ref, ego, xy, min_len=80.0, back=4.0, step=0.5):
    """제어기/ACC 로 낼 경로: 자차 뒤 back m + FOT 궤적 + 끝 횡오프셋 그대로 차로 중앙선을 따라 연장, 0.5 m 간격.
    FOT 점은 0.2 s 간격이라 27 m/s 에서 5.4 m 씩 벌어진다."""
    x, y, yaw, v = ego
    b = np.arange(back, 0.0, -step)
    px = np.r_[x - math.cos(yaw) * b, xy[0]]
    py = np.r_[y - math.sin(yaw) * b, xy[1]]
    se, de = ref.project(px[-1], py[-1])
    length = max(min_len, v * 8.0) - float(np.sum(np.hypot(np.diff(xy[0]), np.diff(xy[1]))))
    ss = se + np.arange(step, max(length, 0.0) + 1e-9, step)
    if len(ss):
        q = np.array([ref.xy(a) for a in ss])
        dq = np.array([ref.xy(a + 0.5) - ref.xy(a - 0.5) for a in ss])
        h = np.arctan2(dq[:, 1], dq[:, 0])
        px, py = np.r_[px, q[:, 0] - np.sin(h) * de], np.r_[py, q[:, 1] + np.cos(h) * de]
    s = np.r_[0.0, np.cumsum(np.hypot(np.diff(px), np.diff(py)))]
    keep = np.r_[True, np.diff(s) > 1e-6]
    q = np.arange(0.0, s[keep][-1], step)
    return np.interp(q, s[keep], px[keep]), np.interp(q, s[keep], py[keep])


# ---------------------------------------------------------------------------- 한 틱
@dataclass
class Step:
    path: Optional[tuple]      # (x, y) 또는 None (= 이번엔 못 냄, path_mux 가 lattice 로 넘어간다)
    limit: float               # /speed_limit/avoid_fot [m/s]
    status: str                # fot | yield | prev | fail
    s: float
    d: float
    dec: Decision
    rejected: dict


class HighwayPlanner(object):
    """물체 예측 -> 추월 판단 -> FOT -> 출력 경로. ROS 노드와 오프라인 시뮬이 같이 쓴다.

    FOT 가 충돌로 전부 실패하면 속도를 낮춰(yield_steps) 다시 찾고, 찾으면 그 계획의 1 s 뒤 속도를 상한으로
    낸다(lattice yieldPlan 과 같은 생각). 그래도 없으면 keep_prev_s 까지 직전 경로, 그 뒤엔 None."""

    def __init__(self, lanes, dp: Optional[DecisionParams] = None, fp: Optional[FotParams] = None,
                 keep_prev_s=0.5, yield_steps=(4.0, 8.0, 14.0)):
        self.lanes, self.fp = lanes, fp or FotParams()
        self.decider = OvertakeDecision(lanes, dp)
        self.fot = FotPlanner(self.fp)
        self.keep_prev_s, self.yield_steps = keep_prev_s, yield_steps
        self.reset()

    def reset(self):
        self.decider.reset()
        self.fot.prev, self.s_hint, self.last = None, None, None

    def step(self, t, ego, objs: List[Obj]) -> Step:
        L, fp = self.lanes, self.fp
        x, y, yaw, v = ego
        s, d = L.project(x, y, self.s_hint)
        self.s_hint = s
        scene = predict(objs, L, s, v)
        if L.in_range(s):
            dec = self.decider.update(t, s, d, v, [lo for lo, _ in scene])
        else:                      # 차로표 밖(톨게이트 뒤): 전역경로를 한 차로로 보고 유지
            self.decider.reset()
            dec = Decision(reason='outside lane table', v_cruise=self.decider.p.v_des)
        lane = dec.target_lane
        mv = merge_limit(scene, lane, L, s, v, dec.v_cruise, fp.ego_length, fp.ego_width)
        if mv is not None:
            dec.v_cruise = min(dec.v_cruise, mv)
        # FOT 장애물: 목표 차로 앞의 차(속도 앎)는 뺀다 - 경로가 그 차로에 들어가면 ACC 가 추종한다.
        boxes = [b for lo, bs in scene for b in bs
                 if lo.static or not lo.speed_known or lo.s - s <= 0.5 * (fp.ego_length + lo.length) or
                 abs(lo.d - L.offset(lane, lo.s)) >= 0.5 * (fp.ego_width + lo.width) + 0.3]
        ref = L.centerline(lane, s - 30.0, s + max((max(v, dec.v_cruise) + 1.0) * 5.0 + 15.0, v * 8.0, 80.0) + 40.0)
        xy, speed, rej = self.fot.plan(t, ego, ref, boxes, dec.v_cruise, lane)
        limit, status = min(dec.deadline_limit, NO_LIMIT if mv is None else mv), 'fot'
        if xy is None and rej.get('collision'):
            for dv in self.yield_steps:
                xy, speed, _ = self.fot.plan(t, ego, ref, boxes, max(0.0, min(dec.v_cruise, v) - dv), lane)
                if xy is not None:
                    limit, status = min(limit, float(speed[min(5, len(speed) - 1)])), 'yield'
                    break
        if xy is not None:
            self.last = (t, output_path(ref, ego, xy))
        elif self.last is not None and t - self.last[0] <= self.keep_prev_s:
            status = 'prev'
        else:
            self.last, status = None, 'fail'
        return Step(self.last[1] if self.last else None, limit, status, s, d, dec, rej)
