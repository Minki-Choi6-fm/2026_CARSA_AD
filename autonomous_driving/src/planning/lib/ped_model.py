# -*- coding: utf-8 -*-
"""보행자 추정기(칼만필터)와 속도 제한식 (ROS 불필요).

왜 다시 만들었나 (2026-10-04)
  이전 보행자 규칙은 임계값 덩어리였다: "0.6 m/s 이상이면 움직임", "0.8 m/s 이상 멀어지면 무시", "통로 가장자리 3 m 안만 감시",
  "1.5초 유령", "0.9~4.5 m/s 승격" ... 속도 추정이 조금만 흔들려도 모드가 뒤집혀서 어떨 땐 잘 되고 어떨 땐 안 되는 편차가 났다.
  여기서는 모든 센서를 하나의 칼만필터로 합치고, 판단은 모드 없이 "보행자가 지금 속도와 그 불확실성 안에서 가장 빨리 내 통로에
  들어올 수 있는 시간" 하나로 한다. 속도를 모르면 불확실성이 커서 자동으로 보수적이고, 알수록 풀린다.

숫자의 출처 (PedParams)
  물리 한계 : 사람의 가속도/최고 속도/폭
  실측      : 제동 지연, 제동 감속도 (brake_lag.bag), 센서 노이즈(카메라 기하, 트래커 POS_MEAS_STD, odom 시각 어긋남)
  통계      : 칼만 게이트 chi^2(2자유도, 99%), 불확실성 반영 시그마 배수
  정책      : 보행자 앞 정지 여유, 위험 허용 속도(이 속도 이하면 충돌해도 중상 위험이 작다고 보는 값) - 랩타임과 안전의 유일한 조절 손잡이

좌표는 전역(map) 프레임. 센서 측정의 공분산은 내 진행방향(전방/좌측) 기준으로 만든 뒤 전역으로 돌려 넣는다.
"""
import math

import numpy as np

NO_LIMIT = 1e6


class PedParams(object):
    def __init__(self):
        # --- 물리 한계 ---
        self.ped_a = 3.0            # [m/s^2] 사람이 정지에서 뛰어나갈 때 가속도(성인 달리기 시작 3~4, 보수적으로 3)
        self.ped_vmax = 4.0         # [m/s] 달리는 속도 상한
        self.human_max_height = 2.3  # [m] 사람이 낼 수 있는 키 상한(이보다 큰 라이다 물체는 사람이 아니다)
        self.human_max_extent = 1.5  # [m] 사람이 낼 수 있는 수평 크기 상한(팔 벌림 포함)
        self.ped_half = 0.4         # [m] 보행자 반폭(어깨 + 흔들림)
        self.ego_half_wid = 1.0     # [m] 내 차 반폭(1.892/2 + 사이드미러)
        self.ego_half_len = 2.4     # [m] 기준점(경로 위 자기 위치)에서 앞/뒤 끝까지
        # --- 실측 ---
        self.react_s = 0.5          # [s] 인지 + 판단 + 제동 시작: 라이다 주기 0.1 + 트래커 속도 지연 0.16 + 명령 0.1 + 제동 0.07 (brake_lag.bag)
        self.a_brake = 7.5          # [m/s^2] 실측 감속 약 9.5 의 80% (여유)
        self.sigma_px = 2.0         # [px] 카메라 박스 바닥 위치 노이즈 (ped_stages.bag 에서 21m 거리 표준편차 0.7m 와 일치)
        self.sigma_lidar = 0.3      # [m] 라이다 트래커 위치 노이즈 (tracking_node.POS_MEAS_STD)
        self.latency_s = 0.25       # [s] 센서가 본 시각 -> 이 노드가 받는 시각: 라이다 스캔 0.05(평균) + 처리 0.03 + 트래커 0.16 (ped_stages.bag)
        self.sigma_t = 0.05         # [s] 센서 시각과 /odom 자세 시각의 어긋남 (내 속도 x 이 값이 전방 방향 오차가 된다)
        self.sigma_yaw = math.radians(0.3)   # [rad] 내 방위 추정 노이즈
        # --- 통계 ---
        self.gate_chi2 = 9.21       # [-] 2자유도 99% 게이트 (같은 사람인지 판별)
        self.sig_k = 2.0            # [-] 불확실성을 몇 시그마까지 반영하나 (95%)
        self.sigma_v0 = 1.5         # [m/s] 처음 보는 사람의 속도 사전 불확실성(보행 속도 분포)
        self.prune_pos_std = 3.0    # [m] 위치 불확실성이 이보다 커지면(차선 폭 수준) 그 사람을 잊는다
        # --- 정책 ---
        self.stop_margin = 2.0      # [m] 보행자 앞 이만큼 앞에서 서도록 한다
        self.corridor_margin = 0.4  # [m] 내 반폭 바깥으로 두는 옆 여유
        self.risk_speed = 5.5       # [m/s] 위험 허용 속도(약 20km/h): 통로 밖 보행자 옆은 이 속도까지는 지나간다
        self.lookahead = 60.0       # [m]


# ---------------------------------------------------------------------------
# 센서 노이즈 (카메라 기하)
# ---------------------------------------------------------------------------
CAMERA_FX = 640.0                   # 1280 px, FOV 90
CAMERA_HEIGHT = 1.5                 # [m] 지면 위 카메라 높이 (지면 -1.53, 카메라 -0.03: 라이다 프레임)


def measurement_cov(sigma_ego, ego_yaw, v_ego, p):
    """전방/좌측 축 표준편차 (sx, sy) 에 odom 시각 어긋남(전방) 을 더해 전역 프레임 2x2 공분산으로."""
    sx, sy = sigma_ego
    sx2 = sx * sx + (p.sigma_t * v_ego) ** 2
    sy2 = sy * sy
    c, s = math.cos(ego_yaw), math.sin(ego_yaw)
    r = np.array([[c, -s], [s, c]])
    return r @ np.diag([sx2, sy2]) @ r.T


def camera_sigma(x_ahead, p):
    """카메라 박스 바닥으로 구한 위치의 전방(깊이)/좌우 표준편차 [m]. 깊이 오차는 거리 제곱에 비례한다."""
    z = max(x_ahead, 1.0)
    depth = z * z * p.sigma_px / (CAMERA_FX * CAMERA_HEIGHT)
    lateral = z * p.sigma_px / CAMERA_FX
    lateral = math.hypot(lateral, z * p.sigma_yaw)
    return depth, lateral


def lidar_sigma(p):
    return p.sigma_lidar, p.sigma_lidar


# ---------------------------------------------------------------------------
# 칼만필터 (등속 모델, 가속도 백색잡음)
# ---------------------------------------------------------------------------
class PedFilter(object):
    _H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])

    def __init__(self, pid, t, z, r, p):
        self.id = pid
        self.t = t
        self.last_update = t
        self.x = np.array([z[0], z[1], 0.0, 0.0])
        self.P = np.zeros((4, 4))
        self.P[:2, :2] = r
        self.P[2, 2] = self.P[3, 3] = p.sigma_v0 ** 2
        self.updates = 1
        self.sources = set()        # 이 필터를 갱신한 센서 종류 ('tracker', 'camera', 'cluster')
        self.p = p

    def predict(self, t):
        dt = t - self.t
        if dt <= 0.0:
            return
        sa = self.p.ped_a                             # 가속도 표준편차 = 최대 가속도: 급출발/급정지가 정상 범위다(작게 잡으면 뛰는 순간 다른 사람으로 오인)
        f = np.eye(4)
        f[0, 2] = f[1, 3] = dt
        q = np.zeros((4, 4))
        for k in (0, 1):
            q[k, k] = dt ** 4 / 4.0
            q[k, k + 2] = q[k + 2, k] = dt ** 3 / 2.0
            q[k + 2, k + 2] = dt ** 2
        self.x = f @ self.x
        self.P = f @ self.P @ f.T + q * sa * sa
        self.t = t

    def mahalanobis2(self, z, r):
        s = self._H @ self.P @ self._H.T + r
        nu = np.asarray(z) - self._H @ self.x
        return float(nu @ np.linalg.solve(s, nu))

    def update(self, t, z, r):
        s = self._H @ self.P @ self._H.T + r
        k = self.P @ self._H.T @ np.linalg.inv(s)
        self.x = self.x + k @ (np.asarray(z) - self._H @ self.x)
        i_kh = np.eye(4) - k @ self._H
        self.P = i_kh @ self.P @ i_kh.T + k @ r @ k.T      # Joseph 형식 (수치 안정)
        self.last_update = t
        self.updates += 1

    # 편의
    @property
    def pos_std(self):
        return math.sqrt(max(self.P[0, 0], self.P[1, 1]))


def is_human_sized(size_x, size_y, size_z, p):
    """라이다로 잰 상자 크기가 사람이 가질 수 있는 범위인가. 표지판(2.7x0.3x2.7), 가로등, 차는 아니다."""
    return size_z <= p.human_max_height and max(size_x, size_y) <= p.human_max_extent


class TrackPlausibility(object):
    """센서가 주는 같은 번호(id)의 위치열이 사람이 낼 수 있는 속도 안에서 이어지는지 본다.

    왜: 사람이 카메라 화면 끝으로 나가 박스가 잘리면 트래커가 매칭을 잃고, 같은 번호의 트랙이 ped_vmax 를 훨씬 넘는
    속도(실기록 ped_ghost.bag: 약 25 m/s)로 날아가는 예측 위치를 계속 내보냈다. 그것을 측정으로 넣으면 필터가 갈라져
    허공의 보행자가 생긴다. 마지막으로 받아들인 위치에서 (경과 시간 x ped_vmax + 측정 오차) 안에 없으면 사람의 측정이 아니다.
    """
    def __init__(self, p):
        self.p = p
        self.last = {}          # key -> (t, x, y)

    def accept(self, key, t, z, sigma):
        prev = self.last.get(key)
        if prev is not None:
            dist = math.hypot(z[0] - prev[1], z[1] - prev[2])
            if dist > self.p.ped_vmax * (t - prev[0]) + self.p.sig_k * math.sqrt(2.0) * sigma:
                return False
        self.last[key] = (t, z[0], z[1])
        return True

    def forget(self, t, ttl=5.0):
        for k in [k for k, v in self.last.items() if t - v[0] > ttl]:
            del self.last[k]


class PedBank(object):
    """여러 센서의 측정을 같은 사람끼리 묶어 필터를 갱신한다. 측정이 끊겨도 필터는 공분산이 커지며 남는다(유령 역할)."""
    def __init__(self, p=None):
        self.p = p or PedParams()
        self.filters = {}
        self.next_id = 1

    def update(self, t, measurements):
        """measurements: [(z(2,), R(2x2), source, can_spawn)] 전역 프레임. 같은 시각의 여러 센서 측정을 순서대로 넣는다.
        can_spawn=False 인 센서(사람이라는 증거가 없는 것)는 이미 있는 사람을 확인/갱신할 수만 있고 새 사람을 만들지는 못한다."""
        for f in self.filters.values():
            f.predict(t)
        for m in measurements:
            z, r = m[0], m[1]
            source, can_spawn = (m[2], m[3]) if len(m) > 2 else ('unknown', True)
            best, bd = None, float('inf')
            for f in self.filters.values():
                d2 = f.mahalanobis2(z, r)
                # 같은 사람 판별: 통계 게이트(chi^2) 안이거나, 사람이 낼 수 있는 최고 속도로 (마지막 갱신 이후 + 센서 지연) 동안
                # 갈 수 있는 거리 안이면 같은 사람이다. 후자가 없으면 확신하던 필터가 뛰어나가는 사람을 놓고 새 사람으로 오인한다.
                reach = self.p.ped_vmax * (t - f.last_update + self.p.latency_s) + self.p.sig_k * f.pos_std
                dist = math.hypot(z[0] - f.x[0], z[1] - f.x[1])
                if (d2 < self.p.gate_chi2 or dist <= reach) and d2 < bd:
                    best, bd = f, d2
            if best is None:
                if can_spawn:
                    self.filters[self.next_id] = PedFilter(self.next_id, t, z, r, self.p)
                    self.filters[self.next_id].sources.add(source)
                    self.next_id += 1
            else:
                best.update(t, z, r)
                best.sources.add(source)
        for fid in [k for k, f in self.filters.items() if f.pos_std > self.p.prune_pos_std]:
            del self.filters[fid]
        self._merge_duplicates()
        return self.filters

    def _merge_duplicates(self):
        """두 필터의 위치가 서로의 불확실성 안에서 일치하면 같은 사람이다(먼 카메라 측정의 큰 깊이 오차로 갈라진 경우). 더 확실한 쪽만 남긴다."""
        ids = sorted(self.filters)
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                fa, fb = self.filters.get(a), self.filters.get(b)
                if fa is None or fb is None:
                    continue
                s = fa.P[:2, :2] + fb.P[:2, :2]
                nu = fa.x[:2] - fb.x[:2]
                if float(nu @ np.linalg.solve(s, nu)) < self.p.gate_chi2:
                    keep, drop = (fa, fb) if fa.pos_std <= fb.pos_std else (fb, fa)
                    keep.sources |= drop.sources
                    del self.filters[drop.id]

    def estimates(self):
        return list(self.filters.values())


# ---------------------------------------------------------------------------
# 판단: 보행자가 통로에 들어올 수 있는 가장 이른 시각 -> 보행자 앞에서 설 수 있는 속도
# ---------------------------------------------------------------------------
def reach_distance(T, v0, a, vmax):
    """초기 접근 속도 v0 에서 가속도 a 로 속도를 올려(상한 vmax) T 초 동안 갈 수 있는 최대 거리."""
    v0 = min(max(v0, -vmax), vmax)
    t_c = (vmax - v0) / a
    if T <= t_c:
        return v0 * T + 0.5 * a * T * T
    return v0 * t_c + 0.5 * a * t_c * t_c + vmax * (T - t_c)


def time_to_reach(gap, v0, a, vmax):
    """옆 거리 gap 을 가장 빨리 가는 데 걸리는 시간 [s]."""
    if gap <= 0.0:
        return 0.0
    v0 = min(max(v0, -vmax), vmax)
    t_c = (vmax - v0) / a
    d_c = v0 * t_c + 0.5 * a * t_c * t_c
    if gap <= d_c:
        # v0*T + a/2*T^2 = gap
        return (-v0 + math.sqrt(v0 * v0 + 2.0 * a * gap)) / a
    return t_c + (gap - d_c) / vmax


def stop_speed(s_avail, p):
    """남은 거리 s_avail[m] 안에 설 수 있는 최대 속도: v*react + v^2/(2a) <= s_avail."""
    if s_avail <= 0.0:
        return 0.0
    a, tau = p.a_brake, p.react_s
    return -a * tau + math.sqrt((a * tau) ** 2 + 2.0 * a * s_avail)


def ped_speed_limit(path, v0, ests, p):
    """보행자 추정들(PedFilter) 때문에 허용되는 최대 속도 [m/s] 와 근거. (limit, blocker) - blocker = (id, s, t_in, sigma_vn)."""
    best, blocker = NO_LIMIT, None
    corridor = p.ego_half_wid + p.corridor_margin
    for e in ests:
        x, y, vx, vy = e.x
        x, y = x + vx * p.latency_s, y + vy * p.latency_s          # 센서 지연만큼 지금 위치로 앞당긴다
        s_p, d_p, tx, ty = path.project(x, y, allow_behind=True)   # 차 뒤로 밀려난 유령은 s<0 이라 아래에서 건너뛴다
        if s_p > p.lookahead or s_p < -p.ego_half_len:
            continue
        sgn = 1.0 if d_p >= 0 else -1.0
        n = np.array([-ty * sgn, tx * sgn])                     # 경로에서 보행자 쪽으로 향하는 단위벡터
        toward = -float(n @ np.array([vx, vy]))                 # 경로 쪽으로 다가오는 속도(+)
        sig_vn = math.sqrt(float(n @ e.P[2:, 2:] @ n))
        sig_dn = math.sqrt(float(n @ e.P[:2, :2] @ n))
        gap = abs(d_p) - p.sig_k * sig_dn - corridor - p.ped_half
        v_up = toward + p.sig_k * sig_vn                        # 95% 최악의 접근 속도(음수면 멀어지는 중: 되돌아오려면 먼저 감속해야 한다)
        # 센서가 본 것은 latency_s 전의 모습이다. 그 사이 사람이 최악으로 움직였을 수 있으므로 그만큼 일찍 들어온 것으로 본다.
        t_in = max(time_to_reach(gap, v_up, p.ped_a, p.ped_vmax) - p.latency_s, 0.0)
        inside = gap <= 0.0
        if v0 > 0.5 and not inside:
            # 내가 먼저 지나갈 수 있으면(현재 속도 유지, 인지 지연만큼 여유) 제약 없음
            t_clear = (max(s_p, 0.0) + p.ped_half + p.ego_half_len) / v0
            if t_in > t_clear + p.react_s:
                continue
        v_lim = stop_speed(s_p - p.ego_half_len - p.stop_margin, p)
        approaching = toward > p.sig_k * sig_vn                  # 경로 쪽 속도가 통계적으로 유의하면 다가오는 중
        if not inside and not approaching:
            v_lim = max(v_lim, p.risk_speed)                    # 움직임 증거가 없는 사람에게는 감수할 만한 속도까지만 줄인다
        if v_lim < best:
            best, blocker = v_lim, (e.id, s_p, t_in, sig_vn)
    return best, blocker


def tunnel_ped_cap(path, ests, cap_mps, range_m, lat_m, behind_m=2.4):
    """터널 전용 보행자 속도 상한 (2026-10-29, ped_tunnel_2043/2101 충돌).

    터널은 인도가 없어서 사람이 보이면 항상 위험하다. 게다가 사람이 약 2.8 m/s 로 차선 안으로 뛰어든 사례가 있어서, 위 ped_speed_limit 이
    "경로 밖에 서 있는 사람" 에게 내는 값(거리에 맞는 정지 속도, 하한 19.8 km/h)으로는 부족했다. 경로 앞 range_m 안, 옆 lat_m 안에 보행자 추정이
    하나라도 있으면 속도를 cap_mps 이하로 한다. 없으면 NO_LIMIT. ped_speed_limit 의 값과 min 으로 합쳐 쓴다(경로 안이면 거기서 0 까지 내려간다).
    path: EgoPath(project 가 allow_behind 를 지원). ests: PedFilter 목록(.x = [x, y, vx, vy]).
    """
    for e in ests:
        s_p, d_p, _, _ = path.project(e.x[0], e.x[1], allow_behind=True)
        if -behind_m <= s_p <= range_m and abs(d_p) <= lat_m:
            return cap_mps
    return NO_LIMIT
