#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""터널 벽 직선 추정 (순수 함수, ROS 비의존).

왜 (2026-10-03)
  터널(GPS 음영)에서는 위치를 속도 적분(추측항법)으로 만든다. 진행 거리는 속도계가 재므로 믿을 만하지만,
  횡방향과 방향(yaw)은 시간이 갈수록 새서 /odom 경로가 튄다. 터널 벽은 직선이고 라이다가 직접 재므로
  횡방향 위치와 방향만은 벽에서 오차 없이 얻을 수 있다. 이 모듈은 라이다 점에서 좌/우 벽 직선을 찾아
    - e_c   : 차(뒷차축)가 터널 중심선에서 얼마나 떨어졌는지 (왼쪽이 +, 벽에 수직인 거리)
    - dpsi  : 터널 축 방향 - 차 진행 방향 [rad] (왼쪽으로 틀어진 축이 +)
  를 낸다. 종방향(터널을 얼마나 지났나)은 벽이 앞뒤로 똑같아 못 잰다 - 거기엔 관여하지 않는다.

벽과 장애물의 구분
  터널 안에는 랜덤 장애물(차, 콘 등)도 점으로 잡힌다. 벽은 "길고 곧고 한쪽 면에 몰려 있는" 점 집합이므로
  RANSAC 직선에서 (1) x 방향으로 충분히 길고 (2) 점이 충분하고 (3) 직선에서 얇게 퍼진 경우만 벽으로 본다.
  짧은 장애물은 바깥값(outlier)으로 버려진다. 양쪽 벽이 모두 보이면 서로 평행하고 폭이 말이 되는지도 본다.

좌표
  입력은 lidar 프레임(x 전방, y 좌측, z 위). 뒷차축 기준으로 쓰려고 LIDAR_X_FROM_REAR 를 더한다.
"""
import math

import numpy as np

LIDAR_X_FROM_REAR = 1.4      # lidar_node.py 의 마운트 (뒷차축에서 앞으로 1.4 m)

# 후보 점 범위 (뒷차축 기준 차 프레임)
X_MIN, X_MAX = -8.0, 30.0
Y_NEAR, Y_FAR = 0.8, 9.0     # 차 옆면에서 이만큼 안/밖의 점만 벽 후보
# RANSAC 직선
INLIER_DIST = 0.15           # [m] 직선에서 이 안이면 같은 벽면
MIN_INLIERS = 25
MIN_SPAN = 8.0               # [m] 벽이 x 방향으로 이만큼은 이어져야 한다 (차/콘 한 대는 최대 5 m)
MAX_ABS_SLOPE = math.tan(math.radians(12.0))   # 차가 터널 축과 이 이상 틀어져 있으면 의심
MAX_RMS = 0.10               # [m] 정제 후 잔차
RANSAC_ITERS = 60
# 양쪽 벽 일관성
MAX_SLOPE_DIFF = 0.04        # 두 벽 기울기 차 (rad 근사)
WIDTH_MIN, WIDTH_MAX = 3.0, 14.0

# 관측 게이팅 (2026-10-10) - fit_walls()는 매 틱 처음부터 다시 RANSAC을 돌리기 때문에,
# 장애물이 우연히 벽 쪽 점에 섞여 들어가거나 라이다 노이즈로 한 틱만 기울기가 틀어지면
# e_c/dpsi가 그대로 튀어 OdomBlender(localization_node.cpp)의 /odom 횡위치가 같이 튄다.
# "직전에 받아들인 관측과 이번 관측이 이 이상 다르면 일단 의심한다" 는 예측-게이팅을 추가한다.
GATE_E_C_M = 0.8              # [m] 직전 e_c와 이 이상 벌어지면 1차로 의심
GATE_DPSI_DEG = 5.0            # [deg] 직전 dpsi와 이 이상 벌어지면 1차로 의심
GATE_REINIT_N = 3              # 연속으로 이만큼 벌어지면 "진짜 바뀐 것"으로 보고 재초기화
CONF_HISTORY = 8               # 신뢰도(분산) 판단에 쓰는 최근 채택 관측 개수
CONF_STD_MAX_M = 0.15          # [m] 최근 e_c 표준편차가 이 밑이어야 "안정적"


class WallGate(object):
    """fit_walls() 결과를 틱 간 예측-게이팅한다. 노드 쪽에서 틱마다 update() 호출.

    왜 별 클래스로 뺐나: fit_walls() 자체는 순수 함수(입력->출력)로 테스트하기 쉬운 채로
    남겨두고, "이전 틱을 기억한다"는 상태(테스트하려면 여러 틱을 순서대로 넣어봐야 하는
    종류)만 여기 모은다 - 테스트 파일에서 둘을 독립적으로 검증할 수 있게.
    """

    def __init__(self):
        self.last = None          # {'e_c','dpsi'} 직전에 "채택"한 관측
        self.mismatch_count = 0
        self.history = []         # 최근 채택된 e_c (분산 판단용)

    def reset(self):
        self.__init__()

    def update(self, r):
        """r: fit_walls() 반환 dict. 반환: r을 복사해 'gated'(이번 틱 관측을 버리고 직전값으로
        대체했는가)와 'confident'(회피 등 중요한 판단에 써도 되는 신뢰도)를 덧붙인 dict.
        r['valid']가 False면(벽을 아예 못 찾음) 게이팅 상태는 그대로 두고 통과시킨다 - "관측이
        없다"와 "관측이 의심스럽다"는 다르게 다뤄야 한다."""
        out = dict(r)
        out['gated'] = False
        out['confident'] = False
        if not r['valid']:
            out['confident'] = False
            return out

        if self.last is None:
            self._accept(r)
            out['confident'] = False   # 첫 관측은 비교 대상이 없어 아직 불확실로 둔다
            return out

        d_e = abs(r['e_c'] - self.last['e_c'])
        d_dpsi = math.degrees(abs(math.atan2(math.sin(r['dpsi'] - self.last['dpsi']),
                                             math.cos(r['dpsi'] - self.last['dpsi']))))
        if d_e > GATE_E_C_M or d_dpsi > GATE_DPSI_DEG:
            self.mismatch_count += 1
            if self.mismatch_count >= GATE_REINIT_N:
                self._accept(r)        # 연속으로 계속 벌어짐 - 노이즈가 아니라 실제 변화
            else:
                out['e_c'] = self.last['e_c']
                out['dpsi'] = self.last['dpsi']
                out['gated'] = True
                out['confident'] = self._is_stable()
                return out
        else:
            self._accept(r)

        out['confident'] = self._is_stable()
        return out

    def _accept(self, r):
        self.last = {'e_c': r['e_c'], 'dpsi': r['dpsi']}
        self.mismatch_count = 0
        self.history.append(r['e_c'])
        if len(self.history) > CONF_HISTORY:
            self.history.pop(0)

    def _is_stable(self):
        if len(self.history) < CONF_HISTORY:
            return False
        return float(np.std(self.history)) < CONF_STD_MAX_M


def to_car_frame(points_lidar):
    """lidar 프레임 Nx3 -> 뒷차축 기준 차 프레임 (x 만 평행이동)."""
    p = np.asarray(points_lidar, dtype=np.float64)
    if p.size == 0:
        return p.reshape(0, 3)
    out = p.copy()
    out[:, 0] += LIDAR_X_FROM_REAR
    return out


def _ransac_line(x, y, rng):
    """y = a + b*x 를 RANSAC 으로 찾고 inlier 로 최소제곱 정제. 못 찾으면 None."""
    n = len(x)
    if n < MIN_INLIERS:
        return None
    best = None
    for _ in range(RANSAC_ITERS):
        i, j = rng.choice(n, 2, replace=False)
        dx = x[j] - x[i]
        if abs(dx) < 2.0:       # 너무 가까운 두 점은 기울기가 불안정
            continue
        b = (y[j] - y[i]) / dx
        if abs(b) > MAX_ABS_SLOPE:
            continue
        a = y[i] - b * x[i]
        resid = np.abs(y - (a + b * x)) / math.sqrt(1.0 + b * b)
        count = int((resid <= INLIER_DIST).sum())
        if best is None or count > best[0]:
            best = (count, a, b)
    if best is None or best[0] < MIN_INLIERS:
        return None
    _, a, b = best
    for _ in range(2):          # 정제: inlier 로 다시 맞추고 inlier 재선정
        resid = np.abs(y - (a + b * x)) / math.sqrt(1.0 + b * b)
        m = resid <= INLIER_DIST
        if m.sum() < MIN_INLIERS:
            return None
        A = np.stack([np.ones(int(m.sum())), x[m]], axis=1)
        sol, *_ = np.linalg.lstsq(A, y[m], rcond=None)
        a, b = float(sol[0]), float(sol[1])
    resid = np.abs(y - (a + b * x)) / math.sqrt(1.0 + b * b)
    m = resid <= INLIER_DIST
    span = float(x[m].max() - x[m].min())
    rms = float(np.sqrt(np.mean(resid[m] ** 2)))
    if m.sum() < MIN_INLIERS or span < MIN_SPAN or rms > MAX_RMS or abs(b) > MAX_ABS_SLOPE:
        return None
    return {'a': a, 'b': b, 'n': int(m.sum()), 'span': span, 'rms': rms,
            'x_min': float(x[m].min()), 'x_max': float(x[m].max())}


def fit_walls(points_lidar, known_width=None, seed=0):
    """좌/우 벽 직선을 찾아 터널 관측값을 낸다.

    known_width: 한쪽 벽만 보일 때 중심을 구하는 데 쓰는 터널 폭 [m] (양쪽이 보였을 때 호출자가 학습해 둔 값).
    반환 dict:
      valid    : 쓸 수 있는 관측인가
      e_c      : 터널 중심선 대비 차 횡위치 [m] (왼쪽 +). valid 일 때만
      dpsi     : 터널 축 방향 - 차 진행 방향 [rad]
      width    : 양쪽이 보일 때 터널 폭 [m] (한쪽만이면 None)
      left/right: 각 벽 직선 {a,b,n,span,rms,x_min,x_max} 또는 None
      sides    : 'both' | 'left' | 'right' | 'none'
    """
    result = {'valid': False, 'e_c': 0.0, 'dpsi': 0.0, 'width': None,
              'left': None, 'right': None, 'sides': 'none'}
    p = to_car_frame(points_lidar)
    if len(p) < MIN_INLIERS:
        return result
    x, y = p[:, 0], p[:, 1]
    in_x = (x >= X_MIN) & (x <= X_MAX)
    rng = np.random.RandomState(seed)
    lm = in_x & (y >= Y_NEAR) & (y <= Y_FAR)
    rm = in_x & (y <= -Y_NEAR) & (y >= -Y_FAR)
    left = _ransac_line(x[lm], y[lm], rng)
    right = _ransac_line(x[rm], -y[rm], rng)   # 오른쪽은 부호를 뒤집어 같은 식으로 맞춘다 (벽까지 거리 a>0)
    # 오른쪽 직선 y_r = -(a_r + b_r x) 로 되돌린 기울기
    if right is not None:
        right = dict(right)
        right['b'] = -right['b']               # 실제 y 기준 기울기
        right['a'] = -right['a']               # 실제 y 절편 (음수)

    if left is not None and right is not None:
        if abs(left['b'] - right['b']) > MAX_SLOPE_DIFF:
            return result                       # 평행하지 않다 - 벽이 아니라 장애물 열일 수 있다
        b = 0.5 * (left['b'] + right['b'])
        c = 1.0 / math.sqrt(1.0 + b * b)
        dl = left['a'] * c
        dr = -right['a'] * c
        width = dl + dr
        if not (WIDTH_MIN <= width <= WIDTH_MAX):
            return result
        result.update(valid=True, e_c=0.5 * (dr - dl), dpsi=math.atan(b), width=width,
                      left=left, right=right, sides='both')
        return result

    one = left if left is not None else right
    if one is None:
        return result
    if known_width is None or not (WIDTH_MIN <= known_width <= WIDTH_MAX):
        return result                           # 폭을 모르면 한쪽 벽만으로 중심을 못 구한다
    c = 1.0 / math.sqrt(1.0 + one['b'] ** 2)
    if left is not None:
        e_c = known_width / 2.0 - left['a'] * c           # 왼쪽 벽까지 거리 dl
        side = 'left'
    else:
        e_c = -right['a'] * c - known_width / 2.0         # 오른쪽 벽까지 거리 dr
        side = 'right'
    result.update(valid=True, e_c=e_c, dpsi=math.atan(one['b']),
                  left=left, right=right, sides=side)
    return result


# ---------------------------------------------------------------------------
# 터널 축 방향을 지도 경로에서 얻는다 (2026-10-03)
#
# 벽은 "차가 터널 축에 대해 몇 도 틀어졌나(dpsi)"만 준다. 터널 축의 절대 방향(map 프레임)은 EKF yaw 에서
# 얻으면 EKF yaw 편향(실측 약 0.7도)이 그대로 들어와 100 m 에서 횡오차 약 1.2 m 가 된다. 전역 경로가 터널 안에서
# 직선이므로 그 방향을 축으로 쓴다. 터널 뒤에 커브가 오므로 직선이 끝나는 위치(straight_end)도 함께 구한다 -
# 그 뒤로는 "축 따라 직선" 가정이 틀리다.
AXIS_REF_S = (20.0, 80.0)      # [m] 진입점 앞 이 구간의 중앙값 방향을 기준 방향으로 쓴다
AXIS_TOL_DEG = 0.9             # 기준 방향에서 이 이상 벗어나면 직선이 끝난 것
AXIS_MIN_STRAIGHT = 60.0       # [m] 이보다 짧으면 직선 터널로 보지 않는다
AXIS_NEAR_M = 4.0              # 진입 위치와 경로 후보 점 사이 허용 거리
AXIS_HEADING_TOL_DEG = 40.0    # 경로 진행방향과 차 yaw 허용 차이 (루프 경로의 반대편/교차 구간 제외)


def axis_from_path(path_xy, entry_x, entry_y, entry_yaw):
    """진입 위치 앞쪽 경로에서 직선 터널 축 방향과 직선 끝 거리를 구한다.

    path_xy: Nx2 닫힌 경로(진행 방향 순). entry_yaw: 진입 직전 차 yaw [rad] (경로 진행방향 구분용).
    반환 (axis_bearing[rad], straight_end[m]) 또는 (None, None).
    straight_end 는 진입 위치에서 경로를 따라 잰 거리다.
    """
    P = np.asarray(path_xy, dtype=np.float64)
    n = len(P)
    if n < 10:
        return None, None
    d = np.hypot(P[:, 0] - entry_x, P[:, 1] - entry_y)
    cand = np.where(d <= AXIS_NEAR_M)[0]
    k0 = None
    for k in cand[np.argsort(d[cand])]:
        t = P[(k + 1) % n] - P[k]
        diff = math.atan2(t[1], t[0]) - entry_yaw
        diff = (diff + math.pi) % (2 * math.pi) - math.pi
        if abs(diff) <= math.radians(AXIS_HEADING_TOL_DEG):
            k0 = int(k)
            break
    if k0 is None:
        return None, None
    idx = (k0 + np.arange(0, n)) % n
    Q = P[idx]
    seg = np.hypot(np.diff(Q[:, 0]), np.diff(Q[:, 1]))
    s = np.concatenate([[0.0], np.cumsum(seg)])
    m = s <= 400.0
    Q, s = Q[m], s[m]
    w = 5                                       # 점 간격이 촘촘하므로 5점 창으로 방향 잡음을 줄인다
    b = np.arctan2(Q[w:, 1] - Q[:-w, 1], Q[w:, 0] - Q[:-w, 0])
    sb = s[:-w]
    ref_mask = (sb >= AXIS_REF_S[0]) & (sb <= AXIS_REF_S[1])
    if ref_mask.sum() < 3:
        return None, None
    ref = math.atan2(np.median(np.sin(b[ref_mask])), np.median(np.cos(b[ref_mask])))
    dev = np.degrees(np.abs((b - ref + math.pi) % (2 * math.pi) - math.pi))
    if dev[ref_mask].max() > AXIS_TOL_DEG:
        return None, None                       # 기준 구간 자체가 곧지 않다
    after = np.where((sb > AXIS_REF_S[1]) & (dev > AXIS_TOL_DEG))[0]
    end = float(sb[after[0]]) if len(after) else float(sb[-1])
    if end < AXIS_MIN_STRAIGHT:
        return None, None
    return float(ref), end
