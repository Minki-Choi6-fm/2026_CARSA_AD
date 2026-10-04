# -*- coding: utf-8 -*-
"""내 경로에 끼어드는 차를 찾는다 (구간 구분 없는 일반 판단). ROS 를 안 쓰는 순수 로직.

배경 (2026-10-01)
  회전교차로/고속도로/교차로마다 따로 구간표와 노드를 만드는 대신, 어디서나 같은 질문 하나만 한다:
    "각 차가 앞으로 몇 초 동안 어디로 갈 것이며, 내가 이 경로를 이 속도로 가면 그 시간에 부딪히나?"
  차선 인지는 쓰지 않는다. 상대 차의 과거 움직임(속도 방향/회전율)과 내 경로만 쓴다.

방식
  1) 예측: 상대 차는 속도 크기를 유지하고 방향은 추정한 회전율로 돈다 (등속 회전 모델).
     회전율 = 최근 hist_s 초의 속도 방향 변화. 회전교차로 링을 도는 차가 휘는 걸 잡는다.
  2) 내 경로를 속도 v 로 가는 경우의 시간별 위치를 만들고, 상대 차 상자와 겹치는지 본다.
  3) 속도 후보(상한부터 0 까지)를 위에서부터 시험해서 겹치지 않는 첫 속도를 허용속도로 낸다.
     -> "충돌 안 하고 더 빨리 갈 수 있으면 더 빨리", 겹치면 "그 차가 지나갈 때까지 늦춘다".

한계: 갑자기 꺾거나 정지에서 출발하는 차는 과거 움직임으로 못 맞힌다 (여유 거리/시간으로 대응).
"""
import math
from collections import deque

NO_LIMIT = 1e6   # behavior_fsm 의 behavior::kNoLimit 과 같은 값


class ConflictParams(object):
    def __init__(self):
        self.horizon = 6.0          # [s] 예측 시간
        self.dt = 0.25              # [s] 시간 간격
        self.ego_half_len = 2.4     # [m]
        self.ego_half_wid = 1.0     # [m]
        self.margin = 0.4           # [m] 상자 사이 여유 (옆/뒤)
        self.front_base = 1.5       # [m] 앞쪽 여유 기본값
        self.front_headway = 0.5    # [s] 앞쪽 여유 = front_base + front_headway * v
        self.a_go = 2.0             # [m/s^2] 가속 가정
        self.a_brake = 3.0          # [m/s^2] 감속 가정 (이보다 급한 감속이 필요하면 불가능으로 본다)
        self.v_cap = 16.7           # [m/s] 속도 후보 상한
        self.v_step = 1.5           # [m/s] 속도 후보 간격
        self.hist_s = 1.0           # [s] 회전율 추정에 쓰는 기록 길이
        self.turn_min_speed = 2.0   # [m/s] 이보다 느리면 회전율을 추정하지 않는다
        self.max_turn = 1.0         # [rad/s]
        self.obj_min_len = 3.0      # [m] 트래킹 상자 크기 하한 (노이즈로 작게 나올 때)
        self.obj_min_wid = 1.6
        self.min_speed_moving = 0.5 # [m/s] 이보다 느리면 정지한 차


def wrap(a):
    while a > math.pi:
        a -= 2 * math.pi
    while a < -math.pi:
        a += 2 * math.pi
    return a


class Track(object):
    """물체 하나의 최근 속도 기록 -> 회전율."""
    def __init__(self):
        self.hist = deque()     # (t, vx, vy)
        self.omega = 0.0

    def update(self, t, vx, vy, p):
        self.hist.append((t, vx, vy))
        while self.hist and t - self.hist[0][0] > p.hist_s:
            self.hist.popleft()
        speed = math.hypot(vx, vy)
        if len(self.hist) >= 2 and speed >= p.turn_min_speed:
            t0, vx0, vy0 = self.hist[0]
            dt = t - t0
            if dt >= 0.3 and math.hypot(vx0, vy0) >= p.turn_min_speed:
                w = wrap(math.atan2(vy, vx) - math.atan2(vy0, vx0)) / dt
                w = max(-p.max_turn, min(p.max_turn, w))
                self.omega = 0.5 * self.omega + 0.5 * w
        else:
            self.omega *= 0.5
        return self.omega


def predict(x, y, vx, vy, omega, t):
    """t[s] 뒤 (x, y, heading). 속도 크기 유지, 방향은 omega 로 돈다."""
    v = math.hypot(vx, vy)
    th = math.atan2(vy, vx)
    if v < 1e-6:
        return x, y, th
    if abs(omega) < 1e-3:
        return x + vx * t, y + vy * t, th
    th2 = th + omega * t
    return (x + v / omega * (math.sin(th2) - math.sin(th)),
            y - v / omega * (math.cos(th2) - math.cos(th)),
            th2)


class Obj(object):
    def __init__(self, oid, x, y, vx, vy, length, width, yaw=0.0, omega=0.0):
        self.id, self.x, self.y, self.vx, self.vy = oid, x, y, vx, vy
        self.length, self.width, self.yaw, self.omega = length, width, yaw, omega


class EgoPath(object):
    """경로 폴리라인 + 누적거리. 처음 점이 s=0 (자차 위치 부근)."""
    def __init__(self, pts):
        self.pts = [(float(x), float(y)) for x, y in pts]
        self.cum = [0.0]
        for i in range(1, len(self.pts)):
            self.cum.append(self.cum[-1] + math.hypot(self.pts[i][0] - self.pts[i - 1][0],
                                                      self.pts[i][1] - self.pts[i - 1][1]))
        self.length = self.cum[-1] if self.pts else 0.0

    def at(self, s):
        """(x, y, heading). 끝을 넘으면 마지막 방향으로 직선 연장."""
        if len(self.pts) < 2:
            x, y = self.pts[0] if self.pts else (0.0, 0.0)
            return x, y, 0.0
        if s <= 0.0:
            s = 0.0
        if s >= self.length:
            i = len(self.pts) - 2
            x1, y1 = self.pts[-1]
            th = math.atan2(self.pts[-1][1] - self.pts[i][1], self.pts[-1][0] - self.pts[i][0])
            ext = s - self.length
            return x1 + ext * math.cos(th), y1 + ext * math.sin(th), th
        lo, hi = 0, len(self.cum) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if self.cum[mid] <= s:
                lo = mid
            else:
                hi = mid
        seg = (self.cum[hi] - self.cum[lo]) or 1e-9
        t = (s - self.cum[lo]) / seg
        x = self.pts[lo][0] + t * (self.pts[hi][0] - self.pts[lo][0])
        y = self.pts[lo][1] + t * (self.pts[hi][1] - self.pts[lo][1])
        return x, y, math.atan2(self.pts[hi][1] - self.pts[lo][1], self.pts[hi][0] - self.pts[lo][0])


def _rect_corners(cx, cy, th, front, back, half_w):
    c, s = math.cos(th), math.sin(th)
    out = []
    for lx, ly in ((front, half_w), (front, -half_w), (-back, -half_w), (-back, half_w)):
        out.append((cx + lx * c - ly * s, cy + lx * s + ly * c))
    return out


def _overlap(a, b):
    """두 볼록 사각형(꼭짓점 4개)이 겹치는가 (분리축 정리)."""
    for poly in (a, b):
        for i in range(4):
            x1, y1 = poly[i]
            x2, y2 = poly[(i + 1) % 4]
            nx, ny = -(y2 - y1), x2 - x1
            pa = [nx * px + ny * py for px, py in a]
            pb = [nx * px + ny * py for px, py in b]
            if max(pa) < min(pb) or max(pb) < min(pa):
                return False
    return True


def ego_s_profile(v0, v_target, p, t):
    """시각 t 까지 간 거리. v0 에서 v_target 으로 a_go/a_brake 로 가고 그 뒤 일정."""
    if v_target >= v0:
        a = p.a_go
        t_acc = (v_target - v0) / a if a > 0 else 0.0
        if t <= t_acc:
            return v0 * t + 0.5 * a * t * t
        return v0 * t_acc + 0.5 * a * t_acc * t_acc + v_target * (t - t_acc)
    a = p.a_brake
    t_dec = (v0 - v_target) / a
    if t <= t_dec:
        return v0 * t - 0.5 * a * t * t
    return v0 * t_dec - 0.5 * a * t_dec * t_dec + v_target * (t - t_dec)


def first_conflict(path, v0, v_target, objs, p):
    """이 속도 계획으로 가면 처음 부딪히는 (t, 물체 id, 경로위치 s) 또는 None."""
    if v_target < v0 and (v0 - v_target) > p.a_brake * p.horizon:
        return None
    n = int(p.horizon / p.dt) + 1
    ego_front = p.ego_half_len + p.front_base + p.front_headway * max(v0, v_target)
    for k in range(n):
        t = k * p.dt
        s = ego_s_profile(v0, v_target, p, t)
        ex, ey, eth = path.at(s)
        ego_poly = _rect_corners(ex, ey, eth, ego_front, p.ego_half_len + p.margin,
                                 p.ego_half_wid + p.margin)
        for o in objs:
            ox, oy, oth = predict(o.x, o.y, o.vx, o.vy, o.omega, t)
            if math.hypot(o.vx, o.vy) < p.min_speed_moving:
                oth = o.yaw
            half_l = max(o.length, p.obj_min_len) / 2.0
            half_w = max(o.width, p.obj_min_wid) / 2.0
            obj_poly = _rect_corners(ox, oy, oth, half_l + p.margin, half_l + p.margin,
                                     half_w + p.margin)
            if _overlap(ego_poly, obj_poly):
                return t, o.id, s
    return None


def safe_speed(path, v0, objs, p, v_cap=None):
    """부딪히지 않는 가장 빠른 속도 [m/s] 와 그 속도를 막는 첫 충돌 정보.

    반환 (limit, blocker) - limit 이 v_cap 이면 제한 없음(blocker None).
    limit 이 0 이면 어느 속도도 안전하지 않다(정지가 최선).
    blocker 는 v_cap 으로 갔을 때의 첫 충돌 (t, id, s).
    """
    cap = p.v_cap if v_cap is None else v_cap
    blocker = first_conflict(path, v0, cap, objs, p)
    if blocker is None:
        return cap, None
    v = cap - p.v_step
    while v > 0.0:
        if first_conflict(path, v0, v, objs, p) is None:
            return v, blocker
        v -= p.v_step
    if first_conflict(path, v0, 0.0, objs, p) is None:
        return 0.0, blocker
    return 0.0, blocker
