# -*- coding: utf-8 -*-
"""차량 추적 속도의 급변을 막는다 (ROS 불필요).

왜 필요한가 (2026-10-28)
  서 있는 차도 라이다 박스 중심이 보이는 면에 따라 흔들려서 추적 속도가 1 -> 7 -> 2 km/h 처럼 튄다. 실제 차는 한 프레임(0.1초)에
  그만큼 속도를 바꿀 수 없다. 그래서 칼만필터 출력 속도를 그대로 내보내지 않고 두 가지로 걸러서 낸다.

    1. 가속도 한계: 발행 속도는 시간당 변화량이 물리 한계(올라갈 때 A_UP, 내려갈 때 A_DOWN)를 넘지 못한다.
       내려갈 때를 더 느슨하게 둔 이유: 앞차 급제동을 늦게 따라가면 추종 거리가 짧아져 위험하다.
    2. 정지 고정(latch): 창(WINDOW_S) 동안 위치가 STATIC_DISP 안에서만 움직였으면 서 있는 차로 보고 속도 0.
       박스 중심 흔들림은 크기가 한정돼 있지만 실제로 움직이는 차는 이동거리가 계속 커지므로, 이동거리가 RELEASE_DISP 를
       넘으면 풀린다.

  새로 잡힌 트랙은 처음 WARMUP_HITS 번 갱신 동안 제한하지 않는다(100 km/h 로 오는 차를 처음 볼 때 속도를 천천히 올리면 위험하다).
"""
import math
from collections import deque


class Params(object):
    def __init__(self):
        self.enabled = True
        self.a_up = 3.0          # [m/s^2] 승용차 가속 한계 정도 - 이보다 빨리 속도가 오르면 측정 흔들림으로 본다
        self.a_down = 8.0        # [m/s^2] 급제동 한계 정도
        self.warmup_hits = 8     # 새 트랙은 이 횟수까지 제한 없이 속도를 받는다
        self.window_s = 1.5      # [s] 정지 판정에 쓰는 시간 창
        self.static_disp = 1.0   # [m] 창 동안 위치 범위(가로/세로 폭의 대각선)가 이보다 작으면 정지
        self.release_disp = 1.2  # [m] 정지로 고정된 뒤 기준점에서 이만큼 벗어나면 풀린다


class SpeedGuard(object):
    def __init__(self, params, vx, vy):
        self.p = params
        self.vx, self.vy = vx, vy          # 발행할 속도
        self.ax, self.ay = 0.0, 0.0        # 발행할 가속도(속도 변화에서 계산)
        self.latched = False
        self.anchor = None
        self.n = 0
        self.last_t = None
        self.win = deque()                 # (t, x, y)

    def _window_range(self):
        xs = [w[1] for w in self.win]
        ys = [w[2] for w in self.win]
        return math.hypot(max(xs) - min(xs), max(ys) - min(ys))

    def update(self, t, x, y, raw_vx, raw_vy):
        """칼만 갱신 직후 호출. 반환 (vx, vy, ax, ay) - 발행할 값."""
        p = self.p
        self.n += 1
        self.win.append((t, x, y))
        while self.win and t - self.win[0][0] > p.window_s:
            self.win.popleft()
        dt = max(t - self.last_t, 1e-3) if self.last_t is not None else 0.1
        self.last_t = t
        old_vx, old_vy = self.vx, self.vy

        if not p.enabled or self.n <= p.warmup_hits:
            self.vx, self.vy = raw_vx, raw_vy
            self.latched = False
        else:
            if not self.latched:
                if t - self.win[0][0] >= 0.9 * p.window_s and self._window_range() < p.static_disp:
                    self.latched = True
                    self.anchor = (sum(w[1] for w in self.win) / len(self.win), sum(w[2] for w in self.win) / len(self.win))
            elif math.hypot(x - self.anchor[0], y - self.anchor[1]) > p.release_disp:
                self.latched = False
                self.win.clear()
                self.win.append((t, x, y))
            if self.latched:
                self.vx, self.vy = 0.0, 0.0
            else:
                dvx, dvy = raw_vx - self.vx, raw_vy - self.vy
                rising = math.hypot(raw_vx, raw_vy) > math.hypot(self.vx, self.vy)
                lim = (p.a_up if rising else p.a_down) * dt
                d = math.hypot(dvx, dvy)
                if d > lim:
                    dvx, dvy = dvx * lim / d, dvy * lim / d
                self.vx += dvx
                self.vy += dvy
        self.ax, self.ay = (self.vx - old_vx) / dt, (self.vy - old_vy) / dt
        return self.vx, self.vy, self.ax, self.ay
