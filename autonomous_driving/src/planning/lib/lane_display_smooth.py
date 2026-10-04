# -*- coding: utf-8 -*-
"""RViz 에 그리는 차선만 시간 평활화한다. ROS 를 안 쓰는 순수 로직.

차가 피치/롤을 타면 카메라가 준 다항식 계수와 범위(x_min/x_max)가 프레임마다 출렁여서
차선이 늘었다 줄었다 흔들려 보인다. 제어는 원본 값을 그대로 쓰고, 이 모듈은 "그림" 에만 쓴다.

방식: 선마다 추적(track)을 하나씩 두고 계수/범위를 지수이동평균(EMA)한다.
  - 새 선은 base_link 에서 c0(횡위치)가 가장 가까운 추적에 붙인다(차이 assoc_m 이내).
  - 붙을 추적이 없으면 새 추적을 만든다(첫 프레임은 평활 없이 그대로).
  - 일정 시간 안 보이면 추적을 버린다.
  - 직전과 c0 가 jump_m 넘게 달라지면 같은 선이 아니라 보고 새로 시작한다.
"""


class _Track(object):
    def __init__(self, coeff, x_min, x_max, now):
        self.coeff = list(coeff)
        self.x_min = x_min
        self.x_max = x_max
        self.last = now


class LineSmoother(object):
    def __init__(self, alpha=0.25, assoc_m=0.8, jump_m=1.5, timeout=0.6):
        self.alpha, self.assoc_m, self.jump_m, self.timeout = alpha, assoc_m, jump_m, timeout
        self.tracks = []

    def _blend(self, tr, coeff, x_min, x_max, now):
        a = self.alpha
        tr.coeff = [t + a * (c - t) for t, c in zip(tr.coeff, coeff)]
        tr.x_min += a * (x_min - tr.x_min)
        tr.x_max += a * (x_max - tr.x_max)
        tr.last = now

    def update(self, lines, now):
        """lines: .coeff[4], .x_min, .x_max 를 가진 선 목록. 반환: 같은 순서의 (coeff, x_min, x_max)."""
        self.tracks = [t for t in self.tracks if now - t.last <= self.timeout]
        used = set()
        out = []
        for ln in lines:
            best, bd = None, self.assoc_m
            for i, tr in enumerate(self.tracks):
                if i in used:
                    continue
                d = abs(tr.coeff[0] - ln.coeff[0])
                if d < bd:
                    best, bd = i, d
            if best is None or bd > self.jump_m:
                tr = _Track(ln.coeff, ln.x_min, ln.x_max, now)
                self.tracks.append(tr)
                used.add(len(self.tracks) - 1)
            else:
                tr = self.tracks[best]
                used.add(best)
                self._blend(tr, ln.coeff, ln.x_min, ln.x_max, now)
            out.append((list(tr.coeff), tr.x_min, tr.x_max))
        return out
