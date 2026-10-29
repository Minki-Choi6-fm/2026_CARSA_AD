# -*- coding: utf-8 -*-
"""위치(map) -> 고속도로 차로 번호. ROS 를 안 쓰는 순수 로직.

lane_table.csv(전역경로 웨이포인트)에서 (s, d)를 구하고, lane_profile.csv(차로별 측량 중앙 오프셋)로 그 d 가 어느 차로인지 판정한다.
lane_path_fusion 이 쓰는 것과 같은 파일/같은 s 기준이다(lane_select.LaneProfileTable, current_lane 재사용).
고속도로 밖이거나 전역경로에서 20 m 넘게 떨어졌으면 None - 호출하는 쪽은 None 이면 아무것도 바꾸지 않는다.
"""
import csv
import math

from lib.lane_select import LaneProfileTable, current_lane


class LaneMembership(object):
    def __init__(self, lane_table_csv, lane_profile_csv):
        self.xy = []
        self.cum = []
        self.profile = LaneProfileTable()
        try:
            with open(lane_table_csv) as f:
                self.xy = [(float(r['x']), float(r['y'])) for r in csv.DictReader(f)]
        except (IOError, OSError, KeyError, ValueError):
            self.xy = []
        c = 0.0
        for i, (x, y) in enumerate(self.xy):
            if i > 0:
                c += math.hypot(x - self.xy[i - 1][0], y - self.xy[i - 1][1])
            self.cum.append(c)
        self.ok = bool(self.xy) and self.profile.load(lane_profile_csv)

    def s_and_d(self, x, y):
        """(s, d[좌+]) 또는 None (전역경로에서 20 m 넘게 떨어짐)."""
        if not self.xy:
            return None
        best, bd = 0, 1e18
        for i, (px, py) in enumerate(self.xy):
            d2 = (px - x) ** 2 + (py - y) ** 2
            if d2 < bd:
                bd, best = d2, i
        if bd > 400.0:
            return None
        a, b = max(0, best - 1), min(len(self.xy) - 1, best + 1)
        tx, ty = self.xy[b][0] - self.xy[a][0], self.xy[b][1] - self.xy[a][1]
        tl = math.hypot(tx, ty) or 1.0
        dx, dy = x - self.xy[best][0], y - self.xy[best][1]
        return self.cum[best], (tx / tl) * dy - (ty / tl) * dx

    def heading_at(self, x, y):
        """전역경로(도로) 접선 방향 [rad]. 고속도로 안(차로를 아는 곳)에서만, 아니면 None."""
        if not self.ok:
            return None
        sd = self.s_and_d(x, y)
        if sd is None or current_lane(self.profile, sd[0], sd[1], None, p_hyst=0.0) is None:
            return None
        best, bd = 0, 1e18
        for i, (px, py) in enumerate(self.xy):
            d2 = (px - x) ** 2 + (py - y) ** 2
            if d2 < bd:
                bd, best = d2, i
        a, b = max(0, best - 1), min(len(self.xy) - 1, best + 1)
        return math.atan2(self.xy[b][1] - self.xy[a][1], self.xy[b][0] - self.xy[a][0])

    def lane_of(self, x, y):
        """고속도로 차로 번호(4~1) 또는 None."""
        if not self.ok:
            return None
        sd = self.s_and_d(x, y)
        if sd is None:
            return None
        return current_lane(self.profile, sd[0], sd[1], None, p_hyst=0.0)


class MergeStable(object):
    """차로 변경(합류)이 최근에 있었는가. lattice 가 /lane_merge/target_lane 으로 목표 차로를 알린다(0 또는 현재 차로와 같으면 합류 중 아님).
    합류가 끝난 뒤 hold_s 가 지나야 안정으로 본다 - 합류 직전/직후에는 옆 차로 차가 곧 내 차로 차가 될 수 있다.

    방향별로 따로 센다 (2026-10-29): 차로 번호가 클수록 오른쪽이다. 왼쪽으로 합류하는 중(목표 < 현재)이면 오른쪽 이웃 차는 경로와 멀어지는
    쪽이라 위험하지 않으므로 stable_side(t, +1)은 바로 True 가 될 수 있다. 반대로 오른쪽으로 합류 중이면 오른쪽 이웃 차는 hold_s 동안 제외하지 않는다.
    side: +1 = 오른쪽 차로의 차, -1 = 왼쪽 차로의 차."""
    def __init__(self, hold_s=1.5):
        self.hold_s = hold_s
        self.last_merge_t = None       # 방향 상관없이 마지막 합류 시각
        self.last_side_t = {+1: None, -1: None}   # +1: 오른쪽으로 합류한 마지막 시각, -1: 왼쪽으로
        self.seen = False

    def update(self, t, ego_lane, target_lane):
        """target_lane: /lane_merge/target_lane 값 또는 None(못 받음). ego_lane: 자차 차로 또는 None."""
        if target_lane is None or ego_lane is None:
            self.last_merge_t = t          # 모르면 합류 중으로 본다 (보수적)
            self.last_side_t = {+1: t, -1: t}
            return
        self.seen = True
        if target_lane in (1, 2, 3, 4) and target_lane != ego_lane:
            self.last_merge_t = t
            self.last_side_t[+1 if target_lane > ego_lane else -1] = t

    def note_path(self, t, ego_lane, lo, hi):
        """경로 자체가 향한 방향도 기록한다. target_lane 신호는 합류 계획이 틱마다 흔들릴 때 놓칠 수 있는데, 경로는 틱마다 오른쪽으로 갔다
        돌아오기도 한다(lap_merge_5 248~249초). lo/hi: 경로가 앞쪽에서 지나는 차로 번호의 최소/최대."""
        if ego_lane is None:
            return
        if hi > ego_lane:
            self.last_side_t[+1] = t
        if lo < ego_lane:
            self.last_side_t[-1] = t

    def stable(self, t):
        if not self.seen:
            return False
        return self.last_merge_t is None or (t - self.last_merge_t) >= self.hold_s

    def stable_side(self, t, side):
        """side 쪽 이웃 차를 예외로 봐도 되는가: 그 쪽(side)으로 합류한 지 hold_s 가 지났다. 반대쪽 합류는 상관없다."""
        if not self.seen:
            return False
        last = self.last_side_t.get(+1 if side > 0 else -1)
        return last is None or (t - last) >= self.hold_s
