# -*- coding: utf-8 -*-
"""고속도로 추월 판단: 유지 / 왼쪽 / 오른쪽 (좌우 제한 없음). ROS 를 안 쓰는 순수 로직.

지금 스택은 차로 안의 차를 전부 추종한다(decision_core.hpp: Vehicle -> Follow). 그래서 느린 앞차를
끝까지 따라간다. 여기서 차로마다 "낼 수 있는 속도" 와 "옮겨 가도 안전한가" 를 보고 목표 차로를 정한다.
FOT(lib/fot/fot.py)는 그 차로로 가는 궤적만 만든다.

  - 기대 속도: 차로 앞쪽 물체마다 v_o + (간격 - 필요간격)/catch_tau 의 최솟값 (멀리 있는 앞차는 덜 아프다)
  - 안전(gap): change_time 동안 등속 예측으로 앞/뒤 간격 유지, 앞뒤가 뒤바뀌면 거절. 속도 모르는 물체
    (라이다만 잡힌 옆/뒤 차, 속도 0 으로 온다)는 뒤 30 ~ 앞 12 m 안이면 거절 (lane_merge_core.hpp 와 같은 값)
  - 이득 >= change_gain 이고 안전하면 변경(한 번에 한 칸). 변경 중 위험해지고 아직 abort_progress 안이면 복귀
  - 지금 차로가 끝나면(옆 차로는 계속) 이득과 상관없이 나간다. 못 나가면 끝 앞에서 설 속도 상한
    (lane_merge_core.hpp::deadlineSpeedLimit 과 같은 식)
  - 모든 차로가 함께 끝나는 깔때기(톨게이트 앞) funnel_freeze 안, 합쳐지는 중인 차로(중앙 간격 < min_lane_sep)
    로는 새 변경을 안 한다
좌표: 전역경로(lane_table) 기준 s, d(왼쪽 +). 차로 1 = 가장 왼쪽. 속도 m/s.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

NO_LIMIT = 1e6     # behavior::kNoLimit
KEEP, CHANGE = 'KEEP', 'CHANGE'


@dataclass
class LaneObject:
    s: float
    d: float
    v_s: float = 0.0          # 경로 방향 속도
    length: float = 4.6
    width: float = 1.9
    speed_known: bool = True
    static: bool = False      # 콘 등 정지물


@dataclass
class DecisionParams:
    v_des: float = 27.8           # 막히지 않으면 낼 속도 (고속도로 최고속도 100 km/h)
    ego_length: float = 4.635
    ego_width: float = 1.892
    lat_margin: float = 0.3       # 차로 점유 = |d - 차로중앙| < 두 반폭 + 이 값 (걸친 차도 잡는다)
    look_ahead: float = 120.0
    follow_gap: float = 8.0       # 앞차 뒤 필요간격 = follow_gap + follow_headway * v_o
    follow_headway: float = 1.0
    catch_tau: float = 6.0
    change_gain: float = 2.0      # [m/s] 이만큼 빨라야 바꾼다
    left_bias: float = 0.0        # [m/s] 양수면 왼쪽 선호
    hold_after_change: float = 3.0
    min_speed: float = 3.0        # 이보다 느리면(정체) 새 변경 안 함
    min_lane_sep: float = 2.8
    change_time: float = 4.0
    gap_base: float = 3.0         # 범퍼 사이
    headway_front: float = 0.6    # x 자차 속도
    headway_rear: float = 0.8     # x 뒤차 속도
    unknown_behind: float = 30.0
    unknown_ahead: float = 12.0
    settle_tol: float = 0.6
    abort_progress: float = 1.2
    change_timeout: float = 12.0
    end_force_time: float = 8.0   # 남은 길이 < max(end_force_min, 이 시간 x 속도) 면 반드시 나간다
    end_force_min: float = 80.0
    funnel_window: float = 20.0
    funnel_freeze: float = 100.0
    brake_accel: float = 4.5
    deadline_margin: float = 3.0
    stop_dist: float = 1.0


@dataclass
class Decision:
    state: str = KEEP
    cur_lane: Optional[int] = None
    target_lane: Optional[int] = None   # FOT 가 갈 차로 (None = 전역경로)
    v_cruise: float = 0.0               # 목표 차로 기대 속도 (FOT 종방향 목표)
    deadline_limit: float = NO_LIMIT
    reason: str = ''


class OvertakeDecision(object):
    """lanes: lanes()/has(lane, s)/offset(lane, s)/end_s(lane) 를 가진 것 (fot.HighwayLanes)."""

    def __init__(self, lanes, params: Optional[DecisionParams] = None):
        self.lanes, self.p = lanes, params or DecisionParams()
        self.reset()

    def reset(self):
        self.state, self.cur, self.target, self.orig = KEEP, None, None, None
        self.t_start = self.t_last = -1e9

    def lane_of(self, s, d, prev=None, hyst=0.5):
        cands = [(abs(d - self.lanes.offset(l, s)) - (hyst if l == prev else 0.0), l)
                 for l in self.lanes.lanes() if self.lanes.has(l, s)]
        return min(cands)[1] if cands else None

    def _in_lane(self, o, lane):
        L = self.lanes
        if not (L.has(lane, o.s) or L.has(lane, o.s - 30.0)):
            return False
        return abs(o.d - L.offset(lane, o.s)) < 0.5 * (self.p.ego_width + o.width) + self.p.lat_margin

    def _ending(self, lane, s):
        """끝나는데 다른 차로는 계속되는 차로 (= 나가야 한다)."""
        end = self.lanes.end_s(lane)
        return any(l != lane and self.lanes.has(l, s) and self.lanes.end_s(l) > end + self.p.funnel_window
                   for l in self.lanes.lanes())

    def _funnel_near(self, s):
        ends = sorted(self.lanes.end_s(l) for l in self.lanes.lanes() if self.lanes.has(l, s))
        return len(ends) < 2 or (ends[-1] - ends[0] <= self.p.funnel_window and ends[0] - s <= self.p.funnel_freeze)

    def expected_speed(self, lane, s, v, objs):
        p, v_lane = self.p, self.p.v_des
        for o in objs:
            gap = o.s - s - 0.5 * (p.ego_length + o.length)
            if o.s <= s or gap > p.look_ahead or not self._in_lane(o, lane):
                continue
            v_o = max(o.v_s if o.speed_known else min(v, p.v_des), 0.0)
            v_lane = min(v_lane, v_o + max(0.0, gap - p.follow_gap - p.follow_headway * v_o) / p.catch_tau)
        return max(v_lane, 0.0)

    def gap_ok(self, lane, s, v, objs):
        p = self.p
        for o in objs:
            if not self._in_lane(o, lane):
                continue
            g0, reach = o.s - s, 0.5 * (p.ego_length + o.length)
            if not o.speed_known:
                if -p.unknown_behind - reach < g0 < p.unknown_ahead + reach:
                    return False, 'unknown@%.0f' % g0
                continue
            v_o = max(o.v_s, 0.0)
            for k in range(int(p.change_time / 0.25) + 1):
                g = g0 + (v_o - v) * k * 0.25
                need = reach + p.gap_base + (p.headway_front * v if g >= 0.0 else p.headway_rear * v_o)
                if (g0 >= 0.0) != (g >= 0.0) or abs(g) < need:
                    return False, ('front@%.0f' if g0 >= 0.0 else 'rear@%.0f') % g0
        return True, ''

    def _deadline(self, lane, s):
        p, rem = self.p, self.lanes.end_s(lane) - s
        if rem <= p.stop_dist:
            return 0.0
        return math.sqrt(2.0 * p.brake_accel * max(rem - p.deadline_margin, 0.0))

    def update(self, now, s, d, v, objs):
        p, L, dec = self.p, self.lanes, Decision()
        here = self.lane_of(s, d, self.cur)
        if here is None:
            self.reset()
            dec.reason, dec.v_cruise = 'no lane', p.v_des
            return dec
        if self.cur is None or not L.has(self.cur, s):
            self.cur, self.state = here, KEEP

        if self.state == CHANGE:
            prog = abs(d - L.offset(self.orig, s)) if L.has(self.orig, s) else 1e9
            safe, why = self.gap_ok(self.target, s, v, objs)
            done = L.has(self.target, s) and abs(d - L.offset(self.target, s)) <= p.settle_tol
            if done or not L.has(self.target, s) or now - self.t_start > p.change_timeout:
                self.cur = self.target if done else here
                dec.reason = 'change done' if done else 'change ended'
            elif not safe and prog < p.abort_progress and L.has(self.orig, s) and not self._ending(self.orig, s):
                self.cur, dec.reason = self.orig, 'abort (%s)' % why
            else:
                dec.reason = 'changing %d->%d' % (self.orig, self.target)
            if not dec.reason.startswith('changing'):
                self.state, self.t_last = KEEP, now

        if self.state == KEEP:
            cur = self.cur
            ending = self._ending(cur, s)
            rem = L.end_s(cur) - s
            force = ending and rem < max(p.end_force_min, p.end_force_time * v)
            cost_cur = p.v_des - self.expected_speed(cur, s, v, objs)
            best = None
            for lane, bias in ((cur - 1, p.left_bias), (cur + 1, 0.0)):
                if lane not in L.lanes() or not L.has(lane, s):
                    continue
                look = s + max(v * p.change_time, 20.0)
                sep = min(abs(L.offset(lane, x) - L.offset(cur, x)) for x in (s, look))
                if self._ending(lane, s) and L.end_s(lane) - s < max(p.end_force_min, p.end_force_time * v):
                    continue
                if not force and (sep < p.min_lane_sep or self._funnel_near(s)):
                    continue
                if not self.gap_ok(lane, s, v, objs)[0]:
                    continue
                cost = p.v_des - self.expected_speed(lane, s, v, objs) - bias
                if best is None or cost < best[0]:
                    best = (cost, lane)
            rested = now - self.t_last >= p.hold_after_change
            if best and (force or (rested and v >= p.min_speed and cost_cur - best[0] >= p.change_gain)):
                self.state, self.orig, self.target, self.t_start = CHANGE, cur, best[1], now
                dec.reason = ('lane %d ends in %.0fm -> %d' % (cur, rem, best[1]) if force else
                              'overtake %d->%d (+%.1f m/s)' % (cur, best[1], cost_cur - best[0]))
            else:
                dec.reason = dec.reason or ('keep (lane ends, no gap)' if force else 'keep')
                if ending:
                    dec.deadline_limit = self._deadline(cur, s)

        dec.state, dec.cur_lane = self.state, self.cur
        dec.target_lane = self.target if self.state == CHANGE else self.cur
        dec.v_cruise = min(p.v_des, self.expected_speed(dec.target_lane, s, v, objs))
        return dec
