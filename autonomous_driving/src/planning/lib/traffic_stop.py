"""ROS-independent fixed-route stop supervisor. Units: seconds, metres, m/s.

Consumes NEW camera measurements, never detector-held colors. The route selects
the rule, so stale legacy /light_index parameters cannot permit a left turn.
"""
import csv
import math
from lib.traffic_light_limit import LimitParams, NO_LIMIT, allowed_speed, next_stop_line


def load_stops(path):
    with open(path) as stream:
        rows = list(csv.DictReader(stream))
    stops = []
    for row in rows:
        s, index = float(row['route_pos_m']), int(row['light_index'])
        flag = row['enforce_stop'].strip().lower()
        if not math.isfinite(s) or s < 0 or index not in (1, 2, 3, 4):
            raise ValueError('Invalid traffic stop position or rule')
        if flag not in ('true', 'false'):
            raise ValueError('Invalid enforce_stop')
        if flag == 'true':
            stops.append((s, row['tl_id'], index))
    if not stops or len({r[0] for r in stops}) != len(stops):
        raise ValueError('Empty or duplicate traffic stops')
    return sorted(stops)


def permitted(index, colors):
    colors = set(colors)
    if not colors or not colors <= {'RED', 'YELLOW', 'GREEN', 'GREEN_ARROW_LEFT'}:
        return False
    if index == 4:
        return 'GREEN_ARROW_LEFT' in colors
    if colors & {'RED', 'YELLOW'}:
        return False
    if index in (1, 2):
        return 'GREEN' in colors
    return index == 3 and bool(colors & {'GREEN', 'GREEN_ARROW_LEFT'})


class TrafficStop:
    def __init__(self, stops, loop_length, params=None, timeout=0.5,
                 go_confirm=0.5, pass_margin=5.0, max_position_step=10.0):
        self.params = params or LimitParams()
        values = (loop_length, self.params.brake_accel, self.params.stop_margin,
                  self.params.lookahead, timeout, go_confirm, pass_margin,
                  max_position_step)
        if any(not math.isfinite(x) or x <= 0 for x in values):
            raise ValueError('Traffic stop parameters must be positive and finite')
        if self.params.stop_margin >= self.params.lookahead:
            raise ValueError('stop_margin must be smaller than lookahead')
        if not stops or any(not 0 <= row[0] < loop_length for row in stops):
            raise ValueError('Stop outside route')
        self.stops, self.loop = stops, loop_length
        self.timeout, self.go_confirm = timeout, go_confirm
        self.pass_margin, self.max_position_step = pass_margin, max_position_step
        self.target = None
        self.s = self.position_stamp = self.observation_stamp = None
        self.go_since = None
        self.go_samples = 0
        self.holding = self.committed = False
        self.fault = None
        self.state = 'WAIT_ODOM'
        self.distance = None

    def reset_observation(self):
        self.go_since = self.observation_stamp = None
        self.go_samples = 0

    def update_position(self, s, stamp):
        if not math.isfinite(s) or not math.isfinite(stamp):
            self.fault = 'INVALID_POSITION'
            return
        s %= self.loop
        if self.position_stamp is not None:
            if stamp < self.position_stamp:
                self.fault = 'CLOCK_RESET'
                return
            step = (s - self.s + self.loop / 2) % self.loop - self.loop / 2
            if abs(step) > self.max_position_step:
                self.fault = 'POSITION_JUMP'
                return
        self.s, self.position_stamp = s, stamp

    def observe(self, colors, stamp, now):
        if (not math.isfinite(stamp) or not 0 <= now - stamp <= self.timeout
                or (self.observation_stamp is not None and stamp <= self.observation_stamp)):
            self.go_since, self.go_samples = None, 0
            return
        continuous = (self.observation_stamp is not None
                      and stamp - self.observation_stamp <= self.timeout)
        self.observation_stamp = stamp
        if (self.target is None or self.position_stamp is None
                or not 0 <= now - self.position_stamp <= self.timeout
                or not permitted(self.stops[self.target][2], colors)):
            self.go_since, self.go_samples = None, 0
            return
        if self.go_since is None or not continuous:
            self.go_since, self.go_samples = stamp, 0
        self.go_samples += 1

    def tick(self, now):
        if self.fault:
            self.state = self.fault
            return 0.0
        if self.position_stamp is None or not 0 <= now - self.position_stamp <= self.timeout:
            self.reset_observation()
            self.state = 'WAIT_ODOM' if self.position_stamp is None else 'STALE_ODOM'
            return 0.0
        if self.target is None:
            index, distance = next_stop_line(self.s, [r[0] for r in self.stops], self.loop)
            if distance > self.params.lookahead:
                self.state, self.distance = 'CRUISE', distance
                return NO_LIMIT
            self.target = index
            self.reset_observation()
        self.distance = (self.stops[self.target][0] - self.s + self.loop / 2) % self.loop - self.loop / 2
        index = self.stops[self.target][2]
        # 4번은 정지선 1m 앞에서 통과 확정(신호등 소실 대비). 다른 인덱스는 정지선을 넘을 때 확정.
        # 단 첫 GO 가 확인되면 아래에서 모든 신호가 즉시 확정된다.
        commit_distance = 1.0 if index == 4 else 0.0
        crossed = self.distance <= commit_distance if index == 4 else self.distance < 0.0
        if crossed and self.state == 'GO':
            self.committed = True
        fresh = (self.observation_stamp is not None
                 and 0 <= now - self.observation_stamp <= self.timeout)
        # 새 프레임 하나에서 통행 허용 신호가 확인되면 즉시 GO.
        # go_confirm은 기존 호출부와의 호환성을 위해서만 남겨 둔다.
        go = fresh and self.go_since is not None
        if not fresh:
            self.go_since, self.go_samples = None, 0
        # 처음 GO가 확인되면 같은 tick에서 통과를 확정한다(2026-10-04: 4번만이던 것을 모든 신호로 넓힘).
        # 확정 전에는 출발 후 몇 m 가서 신호등이 시야에서 사라지면 빈 관측이 와서 통행 허용이 취소되고,
        # 정지선 stop_margin 안이라 다시 HOLD 로 돌아가 신호를 못 본 채 영구 정지한다(2번 신호에서 재현).
        if go:
            self.committed = True
            self.holding = False
        if self.committed:
            self.state = 'PASSING'
            if self.distance <= -self.pass_margin:
                self.target = None
                self.committed = self.holding = False
                self.reset_observation()
            return NO_LIMIT
        if go:
            self.holding = False
            self.state = 'GO'
            if self.distance < 0:
                self.committed = True
            return NO_LIMIT
        if self.distance <= self.params.stop_margin:
            self.holding = True
        if self.holding:
            self.state = 'HOLD'
            return 0.0
        self.state = 'BRAKING' if fresh else 'UNKNOWN_BRAKING'
        return allowed_speed('STOP', self.distance, self.params)
