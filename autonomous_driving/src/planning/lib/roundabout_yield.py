# -*- coding: utf-8 -*-
"""회전교차로 진입 양보 판단. ROS 를 안 쓰는 순수 로직 (traffic_light_limit.py 와 같은 이유).

문제 (2026-10-01)
  우리 차의 앞차 감지(acc_core::selectLead)는 "이미 내 주행 통로에 올라온 차" 만 본다.
  회전교차로에서는 링을 돌아오던 차가 우리 경로에 들어서는 순간까지 안 보여서, 타이밍이
  맞으면 지나가고 틀리면 부딪혔다.

방식: "합류점에 누가 먼저, 언제 도착하나" 를 비교한다
  우리 경로는 남쪽 진입로에서 올라와 링의 한 모서리(합류점)에서 링에 합류하고 곧바로 나간다.
  부딪힐 수 있는 곳은 그 합류점 하나다. 링을 도는 차(링크 폴리라인 위의 차)는
    합류점까지 남은 거리 r, 링 진행방향 속도 v  ->  합류점 점유 시간대 [t_in, t_out]
  우리 차는 지금 속도에서 가속해서 가면 합류점을 점유하는 시간대 [e_in, e_out].
  두 시간대가 (여유 시간 포함) 안 겹치면 진입한다.
    - 우리가 먼저 지나가고도 여유가 남는다  (e_out + 여유 <= t_in)
    - 상대가 지나간 뒤에 우리가 도착한다    (t_out + 여유 <= e_in)
  하나라도 겹치면 정지선 앞에서 기다린다. "충돌 안 하고 더 빨리 갈 수 있으면 먼저 들어간다"
  가 이 비교 하나로 나온다.

상대 속도는 /Object_topic 에 안 들어온다. 트래킹 노드(/perception/tracked_objects)의 칼만
속도(map 프레임 m/s)를 그대로 쓴다.
"""
import math

NO_LIMIT = 1e6   # behavior_fsm 의 behavior::kNoLimit 과 같은 값 (inf 쓰면 NaN)


class RoundaboutParams(object):
    def __init__(self):
        self.zone_r = 3.0          # [m] 합류점 충돌 영역 반경
        self.half_len = 2.2        # [m] 차 반길이 (우리/상대 공통)
        self.lane_tol = 3.5        # [m] 링크 폴리라인에서 이만큼 안이면 "그 링 위의 차"
        self.min_speed = 0.5       # [m/s] 이보다 느리면 정지한 차로 본다
        self.headway = 1.0         # [s] 시간대 사이 최소 여유
        self.a_go = 2.0            # [m/s^2] 진입 때 우리 가속도 가정
        self.v_pass = 6.0          # [m/s] 진입 후 통과 속도 가정 (이미 더 빠르면 그 속도)
        self.static_block = 8.0    # [m] 정지한 차가 합류점 이만큼 안이면 막힘
        self.occupy_r = 5.0        # [m] 링 밖에서 합류점 이만큼 안에 있는 차는 점유로 본다
        self.brake_accel = 2.0     # [m/s^2] 정지선 앞 감속
        self.stop_margin = 1.0     # [m] 정지선 앞 이만큼 앞에서 선다


class Polyline(object):
    """링크들을 이어 만든 선. 끝점이 합류점이다."""
    def __init__(self, pts):
        self.pts = [(float(x), float(y)) for x, y in pts]
        self.cum = [0.0]
        for i in range(1, len(self.pts)):
            self.cum.append(self.cum[-1] + math.hypot(self.pts[i][0] - self.pts[i - 1][0],
                                                      self.pts[i][1] - self.pts[i - 1][1]))
        self.length = self.cum[-1]

    def project(self, x, y):
        """(선 시작부터의 거리 s, 선까지 횡거리 |d|, 진행방향 단위벡터)."""
        best = None
        for i in range(len(self.pts) - 1):
            ax, ay = self.pts[i]
            bx, by = self.pts[i + 1]
            vx, vy = bx - ax, by - ay
            l2 = vx * vx + vy * vy
            if l2 < 1e-12:
                continue
            t = max(0.0, min(1.0, ((x - ax) * vx + (y - ay) * vy) / l2))
            px, py = ax + t * vx, ay + t * vy
            d = math.hypot(x - px, y - py)
            if best is None or d < best[0]:
                l = math.sqrt(l2)
                best = (d, self.cum[i] + t * l, (vx / l, vy / l))
        if best is None:
            return 0.0, float('inf'), (1.0, 0.0)
        return best[1], best[0], best[2]


class Npc(object):
    def __init__(self, x, y, vx, vy):
        self.x, self.y, self.vx, self.vy = x, y, vx, vy


def time_to_travel(d, v0, p):
    """거리 d[m] 를 v0[m/s] 에서 출발해 a_go 로 가속(상한 max(v_pass, v0))하며 가는 데 걸리는 시간[s]."""
    if d <= 0.0:
        return 0.0
    v0 = max(0.0, v0)
    vmax = max(p.v_pass, v0)
    d_acc = (vmax * vmax - v0 * v0) / (2.0 * p.a_go)
    if d <= d_acc:
        return (-v0 + math.sqrt(v0 * v0 + 2.0 * p.a_go * d)) / p.a_go
    return (vmax - v0) / p.a_go + (d - d_acc) / vmax


def evaluate(ego_dist_to_merge, ego_v, merge_xy, approaches, npcs, p):
    """지금 진입해도 되는가.

    ego_dist_to_merge : 우리 경로를 따라 합류점까지 남은 거리 [m]
    approaches        : [Polyline] 링을 도는 차가 합류점으로 오는 선들 (끝점 = 합류점)
    반환 (ok, reason). reason 은 막힌 이유(디버그/로그용).
    """
    reach = p.zone_r + p.half_len
    e_in = time_to_travel(ego_dist_to_merge - reach, ego_v, p)
    e_out = time_to_travel(ego_dist_to_merge + reach, ego_v, p)

    for n in npcs:
        on_ring = False
        for ap in approaches:
            s, d, (tx, ty) = ap.project(n.x, n.y)
            if d > p.lane_tol:
                continue
            on_ring = True
            r = ap.length - s                    # 합류점까지 남은 거리 (음수면 지나감)
            v = n.vx * tx + n.vy * ty            # 링 진행방향 속도
            if r < -reach:
                continue                         # 이미 합류점을 지나갔다
            if v < -p.min_speed:
                continue                         # 역주행/반대 방향 - 이 링의 흐름이 아니다
            if v < p.min_speed:
                if r < p.static_block:
                    return False, 'stopped car %.1fm before merge' % r
                continue
            t_in = max(0.0, (r - reach) / v)
            t_out = (r + reach) / v
            if e_out + p.headway <= t_in:
                continue                         # 우리가 먼저 지나간다
            if t_out + p.headway <= e_in:
                continue                         # 상대가 먼저 지나간다
            return False, 'ring car r=%.1fm v=%.1fm/s window[%.1f,%.1f] vs ego[%.1f,%.1f]' % (
                r, v, t_in, t_out, e_in, e_out)
        if not on_ring:
            dx, dy = n.x - merge_xy[0], n.y - merge_xy[1]
            if math.hypot(dx, dy) < p.occupy_r:
                # 합류점을 막 지나 멀어지는 차(링 폴리라인 끝을 넘어선 차)는 위협이 아니다.
                if math.hypot(n.vx, n.vy) >= p.min_speed and n.vx * dx + n.vy * dy > 0.0:
                    continue
                return False, 'car inside merge area'
    return True, 'clear'


def stop_limit(dist_to_line, p):
    """정지선 앞에서 서기 위한 허용속도 [m/s] (sqrt(2*a*d))."""
    d = dist_to_line - p.stop_margin
    if d <= 0.0:
        return 0.0
    return min(math.sqrt(2.0 * p.brake_accel * d), NO_LIMIT)
