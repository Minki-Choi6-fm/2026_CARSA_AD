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
        self.hist_s = 1.5           # [s] 회전율 추정에 쓰는 기록 길이
        self.turn_min_speed = 2.0   # [m/s] 이보다 느리면 회전율을 추정하지 않는다
        self.max_turn = 1.0         # [rad/s]
        # --- 헤딩/회전율 안정화 (2026-10-04) ---
        # 예전엔 기록 양 끝 속도 방향의 차이로 회전율을 구했다. 고속(27m/s)에서는 헤딩이 0.4도만 흔들려도
        # 회전율 0.03 rad/s 가 나오고, 4초 예측에서 옆으로 6m 이상 휘어 옆 차선 차가 내 차선을 침범하는 것으로
        # 계산됐다(합성 시험: 속도 노이즈 0.2m/s 에서도 평가의 15% 가 오탐, 실주행 고속도로 오탐과 같은 증상).
        self.min_samples = 4        # 회전율을 구하는 데 필요한 최소 샘플 수
        self.min_span = 0.6         # [s] 기록이 이만큼은 모여야 회전율을 구한다
        self.turn_deadband_deg = 8.0  # [deg] 기록 구간 동안 헤딩 변화가 이보다 작으면 직진으로 본다
        self.a_lat_low = 5.0        # [m/s^2] v <= v_low 일 때 허용 횡가속도 (회전교차로 속도대)
        self.a_lat_high = 1.0       # [m/s^2] v >= v_high 일 때 허용 횡가속도 (고속 직선 - 차선 변경 정도)
        self.v_low = 10.0           # [m/s]
        self.v_high = 20.0          # [m/s]
        self.omega_alpha = 0.3      # 회전율 저역통과 계수 (작을수록 느리게 따라간다)
        self.smooth_s = 0.6         # [s] 예측에 쓰는 속도(방향/크기)를 이 시간 평균으로 부드럽게 한다
        self.straight_min_span = 1.0  # [s] 직진으로 보고 방향을 긴 평균으로 잡으려면 기록이 이만큼은 있어야 한다
        # 평행 주행 규칙: 내 경로와 거의 나란히(경로에 수직인 속도 성분이 작게) 달리는 차는 평행으로 본다.
        # 센서 노이즈로 횡속도가 한쪽으로 0.2~0.4m/s 쏠리면 4초 뒤 1m 가까이 어긋나 옆 차선 차(여유 약 0.85m)가
        # 내 차선에 들어오는 것으로 계산된다. 연속 5틱 필터로는 이런 쏠림을 못 거른다.
        # 차선 변경은 약 1.2m/s, 가로지르는 차는 수 m/s 라 이 값에 안 걸린다.
        self.perp_deadband = 0.6      # [m/s]
        self.parallel_lat_max = 12.0  # [m] 경로에서 이 안에 있는 차에만 적용(옆 차선 정도)
        self.obj_min_len = 3.0      # [m] 트래킹 상자 크기 하한 (노이즈로 작게 나올 때)
        self.obj_min_wid = 1.6
        self.min_speed_moving = 0.5 # [m/s] 이보다 느리면 정지한 차
        self.adjacent_check_len = 60.0  # [m] 경로가 이 길이 동안 한 차로에 머물러야 옆 차로 예외를 쓴다
        self.adjacent_exempt = False  # True 면 mark_adjacent_lane() 이 표시한 옆 차로 평행 차는 여유(margin) 없이 실제 상자 겹침만 본다


def wrap(a):
    while a > math.pi:
        a -= 2 * math.pi
    while a < -math.pi:
        a += 2 * math.pi
    return a


def max_omega(speed, p):
    """속도 speed 에서 물리적으로 가능한 회전율 상한 [rad/s] = 허용 횡가속도 / 속도."""
    if speed <= p.v_low:
        a = p.a_lat_low
    elif speed >= p.v_high:
        a = p.a_lat_high
    else:
        f = (speed - p.v_low) / (p.v_high - p.v_low)
        a = p.a_lat_low + f * (p.a_lat_high - p.a_lat_low)
    return min(p.max_turn, a / max(speed, 1e-6))


class Track(object):
    """물체 하나의 최근 속도 기록 -> 회전율, 부드러운 속도.

    회전율: 최근 hist_s 초 속도 방향(헤딩)에 직선을 최소제곱으로 맞춘 기울기. 기록 구간 동안의 헤딩 변화가
    turn_deadband_deg 보다 작으면 직진(0), 크면 그 기울기를 속도별 횡가속도 상한(max_omega)으로 자른 뒤 저역통과.
    예측용 속도: 최근 smooth_s 초 속도의 평균(직진) 또는 직선 맞춤 헤딩(회전 중) + 평균 속력.
    """
    def __init__(self):
        self.hist = deque()     # (t, vx, vy)
        self.pos = deque()      # (t, x, y) - 위치 평활용
        self.omega = 0.0
        self.smooth = None      # (vx_s, vy_s)
        self.smooth_pos = None  # (x_s, y_s) 지금 시각 기준
        self.straight = False   # 최근 기록이 직진(헤딩 변화 데드밴드 안)이면 True - 방향을 긴 평균으로 잡는다
        self.raw = (0.0, 0.0)

    def update(self, t, vx, vy, p, x=None, y=None, straight_only=False):
        """straight_only=True면 회전율 추정을 아예 안 하고 0으로 고정한다(고속도로 무제한
        구간 - /zone/unlimited. 차선 변경이 없어 항상 직진이라 회전율 추정은 노이즈만
        만든다. 교차로/회전교차로에서는 False로 둬서 기존 회전율 모델을 그대로 쓴다)."""
        self.raw = (vx, vy)
        self.hist.append((t, vx, vy))
        while self.hist and t - self.hist[0][0] > p.hist_s:
            self.hist.popleft()
        if x is not None and y is not None:
            self.pos.append((t, x, y))
            while self.pos and t - self.pos[0][0] > p.smooth_s:
                self.pos.popleft()
        if straight_only:
            self.omega = 0.0
            self.straight = True
            self._update_smooth(t, p)
            self._update_smooth_pos(t)
            return self.omega
        speeds = [math.hypot(h[1], h[2]) for h in self.hist]
        target = None
        if len(self.hist) >= p.min_samples and min(speeds) >= p.turn_min_speed:
            ts = [h[0] for h in self.hist]
            span = ts[-1] - ts[0]
            if span >= p.min_span:
                ths = []
                prev = None
                for h in self.hist:
                    th = math.atan2(h[2], h[1])
                    if prev is not None:
                        th = prev + wrap(th - prev)       # 연속(unwrap)
                    ths.append(th)
                    prev = th
                n = float(len(ts))
                mt = sum(ts) / n
                mth = sum(ths) / n
                var = sum((x - mt) ** 2 for x in ts)
                slope = sum((x - mt) * (y - mth) for x, y in zip(ts, ths)) / var if var > 1e-9 else 0.0
                if abs(slope * span) < math.radians(p.turn_deadband_deg):
                    target = 0.0
                    self.straight = span >= p.straight_min_span
                else:
                    self.straight = False
                    vm = sum(speeds) / n
                    lim = max_omega(vm, p)
                    target = max(-lim, min(lim, slope))
        if target is None:
            self.straight = False
            self.omega *= 0.5                              # 기록이 모자라거나 너무 느림
        else:
            self.omega += p.omega_alpha * (target - self.omega)
        self._update_smooth(t, p)
        self._update_smooth_pos(t)
        return self.omega

    def _update_smooth(self, t, p):
        recent = [h for h in self.hist if t - h[0] <= p.smooth_s]
        if len(recent) < 2:
            self.smooth = None
            return
        speed = sum(math.hypot(h[1], h[2]) for h in recent) / len(recent)
        if speed < 1e-6:
            self.smooth = (0.0, 0.0)
            return
        # 방향: 속도 벡터 합의 방향(속도가 작을 때 방향이 튀지 않게 큰 속도에 가중).
        # 직진이면 기록 전체(hist_s)를 평균한다 - 예측이 4초 앞까지 가서 횡속도 오차가 0.3m/s 만 남아도 끝에서 1.2m 어긋나
        # 옆 차선 차와의 여유(약 0.85m)를 넘기 때문이다. 회전 중이면 짧은 창(smooth_s)을 쓴다.
        src = self.hist if self.straight else recent
        sx = sum(h[1] for h in src)
        sy = sum(h[2] for h in src)
        th = math.atan2(sy, sx)
        self.smooth = (speed * math.cos(th), speed * math.sin(th))

    def _update_smooth_pos(self, t):
        """최근 smooth_s 초 위치를 부드러운 속도로 지금 시각까지 밀어서 평균한다(위치 노이즈 완화)."""
        if len(self.pos) < 2 or self.smooth is None:
            self.smooth_pos = None
            return
        vx, vy = self.smooth
        n = float(len(self.pos))
        self.smooth_pos = (sum(x + vx * (t - ti) for ti, x, _ in self.pos) / n,
                           sum(y + vy * (t - ti) for ti, _, y in self.pos) / n)

    def mature(self, p):
        """속도 방향을 믿을 만큼 기록이 쌓였나 (min_samples 개 이상, min_span 초 이상)."""
        return len(self.hist) >= p.min_samples and (self.hist[-1][0] - self.hist[0][0]) >= p.min_span

    def smoothed_pos(self, fallback):
        """부드러운 위치 (x, y). 위치 기록이 모자라면 fallback."""
        return self.smooth_pos if self.smooth_pos is not None else fallback

    def smoothed(self, p=None):
        """예측에 쓰는 부드러운 속도 (vx, vy). 기록이 모자라면 원래 속도."""
        return self.smooth if self.smooth is not None else self.raw


class ClusterMotionTracker(object):
    """카메라가 사람으로 못 알아본 작은 라이다 클러스터가 "움직이면" 보행자로 승격한다.

    실주행 기록(ped_stages.bag): 정지선에서 라이다는 앞 26m 에 점 5~6개짜리 작은 클러스터(0.39x0.17x0.93m)를 계속 봤지만
    카메라 사람 인식은 23m 가 되어서야 나왔다. 서 있는 동안은 가로등/콘과 구분이 안 되지만 뛰기 시작하면 움직임으로 구분된다.
    가로등/콘은 안 움직이므로 오탐이 없다. 클러스터는 전역 좌표 (x, y) 로 받는다.

    승격 조건: 최근 기록(1초) 안에서 샘플 4개 이상, 0.4초 이상, 순이동 0.5m 이상, 속도 0.9~4.5 m/s, 직선성(순이동/경로길이) 0.7 이상.
    전체 클러스터의 공통 움직임(내 위치 추정이 흔들리면 모든 정지 물체가 같이 움직인다)은 중앙값으로 빼 준다.
    """
    def __init__(self, gate=1.0, ttl=0.6, hist_s=1.0, min_samples=4, min_span=0.4, min_disp=0.5,
                 min_speed=0.9, max_speed=4.5, min_straight=0.7):
        self.gate, self.ttl, self.hist_s = gate, ttl, hist_s
        self.min_samples, self.min_span, self.min_disp = min_samples, min_span, min_disp
        self.min_speed, self.max_speed, self.min_straight = min_speed, max_speed, min_straight
        self.tracks = {}      # id -> {'h': deque[(t,x,y)], 'seen': t, 'size': (sx, sy, sz)}
        self.next_id = 1

    @staticmethod
    def _fit(h):
        n = float(len(h))
        mt = sum(p[0] for p in h) / n
        mx = sum(p[1] for p in h) / n
        my = sum(p[2] for p in h) / n
        var = sum((p[0] - mt) ** 2 for p in h)
        if var < 1e-9:
            return 0.0, 0.0
        return (sum((p[0] - mt) * (p[1] - mx) for p in h) / var,
                sum((p[0] - mt) * (p[2] - my) for p in h) / var)

    def update(self, t, clusters):
        """clusters: [(x, y, sx, sy, sz)]. 반환: 승격된 보행자 Obj 목록 (id 는 100000 + 트랙 번호)."""
        used = set()
        for tid, tr in self.tracks.items():
            lx, ly = tr['h'][-1][1], tr['h'][-1][2]
            best, bd = None, self.gate
            for i, c in enumerate(clusters):
                if i in used:
                    continue
                d = math.hypot(c[0] - lx, c[1] - ly)
                if d < bd:
                    best, bd = i, d
            if best is not None:
                used.add(best)
                c = clusters[best]
                tr['h'].append((t, c[0], c[1]))
                tr['seen'] = t
                tr['size'] = (c[2], c[3], c[4])
                while tr['h'] and t - tr['h'][0][0] > self.hist_s:
                    tr['h'].popleft()
        for i, c in enumerate(clusters):
            if i not in used:
                self.tracks[self.next_id] = {'h': deque([(t, c[0], c[1])]), 'seen': t, 'size': (c[2], c[3], c[4])}
                self.next_id += 1
        for tid in [k for k, v in self.tracks.items() if t - v['seen'] > self.ttl]:
            del self.tracks[tid]
        # 공통 움직임 제거: 충분히 기록이 쌓인 트랙들의 속도 중앙값
        vels = {}
        for tid, tr in self.tracks.items():
            h = tr['h']
            if len(h) >= self.min_samples and h[-1][0] - h[0][0] >= self.min_span:
                vels[tid] = self._fit(h)
        cm = (0.0, 0.0)
        if len(vels) >= 5:
            xs = sorted(v[0] for v in vels.values())
            ys = sorted(v[1] for v in vels.values())
            cm = (xs[len(xs) // 2], ys[len(ys) // 2])
        out = []
        for tid, (vx, vy) in vels.items():
            tr = self.tracks[tid]
            if t - tr['seen'] > 1e-6:
                continue                                    # 이번 프레임에 안 보인 트랙은 승격하지 않는다
            h = tr['h']
            vx, vy = vx - cm[0], vy - cm[1]
            speed = math.hypot(vx, vy)
            disp = math.hypot(h[-1][1] - h[0][1], h[-1][2] - h[0][2])
            path = sum(math.hypot(h[k][1] - h[k - 1][1], h[k][2] - h[k - 1][2]) for k in range(1, len(h)))
            if (self.min_speed <= speed <= self.max_speed and disp >= self.min_disp
                    and path > 1e-6 and disp / path >= self.min_straight):
                sx, sy, sz = tr['size']
                o = Obj(100000 + tid, h[-1][1], h[-1][2], vx, vy, max(sx, 0.6), max(sy, 0.6), 0.0, 0.0)
                o.raw_vx, o.raw_vy = vx, vy
                o.cluster = True
                out.append(o)
        return out


def align_parallel(objs, path, p):
    """경로와 거의 나란히 달리는 물체의 속도를 경로 방향으로 정렬한다(횡 성분 데드밴드). objs 를 제자리 수정."""
    if len(path.pts) < 2:
        return objs
    for o in objs:
        speed = math.hypot(o.vx, o.vy)
        if abs(o.omega) > 1e-3 or speed < p.min_speed_moving:
            continue
        best = None
        for i in range(len(path.pts) - 1):
            ax, ay = path.pts[i]
            bx, by = path.pts[i + 1]
            dx, dy = bx - ax, by - ay
            l2 = dx * dx + dy * dy
            if l2 < 1e-12:
                continue
            t = max(0.0, min(1.0, ((o.x - ax) * dx + (o.y - ay) * dy) / l2))
            d = math.hypot(o.x - (ax + t * dx), o.y - (ay + t * dy))
            if best is None or d < best[0]:
                l = math.sqrt(l2)
                best = (d, dx / l, dy / l)
        if best is None or best[0] > p.parallel_lat_max:
            continue
        _, tx, ty = best
        v_par = o.vx * tx + o.vy * ty
        v_perp = -o.vx * ty + o.vy * tx
        if abs(v_perp) < p.perp_deadband and abs(v_par) >= p.min_speed_moving:
            o.vx, o.vy = v_par * tx, v_par * ty
    return objs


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
        self.raw_vx, self.raw_vy = vx, vy      # 표시용 (센서가 준 원래 속도)


class EgoPath(object):
    """경로 폴리라인 + 누적거리. 처음 점이 s=0 (자차 위치 부근)."""
    def __init__(self, pts):
        self.pts = [(float(x), float(y)) for x, y in pts]
        self.cum = [0.0]
        for i in range(1, len(self.pts)):
            self.cum.append(self.cum[-1] + math.hypot(self.pts[i][0] - self.pts[i - 1][0],
                                                      self.pts[i][1] - self.pts[i - 1][1]))
        self.length = self.cum[-1] if self.pts else 0.0

    def project(self, x, y, allow_behind=False):
        """(점의 경로상 위치 s, 경로에서 옆으로 부호 있는 거리 d(왼쪽 +), 접선 단위벡터 tx, ty). 가장 가까운 선분 기준.

        allow_behind=True 면 경로 시작점보다 뒤에 있는 점은 s 를 음수(시작점에서 뒤로 떨어진 거리)로, d 는 시작 선분을 뒤로 연장한 직선에서의
        옆거리로 돌려준다. 기본(False)은 예전처럼 시작점에 붙여 s=0, d=시작점까지의 거리다. 뒤에 붙이면 차 뒤로 지나간 물체가
        "범퍼 바로 앞(s=0)"에 있는 것처럼 보여서, 호출하는 쪽의 "뒤쪽은 무시" 검사가 절대 걸리지 않는다(2026-10-29 ped_npc_1837 bag:
        차 뒤로 밀려난 유령 보행자 필터가 s=0 에서 통로 안으로 판정돼 사람이 멀어지는데도 0 km/h)."""
        best = None
        for i in range(len(self.pts) - 1):
            ax, ay = self.pts[i]
            bx, by = self.pts[i + 1]
            dx, dy = bx - ax, by - ay
            l2 = dx * dx + dy * dy
            if l2 < 1e-12:
                continue
            t_raw = ((x - ax) * dx + (y - ay) * dy) / l2
            t = max(0.0, min(1.0, t_raw))
            qx, qy = ax + t * dx, ay + t * dy
            dist = math.hypot(x - qx, y - qy)
            if best is None or dist < best[0]:
                l = math.sqrt(l2)
                tx, ty = dx / l, dy / l
                if allow_behind and i == 0 and t_raw < 0.0:
                    s_i = t_raw * l                                              # 음수: 시작점 뒤로 떨어진 거리
                    d_i = (x - ax) * (-ty) + (y - ay) * tx                       # 연장 직선에서의 옆거리 (왼쪽 +)
                    best = (dist, self.cum[0] + s_i, d_i, tx, ty)
                else:
                    side = (x - qx) * (-ty) + (y - qy) * tx          # 왼쪽 +
                    best = (dist, self.cum[i] + t * l, math.copysign(dist, side), tx, ty)
        if best is None:
            return 0.0, float('inf'), 1.0, 0.0
        return best[1], best[2], best[3], best[4]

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


def extend_straight(pts, min_len, step=2.0):
    """경로 점 목록의 끝을 마지막 진행 방향으로 곧게 늘려서 전체 길이가 min_len[m] 이상이 되게 한다.

    EgoPath.at() 은 끝을 넘으면 직선으로 이어 주지만, project() 는 실제 선분만 본다. 속도가 느려 경로가 짧을 때
    (30~40km/h 에서 23m) 4초 앞까지 보려면 점 자체를 늘려 두는 편이 안전하다.
    """
    pts = [(float(x), float(y)) for x, y in pts]
    if len(pts) < 2:
        return pts
    length = sum(math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]) for i in range(1, len(pts)))
    if length >= min_len:
        return pts
    # 마지막 의미 있는 선분의 방향 (끝점이 겹쳐 있어도 견디게 뒤에서부터 찾는다)
    th = None
    for i in range(len(pts) - 1, 0, -1):
        dx, dy = pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]
        if math.hypot(dx, dy) > 1e-6:
            th = math.atan2(dy, dx)
            break
    if th is None:
        return pts
    x, y = pts[-1]
    add = min_len - length
    n = int(math.ceil(add / step))
    for k in range(1, n + 1):
        d = min(k * step, add)
        pts.append((x + d * math.cos(th), y + d * math.sin(th)))
    return pts


def build_ego_path(lattice_pts, local_pts, ex, ey, min_usable=8.0, extend_to=60.0):
    """내가 갈 경로(EgoPath)를 고른다. lattice_pts/local_pts: [(x, y), ...] 또는 None(없거나 낡음).

    2026-10-26 변경. 예전에는 lattice 경로가 40m 보다 짧으면 local_path 로 바꿨다. local_path 는 전역 기준선이라
    1차로에 있는 내 차가 아니라 4차로 쪽을 지나간다. 느리게 달려 lattice 가 짧아지면(23m) 옆 두 차로 떨어진 차를
    "내 경로에 끼어든다"고 판단해 35~42km/h 로 묶었고, 느려지면 더 짧아지는 악순환이 22초 이어졌다(hw_1.bag).
    이제는 lattice 경로가 있으면(min_usable 이상) 짧아도 그대로 쓰고 끝을 곧게 늘린다. local_path 는 lattice 가
    없거나 낡았을 때만 쓴다(플래너가 죽은 경우의 안전장치).
    """
    for pts, extend in ((lattice_pts, True), (local_pts, False)):
        if not pts or len(pts) < 3:
            continue
        i0 = min(range(len(pts)), key=lambda i: (pts[i][0] - ex) ** 2 + (pts[i][1] - ey) ** 2)
        seg = pts[i0:]
        path = EgoPath(extend_straight(seg, extend_to) if extend else seg)
        if extend:
            if EgoPath(seg).length >= min_usable:
                return path
        else:
            return path
    return None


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


def align_to_road(objs, member):
    """고속도로에서 모든 차의 속도 방향을 도로 접선(전역경로 방향)으로 맞춘다 (objs 를 제자리 수정).

    속도 크기는 접선 방향 성분만 남기고(횡 성분 버림), 회전율은 0, 상자 방향(yaw)도 접선으로 둔다. 고속도로 밖(차로를 모르는 곳)의 물체는
    건드리지 않는다. 차선 변경/끼어들기는 예측하지 못한다 - 대신 센서 속도/방위 노이즈로 옆 차가 내 차로로 휘어 보이는 오탐이 없어진다.
    member: lane_member.LaneMembership (heading_at(x, y) -> 접선 [rad] 또는 None).
    """
    if member is None:
        return objs
    for o in objs:
        th = member.heading_at(o.x, o.y)
        if th is None:
            continue
        c, s = math.cos(th), math.sin(th)
        v_par = o.vx * c + o.vy * s
        o.vx, o.vy = v_par * c, v_par * s
        o.omega = 0.0
        o.yaw = th
    return objs


def drop_side_lanes(objs, path, member, merge, now, keep_lane=1, check_len=60.0):
    """keep_lane(기본 1차로)에서 달리는 중에는 정면(같은 차로)의 차만 본다: 다른 차로(2~4차로)의 차를 objs 에서 뺀 새 목록을 돌려준다.

    1차로는 맨 왼쪽이라 왼쪽에는 차가 없고, 오른쪽 이웃 차는 위험한 경로가 아니다(2026-10-29, 사용자 방침). 켜지는 조건은 보수적이다:
    자차 경로가 앞 check_len[m] 내내 keep_lane 한 차로에만 있고(차로 변경 중이 아님), 최근 hold 초 동안 합류가 없을 때만. 차로를 모르는 차(None)는 그대로 둔다.
    주의: 이웃 차로의 차가 끼어들 때도 keep_lane 으로 들어와 차로 판정이 바뀔 때까지는 보지 않는다(차로 중심선에서 절반 넘게 들어와야 바뀐다).
    """
    if member is None or len(path.pts) < 2:
        return objs
    lanes_ahead = set()
    ego_lane = None
    for k in range(0, int(min(path.length, check_len)) + 1, 3):
        x, y, _ = path.at(float(k))
        ln = member.lane_of(x, y)
        if k == 0:
            ego_lane = ln
        lanes_ahead.add(ln)
    if lanes_ahead != {keep_lane} or ego_lane != keep_lane:
        return objs
    if merge is not None and not merge.stable(now):
        return objs
    kept = []
    for o in objs:
        lane_car = member.lane_of(o.x, o.y)
        if lane_car is None or lane_car == keep_lane:
            kept.append(o)
    return kept


def mark_adjacent_lane(objs, path, member, p, merge=None, now=None):
    """경로가 지나갈 차로와 다른 차로에서 경로와 나란히 가는 차에 o.adjacent = True 를 붙인다 (objs 를 제자리 수정).

    판정은 보수적이다: 차로를 모르면(고속도로 밖, 데이터 없음) 붙이지 않는다. 경로 위의 점들이 앞 adjacent_check_len 동안 지나는 차로 집합을
    구하고, 차가 그 집합에 없는 차로에 있을 때만 표시한다. 경로에 수직인 속도 성분이 있으면(align_parallel 이 데드밴드 안만 0 으로 만든다)
    끼어드는 차일 수 있어 표시하지 않는다.
    merge=None 이면 예전 규칙: 경로가 한 차로에만 머물 때만 표시한다.
    merge(lane_member.MergeStable)를 주면 (2026-10-29): 경로가 다른 차로로 옮겨 가는 중이어도, 차가 경로 차로 집합의 **바깥쪽**(경로가 향하는 쪽의
    반대편)에 있으면 표시한다. 단 그 쪽으로 최근 합류한 적이 없어야 한다(merge.stable_side). 왼쪽으로 합류하는 동안 오른쪽 이웃 차는 위험이 아니다.
    member: lane_member.LaneMembership (lane_of(x, y) -> 차로 번호 또는 None).
    """
    if not p.adjacent_exempt or member is None or len(path.pts) < 2:
        return objs
    for o in objs:
        o.adjacent = False
    lanes_ahead = set()
    ego_lane = None
    for k in range(0, int(min(path.length, p.adjacent_check_len)) + 1, 3):
        x, y, _ = path.at(float(k))
        ln = member.lane_of(x, y)
        if k == 0:
            ego_lane = ln
        lanes_ahead.add(ln)
    if None in lanes_ahead or not lanes_ahead:
        return objs
    if merge is None and len(lanes_ahead) != 1:
        return objs
    lo, hi = min(lanes_ahead), max(lanes_ahead)
    if merge is not None:
        merge.note_path(now, ego_lane, lo, hi)     # 경로가 향한 쪽 이웃 차는 한동안 예외에서 뺀다
    for o in objs:
        lane_car = member.lane_of(o.x, o.y)
        if lane_car is None or lane_car in lanes_ahead:
            continue
        if lane_car > hi:
            side = +1
        elif lane_car < lo:
            side = -1
        else:
            continue
        if merge is not None and not merge.stable_side(now, side):
            continue
        best = None
        for i in range(len(path.pts) - 1):
            ax, ay = path.pts[i]
            bx, by = path.pts[i + 1]
            dx, dy = bx - ax, by - ay
            l2 = dx * dx + dy * dy
            if l2 < 1e-12:
                continue
            t = max(0.0, min(1.0, ((o.x - ax) * dx + (o.y - ay) * dy) / l2))
            qx, qy = ax + t * dx, ay + t * dy
            d = math.hypot(o.x - qx, o.y - qy)
            if best is None or d < best[0]:
                l = math.sqrt(l2)
                best = (d, dx / l, dy / l)
        if best is None or best[0] > p.parallel_lat_max:
            continue
        v_perp = -o.vx * best[2] + o.vy * best[1]
        if abs(v_perp) < 0.05:
            o.adjacent = True
    return objs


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
            if p.adjacent_exempt and getattr(o, 'adjacent', False):
                # 옆 차로에서 나란히 가는 차: 안전 여유(margin)를 빼고 실제 상자가 겹칠 때만 충돌로 본다
                ego_use = _rect_corners(ex, ey, eth, ego_front, p.ego_half_len, p.ego_half_wid)
                obj_use = _rect_corners(ox, oy, oth, half_l, half_l, half_w)
            else:
                ego_use = ego_poly
                obj_use = _rect_corners(ox, oy, oth, half_l + p.margin, half_l + p.margin,
                                        half_w + p.margin)
            if _overlap(ego_use, obj_use):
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
