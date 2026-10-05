# -*- coding: utf-8 -*-
"""내 경로(기준경로)에 맞는 차선만 골라 쓴다. ROS 를 안 쓰는 순수 로직.

문제 (2026-10-01)
  CLRerNet 은 선을 최대 4개(nms_topk=4) 낸다. 예전에는 그중 "자차에 가장 가까운 좌/우 1개씩"만
  /lane_lines 로 내보냈다. 그러면 차가 어느 차로에 있든 그 차로의 양옆 선만 보게 돼서,
  전역경로가 2차로로 가라고 해도 1차로에 들어간 순간 1차로 선을 물고 쭉 간다.

방식: "내가 가려는 경로" 가 차로 중앙이라고 가정하고, 그 양옆에 있을 법한 선만 쓴다
  기준경로 R (고속도로 = 지금 달리는 차로의 측량 중앙선, 그 밖 = 전역경로)
    -> 왼쪽 경계는 R 에서 왼쪽으로 lane_width/2 근처, 오른쪽 경계는 오른쪽으로 lane_width/2 근처
    -> 검출된 선 중 그 자리(+- tol)에서 R 과 나란히 가는 것만 채택
    -> 한쪽만 채택되면 반대쪽 선은 lane_width 만큼 옆에 "있다고 가정" 해서 긋는다
    -> 둘 다 없으면 None (호출자가 기준경로로 폴백)
  "전역경로에 가까운 선" 이 아니라 "기준경로에 맞는 선" 인 이유: 고속도로에서는 일부러 전역경로를
  벗어나 옆 차로로 가므로 기준이 전역경로면 틀린다.

모든 좌표는 base_link (x 앞, y 왼쪽+). 선은 .coeff[4](3차 다항식 y=c0+c1x+c2x^2+c3x^3),
.x_min, .x_max 를 가진 객체 (duck typing, 테스트는 더미를 쓴다).
"""
import csv
import math


class SelectParams(object):
    def __init__(self):
        self.lane_width = 3.5     # [m] 차로폭 가정 (한쪽만 보일 때 반대쪽을 이만큼 옆에 긋는다)
        self.tol = 1.0            # [m] 기대 위치에서 이만큼 안이면 그 쪽 경계 후보
        self.max_dev = 0.8        # [m] 기준경로와의 횡거리 표준편차 한도 (나란하지 않으면 제외)
        self.min_samples = 3      # 겹치는 구간에서 이만큼의 점이 없으면 판정 안 함
        self.x_far = 40.0         # [m] 이보다 먼 곳은 비교하지 않는다
        self.step = 2.0           # [m] 비교 간격
        self.min_gap = 0.8        # [m] 이보다 가까운 두 선은 같은 선(중복 검출)으로 본다


class Line(object):
    """선택 결과로 내는 선 (실제든 가정이든). LaneLine 과 같은 속성."""
    def __init__(self, coeff, x_min, x_max, synthesized=False):
        self.coeff = list(coeff)
        self.x_min = x_min
        self.x_max = x_max
        self.synthesized = synthesized


def _poly(coeff, x):
    return coeff[0] + coeff[1] * x + coeff[2] * x * x + coeff[3] * x * x * x


def ref_y_at(ref_bl, x):
    """기준경로(base_link 점 [(x,y),...])의 x 위치 y. 경로가 x 로 단조가 아니어도 앞쪽 구간만 쓴다.
    범위 밖이면 None."""
    best = None
    for i in range(len(ref_bl) - 1):
        x0, y0 = ref_bl[i]
        x1, y1 = ref_bl[i + 1]
        if x1 <= x0:
            continue
        if x0 <= x <= x1:
            t = (x - x0) / (x1 - x0)
            return y0 + t * (y1 - y0)
    return best


def line_offset(line, ref_bl, p):
    """선이 기준경로에서 평균 얼마나 옆에 있는가. (평균 오프셋, 표준편차, 표본수) - 왼쪽이 +."""
    if not ref_bl:
        return None, None, 0
    x0 = max(line.x_min, 0.0, min(pt[0] for pt in ref_bl))
    x1 = min(line.x_max, p.x_far, max(pt[0] for pt in ref_bl))
    vals = []
    x = x0
    while x <= x1 + 1e-9:
        ry = ref_y_at(ref_bl, x)
        if ry is not None:
            vals.append(_poly(line.coeff, x) - ry)
        x += p.step
    if len(vals) < p.min_samples:
        return None, None, len(vals)
    m = sum(vals) / len(vals)
    var = sum((v - m) ** 2 for v in vals) / len(vals)
    return m, math.sqrt(var), len(vals)


def shifted(line, dy):
    c = list(line.coeff)
    c[0] += dy
    return Line(c, line.x_min, line.x_max, synthesized=True)


def pick_boundaries(lines, ref_bl, p):
    """기준경로의 왼쪽/오른쪽 경계가 될 선을 고른다.

    반환 (left, right, info). left/right 는 Line/원본 선 또는 None.
    한쪽만 찾으면 반대쪽은 lane_width 만큼 옆에 가정한 선(synthesized=True)이다.
    둘 다 못 찾으면 (None, None, info).
    """
    hw = p.lane_width / 2.0
    best_l = best_r = None          # (|오차|, line, offset)
    seen = []
    for ln in lines:
        m, sd, n = line_offset(ln, ref_bl, p)
        seen.append((m, sd, n))
        if m is None or sd > p.max_dev:
            continue
        el, er = abs(m - hw), abs(m + hw)
        if el <= p.tol and (best_l is None or el < best_l[0]):
            best_l = (el, ln, m)
        if er <= p.tol and (best_r is None or er < best_r[0]):
            best_r = (er, ln, m)
    # 인접 검사: 왼쪽/오른쪽을 따로 골랐기 때문에 사이에 다른 선이 끼어 있어도 (4개 중 2번, 4번처럼)
    # 건너뛰어 고를 수 있다. 사이에 선이 있으면 이웃한 선끼리의 쌍 중 기준경로가 안에 드는 쪽
    # (쌍의 중점이 기준경로에 가장 가까운 쪽)으로 다시 고른다.
    if best_l is not None and best_r is not None and best_l[1] is not best_r[1]:
        m_l, m_r = best_l[2], best_r[2]
        chain = sorted(((m, ln) for ln, (m, sd, n) in zip(lines, seen)
                        if m is not None and sd <= p.max_dev
                        and m_r - p.min_gap <= m <= m_l + p.min_gap), key=lambda t: -t[0])
        # 너무 가까운(= 같은 선의 중복 검출) 선은 하나로 본다
        uniq = []
        for m, ln in chain:
            if uniq and uniq[-1][0] - m < p.min_gap:
                continue
            uniq.append((m, ln))
        if len(uniq) > 2:
            pairs = [(uniq[i], uniq[i + 1]) for i in range(len(uniq) - 1)]
            (ml, lln), (mr, rln) = min(pairs, key=lambda pr: abs((pr[0][0] + pr[1][0]) / 2.0))
            best_l, best_r = (abs(ml - hw), lln, ml), (abs(mr + hw), rln, mr)

    info = {'offsets': [None if m is None else round(m, 2) for m, _, _ in seen],
            'left': None if best_l is None else round(best_l[2], 2),
            'right': None if best_r is None else round(best_r[2], 2),
            'width': None}
    if best_l is not None and best_r is not None and best_l[1] is not best_r[1]:
        info['width'] = best_l[2] - best_r[2]    # 두 선 다 실제로 보였을 때 측정한 차로폭

    left = best_l[1] if best_l else None
    right = best_r[1] if best_r else None
    if left is not None and right is not None and left is right:
        # 한 선이 양쪽 기대 위치에 동시에 들 수는 없지만(tol 이 hw 보다 클 때) 방어한다.
        if best_l[0] <= best_r[0]:
            right = None
        else:
            left = None
    if left is None and right is None:
        return None, None, info
    if left is None:
        left = shifted(right, +p.lane_width)
    elif right is None:
        right = shifted(left, -p.lane_width)
    return left, right, info


# ---- 고속도로 차로별 측량 중앙선 (map/lane_profile.csv) --------------------------------

class LaneProfileTable(object):
    """lane_profile.csv: s, lane4, lane3, lane2, lane1, bus (전역경로 기준 횡 오프셋, 왼쪽 +).
    lattice 의 lane_merge_core.hpp::LaneProfile 과 같은 파일/같은 의미."""
    LANES = (4, 3, 2, 1)

    def __init__(self):
        self.curves = {}   # lane -> ([s], [off])

    def load(self, path):
        cols = {4: 'lane4', 3: 'lane3', 2: 'lane2', 1: 'lane1', 0: 'bus'}
        data = {k: ([], []) for k in cols}
        try:
            with open(path) as f:
                for row in csv.DictReader(f):
                    s = float(row['s'])
                    for k, name in cols.items():
                        v = (row.get(name) or '').strip()
                        if v:
                            data[k][0].append(s)
                            data[k][1].append(float(v))
        except (IOError, OSError, KeyError, ValueError):
            return False
        self.curves = {k: v for k, v in data.items() if v[0]}
        return bool(self.curves)

    def has(self, lane, s):
        c = self.curves.get(lane)
        return c is not None and c[0][0] <= s <= c[0][-1]

    def at(self, lane, s):
        xs, ys = self.curves[lane]
        if s <= xs[0]:
            return ys[0]
        if s >= xs[-1]:
            return ys[-1]
        lo, hi = 0, len(xs) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if xs[mid] <= s:
                lo = mid
            else:
                hi = mid
        t = (s - xs[lo]) / (xs[hi] - xs[lo])
        return ys[lo] + t * (ys[hi] - ys[lo])


def current_lane(profile, s, d_ego, prev_lane, p_hyst=0.5):
    """측량 데이터로 본 "지금 달리는 차로" (4~1) 또는 None(고속도로 밖/데이터 없음).
    d_ego: 전역경로 기준 자차 횡 오프셋. 바로 직전 차로를 p_hyst[m] 만큼 유리하게 쳐서 차로 사이를
    지나는 동안 기준이 왔다 갔다 하지 않게 한다."""
    best, best_cost = None, None
    for lane in LaneProfileTable.LANES:
        if not profile.has(lane, s):
            continue
        cost = abs(d_ego - profile.at(lane, s))
        if lane == prev_lane:
            cost -= p_hyst
        if best_cost is None or cost < best_cost:
            best, best_cost = lane, cost
    return best


def lane_offset_for_path(profile, lane, s):
    """차로 lane 의 s 위치 측량 중앙 오프셋. 없으면 0 (= 전역경로)."""
    if lane is None or not profile.has(lane, s):
        return 0.0
    return profile.at(lane, s)


class WidthEstimator(object):
    """실제로 본 차로폭을 기억한다. 두 선이 다 보일 때만 갱신하고(가정한 선으로는 갱신 안 함),
    한쪽 선만 보일 때 반대쪽을 이 폭만큼 옆에 긋고 기대 위치를 잡는 데 쓴다.
    좁은 차로/넓은 차로 모두 3.5 고정이 아니라 측정값을 따라간다."""
    def __init__(self, default=3.5, lo=2.2, hi=4.6, alpha=0.3):
        self.default, self.lo, self.hi, self.alpha = default, lo, hi, alpha
        self.value = default

    def update(self, measured):
        if measured is None or not (self.lo <= measured <= self.hi):
            return self.value
        self.value += self.alpha * (measured - self.value)
        return self.value
