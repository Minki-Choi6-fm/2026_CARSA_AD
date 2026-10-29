# -*- coding: utf-8 -*-
"""전역경로(/local_path)와 차선인지(/lane_lines) 융합. ROS 를 안 쓰는 순수 로직이다
(traffic_light_limit.py 와 동일한 이유 - 여기서 틀리면 차가 차선/경로 중 하나를
못 믿게 되는데, 그걸 ROS 띄워서 실차로만 검증하면 너무 늦게 발견한다).

왜 이 모듈이 필요한가
  CLRerNet(camera1) 기반 차선인지가 이제 /lane_lines 로 나온다. 근데 차선만 보고
  달리면 교차로(차선이 원래 애매/없음)나 GPS 음영구간 복귀 직후처럼 노드가 아직
  준비 안 된 곳에서 위험하고, 전역경로만 보고 달리면 위치추정 오차가 그대로
  조향에 실린다. 2026-09-15 논의 결론:
    - 평소: 차선 검출되면 차선 중앙 우선, 안 되면(급커브 포함) 전역경로 폴백
    - 교차로(구간 하드코딩): 차선인지 끔, 전역경로만
    - GPS 음영구간(/localization/gps_shadow): 반대로 전역경로 끔, 차선인지만
      (위치추정이 그 구간에서 추측항법으로 드리프트하는데, 차선인지는 카메라
      상대좌표라 그 드리프트와 무관함 - localization_node.cpp의 OdomBlender
      설계 근거와 같은 이유)
  오검출 방어(정합성 체크)는 이번 범위 밖 - 나중에 다시 볼 것.
"""
import math

MODE_SHADOW = 'shadow'              # GPS 음영구간 - 전역경로 배제, 차선만
MODE_INTERSECTION = 'intersection'  # 교차로 등 하드코딩 구간 - 차선 배제, 전역경로만
MODE_NORMAL = 'normal'              # 그 외 - 차선 우선, 안 되면 전역경로 폴백


def select_mode(gps_shadow, s_ego, disable_zones):
    """gps_shadow: bool. s_ego: 자차 경로위치[m] 또는 None(아직 모름).
    disable_zones: [(s_start, s_end), ...] - 차선인지를 끄는 구간(교차로 등)."""
    if gps_shadow:
        return MODE_SHADOW
    if s_ego is not None and _in_any_zone(s_ego, disable_zones):
        return MODE_INTERSECTION
    return MODE_NORMAL


def _in_any_zone(s, zones):
    return any(a <= s <= b for a, b in zones)


def eval_poly(coeff, x):
    """coeff: [c0,c1,c2,c3]. y = c0 + c1*x + c2*x^2 + c3*x^3."""
    c0, c1, c2, c3 = coeff
    return c0 + c1 * x + c2 * x * x + c3 * x * x * x


def lane_center_points(left, right, step=2.0, near_extrapolate_m=5.0):
    """left, right: LaneLine 유사 객체(.coeff, .x_min, .x_max 속성만 있으면 됨 -
    실제 morai_msgs/LaneLine 이든 테스트용 더미든 상관없다, duck typing).
    두 선이 동시에 관측된 구간(겹치는 x 범위)에서만 중앙점을 만든다 - 한쪽만
    보이는 구간을 억지로 절반씩 외삽하면 실제 차로폭과 어긋날 수 있어서다.

    !!! 2026-09-15 추가 !!! CLRerNet은 차선 하나당 점을 5개(interp(pred, n=5))만
    성기게 주기 때문에, 관측구간 시작(x_min)이 차 바로 앞이 아니라 꽤 떨어진
    지점부터인 경우가 많음(실측: "보정이 저 멀리서부터 걸린다"). /lane_lines
    스펙 자체("x_min/x_max는 실제 관측구간만, 외삽 금지")는 그대로 두고, 이
    함수 안에서만 국소적으로 x_start를 최대 near_extrapolate_m[m]만큼 차 쪽으로
    당겨서 이미 피팅된 다항식을 짧게 외삽한다 - 저차 다항식을 관측구간 바로
    옆으로 몇 m 늘리는 정도는 오차가 크지 않고, 무제한 외삽(스펙이 막으려던 것)
    과는 다르다. x=0(차 앞범퍼) 밑으로는 안 내려감.
    반환: [(x,y), ...] base_link 좌표, x 오름차순. 겹치는 구간이 too short 면 []."""
    x_start = max(left.x_min, right.x_min)
    x_start = max(0.0, x_start - near_extrapolate_m)
    x_end = min(left.x_max, right.x_max)
    if x_end - x_start < step:
        return []
    n = max(2, int((x_end - x_start) / step) + 1)
    pts = []
    for i in range(n):
        x = x_start + (x_end - x_start) * i / (n - 1)
        y = (eval_poly(left.coeff, x) + eval_poly(right.coeff, x)) / 2.0
        pts.append((float(x), float(y)))
    return pts


def base_link_to_map(points_bl, ego_x, ego_y, ego_yaw):
    """points_bl: [(x,y), ...] base_link(차체) 좌표. /odom의 현재 위치/헤딩으로
    map 좌표로 옮긴다(표준 2D 강체변환)."""
    cos_yaw, sin_yaw = math.cos(ego_yaw), math.sin(ego_yaw)
    out = []
    for x, y in points_bl:
        mx = ego_x + x * cos_yaw - y * sin_yaw
        my = ego_y + x * sin_yaw + y * cos_yaw
        out.append((mx, my))
    return out


def _smoothstep(t):
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def stitch_path(near_points, far_points, min_gap=1.0, blend_m=30.0):
    """near_points(차선 유래, map, 가까운->먼 순) 뒤에 far_points(전역경로 유래, map,
    가까운->먼 순)를 이어붙인다. near_points 끝점과 가장 가까운 far_points의
    인덱스를 찾아 그 다음부터만 붙인다(뒤로 되돌아가는 점이 안 섞이게) - 이음매
    근처 중복점(min_gap 이내)은 한 번 더 걸러서 뾰족한 꺾임을 줄인다.

    이음매 연속성 (2026-10-01): 차선 중앙과 전역경로는 같은 선이 아니다. 고속도로에서
    차가 전역경로보다 3~4m 옆 차로에 있으면 그대로 이어붙이는 순간 경로가 옆으로 3.7m
    튀고(방향이 -88° -> -163°) lattice 가 그 방향으로 긴 벽의 횡반폭을 계산해 모든 후보를
    막았다. 그래서 이음매의 어긋남(near 끝점 - 가장 가까운 far 점)을 꼬리에 그대로 얹고,
    blend_m 에 걸쳐 smoothstep 으로 0 으로 줄여 전역경로로 돌아온다. blend_m<=0 이면 예전처럼
    그냥 이어붙인다."""
    if not near_points:
        return list(far_points)
    if not far_points:
        return list(near_points)

    last = near_points[-1]
    dists = [math.hypot(p[0] - last[0], p[1] - last[1]) for p in far_points]
    idx = min(range(len(dists)), key=lambda i: dists[i])
    tail = [p for p in far_points[idx + 1:]
            if math.hypot(p[0] - last[0], p[1] - last[1]) > min_gap]
    if blend_m <= 0.0 or not tail:
        return list(near_points) + tail

    ox = last[0] - far_points[idx][0]
    oy = last[1] - far_points[idx][1]
    blended = []
    run = 0.0
    prev = far_points[idx]
    for p in tail:
        run += math.hypot(p[0] - prev[0], p[1] - prev[1])
        prev = p
        w = 1.0 - _smoothstep(run / blend_m)
        blended.append((p[0] + ox * w, p[1] + oy * w))
    return list(near_points) + blended


def build_corrected_path(mode, local_path_points, left_line, right_line,
                          ego_x, ego_y, ego_yaw, min_gap=1.0, near_extrapolate_m=5.0,
                          blend_m=30.0, step=2.0):
    """이번 tick에 발행할 최종 local path(map, [(x,y),...])를 결정한다.

    local_path_points: /local_path 그대로(map, 가까운->먼 순) - 전역경로 폴백용.
    left_line/right_line: 이번 tick에 쓸 만한(fresh + SIDE 일치) LaneLine, 없으면 None.
    near_extrapolate_m: lane_center_points 참고 - 보정 시작점을 차 쪽으로 당기는 폭[m].
    """
    if mode == MODE_INTERSECTION:
        return list(local_path_points)

    if left_line is None or right_line is None:
        # 차선을 둘 다(왼쪽+오른쪽) 못 봤음 - NORMAL이면 전역경로 폴백,
        # SHADOW인데도 못 봤으면(터널+검출 실패 동시) 그래도 전역경로가 최후의 수단.
        return list(local_path_points)

    near_bl = lane_center_points(left_line, right_line, step=step, near_extrapolate_m=near_extrapolate_m)
    if not near_bl:
        return list(local_path_points)
    near_map = base_link_to_map(near_bl, ego_x, ego_y, ego_yaw)

    if mode == MODE_SHADOW:
        # 합의: 음영구간에서는 전역경로를 아예 안 섞는다(위치추정 자체를 못 믿는 구간).
        return near_map

    return stitch_path(near_map, local_path_points, min_gap, blend_m)
