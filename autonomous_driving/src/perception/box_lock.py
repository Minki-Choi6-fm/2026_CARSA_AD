# -*- coding: utf-8 -*-
"""터널/고속도로에서 차량 박스를 "차선 방향 + 저장한 크기 + 가까운 면 기준"으로 고정한다 (ROS 불필요).

왜 필요한가 (2026-10-27)
  라이다 클러스터 박스는 프레임마다 L자 피팅으로 yaw/크기/중심이 새로 계산된다. 멀리서는 차의 한쪽 면만 보이다가 가까워질수록
  다른 면까지 보여서 박스 중심이 앞으로 옮겨 간다. 트래커는 그 중심 변화를 속도로 읽어서 서 있는 차에 13, 5 km/h 같은 속도가 뜬다.
  터널과 고속도로의 차는 차선을 따라 직진하고 차선을 바꾸지 않으므로(사용자 확인) 다음처럼 고정할 수 있다.

    1. 방향(yaw)     : 그 위치의 전역경로(차선) 접선 방향으로 고정
    2. 크기          : 승용차 크기(4.5 x 1.8 m)로 시작해서, 그보다 큰 것을 보면(트럭 등) 그 값으로 키워 저장한다(상한 있음).
                       멀리서 일부만 보인 작은 크기로는 줄이지 않는다
    3. 위치(중심)    : 중심이 아니라 "내 쪽을 향한 면"을 기준으로, 중심 = 가까운 면 + 저장한 길이/2 (내 반대쪽으로)
  이렇게 하면 다가가며 면이 더 보여도 가까운 면의 위치는 그대로라서 중심이 움직이지 않는다.
"""
import math

import numpy as np

LEN_PRIOR_M = 4.5        # 처음 보는 차의 길이 가정(승용차). 멀리서 일부만 보일 때 작은 길이로 시작하면 중심이 길이와 함께 움직인다
WID_PRIOR_M = 1.8
MAX_LEN_M = 5.5          # 승용차 길이 상한. 두 물체가 붙어 커진 클러스터가 저장 크기를 오염시키지 않게 한다
MAX_WID_M = 2.4
SIDE_HYST_M = 3.0        # 나란히 지나갈 때 가까운 면이 앞/뒤로 뒤집히지 않도록 하는 여유 [m]


class PathAxis(object):
    """전역경로 점들로 임의 위치의 진행 방향(접선 yaw)을 구한다."""
    def __init__(self, pts, span=3):
        self.pts = np.asarray(pts, dtype=float).reshape(-1, 2)
        self.span = span

    def valid(self):
        return len(self.pts) >= 2 * self.span + 2

    def yaw_at(self, x, y):
        d2 = (self.pts[:, 0] - x) ** 2 + (self.pts[:, 1] - y) ** 2
        i = int(np.argmin(d2))
        a, b = max(0, i - self.span), min(len(self.pts) - 1, i + self.span)
        dx, dy = self.pts[b, 0] - self.pts[a, 0], self.pts[b, 1] - self.pts[a, 1]
        return math.atan2(dy, dx)


def aabb_half_extents(sx, sy, yaw, axis_yaw):
    """측정된 상자(길이 sx, 폭 sy, 방향 yaw)의 차선 축 기준 반 길이/반 폭 (u=축 방향, v=옆).
    측정 yaw 는 프레임마다 흔들리므로 그 값을 쓰지 않는다(쓰면 가까운 면 위치가 yaw 흔들림만큼 같이 흔들린다).
    차는 차선 방향으로 서 있다고 보고, 측정 방향이 축에서 45도 넘게 벗어나 있으면(L자 피팅이 90도 뒤집힌 경우) 길이와 폭만 맞바꾼다."""
    d = (yaw - axis_yaw + math.pi / 2.0) % math.pi - math.pi / 2.0     # (-90, 90] 도
    if abs(d) > math.pi / 4.0:
        sx, sy = sy, sx
    return sx / 2.0, sy / 2.0


class LockState(object):
    """트랙 하나의 저장값."""
    def __init__(self):
        self.length = LEN_PRIOR_M
        self.width = WID_PRIOR_M
        self.side = 0          # +1: 물체가 나보다 앞(축 방향), -1: 뒤, 0: 아직 모름


def lock_measurement(cx, cy, sx, sy, yaw, ego_x, ego_y, axis_yaw, st):
    """측정 하나를 고정 규칙으로 바꾼다. st(LockState)는 제자리 갱신.
    반환 (중심x, 중심y, 길이, 폭, yaw) - 길이는 axis_yaw 방향, 폭은 그 옆 방향이다."""
    u = (math.cos(axis_yaw), math.sin(axis_yaw))
    v = (-math.sin(axis_yaw), math.cos(axis_yaw))
    hu, hv = aabb_half_extents(sx, sy, yaw, axis_yaw)
    a = (cx - ego_x) * u[0] + (cy - ego_y) * u[1]          # 내 기준 앞(+)/뒤(-) 거리
    b = (cx - ego_x) * v[0] + (cy - ego_y) * v[1]          # 옆(왼쪽 +)
    st.length = min(max(st.length, 2.0 * hu), MAX_LEN_M)
    st.width = min(max(st.width, 2.0 * hv), MAX_WID_M)
    if st.side == 0 or abs(a) > SIDE_HYST_M:
        st.side = 1 if a >= 0.0 else -1
    # 가까운 면: 앞에 있는 물체는 뒤쪽 면, 뒤에 있는 물체는 앞쪽 면 (측정 상자 기준)
    near_a = a - st.side * hu
    c_a = near_a + st.side * st.length / 2.0
    out_x = ego_x + c_a * u[0] + b * v[0]
    out_y = ego_y + c_a * u[1] + b * v[1]
    return out_x, out_y, st.length, st.width, axis_yaw
