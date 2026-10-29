# -*- coding: utf-8 -*-
"""ped_input : /perception/pedestrians 를 ped_model 칼만필터 측정으로 바꾼다.

  PedestrianTrack[] + 자차 자세(x, y, yaw, v)
        └─> [(z, R, source, can_spawn)]  ─> PedBank.update()

사용법
  pose = ego_pose_from_odom(odom_msg)
  bank.update(t, measurements(msg.pedestrians, pose, PedParams()))
"""
import math

import numpy as np

from lib import camera_ground
from lib.ped_model import camera_sigma, measurement_cov

SOURCE_CAMERA = 1   # PedestrianTrack.SOURCE_CAMERA


def ego_pose_from_odom(odom):
    p = odom.pose.pose.position
    q = odom.pose.pose.orientation
    yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
    tw = odom.twist.twist.linear
    return p.x, p.y, yaw, math.hypot(tw.x, tw.y)


def measurements(peds, pose, pm):
    ex, ey, eyaw, v = pose
    c, s = math.cos(eyaw), math.sin(eyaw)
    out = []
    for p in peds:
        if p.source == SOURCE_CAMERA:
            ahead = c * (p.x - ex) + s * (p.y - ey)
            sigma = camera_sigma(ahead, pm)
        else:
            sigma = (pm.sigma_lidar, pm.sigma_lidar)
        r = measurement_cov(sigma, eyaw, v, pm)
        out.append((np.array([p.x, p.y]), r, 'perception', True))
    return out


def camera_hazard_trigger(detections, class_name, min_conf=0.4, range_m=35.0, lat_m=5.0, min_aspect=None, project=None):
    """카메라 검출만으로 경고를 낼지 정한다 (터널 전용 상한의 입력). class_name 인 검출 중 조건에 맞는 것이 있으면 (거리, 횡) 중 가장 가까운 것을, 없으면 None.

    왜 (2026-10-29 ped_tunnel_2119): 카메라는 사람을 7.37초부터 안정적으로 봤는데 /perception/pedestrians 는 7.65초에야 올라왔다. 융합이 라이다 클러스터
    (20 m 에서 점 8개)를 기다리느라 0.27초(59 km/h 에서 4.4 m) 늦었다. 이 지연만 없었어도 충돌 속도가 35 km/h 에서 약 1 km/h 로 줄었을 것으로 계산된다.
    조건: class_name 일치, 신뢰도 min_conf 이상, (min_aspect 가 있으면) 세로로 긴 박스 h/w >= min_aspect, 박스 바닥 중앙의 지면 투영이 앞 3~range_m, 옆 lat_m 이내.
    주의: 지면 투영은 차체가 기울면(브레이크) 크게 틀어진다(ped_tunnel_2043 에서 25 m 가 181 m). 그래서 호출하는 쪽은 첫 트리거를 일정 시간 유지(래치)한다.
    detections: class_name, confidence, bbox_x1, bbox_y1, bbox_x2, bbox_y2 속성이 있는 객체들. project: (u, v) -> (앞, 왼쪽) 또는 None (기본 camera_ground).
    """
    project = project or camera_ground.pixel_to_base
    best = None
    for d in detections:
        if d.class_name != class_name or d.confidence < min_conf:
            continue
        w, h = d.bbox_x2 - d.bbox_x1, d.bbox_y2 - d.bbox_y1
        if w <= 0 or h <= 0:
            continue
        if min_aspect is not None and h / float(w) < min_aspect:
            continue
        g = project((d.bbox_x1 + d.bbox_x2) / 2.0, float(d.bbox_y2))
        if g is None or not (3.0 <= g[0] <= range_m) or abs(g[1]) > lat_m:
            continue
        if best is None or g[0] < best[0]:
            best = (g[0], g[1])
    return best


def camera_person_trigger(detections, min_conf=0.4, range_m=35.0, lat_m=5.0, project=None):
    """사람 전용(세로로 긴 박스만). camera_hazard_trigger 참고."""
    return camera_hazard_trigger(detections, 'person', min_conf, range_m, lat_m, min_aspect=1.2, project=project)
