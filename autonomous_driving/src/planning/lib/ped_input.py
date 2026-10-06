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
