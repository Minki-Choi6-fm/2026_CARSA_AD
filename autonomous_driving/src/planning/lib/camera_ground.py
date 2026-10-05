# -*- coding: utf-8 -*-
"""카메라1 박스 -> 지면 위 위치 (ROS 불필요).

카메라 사람 박스의 바닥 중앙 픽셀과 지면 평면의 교점으로 보행자 위치를 구한다. 라이다 클러스터가 없거나(점 5개 미만) 융합/트래커를 못 거쳐도
카메라가 사람을 보면 위치와 이동 방향을 얻는다.

상수는 perception/calibration.py 와 같다(카메라1: x=1.9 z=1.20 pitch=2, 1280x720 FOV 90, 라이다: x=1.4 z=1.23, 지면은 라이다 아래 1.53m).
실주행 기록(ped_stages.bag) 검증: 10~21m 에서 라이다 클러스터 위치와 거리 오차 평균 0.2m / 표준편차 0.7m, 옆 오차 평균 0.1m.
"""
import math

IMG_W, IMG_H = 1280, 720
FOV_DEG = 90.0
FX = (IMG_W / 2.0) / math.tan(math.radians(FOV_DEG / 2.0))
CX, CY = IMG_W / 2.0, IMG_H / 2.0
CAM_IN_LIDAR = (0.5, 0.0, -0.03)     # 카메라 위치(라이다 프레임)
PITCH_DEG = 2.0
GROUND_Z = -1.53                     # 지면 높이(라이다 프레임)
LIDAR_X_FROM_REAR = 1.4              # 라이다 -> 뒷차축(base_link)


def _r_cam_from_lidar():
    """라이다 프레임(x 전방, y 좌, z 위) -> 카메라 광학 프레임(x 우, y 아래, z 전방). calibration._build_rotation 과 동일."""
    conv = [[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]]
    th = math.radians(PITCH_DEG)
    pitch = [[1.0, 0.0, 0.0], [0.0, math.cos(th), -math.sin(th)], [0.0, math.sin(th), math.cos(th)]]
    return [[sum(pitch[i][k] * conv[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


_R = _r_cam_from_lidar()


def pixel_to_base(u, v):
    """픽셀 (u, v)(보통 사람 박스 바닥 중앙)의 시선과 지면의 교점 -> 뒷차축 기준 (앞 x[m], 왼쪽 y[m]). 지면에 안 닿으면 None."""
    d_cam = ((u - CX) / FX, (v - CY) / FX, 1.0)
    # 라이다 프레임 방향 = R^T d_cam
    d = tuple(sum(_R[k][i] * d_cam[k] for k in range(3)) for i in range(3))
    if d[2] >= -1e-6:
        return None
    t = (GROUND_Z - CAM_IN_LIDAR[2]) / d[2]
    x = CAM_IN_LIDAR[0] + t * d[0]
    y = CAM_IN_LIDAR[1] + t * d[1]
    return x + LIDAR_X_FROM_REAR, y


def base_to_pixel(x_base, y, z=GROUND_Z):
    """검증용 역변환: 뒷차축 기준 지면 점 -> 픽셀."""
    p = (x_base - LIDAR_X_FROM_REAR - CAM_IN_LIDAR[0], y - CAM_IN_LIDAR[1], z - CAM_IN_LIDAR[2])
    c = tuple(sum(_R[i][k] * p[k] for k in range(3)) for i in range(3))
    if c[2] <= 0.1:
        return None
    return FX * c[0] / c[2] + CX, FX * c[1] / c[2] + CY
