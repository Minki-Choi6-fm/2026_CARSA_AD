#!/usr/bin/env python3
"""라이다 포인트 집합 -> OBB(회전된 바운딩박스) 기하 계산 공용 모듈.

lidar_node.py(원본 클러스터링)와 object_fusion_node.py(카메라로 같은 물체로 확인된
여러 클러스터를 정밀 병합할 때 재계산)가 같은 알고리즘을 쓰기 위해 분리함 - 두 곳에
따로 구현하면 나중에 미묘하게 어긋날 위험이 있음(2026-09-24)."""
import numpy as np

# ---- OBB 방향(yaw) 추정: L-shape fitting ----
# PCA는 물체 모서리(두 면이 섞인 L자 형태)가 찍히면 점이 더 많은 면 쪽으로 주축이 쏠려
# yaw가 틀어짐(상대 차량이 직진 중인데 이쪽으로 튼 것처럼 보일 수 있음) - 그래서 각도를
# 탐색해서 점들이 사각형 변에 제일 가깝게 붙는 각도를 찾는 "closeness criterion"
# (Zhang et al. 2017)으로 교체. 사각형은 90도 대칭이라 0~90도만 탐색하면 충분.
# area-minimization 기준도 먼저 시도했으나, 옆면(긺)/앞면(짧음) 길이차가 큰 L자에서
# 합성 데이터 30케이스 검증 결과 평균오차 24.9도로 PCA(12.97도)보다도 부정확해서 폐기 -
# closeness 기준은 같은 검증에서 평균오차 0.34도 (2026-08-06).
LSHAPE_ANGLE_STEP_DEG = 1.0
LSHAPE_CLOSENESS_EPS_M = 0.05  # 거리 0 나눗셈 방지 + 노이즈 바닥 클립


def fit_rectangle_angle(centered):
    """L-shape fitting (closeness criterion): 0~90도를 탐색해서, 각 점을 그 각도의
    사각형 두 변 중 가까운 쪽까지의 거리 합(의 역수)이 최대가 되는(=점들이 변에 제일
    바짝 붙는) 각도를 찾음. PCA와 달리 모서리(L자) 뷰에서도 물체의 실제 변 방향에
    안정적으로 맞춰짐."""
    angles = np.arange(0.0, 90.0, LSHAPE_ANGLE_STEP_DEG) * np.pi / 180.0
    cos_a, sin_a = np.cos(angles), np.sin(angles)
    p1 = centered[:, 0:1] * cos_a + centered[:, 1:2] * sin_a    # (N, A)
    p2 = -centered[:, 0:1] * sin_a + centered[:, 1:2] * cos_a   # (N, A)
    d1 = np.minimum(p1.max(axis=0, keepdims=True) - p1, p1 - p1.min(axis=0, keepdims=True))
    d2 = np.minimum(p2.max(axis=0, keepdims=True) - p2, p2 - p2.min(axis=0, keepdims=True))
    d = np.maximum(np.minimum(d1, d2), LSHAPE_CLOSENESS_EPS_M)
    score = (1.0 / d).sum(axis=0)
    return angles[np.argmax(score)]


def describe_cluster(cluster_points):
    """x/y 평면에서 L-shape fitting으로 주축을 찾아 OBB(회전된 박스)를 구성. z는 방향
    계산에 안 쓰고 높이(두께)로만 사용 - 관심사는 수평 거리/크기지 z값 자체가 아니기 때문."""
    xy = cluster_points[:, :2]
    z = cluster_points[:, 2]

    xy_centroid = xy.mean(axis=0)
    centered = xy - xy_centroid

    if cluster_points.shape[0] >= 2 and not np.allclose(centered, 0):
        theta = fit_rectangle_angle(centered)
        axis1 = np.array([np.cos(theta), np.sin(theta)], dtype=np.float32)
        axis2 = np.array([-np.sin(theta), np.cos(theta)], dtype=np.float32)
        proj1, proj2 = centered @ axis1, centered @ axis2
        extent1 = proj1.max() - proj1.min()
        extent2 = proj2.max() - proj2.min()
        major_axis, minor_axis = (axis1, axis2) if extent1 >= extent2 else (axis2, axis1)
    else:
        major_axis = np.array([1.0, 0.0])
        minor_axis = np.array([0.0, 1.0])

    proj_major = centered @ major_axis
    proj_minor = centered @ minor_axis
    major_min, major_max = proj_major.min(), proj_major.max()
    minor_min, minor_max = proj_minor.min(), proj_minor.max()
    length = float(major_max - major_min)
    width = float(minor_max - minor_min)

    # 점들의 단순 평균이 아니라, 회전된 박스의 실제 중심으로 보정
    center_offset = (major_min + major_max) / 2.0 * major_axis + (minor_min + minor_max) / 2.0 * minor_axis
    center_xy = xy_centroid + center_offset
    yaw = float(np.arctan2(major_axis[1], major_axis[0]))

    z_min, z_max = float(z.min()), float(z.max())
    height = z_max - z_min
    center_z = (z_min + z_max) / 2.0

    distance = float(np.linalg.norm(center_xy))

    return {
        'center': np.array([center_xy[0], center_xy[1], center_z]),
        'length': length,   # 주축 방향 크기
        'width': width,     # 부축 방향 크기
        'height': height,
        'yaw': yaw,         # 주축이 x축(라이다 전방축)과 이루는 각 [rad]
        'distance': distance,
        'num_points': cluster_points.shape[0],
    }


def rectangle_fit_max_deviation(xy):
    """이 점 집합 전체에 사각형(L-shape) 하나를 맞췄을 때, 네 변 중 가장 가까운 변까지도
    가장 많이 벗어난 정도(상위 5% 지점 기준). 차 모서리(L자)처럼 실제로 두 개의 곧은
    변으로 이루어진 물체는 이 값이 작고, 커브 가드레일처럼 사각형 하나로 설명 안 되는
    구조물은 이 값이 큼. 단순 max가 아니라 95퍼센타일을 쓰는 이유: 사이드미러/안테나 같은
    실제 돌출부나 센서 노이즈 점 한두 개가 껴있어도 그 소수 이상치 때문에 흔들리지 않게 함."""
    centroid = xy.mean(axis=0)
    centered = xy - centroid
    theta = fit_rectangle_angle(centered)
    cos_a, sin_a = np.cos(theta), np.sin(theta)
    p1 = centered[:, 0] * cos_a + centered[:, 1] * sin_a
    p2 = -centered[:, 0] * sin_a + centered[:, 1] * cos_a
    d1 = np.minimum(p1.max() - p1, p1 - p1.min())
    d2 = np.minimum(p2.max() - p2, p2 - p2.min())
    return float(np.percentile(np.minimum(d1, d2), 95))
