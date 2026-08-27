"""카메라1-라이다 extrinsic/intrinsic 캘리브레이션.

라이다 데이터 프레임은 x=전방, y=좌측, z=위 (REP-103 오른손좌표계 표준: x×y=z).
udp_bridge.py를 2026-08-05에 이 관례(x,y 스왑 + y 부호반전)로 통일함. 이 파일도 전부
이 기준으로 계산한다.

MORAI 마운트 설정 (실측):
  lidar   x=1.4, y=0,   z=1.23, roll=0, pitch=0, yaw=0
  camera1 x=1.9, y=0,   z=1.20, roll=0, pitch=2, yaw=0 (Width=1280, Height=720, FOV=90)
"""
import numpy as np

# ---- 카메라 intrinsic ----
# fx=fy 가정(정사각형 픽셀) - 렌더링 카메라라 사실상 항상 성립. 렌즈 왜곡 없음으로 가정(시뮬레이터).
IMG_W, IMG_H = 1280, 720
CAMERA_FOV_DEG = 90.0  # 수평 FOV, 사용자 확인 완료

_FX = (IMG_W / 2.0) / np.tan(np.radians(CAMERA_FOV_DEG / 2.0))
K = np.array([
    [_FX, 0.0, IMG_W / 2.0],
    [0.0, _FX, IMG_H / 2.0],
    [0.0, 0.0, 1.0],
], dtype=np.float32)

# ---- 마운트 오프셋 (라이다 데이터 프레임 x=전방,y=좌우,z=위 기준, 마운트값과 축이 같아서 그대로 뺌) ----
# 전방차이 = 1.9-1.4 = 0.5m, 좌우차이 = 0, 높이차이 = 1.20-1.23 = -0.03m
LIDAR_TO_CAM_T = np.array([0.5, 0.0, -0.03], dtype=np.float32)  # 카메라 위치(라이다 프레임 기준)

# 카메라 마운트 pitch (마운트 관례의 "옆"축 = 라이다 데이터 프레임의 y축 기준 회전)
# 부호 실측 검증 완료 (2026-08-01, 당시 라이다 프레임이 x=옆이던 시절 기준으로 검증됐지만
# 물리적 카메라 기울기 자체는 축 관례 변경과 무관하므로 부호는 그대로 유효): +2.0일 때
# 가드레일 기둥 위치에 정확히 맞음 (-2.0은 도로 바닥 쪽으로 눈에 띄게 벗어남).
CAMERA_PITCH_DEG = 2.0


def _build_rotation():
    # 축 관례 변환: 라이다 데이터 프레임(x=전방,y=좌측,z=위) -> 카메라 광학 프레임(x=오른쪽,y=아래,z=전방)
    #   camera_right = -lidar_y(좌측의 반대 = 오른쪽), camera_down = -lidar_z(위의 반대), camera_forward = lidar_x(전방)
    # y가 "좌측"이라 카메라 오른쪽을 얻으려면 부호 반전 필요 (2026-08-05 y부호 반전에 맞춰 갱신).
    r_conv = np.array([
        [0.0, -1.0, 0.0],
        [0.0, 0.0, -1.0],
        [1.0, 0.0, 0.0],
    ], dtype=np.float32)

    theta = np.radians(CAMERA_PITCH_DEG)
    r_pitch = np.array([
        [1.0, 0.0, 0.0],
        [0.0, np.cos(theta), -np.sin(theta)],
        [0.0, np.sin(theta), np.cos(theta)],
    ], dtype=np.float32)

    return r_pitch @ r_conv


LIDAR_TO_CAM_R = _build_rotation()  # 라이다 데이터 프레임 -> 카메라 광학 프레임 회전


def project_lidar_to_camera(points_lidar):
    """points_lidar: (N,3) 라이다 데이터 프레임 좌표.
    반환: (pixels (M,2), cam_points (M,3)) - 카메라 앞쪽(z>0.1)에 있는 점들만."""
    cam_points = (points_lidar - LIDAR_TO_CAM_T) @ LIDAR_TO_CAM_R.T
    in_front = cam_points[:, 2] > 0.1
    cam_points = cam_points[in_front]
    if cam_points.shape[0] == 0:
        return np.empty((0, 2), dtype=np.float32), cam_points

    proj = (K @ cam_points.T).T
    pixels = proj[:, :2] / proj[:, 2:3]
    return pixels, cam_points


def project_point_to_camera(point_lidar):
    """단일 점(x,y,z) 투영. 카메라 뒤쪽이면 None 반환."""
    pixels, cam_points = project_lidar_to_camera(np.array([point_lidar], dtype=np.float32))
    if pixels.shape[0] == 0:
        return None
    return pixels[0], cam_points[0]


def obb_corners_3d(center, length, width, height, yaw):
    """LidarCluster의 OBB(center,length,width,height,yaw) -> 8개 꼭짓점(라이다 프레임, (8,3))."""
    major = np.array([np.cos(yaw), np.sin(yaw)], dtype=np.float32)
    minor = np.array([-np.sin(yaw), np.cos(yaw)], dtype=np.float32)
    cx, cy, cz = center
    corners = []
    for dl in (-length / 2.0, length / 2.0):
        for dw in (-width / 2.0, width / 2.0):
            x = cx + dl * major[0] + dw * minor[0]
            y = cy + dl * major[1] + dw * minor[1]
            for dz in (-height / 2.0, height / 2.0):
                corners.append([x, y, cz + dz])
    return np.array(corners, dtype=np.float32)


def project_obb_to_bbox2d(center, length, width, height, yaw):
    """OBB를 이미지에 투영해서 2D bbox(u1,v1,u2,v2)로 감싼 값 반환. 카메라 뒤쪽이면 None."""
    corners = obb_corners_3d(center, length, width, height, yaw)
    pixels, _ = project_lidar_to_camera(corners)
    if pixels.shape[0] == 0:
        return None
    u_min, v_min = pixels.min(axis=0)
    u_max, v_max = pixels.max(axis=0)
    return int(u_min), int(v_min), int(u_max), int(v_max)
