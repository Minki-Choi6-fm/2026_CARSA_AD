#!/usr/bin/env python3
import numpy as np
import rospy
import sensor_msgs.point_cloud2 as pc2
from sensor_msgs.msg import PointCloud2, Imu
from geometry_msgs.msg import Point, Vector3
from visualization_msgs.msg import Marker, MarkerArray
from sklearn.cluster import DBSCAN
from morai_msgs.msg import LidarCluster, LidarClusterArray

# ---- ROI crop (라이다 좌표계 기준, m) ----
# x=전방, y=좌측(+)/우측(-), z=위 (REP-103 오른손좌표계 표준, udp_bridge.py에서 2026-08-05
# 이후 x,y스왑+y부호반전으로 이 관례 확정)
# 전후 연속 박스 하나로 통일 (2026-08-06) - 예전엔 전방/후방을 0.5m 근접컷으로 나눠서 잘랐는데,
# 그 컷은 자차 반사 제거가 목적이었고 지금은 그 역할을 아래 자차 제외 박스가 x/y/z 다 보고
# 더 정확히 하고 있어서 중복. 게다가 근접컷을 남겨두면 추월 차량이 라이다 x=0 부근(옆으로
# 스쳐가는 순간)을 지날 때 y가 멀어도 그대로 잘려나가는 문제가 있어서 아예 없앰.
ROI_X_MIN, ROI_X_MAX = -30.0, 60.0               # x: 후방 30m ~ 전방 60m
ROI_LATERAL_MIN, ROI_LATERAL_MAX = -15.0, 15.0   # y: 좌우 (대칭이라 부호반전 영향 없음)
ROI_Z_MIN, ROI_Z_MAX = -3.0, 2.0                 # z: 상하 (지면 제거는 아래서 별도 처리, 여기선 극단값만 컷)

# ---- 자차 본체 제외 (라이다가 자기 차체를 찍는 반사 제거) ----
# 차량 스펙(2023 Hyundai Ioniq5): Length=4.635, Width=1.892, Height=2.434,
# Wheelbase=3.0, Front Overhang=0.845, Rear Overhang=0.79.
# 뒷차축(x=0) 기준 네이티브 범위: 뒷범퍼=-0.79, 앞범퍼=Wheelbase+FrontOverhang=3.845,
# 좌우=폭/2=±0.946, 바닥(지면)=-0.3, 지붕=바닥+Height=2.134 (전부 2026-08-05 확인).
# 여기서 라이다 마운트(x=1.4,y=0,z=1.23)를 빼서 "라이다 프레임 기준" 자차박스로 환산.
EGO_VEHICLE_X_MIN, EGO_VEHICLE_X_MAX = -0.79 - 1.4, 3.845 - 1.4   # -2.19 ~ 2.445
EGO_VEHICLE_Y_MIN, EGO_VEHICLE_Y_MAX = -1.892 / 2, 1.892 / 2       # -0.946 ~ 0.946
EGO_VEHICLE_Z_MIN, EGO_VEHICLE_Z_MAX = -0.3 - 1.23, 2.134 - 1.23   # -1.53 ~ 0.904
EGO_VEHICLE_MARGIN_M = 0.1  # 범퍼/사이드미러 등 스펙에 안 잡히는 돌출부 여유

# ---- 지면 제거 (z-threshold) ----
# MORAI 차량 좌표계 z=0은 지면이 아니라 차축 부근 - 센서 edit모드 확인 결과 실제 지면은
# z=-0.3 (2026-08-05). 그래서 마운트값(1.23)을 그대로 쓰면 안 되고 지면 기준으로 보정.
LIDAR_MOUNT_Z = 1.23             # MORAI 마운트 설정값 (z=0=차축 기준)
VEHICLE_Z_GROUND_OFFSET = -0.3   # MORAI 좌표계에서 실제 지면의 z값
LIDAR_HEIGHT_M = LIDAR_MOUNT_Z - VEHICLE_Z_GROUND_OFFSET  # 지면 기준 실제 라이다 높이 (1.53m)
GROUND_MARGIN_M = 0.15  # 노이즈/미세 굴곡 여유
GROUND_Z_THRESH = -LIDAR_HEIGHT_M + GROUND_MARGIN_M

# ---- DBSCAN 클러스터링 ----
DBSCAN_EPS_M = 0.5
DBSCAN_MIN_SAMPLES = 5

# ---- 클러스터 후처리 필터 ----
# 도로 경계 턱(연석)처럼 낮고 얇은 클러스터를 걸러내기 위한 최소 높이.
# 사람/차량/신호등 기둥 등 실제 관심 물체는 이보다 훨씬 큼.
MIN_CLUSTER_HEIGHT_M = 0.3

# ---- OBB 방향(yaw) 추정: L-shape fitting ----
# PCA는 물체 모서리(두 면이 섞인 L자 형태)가 찍히면 점이 더 많은 면 쪽으로 주축이 쏠려
# yaw가 틀어짐(상대 차량이 직진 중인데 이쪽으로 튼 것처럼 보일 수 있음) - 그래서 각도를
# 탐색해서 점들이 사각형 변에 제일 가깝게 붙는 각도를 찾는 "closeness criterion"
# (Zhang et al. 2017)으로 교체. 사각형은 90도 대칭이라 0~90도만 탐색하면 충분.
# area-minimization 기준도 먼저 시도했으나, 옆면(김)/앞면(짧음) 길이차가 큰 L자에서
# 합성 데이터 30케이스 검증 결과 평균오차 24.9도로 PCA(12.97도)보다도 부정확해서 폐기 -
# closeness 기준은 같은 검증에서 평균오차 0.34도 (2026-08-06).
LSHAPE_ANGLE_STEP_DEG = 1.0
LSHAPE_CLOSENESS_EPS_M = 0.05  # 거리 0 나눗셈 방지 + 노이즈 바닥 클립

# ---- 긴 클러스터 곡률 기반 분할 ----
# 커브 구간 가드레일처럼 길게 이어진 구조물은 물리적으로 계속 연결되어 있어서 DBSCAN이
# 전체를 하나의 클러스터로 묶어버림. 그 위에 OBB(사각형) 하나를 맞추면 휘어진 정도만큼
# 폭이 실제보다 부풀려진 박스가 나와서 주행경로를 불필요하게 막는 문제가 실측 확인됨
# (2026-09-24). 무조건 일정 길이로 자르지 않고, Ramer-Douglas-Peucker 방식으로 "양 끝을
# 잇는 직선에서 가장 멀리 벗어난 점"을 찾아 그 벗어난 정도(≈곡률)가 기준을 넘을 때만
# 재귀적으로 분할 - 곧은 구조물(똑바른 가드레일, 벽, 큰 차량 등)은 안 쪼개지고 그대로 유지됨.
CURVATURE_SPLIT_MIN_LENGTH_M = 3.0   # 이보다 짧은 클러스터는 분할 검토 대상에서 제외(작은 물체 보호)
CURVATURE_SPLIT_SAGITTA_M = 0.6      # 양끝 직선 대비 벗어난 거리가 이보다 크면 그 점에서 분할
                                      # (2026-09-24: 0.3 -> 0.6 - 너무 민감해서 완화했다가, 5.0/1.0까지
                                      # 널널하게 갔더니 이번엔 너무 안 쪼개져서 3.0/0.6으로 원복)

# 2026-09-24: 차가 모서리(L자)로 찍히면 그 꺾이는 지점이 "직선에서 크게 벗어난 점"으로
# 오인되어 커브와 똑같이 분할 대상이 되는 회귀 실측 확인 - 분할 여부를 정하기 전에,
# 기존 L-shape fitting으로 사각형 하나가 이 클러스터를 얼마나 잘 설명하는지부터 확인해서
# 게이트로 씀. 위 SAGITTA_M(양끝 직선 기준)이랑은 측정 기준 자체가 달라 스케일이 다름 -
# 실측: 차 모서리 최대편차 0.084m, 커브 가드레일 최대편차 0.330m로 명확히 구분됨.
CURVATURE_SPLIT_RECT_RESIDUAL_M = 0.2  # 이 이하면 사각형으로 이미 잘 설명됨(=차 등 강체) -> 분할 안 함


class LidarNode:
    def __init__(self):
        self.gravity_rotation = np.eye(3, dtype=np.float32)  # /imu 수신 전까지는 무보정(단위행렬)

        self.roi_lateral = (rospy.get_param('~roi_lateral_min', ROI_LATERAL_MIN),
                            rospy.get_param('~roi_lateral_max', ROI_LATERAL_MAX))
        self.roi_x = (rospy.get_param('~roi_x_min', ROI_X_MIN),
                      rospy.get_param('~roi_x_max', ROI_X_MAX))
        self.roi_z = (rospy.get_param('~roi_z_min', ROI_Z_MIN), rospy.get_param('~roi_z_max', ROI_Z_MAX))
        self.ego_x = (rospy.get_param('~ego_x_min', EGO_VEHICLE_X_MIN) - EGO_VEHICLE_MARGIN_M,
                      rospy.get_param('~ego_x_max', EGO_VEHICLE_X_MAX) + EGO_VEHICLE_MARGIN_M)
        self.ego_y = (rospy.get_param('~ego_y_min', EGO_VEHICLE_Y_MIN) - EGO_VEHICLE_MARGIN_M,
                      rospy.get_param('~ego_y_max', EGO_VEHICLE_Y_MAX) + EGO_VEHICLE_MARGIN_M)
        self.ego_z = (rospy.get_param('~ego_z_min', EGO_VEHICLE_Z_MIN) - EGO_VEHICLE_MARGIN_M,
                      rospy.get_param('~ego_z_max', EGO_VEHICLE_Z_MAX) + EGO_VEHICLE_MARGIN_M)
        self.ground_z_thresh = rospy.get_param('~ground_z_thresh', GROUND_Z_THRESH)
        self.dbscan_eps = rospy.get_param('~dbscan_eps', DBSCAN_EPS_M)
        self.dbscan_min_samples = rospy.get_param('~dbscan_min_samples', DBSCAN_MIN_SAMPLES)
        self.min_cluster_height = rospy.get_param('~min_cluster_height', MIN_CLUSTER_HEIGHT_M)

        self.filtered_pub = rospy.Publisher('/lidar/filtered_points', PointCloud2, queue_size=1)
        self.marker_pub = rospy.Publisher('/lidar/cluster_markers', MarkerArray, queue_size=1)
        self.cluster_pub = rospy.Publisher('/lidar/clusters', LidarClusterArray, queue_size=1)

        # PointCloud2도 기본 buff_size(64KB)를 넘기 쉬운 큰 메시지라 camera_detection_node와
        # 동일한 이유로 buff_size를 키워둠 (지연 누적 방지).
        rospy.Subscriber('/lidar/points', PointCloud2, self._on_cloud, queue_size=1, buff_size=2**24)
        rospy.Subscriber('/imu', Imu, self._on_imu, queue_size=1)

    def _on_imu(self, imu_msg):
        q = imu_msg.orientation
        self.gravity_rotation = self._quat_to_rotmat(q.x, q.y, q.z, q.w)

    @staticmethod
    def _quat_to_rotmat(x, y, z, w):
        return np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ], dtype=np.float32)

    def _on_cloud(self, cloud_msg):
        points = np.array(
            list(pc2.read_points(cloud_msg, field_names=('x', 'y', 'z'), skip_nans=True)),
            dtype=np.float32)
        if points.shape[0] == 0:
            return

        roi_points = self._crop_roi(points)
        roi_points = self._exclude_ego_vehicle(roi_points)
        if roi_points.shape[0] == 0:
            return

        # 브레이크/엑셀 시 차체 피치로 라이다가 기울어지면 raw z만으로는 지면 판정이 흔들림 -
        # IMU 자세로 중력 기준 높이를 따로 계산해서 "지면이냐 아니냐" 판정에만 사용.
        # ROI/자차제외/클러스터링/OBB는 전부 원본(raw) 좌표 그대로 사용 (라이다에 고정된
        # 물체들 - 자차 본체 등 - 은 라이다랑 같이 기울어지므로 보정하면 오히려 틀어짐).
        gravity_z = (roi_points @ self.gravity_rotation.T)[:, 2]
        obstacle_points = roi_points[gravity_z > self.ground_z_thresh]

        if obstacle_points.shape[0] < self.dbscan_min_samples:
            self.filtered_pub.publish(pc2.create_cloud_xyz32(cloud_msg.header, obstacle_points[:0]))
            self._publish_markers(cloud_msg.header, [])
            self._publish_clusters(cloud_msg.header, [])
            return

        labels = DBSCAN(eps=self.dbscan_eps, min_samples=self.dbscan_min_samples).fit_predict(
            obstacle_points[:, :2])

        clusters = []
        kept_points = []
        for label in set(labels):
            if label == -1:
                continue  # noise
            raw_cluster_points = obstacle_points[labels == label]
            for cluster_points in self._split_curved_cluster(raw_cluster_points, self.dbscan_min_samples):
                cluster = self._describe_cluster(cluster_points)
                if cluster['height'] < self.min_cluster_height:
                    continue  # 연석 등 낮은 턱 걸러냄
                clusters.append(cluster)
                kept_points.append(cluster_points)

        filtered_cloud = np.concatenate(kept_points, axis=0) if kept_points else obstacle_points[:0]
        self.filtered_pub.publish(pc2.create_cloud_xyz32(cloud_msg.header, filtered_cloud))

        self._publish_markers(cloud_msg.header, clusters)
        self._publish_clusters(cloud_msg.header, clusters)

    def _crop_roi(self, points):
        x_min, x_max = self.roi_x
        lat_min, lat_max = self.roi_lateral
        z_min, z_max = self.roi_z
        mask = (
            (points[:, 0] >= x_min) & (points[:, 0] <= x_max) &
            (points[:, 1] >= lat_min) & (points[:, 1] <= lat_max) &
            (points[:, 2] >= z_min) & (points[:, 2] <= z_max)
        )
        return points[mask]

    def _exclude_ego_vehicle(self, points):
        """ROI는 근접 컷 없이 통으로 크롭하므로 자차 반사가 그대로 남아있음 -
        자차 실제 바운딩박스(스펙 기반)로 별도 제외."""
        x_min, x_max = self.ego_x
        y_min, y_max = self.ego_y
        z_min, z_max = self.ego_z
        inside_ego = (
            (points[:, 0] >= x_min) & (points[:, 0] <= x_max) &
            (points[:, 1] >= y_min) & (points[:, 1] <= y_max) &
            (points[:, 2] >= z_min) & (points[:, 2] <= z_max)
        )
        return points[~inside_ego]

    def _ego_vehicle_marker(self, header):
        """필터링에만 쓰던 자차 바운딩박스를 rviz에 노란 반투명 박스로 시각화 -
        라이다 기준으로 차체가 실제로 어디 있는지 눈으로 확인하기 위함."""
        x_min, x_max = self.ego_x
        y_min, y_max = self.ego_y
        z_min, z_max = self.ego_z

        box = Marker()
        box.header = header
        box.ns = 'ego_vehicle'
        box.id = 0
        box.type = Marker.CUBE
        box.action = Marker.ADD
        box.pose.position.x = (x_min + x_max) / 2.0
        box.pose.position.y = (y_min + y_max) / 2.0
        box.pose.position.z = (z_min + z_max) / 2.0
        box.pose.orientation.w = 1.0
        box.scale.x = x_max - x_min
        box.scale.y = y_max - y_min
        box.scale.z = z_max - z_min
        box.color.r, box.color.g, box.color.b, box.color.a = 1.0, 1.0, 0.0, 0.25
        box.lifetime = rospy.Duration(0.2)
        return box

    @staticmethod
    def _rdp_split_ranges(points_xy, min_samples):
        """주축 방향으로 정렬된 (N,2) 배열을 받아, RDP 방식으로 (start, end) 인덱스
        슬라이스 목록으로 분할. 양 끝을 잇는 직선에서 가장 멀리 벗어난 점의 거리가
        CURVATURE_SPLIT_SAGITTA_M을 넘으면 그 점에서 재귀적으로 둘로 나눔 - 안 넘으면
        (직선에 가까우면) 분할 없이 통째로 반환."""
        n = points_xy.shape[0]
        if n < 2 * min_samples:
            return [(0, n)]

        p0, p1 = points_xy[0], points_xy[-1]
        edge = p1 - p0
        edge_len = np.linalg.norm(edge)
        if edge_len < 1e-6:
            return [(0, n)]

        to_points = points_xy - p0
        cross = to_points[:, 0] * edge[1] - to_points[:, 1] * edge[0]
        dist = np.abs(cross) / edge_len

        idx_max = int(np.argmax(dist))
        # 2026-09-24: 분할 지점 한쪽이 min_samples보다 작아지면(사이드미러/안테나 등 돌출
        # 노이즈 점 한두 개가 우연히 최대편차로 뽑힌 경우) 실측으로 1~2점짜리 쓰레기
        # 클러스터가 따로 생기는 문제 확인 - 양쪽 다 최소 점 개수 이상일 때만 분할.
        if (dist[idx_max] <= CURVATURE_SPLIT_SAGITTA_M or idx_max in (0, n - 1)
                or idx_max + 1 < min_samples or n - idx_max < min_samples):
            return [(0, n)]

        left = LidarNode._rdp_split_ranges(points_xy[:idx_max + 1], min_samples)
        right = [(s + idx_max, e + idx_max)
                 for s, e in LidarNode._rdp_split_ranges(points_xy[idx_max:], min_samples)]
        return left + right

    @staticmethod
    def _rectangle_fit_max_deviation(xy):
        """이 클러스터 전체에 사각형(L-shape) 하나를 맞췄을 때, 네 변 중 가장 가까운
        변까지도 가장 많이 벗어난 정도(상위 5% 지점 기준). 차 모서리(L자)처럼 실제로
        두 개의 곧은 변으로 이루어진 물체는 이 값이 작고(전 구간 실측 평균오차 0.34도
        수준), 커브 가드레일처럼 사각형 하나로 설명 안 되는 구조물은 이 값이 큼 - 이
        둘을 구분해서, 차를 커브로 오인해 반토막 내는 걸 방지하기 위한 게이트로 사용.
        단순 max가 아니라 95퍼센타일을 쓰는 이유: 사이드미러/안테나 같은 실제 돌출부나
        센서 노이즈 점 한두 개가 껴있어도 그 소수 이상치 때문에 게이트가 뚫리지 않게 함
        (실측 확인: 그 한두 점 때문에 뒤 분할단계에서 1~2점짜리 유령 클러스터 발생)."""
        centroid = xy.mean(axis=0)
        centered = xy - centroid
        theta = LidarNode._fit_rectangle_angle(centered)
        cos_a, sin_a = np.cos(theta), np.sin(theta)
        p1 = centered[:, 0] * cos_a + centered[:, 1] * sin_a
        p2 = -centered[:, 0] * sin_a + centered[:, 1] * cos_a
        d1 = np.minimum(p1.max() - p1, p1 - p1.min())
        d2 = np.minimum(p2.max() - p2, p2 - p2.min())
        return float(np.percentile(np.minimum(d1, d2), 95))

    @staticmethod
    def _split_curved_cluster(cluster_points, min_samples):
        """길고 휘어진 클러스터(커브 구간 가드레일 등)를 곡률 기준으로 여러 조각으로
        나눔. 짧은 클러스터, 이미 사각형 하나로 잘 설명되는 클러스터(차 모서리 등)는
        그대로 1개짜리 리스트로 반환됨."""
        xy = cluster_points[:, :2]
        extent = float(np.ptp(xy, axis=0).max())
        if extent < CURVATURE_SPLIT_MIN_LENGTH_M:
            return [cluster_points]

        # 2026-09-24: 차가 모서리(L자)로 찍히면 그 꺾이는 지점이 "직선에서 크게 벗어난
        # 점"으로 오인되어 커브와 똑같이 분할 대상이 되는 회귀 실측 확인 - L-shape
        # fitting(기존 알고리즘)으로 이 클러스터가 사각형 하나에 이미 잘 들어맞으면
        # (차 모서리처럼 두 곧은 변으로 설명 가능하면) 곡률 분할 자체를 건너뜀.
        if LidarNode._rectangle_fit_max_deviation(xy) <= CURVATURE_SPLIT_RECT_RESIDUAL_M:
            return [cluster_points]

        centroid = xy.mean(axis=0)
        centered = xy - centroid
        cov = np.cov(centered.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        major_axis = eigvecs[:, np.argmax(eigvals)]

        order = np.argsort(centered @ major_axis)
        sorted_points = cluster_points[order]
        sorted_xy = xy[order]

        ranges = LidarNode._rdp_split_ranges(sorted_xy, min_samples)
        if len(ranges) <= 1:
            return [cluster_points]
        return [sorted_points[s:e] for s, e in ranges]

    @staticmethod
    def _fit_rectangle_angle(centered):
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

    @staticmethod
    def _describe_cluster(cluster_points):
        """x/y 평면에서 L-shape fitting으로 주축을 찾아 OBB(회전된 박스)를 구성. z는 방향
        계산에 안 쓰고 높이(두께)로만 사용 - 관심사는 수평 거리/크기지 z값 자체가 아니기 때문."""
        xy = cluster_points[:, :2]
        z = cluster_points[:, 2]

        xy_centroid = xy.mean(axis=0)
        centered = xy - xy_centroid

        if cluster_points.shape[0] >= 2 and not np.allclose(centered, 0):
            theta = LidarNode._fit_rectangle_angle(centered)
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

    def _publish_markers(self, header, clusters):
        markers = MarkerArray()

        clear = Marker()
        clear.header = header
        clear.action = Marker.DELETEALL
        markers.markers.append(clear)

        markers.markers.append(self._ego_vehicle_marker(header))

        for i, cluster in enumerate(clusters):
            box = Marker()
            box.header = header
            box.ns = 'clusters'
            box.id = i
            box.type = Marker.CUBE
            box.action = Marker.ADD
            box.pose.position.x = float(cluster['center'][0])
            box.pose.position.y = float(cluster['center'][1])
            box.pose.position.z = float(cluster['center'][2])
            box.pose.orientation.z = float(np.sin(cluster['yaw'] / 2.0))
            box.pose.orientation.w = float(np.cos(cluster['yaw'] / 2.0))
            box.scale.x = max(cluster['length'], 0.1)
            box.scale.y = max(cluster['width'], 0.1)
            box.scale.z = max(cluster['height'], 0.1)
            box.color.r, box.color.g, box.color.b, box.color.a = 0.0, 1.0, 0.0, 0.4
            box.lifetime = rospy.Duration(0.2)
            markers.markers.append(box)

            label = Marker()
            label.header = header
            label.ns = 'cluster_labels'
            label.id = i
            label.type = Marker.TEXT_VIEW_FACING
            label.action = Marker.ADD
            label.pose.position.x = float(cluster['center'][0])
            label.pose.position.y = float(cluster['center'][1])
            label.pose.position.z = float(cluster['center'][2]) + cluster['height'] / 2.0 + 0.3
            label.pose.orientation.w = 1.0
            label.scale.z = 0.4
            label.color.r, label.color.g, label.color.b, label.color.a = 1.0, 1.0, 1.0, 1.0
            label.text = "{:.1f}m ({}pts)".format(cluster['distance'], cluster['num_points'])
            label.lifetime = rospy.Duration(0.2)
            markers.markers.append(label)

        self.marker_pub.publish(markers)

    @staticmethod
    def _to_cluster_msg(cluster):
        msg = LidarCluster()
        msg.center = Point(x=float(cluster['center'][0]), y=float(cluster['center'][1]), z=float(cluster['center'][2]))
        msg.size = Vector3(x=cluster['length'], y=cluster['width'], z=cluster['height'])
        msg.yaw = cluster['yaw']
        msg.distance = cluster['distance']
        msg.num_points = cluster['num_points']
        return msg

    def _publish_clusters(self, header, clusters):
        msg = LidarClusterArray()
        msg.header = header
        msg.clusters = [self._to_cluster_msg(c) for c in clusters]
        self.cluster_pub.publish(msg)


def main():
    rospy.init_node('lidar_node')
    LidarNode()
    rospy.spin()


if __name__ == '__main__':
    main()
