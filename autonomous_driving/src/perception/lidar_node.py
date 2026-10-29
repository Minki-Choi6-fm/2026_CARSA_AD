#!/usr/bin/env python3
import numpy as np
import rospy
import sensor_msgs.point_cloud2 as pc2
from sensor_msgs.msg import PointCloud2, Imu
from std_msgs.msg import Bool
from geometry_msgs.msg import Point, Vector3
from visualization_msgs.msg import Marker, MarkerArray
from sklearn.cluster import DBSCAN
from morai_msgs.msg import LidarCluster, LidarClusterArray

import cluster_geometry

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

# 2026-10-04: 단일 평평한 문턱(-1.32 등) 대신 "거리에 비례해 커지는" 문턱으로 교체.
# 원인: IMU 피치 보정(_on_imu/gravity_rotation)이 라이다 스캔과 타임스탬프 동기화가
# 안 되어 있어, 주행 중 차체가 계속 미세하게 피칭(실측 ±1~2.4°, 약 2초 주기, 급브레이크가
# 아니어도 항시 발생)할 때 잔차 각도오차가 남는다. 이 오차로 인한 높이오차는
# range * sin(angle_error) 로 거리에 비례해 커지므로(ROI 60m 끝에서 2° 오차 = 약 2m),
# 평평한 여유값으로는 가까운 거리에 맞추면 먼 거리에서 지면이 못 걸러지고, 먼 거리에
# 맞추면 가까운 거리의 저고도 장애물(연석/콘 등)이 잘려나간다. 그래서
# "기본 여유 + 거리 * tan(안전각도)" 형태의 거리비례 여유로 바꿔 양쪽을 동시에 만족.
# 2026-10-10: 0.15 -> 0.08. 19m 거리 박스에서 위 한 줄(z=-0.34)은 문턱을 넘었는데 바로
# 아래 줄(z=-1.03~-1.07)이 0.03~0.07m 차이로 못 넘어서 따로 떨어져 있었다(DBSCAN은
# x,y만 보고 묶으므로, 같은 x,y에 z만 다른 두 줄은 둘 다 obstacle_points 에 들어오기만
# 하면 보통 하나로 묶인다 - 아래 줄이 애초에 obstacle_points 에서 빠져서 묶일 점이 없었던
# 것). 이 상수는 거리비례(GROUND_MARGIN_ANGLE_DEG, 건드리면 안 되는 쪽 - 2026-10-09
# 실측으로 확인됨)가 아니라 거리 0 부근 고정 여유라 먼 거리 유령 클러스터 위험과는 무관.
# 대가: 가까운 거리 지면 노이즈/미세굴곡을 거르는 여유가 그만큼 줄어든다 - 가까운 거리에서
# 가짜 클러스터가 늘면 이 값을 다시 올릴 것.
GROUND_MARGIN_BASE_M = 0.08   # 거리 0 부근 여유(노이즈/미세굴곡용)
GROUND_MARGIN_ANGLE_DEG = 0.8   # 가정하는 잔차 피치오차 (2026-10-04: 1.5 -> 1.0, 터널은 좋아졌으나
                                # 전방 장애물 원거리 인지가 가까워져야 되는 회귀 발견 - 터널 벽은
                                # 보통 근거리에서 붙는 문제라 각도를 낮춰도 터널 개선은 거의 유지되면서
                                # 원거리(60m)에서 커지는 여유값만 줄여 원거리 인지 저하를 완화)
                                # 2026-10-14: 1.0 -> 0.6. 19m 박스 줄(z차 0.003m, 지면보다 실제론 0.5m
                                # 떠있는데 문턱이 거리비례로 -1.113까지 올라와서 여유가 0.03~0.08밖에
                                # 안 남아 MIN_ELEVATION_ABOVE_GROUND_M(0.15)도 못 넘던 사례)를 살리려고
                                # 실측 기반으로 낮춤 - 가장 나쁜 점(여유 0.08)이 0.15를 넘으려면 0.64도
                                # 밑이어야 해서 0.6으로. 대가: 60m에서 문턱이 -0.403->-0.822로 내려가
                                # 먼 거리 지면 노이즈가 장애물로 잡힐 여지가 커짐 - 0.0까지 내렸을 때
                                # 생겼던 먼거리 유령 클러스터(2026-10-09 확인)보단 훨씬 덜 극단적이지만,
                                # 바꾼 뒤 원거리 유령 클러스터 생기면 이 값부터 다시 올릴 것.

# 2026-10-07: 터널 안(GPS 음영구간) 전용 값. 터널 노면은 평평하고 연석이 없는데, 위의 거리비례 문턱 때문에 낮은 장애물(높이
# 0.5~0.9m 블록)이 약 19m 안에서야 잡히고 깜빡였다(58km/h 에서 충돌 1.2초 전 - 정지에 약 22m 필요, tunnel_obstacle.bag).
# 높이 h 인 물체가 보이는 최대 거리 = (h - base - min_height) / tan(angle): 0.7m 블록 기준 일반 약 14m -> 터널 약 41m.
# 대가: 피치 잔차가 남아 있으면 먼 거리 노면이 문턱을 넘어 가짜 클러스터가 될 수 있다(터널에서 확인 필요). 되돌리려면 launch/파라미터에서
# tunnel_ground_margin_angle_deg, tunnel_min_cluster_height 를 일반값(1.0, 0.3)으로 둔다.
TUNNEL_GROUND_MARGIN_ANGLE_DEG = 0.5
TUNNEL_MIN_CLUSTER_HEIGHT_M = 0.2

# ---- DBSCAN 클러스터링 ----
DBSCAN_EPS_M = 0.8
DBSCAN_MIN_SAMPLES = 5
# 2026-10-28: DBSCAN 은 xy 만 쓰는데 벽/기둥은 같은 xy 에 점이 위아래로 쌓여 있다. 처리 시간이 프레임 간격(119 ms)을 넘어 프레임의 약 20% 가
# 건너뛰어졌다(터널에서 DBSCAN 입력 ~1만 점, 68 ms). xy 격자(이 값 m)로 묶은 셀 중심에 "셀 안 원래 점 수" 를 가중치로 DBSCAN 을 돌린다
# (min_samples 는 점 수 기준 그대로). 클러스터 번호는 원래 점에 되돌려 주므로 박스/점 수/점 목록은 예전과 같다. 같은 bag 51프레임에서
# 68 -> 19 ms, 분할 일치도(ARI) 0.996. 0 이면 예전 방식(점 전체).
DBSCAN_VOXEL_M = 0.1

# ---- 클러스터 후처리 필터 ----
# 도로 경계 턱(연석)처럼 낮고 얇은 클러스터를 걸러내기 위한 최소 높이.
# 사람/차량/신호등 기둥 등 실제 관심 물체는 이보다 훨씬 큼.
MIN_CLUSTER_HEIGHT_M = 0.3

# 2026-10-10: 위 MIN_CLUSTER_HEIGHT_M은 "클러스터 안의 점들이 z로 얼마나 퍼져있나"만
# 본다. 근데 먼 거리에서는 VLP-16 수직 빔이 성겨서, 진짜 1m짜리 박스도 지면문턱을
# 넘긴 뒤 딱 한 줄(=점들이 거의 같은 높이)만 남는 경우가 있다 - 실측 확인됨(19m 거리
# 박스, 문턱 통과한 점 19개가 전부 z 차이 0.003m 이내, 그래서 height<0.3 에 걸려
# 통째로 버려짐). 한 줄만 남았다고 "연석처럼 납작하다"는 게 아니라 "라이다가 그 높이만
# 때렸다"는 것뿐이라, 폭(height)만으로 연석과 구분이 안 된다.
#   연석은 지면 바로 위에만 있을 수 있다는 물리적 사실을 대신 쓴다: 클러스터의 가장 높은
#   점이 지면문턱보다 이만큼 이상 떠 있으면, 내부 폭이 좁아도 연석일 수 없으니 통과시킨다.
MIN_ELEVATION_ABOVE_GROUND_M = 0.15

# OBB 방향(yaw) 추정(L-shape fitting)은 cluster_geometry.py로 분리됨 - object_fusion_node.py도
# 같은 알고리즘을 재사용하기 때문(2026-09-24).

# ---- 느슨하게 이어진 클러스터 간극(gap) 기반 분할 ----
# 서로 다른 두 물체(예: 차와 바로 옆 가드레일)가 DBSCAN(eps=0.5) 범위 안에서 어쩌다
# 몇 개의 점으로 아슬아슬하게 이어지면 하나의 클러스터로 합쳐져 버림. 주축(PCA) 방향으로
# 점들을 정렬했을 때, 인접한 점 사이 간격이 크게 벌어지는 지점(=그 구간 전체가 비어있다는
# 뜻)을 찾아 그 자리에서 분할 - 참고 자료(세종대 AIV 기술보고서)의 "PCA 주축 최대 간극
# 기준 분할"과 같은 원리(2026-10-04).
GAP_SPLIT_MIN_LENGTH_M = 2.0  # 이보다 짧은 클러스터는 분할 검토 대상에서 제외(작은 물체 보호)
# ⚠️ 이 값은 반드시 DBSCAN_EPS_M(0.8)보다 작아야 함 - DBSCAN이 체인으로 연결한 두 점
# 사이 실제 거리는 정의상 항상 eps 이하라서, 기준을 eps보다 높게 잡으면 애초에 분할이
# 하나도 안 걸림(2026-10-04 실측으로 확인된 설계 실수 - 첫 시도 때 0.6으로 뒀다가
# 전혀 안 쪼개져서 eps보다 작은 값으로 재조정).
#
# 2026-10-10: 0.35 -> 0.20. GROUND_MARGIN_BASE_M 을 0.15->0.08로 낮추면서(박스 장애물
# 살리려고) 가드레일/연석 근처 점이 더 촘촘하게 살아남게 됐고, 그 결과 간극이 좁아져서
# 0.35 문턱을 넘는 후보가 거의 안 생기거나(실측: 9.93m/560점짜리 가드레일 클러스터가
# 하나도 안 쪼개짐 - 유일한 후보 간극이 0.353m로 문턱을 간신히 넘었지만 한쪽 끝에 몰려
# 있어 min_samples 조건에 걸려 기각됨) 후보가 하나뿐이라 분할이 실패하기 쉬웠다. 같은
# 클러스터의 실제 간격 분포(0.35,0.33,0.25,0.22,0.21,0.21,0.20...)를 보면 0.20 부근에
# 후보가 여러 개 더 있어서, 문턱을 낮추면 분할 성공 확률이 올라간다.
GAP_SPLIT_THRESHOLD_M = 0.20  # 주축 정렬 후 인접 점 사이 간격이 이보다 크면 그 지점에서 분할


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
        self.ground_margin_base = rospy.get_param('~ground_margin_base', GROUND_MARGIN_BASE_M)
        self.ground_margin_angle_rad = np.radians(
            rospy.get_param('~ground_margin_angle_deg', GROUND_MARGIN_ANGLE_DEG))
        self.dbscan_eps = rospy.get_param('~dbscan_eps', DBSCAN_EPS_M)
        self.dbscan_min_samples = rospy.get_param('~dbscan_min_samples', DBSCAN_MIN_SAMPLES)
        self.dbscan_voxel = rospy.get_param('~dbscan_voxel_m', DBSCAN_VOXEL_M)
        self.min_cluster_height = rospy.get_param('~min_cluster_height', MIN_CLUSTER_HEIGHT_M)
        self.min_elevation_above_ground = rospy.get_param(
            '~min_elevation_above_ground', MIN_ELEVATION_ABOVE_GROUND_M)
        self.tunnel_ground_margin_angle_rad = np.radians(
            rospy.get_param('~tunnel_ground_margin_angle_deg', TUNNEL_GROUND_MARGIN_ANGLE_DEG))
        self.tunnel_min_cluster_height = rospy.get_param('~tunnel_min_cluster_height', TUNNEL_MIN_CLUSTER_HEIGHT_M)
        self.in_tunnel = False

        self.filtered_pub = rospy.Publisher('/lidar/filtered_points', PointCloud2, queue_size=1)
        self.marker_pub = rospy.Publisher('/lidar/cluster_markers', MarkerArray, queue_size=1)
        self.cluster_pub = rospy.Publisher('/lidar/clusters', LidarClusterArray, queue_size=1)

        # PointCloud2도 기본 buff_size(64KB)를 넘기 쉬운 큰 메시지라 camera_detection_node와
        # 동일한 이유로 buff_size를 키워둠 (지연 누적 방지).
        rospy.Subscriber('/lidar/points', PointCloud2, self._on_cloud, queue_size=1, buff_size=2**24)
        rospy.Subscriber('/imu', Imu, self._on_imu, queue_size=1)
        rospy.Subscriber('/localization/gps_shadow', Bool, self._on_shadow, queue_size=1)

    def _on_shadow(self, msg):
        if msg.data != self.in_tunnel:
            rospy.loginfo('[lidar] 터널(GPS 음영) %s -> 지면 문턱 %.1f도/최소 높이 %.2fm 적용',
                          '진입' if msg.data else '이탈',
                          np.degrees(self.tunnel_ground_margin_angle_rad if msg.data else self.ground_margin_angle_rad),
                          self.tunnel_min_cluster_height if msg.data else self.min_cluster_height)
        self.in_tunnel = msg.data

    def _cluster_labels(self, xy):
        """xy 점들의 DBSCAN 라벨(점마다). dbscan_voxel_m > 0 이면 같은 격자 셀의 점을 하나로 묶고 점 수를 가중치로 쓴다."""
        v = self.dbscan_voxel
        if v <= 0.0:
            return DBSCAN(eps=self.dbscan_eps, min_samples=self.dbscan_min_samples).fit_predict(xy)
        cells = np.floor(xy / v).astype(np.int64)
        uniq, inv, cnt = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
        centers = (uniq.astype(np.float64) + 0.5) * v
        cell_labels = DBSCAN(eps=self.dbscan_eps, min_samples=self.dbscan_min_samples).fit_predict(
            centers, sample_weight=cnt.astype(np.float64))
        return cell_labels[inv.reshape(-1)]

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

        # IMU-라이다 타임스탬프 비동기로 남는 잔차 피치오차가 거리에 비례해 높이오차를
        # 키우므로(위 GROUND_MARGIN_* 주석 참고), 문턱도 각 점의 수평거리에 비례해 키운다.
        horiz_range = np.linalg.norm(roi_points[:, :2], axis=1)
        angle_rad = self.tunnel_ground_margin_angle_rad if self.in_tunnel else self.ground_margin_angle_rad
        min_height = self.tunnel_min_cluster_height if self.in_tunnel else self.min_cluster_height
        dynamic_ground_thresh = (-LIDAR_HEIGHT_M + self.ground_margin_base
                                  + horiz_range * np.tan(angle_rad))
        obstacle_points = roi_points[gravity_z > dynamic_ground_thresh]

        if obstacle_points.shape[0] < self.dbscan_min_samples:
            self.filtered_pub.publish(pc2.create_cloud_xyz32(cloud_msg.header, obstacle_points[:0]))
            self._publish_markers(cloud_msg.header, [])
            self._publish_clusters(cloud_msg.header, [])
            return

        labels = self._cluster_labels(obstacle_points[:, :2])

        clusters = []
        kept_points = []
        for label in set(labels):
            if label == -1:
                continue  # noise
            raw_cluster_points = obstacle_points[labels == label]
            for cluster_points in self._split_by_gap(raw_cluster_points, self.dbscan_min_samples):
                cluster = cluster_geometry.describe_cluster(cluster_points)
                if cluster['height'] < min_height:
                    # 폭(z퍼짐)만으론 "진짜 납작한 연석"이랑 "라이다가 한 줄만 때린 먼 장애물"을
                    # 못 가린다 - 지면에서 확실히 떠 있으면(연석은 물리적으로 못 그럴 높이) 살려준다.
                    cluster_grav_z = (cluster_points @ self.gravity_rotation.T)[:, 2]
                    cluster_horiz = np.linalg.norm(cluster_points[:, :2], axis=1)
                    cluster_ground = -LIDAR_HEIGHT_M + self.ground_margin_base + cluster_horiz * np.tan(angle_rad)
                    elevation = float((cluster_grav_z - cluster_ground).max())
                    if elevation < self.min_elevation_above_ground:
                        continue  # 연석 등 낮은 턱 걸러냄
                cluster['points'] = cluster_points  # object_fusion_node 정밀 병합용 원본 포인트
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
    def _split_by_gap(cluster_points, min_samples):
        """주축(길이 방향)으로 먼저 간극을 찾아보고, 거기서 못 쪼개면 부축(폭 방향)
        으로도 시도. 터널 양쪽 벽처럼 "길이 방향으로는 각자 쭉 이어져 있지만 폭
        방향으로 떨어진" 경우는 주축 간극만으론 안 잡혀서(둘 다 길이 방향 분산이
        커서 주축이 그쪽으로 잡힘, 벽 사이 간격은 부축에 있음) 부축도 확인함
        (2026-10-04, 터널 양쪽 벽 합쳐짐 실측 확인). 짧은 클러스터는 검토 대상에서
        제외."""
        xy = cluster_points[:, :2]
        extent = float(np.ptp(xy, axis=0).max())
        if extent < GAP_SPLIT_MIN_LENGTH_M:
            return [cluster_points]

        centroid = xy.mean(axis=0)
        centered = xy - centroid
        cov = np.cov(centered.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        axis_order = np.argsort(eigvals)[::-1]  # 분산 큰 순 = [주축, 부축]
        major_axis = eigvecs[:, axis_order[0]]
        minor_axis = eigvecs[:, axis_order[1]]

        result = LidarNode._split_along_axis(cluster_points, centered, major_axis, min_samples)
        if len(result) > 1:
            return result
        return LidarNode._split_along_axis(cluster_points, centered, minor_axis, min_samples)

    @staticmethod
    def _split_along_axis(cluster_points, centered, axis, min_samples):
        """centered 점들을 axis 방향으로 투영·정렬한 뒤, 인접한 점 사이 간격이
        GAP_SPLIT_THRESHOLD_M보다 크게 벌어지는 지점에서 분할. 분할했을 때 어느
        한쪽이 min_samples보다 작아지는 지점은 후보에서 빠짐(이상치 점 한두 개가
        쪼개져 나와 유령 클러스터가 되는 것 방지 - 예전 곡률 분할 때와 같은 이유)."""
        proj = centered @ axis
        order = np.argsort(proj)
        sorted_points = cluster_points[order]
        sorted_proj = proj[order]

        gaps = np.diff(sorted_proj)
        candidate_idx = np.where(gaps > GAP_SPLIT_THRESHOLD_M)[0]
        if candidate_idx.size == 0:
            return [cluster_points]

        n = sorted_points.shape[0]
        boundaries = [0]
        for idx in candidate_idx:
            split_at = idx + 1
            if split_at - boundaries[-1] >= min_samples and n - split_at >= min_samples:
                boundaries.append(split_at)
        boundaries.append(n)

        if len(boundaries) <= 2:
            return [cluster_points]
        return [sorted_points[boundaries[i]:boundaries[i + 1]] for i in range(len(boundaries) - 1)]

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
        msg.points_flat = cluster['points'].reshape(-1).astype(np.float32).tolist()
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
