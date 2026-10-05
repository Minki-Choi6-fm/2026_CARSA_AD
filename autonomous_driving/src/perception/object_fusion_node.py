#!/usr/bin/env python3
"""라이다 클러스터(기하: 위치/크기/거리) + 카메라 YOLO 탐지(분류)를 매칭하는 융합 노드.
카메라와 매칭 안 되는 클러스터도 "unknown"으로 그대로 유지 - 절대 드롭하지 않음
(Planning 쪽 /Object_topic 스펙이 정적장애물도 항상 발행하길 요구하기 때문)."""
import numpy as np
import rospy
import message_filters
from geometry_msgs.msg import Point, Vector3
from morai_msgs.msg import (
    LidarClusterArray, Detection2DArray, RecognizedObject, RecognizedObjectArray,
)

import calibration
import cluster_geometry

CLUSTERS_TOPIC = '/lidar/clusters'
DETECTIONS_TOPIC = '/camera1/detections'
# 라이다 10Hz(주기 100ms), 카메라 30Hz(주기 ~33ms) - 느린 쪽(라이다) 주기의 절반 정도로 잡아서
# 너무 오래된 카메라 프레임과 매칭되는 걸 방지.
SYNC_SLOP_SEC = 0.05

UNKNOWN_CLASS = 'unknown'

# Planning 스펙 매핑: 0=보행자, 1=NPC차량, 2=정적장애물(미분류 포함), -1=ego(여기선 안 씀)
# 여기 없는 class_name(unknown 포함, YOLO의 나머지 COCO 클래스들)은 전부 기본값 2로 처리.
CLASS_NAME_TO_TYPE = {
    'person': 0,
    'car': 1, 'truck': 1, 'bus': 1, 'motorcycle': 1, 'bicycle': 1,
}
TYPE_STATIC_OBSTACLE = 2


def class_name_to_type(class_name):
    return CLASS_NAME_TO_TYPE.get(class_name, TYPE_STATIC_OBSTACLE)


class ObjectFusionNode:
    def __init__(self):
        self.obj_pub = rospy.Publisher('/perception/recognized_objects', RecognizedObjectArray, queue_size=1)

        cluster_sub = message_filters.Subscriber(CLUSTERS_TOPIC, LidarClusterArray)
        det_sub = message_filters.Subscriber(DETECTIONS_TOPIC, Detection2DArray)
        self.sync = message_filters.ApproximateTimeSynchronizer(
            [cluster_sub, det_sub], queue_size=10, slop=SYNC_SLOP_SEC)
        self.sync.registerCallback(self._on_synced)

    def _on_synced(self, cluster_msg, det_msg):
        out = RecognizedObjectArray()
        out.header = cluster_msg.header

        objs = []
        matched_det_idx = []  # 각 obj가 매칭된 detections 인덱스 (안 됐으면 None)
        for cluster in cluster_msg.clusters:
            obj, det_idx = self._recognize(cluster, det_msg.detections)
            objs.append(obj)
            matched_det_idx.append(det_idx)

        # 2026-08-21: 서로 다른 클러스터 여러 개가 같은 YOLO 박스 안에 투영되면 전부
        # 같은 클래스로 분류돼버림(예: 근접 시 DBSCAN이 범퍼/차체를 쪼갠 조각들이 전부
        # 같은 차의 YOLO 박스 안에 들어감) - 트래킹까지 들어가서 같은 차가 ID 두 개로
        # 갈라지거나 계속 ID가 바뀌는 원인으로 실측 확인됨.
        # 2026-09-24: 처음엔 포인트 수 제일 많은 클러스터("승자")만 남기고 나머지는 버렸는데,
        # 그러면 승자 혼자 놓치는 부분(범퍼/사이드미러 등)만큼 박스가 실제보다 작게 나옴.
        # 같은 카메라 박스(=같은 track_id, 카메라가 이미 확인해준 정체성)에 매칭됐다는 건
        # 임의의 거리 추측이 아니라 검증된 사실이라 안전하게 합칠 수 있음 - 그래서 승자를
        # 버리는 대신, 그룹 내 모든 클러스터의 원본 포인트를 합쳐서 L-shape fitting을 다시
        # 돌려 정확한 통합 박스 하나를 만들고, 그 결과를 승자 객체에 반영함. 트래킹은 여전히
        # ID당 객체 하나만 받는 구조(tracking_node.py)라 승자 하나만 유효 객체로 유지하고
        # 나머지는 그대로 unknown/정적장애물로 되돌림(중복 트랙 방지, 부작용 없음).
        groups = {}
        for i, di in enumerate(matched_det_idx):
            if di is not None:
                groups.setdefault(di, []).append(i)
        for di, indices in groups.items():
            if len(indices) > 1:
                winner = max(indices, key=lambda i: objs[i].num_points)
                merged_points = np.concatenate(
                    [np.array(cluster_msg.clusters[i].points_flat, dtype=np.float32).reshape(-1, 3)
                     for i in indices], axis=0)
                merged = cluster_geometry.describe_cluster(merged_points)
                objs[winner].center = Point(x=float(merged['center'][0]), y=float(merged['center'][1]),
                                             z=float(merged['center'][2]))
                objs[winner].size = Vector3(x=merged['length'], y=merged['width'], z=merged['height'])
                objs[winner].yaw = merged['yaw']
                objs[winner].distance = merged['distance']
                objs[winner].num_points = merged['num_points']
                for i in indices:
                    if i != winner:
                        objs[i].class_name = UNKNOWN_CLASS
                        objs[i].confidence = 0.0
                        objs[i].type = TYPE_STATIC_OBSTACLE
                        objs[i].unique_id = 0

        out.objects = objs
        self.obj_pub.publish(out)

    @staticmethod
    def _recognize(cluster, detections):
        obj = RecognizedObject()
        obj.center = cluster.center
        obj.size = cluster.size
        obj.yaw = cluster.yaw
        obj.distance = cluster.distance
        obj.num_points = cluster.num_points
        obj.class_name = UNKNOWN_CLASS
        obj.confidence = 0.0
        obj.type = class_name_to_type(obj.class_name)
        obj.unique_id = 0

        point_lidar = np.array([cluster.center.x, cluster.center.y, cluster.center.z], dtype=np.float32)
        result = calibration.project_point_to_camera(point_lidar)
        if result is None:
            return obj, None  # 카메라 뒤쪽 - 매칭 불가, unknown/정적장애물로 유지

        pixel, _ = result
        u, v = pixel[0], pixel[1]
        match_idx = ObjectFusionNode._best_match_idx(u, v, detections)
        if match_idx is not None:
            match = detections[match_idx]
            obj.class_name = match.class_name
            obj.confidence = match.confidence
            obj.type = class_name_to_type(obj.class_name)
            # 2026-09-15: ID를 여기서(카메라 ByteTrack 기준) 확정해서 넘김 - tracking_node가
            # 더 이상 프레임 간 위치 매칭으로 ID를 새로 만들지 않고 이 값을 그대로 씀.
            if match.track_id >= 0:
                obj.unique_id = match.track_id
        return obj, match_idx

    @staticmethod
    def _best_match_idx(u, v, detections):
        """투영된 픽셀(u,v)을 포함하는 bbox들 중 확신도 가장 높은 것의 인덱스 선택."""
        best_idx, best_conf = None, -1.0
        for i, det in enumerate(detections):
            if det.bbox_x1 <= u <= det.bbox_x2 and det.bbox_y1 <= v <= det.bbox_y2:
                if det.confidence > best_conf:
                    best_idx, best_conf = i, det.confidence
        return best_idx


def main():
    rospy.init_node('object_fusion_node')
    ObjectFusionNode()
    rospy.spin()


if __name__ == '__main__':
    main()
