#!/usr/bin/env python3
"""라이다 클러스터(기하: 위치/크기/거리) + 카메라 YOLO 탐지(분류)를 매칭하는 융합 노드.
카메라와 매칭 안 되는 클러스터도 "unknown"으로 그대로 유지 - 절대 드롭하지 않음
(Planning 쪽 /Object_topic 스펙이 정적장애물도 항상 발행하길 요구하기 때문)."""
import numpy as np
import rospy
import message_filters
from geometry_msgs.msg import Point, Vector3
from autonomous_driving.msg import (
    LidarClusterArray, Detection2DArray, RecognizedObject, RecognizedObjectArray,
)

import calibration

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

        for cluster in cluster_msg.clusters:
            out.objects.append(self._recognize(cluster, det_msg.detections))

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

        point_lidar = np.array([cluster.center.x, cluster.center.y, cluster.center.z], dtype=np.float32)
        result = calibration.project_point_to_camera(point_lidar)
        if result is None:
            return obj  # 카메라 뒤쪽 - 매칭 불가, unknown/정적장애물로 유지

        pixel, _ = result
        u, v = pixel[0], pixel[1]
        match = ObjectFusionNode._best_match(u, v, detections)
        if match is not None:
            obj.class_name = match.class_name
            obj.confidence = match.confidence
            obj.type = class_name_to_type(obj.class_name)
        return obj

    @staticmethod
    def _best_match(u, v, detections):
        """투영된 픽셀(u,v)을 포함하는 bbox들 중 확신도 가장 높은 것 선택."""
        best, best_conf = None, -1.0
        for det in detections:
            if det.bbox_x1 <= u <= det.bbox_x2 and det.bbox_y1 <= v <= det.bbox_y2:
                if det.confidence > best_conf:
                    best, best_conf = det, det.confidence
        return best


def main():
    rospy.init_node('object_fusion_node')
    ObjectFusionNode()
    rospy.spin()


if __name__ == '__main__':
    main()
