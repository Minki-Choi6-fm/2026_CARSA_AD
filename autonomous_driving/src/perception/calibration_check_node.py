#!/usr/bin/env python3
"""카메라1-라이다 캘리브레이션 검증용 디버그 노드.
카메라 YOLO bbox(파랑)와 트래킹된 물체를 투영한 bbox(초록, unique_id 표시)를 같은
화면에 그려서 캘리브레이션 정합 + 트래킹 ID 안정성을 눈으로 같이 확인하는 용도.

트래킹된 물체는 odom(전역) 프레임이라, calibration.py(라이다 프레임 기준 투영)를
그대로 쓰려면 tf2로 odom -> lidar 역변환부터 해야 함 - global_transform_node.py가
한 것의 반대 방향."""
import math

import cv2
import numpy as np
import rospy
import tf2_ros
import tf2_geometry_msgs  # noqa: F401 - PointStamped용 do_transform_point 등록
from geometry_msgs.msg import PointStamped
from sensor_msgs.msg import CompressedImage
from morai_msgs.msg import RecognizedObjectArray, Detection2DArray

import calibration

CAMERA_TOPIC = '/camera1/image_jpeg/compressed'
TRACKED_OBJECTS_TOPIC = '/perception/tracked_objects'
DETECTIONS_TOPIC = '/camera1/detections'
DEBUG_TOPIC = '/calibration_check/camera1/compressed'
LIDAR_FRAME = 'lidar'
TF_TIMEOUT_SEC = 0.1

LIDAR_COLOR = (0, 255, 0)    # 초록 - 트래킹된 물체를 카메라에 투영한 bbox
CAMERA_COLOR = (255, 128, 0)  # 파랑 - YOLO bbox


class CalibrationCheckNode:
    def __init__(self):
        self.latest_tracked = None  # RecognizedObjectArray (odom 프레임) 메시지 전체
        self.latest_detections = []

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)

        self.debug_pub = rospy.Publisher(DEBUG_TOPIC, CompressedImage, queue_size=1)

        rospy.Subscriber(TRACKED_OBJECTS_TOPIC, RecognizedObjectArray, self._on_tracked, queue_size=1)
        rospy.Subscriber(DETECTIONS_TOPIC, Detection2DArray, self._on_detections, queue_size=1)
        rospy.Subscriber(CAMERA_TOPIC, CompressedImage, self._on_image, queue_size=1, buff_size=2**24)

    def _on_tracked(self, msg):
        self.latest_tracked = msg

    def _on_detections(self, msg):
        self.latest_detections = msg.detections

    def _on_image(self, image_msg):
        frame = cv2.imdecode(np.frombuffer(image_msg.data, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            return

        # 2026-09-24: 캘리브레이션/트래킹 정확도가 좋아지면서 두 박스가 거의 겹쳐서,
        # 나중에 그려지는 쪽 테두리가 먼저 그려진 쪽을 덮어버리는 문제 실측 확인 -
        # 카메라 박스(원본 확인용)를 항상 위에서 볼 수 있게 트래킹 박스보다 나중에 그림.
        self._draw_tracked_boxes(frame)
        self._draw_camera_boxes(frame)

        ok, encoded = cv2.imencode('.jpg', frame)
        if not ok:
            return
        out = CompressedImage()
        out.header = image_msg.header
        out.format = 'jpeg'
        out.data = encoded.tobytes()
        self.debug_pub.publish(out)

    def _draw_camera_boxes(self, frame):
        for det in self.latest_detections:
            cv2.rectangle(frame, (det.bbox_x1, det.bbox_y1), (det.bbox_x2, det.bbox_y2), CAMERA_COLOR, 2)
            label = "cam #{}: {} {:.2f}".format(det.track_id, det.class_name, det.confidence)
            cv2.putText(frame, label, (det.bbox_x1, max(det.bbox_y1 - 8, 0)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, CAMERA_COLOR, 2)

    def _draw_tracked_boxes(self, frame):
        msg = self.latest_tracked
        if msg is None or not msg.objects:
            return

        # global_transform_node.py와 같은 이유로 정확한 메시지 타임스탬프 대신 최신 tf 사용
        # (2026-08-14 - 파이프라인 지연 때문에 정확한 타임스탬프 조회가 계속 실패했음).
        try:
            tf = self.tf_buffer.lookup_transform(
                LIDAR_FRAME, msg.header.frame_id, rospy.Time(0),
                rospy.Duration(TF_TIMEOUT_SEC))
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException,
                tf2_ros.ExtrapolationException) as e:
            rospy.logwarn_throttle(2.0, "[calibration_check] tf 조회 실패(%s -> %s): %s",
                                    msg.header.frame_id, LIDAR_FRAME, e)
            return

        q = tf.transform.rotation
        yaw_offset = math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                                 1.0 - 2.0 * (q.y * q.y + q.z * q.z))

        for obj in msg.objects:
            pt = PointStamped()
            pt.header = msg.header
            pt.point = obj.center
            center_lidar = tf2_geometry_msgs.do_transform_point(pt, tf).point
            yaw_lidar = obj.yaw + yaw_offset

            bbox = calibration.project_obb_to_bbox2d(
                (center_lidar.x, center_lidar.y, center_lidar.z),
                obj.size.x, obj.size.y, obj.size.z, yaw_lidar)
            if bbox is None:
                continue  # 카메라 뒤쪽
            u1, v1, u2, v2 = bbox
            # 화면 밖으로 나가는 좌표는 그리기 위해 클램프만 하고 완전히 밖이면 스킵
            if u2 < 0 or u1 >= calibration.IMG_W or v2 < 0 or v1 >= calibration.IMG_H:
                continue
            u1, u2 = max(u1, 0), min(u2, calibration.IMG_W - 1)
            v1, v2 = max(v1, 0), min(v2, calibration.IMG_H - 1)

            cv2.rectangle(frame, (u1, v1), (u2, v2), LIDAR_COLOR, 2)
            label = "id={} {} {:.1f}m".format(obj.unique_id, obj.class_name, obj.distance)
            cv2.putText(frame, label, (u1, max(v1 - 8, 0)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, LIDAR_COLOR, 2)


def main():
    rospy.init_node('calibration_check_node')
    CalibrationCheckNode()
    rospy.spin()


if __name__ == '__main__':
    main()
