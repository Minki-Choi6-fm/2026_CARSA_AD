#!/usr/bin/env python3
"""camera1 2D 객체 탐지 (YOLO). 라이다 융합/거리추정은 별도 노드에서 처리."""
import os

import cv2
import numpy as np
import rospy
from sensor_msgs.msg import CompressedImage
from autonomous_driving.msg import Detection2D, Detection2DArray

CAMERA_TOPIC = '/camera1/image_jpeg/compressed'
# 커스텀 학습 가중치(car/person, MORAI 화면으로 파인튜닝) - weights/에 없으면 ultralytics가
# 'yolo11n.pt'를 COCO 사전학습 모델로 자동 다운로드하니, 절대경로로 명시해서 그 폴백을 피함.
DEFAULT_MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'weights', 'best.pt')
DEFAULT_CONF = 0.4
DEFAULT_IMG_SIZE = 416  # GPU 없는 CPU 환경 - 해상도 낮춰서 속도 확보


class CameraDetectionNode:
    def __init__(self):
        model_path = rospy.get_param('~model_path', DEFAULT_MODEL)
        self.conf_threshold = rospy.get_param('~conf_threshold', DEFAULT_CONF)
        self.img_size = rospy.get_param('~img_size', DEFAULT_IMG_SIZE)

        import torch
        # PyTorch 기본값은 추론 1회에 가용 코어를 다 끌어다 씀 - lidar_node/rviz 등 다른
        # 프로세스랑 같은 코어를 나눠써야 하므로 제한 (안 하면 시스템 전체가 밀림).
        torch.set_num_threads(rospy.get_param('~torch_num_threads', 2))
        from ultralytics import YOLO  # 무거운 import라 노드 시작 시점에 지연 로딩
        rospy.loginfo("[camera_detection_node] loading model: %s", model_path)
        self.model = YOLO(model_path)

        self.det_pub = rospy.Publisher('/camera1/detections', Detection2DArray, queue_size=1)
        self.debug_pub = rospy.Publisher('/camera1/detections/compressed', CompressedImage, queue_size=1)

        # buff_size 기본값(64KB)이 이미지 메시지엔 너무 작아서, 콜백(YOLO 추론)이 프레임 도착
        # 속도를 못 따라가면 queue_size=1이어도 내부 버퍼에 데이터가 쌓여 지연이 계속 늘어남.
        rospy.Subscriber(CAMERA_TOPIC, CompressedImage, self._on_image, queue_size=1, buff_size=2**24)

    def _on_image(self, image_msg):
        frame = cv2.imdecode(np.frombuffer(image_msg.data, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            return

        results = self.model(frame, imgsz=self.img_size, conf=self.conf_threshold, verbose=False)[0]

        out = Detection2DArray()
        out.header = image_msg.header
        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            cls_id = int(box.cls[0])
            det = Detection2D()
            det.class_name = self.model.names[cls_id]
            det.confidence = float(box.conf[0])
            det.bbox_x1, det.bbox_y1 = int(x1), int(y1)
            det.bbox_x2, det.bbox_y2 = int(x2), int(y2)
            out.detections.append(det)

        self.det_pub.publish(out)
        self._publish_debug(frame, out.detections, image_msg.header)

    def _publish_debug(self, frame, detections, header):
        for det in detections:
            cv2.rectangle(frame, (det.bbox_x1, det.bbox_y1), (det.bbox_x2, det.bbox_y2), (0, 255, 0), 2)
            label = "{} {:.2f}".format(det.class_name, det.confidence)
            cv2.putText(frame, label, (det.bbox_x1, max(det.bbox_y1 - 8, 0)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        ok, encoded = cv2.imencode('.jpg', frame)
        if not ok:
            return
        out = CompressedImage()
        out.header = header
        out.format = 'jpeg'
        out.data = encoded.tobytes()
        self.debug_pub.publish(out)


def main():
    rospy.init_node('camera_detection_node')
    CameraDetectionNode()
    rospy.spin()


if __name__ == '__main__':
    main()
