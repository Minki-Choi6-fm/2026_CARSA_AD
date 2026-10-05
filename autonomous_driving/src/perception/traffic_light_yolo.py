#!/usr/bin/env python3
"""
traffic_light_yolo.py
----------------------
Front 카메라(/camera4/image_jpeg/compressed)를 구독해서
Roboflow로 학습한 커스텀 YOLO11s 모델(4-class: red/yellow/green/left_arrow)로
신호등 색상을 직접 분류한다.

(예전 버전은 COCO 사전학습 모델로 "traffic light" 위치만 찾고 HSV로 색을 따로
판단했으나, 카메라4 각도/거리로 바뀌면서 HSV 임계값이 안 맞아 커스텀 모델로 교체함)

발행:
  /traffic_light_status            (std_msgs/String) - "RED"/"YELLOW"/"GREEN"/"GREEN_ARROW_LEFT"/"NONE"
  /traffic_light_active            (std_msgs/String) - 동시에 켜진 색 전부, 예: "RED,GREEN_ARROW_LEFT"
  /traffic_light_observation       (std_msgs/String) - 새 프레임의 stamp/colors JSON (planning 정지 로직 입력).
                                    색 유지(HOLD)나 다수결 평활화 전의 "이번 프레임에서 실제로 본 색" 이다.
                                    새 정지 로직(lib/traffic_stop.py)은 유지된 색이 아니라 새 관측만 소비한다.
  /traffic_light_debug/compressed  (sensor_msgs/CompressedImage) - 디버그용
"""
import json
import os

import cv2
import numpy as np
import rospy
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String
from ultralytics import YOLO

CONF_THRESHOLD = 0.4    # 커스텀 모델 검증 mAP50 0.995로 높은 편이라 0.4로도 충분히 신뢰 가능
YOLO_IMGSZ = 640         # 학습 때 사용한 해상도(640x640)와 맞춤

# 커스텀 모델 클래스명 -> 기존 다운스트림(traffic_light_decision.py)이 쓰는 라벨로 매핑
CLASS_LABEL_MAP = {
    "red": "RED",
    "yellow": "YELLOW",
    "green": "GREEN",
    "left_arrow": "GREEN_ARROW_LEFT",
}

# 여러 신호등이 한 화면에 잡혀도, 가장 크게(=가깝게) 잡힌 신호등 하나만 판단 대상으로 삼는다.
# 그 신호등과 "같은 몸체"에 속한 것으로 볼 박스는, 가장 큰 박스 크기의 배수 이내에
# 중심이 있는 것들로 묶는다.
CLUSTER_RADIUS_RATIO = 1.5

SMOOTHING_WINDOW = 5     # 최근 N프레임 다수결로 안정화

# 순간적으로 한두 프레임 놓쳐도 바로 NONE으로 안 튀게, 최근 검출값을 잠깐 유지하는 시간(초)
HOLD_TIMEOUT_SEC = 0.8


class TrafficLightYolo:
    def __init__(self):
        default_model = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), 'weights', 'traffic_light_best.pt')
        model_path = rospy.get_param('~model_path', default_model)

        if not os.path.exists(model_path):
            rospy.logfatal("[traffic_light_yolo] model file not found: %s", model_path)
            rospy.logfatal("  put the weights there, or pass _model_path:=<path>")
            raise SystemExit(1)

        rospy.loginfo("[traffic_light_yolo] loading YOLO model: %s", model_path)
        self.model = YOLO(model_path)
        rospy.loginfo("[traffic_light_yolo] model loaded, classes: %s", self.model.names)

        self.status_pub = rospy.Publisher('/traffic_light_status', String, queue_size=1)
        self.active_pub = rospy.Publisher('/traffic_light_active', String, queue_size=1)
        self.observation_pub = rospy.Publisher('/traffic_light_observation', String, queue_size=1)
        self.debug_pub = rospy.Publisher('/traffic_light_debug/compressed', CompressedImage, queue_size=1)
        self.sub = rospy.Subscriber('/camera4/image_jpeg/compressed', CompressedImage,
                                     self._on_image, queue_size=1, buff_size=2**24)
        self._history = []
        self._held_active = []
        self._held_time = 0.0
        rospy.loginfo("[traffic_light_yolo] started, subscribing to /camera4/image_jpeg/compressed")

    def _on_image(self, msg):
        np_arr = np.frombuffer(msg.data, dtype=np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if frame is None:
            return

        results = self.model(frame, conf=CONF_THRESHOLD, imgsz=YOLO_IMGSZ, verbose=False)

        debug = frame.copy()
        detections = []  # (label, area, cx, cy, x1, y1, x2, y2, conf)

        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cls_name = self.model.names[int(box.cls[0])]
                label = CLASS_LABEL_MAP.get(cls_name, cls_name.upper())
                area = (x2 - x1) * (y2 - y1)
                cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                detections.append((label, area, cx, cy, x1, y1, x2, y2, conf))

                box_color_bgr = (0, 0, 255) if label == "RED" else \
                    (0, 255, 255) if label == "YELLOW" else \
                    (255, 180, 0) if label == "GREEN_ARROW_LEFT" else \
                    (0, 255, 0) if label == "GREEN" else (200, 200, 200)
                cv2.rectangle(debug, (x1, y1), (x2, y2), box_color_bgr, 2)
                cv2.putText(debug, f"{label} {conf:.2f}", (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color_bgr, 1)

        active_colors = []
        if detections:
            # 가장 크게(=가깝게) 잡힌 박스를 기준 신호등으로 삼는다
            primary = max(detections, key=lambda d: d[1])
            _, p_area, p_cx, p_cy, px1, py1, px2, py2, _ = primary
            radius = max(px2 - px1, py2 - py1) * CLUSTER_RADIUS_RATIO

            for label, area, cx, cy, x1, y1, x2, y2, conf in detections:
                dist = ((cx - p_cx) ** 2 + (cy - p_cy) ** 2) ** 0.5
                if dist <= radius and label not in active_colors:
                    active_colors.append(label)

            cv2.rectangle(debug, (px1 - 4, py1 - 4), (px2 + 4, py2 + 4), (255, 255, 255), 3)
            cv2.putText(debug, "SELECTED", (px1 - 4, py2 + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # 이번 프레임에서 실제로 본 색(유지/평활화 전). 새 정지 로직(planning)이 이것을 소비한다.
        # 신호등이 안 보이면 빈 목록을 낸다(= "보이지 않음"이라는 관측).
        stamp = msg.header.stamp.to_sec() or rospy.Time.now().to_sec()
        self.observation_pub.publish(String(data=json.dumps({
            'stamp': stamp, 'colors': list(active_colors)})))

        now = rospy.get_time()
        if active_colors:
            self._held_active = active_colors
            self._held_time = now
        elif self._held_active and (now - self._held_time) <= HOLD_TIMEOUT_SEC:
            active_colors = self._held_active
            cv2.putText(debug, "(HELD)", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)

        priority = ["RED", "YELLOW", "GREEN_ARROW_LEFT", "GREEN"]
        primary_label = next((c for c in priority if c in active_colors), "NONE")

        self._history.append(primary_label)
        if len(self._history) > SMOOTHING_WINDOW:
            self._history.pop(0)
        stable_result = max(set(self._history), key=self._history.count)

        self.status_pub.publish(String(data=stable_result))
        self.active_pub.publish(String(data=",".join(active_colors) if active_colors else "NONE"))

        ok, enc = cv2.imencode('.jpg', debug)
        if ok:
            out = CompressedImage()
            out.header.stamp = rospy.Time.now()
            out.format = "jpeg"
            out.data = enc.tobytes()
            self.debug_pub.publish(out)


def main():
    rospy.init_node('traffic_light_yolo')
    TrafficLightYolo()
    rospy.spin()


if __name__ == '__main__':
    main()
