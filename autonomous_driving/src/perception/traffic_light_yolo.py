#!/usr/bin/env python3
"""
traffic_light_yolo.py
----------------------
Front 카메라(/camera1/image_jpeg/compressed)를 구독해서
1) YOLO(COCO 사전학습 모델)로 "traffic light" 위치를 먼저 찾고
2) 그 박스 안 이미지만 잘라서 HSV로 빨강/노랑/초록 판단

참고: Ultralytics 공식 "YOLO with ROS Quickstart" 가이드 패턴을 따름
(https://docs.ultralytics.com/guides/ros-quickstart)

발행:
  /traffic_light_status            (std_msgs/String) - "RED"/"YELLOW"/"GREEN"/"NONE"
  /traffic_light_active            (std_msgs/String) - 동시에 켜진 색 전부, 예: "RED,GREEN_ARROW_LEFT"
  /traffic_light_observation       (std_msgs/String) - 새 프레임의 stamp/colors JSON (planning 입력)
  /traffic_light_debug/compressed  (sensor_msgs/CompressedImage) - 디버그용
"""
import os
import json

import cv2
import numpy as np
import rospy
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String
from ultralytics import YOLO

# COCO 데이터셋 클래스 중 "traffic light"의 id는 9번
TRAFFIC_LIGHT_CLASS_ID = 9
CONF_THRESHOLD = 0.5        # 이 이상이면 색이 안 잡혀도(꺼진 신호 등) 그대로 신뢰
LOW_CONF_THRESHOLD = 0.15   # YOLO 자체 탐지 하한선 (이보다 낮으면 아예 후보에도 안 올림).
                            # 초록불이 모델 특성상 confidence가 낮게 나오는 경향이 있어서 낮춤.
                            # 대신 LOW_CONF_THRESHOLD~CONF_THRESHOLD 사이는 실제 색이
                            # 검출될 때만 인정해서(아래 참고) 오탐 위험을 상쇄함.
YOLO_IMGSZ = 1280       # YOLO 입력 해상도 (기본 640 -> 키워서 멀리 있는 작은 신호등도 잡히게 함)

# 신호등 박스 안에서 색 판단할 때 쓰는 HSV 범위.
# V(명도)는 여기서 고정하지 않고, 각 박스 안에서 상대적으로 판단한다
# (아래 _classify_colors 참고) - 장면이 어둡든 밝든(Sunny/Foggy 등) 안정적으로 동작하게 하기 위함.
RED_RANGES = [
    ((0, 120, 0), (10, 255, 255)),
    ((160, 120, 0), (179, 255, 255)),
]
YELLOW_RANGE = ((15, 120, 0), (35, 255, 255))
GREEN_RANGE = ((40, 100, 0), (95, 255, 255))

# 박스 안 최대 밝기 대비 이 비율 이상인 픽셀만 "켜진 신호"로 인정
RELATIVE_V_RATIO = 0.75
# 인정된 픽셀 개수가 이 값보다 적으면 그 색은 무시 (노이즈 제거)
MIN_LIT_PIXELS = 8

SMOOTHING_WINDOW = 5  # 최근 N프레임 다수결로 안정화

# 차량용 신호등(가로로 넓음) vs 보행자 신호등(세로로 긴 직사각형) 구분 기준
# 박스 가로/세로 비율이 이 값보다 작으면(세로가 더 길면) 차량용 신호등이 아니라고 판단해서 제외
MIN_VEHICLE_LIGHT_ASPECT_RATIO = 1.15

# 초록 신호 중 "직진용 원"과 "좌회전용 화살표"를 모양으로 구분하기 위한 기준
# 화살표는 원보다 옆으로 길쭉하고(가로세로비 큼), 원형도(circularity)가 낮음
ARROW_ASPECT_RATIO_MIN = 1.25   # 가로/세로 비율이 이 값 이상이면 화살표 후보
ARROW_CIRCULARITY_MAX = 0.72    # 원형도가 이 값 이하면 화살표 후보
MIN_BLOB_AREA = 4               # 이보다 작은 덩어리는 노이즈로 무시 (실측 로그 기준 6->4로 낮춤)

# ---- 위치 기반 교차검증 (MORAI 공식 자료의 "좌/중/우 영역별 판단" 아이디어를 응용) ----
# 신호등은 항상 빨강=왼쪽, 초록=오른쪽 순서로 배열되므로, 검출된 색 픽셀의
# 무게중심이 엉뚱한 쪽에 있으면(반사광/오탐 가능성) 인정하지 않음.
RED_MAX_X_RATIO = 0.55
GREEN_MIN_X_RATIO = 0.45

# 순간적으로 한두 프레임 놓쳐도(예: 안개 잔여 영향) 바로 NONE으로 안 튀게, 최근 검출값을
# 잠깐 유지해주는 시간(초). 새로운 색이 검출되면 그 즉시 덮어써지므로, 실제 신호 변경을
# 놓치는 위험은 없음 - 순수하게 "찰나의 미검출"만 메워주는 용도.
HOLD_TIMEOUT_SEC = 0.8


class TrafficLightYolo:
    def __init__(self):
        # 모델 경로. 기본값은 repo 안(weights/)이라 인터넷 의존이 없다.
        #
        # ⚠️ 예전엔 YOLO("yolo11n.pt") 였는데, 그러면 ultralytics 가 파일을 못 찾을 때
        #    GitHub 에서 자동 다운로드한다. 대회장에 인터넷이 없으면 여기서 멈추고,
        #    받아지더라도 저장 위치가 실행 디렉터리라 매번 달라진다.
        #    camera_detection_node 의 best.pt 와 같은 방식(repo 안 + rosparam)으로 맞춘다.
        default_model = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), 'weights', 'yolo11n.pt')
        model_path = rospy.get_param('~model_path', default_model)

        if not os.path.exists(model_path):
            rospy.logfatal("[traffic_light_yolo] model file not found: %s", model_path)
            rospy.logfatal("  put the weights there, or pass _model_path:=<path>")
            raise SystemExit(1)

        rospy.loginfo("[traffic_light_yolo] loading YOLO model: %s", model_path)
        self.model = YOLO(model_path)  # COCO 사전학습. class 9 = traffic light
        self.imgsz = int(rospy.get_param('~imgsz', YOLO_IMGSZ))
        rospy.loginfo("[traffic_light_yolo] model loaded")

        self.status_pub = rospy.Publisher('/traffic_light_status', String, queue_size=1)
        self.active_pub = rospy.Publisher('/traffic_light_active', String, queue_size=1)
        self.observation_pub = rospy.Publisher('/traffic_light_observation', String, queue_size=1)
        self.debug_pub = rospy.Publisher('/traffic_light_debug/compressed', CompressedImage, queue_size=1)
        self.sub = rospy.Subscriber('/camera1/image_jpeg/compressed', CompressedImage,
                                     self._on_image, queue_size=1, buff_size=2**24)
        self._history = []
        self._held_active = []   # 최근에 유효했던 active_colors
        self._held_time = 0.0    # 그 값을 기록한 시각
        self._arrow_history = []  # 화살표 유무 안정화용 (최근 N프레임 다수결)
        rospy.loginfo("[traffic_light_yolo] started, subscribing to /camera1/image_jpeg/compressed")

    def _on_image(self, msg):
        np_arr = np.frombuffer(msg.data, dtype=np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if frame is None:
            return

        # 1단계: YOLO로 신호등 위치 검출. LOW_CONF_THRESHOLD로 넉넉하게 후보를 받고,
        # 아래에서 색 정보와 교차검증해서 최종 채택 여부를 결정함 (오탐 방지 이중 장치)
        results = self.model(frame, classes=[TRAFFIC_LIGHT_CLASS_ID],
                              conf=LOW_CONF_THRESHOLD, imgsz=self.imgsz, verbose=False)

        debug = frame.copy()
        candidates = []  # (active_colors: list, area, x1, y1, x2, y2, conf)

        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                crop = frame[y1:y2, x1:x2]
                if crop.size == 0:
                    continue

                w, h = x2 - x1, y2 - y1
                aspect_ratio = w / float(h) if h > 0 else 0

                # 보행자 신호등(세로로 긴 직사각형)은 차량용 신호등 후보에서 제외
                if aspect_ratio < MIN_VEHICLE_LIGHT_ASPECT_RATIO:
                    cv2.rectangle(debug, (x1, y1), (x2, y2), (128, 128, 128), 1)
                    cv2.putText(debug, f"NOT_VEHICLE {conf:.2f}", (x1, y1 - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (128, 128, 128), 1)
                    continue

                # 색 판단 (동시에 여러 색이 켜져있을 수 있음, 예: 빨간불 + 좌회전 초록 화살표)
                active_colors, arrow_debug = self._classify_colors(crop)

                # 교차검증: confidence가 낮은데(LOW_CONF_THRESHOLD~CONF_THRESHOLD 사이)
                # 색까지 안 잡히면 노이즈일 가능성이 높다고 보고 후보에서 제외.
                # confidence가 충분히 높으면(>=CONF_THRESHOLD) 색이 안 잡혀도(꺼진 신호 등) 그대로 인정.
                if conf < CONF_THRESHOLD and not active_colors:
                    cv2.rectangle(debug, (x1, y1), (x2, y2), (100, 100, 255), 1)
                    cv2.putText(debug, f"LOW_CONF_NO_COLOR {conf:.2f}", (x1, y1 - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 100, 255), 1)
                    continue

                area = w * h
                center_x = (x1 + x2) / 2.0
                candidates.append((active_colors, area, center_x, x1, y1, x2, y2, conf, arrow_debug))

                label = "+".join(active_colors) if active_colors else "NONE"
                box_color_bgr = (0, 0, 255) if "RED" in active_colors else \
                    (0, 255, 255) if "YELLOW" in active_colors else \
                    (255, 180, 0) if "GREEN_ARROW_LEFT" in active_colors else \
                    (0, 255, 0) if "GREEN" in active_colors else (200, 200, 200)
                cv2.rectangle(debug, (x1, y1), (x2, y2), box_color_bgr, 2)
                cv2.putText(debug, f"{label} {conf:.2f}", (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color_bgr, 1)

        if candidates:
            # 버스전용차로 신호는 없으므로, 남은 후보(차량용 신호등만) 중 가장 큰(=가까운) 것을 선택.
            # 3번 신호등처럼 같은 정보를 표시하는 신호등이 2개 잡혀도 어느 걸 골라도 정보는 같음.
            candidates.sort(key=lambda c: -c[1])  # area 내림차순
            chosen = candidates[0]
            active_colors = chosen[0]
            if chosen[8] is not None:
                rospy.loginfo_throttle(1.0, "[traffic_light_yolo] SELECTED box arrow_shape: %s", chosen[8])
            # 디버그 화면에 "이게 최종 선택된 박스다"라고 굵은 흰 테두리 + 라벨로 표시
            _, _, _, cx1, cy1, cx2, cy2, _, _ = chosen
            cv2.rectangle(debug, (cx1 - 4, cy1 - 4), (cx2 + 4, cy2 + 4), (255, 255, 255), 3)
            cv2.putText(debug, "SELECTED", (cx1 - 4, cy2 + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        else:
            active_colors = []

        # Planning consumes only this frame, before temporal smoothing/0.8s hold.
        # Preserve the image timestamp so slow inference cannot refresh old green.
        self.observation_pub.publish(String(data=json.dumps({
            'stamp': msg.header.stamp.to_sec(), 'colors': list(active_colors)})))

        # 화살표 유무는 원/화살표 경계선에서 프레임마다 흔들릴 수 있어서,
        # 최근 N프레임 다수결로 따로 안정화함 (초록이 꺼지면 히스토리 리셋).
        if "GREEN" in active_colors:
            raw_has_arrow = "GREEN_ARROW_LEFT" in active_colors
            self._arrow_history.append(raw_has_arrow)
            if len(self._arrow_history) > SMOOTHING_WINDOW:
                self._arrow_history.pop(0)
            smoothed_has_arrow = sum(self._arrow_history) > len(self._arrow_history) / 2.0
            if smoothed_has_arrow and "GREEN_ARROW_LEFT" not in active_colors:
                active_colors = active_colors + ["GREEN_ARROW_LEFT"]
            elif not smoothed_has_arrow and "GREEN_ARROW_LEFT" in active_colors:
                active_colors = [c for c in active_colors if c != "GREEN_ARROW_LEFT"]
        else:
            self._arrow_history = []

        # 순간적으로 못 잡은 프레임을 메우는 "판단 유지": 이번에 잡혔으면 기억을 갱신하고,
        # 못 잡았어도 HOLD_TIMEOUT_SEC 이내에 잡았던 값이 있으면 그걸로 대체.
        # (새 색이 검출되면 위에서 바로 덮어써지니, 실제 신호 변경을 놓칠 위험은 없음)
        now = rospy.get_time()
        if active_colors:
            self._held_active = active_colors
            self._held_time = now
        elif self._held_active and (now - self._held_time) <= HOLD_TIMEOUT_SEC:
            active_colors = self._held_active
            cv2.putText(debug, "(HELD)", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)

        # 안전 우선순위: RED > YELLOW > GREEN_ARROW_LEFT > GREEN (하나만 골라야 하는 기존 호환용 토픽)
        priority = ["RED", "YELLOW", "GREEN_ARROW_LEFT", "GREEN"]
        primary = next((c for c in priority if c in active_colors), "NONE")

        # 최근 N프레임 다수결로 안정화 (primary 기준)
        self._history.append(primary)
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

    @staticmethod
    def _lit_centroid_x_ratio(lit_mask, width):
        """켜진 픽셀들의 가로 무게중심을 박스 폭 대비 비율(0~1)로 반환. 픽셀 없으면 None."""
        ys, xs = np.where(lit_mask > 0)
        if len(xs) == 0:
            return None
        return float(np.mean(xs)) / float(width)

    @staticmethod
    def _classify_colors(crop):
        """박스 안에서 켜져있는 색을 전부 찾아서 (active_list, arrow_debug_str) 튜플로 반환한다.
        고정 밝기값 대신, 그 박스 안에서 가장 밝은 픽셀 대비 상대적인 밝기로 판단해서
        장면 전체 밝기(Sunny/Foggy 등)에 흔들리지 않게 한다."""
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        v_channel = hsv[:, :, 2]
        width = crop.shape[1]

        max_v = int(np.max(v_channel))
        if max_v < 30:  # 박스 자체가 거의 새까만 경우 (신호등이 아니거나 너무 멀리 있음)
            return [], None
        v_threshold = max_v * RELATIVE_V_RATIO

        bright_mask = (v_channel >= v_threshold).astype(np.uint8) * 255

        red_mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for lower, upper in RED_RANGES:
            red_mask |= cv2.inRange(hsv, np.array(lower), np.array(upper))
        yellow_mask = cv2.inRange(hsv, np.array(YELLOW_RANGE[0]), np.array(YELLOW_RANGE[1]))
        green_mask = cv2.inRange(hsv, np.array(GREEN_RANGE[0]), np.array(GREEN_RANGE[1]))

        active = []
        for name, mask in (("RED", red_mask), ("YELLOW", yellow_mask)):
            lit = cv2.bitwise_and(mask, bright_mask)
            lit_count = int(np.count_nonzero(lit))
            if lit_count < MIN_LIT_PIXELS:
                continue
            if name == "RED":
                cx_ratio = TrafficLightYolo._lit_centroid_x_ratio(lit, width)
                if cx_ratio is not None and cx_ratio > RED_MAX_X_RATIO:
                    continue
            active.append(name)

        # 초록: 켜져있으면 일단 무조건 "GREEN" (모양 상관없이 안정적으로 판단).
        # 그중 화살표 모양이 섞여있으면 "GREEN_ARROW_LEFT"를 추가로 붙임 (둘 다 붙을 수 있음).
        arrow_debug = None
        lit_green = cv2.bitwise_and(green_mask, bright_mask)
        if int(np.count_nonzero(lit_green)) >= MIN_LIT_PIXELS:
            cx_ratio = TrafficLightYolo._lit_centroid_x_ratio(lit_green, width)
            if cx_ratio is None or cx_ratio >= GREEN_MIN_X_RATIO:
                active.append("GREEN")
                has_arrow, arrow_debug = TrafficLightYolo._has_arrow_shape(lit_green)
                if has_arrow:
                    active.append("GREEN_ARROW_LEFT")

        return active, arrow_debug

    @staticmethod
    def _has_arrow_shape(lit_green_mask):
        """켜진 초록 덩어리(들) 중에 화살표 모양(길쭉하고 원형도 낮음)이 하나라도 있으면 True.
        (found, debug_str) 튜플 반환 - 실제 로그는 호출부에서 SELECTED 박스만 찍음."""
        kernel = np.ones((2, 2), np.uint8)
        cleaned = cv2.morphologyEx(lit_green_mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        valid_contours = []
        debug_parts = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < MIN_BLOB_AREA:
                debug_parts.append("area=%.1f(too_small)" % area)
                continue
            valid_contours.append(cnt)
            x, y, w, h = cv2.boundingRect(cnt)
            debug_parts.append("area=%.1f wh=%dx%d" % (area, w, h))

        if len(valid_contours) >= 2:
            return True, "%d blobs (multi-blob) -> found=True" % len(valid_contours)

        found = False
        for cnt in valid_contours:
            area = cv2.contourArea(cnt)
            x, y, w, h = cv2.boundingRect(cnt)
            aspect_ratio = w / float(h) if h > 0 else 0
            perimeter = cv2.arcLength(cnt, True)
            circularity = (4 * np.pi * area / (perimeter * perimeter)) if perimeter > 0 else 0
            if aspect_ratio >= ARROW_ASPECT_RATIO_MIN or circularity <= ARROW_CIRCULARITY_MAX:
                found = True

        debug_str = "%s -> found=%s" % (" | ".join(debug_parts) if debug_parts else "(none)", found)
        return found, debug_str


def main():
    rospy.init_node('traffic_light_yolo')
    TrafficLightYolo()
    rospy.spin()


if __name__ == '__main__':
    main()
