#!/root/miniconda3/envs/yolo_gpu/bin/python
import sys
import os

_TARGET_PYTHON = "/root/miniconda3/envs/yolo_gpu/bin/python"
if sys.executable != _TARGET_PYTHON:
    os.execv(_TARGET_PYTHON, [_TARGET_PYTHON] + sys.argv)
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
  /traffic_light_debug/compressed  (sensor_msgs/CompressedImage) - 디버그용
"""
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
MIN_BLOB_AREA = 6               # 이보다 작은 덩어리는 노이즈로 무시

# 순간적으로 한두 프레임 놓쳐도(예: 안개 잔여 영향) 바로 NONE으로 안 튀게, 최근 검출값을
# 잠깐 유지해주는 시간(초). 새로운 색이 검출되면 그 즉시 덮어써지므로, 실제 신호 변경을
# 놓치는 위험은 없음 - 순수하게 "찰나의 미검출"만 메워주는 용도.
HOLD_TIMEOUT_SEC = 0.8


class TrafficLightYolo:
    def __init__(self):
        rospy.loginfo("[traffic_light_yolo] loading YOLO model (첫 실행시 자동 다운로드)...")
        self.model = YOLO("yolo11n.pt")  # 가장 가벼운 버전, 실시간 처리에 적합
        rospy.loginfo("[traffic_light_yolo] model loaded")

        self.status_pub = rospy.Publisher('/traffic_light_status', String, queue_size=1)
        self.active_pub = rospy.Publisher('/traffic_light_active', String, queue_size=1)
        self.debug_pub = rospy.Publisher('/traffic_light_debug/compressed', CompressedImage, queue_size=1)
        self.sub = rospy.Subscriber('/camera1/image_jpeg/compressed', CompressedImage,
                                     self._on_image, queue_size=1, buff_size=2**24)
        self._history = []
        self._held_active = []   # 최근에 유효했던 active_colors
        self._held_time = 0.0    # 그 값을 기록한 시각
        rospy.loginfo("[traffic_light_yolo] started, subscribing to /camera1/image_jpeg/compressed")

    def _on_image(self, msg):
        np_arr = np.frombuffer(msg.data, dtype=np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if frame is None:
            return

        # 1단계: YOLO로 신호등 위치 검출. LOW_CONF_THRESHOLD로 넉넉하게 후보를 받고,
        # 아래에서 색 정보와 교차검증해서 최종 채택 여부를 결정함 (오탐 방지 이중 장치)
        results = self.model(frame, classes=[TRAFFIC_LIGHT_CLASS_ID],
                              conf=LOW_CONF_THRESHOLD, imgsz=YOLO_IMGSZ, verbose=False)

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
                active_colors = self._classify_colors(crop)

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
                candidates.append((active_colors, area, center_x, x1, y1, x2, y2, conf))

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
            # 디버그 화면에 "이게 최종 선택된 박스다"라고 굵은 흰 테두리 + 라벨로 표시
            _, _, _, cx1, cy1, cx2, cy2, _ = chosen
            cv2.rectangle(debug, (cx1 - 4, cy1 - 4), (cx2 + 4, cy2 + 4), (255, 255, 255), 3)
            cv2.putText(debug, "SELECTED", (cx1 - 4, cy2 + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        else:
            active_colors = []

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
    def _classify_colors(crop):
        """박스 안에서 켜져있는 색을 전부 찾아서 리스트로 반환한다 (0개, 1개, 여러개 가능).
        고정 밝기값 대신, 그 박스 안에서 가장 밝은 픽셀 대비 상대적인 밝기로 판단해서
        장면 전체 밝기(Sunny/Foggy 등)에 흔들리지 않게 한다."""
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        v_channel = hsv[:, :, 2]

        max_v = int(np.max(v_channel))
        if max_v < 30:  # 박스 자체가 거의 새까만 경우 (신호등이 아니거나 너무 멀리 있음)
            return []
        v_threshold = max_v * RELATIVE_V_RATIO

        bright_mask = (v_channel >= v_threshold).astype(np.uint8) * 255

        red_mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for lower, upper in RED_RANGES:
            red_mask |= cv2.inRange(hsv, np.array(lower), np.array(upper))
        yellow_mask = cv2.inRange(hsv, np.array(YELLOW_RANGE[0]), np.array(YELLOW_RANGE[1]))
        green_mask = cv2.inRange(hsv, np.array(GREEN_RANGE[0]), np.array(GREEN_RANGE[1]))

        active = []
        for name, mask in (("RED", red_mask), ("YELLOW", yellow_mask)):
            lit_count = int(np.count_nonzero(cv2.bitwise_and(mask, bright_mask)))
            if lit_count >= MIN_LIT_PIXELS:
                active.append(name)

        # 초록: 켜져있으면 일단 무조건 "GREEN" (모양 상관없이 안정적으로 판단).
        # 그중 화살표 모양이 섞여있으면 "GREEN_ARROW_LEFT"를 추가로 붙임 (둘 다 붙을 수 있음).
        lit_green = cv2.bitwise_and(green_mask, bright_mask)
        if int(np.count_nonzero(lit_green)) >= MIN_LIT_PIXELS:
            active.append("GREEN")
            if TrafficLightYolo._has_arrow_shape(lit_green):
                active.append("GREEN_ARROW_LEFT")

        return active

    @staticmethod
    def _has_arrow_shape(lit_green_mask):
        """켜진 초록 덩어리(들) 중에 화살표 모양(길쭉하고 원형도 낮음)이 하나라도 있으면 True."""
        kernel = np.ones((2, 2), np.uint8)
        cleaned = cv2.morphologyEx(lit_green_mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < MIN_BLOB_AREA:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            aspect_ratio = w / float(h) if h > 0 else 0
            perimeter = cv2.arcLength(cnt, True)
            circularity = (4 * np.pi * area / (perimeter * perimeter)) if perimeter > 0 else 0

            if aspect_ratio >= ARROW_ASPECT_RATIO_MIN or circularity <= ARROW_CIRCULARITY_MAX:
                return True
        return False


def main():
    rospy.init_node('traffic_light_yolo')
    TrafficLightYolo()
    rospy.spin()


if __name__ == '__main__':
    main()
