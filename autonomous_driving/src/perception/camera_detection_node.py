#!/usr/bin/env python3
"""camera1 2D 객체 탐지 (YOLO). 라이다 융합/거리추정은 별도 노드에서 처리."""
import os

import cv2
import numpy as np
import rospy
from sensor_msgs.msg import CompressedImage
from morai_msgs.msg import Detection2D, Detection2DArray

CAMERA_TOPIC = '/camera1/image_jpeg/compressed'
# 커스텀 학습 가중치(car/person, MORAI 화면으로 파인튜닝) - weights/에 없으면 ultralytics가
# 'yolo11n.pt'를 COCO 사전학습 모델로 자동 다운로드하니, 절대경로로 명시해서 그 폴백을 피함.
DEFAULT_MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'weights', 'best3.pt')
DEFAULT_IMG_SIZE = 416  # GPU 없는 CPU 환경 - 해상도 낮춰서 속도 확보

# 2026-09-15: ByteTrack은 원래 확신도 낮은 detection도 일단 트래커에 넘겨서 애매한
# 프레임(부분 가려짐/블러 등)에서도 ID를 잃지 않게 설계되어 있음(ultralytics 공식 문서도
# "conf를 낮게 주라"고 명시). 근데 model.track()에 바로 발행 기준 확신도를 넣으면 트래커
# 입력 단계에서부터 낮은 확신도 detection이 다 걸러져서, 라이다 클러스터링이 흔들리는
# 것과 같은 상황(구조물 근처/부분 가려짐)에서 카메라 확신도도 같이 떨어지면 ByteTrack
# 내부에서도 그 물체를 놓치고 재획득시 새 ID를 발급하는 문제로 이어짐(실측 확인).
# 그래서 트래커한텐 낮은 값을 주고, 실제 발행 여부는 _on_image()에서 따로 판단.
TRACKER_CONF = 0.1

# 2026-09-15: 실측으로 확인된 문제 - 사람/차가 가만히 있어도 확신도가 0.6 근처에서
# 프레임마다 미세하게 오르내려서, 발행 기준을 단일값(0.6)으로 두면 박스가 껐다 켜졌다
# 깜빡이고 그 여파로 라이다 매칭도 같이 끊겨 트래킹 놓침이 누적됨. "새로 확정될 땐 엄격,
# 이미 확정된 건 관대하게" 히스테리시스로 해결 - 온도조절기가 목표온도 하나로 껐다 켰다
# 반복 안 하고 상/하한을 나눠 잡는 것과 같은 원리.
CONFIRM_CONF = 0.6   # 아직 안 잡고 있던 ID를 새로 확정(발행 시작)할 때 필요한 최소 확신도
SUSTAIN_CONF = 0.4   # 이미 확정된 ID를 계속 발행(유지)할 때 필요한 최소 확신도
# 2026-10-04: 사람(person)은 멀리서 bbox 가 작아 확신도가 낮고(23m 에서 0.66 -> 0.46 으로 떨어지다 0.4 아래로 사라져 0.9초 뒤
# 12m 에서 다른 번호로 다시 확정, ped_stages.bag), 놓치면 치명적이라 차량보다 낮은 기준을 쓴다. 사람이 아닌 것이 사람으로 잡히면
# 길가 서 있는 물체 옆에서 속도 제한이 걸릴 뿐이라 비용이 작다. 되돌리려면 launch 에서 ~person_confirm_conf:=0.6 ~person_sustain_conf:=0.4.
PERSON_CONFIRM_CONF = 0.45
PERSON_SUSTAIN_CONF = 0.25
# 2026-10-29: 터널 바리케이드(barricade 클래스). 사람처럼 새 ID 확정 기준이 0.6 이면 멀리서 늦게 올라오므로 낮춘다. 오검출 비용은 터널에서 잠깐 감속하는 정도.
# 되돌리려면 launch 에서 ~barricade_confirm_conf:=0.6 ~barricade_sustain_conf:=0.4.
BARRICADE_CLASS = 'barricade'
BARRICADE_CONFIRM_CONF = 0.5
BARRICADE_SUSTAIN_CONF = 0.3
CONFIRMED_ID_TIMEOUT_SEC = 2.0  # 이 시간 이상 안 보이면 확정 상태 해제(재확정하려면 다시 0.6 필요)


class CameraDetectionNode:
    def __init__(self):
        model_path = rospy.get_param('~model_path', DEFAULT_MODEL)
        self.confirm_conf = rospy.get_param('~confirm_conf', CONFIRM_CONF)
        self.sustain_conf = rospy.get_param('~sustain_conf', SUSTAIN_CONF)
        self.person_confirm_conf = rospy.get_param('~person_confirm_conf', PERSON_CONFIRM_CONF)
        self.person_sustain_conf = rospy.get_param('~person_sustain_conf', PERSON_SUSTAIN_CONF)
        self.barricade_confirm_conf = rospy.get_param('~barricade_confirm_conf', BARRICADE_CONFIRM_CONF)
        self.barricade_sustain_conf = rospy.get_param('~barricade_sustain_conf', BARRICADE_SUSTAIN_CONF)
        self.img_size = rospy.get_param('~img_size', DEFAULT_IMG_SIZE)

        self._confirmed_ids = {}  # track_id -> 마지막으로 발행 기준을 넘긴 시각(sec)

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

        # 2026-09-15: 라이다 DBSCAN이 근접시 물체 하나를 여러 조각으로 쪼개서 트래킹 ID가
        # 계속 바뀌는 문제(tracking_node.py 참고) 근본 대응 - 2D 박스는 포인트 밀도로
        # 쪼개지지 않으니, ID를 여기(카메라)서 ByteTrack으로 고정시키고 라이다는 기하정보만
        # 채우는 쪽으로 구조 변경. ultralytics에 ByteTrack이 내장되어 있어 model.track()으로
        # 전환만 하면 됨(persist=True로 매 콜백을 "같은 영상의 다음 프레임"처럼 이어붙임).
        results = self.model.track(frame, persist=True, tracker='bytetrack.yaml',
                                    imgsz=self.img_size, conf=TRACKER_CONF, verbose=False)[0]

        now = image_msg.header.stamp.to_sec()

        out = Detection2DArray()
        out.header = image_msg.header
        for box in results.boxes:
            confidence = float(box.conf[0])
            track_id = int(box.id[0]) if box.id is not None else -1

            # ID별로 이미 확정된 적 있으면 낮은 유지 기준(SUSTAIN_CONF), 처음이면 높은
            # 확정 기준(CONFIRM_CONF) 적용 - 확신도가 경계선에서 흔들려도 한 번 확정되면
            # 계속 발행되게 해서 박스/트래킹이 깜빡이는 걸 막음.
            cls_name = self.model.names[int(box.cls[0])]
            is_person = cls_name == 'person'
            is_barricade = cls_name == BARRICADE_CLASS
            if is_person:
                confirm, sustain = self.person_confirm_conf, self.person_sustain_conf
            elif is_barricade:
                confirm, sustain = self.barricade_confirm_conf, self.barricade_sustain_conf
            else:
                confirm, sustain = self.confirm_conf, self.sustain_conf
            required_conf = sustain if track_id in self._confirmed_ids else confirm
            if confidence < required_conf:
                continue
            if track_id >= 0:
                self._confirmed_ids[track_id] = now

            x1, y1, x2, y2 = box.xyxy[0].tolist()
            cls_id = int(box.cls[0])
            det = Detection2D()
            det.class_name = self.model.names[cls_id]
            det.confidence = confidence
            det.bbox_x1, det.bbox_y1 = int(x1), int(y1)
            det.bbox_x2, det.bbox_y2 = int(x2), int(y2)
            det.track_id = track_id
            out.detections.append(det)

        stale = [tid for tid, t in self._confirmed_ids.items() if now - t > CONFIRMED_ID_TIMEOUT_SEC]
        for tid in stale:
            del self._confirmed_ids[tid]

        self.det_pub.publish(out)
        self._publish_debug(frame, out.detections, image_msg.header)

    def _publish_debug(self, frame, detections, header):
        for det in detections:
            cv2.rectangle(frame, (det.bbox_x1, det.bbox_y1), (det.bbox_x2, det.bbox_y2), (0, 255, 0), 2)
            label = "#{} {} {:.2f}".format(det.track_id, det.class_name, det.confidence)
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
