#!/usr/bin/env python3
"""
clrernet_lane_node.py
-----------------------
pretrained CLRerNet(CULane 학습본)을 우리 MORAI 환경에서 그대로 돌려서
"학습 없이 얼마나 잡히나"를 눈으로 확인하기 위한 노드. (2026-09-06)

아직 fine-tuning 여부를 판단하기 전 단계라, 차선을 base_link 좌표로 바꾸거나
/lane_lines 로 발행하지 않는다 - 이미지 위에 검출된 라인만 그려서
/clrernet_lane_debug/compressed 로 낸다. 눈으로 보고 잘 잡히면(예: 100프레임 중
대부분 정상) 그 다음에 실제 파이프라인 연동을 논의한다.

카메라: /camera1/image_jpeg/compressed (기존 camera4 전용 차선인지와 달리
        camera1을 그대로 씀 - CULane이 전방 대시캠 시점 데이터라 camera1의
        일반적인 전방 시야가 더 가깝다고 판단, 2026-09-06 논의).

실행 전제
  - CLRerNet 전용 venv 설치 완료 (README/셋업 명령 참고, ~/clrernet 기본 경로)
  - 이 노드는 반드시 그 venv의 파이썬으로 돌려야 한다 - run_clrernet_lane.sh
    래퍼를 통해서 실행할 것 (rosrun/roslaunch로 이 파일을 직접 돌리면 mmdet 등을
    시스템 파이썬에서 못 찾아서 ImportError로 죽는다).

무거운 추론(예: RTX 3060에서 수십~백여 ms/frame)이라 카메라 원래 프레임레이트를
그대로 따라가지 못할 수 있다 - 처리 중에 들어온 프레임은 버리고 최신 프레임만
처리한다(busy-flag), 콜백에서 매 프레임 블로킹 추론하지 않는다.
"""
import math
import os

import cv2
import numpy as np
import rospy
from sensor_msgs.msg import CompressedImage
from morai_msgs.msg import LaneLine, LaneLineArray

# CLRerNet 저장소 경로 - clone 위치가 다르면 ~clrernet_root 파라미터로 덮어쓸 것
DEFAULT_CLRERNET_ROOT = os.path.expanduser('~/clrernet')
DEFAULT_CONFIG = 'configs/clrernet/culane/clrernet_culane_dla34_ema.py'
DEFAULT_CHECKPOINT = 'clrernet_culane_dla34_ema.pth'

CAMERA_TOPIC = '/camera1/image_jpeg/compressed'

# CULane 원본 해상도 (dataset_culane_clrernet.py의 crop_bbox=[0,270,1640,590]이
# 이 크기를 그대로 전제한다). 카메라1(1280x720)은 이거랑 안 맞아서 그대로 넣으면
# albumentations Crop이 "이미지보다 큰 영역을 자르려 한다"고 에러난다 - 파이프라인에
# 넣기 전에 이 크기로 먼저 맞춰야 한다. 화면비가 달라(1280x720=1.78 vs 1640x590=2.78)
# 눌린 것처럼 보이지만, pretrained를 다른 카메라에 그대로 써보는 이상 피할 수 없다.
CULANE_SIZE = (1640, 590)  # (width, height)

# ============================================================================
# !!! 2026-09-15 추가 !!! /lane_lines(LaneLineArray) 발행 - 09-06엔 시각화만
# 하고 버리던 preds(픽셀 좌표)를 여기서 base_link 좌표로 바꿔서 내보낸다.
# 수식은 lane_lines_publisher.py(camera4용 핀홀+지면교차 IPM)를 그대로 이식하되
# 파라미터만 camera1로 교체 - camera4 전용 코드가 아니라 범용 수식이라 그대로 씀.
#
# camera1 파라미터 출처: calibration.py(라이다-카메라 융합용으로 이미 확정된 값,
# "사용자 확인 완료" 마크 있음) - x=1.9, z=1.20, pitch=2.0deg, FOV=90deg, 1280x720.
# ⚠️ lane_lines_publisher.py는 camera4 높이(0.78)를 지면기준 보정 없이 그대로 쓰고
# 있어서(문서 8장엔 "지면은 base_link 기준 z=-0.3" 라는 별도 메모가 있음, 그 보정이
# 반영됐는지 불확실) - 방법론 일관성을 위해 여기서도 동일하게 z값(1.20)을 그대로
# 씀. 만약 camera4 쪽이 그 0.3m를 빼먹은 거라면 여기도 같이 틀리겠지만, 최소한
# 두 파이프라인이 "같은 방식으로 같은 종류의 오차"를 가져서 나중에 한 번에 고치기
# 쉽다 - 지금 당장은 둘 다 안 건드림.
#
# CLRerNet은 실선/점선 라벨이 아예 없다(CULane 데이터셋 자체에 없음, 9/6 메모에
# 이미 기록된 구조적 한계) - lane_lines_publisher.py의 간격기반 실선/점선 추정도
# 재사용 안 함(get_prediction이 이미 고정 간격으로 보간(interp(pred, n=5))해서
# 내보내므로, 그 간격 자체가 원본 차선의 실선/점선 여부를 반영하지 않음). type은
# 항상 TYPE_UNKNOWN, color도 CULane엔 없어서 COLOR_UNKNOWN 고정.
# ============================================================================
CAM1_HEIGHT_M = 1.20
CAM1_PITCH_DEG = 2.0
CAM1_X_OFFSET_M = 1.9          # base_link 기준 카메라1 전방 오프셋
CAM1_IMG_W, CAM1_IMG_H = 1280, 720   # 카메라1 네이티브 해상도 (CULANE_SIZE 아님)
CAM1_HALF_HFOV_DEG = 45.0      # HFOV=90의 절반

_cam1_fx = (CAM1_IMG_W / 2.0) / math.tan(math.radians(CAM1_HALF_HFOV_DEG))
_CAM1_CX, _CAM1_CY = CAM1_IMG_W / 2.0, CAM1_IMG_H / 2.0
_CAM1_FX = _CAM1_FY = _cam1_fx
_CAM1_THETA0 = math.radians(CAM1_PITCH_DEG)
_CAM1_SIN_THETA0 = math.sin(_CAM1_THETA0)
_CAM1_COS_THETA0 = math.cos(_CAM1_THETA0)

LANE_MIN_POINTS = 4            # 이보다 적은 유효점이면 그 라인은 이번 프레임에 신뢰 안 함
LANE_MAX_VALID_X = 60.0        # IPM 특성상 이보다 먼 변환 결과는 오차가 커서 버림


def _cam1_pixels_to_vehicle_xy(us, vs):
    """camera1 픽셀(us,vs, 0-indexed, CAM1_IMG_W x CAM1_IMG_H 기준) -> base_link (x,y)[m].
    lane_lines_publisher.py::pixels_to_vehicle_xy와 동일한 핀홀+지면(z=0) 교차 유도,
    파라미터만 camera1."""
    a = (us.astype(np.float64) - _CAM1_CX) / _CAM1_FX
    b = (vs.astype(np.float64) - _CAM1_CY) / _CAM1_FY

    denom = _CAM1_SIN_THETA0 + b * _CAM1_COS_THETA0
    ground_hit = denom > 1e-6  # 이 조건 아니면 그 픽셀은 지평선 위(하늘)를 봄
    a = a[ground_hit]
    b = b[ground_hit]
    denom = denom[ground_hit]

    t = CAM1_HEIGHT_M / denom
    x_vehicle = CAM1_X_OFFSET_M + t * (_CAM1_COS_THETA0 - b * _CAM1_SIN_THETA0)
    y_vehicle = -t * a

    valid = np.isfinite(x_vehicle) & np.isfinite(y_vehicle) & \
        (x_vehicle > 0) & (x_vehicle < LANE_MAX_VALID_X)
    return x_vehicle[valid], y_vehicle[valid]


def _build_lane_line(xs, ys, side):
    """xs, ys: base_link 좌표 점들(numpy). 점이 모자라면 None."""
    n = len(xs)
    if n < LANE_MIN_POINTS:
        return None

    deg = 3 if n >= 4 else (2 if n == 3 else 1)
    try:
        raw_coeff = np.polyfit(xs, ys, deg)
    except np.linalg.LinAlgError:
        return None

    coeff = [0.0, 0.0, 0.0, 0.0]
    for i, c in enumerate(raw_coeff[::-1]):
        coeff[i] = float(c)

    line = LaneLine()
    line.side = side
    line.type = LaneLine.TYPE_UNKNOWN    # CULane엔 실선/점선 라벨이 없음(위 블록주석 참고)
    line.color = LaneLine.COLOR_UNKNOWN  # CULane엔 색상 라벨도 없음
    line.coeff = coeff
    line.x_min = float(np.min(xs))
    line.x_max = float(np.max(xs))
    # get_prediction이 고정 5점으로 보간해서 내보내므로(위 참고) 점 개수 기반
    # confidence(lane_lines_publisher.py 방식)는 의미가 없음 - 대신 관측 길이
    # (x_max-x_min)를 20m 기준으로 정규화. 길게 잡힐수록(먼 곳까지 안정적으로
    # 추적됨) 신뢰도가 높다고 봄 - 검증 전 첫 추정치, 실측 후 조정 예정.
    line.confidence = float(min(1.0, (line.x_max - line.x_min) / 20.0))
    return line


class ClrernetLaneNode:
    def __init__(self):
        clrernet_root = rospy.get_param('~clrernet_root', DEFAULT_CLRERNET_ROOT)
        config_path = rospy.get_param(
            '~config_path', os.path.join(clrernet_root, DEFAULT_CONFIG))
        checkpoint_path = rospy.get_param(
            '~checkpoint_path', os.path.join(clrernet_root, DEFAULT_CHECKPOINT))
        self.device = rospy.get_param('~device', 'cuda:0')
        self.score_thr = rospy.get_param('~score_thr', 0.3)

        if not os.path.isdir(clrernet_root):
            rospy.logfatal(
                "[clrernet_lane_node] clrernet_root가 없다: %s "
                "(CLRerNet 저장소를 clone 안 했거나 경로가 다름 - ~clrernet_root 파라미터로 지정할 것)",
                clrernet_root)
            raise RuntimeError("clrernet_root not found: %s" % clrernet_root)

        # CLRerNet의 config(test_dataloader.dataset.data_list 등)가 저장소 루트
        # 기준 상대경로를 쓴다 - roslaunch는 어디서 실행되든 그 디렉토리가 프로세스의
        # cwd가 되므로, 여기서 강제로 저장소 루트로 옮겨야 그 상대경로가 풀린다
        # (안 그러면 FileNotFoundError: dataset/culane/list/test.txt).
        os.chdir(clrernet_root)

        # CLRerNet은 저장소 루트를 import 루트로 쓴다 (demo/image_demo.py와 동일하게
        # "libs.api.inference" 처럼 상대 임포트). sys.path에 추가해야 찾는다.
        import sys
        if clrernet_root not in sys.path:
            sys.path.insert(0, clrernet_root)

        from mmdet.apis import init_detector
        from libs.datasets.pipelines import Compose
        from libs.api.inference import get_prediction
        from libs.utils.visualizer import visualize_lanes
        self._Compose = Compose
        self._get_prediction = get_prediction
        self._visualize_lanes = visualize_lanes

        rospy.loginfo("[clrernet_lane_node] 모델 로드 중... (config=%s, checkpoint=%s, device=%s)",
                      config_path, checkpoint_path, self.device)
        self.model = init_detector(config_path, checkpoint_path, device=self.device)
        self.model.bbox_head.test_cfg.as_lanes = False
        self._test_pipeline = self._Compose(self.model.cfg.test_dataloader.dataset.pipeline)
        rospy.loginfo("[clrernet_lane_node] 모델 로드 완료")

        self._busy = False
        self.image_sub = rospy.Subscriber(
            CAMERA_TOPIC, CompressedImage, self.callback, queue_size=1, buff_size=2**24)
        self.debug_pub = rospy.Publisher(
            '/clrernet_lane_debug/compressed', CompressedImage, queue_size=1)
        self.lane_pub = rospy.Publisher('/lane_lines', LaneLineArray, queue_size=1)
        # 검출된 선 전부(CLRerNet nms_topk=4 라 최대 4개). side 는 자차 중심 기준 부호로만 채운다.
        # 어느 선이 "내 차로의 경계" 인지는 lane_path_fusion 이 내 경로 기준으로 고른다(2026-10-01).
        self.lane_all_pub = rospy.Publisher('/lane_lines_all', LaneLineArray, queue_size=1)

    def _preds_to_lane_lines(self, preds, stamp):
        """preds: get_prediction()의 원본 출력 - CULANE_SIZE(1640x590) 픽셀 좌표,
        차선별 (x,y) 점 리스트. camera1 네이티브 해상도로 재스케일 -> base_link로
        투영 -> 자차 기준 가장 가까운 좌/우 1개씩만 골라 LaneLineArray로 조립."""
        scale_x = CAM1_IMG_W / float(CULANE_SIZE[0])
        scale_y = CAM1_IMG_H / float(CULANE_SIZE[1])

        left_candidates = []   # (mean_y, xs, ys) - y>0
        right_candidates = []  # (mean_y, xs, ys) - y<0
        for lane in preds:
            if len(lane) < 2:
                continue
            us = np.array([p[0] for p in lane]) * scale_x
            vs = np.array([p[1] for p in lane]) * scale_y
            xs, ys = _cam1_pixels_to_vehicle_xy(us, vs)
            if len(xs) < LANE_MIN_POINTS:
                continue
            mean_y = float(np.mean(ys))
            if mean_y > 0:
                left_candidates.append((mean_y, xs, ys))
            elif mean_y < 0:
                right_candidates.append((mean_y, xs, ys))

        out = LaneLineArray()
        out.header.stamp = stamp   # 카메라 원본 촬영 시각 (Planning 스펙, rospy.Time.now() 아님)
        out.header.frame_id = "base_link"
        out.lines = []

        self._last_all = LaneLineArray()
        self._last_all.header = out.header
        for cand, side in ((left_candidates, LaneLine.SIDE_LEFT), (right_candidates, LaneLine.SIDE_RIGHT)):
            for _, xs, ys in cand:
                line = _build_lane_line(xs, ys, side)
                if line is not None:
                    self._last_all.lines.append(line)

        # 자차 중심(y=0)에 제일 가까운 것 = 지금 달리는 차로의 경계선.
        if left_candidates:
            _, xs, ys = min(left_candidates, key=lambda c: c[0])          # mean_y 최소(0에 가장 가까운 양수)
            line = _build_lane_line(xs, ys, LaneLine.SIDE_LEFT)
            if line is not None:
                out.lines.append(line)
        if right_candidates:
            _, xs, ys = max(right_candidates, key=lambda c: c[0])         # mean_y 최대(0에 가장 가까운 음수)
            line = _build_lane_line(xs, ys, LaneLine.SIDE_RIGHT)
            if line is not None:
                out.lines.append(line)

        return out

    def _infer(self, img_bgr):
        """libs.api.inference.inference_one_image 를 그대로 따르되(파일 경로 대신
        디코딩된 배열을 바로 넣어 매 프레임 디스크 왕복을 없앰). 후처리(get_prediction)는
        원본 라이브러리 함수를 그대로 재사용한다.
        원본: https://github.com/hirotomusiker/CLRerNet/blob/main/libs/api/inference.py"""
        import torch
        ori_shape = img_bgr.shape
        data = dict(
            filename=None,
            sub_img_name=None,
            img=img_bgr,
            gt_points=[],
            id_classes=[],
            id_instances=[],
            img_shape=ori_shape,
            ori_shape=ori_shape,
        )
        data = self._test_pipeline(data)
        data_ = dict(inputs=[data['inputs']], data_samples=[data['data_samples']])
        with torch.no_grad():
            results = self.model.test_step(data_)
        lanes = results[0]['lanes']
        return self._get_prediction(lanes, ori_shape[0], ori_shape[1])

    def callback(self, msg):
        if self._busy:
            return  # 추론 중이면 이번 프레임은 버림 (busy-flag, 큐 안 쌓음)
        self._busy = True
        try:
            np_arr = np.frombuffer(msg.data, np.uint8)
            img_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if img_bgr is None:
                return
            # CULane 학습 해상도로 맞춰야 파이프라인의 고정 crop_bbox가 안 깨진다
            # (config 참고: crop_bbox=[0,270,1640,590]). 이후 추론/시각화 다 이 크기로.
            img_bgr = cv2.resize(img_bgr, CULANE_SIZE)

            preds = self._infer(img_bgr)
            dst = self._visualize_lanes(img_bgr, preds)

            out_msg = CompressedImage()
            out_msg.header.stamp = msg.header.stamp
            out_msg.format = "jpeg"
            out_msg.data = np.array(cv2.imencode('.jpg', dst)[1]).tobytes()
            self.debug_pub.publish(out_msg)

            # !!! 2026-09-15 추가 !!! /lane_lines 발행 - 위 _preds_to_lane_lines 주석 참고
            lane_msg = self._preds_to_lane_lines(preds, msg.header.stamp)
            self.lane_pub.publish(lane_msg)
            self.lane_all_pub.publish(self._last_all)
            rospy.loginfo_throttle(
                1.0, "[clrernet_lane_node] /lane_lines: %d개 선(%s)", len(lane_msg.lines),
                ", ".join("side=%d x=[%.1f,%.1f] conf=%.2f" %
                          (l.side, l.x_min, l.x_max, l.confidence) for l in lane_msg.lines)
                if lane_msg.lines else "없음")

            rospy.loginfo_throttle(
                1.0, "[clrernet_lane_node] %d개 라인 검출", len(preds))
        except Exception:
            rospy.logerr("[clrernet_lane_node] 추론 중 예외 발생", exc_info=True)
        finally:
            self._busy = False


def main():
    rospy.init_node('clrernet_lane_node')
    ClrernetLaneNode()
    rospy.spin()


if __name__ == '__main__':
    main()
