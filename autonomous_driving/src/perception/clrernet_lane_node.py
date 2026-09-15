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
import os

import cv2
import numpy as np
import rospy
from sensor_msgs.msg import CompressedImage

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
