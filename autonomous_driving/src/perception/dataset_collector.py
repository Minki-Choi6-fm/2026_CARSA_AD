#!/usr/bin/env python3
"""YOLO 커스텀 학습용 데이터셋 수집 - MORAI camera1 화면을 일정 간격으로 이미지 파일로 저장.
저장만 하고 라벨링은 별도 툴(CVAT/Roboflow/LabelImg 등)로 직접 함.

이미 JPEG로 압축된 CompressedImage 원본 바이트를 그대로 파일로 씀 - 디코드/재인코드
안 거쳐서 화질 손실도 없고 빠름."""
import os

import rospy
from sensor_msgs.msg import CompressedImage

CAMERA_TOPIC = '/camera1/image_jpeg/compressed'
DEFAULT_SAVE_INTERVAL_SEC = 0.5
DEFAULT_OUTPUT_DIR = os.path.expanduser('~/catkin_ws/dataset/tunnel_person1')   # 터널 사람 데이터셋 (2026-10-29). 바꾸려면 _output_dir:=/경로


class DatasetCollector:
    def __init__(self):
        self.save_interval = rospy.get_param('~save_interval_sec', DEFAULT_SAVE_INTERVAL_SEC)
        self.output_dir = rospy.get_param('~output_dir', DEFAULT_OUTPUT_DIR)
        os.makedirs(self.output_dir, exist_ok=True)

        self._last_saved_time = None
        self._saved_count = 0

        rospy.Subscriber(CAMERA_TOPIC, CompressedImage, self._on_image, queue_size=1, buff_size=2**24)
        rospy.loginfo("[dataset_collector] %.1f초 간격으로 %s 저장 시작", self.save_interval, self.output_dir)

    def _on_image(self, msg):
        now = rospy.get_time()
        if self._last_saved_time is not None and (now - self._last_saved_time) < self.save_interval:
            return
        self._last_saved_time = now

        filename = "frame_%06d_%.3f.jpg" % (self._saved_count, now)
        path = os.path.join(self.output_dir, filename)
        with open(path, 'wb') as f:
            f.write(bytes(msg.data))
        self._saved_count += 1
        if self._saved_count % 20 == 0:
            rospy.loginfo("[dataset_collector] %d장 저장됨 (최근: %s)", self._saved_count, filename)


def main():
    rospy.init_node('dataset_collector')
    DatasetCollector()
    rospy.spin()


if __name__ == '__main__':
    main()
