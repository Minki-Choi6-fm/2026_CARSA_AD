#!/usr/bin/env python3

import rospy
import os
import cv2
import numpy as np

from sensor_msgs.msg import CompressedImage


class Camera4ImageSaver:
    def __init__(self):
        # ============================================================
        # ROS parameter
        # ============================================================
        self.topic = rospy.get_param(
            "~topic",
            "/camera4/image_jpeg/compressed"
        )

        self.save_dir = rospy.get_param(
            "~save_dir",
            "/root/catkin_ws/src/autonomous_driving/dataset/camera4_images"
        )

        # 저장 주파수 [Hz]
        self.save_hz = rospy.get_param("~save_hz", 2.0)

        # ============================================================
        # 저장 폴더 생성
        # ============================================================
        os.makedirs(self.save_dir, exist_ok=True)

        self.frame_count = 0
        self.saved_count = 0

        self.latest_msg = None

        # ============================================================
        # Subscriber
        # ============================================================
        self.sub = rospy.Subscriber(
            self.topic,
            CompressedImage,
            self.image_callback,
            queue_size=1,
            buff_size=2**24
        )

        # ============================================================
        # Timer
        # save_hz = 2.0 -> 0.5초마다 저장
        # ============================================================
        self.timer = rospy.Timer(
            rospy.Duration(1.0 / self.save_hz),
            self.save_image
        )

        rospy.loginfo("========================================")
        rospy.loginfo("Camera4 Image Saver Started")
        rospy.loginfo("Topic    : %s", self.topic)
        rospy.loginfo("Save dir : %s", self.save_dir)
        rospy.loginfo("Save Hz  : %.2f", self.save_hz)
        rospy.loginfo("========================================")

    def image_callback(self, msg):
        """
        가장 최근 카메라 프레임 저장
        """
        self.latest_msg = msg
        self.frame_count += 1

    def save_image(self, event):
        """
        지정된 주기마다 최신 이미지 저장
        """

        if self.latest_msg is None:
            rospy.logwarn_throttle(
                5.0,
                "Waiting for camera4 image..."
            )
            return

        try:
            # CompressedImage -> OpenCV image
            np_arr = np.frombuffer(
                self.latest_msg.data,
                np.uint8
            )

            image = cv2.imdecode(
                np_arr,
                cv2.IMREAD_COLOR
            )

            if image is None:
                rospy.logwarn("Failed to decode image.")
                return

            # --------------------------------------------------------
            # 파일 이름
            # ROS timestamp 사용
            # --------------------------------------------------------
            stamp = self.latest_msg.header.stamp

            if stamp.to_sec() == 0:
                stamp = rospy.Time.now()

            filename = "camera4_{:010d}_{:09d}.jpg".format(
                stamp.secs,
                stamp.nsecs
            )

            save_path = os.path.join(
                self.save_dir,
                filename
            )

            # --------------------------------------------------------
            # 저장
            # --------------------------------------------------------
            success = cv2.imwrite(
                save_path,
                image
            )

            if success:
                self.saved_count += 1

                rospy.loginfo(
                    "[SAVE %05d] %s",
                    self.saved_count,
                    save_path
                )

            else:
                rospy.logwarn(
                    "Failed to save: %s",
                    save_path
                )

        except Exception as e:
            rospy.logerr(
                "Image save error: %s",
                str(e)
            )


if __name__ == "__main__":

    rospy.init_node(
        "camera4_image_saver"
    )

    saver = Camera4ImageSaver()

    rospy.spin()
