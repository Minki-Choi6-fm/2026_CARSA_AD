#!/usr/bin/env python3
import os
import csv
import math

import rospy
import cv2
import numpy as np
from sensor_msgs.msg import CompressedImage
from nav_msgs.msg import Odometry
from std_msgs.msg import String

OUT_DIR = os.path.expanduser("~/lane_train_data")
IMG_DIR = os.path.join(OUT_DIR, "images")
POSE_CSV = os.path.join(OUT_DIR, "poses.csv")

SAVE_EVERY_N_FRAMES = 3


def yaw_from_quaternion(q):
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


class Recorder:
    def __init__(self):
        os.makedirs(IMG_DIR, exist_ok=True)
        self.new_csv = not os.path.exists(POSE_CSV)
        self.csv_file = open(POSE_CSV, "a", newline="")
        self.writer = csv.writer(self.csv_file)
        if self.new_csv:
            self.writer.writerow(
                ["seq", "image_file", "stamp", "odom_x", "odom_y", "odom_yaw", "link_id"]
            )

        self.latest_odom = None
        self.latest_link_id = None
        self.seq = 0
        self.frame_count = 0

        rospy.Subscriber("/odom", Odometry, self.odom_cb, queue_size=1)
        rospy.Subscriber("/ego_link_id", String, self.link_cb, queue_size=1)
        rospy.Subscriber(
            "/camera1/image_jpeg/compressed", CompressedImage, self.image_cb, queue_size=1
        )
        rospy.loginfo("[record_training_data] started, saving to %s", OUT_DIR)

    def odom_cb(self, msg):
        self.latest_odom = msg

    def link_cb(self, msg):
        self.latest_link_id = msg.data

    def image_cb(self, msg):
        self.frame_count += 1
        if self.frame_count % SAVE_EVERY_N_FRAMES != 0:
            return
        if self.latest_odom is None:
            rospy.logwarn_throttle(2.0, "[record_training_data] odom 아직 안 들어옴, 스킵")
            return
        if self.latest_link_id is None:
            rospy.logwarn_throttle(2.0, "[record_training_data] link_id 아직 안 들어옴, 스킵")
            return

        np_arr = np.frombuffer(msg.data, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if frame is None:
            return

        img_name = f"{self.seq:06d}.jpg"
        cv2.imwrite(os.path.join(IMG_DIR, img_name), frame)

        pos = self.latest_odom.pose.pose.position
        yaw = yaw_from_quaternion(self.latest_odom.pose.pose.orientation)
        self.writer.writerow(
            [self.seq, img_name, msg.header.stamp.to_sec(), pos.x, pos.y, yaw, self.latest_link_id]
        )
        self.csv_file.flush()

        if self.seq % 50 == 0:
            rospy.loginfo("[record_training_data] saved %d frames", self.seq)

        self.seq += 1


if __name__ == "__main__":
    rospy.init_node("record_training_data")
    Recorder()
    rospy.spin()
