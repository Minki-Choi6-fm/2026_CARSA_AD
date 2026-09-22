#!/usr/bin/env python3
"""
lane_binarize.py(/lane_pixels)의 실시간 인식 품질을 link_id별로 기록해서,
인식이 잘 안 되는 구간(link_id)을 객관적으로 찾아내기 위한 로거.

사용법: python3 log_lane_quality.py
저장 위치: ~/lane_quality_log/quality.csv
"""
import os
import csv

import rospy
from morai_msgs.msg import LanePixels
from std_msgs.msg import String

OUT_DIR = os.path.expanduser("~/lane_quality_log")
OUT_CSV = os.path.join(OUT_DIR, "quality.csv")


class QualityLogger:
    def __init__(self):
        os.makedirs(OUT_DIR, exist_ok=True)
        self.new_csv = not os.path.exists(OUT_CSV)
        self.csv_file = open(OUT_CSV, "a", newline="")
        self.writer = csv.writer(self.csv_file)
        if self.new_csv:
            self.writer.writerow(
                ["seq", "stamp", "link_id", "left_present", "left_n", "right_present", "right_n"]
            )

        self.latest_link_id = None
        self.seq = 0

        rospy.Subscriber("/ego_link_id", String, self.link_cb, queue_size=1)
        rospy.Subscriber("/lane_pixels", LanePixels, self.pixels_cb, queue_size=1)
        rospy.loginfo("[log_lane_quality] started, saving to %s", OUT_CSV)

    def link_cb(self, msg):
        self.latest_link_id = msg.data

    def pixels_cb(self, msg):
        if self.latest_link_id is None:
            return

        self.writer.writerow([
            self.seq,
            msg.header.stamp.to_sec(),
            self.latest_link_id,
            int(msg.left_present),
            len(msg.left_points),
            int(msg.right_present),
            len(msg.right_points),
        ])
        self.csv_file.flush()

        if self.seq % 100 == 0:
            rospy.loginfo("[log_lane_quality] logged %d frames", self.seq)

        self.seq += 1


if __name__ == "__main__":
    rospy.init_node("log_lane_quality")
    QualityLogger()
    rospy.spin()
