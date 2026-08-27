#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
import csv
import math
import os

from nav_msgs.msg import Odometry
from tf.transformations import euler_from_quaternion


class WaypointRecorder:
    def __init__(self):
        rospy.init_node("waypoint_recorder")

        # ------------------------------------------------------------
        # Parameters
        # ------------------------------------------------------------
        self.output_path = rospy.get_param(
            "~output_path",
            "/root/catkin_ws/src/autonomous_driving/path/manual_waypoints.csv"
        )

        # waypoint 간 최소 거리 [m]
        self.min_distance = rospy.get_param(
            "~min_distance",
            0.10
        )

        self.prev_x = None
        self.prev_y = None

        self.count = 0

        # ------------------------------------------------------------
        # CSV
        # ------------------------------------------------------------
        os.makedirs(
            os.path.dirname(self.output_path),
            exist_ok=True
        )

        self.file = open(
            self.output_path,
            "w",
            newline=""
        )

        self.writer = csv.writer(self.file)

        self.writer.writerow([
            "x",
            "y",
            "z",
            "yaw"
        ])

        # ------------------------------------------------------------
        # Subscriber
        # ------------------------------------------------------------
        rospy.Subscriber(
            "/odom",
            Odometry,
            self.odom_callback,
            queue_size=1
        )

        rospy.loginfo(
            "Waypoint recorder started"
        )

        rospy.loginfo(
            "Output: %s",
            self.output_path
        )

        rospy.loginfo(
            "Waypoint spacing: %.3f m",
            self.min_distance
        )

        rospy.on_shutdown(
            self.shutdown
        )


    def odom_callback(self, msg):

        # ------------------------------------------------------------
        # Position
        # ------------------------------------------------------------
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y
        z = msg.pose.pose.position.z

        # ------------------------------------------------------------
        # Quaternion -> Yaw
        # ------------------------------------------------------------
        q = msg.pose.pose.orientation

        quaternion = [
            q.x,
            q.y,
            q.z,
            q.w
        ]

        roll, pitch, yaw = euler_from_quaternion(
            quaternion
        )

        # ------------------------------------------------------------
        # First waypoint
        # ------------------------------------------------------------
        if self.prev_x is None:

            self.save_waypoint(
                x,
                y,
                z,
                yaw
            )

            self.prev_x = x
            self.prev_y = y

            return

        # ------------------------------------------------------------
        # Distance from previous waypoint
        # ------------------------------------------------------------
        distance = math.hypot(
            x - self.prev_x,
            y - self.prev_y
        )

        if distance < self.min_distance:
            return

        # ------------------------------------------------------------
        # Save
        # ------------------------------------------------------------
        self.save_waypoint(
            x,
            y,
            z,
            yaw
        )

        self.prev_x = x
        self.prev_y = y


    def save_waypoint(
        self,
        x,
        y,
        z,
        yaw
    ):

        self.writer.writerow([
            "{:.6f}".format(x),
            "{:.6f}".format(y),
            "{:.6f}".format(z),
            "{:.8f}".format(yaw)
        ])

        # 바로 디스크에 기록
        self.file.flush()

        self.count += 1

        rospy.loginfo_throttle(
            1.0,
            "Saved waypoints: %d | x=%.2f y=%.2f yaw=%.3f",
            self.count,
            x,
            y,
            yaw
        )


    def shutdown(self):

        if not self.file.closed:

            self.file.flush()
            self.file.close()

        rospy.loginfo(
            "Waypoint recording finished. Total=%d",
            self.count
        )


if __name__ == "__main__":

    recorder = WaypointRecorder()

    rospy.spin()
