#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
import csv

from nav_msgs.msg import Path
from geometry_msgs.msg import PoseStamped
from tf.transformations import quaternion_from_euler


class GlobalPathVisualizer:
    def __init__(self):
        rospy.init_node("global_path_visualizer")

        # ---------------------------------------------------------------------
        # Parameter
        # ---------------------------------------------------------------------
        self.csv_path = rospy.get_param(
            "~csv_path",
            "/root/catkin_ws/src/autonomous_driving/path/path_smooth_closed.csv"
        )

        self.frame_id = rospy.get_param(
            "~frame_id",
            "map"
        )

        self.topic_name = rospy.get_param(
            "~topic_name",
            "/global_path_rviz"
        )

        # ---------------------------------------------------------------------
        # Publisher
        # latch=True:
        # RViz가 나중에 실행되어도 마지막 Path 메시지를 받을 수 있음
        # ---------------------------------------------------------------------
        self.path_pub = rospy.Publisher(
            self.topic_name,
            Path,
            queue_size=1,
            latch=True
        )

        # ---------------------------------------------------------------------
        # Path message
        # ---------------------------------------------------------------------
        self.path_msg = Path()
        self.path_msg.header.frame_id = self.frame_id

        # CSV loading
        self.load_csv()

        rospy.loginfo(
            "[GlobalPathVisualizer] Loaded %d waypoints from: %s",
            len(self.path_msg.poses),
            self.csv_path
        )

        rospy.loginfo(
            "[GlobalPathVisualizer] Publishing topic: %s",
            self.topic_name
        )

        rospy.loginfo(
            "[GlobalPathVisualizer] Frame ID: %s",
            self.frame_id
        )

        # ---------------------------------------------------------------------
        # Publish
        # ---------------------------------------------------------------------
        rate = rospy.Rate(1)

        while not rospy.is_shutdown():

            current_time = rospy.Time.now()

            self.path_msg.header.stamp = current_time

            for pose in self.path_msg.poses:
                pose.header.stamp = current_time

            self.path_pub.publish(self.path_msg)

            rate.sleep()

    # =========================================================================
    # Load CSV
    # =========================================================================
    def load_csv(self):

        try:
            with open(self.csv_path, "r") as csv_file:

                reader = csv.reader(csv_file)

                row_index = 0

                for row in reader:

                    row_index += 1

                    # 빈 줄 무시
                    if not row:
                        continue

                    # 최소 x,y는 있어야 함
                    if len(row) < 2:
                        rospy.logwarn(
                            "[GlobalPathVisualizer] Row %d skipped: not enough columns",
                            row_index
                        )
                        continue

                    try:
                        x = float(row[0])
                        y = float(row[1])

                    except ValueError:
                        # 보통 첫 번째 header
                        rospy.loginfo(
                            "[GlobalPathVisualizer] Row %d skipped: header/non-numeric row",
                            row_index
                        )
                        continue

                    # -----------------------------------------------------------------
                    # 중요:
                    # 차량 경로를 XY 평면에 표시하기 위해 Z는 무조건 0으로 고정
                    # -----------------------------------------------------------------
                    z = 0.0

                    # -----------------------------------------------------------------
                    # yaw
                    #
                    # CSV 4번째 열이 yaw라면 사용.
                    # 없다면 0으로 설정.
                    #
                    # yaw가 rad 단위라고 가정.
                    # -----------------------------------------------------------------
                    yaw = 0.0

                    if len(row) >= 4:
                        try:
                            yaw = float(row[3])
                        except ValueError:
                            yaw = 0.0

                    # -----------------------------------------------------------------
                    # PoseStamped
                    # -----------------------------------------------------------------
                    pose = PoseStamped()

                    pose.header.frame_id = self.frame_id

                    pose.pose.position.x = x
                    pose.pose.position.y = y
                    pose.pose.position.z = z

                    # yaw -> quaternion
                    q = quaternion_from_euler(
                        0.0,
                        0.0,
                        yaw
                    )

                    pose.pose.orientation.x = q[0]
                    pose.pose.orientation.y = q[1]
                    pose.pose.orientation.z = q[2]
                    pose.pose.orientation.w = q[3]

                    self.path_msg.poses.append(pose)

        except FileNotFoundError:

            rospy.logfatal(
                "[GlobalPathVisualizer] CSV file not found: %s",
                self.csv_path
            )

            rospy.signal_shutdown(
                "CSV file not found"
            )

        except Exception as e:

            rospy.logfatal(
                "[GlobalPathVisualizer] Failed to load CSV: %s",
                str(e)
            )

            rospy.signal_shutdown(
                "Failed to load CSV"
            )


# =============================================================================
# Main
# =============================================================================
if __name__ == "__main__":

    try:
        GlobalPathVisualizer()

    except rospy.ROSInterruptException:
        pass
