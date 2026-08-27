#!/usr/bin/env python3

import rospy

from nav_msgs.msg import Odometry
from nav_msgs.msg import Path
from geometry_msgs.msg import PoseStamped


class DrivenPathVisualizer:

    def __init__(self):

        rospy.init_node(
            "driven_path_visualizer"
        )

        self.path_pub = rospy.Publisher(
            "/driven_path_rviz",
            Path,
            queue_size=1
        )

        self.path = Path()
        self.path.header.frame_id = "map"

        self.last_x = None
        self.last_y = None

        # 너무 촘촘하게 찍히는 것 방지
        self.min_distance = 0.05

        rospy.Subscriber(
            "/odom",
            Odometry,
            self.odom_callback,
            queue_size=10
        )

        rospy.loginfo(
            "Driven path visualizer started."
        )

        rospy.spin()


    def odom_callback(self, msg):

        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y

        # 처음 들어오는 위치
        if self.last_x is not None:

            dx = x - self.last_x
            dy = y - self.last_y

            distance = (dx * dx + dy * dy) ** 0.5

            if distance < self.min_distance:
                return

        pose = PoseStamped()

        pose.header.stamp = rospy.Time.now()
        pose.header.frame_id = "map"

        pose.pose = msg.pose.pose

        self.path.header.stamp = rospy.Time.now()

        self.path.poses.append(pose)

        self.path_pub.publish(
            self.path
        )

        self.last_x = x
        self.last_y = y


if __name__ == "__main__":

    try:
        DrivenPathVisualizer()

    except rospy.ROSInterruptException:
        pass
