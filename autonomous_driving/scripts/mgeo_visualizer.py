#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
import json
import csv

from visualization_msgs.msg import Marker
from geometry_msgs.msg import Point


LINK_JSON = "/root/catkin_ws/src/autonomous_driving/path/link_set.json"
NODE_JSON = "/root/catkin_ws/src/autonomous_driving/path/node_set.json"
WAYPOINT_CSV = "/root/catkin_ws/src/autonomous_driving/path/path_smooth_closed.csv"


class MGeoVisualizer:
    def __init__(self):

        rospy.init_node("mgeo_visualizer")

        self.link_pub = rospy.Publisher(
            "/mgeo_links",
            Marker,
            queue_size=1,
            latch=True
        )

        self.node_pub = rospy.Publisher(
            "/mgeo_nodes",
            Marker,
            queue_size=1,
            latch=True
        )

        self.path_pub = rospy.Publisher(
            "/waypoint_path",
            Marker,
            queue_size=1,
            latch=True
        )

        rospy.sleep(1.0)

        self.publish_links()
        self.publish_nodes()
        self.publish_waypoints()

        rospy.loginfo("MGeo visualization published.")


    # ============================================================
    # MORAI Link
    # ============================================================

    def publish_links(self):

        with open(LINK_JSON, "r") as f:
            links = json.load(f)

        marker = Marker()

        marker.header.frame_id = "map"
        marker.header.stamp = rospy.Time.now()

        marker.ns = "mgeo_links"
        marker.id = 0

        marker.type = Marker.LINE_LIST
        marker.action = Marker.ADD

        marker.scale.x = 0.08

        # 빨강
        marker.color.r = 1.0
        marker.color.g = 0.0
        marker.color.b = 0.0
        marker.color.a = 1.0

        for link in links:

            points = link.get("points", [])

            for i in range(len(points) - 1):

                p1 = Point()
                p1.x = points[i][0]
                p1.y = points[i][1]
                p1.z = points[i][2]

                p2 = Point()
                p2.x = points[i + 1][0]
                p2.y = points[i + 1][1]
                p2.z = points[i + 1][2]

                marker.points.append(p1)
                marker.points.append(p2)

        self.link_pub.publish(marker)


    # ============================================================
    # MORAI Node
    # ============================================================

    def publish_nodes(self):

        with open(NODE_JSON, "r") as f:
            nodes = json.load(f)

        marker = Marker()

        marker.header.frame_id = "map"
        marker.header.stamp = rospy.Time.now()

        marker.ns = "mgeo_nodes"
        marker.id = 0

        marker.type = Marker.POINTS
        marker.action = Marker.ADD

        marker.scale.x = 0.4
        marker.scale.y = 0.4

        # 노랑
        marker.color.r = 1.0
        marker.color.g = 1.0
        marker.color.b = 0.0
        marker.color.a = 1.0

        for node in nodes:

            xyz = node["point"]

            p = Point()

            p.x = xyz[0]
            p.y = xyz[1]
            p.z = xyz[2]

            marker.points.append(p)

        self.node_pub.publish(marker)


    # ============================================================
    # My Waypoint CSV
    # ============================================================

    def publish_waypoints(self):

        marker = Marker()

        marker.header.frame_id = "map"
        marker.header.stamp = rospy.Time.now()

        marker.ns = "waypoint_path"
        marker.id = 0

        marker.type = Marker.LINE_STRIP
        marker.action = Marker.ADD

        marker.scale.x = 0.12

        # 초록
        marker.color.r = 0.0
        marker.color.g = 1.0
        marker.color.b = 0.0
        marker.color.a = 1.0

        with open(WAYPOINT_CSV, "r") as f:

            reader = csv.reader(f)

            for row in reader:

                try:
                    x = float(row[0])
                    y = float(row[1])
                    z = float(row[2])

                except:
                    continue

                p = Point()

                p.x = x
                p.y = y
                p.z = z

                marker.points.append(p)

        self.path_pub.publish(marker)


if __name__ == "__main__":

    MGeoVisualizer()

    rospy.spin()
