#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
import json
import csv
import os
import math
import numpy as np

from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point
from nav_msgs.msg import Path
from geometry_msgs.msg import PoseStamped


class GlobalPathLinkMapper:
    def __init__(self):

        rospy.init_node(
            "global_path_link_mapper",
            anonymous=False
        )

        # ==============================================================
        # 1. Parameters
        # ==============================================================

        self.frame_id = rospy.get_param(
            "~frame_id",
            "map"
        )

        self.waypoint_file = rospy.get_param(
            "~waypoint_file",
            "/root/catkin_ws/src/autonomous_driving/path/path_smooth_closed.csv"
        )

        self.link_file = rospy.get_param(
            "~link_file",
            "/root/catkin_ws/src/autonomous_driving/path/link_set.json"
        )

        self.output_file = rospy.get_param(
            "~output_file",
            "/root/catkin_ws/src/autonomous_driving/path/mapping_result.csv"
        )

        # 몇 m 이상이면 오차가 큰 waypoint로 표시할지
        self.error_threshold = rospy.get_param(
            "~error_threshold",
            0.30
        )

        # 연결선을 너무 많이 그리면 RViz가 지저분해지므로
        # 몇 waypoint마다 하나씩 표시할지
        self.connection_interval = rospy.get_param(
            "~connection_interval",
            20
        )

        # ==============================================================
        # 2. Publishers
        # ==============================================================

        self.global_path_pub = rospy.Publisher(
            "/mapping/global_path",
            Path,
            queue_size=1,
            latch=True
        )

        self.link_marker_pub = rospy.Publisher(
            "/mapping/morai_links",
            Marker,
            queue_size=1,
            latch=True
        )

        self.error_marker_pub = rospy.Publisher(
            "/mapping/error_points",
            Marker,
            queue_size=1,
            latch=True
        )

        self.connection_marker_pub = rospy.Publisher(
            "/mapping/wp_link_connections",
            Marker,
            queue_size=1,
            latch=True
        )

        # ==============================================================
        # 3. Variables
        # ==============================================================

        self.waypoints = []

        # 모든 link point를 평평한 배열로 저장
        self.link_points = []

        # 각 point가 어떤 link인지 저장
        self.link_ids = []

        # ==============================================================
        # 4. Load data
        # ==============================================================

        rospy.loginfo("============================================")
        rospy.loginfo("GLOBAL PATH - MORAI LINK MAPPER")
        rospy.loginfo("============================================")

        self.load_waypoints()
        self.load_links()

        # ==============================================================
        # 5. Mapping
        # ==============================================================

        self.mapping_results = self.calculate_mapping()

        # ==============================================================
        # 6. Save result
        # ==============================================================

        self.save_mapping_result()

        # ==============================================================
        # 7. Print statistics
        # ==============================================================

        self.print_statistics()

        rospy.sleep(1.0)

        # ==============================================================
        # 8. Publish RViz
        # ==============================================================

        self.publish_all()

        rospy.loginfo("")
        rospy.loginfo("RViz topics:")
        rospy.loginfo("  /mapping/global_path")
        rospy.loginfo("  /mapping/morai_links")
        rospy.loginfo("  /mapping/error_points")
        rospy.loginfo("  /mapping/wp_link_connections")
        rospy.loginfo("")

        # 주기적으로 다시 publish
        self.timer = rospy.Timer(
            rospy.Duration(1.0),
            self.timer_callback
        )

    # ==================================================================
    # Waypoint Loader
    # ==================================================================

    def load_waypoints(self):

        if not os.path.exists(self.waypoint_file):
            rospy.logfatal(
                "Waypoint file not found: %s",
                self.waypoint_file
            )
            raise FileNotFoundError(self.waypoint_file)

        rospy.loginfo(
            "Loading waypoint file: %s",
            self.waypoint_file
        )

        self.waypoints = []

        with open(self.waypoint_file, "r") as f:

            reader = csv.reader(f)

            first_row = True

            for row in reader:

                if len(row) < 2:
                    continue

                # ------------------------------------------------------
                # Header 자동 처리
                # ------------------------------------------------------

                try:
                    x = float(row[0])
                    y = float(row[1])

                    if len(row) >= 3:
                        try:
                            z = float(row[2])
                        except:
                            z = 0.0
                    else:
                        z = 0.0

                except ValueError:

                    if first_row:
                        first_row = False
                        continue
                    else:
                        continue

                first_row = False

                self.waypoints.append(
                    [x, y, z]
                )

        if len(self.waypoints) == 0:
            rospy.logfatal(
                "No waypoint loaded."
            )
            raise RuntimeError("Waypoint file empty")

        self.waypoints = np.array(
            self.waypoints,
            dtype=np.float64
        )

        rospy.loginfo(
            "Waypoint count: %d",
            len(self.waypoints)
        )

    # ==================================================================
    # Link Loader
    # ==================================================================

    def load_links(self):

        if not os.path.exists(self.link_file):
            rospy.logfatal(
                "Link file not found: %s",
                self.link_file
            )
            raise FileNotFoundError(self.link_file)

        rospy.loginfo(
            "Loading MORAI link file: %s",
            self.link_file
        )

        with open(
            self.link_file,
            "r",
            encoding="utf-8"
        ) as f:

            data = json.load(f)

        self.link_points = []
        self.link_ids = []

        # --------------------------------------------------------------
        # MORAI JSON 구조 대응
        # --------------------------------------------------------------

        if isinstance(data, dict):

            # case 1
            # {
            #   "links": [...]
            # }

            if "links" in data:
                links = data["links"]

            # case 2
            # {
            #   "LINK_001": {...},
            #   ...
            # }

            else:
                links = data

        else:
            links = data

        # --------------------------------------------------------------
        # Dictionary 구조
        # --------------------------------------------------------------

        if isinstance(links, dict):

            iterator = links.items()

        else:

            iterator = enumerate(links)

        link_count = 0

        for key, link in iterator:

            if not isinstance(link, dict):
                continue

            # ----------------------------------------------------------
            # Link ID
            # ----------------------------------------------------------

            link_id = str(
                link.get(
                    "idx",
                    link.get(
                        "id",
                        link.get(
                            "link_id",
                            key
                        )
                    )
                )
            )

            # ----------------------------------------------------------
            # points 검색
            # ----------------------------------------------------------

            points = None

            candidate_keys = [
                "points",
                "point",
                "geometry",
                "vertices",
                "coords"
            ]

            for candidate in candidate_keys:

                if candidate in link:
                    points = link[candidate]
                    break

            if points is None:
                continue

            # geometry 내부 구조 대응
            if isinstance(points, dict):

                if "coordinates" in points:
                    points = points["coordinates"]
                elif "points" in points:
                    points = points["points"]

            if not isinstance(points, list):
                continue

            point_added = False

            for p in points:

                x = None
                y = None
                z = 0.0

                # ------------------------------------------------------
                # [x, y, z]
                # ------------------------------------------------------

                if isinstance(p, list):

                    if len(p) >= 2:

                        try:
                            x = float(p[0])
                            y = float(p[1])

                            if len(p) >= 3:
                                z = float(p[2])

                        except:
                            continue

                # ------------------------------------------------------
                # {"x": ..., "y": ..., "z": ...}
                # ------------------------------------------------------

                elif isinstance(p, dict):

                    try:
                        x = float(p["x"])
                        y = float(p["y"])

                        if "z" in p:
                            z = float(p["z"])

                    except:
                        continue

                if x is None or y is None:
                    continue

                self.link_points.append(
                    [x, y, z]
                )

                self.link_ids.append(
                    link_id
                )

                point_added = True

            if point_added:
                link_count += 1

        if len(self.link_points) == 0:

            rospy.logfatal(
                "Could not find link points in JSON."
            )

            raise RuntimeError(
                "Invalid link_set.json structure"
            )

        self.link_points = np.array(
            self.link_points,
            dtype=np.float64
        )

        rospy.loginfo(
            "Link count: %d",
            link_count
        )

        rospy.loginfo(
            "Link point count: %d",
            len(self.link_points)
        )

    # ==================================================================
    # Nearest Link Mapping
    # ==================================================================

    def calculate_mapping(self):

        rospy.loginfo("")
        rospy.loginfo(
            "Calculating nearest MORAI link point..."
        )

        results = []

        link_xy = self.link_points[:, :2]

        total = len(self.waypoints)

        for i, wp in enumerate(self.waypoints):

            wp_xy = wp[:2]

            # ----------------------------------------------------------
            # 모든 link point와 XY 거리 계산
            # ----------------------------------------------------------

            diff = link_xy - wp_xy

            dist_sq = (
                diff[:, 0] ** 2
                +
                diff[:, 1] ** 2
            )

            nearest_idx = np.argmin(dist_sq)

            distance = math.sqrt(
                dist_sq[nearest_idx]
            )

            nearest_point = self.link_points[
                nearest_idx
            ]

            link_id = self.link_ids[
                nearest_idx
            ]

            results.append(
                {
                    "waypoint_idx": i,

                    "wp_x": wp[0],
                    "wp_y": wp[1],
                    "wp_z": wp[2],

                    "link_id": link_id,

                    "link_point_idx": nearest_idx,

                    "link_x": nearest_point[0],
                    "link_y": nearest_point[1],
                    "link_z": nearest_point[2],

                    "error_m": distance
                }
            )

            if i % 500 == 0:

                rospy.loginfo(
                    "Mapping progress: %d / %d",
                    i,
                    total
                )

        rospy.loginfo(
            "Mapping finished."
        )

        return results

    # ==================================================================
    # Save CSV
    # ==================================================================

    def save_mapping_result(self):

        output_dir = os.path.dirname(
            self.output_file
        )

        if output_dir:
            os.makedirs(
                output_dir,
                exist_ok=True
            )

        with open(
            self.output_file,
            "w",
            newline=""
        ) as f:

            writer = csv.writer(f)

            writer.writerow(
                [
                    "waypoint_idx",
                    "wp_x",
                    "wp_y",
                    "wp_z",
                    "link_id",
                    "link_point_idx",
                    "link_x",
                    "link_y",
                    "link_z",
                    "error_m"
                ]
            )

            for r in self.mapping_results:

                writer.writerow(
                    [
                        r["waypoint_idx"],
                        r["wp_x"],
                        r["wp_y"],
                        r["wp_z"],
                        r["link_id"],
                        r["link_point_idx"],
                        r["link_x"],
                        r["link_y"],
                        r["link_z"],
                        r["error_m"]
                    ]
                )

        rospy.loginfo(
            "Mapping result saved:"
        )

        rospy.loginfo(
            "  %s",
            self.output_file
        )

    # ==================================================================
    # Statistics
    # ==================================================================

    def print_statistics(self):

        errors = np.array(
            [
                r["error_m"]
                for r in self.mapping_results
            ]
        )

        mean_error = np.mean(errors)

        median_error = np.median(errors)

        rms_error = np.sqrt(
            np.mean(errors ** 2)
        )

        std_error = np.std(errors)

        min_error = np.min(errors)

        max_error = np.max(errors)

        worst_idx = np.argmax(errors)

        worst = self.mapping_results[
            worst_idx
        ]

        over_threshold = np.sum(
            errors >= self.error_threshold
        )

        print("")
        print("============================================================")
        print("FULL GLOBAL PATH - MORAI LINK ERROR")
        print("============================================================")

        print(
            "Waypoint count          :",
            len(errors)
        )

        print("")

        print(
            "Mean error              : %.4f m"
            % mean_error
        )

        print(
            "Median error            : %.4f m"
            % median_error
        )

        print(
            "RMS error               : %.4f m"
            % rms_error
        )

        print(
            "Standard deviation      : %.4f m"
            % std_error
        )

        print(
            "Minimum error           : %.4f m"
            % min_error
        )

        print(
            "Maximum error           : %.4f m"
            % max_error
        )

        print("")

        print(
            "Error >= %.2f m          : %d points"
            % (
                self.error_threshold,
                over_threshold
            )
        )

        print("")

        print(
            "Worst waypoint index    :",
            worst["waypoint_idx"]
        )

        print(
            "Waypoint                : (%.6f, %.6f)"
            % (
                worst["wp_x"],
                worst["wp_y"]
            )
        )

        print(
            "Nearest link            : %s"
            % worst["link_id"]
        )

        print(
            "Nearest link point      : (%.6f, %.6f)"
            % (
                worst["link_x"],
                worst["link_y"]
            )
        )

        print(
            "Error                   : %.4f m"
            % worst["error_m"]
        )

        print("============================================================")
        print("")

    # ==================================================================
    # RViz Global Path
    # ==================================================================

    def create_global_path(self):

        msg = Path()

        msg.header.frame_id = self.frame_id
        msg.header.stamp = rospy.Time.now()

        for wp in self.waypoints:

            pose = PoseStamped()

            pose.header.frame_id = self.frame_id
            pose.header.stamp = msg.header.stamp

            pose.pose.position.x = wp[0]
            pose.pose.position.y = wp[1]
            pose.pose.position.z = wp[2]

            pose.pose.orientation.w = 1.0

            msg.poses.append(
                pose
            )

        return msg

    # ==================================================================
    # RViz MORAI Link
    # ==================================================================

    def create_link_marker(self):

        marker = Marker()

        marker.header.frame_id = self.frame_id
        marker.header.stamp = rospy.Time.now()

        marker.ns = "morai_links"
        marker.id = 0

        marker.type = Marker.POINTS
        marker.action = Marker.ADD

        marker.scale.x = 0.08
        marker.scale.y = 0.08

        # 흰색
        marker.color.r = 0.9
        marker.color.g = 0.9
        marker.color.b = 0.9
        marker.color.a = 0.8

        for p in self.link_points:

            point = Point()

            point.x = p[0]
            point.y = p[1]
            point.z = p[2] + 0.05

            marker.points.append(
                point
            )

        return marker

    # ==================================================================
    # Error Points
    # ==================================================================

    def create_error_marker(self):

        marker = Marker()

        marker.header.frame_id = self.frame_id
        marker.header.stamp = rospy.Time.now()

        marker.ns = "large_error_waypoints"
        marker.id = 0

        marker.type = Marker.SPHERE_LIST
        marker.action = Marker.ADD

        marker.scale.x = 0.40
        marker.scale.y = 0.40
        marker.scale.z = 0.40

        # 빨간색
        marker.color.r = 1.0
        marker.color.g = 0.0
        marker.color.b = 0.0
        marker.color.a = 1.0

        for r in self.mapping_results:

            if r["error_m"] < self.error_threshold:
                continue

            point = Point()

            point.x = r["wp_x"]
            point.y = r["wp_y"]
            point.z = r["wp_z"] + 0.30

            marker.points.append(
                point
            )

        return marker

    # ==================================================================
    # Waypoint → nearest link connection
    # ==================================================================

    def create_connection_marker(self):

        marker = Marker()

        marker.header.frame_id = self.frame_id
        marker.header.stamp = rospy.Time.now()

        marker.ns = "wp_link_connections"
        marker.id = 0

        marker.type = Marker.LINE_LIST
        marker.action = Marker.ADD

        marker.scale.x = 0.03

        # 노란색
        marker.color.r = 1.0
        marker.color.g = 1.0
        marker.color.b = 0.0
        marker.color.a = 0.8

        interval = max(
            1,
            int(self.connection_interval)
        )

        for i in range(
            0,
            len(self.mapping_results),
            interval
        ):

            r = self.mapping_results[i]

            p1 = Point()

            p1.x = r["wp_x"]
            p1.y = r["wp_y"]
            p1.z = r["wp_z"] + 0.10

            p2 = Point()

            p2.x = r["link_x"]
            p2.y = r["link_y"]
            p2.z = r["link_z"] + 0.10

            marker.points.append(
                p1
            )

            marker.points.append(
                p2
            )

        return marker

    # ==================================================================
    # Publish
    # ==================================================================

    def publish_all(self):

        self.global_path_pub.publish(
            self.create_global_path()
        )

        self.link_marker_pub.publish(
            self.create_link_marker()
        )

        self.error_marker_pub.publish(
            self.create_error_marker()
        )

        self.connection_marker_pub.publish(
            self.create_connection_marker()
        )

    def timer_callback(self, event):

        self.publish_all()


# ======================================================================
# Main
# ======================================================================

if __name__ == "__main__":

    try:

        node = GlobalPathLinkMapper()

        rospy.spin()

    except rospy.ROSInterruptException:

        pass

    except Exception as e:

        rospy.logfatal(
            "Global path mapping failed: %s",
            str(e)
        )
