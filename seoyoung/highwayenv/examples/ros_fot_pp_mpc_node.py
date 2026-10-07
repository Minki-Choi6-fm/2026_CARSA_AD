#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ROS1 (Noetic) node: FotPpMpcController on the 2026_CARSA_AD topic layout.

NOT RUN AGAINST MORAI YET - a wiring template. Topic names, units and
conventions follow the team's own nodes (planning/nodes/path_tracker.py,
lib/object_convert.py) as of 2026-09-30:

  /odom          nav_msgs/Odometry          pose + yaw (8-10 Hz, GPS+IMU EKF).
                                            /Ego_topic position must not be
                                            used in a submission.
  /ego_status    morai_msgs/EgoVehicleStatus speed = |velocity| in km/h (the
                                            bridge passes MORAI's raw units)
  /Object_topic  morai_msgs/ObjectStatusList heading [deg], velocity [km/h],
                                            size x = length, y = width
  /target_velocity std_msgs/Float64         optional cruise speed [m/s] (ACC)
  -> /ctrl_cmd   morai_msgs/CtrlCmd         longlCmdType 3 (acceleration
                                            [m/s^2]) + front_steer [rad]

Do not run it next to another node publishing /ctrl_cmd (path_tracker /
vehicle_control): set ~cmd_topic to something else to dry-run it.

    rosrun <pkg> ros_fot_pp_mpc_node.py _waypoint_csv:=/abs/path/path.csv
"""

from __future__ import annotations

import math
import os
import sys
import threading

import rospy
from geometry_msgs.msg import PoseStamped
from morai_msgs.msg import CtrlCmd, EgoVehicleStatus, ObjectStatusList
from nav_msgs.msg import Odometry, Path
from std_msgs.msg import Float64

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fot_pp_mpc import (  # noqa: E402
    RECOMMENDED_FOT_KWARGS,
    ControllerConfig,
    EgoState,
    FotPpMpcController,
    LongitudinalMpcConfig,
    Obstacle,
    ReferencePath,
    VehicleConfig,
)

KMH_TO_MPS = 1.0 / 3.6


class FotPpMpcNode:
    def __init__(self) -> None:
        # Vehicle: Ioniq 5 body/wheelbase; 0.65 rad is the team's own steering
        # clamp (path_tracker.MAX_STEER; MORAI passes up to 0.698 rad).
        vehicle = VehicleConfig(
            length_m=rospy.get_param("~vehicle_length", 4.635),
            width_m=rospy.get_param("~vehicle_width", 1.890),
            wheelbase_m=rospy.get_param("~wheelbase", 3.0),
            max_steer_rad=rospy.get_param("~max_steer", 0.65),
        )
        fot_kwargs = dict(RECOMMENDED_FOT_KWARGS)
        fot_kwargs["max_speed"] = rospy.get_param("~max_speed", 25.0)
        # MPC plant model / limits: must be identified on MORAI (README).
        mpc = LongitudinalMpcConfig(
            gain_k=rospy.get_param("~mpc_gain_k", 1.0),
            time_constant_tau_s=rospy.get_param("~mpc_tau", 1.0),
            acceleration_min_mps2=rospy.get_param("~accel_min", -5.0),
            acceleration_max_mps2=rospy.get_param("~accel_max", 5.0),
        )
        self.config = ControllerConfig(vehicle=vehicle, fot_kwargs=fot_kwargs, longitudinal_mpc=mpc)
        self.path = ReferencePath.from_file(
            rospy.get_param("~waypoint_csv"), closed=rospy.get_param("~closed_path", False)
        )
        self.controller = FotPpMpcController(self.config, self.path)

        self.fallback_target_mps = rospy.get_param("~target_speed_kmh", 20.0) * KMH_TO_MPS
        self.odom_timeout = rospy.get_param("~odom_timeout", 0.5)
        self.target_timeout = rospy.get_param("~target_velocity_timeout", 0.5)
        self.extrapolate_pose = rospy.get_param("~extrapolate_pose", True)

        self._lock = threading.Lock()
        self._odom = None  # (x, y, yaw, stamp)
        self._speed = None
        self._accel = 0.0
        self._obstacles = []
        self._target = None  # (m/s, stamp)
        self._t0 = rospy.get_time()

        self.cmd_pub = rospy.Publisher(rospy.get_param("~cmd_topic", "/ctrl_cmd"), CtrlCmd, queue_size=1)
        self.path_pub = rospy.Publisher("~planned_path", Path, queue_size=1)
        rospy.Subscriber("/odom", Odometry, self._odom_cb, queue_size=1)
        rospy.Subscriber("/ego_status", EgoVehicleStatus, self._status_cb, queue_size=1)
        rospy.Subscriber("/Object_topic", ObjectStatusList, self._objects_cb, queue_size=1)
        rospy.Subscriber("/target_velocity", Float64, self._target_cb, queue_size=1)

        # FOT can take >100 ms at highway speed; planning and control run on
        # separate timers (threads) so a slow plan does not stall control.
        rospy.Timer(rospy.Duration(self.config.planning_dt_s), self._plan_cb)
        rospy.Timer(rospy.Duration(self.config.control_dt_s), self._control_cb)

    # ---------------------------------------------------------------- inputs
    def _odom_cb(self, msg: Odometry) -> None:
        q = msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        with self._lock:
            self._odom = (msg.pose.pose.position.x, msg.pose.pose.position.y, yaw, rospy.get_time())

    def _status_cb(self, msg: EgoVehicleStatus) -> None:
        with self._lock:
            self._speed = math.hypot(msg.velocity.x, msg.velocity.y) * KMH_TO_MPS
            self._accel = msg.acceleration.x

    def _objects_cb(self, msg: ObjectStatusList) -> None:
        obstacles = []
        for obj in list(msg.npc_list) + list(msg.obstacle_list):
            obstacles.append(
                Obstacle(
                    x=obj.position.x,
                    y=obj.position.y,
                    yaw=math.radians(obj.heading),
                    length=max(obj.size.x, obj.size.y),
                    width=min(obj.size.x, obj.size.y),
                )
            )
        with self._lock:
            self._obstacles = obstacles

    def _target_cb(self, msg: Float64) -> None:
        with self._lock:
            self._target = (float(msg.data), rospy.get_time())

    def _ego(self):
        """Latest pose, dead-reckoned from the /odom stamp to now (odom is
        only 8-10 Hz; at 20 m/s that is ~2 m of motion between updates)."""

        with self._lock:
            odom, speed, accel = self._odom, self._speed, self._accel
        if odom is None or speed is None:
            return None
        x, y, yaw, stamp = odom
        age = rospy.get_time() - stamp
        if age > self.odom_timeout:
            rospy.logwarn_throttle(2.0, "[fot_pp_mpc] /odom is %.2f s old - stopping", age)
            return None
        if self.extrapolate_pose:
            x += speed * age * math.cos(yaw)
            y += speed * age * math.sin(yaw)
        return EgoState(x=x, y=y, yaw=yaw, speed=speed, accel=accel)

    def _target_speed(self) -> float:
        with self._lock:
            target = self._target
        if target is not None and rospy.get_time() - target[1] < self.target_timeout:
            return target[0]
        return self.fallback_target_mps

    # ---------------------------------------------------------------- loops
    def _plan_cb(self, _event) -> None:
        ego = self._ego()
        if ego is None:
            return
        with self._lock:
            obstacles = list(self._obstacles)
        info = self.controller.plan(rospy.get_time() - self._t0, ego, obstacles, self._target_speed())
        if info.source != "fot":
            rospy.logwarn_throttle(1.0, "[fot_pp_mpc] plan source: %s", info.source)
        self._publish_path()

    def _control_cb(self, _event) -> None:
        ego = self._ego()
        if ego is None or self.controller.planned_path is None:
            self._publish_stop()
            return
        cmd = self.controller.control(ego)
        msg = CtrlCmd()
        msg.longlCmdType = 3
        msg.acceleration = cmd.accel_mps2
        msg.front_steer = cmd.steer_rad
        self.cmd_pub.publish(msg)

    def _publish_stop(self) -> None:
        msg = CtrlCmd()
        msg.longlCmdType = 1
        msg.accel = 0.0
        msg.brake = 1.0
        self.cmd_pub.publish(msg)

    def _publish_path(self) -> None:
        planned = self.controller.planned_path
        if planned is None:
            return
        msg = Path()
        msg.header.stamp = rospy.Time.now()
        msg.header.frame_id = rospy.get_param("~frame_id", "odom")
        for x, y in zip(*planned):
            pose = PoseStamped()
            pose.header = msg.header
            pose.pose.position.x = float(x)
            pose.pose.position.y = float(y)
            pose.pose.orientation.w = 1.0
            msg.poses.append(pose)
        self.path_pub.publish(msg)


if __name__ == "__main__":
    rospy.init_node("fot_pp_mpc")
    FotPpMpcNode()
    rospy.spin()
