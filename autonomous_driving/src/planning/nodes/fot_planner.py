#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""fot_planner: 고속도로 추월 경로 (FOT). 제어는 팀 vehicle_control 이 그대로 한다.

구독  /odom, /ego_status(km/h), /Object_topic(heading deg, velocity km/h), /zone/unlimited(고속도로 안인가)
발행  /fot_path               경로 -> path_mux(highway_src:=fot) 가 고속도로에서 /lattice_path 로 낸다
      /speed_limit/avoid_fot  끝나는 차로 마감 / 양보 / 합류 차 추종 상한 [m/s] (없으면 1e6)
      /fot/state              상태 한 줄 (rostopic echo)
로그  <default_log_dir>/fot_planner.csv
고속도로 밖이면 아무것도 안 낸다. 경로를 0.5 s 넘게 못 찾으면 /fot_path 를 멈춘다 -> path_mux 가 lattice 로.
설명: autonomous_driving/docs/27-fot_highway_overtake.md
"""
import csv
import math
import os
import sys
import threading

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import rospy  # noqa: E402
from geometry_msgs.msg import PoseStamped  # noqa: E402
from morai_msgs.msg import EgoVehicleStatus, ObjectStatusList  # noqa: E402
from nav_msgs.msg import Odometry, Path  # noqa: E402
from std_msgs.msg import Bool, Float64, String  # noqa: E402

from lib.fot.decision import NO_LIMIT, DecisionParams  # noqa: E402
from lib.fot.fot import HighwayLanes, HighwayPlanner, Obj, classify  # noqa: E402
from lib.logdir import default_log_dir  # noqa: E402
from lib.pkg_paths import package_root  # noqa: E402

KMH = 1.0 / 3.6


class FotPlannerNode(object):
    def __init__(self):
        root = package_root(__file__)
        lanes = HighwayLanes.from_files(os.path.join(root, 'map', 'lane_table.csv'),
                                        os.path.join(root, 'map', 'lane_profile.csv'))
        dp = DecisionParams(v_des=rospy.get_param('~cruise_speed_kmh', 100.0) * KMH,
                            change_gain=rospy.get_param('~change_gain', 2.0),
                            left_bias=rospy.get_param('~left_bias', 0.0))
        self.planner = HighwayPlanner(lanes, dp)
        self.lock = threading.Lock()
        self.odom = self.speed = self.objs = None
        self.highway = False

        self.pub_path = rospy.Publisher('/fot_path', Path, queue_size=1)
        self.pub_limit = rospy.Publisher('/speed_limit/avoid_fot', Float64, queue_size=1)
        self.pub_state = rospy.Publisher('/fot/state', String, queue_size=1)
        rospy.Subscriber('/odom', Odometry, self.odom_cb, queue_size=1)
        rospy.Subscriber('/ego_status', EgoVehicleStatus, self.ego_cb, queue_size=1)
        rospy.Subscriber('/Object_topic', ObjectStatusList, self.obj_cb, queue_size=1)
        rospy.Subscriber('/zone/unlimited', Bool, self.zone_cb, queue_size=1)
        self.log_f = open(os.path.join(default_log_dir(), 'fot_planner.csv'), 'w')
        self.log = csv.writer(self.log_f)
        self.log.writerow(['t', 's', 'd', 'v', 'state', 'cur', 'target', 'status', 'v_cruise', 'limit', 'reason', 'rejected'])
        rospy.on_shutdown(self.log_f.close)
        rospy.Timer(rospy.Duration(0.1), self.tick)

    def odom_cb(self, m):
        q = m.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        with self.lock:
            self.odom = (m.pose.pose.position.x, m.pose.pose.position.y, yaw, rospy.get_time())

    def ego_cb(self, m):
        self.speed = math.hypot(m.velocity.x, m.velocity.y) * KMH

    def zone_cb(self, m):
        self.highway = bool(m.data)

    def obj_cb(self, m):
        objs = [Obj(o.position.x, o.position.y, math.radians(o.heading), o.velocity.x * KMH, o.velocity.y * KMH,
                    o.size.x, o.size.y, kind)
                for src, items in (('npc', m.npc_list), ('obstacle', m.obstacle_list)) for o in items
                for kind in [classify(src, o.size.x, o.size.y)] if kind]
        with self.lock:
            self.objs = (objs, rospy.get_time())

    def tick(self, _ev):
        now = rospy.get_time()
        with self.lock:
            odom, objs = self.odom, self.objs
        if not self.highway:
            self.planner.reset()
            return
        if odom is None or self.speed is None or now - odom[3] > 0.5:
            return
        # /odom 은 8~10 Hz 라 27 m/s 에서 갱신 사이 약 3 m 를 간다. 받은 시점부터 지금까지 민다(물체도 같다).
        x, y, yaw, t0 = odom
        v = self.speed
        ego = (x + v * (now - t0) * math.cos(yaw), y + v * (now - t0) * math.sin(yaw), yaw, v)
        scene = []
        if objs is not None and now - objs[1] <= 0.5:
            a = now - objs[1]
            scene = [Obj(o.x + o.vx * a, o.y + o.vy * a, o.yaw, o.vx, o.vy, o.length, o.width, o.kind) for o in objs[0]]
        out = self.planner.step(now, ego, scene)
        dec = out.dec
        if out.path is not None:
            msg = Path()
            msg.header.stamp, msg.header.frame_id = rospy.Time.now(), 'map'
            for px, py in zip(*out.path):
                ps = PoseStamped()
                ps.header = msg.header
                ps.pose.position.x, ps.pose.position.y, ps.pose.orientation.w = float(px), float(py), 1.0
                msg.poses.append(ps)
            self.pub_path.publish(msg)
        self.pub_limit.publish(Float64(data=min(out.limit, NO_LIMIT)))
        rej = ';'.join('%s=%d' % kv for kv in sorted(out.rejected.items()))
        self.pub_state.publish(String(data='%s %s->%s %s v_c=%.0f lim=%s | %s %s' % (
            dec.state, dec.cur_lane, dec.target_lane, out.status, dec.v_cruise * 3.6,
            '-' if out.limit >= NO_LIMIT else '%.0f' % (out.limit * 3.6), dec.reason, rej)))
        if out.status == 'fail':
            rospy.logwarn_throttle(1.0, '[fot_planner] no path (%s) -> lattice', rej)
        self.log.writerow(['%.2f' % now, '%.1f' % out.s, '%.2f' % out.d, '%.2f' % v, dec.state, dec.cur_lane,
                           dec.target_lane, out.status, '%.2f' % dec.v_cruise, '%.2f' % min(out.limit, 999.0),
                           dec.reason, rej])
        self.log_f.flush()


if __name__ == '__main__':
    rospy.init_node('fot_planner')
    FotPlannerNode()
    rospy.spin()
