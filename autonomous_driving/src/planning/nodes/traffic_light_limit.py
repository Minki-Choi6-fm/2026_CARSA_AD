#!/usr/bin/env python3
"""Fixed-route traffic stop supervisor; publishes only a speed limit, in m/s."""
import csv
import json
import math
import os
import sys
import threading

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import rospy
from nav_msgs.msg import Odometry
from std_msgs.msg import Float64, String
from lib.path_manager import PathManager
from lib.pkg_paths import global_path_csv, package_root
from lib.point import Point
from lib.vehicle_state import VehicleState
from lib.traffic_light_limit import LimitParams
from lib.traffic_stop import TrafficStop, load_stops


class TrafficLightLimit:
    def __init__(self):
        self.lock = threading.RLock()
        path_csv = rospy.get_param('~waypoint_csv', global_path_csv(__file__))
        # 전역경로 CSV 는 헤더가 없는 파일(path_smooth_closed.csv: x,y,z,yaw,...)과 있는 파일(x,y,z,yaw)이
        # 둘 다 있다. DictReader 로 'x','y' 키를 가정하면 헤더 없는 파일에서 KeyError 로 노드가 죽고,
        # 신호 노드가 없으면 정지 유지 로직이 차를 세운 채 둔다. 숫자 두 열(x,y)로 읽고 헤더/빈 줄은 건너뛴다.
        self.path = []
        with open(path_csv) as stream:
            for row in csv.reader(stream):
                try:
                    self.path.append(Point(float(row[0]), float(row[1])))
                except (ValueError, IndexError):
                    continue
        if len(self.path) < 2:
            raise ValueError('Need at least two route points')
        self.cum = [0.0]
        for a, b in zip(self.path, self.path[1:]):
            self.cum.append(self.cum[-1] + math.hypot(b.x - a.x, b.y - a.y))
        loop = self.cum[-1] + math.hypot(self.path[-1].x - self.path[0].x,
                                       self.path[-1].y - self.path[0].y)
        stops_csv = rospy.get_param('~stopline_csv', os.path.join(
            package_root(__file__), 'config', 'traffic_stoplines.csv'))
        self.core = TrafficStop(load_stops(stops_csv), loop,
            LimitParams(rospy.get_param('~brake_accel', 2.0),
                        rospy.get_param('~stop_margin', 5.0),
                        rospy.get_param('~lookahead', 60.0)),
            timeout=rospy.get_param('~input_timeout', 0.5),
            go_confirm=rospy.get_param('~go_confirm', 0.5))
        self.manager = PathManager(self.path, True, 140)
        self.pub = rospy.Publisher('/speed_limit/traffic_light', Float64, queue_size=1)
        self.debug = rospy.Publisher('/traffic_light_stop/debug', String, queue_size=1)
        self.sub_odom = rospy.Subscriber('/odom', Odometry, self.odom_cb, queue_size=1)
        self.sub_signal = rospy.Subscriber('/traffic_light_observation', String,
                                           self.observation_cb, queue_size=1)
        self.timer = rospy.Timer(rospy.Duration(0.05), self.tick)

    def observation_cb(self, msg):
        with self.lock:
            try:
                data = json.loads(msg.data)
                colors = data['colors']
                if not isinstance(colors, list) or not all(isinstance(c, str) for c in colors):
                    raise ValueError('colors must be a list of strings')
                self.core.observe(colors, float(data['stamp']), rospy.Time.now().to_sec())
            except (ValueError, TypeError, KeyError, OverflowError):
                self.core.reset_observation()
                rospy.logwarn_throttle(2.0, '[tl_stop] invalid observation')

    def odom_cb(self, msg):
        with self.lock:
            p = msg.pose.pose.position
            if not math.isfinite(p.x) or not math.isfinite(p.y):
                self.core.fault = 'INVALID_POSITION'
                return
            index, offset = self.manager.find_nearest_waypoint(VehicleState(x=p.x, y=p.y))
            if index is None or offset > 10.0:
                self.core.fault = 'OFF_ROUTE'
                return
            self.manager.current_waypoint = index
            if self.core.fault in ('INVALID_POSITION', 'OFF_ROUTE'):
                rospy.logwarn('[tl_stop] 위치가 다시 유효하다 - %s 해제', self.core.fault)
                self.core.clear_fault()       # 이 둘은 일시적일 수 있다. 래치하면 신호등과 무관한 곳에서 영구 정지한다
            self.core.update_position(self.cum[index], msg.header.stamp.to_sec())

    def tick(self, _event):
        with self.lock:
            limit = self.core.tick(rospy.Time.now().to_sec())
            self.pub.publish(Float64(data=limit))
            target = self.core.stops[self.core.target] if self.core.target is not None else None
            self.debug.publish(String(data=json.dumps({
                'state': self.core.state, 'target': target,
                'distance_m': self.core.distance, 'limit_mps': limit})))


if __name__ == '__main__':
    rospy.init_node('traffic_light_limit')
    TrafficLightLimit()
    rospy.spin()
