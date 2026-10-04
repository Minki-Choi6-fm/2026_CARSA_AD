#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tunnel_wall_node : 라이다로 터널 벽 직선을 찾아 횡위치/방향 관측값을 낸다 (2026-10-03).

  /lidar/filtered_points ─> [이 노드] ─> /tunnel/wall_obs   (std_msgs/Float64MultiArray)
  /localization/gps_shadow ─┘          /tunnel/wall_markers (MarkerArray, RViz 확인용)

/tunnel/wall_obs data = [stamp, valid, e_c, dpsi, width, sides, axis_bearing, straight_end, far_end]
  stamp : 점군 시각 [s]
  valid : 1.0 이면 쓸 수 있는 관측
  e_c   : 터널 중심선 대비 차 횡위치 [m] (왼쪽 +, 뒷차축 기준)
  dpsi  : 터널 축 방향 - 차 진행방향 [rad]
  width : 터널 폭 [m] (학습값. 양쪽이 보인 적이 있어야 한 쪽 벽만으로 e_c 를 낸다)
  sides : 0 없음 / 1 왼쪽만 / 2 오른쪽만 / 3 양쪽
  data[8] = far_end : 벽 직선이 앞쪽으로 이어지는 거리 [m]. 라이다 시야(약 30 m)보다 짧아지면 터널 출구가 가까운 것.
  (data[6], data[7]) = [axis_bearing, straight_end]  지도 경로에서 얻은 터널 축의 절대 방향 [rad, map 프레임]과,
                       음영 진입 위치에서 경로를 따라 잰 직선 끝 거리 [m]. 경로에서 직선 터널을 못 찾으면 NaN.
OdomBlender(localization_node.cpp)가 음영구간에서 이 값으로 횡방향과 yaw 를 잡는다. 계산 로직은 wall_fit.py.

음영구간(/localization/gps_shadow=true)에서만 계산한다 (~always:=true 면 항상). 평소 도로의 가드레일/연석을
벽으로 잘못 보고 계산 시간을 쓰지 않으려는 것이다.
"""
import collections
import csv
import math
import os

import numpy as np
import rospkg
import rospy
from nav_msgs.msg import Odometry
import sensor_msgs.point_cloud2 as pc2
from geometry_msgs.msg import Point
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Bool, Float64MultiArray
from visualization_msgs.msg import Marker, MarkerArray

import wall_fit

SIDES_CODE = {'none': 0.0, 'left': 1.0, 'right': 2.0, 'both': 3.0}
WIDTH_HISTORY = 40          # 폭 학습에 쓰는 최근 양쪽-관측 개수 (중앙값)


class TunnelWallNode(object):
    def __init__(self):
        self.always = rospy.get_param('~always', False)
        self.in_shadow = False
        self.widths = collections.deque(maxlen=WIDTH_HISTORY)
        self.known_width = rospy.get_param('~known_width', 0.0) or None
        # 지도 경로의 방향을 터널 축으로 쓸지(기본 True). GT 비교(2026-10-03): 위치 좌표계(UTM 격자)와 IMU/EKF 방위
        # 좌표계가 격자 수렴각(~1.3도) 만큼 어긋나 있어서, EKF yaw 로 구한 축은 지도에서 1.3~1.6도 틀리다.
        # 경로 방향(-151.63)은 GT 이동 방향(-151.65)과 일치했다.
        self.use_path_axis = rospy.get_param('~use_path_axis', True)
        self.path = self.load_path()
        self.last_pose = None            # 음영 진입 직전(GPS 정상) 마지막 /odom (x, y, yaw)
        self.axis = (float('nan'), float('nan'))
        rospy.Subscriber('/odom', Odometry, self.on_odom, queue_size=1)
        self.pub = rospy.Publisher('/tunnel/wall_obs', Float64MultiArray, queue_size=1)
        self.mpub = rospy.Publisher('/tunnel/wall_markers', MarkerArray, queue_size=1)
        rospy.Subscriber('/localization/gps_shadow', Bool, self.on_shadow, queue_size=1)
        rospy.Subscriber('/lidar/filtered_points', PointCloud2, self.on_cloud, queue_size=1,
                         buff_size=2 ** 24)
        rospy.loginfo('[tunnel_wall] 시작 - 음영구간에서만 계산 (always=%s)', self.always)

    @staticmethod
    def load_path():
        """전역 경로 CSV 의 앞 두 숫자 열(x, y). 못 읽으면 None (그러면 축은 EKF yaw 방식으로 돌아간다)."""
        default = os.path.join(rospkg.RosPack().get_path('autonomous_driving'), 'path', 'path_smooth_closed.csv')
        path = rospy.get_param('~path_file', default)
        pts = []
        try:
            for row in csv.reader(open(path)):
                try:
                    pts.append((float(row[0]), float(row[1])))
                except (ValueError, IndexError):
                    continue
        except IOError:
            rospy.logwarn('[tunnel_wall] 경로 파일 없음: %s - 터널 축을 경로에서 못 구한다', path)
            return None
        return np.array(pts) if len(pts) > 10 else None

    def on_odom(self, msg):
        if self.in_shadow:
            return                       # 음영구간의 /odom 은 추측항법 값이라 진입 위치로 쓰지 않는다
        q = msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        self.last_pose = (msg.pose.pose.position.x, msg.pose.pose.position.y, yaw)

    def on_shadow(self, msg):
        if msg.data and not self.in_shadow:
            self.axis = (float('nan'), float('nan'))
            if self.path is not None and self.last_pose is not None:
                axis, end = wall_fit.axis_from_path(self.path, *self.last_pose)
                if axis is not None:
                    # 직선 끝 거리는 경로에서 얻되, 축 방향은 use_path_axis 일 때만 내보낸다(아니면 NaN -> 벽+EKF yaw)
                    self.axis = (axis if self.use_path_axis else float('nan'), end)
                    rospy.loginfo('[tunnel_wall] 지도 경로 터널 축 %.2f도, 직선 끝 %.0f m (진입점에서)',
                                  math.degrees(axis), end)
                else:
                    rospy.logwarn('[tunnel_wall] 진입 위치 앞 경로에서 직선 터널을 못 찾음 - EKF yaw 로 축을 잡는다')
            # 새 터널 진입: 이전 터널에서 배운 폭은 버린다 (터널이 여러 개면 폭이 다를 수 있다)
            self.widths.clear()
            if not rospy.get_param('~known_width', 0.0):
                self.known_width = None
        self.in_shadow = msg.data

    def on_cloud(self, msg):
        if not (self.in_shadow or self.always):
            return
        pts = np.array(list(pc2.read_points(msg, field_names=('x', 'y', 'z'), skip_nans=True)),
                       dtype=np.float64)
        r = wall_fit.fit_walls(pts, known_width=self.known_width)
        if r['sides'] == 'both':
            self.widths.append(r['width'])
            self.known_width = float(np.median(self.widths))
        out = Float64MultiArray()
        stamp = msg.header.stamp.to_sec() or rospy.Time.now().to_sec()
        out.data = [stamp, 1.0 if r['valid'] else 0.0, r['e_c'], r['dpsi'],
                    self.known_width or 0.0, SIDES_CODE[r['sides']],
                    self.axis[0], self.axis[1], self.far_end(r)]
        self.pub.publish(out)
        self.publish_markers(msg.header, r)

    @staticmethod
    def far_end(r):
        """벽 직선이 앞쪽으로 어디까지 이어지는지 [m, 뒷차축 기준]. 터널 출구가 가까워지면 줄어든다. 벽을 못 찾으면 NaN.
        양쪽 중 더 먼 쪽을 쓴다(한쪽이 가려져도 출구를 일찍 선언하지 않도록)."""
        ends = [l['x_max'] for l in (r['left'], r['right']) if l is not None]
        return max(ends) if (r['valid'] and ends) else float('nan')

    def publish_markers(self, header, r):
        arr = MarkerArray()
        for i, key in enumerate(('left', 'right')):
            m = Marker()
            m.header = header                       # lidar 프레임. 직선 점은 아래서 lidar 프레임으로 되돌린다
            m.ns, m.id, m.type = 'tunnel_wall', i, Marker.LINE_STRIP
            m.scale.x = 0.08
            m.color.r, m.color.g, m.color.b, m.color.a = 0.0, 1.0, 1.0, 1.0
            m.lifetime = rospy.Duration(0.5)
            line = r[key]
            if line is None or not r['valid']:
                m.action = Marker.DELETE
            else:
                m.action = Marker.ADD
                m.pose.orientation.w = 1.0
                for x in (line['x_min'], line['x_max']):
                    m.points.append(Point(x - wall_fit.LIDAR_X_FROM_REAR, line['a'] + line['b'] * x, 0.0))
            arr.markers.append(m)
        self.mpub.publish(arr)


if __name__ == '__main__':
    rospy.init_node('tunnel_wall')
    TunnelWallNode()
    rospy.spin()
