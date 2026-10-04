#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""/odom 위치로 차 마커와 궤적을 그린다 (RViz 디버그용).

왜 (2026-10-02)
  RViz 의 기본 차 마커(/ego_marker, udp_bridge/ego_viz.py)는 /odom 이 아니라 EKF 가 내는 base_link tf 위치로
  그려진다. 그런데 플래너가 쓰는 차 위치와, 장애물을 전역에 박는 위치(global_transform_node)는 /odom 이다.
  평소엔 두 추정이 비슷해 안 보이지만, 터널(GPS 음영)에서 갈라지면 차(EKF)와 장애물(/odom)이 서로 다르게
  움직여 "벽을 뚫고 지나가는" 것처럼 보인다. 이 마커는 플래너와 같은 위치로 차를 그려서, 장애물과 같은 기준에서
  상대 위치를 볼 수 있게 한다.

발행:
  /ego_marker_odom (visualization_msgs/Marker)   frame map, 차 박스, 초록색
  /odom_path       (nav_msgs/Path)               /odom 이 지나온 궤적
RViz 에서: Marker 디스플레이 /ego_marker_odom, Path 디스플레이 /odom_path 를 추가한다.
"""
import rospy
from nav_msgs.msg import Odometry, Path
from geometry_msgs.msg import PoseStamped
from visualization_msgs.msg import Marker

LENGTH, WIDTH, HEIGHT = 4.635, 1.892, 1.5     # Ioniq5 (lattice/CAR_HALF_WIDTH 와 같은 기준)
PATH_MAX_POINTS = 3000
PATH_MIN_STEP = 0.5                            # [m] 이보다 가까운 점은 안 더한다


class OdomViz(object):
    def __init__(self):
        self.marker_pub = rospy.Publisher('/ego_marker_odom', Marker, queue_size=1)
        self.path_pub = rospy.Publisher('/odom_path', Path, queue_size=1)
        self.path = Path()
        self.path.header.frame_id = 'map'
        self.last = None
        rospy.Subscriber('/odom', Odometry, self.cb, queue_size=1)
        rospy.loginfo('[odom_viz] /odom -> /ego_marker_odom, /odom_path')

    def cb(self, msg):
        m = Marker()
        m.header.frame_id = 'map'                  # /odom 의 frame_id 는 odom 이지만 map 과 항등이다
        m.header.stamp = rospy.Time(0)
        m.ns, m.id, m.type, m.action = 'ego_odom', 0, Marker.CUBE, Marker.ADD
        m.pose = msg.pose.pose
        m.pose.position.z += HEIGHT / 2.0
        m.scale.x, m.scale.y, m.scale.z = LENGTH, WIDTH, HEIGHT
        m.color.r, m.color.g, m.color.b, m.color.a = 0.1, 0.9, 0.3, 0.6
        m.lifetime = rospy.Duration(0.5)
        self.marker_pub.publish(m)

        p = msg.pose.pose.position
        if self.last is None or (p.x - self.last[0]) ** 2 + (p.y - self.last[1]) ** 2 >= PATH_MIN_STEP ** 2:
            ps = PoseStamped()
            ps.header.frame_id = 'map'
            ps.pose = msg.pose.pose
            self.path.poses.append(ps)
            if len(self.path.poses) > PATH_MAX_POINTS:
                self.path.poses.pop(0)
            self.last = (p.x, p.y)
            self.path.header.stamp = rospy.Time.now()
            self.path_pub.publish(self.path)


def main():
    rospy.init_node('odom_viz')
    OdomViz()
    rospy.spin()


if __name__ == '__main__':
    main()
