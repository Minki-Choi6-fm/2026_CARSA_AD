#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""회피 경로 선택기: lattice_planner 와 frenet_planner 의 경로 중 하나를 /lattice_path 로 내보낸다.

왜 필요한가 (2026-10-02)
  새 Frenet 플래너(frenet_planner)는 일반 도로 장애물 회피만 한다. 고속도로 lane_merge 와 정적장애물
  미션(정지선 게이트/감속)은 아직 lattice_planner 에만 있다. 그래서 둘을 같이 돌리고 구간으로 나눠 쓴다.

    - 고속도로 안(/zone/unlimited == True)            -> lattice  (lane_merge)
    - 정적장애물 미션 장애물 주변(반경 lattice_zone_r, 기본 55m) -> lattice  (정지선 게이트, 감속)
    - 그 밖(일반 도로)                                -> frenet
    - 터널 안(/localization/gps_shadow == True)       -> lattice  (2026-10-07 시험, ~tunnel_src 로 바꿀 수 있다)
      근거: 터널 블록 녹화에서 같은 장면에 lattice 후보(rviz 초록)는 왼쪽 차로로 +3.3m 피하는 경로를 냈는데 frenet 은 안 피했다.
      차는 /lattice_path(= 이 노드가 고른 쪽)만 따라가므로, rviz 초록 회피선이 보여도 frenet 이 골라지면 핸들은 안 돈다.

  제어/ACC/보행자/interrupt 는 /lattice_path 만 보므로 아무것도 바꿀 필요가 없다.
  lattice_planner 는 /lattice_path_old 로 remap 해서 같이 돈다(/speed_limit/avoid 등은 그대로 나온다).

  - 선택한 쪽이 lifetime 이상 안 오면 다른 쪽으로 대체한다(경로가 끊기는 것보다 낫다).
  - 경계에서 번갈아 바뀌지 않도록 전환 후 min_hold 초 동안은 유지한다.
"""
import math

import rospy
from nav_msgs.msg import Odometry, Path
from std_msgs.msg import Bool, Float64


class PathMux(object):
    def __init__(self):
        self.mission_x = rospy.get_param('~mission_x', -60.610)
        self.mission_y = rospy.get_param('~mission_y', -142.178)
        # 정적장애물 미션 장애물 주변은 검증된 기존 lattice 가 맡는다(Frenet 의 미션 처리는 불안정해서 꺼 둠).
        self.zone_r = rospy.get_param('~lattice_zone_r', 55.0)
        self.min_hold = rospy.get_param('~min_hold', 1.0)
        self.lifetime = rospy.get_param('~lifetime', 0.3)
        self.default_src = rospy.get_param('~default', 'frenet')   # 'frenet' | 'lattice'

        self.paths = {'lattice': None, 'frenet': None}
        self.stamps = {'lattice': None, 'frenet': None}
        self.odom = None
        self.highway = False
        self.shadow = False
        self.tunnel_src = rospy.get_param('~tunnel_src', 'lattice')   # 'lattice' | 'frenet' (frenet 으로 두면 이전 동작)
        self.cur = 'lattice'          # 시작은 안전한 기존 쪽
        self.switched_at = rospy.get_time()

        self.pub = rospy.Publisher('/lattice_path', Path, queue_size=1)
        # 감속 상한: lattice(/speed_limit/avoid_old, lane_merge 마감 등)와 frenet(미션)을 min 으로 합쳐 /speed_limit/avoid 로 낸다.
        # 두 노드가 같은 토픽에 내면 서로 덮어써서 상한이 사라진다.
        self.limits = {'old': None, 'frenet': None}
        self.limit_stamps = {'old': None, 'frenet': None}
        self.pub_limit = rospy.Publisher('/speed_limit/avoid', Float64, queue_size=1)
        rospy.Subscriber('/speed_limit/avoid_old', Float64, lambda m: self._store_limit('old', m), queue_size=1)
        rospy.Subscriber('/speed_limit/avoid_frenet', Float64, lambda m: self._store_limit('frenet', m), queue_size=1)
        rospy.Subscriber('/lattice_path_old', Path, lambda m: self._store('lattice', m), queue_size=1)
        rospy.Subscriber('/frenet_path', Path, lambda m: self._store('frenet', m), queue_size=1)
        rospy.Subscriber('/odom', Odometry, self._odom_cb, queue_size=1)
        rospy.Subscriber('/zone/unlimited', Bool, self._zone_cb, queue_size=1)
        rospy.Subscriber('/localization/gps_shadow', Bool, self._shadow_cb, queue_size=1)
        rospy.loginfo('[path_mux] 시작: 고속도로/미션(%.0f,%.0f r=%.0fm)=lattice, 그 밖=%s',
                      self.mission_x, self.mission_y, self.zone_r, self.default_src)

    def _store_limit(self, name, msg):
        self.limits[name] = msg.data
        self.limit_stamps[name] = rospy.get_time()
        vals = [self.limits[k] for k in ('old', 'frenet')
                if self.limit_stamps[k] is not None and (rospy.get_time() - self.limit_stamps[k]) <= 0.5]
        if vals:
            self.pub_limit.publish(Float64(data=min(vals)))

    def _store(self, name, msg):
        self.paths[name] = msg
        self.stamps[name] = rospy.get_time()
        if name == self.cur:
            self.pub.publish(msg)

    def _odom_cb(self, msg):
        self.odom = msg
        self._update()

    def _zone_cb(self, msg):
        self.highway = bool(msg.data)

    def _shadow_cb(self, msg):
        self.shadow = bool(msg.data)

    def _fresh(self, name):
        t = self.stamps[name]
        return t is not None and (rospy.get_time() - t) <= self.lifetime

    def _want(self):
        if self.highway:
            return 'lattice'
        if self.shadow:
            return self.tunnel_src
        if self.odom is not None:
            p = self.odom.pose.pose.position
            if self.zone_r > 0.0 and math.hypot(p.x - self.mission_x, p.y - self.mission_y) < self.zone_r:
                return 'lattice'
        return self.default_src

    def _update(self):
        want = self._want()
        now = rospy.get_time()
        # 선택한 쪽이 끊기면 다른 쪽으로
        other = 'frenet' if want == 'lattice' else 'lattice'
        if not self._fresh(want) and self._fresh(other):
            want = other
        if want != self.cur and (now - self.switched_at) >= self.min_hold:
            rospy.loginfo('[path_mux] %s -> %s', self.cur, want)
            self.cur = want
            self.switched_at = now
            # 전환 직후에는 새 경로가 올 때까지 기다리지 않고 바로 내보낸다
            if self._fresh(self.cur) and self.paths[self.cur] is not None:
                self.pub.publish(self.paths[self.cur])


def main():
    rospy.init_node('path_mux')
    PathMux()
    rospy.spin()


if __name__ == '__main__':
    main()
