#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""회피 경로 선택기: lattice_planner 와 frenet_planner 의 경로 중 하나를 /lattice_path 로 내보낸다.

왜 필요한가 (2026-10-02)
  새 Frenet 플래너(frenet_planner)는 일반 도로 장애물 회피만 한다. 고속도로 lane_merge 와 정적장애물
  미션(정지선 게이트/감속)은 아직 lattice_planner 에만 있다. 그래서 둘을 같이 돌리고 구간으로 나눠 쓴다.

    - 고속도로 안(/zone/unlimited == True)            -> lattice  (lane_merge)
    - 정적장애물 미션 장애물 주변(반경 lattice_zone_r, 기본 55m) -> lattice  (정지선 게이트, 감속)
    - 그 밖(일반 도로)                                -> frenet

  제어/ACC/보행자/interrupt 는 /lattice_path 만 보므로 아무것도 바꿀 필요가 없다.
  lattice_planner 는 /lattice_path_old 로 remap 해서 같이 돈다(/speed_limit/avoid 등은 그대로 나온다).

  - 선택한 쪽이 lifetime 이상 안 오면 다른 쪽으로 대체한다(경로가 끊기는 것보다 낫다).
  - 경계에서 번갈아 바뀌지 않도록 전환 후 min_hold 초 동안은 유지한다.

  - ~highway_src:=fot (2026-10-07) 이면 고속도로 안은 fot_planner(/fot_path), 끊기면 lattice -> frenet.
    FOT 운전 중에는 lattice lane_merge 상한(/speed_limit/avoid_old)을 빼고 /speed_limit/avoid_fot 를 쓴다
    (lane_merge 는 4->1 차로 이동을 전제로 양보한다). 설명: docs/27-fot_highway_overtake.md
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
        self.highway_src = rospy.get_param('~highway_src', 'lattice')   # 'lattice' | 'fot'

        self.paths = {'lattice': None, 'frenet': None, 'fot': None}
        self.stamps = {'lattice': None, 'frenet': None, 'fot': None}
        self.odom = None
        self.highway = False
        self.cur = 'lattice'          # 시작은 안전한 기존 쪽
        self.switched_at = rospy.get_time()

        self.pub = rospy.Publisher('/lattice_path', Path, queue_size=1)
        # 감속 상한: lattice(/speed_limit/avoid_old, lane_merge 마감 등)와 frenet(미션)을 min 으로 합쳐 /speed_limit/avoid 로 낸다.
        # 두 노드가 같은 토픽에 내면 서로 덮어써서 상한이 사라진다.
        self.limits = {'old': None, 'frenet': None, 'fot': None}
        self.limit_stamps = {'old': None, 'frenet': None, 'fot': None}
        self.pub_limit = rospy.Publisher('/speed_limit/avoid', Float64, queue_size=1)
        rospy.Subscriber('/speed_limit/avoid_old', Float64, lambda m: self._store_limit('old', m), queue_size=1)
        rospy.Subscriber('/speed_limit/avoid_frenet', Float64, lambda m: self._store_limit('frenet', m), queue_size=1)
        rospy.Subscriber('/speed_limit/avoid_fot', Float64, lambda m: self._store_limit('fot', m), queue_size=1)
        rospy.Subscriber('/lattice_path_old', Path, lambda m: self._store('lattice', m), queue_size=1)
        rospy.Subscriber('/frenet_path', Path, lambda m: self._store('frenet', m), queue_size=1)
        rospy.Subscriber('/fot_path', Path, lambda m: self._store('fot', m), queue_size=1)
        rospy.Subscriber('/odom', Odometry, self._odom_cb, queue_size=1)
        rospy.Subscriber('/zone/unlimited', Bool, self._zone_cb, queue_size=1)
        rospy.loginfo('[path_mux] 시작: 고속도로=%s, 미션(%.0f,%.0f r=%.0fm)=lattice, 그 밖=%s',
                      self.highway_src, self.mission_x, self.mission_y, self.zone_r, self.default_src)

    def _store_limit(self, name, msg):
        self.limits[name] = msg.data
        self.limit_stamps[name] = rospy.get_time()
        # FOT 가 운전 중이면 lattice 의 lane_merge 양보/마감 상한은 빼고 FOT 것을 쓴다 (머리말 참고)
        keys = ('frenet', 'fot') if self.cur == 'fot' else ('old', 'frenet', 'fot')
        vals = [self.limits[k] for k in keys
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

    def _fresh(self, name):
        t = self.stamps[name]
        return t is not None and (rospy.get_time() - t) <= self.lifetime

    def _want(self):
        if self.highway:
            return self.highway_src
        if self.odom is not None:
            p = self.odom.pose.pose.position
            if self.zone_r > 0.0 and math.hypot(p.x - self.mission_x, p.y - self.mission_y) < self.zone_r:
                return 'lattice'
        return self.default_src

    # 선택한 쪽이 끊겼을 때 대신 쓸 순서. fot 는 고속도로에서만 내므로 다른 쪽의 대체로는 안 쓴다.
    FALLBACK = {'fot': ('lattice', 'frenet'), 'lattice': ('frenet',), 'frenet': ('lattice',)}

    def _update(self):
        want = self._want()
        now = rospy.get_time()
        # 선택한 쪽이 끊기면 다른 쪽으로
        if not self._fresh(want):
            for other in self.FALLBACK.get(want, ()):
                if self._fresh(other):
                    want = other
                    break
        # 지금 쪽이 끊겼으면 min_hold 를 기다리지 않는다. 기다리는 동안 /lattice_path 가 0.3 s 넘게
        # 안 나가면 vehicle_control 이 CSV 전역경로로 떨어진다 (min_hold 는 둘 다 살아 있을 때의 왕복 방지용).
        if want != self.cur and ((now - self.switched_at) >= self.min_hold or not self._fresh(self.cur)):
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
