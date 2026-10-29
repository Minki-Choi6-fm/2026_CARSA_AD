#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""object_topic_adapter : 팀 perception 의 결과를 planning 의 /Object_topic 으로 옮긴다.

  /perception/tracked_objects           ─┐
  (차·사람, 트래킹됨)                    ├─>  [이 노드]  ──>  /Object_topic
  /perception/recognized_objects_global ─┘
  (여기서 type=2 정적장애물만)
  (autonomous_driving)                              (morai_msgs)

팀은 /Object_topic 을 만들지 않는다. object_fusion_node.py 머리말에
"(Planning 쪽 /Object_topic 스펙이 ...)" 이라고 적혀 있듯, 그 변환은 planning 몫이다.

이 노드는 얇게 유지한다 - 실제 변환은 lib/object_convert.py 가 하고 여기서는
구독/발행/타임아웃만 맡는다. 그래야 변환 로직을 ROS 없이 테스트할 수 있다
(test_object_convert.py).

물체별 깜빡임 보정(latch)은 여기서 하지 않는다. tracking_node 가 이미 한다
(MIN_HITS_TO_CONFIRM=3, MAX_MISSES=5). 두 군데서 하면 지연이 겹치고 파라미터가
어긋났을 때 원인을 못 찾는다.

대신 "인지 노드가 통째로 죽는 경우"는 여기서 막는다. lattice_planner::objCb 는
받은 것을 덮어쓰기만 해서, 아무도 안 보내면 마지막 장애물을 영원히 믿는다.
이미 지나간 장애물을 계속 피하려 들게 된다.

사용법
  rosrun autonomous_driving object_topic_adapter.py
  rosrun autonomous_driving object_topic_adapter.py _timeout:=1.0

  _timeout : 이 시간[초] 동안 인지가 없으면 빈 목록을 낸다 (기본 0.5)
  _rate    : 발행 주기 [Hz] (기본 20 - mock_obstacle_pub 과 동일)

설계 근거는 docs/24-perception_integration_design.md 5절 참고.
"""
import os
import sys

# lib/ 는 planning/ 바로 밑에 있다 (2026-09-05, planning/scripts/ 를
# nodes/tools/test/path_archive 로 재분류하며 lib 도 한 단계 위로 옮김).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import copy
import math

import rospy
import numpy as np
from nav_msgs.msg import Odometry, Path
from morai_msgs.msg import RecognizedObjectArray
from morai_msgs.msg import ObjectStatusList
from std_msgs.msg import Bool

from lib.object_convert import (TYPE_NPC, TYPE_STATIC_OBSTACLE, empty_object_status_list,
                                to_local, to_object_status_list)


class ObjectTopicAdapter:
    def __init__(self):
        self.timeout = rospy.get_param('~timeout', 0.5)
        rate_hz = rospy.get_param('~rate', 20.0)

        self.last_msg = None
        self.last_time = None
        self.static_objs = []
        self.static_time = None
        # 터널(GPS 음영) 안의 차는 전부 정적 장애물로 낸다 (2026-10-29). 터널 시나리오의 차는 서 있는 차뿐이고, 추적/속도/정지 판정을 거치면
        # 서 있는 차의 속도가 튀어서(12, 0, 2.7 km/h ...) 움직이는 차로 오인되고, interrupt 가 "N초 뒤 겹침"으로 0 km/h 를 내고, ACC 가
        # 앞차로 보고 2 km/h 까지 따라가 옆에서 멈췄다. 정적 구조물(unknown, 추적 없음)은 이런 문제 없이 피해 갔다.
        # False 면 예전처럼 차는 추적된 npc 로 낸다.
        self.tunnel_cars_static = rospy.get_param('~tunnel_cars_static', True)
        self.in_tunnel = False
        # 터널 안 정적 장애물 선택에 경로 위 우선 슬롯 (2026-10-29). /Object_topic 은 20개 제한이라 거리순으로 자르면, 벽 클러스터(수십 개)가
        # 가까운 쪽을 채워서 40 m 앞 경로 위의 차가 밀려난다(15:55 bag: 차가 후보 25~37번째라 6.1~6.9초 동안 빠졌다가 22 m 에서야 포함,
        # 그 사이 회피를 못 하고 충돌). 내 앞(priority_ahead_m)이고 /local_path 에서 priority_lateral_m 안에 있는 정적 장애물을 먼저 채운다.
        # 터널에서만 켠다. priority_lateral_m <= 0 이면 끈다(거리순 그대로).
        self.priority_lateral = rospy.get_param('~priority_lateral_m', 5.0)
        self.priority_ahead = rospy.get_param('~priority_ahead_m', 80.0)
        self.local_path = None
        rospy.Subscriber('/local_path', Path, self.local_path_cb, queue_size=1)
        rospy.Subscriber('/localization/gps_shadow', Bool,
                         lambda m: setattr(self, 'in_tunnel', bool(m.data)), queue_size=1)
        self.stale_warned = False

        self.pub = rospy.Publisher('/Object_topic', ObjectStatusList, queue_size=1)
        # 로컬(base_link) 쌍둥이: /Object_topic 과 같은 내용을 차 기준으로 바꿔 함께 낸다(2026-10-02).
        # 터널(GPS 음영)에서 전역 위치가 어긋나도 "내 앞 x, 내 왼쪽 y" 는 맞게 쓰려는 것이다. 기존 소비자는
        # /Object_topic 을 그대로 쓰고, 로컬 좌표로 전환하는 노드만 이 토픽을 쓴다.
        # 변환은 플래너가 쓰는 /odom 위치로 한다(같은 추정을 써야 서로 일관된다).
        self.publish_local = rospy.get_param('~publish_local', True)
        self.local_timeout = rospy.get_param('~local_odom_timeout', 0.5)
        self.pub_local = rospy.Publisher('/Object_topic_local', ObjectStatusList, queue_size=1)
        self.ego = None          # (x, y, yaw)
        self.ego_time = None
        rospy.Subscriber('/odom', Odometry, self.odom_cb, queue_size=1)
        rospy.Subscriber('/perception/tracked_objects', RecognizedObjectArray,
                         self.cb, queue_size=1)
        # 정적장애물(type=2)은 트래킹 대상이 아니라 여기로만 온다 - lib/object_convert.py
        # merge_sources() 주석 참고. 두 토픽을 각각 받고 신선도도 따로 본다:
        # tracking_node 만 죽고 global_transform 은 살아있는 경우가 있을 수 있어서,
        # 한쪽이 끊겼다고 나머지까지 버리면 볼 수 있는 것을 못 보게 된다.
        rospy.Subscriber('/perception/recognized_objects_global', RecognizedObjectArray,
                         self.static_cb, queue_size=1)
        rospy.Timer(rospy.Duration(1.0 / rate_hz), self.tick)

        rospy.loginfo('[object_topic_adapter] start - %.1fHz, timeout %.2fs',
                      rate_hz, self.timeout)

    def odom_cb(self, msg):
        q = msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        self.ego = (msg.pose.pose.position.x, msg.pose.pose.position.y, yaw)
        self.ego_time = rospy.Time.now()

    def _publish(self, status_list, now):
        self.pub.publish(status_list)
        if not self.publish_local:
            return
        if self.ego is None or not self._fresh_t(self.ego_time, now, self.local_timeout):
            rospy.logwarn_throttle(5.0, '[object_topic_adapter] /odom 없음 - /Object_topic_local 발행 보류')
            return
        self.pub_local.publish(to_local(status_list, *self.ego))

    @staticmethod
    def _fresh_t(stamp, now, timeout):
        return stamp is not None and (now - stamp).to_sec() <= timeout

    def cb(self, msg):
        if self.stale_warned:
            rospy.loginfo('[object_topic_adapter] perception recovered')
            self.stale_warned = False
        self.last_msg = msg
        self.last_time = rospy.Time.now()

    def local_path_cb(self, msg):
        if len(msg.poses) >= 2:
            self.local_path = np.array([[p.pose.position.x, p.pose.position.y] for p in msg.poses])

    def _static_key(self):
        """터널 안: 경로 위(앞 priority_ahead_m, 경로에서 priority_lateral_m 이내) 정적 장애물을 먼저. 아니면 None(거리순)."""
        if not (self.in_tunnel and self.priority_lateral > 0.0) or self.local_path is None or self.ego is None:
            return None
        ex, ey, eyaw = self.ego
        P = self.local_path
        seg = P[1:] - P[:-1]
        seg_len2 = np.maximum((seg * seg).sum(axis=1), 1e-9)
        c, s = math.cos(eyaw), math.sin(eyaw)
        lat_lim, ahead_lim = self.priority_lateral, self.priority_ahead

        def key(o):
            px, py = o.center.x, o.center.y
            lx = c * (px - ex) + s * (py - ey)          # 내 앞쪽 거리
            if lx < -2.0 or lx > ahead_lim:
                return (1, o.distance)
            t = np.clip(((px - P[:-1, 0]) * seg[:, 0] + (py - P[:-1, 1]) * seg[:, 1]) / seg_len2, 0.0, 1.0)
            dx = P[:-1, 0] + t * seg[:, 0] - px
            dy = P[:-1, 1] + t * seg[:, 1] - py
            d = float(np.sqrt(dx * dx + dy * dy).min())
            return (0, o.distance) if d <= lat_lim else (1, o.distance)
        return key

    def static_cb(self, msg):
        # 정적장애물만 고른다. 차/사람은 트래킹된 쪽(unique_id/velocity 가 채워진)을
        # 써야 하므로 여기서 걸러내지 않으면 같은 물체가 두 번 실린다.
        static_types = (TYPE_STATIC_OBSTACLE, TYPE_NPC) if (self.tunnel_cars_static and self.in_tunnel) \
            else (TYPE_STATIC_OBSTACLE,)
        objs = []
        for o in msg.objects:
            if o.type not in static_types:
                continue
            if o.type == TYPE_NPC:
                # 차 검출을 추적 없이 정적 장애물(unknown)로: 속도 0, 라이다 클러스터 박스 그대로
                o = copy.deepcopy(o)
                o.type = TYPE_STATIC_OBSTACLE
                o.class_name = 'unknown'
                o.unique_id = 0
                o.velocity.x = o.velocity.y = o.velocity.z = 0.0
                o.acceleration.x = o.acceleration.y = o.acceleration.z = 0.0
            objs.append(o)
        self.static_objs = objs
        self.static_time = rospy.Time.now()

    def _fresh(self, stamp, now):
        return stamp is not None and (now - stamp).to_sec() <= self.timeout

    def tick(self, _event):
        now = rospy.Time.now()

        tracked_fresh = self._fresh(self.last_time, now)
        static_fresh = self._fresh(self.static_time, now)

        if not tracked_fresh and not static_fresh:
            if self.last_time is None and self.static_time is None:
                # 아직 한 번도 못 받았다. 시작 직후의 정상 상태다 - 경고하지 않는다.
                self._publish(empty_object_status_list(now), now)
                return
            if not self.stale_warned:
                self.stale_warned = True
                age = min(
                    (now - t).to_sec()
                    for t in (self.last_time, self.static_time) if t is not None)
                # ROS 로그 포맷에 한글을 쓰면 컨테이너 로케일 때문에 깨진다
                rospy.logwarn('[object_topic_adapter] perception stale %.2fs '
                              '- publishing empty list', age)
            self._publish(empty_object_status_list(now), now)
            return

        tracked_msg = self.last_msg if tracked_fresh else None
        if tracked_msg is not None and self.tunnel_cars_static and self.in_tunnel:
            # 터널 안 차는 위에서 정적 장애물로 냈으므로 추적된 차(npc)는 버리고 사람만 남긴다
            tracked_msg = copy.copy(tracked_msg)
            tracked_msg.objects = [o for o in tracked_msg.objects if o.type != TYPE_NPC]
        self._publish(to_object_status_list(
            tracked_msg,
            now,
            self.static_objs if static_fresh else None,
            self._static_key()), now)


if __name__ == '__main__':
    rospy.init_node('object_topic_adapter')
    ObjectTopicAdapter()
    rospy.spin()
