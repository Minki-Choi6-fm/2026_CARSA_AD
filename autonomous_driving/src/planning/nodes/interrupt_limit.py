#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""내 경로에 끼어드는 차를 예측해서 속도 상한을 낸다 (구간 구분 없음).

    /odom                              ─┐
    /lattice_path (없으면 /local_path)  ├─> /speed_limit/interrupt (Float64, m/s)
    /perception/tracked_objects        ─┘   /interrupt/markers (RViz)

판단 규칙은 lib/path_conflict.py (ROS 없이 테스트됨). 이 파일은 배선과 표시만 맡는다.
회전교차로/고속도로/교차로를 따로 처리하지 않고, "상대 차의 예측 궤적이 내 경로와 같은 시간에
겹치는가" 하나만 본다. 차선 인지는 쓰지 않는다.

차(type=1)만 본다. 보행자는 서 있다가 갑자기 튀어나와 과거 움직임으로 예측이 안 되므로 따로
다룬다(pedestrian_limit). 입력이 끊기면 발행을 멈춰 behavior_fsm 이 제약을 빼게 한다.
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import rospy
from nav_msgs.msg import Odometry, Path
from std_msgs.msg import Float64
from morai_msgs.msg import RecognizedObjectArray

from lib.path_conflict import (NO_LIMIT, ConflictParams, EgoPath, Obj, Track, predict,
                               safe_speed)

PUBLISH_HZ = 10.0
INPUT_TIMEOUT = 1.0     # [s]
TRACK_DROP = 1.5        # [s] 이만큼 안 보인 물체 기록은 버린다
TYPE_NPC = 1
MIN_PATH_LEN = 40.0     # [m] lattice_path 가 이보다 짧으면 local_path 를 쓴다
PERSIST_TICKS = 5       # 10Hz 라 0.5초. 이만큼 연속으로 제약이 나와야 건다
IMMINENT_S = 0.8        # [s] 이 안에 닿는 충돌은 필터 없이 즉시 건다


def _path_points(msg):
    return [(p.pose.position.x, p.pose.position.y) for p in msg.poses]


class InterruptLimit(object):
    def __init__(self):
        p = ConflictParams()
        p.v_cap = rospy.get_param('~v_cap', 100.0 / 3.6)
        p.v_step = rospy.get_param('~v_step', 2.0)
        p.horizon = rospy.get_param('~horizon', 4.0)   # 6초는 먼 미래까지 봐서 오탐이 늘었다
        p.margin = rospy.get_param('~margin', p.margin)
        p.a_go = rospy.get_param('~a_go', p.a_go)
        p.a_brake = rospy.get_param('~a_brake', p.a_brake)
        self.p = p

        self.odom = None
        self.odom_stamp = None
        self.lattice = None
        self.lattice_stamp = None
        self.local = None
        self.local_stamp = None
        self.objs_msg = None
        self.objs_stamp = None
        self.tracks = {}       # id -> (Track, last_seen)
        self.recent = []       # 최근 출력 (깜빡임 완화용)

        self.pub = rospy.Publisher('/speed_limit/interrupt', Float64, queue_size=1)
        rospy.Subscriber('/odom', Odometry, self.odom_cb, queue_size=1)
        rospy.Subscriber('/lattice_path', Path, self.lattice_cb, queue_size=1)
        rospy.Subscriber('/local_path', Path, self.local_cb, queue_size=1)
        rospy.Subscriber('/perception/tracked_objects', RecognizedObjectArray,
                         self.objects_cb, queue_size=1)
        rospy.Timer(rospy.Duration(1.0 / PUBLISH_HZ), self.tick)

    def odom_cb(self, msg):
        self.odom, self.odom_stamp = msg, rospy.Time.now()

    def lattice_cb(self, msg):
        self.lattice, self.lattice_stamp = msg, rospy.Time.now()

    def local_cb(self, msg):
        self.local, self.local_stamp = msg, rospy.Time.now()

    def objects_cb(self, msg):
        self.objs_msg, self.objs_stamp = msg, rospy.Time.now()

    @staticmethod
    def _fresh(stamp, now):
        return stamp is not None and (now - stamp).to_sec() <= INPUT_TIMEOUT

    def _ego_path(self, now):
        """내가 갈 경로. lattice 가 고른 경로(합류/회피 포함), 짧으면 local_path."""
        ex = self.odom.pose.pose.position.x
        ey = self.odom.pose.pose.position.y
        for stamp, msg, need_len in ((self.lattice_stamp, self.lattice, MIN_PATH_LEN),
                                     (self.local_stamp, self.local, 0.0)):
            if not self._fresh(stamp, now) or msg is None or len(msg.poses) < 3:
                continue
            pts = _path_points(msg)
            i0 = min(range(len(pts)), key=lambda i: (pts[i][0] - ex) ** 2 + (pts[i][1] - ey) ** 2)
            path = EgoPath(pts[i0:])
            if path.length >= need_len:
                return path
        return None

    def _objects(self, now):
        t = now.to_sec()
        objs = []
        if self._fresh(self.objs_stamp, now) and self.objs_msg is not None:
            for o in self.objs_msg.objects:
                if o.type != TYPE_NPC:
                    continue
                tr, _ = self.tracks.get(o.unique_id, (Track(), t))
                omega = tr.update(t, o.velocity.x, o.velocity.y, self.p)
                self.tracks[o.unique_id] = (tr, t)
                objs.append(Obj(o.unique_id, o.center.x, o.center.y, o.velocity.x, o.velocity.y,
                                o.size.x, o.size.y, o.yaw, omega))
        for k in [k for k, (_, seen) in self.tracks.items() if t - seen > TRACK_DROP]:
            del self.tracks[k]
        return objs

    def tick(self, _event):
        now = rospy.Time.now()
        if not self._fresh(self.odom_stamp, now):
            return
        path = self._ego_path(now)
        if path is None:
            return
        tw = self.odom.twist.twist.linear
        v0 = math.hypot(tw.x, tw.y)
        objs = self._objects(now)

        limit, blocker = safe_speed(path, v0, objs, self.p)

        # 깜빡임 완화 (2026-10-01 실주행: 허용속도가 20/85/56/28 km/h 로 틱마다 뒤집혀 팬텀
        # 브레이킹이 됐다). 제약은 "연속으로 PERSIST_TICKS 번 나올 때만" 건다 = 최근 값들 중 가장
        # 느슨한 값을 쓴다. 한 틱이라도 제한 없음이면 바로 풀린다. 단 0.8초 안에 닿는 임박한 충돌은
        # 지연 없이 그대로 건다.
        self.recent = (self.recent + [limit])[-PERSIST_TICKS:]
        imminent = blocker is not None and blocker[0] < IMMINENT_S
        out = limit if imminent else max(self.recent)
        self.pub.publish(Float64(data=NO_LIMIT if out >= self.p.v_cap - 1e-6 else out))

        if blocker is not None:
            rospy.loginfo_throttle(
                1.0, '[interrupt] 차 id=%s 가 %.1f초 뒤 경로 s=%.0fm 에서 겹침 -> 허용 %.1f km/h',
                blocker[1], blocker[0], blocker[2], out * 3.6)


def main():
    rospy.init_node('interrupt_limit')
    InterruptLimit()
    rospy.spin()


if __name__ == '__main__':
    main()
