#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""회전교차로 진입 양보 -> 정지선 앞 속도 제약.

    /odom (Odometry)                          ─┐
    /perception/tracked_objects (트래킹 NPC)  ─┴─> /speed_limit/roundabout (Float64, m/s)

판단 규칙은 lib/roundabout_yield.py (ROS 없이 테스트됨). 이 파일은 배선과 상태만 맡는다.

동작
  정지선 앞 approach_range 안: 합류점 도착 시간대를 상대와 비교해서
    진입 가능  -> 제한 없음 (이미 들어간 뒤에도 풀린 채)
    진입 불가  -> 정지선 앞에서 서는 속도 상한(sqrt(2*a*d))
  정지선을 넘은 뒤: 제한 없음 (이미 들어갔다. 중간에 급정거하지 않는다)
  깜빡임 방지: 진입 가능이 go_hold 초 이어져야 풀고, 풀린 뒤에는 "아직 안전하게 설 수 있을 때"만
  다시 막는다. 안 서질 때는 그대로 간다.
  데드락 방지: max_wait 초 넘게 기다리면 (정지한 차 등) 어쨌든 진입한다.
  입력이 끊기면 발행을 멈춘다 -> behavior_fsm 이 stale 로 보고 제약을 뺀다(예전 동작).
"""
import csv
import json
import math
import os
import sys

import numpy as np

# lib/ 는 planning/ 바로 밑에 있다 (nodes/ 의 부모).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import rospy
from nav_msgs.msg import Odometry
from std_msgs.msg import Float64
from morai_msgs.msg import RecognizedObjectArray

from lib.pkg_paths import package_root
from lib.roundabout_yield import (NO_LIMIT, Npc, Polyline, RoundaboutParams,
                                  evaluate, stop_limit)

PUBLISH_HZ = 20.0
INPUT_TIMEOUT = 1.0     # [s]
MAX_OFF_PATH = 20.0     # [m]
TYPE_NPC = 1


class RoundaboutLimit(object):
    def __init__(self):
        root = package_root(__file__)
        xs, ys = [], []
        with open(os.path.join(root, 'map', 'lane_table.csv')) as f:
            for row in csv.DictReader(f):
                xs.append(float(row['x']))
                ys.append(float(row['y']))
        self.xy = np.stack([np.array(xs), np.array(ys)], axis=1)
        self.cum = np.concatenate([[0.0], np.cumsum(
            np.hypot(np.diff(self.xy[:, 0]), np.diff(self.xy[:, 1])))])

        with open(os.path.join(root, 'map', 'link_set.json')) as f:
            links = {l['idx']: l['points'] for l in json.load(f)}

        p = RoundaboutParams()
        p.headway = rospy.get_param('~headway', p.headway)
        p.a_go = rospy.get_param('~a_go', p.a_go)
        p.v_pass = rospy.get_param('~v_pass', p.v_pass)
        p.brake_accel = rospy.get_param('~brake_accel', p.brake_accel)
        p.stop_margin = rospy.get_param('~stop_margin', p.stop_margin)
        self.p = p
        self.approach_range = rospy.get_param('~approach_range', 60.0)
        self.go_hold = rospy.get_param('~go_hold', 0.2)
        self.max_wait = rospy.get_param('~max_wait', 25.0)

        table = rospy.get_param('~table', os.path.join(root, 'config', 'roundabout_table.csv'))
        self.sites = []
        with open(table) as f:
            for row in csv.DictReader(f):
                i_stop, d_stop = self._nearest(float(row['stop_x']), float(row['stop_y']))
                merge_xy = (float(row['merge_x']), float(row['merge_y']))
                i_mrg, d_mrg = self._nearest(*merge_xy)
                if d_stop > 5.0 or d_mrg > 5.0:
                    rospy.logerr('[roundabout] %s: lane_table 에서 못 찾음 (stop %.1fm, merge %.1fm) - 건너뜀',
                                 row['name'], d_stop, d_mrg)
                    continue
                approaches = []
                for chain in row['approach_links'].split(';'):
                    pts = []
                    for lid in chain.split('+'):
                        seg = [(q[0], q[1]) for q in links[lid.strip()]]
                        pts.extend(seg if not pts else seg[1:])
                    approaches.append(Polyline(pts))
                site = dict(name=row['name'], s_stop=float(self.cum[i_stop]),
                            s_merge=float(self.cum[i_mrg]), merge_xy=merge_xy,
                            approaches=approaches, go_since=None, state='WAIT',
                            wait_since=None)
                self.sites.append(site)
                rospy.loginfo('[roundabout] %s: 정지선 s=%.1f 합류점 s=%.1f, 링 접근선 %d개 (%s m)',
                              site['name'], site['s_stop'], site['s_merge'], len(approaches),
                              '/'.join('%.0f' % a.length for a in approaches))

        self.odom = None
        self.odom_stamp = None
        self.npcs = []
        self.npc_stamp = None
        self.pub = rospy.Publisher('/speed_limit/roundabout', Float64, queue_size=1)
        rospy.Subscriber('/odom', Odometry, self.odom_cb, queue_size=1)
        rospy.Subscriber('/perception/tracked_objects', RecognizedObjectArray,
                         self.objects_cb, queue_size=1)
        rospy.Timer(rospy.Duration(1.0 / PUBLISH_HZ), self.tick)

    def _nearest(self, x, y):
        d2 = (self.xy[:, 0] - x) ** 2 + (self.xy[:, 1] - y) ** 2
        i = int(np.argmin(d2))
        return i, float(np.sqrt(d2[i]))

    def odom_cb(self, msg):
        self.odom = msg
        self.odom_stamp = rospy.Time.now()

    def objects_cb(self, msg):
        # tracked_objects 는 odom 프레임, map 과 항등이다. 차(type=1)만 쓴다.
        self.npcs = [Npc(o.center.x, o.center.y, o.velocity.x, o.velocity.y)
                     for o in msg.objects if o.type == TYPE_NPC]
        self.npc_stamp = rospy.Time.now()

    def _fresh(self, stamp, now):
        return stamp is not None and (now - stamp).to_sec() <= INPUT_TIMEOUT

    def tick(self, _event):
        now = rospy.Time.now()
        if not self._fresh(self.odom_stamp, now):
            return
        # 트래킹 출력은 물체가 없으면 안 올 수 있다. 위치가 신선하면 "차 없음" 으로 본다.
        npcs = self.npcs if self._fresh(self.npc_stamp, now) else []

        pose = self.odom.pose.pose.position
        i, dist = self._nearest(pose.x, pose.y)
        if dist > MAX_OFF_PATH:
            self.pub.publish(Float64(data=NO_LIMIT))
            return
        s_ego = float(self.cum[i])
        tw = self.odom.twist.twist.linear
        v_ego = math.hypot(tw.x, tw.y)

        limit = NO_LIMIT
        for site in self.sites:
            limit = min(limit, self._site_limit(site, s_ego, v_ego, npcs, now))
        self.pub.publish(Float64(data=limit))

    def _site_limit(self, site, s_ego, v_ego, npcs, now):
        d_line = site['s_stop'] - s_ego
        if d_line < 0.0 or d_line > self.approach_range:
            site['state'], site['go_since'], site['wait_since'] = 'WAIT', None, None
            return NO_LIMIT                      # 아직 멀거나 이미 정지선을 넘었다

        ok, why = evaluate(site['s_merge'] - s_ego, v_ego, site['merge_xy'],
                           site['approaches'], npcs, self.p)
        t = now.to_sec()
        can_stop = (v_ego * v_ego) / (2.0 * self.p.brake_accel) < max(0.0, d_line - 0.5 * self.p.stop_margin)

        if ok:
            if site['go_since'] is None:
                site['go_since'] = t
            if t - site['go_since'] >= self.go_hold:
                self._set_state(site, 'GO', why)
        else:
            site['go_since'] = None
            if site['state'] == 'GO' and not can_stop:
                pass                              # 이미 못 서는 거리 - 그대로 진입
            else:
                self._set_state(site, 'WAIT', why)

        if site['state'] == 'WAIT':
            if v_ego < 0.3:
                if site['wait_since'] is None:
                    site['wait_since'] = t
                elif t - site['wait_since'] > self.max_wait:
                    rospy.logwarn('[roundabout] %.0f초 넘게 대기 - 막힌 이유(%s)와 상관없이 진입', self.max_wait, why)
                    self._set_state(site, 'GO', 'max_wait')
            if site['state'] == 'WAIT':
                return stop_limit(d_line, self.p)
        return NO_LIMIT

    def _set_state(self, site, state, why):
        if site['state'] != state:
            rospy.loginfo('[roundabout] %s -> %s (%s)', site['state'], state, why)
            site['state'] = state
            if state == 'GO':
                site['wait_since'] = None


def main():
    rospy.init_node('roundabout_limit')
    RoundaboutLimit()
    rospy.spin()


if __name__ == '__main__':
    main()
