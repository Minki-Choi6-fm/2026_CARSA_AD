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
import threading

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import rospy
from geometry_msgs.msg import Point
from nav_msgs.msg import Odometry, Path
from std_msgs.msg import Bool, ColorRGBA, Float64, Int32
from visualization_msgs.msg import Marker, MarkerArray
from morai_msgs.msg import Detection2DArray, RecognizedObjectArray

from lib import camera_ground
from lib.lane_member import LaneMembership, MergeStable
from lib.pkg_paths import package_root
from lib.path_conflict import (NO_LIMIT, ClusterMotionTracker, ConflictParams, EgoPath, Obj, Track,
                               align_parallel, align_to_road, build_ego_path, drop_side_lanes, mark_adjacent_lane, predict, safe_speed)
from lib.ped_model import PedBank, PedParams, TrackPlausibility, is_human_sized, camera_sigma, measurement_cov, ped_speed_limit

PUBLISH_HZ = 10.0
INPUT_TIMEOUT = 1.0     # [s]
TRACK_DROP = 1.5        # [s] 이만큼 안 보인 물체 기록은 버린다
TYPE_PEDESTRIAN = 0
TYPE_NPC = 1
MIN_USABLE_LEN = 8.0    # [m] lattice_path 가 이보다 짧으면 쓸 수 없다고 보고 local_path 를 쓴다 (예전 40m: 느릴 때 엉뚱한 기준선을 봤다)
EXTEND_TO = 60.0        # [m] 경로가 이보다 짧으면 끝을 곧게 늘려서 4초 앞까지 본다
PERSIST_TICKS = 5       # 10Hz 라 0.5초. 이만큼 연속으로 제약이 나와야 건다
IMMINENT_S = 0.8        # [s] 이 안에 닿는 충돌은 지연 없이 건다
IMMINENT_TICKS = 2      # 단 임박 판정도 연속 이만큼 나와야 한다 (위치 노이즈 한 번으로 58km/h 감속이 걸리던 것을 막는다)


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
        # 고속도로 무제한 구간(speed_zone_limit.py)에서는 차선변경이 없어 항상 직진이므로
        # 회전율 추정을 끄고 직진 예측만 쓴다 (lib/path_conflict.py Track.update 참고).
        # 교차로/회전교차로(zone 밖)는 기존 회전율 모델 그대로.
        self.in_free_zone = False
        rospy.Subscriber('/zone/unlimited', Bool, self.free_zone_cb, queue_size=1)
        # 터널(GPS 음영) 안의 차는 object_topic_adapter 가 정적 장애물로 내보내고 lattice/ACC 가 그것을 피해 간다(2026-10-29).
        # 여기서 추적된 차로 또 판정하면 서 있는 차(속도 0)도 "N초 뒤 겹침 -> 0 km/h" 로 막아서, 회피 경로가 이미 옆으로 비켜 있는데도
        # 옆에서 영원히 멈춘다(15:47 bag: 차 9 m 앞, 옆 2 m 에서 0 km/h 16초). 터널 안 차는 여기서 빼고 사람만 본다. False 면 예전 동작.
        self.tunnel_ignore_cars = rospy.get_param('~tunnel_ignore_cars', True)
        # 고속도로에서 옆 차로를 나란히 달리는 차의 오탐 (2026-10-29 lane_drift_1901: 자차 100 km/h, 오른쪽 차로 차 id=307 이 옆 2.6~3.1 m 에서
        # 안전 여유(0.4 m x 2)와 걸쳐 허용속도 35 km/h). 켜면: 고속도로(/zone/unlimited)에서, 최근 합류가 없고 경로가 앞 60 m 한 차로에 머물 때,
        # 경로 차로와 다른 차로에서 경로와 나란히 가는 차는 여유 없이 실제 상자 겹침만 본다. 기본 꺼짐. 켜기: _adjacent_lane_exempt:=true
        self.adjacent_exempt = rospy.get_param('~adjacent_lane_exempt', False)
        self.merge_hold_s = rospy.get_param('~adjacent_merge_hold_s', 1.5)
        # 고속도로에서 모든 차의 속도 방향을 도로 접선에 맞춘다 (2026-10-29). 기본 꺼짐. 켜기: _highway_tangent_align:=true
        self.tangent_align = rospy.get_param('~highway_tangent_align', False)
        # 고속도로에서 내 차가 1차로에 있으면 정면(같은 차로)의 차만 본다: 다른 차로의 차는 판단에서 뺀다 (2026-10-29). 켜기: _lane1_front_only:=true
        self.lane1_front_only = rospy.get_param('~lane1_front_only', False)
        self.member = None
        self.merge = MergeStable(self.merge_hold_s)
        self.target_lane = None
        self.target_stamp = None
        if self.adjacent_exempt or self.tangent_align or self.lane1_front_only:
            root = os.path.join(package_root(__file__), 'map')
            self.member = LaneMembership(os.path.join(root, 'lane_table.csv'), os.path.join(root, 'lane_profile.csv'))
            if not self.member.ok:
                rospy.logwarn('[interrupt] lane_table/lane_profile 없음 - 옆 차로 예외/접선 정렬 꺼짐')
                self.adjacent_exempt = False
                self.tangent_align = False
                self.lane1_front_only = False
            else:
                if self.lane1_front_only:
                    rospy.loginfo('[interrupt] 1차로에서는 정면(같은 차로)의 차만 본다 (합류 후 %.1f초)', self.merge_hold_s)
                if self.adjacent_exempt:
                    rospy.loginfo('[interrupt] 옆 차로 평행 차 예외 켜짐 (합류 후 %.1f초)', self.merge_hold_s)
                if self.tangent_align:
                    rospy.loginfo('[interrupt] 고속도로 접선 방향 정렬 켜짐')
        rospy.Subscriber('/lane_merge/target_lane', Int32, self.target_lane_cb, queue_size=1)
        self.in_tunnel = False
        rospy.Subscriber('/localization/gps_shadow', Bool,
                         lambda m: setattr(self, 'in_tunnel', bool(m.data)), queue_size=1)
        self.pm = PedParams()                 # 보행자 모델 파라미터(lib/ped_model.py 에 출처 정리)
        self.pm.risk_speed = rospy.get_param('~ped_risk_speed', self.pm.risk_speed)
        self.pm.stop_margin = rospy.get_param('~ped_stop_margin', self.pm.stop_margin)
        self.bank = PedBank(self.pm)          # 모든 센서 측정을 합치는 칼만필터 묶음
        self.bank_lock = threading.Lock()
        self.plausible = TrackPlausibility(self.pm)
        self.ped_release_ticks = max(1, int(math.ceil(self.pm.react_s * PUBLISH_HZ)))   # 풀 때만 반응 지연만큼 늦춘다
        self.motion = ClusterMotionTracker()
        self.motion_enabled = rospy.get_param('~motion_pedestrians', True)
        self.glob_msg, self.glob_stamp = None, None
        self.cam_msg, self.cam_stamp = None, None
        self.camera_enabled = rospy.get_param('~camera_pedestrians', True)
        self.camera_min_conf = rospy.get_param('~camera_min_conf', 0.3)
        self.recent = []       # 최근 출력 (깜빡임 완화용)
        self.imminent_ticks = 0
        self.ped_recent = []
        self.ped_pub = rospy.Publisher('/speed_limit/pedestrian_pred', Float64, queue_size=1)
        self.ped_enabled = rospy.get_param('~pedestrians', True)
        self.draw = rospy.get_param('~markers', True)
        self.pub_markers = rospy.Publisher('/interrupt/markers', MarkerArray, queue_size=1)

        self.pub = rospy.Publisher('/speed_limit/interrupt', Float64, queue_size=1)
        rospy.Subscriber('/odom', Odometry, self.odom_cb, queue_size=1)
        rospy.Subscriber('/lattice_path', Path, self.lattice_cb, queue_size=1)
        rospy.Subscriber('/local_path', Path, self.local_cb, queue_size=1)
        rospy.Subscriber('/perception/tracked_objects', RecognizedObjectArray,
                         self.objects_cb, queue_size=1)
        rospy.Subscriber('/perception/recognized_objects_global', RecognizedObjectArray,
                         self.global_cb, queue_size=1)
        rospy.Subscriber('/camera1/detections', Detection2DArray, self.camera_cb, queue_size=1)
        rospy.Timer(rospy.Duration(1.0 / PUBLISH_HZ), self.tick)

    def odom_cb(self, msg):
        self.odom, self.odom_stamp = msg, rospy.Time.now()

    def lattice_cb(self, msg):
        self.lattice, self.lattice_stamp = msg, rospy.Time.now()

    def local_cb(self, msg):
        self.local, self.local_stamp = msg, rospy.Time.now()

    def target_lane_cb(self, msg):
        self.target_lane, self.target_stamp = int(msg.data), rospy.Time.now()

    def free_zone_cb(self, msg):
        self.in_free_zone = msg.data

    def camera_cb(self, msg):
        self.cam_msg, self.cam_stamp = msg, rospy.Time.now()
        self._feed(self._camera_measurements)

    def global_cb(self, msg):
        self.glob_msg, self.glob_stamp = msg, rospy.Time.now()
        self._feed(self._cluster_measurements)

    def objects_cb(self, msg):
        self.objs_msg, self.objs_stamp = msg, rospy.Time.now()
        self._feed(self._tracker_measurements)

    @staticmethod
    def _fresh(stamp, now):
        return stamp is not None and (now - stamp).to_sec() <= INPUT_TIMEOUT

    def _ego_path(self, now):
        """내가 갈 경로. lattice 가 고른 경로(합류/회피 포함)를 짧아도 그대로 쓰고, 없거나 낡았을 때만 local_path."""
        ex = self.odom.pose.pose.position.x
        ey = self.odom.pose.pose.position.y
        lat = None
        if self._fresh(self.lattice_stamp, now) and self.lattice is not None:
            lat = _path_points(self.lattice)
        loc = None
        if self._fresh(self.local_stamp, now) and self.local is not None:
            loc = _path_points(self.local)
        return build_ego_path(lat, loc, ex, ey, MIN_USABLE_LEN, EXTEND_TO)

    def _objects(self, now):
        t = now.to_sec()
        objs = []
        if self._fresh(self.objs_stamp, now) and self.objs_msg is not None:
            for o in self.objs_msg.objects:
                if o.type != TYPE_NPC:
                    continue
                if self.tunnel_ignore_cars and self.in_tunnel:
                    continue
                tr, _ = self.tracks.get(o.unique_id, (Track(), t))
                omega = tr.update(t, o.velocity.x, o.velocity.y, self.p, o.center.x, o.center.y,
                                  straight_only=self.in_free_zone)
                self.tracks[o.unique_id] = (tr, t)
                # 예측에는 부드럽게 한 속도/위치를 쓴다(헤딩이 좌우로 흔들려 옆 차선 차가 내 차선으로 휘어 보이던 오탐 방지).
                if tr.mature(self.p):
                    vxs, vys = tr.smoothed(self.p)
                    sx, sy = tr.smoothed_pos((o.center.x, o.center.y))
                else:
                    # 막 보이기 시작한 물체는 속도 방향을 믿을 수 없다(트래커 속도 초기값 노이즈가 4초 예측에서 3m 이상으로
                    # 번져 옆 차선 차가 내 차선을 침범한 것처럼 계산된다). 기록이 쌓일 때까지(~0.6초) 정지한 상자로 본다.
                    vxs, vys, sx, sy, omega = 0.0, 0.0, o.center.x, o.center.y, 0.0
                ob = Obj(o.unique_id, sx, sy, vxs, vys, o.size.x, o.size.y, o.yaw, omega)
                ob.raw_vx, ob.raw_vy = o.velocity.x, o.velocity.y     # 표시용: 센서 원래 속도
                objs.append(ob)
        for k in [k for k, (_, seen) in self.tracks.items() if t - seen > TRACK_DROP]:
            del self.tracks[k]
        return objs

    # ------------------------------------------------------------ 보행자 측정 -> 칼만필터
    def _ego_pose(self):
        if self.odom is None:
            return None
        ex, ey = self.odom.pose.pose.position.x, self.odom.pose.pose.position.y
        q = self.odom.pose.pose.orientation
        eyaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        tw = self.odom.twist.twist.linear
        return ex, ey, eyaw, math.hypot(tw.x, tw.y)

    def _feed(self, make):
        """측정 만들기 함수(make)가 낸 (위치, 공분산) 들을 필터 묶음에 넣는다. 각 센서 콜백에서 도착 즉시 처리한다."""
        pose = self._ego_pose()
        if pose is None:
            return
        now = rospy.Time.now()
        ms = make(now, pose)
        if not ms:
            return
        with self.bank_lock:
            self.bank.update(now.to_sec(), ms)

    def _tracker_measurements(self, now, pose):
        """트래커가 사람(type=0)으로 확정한 것의 위치. 속도는 쓰지 않는다(필터가 위치 시계열에서 직접 구한다: 트래커 속도는 편차가 크다)."""
        _, _, eyaw, v = pose
        r = measurement_cov((self.pm.sigma_lidar, self.pm.sigma_lidar), eyaw, v, self.pm)
        t = now.to_sec()
        out = []
        for o in self.objs_msg.objects:
            if o.type != TYPE_PEDESTRIAN or not is_human_sized(o.size.x, o.size.y, o.size.z, self.pm):
                continue                                           # 사람으로 라벨됐어도 크기가 사람이 아니면(표지판 등) 제외
            z = np.array([o.center.x, o.center.y])
            if self.plausible.accept(('tracker', o.unique_id), t, z, self.pm.sigma_lidar):
                out.append((z, r, 'tracker', True))
        self.plausible.forget(t)
        return out

    def _camera_measurements(self, now, pose):
        """카메라 사람 박스의 바닥 중앙 -> 지면 위치(lib/camera_ground). 깊이 오차는 거리 제곱에 비례하므로 멀수록 필터가 덜 믿는다."""
        if not self.camera_enabled:
            return []
        ex, ey, eyaw, v = pose
        c, sn = math.cos(eyaw), math.sin(eyaw)
        out = []
        # 라이다로 잰 사람 크기가 아닌 물체(표지판/가로등/차): 카메라 사람 박스가 이 물체 위에 있으면 오인식이다
        nonhuman = []
        for msg in (self.glob_msg if self._fresh(self.glob_stamp, now) else None, self.objs_msg if self._fresh(self.objs_stamp, now) else None):
            if msg is not None:
                nonhuman += [(o.center.x, o.center.y, 0.5 * min(o.size.x, o.size.y)) for o in msg.objects
                             if not is_human_sized(o.size.x, o.size.y, o.size.z, self.pm)]
        for d in self.cam_msg.detections:
            if d.class_name != 'person' or d.confidence < self.camera_min_conf:
                continue
            w, h = d.bbox_x2 - d.bbox_x1, d.bbox_y2 - d.bbox_y1
            if w <= 0 or h / float(w) < 1.2:
                continue                                           # 사람 모양(세로로 긴 박스)이 아니다
            g = camera_ground.pixel_to_base((d.bbox_x1 + d.bbox_x2) / 2.0, float(d.bbox_y2))
            if g is None or not (3.0 <= g[0] <= 45.0):
                continue
            z = np.array([ex + c * g[0] - sn * g[1], ey + sn * g[0] + c * g[1]])
            sd, sl = camera_sigma(g[0], self.pm)
            if any(math.hypot(z[0] - nx, z[1] - ny) <= nr + self.pm.sig_k * max(sd, sl) for nx, ny, nr in nonhuman):
                continue
            if d.track_id >= 0 and not self.plausible.accept(('camera', d.track_id), now.to_sec(), z, max(sd, sl)):
                continue                                           # 같은 번호의 위치가 사람 속도로 이어지지 않는다
            out.append((z, measurement_cov((sd, sl), eyaw, v, self.pm), 'camera', True))
        return out

    def _cluster_measurements(self, now, pose):
        """카메라가 사람으로 못 알아본 작은 라이다 클러스터(unknown, type 2)가 움직이면 보행자로 승격한다(lib ClusterMotionTracker)."""
        if not self.motion_enabled:
            return []
        ex, ey, eyaw, v = pose
        c, sn = math.cos(eyaw), math.sin(eyaw)
        cars = []
        if self.objs_msg is not None:
            cars = [(o.center.x, o.center.y) for o in self.objs_msg.objects if o.type == TYPE_NPC]
        clusters = []
        for o in self.glob_msg.objects:
            if o.type != 2 or o.unique_id != 0:
                continue
            if max(o.size.x, o.size.y) > 1.2 or not (0.3 <= o.size.z <= 2.3):
                continue
            dx, dy = o.center.x - ex, o.center.y - ey
            ahead, side = c * dx + sn * dy, -sn * dx + c * dy
            if not (0.0 <= ahead <= 60.0 and abs(side) <= 14.0):
                continue
            clusters.append((o.center.x, o.center.y, o.size.x, o.size.y, o.size.z))
        r = measurement_cov((self.pm.sigma_lidar, self.pm.sigma_lidar), eyaw, v, self.pm)
        # 승격된 클러스터는 사람이라는 증거(카메라/트래커 type=0)가 이미 있는 보행자만 갱신한다. 새 보행자는 만들지 못한다:
        # 표지판/라바콘도 내 자세 노이즈로 '움직이는 작은 덩어리'가 되므로, 이것만으로 사람이라고 부르면 곳곳에서 선다.
        return [(np.array([ob.x, ob.y]), r, 'cluster', False) for ob in self.motion.update(now.to_sec(), clusters)
                if not any(math.hypot(ob.x - cx, ob.y - cy) < 4.0 for cx, cy in cars)]     # 움직이는 차의 조각은 제외

    def _pedestrians(self, now):
        """현재 시각으로 예측한 보행자 추정들(PedFilter). 측정이 끊기면 불확실성이 커지며 남다가 잊혀진다(유령 역할을 겸한다)."""
        if not self.ped_enabled:
            return []
        with self.bank_lock:
            for f in self.bank.filters.values():
                f.predict(now.to_sec())
            for fid in [k for k, f in self.bank.filters.items() if f.pos_std > self.pm.prune_pos_std]:
                del self.bank.filters[fid]
            return self.bank.estimates()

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
        if self.tangent_align and self.in_free_zone:
            align_to_road(objs, self.member)
        objs = align_parallel(objs, path, self.p)

        # 옆 차로 평행 차 예외: 고속도로 + 최근 합류 없음 + 목표 차로 메시지가 신선할 때만 (그 밖에는 예전 동작과 완전히 같다)
        self.p.adjacent_exempt = False
        if (self.adjacent_exempt or self.lane1_front_only) and self.in_free_zone:
            px, py = self.odom.pose.pose.position.x, self.odom.pose.pose.position.y
            tgt = self.target_lane if self._fresh(self.target_stamp, now) else None
            self.merge.update(now.to_sec(), self.member.lane_of(px, py), tgt)
            if self.lane1_front_only and self.merge.seen:
                n_all = len(objs)
                objs = drop_side_lanes(objs, path, self.member, self.merge, now.to_sec())
                if len(objs) != n_all:
                    rospy.loginfo_throttle(2.0, '[interrupt] 1차로 정면만: 다른 차로 차 %d대 제외', n_all - len(objs))
            if self.adjacent_exempt and self.merge.seen:
                # 합류 중에도 경로가 향하지 않는 쪽 차로의 평행 차는 제외한다 (방향별 대기: lane_member.MergeStable.stable_side)
                self.p.adjacent_exempt = True
                mark_adjacent_lane(objs, path, self.member, self.p, merge=self.merge, now=now.to_sec())
                ex = [o.id for o in objs if getattr(o, 'adjacent', False)]
                if ex:
                    rospy.loginfo_throttle(1.0, '[interrupt] 옆 차로 평행 차 여유 제외: id=%s', ex)

        limit, blocker = safe_speed(path, v0, objs, self.p)

        # 깜빡임 완화 (2026-10-01 실주행: 허용속도가 20/85/56/28 km/h 로 틱마다 뒤집혀 팬텀
        # 브레이킹이 됐다). 제약은 "연속으로 PERSIST_TICKS 번 나올 때만" 건다 = 최근 값들 중 가장
        # 느슨한 값을 쓴다. 한 틱이라도 제한 없음이면 바로 풀린다. 단 0.8초 안에 닿는 임박한 충돌은
        # 지연 없이 그대로 건다.
        self.recent = (self.recent + [limit])[-PERSIST_TICKS:]
        imminent_now = blocker is not None and blocker[0] < IMMINENT_S
        self.imminent_ticks = self.imminent_ticks + 1 if imminent_now else 0
        imminent = self.imminent_ticks >= IMMINENT_TICKS
        out = limit if imminent else max(self.recent)
        # 보행자: 칼만필터 추정 + 최악 도달 가능성 (lib/ped_model)
        peds = self._pedestrians(now)
        ped_limit, ped_blocker = ped_speed_limit(path, v0, peds, self.pm)
        self.ped_recent = (self.ped_recent + [ped_limit])[-self.ped_release_ticks:]
        ped_out = min(self.ped_recent)
        self.ped_pub.publish(Float64(data=NO_LIMIT if ped_out >= NO_LIMIT * 0.5 else ped_out))
        if ped_blocker is not None:
            rospy.loginfo_throttle(
                0.5, '[interrupt] 보행자 id=%s (속도 불확실 %.1fm/s) 경로 s=%.0fm 통로 진입까지 %.1fs -> 허용 %.1f km/h',
                ped_blocker[0], ped_blocker[3], ped_blocker[1], ped_blocker[2], ped_out * 3.6)
        total = min(out, ped_out)
        self.pub.publish(Float64(data=NO_LIMIT if total >= self.p.v_cap - 1e-6 else total))

        if self.draw:
            self.publish_markers(now, path, objs, blocker, out, v0)
            self.publish_ped_markers(now, path, peds, ped_blocker, ped_out)

        if blocker is not None:
            rospy.loginfo_throttle(
                1.0, '[interrupt] 차 id=%s 가 %.1f초 뒤 경로 s=%.0fm 에서 겹침 -> 허용 %.1f km/h',
                blocker[1], blocker[0], blocker[2], out * 3.6)


    # ------------------------------------------------------------------ RViz
    def publish_markers(self, now, path, objs, blocker, out, v0):
        """/interrupt/markers (frame map).
          초록 굵은 화살표 = 예측에 쓰는 부드러운 헤딩/속도, 주황 가는 화살표 = 센서(트래커)가 준 원래 속도 방향
              (둘이 벌어져 있으면 그만큼 헤딩이 흔들린다는 뜻)
          하늘색 선 = 그 차의 예측 궤적(회전율 반영), 노랑 선 = 내 경로, 분홍 = 겹치는 지점/차
          글자 = id, 속도[km/h], 회전율[deg/s]
        """
        arr = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        arr.markers.append(clear)
        life = rospy.Duration(0.5)
        mid = [0]

        def base(ns, typ):
            m = Marker()
            m.header.frame_id = 'map'
            m.header.stamp = now
            m.ns, m.id, m.type, m.action = ns, mid[0], typ, Marker.ADD
            m.pose.orientation.w = 1.0
            m.lifetime = life
            mid[0] += 1
            return m

        # 내 경로 (앞 60m)
        m = base('ego_path', Marker.LINE_STRIP)
        m.scale.x = 0.25
        m.color = ColorRGBA(1.0, 0.9, 0.1, 0.9)
        s = 0.0
        while s <= min(path.length, 60.0):
            x, y, _ = path.at(s)
            m.points.append(Point(x, y, 0.3))
            s += 2.0
        arr.markers.append(m)

        for o in objs:
            speed = math.hypot(o.vx, o.vy)
            length = max(3.0, speed * 0.7)
            # 부드러운 헤딩 (초록)
            if speed > 0.3:
                a = base('heading_smooth', Marker.ARROW)
                a.scale.x, a.scale.y, a.scale.z = 0.35, 0.8, 0.8
                a.color = ColorRGBA(0.1, 0.9, 0.2, 0.95)
                th = math.atan2(o.vy, o.vx)
                a.points = [Point(o.x, o.y, 1.2),
                            Point(o.x + length * math.cos(th), o.y + length * math.sin(th), 1.2)]
                arr.markers.append(a)
            # 센서 원래 속도 방향 (주황, 가늘게)
            rs = math.hypot(o.raw_vx, o.raw_vy)
            if rs > 0.3:
                a = base('heading_raw', Marker.ARROW)
                a.scale.x, a.scale.y, a.scale.z = 0.12, 0.4, 0.4
                a.color = ColorRGBA(1.0, 0.55, 0.0, 0.9)
                th = math.atan2(o.raw_vy, o.raw_vx)
                a.points = [Point(o.x, o.y, 1.6),
                            Point(o.x + length * math.cos(th), o.y + length * math.sin(th), 1.6)]
                arr.markers.append(a)
            # 예측 궤적 (하늘색)
            tm = base('predicted', Marker.LINE_STRIP)
            tm.scale.x = 0.2
            tm.color = ColorRGBA(0.2, 0.8, 1.0, 0.9)
            k = 0.0
            while k <= self.p.horizon + 1e-6:
                px, py, _ = predict(o.x, o.y, o.vx, o.vy, o.omega, k)
                tm.points.append(Point(px, py, 0.5))
                k += self.p.dt
            arr.markers.append(tm)
            # 글자
            t = base('label', Marker.TEXT_VIEW_FACING)
            t.pose.position = Point(o.x, o.y, 3.0)
            t.scale.z = 1.0
            t.color = ColorRGBA(1.0, 1.0, 1.0, 1.0)
            t.text = 'id%s %.0fkm/h w=%+.1f' % (o.id, speed * 3.6, math.degrees(o.omega))
            arr.markers.append(t)

        # 겹침: 겹치는 시각의 상대 차 위치와 내 위치를 분홍으로
        if blocker is not None:
            bt, bid, bs = blocker
            for o in objs:
                if o.id != bid:
                    continue
                px, py, _ = predict(o.x, o.y, o.vx, o.vy, o.omega, bt)
                ex, ey, _ = path.at(bs)
                c = base('conflict', Marker.SPHERE)
                c.pose.position = Point(px, py, 1.0)
                c.scale.x = c.scale.y = c.scale.z = 2.0
                c.color = ColorRGBA(1.0, 0.2, 0.7, 0.8)
                arr.markers.append(c)
                e = base('conflict', Marker.SPHERE)
                e.pose.position = Point(ex, ey, 1.0)
                e.scale.x = e.scale.y = e.scale.z = 1.5
                e.color = ColorRGBA(1.0, 0.2, 0.7, 0.5)
                arr.markers.append(e)
                lt = base('conflict', Marker.TEXT_VIEW_FACING)
                lt.pose.position = Point(ex, ey, 4.0)
                lt.scale.z = 1.2
                lt.color = ColorRGBA(1.0, 0.4, 0.8, 1.0)
                lt.text = '%.1fs 뒤 겹침 -> %.0f km/h' % (bt, out * 3.6)
                arr.markers.append(lt)
        self.pub_markers.publish(arr)


    def publish_ped_markers(self, now, path, peds, blocker, ped_out):
        """보행자 표시 (/interrupt/markers 에 같이): 흰 화살표=칼만필터 속도, 반투명 원=위치 불확실성(2시그마), 선=내 경로까지의 최단
        거리(빨강=지금 속도를 제한 중), 글자=id, 속도(+-불확실성), 경로까지 옆 거리, 통로 진입까지 시간, 허용 속도."""
        arr = MarkerArray()
        life = rospy.Duration(0.5)
        mid = 1000
        for e in peds:
            x, y, vx, vy = e.x
            s_p, d_p, tx, ty = path.project(x, y)
            q = path.at(max(s_p, 0.0))
            blocking = blocker is not None and blocker[0] == e.id
            speed = math.hypot(vx, vy)
            sig_v = math.sqrt(max(e.P[2, 2], e.P[3, 3]))
            if speed > 0.3:
                a = Marker()
                a.header.frame_id, a.header.stamp = 'map', now
                a.ns, a.id, a.type, a.action = 'ped_heading', mid, Marker.ARROW, Marker.ADD
                mid += 1
                a.pose.orientation.w = 1.0
                a.scale.x, a.scale.y, a.scale.z = 0.25, 0.6, 0.6
                a.color = ColorRGBA(1.0, 1.0, 1.0, 0.95)
                th = math.atan2(vy, vx)
                a.points = [Point(x, y, 1.4), Point(x + max(2.0, speed * 1.2) * math.cos(th),
                                                   y + max(2.0, speed * 1.2) * math.sin(th), 1.4)]
                a.lifetime = life
                arr.markers.append(a)
            ci = Marker()
            ci.header.frame_id, ci.header.stamp = 'map', now
            ci.ns, ci.id, ci.type, ci.action = 'ped_sigma', mid, Marker.CYLINDER, Marker.ADD
            mid += 1
            ci.pose.position = Point(x, y, 0.05)
            ci.pose.orientation.w = 1.0
            ci.scale.x = ci.scale.y = max(0.6, 2.0 * self.pm.sig_k * e.pos_std)
            ci.scale.z = 0.05
            ci.color = ColorRGBA(1.0, 0.3, 0.3, 0.35) if blocking else ColorRGBA(0.6, 0.8, 1.0, 0.3)
            ci.lifetime = life
            arr.markers.append(ci)
            ln = Marker()
            ln.header.frame_id, ln.header.stamp = 'map', now
            ln.ns, ln.id, ln.type, ln.action = 'ped_to_path', mid, Marker.LINE_LIST, Marker.ADD
            mid += 1
            ln.pose.orientation.w = 1.0
            ln.scale.x = 0.12
            ln.color = ColorRGBA(1.0, 0.1, 0.1, 0.9) if blocking else ColorRGBA(0.7, 0.7, 0.7, 0.6)
            ln.points = [Point(x, y, 0.4), Point(q[0], q[1], 0.4)]
            ln.lifetime = life
            arr.markers.append(ln)
            tx_ = Marker()
            tx_.header.frame_id, tx_.header.stamp = 'map', now
            tx_.ns, tx_.id, tx_.type, tx_.action = 'ped_label', mid, Marker.TEXT_VIEW_FACING, Marker.ADD
            mid += 1
            tx_.pose.position = Point(x, y, 2.6)
            tx_.scale.z = 0.9
            tx_.color = ColorRGBA(1.0, 0.3, 0.3, 1.0) if blocking else ColorRGBA(1.0, 1.0, 1.0, 1.0)
            tx_.text = 'ped%s[%s] %.1f+-%.1fm/s d=%+.1fm' % (e.id, '+'.join(sorted(e.sources)) or '?', speed, sig_v, d_p)
            if blocking:
                tx_.text += ' [t_in=%.1fs -> %.0fkm/h]' % (blocker[2], ped_out * 3.6)
            tx_.lifetime = life
            arr.markers.append(tx_)
        if arr.markers:
            self.pub_markers.publish(arr)


def main():
    rospy.init_node('interrupt_limit')
    InterruptLimit()
    rospy.spin()


if __name__ == '__main__':
    main()
