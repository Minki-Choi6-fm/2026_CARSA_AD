#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_lattice : lattice_planner 회피 선택을 시뮬 없이 검증한다.

가짜 /local_path(직선), /ego_status, /odom, /Object_topic 을 쏘고 /lattice_path 를 받아
"기준경로에서 횡으로 얼마나 벗어난 경로를 골랐는가" 를 잰다. 시뮬레이터도
주행도 필요 없다. roscore 만 있으면 된다.

사용법
  roscore &
  rosrun autonomous_driving test_lattice.py
"""
import sys
import time
from math import atan2, cos, degrees, hypot, radians, sin

import rospy
from nav_msgs.msg import Path
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Float64
from morai_msgs.msg import EgoVehicleStatus, ObjectStatusList, ObjectStatus
from visualization_msgs.msg import MarkerArray

LANE_WIDTH = 3.51          # lattice_planner.cpp 와 같은 값

# 터널 구간 좌표 (map/lane_table.csv 의 zone=1 구간, 2026-09-13 확인).
# 터널은 s 1878.3 ~ 1996.8 m 이고 구간 마진은 zone::kZoneMargin = 25 m 다.
#   deep = 앞뒤 25m 가 전부 터널   -> 좌측 2.5m 까지 열린다
#   edge = 터널이지만 깊지 않다     -> 우측 금지는 걸리고 좌측은 kNudgeMax(2.0)
TUNNEL_DEEP = (-15.791, -513.071)   # s 1929.8
TUNNEL_EDGE = (23.686, -491.489)    # s 1884.8  (입구에서 6.5m)
TUNNEL_EXIT = (-68.685, -541.379)   # s 1989.8  (출구에서 7.0m)
OUTSIDE     = (70.404, -323.839)    # s 1699.8  일반 구간

# 터널 진행 방향. 이 방향으로 가짜 경로를 돌려놓아야 lane_table 최근접 검색이
# 성공해서 **도로 경계 게이트가 실제로 걸린다**(frame() 주석 참고).
TUNNEL_YAW = radians(-151.4)
PATH_LEN   = 140           # LOCAL_PATH_SIZE
STEP       = 0.6           # waypoint 간격 [m]


def frame(origin=(0.0, 0.0), yaw=0.0):
    """경로 프레임 <-> world 변환 한 쌍을 돌려준다.

    yaw 를 준 이유 (2026-09-14): 도로 경계 게이트는 후보가 지나갈 구간을
    lane_table 에서 최근접 검색으로 찾는데, 가짜 경로가 실제 전역경로에서
    3m 넘게 벗어나면 조회가 실패해 **게이트가 통째로 건너뛰어진다**. 그러면
    구간 규칙을 시험하려 해도 아무것도 안 걸린다. 실제 경로 방향으로 돌려놓으면
    가짜 직선이 실제 경로 위에 얹힌다 (터널은 118.5m 에 걸쳐 직선에서 0.69m 만
    벗어나므로 이 근사가 성립한다).
    """
    c, sn = cos(yaw), sin(yaw)

    def to_world(d, lat=0.0):
        return (origin[0] + c * d - sn * lat, origin[1] + sn * d + c * lat)

    def to_lat(x, y):
        return -sn * (x - origin[0]) + c * (y - origin[1])

    return to_world, to_lat


def straight_path(origin=(0.0, 0.0), yaw=0.0):
    """기준경로 직선. yaw=0 이면 +x 방향이라 횡오차를 y 로 바로 읽을 수 있다.

    origin 을 주면 그 좌표에서 시작한다. 정적장애물 미션 예외와 도로 경계
    게이트는 절대 좌표로 판정하므로, 그 근처로 경로를 옮겨야 게이트가 열린다.
    """
    to_world, _ = frame(origin, yaw)
    p = Path()
    p.header.frame_id = 'map'
    for i in range(PATH_LEN):
        ps = PoseStamped()
        ps.header.frame_id = 'map'
        ps.pose.position.x, ps.pose.position.y = to_world(i * STEP)
        ps.pose.orientation.w = 1.0
        p.poses.append(ps)
    return p


def ego(speed_kmh=20.0, y=0.0, origin=(0.0, 0.0), yaw=0.0):
    """y 는 기준경로에서의 횡오차. 좌측이 +, 우측이 - 다.

    ※ lattice_planner 는 2026-08-29 부터 위치를 /odom 에서 받는다. 이 함수는
      속도만 담당하고, 위치는 odom() 이 낸다. position 을 여기 남겨둔 건 다른
      소비자(behavior_fsm 등)와 형태를 맞추기 위해서다.
    """
    e = EgoVehicleStatus()
    to_world, _ = frame(origin, yaw)
    e.position.x, e.position.y = to_world(0.0, y)
    e.heading = 0.0
    e.velocity.x = speed_kmh        # 브릿지가 km/h 원본을 그대로 넘긴다
    return e


def odom(y=0.0, origin=(0.0, 0.0), yaw=0.0, path_yaw=0.0):
    """lattice_planner 가 위치를 여기서 받는다 (2026-08-29 전환).

    ego() 와 같은 자리를 가리켜야 한다 - 둘이 어긋나면 테스트가 재현하는 상황이
    실제와 달라진다.

    yaw [rad] 는 기준경로(+x 직선)에 대한 차의 헤딩이다. 2026-09-13 에 추가했다 -
    그전에는 쿼터니언이 항등으로 고정이라 헤딩이 늘 0 이었고, 그래서 경로 생성이
    차의 헤딩을 쓰는지 무시하는지를 이 테스트로는 가를 수 없었다.
    """
    o = Odometry()
    o.header.frame_id = 'odom'
    o.child_frame_id = 'base_link'
    to_world, _ = frame(origin, path_yaw)
    o.pose.pose.position.x, o.pose.pose.position.y = to_world(0.0, y)
    o.pose.pose.orientation.z = sin(yaw / 2.0)
    o.pose.pose.orientation.w = cos(yaw / 2.0)
    return o


def objects(items, pedestrians=(), yaw=0.0):
    """items/pedestrians = [(x, y, size)] -> ObjectStatusList

    size 는 한 변 길이다.

    yaw [rad] 는 물체의 방향이다. lattice 는 2026-09-03 부터 원 근사를 버리고
    **방향 있는 상자**로 판정하므로(guardrail 오차단 수정), 물체가 경로와
    나란하지 않으면 횡방향으로 차지하는 폭이 커진다. 한 변 1.0m 인 정사각형도
    경로와 28.6도 어긋나면 반폭이 0.5 -> 0.68m 가 된다.

    그래서 경로를 돌려서 시험할 때는 물체도 같이 돌려야 한다. 실제 도로 위
    장애물도 도로와 나란히 놓여 있다.
    """
    lst = ObjectStatusList()

    def make(x, y, size):
        o = ObjectStatus()
        o.position.x = x
        o.position.y = y
        o.size.x = size
        o.size.y = size
        o.heading = degrees(yaw)      # lattice 는 도 단위로 읽는다
        return o

    for x, y, size in items:
        lst.obstacle_list.append(make(x, y, size))
    for x, y, size in pedestrians:
        lst.pedestrian_list.append(make(x, y, size))
    return lst


class Harness:
    def __init__(self):
        self.got = None
        self._origin = (0.0, 0.0)
        self.pub_path = rospy.Publisher('/local_path', Path, queue_size=1)
        self.pub_ego  = rospy.Publisher('/ego_status', EgoVehicleStatus, queue_size=1)
        self.pub_odom = rospy.Publisher('/odom', Odometry, queue_size=1)
        self.pub_obj  = rospy.Publisher('/Object_topic', ObjectStatusList, queue_size=1)
        self.cands = None
        self._obs = []
        self.avoid = None
        rospy.Subscriber('/lattice_path', Path, self.cb)
        rospy.Subscriber('/lattice_candidates', MarkerArray, self.cand_cb)
        rospy.Subscriber('/speed_limit/avoid', Float64, self.avoid_cb)
        time.sleep(1.0)                     # 연결이 붙을 시간

    def cb(self, msg):
        self.got = msg

    def cand_cb(self, msg):
        self.cands = msg

    def avoid_cb(self, msg):
        self.avoid = msg.data

    def dump_candidates(self):
        """후보별 최종 offset 과 판정을 찍는다.

        lattice 가 /lattice_candidates 에 색으로 알려준다.
        초록=선택, 빨강=충돌, 회색=여유.
        """
        if not getattr(self, 'cands', None):
            print('    (후보 마커 없음)')
            return
        print('    후보   최종offset  판정')
        for m in self.cands.markers:
            if not m.points:
                continue
            off = max((p.y for p in m.points), key=abs)
            if m.color.g > 0.9 and m.color.r < 0.5:
                verdict = '선택'
            elif m.color.r > 0.9 and m.color.g < 0.5:
                verdict = '충돌'
            else:
                verdict = '여유'
            # 장애물이 놓인 x=15m 지점에서 실제로 얼마나 벌어져 있는지
            near = min(m.points, key=lambda q: abs(q.x - 15.0))
            # 마커 점들로부터 장애물까지의 실제 최소거리 (판정의 근거)
            dmin, dat = None, None
            for ox, oy, osz in (self._obs or []):
                thr = max(0.3, 0.5 * osz) + 0.95 + 0.5
                for q in m.points:
                    d = hypot(q.x - ox, q.y - oy)
                    if dmin is None or d < dmin:
                        dmin, dat = d, (q.x, q.y, thr)
            extra = ''
            if dmin is not None:
                extra = '  최소거리 %.3f (임계 %.3f, x=%.1f y=%+.3f)' % (
                    dmin, dat[2], dat[0], dat[1])
            print('    %2d   %+8.2f m   %s   (x=%.1f 에서 y=%+.3f)%s'
                  % (m.id, off, verdict, near.x, near.y, extra))

    def lateral_g(self, poses, v_kmh):
        """고른 경로의 최대 횡가속도를 G 로 환산한다.

        폴리라인의 곡률을 약 2m 간격 세 점의 외접원으로 잰다.
        (외접원 반지름 R = abc / (2*|외적|). abc/|외적| 로 쓰면 2R 이 나온다.)
        횡가속도 = v^2 / R.
        """
        pts = [(q.pose.position.x, q.pose.position.y) for q in poses]
        if len(pts) < 9:
            return 0.0
        v = v_kmh / 3.6
        worst = 0.0
        step = 4                      # 0.5m 간격 * 4 = 2m
        for i in range(step, len(pts) - step):
            (x1, y1), (x2, y2), (x3, y3) = pts[i-step], pts[i], pts[i+step]
            a = hypot(x2-x1, y2-y1); b = hypot(x3-x2, y3-y2); c = hypot(x3-x1, y3-y1)
            cr = abs((x2-x1)*(y3-y1) - (y2-y1)*(x3-x1))
            if cr < 1e-9 or a*b*c < 1e-12:
                continue
            R = a*b*c / (2*cr)
            worst = max(worst, v*v / R)
        return worst / 9.8

    def first_touch_x(self, poses):
        """고른 경로가 차선을 처음 밟는 x [m]. 끝까지 안 밟으면 None.

        차로 안 여유는 편도 (3.51 - 1.892)/2 = 0.809m 다. 경로의 횡변위가 이를
        넘는 지점부터 바퀴가 실선에 닿는다. 규정은 접촉 3초당 5초라 "얼마나
        비켜났나" 보다 "얼마나 오래 밟았나" 가 점수를 정한다.
        """
        LANE_EDGE = 0.809
        for p in poses:
            if abs(p.pose.position.y - self._origin[1]) > LANE_EDGE:
                return p.pose.position.x - self._origin[0]
        return None

    def _settle(self, origin, ego_y, speed, obs=(), yaw=0.0):
        """입력을 1.2초간 쏘고 마지막 /lattice_path 를 돌려준다.

        run_case 와 같은 이유로 마지막 것을 쓴다 - 30Hz 타이머라 첫 메시지는
        이전 입력으로 계산된 것일 수 있다.
        """
        path = straight_path(origin)
        e = ego(speed, ego_y, origin)
        od = odom(ego_y, origin, yaw=yaw)
        o = objects(list(obs))
        self._obs = list(obs)
        self._origin = origin
        self.got = None
        t0 = time.time()
        while time.time() - t0 < 1.2:
            self.pub_path.publish(path)
            self.pub_ego.publish(e)
            self.pub_odom.publish(od)
            self.pub_obj.publish(o)
            time.sleep(0.05)
        return self.got

    def merge_x(self, poses, origin, thr=0.02):
        """복귀 곡선이 기준경로에 합류하는 지점의 world x [m].

        기준경로가 y=origin[1] 직선이므로 횡변위가 thr 을 넘는 마지막 점을
        합류점으로 본다. 곡선이 없으면(기준경로 원본이 발행되면) None 이다.
        """
        last = None
        for p in poses:
            if abs(p.pose.position.y - origin[1]) > thr:
                last = p.pose.position.x
        return last

    def run_pin_case(self, name, ego_y=-2.3, speed=38.0, advance=3.0, tol=1.0):
        """복귀 곡선의 합류점이 도로 위에 못박혀 있는가.

        같은 횡오차를 유지한 채 차와 지역경로만 advance 만큼 앞으로 옮겨
        두 틱을 재현한다.

          도로에 고정 -> 합류점 world 좌표가 그대로 (drift ~ 0)
          차 기준     -> 합류점이 차를 따라 advance 만큼 도망감

        후자가 2026-08-19 에 복귀 곡선을 되돌린 이유다. 끝점이 도망가면
        pure_pursuit 이 보는 오차가 늘 0 에 가까워 영영 수렴하지 않는다.
        """
        a = self._settle((0.0, 0.0), ego_y, speed)
        ma = self.merge_x(a.poses, (0.0, 0.0)) if (a and a.poses) else None
        b = self._settle((advance, 0.0), ego_y, speed)
        mb = self.merge_x(b.poses, (advance, 0.0)) if (b and b.poses) else None

        if ma is None or mb is None:
            print('  %-30s 복귀 곡선 없음 (기준경로 원본 발행)  ** 미구현 **' % name)
            return False

        drift = mb - ma
        ok = abs(drift) <= tol
        print('  %-30s 합류점 %.1f -> %.1f m  이동 %+.2f m (<=%.1f)  %s'
              % (name, ma, mb, drift, tol, 'OK' if ok else '** 차를 따라감 **'))
        return ok

    def run_no_right_case(self, name, origin, obs, speed=20.0, yaw=0.0):
        """이 구간에서 **우측 후보가 하나도 생성되지 않는가.**

        터널은 편도 1차선이라 차로 밖이 벽이다. 그런데 도로 경계 게이트는
        |offset| <= road::kNudgeMax(2.0) 를 표도 안 보고 통과시키므로
        (코스의 75% 가 우측 차로 없음이라 그 우회가 없으면 아무 데서도 못 비켜간다),
        게이트로는 -1.0 / -2.0 을 막을 수 없다. 후보 자체를 안 만들어야 한다.

        /lattice_candidates 마커의 y 를 origin 기준으로 읽어 부호를 센다.
        """
        self.cands = None
        self.run_case('(내부) ' + name, obs, 0.0, origin=origin, speed=speed, yaw=yaw)
        if not getattr(self, 'cands', None):
            print('  %-30s 후보 마커 없음  ** 실패 **' % name)
            return False

        _, to_lat = frame(origin, yaw)
        offs = []
        for m in self.cands.markers:
            if not m.points:
                continue
            offs.append(max((to_lat(p.x, p.y) for p in m.points), key=abs))
        if not offs:
            print('  %-30s 후보 0개  ** 실패 **' % name)
            return False

        right = [o for o in offs if o < -0.05]
        ok = not right
        print('  %-30s 후보 %d개 [%s]  우측 %d개  %s'
              % (name, len(offs), ' '.join('%+.1f' % o for o in sorted(offs)),
                 len(right), 'OK' if ok else '** 벽 쪽 후보가 살아있다 **'))
        return ok

    def run_heading_case(self, name, ego_yaw_deg, ego_y=-2.3, speed=38.0, tol_deg=1.5):
        """복귀 곡선이 차의 실제 헤딩에서 출발하는가.

        2026-09-07 주행에서 나온 차선 밟기의 원인이 여기였다. 경로를 3차곡선으로
        만들면 계수가 4개뿐이라 양 끝 위치·기울기를 걸고 나면 자리가 없고,
        그래서 y'(0)=0 - **차의 헤딩을 무시하고 기준경로와 나란히 출발** - 이
        강제됐다. 차가 따라갈 수 없는 경로라 횡오차가 부호를 뒤집으며 커졌다
        (실측: 복귀 latch 242회, overshoot 경고 209회).

        5차는 계수가 6개라 시작 헤딩을 넣고도 양 끝 곡률을 0 으로 묶을 수 있다.
        이 테스트는 그 회귀를 막는다 - 3차로 되돌리면 측정값이 0도로 떨어진다.

        차를 기준경로에서 ego_y 만큼 띄우고 헤딩만 ego_yaw_deg 로 틀어놓은 뒤,
        발행된 경로의 **처음 두 점이 이루는 각**을 잰다.
        """
        got = self._settle((0.0, 0.0), ego_y, speed, yaw=radians(ego_yaw_deg))
        if not got or len(got.poses) < 2:
            print('  %-30s 경로 없음  ** 실패 **' % name)
            return False

        a, b = got.poses[0].pose.position, got.poses[1].pose.position
        start_deg = degrees(atan2(b.y - a.y, b.x - a.x))
        err = abs(start_deg - ego_yaw_deg)
        ok = err <= tol_deg
        print('  %-30s 시작각 %+.2f도  기대 %+.2f도 (오차 %.2f<=%.1f)  %s'
              % (name, start_deg, ego_yaw_deg, err, tol_deg,
                 'OK' if ok else '** 헤딩 무시됨(3차로 되돌아갔나) **'))
        return ok

    def run_mission_return_case(self, name, mobs, origin_before, origin_after,
                                speed=38.0, ego_y=-2.3, lo=14.0, hi=20.0):
        """미션 회피 직후의 복귀가 나갈 때와 같은 0.5G 예산을 쓰는가.

        먼저 미션 장애물을 놓고 한 번 돌려 lattice 를 "미션 회피 중" 상태로 만든 뒤,
        장애물을 치우고 차를 옆에 띄운 채 복귀 곡선을 받는다.

        예산만 다르면 전이 길이가 L = v*sqrt(6|d|/a) 로 갈린다. 38km/h, 2.3m 에서
          0.3G -> 22.9 m,   0.5G -> 17.7 m
        이 차이를 직접 잰다. 0.3G 로 계산되면 20m 를 넘어 실패한다.
        """
        self._settle(origin_before, ego_y, speed, obs=[mobs])   # 미션 회피 상태로
        got = self._settle(origin_after, ego_y, speed)          # 장애물 없음 -> 복귀
        m = self.merge_x(got.poses, origin_after) if (got and got.poses) else None
        if m is None:
            print('  %-30s 복귀 곡선 없음  ** 실패 **' % name)
            return False
        span = m - origin_after[0]
        ok = lo <= span <= hi
        print('  %-30s 전이 길이 %.1f m  기대 %.0f~%.0f m  %s'
              % (name, span, lo, hi, 'OK' if ok else '** 0.3G 로 계산된 듯 **'))
        return ok

    def run_case(self, name, obs, expect, tol=0.25, peds=(), speed=20.0, max_g=None,
                 touch_x_min=None, ego_y=0.0, origin=(0.0, 0.0), expect_avoid_kmh=None,
                 yaw=0.0):
        """obs 를 놓고 lattice 가 고른 경로의 최대 횡변위를 잰다.

        touch_x_min 을 주면 "차선을 이보다 앞에서 밟지 않는다" 까지 함께 본다.
        ego_y 를 주면 차를 경로에서 옆으로 띄운 채 시작한다(복귀 검증용).
        """
        path = straight_path(origin, yaw)
        e = ego(speed, ego_y, origin, yaw)
        # 차가 경로와 나란히 놓이도록 헤딩도 경로 방향으로 준다.
        od = odom(ego_y, origin, yaw=yaw, path_yaw=yaw)
        o = objects(obs, peds, yaw)
        self._obs = list(obs)
        self._origin = origin
        self.got = None

        # 입력을 충분히 쏜 뒤 "마지막" 결과를 쓴다.
        #   lattice 는 30Hz 타이머로 돌기 때문에, 새 장애물을 쏜 직후 도착하는
        #   첫 /lattice_path 는 이전 케이스 입력으로 계산된 것일 수 있다.
        #   첫 메시지를 그대로 믿으면 케이스가 서로 오염된다.
        t0 = time.time()
        while time.time() - t0 < 1.2:
            self.pub_path.publish(path)
            self.pub_ego.publish(e)
            self.pub_odom.publish(od)
            self.pub_obj.publish(o)
            time.sleep(0.05)

        if self.got is None or not self.got.poses:
            print('  %-34s 결과 없음 (lattice_planner 가 떠 있나?)' % name)
            return False

        # 경로 프레임으로 투영해 횡변위를 읽는다. 부호도 같이 본다.
        _, to_lat = frame(origin, yaw)
        ys = [to_lat(p.pose.position.x, p.pose.position.y) for p in self.got.poses]
        far = max(ys, key=abs)
        ok = abs(abs(far) - abs(expect)) <= tol and (expect == 0 or far * expect > 0)
        gtxt = ''
        if max_g is not None:
            g = self.lateral_g(self.got.poses, speed)
            gtxt = '  횡가속 %.2fG(<=%.2f)' % (g, max_g)
            if g > max_g:
                ok = False
        if expect_avoid_kmh is not None:
            # expect_avoid_kmh = 'inf' 이면 "제한 없음(1e6)" 을 기대한다는 뜻이다.
            got_kmh = None if self.avoid is None else self.avoid * 3.6
            shown = '없음' if got_kmh is None else (
                '무제한' if got_kmh > 999 else '%.1f km/h' % got_kmh)
            want = '무제한' if expect_avoid_kmh == 'inf' else '%.1f km/h' % expect_avoid_kmh
            gtxt += '  avoid=%s(기대 %s)' % (shown, want)
            if got_kmh is None:
                ok = False
            elif expect_avoid_kmh == 'inf':
                ok = ok and got_kmh > 999
            else:
                ok = ok and got_kmh <= 999 and abs(got_kmh - expect_avoid_kmh) <= 2.0
        if touch_x_min is not None:
            tx = self.first_touch_x(self.got.poses)
            gtxt += '  차선접촉 x=%s(>=%.1f)' % (
                '%.1f' % tx if tx is not None else '없음', touch_x_min)
            if tx is not None and tx < touch_x_min:
                ok = False
        print('  %-30s 선택 %+6.2f m  기대 %+6.2f m  %s%s'
              % (name, far, expect, 'OK' if ok else '** 불일치 **', gtxt))
        if not ok:
            self.dump_candidates()
        return ok


def main():
    rospy.init_node('test_lattice', anonymous=True)
    h = Harness()

    print('')
    print('lattice 후보 선택 검증 (LANE_WIDTH=%.2f)' % LANE_WIDTH)
    print('  충돌 판정 임계 = 장애물반경 + CAR_HALF_WIDTH(0.95) + SAFE_MARGIN(0.5)')
    print('')

    results = []

    # 장애물 없음 -> 기준경로 그대로
    results.append(h.run_case('장애물 없음', [], 0.0))

    # 작은 상자(r=0.5, 임계 1.95m).
    #   후보는 S자라 장애물 위치(x=15m)에서는 아직 최종 offset 에 도달하지 않는다.
    #   20km/h 에서 전이 길이 xf=24m 이므로 x=15 에서의 실제 횡변위는 offset*0.684 다.
    #     -2.0 -> 1.37m (임계 미달, 충돌)   -3.0 -> 2.05m (통과)
    #   그래서 충돌을 면하는 가장 작은 회피는 -3.0 이다.
    results.append(h.run_case('작은 상자 r=0.5 -> 최소 회피', [(15.0, 0.0, 1.0)], -2.0,
                              max_g=0.35))

    # 큰 상자(r=1.0, 임계 2.45m) -> 어떤 후보도 못 피한다.
    #   최대 후보 -3.51 조차 x=14.5 에서 최소거리가 2.35m 로 임계에 못 미친다.
    #   전부 막히면 가장 싼 후보(제자리)를 내보내고 경고를 띄운다. 실제 정지는
    #   behavior/ACC 몫이다. 즉 이 상황은 lattice 가 아니라 종방향이 풀어야 한다.
    results.append(h.run_case('큰 상자 r=1.0 -> 최소 회피', [(15.0, 0.0, 2.0)], -3.0,
                              max_g=0.35))

    # 우측이 전부 막히면 마지막 수단으로 좌측(중앙선 너머)을 쓴다.
    #   피할 수 있는 크기(r=0.5)여야 의미가 있다. 경로 위 상자 하나로 0/-1/-2 를
    #   막고, 우측 -2.0m 지점의 상자로 -3.0/-3.51 까지 막는다. 남는 것은 +3.51 뿐.
    results.append(h.run_case('우측 전부 막힘 -> 좌측 최후수단',
                              [(15.0, 0.0, 1.0), (15.0, -2.0, 1.0)], +LANE_WIDTH))

    # 보행자는 회피 대상이 아니다. 경로 한복판에 있어도 꺾지 않는다(정지는 FSM 몫).
    results.append(h.run_case('보행자 경로 위 -> 꺾지 않음', [], 0.0,
                              peds=[(15.0, 0.0, 1.0)]))

    # --- 전이 길이가 속도 비례인지 ---
    #
    # 예전에는 하한 20점(약 24m) 이 50km/h 이하를 전부 덮어써서 저속에서 너무
    # 느긋했다. 15m 앞 큰 상자(r=1.0, 임계 2.45m)에 닿았을 때 2.40m 밖에 못
    # 비켜나 전부 막힘 처리됐다. 시간 기준(2.68초)으로 바꾸면 20km/h 에서
    # 전이 길이가 14.9m 라 같은 상자를 피할 수 있어야 한다.
    #   -3.0 으로 이미 3.00m 가 확보되므로(임계 2.45m) 그보다 큰 회피는 불필요하다.
    results.append(h.run_case('저속 20km/h 큰 상자 -> 회피 가능',
                              [(15.0, 0.0, 2.0)], -3.0, speed=20.0, max_g=0.35))

    # 고속에서는 반대로 전이 길이가 길어져 횡가속도가 한계 안에 들어와야 한다.
    # 예전에는 26m 로 짧아 0.72G 를 요구했다(우리 한계 0.3G 의 2.4배).
    results.append(h.run_case('고속 55km/h 큰 상자 -> 0.3G 이내',
                              [(35.0, 0.0, 2.0)], -3.0, speed=55.0, max_g=0.35))

    # 트리거는 되지만 후보 범위 밖에 있는 장애물.
    #   objectOnPath() 는 local_path 전체(140점, 약 84m)를 훑는데, 후보 경로는
    #   속도로 정해지는 end_idx(20km/h 에서 약 24m) + tail 12점까지만 뻗는다.
    #   그래서 60m 앞 장애물은 트리거는 시키지만 어떤 후보와도 충돌하지 않는다.
    #   예전에는 0 후보가 없어서, 이럴 때도 가장 싼 +-1.0 을 골라 60m 나 앞의
    #   장애물 때문에 즉시 차선을 침범했다. 지금은 0 이 가장 싸므로 제자리를 지킨다.
    results.append(h.run_case('60m 앞 장애물 (후보 범위 밖)', [(60.0, 0.0, 2.0)], 0.0))

    # --- 기동을 늦게 시작하는가 (2026-08-19) ---
    #
    # 예전에는 후보 곡선이 항상 차 바로 앞(x=0)에서 시작했다. 후보 0 이 막히는
    # 순간 곧바로 옆으로 나가기 시작하는데, 55km/h 에서 그 순간은 장애물 약 47m
    # 앞이고 -2.0m 회피에 실제로 필요한 길이는 30.9m 뿐이다. 남는 16m 를 차선
    # 밟은 채로 흘려보내고 있었다.
    #
    # 지금은 "장애물 5m 앞에서 기동이 끝나도록" 역산해 시작을 미룬다.
    #   45m 앞 작은 상자(r=0.5, 임계 1.95m) -> -2.0m 로 통과 (2.0 > 1.95)
    #   전이 30.9m, 시작 x≈7.8m  ->  차선 접촉은 x≈21m 부터
    #   예전에는 전이 40.9m 를 x=0 부터 써서 접촉이 x≈17.9m 에서 시작됐다.
    #
    # 앞의 케이스들은 장애물이 15~35m 로 가까워 시작점이 0 으로 잘린다. 지연
    # 경로를 실제로 타는 것은 이 케이스뿐이라, 이걸 빼면 회귀가 안 잡힌다.
    results.append(h.run_case('45m 앞 상자 -> 늦게 시작', [(45.0, 0.0, 1.0)], -2.0,
                              speed=55.0, max_g=0.35, touch_x_min=19.0))

    # 경로에서 충분히 비껴 있어 트리거조차 안 되는 장애물 -> 기준경로 그대로.
    #   임계 = 0.3 + 0.95 + 0.5 = 1.75m 이고 장애물은 2.6m 떨어져 있다.
    results.append(h.run_case('경로 옆 2.6m 장애물 (트리거 안 됨)', [(15.0, 2.6, 0.6)], 0.0))

    # --- 회피가 끝난 뒤: 기준경로를 그대로 낸다 (2026-08-19) ---
    #
    # 장애물이 판정에서 빠지는 순간을 재현한다. 차는 아직 우측 2.3m 에 나가 있고
    # 장애물은 없는 상태다. 이때 발행되는 것은 기준경로 그대로여야 한다(횡변위 0).
    #
    # ⚠️ 여기에 "복귀 곡선"(차의 현재 위치에서 시작해 기준경로로 수렴하는 경로)을
    # 넣어봤다가 되돌렸다. 실차에서 차선 이탈이 31m/8.6초 -> 103m/12.9초 로
    # 크게 나빠졌다. 복귀 곡선의 끝점이 "차에서 L 앞" 이라 차를 따라 도망갔고,
    # pure_pursuit 이 보는 오차가 늘 0 에 가까워 되돌아오질 않았다.
    # 다시 시도한다면 끝점을 도로 위 한 지점에 고정해야 한다(lattice_planner.cpp
    # run() 주석 참고). 이 케이스는 그 회귀를 막는다.
    # 2026-08-21: 기대값을 0.0 -> -2.3 으로 바꿨다.
    #
    # 위 가드는 "복귀 곡선을 내지 마라" 였다. 되돌린 복귀 곡선이 끝점 도망 버그를
    # 갖고 있었기 때문이다. 이제 끝점을 도로에 못박아 다시 넣었으므로, 이 자리에서
    # 나와야 하는 것은 기준경로 원본이 아니라 **차의 현재 위치에서 시작하는
    # 복귀 곡선**이다. 그래서 최대 횡변위가 차의 횡오차(-2.3m)와 같아야 한다.
    #
    # 원래 가드가 막으려던 회귀(끝점이 차를 따라가 영영 수렴하지 않음)는 아래
    # run_pin_case 가 직접 잡는다. 그쪽이 근본 원인을 재는 더 정확한 테스트다.
    results.append(h.run_case('회피 직후 -> 복귀 곡선 시작', [], -2.3, ego_y=-2.3, speed=38.0))

    # --- 복귀 곡선의 끝점 고정 (진행중) ---
    #
    # 2026-08-21 실측(lap_gate3.csv): 회피 직후 pure_pursuit 이 과보정해 반대쪽으로
    # 1.21m 넘어갔다. 차로 여유 0.809m 를 7.5m / 1.29초 동안 넘겼고, 방향이
    # 중앙선 쪽이다. 위 주석의 "0.2~0.5m 진동" 가정이 38km/h 복귀에서 깨졌다.
    #
    # 처방은 위에 적어둔 그대로다 - 복귀 곡선을 다시 넣되 **끝점을 도로 위에
    # 못박는다**. 이 케이스가 그 조건을 직접 잰다. 지금은 복귀 곡선 자체가 없어
    # 실패하는 것이 정상이다.
    results.append(h.run_pin_case('복귀 곡선 끝점 고정', ego_y=-2.3, speed=38.0))

    # --- 경로가 차의 실제 헤딩에서 출발하는가 (2026-09-13, 5차 다항식) ---
    #
    # 차를 우측 2.3m 에 띄운 채 헤딩만 좌/우로 틀어 두 방향 다 본다. 한 방향만
    # 보면 부호를 뒤집어 놓아도 통과할 수 있다.
    results.append(h.run_heading_case('복귀 곡선 시작 헤딩 (좌 +8도)',  8.0))
    results.append(h.run_heading_case('복귀 곡선 시작 헤딩 (우 -6도)', -6.0))

    # --- 터널 구간 (2026-09-14) ---
    #
    # 터널은 편도 1차선이라 **좌우가 뒤집힌 구간**이다. 평소에는 왼쪽이 황색
    # 중앙선이고 오른쪽이 2차로라 회피가 오른쪽으로 가는데, 터널은 오른쪽이 벽이고
    # 중앙선을 넘는 것이 유일한 회피 방향이다(터널 안에서만 허용되는 미션 규칙).
    #
    # 구간은 MGeo road_type=2 에서 온다 -> map/lane_table.csv 의 zone 열.
    def ahead(origin, yaw, d, size):
        to_world, _ = frame(origin, yaw)
        x, y = to_world(d)
        return [(x, y, size)]

    # 벽 쪽 후보가 생성 자체가 안 되는가. 게이트로는 못 막는 것이라 제일 중요하다.
    results.append(h.run_no_right_case(
        '터널: 우측 후보 없음', TUNNEL_DEEP,
        ahead(TUNNEL_DEEP, TUNNEL_YAW, 15.0, 1.0), yaw=TUNNEL_YAW))

    # 작은 상자(반경 0.5) -> 필요 0.5+0.95+0.5 = 1.95m -> +2.0 이면 된다
    results.append(h.run_case('터널: 작은 상자 -> 좌측 +2.0',
                              ahead(TUNNEL_DEEP, TUNNEL_YAW, 15.0, 1.0),
                              2.0, origin=TUNNEL_DEEP, yaw=TUNNEL_YAW))

    # 큰 상자(반경 0.8) -> 필요 0.8+0.95+0.5 = 2.25m -> +2.0 으로는 모자라고
    # kNudgeMax(2.0)를 넘는 +2.5 가 필요하다. 구간이 상한을 올려줘야 나온다.
    results.append(h.run_case('터널 깊은 곳: 큰 상자 -> 좌측 +2.5',
                              ahead(TUNNEL_DEEP, TUNNEL_YAW, 15.0, 1.6),
                              2.5, origin=TUNNEL_DEEP, yaw=TUNNEL_YAW))

    # ⚠️ 구간 마진의 대가. 입구/출구 25m 안에서는 "깊다" 가 아니라 좌측 상한이
    # kNudgeMax(2.0) 로 남는다. 큰 상자를 못 피하고 0 을 낸다(= 종방향으로 푼다).
    # 의도된 동작이다 - 마진은 터널 안 GPS 드리프트 예산(20m)이고, 드리프트를
    # 실측해 마진을 줄이면 이 사각지대도 같이 줄어든다.
    #
    # ⚠️ 이 케이스는 **도로 경계 게이트가 실제로 걸려야** 성립한다. 가짜 경로를
    # TUNNEL_YAW 로 돌려놓지 않으면 lane_table 조회가 실패해 게이트가 건너뛰어지고
    # +2.5 가 그냥 통과한다 (2026-09-14 에 실제로 이 함정에 빠졌다).
    results.append(h.run_case('터널 입구(깊지 않음): 큰 상자 -> 못 피하고 0',
                              ahead(TUNNEL_EDGE, TUNNEL_YAW, 15.0, 1.6),
                              0.0, origin=TUNNEL_EDGE, yaw=TUNNEL_YAW))

    # 출구 근처도 같은 이유로 깊지 않다 - 중앙선이 터널 밖으로 새면 안 된다
    results.append(h.run_no_right_case(
        '터널 출구 근처: 우측 후보 없음', TUNNEL_EXIT,
        ahead(TUNNEL_EXIT, TUNNEL_YAW, 15.0, 1.0), yaw=TUNNEL_YAW))

    # 터널 밖에서는 기존 동작 그대로 - 우측으로 피한다 (터널 세트 누출 방지)
    results.append(h.run_case('터널 밖: 기존대로 우측 -2.0',
                              [(OUTSIDE[0] + 15.0, OUTSIDE[1], 1.0)],
                              -2.0, origin=OUTSIDE))

    # 터널에서는 장애물이 없어도 속도 상한이 걸린다 (zone::kTunnelSpeed)
    results.append(h.run_case('터널: 장애물 없어도 10km/h 상한',
                              [], 0.0, origin=TUNNEL_DEEP, yaw=TUNNEL_YAW,
                              expect_avoid_kmh=10.0))

    # 미션 회피 직후의 복귀는 나갈 때와 같은 0.5G 를 쓴다 (2026-08-21).
    #
    # 나갈 때 0.5G 를 허용해놓고 돌아올 때만 0.3G 로 묶으면 차선 밖에 있는 시간만
    # 길어진다. 복귀가 차선 밖에 머무는 시간은 0.62*sqrt(6D/a) 로 속도와 무관하고
    # 예산에만 달렸다. 실측(lap_return1.csv) 여유 초과 3.54초, 벌점 경계 3.0초.
    #
    # 이 케이스는 MOBS 정의 뒤로 옮겨야 해서 여기가 아니라 아래에 있다.

    # --- 정적장애물 미션 전용 예외 (2026-08-19) ---
    #
    # 장애물 좌표가 시나리오의 그 정적장애물(-60.610, -142.178)일 때만
    # "감속 요청 + 횡가속 0.5G 완화" 가 켜진다. 고주로 등 다른 구간에서 같은
    # 처리를 하면 고속 주행 중 24km/h 상한이 걸려 훨씬 위험하기 때문이다.
    MX, MY = -60.610, -142.178
    MOBS = (MX, MY, 3.0)          # size 3.0 -> 반경 1.5, 임계 2.95m

    # 일반 장애물에는 제한을 걸지 않는다. 이 케이스가 고주로 안전장치다.
    results.append(h.run_case('일반 장애물 -> 감속 요청 없음', [(15.0, 0.0, 2.0)], -3.0,
                              expect_avoid_kmh='inf'))

    # 미션 장애물이 45m 앞 - 아직 멀어서 상한이 느슨하다.
    #   d = 45.0 - 13.0(span) = 32m -> sqrt(6.78^2 + 2*2*32) = 13.2 m/s
    results.append(h.run_case('미션 장애물 45m -> 완만한 상한', [MOBS], -3.0,
                              speed=50.0, origin=(MX - 45.0, MY),
                              expect_avoid_kmh=47.5))

    # 미션 장애물이 13m 앞 - 기동 시작점에 닿았으므로 하한값이 나온다.
    #   span 13m 안에 3.0m 를 0.5G 로 옮길 수 있는 속도 = sqrt(4.9*13^2/(6*3.0))
    results.append(h.run_case('미션 장애물 13m -> 24.4km/h 하한', [MOBS], -3.0,
                              speed=25.0, origin=(MX - 13.0, MY),
                              expect_avoid_kmh=24.4))

    results.append(h.run_mission_return_case('미션 복귀 -> 0.5G 예산', MOBS,
                                             origin_before=(MX - 13.0, MY),
                                             origin_after=(MX + 10.0, MY)))

    print('')
    ok = all(results)
    print('%s  (%d/%d)' % ('PASS' if ok else 'FAIL', sum(results), len(results)))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
