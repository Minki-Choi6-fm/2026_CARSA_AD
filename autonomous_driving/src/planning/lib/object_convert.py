# -*- coding: utf-8 -*-
"""팀 perception 의 RecognizedObjectArray 를 planning 의 ObjectStatusList 로 옮긴다.

rospy 를 쓰지 않는 순수 함수다. 시뮬레이터도 ROS 마스터도 없이 테스트할 수 있어야
대회 당일 회귀를 빨리 잡을 수 있다 (acc_core.hpp 를 gtest 로 분리해 둔 것과 같은 이유).

단위가 두 군데 다르다 - 여기서 맞춰주지 않으면 조용히 틀린다:
  velocity  팀은 m/s, /Object_topic 소비자는 km/h (acc_planner.cpp 의 speedKmhToMps)
  방향      팀 yaw 는 라디안, ObjectStatus.heading 은 도

타입도 하나 다르다:
  RecognizedObject.center 는 geometry_msgs/Point,
  ObjectStatus.position   은 geometry_msgs/Vector3.
  필드 이름이 같아서 통째로 대입하고 싶어지지만 다른 타입이라 직렬화가 깨진다.
  x/y/z 를 하나씩 옮긴다.
"""
import math

from morai_msgs.msg import ObjectStatus, ObjectStatusList

MPS_TO_KMH = 3.6

# Planning 스펙 (object_fusion_node.py 의 CLASS_NAME_TO_TYPE 과 같은 정의)
TYPE_PEDESTRIAN = 0
TYPE_NPC = 1
TYPE_STATIC_OBSTACLE = 2

# ObjectStatusList.msg 주석: "Details of the 20 closest objects".
MAX_OBJECTS = 20

# 움직이는 차의 방향은 라이다 박스 방향이 아니라 속도 벡터 방향을 쓴다 (2026-10-01).
# 박스 방향(L-shape 피팅)은 프레임마다 흔들리고 앞뒤(180도)도 헷갈려서, 고속도로 옆 차로 차의
# 상자가 고무줄처럼 돌며 우리 경로를 간섭했다. 속도는 칼만필터를 거쳐 매끈하다.
HEADING_FROM_VELOCITY_MIN = 1.0   # [m/s] 이보다 느리면 박스 방향 그대로
HEADING_FROM_VELOCITY_FULL = 2.0  # [m/s] 이 이상이면 속도 방향만 쓴다 (사이는 섞는다)


def fused_heading(yaw, vx, vy):
    """박스 방향 yaw[rad] 와 속도 (vx,vy)[m/s] 로 만든 방향 [rad]."""
    speed = math.hypot(vx, vy)
    if speed <= HEADING_FROM_VELOCITY_MIN:
        return yaw
    vh = math.atan2(vy, vx)
    w = min(1.0, (speed - HEADING_FROM_VELOCITY_MIN) /
            (HEADING_FROM_VELOCITY_FULL - HEADING_FROM_VELOCITY_MIN))
    if math.cos(yaw - vh) < 0.0:
        yaw += math.pi        # 박스 방향은 앞뒤 구분이 불확실하다 - 속도 쪽으로 맞춘다
    return math.atan2(w * math.sin(vh) + (1.0 - w) * math.sin(yaw),
                      w * math.cos(vh) + (1.0 - w) * math.cos(yaw))

# 정적장애물로 인정할 최대 크기 [m].
#
# 값 출처: 팀 tracking_node.py 의 MAX_PLAUSIBLE_LENGTH_M / MAX_PLAUSIBLE_WIDTH_M.
# 같은 값을 쓰는 이유는 두 경로가 같은 기준으로 판단해야 하기 때문이다 - 트래킹을
# 타는 차/사람은 거기서 걸러지는데 정적물만 안 걸러지면, 같은 클러스터가 어느
# 목록으로 오느냐에 따라 살거나 죽는다.
#
# 왜 필요한가 (2026-09-03 실측, logs/percep5)
#   DBSCAN 이 가드레일·터널벽을 통째로 한 덩어리로 묶는다. 정적물 검출 63,248건의
#   긴 변 길이가 90% 11.28m, 99% 50.52m, 최대 67.09m 였다(num_points 최대 8,474).
#
#   그러면 회전 상자 판정으로도 못 막는다:
#     16.50 x 2.11 물체가 6도 기울면 횡반폭 = |sin6|*8.25 + |cos6|*1.055 = 1.91
#     경로에서 1.50m 떨어져 있어도 1.50 - 1.91 < 0.95 -> ACC 통로 안 -> 앞차 -> 정지
#     기울기가 0 이어도 폭 2.11 의 절반(1.055)만으로 1.50 - 1.055 = 0.445 < 0.95 다.
#   실제로 경로 773m / 791m / 887m / 1534m 에서 이 덩어리들 때문에 차가 섰다.
#
# 왜 버려도 되는가
#   6.5m 를 넘는 덩어리는 이 코스에서 "피해 가거나 뒤를 따라갈 개별 물체" 가 아니다.
#   가드레일·벽·방음벽 같은 구조물이다. 도로 경계는 이제 지도로 안다
#   (road_core.hpp + map/lane_table.csv) - 인지가 벽을 알려줄 필요가 없다.
#
# ⚠️ 최소 크기는 여기서 걸르지 않는다. 라바콘(폭 0.4m 급)이 같이 사라진다.
#    작은 오탐 문제는 num_points 를 본 뒤에 따로 정한다.
MAX_STATIC_LENGTH_M = 6.5
MAX_STATIC_WIDTH_M = 2.8


def is_plausible_static(obj):
    """정적장애물로 인정할 크기인가.

    size 규약: x=length(주축), y=width(부축). 인지가 축을 바꿔 줄 때가 있어
    max/min 으로 정규화해서 본다.
    """
    long_side = max(obj.size.x, obj.size.y)
    short_side = min(obj.size.x, obj.size.y)
    return long_side <= MAX_STATIC_LENGTH_M and short_side <= MAX_STATIC_WIDTH_M


def merge_sources(tracked_objs, static_objs, static_key=None):
    tracked = sorted(
        tracked_objs,
        key=lambda o: o.distance
    )[:MAX_OBJECTS]

    # Planning 이전 단계에서는 정적 객체를 삭제하지 않는다.
    static_all = list(static_objs)

    remaining = max(MAX_OBJECTS - len(tracked), 0)

    # static_key 가 있으면 그 키로 정렬한다(기본은 센서 거리순). 터널에서는 벽 클러스터가 수십 개라 거리순 20개에 들면
    # 40 m 앞 경로 위 물체가 밀려난다 - 호출자가 "경로 위 우선" 키를 준다(object_topic_adapter).
    nearest_static = sorted(
        static_all,
        key=static_key if static_key is not None else (lambda o: o.distance)
    )[:remaining]

    return tracked + nearest_static

def to_object_status_list(tracked, stamp, static_objs=None, static_key=None):
    """RecognizedObjectArray -> ObjectStatusList.

    tracked      : /perception/tracked_objects (차/사람). None 이면 없는 것으로 본다.
    static_objs  : /perception/recognized_objects_global 에서 고른 type=2 목록.
                   None 이면 정적장애물 없이 나간다(예전 동작과 같다).
    stamp 가 None 이면 header.stamp 를 건드리지 않는다(테스트용).
    """
    out = ObjectStatusList()
    if stamp is not None:
        out.header.stamp = stamp
    # planning 의 전역경로와 같은 프레임. 팀 노드는 'odom' 으로 채워 보내지만
    # map 과 odom 은 항등 변환으로 이어져 있어 값은 같다(localization.launch 참고).
    out.header.frame_id = 'map'

    merged = merge_sources(
        list(tracked.objects) if tracked is not None else [],
        list(static_objs) if static_objs else [],
        static_key)

    for obj in merged:
        if obj.type not in (TYPE_PEDESTRIAN, TYPE_NPC, TYPE_STATIC_OBSTACLE):
            continue                      # -1 = 자차. 버린다.

        st = ObjectStatus()
        st.unique_id = obj.unique_id
        st.type = obj.type
        st.name = obj.class_name

        st.position.x = obj.center.x      # Point -> Vector3, 통째 대입 금지
        st.position.y = obj.center.y
        st.position.z = obj.center.z

        st.size.x = obj.size.x
        st.size.y = obj.size.y
        st.size.z = obj.size.z

        yaw = obj.yaw
        if obj.type == TYPE_NPC:
            yaw = fused_heading(yaw, obj.velocity.x, obj.velocity.y)
        st.heading = math.degrees(yaw)

        st.velocity.x = obj.velocity.x * MPS_TO_KMH
        st.velocity.y = obj.velocity.y * MPS_TO_KMH
        st.velocity.z = obj.velocity.z * MPS_TO_KMH

        if obj.type == TYPE_PEDESTRIAN:
            out.pedestrian_list.append(st)
        elif obj.type == TYPE_NPC:
            out.npc_list.append(st)
        else:
            out.obstacle_list.append(st)

    out.num_of_pedestrian = len(out.pedestrian_list)
    out.num_of_npcs = len(out.npc_list)
    out.num_of_obstacle = len(out.obstacle_list)
    return out


def empty_object_status_list(stamp):
    """인지가 끊겼을 때 낼 빈 목록. '장애물 없음' 은 정상 상태다."""
    out = ObjectStatusList()
    if stamp is not None:
        out.header.stamp = stamp
    out.header.frame_id = 'map'
    return out

def _wrap_deg(a):
    while a >= 180.0:
        a -= 360.0
    while a < -180.0:
        a += 360.0
    return a


def to_local(global_list, ego_x, ego_y, ego_yaw):
    """전역(map) ObjectStatusList 를 차(base_link) 기준 로컬 목록으로 바꾼다.

    왜 (2026-10-02): 터널(GPS 음영)에서는 장애물을 전역으로 옮긴 위치(EKF tf)와 플래너가 쓰는 /odom 위치가
    서로 다른 추정이라 어긋난다. 로컬 좌표면 "내 앞 x m, 내 왼쪽 y m" 를 위치추정 오차와 무관하게 쓸 수 있다.

    좌표: 차 원점, +x 앞, +y 왼쪽 (ROS base_link 규약). ego_yaw 는 전역 기준 차의 방향[rad].
      position  : 전역 위치를 차 기준으로 회전/이동.  z 는 그대로(지면 기준 높이로 취급).
      heading   : 전역 heading[deg] - ego_yaw[deg], [-180,180) 로 정규화.
      velocity  : 전역 속도 벡터(대지속도, km/h)를 차 축으로 회전한다. 상대속도가 아니다
                  (차 자신의 속도를 빼지 않는다).
      acceleration: 속도와 같은 회전.
      size      : 그대로.
    입력은 건드리지 않고 새 목록을 돌려준다. header.frame_id 는 'base_link'.
    """
    c, sn = math.cos(ego_yaw), math.sin(ego_yaw)
    yaw_deg = math.degrees(ego_yaw)

    def rot(vx, vy):                       # 전역 벡터 -> 차 축 (R^T)
        return c * vx + sn * vy, -sn * vx + c * vy

    out = ObjectStatusList()
    # header 를 통째로 대입하면 원본과 같은 객체를 가리켜서 원본의 frame_id 까지 바뀐다 - 필드를 복사한다.
    out.header.stamp = global_list.header.stamp
    out.header.seq = global_list.header.seq
    out.header.frame_id = 'base_link'
    out.num_of_npcs = global_list.num_of_npcs
    out.num_of_pedestrian = global_list.num_of_pedestrian
    out.num_of_obstacle = global_list.num_of_obstacle

    def conv(src):
        st = ObjectStatus()
        st.unique_id = src.unique_id
        st.type = src.type
        st.name = src.name
        dx, dy = src.position.x - ego_x, src.position.y - ego_y
        st.position.x, st.position.y = rot(dx, dy)
        st.position.z = src.position.z
        st.heading = _wrap_deg(src.heading - yaw_deg)
        st.velocity.x, st.velocity.y = rot(src.velocity.x, src.velocity.y)
        st.velocity.z = src.velocity.z
        st.acceleration.x, st.acceleration.y = rot(src.acceleration.x, src.acceleration.y)
        st.acceleration.z = src.acceleration.z
        st.size.x, st.size.y, st.size.z = src.size.x, src.size.y, src.size.z
        return st

    out.npc_list = [conv(o) for o in global_list.npc_list]
    out.pedestrian_list = [conv(o) for o in global_list.pedestrian_list]
    out.obstacle_list = [conv(o) for o in global_list.obstacle_list]
    return out
