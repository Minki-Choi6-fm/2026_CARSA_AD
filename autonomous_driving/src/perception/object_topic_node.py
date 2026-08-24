#!/usr/bin/env python3
"""/Object_topic(morai_msgs/ObjectStatusList, Planning팀 인터페이스) 발행.

두 입력을 합침 (2026-08-15, tracking_node.py가 차/사람만 트래킹하도록 바뀌면서):
  - /perception/tracked_objects (odom): 차(type=1)/사람(type=0) - 칼만필터로 트래킹된
    unique_id/velocity/acceleration 있음.
  - /perception/recognized_objects_global (odom): 정적장애물(type=2, class_name=unknown)을
    여기서 직접 통과시킴 - 안 움직이는 게 정상인 물체를 굳이 칼만필터로 추적할 이유가
    없어서 tracking_node.py 대상에서 제외됐음. unique_id/velocity/acceleration은
    RecognizedObject.msg 기본값(0)이 그대로 나감 - Planning 스펙상 정적장애물도 항상
    발행돼야 해서(object_fusion_node.py 참고) 빠뜨리면 안 됨.

필드 매핑 시 주의:
  size:   ObjectStatus는 (width, length, height) 순서 - 우리는 (length, width, height)라
          x/y를 바꿔서 넣어야 함(안 그러면 차가 옆으로 누운 크기로 나감).
  heading: 우리 yaw(rad, odom프레임) -> degrees() 변환만. 실제 차량으로 실측 검증 완료
          (2026-08-14, 이동방향 대비 오차 1~5도 수준 - object_fusion_node.py 등 참고).
  velocity: 우리 velocity(m/s) -> km/h(*3.6). ObjectStatus 스펙 단위가 km/h.
  acceleration: 우리 acceleration도 m/s^2라 단위 변환 없이 그대로 (tracking_node.py의
          칼만필터가 등가속도 모델이라 상태에서 직접 추정된 값).

".msg 주석: 'Details of the 20 closest objects'" - 원래는 두 소스를 합친 전체에서 타입
무관하게 거리순 20개만 잘랐는데, 정적장애물(특히 DBSCAN 과분할로 조각난 것들)이 많으면
실제 트래킹된 차/사람이 20개 밖으로 밀려서 통째로 빠지는 문제가 실측 확인됨(2026-08-21,
calibration_check_node에선 차가 잡히는데 Object_topic엔 없었음). 그래서 지금은
**트래킹된 차/사람을 무조건 먼저 다 포함**시키고, 남는 자리만 가까운 정적장애물로
채우는 방식으로 바꿈 - 20개 스펙은 지키되 Planning한테 더 중요한 동적 객체가 정적
잡동사니한테 밀려나지 않게 함.
"""
import math

import rospy
from morai_msgs.msg import ObjectStatusList, ObjectStatus
from geometry_msgs.msg import Vector3
from autonomous_driving.msg import RecognizedObjectArray

MAX_OBJECTS = 20
TRACKED_OBJECTS_TOPIC = '/perception/tracked_objects'
STATIC_OBJECTS_TOPIC = '/perception/recognized_objects_global'
OBJECT_TOPIC = '/Object_topic'


def _to_object_status(obj):
    out = ObjectStatus()
    out.unique_id = obj.unique_id
    out.type = obj.type
    out.name = obj.class_name
    out.heading = math.degrees(obj.yaw)

    out.velocity = Vector3(obj.velocity.x * 3.6, obj.velocity.y * 3.6, obj.velocity.z * 3.6)
    out.acceleration = Vector3(obj.acceleration.x, obj.acceleration.y, obj.acceleration.z)
    # size: (width, length, height) - 우리 obj.size는 (length, width, height)라 x/y 반전
    out.size = Vector3(obj.size.y, obj.size.x, obj.size.z)
    out.position = Vector3(obj.center.x, obj.center.y, obj.center.z)
    return out


class ObjectTopicNode:
    def __init__(self):
        self.latest_static = []  # 최근 recognized_objects_global에서 뽑은 type=2만
        self.pub = rospy.Publisher(OBJECT_TOPIC, ObjectStatusList, queue_size=1)
        rospy.Subscriber(STATIC_OBJECTS_TOPIC, RecognizedObjectArray, self._on_static, queue_size=1)
        # 트래킹된(차/사람) 쪽 도착을 기준 박자로 삼아 매번 합쳐서 발행
        rospy.Subscriber(TRACKED_OBJECTS_TOPIC, RecognizedObjectArray, self._on_tracked, queue_size=1)

    def _on_static(self, msg):
        self.latest_static = [o for o in msg.objects if o.type == 2]

    def _on_tracked(self, msg):
        # 2026-08-21: 트래킹된 차/사람이랑 정적장애물을 구분 없이 합쳐서 거리순 20개만
        # 자르면, 정적장애물(DBSCAN 과분할로 조각난 것 포함)이 많을 때 실제 차/사람이
        # 20개 밖으로 밀려서 통째로 빠지는 게 실측으로 확인됨(calibration_check_node에서
        # 카메라+라이다 둘 다 확인된 차가 tracked_objects엔 있는데 Object_topic엔 없었음).
        # 트래킹된 차/사람은 Planning한테 더 중요하니 무조건 포함시키고, 남는 자리만
        # 가까운 정적장애물로 채움.
        tracked = sorted(msg.objects, key=lambda o: o.distance)[:MAX_OBJECTS]  # 이론상 20 넘을 일 거의 없지만 스펙("20개") 보장용
        remaining_slots = max(MAX_OBJECTS - len(tracked), 0)
        nearest_static = sorted(self.latest_static, key=lambda o: o.distance)[:remaining_slots]
        nearest = tracked + nearest_static

        out = ObjectStatusList()
        out.header = msg.header

        for obj in nearest:
            status = _to_object_status(obj)
            if obj.type == 0:
                out.pedestrian_list.append(status)
            elif obj.type == 1:
                out.npc_list.append(status)
            else:
                out.obstacle_list.append(status)

        out.num_of_pedestrian = len(out.pedestrian_list)
        out.num_of_npcs = len(out.npc_list)
        out.num_of_obstacle = len(out.obstacle_list)

        self.pub.publish(out)


def main():
    rospy.init_node('object_topic_node')
    ObjectTopicNode()
    rospy.spin()


if __name__ == '__main__':
    main()
