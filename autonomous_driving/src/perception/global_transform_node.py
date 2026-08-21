#!/usr/bin/env python3
"""라이다 프레임 기준 RecognizedObjectArray를 tf2로 전역(odom) 프레임으로 변환.
tf 체인: lidar -> base_link(정적, launch에서 마운트 오프셋 발행) ->
         odom(동적, ekf_localization_node가 발행) - 둘 다 tf2가 자동으로 합성.
"""
import math

import rospy
import tf2_ros
import tf2_geometry_msgs  # noqa: F401 - PointStamped용 do_transform_point 등록
from geometry_msgs.msg import PointStamped
from autonomous_driving.msg import RecognizedObjectArray

TARGET_FRAME = 'odom'
TF_TIMEOUT_SEC = 0.1


def _wrap_angle(angle):
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


class GlobalTransformNode:
    def __init__(self):
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)

        self.pub = rospy.Publisher('/perception/recognized_objects_global',
                                    RecognizedObjectArray, queue_size=1)
        rospy.Subscriber('/perception/recognized_objects', RecognizedObjectArray,
                          self._on_objects, queue_size=1)

    def _on_objects(self, msg):
        if not msg.objects:
            return

        # 메시지 타임스탬프(라이다->클러스터링->융합 지나며 지연됨) 기준으로 조회하면
        # tf 버퍼에 그 시점 데이터가 아직/이미 없어서 계속 실패함(2026-08-14 실측 확인 -
        # tf 자체는 정상인데 이 타이밍 문제로 global_transform_node가 아예 발행을 못 함).
        # odom이 30Hz로 충분히 빠르게 갱신되니 "최신 tf"를 써도 오차가 무시할 수준이라
        # rospy.Time(0)(최신)으로 조회.
        try:
            tf = self.tf_buffer.lookup_transform(
                TARGET_FRAME, msg.header.frame_id, rospy.Time(0),
                rospy.Duration(TF_TIMEOUT_SEC))
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException,
                tf2_ros.ExtrapolationException) as e:
            rospy.logwarn_throttle(2.0, "[global_transform] tf 조회 실패(%s -> %s): %s",
                                    msg.header.frame_id, TARGET_FRAME, e)
            return

        q = tf.transform.rotation
        yaw_offset = math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                                 1.0 - 2.0 * (q.y * q.y + q.z * q.z))

        out = RecognizedObjectArray()
        out.header = msg.header
        out.header.frame_id = TARGET_FRAME

        for obj in msg.objects:
            pt = PointStamped()
            pt.header = msg.header
            pt.point = obj.center
            obj.center = tf2_geometry_msgs.do_transform_point(pt, tf).point
            obj.yaw = _wrap_angle(obj.yaw + yaw_offset)
            out.objects.append(obj)

        self.pub.publish(out)


def main():
    rospy.init_node('global_transform_node')
    GlobalTransformNode()
    rospy.spin()


if __name__ == '__main__':
    main()
