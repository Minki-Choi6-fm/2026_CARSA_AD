#!/usr/bin/env python3
"""라이다 프레임 기준 RecognizedObjectArray를 전역(odom) 프레임으로 변환.

차(base_link)의 전역 위치를 어디서 가져오는가 (~pose_source):
  'odom' (기본, 2026-10-02) : /odom 토픽(OdomBlender: GPS 직접반영 + 음영구간 추측항법). 플래너/제어가 쓰는
                              바로 그 위치다. lidar -> base_link 마운트 오프셋만 정적 tf 에서 가져온다.
  'tf'   (예전 방식)        : tf 체인 lidar -> base_link(정적) -> odom(ekf_localization_node 가 자기 내부 추정치로
                              발행). /odom 과는 다른 추정이다.

왜 바꿨나: 평소에는 GPS 가 둘을 같은 값으로 맞춰 주지만, 터널(GPS 음영, 약 100m)에서는 두 추정이 서로 다르게
흘러가서 장애물이 플래너가 아는 차/경로 대비 엉뚱한 위치에 놓였다(launch 의 localization 설명 참고).
같은 /odom 으로 옮기면 장애물과 차의 상대 위치가 일관된다.

~stamp_match (기본 false): true 면 메시지 시각에 가장 가까운 /odom 포즈를 쓴다(지연 편향 보정 시험용).
  false 면 예전처럼 "가장 최신" 포즈를 쓴다. 두 시각의 의미가 같은지(수신 시각 기준)는 아직 검증 전이다.
"""
import collections
import math

import numpy as np
import rospy
import tf2_ros
import tf2_geometry_msgs  # noqa: F401 - PointStamped용 do_transform_point 등록
from geometry_msgs.msg import PointStamped
from nav_msgs.msg import Odometry
from morai_msgs.msg import RecognizedObjectArray

TARGET_FRAME = 'odom'
TF_TIMEOUT_SEC = 0.1


def _quat_to_mat(x, y, z, w):
    """단위 쿼터니언 -> 3x3 회전행렬."""
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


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

        self.pose_source = rospy.get_param('~pose_source', 'odom')
        self.stamp_match = rospy.get_param('~stamp_match', False)
        self.odom_max_age = rospy.get_param('~odom_max_age', 0.5)
        self.poses = collections.deque(maxlen=120)   # (stamp[s], position(3), R(3x3)) 약 2~4초
        if self.pose_source == 'odom':
            rospy.Subscriber('/odom', Odometry, self._on_odom, queue_size=5)
        rospy.loginfo('[global_transform] pose_source=%s stamp_match=%s', self.pose_source, self.stamp_match)

        self.pub = rospy.Publisher('/perception/recognized_objects_global',
                                    RecognizedObjectArray, queue_size=1)
        rospy.Subscriber('/perception/recognized_objects', RecognizedObjectArray,
                          self._on_objects, queue_size=1)

    def _on_odom(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        self.poses.append((msg.header.stamp.to_sec() or rospy.Time.now().to_sec(),
                           np.array([p.x, p.y, p.z]), _quat_to_mat(q.x, q.y, q.z, q.w)))

    def _pick_pose(self, stamp):
        """쓸 /odom 포즈. stamp_match 면 시각이 가장 가까운 것, 아니면 가장 최신. 없거나 너무 오래되면 None."""
        if not self.poses:
            return None
        newest = self.poses[-1]
        if rospy.Time.now().to_sec() - newest[0] > self.odom_max_age:
            return None
        if not self.stamp_match or stamp <= 0.0:
            return newest
        return min(self.poses, key=lambda e: abs(e[0] - stamp))

    def _transform_with_odom(self, msg):
        """/odom 포즈로 변환한 RecognizedObjectArray. 쓸 수 없으면 None (호출자가 tf 로 대체)."""
        pose = self._pick_pose(msg.header.stamp.to_sec())
        if pose is None:
            return None
        try:
            lb = self.tf_buffer.lookup_transform(
                'base_link', msg.header.frame_id, rospy.Time(0), rospy.Duration(TF_TIMEOUT_SEC))
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException,
                tf2_ros.ExtrapolationException) as e:
            rospy.logwarn_throttle(2.0, "[global_transform] 정적 tf 조회 실패(%s -> base_link): %s",
                                   msg.header.frame_id, e)
            return None
        t, q = lb.transform.translation, lb.transform.rotation
        r_lb, t_lb = _quat_to_mat(q.x, q.y, q.z, q.w), np.array([t.x, t.y, t.z])
        _, t_ob, r_ob = pose
        r_total = r_ob.dot(r_lb)
        yaw_offset = math.atan2(r_total[1, 0], r_total[0, 0])

        out = RecognizedObjectArray()
        out.header = msg.header
        out.header.frame_id = TARGET_FRAME
        for obj in msg.objects:
            pl = np.array([obj.center.x, obj.center.y, obj.center.z])
            pg = r_ob.dot(r_lb.dot(pl) + t_lb) + t_ob
            obj.center.x, obj.center.y, obj.center.z = float(pg[0]), float(pg[1]), float(pg[2])
            obj.yaw = _wrap_angle(obj.yaw + yaw_offset)
            out.objects.append(obj)
        return out

    def _on_objects(self, msg):
        # 객체가 0개여도 빈 배열을 그대로 내보낸다 (2026-10-28). 예전에는 여기서 return 해서 "주변에 아무것도 없음"이
        # 토픽 침묵으로 보였고, 그러면 pedestrian_limit 이 입력 끊김(1초)으로 보고 발행을 멈춰서 behavior_fsm 의
        # 보수 대체값(27.5km/h)이 걸렸다(톨게이트~터널 구간 실측). 빈 목록은 "사람 없음"이라는 정상 정보다.
        if self.pose_source == 'odom':
            out = self._transform_with_odom(msg)
            if out is not None:
                self.pub.publish(out)
                return
            rospy.logwarn_throttle(5.0, "[global_transform] /odom 포즈를 못 써서 tf 방식으로 대체한다")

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
