#!/usr/bin/env python3
"""프레임 간 물체 추적 - tracking-by-detection + 트랙별 칼만필터(등속도 모델).

흐름: 트랙 예측(칼만) -> Mahalanobis 거리 비용행렬 + 카이제곱 게이팅 ->
      헝가리안 매칭 -> 매칭된 트랙 갱신 / 새 트랙 생성 / 놓친 트랙 유예-후-삭제.

입력: /perception/recognized_objects_global (odom 프레임, 매 프레임 새 클러스터 - ID 없음)
출력: /perception/tracked_objects (같은 odom 프레임, unique_id/velocity 채워짐)

TODO(다음 패스): 놓친 트랙 처리(현재는 단순 miss-카운트 후 삭제)를 한 번 더 다듬을 예정 -
지금은 "일단 만들고 나중에 보정" 방침으로 단순한 버전만 구현.

TODO(Planning팀과 협의 필요): 지금은 class_name="unknown"(라이다만 잡히고 카메라 매칭
안 된 정적장애물류)도 다른 물체랑 똑같이 unique_id를 받아서 발행됨. 나중에 "카메라+
라이다 둘 다 인식된 것(=차/사람으로 분류된 것)만 unique_id를 내보낼지" 여부를
Planning이랑 상의해서 결정할 것 - 결정되면 _publish()에서 필터링 추가.
"""
import numpy as np
import rospy
from scipy.optimize import linear_sum_assignment
from scipy.stats import chi2

from autonomous_driving.msg import RecognizedObject, RecognizedObjectArray

# ---- 칼만필터 튜닝값 ----
ACCEL_STD = 2.0          # m/s^2 - 프로세스 노이즈(모델이 못 따라가는 가속/회전 여유분)
POS_MEAS_STD = 0.3       # m - 측정 노이즈(클러스터 중심 흔들림, L-shape fitting 노이즈 포함)
INIT_VEL_VAR = 25.0      # (m/s)^2 - 신규 트랙 생성 시 속도 초기 불확실성(모르니까 크게)

# ---- 매칭 게이팅 ----
GATE_CHI2_95 = chi2.ppf(0.95, df=2)  # ~5.99, Mahalanobis^2 임계값(위치 2차원 측정 기준)
UNMATCHED_COST = 1e6                 # 게이트 밖 쌍에 부여하는 큰 비용(헝가리안이 안 고르게)

# ---- 트랙 생명주기 ----
MIN_HITS_TO_CONFIRM = 3   # 이만큼 연속 매칭돼야 "확정" 트랙으로 발행
MAX_MISSES = 5            # 이만큼 연속 놓치면 트랙 삭제

# ---- 크기 사전 필터 ----
# 실제 물체가 옆 구조물(가드레일 등)에 가까이 붙으면 DBSCAN이 둘을 하나의 클러스터로
# 합쳐버림(2026-08-14 실측으로 확인 - 차가 옆 구조물 지나갈 때 트랙이 흔들림). 처음엔
# "매칭 후 크기 비교"로 걸러보려 했는데, 실측/시뮬레이션 둘 다 확인해보니 합쳐지면
# 중심좌표 자체도 같이 튀어서 크기를 보기도 전에 위치(Mahalanobis) 게이트에서 이미
# 매칭이 거부되고 새 트랙이 생겨버림 - 매칭 이후 단계에서는 손을 쓸 수 없다는 뜻.
# 그래서 아예 매칭(연관) 전에, 이 대회에 나오는 물체(차/사람) 크기로는 나올 수 없는
# detection을 통째로 걸러서 association에 참여시키지 않음 - 진짜 트랙은 그 프레임만
# "놓친 것"으로 처리돼 예측으로 코스팅하다가, 분리되면 정상 detection으로 재매칭됨.
MAX_PLAUSIBLE_LENGTH_M = 6.5  # 이 대회 물체(차/사람)로 나올 수 없는 길이 - 넘으면 통째로 버림
MAX_PLAUSIBLE_WIDTH_M = 2.8


def _cv_matrices(dt):
    """등속도(constant velocity) 모델의 상태전이(F)/프로세스노이즈(Q) - Bar-Shalom
    표준 이산화 화이트노이즈가속도 모델. 상태=[x,y,vx,vy], x/y축 독립이라 2x2 블록을 합침."""
    f = np.array([[1.0, 0.0, dt, 0.0],
                  [0.0, 1.0, 0.0, dt],
                  [0.0, 0.0, 1.0, 0.0],
                  [0.0, 0.0, 0.0, 1.0]])
    q_var = ACCEL_STD ** 2
    q1 = np.array([[dt ** 4 / 4.0, dt ** 3 / 2.0],
                   [dt ** 3 / 2.0, dt ** 2]]) * q_var
    q = np.zeros((4, 4))
    q[np.ix_([0, 2], [0, 2])] = q1  # x, vx
    q[np.ix_([1, 3], [1, 3])] = q1  # y, vy
    return f, q


H = np.array([[1.0, 0.0, 0.0, 0.0],
              [0.0, 1.0, 0.0, 0.0]])
R = np.eye(2) * (POS_MEAS_STD ** 2)


class Track:
    _next_id = 0

    def __init__(self, x, y, stamp, obj):
        self.id = Track._next_id
        Track._next_id += 1

        self.x = np.array([x, y, 0.0, 0.0])
        self.p = np.diag([POS_MEAS_STD ** 2, POS_MEAS_STD ** 2, INIT_VEL_VAR, INIT_VEL_VAR])

        self.last_time = stamp
        self.hits = 1
        self.misses = 0
        self.obj = obj  # 최근 매칭된 원본 객체(class/size/yaw/distance 등 통과용)

    def predict(self, stamp):
        dt = max(stamp - self.last_time, 0.0)
        self.last_time = stamp
        if dt <= 0.0:
            return
        f, q = _cv_matrices(dt)
        self.x = f @ self.x
        self.p = f @ self.p @ f.T + q

    def innovation_covariance(self):
        return H @ self.p @ H.T + R

    def update(self, z_xy, obj):
        s = self.innovation_covariance()
        y = z_xy - H @ self.x
        k = self.p @ H.T @ np.linalg.inv(s)
        self.x = self.x + k @ y
        self.p = (np.eye(4) - k @ H) @ self.p
        self.hits += 1
        self.misses = 0
        self.obj = obj

    def mark_missed(self):
        self.misses += 1

    @property
    def confirmed(self):
        return self.hits >= MIN_HITS_TO_CONFIRM


class TrackingNode:
    def __init__(self):
        self.tracks = []
        self.pub = rospy.Publisher('/perception/tracked_objects', RecognizedObjectArray, queue_size=1)
        rospy.Subscriber('/perception/recognized_objects_global', RecognizedObjectArray,
                          self._on_objects, queue_size=1)

    def _on_objects(self, msg):
        stamp = msg.header.stamp.to_sec()
        # association에 들어가기 전에 비현실적으로 큰(옆 구조물과 합쳐졌을 가능성이 높은)
        # detection을 통째로 제외 - 진짜 트랙은 이 프레임만 "놓친 것"으로 처리되고 예측으로
        # 코스팅하다가, 분리되면 정상 detection으로 재매칭됨.
        detections = [d for d in msg.objects
                      if d.size.x <= MAX_PLAUSIBLE_LENGTH_M and d.size.y <= MAX_PLAUSIBLE_WIDTH_M]

        for tr in self.tracks:
            tr.predict(stamp)

        matched_tracks, matched_dets = self._associate(detections)

        for ti, di in zip(matched_tracks, matched_dets):
            det = detections[di]
            z = np.array([det.center.x, det.center.y])
            self.tracks[ti].update(z, det)

        unmatched_tracks = set(range(len(self.tracks))) - set(matched_tracks)
        for ti in unmatched_tracks:
            self.tracks[ti].mark_missed()

        unmatched_dets = set(range(len(detections))) - set(matched_dets)
        for di in unmatched_dets:
            det = detections[di]
            self.tracks.append(Track(det.center.x, det.center.y, stamp, det))

        self.tracks = [tr for tr in self.tracks if tr.misses <= MAX_MISSES]

        self._publish(msg.header)

    def _associate(self, detections):
        """Mahalanobis 비용행렬 + 카이제곱 게이팅 -> 헝가리안 매칭.
        반환: (매칭된 트랙 인덱스 리스트, 매칭된 detection 인덱스 리스트) - 게이트 밖은 제외."""
        n_tracks, n_dets = len(self.tracks), len(detections)
        if n_tracks == 0 or n_dets == 0:
            return [], []

        cost = np.full((n_tracks, n_dets), UNMATCHED_COST)
        for ti, tr in enumerate(self.tracks):
            s_inv = np.linalg.inv(tr.innovation_covariance())
            pred_xy = H @ tr.x
            for di, det in enumerate(detections):
                innov = np.array([det.center.x, det.center.y]) - pred_xy
                d2 = innov @ s_inv @ innov
                if d2 <= GATE_CHI2_95:
                    cost[ti, di] = d2

        row_idx, col_idx = linear_sum_assignment(cost)
        matched_tracks, matched_dets = [], []
        for ti, di in zip(row_idx, col_idx):
            if cost[ti, di] < UNMATCHED_COST:
                matched_tracks.append(ti)
                matched_dets.append(di)
        return matched_tracks, matched_dets

    def _publish(self, header):
        out = RecognizedObjectArray()
        out.header = header
        out.header.frame_id = 'odom'
        for tr in self.tracks:
            if not tr.confirmed:
                continue
            obj = RecognizedObject()
            obj.class_name = tr.obj.class_name
            obj.confidence = tr.obj.confidence
            obj.type = tr.obj.type
            obj.center.x, obj.center.y, obj.center.z = tr.x[0], tr.x[1], tr.obj.center.z
            obj.size = tr.obj.size
            obj.yaw = tr.obj.yaw
            obj.distance = tr.obj.distance
            obj.num_points = tr.obj.num_points
            obj.unique_id = tr.id
            obj.velocity.x, obj.velocity.y, obj.velocity.z = tr.x[2], tr.x[3], 0.0
            out.objects.append(obj)
        self.pub.publish(out)


def main():
    rospy.init_node('tracking_node')
    TrackingNode()
    rospy.spin()


if __name__ == '__main__':
    main()
