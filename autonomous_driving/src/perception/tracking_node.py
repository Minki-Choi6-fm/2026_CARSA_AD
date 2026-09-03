#!/usr/bin/env python3
"""프레임 간 물체 추적 - tracking-by-detection + 트랙별 칼만필터(등가속도 모델).

흐름: 트랙 예측(칼만) -> Mahalanobis 거리 비용행렬 + 카이제곱 게이팅 ->
      헝가리안 매칭 -> 매칭된 트랙 갱신 / 새 트랙 생성 / 놓친 트랙 유예-후-삭제.

입력: /perception/recognized_objects_global (odom 프레임, 매 프레임 새 클러스터 - ID 없음)
출력: /perception/tracked_objects (같은 odom 프레임, unique_id/velocity 채워짐)

TODO(다음 패스): 놓친 트랙 처리(현재는 단순 miss-카운트 후 삭제)를 한 번 더 다듬을 예정 -
지금은 "일단 만들고 나중에 보정" 방침으로 단순한 버전만 구현.

[2026-08-15 결정] 카메라+라이다 둘 다 인식된 것(type=0 보행자 / type=1 NPC차량)만
트래킹함 - class_name="unknown"(라이다만 잡히고 카메라 매칭 안 된 정적장애물류,
type=2)은 _on_objects()에서 아예 대상에서 제외.

TODO(다음에 이어서 조사 - 2026-08-14 실측 중 발견, 보류): JERK_STD 재튜닝 +
COAST_ACCEL_DECAY 적용 후에도, 실제 차 한 대만 있는 상황에서 여러 트랙이 시속
100~300km대로 튀는 현상이 남아있음(가속도가 정상적으로 감쇠 중인데도 속도가 계속
오름 - 즉 "코스팅"이 아니라 실제 매칭+갱신 중에 위치가 크게 튀어서 칼만필터가
"순간적으로 급가속했다"고 오판하는 것으로 보임). 사용자 관찰 두 가지, 둘 다 검증 전:
  1) 시뮬레이션 렉(끊김) 걸릴 때 ID가 계속 바뀌는 것 같다는 관찰 - dt가 들쭉날쭉하거나
     튀면 예측/게이팅이 불안정해질 수 있음 (가설, 미확인).
  2) 차 뒤에 바짝 붙어서 따라가면 그 차 하나에서 박스가 갑자기 엄청 많이 생기고 ID도
     막 생김 - 근접 거리에서 포인트 밀도가 확 올라가면서 DBSCAN(eps=0.5)이 범퍼/
     사이드미러 등 요철을 별개 클러스터로 쪼개기 시작하는 것으로 추정(가설, 미확인 -
     라이브로 /lidar/clusters 직접 찍어서 근접시 실제로 분리되는지 확인 필요).
  급한 대로 "속도/가속도 상한 clamp"를 안전장치로 넣는 방안도 논의했으나 아직 미적용 -
  근본 원인부터 확인한 뒤 결정하기로 함.
"""
import numpy as np
import rospy
from scipy.optimize import linear_sum_assignment
from scipy.stats import chi2

from autonomous_driving.msg import RecognizedObject, RecognizedObjectArray

# ---- 칼만필터 튜닝값 ----
# ObjectStatus.msg에 acceleration 필드가 있어서(Planning 스펙), 그냥 0으로 안 채우고
# 상태벡터에 가속도까지 넣은 등가속도(CA) 모델로 확장 (2026-08-14). 프로세스 노이즈는
# 이제 "저크"(가속도의 변화율)에 붙음 - 등속도 모델일 때 노이즈가 가속도에 붙던 것과
# 정확히 같은 논리로 한 단계 위 미분항으로 옮겨간 것.
# !!! CONFIRM 2026-08-14 실측으로 회귀 발견 및 재튜닝 !!! JERK_STD=3.0(첫 시도)으로는
# 10Hz 기준 프로세스 노이즈가 예전 CV모델(ACCEL_STD=2.0)보다 위치 22배, 속도 13배나
# 작아져서, 필터가 자기 예측을 과신 -> 게이트가 너무 빡빡해져서 실제로 같은 차인데도
# 매칭 실패 -> 새 트랙이 계속 생겨서 실제 차 뒤에 예전 트랙들이 잔상처럼 남는 문제가
# 실측 확인됨. 속도 프로세스노이즈를 예전과 비슷한 수준으로 맞춰서 재산정
# (JERK_STD = ACCEL_STD*sqrt(3/dt), dt=0.1s 기준).
JERK_STD = 11.0          # m/s^3 - 프로세스 노이즈(모델이 못 따라가는 급가감속/회전 여유분)
POS_MEAS_STD = 0.3       # m - 측정 노이즈(클러스터 중심 흔들림, L-shape fitting 노이즈 포함)
INIT_VEL_VAR = 25.0      # (m/s)^2 - 신규 트랙 생성 시 속도 초기 불확실성(모르니까 크게)
INIT_ACCEL_VAR = 9.0     # (m/s^2)^2 - 신규 트랙 생성 시 가속도 초기 불확실성

# 매칭 안 된(코스팅) 프레임마다 가속도 상태를 이 비율로 깎음 - 등가속도 모델이 코스팅
# 중에도 v += a*dt를 계속 적용해서 속도가 발산하는 문제 방지(2026-08-14 실측 확인:
# 옆 구조물 지나가며 몇 프레임 놓친 차가 시속 100km 넘게 치솟는 걸 봄). "몇 프레임 안
# 보인다"가 "계속 같은 힘으로 가속 중"이라는 근거는 못 되므로, 코스팅이 길어지면
# 등속도 모델처럼 수렴하게 함.
COAST_ACCEL_DECAY = 0.5

# 2026-08-21: 스캔 오염/튜닝 등으로 칼만필터가 가끔 150~330km/h 같은 비현실적 속도를
# 추정하던 문제(8/14부터 원인 미확인으로 남아있던 것)에 대한 최후의 안전장치. 근본 원인
# (udp_bridge 스캔 품질 등)은 별도로 계속 개선 중이지만, 물리적으로 불가능한 값이
# 그대로 Planning한테 나가는 걸 막기 위해 상태 자체를 클램프함 - 출력만 자르면 내부
# 상태는 계속 오염된 채로 다음 예측에 또 영향을 주니, predict/update 직후 상태 자체를
# 정상 범위로 되돌림. 이 대회 물체(차/사람) 기준으로 넉넉하게 잡은 상한값.
MAX_PLAUSIBLE_SPEED_MPS = 30.0    # 108km/h - 이 대회에서 나올 수 없는 속도
MAX_PLAUSIBLE_ACCEL_MPS2 = 10.0   # 실제 차량이 낼 수 없는 가속도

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

# 2026-08-21: 근접 거리에서 라이다 포인트 밀도가 높아지면 DBSCAN이 범퍼/사이드미러 같은
# 요철을 차 본체와 별개의 작은 클러스터로 쪼갬(8/14부터 미확인 가설로 남아있던 것,
# 실제 라이브 테스트로 재현 확인됨). 이 파편도 object_fusion_node.py가 같은 YOLO 박스
# 안에 있으면 똑같이 "차"로 분류해서 트래킹까지 들어와, 진짜 차 옆에 조그만 유령 박스로
# 계속 새 트랙을 만듦. 위 최대 크기 필터와 같은 방식(association 전에 통째로 제외)으로
# 이 대회 물체(차/사람)로는 나올 수 없을 만큼 작은 detection도 걸러냄.
MIN_PLAUSIBLE_LENGTH_M = 0.3
MIN_PLAUSIBLE_WIDTH_M = 0.3


def _ca_matrices(dt):
    """등가속도(constant acceleration) 모델의 상태전이(F)/프로세스노이즈(Q) - Bar-Shalom
    표준 이산화 화이트노이즈저크(jerk) 모델. 상태=[x,y,vx,vy,ax,ay], x/y축 독립이라
    [pos,vel,accel] 3x3 블록을 두 축에 합침."""
    f1 = np.array([[1.0, dt, 0.5 * dt * dt],
                   [0.0, 1.0, dt],
                   [0.0, 0.0, 1.0]])
    f = np.zeros((6, 6))
    f[np.ix_([0, 2, 4], [0, 2, 4])] = f1  # x, vx, ax
    f[np.ix_([1, 3, 5], [1, 3, 5])] = f1  # y, vy, ay

    q_var = JERK_STD ** 2
    q1 = np.array([[dt ** 5 / 20.0, dt ** 4 / 8.0, dt ** 3 / 6.0],
                   [dt ** 4 / 8.0, dt ** 3 / 3.0, dt ** 2 / 2.0],
                   [dt ** 3 / 6.0, dt ** 2 / 2.0, dt]]) * q_var
    q = np.zeros((6, 6))
    q[np.ix_([0, 2, 4], [0, 2, 4])] = q1  # x, vx, ax
    q[np.ix_([1, 3, 5], [1, 3, 5])] = q1  # y, vy, ay
    return f, q


H = np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
              [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]])
R = np.eye(2) * (POS_MEAS_STD ** 2)


class Track:
    _next_id = 0

    def __init__(self, x, y, stamp, obj):
        self.id = Track._next_id
        Track._next_id += 1

        self.x = np.array([x, y, 0.0, 0.0, 0.0, 0.0])
        self.p = np.diag([POS_MEAS_STD ** 2, POS_MEAS_STD ** 2, INIT_VEL_VAR, INIT_VEL_VAR,
                           INIT_ACCEL_VAR, INIT_ACCEL_VAR])

        self.last_time = stamp
        self.hits = 1
        self.misses = 0
        self.obj = obj  # 최근 매칭된 원본 객체(class/size/yaw/distance 등 통과용)

    def predict(self, stamp):
        dt = max(stamp - self.last_time, 0.0)
        self.last_time = stamp
        if dt <= 0.0:
            return
        f, q = _ca_matrices(dt)
        self.x = f @ self.x
        self.p = f @ self.p @ f.T + q
        self._clamp_state()

    def innovation_covariance(self):
        return H @ self.p @ H.T + R

    def update(self, z_xy, obj):
        s = self.innovation_covariance()
        y = z_xy - H @ self.x
        k = self.p @ H.T @ np.linalg.inv(s)
        self.x = self.x + k @ y
        self.p = (np.eye(6) - k @ H) @ self.p
        self._clamp_state()
        self.hits += 1
        self.misses = 0
        self.obj = obj

    def _clamp_state(self):
        speed = np.hypot(self.x[2], self.x[3])
        if speed > MAX_PLAUSIBLE_SPEED_MPS:
            scale = MAX_PLAUSIBLE_SPEED_MPS / speed
            self.x[2] *= scale
            self.x[3] *= scale
        accel = np.hypot(self.x[4], self.x[5])
        if accel > MAX_PLAUSIBLE_ACCEL_MPS2:
            scale = MAX_PLAUSIBLE_ACCEL_MPS2 / accel
            self.x[4] *= scale
            self.x[5] *= scale

    def mark_missed(self):
        self.misses += 1
        self.x[4] *= COAST_ACCEL_DECAY
        self.x[5] *= COAST_ACCEL_DECAY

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
        # 카메라+라이다 둘 다 인식된 것(보행자=0, NPC차량=1)만 트래킹 (2026-08-15 결정) -
        # class_name="unknown"(라이다만 잡히고 카메라 매칭 안 된 정적장애물류, type=2)은
        # 애초에 대상에서 제외. 가드레일/구조물 뭉침 클러스터가 카메라 YOLO한테 우연히
        # "차"로 오분류돼서 트래킹에 들어오는 경로까지는 못 막지만(그래서 아래 크기
        # 필터도 그대로 유지), unknown 전체가 트래킹 부하/ID 낭비를 만드는 건 없앰.
        # association에 들어가기 전에 비현실적으로 큰(옆 구조물과 합쳐졌을 가능성이 높은)
        # detection도 통째로 제외 - 진짜 트랙은 이 프레임만 "놓친 것"으로 처리되고 예측으로
        # 코스팅하다가, 분리되면 정상 detection으로 재매칭됨.
        detections = [d for d in msg.objects
                      if d.type in (0, 1)
                      and MIN_PLAUSIBLE_LENGTH_M <= d.size.x <= MAX_PLAUSIBLE_LENGTH_M
                      and MIN_PLAUSIBLE_WIDTH_M <= d.size.y <= MAX_PLAUSIBLE_WIDTH_M]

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
            obj.acceleration.x, obj.acceleration.y, obj.acceleration.z = tr.x[4], tr.x[5], 0.0
            out.objects.append(obj)
        self.pub.publish(out)


def main():
    rospy.init_node('tracking_node')
    TrackingNode()
    rospy.spin()


if __name__ == '__main__':
    main()
