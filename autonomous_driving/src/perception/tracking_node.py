#!/usr/bin/env python3
"""프레임 간 물체 추적 - ID는 카메라(ByteTrack)가 고정해서 넘겨주고, 여기서는 그 ID별로
칼만필터(등가속도 모델)만 돌려서 속도/가속도를 매끈하게 추정.

흐름: object_fusion_node가 카메라 YOLO+ByteTrack의 track_id를 obj.unique_id에 실어서
      넘김 -> 여기서는 그 unique_id를 그대로 트랙 키로 씀(새 ID면 트랙 생성, 이번 프레임에
      안 보인 ID는 miss 처리) -> 트랙별 칼만필터 예측/갱신 -> 확정된 트랙만 발행.

입력: /perception/recognized_objects_global (odom 프레임, unique_id는 카메라 track_id)
출력: /perception/tracked_objects (같은 odom 프레임, velocity/acceleration 채워짐)

[2026-09-15 결정 - ID 불안정 문제 근본 대응] 예전엔 매 프레임 위치 기준 Mahalanobis
거리+헝가리안 매칭으로 직접 ID를 만들었는데, 근접 거리에서 DBSCAN(eps=0.5)이 차 한
대를 범퍼/사이드미러 등 여러 조각으로 쪼개면 조각마다 새 트랙이 생기거나 매칭이
프레임마다 다른 조각으로 튀어서 ID가 계속 바뀌는 문제가 실측 확인됨(3D 포인트밀도
기반 클러스터링 자체의 한계 - 2D 박스는 이 방식으로 안 쪼개짐). 그래서 ID 결정 자체를
카메라(ByteTrack, camera_detection_node.py)로 옮기고, 여기서는 위치 기반 재매칭을 하지
않음. 트레이드오프: ByteTrack도 물체가 오래(기본 30프레임) 안 보이면 내부적으로 ID를
새로 부여하므로 그 경우엔 여전히 새 트랙으로 취급됨 - 근본적으로 없앨 수 없는 재식별
한계이나, 최소한 "가까이서 멀쩡히 보이는데 ID가 계속 바뀌는" 원래 증상은 해결됨.
(참고: ID가 재사용/오배정돼 전혀 다른 위치의 detection이 같은 ID로 들어오는 극단적
경우엔 별도 게이팅 없이 그대로 칼만 갱신에 반영됨 - 한 프레임 튀었다가 클램프+다음
프레임부터 수렴하는 수준이라 우선 단순하게 두고, 실측에서 실제로 문제 되면 그때 대응.)

[2026-08-15 결정, 유지] 카메라+라이다 둘 다 인식된 것(type=0 보행자 / type=1 NPC차량)만
트래킹함 - class_name="unknown"(라이다만 잡히고 카메라 매칭 안 된 정적장애물류,
type=2)은 _on_objects()에서 아예 대상에서 제외.
"""
import math

import numpy as np
import rospy
from nav_msgs.msg import Odometry, Path
from std_msgs.msg import Bool

from morai_msgs.msg import (
    RecognizedObject, RecognizedObjectArray, PedestrianTrack, PedestrianTrackArray,
)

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

# 2026-09-15: 사람이 좌우로 빠르게 방향전환할 때 초록 박스가 뒤처지는 문제 실측 확인 -
# 위치 칼만게인이 수렴 후 새측정:예측=62:38이라 방향이 갑자기 바뀌는 비선형 구간에서
# 예측 비중만큼 뒤처짐. 11->20으로 올리면 69.6%까지 올라가 반응성 개선(계산으로 확인).
# 이 방향(올리는 것)은 게이트가 넓어지기만 해서 위 JERK_STD=3.0 회귀(게이트가 너무
# 빡빡해져 매칭 실패)와는 반대 방향이라 안전함.
JERK_STD = 20.0          # m/s^3 - 프로세스 노이즈(모델이 못 따라가는 급가감속/회전 여유분)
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

# ---- 트랙 생명주기 ----
MIN_HITS_TO_CONFIRM = 3   # 이만큼 연속 매칭돼야 "확정" 트랙으로 발행
# 2026-10-29: 터널 안의 보행자(type 0)만 이만큼으로 줄인다(기본 1 = 바로 받는다). 터널에서는 사람의 라이다 점이 8~17개라 융합이 프레임마다
# 끊기고 카메라 id 도 바뀌어서(16 -> 0 -> 36), 연속 3회를 못 채워 사람이 끝까지 보행자로 확정되지 못했다(ped_tunnel_2043: 카메라는 36 m 에서
# 69번 봤는데 /perception/pedestrians 는 133프레임 모두 빔 -> 정적 장애물로 보고 옆으로 피하다가 못 멈추고 충돌). 차량과 터널 밖은 그대로 3.
TUNNEL_PEDESTRIAN_MIN_HITS = 1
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

# 2026-08-21: 최소 크기 필터를 "길이/너비 둘 다 이 값 미만이면 버림"으로 재도입.
# 처음엔 "길이 AND 너비 둘 다 0.3m 이상이어야 통과"였는데, 사람을 정면/측면으로 보면
# 한쪽 방향(너비)이 0.14~0.18m로 실제로 얇게 잡혀서 실제 사람까지 걸러지는 부작용이
# 실측 확인됨(YOLO+fusion까진 정상인데 tracking에서만 사라짐). 진짜 노이즈/파편은
# 길이·너비 "둘 다" 작은 경우고, 실제 차/사람은 한쪽만 얇아도 다른 한쪽(어깨폭/차량
# 길이 등)은 충분히 크다는 게 핵심 - 그래서 "더 큰 쪽 치수 하나라도 이 값 이상이면
# 통과"로 바꿈 (둘 다 작을 때만 버림).
MIN_PLAUSIBLE_DIM_M = 0.25

# 2026-09-15: 위치(x,y)는 칼만필터로 부드러워지는데 크기/yaw는 매칭된 원본 클러스터 값을
# 그대로 통과시켜서 그대로 떨림 - 특히 사람은 포인트클라우드가 차처럼 뚜렷한 직사각형이
# 아니라 L-shape fitting의 주축(yaw) 추정 자체가 프레임마다 크게 흔들림(실측 확인:
# 중심은 안정적인데 박스 크기/회전만 계속 떪). 지수이동평균(EMA)으로 별도 스무딩.
SIZE_YAW_EMA_ALPHA = 0.3  # 0~1, 클수록 최신 값 비중 큼(반응 빠름) / 작을수록 부드러움(반응 느림)

# 2026-09-24: EMA는 "새 값 쪽으로 alpha만큼 다가간다"는 비율 방식이라, 원본 측정값
# 자체가 순간적으로 크게 튀면(급정거/급출발처럼 모델이 안 맞는 구간, 또는 근접 물체가
# 잠깐 다른 클러스터랑 합쳐졌다 떨어지는 경우) alpha만큼도 여전히 꽤 큰 폭으로 흔들릴
# 수 있음. EMA 위에 프레임당 변화폭 자체를 하드 캡으로 한 번 더 제한 - 현재 크기 대비
# 이 비율 이상은 한 프레임에 못 바뀌게 막아서, 원본이 아무리 튀어도 박스가 순간적으로
# 확 커지거나 작아지는 걸 방지함.
MAX_SIZE_CHANGE_RATIO_PER_FRAME = 0.15  # 프레임당 크기 변화 상한 (현재 크기의 ±15%)

# 2026-10-06: Planning이 "사람이 인지되면 그 즉시 감속"에 쓸 전용 경량 토픽
# (/perception/pedestrians, PedestrianTrackArray) - 사람 클래스는 오검출이 거의 없어서
# RecognizedObject의 박스/yaw 등 불필요한 필드 없이 위치/속도/반경만 추려서 넘김.
TYPE_PEDESTRIAN = 0
DEFAULT_PEDESTRIAN_RADIUS_M = 0.4  # L-shape fitting 크기를 못 믿을 때(또는 0일 때) 쓰는 기본 몸통 반경


def _clamp_size_change(old, new):
    """new가 old 대비 MAX_SIZE_CHANGE_RATIO_PER_FRAME 이상 벗어나면 그 한도까지만 허용."""
    max_delta = abs(old) * MAX_SIZE_CHANGE_RATIO_PER_FRAME
    return max(old - max_delta, min(old + max_delta, new))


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


import box_lock
import speed_guard

GUARD = speed_guard.Params()   # TrackingNode 가 launch 파라미터로 덮어쓴다


class Track:
    def __init__(self, track_id, x, y, stamp, obj):
        self.id = track_id  # 카메라(ByteTrack)가 부여한 track_id를 그대로 씀

        self.x = np.array([x, y, 0.0, 0.0, 0.0, 0.0])
        self.p = np.diag([POS_MEAS_STD ** 2, POS_MEAS_STD ** 2, INIT_VEL_VAR, INIT_VEL_VAR,
                           INIT_ACCEL_VAR, INIT_ACCEL_VAR])

        self.last_time = stamp
        self.first_seen = stamp  # PedestrianTrack.age 계산용
        self.hits = 1
        self.misses = 0
        self.obj = obj  # 최근 매칭된 원본 객체(class/distance 등 통과용, size/yaw는 아래 스무딩값 사용)

        self.size_x, self.size_y, self.size_z = obj.size.x, obj.size.y, obj.size.z
        self.yaw = obj.yaw
        self.lock = box_lock.LockState()   # 터널/고속도로 박스 고정용 저장값(차량만 사용)
        self.locked_now = False
        # 차량만: 발행 속도의 급변 제한 + 정지 고정(speed_guard.py). 보행자는 방향을 빨리 바꾸므로 대상이 아니다.
        self.guard = speed_guard.SpeedGuard(GUARD, 0.0, 0.0) if (obj.type == 1 and GUARD.enabled) else None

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

    def update(self, z_xy, obj, locked=None):
        s = self.innovation_covariance()
        y = z_xy - H @ self.x
        k = self.p @ H.T @ np.linalg.inv(s)
        self.x = self.x + k @ y
        self.p = (np.eye(6) - k @ H) @ self.p
        self._clamp_state()
        self.hits += 1
        self.misses = 0
        self.obj = obj

        a = SIZE_YAW_EMA_ALPHA
        ema_x = (1 - a) * self.size_x + a * obj.size.x
        ema_y = (1 - a) * self.size_y + a * obj.size.y
        ema_z = (1 - a) * self.size_z + a * obj.size.z
        self.size_x = _clamp_size_change(self.size_x, ema_x)
        self.size_y = _clamp_size_change(self.size_y, ema_y)
        self.size_z = _clamp_size_change(self.size_z, ema_z)
        # yaw는 각도라 그냥 평균내면 -pi/+pi 경계에서 깨짐 - sin/cos으로 풀어서 블렌딩 후
        # 되돌리는 표준적인 각도 EMA 방식(원형 평균, circular mean) 사용.
        cos_blend = (1 - a) * math.cos(self.yaw) + a * math.cos(obj.yaw)
        sin_blend = (1 - a) * math.sin(self.yaw) + a * math.sin(obj.yaw)
        self.yaw = math.atan2(sin_blend, cos_blend)
        if locked is not None:
            # 터널/고속도로: 방향은 차선, 크기는 저장값으로 고정(EMA 로 따라가지 않는다)
            self.size_x, self.size_y, self.yaw = locked
        self.locked_now = locked is not None
        if self.guard is not None:
            self.guard.update(self.last_time, self.x[0], self.x[1], self.x[2], self.x[3])
            if self.guard.latched:
                # 서 있는 차로 고정되면 필터 속도도 0 으로 눌러서, 다음 예측이 위치를 흘려보내지 않게 한다
                self.x[2:6] = 0.0

    @property
    def pub_velocity(self):
        """발행할 (vx, vy, ax, ay). 보행자/비활성이면 필터 값 그대로."""
        if self.guard is None:
            return self.x[2], self.x[3], self.x[4], self.x[5]
        return self.guard.vx, self.guard.vy, self.guard.ax, self.guard.ay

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
        if self.guard is not None and self.guard.latched:
            self.x[2:6] = 0.0              # 서 있는 차는 안 보이는 동안에도 제자리에 둔다
        self.x[4] *= COAST_ACCEL_DECAY
        self.x[5] *= COAST_ACCEL_DECAY

    @property
    def confirmed(self):
        return self.hits >= MIN_HITS_TO_CONFIRM

    def is_confirmed(self, min_hits):
        return self.hits >= min_hits


class TrackingNode:
    def __init__(self):
        self.tracks = {}  # unique_id(카메라 track_id) -> Track
        self.pub = rospy.Publisher('/perception/tracked_objects', RecognizedObjectArray, queue_size=1)
        self.pedestrian_pub = rospy.Publisher('/perception/pedestrians', PedestrianTrackArray, queue_size=1)
        # 터널/고속도로에서는 차량 박스를 차선 방향 + 저장 크기 + 가까운 면 기준으로 고정한다(box_lock.py, 2026-10-27).
        self.lock_enabled = rospy.get_param('~lock_vehicle_box', True)
        # 차량 추적 속도의 급변 제한과 정지 고정(speed_guard.py, 2026-10-28)
        GUARD.enabled = rospy.get_param('~speed_guard', True)
        GUARD.a_up = rospy.get_param('~guard_a_up', GUARD.a_up)
        GUARD.a_down = rospy.get_param('~guard_a_down', GUARD.a_down)
        GUARD.warmup_hits = rospy.get_param('~guard_warmup_hits', GUARD.warmup_hits)
        GUARD.window_s = rospy.get_param('~guard_window_s', GUARD.window_s)
        GUARD.static_disp = rospy.get_param('~guard_static_disp', GUARD.static_disp)
        GUARD.release_disp = rospy.get_param('~guard_release_disp', GUARD.release_disp)
        self.axis = None            # 전역경로 접선 계산기(/global_path 를 받으면 생긴다)
        self.ego = None             # (x, y) 자차 위치 - 가까운 면이 어느 쪽인지 정하는 데 쓴다
        self.in_tunnel = False
        self.in_highway = False
        self._lock_prev = False
        rospy.Subscriber('/global_path', Path, self._on_global_path, queue_size=1)
        rospy.Subscriber('/odom', Odometry, self._on_odom, queue_size=1)
        rospy.Subscriber('/localization/gps_shadow', Bool, lambda m: setattr(self, 'in_tunnel', bool(m.data)), queue_size=1)
        self.tunnel_ped_min_hits = rospy.get_param('~tunnel_ped_min_hits', TUNNEL_PEDESTRIAN_MIN_HITS)
        # 터널 안에서는 보행자 트래킹을 하지 않고 이번 프레임에 인지된 사람만 내보낸다 (False 면 위의 tunnel_ped_min_hits 방식).
        self.tunnel_ped_raw = rospy.get_param('~tunnel_ped_raw', True)
        rospy.Subscriber('/zone/unlimited', Bool, lambda m: setattr(self, 'in_highway', bool(m.data)), queue_size=1)
        rospy.Subscriber('/perception/recognized_objects_global', RecognizedObjectArray,
                          self._on_objects, queue_size=1)

    def _on_global_path(self, msg):
        pts = [(p.pose.position.x, p.pose.position.y) for p in msg.poses]
        axis = box_lock.PathAxis(pts)
        if axis.valid():
            self.axis = axis
            rospy.loginfo('[tracking] 전역경로 %d점 수신 - 터널/고속도로 차량 박스 고정 준비', len(pts))

    def _on_odom(self, msg):
        self.ego = (msg.pose.pose.position.x, msg.pose.pose.position.y)

    def _min_hits(self, tr):
        """이 트랙을 확정하는 데 필요한 연속 매칭 횟수. 터널 안의 보행자만 줄이고(tunnel_ped_min_hits), 나머지는 MIN_HITS_TO_CONFIRM."""
        if self.in_tunnel and tr.obj.type == TYPE_PEDESTRIAN:
            return self.tunnel_ped_min_hits
        return MIN_HITS_TO_CONFIRM

    def _lock_active(self):
        return self.lock_enabled and self.axis is not None and self.ego is not None and (self.in_tunnel or self.in_highway)

    def _locked_measurement(self, det, tr_lock):
        """차량 detection 하나를 고정 규칙으로 바꾼다. 반환 (center_xy, (size_x, size_y, yaw))."""
        axis_yaw = self.axis.yaw_at(det.center.x, det.center.y)
        cx, cy, ln, wd, yaw = box_lock.lock_measurement(det.center.x, det.center.y, det.size.x, det.size.y, det.yaw,
                                                          self.ego[0], self.ego[1], axis_yaw, tr_lock)
        return np.array([cx, cy]), (ln, wd, yaw)

    def _on_objects(self, msg):
        stamp = msg.header.stamp.to_sec()
        # 카메라+라이다 둘 다 인식된 것(보행자=0, NPC차량=1)만 트래킹 (2026-08-15 결정) -
        # class_name="unknown"(라이다만 잡히고 카메라 매칭 안 된 정적장애물류, type=2)은
        # 애초에 대상에서 제외. unique_id<=0은 object_fusion_node에서 카메라 매칭이 아예
        # 안 됐거나(이론상 여기 안 들어옴) ByteTrack이 아직 ID를 못 준 경우 - ID 없이는
        # 트랙 키로 쓸 수 없으니 이번 프레임은 스킵(진짜 물체면 다음 프레임에 ID 받아서
        # 다시 들어옴). 비현실적으로 큰(옆 구조물과 합쳐졌을 가능성이 높은) detection도
        # 통째로 제외 - 진짜 트랙은 이 프레임만 "놓친 것"으로 처리되고 예측으로 코스팅함.
        detections = [d for d in msg.objects
                      if d.type in (0, 1)
                      and d.unique_id > 0
                      and d.size.x <= MAX_PLAUSIBLE_LENGTH_M
                      and d.size.y <= MAX_PLAUSIBLE_WIDTH_M
                      and max(d.size.x, d.size.y) >= MIN_PLAUSIBLE_DIM_M]

        for tr in self.tracks.values():
            tr.predict(stamp)

        seen_ids = set()
        lock_on = self._lock_active()
        if lock_on != self._lock_prev:
            # 터널/고속도로를 드나들 때 박스 계산 방식이 바뀌어 중심이 1~2 m 튀므로, 기존 트랙을 버리고 새 방식으로 다시 시작한다
            # (안 그러면 그 순간이 속도 수십 km/h 로 읽힌다).
            self.tracks = {}
            self._lock_prev = lock_on
        for det in detections:
            tid = det.unique_id
            seen_ids.add(tid)
            z = np.array([det.center.x, det.center.y])
            locked = None
            if tid in self.tracks:
                tr = self.tracks[tid]
                if lock_on and det.type == 1:
                    z, locked = self._locked_measurement(det, tr.lock)
                tr.update(z, det, locked)
            else:
                tr_lock = box_lock.LockState()
                if lock_on and det.type == 1:
                    z, locked = self._locked_measurement(det, tr_lock)
                tr = Track(tid, z[0], z[1], stamp, det)
                tr.lock = tr_lock
                if locked is not None:
                    tr.size_x, tr.size_y, tr.yaw = locked
                    tr.locked_now = True
                self.tracks[tid] = tr

        for tid, tr in self.tracks.items():
            if tid not in seen_ids:
                tr.mark_missed()

        self.tracks = {tid: tr for tid, tr in self.tracks.items() if tr.misses <= MAX_MISSES}

        self._publish(msg.header)
        if self.in_tunnel and self.tunnel_ped_raw:
            self._publish_pedestrians_raw(msg, stamp)
        else:
            self._publish_pedestrians(msg.header, stamp)

    def _publish_pedestrians_raw(self, msg, stamp):
        """터널 전용: 트래킹(확정 횟수/놓침 유지/칼만) 없이 이번 프레임에 인지된 사람만 그대로 내보낸다 (2026-10-29, ped_tunnel_2132).
        융합이 사람을 놓치면 트랙이 5프레임 뒤 지워졌는데, 그 뒤에도 하류의 보행자 필터가 마지막 위치를 유령으로 들고 있어 사람이 지나간 뒤에도 정지했다.
        여기서는 이번 프레임에 안 보이면 아예 안 내보낸다. 속도는 모른다(0). unique_id 는 참고용이라 0 이하여도 된다."""
        out = PedestrianTrackArray()
        out.header = msg.header
        out.header.frame_id = 'odom'
        for d in msg.objects:
            if d.type != TYPE_PEDESTRIAN:
                continue
            if max(d.size.x, d.size.y) < MIN_PLAUSIBLE_DIM_M or d.size.x > MAX_PLAUSIBLE_LENGTH_M or d.size.y > MAX_PLAUSIBLE_WIDTH_M:
                continue
            has_lidar = d.num_points > 0
            has_camera = d.confidence > 0.0
            if has_lidar and has_camera:
                source = PedestrianTrack.SOURCE_FUSED
            elif has_camera:
                source = PedestrianTrack.SOURCE_CAMERA
            else:
                source = PedestrianTrack.SOURCE_LIDAR
            pt = PedestrianTrack()
            pt.id = d.unique_id
            pt.x, pt.y = d.center.x, d.center.y
            pt.vx, pt.vy = 0.0, 0.0
            pt.radius = max(max(d.size.x, d.size.y) / 2.0, DEFAULT_PEDESTRIAN_RADIUS_M)
            pt.confidence = d.confidence
            pt.source = source
            pt.age = 0.0
            out.pedestrians.append(pt)
        self.pedestrian_pub.publish(out)

    def _publish_pedestrians(self, header, stamp):
        out = PedestrianTrackArray()
        out.header = header
        out.header.frame_id = 'odom'
        for tr in self.tracks.values():
            if not tr.is_confirmed(self._min_hits(tr)) or tr.obj.type != TYPE_PEDESTRIAN:
                continue
            has_lidar = tr.obj.num_points > 0
            has_camera = tr.obj.confidence > 0.0
            if has_lidar and has_camera:
                source = PedestrianTrack.SOURCE_FUSED
            elif has_camera:
                source = PedestrianTrack.SOURCE_CAMERA
            else:
                source = PedestrianTrack.SOURCE_LIDAR

            radius = max(tr.size_x, tr.size_y) / 2.0
            if radius <= 0.0:
                radius = DEFAULT_PEDESTRIAN_RADIUS_M

            pt = PedestrianTrack()
            pt.id = tr.id
            pt.x, pt.y = tr.x[0], tr.x[1]
            pt.vx, pt.vy = tr.x[2], tr.x[3]
            pt.radius = radius
            pt.confidence = tr.obj.confidence
            pt.source = source
            pt.age = stamp - tr.first_seen
            out.pedestrians.append(pt)
        self.pedestrian_pub.publish(out)

    def _publish(self, header):
        out = RecognizedObjectArray()
        out.header = header
        out.header.frame_id = 'odom'
        for tr in self.tracks.values():
            if not tr.is_confirmed(self._min_hits(tr)):
                continue
            obj = RecognizedObject()
            obj.class_name = tr.obj.class_name
            obj.confidence = tr.obj.confidence
            obj.type = tr.obj.type
            obj.center.x, obj.center.y, obj.center.z = tr.x[0], tr.x[1], tr.obj.center.z
            obj.size.x, obj.size.y, obj.size.z = tr.size_x, tr.size_y, tr.size_z
            obj.yaw = tr.yaw
            obj.distance = tr.obj.distance
            obj.num_points = tr.obj.num_points
            obj.unique_id = tr.id
            vx, vy, ax, ay = tr.pub_velocity
            obj.velocity.x, obj.velocity.y, obj.velocity.z = vx, vy, 0.0
            obj.acceleration.x, obj.acceleration.y, obj.acceleration.z = ax, ay, 0.0
            out.objects.append(obj)
        self.pub.publish(out)


def main():
    rospy.init_node('tracking_node')
    TrackingNode()
    rospy.spin()


if __name__ == '__main__':
    main()
