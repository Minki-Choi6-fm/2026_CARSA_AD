# PedestrianTrack.msg
#   tracking_node.py가 보행자(type=0)만 추려서 내는 경량 인터페이스. Planning이
#   "사람이 인지되면 그 즉시 감속"에 쓰는 전용 명세(2026-10-06, Planning 요청) -
#   이 대회는 사람이 인지 가능 거리 안으로 들어오면 바로 튀어나오는 구조라 사람
#   클래스 자체를 신뢰하고(오검출 거의 없음), 기존 RecognizedObject(박스 크기/yaw 등
#   불필요한 필드 포함)보다 필요한 것만 담아 넘김. frame: odom(전역), tracking_node의
#   /perception/recognized_objects_global과 동일 좌표계.

uint8 SOURCE_CAMERA = 1   # 카메라만 봄
uint8 SOURCE_LIDAR  = 2   # 라이다만 봄
uint8 SOURCE_FUSED  = 3   # 둘 다 봄

int32   id           # 트래킹 id. 같은 사람이면 계속 유지
float64 x            # 위치 [m]
float64 y
float64 vx           # 속도 [m/s]
float64 vy
float32 radius       # 몸이 차지하는 반경 [m]. 모르면 0.4
float32 confidence   # 0~1
uint8   source       # SOURCE_* 중 하나
float32 age          # 이 id 를 처음 본 뒤 지난 시간 [s]
