# 2026 CARSA Autonomous Driving

MORAI SIM: Drive 시뮬레이터 위에서 동작하는 자율주행 스택 (인지 · 위치추정 · 판단 · 제어).
2026 MOLIT(국토교통부) 자율주행 경진대회, K-City 코스 기준으로 개발됨.

## 목차
- [개요](#개요)
- [팀 소개](#팀-소개)
- [시스템 아키텍처](#시스템-아키텍처)
- [패키지 구성](#패키지-구성)
- [개발 환경](#개발-환경)
- [설치 및 빌드](#설치-및-빌드)
- [실행 방법](#실행-방법)
- [노드 설명](#노드-설명)
- [주요 기능](#주요-기능)
  - [위치추정 (Localization)](#위치추정-localization)
  - [제어 (Control)](#제어-control)
  - [인지 (Perception)](#인지-perception)
- [경로/맵 데이터](#경로맵-데이터)
- [트러블슈팅](#트러블슈팅)
- [참고자료](#참고자료)

---

## 개요

**2026 MOLIT(국토교통부) 자율주행 경진대회** 참가를 위한 스택. MORAI SIM: Drive로 K-City 코스를
시뮬레이션하고, GPS/IMU/카메라/라이다로 인지·위치추정한 뒤 전역경로를 따라 완주하면서 신호등·
보행자·정적장애물·선행차량 등 미션을 처리하는 것이 목표.

> 아래 내용 중 정확한 대회 일정/세부 규정은 팀에서 최신 공고 기준으로 채워 넣을 것.

## 팀 소개

<!-- 팀명, 정확한 역할 분담은 팀에서 채워 넣을 것. 아래는 git 커밋 이력을 기준으로 뽑은
     추정치라 부정확할 수 있음 - 각자 확인 후 고쳐둘 것. -->

| 담당 | 주요 작업 영역(커밋 이력 기준) |
|---|---|
| Minki (Minki-Choi6-fm) | 전체 통합, `morai_msgs` 메시지 정의, 위치추정/제어/launch 정리 |
| seungyeon | `planning`(lattice/ACC/도로경계 게이트), RViz 설정 |
| sson1127 | `perception`(라이다 클러스터링/트래킹/캘리브레이션), `udp_bridge` |
| yeonsoo (KimYeonsoo01) | `perception` |
| minjjun | YOLO 학습용 데이터셋 수집/라벨링 |
| woonggook | (브랜치 `woonggook`으로 참여 - UDP 패킷 순서/드롭 이슈 조사 등) |
| lucia | 문서 |

## 시스템 아키텍처

```
GPS/IMU/속도계 ──┐
                  ├─> localization_node(전처리) ─> navsat_transform ─> EKF ─> /odom ──┐
카메라 ──> camera_detection_node(YOLO) ──┐                                             │
라이다 ──> lidar_node(DBSCAN+OBB) ───────┼─> object_fusion ─> global_transform ─> tracking ─> object_topic_adapter ─> /Object_topic
                                          │                        (tf: lidar->base_link->odom, EKF 위 /odom 사용)     │
                                          └───────────────────────────────────────────────────────────────────────────┤
                                                                                                                        ▼
                                                                    path_tracker(/local_path) ─> lattice_planner(회피) ─┐
                                                                    acc_planner + behavior_fsm(/target_velocity) ──────┼─> vehicle_control ─> /ctrl_cmd ─> UDP -> MORAI
                                                                                                                        ┘
```

전부 `udp_bridge`(UDP ↔ ROS)를 통해 MORAI 시뮬레이터와 통신한다.

## 패키지 구성

| 패키지 | 역할 |
|---|---|
| `autonomous_driving` | 메인 스택. `src/control`(제어), `src/localization`(위치추정), `src/perception`(인지, 전부 Python), `src/planning`(판단/회피/속도결정, C++ 노드 + Python 도구) |
| `morai_msgs` | MORAI 공식 배포 메시지/서비스 정의(벤더 코드) + 이 팀이 만든 인지 메시지(`Detection2D`, `RecognizedObject` 등) |
| `udp_bridge` | MORAI ↔ ROS UDP 브릿지(`udp_bridge.py`) + 시각화 보조 노드(`ego_viz.py`) |

`autonomous_driving/src/planning`은 다시 다음처럼 나뉜다:
- `nodes/` — 실제 rosrun/roslaunch 되는 python 노드 (`path_tracker.py`, `estop.py`, `object_topic_adapter.py`)
- `tools/` — 진단/분석용 스크립트 (`diag_*`, `analyze_*`, `lap_logger.py`, `build_lane_table.py`)
- `test/` — C++ gtest + ROS 없이 도는 python 단위테스트
- `lib/` — 위 python들이 공유하는 순수 로직 모듈

## 개발 환경

- OS: Ubuntu 20.04
- ROS: Noetic
- 시뮬레이터: MORAI SIM: Drive (K-City 맵, `2026_molit_comp_sample_scene` 시나리오 기준)
- C++17, Eigen3, OpenCV
- Python: 시스템 기본 3.8. `camera_detection_node.py`(YOLO)만 GPU에 따라 별도 처리
  (Blackwell 계열처럼 cu128 전용 커널이 필요한 GPU는 `/opt/yolo39`(Python 3.9 venv)를 쓰고,
  그 venv가 없는 머신은 자동으로 시스템 파이썬으로 폴백 - `scripts/run_camera_detection_39.sh` 참고)
- 주요 파이썬 의존성: `ultralytics`(YOLO), `torch`, `opencv-python`, `scikit-learn`(DBSCAN),
  `scipy`(헝가리안 매칭/카이제곱 게이팅), `numpy`
- 주요 ROS 의존성: `robot_localization`(기본 미설치, 별도 설치 필요), `tf2_ros`, `cv_bridge`

## 설치 및 빌드

```bash
# 1. robot_localization (apt 기본 저장소엔 없을 수 있음 - 로컬에 없으면 아래로 설치)
sudo apt install ros-noetic-robot-localization

# 2. 워크스페이스 클론 후 빌드
cd ~/catkin_ws/src
git clone <repo-url> .
cd ~/catkin_ws
catkin_make
source devel/setup.bash
```

파이썬 인지 노드들(`ultralytics`, `scikit-learn`, `scipy` 등)은 시스템 파이썬에 미리 깔려있어야
한다. GPU가 Blackwell 계열(RTX 50xx 등)이면 `/opt/yolo39`에 Python 3.9 + cu128 PyTorch venv를
별도로 준비할 것 (없어도 시스템 파이썬으로 자동 폴백되지만, 그 경우 그 파이썬에 위 패키지들이
깔려 있어야 한다).

## 실행 방법

**터미널 1 — MORAI ↔ ROS 브릿지 (roscore를 이 터미널이 아니라 별도로 먼저 띄워둘 것, 아래 참고)**
```bash
roscore &                     # 반드시 아래 launch보다 먼저, 별도로 띄워서 계속 살려둘 것
rosrun udp_bridge udp_bridge.py
```
> ⚠️ `roscore`를 따로 안 띄우고 바로 아래 launch를 실행하면, launch가 자기 마스터를 새로 켜서
> 소유하게 된다. 그 상태에서 launch만 껐다 켰다 하면 그때마다 마스터가 다시 태어나서
> `udp_bridge`가 매번 고아가 된다(재시작해야 함). 항상 `roscore`를 먼저, 별도로 띄워둘 것.

**터미널 2 — 자율주행 스택 전체 (위치추정 + 인지 + 판단 + 제어 + RViz)**
```bash
roslaunch autonomous_driving autonomous_driving.launch
```
인자 없이 실행하면 실주행 기본 조합(`controller:=external`, `perception:=true`, `acc:=true`)이 뜬다.

주요 인자:
| 인자 | 기본값 | 설명 |
|---|---|---|
| `controller` | `external` | `external`=`vehicle_control`(C++) / `internal`=`path_tracker.py` 자체 제어 |
| `perception` | `true` | `false`면 `mock_obstacle_pub`(가짜 정적장애물)으로 대체 |
| `acc` | `true` | `false`면 `path_tracker.py` 자체 고정속도(20km/h)로 주행 |
| `waypoint_csv` | `path/path_smooth_closed.csv` | 따라갈 전역경로 |

**그 외 보조 launch**
- `localization_test.launch` — 위치추정 파이프라인만 따로 띄워 `/odom` 확인용
- `perception.launch` — `autonomous_driving.launch`가 내부에서 include (단독 실행도 가능)

## 노드 설명

| 노드 | 구독 | 발행 | 비고 |
|---|---|---|---|
| `localization_node` | `/gps`, `/imu`, `/ego_status`, `/sim_rate` | `/gps/fix`, `/imu/ekf`, `/odom/wheel_speed` | GPS/IMU/속도계 전처리 + 시뮬 배속(r) 보정 |
| `navsat_transform_node`, `ekf_localization_node` | 위 전처리 결과 | `/odom`, `/odometry/gps` | robot_localization 표준 노드 |
| `sim_rate_estimator` | `/imu`, `/ego_status`, `/odometry/gps` | `/sim_rate` | MORAI 시뮬 배속(r) 추정 |
| `lidar_node.py` | `/lidar/points`, `/imu` | `/lidar/clusters` | DBSCAN 클러스터링 + L-shape OBB |
| `camera_detection_node.py` | `/camera1/image_jpeg/compressed` | `/camera1/detections` | YOLO 2D 탐지 |
| `object_fusion_node.py` | 위 둘 | `/perception/recognized_objects` | 라이다+카메라 매칭 |
| `global_transform_node.py` | 위 | `/perception/recognized_objects_global` | 라이다 프레임 → odom 프레임 |
| `tracking_node.py` | 위(global) | `/perception/tracked_objects` | 칼만필터 트래킹 (차/사람만) |
| `object_topic_adapter.py` | tracked + global(정적물) | `/Object_topic` | Planning 인터페이스로 변환 |
| `path_tracker.py` | `/ego_status`, `/odom`, `/target_velocity`, `/lattice_path` | `/local_path`, `/global_path`, (`/ctrl_cmd`, internal일 때만) | 경로 공급원 (항상 필요) |
| `lattice_planner` | `/local_path`, `/Object_topic`, `/odom` | `/lattice_path`, `/speed_limit/avoid` | 회피 경로 생성 |
| `acc_planner` | `/local_path`, `/Object_topic`, `/odom` | `/speed_limit/acc` | 크루즈+곡률+앞차추종 상한 |
| `behavior_fsm` | `/speed_limit/*` | `/target_velocity` | 여러 속도 상한 중 min() 선택 + 상승률 제한 |
| `vehicle_control` | `/odom`, `/imu`, `/lattice_path`, `/target_velocity` | `/ctrl_cmd` | Pure Pursuit + PID 최종 제어 (external 모드) |

## 주요 기능

### 위치추정 (Localization)

GPS(위경도)+IMU+차량 속도계를 `robot_localization`(`navsat_transform_node` + `ekf_localization_node`)으로
융합해 `/odom`(map 프레임과 항등 변환된 odom 프레임, ENU)을 만든다. `localization_node.cpp`가 그 앞단
전처리(공분산 채우기, 적응형 노이즈 추정, GPS 전송지연 보정, 시뮬 배속 보정)를 전담하고, 실제 융합
계산 자체는 표준 `robot_localization` 노드가 한다. 대회 규정 채널(9109)은 위치를 안 주므로, 위치는
전량 GPS+IMU 융합으로만 구한다.

### 제어 (Control)

`vehicle_control.cpp` 하나가 담당. 곡률 기반으로 미리 계산해둔 연속 속도 프로파일(직선/커브 하드코딩이
아니라 `v = sqrt(횡가속도한계/곡률)` 공식 기반) + 곡률 적응형 Pure Pursuit lookahead + PID 종방향 제어.
조향은 Pure Pursuit(피드백) + 곡률 feedforward + heading 피드백 + lateral(Stanley류) 피드백을 합산해서
낸다.

### 인지 (Perception)

라이다(DBSCAN 클러스터링 + L-shape fitting으로 방향 있는 박스 추정) + 카메라(YOLO, 차/사람 파인튜닝)를
캘리브레이션 기반으로 융합하고, 칼만필터(등가속도 모델)로 프레임 간 추적한다. 카메라와 매칭 안 된
라이다 클러스터도 "정적장애물"로 절대 드롭하지 않고 유지한다.

## 경로/맵 데이터

- `autonomous_driving/path/path_smooth_closed.csv` — **공식 전역경로**(대회 배포본 기준, 폐루프,
  x,y,z,yaw). `vehicle_control`/`path_tracker` 등 전부 이 파일 하나만 본다.
- `autonomous_driving/map/` — MGeo 데이터. `lane_table.csv`(런타임에 실제로 쓰임 - `lattice_planner`가
  옆 차로 유무 판정에 사용)는 `mapping_result.csv` + `link_set.json`을 `build_lane_table.py`로 합쳐
  만든 것.

## 트러블슈팅

- **`roscore`를 따로 안 띄우고 launch부터 실행했다** → launch가 자기 마스터를 켜서 소유하게 되고,
  그 launch를 재시작할 때마다 마스터가 새로 태어나 `udp_bridge`(별도 터미널)가 고아가 된다. 증상:
  `/gps /imu /ego_status`에 publisher가 안 잡힘 → `/odom`이 안 나옴 → 차가 안 움직임. 해결: `roscore`를
  먼저 별도로 띄우고, `udp_bridge`/`autonomous_driving.launch` 둘 다 그 위에 얹을 것.
- **차가 갑자기 급브레이크를 밟는다 / 코너에서 이상하게 튄다** → 아직 조사 중.
- **터널 등 GPS 음영구간 대응** → 아직 구현 안 됨.
- **YOLO(`camera_detection_node`)가 안 뜬다** → `/opt/yolo39`가 없는 머신에서는 시스템 파이썬으로
  자동 폴백되는데, 그 파이썬에 `torch`/`ultralytics`가 없으면 그 자리에서 죽는다.
- **신호등 대응 노드 없음** — 아직 미구현(추가 예정).

## 참고자료

- [MORAI SIM 공식 문서](https://help-morai-sim.scrollhelp.site/)
- [MORAI-ROS_morai_msgs](https://github.com/MORAI-Autonomous/MORAI-ROS_morai_msgs)
- [robot_localization (ROS Wiki)](http://wiki.ros.org/robot_localization)
