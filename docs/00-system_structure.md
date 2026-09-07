# 시스템 구조 정리

> 기준: `main` 1662b9e (2026-09-06) / `yeonsoo` 53822e4 · 2026-09-07 갱신
>
> 이 문서는 **실제 코드에서 확인된 것만** 적는다. 기능 기준으로 추정한 이름은 쓰지 않는다.
> 마지막 절(6장)에 중복·미사용 항목과 **변경을 최소화한 정리안**을 따로 모았다.
>
> **2026-09-07 갱신 안내.** 원문은 `main` 3a31856(9/4) 기준이었다. 그 뒤 9/5~9/6 의
> Package refactoring 으로 구조가 바뀌어, 1·4·5장의 사실 서술을 현재 코드에 맞게 고쳤다.
> **6장의 중복 항목 8건 중 6건(6.1~6.6)이 그 refactoring 으로 해결됐다.** 6장은 원문을
> 남기고 각 항목에 처리 상태만 달았다 - 그 개편이 왜 필요했는지의 기록이기 때문이다.

---

## 1. 패키지 구성

catkin 워크스페이스에 패키지 3개가 있다 (2026-09-05 에 `sim_rate` 가 흡수되어 4개 → 3개).

| 패키지 | 역할 | 비고 |
| --- | --- | --- |
| `udp_bridge` | MORAI UDP ↔ ROS 토픽 변환 | Python 노드 2개 |
| `autonomous_driving` | 인지 · 위치추정 · 계획 · 제어 전부 | 원래 별도였던 `path_tracking` 패키지를 `src/planning/` 으로 병합한 상태 |
| `morai_msgs` | MORAI 공식 메시지 정의 + **우리 커스텀 메시지** | 2026-09-05 에 `autonomous_driving/msg/` 6개가 이쪽으로 이관됨 |

> ~~`sim_rate`~~ 는 2026-09-05 에 `autonomous_driving` 으로 흡수되고 삭제됐다.
> 배속 추정은 `src/localization/sim_rate_estimator.cpp`, 배속 적용은 `localization_node`
> 내부, TF·config 는 `autonomous_driving.launch` / `config/` 로 옮겨졌다. 6.1 참고.

`autonomous_driving` 내부 디렉터리 규칙은 바꾸면 경로 로딩이 깨진다.

```
autonomous_driving/
  config/          ekf.yaml, navsat_transform.yaml
  launch/          autonomous_driving.launch, localization_test.launch, perception.launch
  map/             MGeo (link_set/node_set/global_info) + lane_table.csv
  path/            path_smooth_closed.csv   ← 전역경로는 이 한 벌뿐 (6.6)
  scripts/         run_camera_detection_39.sh
  src/control/
  src/localization/
  src/perception/
  src/planning/    *.cpp · nodes/ · tools/ · lib/ · test/ · include/planning/
```

> `msg/` 는 없어졌다. 커스텀 메시지 6개는 `morai_msgs/msg/` 로 옮겨졌다 (2026-09-05).

> **`src/planning/` 의 네 폴더는 반드시 형제여야 한다.** `nodes/` `tools/` `test/` 의
> 스크립트가 `dirname(dirname(__file__))` 로 `lib/` 를 찾기 때문이다.
>
> | 폴더 | 무엇 |
> | --- | --- |
> | `nodes/` | 실제 `rosrun`/`roslaunch` 되는 python 노드 |
> | `tools/` | 진단·분석 스크립트 (launch 에 안 걸림) |
> | `test/` | C++ gtest + ROS 없이 도는 python 단위테스트 |
> | `lib/` | 위 셋이 공유하는 순수 로직 모듈 |

### 1.1 `src` 만으로는 실행이 안 된다

패키지를 옮기거나 재구성할 때 놓치기 쉬운 부분이다. 아래 다섯 갈래가 `src` 밖에 있고,
이게 없으면 빌드도 주행도 안 된다.

| 필요한 것 | 위치 | 없으면 |
| --- | --- | --- |
| 빌드 설정 | `CMakeLists.txt`, `package.xml`, **`morai_msgs/msg/*.msg`** | catkin 이 패키지로 인식 못 함. 메시지 헤더가 없어 컴파일부터 실패 |
| 노드 기동 | `autonomous_driving/launch/*.launch` | 노드 여러 개를 순서·파라미터·TF 맞춰 띄울 방법이 없음. **`base_link→lidar` TF 는 launch 에만 정의돼 있고 소스 코드 어디에도 없다** |
| 런타임 데이터 | `config/*.yaml`(EKF 튜닝), `path/*.csv`(경로), `map/*`(MGeo·차로표) | 빌드는 되지만 갈 경로도, EKF 튜닝값도 없음 |
| MORAI 연동 패키지 | `udp_bridge/` 전체 — 이 패키지의 `src/` 는 빈 플레이스홀더고 실코드는 `scripts/` 에 있다 | MORAI 와 통신할 방법 자체가 없음 |

즉 `autonomous_driving/src/{control,localization,perception,planning}` 만 떼어가면
이 다섯 갈래가 전부 함께 빠진다.

---

## 2. 전체 데이터 흐름

```mermaid
flowchart LR
    MORAI["MORAI<br/>Simulator"] <--> BR["udp_bridge"]
    BR --> PER["Perception"]
    BR --> LOC["Localization<br/>(+ robot_localization)"]
    LOC --> PER
    PER --> PLN["Planning"]
    LOC --> PLN
    PLN --> CTL["Control"]
    CTL --> BR
```

`Localization → Perception` 화살표가 있는 이유: `global_transform_node` 가 물체를 전역 좌표로
옮길 때 `odom → base_link` TF 를 쓰는데, 그 TF 는 `ekf_localization_node` 가 낸다.
위치추정이 죽으면 인지도 조용히 멈춘다.

---

## 3. MORAI ↔ ROS 통신 — `udp_bridge`

노드명 `udp_bridge` (`udp_bridge/scripts/udp_bridge.py`).

### 발행

| 토픽 | 타입 | 내용 |
| --- | --- | --- |
| `/ego_status` | `morai_msgs/EgoVehicleStatus` | 자차 속도·헤딩·조향각. **velocity 단위는 km/h** |
| `/gps` | `morai_msgs/GPSMessage` | NMEA 0183(GPRMC/GPGGA) 파싱 결과 |
| `/imu` | `sensor_msgs/Imu` | 자세·각속도·가속도 |
| `/camera1/image_jpeg/compressed` | `sensor_msgs/CompressedImage` | 전방 — 객체 인식용 |
| `/camera2`, `/camera3` `/image_jpeg/compressed` | 〃 | 추가 카메라 |
| `/camera4/image_jpeg/compressed` | 〃 | **차선 인지 전용** (`yeonsoo` 브랜치가 구독) |
| `/lidar/points` | `sensor_msgs/PointCloud2` | VLP-16 디코딩 + 모션 왜곡 보정 완료 |
| `/CollisionData` | `morai_msgs/CollisionData` | 충돌 감지 (회피 검증 자동화용) |
| `/ego_link_id` | `std_msgs/String` | MGeo 링크 ID |

### 구독

| 토픽 | 타입 | 처리 |
| --- | --- | --- |
| `/ctrl_cmd` | `morai_msgs/CtrlCmd` | **그대로 보내지 않는다.** 조향각을 `STEER_RATIO_CORRECTION(0.70)` 으로 나눠 보정한 뒤 UDP 전송 |

### 브릿지가 하는 "숨은 처리" 두 가지

문서에서 빠지기 쉬운데, 빠지면 아래 단계가 설명되지 않는다.

1. **GPS 스탬프 되감기** — 패킷 도착 시각이 아니라 `now - 0.30초` 로 스탬프를 찍는다.
   MORAI 의 전송 지연(실측 0.30초)을 빼지 않으면 EKF 가 현재 위치를 0.3초 전 지점으로
   끌어당긴다(11 m/s 에서 3.4 m). `ekf.yaml` 의 `smooth_lagged_data: true` 와 세트다.
2. **LiDAR 모션 왜곡 보정** — 한 바퀴(약 100 ms) 도는 동안 차가 움직인 만큼을
   스캔 마지막 시점 기준으로 되돌린다. 전방속도는 `/ego_status`(km/h → m/s 환산),
   요레이트는 `/imu` 에서 가져온다.

### 포트

| 항목 | 포트 | 비고 |
| --- | --- | --- |
| 제어 명령 송신 | 9093 | |
| Ego 상태 수신 | **9109** (기본) | 대회 규정 채널. `position` 이 0,0,0 으로 온다 |
| 〃 (진단용) | 9111 | ground truth. **제출본에 쓰면 실격**. `_ego_info_port:=9111` 로만 전환 |
| GPS / IMU | 2503 / 2505 | |
| Camera 1~4 | 2507 / 2509 / 2511 / 2513 | |
| LiDAR | 2501 | |
| Collision | 9092 | |

---

## 4. 레이어별 노드 정리

### 4.1 Localization

**우리 노드는 `/odom` 을 내지 않는다.** 센서 전처리만 하고, 실제 융합과 `/odom`·TF 발행은
`robot_localization` 의 두 노드가 한다.

```
/gps        ─┐
/imu        ─┤─> localization_node ─> /gps/fix
/ego_status ─┘                        /imu/ekf
                                      /odom/wheel_speed ─┐
/gps/fix + /imu/ekf + /odom ─> navsat_transform_node ─> /odometry/gps
                                                          │
/imu/ekf + /odometry/gps + /odom/wheel_speed ─> ekf_localization_node ─> /odom + TF
```

| 노드 | 패키지 | 구독 | 발행 |
| --- | --- | --- | --- |
| `localization_node` | `autonomous_driving` | `/gps` `/imu` `/ego_status` `/sim_rate` | `/gps/fix` `/imu/ekf` `/odom/wheel_speed` |
| `sim_rate_estimator` | `autonomous_driving` | `/imu` `/ego_status` `/odometry/gps` | `/sim_rate` |
| `navsat_transform_node` | `robot_localization` | `/gps/fix` `/imu/ekf` `/odom` | `/odometry/gps` |
| `ekf_localization_node` | `robot_localization` | `/imu/ekf` `/odometry/gps` `/odom/wheel_speed` | `/odom`, `odom→base_link` TF |

`localization_node` 가 하는 일은 사실상 **공분산 채우기**다. MORAI 원본 IMU 는 covariance 가
전부 0 으로 와서, 그대로 두면 EKF 가 IMU 를 과신한다.

정적 TF 는 런치가 낸다: `map→odom`, `base_link→gps`, `base_link→lidar`.

> **`/localization/state` 와 "경로상 진행거리 s" 계산은 이 레이어에 없다.**
> 2026-08-08 에 `localization_node.cpp` 에서 제거됐다("제어 관심사지 로컬라이제이션이 아님").
> 그 역할은 planning 의 `path_tracker.py`(PathManager)와 control 의 `vehicle_control.cpp` 가 각자 한다.

### 4.2 Perception

```
/lidar/points ─> lidar_node ────────────┐
                                        ├─> object_fusion_node ─> /perception/recognized_objects
/camera1/…    ─> camera_detection_node ─┘                                    │  (lidar 프레임)
                                                                             ▼
                              global_transform_node ─> /perception/recognized_objects_global
                                                                             │  (odom 프레임)
                                                                             ▼
                                          tracking_node ─> /perception/tracked_objects
```

| 노드 | 구독 | 발행 |
| --- | --- | --- |
| `lidar_node` | `/lidar/points` `/imu` | `/lidar/clusters` `/lidar/filtered_points` `/lidar/cluster_markers` |
| `camera_detection_node` | `/camera1/image_jpeg/compressed` | `/camera1/detections` `/camera1/detections/compressed` |
| `object_fusion_node` | `/lidar/clusters` + `/camera1/detections` (시각 동기화, slop 0.05 s) | `/perception/recognized_objects` |
| `global_transform_node` | `/perception/recognized_objects` + TF | `/perception/recognized_objects_global` |
| `tracking_node` | `/perception/recognized_objects_global` | `/perception/tracked_objects` |
| `calibration_check_node` | 위 결과 + 카메라 | `/perception/calibration_check/compressed` (디버그, 기본 꺼짐) |

주의할 점:

- `object_fusion_node` 는 라이다와 카메라를 **둘 다 기다린다**(`ApproximateTimeSynchronizer`).
  `camera:=false` 로 카메라를 끄면 그 뒤 단계가 전부 멈춘다.
- `tracking_node` 는 **차(type=1)·사람(type=0)만** 추적한다. 정적장애물(type=2)은
  `recognized_objects_global` 에서 어댑터가 직접 가져간다.
- `camera_detection_node` 는 Python 3.9 로 돌려야 해서 `.py` 가 아니라
  래퍼 셸(`run_camera_detection_39.sh`)로 띄운다.

#### 차선 · 신호등 (`yeonsoo` 브랜치에만 있음)

| 노드 | 구독 | 발행 |
| --- | --- | --- |
| `lane_binarize` | `/camera4/image_jpeg/compressed` | `/lane_pixels` `/lane_mask/compressed` `/lane_binarize_debug/compressed` |
| `lane_bev` | `/camera4/…` `/lane_mask/compressed` | `/lane_bev_mask/compressed` `/lane_bev_debug/compressed` |
| `lane_fitting` | `/lane_bev_mask/compressed` | `/lane_departure_warning` `/lane_fitting_debug/compressed` |
| `lane_lines_publisher` | `/lane_pixels` | **`/lane_lines`** (`LaneLineArray`, Planning 스펙) |
| `traffic_light_yolo` | `/camera1/image_jpeg/compressed` | `/traffic_light_status` `/traffic_light_active` `/traffic_light_debug/compressed` |
| `traffic_light_decision` | `/traffic_light_active` | `/traffic_light_decision` |
| `light_index_locator` | `/odom` | rosparam `/light_index` |

> `/lane_lines` 는 **이미 Planning 스펙으로 발행되고 있다.** 다만 Planning 쪽에서
> 아직 구독하지 않는다. "미구현" 이 아니라 "연결 대기" 다.
>
> `/traffic_light_decision` 은 문자열(`STOP`/`GO_STRAIGHT`/`TURN_LEFT`/`WAIT`)이라
> 종방향 제어와는 아직 연결돼 있지 않다. 5.3 의 `/speed_limit/traffic_light` 로
> 옮기는 작업이 남아 있다.

### 4.3 Planning

```
/odom ─> path_tracker ─> /global_path, /local_path
                              │
                              ├─> lattice_planner ─> /lattice_path, /lattice_candidates
                              │                      /speed_limit/avoid
                              └─> acc_planner ─────> /speed_limit/acc
                                                          │
      /speed_limit/{acc, traffic_light, pedestrian,       │
                    intersection, avoid, highway} ─> behavior_fsm ─> /target_velocity
                                                                     /speed_limit/active
```

| 노드 | 구독 | 발행 |
| --- | --- | --- |
| `path_tracker.py` | `/odom` `/ego_status` (+ CSV 경로) | `/global_path` `/local_path` `/ctrl_cmd`※ |
| `lattice_planner` | `/local_path` `/ego_status` `/odom` `/Object_topic` | `/lattice_path` `/lattice_candidates` `/speed_limit/avoid` |
| `acc_planner` | `/local_path` `/lattice_path` `/ego_status` `/odom` `/Object_topic` | `/speed_limit/acc` |
| `behavior_fsm` | `/speed_limit/*` `/ego_status` | `/target_velocity` `/speed_limit/active` |
| `object_topic_adapter.py` | `/perception/tracked_objects` `/perception/recognized_objects_global` | `/Object_topic` |
| | (`src/planning/nodes/` 에 있다) | |
| `object_viz` | `/Object_topic` | 마커 (시각화) |
| `mock_obstacle_pub` | — | `/Object_topic` (인지 대신 쓰는 시나리오 좌표. `perception:=false` 일 때만) |

※ `path_tracker.py` 는 이름과 달리 **경로 공급원이자 (선택적) 제어기**다.

`autonomous_driving.launch` 기본값은 `controller:=external` 이라 제어는 `vehicle_control`
이 맡고, `path_tracker` 는 `<param name="control" value="false"/>` 로 **`/ctrl_cmd` 발행만
끈다**(2026-09-07). 예전처럼 `/ctrl_cmd_path_tracker` 로 remap 하지 않는다 - remap 은
아무도 안 듣는 토픽에 계속 쏘는 것이라, `rostopic` 으로 보면 발행자가 있는 것처럼 보여
헷갈렸다.

> ⚠️ 2026-09-06 시점의 `main` 에는 launch 가 그 파라미터를 주는데 **노드가 읽지 않는**
> 상태였다. 기본 조합에서 `path_tracker` 와 `vehicle_control` 이 동시에 `/ctrl_cmd` 를
> 발행하고 서로 덮어썼다(양쪽 로그는 정상으로 보인다). 2026-09-07 에 수정됨.

**이 노드를 끄면 안 된다** — 끄면 `/local_path` 가 없어져 회피와 ACC 가 통째로 멈춘다.

> **"최종 경로 선택" 노드는 없다.** `/local_path`(기준)와 `/lattice_path`(회피)가 각각 나가고,
> 고르는 일은 소비자(`vehicle_control`, `acc_planner`)가 "lattice 우선 + timeout 시 폴백" 으로 한다.
>
> `/lattice_candidates` 도 별도 시각화 노드가 아니라 `lattice_planner` 가 직접 낸다.

### 4.4 Control

| 노드 | 구독 | 발행 |
| --- | --- | --- |
| `vehicle_control` | `/odom` `/imu` **`/lattice_path`** `/target_velocity` (+ CSV 경로) | `/ctrl_cmd` |

`/local_path` 는 구독하지 않는다. 경로 폴백은 토픽이 아니라 **CSV 파일**이다.

| 입력 | timeout | 없을 때 |
| --- | --- | --- |
| `/lattice_path` | 0.3 s | `waypoint_csv` 로 폴백 |
| `/target_velocity` | 0.5 s | 곡률 기반 자체 속도 프로파일 |

횡방향은 Pure Pursuit + heading/lateral 피드백, 종방향은 PID 다.
목표속도는 `min(곡률 구간별 속도, /target_velocity)` 로 더 보수적인 쪽을 쓴다.

> `/target_velocity == 0.0` 일 때 "정지 명령이 경로 추종보다 우선" 이라는 **별도 분기는 없다.**
> PID 가 목표 0 을 추종하면서 자연스럽게 제동이 걸릴 뿐이다(브레이크 상한 0.65).
> 명시적 우선순위가 필요하면 새로 넣어야 한다.

---

## 5. 인터페이스 규약

### 5.1 `/Object_topic` (`morai_msgs/ObjectStatusList`)

| 항목 | 규약 |
| --- | --- |
| `type` | 0 = 보행자, 1 = NPC 차량, 2 = 정적장애물(미분류 포함) |
| `size` | **(width, length, height) 순서** — 내부 표현 (length, width, height) 와 x/y 가 반대다 |
| `velocity` | **km/h** (내부 m/s × 3.6) |
| `acceleration` | m/s² (변환 없음) |
| `heading` | degree (내부 rad → `degrees()`) |
| 개수 | 최대 20개. **트래킹된 차·사람을 먼저 채우고** 남는 자리만 가까운 정적장애물로 채운다 |

정적장애물도 **항상 발행**해야 한다. 카메라와 매칭되지 않은 클러스터를 드롭하면 Planning 이 못 본다.

### 5.2 `/lane_lines` (`LaneLineArray`)

> ⚠️ `yeonsoo` 브랜치는 이 메시지를 `autonomous_driving/msg/` 에 두고 있다. `main` 은
> 커스텀 메시지를 전부 `morai_msgs/msg/` 로 옮겼으므로, 병합할 때 **`morai_msgs` 쪽으로
> 옮기고 `from morai_msgs.msg import ...` 로 고쳐야** 한다. 7장 참고.

| 항목 | 규약 |
| --- | --- |
| `frame_id` | `base_link` |
| `header.stamp` | **카메라 원본 촬영 시각** (`rospy.Time.now()` 아님) |
| `coeff` | `y = c0 + c1·x + c2·x² + c3·x³` [m], x = 전방 / y = 좌측 |
| `x_min`, `x_max` | 실제로 관측된 구간만. **외삽 금지** |
| `type` | 0 unknown / 1 solid / 2 dashed / 3 double solid |
| `color` | 0 unknown / 1 white / 2 yellow / 3 blue |

### 5.3 `/speed_limit/*` (`std_msgs/Float64`)

| 항목 | 값 |
| --- | --- |
| 단위 | **m/s** |
| 의미 | "지금 허용되는 최대속도" (목표속도가 아니라 **상한**) |
| 제한 없음 | `1e6` (`behavior::kNoLimit`). 무한대를 쓰면 NaN 이 생긴다 |
| 즉시 정지 | `0.0` |
| 발행 주기 | 10 Hz 이상 권장 (`behavior_fsm` 의 stale timeout 이 0.5 s) |

슬롯은 6개이고 **순서가 곧 인덱스**다. 바꾸면 진단 로그가 조용히 엉뚱한 이름을 낸다.

| 인덱스 | 토픽 | 생산자 |
| --- | --- | --- |
| 0 | `/speed_limit/acc` | `acc_planner` |
| 1 | `/speed_limit/traffic_light` | **생산자 없음** (`/traffic_light_decision` 연결 대기) ← **통합 1순위** |
| 2 | `/speed_limit/pedestrian` | **생산자 없음** |
| 3 | `/speed_limit/intersection` | **생산자 없음** |
| 4 | `/speed_limit/avoid` | `lattice_planner` |
| 5 | (highway) | 미구현 |

합성 규칙:

- 살아있는 제약 중 **가장 낮은 값**을 따른다.
- **"한 번도 안 옴"(모듈 미개발) 과 "오다가 끊김"(노드 사망) 을 구분한다.**
  둘을 같이 취급하면 미개발 모듈 때문에 차가 영영 느려진다.
- 끊겼을 때: 보행자만 크루즈의 50% 로 보수 주행, 나머지는 무시.
- 유효 제약이 0개면 **발행을 멈춘다**(`1e6` 을 그대로 내보내면 무제한이라 위험).
- `min()` **뒤에** 상승률 제한을 적용한다. 앞에 두면 신호가 녹색으로 바뀌는 순간의 급가속을 못 막는다.

---

## 6. 중복·미사용 정리 (변경 최소화 안)

개발 중 갈라진 것들이다. **지금 동작을 바꾸지 않으면서** 정리하는 순서로 적었다.

### 6.0 처리 상태 (2026-09-07 기준)

아래 8건 중 **6건이 9/5~9/6 Package refactoring 으로 해결**됐다. 원문은 그대로 남긴다 -
그 개편이 왜 필요했는지, 무엇을 근거로 그렇게 정리했는지가 여기에 적혀 있다.

| # | 문제 | 상태 | 어떻게 |
| --- | --- | --- | --- |
| 6.1 | 배속 이중 스케일링 | ✅ 해결 | `sim_rate` 패키지 삭제. 추정은 C++ 이식본, 적용은 `localization_node` 내부 하나로 |
| 6.2 | `autonomous_driving.launch` 에 TF 누락 | ✅ 해결 | TF 3개를 이 launch 로 이관. 이제 이 파일 하나가 정식 |
| 6.3 | config 두 벌 | ✅ 해결 | `sim_rate` 쪽 값(vy 미융합, IMU 가속도 미융합)을 `autonomous_driving/config/` 로 가져옴 |
| 6.4 | `/Object_topic` 생산자 둘 | ✅ 해결 | `object_topic_node.py` 삭제. `object_topic_adapter.py` 만 남음 |
| 6.5 | 빌드 안 되는 파일 3개 | ✅ 해결 | 셋 다 삭제 (`vehicle_control_pp_pid.cpp`, `steering_delay_logger.cpp`, `LocalizationState.msg`) |
| 6.6 | 전역경로 CSV 두 벌 | ✅ 해결 | `path_smooth_closed.csv` 하나로 통일. `src/planning/path/` 삭제 |
| 6.7 | `catkin_install_python` 없음 | ⬜ 남음 | `main` CMakeLists 에 여전히 없다. 개발 중엔 무해 |
| 6.8 | 낡은 주석 · `DEST_IP` 환경의존 | ⬜ 남음 | planning 쪽 주석 3곳이 아직 "wheel_speed_scaler 가 곱한다" 고 적혀 있다 |

> **6.5 참고**: `steering_delay_logger.cpp` 는 "타깃을 추가하자" 가 아니라 **삭제**로 정리됐다.
> 조향 지연 실측이 다시 필요하면 팀 git 이력에서 꺼내야 한다.

### 6.0.1 (원문) 항목별 요약 — `src/{control,localization,perception,planning}` 안에서 고쳐지는가

먼저 확인할 것: **아래 문제들을 "src 4개 폴더만 고치면 된다"고 오해하면 안 된다.**
가장 급한 두 항목(6.1, 6.2)은 다른 패키지의 `launch/`·`config/` 에서 일어난다.

| # | 문제 | 실제로 고칠 위치 | src 4곳 안인가 |
| --- | --- | --- | --- |
| 6.1 | 배속 이중 스케일링 | `sim_rate/launch/`, `sim_rate/config/` | **아니오** — 다른 패키지 전체 (`sim_rate` 는 src 자체가 없음) |
| 6.2 | TF 누락으로 인지가 조용히 멈춤 | `autonomous_driving/launch/` | **아니오** — launch 는 src 와 형제 디렉터리 |
| 6.3 | config 두 벌 (ekf.yaml, navsat) | `autonomous_driving/config/`, `sim_rate/config/` | **아니오** |
| 6.4 | `/Object_topic` 생산자 중복 | `src/perception/object_topic_node.py` | **예** |
| 6.5 | 빌드 안 되는 소스 3개 | 소스 자체는 `src/control/`(예)지만, 살리려면 `CMakeLists.txt`(아니오) 도 고쳐야 함 | 반반 |
| 6.6 | 전역경로 CSV 두 벌 | 하나는 `src/planning/path/`(예), 하나는 최상위 `autonomous_driving/path/`(아니오) | 반반 |
| 6.7 | install 규칙 없음 | `CMakeLists.txt` | **아니오** |
| 6.8 | 낡은 주석 | 대부분 `src/planning/*.cpp,py`(예). `udp_bridge.py` 의 `DEST_IP` 는 그 패키지 자체가 src 개념이 없어 해당 없음 | 대부분 예 |

### 6.1 [최우선] 배속 보정이 두 번 걸리는 조합

> ✅ **해결됨 (2026-09-05).** `sim_rate` 패키지가 삭제되면서 이 조합 자체가 없어졌다.


`localization_node.cpp` 가 2026-09-01 에 `wheel_speed_scaler.py` 의 로직을 **흡수**했다.
그런데 `sim_rate` 패키지는 그대로 남아 있고, 두 스택의 `ekf.yaml` 이 서로 다른 토픽을 본다.

| | `autonomous_driving` | `sim_rate` |
| --- | --- | --- |
| 배속 추정 | `sim_rate_estimator` (C++ 이식본) | `sim_rate_estimator.py` (원본) |
| 배속 적용 | `localization_node` 내부 | `wheel_speed_scaler.py` (별도 노드) |
| `ekf.yaml` 의 `odom1` | `/odom/wheel_speed` | `/odom/wheel_speed_scaled` |

**`sim_rate/launch/localization.launch` 를 그대로 띄우면 `localization_node` 가 이미 곱한 값에
`wheel_speed_scaler` 가 또 곱한다.** `autonomous_driving.launch` 가 주석으로 경고하는 바로 그
버그인데, 정작 `sim_rate` 런치에는 방어가 없다.

**최소 조치 (2줄)**

1. `sim_rate/launch/localization.launch` 의 `wheel_speed_scaler` 노드 블록 삭제
2. `sim_rate/config/ekf.yaml` 의 `odom1: /odom/wheel_speed_scaled` → `/odom/wheel_speed`

`wheel_speed_scaler.py` 파일 자체는 남겨도 되지만, 런치에서 빠지면 실행될 일이 없다.

### 6.2 [최우선] `autonomous_driving.launch` 로는 인지가 안 돈다

> ✅ **해결됨 (2026-09-06).** TF 3개가 이 launch 로 옮겨왔다. 아래 '최소 조치' 의
> 3단계 실행법은 더 이상 유효하지 않다 - 갱신본은 이 절 끝에 있다.


정적 TF 가 `base_link→gps` 하나뿐이고 **`base_link→lidar` 가 없다.**
`global_transform_node` 가 lidar → odom 변환을 못 찾아 **에러 없이 조용히 멈춘다.**

`sim_rate/launch/localization.launch` 에는 필요한 TF 3개(`map→odom`, `base_link→gps`,
`base_link→lidar`)가 다 있다.

**최소 조치**: 아래 조합 하나만 정식으로 쓰고, 나머지 런치는 헤더에 `DEPRECATED` 를 적는다.
코드 변경 0줄이다.

```bash
# 1) 브릿지
rosrun udp_bridge udp_bridge.py

# 2) 위치추정 (정적 TF 포함)
roslaunch sim_rate localization.launch

# 3) 인지 + 계획 + 제어
roslaunch autonomous_driving sim.launch perception:=true controller:=external
```

| 런치 | 상태 |
| --- | --- |
| `sim_rate/launch/localization.launch` | **정식** (6.1 수정 적용 후) |
| `autonomous_driving/launch/sim.launch` | **정식** |
| `autonomous_driving/launch/perception.launch` | **정식** (`sim.launch` 가 include) |
| `autonomous_driving/launch/autonomous_driving.launch` | deprecated — TF 부족 |
| `autonomous_driving/launch/localization_test.launch` | deprecated — 위와 중복 |

---

#### ✅ 갱신본 (2026-09-07 현재)

위 표는 뒤집혔다. `autonomous_driving.launch` 가 TF 3개를 갖게 되면서 **그게 정식이 되고
`sim.launch` 와 `sim_rate/localization.launch` 는 삭제**됐다.

```bash
# 1) 브릿지 (별도 터미널)
rosrun udp_bridge udp_bridge.py

# 2) 나머지 전부 - 위치추정 + 인지 + 계획 + 제어 + RViz
roslaunch autonomous_driving autonomous_driving.launch
```

| 런치 | 상태 |
| --- | --- |
| `autonomous_driving/launch/autonomous_driving.launch` | **정식** — 인자 없이 띄우면 대회 조합 |
| `autonomous_driving/launch/perception.launch` | **정식** (위 launch 가 include) |
| `autonomous_driving/launch/localization_test.launch` | 위치추정만 따로 볼 때 |
| ~~`sim.launch`~~ · ~~`sim_rate/localization.launch`~~ | 삭제됨 (내용이 위 launch 로 통폐합) |

### 6.3 config 가 두 벌 — 각자 더 최신인 부분이 있다

> ✅ **해결됨 (2026-09-06).** 여기 적힌 판단대로 `sim_rate` 쪽 값이 채택됐다.


단순히 한쪽이 낡은 게 아니라 **서로 다른 부분이 최신**이라 그냥 지우면 안 된다.

| 파일 | `autonomous_driving/config` | `sim_rate/config` |
| --- | --- | --- |
| `ekf.yaml` `odom1_config` | vx + **vy 둘 다 융합** (구버전) | **vx 만** (2026-08-29 에 vy 끔) |
| `ekf.yaml` IMU 가속도 융합 | 켜짐 (구버전) | **꺼짐** (2026-08-29) |
| `navsat_transform.yaml` | **`broadcast_cartesian_transform`** (신규 파라미터명) | `broadcast_utm_transform` (deprecated 명) |

**최소 조치**: `sim_rate/config/ekf.yaml` 을 쓰고, `navsat_transform.yaml` 만
`robot_localization` 설치 버전에 맞는 파라미터명으로 맞춘다.
`autonomous_driving/config/` 는 안 쓰는 쪽이므로 헤더에 그렇게 적어둔다.

### 6.4 `/Object_topic` 생산자가 둘

> ✅ **해결됨.** `object_topic_node.py` 가 삭제됐다(주석 추가가 아니라 삭제로).


| 파일 | 런치 등록 | 안전장치 |
| --- | --- | --- |
| `src/perception/object_topic_node.py` | **없음** | 없음 |
| `src/planning/scripts/object_topic_adapter.py` | `sim.launch` | 0.5 s 타임아웃 시 빈 목록 발행 |

같은 두 토픽을 구독해 같은 토픽을 낸다. 동시에 뜨면 서로 덮어쓴다.
**adapter 쪽이 우위** — 인지가 죽었을 때 `lattice_planner` 가 마지막 장애물을 영원히 믿는 문제를 막아준다.

**최소 조치**: `object_topic_node.py` 헤더에 "미사용 — `object_topic_adapter.py` 사용" 한 줄 추가.

### 6.5 빌드조차 되지 않는 파일

> ✅ **해결됨.** 세 파일 모두 삭제됐다. `steering_delay_logger` 는 살리지 않고 뺐다.


`autonomous_driving/CMakeLists.txt` 에 타깃이 없어 컴파일되지 않는다.

| 파일 | 상태 | 조치 |
| --- | --- | --- |
| `src/control/vehicle_control_pp_pid.cpp` | 참조 0건 | 미사용 표시 또는 삭제 |
| `src/control/steering_delay_logger.cpp` | 참조 0건 | **계측이 필요하면 타깃을 추가해야 한다.** 지금은 실행 자체가 불가능하다 |
| `msg/LocalizationState.msg` | 등록만 되고 참조 0건 | 4.1 의 `/localization/state` 삭제 잔재 |

`steering_delay_logger` 를 살리려면 `CMakeLists.txt` 에 4줄:

```cmake
add_executable(steering_delay_logger src/control/steering_delay_logger.cpp)
add_dependencies(steering_delay_logger ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
target_link_libraries(steering_delay_logger ${catkin_LIBRARIES})
```

### 6.6 전역경로 CSV 가 두 벌

> ✅ **해결됨 (2026-09-05).** `path_smooth_closed.csv` 하나로 통일하고
> `src/planning/path/` 를 통째로 없앴다. `path_tracker.py` 도 이 파일을 본다.


| 파일 | 사용처 |
| --- | --- |
| `autonomous_driving/path/path_smooth_closed.csv` | `vehicle_control` 기본값, `sim.launch` 기본값, `lane_table.csv` 생성 근거 |
| `autonomous_driving/src/planning/path/path_smooth.csv` | `path_tracker.py` |

`road_core.hpp` 주석에 **"4392점 중 3곳에서 최대 0.77 m 다르다"** 고 적혀 있고,
그래서 `nearestIndex` 의 허용 오차를 3.0 m 로 넉넉히 잡아야 했다.
같은 폴더에 `approach.csv`, `course.csv`, `path.csv` 도 함께 있다.

**최소 조치**: 당장 통합하면 회귀 위험이 있으므로, 어느 쪽이 기준인지만 문서에 못박고
`build_lane_table.py` 재생성 시점에 맞춰 하나로 합친다.

### 6.7 배포 시 Python 노드가 빠진다

> ⬜ **아직 남음.** `main` CMakeLists 에 `catkin_install_python` 이 여전히 없다.


`autonomous_driving/CMakeLists.txt` 에 `catkin_install_python` 도 `install()` 도 없다.
devel space 에서는 roslaunch 가 소스 트리를 뒤져 찾지만, `catkin_make install` 로 배포하면
Python 노드가 통째로 빠진다. (`sim_rate/CMakeLists.txt` 는 제대로 하고 있다.)

지금 개발 중에는 문제가 안 되므로 **우선순위 낮음**.

### 6.8 낡은 주석 · 환경 의존

> ⬜ **일부 남음.** `acc_planner.cpp:110` · `lattice_planner.cpp:262` ·
> `nodes/path_tracker.py:219` 가 아직 "wheel_speed_scaler 가 배속을 곱한다" 고 적고 있다.
> 실제로는 `localization_node` 가 한다(동작은 같아서 무해하지만 읽는 사람이 틀린 파일을 찾는다).


| 위치 | 내용 |
| --- | --- |
| `acc_planner.cpp:108`, `lattice_planner.cpp:262`, `path_tracker.py:191` | "wheel_speed_scaler 가 배속을 곱해준다" — 이제 `localization_node` 가 한다 |
| `CMakeLists.txt` 주석 | `src/planning/map/` 이라 되어 있으나 실제 MGeo 는 `autonomous_driving/map/` 에 있다 |
| `CMakeLists.txt` | `LaneState.msg`, `vehicle_control_stanley.cpp`, `lane_detection_node.cpp` 가 "받으면 주석 해제" 상태로 남아 있다 |
| `udp_bridge.py` `DEST_IP` | 브랜치마다 다르다(`127.0.0.1` vs `192.168.56.101`). **머지 때마다 충돌한다** — rosparam 으로 빼는 것을 권한다 |

---

## 7. 브랜치 병합 시 주의

### 7.1 `seoyoung` — 병합 완료 (2026-09-07)

이 문서 자체다. `main` 에 `docs/` 가 없어서 충돌 없이 들어갔다.

### 7.2 `yeonsoo` — 아직 남음

`CMakeLists.txt` 가 `main` 의 최신 변경을 전부 놓치고 있다. **`main` 을 기준으로 잡고
필요한 줄만 옮기는 방향**이 안전하다(원문 판단 그대로).

| 항목 | 처리 |
| --- | --- |
| `LaneLine.msg` · `LaneLineArray.msg` · `LanePixels.msg` | **`morai_msgs/msg/` 로.** import 도 `from morai_msgs.msg import ...` 로 |
| `CMakeLists.txt` 전체 | `main` 기준. `add_message_files` 3줄만 `morai_msgs` 쪽에 |
| `#find_package(OsqpEigen)` · `#add_executable(vehicle_control)` 주석처리 | **버린다.** `main` 이 537bc 에서 제대로 해결했다 |
| `udp_bridge` `CAMERA_PORTS` 에 `4: 2513` | **이미 `main` 에 있다.** 조치 불필요 |
| `catkin_install_python` 블록 | `main` 은 안 쓴다(6.7). 넣을지 통일 필요 |
| `lane_bev.py` · `lane_fitting.py` · `lane_tune.py` | 런타임 체인에 없다(시각화·튜닝 전용). `tools/` 로 뺄지 결정 |

> `main` 에만 있던 `mock_lead_vehicle` 타깃은 2026-09-06 에 `acc.launch` 와 함께
> **삭제**됐다. 원문 표에 있던 "planning 타깃 6개" 는 지금 5개다.

### 7.3 `yeonsoo` 병합 전에 반드시 풀어야 할 것 3가지

코드 리뷰(2026-09-07)에서 나온 것 중 **병합 자체를 막는** 것만 추린다.

1. **신호등이 planning 에 연결이 안 된다.** `/traffic_light_decision`(String) 과
   `/speed_limit/traffic_light`(Float64, m/s) 사이를 잇는 노드가 없다. 5.3 참고.
   정지선 좌표는 `light_index_locator.py` 의 `STOP_LINES` 에 이미 있다.
2. **`traffic_light_yolo.py` 가 우리 환경에서 못 뜬다.** 셔뱅과 `os.execv` 가
   `/root/miniconda3/envs/yolo_gpu/bin/python` 로 하드코딩돼 있다(컨테이너 사용자는
   `dev` 라 접근 불가 → 즉사). `run_camera_detection_39.sh` 같은 래퍼 방식으로 통일할 것.
3. **YOLO 가중치를 인터넷에서 받는다.** `YOLO("yolo11n.pt")` 는 상대경로이고 없으면
   자동 다운로드한다. 대회장에 인터넷이 없으면 안 뜬다.

---

## 8. 부록 — 좌표계 규약

| 항목 | 값 |
| --- | --- |
| LiDAR 데이터 프레임 | x = 전방, y = **좌측**, z = 위 (REP-103, x×y=z) |
| 카메라 광학 프레임 | x = 오른쪽, y = 아래, z = 전방 |
| Frenet / lattice offset | 음수 = 우측, 양수 = 좌측 |
| TF 체인 | `map → odom → base_link → {gps, lidar}` |
| `ekf.yaml` `world_frame` | **`odom`** (`map` 으로 두면 TF 를 아예 못 낸다) |

센서 장착값 (MORAI 설정과 반드시 일치해야 한다):

| 센서 | 위치 | 기타 |
| --- | --- | --- |
| LiDAR | x 1.4, y 0, z 1.23 | 지면은 차축 기준 z = −0.3 이라 지면 기준 실제 높이는 1.53 m |
| Camera1 | x 1.9, y 0, z 1.20 | pitch 2°, 1280×720, FOV 90° |
| Camera4 | x 5.44 (base_link 기준) | 높이 0.78 m, pitch 25°, 640×480, HFOV 90° |
| GPS | 0, 0, 0 | 차량 기준점으로 옮겨둠 |

차량 제원 (Hyundai Ioniq 5):

| 항목 | 값 |
| --- | --- |
| 전장 × 전폭 × 전고 | 4.635 × 1.892 × 2.434 m |
| 축거 | 3.0 m |
| 최대 조향각 | 40° (0.698 rad) |
| 최소회전반경 | 5.87 m |
| 차로 폭 (실측) | 3.51 m |
