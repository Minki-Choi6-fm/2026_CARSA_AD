# fot_pp_mpc — FOT → Pure Pursuit + 종방향 MPC

시뮬레이터에 묶이지 않는 경로계획·제어 패키지다. 전역경로와 현재 차량 상태, 장애물 목록을 넣으면
`[가속도 m/s², 조향각 rad]`이 나온다.

- **FOT**(Frenet Optimal Trajectory): 10 Hz로 회피 경로와 속도 프로파일을 만든다.
- **Pure Pursuit**(후륜축 기준): 매 제어 주기 조향각을 계산한다.
- **종방향 MPC**(CasADi/IPOPT): 매 제어 주기 가속도 명령을 계산한다.

알고리즘 원본은 연구실 `highway-env-research` 저장소의 `fot_rev0`와 `common/` 코드이고,
**한 글자도 고치지 않고** `fot_pp_mpc/_vendor/`에 복사했다
([PROVENANCE.md](fot_pp_mpc/_vendor/PROVENANCE.md)). 이 패키지는 그 코드를 감싸기만 한다.

> ⚠️ **먼저 읽을 것 — 지금 상태로 고속도로 추월에 바로 쓰면 안 된다**
>
> 이 제어기는 HighwayEnv에서 **정지 장애물 1개를 3~6.5 m/s로 회피하는 상황**에서만 검증됐다.
> MORAI 고속도로 추월에 쓰기 전에 [알려진 한계](#알려진-한계)를 꼭 읽을 것. 특히 다음 세 가지다.
> 1. 움직이는 차량을 예측하지 않는다. 오프라인 실험에서 옆 차선 뒤에서 빠르게 오는 차를 무시하고 차선을 바꿔 **충돌했다**.
> 2. 목표 속도가 바뀌면 따라가는 속도가 매우 느리다(시정수 약 10초).
> 3. 고속에서는 FOT 1회 계산에 평균 약 100 ms가 걸린다(10 Hz 주기 초과).

---

## 목차
- [폴더 구성](#폴더-구성)
- [설치](#설치)
- [빠른 확인 (ROS 없이)](#빠른-확인-ros-없이)
- [사용법](#사용법)
- [팀 스택(MORAI) 연결](#팀-스택morai-연결)
- [MORAI에서 다시 정해야 하는 값](#morai에서-다시-정해야-하는-값)
- [검증 결과](#검증-결과)
- [알려진 한계](#알려진-한계)
- [원래 Expert와 달라진 점](#원래-expert와-달라진-점)

## 폴더 구성

```
fot_pp_mpc/
  controller.py        FotPpMpcController: 10 Hz FOT 재계획 + 매 호출 PP/MPC
  reference_path.py    ReferencePath: 웨이포인트 전역경로, Frenet 투영 (d>0 = 진행방향 왼쪽)
  config.py            VehicleConfig / ControllerConfig / PP·MPC 설정, 검증된 FOT 파라미터
  data_types.py        EgoState, Obstacle, ControlCommand, PlanInfo
  pure_pursuit.py      원본 PP 호출 래퍼
  longitudinal_mpc.py  원본 MPC 호출 래퍼
  _vendor_loader.py    원본 모듈 로더 (gymnasium/highway_env 없이 import)
  _vendor/             원본 코드 4개 파일 (수정 금지, 해시를 테스트로 검사)
examples/
  ros_fot_pp_mpc_node.py   팀 토픽 구성에 맞춘 ROS1 노드 (⚠️ MORAI에서 아직 실행해 보지 않음)
  demo_highway_overtake.py 오프라인 고속도로 추월 실험 (정지차량 / 느린 앞차 / 옆 차선 후방 차량)
  kinematic_sim.py         오프라인 확인용 키네마틱 자전거 모델 (MORAI 차량 동역학이 아님)
tests/                 pytest (ROS 불필요)
```

## 설치

core는 ROS 없이 동작한다. Python 3.8(팀 환경, Ubuntu 20.04 / Noetic)과 3.10에서 테스트했다.

```bash
pip install -r requirements.txt      # numpy, scipy, casadi (+ 예제용 matplotlib, 테스트용 pytest)
```

| 확인한 조합 | numpy | scipy | casadi |
|---|---|---|---|
| Python 3.8.20 | 1.24.4 | 1.10.1 | 3.8.1 |
| Python 3.10.20 | 2.2.6 | 1.15.3 | 3.7.2 |

## 빠른 확인 (ROS 없이)

```bash
cd highwayenv                                        # 이 README가 있는 폴더
python -m pytest tests -q                             # 16 passed, 1 xfailed (xfail = 알려진 한계 2)
python examples/demo_highway_overtake.py --scenario lead_only --plot lead_only.png
```

## 사용법

```python
from fot_pp_mpc import (ControllerConfig, EgoState, FotPpMpcController, Obstacle,
                        ReferencePath, VehicleConfig, RECOMMENDED_FOT_KWARGS)

path = ReferencePath.from_file("path_smooth_closed.csv")   # x,y,... 헤더 자동 건너뜀, 루프면 closed=True
config = ControllerConfig(
    vehicle=VehicleConfig(length_m=4.635, width_m=1.890, wheelbase_m=3.0, max_steer_rad=0.65),
    fot_kwargs=dict(RECOMMENDED_FOT_KWARGS, max_speed=25.0),
)
ctrl = FotPpMpcController(config, path)

# 제어 주기마다 (t = 단조 증가 시간 [s])
cmd = ctrl.step(t, EgoState(x, y, yaw, speed_mps, accel_mps2),
                [Obstacle(x, y, yaw, length, width), ...],
                target_speed_mps=None)           # None이면 config.target_speed_mps, 그것도 None이면 현재 속도 유지
cmd.accel_mps2, cmd.steer_rad                    # 목표 가속도 [m/s²], 앞바퀴 조향각 [rad] (+ = 왼쪽)

ctrl.last_plan         # PlanInfo: source, n_feasible, planning_time_ms, ...
ctrl.planned_path      # 현재 따라가는 FOT 경로 (x, y) - 시각화용
```

- 좌표는 전역경로와 같은 평면 좌표계, SI 단위, yaw는 +x에서 반시계 방향 [rad]이다.
- `EgoState.(x, y)`는 **차량 중심**이어야 한다. PP가 중심에서 `wheelbase/2`만큼 뒤를 후륜축으로 계산한다.
- 장애물은 매 계획 주기마다 **현재 위치의 정지 박스**로 취급된다([한계 1](#알려진-한계)).
- `step()`은 계획 시점이 되면 FOT를 먼저 돌리고, 항상 PP+MPC를 돌린다. 실시간 환경에서는
  `plan()`(10 Hz)과 `control()`(50 Hz)을 서로 다른 스레드에서 불러도 된다. FOT는 락 밖에서 돌고,
  새 계획을 넘겨주는 순간만 잠근다.
- `PlanInfo.source` 값:

| source | 뜻 |
|---|---|
| `fot` | FOT가 경로를 찾았다 |
| `previous_plan_kept` | FOT 실패, 직전 계획을 계속 따라간다 |
| `fallback_centerline` | 첫 계획부터 실패, 차선 중앙을 순항 속도로 따라간다 |
| `standstill_start` | 거의 정지한 상태에서 FOT 실패, 차선 중앙 + 가속 램프로 출발한다 ([아래](#원래-expert와-달라진-점)) |

## 팀 스택(MORAI) 연결

[examples/ros_fot_pp_mpc_node.py](examples/ros_fot_pp_mpc_node.py)는 팀 노드
(`path_tracker.py`, `lib/object_convert.py`)가 쓰는 규약에 맞춰 작성한 **템플릿**이다.
문법 검사만 했고, MORAI에서 실행해 보지는 않았다.

| 입력/출력 | 토픽 | 쓰는 값 |
|---|---|---|
| 위치·헤딩 | `/odom` (Odometry) | pose, quaternion→yaw. 제출본에서 `/Ego_topic` 위치를 쓰면 실격이라 EKF 결과를 쓴다 |
| 속도·가속도 | `/ego_status` (EgoVehicleStatus) | `hypot(velocity.x, velocity.y) / 3.6` (브릿지가 km/h를 그대로 넘긴다), `acceleration.x` |
| 장애물 | `/Object_topic` (ObjectStatusList) | `npc_list + obstacle_list`, heading [deg]→rad, size는 x=length·y=width (max/min으로 받음) |
| 목표 속도 | `/target_velocity` (Float64, m/s) | 0.5초 안에 받은 값이 있으면 쓰고, 없으면 `~target_speed_kmh` |
| 명령 | `/ctrl_cmd` (CtrlCmd) | `longlCmdType=3`, `acceleration` [m/s²], `front_steer` [rad] |
| 시각화 | `~planned_path` (Path) | 현재 FOT 경로 |

주의할 점:
- **`/ctrl_cmd`를 다른 노드(`path_tracker`, `vehicle_control`)와 동시에 내면 안 된다.** 시험할 때는
  `_cmd_topic:=/ctrl_cmd_fot`처럼 바꿔서 출력만 확인한다.
- `/odom`이 8~10 Hz라 20 m/s에서 갱신 사이에 약 2 m를 움직인다. 노드는 속도와 yaw로 마지막 `/odom` 시점부터
  위치를 외삽한다(`~extrapolate_pose`, 기본 켬).
- `/odom`의 기준점(base_link)이 차량 중심이 아니면 `EgoState`에 넣기 전에 중심으로 옮겨야 한다. **확인 필요.**
- `longlCmdType=3`(목표 가속도)에서 MORAI 차량이 실제로 어떻게 반응하는지는 아직 측정하지 않았다
  ([MPC 모델](#morai에서-다시-정해야-하는-값)). 팀 코드는 지금까지 `longlCmdType=1`(페달)을 썼다.
- 조향: 팀 실측(`path_tracker.MAX_STEER` 주석)에 따르면 명령한 `front_steer`가 그대로 실제 조향각이 된다.
  노드는 팀과 같은 0.65 rad로 제한한다.

## MORAI에서 다시 정해야 하는 값

기본값은 HighwayEnv 연구에서 검증한 값이고, **MORAI에 맞는 값인지는 확인되지 않았다.** 숫자를 그대로
옮기지 말고 물리적 의미를 확인해서 정할 것.

| 설정 | 기본값 | 의미 / 정하는 방법 |
|---|---|---|
| `VehicleConfig` 전체 | (필수, 기본값 없음) | 차량 제원. 예제 노드는 Ioniq 5 (4.635 × 1.890 m, 축거 3.0 m, 조향 0.65 rad) |
| `LongitudinalMpcConfig.gain_k`, `time_constant_tau_s` | 1.0, 1.0 s | MPC가 가정하는 차량 모델 `ȧ = (K·u − a)/τ`. HighwayEnv 모델 값이다. MORAI에서 가속도 명령 스텝 응답으로 식별해야 한다 |
| `acceleration_min/max_mps2` + `fot_kwargs["max_accel"]` | ±5.0, 5.0 | 가감속 한계. 두 곳을 함께 맞춘다 |
| `fot_kwargs["max_speed"]` | 9.0 m/s | FOT 후보의 속도 상한이자 MPC `v_max`. 목표 속도보다 커야 한다(작으면 경고 후 잘림) |
| `fot_kwargs["d_min"], ["d_max"]` | −0.55, 4.05 m | 횡방향 후보 범위. 차선 폭 3.5 m, **왼쪽 차선으로만 회피** 기준. 차선 폭이나 회피 방향이 다르면 바꾼다 |
| `fot_kwargs["collision_margin"]` | 0.8 m | FOT 충돌 판정 시 자차 박스를 부풀리는 여유. 실제 간격은 추종 오차만큼 더 작다 |
| `fot_kwargs["max_curvature"]` | 1.0 1/m (원본 기본) | 권장값 `tan(max_steer)/wheelbase` (Ioniq 5 ≈ 0.25) |
| `PurePursuitConfig.preview_ttc_s` | 2.0 s | 전방 주시 거리 = 2 m + 2 s × 속도. 고속에서 너무 길다: 22 m/s, R=400 m 곡선 출구에서 0.6 m 벗어났다 |
| `terminal_time_grid` | 4.0, 4.5, 5.0 s (원본 기본) | 짧게 넣으면 장애물을 늦게 봐서 충돌한 기록이 있다 (`config.py` 주석 참고) |

## 검증 결과

### 1. 원래 Expert와 같은가 (HighwayEnv, 연구 저장소 `scripts/expert/verify_morai_equivalence.py`)

| 확인 | 결과 |
|---|---|
| lock-step: 같은 상태를 원래 `ExpertPolicy`와 이 패키지에 동시에 넣고 매 스텝 명령 비교 (16 케이스, 36,000 스텝) | 가속도·조향 **최대 차이 0.0** (비트 단위 동일) |
| 폐루프: 이 패키지가 직접 운전, 웨이포인트 `ReferencePath` + 기본 장애물 거리 필터 | **15/16 성공** (원래와 같음. 실패 1건은 원래도 실패하던 R=15.5·gap=0.5·v=6.5 조합) |

### 2. 오프라인 고속도로 추월 (`examples/demo_highway_overtake.py`)

키네마틱 모델, 예시 차량(4.6 × 1.9 m, 축거 2.7 m), 직선 → R=400 m 곡선 → 직선, 차선 폭 3.5 m,
목표 22 m/s, `max_speed=25`, 나머지는 기본값. 움직이는 차량은 매 주기 현재 위치 박스로 넘겼다.

| 시나리오 | 결과 | 최소 박스 간격 | 비고 |
|---|---|---|---|
| `stopped_car`: 차선에 정지한 차, 자차 정지 상태 출발 | 충돌 없음, 차선 복귀 | 0.80 m | `standstill_start` 4회로 출발 |
| `lead_only`: 앞차 14 m/s, 자차 20 m/s | 충돌 없음, 차선 복귀 | 0.67 m | 최대 d = 2.9 m(옆 차선 중앙 3.5 m까지 안 감), 복귀 시 앞차와 8.2 m |
| `rear_left`: 위 + 왼쪽 차선 25 m 뒤에서 26 m/s 접근 | **3.6초에 충돌** | 0 m | 뒤차를 정지 박스로 보고 차선 변경 |

FOT 계산 시간(이 PC, WSL2): 저속(3~6.5 m/s) 평균 약 38 ms, 22 m/s에서 평균 104~121 ms, 최대 246 ms.

### 3. 단위 테스트 (`tests/`)

원본 파일 해시, gymnasium/highway_env 없이 import, 경로 투영(부호·폐경로·끝단 연장·힌트),
곡선 추종, 곡선 위 정지 장애물 회피, 정지 후 재출발(교착 재현), 재출발 중 앞 장애물에서 멈춤,
속도 상한 경고. Python 3.8 / 3.10 모두 16 passed, 1 xfailed.

## 알려진 한계

1. **움직이는 차량 예측이 없다.** `fot_rev0`는 정지 장애물용(`_static`)이다. 장애물은 매 주기 현재 위치의
   정지 박스로 들어간다. 그래서 옆 차선 뒤에서 빠르게 오는 차는 보이지 않거나(기본 필터: 뒤 10 m까지만 넘김)
   "뒤에 서 있는 차"로 보여서 차선 변경을 막지 못한다(`rear_left` 충돌). 추월에 쓰려면 **차선 변경 전 옆 차선 간격을
   판단하는 층**(갭 판단, 불가하면 추종)이 따로 있어야 한다.
2. **목표 속도 변화 추종이 매우 느리다.** 원본 FOT는 종방향 4차 다항식을 매번 **초기 가속도 0**으로 다시 만든다
   (`_build_longitudinal_polynomial`, 입력 인자 없음). 10 Hz로 재계획하면 MPC는 늘 평평한 앞부분만 따라간다.
   측정값: 정지 상태에서 목표 5 m/s를 주면 6초 뒤 1.6 m/s, 1.66 m/s에서 목표 0을 주면 5.5초 뒤에도 1.07 m/s.
   목표 0을 줘도 FOT가 0.5 m/s 후보를 고를 수 있어서 정확히 서지 않는다. ACC 추종이나 정지선 정지를 이 종방향
   출력에 맡기기는 어렵다. 목표 속도를 5초 안에 `max_accel`로 도달할 수 없을 만큼 크게 바꾸면 FOT 후보가 전부
   불가능해져 폴백 경로로 간다. HighwayEnv 검증에서는 항상 현재 속도 유지였기 때문에 드러나지 않았다.
   (`tests/test_controller.py`의 xfail 테스트가 이 한계를 기록한다.)
3. **고속에서 계산이 느리다.** 22 m/s면 FOT 참조선이 120 m가 되어 평균 약 100 ms가 걸린다. 10 Hz 주기를 넘으므로
   ROS에서는 계획과 제어를 다른 타이머로 돌려야 한다(예제 노드가 그렇게 한다).
4. **PP 코너 출구 오차.** 곡률이 계단식으로 바뀌는 곳에서 전방 주시 거리만큼 코너를 파고들거나 벗어난다
   (5 m/s·R=20 m: 0.73 m, 22 m/s·R=400 m: 0.6 m). FOT가 4~5초에 걸쳐 차선 중앙으로 되돌린다.
5. **추월 시 측방 여유가 작다.** 옆 차선 중앙까지 넘어가지 않고, 충돌 여유(0.8 m)를 겨우 만족하는
   목표 오프셋(d ≈ 2.9 m)을 고른다. 앞차 옆을 약 0.7~1.0 m 간격으로 지나간다.
6. **여러 장애물.** `fot_rev0`는 한 호출에 박스 크기 하나만 받는다. 가장 큰 길이·폭으로 통일한다(보수적).
   장애물 2개 이상이 차선을 막으면 원본의 정지 모드가 켜지는데, 이 경로는 검증하지 않았다.
7. **경로 끝.** 열린 경로는 끝에서 직선으로 연장된다. 목표 지점에서 멈추는 것은 호출자가 목표 속도로 처리한다.

## 원래 Expert와 달라진 점

FOT·PP·MPC가 계산하는 내용은 그대로다. 달라진 것은 입출력과 아래 네 가지다.
- 시뮬레이터 결합 제거: HighwayEnv 경로 객체 대신 웨이포인트 `ReferencePath`, 정규화 액션 대신 물리 단위 출력.
- 장애물 여러 개 입력 (크기는 최댓값으로 통일, 경로 기준 거리 필터: 뒤 10 m, 앞 = FOT 참조선 길이, 옆 10 m).
- 목표 속도 지정 (원래는 항상 현재 속도 유지).
- `standstill_start`: 거의 정지한 상태(0.3 m/s 미만)에서 FOT가 실패하면, 직전 계획을 유지하는 대신 차선 중앙 +
  가속 램프(MPC 가속 한계, 목표 속도에서 멈춤)로 출발한다. 원본 FOT는 정지 근처에서 가끔 후보를 못 찾는데
  (R=20 m 곡선, v0=0.02 m/s에서 0개, 0.05 m/s부터 다시 찾음), 그때 원래 방식은 직전 "정지 유지" 계획을
  계속 따라가서 **영영 출발하지 못한다**(테스트에서 재현: 10초 동안 0 m 이동). 램프 중에는 원본
  `compute_front_gap`으로 차선 중앙 위 장애물 앞에서 멈추도록 MPC 거리 제약을 건다.
