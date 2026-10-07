# 27. 고속도로 추월 FOT (`fot_planner`)

고속도로 구간(`/zone/unlimited`)에서 느린 앞차를 **좌우 어느 쪽으로든** 추월하는 경로 계획기.
연구실에서 검증한 FOT(Frenet Optimal Trajectory, `fot_rev0`)를 그대로 쓰고, 제어는 팀 `vehicle_control`(PP + PID)이 한다.

- 켜기: `roslaunch autonomous_driving autonomous_driving.launch highway_planner:=fot`
- 기본값은 `highway_planner:=lattice` 로, **지금 동작과 똑같다**(노드가 안 뜨고 path_mux 도 예전처럼 고른다).

## 1. 왜 필요한가

지금 스택은 차로 안의 차를 전부 추종한다(`decision_core.hpp`: `Vehicle -> Follow`). 그래서 고속도로에서 느린 앞차를 만나면
끝까지 따라간다. 고속도로 구간(s ≈ 1119~1600)은 약 480 m 이고 최고속도가 100 km/h 라서, 추월하면 랩타임을 줄일 수 있다.
조건은 **충돌이 없어야 한다**는 것이다.

## 2. 연결

```
/odom, /ego_status, /Object_topic, /zone/unlimited
        │
   fot_planner.py ──┬─ /fot_path ──────────────┐
   (lib/fot)        └─ /speed_limit/avoid_fot ─┤
                                               ▼
lattice_planner ─ /lattice_path_old ──>  path_mux.py  ── /lattice_path ──> vehicle_control (PP+PID) ─> /ctrl_cmd
frenet_planner  ─ /frenet_path ───────>  (highway_src) ── /speed_limit/avoid ─> behavior_fsm ─> /target_velocity
```

- 고속도로 안에서 path_mux 는 `/fot_path` 를 `/lattice_path` 로 낸다. 제어기, ACC, 보행자/끼어들기 노드는 지금처럼 `/lattice_path` 만 본다. 코드를 바꿀 필요가 없다.
- 속도는 FOT 가 정하지 않는다. 경로가 옆 차로로 들어가면 `acc_planner` 가 그 경로 위의 앞차를 따라간다. 원래 차로의 느린 앞차가 경로에서 빠지므로 속도가 올라간다.
- `/speed_limit/avoid_fot` 는 상한만 낸다. 대상은 (a) 끝나는 차로에서 못 나갈 때의 마감 제동, (b) 양보, (c) 합쳐 들어올 차 추종이다.
- FOT 가 경로를 0.5 s 넘게 못 찾으면 `/fot_path` 를 멈춘다. 그러면 path_mux 가 **곧바로**(min_hold 없이) lattice 로 넘어간다. lattice 는 계속 같이 돌고 있다.
- FOT 가 운전하는 동안 path_mux 는 lattice 의 `/speed_limit/avoid_old`(lane_merge 양보 상한)를 합치지 않는다. 그 상한은 "4차로→1차로 한 칸씩" 을 전제로 하는데, FOT 는 그 차로로 안 갈 수도 있다.

## 3. 구조 (파일)

| 파일 | 내용 |
|---|---|
| `src/planning/lib/fot/decision.py` | 추월 판단: 목표 차로(유지/왼쪽/오른쪽) |
| `src/planning/lib/fot/fot.py` | 원본 FOT 감싸기, 차로 기하(`lane_profile.csv`), 물체 예측, 한 틱(`HighwayPlanner.step`) |
| `src/planning/lib/fot/_vendor/` | 원본 `frenet_planner_rev0_static.py` (수정 금지, 출처 `PROVENANCE.md`) |
| `src/planning/nodes/fot_planner.py` | ROS 노드 (10 Hz) |
| `src/planning/nodes/path_mux.py` | `~highway_src` 추가 (fot / lattice) |
| `src/planning/test/test_fot_overtake.py` | 단위 테스트 (ROS 불필요) |
| `src/planning/tools/sim_fot_highway.py` | 실제 지도 위 오프라인 폐루프 시뮬 (추월 켬/끔 비교) |

## 4. 한 틱에 하는 일 (`HighwayPlanner.step`)

1. **물체 정리와 예측**: 분류는 lattice lane_merge 와 같다.
   - `npc_list` 는 속도를 아는 차다.
   - `obstacle_list` 에서 길이 2~6.5 m 는 속도를 모르는 차다(라이다만 잡힌 옆/뒤 차).
   - 그보다 작은 것은 정지물(콘), 6.5 m 를 넘는 것은 벽이라 무시한다. 보행자는 넣지 않는다(`pedestrian_limit` 몫).
   - 예측은 **자기 차로 중앙선을 따라 등속**으로 6 s 한다. 직선 등속으로 밀면 곡선에서 옆 차로 차가 엉뚱한 차로로 나간다.
   - 속도 모르는 차는 "서 있다"/"자차 속도로 간다" 두 가설을 모두 장애물로 넣는다.
2. **추월 판단** (`decision.py`)
   - 차로별 기대 속도 = 앞쪽 물체마다 `v_o + (간격 − 필요간격)/6 s` 의 최솟값.
   - 옆 차로가 **2 m/s 이상** 빠르고 안전하면 변경한다. 한 번에 한 칸이고, 변경 뒤 3 s 는 쉰다.
   - 안전 조건: 4 s 동안 등속 예측으로 앞 `3 m + 0.6 s × 자차속도`, 뒤 `3 m + 0.8 s × 뒤차속도` 간격이 유지되고 앞뒤가 뒤바뀌지 않아야 한다. 속도 모르는 차는 뒤 30 m ~ 앞 12 m 안에 있으면 거절한다.
   - 변경 중에 위험해졌는데 아직 1.2 m 안쪽이면 원래 차로로 돌아간다. 더 넘어갔으면 끝까지 간다.
   - 지금 차로가 끝나면(4차로, s ≈ 1292) 8 s 전부터 이득과 관계없이 옆으로 나간다. 못 나가면 끝 앞에서 설 수 있는 속도로 제한한다.
   - 모든 차로가 함께 합쳐지는 깔때기(s ≈ 1600) 100 m 전부터, 그리고 합쳐지는 중인 차로(중앙 간격 < 2.8 m)로는 새 변경을 하지 않는다.
3. **합쳐 들어올 차와 순서 정하기** (`merge_limit`): 대상은 예측 궤적이 내 차로에 들어오는 차다. 앞차뿐 아니라 **옆 차로 뒤에서 오는 차도 포함**한다.
   - 그 차가 들어오는 시각에 자차가 충분히 앞서 있으면 그냥 간다.
   - 아니면 그 시각에 그 차 뒤로 `8 m + 1 s × 그 차 속도` 를 두도록 평균 속도를 제한한다. 즉 먼저 보낸다.
   - ACC 는 그 차가 경로 통로에 들어온 뒤에야 반응하기 때문에 따로 둔다. 시뮬에서 톨게이트 앞 충돌 2건이 이 경우였다(앞차가 차로째 들어옴, 감속 중 뒤차와 나란히 합류).
4. **FOT**: 기준선은 목표 차로의 측량 중앙선(`lane_profile.csv`)이다. 종단 후보는 중앙 ±0.3 m, 변경 시간 3/4/5 s 이다.
   - 모든 후보가 충돌이면 속도를 4/8/14 m/s 낮춰 다시 찾는다(**양보**). 찾으면 그 계획의 1 s 뒤 속도를 상한으로 낸다.
5. **출력**: 자차 뒤 4 m + FOT 궤적 + 차로 중앙선 연장을 0.5 m 간격으로 낸다. 길이는 `max(80 m, 8 s × 속도)` 이다.

## 5. 원본 Expert(seoyoung 브랜치)·기존 frenet_planner 와의 차이

| | 원본 expert (`fot_pp_mpc`) | 이 노드 | 기존 `frenet_planner` |
|---|---|---|---|
| 용도 | HighwayEnv 정지 장애물 1개 회피 | 고속도로 차로 단위 추월 | 일반 도로 정적 장애물 회피 |
| 궤적 | FOT (횡 5차 d(t) + 종 4차 s(t)) | **같은 원본 함수** | 기하 d(s) smoothstep |
| 충돌 판정 | 장애물 지금 위치(정지 가정) | **시각 t 의 예측 상자** | 도착 시각 예측 |
| 회피 방향 | 왼쪽만 (`d ∈ [−0.55, 4.05]`) | **좌우 모두**, 목표 차로를 판단해서 정함 | ±1 차로 |
| 정지(blocked) 모드 | 있음 | 끔 (종방향은 ACC) | 없음 |
| 제어 | PP + 종 MPC | 팀 `vehicle_control` | 팀 `vehicle_control` |

원본 파일은 한 글자도 바꾸지 않았다. 계획을 한 번 하는 동안만 원본의 충돌 관문(`_native_fot_feasible`)을 감싼다.
운동학 관문(속도/가속/곡률/경계)은 원본 그대로 통과시키고, 충돌만 시간 동기로 다시 본다. 상자 계산은 원본 함수를 쓴다.
원본의 `v²κ` 관문은 끈다(원본 기본값도 `None`). 이 관문은 도로 곡률까지 합친 값이라서, s ≈ 1592 곡선에서 25 m/s 일 때 모든 후보가 걸려 계획이 끊겼다.
곡선 감속은 ACC 몫이다(고속도로 안에서는 일부러 곡률 제한을 걸지 않는다).

## 6. 검증

### 단위 테스트 (`python3 test/test_fot_overtake.py`, 27개 통과)
- 같은 차로에서 멀어지는 앞차가 있어도 차로를 유지할 수 있다. 원본 관문은 이 경우를 막는다.
- **rear_left**: 왼쪽 차로 25 m 뒤에서 26 m/s 로 오는 차가 있으면 변경을 거절한다. seoyoung 브랜치 오프라인 실험에서 충돌하던 장면이다.
- 오른쪽 추월, 양쪽 위험 시 유지, 속도 모르는 차 옆이면 변경 안 함, 변경 초반 복귀, 4차로 마감, 깔때기 금지.

### 오프라인 폐루프 시뮬 (`python3 tools/sim_fot_highway.py`)
실제 지도에서 NPC 를 IDM 으로 움직이고, 추월을 켰을 때와 껐을 때(차로 유지 + 추종)를 비교했다.

| 시나리오 | 추월 켬 | 추월 끔 | 충돌 | 최소 여유 |
|---|---|---|---|---|
| 진입 직후 4→3 합류 + 느린 앞차 | 21.2 s | 26.6 s | 0 | 1.62 m |
| 오른쪽 추월 (2·1차로 느림) | 13.2 s | 19.6 s | 0 | 1.63 m |
| 왼쪽 뒤 빠른 차 + 오른쪽 옆 차 (기다렸다 추월) | 22.8 s | 29.4 s | 0 | 1.38 m |
| 양옆 막힘 (추월하면 안 됨) | 22.9 s | 22.9 s | 0 | 1.43 m |

무작위 교통 90판(`--random 30`, seed 7/11/23, NPC 5~9대, 12~26 m/s):

| | 추월 켬 | 추월 끔 |
|---|---|---|
| 충돌한 판 | **0 / 90** | 0 / 90 |
| 최소 여유 | 1.27 m | 1.30 m |
| 평균 통과 시간 | 24.14 s | 25.52 s |

- 추월을 켜면 평균 1.38 s 빨라졌다. 28판은 빨라졌고(최대 12.4 s), 45판은 같았고, **17판은 느려졌다**(최대 4.0 s).
- 느려진 판은 추월해 들어간 차로에서 합류 지점 양보에 걸린 경우다. 충돌을 우선해서 그대로 둔다.
- 이 시뮬로 찾아서 고친 것:
  - 톨게이트 곡선에서 `v²κ` 관문 때문에 계획이 전멸했다.
  - 합쳐 들어오는 앞차를 늦게 따라가 충돌했다.
  - 감속하는 사이 옆 차로 뒤차와 나란히 합류해 충돌했다.
  - 30 m 뒤 차까지 먼저 보내려다 합류 구간에서 멈춰 0.09 m 로 스쳤다.

> ⚠️ 이 시뮬은 자차가 경로를 오차 없이 따라가고, 인지/위치추정 오차와 MORAI 동역학이 없다. 실제 여유는 이보다 작다.
> MORAI 에서 확인하기 전까지는 기본값을 `lattice` 로 둔다.

## 7. 알려진 한계 / MORAI 에서 확인할 것

- **충돌이 우선이다**: 판단이 애매하면 양보한다. 톨게이트 앞에서 3대가 나란히 달리면 뒤로 빠져 다른 차를 먼저 보내므로, 추월을 안 할 때보다 느릴 수도 있다.
- **NPC 가 양보하지 않는다고 가정한다**: 시뮬 NPC 는 자기 차로만 따라간다. MORAI NPC 가 끼어들거나 차로를 바꾸면, 횡속도는 1 s 까지만 예측에 반영된다.
- **/odom 기준점**: 상자를 `/odom` 위치 중심으로 놓는다. `base_link`(= GPS 위치)가 차 중심이 아니면 상자가 앞뒤로 어긋난다. 종 여유(1 m + 0.3 s × 속도)가 이를 덮지만 확인이 필요하다.
- **카메라 차선 보정 없음**: 기준선은 지도(측량) 차로다. `lane_path_fusion` 의 카메라 보정은 쓰지 않는다. 위치추정 오차가 크면 차로 중앙에서 그만큼 벗어난다.
- **측량 차로 품질**: `lane_profile.csv` 가 실제 차로와 다르면 판단과 경로가 모두 틀린다. 특히 s ≈ 1520~1600 깔때기 모양을 확인해야 한다.
- **계산 시간**: 이 PC 에서 계획 1회 평균 약 10 ms, 최대 약 30 ms 였다(10 Hz 주기 안). 팀 PC 에서 `fot_planner.csv` 로 확인한다.
- lattice 의 lane_merge 는 4차로에서 1차로까지 왼쪽으로 차례로 옮겨 간다. FOT 는 이득이 있을 때만 바꾸고 마지막 차로를 고집하지 않는다. 대회 규정상 특정 차로로 나가야 하면 `decision.py` 에 조건을 더해야 한다.

## 8. 튜닝 / 진단

- 노드 파라미터: `~cruise_speed_kmh`(launch 의 `top_speed_kph`), `~change_gain`(기본 2.0 m/s), `~left_bias`(기본 0, 양수면 왼쪽 선호).
  나머지 값은 `decision.py::DecisionParams` 와 `fot.py::FotParams` 에 있고, 각 값의 이유가 주석에 있다.
- `rostopic echo /fot/state` 예: `CHANGE 2->1 fot v_c=100 lim=- | overtake 2->1 (+11.5 m/s)`
  - `status` 는 `fot`(정상), `yield`(감속 계획), `prev`(직전 경로 재사용), `fail`(lattice 로 넘어감) 중 하나다.
- 로그 `~/morai_logs/fot_planner.csv` (도커면 `/home/dev/catkin_ws/logs`): 틱마다 s, d, 속도, 판단, 상태, 상한, 거절 사유를 남긴다.
- 의존성: numpy, scipy (casadi 불필요).
