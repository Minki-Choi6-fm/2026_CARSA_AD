# 신호등 정지 기능 업데이트

신호등 관측과 고정 정지선 위치를 이용해 감속·정지 유지·재출발을 판단하도록 개선했습니다.

## 변경 내용

- `src/planning/lib/traffic_stop.py`: 정지선 접근 감속, 정지 유지, 통행 허용 신호의 0.5초 연속 확인 후 제한 해제를 구현했습니다. 마지막 좌회전 지점은 직진 초록만으로 출발하지 않습니다.
- `src/planning/nodes/traffic_light_limit.py`: 새 신호 관측과 `/odom`을 받아 `/speed_limit/traffic_light`를 발행합니다. 입력 단절과 위치 이상을 처리하고 `/traffic_light_stop/debug`에 판단 상태를 출력합니다.
- `config/traffic_stoplines.csv`: 정지선의 경로 누적거리, 신호 ID, 판단 규칙, 정지 적용 여부를 설정 파일로 분리했습니다. 기존 550.6m 우회전 정지 제외 조건은 유지했습니다.
- `src/perception/traffic_light_yolo.py`: 과거 색상 유지 처리 전의 새 관측값과 이미지 시각을 `/traffic_light_observation`으로 발행합니다. 기존 인지 토픽은 유지합니다.
- `src/planning/behavior_fsm.cpp`: 신호 기능 활성화 시 신호 속도 제한 노드가 없거나 끊겨도 정지 제한을 유지합니다.
- `src/control/vehicle_control.cpp`: 신호 기능 활성화 시 목표속도 단절을 정지로 처리하고, 목표속도가 0에 가까우면 가속을 차단하고 제동을 유지합니다.
- `launch/autonomous_driving.launch`, `launch/autonomous_driving_lane_centering.launch`: 새 신호 입력과 정지 보호 옵션을 연결했습니다. 기본 launch에는 신호 인식 해상도와 RViz 실행 옵션도 추가했습니다.

## 적용 및 검증 상태

- 신호 기능의 기본값은 기존처럼 비활성화이며 `traffic_light:=true`로 켭니다. 전체 정지 보호를 사용하려면 `acc:=true`, `controller:=external`로 실행합니다.
- 초기 감속도는 2m/s², 정지 여유는 `/odom` 기준 5m입니다. 실제 앞 범퍼 위치와 제동 성능에 맞춘 조정이 필요합니다.
- 자동 로직·ROS 연결·C++ 제어 연결 테스트와 빌드 검증을 완료했습니다. **MORAI 실제 주행 검증은 아직 수행하지 않았습니다.**
- 영상의 신호 박스 선택 방식은 기존대로입니다. 실제 주행에서 대상 신호 선택, 정지거리, 정지 유지 및 좌회전 신호 동작을 확인한 뒤 main 병합을 진행합니다.
