cmake_minimum_required(VERSION 3.0.2)
project(autonomous_driving)
# C++17 및 MPC 행렬 연산 가속을 위한 -O3 최적화 옵션
add_compile_options(-std=c++17 -O3)
find_package(catkin REQUIRED COMPONENTS
  roscpp
  std_msgs
  sensor_msgs
  geometry_msgs
  nav_msgs
  morai_msgs
  message_generation
  cv_bridge
  tf
)
find_package(Eigen3 REQUIRED)
find_package(OsqpEigen REQUIRED)
find_package(OpenCV REQUIRED)
## ---- 커스텀 메시지 등록 ----
add_message_files(
  FILES
  LocalizationState.msg   # localization_node -> vehicle_control 인터페이스
  # LaneState.msg          # lane_detection_node -> vehicle_control 인터페이스 (TODO: msg 파일 아직 로컬에 없음, 받으면 주석 해제)
  LidarCluster.msg        # lidar_node 클러스터링 결과 하나
  LidarClusterArray.msg   # lidar_node -> 카메라 융합 노드 인터페이스
  Detection2D.msg         # camera_detection_node(YOLO) 2D 탐지 결과 하나
  Detection2DArray.msg    # camera_detection_node -> 카메라 융합 노드 인터페이스
  RecognizedObject.msg    # object_fusion_node 최종 결과 하나 (라이다+카메라 매칭)
  RecognizedObjectArray.msg
)
## LocalizationState가 std_msgs/Header를, LidarCluster(Array)가 geometry_msgs(Point/Vector3)를 쓰므로 의존 명시
generate_messages(
  DEPENDENCIES
  std_msgs
  geometry_msgs
)
catkin_package(
  CATKIN_DEPENDS roscpp std_msgs sensor_msgs geometry_msgs nav_msgs morai_msgs message_runtime cv_bridge tf
)
include_directories(
  ${catkin_INCLUDE_DIRS}
  ${EIGEN3_INCLUDE_DIRS}
  ${EIGEN3_INCLUDE_DIR}
  ${OpenCV_INCLUDE_DIRS}
)
# ---- control 레이어: 조향 MPC + 종방향 제어 노드 ----
add_executable(vehicle_control src/control/vehicle_control.cpp)
# ${PROJECT_NAME}_generate_messages_cpp : 우리 LocalizationState.h가 먼저 생성되도록 보장
add_dependencies(vehicle_control ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
target_link_libraries(vehicle_control
  ${catkin_LIBRARIES}
  OsqpEigen::OsqpEigen
)
# ---- control 레이어(대안): 조향 Stanley + 종방향 제어 노드 ----
# (순수 기하학 제어라 Eigen/OSQP 불필요 - vehicle_control보다 가벼움)
# TODO: src/control/vehicle_control_stanley.cpp 아직 로컬에 없음 - 받으면 아래 주석 해제
# add_executable(vehicle_control_stanley src/control/vehicle_control_stanley.cpp)
# add_dependencies(vehicle_control_stanley ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
# target_link_libraries(vehicle_control_stanley
#   ${catkin_LIBRARIES}
# )
# ---- localization 레이어: GPS/IMU 센서전처리 + robot_localization(/odom) 구독 +
#      경로추종 계산 노드 ----
add_executable(localization_node src/localization/localization_node.cpp)
add_dependencies(localization_node ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
target_link_libraries(localization_node
  ${catkin_LIBRARIES}
)
# ---- localization 레이어: GPS 기반 waypoint 기록 노드 (기존 유지) ----
add_executable(waypoint_recorder_node src/localization/waypoint_recorder_node.cpp)
add_dependencies(waypoint_recorder_node ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
target_link_libraries(waypoint_recorder_node
  ${catkin_LIBRARIES}
)
# ---- localization 레이어: 시뮬 배속(r) 추정 노드 (원래 팀원 파이썬 노드를 C++로 이식,
#      2026-09-02) - GPS/속도계/IMU로 GT 없이 r을 추정해서 /sim_rate로 발행.
#      localization_node의 EgoSpeedPreprocessor가 이 토픽을 구독해서 /odom/wheel_speed를
#      보정함. Eigen/OSQP 불필요 - 표준 메시지 타입만 씀. ----
add_executable(sim_rate_estimator src/localization/sim_rate_estimator.cpp)
add_dependencies(sim_rate_estimator ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
target_link_libraries(sim_rate_estimator
  ${catkin_LIBRARIES}
)
# ---- perception 레이어: 카메라 그레이스케일 차선인식 노드 (C++ 전환) ----
# 예전 Python 버전(scripts/lane_detection_node.py)은 참고용으로 남겨두되 더 이상 설치 안 함.
# TODO: src/perception/lane_detection_node.cpp 아직 로컬에 없음 - 받으면 아래 주석 해제
# add_executable(lane_detection_node src/perception/lane_detection_node.cpp)
# add_dependencies(lane_detection_node ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
# target_link_libraries(lane_detection_node
#   ${catkin_LIBRARIES}
#   ${OpenCV_LIBRARIES}
# )
