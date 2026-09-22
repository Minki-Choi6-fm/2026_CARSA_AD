cmake_minimum_required(VERSION 3.0.2)
project(autonomous_driving)

add_compile_options(-std=c++17)

find_package(catkin REQUIRED COMPONENTS
  roscpp
  std_msgs
  sensor_msgs
  geometry_msgs
  nav_msgs
  morai_msgs
  cv_bridge
)

find_package(Eigen3 REQUIRED)
find_package(OsqpEigen REQUIRED)
find_package(OpenCV REQUIRED)

# 2026-09-22: 커스텀 메시지(LocalizationState, LidarCluster(Array), Detection2D(Array),
# RecognizedObject(Array))는 morai_msgs로 이동함 - 이 패키지는 더 이상 메시지를 직접
# 생성하지 않고, morai_msgs가 생성한 메시지를 그대로 가져다 씀 (아래 find_package의
# morai_msgs 컴포넌트로 이미 연결됨).

catkin_package(
  CATKIN_DEPENDS roscpp std_msgs sensor_msgs geometry_msgs nav_msgs morai_msgs cv_bridge
)

include_directories(
  ${catkin_INCLUDE_DIRS}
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
#      경로추종 계산 노드 (Eigen은 헤더온리라 링크 불필요, OSQP는 안 씀.
#      GPS/IMU 좌표변환/칼만필터 자체는 robot_localization(navsat_transform_node+
#      ekf_localization_node, 검증된 외부구현)이 하고, 그 앞단 전처리(타입변환+
#      covariance 실시간추정)와 뒷단 경로추종 계산은 이 노드 하나로 통합됨) ----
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

# ---- perception 레이어: 카메라 그레이스케일 차선인식 노드 (C++ 전환) ----
# 예전 Python 버전(scripts/lane_detection_node.py)은 참고용으로 남겨두되 더 이상 설치 안 함.
# TODO: src/perception/lane_detection_node.cpp 아직 로컬에 없음 - 받으면 아래 주석 해제
# add_executable(lane_detection_node src/perception/lane_detection_node.cpp)
# add_dependencies(lane_detection_node ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
# target_link_libraries(lane_detection_node
#   ${catkin_LIBRARIES}
#   ${OpenCV_LIBRARIES}
# )
