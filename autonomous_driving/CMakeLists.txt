cmake_minimum_required(VERSION 3.0.2)
project(autonomous_driving)

add_compile_options(-std=c++17)

find_package(catkin REQUIRED COMPONENTS
  roscpp
  std_msgs
  sensor_msgs
  geometry_msgs
  morai_msgs
  message_generation
)

find_package(Eigen3 REQUIRED)
find_package(OsqpEigen REQUIRED)

## ---- 커스텀 메시지 등록 (localization_node -> vehicle_control 인터페이스) ----
add_message_files(
  FILES
  LocalizationState.msg
)

## LocalizationState가 std_msgs/Header를 쓰므로 std_msgs 의존 명시
generate_messages(
  DEPENDENCIES
  std_msgs
)

catkin_package(
  CATKIN_DEPENDS roscpp std_msgs sensor_msgs geometry_msgs morai_msgs message_runtime
)

include_directories(
  ${catkin_INCLUDE_DIRS}
  ${EIGEN3_INCLUDE_DIR}
)

# ---- control 레이어: 조향 MPC + 종방향 제어 노드 ----
add_executable(vehicle_control src/control/vehicle_control.cpp)
# ${PROJECT_NAME}_generate_messages_cpp : 우리 LocalizationState.h가 먼저 생성되도록 보장
add_dependencies(vehicle_control ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
target_link_libraries(vehicle_control
  ${catkin_LIBRARIES}
  OsqpEigen::OsqpEigen
)

# ---- localization 레이어: GPS/IMU 기반 위치추정 + 경로추종 노드 ----
# (Eigen은 헤더온리라 링크 불필요, OSQP는 안 씀)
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

# ---- 나중에 perception/planning 노드 추가되면 여기에 add_executable 추가 ----
