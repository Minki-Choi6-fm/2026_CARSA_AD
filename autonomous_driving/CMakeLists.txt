cmake_minimum_required(VERSION 3.0.2)
project(autonomous_driving)

add_compile_options(-std=c++17)

find_package(catkin REQUIRED COMPONENTS
  roscpp
  std_msgs
  sensor_msgs
  geometry_msgs
  morai_msgs
)

find_package(Eigen3 REQUIRED)
find_package(OsqpEigen REQUIRED)

catkin_package(
  CATKIN_DEPENDS roscpp std_msgs sensor_msgs geometry_msgs morai_msgs
)

include_directories(
  ${catkin_INCLUDE_DIRS}
  ${EIGEN3_INCLUDE_DIR}
)

# ---- control 레이어: 조향 MPC + 종방향 PID 통합 제어 노드 ----
add_executable(vehicle_control src/control/vehicle_control.cpp)
add_dependencies(vehicle_control ${catkin_EXPORTED_TARGETS})
target_link_libraries(vehicle_control
  ${catkin_LIBRARIES}
  OsqpEigen::OsqpEigen
)

# ---- localization 레이어: GPS 기반 waypoint 기록 노드 ----
add_executable(waypoint_recorder_node src/localization/waypoint_recorder_node.cpp)
add_dependencies(waypoint_recorder_node ${catkin_EXPORTED_TARGETS})
target_link_libraries(waypoint_recorder_node
  ${catkin_LIBRARIES}
)

# ---- 나중에 perception/planning/localization 노드 추가되면 여기에 add_executable 추가 ----
# add_executable(perception_node src/perception/xxx_node.cpp)
# add_dependencies(perception_node ${catkin_EXPORTED_TARGETS})
# add_executable(planning_node src/planning/xxx_node.cpp)
# add_dependencies(planning_node ${catkin_EXPORTED_TARGETS})
