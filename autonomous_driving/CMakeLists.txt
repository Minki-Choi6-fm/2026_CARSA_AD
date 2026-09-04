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
  # ---- planning(src/planning) 이 추가로 쓰는 것들 ----
  rospy                 # path_tracker.py 등 python 노드
  roslib                # mock_lead_vehicle.cpp 의 ros::package::getPath
  visualization_msgs    # object_viz.cpp 의 MarkerArray
)
find_package(Eigen3 REQUIRED)
# OsqpEigen 을 뺐다 (2026-09-04).
#   vehicle_control.cpp 는 Eigen 은 쓰지만 OsqpEigen 은 include 조차 하지 않는다.
#   repo 전체에 osqp 를 쓰는 코드가 없다. 그런데 REQUIRED 라 이 패키지가 없는 PC 는
#   cmake configure 단계에서 실패해 planning/perception 까지 통째로 못 빌드했다.
#   팀원이 도커가 아니라 로컬에서 돌리므로 그대로 두면 아무도 빌드를 못 한다.
#   MPC 로 다시 갈 때 되살릴 것:  find_package(OsqpEigen REQUIRED)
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
  CATKIN_DEPENDS roscpp rospy roslib std_msgs sensor_msgs geometry_msgs nav_msgs
                 visualization_msgs morai_msgs message_runtime cv_bridge tf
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

# =====================================================================
# planning 레이어 (src/planning) : 전역경로 추종 + lattice 회피 + ACC/FSM
# ---------------------------------------------------------------------
# 원래 별도 catkin 패키지(path_tracking)였던 것을 이 패키지 안으로 병합했다.
# catkin 은 package.xml 을 찾은 디렉터리 아래로는 더 내려가지 않아서
# (catkin_pkg 의 find_package_paths 가 찾는 즉시 하위 탐색을 끊는다),
# 패키지 안에 패키지를 중첩하면 조용히 무시된다.
#
# 디렉터리 규칙 - 바꾸면 경로 로딩이 깨진다:
#   src/planning/scripts/  python 노드. 패키지 루트를 dirname(dirname(__file__))
#                          으로 잡으므로 path/ 와 반드시 형제여야 한다.
#   src/planning/path/     전역경로 CSV
#   src/planning/map/      MGeo (link_set/node_set/global_info)
#   src/planning/include/planning/  순수 로직 헤더(gtest 대상)
# =====================================================================
include_directories(src/planning/include)

add_executable(mock_obstacle_pub src/planning/mock_obstacle_pub.cpp)
add_dependencies(mock_obstacle_pub ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
target_link_libraries(mock_obstacle_pub ${catkin_LIBRARIES})

add_executable(object_viz src/planning/object_viz.cpp)
add_dependencies(object_viz ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
target_link_libraries(object_viz ${catkin_LIBRARIES})

add_executable(lattice_planner src/planning/lattice_planner.cpp)
add_dependencies(lattice_planner ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
target_link_libraries(lattice_planner ${catkin_LIBRARIES})

add_executable(behavior_fsm src/planning/behavior_fsm.cpp)
add_dependencies(behavior_fsm ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
target_link_libraries(behavior_fsm ${catkin_LIBRARIES})

add_executable(acc_planner src/planning/acc_planner.cpp)
add_dependencies(acc_planner ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
target_link_libraries(acc_planner ${catkin_LIBRARIES})

add_executable(mock_lead_vehicle src/planning/mock_lead_vehicle.cpp)
add_dependencies(mock_lead_vehicle ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
target_link_libraries(mock_lead_vehicle ${catkin_LIBRARIES})

## ---- planning 순수 로직 단위테스트 (catkin_make run_tests 로 실행) ----
## catkin_add_gtest 는 이 catkin 버전 기준 core gtest 만 링크하고 gtest_main
## (=main())은 빼므로, 테스트 파일에 main() 을 안 두는 우리 방식에선
## gtest_main 을 직접 링크해야 "undefined reference to main" 이 안 난다.
catkin_add_gtest(acc_core_test src/planning/test/acc_core_test.cpp)
if(TARGET acc_core_test)
  target_link_libraries(acc_core_test ${catkin_LIBRARIES} gtest_main)
endif()

catkin_add_gtest(road_core_test src/planning/test/road_core_test.cpp)
if(TARGET road_core_test)
  target_link_libraries(road_core_test ${catkin_LIBRARIES} gtest_main)
endif()

catkin_add_gtest(behavior_core_test src/planning/test/behavior_core_test.cpp)
if(TARGET behavior_core_test)
  target_link_libraries(behavior_core_test ${catkin_LIBRARIES} gtest_main)
endif()
