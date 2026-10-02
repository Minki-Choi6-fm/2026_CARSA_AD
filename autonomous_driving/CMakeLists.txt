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
  cv_bridge
  tf
  # ---- planning(src/planning) 이 추가로 쓰는 것들 ----
  rospy                 # path_tracker.py 등 python 노드
  roslib                # lattice_planner.cpp(lane_table.csv)/vehicle_control.cpp(waypoint_csv 기본값)의 ros::package::getPath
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

# 2026-09-22: 커스텀 메시지(LocalizationState, LidarCluster(Array), Detection2D(Array),
# RecognizedObject(Array))는 morai_msgs로 이동함 - 이 패키지는 더 이상 메시지를 직접
# 생성하지 않고, morai_msgs가 생성한 메시지를 그대로 가져다 씀 (아래 find_package의
# morai_msgs 컴포넌트로 이미 연결됨).
##
## 2026-09-05 이관 히스토리: 예전엔 여기서 LocalizationState/LidarCluster(Array)/
## Detection2D(Array)/RecognizedObject(Array) 를 이 패키지 자체 메시지로 등록했다.
## LocalizationState는 실제로 쓰는 곳이 없어(발행/구독 코드가 이미 삭제된 죽은 메시지)
## 통째로 지웠고, 나머지 6개는 "우리 메시지끼리 모아둔다" 방침에 따라 morai_msgs/msg/ 로
## 옮겼다 (morai_msgs 는 이미 의존 중이라 이 패키지가 message_generation/message_runtime을
## 직접 가질 필요가 없어졌다 - morai_msgs 가 export 하는 걸 그대로 받는다).
catkin_package(
  CATKIN_DEPENDS roscpp rospy roslib std_msgs sensor_msgs geometry_msgs nav_msgs
                 visualization_msgs morai_msgs cv_bridge tf
)
include_directories(
  ${catkin_INCLUDE_DIRS}
  ${EIGEN3_INCLUDE_DIRS}
  ${EIGEN3_INCLUDE_DIR}
  ${OpenCV_INCLUDE_DIRS}
)
# ---- control 레이어: 조향 MPC + 종방향 제어 노드 ----
add_executable(vehicle_control src/control/vehicle_control.cpp)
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
# ---- localization 레이어(보존용, 2026-09-09): OdomBlender 재설계 이전의 "EKF가 위치까지
#      직접 낸다" 방식 스냅샷. launch에는 안 걸림 - 비교/롤백용으로 rosrun만 가능하게
#      빌드 타겟만 유지. 상세 배경은 ekf_localization_node.cpp 상단 주석 참고. ----
add_executable(ekf_localization_node src/localization/ekf_localization_node.cpp)
add_dependencies(ekf_localization_node ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
target_link_libraries(ekf_localization_node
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
#   src/planning/nodes/         실제 rosrun/roslaunch 되는 python 노드
#   src/planning/tools/         진단/분석용 python 스크립트 (launch에는 안 걸림)
#   src/planning/test/          C++ gtest + ROS 없이 도는 python 단위테스트
#   src/planning/lib/           위 python 들이 공유하는 순수 로직 모듈. nodes/tools/test
#                               의 스크립트가 dirname(dirname(__file__)) 로 이 폴더를
#                               찾으므로, 넷 다 반드시 planning/ 바로 밑 형제여야 한다.
#   src/planning/include/planning/  순수 로직 헤더(gtest 대상)
#   (2026-09-05: 원래 여기 있던 launch/ 는 autonomous_driving/launch/ 로 통합됐다)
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

add_executable(frenet_planner src/planning/frenet_planner.cpp)
add_dependencies(frenet_planner ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
target_link_libraries(frenet_planner ${catkin_LIBRARIES})

add_executable(behavior_fsm src/planning/behavior_fsm.cpp)
add_dependencies(behavior_fsm ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
target_link_libraries(behavior_fsm ${catkin_LIBRARIES})

add_executable(acc_planner src/planning/acc_planner.cpp)
add_dependencies(acc_planner ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
target_link_libraries(acc_planner ${catkin_LIBRARIES})
# ---- planning: 보행자 충돌 판단 + 정지 속도 제한 ----
add_executable(pedestrian_limit src/planning/pedestrian_limit.cpp)
add_dependencies(pedestrian_limit
  ${${PROJECT_NAME}_EXPORTED_TARGETS}
  ${catkin_EXPORTED_TARGETS}
)
target_link_libraries(pedestrian_limit
  ${catkin_LIBRARIES}
)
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

catkin_add_gtest(lane_merge_core_test src/planning/test/lane_merge_core_test.cpp)
if(TARGET lane_merge_core_test)
  target_link_libraries(lane_merge_core_test ${catkin_LIBRARIES} gtest_main)
endif()

catkin_add_gtest(frenet_core_test src/planning/test/frenet_core_test.cpp)
if(TARGET frenet_core_test)
  target_link_libraries(frenet_core_test ${catkin_LIBRARIES} gtest_main)
endif()
