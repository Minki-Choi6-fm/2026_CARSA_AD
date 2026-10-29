// lattice_planner : 장애물 회피용 지역경로 생성기 (횡방향)
// ------------------------------------------------------------------
// 구독:  /local_path   (nav_msgs/Path)          기준 지역경로 (path_tracker가 발행)
//        /ego_status   (EgoVehicleStatus)        현재 위치·속도 (개발용, 나중 /odom)
//        /Object_topic (ObjectStatusList)        장애물 (perception, 지금은 mock)
// 발행:  /lattice_path       (nav_msgs/Path)     선택된 회피경로 -> 제어가 추종
//        /lattice_candidates (MarkerArray)       후보 전체 시각화 (초록=선택 빨강=충돌 회색=여유)
//
// 동작: 장애물이 경로 위에 있으면 차선 단위 후보경로 생성 -> 충돌검사 -> 최소비용 선택.
//       없으면 기준경로 그대로 통과.
#include <ros/ros.h>
#include <nav_msgs/Path.h>
#include <nav_msgs/Odometry.h>
#include <geometry_msgs/PoseStamped.h>
#include <std_msgs/Float64.h>
#include <std_msgs/Int32.h>
#include <std_msgs/Bool.h>
#include <morai_msgs/EgoVehicleStatus.h>
#include <morai_msgs/ObjectStatusList.h>
#include <morai_msgs/ObjectStatus.h>
#include <visualization_msgs/MarkerArray.h>

// "제한 없음" 약속값(1e6)을 behavior 쪽과 공유한다. 두 곳에 따로 적으면 어긋난다.
#include "planning/behavior_core.hpp"
#include "planning/acc_core.hpp"   // lateralHalfExtent - ACC 와 같은 판정식을 쓰기 위해
#include "planning/road_core.hpp"  // 옆 차로 유무 - 도로 밖 후보를 거른다
#include "planning/lane_merge_core.hpp"  // 알려진 차로감소 구간 선제 합류
#include "planning/npc_speed_filter.hpp" // 타 차량 속도를 위치 기록으로 다시 구하고 신뢰도를 판정 (합류 판단 입력)
#include <unordered_map>
#include "object_adapter.hpp"   // /Object_topic -> PlanningObject (민준 Decision Layer)
#include "decision_core.hpp"    // 객체 분류: Follow/Avoid/Stop/Boundary
#include <ros/package.h>
#include <string>
#include <vector>
#include <cmath>
#include <algorithm>
#include <limits>
#include <fstream>
#include <iomanip>
#include <cstdlib>

// 차로 폭 [m]. 2026-07-31 시뮬 실측값이다.
//   직선구간에서 차선 두 줄의 좌표 (72.85,-55.36) / (69.34,-55.44) 를 찍어
//   도로 수직 성분을 계산했다. 그 지점 곡률반경이 39928m(사실상 완전 직선)라
//   baseline 을 어떻게 잡아도 3.510m 로 동일했다(편차 0.001m). 종방향으로
//   어긋난 양도 0.060m 뿐이라 거의 순수 횡이동이었다.
//   한국 고속도로 표준 3.5m 와도 맞는다.
//
// 클래스 멤버가 아니라 파일 스코프에 두는 이유는 acc_planner.cpp 의 kTimerHz 와
// 같다. 이 패키지는 C++ 표준을 명시하지 않아 gnu++14 로 빌드되는데, 클래스 안의
// static constexpr 멤버는 ODR-use 시 클래스 밖 정의가 따로 필요할 수 있다.
static constexpr double LANE_WIDTH = 3.51;

class LatticePlanner
{
public:
  LatticePlanner()
  {
    ros::NodeHandle nh;
    ros::NodeHandle pnh("~");

    // 도로 경계표를 읽는다. build_lane_table.py 가 미리 만들어 둔 것이다.
    //
    // ⚠️ 못 읽으면 "옆 차로가 없다" 로 답하게 되어 회피가 통째로 꺼진다.
    //    조용히 넘어가면 안 되는 상태라 ERROR 로 남긴다. 이 선택의 근거는
    //    road_core.hpp 의 at() 주석 참고 - 모를 때 나가면 도로 밖이고,
    //    모를 때 안 나가면 ACC 가 속도를 줄인다. 두 실패의 무게가 다르다.
    std::string lane_csv;
    pnh.param<double>("merge_lat_accel", merge_lat_accel_, merge_lat_accel_);
    // 합류 판단에 쓰는 타 차량 속도를 위치 기록으로 다시 구해 안정화한다 (false 면 /Object_topic 보고 속도를 그대로 쓴다).
    pnh.param<bool>("npc_speed_filter", use_npc_filter_, true);
    pnh.param<double>("merge_commit_s", merge_params_.commit_s, merge_params_.commit_s);
    // 고속도로 입구(차로표 시작부터 merge_entry_len[m]): 서 있다 출발하는 차 모델 / 합류 시작 후 번복 금지 (2026-10-26)
    pnh.param<bool>("merge_starter", use_starter_, true);
    pnh.param<bool>("merge_entry_no_abort", entry_no_abort_, true);
    pnh.param<double>("merge_entry_len", merge_params_.entry_len, merge_params_.entry_len);
    pnh.param<double>("merge_starter_accel", merge_params_.starter_accel, merge_params_.starter_accel);
    pnh.param<double>("merge_npc_speed_cap", merge_params_.npc_speed_cap, merge_params_.npc_speed_cap);
    pnh.param<double>("merge_ahead_margin", merge_params_.ahead_margin, merge_params_.ahead_margin);
    // 합류 안정화 (2026-10-29): 이동 결정 유지 / 후보 충돌 검사에 필터링 속도 / 필요 간격을 뒤에 서는 쪽 속도로 (lane_merge_core.hpp 참고)
    pnh.param<double>("merge_commit_offset", merge_params_.commit_offset, merge_params_.commit_offset);
    pnh.param<double>("merge_move_commit_s", merge_params_.move_commit_s, merge_params_.move_commit_s);
    pnh.param<bool>("merge_relative_headway", merge_params_.relative_headway, merge_params_.relative_headway);
    pnh.param<bool>("merge_filtered_speed", merge_filtered_speed_, true);
    // 반응형 회피가 켜질 때 그 순간 상황을 CSV 로 남긴다(오작동 원인 추적용). 꺼도 주행에는 영향 없다.
    pnh.param<bool>("avoid_log", avoid_log_on_, true);
    {
      const char* home = std::getenv("HOME");
      std::string def = std::string(home ? home : ".") + "/catkin_ws/logs/avoid_events.csv";
      pnh.param<std::string>("avoid_log_path", avoid_log_path_, def);
    }
    pnh.param<std::string>("lane_table",
                           lane_csv,
                           ros::package::getPath("autonomous_driving") + "/map/lane_table.csv");
    if (lane_table_.load(lane_csv)) {
      ROS_INFO("[lattice] lane_table %zu points (%s)", lane_table_.size(), lane_csv.c_str());
    } else {
      ROS_ERROR("[lattice] cannot read lane_table: %s", lane_csv.c_str());
      ROS_ERROR("[lattice] every side offset will be rejected - avoidance is OFF");
      ROS_ERROR("[lattice] build it with: rosrun autonomous_driving build_lane_table.py");
    }

    // 실측한 차로별 경로표(map/lane_profile.csv, build_lane_profile.py 가 만든다).
    // 못 읽어도 lane_merge 기능만 꺼질 뿐 나머지 planning 은 그대로 동작해야 하므로
    // ERROR 가 아니라 WARN 이다.
    std::string profile_csv;
    pnh.param<std::string>("lane_profile",
                           profile_csv,
                           ros::package::getPath("autonomous_driving") + "/map/lane_profile.csv");
    if (merge_profile_.load(profile_csv) && lane_table_.loaded()) {
      // "지금 차로표 범위 안인가" 판정용 전체경로 누적거리. build_lane_profile.py 가
      // s 를 lane_table.csv 점 위 누적거리로 계산하므로 여기서도 같은 기준으로 만든다.
      // (/local_path 는 ~140점/약 70m 짜리 짧은 창이라 거기서 구간을 찾으면 안 된다 -
      //  2026-09-24 실주행에서 끝점을 못 찾아 기능이 안 켜진 적이 있다.)
      full_cum_.assign(lane_table_.size(), 0.0);
      for (std::size_t i = 1; i < lane_table_.size(); ++i) {
        full_cum_[i] = full_cum_[i - 1] + std::hypot(
            lane_table_.at(i).x - lane_table_.at(i - 1).x,
            lane_table_.at(i).y - lane_table_.at(i - 1).y);
      }
      ROS_INFO("[lattice] lane_merge profile loaded: s=%.0f~%.0f (4차로 끝 s=%.0f, 1차로 끝 s=%.0f) (%s)",
               merge_profile_.rangeStart(), merge_profile_.rangeEnd(),
               merge_profile_.curve(4).endS(), merge_profile_.curve(1).endS(),
               profile_csv.c_str());
    } else {
      merge_profile_ = lane_merge::LaneProfile();
      ROS_WARN("[lattice] cannot use lane_profile: %s - proactive merge is OFF", profile_csv.c_str());
    }

    sub_path_ = nh.subscribe("/local_path", 1, &LatticePlanner::pathCb, this);
    sub_ego_  = nh.subscribe("/ego_status", 1, &LatticePlanner::egoCb, this);
    sub_odom_ = nh.subscribe("/odom", 1, &LatticePlanner::odomCb, this);
    sub_obj_  = nh.subscribe("/Object_topic", 1, &LatticePlanner::objCb, this);
    // 터널(GPS 음영) 안 회피 감속 상한용 (2026-10-24). 아래 run() 의 tunnel_limit 참고.
    sub_shadow_ = nh.subscribe("/localization/gps_shadow", 1, &LatticePlanner::shadowCb, this);
    // 터널 "사람 경보" (pedestrian_limit 가 카메라 사람 검출/터널 상한이 걸려 있는 동안 True). 이 동안 사람 크기의 작은 물체는 회피 트리거에서 뺀다.
    pnh.param("tunnel_ped_suppress_avoid", ped_suppress_avoid_, true);
    pnh.param("tunnel_ped_suppress_size", ped_suppress_size_, 1.5);
    sub_ped_alert_ = nh.subscribe("/tunnel/ped_alert", 1, &LatticePlanner::pedAlertCb, this);
    pnh.param("tunnel_avoid_cap", tunnel_avoid_cap_, true);
    pnh.param("tunnel_avoid_min_kph", tunnel_avoid_min_kph_, 25.0);
    // 터널 감속 상한 해제 히스테리시스 (2026-10-29): 복귀 곡선을 새로 잡는 순간 요구 가속이 정확히 한계와 같아서 상한이 0.03~0.4초 풀렸다가 다시
    // 걸리며, 풀릴 때마다 목표속도 램프가 처음부터 다시 시작해 속도가 25 km/h 근처에서 못 올랐다(170439 bag 11.7~18초 CAP/free 교대 10번).
    // 상한이 걸린 뒤에는 조건이 풀려도 이 시간[s] 동안 마지막 상한을 그대로 낸다. 0 이면 끔. 터널(GPS 음영)에서만.
    pnh.param("tunnel_cap_hold_s", tunnel_cap_hold_s_, 0.5);
    // 회피 히스테리시스 (2026-10-29): 한 번 회피 대상이 된 물체는 추적/분류가 바뀌거나 한두 프레임 안 보여도(차 후면 조각이 0.3~0.6초씩
    // 끊김, 간격 1.41~1.45 m 경계에서 깜빡임) 지나갈 때까지 회피 대상으로 유지하고, 옆으로 정한 쪽은 그 사이 중앙(막힌 직진)으로 되돌리지
    // 않는다. 해제 조건: 물체 뒤끝을 max(avoid_pass_margin, 속도 x avoid_release_s) 만큼 지났거나 avoid_memory_max_s 동안 안 보였을 때.
    // (15:55/16:07 bag: 차 조각이 사라질 때마다 경로가 중앙으로 돌아가 충돌). 터널에서만(기본).
    pnh.param("avoid_hysteresis", avoid_memory_on_, true);
    pnh.param("avoid_hysteresis_tunnel_only", avoid_memory_tunnel_only_, true);
    pnh.param("avoid_pass_margin", avoid_pass_margin_, 5.0);
    pnh.param("avoid_release_s", avoid_release_s_, 1.0);
    pnh.param("avoid_memory_max_s", avoid_memory_max_s_, 8.0);
    pnh.param("avoid_memory_match_r", avoid_memory_match_r_, 2.5);
    // 앞쪽에서 사라진 물체의 빠른 해제 (2026-10-29): 위 8초는 차 옆을 지날 때 물체가 안 보이는 구간을 덮으려는 것인데, 아직 한참 앞(시야 안)에 있던
    // 물체가 사라진 경우는 "없어진 것"이다(180504 bag: 경로 중앙의 키 큰 얇은 조각이 14.3~14.7초 0.6초만 보이고 사라졌는데, 기억이 8초 남아 출구까지
    // 오프셋 3.45 m 로 벌어졌다). 물체가 자차 앞 avoid_unseen_ahead_m 보다 멀리 있는데 avoid_unseen_ahead_s 동안 안 보이면 바로 해제한다.
    // 차 후면 조각은 앞쪽에서도 0.3~0.6초씩 끊기므로 1초는 넘겨야 한다. avoid_unseen_ahead_s 0 이면 끔.
    pnh.param("avoid_unseen_ahead_s", avoid_unseen_ahead_s_, 1.0);
    pnh.param("avoid_unseen_ahead_m", avoid_unseen_ahead_m_, 8.0);
    // 터널 안에서 서 있는 차는 정적 장애물처럼 피한다 (2026-10-27). 평소 차량은 '추종' 대상이라 서 있는 차 뒤에서 그대로 멈춰 섰다.
    pnh.param("tunnel_avoid_stopped", tunnel_avoid_stopped_, true);
    pnh.param("tunnel_stopped_speed_kph", tunnel_stopped_kph_, 5.0);   // 이 속도 미만이면 서 있다고 본다
    pnh.param("tunnel_stopped_hold_s", tunnel_stopped_hold_s_, 1.0);   // 이 시간 이상 계속 서 있어야 회피 대상으로 바꾼다(앞차가 잠깐 선 경우 제외)
    pub_path_ = nh.advertise<nav_msgs::Path>("/lattice_path", 1);
    pub_cand_ = nh.advertise<visualization_msgs::MarkerArray>("/lattice_candidates", 1);
    pub_target_lane_ = nh.advertise<std_msgs::Int32>("/lane_merge/target_lane", 1);
    // 종방향 제약. behavior_fsm 이 min() 으로 합친다(설계 5.1.1 의 미구현 항목).
    // 목표속도가 아니라 상한이다. 제한할 이유가 없으면 behavior::kNoLimit 를 계속 낸다.
    pub_avoid_ = nh.advertise<std_msgs::Float64>("/speed_limit/avoid", 1);
    timer_ = nh.createTimer(ros::Duration(1.0 / 30.0), &LatticePlanner::run, this);
    ROS_INFO("[lattice_planner] started");
  }

private:
  // ---- 파라미터 ----
  // ---- 횡 후보 offset [m] ----
  //
  // 편도 2차선 도로에서 선택지는 "그대로" 아니면 "옆 차선" 둘뿐이다. 그래서
  // 연속 오프셋을 샘플링하지 않고 차선 단위로 이산화한다.
  //
  // 예전에는 {-3.0, -1.75, -1.0, 1.0, 1.75, 3.0} 에 가중치 {3,2,1,1,2,3} 을 썼는데
  // 세 가지가 잘못이었다.
  //
  //   1) 0 후보가 없었다. 회피 트리거가 걸리기만 하면 무조건 1m 이상
  //      움직였다. 장애물이 경로 옆에 살짝 걸쳐 그냥 차선을 유지해도 안전한
  //      경우에도 이유 없이 옆으로 나갔다.
  //
  //   2) +-1.0 과 +-1.75 는 어떤 장애물도 피하지 못한다. 충돌 판정 임계가
  //      장애물반경 + CAR_HALF_WIDTH(0.95) + SAFE_MARGIN(0.5) = 반경 + 1.45m 라,
  //      1.75m 를 비켜도 반경 0.3m 짜리 라바콘조차 못 넘긴다. 회피 능력이 0인
  //      후보였다.
  //
  //   3) 그런데 그 쓸모없는 후보들이 가장 쌌다(가중치 1, 2). 차로 3.51m 에
  //      차폭 1.892m 라 차선 내 여유가 편도 (3.51-1.892)/2 = 0.809m 뿐이어서
  //      +-1.0 은 0.19m, +-1.75 는 0.94m 를 침범한다. 대회 규정상 실선 침범은
  //      3초당 5초 페널티다. 아무것도 못 피하면서 페널티만 먹는 셈이었다.
  //
  // 유일하게 의미 있는 회피는 옆 차선으로 통째로 옮기는 것이고, 그 값이
  // LANE_WIDTH 다. 예전의 +-3.0 은 방향은 맞았지만 옆 차선 중심에서 0.51m
  // 어긋나 있었다.
  //
  // 부호: local 프레임이 x=진행방향, y=좌측(+) 이므로 음수 offset 이 우측이다.
  //
  // 실제 회피 미션은 교차로 한복판을 막은 상자다. 교차로 안에는 차선이 없으므로
  // (정지선에서 끊기고 건너편에서 다시 시작한다) 차로 단위로 움직일 이유가 없다.
  // 필요한 것은 상자를 비켜갈 만큼이고, 그 값은
  //   상자 절반폭 + CAR_HALF_WIDTH(0.95) + SAFE_MARGIN(0.5)
  // 이라 상자가 1~2m 폭이면 1.95~2.45m 다. 그래서 중간 오프셋을 촘촘히 두고
  // 비용을 |offset| 에 비례시켜 "충돌을 면하는 가장 작은 회피" 가 뽑히게 한다.
  //
  // 3차선 이상 구간이 확인되면 -2*LANE_WIDTH 를 추가한다.
  //
  // 뒤 2개(+2*LANE_WIDTH, +3*LANE_WIDTH)는 2026-09-24 lane_merge 전용으로
  // 추가됐다. K-City 콘 구간(4차로->1차로)처럼 한 번에 여러 차로를 건너야
  // 하는 "알려진 고정 구간"에서만 쓴다 - 일반 반응형 회피는 이 값을 절대
  // 안 고르도록 BASE_WEIGHT 를 극단적으로 크게 둔다(아래). lane_merge 쪽만
  // run() 에서 blocked[] 를 확인한 뒤 명시적으로 override 해서 고른다.
  //
  // 마지막 원소는 lane_merge 전용 "동적 슬롯"이다 (2026-10-01). 실측 차로표(lane_profile)의
  // 오프셋은 3.51 의 정수배가 아니라서(차로가 합쳐지는 구간에서 계속 변함) 고정값 후보로는
  // 못 표현한다. run() 이 매 틱 이 슬롯 값을 목표 오프셋으로 덮어쓰고, 안 쓸 땐 아래
  // 기본값(3*LANE_WIDTH)으로 둔다. BASE_WEIGHT 가 1000 이라 selectLane 이 스스로는 절대
  // 안 고르고, lane_merge 가 blocked[] 를 확인한 뒤 명시적으로 override 할 때만 쓰인다.
  std::vector<double> LANE_OFFSET  = {0.0, -1.0, -2.0, -3.0, -LANE_WIDTH, LANE_WIDTH,
                                      3.0 * LANE_WIDTH, 3.0 * LANE_WIDTH};

  // 비용.
  //
  // 제자리(0)를 압도적으로 싸게 둔다. 옆 차로가 비어 있어도 굳이 나가지 않고,
  // 원래 차로가 막혔을 때만 움직인다.
  //
  // 좌우가 대칭이 아니다. 정적장애물 구간과 보행자 구간 모두 자차는 1차로
  // (맨 왼쪽 차로)를 달리고 왼쪽은 황색 중앙선이다. 왼쪽으로 피하면 중앙선
  // 침범이고 반대편 차로로 들어가는 것이라 사고 위험도 크다. 오른쪽에는
  // 2차로가 있으므로 회피는 오른쪽으로 간다.
  //
  // 왼쪽을 아예 빼지 않고 큰 비용(20)으로 남겨둔 이유는, 오른쪽까지 막혔을 때
  // 마지막 수단으로라도 쓸 수 있게 하기 위해서다. 충돌 벌점이 100 이므로
  // "오른쪽이 전부 막혔고 왼쪽은 뚫렸다" 일 때만 왼쪽이 선택된다.
  //
  // 우측 비용을 |offset| 에 비례시켜 충돌을 면하는 가장 작은 회피가 뽑히게 한다.
  //                                      0    -1.0  -2.0  -3.0  -3.51  +3.51  +7.02  +10.53
  const std::vector<double> BASE_WEIGHT  = {0.0, 1.0, 2.0, 3.0,  4.0,   20.0,  1000.0, 1000.0};
  const double CAR_HALF_WIDTH = 0.95;   // Ioniq5 폭 1.892 / 2
  const double SAFE_MARGIN    = 0.5;    // 안전 여유
  // 움직이는 차 위치 예측 (selectLane). 이보다 느리면 정지한 차로 본다.
  const double MOVING_NPC_MIN_SPEED = 1.0;   // [m/s]
  const double PREDICT_ACCEL        = 2.0;   // [m/s^2] 우리가 후보를 따라 가속한다고 가정
  const double PREDICT_V_CAP        = 6.0;   // [m/s] 정지 출발 시 도달 속도 가정 하한
  const double COLLISION_PENALTY = 100.0;
  const double X_INTERVAL = 0.5;        // 후보경로 점 간격 [m]

  // 차선 변경 중 허용할 횡가속도 [m/s^2]. 0.3G.
  // ACC 의 곡률 기반 속도 제한(lat_accel_limit)과 같은 값이다. 타이어 한계는
  // 마른 아스팔트에서 약 1G 이지만, 그 3분의 1로 승차감·안전 여유를 둔다.
  const double LAT_ACCEL_LIMIT = 2.94;

  // 정지·극저속에서의 전이 길이 하한 [m].
  // 속도 0 이면 v*T 가 0 이 되어 후보가 생기지 않는다. 회피가 아예 작동하지
  // 않는 것을 막는 최소값이다. 예전 하한(24m)과 달리 주행 영역을 침범하지 않는다
  // (8m 를 넘는 시점이 약 11km/h 이므로 그 위로는 전부 시간 기준이 지배한다).
  const double MIN_TRANSITION = 8.0;

  // ---- 정적장애물 미션 전용 예외 (2026-08-19) ----
  //
  // 이 미션에서만 "감속 + 횡가속 완화" 를 쓴다. 다른 구간, 특히 고주로에서
  // 같은 처리를 하면 80km/h 로 달리다 24km/h 로 기어가게 되어 훨씬 위험하다.
  // 그래서 좌표로 못을 박는다. 일반화는 MGeo 로 차선 유무를 읽게 된 뒤에 한다.
  //
  // 왜 필요한가:
  //   장애물(경로 328.9m)의 바로 앞 정지선이 315.9m 다. 그 사이 13.0m 가
  //   교차로 안이라 차선이 없다. 회피를 그 안에서 끝내면 실선 접촉이 없다.
  //   그런데 13m 안에 3.0m 를 옮기려면 속도를 낮추거나 횡가속을 키워야 한다.
  //     0.3G -> 18.9 km/h,  0.5G -> 24.4 km/h,  0.7G -> 28.9 km/h
  //   0.5G 를 택했다. 그때 최대 곡률 R=9.4m, 조향 17.7° 로 차량 한계
  //   (최소회전반경 5.87m, 조향 40°) 안이다. 2026-07-29 에 "0.72G 는 차가 못
  //   따라가고 밀려난다" 고 확인한 것은 고속 구간이라 여기와는 다른 영역이다.
  //
  //   속도 대가는 사실상 없다. ACC 가 이 장애물을 앞차로 보고 이미 17km/h 까지
  //   떨어뜨리고 있다(2026-08-19 실측). 지금은 그 대가를 치르면서 회피는 30m
  //   전에 시작해 이득을 하나도 못 받는 상태다.
  const double MISSION_OBS_X = -60.610;   // 시나리오 objectList[0].pos
  const double MISSION_OBS_Y = -142.178;
  const double MISSION_MATCH_R = 5.0;     // 이 반경 안의 장애물이면 그 미션으로 본다
  const double MISSION_AVOID_SPAN = 13.0; // 정지선(315.9m) ~ 장애물(328.9m)

  // 회피 개시 게이트 - 이 정지선을 넘기 전에는 옆으로 나가지 않는다.
  //
  // 52-stopline_table.txt 의 C1256W000091 (경로 315.9m). 여기부터 교차로 안이라
  // 차선이 없다. 감속만으로는 부족했다(2026-08-19 실측): 차가 310m 지점에서
  // 아직 35km/h 일 때 계산된 시작점이 310.3m 라 거기서 이미 출발해버리고,
  // 그 뒤 감속으로 시작점이 뒤로 밀려도 이미 나간 뒤였다. 그래서 위치로 막는다.
  //
  // 정지선에 닿았을 때 24.3km/h(실측)이므로 남은 13m 로 3.0m 를 옮기면 0.496G 다.
  // 완화 예산 0.5G 안이라 물리적으로 가능하다 - 감속이 그 조건을 만들어준다.
  const double MISSION_STOP_X = -59.833;
  const double MISSION_STOP_Y = -155.393;
  const double MISSION_STOP_MATCH_R = 3.0;  // local_path 에서 정지선을 찾는 허용 오차

  // 게이트를 물고 있어도 되는 속도 초과 허용률.
  //
  // 우리가 요청한 상한(/speed_limit/avoid)을 차가 이 배수 안에서 따라오고 있으면
  // 정지선 도착 속도가 보장되므로 게이트를 유지한다. 벗어나 있으면 감속이 안 걸린
  // 것이므로 게이트를 놓고 일찍 나간다 - 따라갈 수 없는 경로를 명령해 회피가
  // 실패하는 것보다 낫다. 차선 접촉(3초당 5초)보다 충돌(15초)이 훨씬 비싸다.
  const double GATE_SPEED_TOLERANCE = 1.15;
  const double AVOID_ACCEL_LIMIT = 4.90;  // 0.5G. 회피 기동 전용(크루즈 곡률제한은 0.3G 그대로)
  const double AVOID_BRAKE_ACCEL = 2.0;   // 감속 상한을 거리로 풀 때 쓰는 감속도. ACC 와 같은 값

  // 회피 기동을 장애물 이만큼 앞에서 끝낸다 [m].
  // 차 길이가 4.635m 라 대략 한 대분이다. 0 으로 두면 장애물과 나란해지는 순간에야
  // 목표 offset 에 도달해 여유가 없다. 시뮬에서 조정할 값이다.
  const double COMPLETE_MARGIN = 5.0;

  // ---- 복귀 곡선 (2026-08-21) ----
  //
  // 회피가 끝나면 차는 아직 옆으로 나가 있는데, 예전에는 기준경로 원본을 그대로
  // 냈다. 그러면 명령 경로가 한 틱에 횡으로 점프하고 pure_pursuit 이 과보정한다.
  // 실측(logs/lap_gate3.csv, 38km/h): 도착각 27도, 반대쪽으로 1.21m 오버슈트,
  // 차로 여유 0.809m 를 7.5m / 1.29초 초과. 넘어가는 방향이 하필 황색 중앙선이다.
  //
  // 2026-08-19 에 한 번 넣었다가 되돌렸다. 그때는 복귀 곡선의 끝점도 "차에서
  // L 앞" 이라 차를 따라 도망갔다. 매 틱 차 위치에서 다시 그려지니 pure_pursuit
  // 이 보는 오차가 늘 0 에 가깝고, 그래서 되돌아오질 않았다(31m -> 103m 악화).
  //
  // 이번에는 회피 후보와 같은 방식으로 **목표점을 도로 위에 못박는다**. 한 번
  // 걸어두면 차가 다가갈수록 남은 거리가 줄어 곡선이 가팔라지고, 그래서 실제로
  // 수렴한다. 8/19 방식과 정확히 반대 방향이다.
  const double RETURN_DONE     = 0.25;  // 이 안이면 복귀 완료. 기준경로 원본을 낸다 [m]
  const double RETURN_MIN_SPAN = 3.0;   // 목표점이 이보다 가까우면 놓고 다시 건다 [m]

  // 복귀 전이 길이를 정하는 횡가속 예산 [m/s^2]. 0.3G.
  //
  // 여기가 이 기능의 유일한 튜닝 손잡이다. 크게 잡으면 복귀가 짧고 가팔라져
  // 차선 밖에 있는 시간이 줄지만 오버슈트가 남고, 작게 잡으면 부드러운 대신
  // 차선 밖에 오래 있는다. 규정이 접촉 3초당 5초라 "부드러움" 이 아니라
  // **여유 초과 총 거리**로 정해야 한다. 우선 회피와 같은 0.3G 로 두고
  // 실측(lap CSV 의 0.809m 초과 거리)으로 조정한다.
  const double RETURN_ACCEL_LIMIT = 2.94;
  const double RETURN_CAP_MIN_OFFSET = 0.5;   // 경로에서 이보다 가까우면(차선 여유 약 0.8 m 안) 복귀 감속 상한을 걸지 않는다 [m]

  ros::Subscriber sub_path_, sub_ego_, sub_obj_;
  ros::Publisher pub_path_, pub_cand_, pub_avoid_;
  ros::Timer timer_;
  // 회피 이벤트 로그 (logAvoid 참고)
  bool avoid_log_on_ = true;
  std::string avoid_log_path_;
  std::ofstream avoid_log_;
  bool avoid_prev_ = false;
  int avoid_ticks_ = 0;       // 이번 회피가 켜진 뒤 지난 틱 수
  int avoid_gap_ticks_ = 0;   // 마지막으로 꺼진 뒤 지난 틱 수 (짧으면 깜빡임)
  nav_msgs::Path local_path_;
  morai_msgs::EgoVehicleStatus ego_;
  morai_msgs::ObjectStatusList objs_;
  bool has_path_ = false, has_ego_ = false, has_obj_ = false;
  nav_msgs::Odometry odom_;
  bool has_odom_ = false;
  ros::Subscriber sub_odom_;
  ros::Subscriber sub_shadow_;
  bool in_shadow_ = false;            // GPS 음영(터널) 안인가
  ros::Subscriber sub_ped_alert_;
  bool ped_alert_ = false;            // /tunnel/ped_alert (pedestrian_limit)
  ros::Time ped_alert_stamp_;
  bool ped_suppress_avoid_ = true;    // 사람 경보 동안 작은 물체로 회피를 시작/유지하지 않는다 (param tunnel_ped_suppress_avoid)
  double ped_suppress_size_ = 1.5;    // [m] 이 길이 이하를 "사람 크기의 작은 물체"로 본다 (param tunnel_ped_suppress_size)
  double ret_need_ = 0.0, ret_limit_ = 2.94;   // 복귀 곡선이 요구하는 횡가속 / 예산 [m/s^2]
  bool tunnel_avoid_cap_ = true;      // 터널 안 회피 감속 상한 사용 여부
  bool tunnel_avoid_stopped_ = true;  // 터널 안 정지 차량을 회피 대상으로 취급할지
  double tunnel_stopped_kph_ = 5.0, tunnel_stopped_hold_s_ = 1.0;
  mutable std::unordered_map<int, double> stopped_since_;   // id -> 서 있기 시작한 시각(터널 안 정지 차량 판정용)
  double tunnel_avoid_min_kph_ = 25.0;
  double tunnel_cap_hold_s_ = 0.5;
  double tunnel_cap_last_ = behavior::kNoLimit;   // 마지막으로 낸 터널 감속 상한 [m/s]
  double tunnel_cap_time_ = -1.0;                 // 그 시각 [s]. -1 이면 없음
  struct AvoidMem { planning::PlanningObject obj; double last_seen; };
  std::vector<AvoidMem> avoid_mem_;
  bool avoid_memory_on_ = true, avoid_memory_tunnel_only_ = true;
  double avoid_pass_margin_ = 5.0, avoid_release_s_ = 1.0, avoid_memory_max_s_ = 8.0, avoid_memory_match_r_ = 2.5;
  double avoid_unseen_ahead_s_ = 1.0, avoid_unseen_ahead_m_ = 8.0;
  int commit_idx_ = -1;    // 회피 기동으로 정한 후보(1~5). 장애물을 지날 때까지 중앙(0)으로 번복하지 않는다  // 이 상한이 속도를 이보다 더 낮추지는 않는다
  bool cand_shown_ = false;   // RViz 에 후보 마커가 떠 있는 상태인가
  // 후보별 요구 횡가속도 [m/s^2]. generateCandidates 가 채우고 run 이 고른 것만 본다.
  std::vector<double> cand_accel_;
  double cand_accel_limit_ = 2.94;   // 그때 적용한 예산(미션이면 완화값)
  // 차로 합류(lane_merge) 곡선의 횡가속 예산 [m/s^2]. 일반 회피 예산(0.3G)보다 크게 잡아 옆 차로에
  // 더 빨리 들어간다(2026-10-01 랩타임 우선). 전이 길이 L = v*sqrt(6*D/a) 라 예산이 클수록 짧아진다.
  double merge_lat_accel_ = 6.5;

  // 복귀 목표점 (world). ret_active_ 인 동안 도로 위에 고정된다.
  // 차가 아니라 도로를 기준으로 잡는 것이 이 기능의 핵심이다.
  bool   ret_active_ = false;
  double ret_x_ = 0.0, ret_y_ = 0.0;
  // 직전에 회피하던 것이 미션 장애물이었나. 복귀 예산을 정하는 데 쓴다.
  bool   last_mission_ = false;   // 매 틱 갱신
  bool   ret_mission_  = false;   // latch 시점에 걸어두고 복귀가 끝날 때까지 유지

  void pathCb(const nav_msgs::Path::ConstPtr& m) { local_path_ = *m; has_path_ = true; }
  // 속도만 쓴다. 위치는 odomCb 에서 받는다 - 대회 규정 채널(9109)은 position 을
  // 0,0,0 으로 주기 때문이다 (2026-08-29 전환).
  void egoCb(const morai_msgs::EgoVehicleStatus::ConstPtr& m) { ego_ = *m; has_ego_ = true; }
  void shadowCb(const std_msgs::Bool::ConstPtr& m) { in_shadow_ = m->data; }
  void pedAlertCb(const std_msgs::Bool::ConstPtr& m) { ped_alert_ = m->data; ped_alert_stamp_ = ros::Time::now(); }
  // 터널 안이고 사람 경보가 신선(0.5초)하게 켜져 있는가.
  bool pedAlertActive() const
  {
    return ped_suppress_avoid_ && in_shadow_ && ped_alert_ && !ped_alert_stamp_.isZero() &&
           (ros::Time::now() - ped_alert_stamp_).toSec() <= 0.5;
  }

  // 위치는 /odom(GPS+IMU 융합)에서 받는다.
  // ※ twist 는 쓰지 않는다. wheel_speed_scaler 가 시뮬 배속을 곱해 벽시계 단위로
  //   바꿔놓은 값이라 실제 주행속도가 아니다. 속도는 계속 /ego_status 에서 받는다.
  void odomCb(const nav_msgs::Odometry::ConstPtr& m) { odom_ = *m; has_odom_ = true; }
  void objCb(const morai_msgs::ObjectStatusList::ConstPtr& m)
  {
    objs_ = *m;
    has_obj_ = true;
    // 합류용 타 차량 속도 추정 갱신 (도착 시각 기준). 인지가 보내는 값은 0.2초마다만 바뀌고 박스가 커지며 튀므로
    // 반복 프레임을 걸러 최근 1.2초 위치로 다시 구한다 (planning/npc_speed_filter.hpp).
    const double now = ros::Time::now().toSec();
    for (const auto& n : objs_.npc_list) {
      npc_speed::Obs o;
      o.x = n.position.x;  o.y = n.position.y;
      o.len = std::max(n.size.x, n.size.y);  o.wid = std::min(n.size.x, n.size.y);
      o.heading_deg = n.heading;
      npc_est_[n.unique_id] = npc_filter_.update(n.unique_id, now, o);
    }
    npc_filter_.prune(now);
    for (auto it = npc_est_.begin(); it != npc_est_.end();) {
      bool present = false;
      for (const auto& n : objs_.npc_list) if (n.unique_id == it->first) { present = true; break; }
      if (present) ++it; else it = npc_est_.erase(it);
    }
  }

  // 장애물 하나 = 위치 + 반경(size 반영)
  // 물체 하나. r 은 예전 원 근사(크기를 모를 때 폴백), len/wid/yaw 가 방향 있는 상자.
  // 2026-09-03: 원 근사가 가드레일의 길이를 옆으로 부풀려 경로 밖 물체가 전역경로를
  // 막던 문제 때문에 상자를 추가했다. 판정식은 acc_core.hpp 의 lateralHalfExtent
  // 하나만 쓴다 - ACC 와 다른 기준을 쓰면 "lattice 는 통과시키는데 ACC 는 세우는"
  // 일이 또 생긴다.
  // 도로 경계표. 후보가 지나갈 구간에 옆 차로가 있는지 본다.
  // 2026-09-03 실패: 오탐으로 우측 -3.51 을 골랐는데 12m 앞에서 우측 차로가
  // 끝나 인도로 올라갔다. 전역경로의 75% 가 우측 차로 없는 구간이다.
  road::LaneTable lane_table_;
  lane_merge::LaneProfile merge_profile_;   // 실측 차로별 (s, 오프셋) 표
  lane_merge::MergeParams merge_params_;
  bool use_npc_filter_ = true;                      // 타 차량 속도 안정화 사용 여부 (param npc_speed_filter)
  bool use_starter_ = true;                         // 입구에서 서 있다 출발하는 차 모델 사용 여부 (param merge_starter)
  bool entry_no_abort_ = true;                      // 합류 시작 후 번복 금지, 합류 구간 전체 (param merge_entry_no_abort)
  npc_speed::NpcSpeedFilter npc_filter_;
  std::unordered_map<int, npc_speed::Estimate> npc_est_;   // id -> 최신 속도 추정
  // "뒤로 들어가기"로 정한 결정은 merge_params_.commit_s 동안 "앞으로 들어가기"로 번복하지 않는다.
  ros::Time behind_commit_until_;
  lane_merge::YieldPlan behind_plan_;
  ros::Publisher pub_target_lane_;                 // 지금 향하는 차로 (차선 융합이 그 차로를 기준으로 삼는다)
  int merge_latched_lane_ = 0;                      // 합류가 가능해져 향하기 시작한 차로 (도착/중단까지 유지)
  ros::Time move_commit_until_;                     // 이 시각까지는 이동 결정을 번복하지 않는다 (임박 충돌 제외)
  int move_commit_lane_ = 0;                        // 위 결정이 속한 "지금 차로" (차로가 바뀌면 새로 시작)
  bool merge_filtered_speed_ = true;                // 합류 중 후보 충돌 검사에 필터링한 타 차량 속도를 쓴다 (param merge_filtered_speed)
  ros::Time latch_blocked_since_;
  std::vector<double> yield_hist_;                 // 최근 양보 속도 제한 (깜빡임 완화)
  static constexpr std::size_t YIELD_PERSIST = 15; // 틱 수 (run() 은 30Hz 라 약 0.5초)
  bool merge_immediate_ = false;            // 이번 틱 merge 슬롯을 차 바로 앞에서 시작할지
  lane_merge::LaneTracker merge_tracker_;   // 몇 차로에 정착했는지 - 래칫이라 목표가 안 흔들림
  std::vector<double> full_cum_;            // lane_table_ 전체 점들의 누적거리 (한 번만 계산)
  // 후보별 "도로 안인가". generateCandidates 가 채우고 selectLane 이 쓴다.
  std::vector<char> cand_allowed_;

  // 경로점 i 에서의 경로 진행방향 [rad]. 물체 방향과의 각도차를 내는 데 쓴다.
  static double pathYawAt(const nav_msgs::Path& path, std::size_t i)
  {
    if (path.poses.size() < 2) return 0.0;
    std::size_t a = (i == 0) ? 0 : i - 1;
    std::size_t b = std::min(i + 1, path.poses.size() - 1);
    return std::atan2(path.poses[b].pose.position.y - path.poses[a].pose.position.y,
                      path.poses[b].pose.position.x - path.poses[a].pose.position.x);
  }

  // 점 (px,py) 에서 물체 상자(회전된 직사각형)까지의 최단거리. 상자 안이면 0.
  //
  // 예전 판정은 "중심까지 거리 < 횡반폭 + 여유" 였다. 상자를 경로 방향으로 투영한 횡반폭을
  // 반지름처럼 쓰는 근사라, 길이 45~67m 가드레일은 경로 방향이 조금만 틀어져도(차선 융합
  // 이음매 등) 반폭이 +-20m 로 부풀어 모든 후보를 막았다(2026-10-01 고속도로 정지).
  // 실제 상자까지의 거리로 재면 경로 방향과 무관하다. 크기를 모르면(length/width 0) 외접원.
  static double boxClearance(double px, double py, const planning::PlanningObject& o)
  {
    const double d = std::hypot(px - o.x, py - o.y);
    if (o.length <= 0.0 && o.width <= 0.0) return std::max(0.0, d - o.radius);
    const double c = std::cos(o.yaw), s = std::sin(o.yaw);
    const double dx = px - o.x, dy = py - o.y;
    const double lx =  c * dx + s * dy;   // 물체 길이 방향
    const double ly = -s * dx + c * dy;   // 물체 폭 방향
    const double qx = std::max(std::fabs(lx) - 0.5 * o.length, 0.0);
    const double qy = std::max(std::fabs(ly) - 0.5 * o.width,  0.0);
    return std::hypot(qx, qy);
  }

  // 물체가 이 경로점 방향 기준으로 차지하는 횡 반폭.
  static double halfExtent(const planning::PlanningObject& o, double path_yaw)
  {
    if (o.length <= 0.0 && o.width <= 0.0) return o.radius;
    return acc::lateralHalfExtent(o.length, o.width, o.yaw - path_yaw);
  }

  // 장애물 수집.
  //
  // with_pedestrian 을 나눈 이유:
  //   보행자는 "피하는" 대상이 아니라 "서는" 대상이다. 미션이 횡단보도로
  //   신호를 위반하며 뛰어드는 사람이라, 옆으로 꺾으면 사람이 뛰어든 쪽으로
  //   들어갈 수도 있고 반대 차로로 나갈 수도 있다. 정답은 급정지이고 그건
  //   behavior FSM / ACC 몫이다.
  //   그래서 보행자는 회피를 촉발하지 않는다(blockedSpan 에서 제외).
  //   다만 다른 이유로 이미 회피 중이라면 보행자를 뚫고 가는 후보를 고르면
  //   안 되므로, 후보 충돌 검사에는 포함한다.
  // 이번 틱의 회피 대상(trig)을 기억에 넣고, 이미 지나간 것/너무 오래 안 보인 것은 지운다. cum 은 local_path_ 누적거리.
  // "지났다" = 물체 뒤끝을 max(avoid_pass_margin, 속도 x avoid_release_s) 만큼 지난 것(해제 히스테리시스: 속도가 빠를수록 더 멀리).
  void updateAvoidMemory(const std::vector<planning::PlanningObject>& trig, const std::vector<double>& cum)
  {
    const double now = ros::Time::now().toSec();
    const double v_now = std::hypot(ego_.velocity.x, ego_.velocity.y) / 3.6;
    const double pass_margin = std::max(avoid_pass_margin_, v_now * avoid_release_s_);
    // 이미 기억한 물체만 갱신한다. 새 물체는 여기서 기억에 넣지 않는다(admitAvoidMemory): 회피를 일으킨 바로 그 물체만 기억해야, 회피 중에
    // 벽 쪽 작은 조각이 새로 트리거돼도 회피가 연장되지 않는다(15:49 bag: 차를 지난 뒤에도 벽 조각마다 회피가 5번 다시 걸려 8초 동안 복귀 못 함).
    for (const auto& o : trig) {
      for (auto& m : avoid_mem_) {
        if (std::hypot(m.obj.x - o.x, m.obj.y - o.y) <= avoid_memory_match_r_) {
          m.last_seen = now;
          if (o.length * o.width >= m.obj.length * m.obj.width) m.obj = o;   // 더 큰 박스를 기억(부분만 보일 때 작아지는 것 방지)
          else { m.obj.x = o.x; m.obj.y = o.y; }
          break;
        }
      }
    }
    for (auto it = avoid_mem_.begin(); it != avoid_mem_.end();) {
      double s_n = 0.0, d_n = 0.0;
      const bool ok = lateralAndS(it->obj.x, it->obj.y, cum, &s_n, &d_n);
      const double half_len = 0.5 * std::max(it->obj.length, it->obj.width);
      const bool passed = ok && s_n < -(half_len + pass_margin);
      bool stale = (now - it->last_seen) > avoid_memory_max_s_;
      // 아직 앞쪽(시야 안)에 있는 물체가 잠깐 이상 안 보이면 사라진 것으로 보고 해제 (옆/뒤로 지나간 물체는 위 통과 규칙대로)
      if (!stale && ok && avoid_unseen_ahead_s_ > 0.0 && s_n > half_len + avoid_unseen_ahead_m_
          && (now - it->last_seen) > avoid_unseen_ahead_s_) {
        ROS_INFO("[lattice] avoid memory released: object %.0f m ahead not seen for %.1f s (%.1fx%.1f m)",
                 s_n, now - it->last_seen, it->obj.length, it->obj.width);
        stale = true;
      }
      it = (passed || stale) ? avoid_mem_.erase(it) : it + 1;
    }
  }

  // 중앙 후보(cand0)를 처음 막는 물체의 번호. 없으면 -1.
  int firstBlockingIndex(const nav_msgs::Path& cand0, const std::vector<planning::PlanningObject>& obs, double v_ego) const
  {
    const double thr = CAR_HALF_WIDTH + SAFE_MARGIN;
    double s_k = 0.0;
    for (std::size_t k = 0; k < cand0.poses.size(); ++k) {
      const auto& p = cand0.poses[k].pose.position;
      if (k > 0) {
        const auto& q = cand0.poses[k - 1].pose.position;
        s_k += std::hypot(p.x - q.x, p.y - q.y);
      }
      const double t_k = arrivalTime(s_k, v_ego);
      for (std::size_t j = 0; j < obs.size(); ++j) {
        planning::PlanningObject oc = obs[j];
        if (oc.semantic_type == planning::SemanticType::Vehicle && std::hypot(oc.vx, oc.vy) >= MOVING_NPC_MIN_SPEED) {
          oc.x += oc.vx * t_k;
          oc.y += oc.vy * t_k;
        }
        if (boxClearance(p.x, p.y, oc) < thr) return static_cast<int>(j);
      }
    }
    return -1;
  }

  // 기억한 물체를 목록에 합친다: 현재 목록에 같은 자리 물체가 있으면 더 큰 기억 박스로 바꾸고, 없으면(추적 소실) 기억을 그대로 넣는다.
  void applyAvoidMemory(std::vector<planning::PlanningObject>& v) const
  {
    for (const auto& m : avoid_mem_) {
      bool matched = false;
      for (auto& o : v) {
        if (std::hypot(m.obj.x - o.x, m.obj.y - o.y) <= avoid_memory_match_r_) {
          if (o.length * o.width < m.obj.length * m.obj.width) {
            o.x = m.obj.x; o.y = m.obj.y; o.length = m.obj.length; o.width = m.obj.width; o.yaw = m.obj.yaw;
          }
          matched = true;
          break;
        }
      }
      if (!matched) v.push_back(m.obj);
    }
  }

  // /Object_topic 전체를 PlanningObject 형식으로 변환한다 (민준 브랜치 Decision Layer).
  //   with_pedestrian=false : Vehicle + StaticObstacle + StaticStructure
  //   with_pedestrian=true  : 위 + Pedestrian
  std::vector<planning::PlanningObject> gatherObjects(bool with_pedestrian)
  {
    return planning::fromObjectStatusList(objs_, with_pedestrian);
  }

  // nav_msgs::Path -> Decision Layer 용 PathPoint 배열
  std::vector<planning::PathPoint> buildDecisionPath() const
  {
    std::vector<planning::PathPoint> path;
    path.reserve(local_path_.poses.size());
    for (const auto& pose : local_path_.poses) {
      planning::PathPoint p;
      p.x = pose.pose.position.x;
      p.y = pose.pose.position.y;
      path.push_back(p);
    }
    return path;
  }

  // Lattice 회피를 "촉발"할 객체: Decision Layer 가 AVOID 로 판단한 것만.
  //   StaticStructure(터널벽, 가드레일 등)는 촉발에서 제외한다 - 구조물이 보였다는 이유만으로
  //   차선을 바꾸면 안 된다. 다만 완전히 버리지는 않고 후보 경로 충돌검사(selectLane)에서는
  //   다시 쓴다. 예전엔 object_convert.py 가 6.5m 넘는 정적물을 아예 삭제했다.
  std::vector<planning::PlanningObject> gatherAvoidObstacles() const
  {
    const auto objects = planning::fromObjectStatusList(objs_, true);
    const auto path = buildDecisionPath();

    std::vector<planning::PlanningObject> result;
    result.reserve(objects.size());
    if (path.size() < 2) return result;

    // 기존 lattice 와 같은 차량폭/여유를 쓴다.
    planning::DecisionParams params;
    params.car_half_width = CAR_HALF_WIDTH;
    params.safety_margin  = SAFE_MARGIN;

    const double ego_x = odom_.pose.pose.position.x;
    const double ego_y = odom_.pose.pose.position.y;

    for (const auto& obj : objects) {
      const planning::PathRelation relation =
          planning::computePathRelation(obj, ego_x, ego_y, path, params);
      const planning::DecisionAction action =
          planning::decideObject(obj, relation, params);
      if (action == planning::DecisionAction::Avoid) { result.push_back(obj); continue; }
      // 터널 안에서 서 있는 차량은 '추종'이 아니라 '회피'로 본다(정적 장애물처럼).
      if (tunnel_avoid_stopped_ && in_shadow_ && obj.object_class == planning::ObjectClass::Vehicle
          && action == planning::DecisionAction::Follow && isStoppedVehicle(obj)) {
        result.push_back(obj);
      }
    }
    // 이번에 보이지 않은 차량의 기록은 지운다
    for (auto it = stopped_since_.begin(); it != stopped_since_.end();) {
      bool seen = false;
      for (const auto& o : objects) if (o.id == it->first) { seen = true; break; }
      if (seen) ++it; else it = stopped_since_.erase(it);
    }
    return result;
  }

  // 서 있는 차량인가: 속도가 tunnel_stopped_kph 미만인 상태가 tunnel_stopped_hold_s 이상 계속됐을 때.
  // 속도는 위치 기록으로 다시 구한 값(npc_speed_filter)이 믿을 만하면 그것을, 아니면 인지가 준 속도를 쓴다.
  bool isStoppedVehicle(const planning::PlanningObject& obj) const
  {
    const double now = ros::Time::now().toSec();
    double speed = std::hypot(obj.vx, obj.vy);
    const auto it = npc_est_.find(obj.id);
    if (it != npc_est_.end() && it->second.reliable) speed = std::hypot(it->second.vx, it->second.vy);
    if (speed >= tunnel_stopped_kph_ / 3.6) {
      stopped_since_.erase(obj.id);
      return false;
    }
    const auto st = stopped_since_.emplace(obj.id, now).first;
    return now - st->second >= tunnel_stopped_hold_s_;
  }

  // 트리거 장애물이 "그 정적장애물 미션" 인가? 좌표로 판정한다.
  //
  // 자차 위치가 아니라 장애물 위치로 보는 이유: 장애물이 곧 그 미션의 정체다.
  // 자차 기준으로 구간을 잡으면 그 구간에 들어온 다른 물체(NPC 등)에까지
  // 예외가 적용된다.
  bool isMissionObstacle(const std::vector<planning::PlanningObject>& obs) const
  {
    for (const auto& o : obs) {
      // 정적 장애물 미션이므로 StaticObstacle 만 본다.
      if (o.object_class != planning::ObjectClass::StaticObstacle) continue;
      if (std::hypot(o.x - MISSION_OBS_X, o.y - MISSION_OBS_Y) < MISSION_MATCH_R)
        return true;
    }
    return false;
  }

  // 정지선이 지금 local_path 위 어디인가 [m]. 시야 밖이면 -1.
  //
  // local_path 가 월드 좌표라 좌표만 알면 그 위에서 바로 찾을 수 있다.
  // path_tracker 가 전역 인덱스를 따로 발행할 필요가 없다.
  double stoplineS(const std::vector<double>& cum) const
  {
    int best = -1;
    double bd = MISSION_STOP_MATCH_R;
    for (std::size_t i = 0; i < local_path_.poses.size(); ++i) {
      double d = std::hypot(local_path_.poses[i].pose.position.x - MISSION_STOP_X,
                            local_path_.poses[i].pose.position.y - MISSION_STOP_Y);
      if (d < bd) { bd = d; best = static_cast<int>(i); }
    }
    return (best < 0) ? -1.0 : cum[best];
  }

  // (x,y) 를 **전역경로(lane_table_)** 위로 투영해 (전체경로 s[m], 부호 있는 횡오프셋 d[m],
  // 좌측 +)를 구한다. lane_merge 의 d_ego 는 반드시 이걸로 재야 한다: lane_centering 을 켜면
  // lattice 가 보는 local_path_ 가 차선인지로 보정된 경로로 바뀌는데, 그 기준으로 d 를 재면
  // 차가 실제로는 버스전용차로 쪽으로 밀려 있어도 보정 경로가 차를 따라와 d 가 0.6m 처럼
  // 멀쩡하게 나온다(2026-10-01 실주행). 실측 차로표(lane_profile)도 전역경로 기준이다.
  bool globalSD(double x, double y, double* out_s, double* out_d) const
  {
    const std::size_t i = lane_table_.nearestIndex(x, y, 20.0);
    if (i == road::kNoIndex || i >= full_cum_.size()) return false;
    const std::size_t a = (i > 0) ? i - 1 : i;
    const std::size_t b = (i + 1 < lane_table_.size()) ? i + 1 : i;
    const double tx = lane_table_.at(b).x - lane_table_.at(a).x;
    const double ty = lane_table_.at(b).y - lane_table_.at(a).y;
    const double tl = std::hypot(tx, ty);
    if (tl < 1e-9) return false;
    const double dx = x - lane_table_.at(i).x, dy = y - lane_table_.at(i).y;
    *out_s = full_cum_[i];
    *out_d = (tx / tl) * dy - (ty / tl) * dx;
    return true;
  }

  // (x,y) 를 local_path_ 위로 투영해 (경로상 s[m], 부호 있는 횡거리 d[m])를
  // 구한다. d 는 LANE_OFFSET 과 같은 부호 규약(좌측 +)이다. lane_merge 가
  // "자차가 실제로 몇 칸째 정착했는지" 를 판단하는 데 쓴다. local_path_ 가
  // 비었으면 valid=false.
  //
  // stoplineS() 와 같은 최근접점 탐색을 쓰되, 부호 있는 횡거리까지 낸다는
  // 점만 다르다 - pathYawAt() 으로 그 지점 접선방향을 구해서 외적으로 좌/우를
  // 가른다 (tangent x (point-path) > 0 이면 좌측, LANE_OFFSET 규약과 일치).
  bool lateralAndS(double x, double y, const std::vector<double>& cum,
                   double* out_s, double* out_d, double* out_yaw = nullptr) const
  {
    const std::size_t n = local_path_.poses.size();
    if (n == 0 || n != cum.size()) return false;

    std::size_t best = 0;
    double best_d2 = std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < n; ++i) {
      const double dx = local_path_.poses[i].pose.position.x - x;
      const double dy = local_path_.poses[i].pose.position.y - y;
      const double d2 = dx * dx + dy * dy;
      if (d2 < best_d2) { best_d2 = d2; best = i; }
    }

    const double pyaw = pathYawAt(local_path_, best);
    const double vx = x - local_path_.poses[best].pose.position.x;
    const double vy = y - local_path_.poses[best].pose.position.y;
    // local_path_ 는 차에서 시작하므로 차 뒤에 있는 물체는 최근접점이 항상 첫 점(best==0)이라
    // s 가 0 으로 눌린다 - 뒤 30m 의 차와 나란한 차를 구분 못 한다. 끝점이면 앞쪽도 같다.
    // 그래서 양 끝에서는 접선 방향 성분을 더해 경로 밖(뒤/앞)으로 연장한 s 를 쓴다.
    const double along = std::cos(pyaw) * vx + std::sin(pyaw) * vy;
    *out_s = cum[best] + ((best == 0 || best + 1 == n) ? along : 0.0);
    *out_d = std::cos(pyaw) * vy - std::sin(pyaw) * vx;   // 좌측 +
    if (out_yaw) *out_yaw = pyaw;
    return true;
  }

  // 기준경로의 누적거리 [m].
  //
  // 후보별 전이 길이와 기동 시작점을 "몇 번째 점" 이 아니라 "몇 m" 로 재기 위해
  // 한 번 만들어 돌려 쓴다. waypoint 간격이 바뀌어도 거동이 안 바뀌는 이유다.
  std::vector<double> cumulativeS() const
  {
    const int n = local_path_.poses.size();
    std::vector<double> cum(n, 0.0);
    for (int i = 1; i < n; ++i)
      cum[i] = cum[i-1] + std::hypot(
          local_path_.poses[i].pose.position.x - local_path_.poses[i-1].pose.position.x,
          local_path_.poses[i].pose.position.y - local_path_.poses[i-1].pose.position.y);
    return cum;
  }

  // 기준경로가 장애물에 막히는 구간 [m]. 막힌 곳이 없으면 valid=false.
  struct Span {
    bool   valid = false;
    double s_first = 0.0;   // 판정원에 들어가는 첫 점
    double s_last  = 0.0;   // 빠져나오는 마지막 점
    double mid() const { return 0.5 * (s_first + s_last); }   // 장애물의 경로상 위치
  };

  // 처음 막히는 "구간" 을 찾는다. 두 번째 장애물까지 삼키지 않도록 첫 연속 구간만.
  //
  // 예전 objectOnPath() 는 "있다/없다" 만 돌려줬다. 회피 기동을 장애물 기준으로
  // 배치하려면 위치가 필요해서 값으로 바꿨고, 그 다음엔 끝(s_last)도 필요해졌다.
  // offset 을 유지할 구간이 "장애물을 지날 때까지" 여야 하기 때문이다. 판정식 자체는
  // 처음 그대로다.
  Span blockedSpan(const std::vector<planning::PlanningObject>& obs, const std::vector<double>& cum,
                   double clearance = -1.0)   // <0 이면 차 반폭+여유
  {
    if (clearance < 0.0) clearance = CAR_HALF_WIDTH + SAFE_MARGIN;
    Span sp;
    auto blocked = [&](std::size_t i) {
      const auto& p = local_path_.poses[i];
      for (const auto& o : obs) {
        if (boxClearance(p.pose.position.x, p.pose.position.y, o) < clearance)
          return true;
      }
      return false;
    };
    for (std::size_t i = 0; i < local_path_.poses.size(); ++i) {
      if (!blocked(i)) continue;
      sp.valid = true;
      sp.s_first = cum[i];
      sp.s_last  = cum[i];
      for (std::size_t j = i + 1; j < local_path_.poses.size(); ++j) {
        if (!blocked(j)) break;
        sp.s_last = cum[j];
      }
      break;
    }
    return sp;
  }

  // 후보 경로 생성 (기준경로 시작점 기준 local 프레임 -> 3차곡선 -> map 복귀)
  // offset 0 후보도 의미가 있다. 3차곡선이 차의 현재 횡위치(egoy)에서 기준경로로
  // 부드럽게 복귀시키므로, "그대로 간다" 가 곧 "제 차선으로 돌아온다" 가 된다.
  std::vector<nav_msgs::Path> generateCandidates(const std::vector<double>& cum, const Span& sp,
                                                 bool mission)
  {
    std::vector<nav_msgs::Path> out;
    const int n = local_path_.poses.size();
    if (n < 3) return out;

    // 기동에 쓸 횡가속도 예산. 정적장애물 미션에서만 0.5G 로 완화한다(상수 주석 참고).
    const double a_lat = mission ? AVOID_ACCEL_LIMIT : LAT_ACCEL_LIMIT;
    // 회피 개시 게이트(정지선) 위치. 미션이 아니거나 시야 밖이면 -1.
    const double s_gate = mission ? stoplineS(cum) : -1.0;

    // /ego_status 의 velocity 는 MORAI UDP 원본이라 이미 km/h 다(브릿지가 변환 안 함).
    // 예전엔 이걸 m/s 로 착각하고 3.6을 또 곱해서 전방주시거리가 3.6배로 부풀어 있었다.
    double v_kmh = std::hypot(ego_.velocity.x, ego_.velocity.y);
    double v_mps = v_kmh / 3.6;

    // 전이 길이(옆으로 옮기는 데 앞으로 쓰는 거리)는 "거리" 가 아니라 "시간" 으로 정한다.
    //
    // 예전에는 waypoint 개수로 정했다:
    //     look = v_kmh*0.4;  if (look < 20) look = 20;  end_idx = look*2;
    // 하한 20 이 50km/h 이하를 전부 덮어써서, 주행의 절반이 40점(약 24m)에 고정됐다.
    // 게다가 개수라서 waypoint 간격이 바뀌면 거동이 조용히 달라졌다.
    //
    // 거리를 고정하면 시간이 속도에 따라 널뛴다. 24m 를 20km/h 로 지나면 4.3초,
    // 55km/h 로 지나면 1.6초다. 그만큼 횡가속도도 0.12G ~ 0.72G 로 널뛰었다.
    //   - 저속: 너무 느긋해 15m 앞 상자에 닿았을 때 2.40m 밖에 못 비켜났다(2.45m 필요).
    //   - 고속: 0.72G 를 요구했다. 우리 한계 0.3G 의 2.4배라 차가 못 따라가고 밀려난다.
    //
    // 3차곡선의 최대 곡률은 6*D/L^2 이고 횡가속도는 v^2 를 곱한 값이다. 이를
    // LAT_ACCEL_LIMIT 이하로 두면 L = v * sqrt(6*D/a) 가 되어 속도가 상쇄되고,
    // 남는 것은 "시간" 뿐이다. 그래서 속도와 무관하게 횡가속도가 일정해진다.
    //   D=3.51m, a=2.94 -> T = 2.68초 (20km/h 에서 15m, 55km/h 에서 41m)
    //
    // 2026-08-19: 이 길이를 여섯 후보가 공유하던 것을 후보별로 나눴다. 아래 ① 참고.

    // 후보 0(제자리)의 도달거리 = 탐지 지평.
    //
    // 후보 0 이 막히는 순간이 곧 "회피해야 한다" 는 신호다. 여기를 짧게 잡으면
    // 가장 큰 회피(3.51m)를 시작하기에 이미 늦은 시점에야 알아차린다. 그래서
    // 이 후보만은 최대 offset 기준(d_max) 길이를 그대로 쓴다.
    double d_max = 0.0;
    for (double off : LANE_OFFSET) d_max = std::max(d_max, std::fabs(off));
    const double reach0 = std::max(v_mps * std::sqrt(6.0 * d_max / LAT_ACCEL_LIMIT),
                                   MIN_TRANSITION);

    cand_accel_.clear();
    cand_allowed_.clear();
    cand_accel_limit_ = a_lat;

    for (std::size_t ci = 0; ci < LANE_OFFSET.size(); ++ci) {
      const double off = LANE_OFFSET[ci];
      // lane_merge 동적 슬롯(마지막)은 장애물 회피가 아니라 "지금 바로" 옆 차로 곡선으로
      // 붙는 용도라, 시작을 뒤로 미루지 않고 차 바로 앞에서 시작한다(아래 참고).
      const bool is_merge_slot = merge_immediate_ && (ci + 2 >= LANE_OFFSET.size());
      nav_msgs::Path cand;
      cand.header.frame_id = "map";
      const double a_off = std::fabs(off);
      // 후보마다 정확히 하나. 중간에 continue 로 빠져도 인덱스가 어긋나지 않도록
      // 먼저 자리를 잡아두고 나중에 채운다.
      cand_accel_.push_back(0.0);
      cand_allowed_.push_back(1);

      // ① 이 후보가 실제로 필요한 전이 길이.
      //
      // 예전에는 여섯 후보가 전부 d_max(3.51m) 기준 길이를 같이 썼다. 2.0m 만
      // 옮기면 되는 후보도 3.51m 용 길이를 쓰니 횡가속도가 예산(0.30G)의 절반
      // 밖에 안 나왔고(55km/h 에서 0.17G) 그만큼 기동이 길게 늘어져 있었다.
      // offset 마다 따로 구하면 모든 후보가 균일하게 0.3G 를 쓴다.
      //   55km/h:  1.0m -> 21.8m,  2.0m -> 30.9m,  3.51m -> 40.9m (예전엔 전부 40.9m)
      // 합류 슬롯은 "기준경로(=목표 차로 중앙) 대비 목표 offset" 이 아니라 "차의 지금 횡위치에서 목표까지의
      // 거리" 로 전이 길이를 정한다. 차선 융합이 목표 차로 중앙을 기준경로로 내보내면 목표 offset 은
      // 0 에 가깝지만 차는 3.5m 옆에 있다 - a_off 로 재면 전이가 8m 로 짧아져 급하게 꺾인다.
      double delta = a_off;
      if (is_merge_slot) {
        // 기준경로 시작 구간 기준 차의 횡위치(왼쪽 +). toLocal 은 이 아래에서 후보별로 정의되므로
        // 여기서는 시작 두 점으로 직접 잰다.
        const auto& q0 = local_path_.poses[0].pose.position;
        const auto& q1 = local_path_.poses[1].pose.position;
        const double tx = q1.x - q0.x, ty = q1.y - q0.y;
        const double tl = std::hypot(tx, ty);
        const double lat_ego = tl > 1e-9
            ? (-ty * (odom_.pose.pose.position.x - q0.x) + tx * (odom_.pose.pose.position.y - q0.y)) / tl
            : 0.0;
        delta = std::fabs(off - lat_ego);
      }
      const double L = (a_off < 1e-9 && !is_merge_slot)
          ? reach0
          : std::max(v_mps * std::sqrt(6.0 * delta / (is_merge_slot ? merge_lat_accel_ : a_lat)),
                     MIN_TRANSITION);

      // ② 기동을 최대한 늦게 시작한다.
      //
      // 예전에는 후보 곡선이 항상 차 바로 앞(x=0)에서 시작했다. 후보 0 이 막히는
      // 순간(55km/h 에서 장애물 약 47m 앞) 곧바로 옆으로 나가기 시작하는데 실제로
      // 필요한 길이는 30.9m 뿐이라, 남는 16m 를 차선 밟은 채로 흘려보내고 있었다.
      //
      // 차로 안 여유가 편도 0.809m 뿐이라(차폭 1.892 / 차로 3.51) 일찍 나갈수록
      // 실선 접촉 시간이 그대로 늘어난다. 규정은 접촉 3초당 5초다.
      //
      // 그래서 "장애물 COMPLETE_MARGIN 앞에서 기동이 끝나도록" 역산해 시작점을
      // 뒤로 민다. 그 전까지는 기준경로를 그대로 따라간다.
      //
      // ①만 하고 이걸 안 하면 오히려 나빠진다. 시작이 그대로인 채 전이만
      // 짧아져서 목표 offset 에 더 빨리 도달하기 때문이다. 둘은 한 세트다.
      //
      // ⚠️ 2026-08-19 정정. 처음엔 x_start 만 뒤로 밀고 끝점을 x_start + L 로 뒀는데,
      // 여유가 없어 x_start 가 0 으로 잘리면 **끝점이 "차에서 L 앞" 이 되어 차를
      // 따라다녔다.** 차가 1m 가면 끝점도 1m 도망가서 영영 도달하지 못한다.
      // 실측에서 장애물 32.5m 전부터 끝점이 장애물 뒤로 넘어갔고, 계속 밀려서
      // 옆을 지날 때는 18.9m 뒤에 있었다. 그래서 차는 곡선의 완만한 앞부분만
      // 밟았고 -3.00m 명령에 -2.36m 밖에 도달하지 못했다(0.64m 미달).
      //
      // 그런데 selectLane 은 자기가 그린 경로(-3.00m 도달)로 충돌을 판정하므로
      // "0.80m 여유로 통과" 라고 봤다. 실제 여유는 0.18m 였다. **planner 가 조용히
      // 낙관적으로 틀린다.** 그래서 끝점을 도로 위 한 지점에 못박는다.
      //
      // 우선순위: ① 장애물 옆에 닿기 전에 끝낸다  ② 0.3G 를 지킨다  ③ 여유를 둔다
      // 셋을 다 못 지키면 ③부터 버린다. ②까지 버려야 하면 그건 "제때 못 피한다" 는
      // 뜻이고, 조용히 넘어가지 않도록 경고를 낸다.
      double x_end, hold_end;
      if (a_off < 1e-9) {
        // 후보 0 은 기동이 아니라 탐지 지평이다. 차 기준이 맞다.
        x_end    = reach0;
        hold_end = reach0;   // 아래에서 TAIL_EXTEND 로 조금 연장한다
      } else if (is_merge_slot) {
        // ⚠️ 2026-10-01 실주행 발견: 아래 일반 회피 로직은 "장애물(s_mid) 앞에서 끝나도록
        // 역산해 시작점을 최대한 뒤로 민다" 라서, merge 도 그걸 타면 곡선이 차에서 20~30m
        // 앞에서야 갈라져 부채꼴이 멀리 생겼다. merge 에는 장애물이 없으니 차 바로 앞에서
        // 시작(x_start=0)해 전이 길이 L 만큼만 쓰고, 그 뒤는 짧게(MERGE_HOLD) 유지한다.
        const double reach_all = cum.empty() ? 0.0 : cum.back();
        const double MERGE_HOLD = 15.0;
        x_end    = std::min(std::max(L, 2.0), std::max(reach_all - 1.0, 2.0));
        hold_end = std::min(reach_all, x_end + MERGE_HOLD);
      } else {
        const double s_mid = sp.mid();                       // 장애물의 경로상 위치
        x_end = std::min(s_mid, std::max(s_mid - COMPLETE_MARGIN, L));
        x_end = std::max(x_end, 2.0);                        // 퇴화 방지
        // 유지 구간: 장애물을 완전히 지날 때까지 offset 을 물고 간다.
        // 이게 없으면 후보 경로가 장애물 최근접점 앞에서 끊겨, 충돌검사가
        // "안 부딪힌다" 고 잘못 판정한다(경로가 거기까지 안 가니까).
        hold_end = std::max(x_end, sp.s_last + COMPLETE_MARGIN);
      }
      double x_start = (a_off < 1e-9 || is_merge_slot) ? 0.0 : std::max(0.0, x_end - L);

      // 미션 게이트: 정지선을 넘기 전에는 옆으로 나가지 않는다.
      //
      // 감속만으로는 부족하다. 시작점은 매 틱 현재 속도로 계산되는데, 차가 아직
      // 빠를 때 계산된 이른 시작점을 한 번 지나가 버리면 그걸로 끝이다. 위치로
      // 막아야 "정지선 이후" 가 보장된다.
      //
      // 남은 거리로 감당이 안 되면(감속이 안 걸린 경우) 게이트를 놓는다.
      // 따라갈 수 없는 경로를 명령해 회피가 실패하는 것보다는 일찍 나가는 편이 낫다.
      // 해제 판정은 **지금 속도가 아니라 감속 계획을 지키고 있는지**로 한다.
      //
      // 지금 속도로 재면 항상 풀린다. 정지선 20m 전에서 38km/h 면 남은 13m 로는
      // 1.24G 가 필요하지만, 정작 정지선에 도착할 땐 24km/h 라 0.5G 로 된다.
      // 그래서 "우리가 요청한 상한을 차가 따라오고 있는가" 를 본다.
      // 따라오고 있으면 도착 시점 속도가 보장되므로 게이트를 물고,
      // 벗어나 있으면(감속이 안 걸림) 게이트를 놓고 일찍 나간다.
      if (mission && a_off > 1e-9 && s_gate >= 0.0 && s_gate > x_start) {
        const double v_allow = missionSpeedLimit(sp, off);
        const double span = x_end - s_gate;
        if (span > 1.0 && v_mps <= v_allow * GATE_SPEED_TOLERANCE) {
          x_start = s_gate;
        } else {
          ROS_WARN_THROTTLE(1.0,
              "[lattice] stopline gate released: v=%.1f > allow %.1f km/h (span %.1fm)",
              v_mps * 3.6, v_allow * 3.6, span);
        }
      }

      // 거리 -> 인덱스
      int i_start = 0;
      while (i_start + 1 < n && cum[i_start] < x_start) ++i_start;
      int i_end = i_start;
      while (i_end + 1 < n && cum[i_end] < x_end) ++i_end;
      if (i_end < i_start + 2) { out.push_back(cand); continue; }  // 남은 경로가 짧다
      int i_hold = i_end;
      while (i_hold + 1 < n && cum[i_hold] < hold_end) ++i_hold;

      // ③ 도로 경계 게이트 (2026-09-03)
      //
      // 이 후보가 옆으로 나가 있는 구간 [i_start, i_hold] 전체에서 그쪽 차로가
      // 실제로 존재하는지 본다. 하나라도 없으면 후보를 버린다.
      //
      // ⚠️ 자차 위치 하나만 보면 안 된다. 실패 당시 회피 시작점(경로 417.8m)의
      //    링크는 can_move_right_lane=True 였는데, 12m 앞 429.9m 에서 링크가
      //    바뀌며 False 가 됐다. 차는 그 사이에 인도로 올라갔다.
      //
      // 좌표로 조회하는 이유: local_path_ 는 전역경로에서 잘린 조각이라 자기가
      // 전역경로의 몇 번 점인지 모른다. 표가 좌표를 들고 있어서 그걸로 찾는다.
      //
      // 실패 세 가지를 구분한다. 셋을 뭉뚱그리면 원인을 못 찾는다.
      //   (a) 표를 못 읽었다        -> 옆으로 못 나간다 (보수적). 생성자가 ERROR 를 냈다.
      //   (b) 표는 있는데 코스 밖이다 -> 게이트가 답할 말이 없다. 통과시키되 WARN.
      //   (c) 정상 조회             -> 표대로 판정.
      // 차로 안에서 비켜가는 수준(|offset| <= kNudgeMax)은 게이트 대상이 아니다.
      // 옆 차로가 없어도 해야 한다 - 안 그러면 편도 1차선 구간의 정적장애물 앞에서
      // 그냥 선다(2026-09-03 실측). 자세한 근거는 road_core.hpp kNudgeMax 주석.
      if (a_off > 1e-9 && (lane_table_.loaded() || !road::isNudge(off))) {
        if (!lane_table_.loaded()) {
          cand_allowed_.back() = 0;
          out.push_back(cand);
          continue;
        }
        const auto& p0 = local_path_.poses[i_start].pose.position;
        const auto& p1 = local_path_.poses[std::min(i_hold, n - 1)].pose.position;
        const std::size_t g0 = lane_table_.nearestIndex(p0.x, p0.y);
        const std::size_t g1 = lane_table_.nearestIndex(p1.x, p1.y);

        if (g0 == road::kNoIndex || g1 == road::kNoIndex) {
          // 전역경로에서 3m 넘게 떨어져 있다. 오프라인 테스트의 가짜 경로이거나,
          // 실주행이라면 위치추정이 크게 틀어진 것이다. 후자라면 lattice 의 전제
          // (local_path 가 전역경로의 조각이다) 자체가 깨진 상태라 게이트만의
          // 문제가 아니다. 조용히 회피를 끄면 원인을 못 찾으므로 경고를 낸다.
          ROS_WARN_THROTTLE(5.0,
              "[lattice] local_path is >3m off the global path "
              "- road boundary gate not applied");
        } else if (!road::offsetAllowed(lane_table_, off, g0, g1)) {
          cand_allowed_.back() = 0;
          ROS_INFO_THROTTLE(2.0,
              "[lattice] offset %+.2f m is off-road - candidate rejected (wp %zu~%zu)",
              off, g0, g1);
          out.push_back(cand);   // 자리는 지킨다 (인덱스 정렬)
          continue;
        }
      }

      // 기동 전 구간은 기준경로를 그대로 붙인다. 회피할 이유가 없을 때 raw
      // local_path 를 내보내는 것과 같은 상태이므로 새로 만들 것이 없다.
      for (int i = 0; i < i_start; ++i) cand.poses.push_back(local_path_.poses[i]);

      // 좌표변환 기준을 기동 시작점으로 잡는다. 직선 프레임을 47m 씩 끌고 가면
      // 곡선 구간에서 오차가 커지므로, 시작점을 뒤로 옮기는 편이 오히려 정확하다.
      double sx = local_path_.poses[i_start].pose.position.x;
      double sy = local_path_.poses[i_start].pose.position.y;
      double nx = local_path_.poses[i_start + 1].pose.position.x;
      double ny = local_path_.poses[i_start + 1].pose.position.y;
      double theta = std::atan2(ny - sy, nx - sx);
      double c = std::cos(theta), sn = std::sin(theta);

      // world -> local (역변환)
      auto toLocal = [&](double x, double y, double& lx, double& ly) {
        double dx = x - sx, dy = y - sy;
        lx =  c * dx + sn * dy;
        ly = -sn * dx + c * dy;
      };
      // local -> world
      auto toWorld = [&](double lx, double ly, double& x, double& y) {
        x = sx + c * lx - sn * ly;
        y = sy + sn * lx + c * ly;
      };

      double ex, ey; toLocal(local_path_.poses[i_end].pose.position.x,
                             local_path_.poses[i_end].pose.position.y, ex, ey);
      double xf = ex;
      if (xf < 1.0) { out.push_back(cand); continue; }

      // 시작 횡위치.
      //   지연 없이 지금 시작하는 경우(i_start==0)에만 차의 실제 횡위치에서
      //   출발한다. 그래야 offset 0 후보가 "제 차선으로 부드럽게 복귀" 를
      //   표현하고, 이미 회피 중일 때도 지금 있는 자리에서 이어진다.
      //   지연된 경우엔 그 지점까지 기준경로를 따라가 있으므로 0 에서 시작한다.
      double ps = 0.0;
      if (i_start == 0) {
        double egox, egoy;
        toLocal(odom_.pose.pose.position.x, odom_.pose.pose.position.y, egox, egoy);
        ps = egoy;
      }
      double pf = ey + off;      // 끝 횡위치 (offset)

      // 3차곡선: y(0)=ps, y'(0)=0, y(xf)=pf, y'(xf)=0
      double a0 = ps, a1 = 0.0;
      double a2 = 3.0 * (pf - ps) / (xf * xf);
      double a3 = -2.0 * (pf - ps) / (xf * xf * xf);

      // 이 곡선이 실제로 요구하는 횡가속도. 최대 곡률이 6*D/L^2 이므로 v^2 를 곱한다.
      //
      // 예산(0.3G)을 넘으면 "제때 못 피한다" 는 뜻이다. 예전에는 끝점이 도망가느라
      // 이 상황이 아예 드러나지 않았다 - 항상 여유로운 곡선을 그려놓고 그 앞부분만
      // 밟았기 때문이다. 이제는 숫자로 나온다.
      //
      // 여기서 바로 경고하지 않고 후보별로 담아두는 이유: 못 피하는 작은 offset
      // (-1.0 등)은 늘 압축돼 한계를 넘는데, 어차피 선택되지 않는다. 그것까지
      // 경고하면 진짜 위험한 경우가 묻힌다. run() 에서 **고른 후보만** 본다.
      cand_accel_.back() = (xf > 1e-6)
          ? 6.0 * std::fabs(pf - ps) / (xf * xf) * v_mps * v_mps
          : 0.0;

      for (double x = 0.0; x < xf; x += X_INTERVAL) {
        double y = a3 * x * x * x + a2 * x * x + a1 * x + a0;
        double wx, wy; toWorld(x, y, wx, wy);
        geometry_msgs::PoseStamped ps_msg;
        ps_msg.header.frame_id = "map";
        ps_msg.pose.position.x = wx;
        ps_msg.pose.position.y = wy;
        ps_msg.pose.orientation.w = 1.0;
        cand.poses.push_back(ps_msg);
      }
      // 후보 뒤쪽을 기준경로 따라 조금만 연장.
      //
      // TAIL_EXTEND 로 길이를 제한하는 이유:
      //   이 tail 은 모든 후보가 똑같이 공유하는 기준경로다. 즉 후보를 고르는 데는
      //   아무 판별력이 없는데, selectLane 의 충돌검사는 후보 전체를 훑기 때문에
      //   tail 에 장애물이 하나라도 걸리면 6개 후보가 전부 동시에 막힌다.
      //   /local_path 를 ACC 용으로 84m 까지 늘렸으므로, 제한하지 않으면 70m 앞
      //   장애물 때문에 회피 판단이 마비된다. 먼 장애물 대응은 ACC/behavior 몫.
      //   여기 남기는 길이는 pure_pursuit 이 전방주시점(최대 20m)을 찾을 만큼이면 된다.
      //
      // tail 도 offset 을 유지한다(경로 법선 방향으로 밀어서 붙인다).
      //
      //   예전에는 기준경로 원본 점을 그대로 붙여서, S커브 끝(offset)과
      //   tail(offset 0) 사이에 횡방향 불연속이 생겼다. 전이 길이가 24m 로 길던
      //   시절에는 tail 이 장애물보다 뒤쪽에서 시작해 무해했지만, 전이 길이를
      //   속도 비례로 바꾸면서 저속에서 15m 로 짧아졌다. 그러면 tail 이 장애물
      //   바로 위에서 시작해, 애써 비켜난 경로가 그 자리에서 원래 차선으로
      //   되돌아가 버린다. 즉 회피가 무효가 된다.
      //
      // 2026-08-19: 회피 후보는 i_hold(장애물 통과 지점)까지, 후보 0 은 예전처럼
      // TAIL_EXTEND 만큼만 연장한다. 후보 0 을 길게 늘이면 탐지 지평이 함께 늘어나
      // 먼 장애물에 회피가 조기 발동한다.
      const int TAIL_EXTEND = 12;
      const int tail_last = (a_off < 1e-9) ? std::min(n - 1, i_end + TAIL_EXTEND - 1)
                                           : i_hold;
      for (int i = i_end; i <= tail_last && i < n; ++i) {
        // 경로 접선 -> 좌측 법선. 법선 방향으로 off 만큼 민다.
        int a = (i > 0) ? i - 1 : i;
        int b = (i + 1 < n) ? i + 1 : i;
        double tx = local_path_.poses[b].pose.position.x - local_path_.poses[a].pose.position.x;
        double ty = local_path_.poses[b].pose.position.y - local_path_.poses[a].pose.position.y;
        double tl = std::hypot(tx, ty);
        geometry_msgs::PoseStamped tp = local_path_.poses[i];
        if (tl > 1e-9) {
          tp.pose.position.x += (-ty / tl) * off;
          tp.pose.position.y += ( tx / tl) * off;
        }
        cand.poses.push_back(tp);
      }
      out.push_back(cand);
    }
    return out;
  }

  // 충돌검사 -> 각 후보 비용 계산 -> 최소비용 선택. blocked[]도 채움.
  // 후보를 따라 s[m] 가는 데 걸리는 시간 [s]. 지금 속도 v0 에서 PREDICT_ACCEL 로 가속하며
  // (상한 max(v0, PREDICT_V_CAP)) 간다고 본다. 서 있다가 출발하는 합류도 시간이 걸린다.
  double arrivalTime(double s, double v0) const
  {
    if (s <= 0.0) return 0.0;
    v0 = std::max(0.0, v0);
    const double vmax = std::max(v0, PREDICT_V_CAP);
    const double d_acc = (vmax * vmax - v0 * v0) / (2.0 * PREDICT_ACCEL);
    if (s <= d_acc) return (-v0 + std::sqrt(v0 * v0 + 2.0 * PREDICT_ACCEL * s)) / PREDICT_ACCEL;
    return (vmax - v0) / PREDICT_ACCEL + (s - d_acc) / vmax;
  }

  // 터널 감속 상한(회피 상한 / 복귀 상한)에 해제 히스테리시스를 건다. cap 이 걸려 있으면 그 값을 기억하고, 풀린 틱이 와도
  // tunnel_cap_hold_s_ 안이면 기억한 값을 그대로 낸다. 터널 밖이면 기억을 지우고 입력을 그대로 돌려준다.
  double holdTunnelCap(double cap)
  {
    if (tunnel_cap_hold_s_ <= 0.0 || !in_shadow_) { tunnel_cap_time_ = -1.0; tunnel_cap_last_ = behavior::kNoLimit; return cap; }
    const double now = ros::Time::now().toSec();
    if (cap < behavior::kNoLimit * 0.5) { tunnel_cap_last_ = cap; tunnel_cap_time_ = now; return cap; }
    if (tunnel_cap_time_ >= 0.0 && now - tunnel_cap_time_ <= tunnel_cap_hold_s_) return tunnel_cap_last_;
    return cap;
  }

  int selectLane(const std::vector<nav_msgs::Path>& cands,
                 const std::vector<planning::PlanningObject>& obs, std::vector<bool>& blocked)
  {
    const double v_ego = std::hypot(ego_.velocity.x, ego_.velocity.y) / 3.6;
    std::vector<double> weight = BASE_WEIGHT;
    blocked.assign(cands.size(), false);

    for (size_t i = 0; i < cands.size(); ++i) {
      // 도로 밖 후보는 충돌과 같은 무게로 막는다.
      //
      // 벌점만 주고 넘어가면 안 된다. 도로 밖 후보는 generateCandidates 가
      // 점을 하나도 안 넣고 반환하는데, 그러면 아래 충돌 검사가 "부딪히는 점이
      // 없다" 로 통과시켜 버린다. 기준경로(비용 0)가 막혔을 때 비용 1~4 짜리
      // 빈 후보가 최소값이 되어 뽑히고, lattice 가 빈 경로를 발행하게 된다.
      if (i < cand_allowed_.size() && !cand_allowed_[i]) {
        weight[i] += COLLISION_PENALTY;
        blocked[i] = true;
        continue;
      }
      // 벌점은 후보당 한 번만 준다.
      //
      // 예전에는 break 가 안쪽(장애물) 루프만 끊고 바깥(점) 루프는 계속 돌아서,
      // 충돌한 waypoint 개수만큼 +100 이 누적됐다. 장애물 하나인데 가중치가
      // 900, 800, 600 씩 붙었다. 그러면 "충돌하느냐" 가 아니라 "몇 점이나
      // 충돌하느냐" 로 순위가 매겨지고, 중앙선 회피 같은 기본 비용(20)이
      // 수백 점의 벌점 앞에서 무의미해진다.
      bool hit = false;
      double s_k = 0.0;   // 후보를 따라 간 거리 (이 점에 도착하는 시각 추정용)
      for (std::size_t k = 0; k < cands[i].poses.size(); ++k) {
        const auto& p = cands[i].poses[k];
        if (k > 0) {
          const auto& q = cands[i].poses[k - 1].pose.position;
          s_k += std::hypot(p.pose.position.x - q.x, p.pose.position.y - q.y);
        }
        const double t_k = arrivalTime(s_k, v_ego);
        // 점에서 물체 상자까지의 실제 거리로 잰다(boxClearance). 후보/기준경로의 방향을 쓰지
        // 않으므로 경로 방향이 틀어져도(회피 전이 구간, 차선 융합 이음매) 판정이 안 흔들린다.
        // blockedSpan 도 같은 함수를 쓴다.
        for (const auto& o : obs) {
          // 움직이는 차는 "우리가 그 점에 도착할 때쯤의 위치" 로 잰다. 지금 위치로 재면 앞으로
          // 멀어지는 옆 차로 차 때문에 합류 후보가 영영 막힌다(2026-10-01 4차로 끝 정지).
          planning::PlanningObject oc = o;
          if (o.semantic_type == planning::SemanticType::Vehicle &&
              std::hypot(o.vx, o.vy) >= MOVING_NPC_MIN_SPEED) {
            oc.x += o.vx * t_k;
            oc.y += o.vy * t_k;
          }
          if (boxClearance(p.pose.position.x, p.pose.position.y, oc) <
              CAR_HALF_WIDTH + SAFE_MARGIN) {  // 상자 판정
            hit = true;
            break;
          }
        }
        if (hit) break;
      }
      if (hit) {
        weight[i] += COLLISION_PENALTY;
        blocked[i] = true;
      }
    }
    int best = std::min_element(weight.begin(), weight.end()) - weight.begin();

    // 전부 막힘 처리 (리뷰 #8): 최소도 충돌이면 경고 (정지는 behavior/ACC 몫)
    if (blocked[best])
      ROS_WARN_THROTTLE(1.0, "[lattice] all candidates blocked - behavior/ACC must stop");
    return best;
  }

  // 후보 마커 지우기.
  //
  // RViz 마커는 "지워라" 고 말해주지 않으면 계속 남는다. 회피가 끝나 run() 이
  // 일찍 반환하면 publishCandidates() 가 안 불리고, 마지막 화면이 그대로 얼어붙는다.
  // 그러면 이미 지나친 장애물 때문에 아직도 전부 막힌 것처럼 보인다.
  // (2026-08-04 주행 영상에서 실제로 이렇게 보였다.)
  //
  // 이미 지운 상태면 매 틱 쏘지 않는다. 상태가 바뀔 때만 한 번 보낸다.
  void clearCandidates()
  {
    if (!cand_shown_) return;
    visualization_msgs::MarkerArray arr;
    visualization_msgs::Marker del;
    del.action = visualization_msgs::Marker::DELETEALL;
    arr.markers.push_back(del);
    pub_cand_.publish(arr);
    cand_shown_ = false;
  }

  void publishCandidates(const std::vector<nav_msgs::Path>& cands, int best,
                         const std::vector<bool>& blocked)
  {
    visualization_msgs::MarkerArray arr;
    visualization_msgs::Marker del; del.action = visualization_msgs::Marker::DELETEALL;
    arr.markers.push_back(del);
    for (size_t i = 0; i < cands.size(); ++i) {
      visualization_msgs::Marker m;
      m.header.frame_id = "map";
      m.header.stamp = ros::Time::now();
      m.ns = "lattice"; m.id = i;
      m.type = visualization_msgs::Marker::LINE_STRIP;
      m.action = visualization_msgs::Marker::ADD;
      m.scale.x = (static_cast<int>(i) == best) ? 0.3 : 0.1;
      m.color.a = 0.9;
      if (static_cast<int>(i) == best) { m.color.r = 0.1; m.color.g = 1.0; m.color.b = 0.1; }  // 초록=선택
      else if (blocked[i])            { m.color.r = 1.0; m.color.g = 0.1; m.color.b = 0.1; }  // 빨강=충돌
      else                            { m.color.r = 0.6; m.color.g = 0.6; m.color.b = 0.6; }  // 회색=여유
      for (const auto& p : cands[i].poses) {
        geometry_msgs::Point pt;
        pt.x = p.pose.position.x; pt.y = p.pose.position.y; pt.z = 0.2;
        m.points.push_back(pt);
      }
      arr.markers.push_back(m);
    }
    pub_cand_.publish(arr);
    cand_shown_ = true;
  }

  void publishAvoidLimit(double v)
  {
    std_msgs::Float64 m; m.data = v;
    pub_avoid_.publish(m);
  }

  // 정적장애물 미션에서 "회피를 MISSION_AVOID_SPAN 안에서 끝내려면" 허용되는 속도.
  //
  // 두 단계다.
  //   ① 기동 자체가 요구하는 속도
  //        span 안에 D 를 옮길 때 횡가속도 = 6*D/span^2 * v^2 <= a
  //        -> v_avoid = sqrt(a * span^2 / (6*D))
  //        D=3.0m, span=13.0m, a=0.5G -> 6.78 m/s = 24.4 km/h
  //   ② 지금 당장 그 속도일 필요는 없다. 기동 시작점까지 d 남았으면 그동안 줄이면 된다.
  //        v_now <= sqrt(v_avoid^2 + 2*a_brake*d)
  //        50m 남으면 56km/h(사실상 무제한), 20m 40km/h, 10m 33km/h, 0m 24.4km/h
  //
  // ②가 없으면 장애물이 local_path 에 들어오는 70m 전부터 24km/h 로 기어간다.
  // acc_core 의 curvatureSpeedLimit() 과 같은 꼴이라 "이제 감속 시작" 판단이 필요 없다.
  double missionSpeedLimit(const Span& sp, double off) const
  {
    const double D = std::fabs(off);
    if (D < 1e-9) return behavior::kNoLimit;              // 회피 안 함 -> 제한할 이유 없음

    const double v_avoid = std::sqrt(AVOID_ACCEL_LIMIT * MISSION_AVOID_SPAN * MISSION_AVOID_SPAN
                                     / (6.0 * D));
    const double d = std::max(0.0, sp.mid() - MISSION_AVOID_SPAN);   // 기동 시작점까지
    return std::sqrt(v_avoid * v_avoid + 2.0 * AVOID_BRAKE_ACCEL * d);
  }

  // 복귀 곡선을 만든다. 만들 필요가 없으면(이미 차로 안) false 를 돌려주고,
  // 그때는 호출자가 기준경로 원본을 낸다.
  //
  // 좌표 프레임은 generateCandidates 와 같은 방식으로 기준경로 시작점에 잡는다.
  bool buildReturnPath(nav_msgs::Path& out)
  {
    ret_need_ = 0.0;   // 이번 틱 복귀 곡선의 요구 횡가속. 터널 감속 상한이 읽는다(아래 run)
    const int n = static_cast<int>(local_path_.poses.size());
    if (n < 3) return false;

    const double sx = local_path_.poses[0].pose.position.x;
    const double sy = local_path_.poses[0].pose.position.y;
    const double nx = local_path_.poses[1].pose.position.x;
    const double ny = local_path_.poses[1].pose.position.y;
    const double theta = std::atan2(ny - sy, nx - sx);
    const double c = std::cos(theta), sn = std::sin(theta);

    auto toLocal = [&](double x, double y, double& lx, double& ly) {
      const double dx = x - sx, dy = y - sy;
      lx =  c * dx + sn * dy;
      ly = -sn * dx + c * dy;
    };
    auto toWorld = [&](double lx, double ly, double& x, double& y) {
      x = sx + c * lx - sn * ly;
      y = sy + sn * lx + c * ly;
    };

    double egox, egoy;
    toLocal(odom_.pose.pose.position.x, odom_.pose.pose.position.y, egox, egoy);

    // 차로 안으로 들어왔으면 복귀 끝. 걸어둔 목표점을 놓는다.
    if (std::fabs(egoy) < RETURN_DONE) { ret_active_ = false; return false; }

    const double v_mps = std::hypot(ego_.velocity.x, ego_.velocity.y) / 3.6;
    const std::vector<double> cum = cumulativeS();

    // 복귀 예산. 미션 회피였으면 나갈 때와 같은 0.5G 를 쓴다.
    //
    // 나갈 때 0.5G 를 허용해놓고 돌아올 때만 0.3G 로 묶으면 차선 밖에 있는 시간만
    // 길어진다. 복귀가 차선 밖에 머무는 시간은 0.62*sqrt(6D/a) 로 **속도와 무관**
    // 하고 예산에만 달렸다 - 0.3G 에서 1.53초, 0.5G 에서 1.19초다.
    // 실측(lap_return1.csv)에서 여유 초과가 3.54초였고 벌점 경계가 3.0초다.
    //
    // latch 시점에 걸어두고 복귀가 끝날 때까지 바꾸지 않는다. 매 틱 다시 판정하면
    // 복귀 도중에 예산이 바뀌어 곡선이 튄다.
    if (!ret_active_) ret_mission_ = last_mission_;
    const double a_ret = ret_mission_ ? AVOID_ACCEL_LIMIT : RETURN_ACCEL_LIMIT;

    // 목표점을 건다(latch). 한 번 걸면 도로 위에 고정이라 차를 따라오지 않는다.
    if (!ret_active_) {
      const double L = std::max(MIN_TRANSITION,
          v_mps * std::sqrt(6.0 * std::fabs(egoy) / a_ret));
      const double s_target = egox + L;
      int j = -1;
      for (int i = 0; i < n; ++i) if (cum[i] >= s_target) { j = i; break; }
      if (j < 0) return false;          // 남은 경로가 짧다. 이번 틱은 원본을 낸다
      ret_x_ = local_path_.poses[j].pose.position.x;
      ret_y_ = local_path_.poses[j].pose.position.y;
      ret_active_ = true;
      ROS_INFO("[lattice] return latched: offset %.2f m, L %.1f m, budget %.2f m/s^2 (%s)",
               egoy, L, a_ret, ret_mission_ ? "mission" : "normal");
    }

    // 걸어둔 목표점까지 남은 거리. 차가 갈수록 줄어 곡선이 가팔라진다.
    double rx, ry;
    toLocal(ret_x_, ret_y_, rx, ry);
    const double xf = rx - egox;
    if (xf < RETURN_MIN_SPAN) {         // 지나쳤거나 너무 가깝다. 놓고 다시 건다
      ret_active_ = false;
      return false;
    }

    // 3차곡선: y(0)=ps, y'(0)=0, y(xf)=pf, y'(xf)=0
    //
    // y'(0) 은 아직 0 이다. 차의 실제 헤딩을 넣는 것은 다음 단계로 분리했다.
    // 끝점 고정만으로 얼마나 좋아지는지를 먼저 재기 위해서다.
    const double ps = egoy, pf = ry;
    const double D  = pf - ps;
    const double a2 =  3.0 * D / (xf * xf);
    const double a3 = -2.0 * D / (xf * xf * xf);

    // 요구 횡가속도(최대 곡률 6|D|/xf^2). 예산을 넘으면 차가 못 따라가 오버슈트가
    // 남는다. 조용히 넘어가지 않도록 경고한다 - 회피 쪽 cand_accel_ 과 같은 취지다.
    //
    // 감속 상한용 요구 횡가속은 (1) 접선 프레임 D 가 아니라 차가 경로에서 실제로 벗어난 거리(선분까지 수직 거리)로 세고, (2) 그 거리가
    // RETURN_CAP_MIN_OFFSET 미만이면 0 으로 둔다(2026-10-29). D 에는 경로 곡률분이 섞여 오프셋 0.25 m 에도 12~19 m/s^2 가 나왔고, 복귀 목표를
    // 새로 잡을 때마다(오프셋 0.3~0.6 m 인데도 1초마다 반복) 요구 가속이 폭주해 터널 복귀 상한이 25 km/h 바닥에 붙었다(170439 bag 12~18초).
    // 이 값은 터널 복귀 상한(in_shadow_)과 경고 로그에만 쓰이고 복귀 경로 자체는 바뀌지 않는다.
    double e_path = std::numeric_limits<double>::max();
    {
      const double ex = odom_.pose.pose.position.x, ey = odom_.pose.pose.position.y;
      for (int i = 0; i + 1 < n; ++i) {
        const double ax = local_path_.poses[i].pose.position.x, ay = local_path_.poses[i].pose.position.y;
        const double bx = local_path_.poses[i + 1].pose.position.x, by = local_path_.poses[i + 1].pose.position.y;
        const double vx = bx - ax, vy = by - ay, l2 = vx * vx + vy * vy;
        const double t = l2 > 1e-12 ? std::max(0.0, std::min(1.0, ((ex - ax) * vx + (ey - ay) * vy) / l2)) : 0.0;
        e_path = std::min(e_path, std::hypot(ex - (ax + t * vx), ey - (ay + t * vy)));
      }
    }
    const double need = (e_path < RETURN_CAP_MIN_OFFSET) ? 0.0
        : 6.0 * std::min(std::fabs(D), e_path) / (xf * xf) * v_mps * v_mps;
    ret_need_ = need;
    ret_limit_ = a_ret;
    if (need > a_ret)
      ROS_WARN_THROTTLE(1.0,
          "[lattice] return needs %.2f m/s^2 (limit %.2f, span %.1fm) - overshoot likely",
          need, a_ret, xf);

    out = nav_msgs::Path();
    out.header = local_path_.header;
    for (double x = 0.0; x < xf; x += X_INTERVAL) {
      const double y = ps + a2 * x * x + a3 * x * x * x;
      double wx, wy;
      toWorld(egox + x, y, wx, wy);
      geometry_msgs::PoseStamped p;
      p.header.frame_id = "map";
      p.pose.position.x = wx;
      p.pose.position.y = wy;
      p.pose.orientation.w = 1.0;
      out.poses.push_back(p);
    }

    // 목표점 이후는 기준경로를 그대로 붙인다. pure_pursuit 이 전방주시점을
    // 찾을 만큼은 남아 있어야 한다. 목표점을 world 로 저장해두었으므로 매 틱
    // 최근접 인덱스를 다시 찾는다 - local_path 창이 앞으로 밀리기 때문이다.
    int j = 0;
    double bd = std::numeric_limits<double>::max();
    for (int i = 0; i < n; ++i) {
      const double d = std::hypot(local_path_.poses[i].pose.position.x - ret_x_,
                                  local_path_.poses[i].pose.position.y - ret_y_);
      if (d < bd) { bd = d; j = i; }
    }
    for (int i = j + 1; i < n; ++i) out.poses.push_back(local_path_.poses[i]);

    return out.poses.size() > 1;
  }

  // 반응형 회피(sp) 트리거 진단 로그: logs/avoid_events.csv
  //
  // 켜진 틱마다 한 줄(event=ON 첫 틱, HOLD 이후, OFF 꺼진 틱). 오작동("경로대로 가면 안 부딪히는데
  // 갑자기 켜져서 흔들림")이 어떤 물체 때문인지 보려는 용도다. 막은 물체 중 경로에 가장 가까운 것
  // 하나를 적는다. gap_ticks 는 직전 회피가 꺼진 뒤 몇 틱 만에 다시 켜졌는지 - 작으면 깜빡임이다.
  // curv 는 자차 앞 약 8~16m 경로의 곡률 [1/m]: 곡선에서만 생기는지 보려는 값.
  void logAvoid(const std::vector<planning::PlanningObject>& trig, const std::vector<double>& cum,
                const Span& sp)
  {
    if (!avoid_log_on_) return;
    const bool on = sp.valid && !trig.empty();
    if (!on && !avoid_prev_) { ++avoid_gap_ticks_; return; }

    if (!avoid_log_.is_open()) {
      const bool fresh = !std::ifstream(avoid_log_path_).good();
      avoid_log_.open(avoid_log_path_, std::ios::app);
      if (!avoid_log_.is_open()) { avoid_log_on_ = false; return; }
      if (fresh)
        avoid_log_ << "t,event,ticks,gap_ticks,ego_x,ego_y,speed_kph,curv,s_first,s_last,"
                      "obj_id,obj_name,obj_class,obj_x,obj_y,obj_len,obj_wid,obj_yaw,"
                      "min_clear,clear_at_s,d_to_path,n_trigger\n";
    }

    const char* ev = on ? (avoid_prev_ ? "HOLD" : "ON") : "OFF";
    if (on && !avoid_prev_) avoid_ticks_ = 0;
    ++avoid_ticks_;

    // 자차 앞 곡률: 경로 처음/8m/16m 세 점의 외접원
    double curv = 0.0;
    {
      std::size_t a = 0, b = 0, c = 0;
      for (std::size_t i = 0; i < cum.size(); ++i) {
        if (b == 0 && cum[i] >= 8.0) b = i;
        if (c == 0 && cum[i] >= 16.0) { c = i; break; }
      }
      if (b > 0 && c > 0) {
        const auto& A = local_path_.poses[a].pose.position;
        const auto& B = local_path_.poses[b].pose.position;
        const auto& C = local_path_.poses[c].pose.position;
        const double ab = std::hypot(B.x - A.x, B.y - A.y), bc = std::hypot(C.x - B.x, C.y - B.y),
                     ca = std::hypot(A.x - C.x, A.y - C.y);
        const double area2 = std::fabs((B.x - A.x) * (C.y - A.y) - (C.x - A.x) * (B.y - A.y));
        if (ab * bc * ca > 1e-9) curv = 2.0 * area2 / (ab * bc * ca);
      }
    }

    // 막은 물체 중 경로에 가장 가까운 것
    const planning::PlanningObject* worst = nullptr;
    double min_clear = 1e9, clear_s = 0.0;
    for (const auto& o : trig) {
      for (std::size_t i = 0; i < local_path_.poses.size(); ++i) {
        const double c = boxClearance(local_path_.poses[i].pose.position.x,
                                      local_path_.poses[i].pose.position.y, o);
        if (c < min_clear) { min_clear = c; clear_s = cum[i]; worst = &o; }
      }
    }
    double d_path = 0.0;
    if (worst) {
      const auto pr = planning::computePathRelation(*worst, odom_.pose.pose.position.x,
                                                    odom_.pose.pose.position.y,
                                                    buildDecisionPath());
      d_path = pr.d;
    }

    avoid_log_ << std::fixed << std::setprecision(3) << ros::Time::now().toSec() << ',' << ev << ','
               << avoid_ticks_ << ',' << (on && avoid_ticks_ == 1 ? avoid_gap_ticks_ : -1) << ','
               << odom_.pose.pose.position.x << ',' << odom_.pose.pose.position.y << ','
               << std::hypot(ego_.velocity.x, ego_.velocity.y) << ',' << curv << ','
               << (sp.valid ? sp.s_first : -1.0) << ',' << (sp.valid ? sp.s_last : -1.0) << ',';
    if (worst)
      avoid_log_ << worst->id << ',' << worst->name << ',' << static_cast<int>(worst->object_class) << ','
                 << worst->x << ',' << worst->y << ',' << worst->length << ',' << worst->width << ','
                 << worst->yaw << ',' << min_clear << ',' << clear_s << ',' << d_path;
    else
      avoid_log_ << ",,,,,,,,,,";
    avoid_log_ << ',' << trig.size() << '\n';
    avoid_log_.flush();

    if (!on) avoid_gap_ticks_ = 0;
    else avoid_gap_ticks_ = 0;
    avoid_prev_ = on;
  }

  void run(const ros::TimerEvent&)
  {
    if (!(has_path_ && has_ego_ && has_obj_ && has_odom_)) return;

    // 회피를 촉발할 대상: NPC + 정적장애물 (보행자 제외 - 보행자는 정지 대상)
    std::vector<planning::PlanningObject> trigger_obs = gatherAvoidObstacles();
    // 터널 사람 경보 동안: 사람의 라이다 조각(0.4~0.6 m)이 별도 정적 장애물로 남아 회피를 일으키고, 정지 중에 3.51 m 회피가 고정돼 사람이 걸어간 쪽으로
    // 꺾였다(ped_tunnel_2128). 사람은 "서는 대상"이므로 이 동안은 작은 물체를 회피 트리거와 회피 기억에서 뺀다. 정지는 pedestrian_limit 몫.
    if (pedAlertActive()) {
      const std::size_t before = trigger_obs.size();
      trigger_obs.erase(std::remove_if(trigger_obs.begin(), trigger_obs.end(),
                                       [&](const planning::PlanningObject& o) {
                                         return std::max(o.length, o.width) <= ped_suppress_size_;
                                       }),
                        trigger_obs.end());
      if (!avoid_mem_.empty() || commit_idx_ >= 0 || trigger_obs.size() != before) {
        ROS_INFO_THROTTLE(1.0, "[lattice] tunnel pedestrian alert - small objects (<=%.1f m) not used for avoidance (%zu removed, memory cleared)",
                          ped_suppress_size_, before - trigger_obs.size());
      }
      avoid_mem_.clear();
      commit_idx_ = -1;
    }

    // 경로 누적거리와 "처음 막히는 구간". 기동을 장애물 기준으로 배치하는 데 쓴다.
    std::vector<double> cum = cumulativeS();
    // 회피 히스테리시스: 한 번 회피 대상이 된 물체는 지나갈 때까지 유지한다(터널에서만, 기본).
    const bool use_mem = avoid_memory_on_ && (!avoid_memory_tunnel_only_ || in_shadow_);
    if (use_mem) {
      updateAvoidMemory(trigger_obs, cum);
      applyAvoidMemory(trigger_obs);
    } else {
      avoid_mem_.clear();
    }
    Span sp = blockedSpan(trigger_obs, cum);
    logAvoid(trigger_obs, cum, sp);

    // ---- lane_merge: 알려진 차로감소 구간 선제 합류 (2026-09-24) ----
    //
    // ⚠️ 2026-09-24 실주행 발견: 처음엔 "sp(반응형 회피)가 이미 뭔가 잡았으면
    // 그쪽을 우선하고, merge 는 sp 가 비었을 때만 계산" 하도록 짰었다. 그런데
    // 콘 구간은 콘 하나하나가 is_plausible_static(<=6.5m) 필터를 통과해서
    // 그 자체로 sp.valid=true 를 계속 만든다 - 즉 콘이 있는 동안(=이 구간
    // 대부분) merge 계산이 아예 안 됐다("옆차로 비어있는데 차선변경 안 함"
    // 증상의 원인). 콘 반응형 회피와 merge 는 같은 문제(콘 구간)에 대한
    // 응답이라 반응형이 우선할 이유가 없다 - sp 와 무관하게 항상 계산한다.
    bool merge_active = false;
    double merge_hold_offset = 0.0, merge_move_offset = 0.0;
    bool merge_want_move = false;
    double merge_deadline_limit = behavior::kNoLimit;
    double merge_yield_limit    = behavior::kNoLimit;   // 옆 차로 차를 보내기 위한 속도 (양보 계획)
    Span merge_sp;
    if (merge_profile_.loaded() && lane_table_.loaded() && has_odom_) {
      double d_loc = 0.0;
      double s_ego_local = 0.0;   // local_path_ 기준 - NPC 틈(gap) 계산, 후보 span 용
      const bool have_local =
          lateralAndS(odom_.pose.pose.position.x, odom_.pose.pose.position.y,
                     cum, &s_ego_local, &d_loc);

      // 전역경로 기준 (s, d) - 차로표/d_ego 판정은 전부 이 기준(globalSD 주석 참고). 반경 20m
      // 는 버스전용차로 경계(기록경로에서 최대 ~14.6m)까지 넉넉히 덮는다. 3m 기본값이면 2·1차로
      // 에서 매칭이 실패해 추적기가 리셋되고 4차로 마감 속도 0 으로 정지했다(2026-10-01).
      double d_ego = 0.0;
      bool in_range = false;
      double s_g = 0.0;           // 전체경로 기준 s (차로표와 같은 기준)
      const bool have_glob = globalSD(odom_.pose.pose.position.x,
                                      odom_.pose.pose.position.y, &s_g, &d_ego);
      if (have_local && have_glob)
        in_range = (s_g >= merge_profile_.rangeStart() && s_g <= merge_profile_.rangeEnd());

      if (!in_range) {
        merge_tracker_.reset();   // 범위 밖이면 4차로부터 다시(다음 진입/다음 바퀴)
        yield_hist_.clear();
        behind_commit_until_ = ros::Time();   // 결정 유지도 새로 시작
        move_commit_until_ = ros::Time();
        move_commit_lane_ = 0;
        merge_latched_lane_ = 0;
        { std_msgs::Int32 tl; tl.data = 0; pub_target_lane_.publish(tl); }
      } else {
        const lane_merge::LaneProfile& prof = merge_profile_;
        const int next_lane = merge_tracker_.update(prof, s_g, d_ego, merge_params_);
        const int cur_lane = merge_tracker_.lane();
        const double look_s = s_g + merge_params_.lookahead;

        // 마감(차로 끝) 상한은 이제 "합류가 막혀 있는 동안의 비상 제동" 일 뿐이다(2026-10-01).
        // 합류가 가능하면 아래에서 이 상한을 풀고, 옆 차로 차는 양보 계획(yieldPlan)이 보낸다.
        merge_deadline_limit = lane_merge::deadlineSpeedLimit(
            merge_tracker_.done(), prof.curve(cur_lane).endS() - s_g, merge_params_);

        // 지금 차로 곡선을 따라가는 게 기본(대기 중에도 기준경로(offset 0)로 되돌아가면
        // 안 된다 - 차로가 합쳐지며 곡선이 기준경로에서 벗어나 있다). 옆 차로에 안전한
        // 틈이 있을 때만 그 차로 곡선으로 옮긴다.
        // 후보를 2개 낸다: "현재 차로 유지"(hold)와 "옆 차로로 이동"(move). 이동이 막히면
        // (blocked) 유지 쪽을 써야 한다 - 아니면 selectLane 기본 선택(기준경로 offset 0으로
        // 복귀)으로 떨어져 차가 지금 차로를 벗어나 뒤로 밀려난다(2026-10-01 실주행: 2->1
        // 이동이 막힐 때마다 d_ego 가 3.4 -> 1.7 로 줄었다).
        // 오프셋은 전역경로 기준이지만 후보경로(generateCandidates)는 local_path_ 기준이다.
        // lane_centering 으로 local_path_ 가 보정돼 있으면 둘이 다르므로, 앞쪽 look 지점에서
        // local_path_ 가 전역경로에서 얼마나 떨어져 있는지(d_path)를 빼서 환산한다. 보정이
        // 없으면 d_path≈0 이라 그대로다.
        double d_path = 0.0;
        {
          std::size_t i_look = 0;
          const double s_look_local = s_ego_local + merge_params_.lookahead;
          while (i_look + 1 < cum.size() && cum[i_look] < s_look_local) ++i_look;
          double s_dummy = 0.0;
          if (i_look < local_path_.poses.size())
            globalSD(local_path_.poses[i_look].pose.position.x,
                     local_path_.poses[i_look].pose.position.y, &s_dummy, &d_path);
        }

        double hold_off = prof.curve(cur_lane).at(look_s);   // 전역경로 기준
        double move_off = hold_off;
        bool want_move = false;
        if (!merge_tracker_.done()) {
          const double next_off = prof.curve(next_lane).at(look_s);   // 전역경로 기준

          // 옆 차로 물체 목록. NPC(속도 아는 것) + obstacle_list 의 차 크기 물체(속도 모름).
          // 카메라는 앞만 보므로 옆/뒤 차는 대부분 라이다로만 잡혀 obstacle 로 들어오고 속도가
          // 0 으로 나온다(tracking 이 정적물은 안 추적한다). 그걸 안 보면 옆차를 못 본다.
          std::vector<lane_merge::NpcState> npcs;
          // 입구 구간: 차로표 시작부터 entry_len[m]
          const bool in_entry = (s_g <= merge_profile_.rangeStart() + merge_params_.entry_len);
          auto add_obj = [&](const morai_msgs::ObjectStatus& n, bool speed_known) {
            double s_n = 0.0, d_n = 0.0, yaw_n = 0.0;
            if (!lateralAndS(n.position.x, n.position.y, cum, &s_n, &d_n, &yaw_n)) return;
            lane_merge::NpcState st;
            st.s = s_n; st.d = d_n;
            st.half_w = std::max(0.5, 0.5 * std::min(n.size.x, n.size.y));
            st.speed_known = speed_known;
            if (speed_known) {
              double vx_mps = n.velocity.x / 3.6, vy_mps = n.velocity.y / 3.6;
              if (use_npc_filter_) {
                // 보고 속도는 1~73km/h 로 뒤집힌다(2026-10-25 bag). 위치 기록으로 다시 구한 속도를 쓰고,
                // 믿을 수 없으면(기록 부족/잔차 큼/박스가 커지는 중/헤딩이 흔들림) "속도 모름"으로 보수적으로 다룬다.
                const auto it = npc_est_.find(n.unique_id);
                if (it != npc_est_.end() && it->second.reliable) {
                  vx_mps = it->second.vx;
                  vy_mps = it->second.vy;
                } else {
                  st.speed_known = false;
                  if (it != npc_est_.end() && it->second.has_rough) {
                    // 믿지는 못하지만 위치 기록으로 구한 대략의 속도가 있다: 그 값을 중심으로 큰 오차를 두고 판단한다.
                    st.rough = true;
                    st.v_sigma = it->second.rsigma;
                    st.v_s = std::cos(yaw_n) * it->second.rvx + std::sin(yaw_n) * it->second.rvy;
                  }
                  ROS_INFO_THROTTLE(1.0, "[lattice] lane_merge: id%d speed unreliable (%s) -> %s",
                                    n.unique_id, it != npc_est_.end() ? it->second.why : "no-estimate",
                                    st.rough ? "rough speed with wide margin" : "treated as unknown");
                }
              }
              if (st.speed_known) st.v_s = std::cos(yaw_n) * vx_mps + std::sin(yaw_n) * vy_mps;
            }
            // 출발하는 차 (입구에서만): 내 뒤나 나란히(앞 starter_ahead_max 이내) 있고 속도가 낮은 차는 정지에서 가속해서
            // 출발한다고 본다. 입구 옆 차로에 두 대가 서 있다 출발하는 것이 3개 bag 에서 같았다. 이 차들을 "속도 모름"
            // (내 속도의 0.7~1.3배 가정)으로 보면 나란히 있는 순간 계획이 안 나와서 갔다 돌아오기를 반복했다.
            // 빠른 차(starter_max_speed 초과)나 내 앞에 있는 차에는 적용하지 않는다.
            if (use_starter_ && in_entry) {
              const double v_obj = (st.speed_known || st.rough) ? st.v_s : 0.0;
              if (st.s - s_ego_local <= merge_params_.starter_ahead_max && v_obj <= merge_params_.starter_max_speed)
                st.accel = merge_params_.starter_accel;
            }
            npcs.push_back(st);
          };
          for (const auto& n : objs_.npc_list) add_obj(n, true);
          for (const auto& n : objs_.obstacle_list) {
            // 차 크기만: 콘/가로등(작음)과 터널벽/가드레일(6.5m 초과, StaticStructure)은 제외.
            const double len = std::max(n.size.x, n.size.y);
            const double wid = std::min(n.size.x, n.size.y);
            if (len >= 2.0 && len <= 6.5 && wid <= 2.8) add_obj(n, false);
          }
          // ego_.velocity 는 MORAI UDP 원본 km/h (generateCandidates 와 같은 출처/단위).
          const double v_ego = std::hypot(ego_.velocity.x, ego_.velocity.y) / 3.6;

          // 양보 계획: 지금 붙을지, 줄여서 기다렸다가 뒤로 붙을지, 속도 그대로 앞으로 붙을지.
          // (d_ego 는 전역경로 기준이라 local 프레임으로 환산해서 npcs 와 같은 기준으로 맞춘다.)
          // 4차로 끝까지 남은 거리를 넘겨서, 끝 전에 합류가 끝나는 계획을 먼저 고르게 한다.
          const double dist_to_deadline =
              prof.curve(cur_lane).endS() - s_g - merge_params_.deadline_margin;
          lane_merge::YieldPlan plan = lane_merge::yieldPlan(
              d_ego - d_path, next_off - d_path, s_ego_local, v_ego, npcs, merge_params_, dist_to_deadline);
          // 결정 유지 (2026-10-25, 2026-10-26 수정): "뒤로 들어가기(속도를 줄여 보냄)"로 정했으면 commit_s 동안은 옆으로
          // 움직이는 것만 "앞으로 들어가기"로 번복하지 않는다(속도는 새 계획을 따른다). 상대 속도 추정이 한 번 흔들렸다고 갑자기 가속해서 옆으로 붙으면 나란히 되기 쉽다.
          // 목표 차로가 비면(clear) 바로 합류해도 된다.
          if (plan.found && !plan.clear) {
            const ros::Time tnow = ros::Time::now();
            if (!plan.ahead) {
              behind_plan_ = plan;
              behind_commit_until_ = tnow + ros::Duration(merge_params_.commit_s);
            } else if (!behind_commit_until_.isZero() && tnow < behind_commit_until_) {
              // 2026-10-26: 예전에는 이전 "뒤로" 계획을 통째로 되살려서, 새 계획이 100km/h 여도 느린 속도(21km/h)를 붙잡았다.
              // 이제는 옆으로 움직이는 것만 이번 틱에 막고(wait 를 최소 한 단계로), 속도는 새 계획을 따른다.
              ROS_INFO_THROTTLE(1.0, "[lattice] lane_merge: 'behind' decision held - no lateral move this tick, speed follows new plan (%.1f m/s, %.1fs left)",
                                plan.v, (behind_commit_until_ - tnow).toSec());
              plan.wait = std::max(plan.wait, merge_params_.wait_step);
            }
          }
          if (plan.found) {
            if (plan.wait <= 1e-9 && plan.v >= merge_params_.min_move_speed) {
              move_off = next_off;
              want_move = true;
            }
            if (plan.v < merge_params_.v_cap - 1e-6) merge_yield_limit = std::max(plan.v, 0.0);
          }
          // 합류 번복 금지 (2026-10-26): 합류를 시작해서 이미 옆으로 move_off 쪽으로 moving_offset 이상 벗어났으면, 다음 틱에
          // 판단이 "대기/계획 없음"으로 바뀌어도 원래 차로로 돌아가지 않는다. 입구에서 목표 위치가 4.0m <-> 0.2m 로 3번 오갔고,
          // 2->1 차로에서는 거의 다 들어간 상태(d 6.1m, 목표 7.1m)에서 목표가 3.4m 로 돌아가 경로가 오른쪽으로 5m 휘었다
          // (lap_merge_5.bag t=247). 처음엔 입구에서만 적용했으나 합류 구간 전체로 넓혔다.
          // 예외: 목표 차로 차가 종방향 abort_gap 이내이면서 옆으로 겹치면 번복을 허용한다.
          // 2026-10-29 안정화: 번복 금지를 (1) 더 일찍(commit_offset 0.25 m, 예전 0.8 m) 걸고 (2) 이동 계획이 나온 뒤 move_commit_s 동안은
          // 시간으로도 건다. 12개 bag 분석에서 합류 한 단계가 7~16초 걸리고 25 m 앞 경로가 0.1~0.5초마다 "다음 차로 <-> 유지"로 뒤집힌 것은
          // 대부분 이 첫 1초 안에서 계획이 한 번 흔들려 되돌아간 것이었다. 임박 충돌(목표 차로 차가 abort_gap 이내이고 옆으로 겹침)이면 그대로 번복한다.
          const ros::Time tnow_commit = ros::Time::now();
          if (move_commit_lane_ != cur_lane) { move_commit_until_ = ros::Time(); move_commit_lane_ = cur_lane; }   // 차로 한 칸 끝나면 새로 시작
          const bool plan_move = want_move;
          if (entry_no_abort_ && !want_move) {
            const double dir = (next_off >= hold_off) ? 1.0 : -1.0;
            const double moved = dir * (d_ego - hold_off);
            bool imminent = false;
            const double d_ego_local = d_ego - d_path;
            for (const auto& n : npcs)
              if (std::fabs(n.s - s_ego_local) < merge_params_.abort_gap &&
                  std::fabs(n.d - d_ego_local) < merge_params_.ego_half_w + merge_params_.lat_margin + n.half_w)
                imminent = true;
            const bool committed = !move_commit_until_.isZero() && tnow_commit < move_commit_until_;
            if ((moved >= merge_params_.commit_offset || committed) && !imminent) {
              move_off = next_off;
              want_move = true;
              ROS_INFO_THROTTLE(1.0, "[lattice] lane_merge: merge in progress (moved %.2fm, %s) - not aborting", moved,
                                committed ? "time commit" : "offset commit");
            }
          }
          if (plan_move) move_commit_until_ = tnow_commit + ros::Duration(merge_params_.move_commit_s);
          // 깜빡임 완화: 양보 속도 제한은 최근 YIELD_PERSIST 틱 연속으로 나올 때만 건다(최근 값들 중
          // 가장 느슨한 값). 옆 차로 차의 위치/속도가 틱마다 흔들려 27.8 <-> 11.8 m/s 로 뒤집히던
          // 것이 팬텀 브레이킹이 됐다(2026-10-01 실주행). 한 틱이라도 풀리면 바로 풀린다.
          yield_hist_.push_back(merge_yield_limit);
          if (yield_hist_.size() > YIELD_PERSIST) yield_hist_.erase(yield_hist_.begin());
          merge_yield_limit = *std::max_element(yield_hist_.begin(), yield_hist_.end());
          ROS_INFO_THROTTLE(1.0, "[lattice] lane_merge yield: wait=%.0fs v=%.1f m/s%s",
                            plan.wait, plan.v, plan.found ? "" : " (계획 없음)");
        }

        // 버스전용차로 경계는 절대 못 넘는다 - 실측 경계선(bus)에서 여유를 뺀 값이 상한.
        // 지도(lane_table)의 left_ok 는 이 구간에서 믿을 수 없다(구간 끝까지 계속 1).
        if (prof.has(0)) {
          const double cap = prof.curve(0).at(look_s) - merge_params_.bus_margin;
          hold_off = std::min(hold_off, cap);
          move_off = std::min(move_off, cap);
        }
        const double target_off = want_move ? move_off : hold_off;   // 전역경로 기준(로그용)
        merge_hold_offset = hold_off - d_path;    // local_path_ 기준으로 환산
        merge_move_offset = move_off - d_path;
        merge_want_move   = want_move;

        // 목표 차로 래치 + 발행. 옆 차로로 넘어갈 때는 "그 옆 차로의 차선" 을 기준으로 경로를 만들어야
        // 한다(내 차로 중앙을 기준으로 두면 차선을 가운데 낀 채 간다). 합류가 가능해져 움직이기
        // 시작하면 그 차로를 도착할 때까지 목표로 유지한다(틱마다 바뀌면 기준 경로가 3.5m 씩 튄다).
        // 1초 넘게 합류 불가면 래치를 풀어 원래 차로로 돌아간다.
        if (want_move) {
          merge_latched_lane_ = next_lane;
          latch_blocked_since_ = ros::Time();
        } else if (merge_latched_lane_ != 0) {
          if (latch_blocked_since_.isZero()) latch_blocked_since_ = ros::Time::now();
          if ((ros::Time::now() - latch_blocked_since_).toSec() > 1.0) merge_latched_lane_ = 0;
        }
        if (merge_latched_lane_ != 0 && cur_lane <= merge_latched_lane_) merge_latched_lane_ = 0;   // 도착
        {
          std_msgs::Int32 tl;
          tl.data = merge_latched_lane_ != 0 ? merge_latched_lane_ : cur_lane;
          pub_target_lane_.publish(tl);
        }
        merge_deadline_limit = std::min(merge_deadline_limit, merge_yield_limit);

        // generateCandidates 에 넘길 span 은 local_path_ 기준(cum). mid() 가 reach*0.55 를
        // 가리키게 해서 전이곡선이 너무 짧거나(거침) 너무 길지(안 꺾임) 않게 한다.
        const double MID_FRACTION = 0.55;
        const double reach = cum.empty() ? 0.0 : cum.back();
        merge_sp.valid   = true;
        merge_sp.s_first = reach * (2.0 * MID_FRACTION - 1.0);
        merge_sp.s_last  = reach;
        merge_active     = true;
        ROS_INFO_THROTTLE(1.0,
            "[lattice] lane_merge lane=%d->%d s=%.0f d_ego(global)=%.2f target=%.2f d_path=%.2f deadline_v=%.1f",
            cur_lane, next_lane, s_g, d_ego, target_off, d_path,
            merge_deadline_limit < 1e5 ? merge_deadline_limit : -1.0);
      }
    }

    // 회피할 이유가 없으면 기준경로 그대로 (lattice 안 돌림).
    //
    // ⚠️ 2026-08-19 실패 기록. 여기서 "복귀 곡선"(차의 현재 횡위치에서 시작해
    // 기준경로로 수렴하는 경로)을 내보내 봤다. 회피가 끝나는 순간 경로가 한 틱에
    // 횡으로 점프하는 것을 없애려는 의도였다.
    //
    // 실차에서 크게 나빠졌다. 차선 이탈이 31m/8.6초 -> **103m/12.9초** 가 됐다.
    // 이유는 이 파일에서 방금 고친 것과 같은 버그였다 - 복귀 곡선의 끝점도
    // "차에서 L 앞" 이라 차를 따라 도망갔다. 매 틱 차 위치에서 다시 그려지니
    // pure_pursuit 이 보는 오차가 늘 0 에 가깝고, 그래서 되돌아오질 않았다.
    // (50km/h, 횡오차 3m 면 L=34m. 331m 에서 3.16m 였던 CTE 가 413m 에서야
    //  0.809m 아래로 내려왔다.)
    //
    // 다시 만들려면 **끝점을 도로 위 한 지점에 고정**해야 한다. 회피가 끝나는
    // 순간의 위치를 걸어두고(latch), 거기서 L 떨어진 지점을 목표로 삼아 남은
    // 거리를 매 틱 줄여가는 방식이어야 한다. 차가 다가갈수록 곡선이 가팔라져
    // 실제로 수렴한다. 지금 방식은 그 반대였다.
    //
    // 그때까지는 기준경로를 그대로 낸다. 회피 직후 한 틱 점프하고 pure_pursuit 이
    // 과보정해 CTE 가 0.2~0.5m 진동하지만(속도 비례), 차로 여유 0.809m 안이다.
    if ((trigger_obs.empty() || !sp.valid) && !merge_active) {
      commit_idx_ = -1;
      nav_msgs::Path ret;
      const bool have_ret = buildReturnPath(ret);
      if (have_ret) pub_path_.publish(ret);
      else          pub_path_.publish(local_path_);
      // 터널 안 복귀 감속 (2026-10-24). 회피 상한(tunnel_limit)은 회피 중에만 걸려서, 회피가 끝나 복귀로 넘어가면 상한이 풀리고
      // 차가 24 -> 45km/h 로 가속하는 동안 복귀 곡선(L 16m)의 요구 횡가속이 예산을 넘어 벽 쪽으로 오버슈트했다
      // (lane_fusion_1024_2228.bag 341~342초: 풀스로틀로 가속하며 조향 -18 -> +39도, 속도 41 -> 4km/h 충돌).
      // 복귀 중에도 같은 식으로 예산 안으로 들어오는 속도까지만 허용한다.
      double ret_limit_v = behavior::kNoLimit;
      if (have_ret && tunnel_avoid_cap_ && in_shadow_ && ret_need_ > ret_limit_) {
        const double v_now = std::hypot(ego_.velocity.x, ego_.velocity.y) / 3.6;
        ret_limit_v = std::max(tunnel_avoid_min_kph_ / 3.6, v_now * std::sqrt(ret_limit_ / ret_need_));
        ROS_WARN_THROTTLE(1.0, "[lattice] tunnel return cap %.1f km/h (now %.1f km/h, needs %.2f m/s^2 > %.2f)",
                          ret_limit_v * 3.6, v_now * 3.6, ret_need_, ret_limit_);
      }
      // merge_deadline_limit: gap 을 못 찾아 merge_active=false 인 채로 여기로
      // 빠진 경우에도(= 대기 중) 마감 감속은 계속 걸려야 한다 - 아니면
      // "빈 틈 날 때까지 기다리기만 하고 속도는 안 줄이는" 원래 문제로 되돌아간다.
      // 그 외엔 behavior::kNoLimit 과 같은 값이라 평소엔 그대로 무제한.
      ret_limit_v = holdTunnelCap(ret_limit_v);
      publishAvoidLimit(std::min(merge_deadline_limit, ret_limit_v));
      clearCandidates();
      return;
    }

    // 회피가 다시 걸렸다. 걸어둔 복귀 목표점은 의미가 없어졌으므로 놓는다.
    ret_active_ = false;

    // 정적장애물 미션에서만 예외 처리(감속 + 횡가속 완화). 좌표로 판정한다.
    // sp 가 비어 있는데 merge_active 라면(반응형 회피 없이 선제 합류만 도는
    // 경우) mission 게이트/speed-limit 로직과는 무관하므로 false 로 둔다.
    const bool mission = sp.valid && isMissionObstacle(trigger_obs);
    last_mission_ = mission;   // 복귀 예산을 정할 때 쓴다

    // generateCandidates 는 "장애물이 막은 구간(sp)" 을 기준으로 기동 위치를
    // 잡는다. 반응형 회피가 없고 선제 합류만 활성화된 틱에는 콘 구간 대신
    // lane_merge 구간을 그 자리에 넣는다 - 같은 커브 생성/속도예산 로직을
    // 그대로 재사용한다.
    // merge 활성 중이면 merge_sp(다차로 전이에 맞게 넉넉히 잡은 구간)를 쓴다 -
    // sp(콘 하나 기준의 좁은 구간)를 쓰면 전이곡선이 눌려 짜인다(2026-09-24
    // 확인, 골뱅이 경로 원인 후보 중 하나).
    const Span& gen_sp = merge_active ? merge_sp : sp;
    // lane_merge 동적 슬롯(LANE_OFFSET 마지막 원소)을 이번 틱 목표 오프셋으로 채운다.
    // merge 가 안 켜졌을 땐 기본값(3*LANE_WIDTH)으로 되돌려 둔다.
    LANE_OFFSET[LANE_OFFSET.size() - 2] = merge_active ? merge_hold_offset : 3.0 * LANE_WIDTH;
    LANE_OFFSET[LANE_OFFSET.size() - 1] = merge_active ? merge_move_offset : 3.0 * LANE_WIDTH;
    merge_immediate_ = merge_active;
    std::vector<nav_msgs::Path> cands = generateCandidates(cum, gen_sp, mission);
    if (cands.empty()) {
      pub_path_.publish(local_path_);
      publishAvoidLimit(merge_deadline_limit);
      clearCandidates();
      return;
    }

    // 후보 충돌 검사에는 보행자도 포함한다. 이미 회피 중이라면 보행자를 뚫고
    // 가는 후보를 고르면 안 된다.
    std::vector<planning::PlanningObject> obs = gatherObjects(true);
    // 합류 중 후보 충돌 검사(selectLane)가 쓰는 타 차량 속도를 yieldPlan 과 같은 필터링 속도로 맞춘다 (2026-10-29).
    // 예전에는 인지가 보고한 속도(1~73km/h 로 뒤집힌다)를 그대로 써서, 양보 계획이 "가도 된다"고 해도 같은 차의 예측 위치가 틱마다
    // 흔들려 이동 후보가 막히고 유지로 되돌아갔다(tangent_1940: yield wait=0 인데 "move 3.34m blocked" 로 4->3 에 4.5초).
    if (merge_active && use_npc_filter_ && merge_filtered_speed_) {
      for (auto& o : obs) {
        if (o.semantic_type != planning::SemanticType::Vehicle) continue;
        const auto it = npc_est_.find(o.id);
        if (it == npc_est_.end()) continue;
        if (it->second.reliable)       { o.vx = it->second.vx;  o.vy = it->second.vy; }
        else if (it->second.has_rough) { o.vx = it->second.rvx; o.vy = it->second.rvy; }
      }
    }
    if (use_mem) applyAvoidMemory(obs);
    std::vector<bool> blocked;
    int best = selectLane(cands, obs, blocked);

    // 회피 시작: 기억이 비어 있는 상태에서 중앙이 막혀 옆 후보가 골라졌으면, 중앙을 처음 막은 물체 하나만 기억한다.
    // 회피 중(기억 있음)에는 새 물체를 받지 않는다.
    if (use_mem && !merge_active && avoid_mem_.empty() && blocked[0] && best > 0 && !blocked[best]) {
      const double v_ego = std::hypot(ego_.velocity.x, ego_.velocity.y) / 3.6;
      const int first = firstBlockingIndex(cands[0], obs, v_ego);
      if (first >= 0 && obs[first].semantic_type != planning::SemanticType::Pedestrian) {
        avoid_mem_.push_back({obs[first], ros::Time::now().toSec()});
        ROS_INFO_THROTTLE(1.0, "[lattice] avoid memory: holding the object that blocked the center (%.1fx%.1f m at %.0f,%.0f)",
                          obs[first].length, obs[first].width, obs[first].x, obs[first].y);
      }
    }

    // 번복 금지: 회피 대상이 아직 남아 있는 동안(기억 있음) 옆으로 정한 후보를 중앙(0)으로 되돌리지 않는다.
    if (use_mem && !merge_active && !avoid_mem_.empty()) {
      if (best == 0 && blocked[0] && commit_idx_ > 0 && commit_idx_ < static_cast<int>(cands.size())
          && (cand_allowed_.empty() || cand_allowed_[commit_idx_])) {
        ROS_WARN_THROTTLE(1.0, "[lattice] avoid commit: keeping offset %.2f m (center is blocked by an obstacle still beside us)",
                          LANE_OFFSET[commit_idx_]);
        best = commit_idx_;
      }
      if (best > 0 && best <= 5 && !blocked[best]) commit_idx_ = best;
    } else {
      commit_idx_ = -1;
    }

    // lane_merge: 이동 슬롯(마지막) -> 유지 슬롯(그 앞) 순서로, "충돌 없이 실제로 존재"하는
    // 첫 후보를 고른다. BASE_WEIGHT 가 1000 이라 selectLane 스스로는 절대 안 고르므로 여기서
    // 명시적으로 override 하는 게 유일한 선택 경로다. 충돌판정(blocked[])은 그대로 존중한다
    // (안전망 유지 - 실제 NPC/장애물에 걸리면 안 쓴다). 둘 다 막히면 selectLane 결과를
    // 그대로 두고(ACC 가 감속) 아래 진단 로그를 남긴다.
    if (merge_active) {
      const std::size_t n_off = LANE_OFFSET.size();
      auto usable = [&](std::size_t slot) {
        const bool is_blocked = (slot < blocked.size() && blocked[slot]);
        const bool is_allowed = cand_allowed_.empty() ||
            (slot < cand_allowed_.size() && cand_allowed_[slot]);
        return !is_blocked && is_allowed;
      };
      if (merge_want_move && usable(n_off - 1)) {
        best = static_cast<int>(n_off - 1);
        // 옆 차로로 갈 수 있다 -> 마감 속도 상한은 풀고 그대로 가속해 들어간다. 상한은
        // "못 들어가는 동안 차로 끝에서 서기 위한" 것이다. 남은 거리가 짧다고 들어갈 수 있는데도
        // 속도를 묶으면 차로 끝에서 핸들만 돌리고 못 움직인다(2026-10-01 실측).
        merge_deadline_limit = merge_yield_limit;   // 비상 제동 상한은 풀고, 보내기 위한 속도만 남긴다
      } else if (usable(n_off - 2)) {
        best = static_cast<int>(n_off - 2);
        if (merge_want_move)
          ROS_WARN_THROTTLE(1.0,
              "[lattice] lane_merge move %.2fm blocked - holding current lane %.2fm",
              merge_move_offset, merge_hold_offset);
      } else {
        ROS_WARN_THROTTLE(1.0,
            "[lattice] lane_merge hold %.2fm AND move %.2fm both blocked",
            merge_hold_offset, merge_move_offset);
      }
    }

    // 고른 경로가 예산을 넘게 꺾어야 하면 "제때 못 피한다" 는 뜻이다. 차가 명령을
    // 못 따라가 실제 여유가 계산보다 줄어든다.
    const double chosen_limit = (merge_active && best + 2 >= static_cast<int>(LANE_OFFSET.size()))
        ? merge_lat_accel_ : cand_accel_limit_;
    if (best < static_cast<int>(cand_accel_.size()) && cand_accel_[best] > chosen_limit)
      ROS_WARN_THROTTLE(1.0,
          "[lattice] chosen offset needs %.2f m/s^2 (limit %.2f) - too late to avoid smoothly",
          cand_accel_[best], chosen_limit);

    // 종방향 요청: 이 회피를 정해진 구간 안에서 끝내려면 얼마나 느려야 하는가.
    //
    // 미션 구간에서만 낸다. 고주로 등에서 같은 처리를 하면 고속 주행 중에 24km/h
    // 상한이 걸려 훨씬 위험하다.
    // 터널(GPS 음영) 안 회피 감속 (2026-10-24). 고른 후보가 요구하는 횡가속이 예산을 넘으면("too late") 예산 안으로
    // 들어오는 속도까지 낮추라고 요청한다. 횡가속 ~ v^2 이라 v_cap = v_now * sqrt(예산 / 요구). 미션 장애물과 고속도로 안
    // (lane_merge 는 merge_deadline_limit 이 따로 있다)에는 걸지 않는다. 터널은 일반 도로라서 정지 후 회피까지 허용한다.
    // 속도가 줄면 요구 횡가속도 같이 줄어 같은 값으로 수렴하므로(떨림 없음) 히스테리시스는 두지 않는다.
    // (lane_fusion_1024_2206.bag: 터널 장애물에 대해 354초부터 "too late" 인데 속도는 358초까지 58km/h 그대로)
    double tunnel_limit = behavior::kNoLimit;
    if (tunnel_avoid_cap_ && in_shadow_ && !mission && !merge_active
        && best < static_cast<int>(cand_accel_.size()) && cand_accel_[best] > chosen_limit) {
      const double v_now = std::hypot(ego_.velocity.x, ego_.velocity.y) / 3.6;
      tunnel_limit = std::max(tunnel_avoid_min_kph_ / 3.6,
                              v_now * std::sqrt(chosen_limit / cand_accel_[best]));
      ROS_WARN_THROTTLE(1.0, "[lattice] tunnel avoid cap %.1f km/h (now %.1f km/h, needs %.2f m/s^2 > %.2f)",
                        tunnel_limit * 3.6, v_now * 3.6, cand_accel_[best], chosen_limit);
    }
    tunnel_limit = holdTunnelCap(tunnel_limit);
    publishAvoidLimit(std::min({
        mission ? missionSpeedLimit(sp, LANE_OFFSET[best]) : behavior::kNoLimit,
        merge_deadline_limit, tunnel_limit}));

    pub_path_.publish(cands[best]);          // 선택 경로 -> 제어
    publishCandidates(cands, best, blocked); // 후보 전체 -> RViz
  }
};

int main(int argc, char** argv)
{
  ros::init(argc, argv, "lattice_planner");
  LatticePlanner lp;
  ros::spin();
  return 0;
}
