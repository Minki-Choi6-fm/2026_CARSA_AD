// frenet_planner : Frenet 비용 기반 횡 궤적 계획 노드 (lattice_planner 와 나란히 두고 비교하는 용도).
//
// 입력은 lattice_planner 와 같다: /local_path, /odom, /ego_status, /Object_topic.
// 출력은 기본이 /frenet_path 이고 제어(vehicle_control)는 계속 /lattice_path 를 쓴다 = "그림자 모드".
// 안전하게 두 계획을 같은 장면에서 비교할 수 있다. 믿을 만해지면 output_topic 을 바꿔 쓴다.
//
// 이 노드는 lattice_planner 의 다음 기능을 아직 안 한다 (1차 범위: 일반 도로 장애물 회피):
//   고속도로 lane_merge, 정적장애물 미션(정지선 게이트/감속), /speed_limit/avoid 발행.
//
// 알고리즘 설명과 이유는 include/planning/frenet_core.hpp 머리말을 본다.
#include <ros/ros.h>
#include <ros/package.h>
#include <nav_msgs/Path.h>
#include <nav_msgs/Odometry.h>
#include <geometry_msgs/PoseStamped.h>
#include <std_msgs/Float64.h>
#include <morai_msgs/EgoVehicleStatus.h>
#include <morai_msgs/ObjectStatusList.h>
#include <visualization_msgs/MarkerArray.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <string>
#include <vector>

#include "planning/frenet_core.hpp"
#include "planning/road_core.hpp"
#include "object_adapter.hpp"

class FrenetPlanner {
 public:
  FrenetPlanner() {
    ros::NodeHandle nh;
    ros::NodeHandle pnh("~");

    frenet::Params& p = planner_.params();
    pnh.param("clear_hard", p.clear_hard, p.clear_hard);
    pnh.param("clear_soft", p.clear_soft, p.clear_soft);
    pnh.param("w_dev", p.w_dev, p.w_dev);
    pnh.param("w_end", p.w_end, p.w_end);
    pnh.param("w_lane", p.w_lane, p.w_lane);
    pnh.param("d_free", p.d_free, p.d_free);
    pnh.param("w_acc", p.w_acc, p.w_acc);
    pnh.param("w_obs", p.w_obs, p.w_obs);
    pnh.param("obs_others", p.obs_others, p.obs_others);
    pnh.param("w_prev", p.w_prev, p.w_prev);
    pnh.param("a_lat_max", p.a_lat_max, p.a_lat_max);
    pnh.param("nudge_max", p.nudge_max, p.nudge_max);
    pnh.param("direct_ref_d", direct_ref_d_, 0.8);
    p.fallback_hold = true;   // 리플레이 비교(2026-10-02): 전부 충돌이면 횡위치 유지가 조금 낫다
    pnh.param("fallback_hold", p.fallback_hold, p.fallback_hold);
    // 정적장애물 미션 (lattice_planner 와 같은 좌표/값. 좌표는 대회 시나리오 고정값이라 파라미터로 둔다)
    // 기본 꺼짐 (2026-10-02): 프레넷의 미션 처리는 실제 크기 기준 여유 + 정지선 게이트 + 짧은 span 때문에 후보가
    // 매 틱 사라져 불안정했다. 미션 구간은 path_mux 가 기존 lattice 로 넘긴다(lattice_zone_r).
    pnh.param("mission", mission_on_, false);
    pnh.param("mission_obs_x", m_obs_x_, -60.610);
    pnh.param("mission_obs_y", m_obs_y_, -142.178);
    pnh.param("mission_match_r", m_match_r_, 5.0);
    pnh.param("mission_stop_x", m_stop_x_, -59.833);
    pnh.param("mission_stop_y", m_stop_y_, -155.393);
    pnh.param("mission_span", m_span_, 13.0);
    pnh.param("mission_a_lat", m_a_lat_, 4.9);
    pnh.param("mission_brake", m_brake_, 2.0);
    pnh.param("mission_gate_tol", m_gate_tol_, 1.15);
    pnh.param("mission_offset", m_offset_, 3.0);
    pnh.param("mission_pass_m", m_pass_m_, 6.0);
    // 장애물을 지난 뒤: 유지 거리, 복귀 길이(속도가 올라가도 완만하도록 길게), 복귀 중 속도 상한
    pnh.param("mission_hold_after", m_hold_after_, 3.0);
    // 복귀 길이: 최소값. 실제 길이는 그 시점 속도에서 횡가속이 mission_return_accel 을 넘지 않는 최소 길이로 자동 계산한다.
    pnh.param("mission_return_len", m_return_len_, 8.0);
    pnh.param("mission_return_accel", m_return_accel_, 7.0);
    // 복귀 중 속도 상한: 0 이면 없음(기본). 양수면 그 km/h 로 누른다.
    double rs = 0.0;
    pnh.param("mission_return_speed_kph", rs, 0.0);
    m_return_speed_ = (rs > 0.0) ? rs / 3.6 : 1e6;
    pnh.param("mission_clear", m_clear_, 1.6);
    pnh.param("mission_margin", m_margin_, 0.7);
    pnh.param("mission_scripted", m_scripted_, true);
    // 인지는 이 물체를 실제보다 작게(얇게) 본다. 실제 크기(시나리오): 3.0 x 2.0 m, 경로 방향에서 6.7도 기울어 있다.
    pnh.param("mission_len", m_len_, 3.0);
    pnh.param("mission_wid", m_wid_, 2.0);
    pnh.param("mission_yaw_deg", m_yaw_deg_, 6.7);
    pnh.param("use_road_edges", use_road_edges_, true);
    pnh.param("memory", mem_on_, true);
    pnh.param("memory_hold_s", mem_hold_s_, 5.0);
    pnh.param("memory_pass_m", mem_pass_m_, 4.0);
    pnh.param("memory_confirm_s", mem_confirm_s_, 2.0);
    pnh.param("memory_confirm_n", mem_confirm_n_, 40);
    pnh.param("shadow_log", shadow_log_on_, true);

    std::string out_topic;
    pnh.param<std::string>("output_topic", out_topic, "/frenet_path");

    const char* home = std::getenv("HOME");
    pnh.param<std::string>("shadow_log_path", shadow_log_path_,
                           std::string(home ? home : ".") + "/catkin_ws/logs/frenet_shadow.csv");

    std::string lane_csv;
    pnh.param<std::string>("lane_table", lane_csv,
                           ros::package::getPath("autonomous_driving") + "/map/lane_table.csv");
    if (use_road_edges_) {
      if (lane_table_.load(lane_csv))
        ROS_INFO("[frenet] lane_table %zu points (%s)", lane_table_.size(), lane_csv.c_str());
      else
        ROS_WARN("[frenet] cannot read lane_table (%s) - road edges OFF", lane_csv.c_str());
    }

    sub_path_ = nh.subscribe("/local_path", 1, &FrenetPlanner::pathCb, this);
    sub_odom_ = nh.subscribe("/odom", 1, &FrenetPlanner::odomCb, this);
    sub_ego_  = nh.subscribe("/ego_status", 1, &FrenetPlanner::egoCb, this);
    sub_obj_  = nh.subscribe("/Object_topic", 1, &FrenetPlanner::objCb, this);
    sub_lat_  = nh.subscribe("/lattice_path", 1, &FrenetPlanner::latticeCb, this);
    pub_path_ = nh.advertise<nav_msgs::Path>(out_topic, 1);
    pub_cand_ = nh.advertise<visualization_msgs::MarkerArray>("/frenet_candidates", 1);
    // 미션 감속 상한. 이 노드는 /speed_limit/avoid 를 직접 쓰지 않는다(lattice 와 같은 토픽에 둘이 내면 서로 덮어쓴다).
    // path_mux 가 lattice 쪽(/speed_limit/avoid_old)과 min 으로 합쳐 /speed_limit/avoid 로 낸다.
    pub_avoid_ = nh.advertise<std_msgs::Float64>("/speed_limit/avoid_frenet", 1);
    timer_ = nh.createTimer(ros::Duration(1.0 / 30.0), &FrenetPlanner::run, this);
    ROS_INFO("[frenet_planner] started -> %s (shadow log %s)", out_topic.c_str(),
             shadow_log_on_ ? shadow_log_path_.c_str() : "off");
  }

 private:
  void pathCb(const nav_msgs::Path::ConstPtr& m) { local_path_ = *m; has_path_ = true; }
  void odomCb(const nav_msgs::Odometry::ConstPtr& m) { odom_ = *m; has_odom_ = true; }
  void egoCb(const morai_msgs::EgoVehicleStatus::ConstPtr& m) { ego_ = *m; has_ego_ = true; }
  void objCb(const morai_msgs::ObjectStatusList::ConstPtr& m) { objs_ = *m; has_obj_ = true; }
  void latticeCb(const nav_msgs::Path::ConstPtr& m) { lattice_path_ = *m; has_lattice_ = true; }

  // /local_path -> 기준경로. 도로 가장자리/한계는 지도(lane_table)에서 5점마다 조회해 사이를 채운다.
  frenet::RefPath buildRef() const {
    frenet::RefPath r;
    for (const auto& ps : local_path_.poses)
      r.pts.push_back({ps.pose.position.x, ps.pose.position.y});
    r.build();
    if (!use_road_edges_ || !lane_table_.loaded() || !r.valid()) return r;

    const std::size_t n = r.size();
    r.road_left.assign(n, 1e9);
    r.road_right.assign(n, 1e9);
    r.max_left.assign(n, 2.0);     // 지도에 없으면 nudge 까지만
    r.max_right.assign(n, 2.0);
    const double kLane = 3.51;
    std::size_t last = road::kNoIndex;
    for (std::size_t i = 0; i < n; i += 5) {
      const std::size_t k = lane_table_.nearestIndex(r.pts[i].x, r.pts[i].y);
      if (k == road::kNoIndex) continue;
      const road::LaneInfo& li = lane_table_.at(k);
      const double hw = 0.5 * (li.road_width > 0.5 ? li.road_width : 3.5);
      const double rl = hw + (li.left_ok ? kLane : 0.0);
      const double rr = hw + (li.right_ok ? kLane : 0.0);
      for (std::size_t j = i; j < std::min(n, i + 5); ++j) {
        r.road_left[j]  = rl;
        r.road_right[j] = rr;
        r.max_left[j]   = li.left_ok  ? kLane : li.left_nudge;
        r.max_right[j]  = li.right_ok ? kLane : li.right_nudge;
      }
      last = k;
    }
    (void)last;
    return r;
  }

  // 보행자는 "피하는" 대상이 아니라 "서는" 대상이다 (lattice_planner 와 같은 설계 - 옆으로 꺾으면 사람이
  // 뛰어든 쪽으로 들어갈 수 있다. 정지는 pedestrian_limit/ACC 몫). 그래서 기준경로 위 통로 안의 보행자는
  // 회피 비용에서 뺀다. 이미 옆으로 나가 있으면(|d|>1.0) 사람을 뚫는 후보를 고르면 안 되므로 넣는다.
  std::vector<frenet::Obstacle> buildObstacles(const frenet::RefPath& ref, const frenet::Ego& e) const {
    std::vector<frenet::Obstacle> out;
    const auto objs = planning::fromObjectStatusList(objs_, true);
    for (const auto& o : objs) {
      frenet::Obstacle f;
      f.id = o.id;
      f.x = o.x; f.y = o.y; f.yaw = o.yaw;
      f.length = o.length; f.width = o.width; f.radius = o.radius;
      f.vx = o.vx; f.vy = o.vy;
      f.moving = (o.semantic_type == planning::SemanticType::Vehicle) && std::hypot(o.vx, o.vy) >= 1.0;
      if (o.semantic_type == planning::SemanticType::Pedestrian && std::fabs(e.d) <= 1.0) {
        const frenet::Projection pp = frenet::project(ref, o.x, o.y);
        if (pp.valid && std::fabs(pp.d) <= planner_.params().clear_soft + 1.0) continue;   // 서는 대상
      }
      out.push_back(f);
    }
    return out;
  }

  // 정적 물체 기억.
  //
  // 왜: 장애물은 가까이 다가갈수록 라이다에서 사라진다(리플레이: 미션 장애물이 3~9m 앞에서 목록에서 빠져
  // 계획이 장애물 바로 옆에서 중앙으로 복귀했다). 그러면 비켜가던 차가 도로 중앙으로 되돌아 박는다.
  // 경로에 영향을 줄 만큼 가까웠던 정적 물체(움직이지 않는 것)를 기억해 두었다가, 지나칠 때까지
  // (자차가 그 앞을 mem_pass_m_ 넘길 때까지) 또는 mem_hold_s_ 초 동안 계속 장애물로 취급한다.
  // 새로 보이는 물체와는 위치(1.2m 안)로 같은 것인지 맞춘다 - 이 코스는 id 가 전부 0 이라 추적이 안 된다.
  // 경로에 영향 없는 물체(도로 밖, 멀리 있는 것)는 기억하지 않는다.
  void applyMemory(const frenet::RefPath& ref, const frenet::Ego& e, std::vector<frenet::Obstacle>& obs) {
    const double now = ros::Time::now().toSec();
    const double soft = planner_.params().clear_soft;
    // 1) 이번 틱에 보이는 정적 물체 중 경로에 영향 줄 만한 것을 기억에 올린다/갱신한다.
    std::vector<bool> matched(mem_.size(), false);
    for (const auto& o : obs) {
      if (o.moving) continue;
      const frenet::Projection pr = frenet::project(ref, o.x, o.y);
      if (!pr.valid) continue;
      const double h = frenet::lateralHalfExtent(o, pr.yaw);
      const double ahead = pr.s - e.s;
      if (ahead < 0.0 || ahead > 40.0) continue;
      if (std::fabs(pr.d) - h > soft + 0.5) continue;
      // 도로 밖이면 기억하지 않는다 (가드레일 등)
      if (!ref.road_left.empty() && pr.idx < ref.road_left.size() && pr.idx < ref.road_right.size()) {
        if ((pr.d - h) > ref.road_left[pr.idx] + planner_.params().road_margin ||
            (pr.d + h) < -(ref.road_right[pr.idx] + planner_.params().road_margin)) continue;
      }
      bool found = false;
      for (std::size_t k = 0; k < mem_.size(); ++k) {
        if (std::hypot(mem_[k].o.x - o.x, mem_[k].o.y - o.y) < 1.2) {
          mem_[k].o = o; mem_[k].t = now; ++mem_[k].n; matched[k] = true; found = true; break;
        }
      }
      if (!found) { mem_.push_back({o, now, now, 1}); matched.push_back(true); }
    }
    // 2) 기억 중 이번에 안 보이는 것은 아직 지나치기 전이면 장애물 목록에 되살린다. 지났거나 오래되면 버린다.
    std::vector<Mem> keep;
    for (std::size_t k = 0; k < mem_.size(); ++k) {
      const frenet::Projection pr = frenet::project(ref, mem_[k].o.x, mem_[k].o.y);
      const bool passed = !pr.valid || (pr.s < e.s - mem_pass_m_);
      const bool old = (now - mem_[k].t) > mem_hold_s_;
      if (passed || old) continue;
      keep.push_back(mem_[k]);
      // 꾸준히 보인 물체만 되살린다: 잠깐 보이다 사라진 것(오검출/가장자리 조각)은 기억해도 되살리지 않는다.
      const bool confirmed = (mem_[k].t - mem_[k].t0) >= mem_confirm_s_ && mem_[k].n >= mem_confirm_n_;
      if (confirmed && !(k < matched.size() && matched[k])) { obs.push_back(mem_[k].o); ++n_mem_used_; }
    }
    mem_ = keep;
  }

  // ---- 정적장애물 미션 ----
  //
  // lattice_planner 의 같은 미션 처리를 이쪽 구조로 다시 만든 것이다(lattice 는 그대로 있다).
  //   - 장애물이 보이면(좌표 5m 안의 정적 물체) 미션이 켜지고, 지나칠 때까지 유지한다(latch).
  //     가까이 다가가면 인지가 물체를 잃어도 마지막으로 본 물체를 그 자리에 계속 둔다.
  //   - 정지선을 넘기 전에는 옆으로 안 나간다(게이트). 정지선 도착 속도 계획을 못 지키고 있으면
  //     게이트를 놓고 일찍 나간다(lattice 와 같은 정책).
  //   - span 안에 끝내도록 감속 상한을 낸다(/speed_limit/avoid_frenet).
  double missionLimit(double obs_rel) const {
    const double v_avoid = std::sqrt(m_a_lat_ * m_span_ * m_span_ / (6.0 * m_offset_));
    const double d = std::max(0.0, obs_rel - m_span_);
    return std::sqrt(v_avoid * v_avoid + 2.0 * m_brake_ * d);
  }

  // obs 에 필요하면 미션 장애물을 되살려 넣고, 미션 입력(m)과 이번 틱 속도 상한(limit)을 채운다.
  bool updateMission(const frenet::RefPath& ref, const frenet::Ego& e,
                     std::vector<frenet::Obstacle>& obs, frenet::Mission& m, double& limit,
                     frenet::MissionPlan& mp) {
    limit = 1e6;
    if (!mission_on_) return false;
    const frenet::Projection po = frenet::project(ref, m_obs_x_, m_obs_y_);
    // 장애물까지 앞으로 남은 거리. 차가 지나가면 장애물이 기준경로(차 근처부터 시작하는 짧은 창) 밖으로 나가서
    // 투영이 시작점에 붙어 버리므로(= 거리가 0 근처로 고정, 횡거리는 커짐), 뒤에 있을 때는 차 방향 기준
    // 좌표 차이로 잰다. 그래야 복귀가 끝날 때까지 정해진 기동을 이어갈 수 있다.
    const double ex = odom_.pose.pose.position.x, ey = odom_.pose.pose.position.y;
    const frenet::Projection pe = frenet::project(ref, ex, ey);
    const double ego_yaw_ref = pe.valid ? pe.yaw : 0.0;
    const double rel_dot = (m_obs_x_ - ex) * std::cos(ego_yaw_ref) + (m_obs_y_ - ey) * std::sin(ego_yaw_ref);
    const bool ahead = po.valid && (po.s - e.s) > 0.5;
    const double obs_rel = ahead ? (po.s - e.s) : rel_dot;
    const double half_len_ = 0.5 * std::max(m_len_, m_wid_);
    const double pass_total = half_len_ + m_hold_after_ + std::max(m_ret_len_eff_, std::max(m_return_len_, 40.0)) + 2.0;   // 이만큼 지나면 복귀가 끝났다

    // 미션 장애물은 위치가 고정된 시나리오 물체다. 인지 박스는 프레임마다 위치/크기가 흔들려서 목표가
    // 오락가락했으므로(리플레이: -1.0 <-> 0 <-> -1.5), 미션이 켜진 동안은 인지 박스를 전부 빼고
    // "좌표 고정 + 관측된 최대 크기" 의 물체 하나로 바꾼다. 안 보이는 순간에도 그대로 남는다.
    bool seen = false;
    for (const auto& o : obs)
      if (!o.moving && std::hypot(o.x - m_obs_x_, o.y - m_obs_y_) < m_match_r_) {
        seen = true;
        if (!m_latched_ || m_canon_.length <= 0.0) m_canon_ = o;
        m_canon_.length = std::max(m_canon_.length, std::min(o.length, 4.0));
        m_canon_.width  = std::max(m_canon_.width,  std::min(o.width, 2.5));
        m_canon_.yaw = o.yaw;
      }
    if (seen) m_latched_ = true;
    // 지나쳤으면 놓는다
    if (m_latched_ && obs_rel < -pass_total) { m_latched_ = false; m_canon_ = frenet::Obstacle(); m_target_valid_ = false; m_ret_len_eff_ = 0.0; }
    if (!m_latched_) return false;
    if (ahead && std::fabs(po.d) > 4.0) return false;   // 장애물이 우리 경로 위가 아니다

    // 인지 박스 제거 후 고정 물체 하나를 넣는다
    obs.erase(std::remove_if(obs.begin(), obs.end(), [&](const frenet::Obstacle& o) {
      return !o.moving && std::hypot(o.x - m_obs_x_, o.y - m_obs_y_) < m_match_r_; }), obs.end());
    frenet::Obstacle fixed = m_canon_;
    fixed.x = m_obs_x_; fixed.y = m_obs_y_;
    // 알려진 실제 크기 이상으로 둔다 (인지 박스는 작게 나온다)
    fixed.length = std::max(fixed.length, m_len_);
    fixed.width  = std::max(fixed.width,  m_wid_);
    fixed.yaw = ego_yaw_ref + m_yaw_deg_ * M_PI / 180.0;
    obs.push_back(fixed);

    // 정해진 기동(MissionPlan): 장애물/정지선의 s 로 d(s) 가 정해진다.
    {
      const double h = frenet::lateralHalfExtent(fixed, ego_yaw_ref);
      mp.s_ego = e.s; mp.d_ego = e.d; mp.v = e.v;
      mp.s_obs = e.s + obs_rel;
      mp.obs_half_len = half_len_;
      // 비켜 갈 오프셋은 장애물이 앞에 보일 때 정해 두고(뒤로 지나가면 기준경로에 투영이 안 되므로) 그대로 쓴다.
      if (ahead) { m_target_ = std::max(po.d - (h + 0.95 + m_margin_), -3.51); m_target_valid_ = true; }
      mp.target = m_target_valid_ ? m_target_ : -2.8;
      mp.a_lat = m_a_lat_;
      mp.hold_after = m_hold_after_;
      // 복귀 길이: 복귀가 시작되기 전까지는 매 틱 현재 속도로 다시 구하고(장애물 직후 +1.5m/s 가속 가정),
      // 복귀가 시작되면(장애물 앞면 + hold_after 를 지나면) 그 값으로 고정한다 - 도중에 바뀌면 곡선이 틱마다 달라진다.
      // 길이 = 횡이동 5차 곡선의 최대 횡가속 5.77*D*v^2/L^2 이 mission_return_accel 이하가 되는 최소값.
      if (-obs_rel < half_len_ + m_hold_after_ || m_ret_len_eff_ <= 0.0) {
        const double v_est = e.v + 1.5;
        m_ret_len_eff_ = std::max(m_return_len_, v_est * std::sqrt(5.7735 * std::fabs(mp.target) / m_return_accel_));
      }
      mp.return_len = m_ret_len_eff_;
      const frenet::Projection pg = frenet::project(ref, m_stop_x_, m_stop_y_);
      mp.s_gate = (ahead && pg.valid && std::fabs(pg.d) < 3.0) ? pg.s : -1.0;
    }

    m.active = true;
    m.a_lat = m_a_lat_;
    m.clear_hard = m_clear_;
    m.obs_rel = obs_rel;

    // 정지선 게이트
    const frenet::Projection ps = frenet::project(ref, m_stop_x_, m_stop_y_);
    double stop_rel = (ps.valid && std::fabs(ps.d) < 3.0) ? ps.s - e.s : -1.0;
    if (stop_rel > 0.3) {
      const double v_allow = missionLimit(obs_rel);
      const double span = obs_rel - m.finish_margin - stop_rel;
      if (span > 1.0 && e.v <= v_allow * m_gate_tol_) m.gate_rel = stop_rel;
      else ROS_WARN_THROTTLE(1.0, "[frenet] stopline gate released: v=%.1f > allow %.1f km/h (span %.1fm)",
                             e.v * 3.6, v_allow * 3.6, span);
    }
    // 지나간 뒤 복귀하는 동안은 속도를 올리지 않는다(올라가면 같은 복귀가 횡가속을 더 요구한다).
    limit = (obs_rel > 0.0) ? missionLimit(obs_rel) : m_return_speed_;
    return true;
  }

  void run(const ros::TimerEvent&) {
    if (!(has_path_ && has_odom_ && has_ego_ && has_obj_)) return;
    frenet::RefPath ref = buildRef();
    if (!ref.valid()) return;
    const frenet::Projection pr = frenet::project(ref, odom_.pose.pose.position.x, odom_.pose.pose.position.y);
    if (!pr.valid) return;

    frenet::Ego e;
    e.s = pr.s; e.d = pr.d;
    e.v = std::hypot(ego_.velocity.x, ego_.velocity.y) / 3.6;   // /ego_status 는 km/h

    std::vector<frenet::Obstacle> obs = buildObstacles(ref, e);
    if (mem_on_) applyMemory(ref, e, obs);
    frenet::Mission mis;
    double avoid_limit = 1e6;
    frenet::MissionPlan mp;
    const bool mis_on = updateMission(ref, e, obs, mis, avoid_limit, mp);
    {
      // 감속 상한은 정해진 기동 중에도 나가야 한다(미션 접근 감속, 지난 뒤 복귀 중 속도 상한).
      std_msgs::Float64 lm; lm.data = avoid_limit;
      pub_avoid_.publish(lm);
    }
    if (mis_on && m_scripted_) {
      // 미션: 비용 탐색을 건너뛰고 도로 위 절대 위치로 정해진 기동을 낸다.
      const auto pts = frenet::missionPath(ref, mp);
      if (pts.size() > 2) {
        nav_msgs::Path out;
        out.header.frame_id = "map";
        out.header.stamp = ros::Time::now();
        for (std::size_t i = 0; i < pts.size(); ++i) {
          geometry_msgs::PoseStamped ps;
          ps.header = out.header;
          ps.pose.position.x = pts[i].x; ps.pose.position.y = pts[i].y;
          const std::size_t j = std::min(i + 1, pts.size() - 1), k = (i + 1 < pts.size()) ? i : (i > 0 ? i - 1 : 0);
          const double yaw = std::atan2(pts[j].y - pts[k].y, pts[j].x - pts[k].x);
          ps.pose.orientation.z = std::sin(0.5 * yaw); ps.pose.orientation.w = std::cos(0.5 * yaw);
          out.poses.push_back(ps);
        }
        pub_path_.publish(out);
        has_prev_ = false; commit_valid_ = false;
        ROS_INFO_THROTTLE(1.0, "[frenet] mission scripted: target %.2f gate_rel %.1f obs_rel %.1f v %.0f km/h",
                          mp.target, mp.s_gate - e.s, mp.s_obs - e.s, e.v * 3.6);
        return;
      }
    }
    if (mis_on && !ref.max_left.empty()) {
      // 미션 구간은 교차로 안이라 지도에 옆 차로가 없다. 장애물 주변까지는 오른쪽으로 크게 비킬 수 있게 연다.
      for (std::size_t i = 0; i < ref.size(); ++i) {
        if (ref.s[i] > e.s + mis.obs_rel + 10.0) break;
        ref.max_right[i] = std::max(ref.max_right[i], mis.max_offset);
        ref.max_left[i]  = std::max(ref.max_left[i],  mis.max_offset);
        if (i < ref.road_right.size()) { ref.road_right[i] = std::max(ref.road_right[i], mis.max_offset + 1.0); ref.road_left[i] = std::max(ref.road_left[i], mis.max_offset + 1.0); }
      }
    }
    // 직전 기동의 끝점(도로 위 고정 지점)을 이번 기준경로에 다시 투영해 남은 거리를 구한다.
    frenet::Commit commit;
    if (commit_valid_) {
      const frenet::Projection pe = frenet::project(ref, commit_x_, commit_y_);
      if (pe.valid && pe.s - e.s > 1.0) { commit.valid = true; commit.target = commit_target_; commit.end_rel = pe.s - e.s; }
      else commit_valid_ = false;
    }
    const frenet::Result res = planner_.plan(ref, e, obs, has_prev_, prev_target_, mis_on ? &mis : nullptr, &commit);

    if (res.best < 0) return;
    const frenet::Candidate& best = res.cands[res.best];
    prev_target_ = best.target;
    has_prev_ = true;
    // 아직 목표 오프셋에 안 닿은 기동이면 끝점을 도로 위 한 지점으로 고정해 둔다.
    if (std::fabs(best.target - e.d) > 0.15) {
      const double s_end = e.s + best.start + best.length;
      std::size_t k = 0;
      while (k + 1 < ref.size() && ref.s[k] < s_end) ++k;
      commit_x_ = ref.pts[k].x; commit_y_ = ref.pts[k].y;
      commit_target_ = best.target; commit_valid_ = true;
    } else {
      commit_valid_ = false;
    }

    publishPath(ref, e, best);
    publishCandidates(ref, e, res);
    ++tick_;
    if (shadow_log_on_ && tick_ % 3 == 0) logShadow(ref, e, res, best);

    if (res.all_blocked)
      ROS_WARN_THROTTLE(1.0, "[frenet] all candidates blocked (relevant=%d)", res.n_relevant);
  }

  void publishPath(const frenet::RefPath& ref, const frenet::Ego& e, const frenet::Candidate& c) {
    // 장애물이 없고(근접 벌점 없음) 목표가 중앙이며 차가 차선 안이면 기준경로(차선 중심선)를 그대로 낸다.
    // "지금 차 위치에서 출발해 부드럽게 복귀" 하는 경로를 내면 곡선에서 차가 밀릴 때 중심으로 끌어당기는 힘이
    // 약해서 차선을 계속 밟았다(실주행). 기존 lattice 도 회피가 없으면 기준경로를 그대로 냈다.
    std::vector<frenet::Vec2> pts;
    if (std::fabs(c.target) < 0.05 && std::fabs(e.d) <= direct_ref_d_ && c.c_obs < 0.05) {
      for (std::size_t i = 0; i < ref.size(); ++i)
        if (ref.s[i] >= e.s - 1e-6) pts.push_back(ref.pts[i]);
      if (pts.size() < 3) pts = planner_.pathFor(ref, e, c);
    } else {
      pts = planner_.pathFor(ref, e, c);
    }
    nav_msgs::Path out;
    out.header.frame_id = "map";
    out.header.stamp = ros::Time::now();
    for (std::size_t i = 0; i < pts.size(); ++i) {
      geometry_msgs::PoseStamped ps;
      ps.header = out.header;
      ps.pose.position.x = pts[i].x;
      ps.pose.position.y = pts[i].y;
      const std::size_t j = std::min(i + 1, pts.size() - 1), k = (i + 1 < pts.size()) ? i : (i > 0 ? i - 1 : 0);
      const double yaw = std::atan2(pts[j].y - pts[k].y, pts[j].x - pts[k].x);
      ps.pose.orientation.z = std::sin(0.5 * yaw);
      ps.pose.orientation.w = std::cos(0.5 * yaw);
      out.poses.push_back(ps);
    }
    pub_path_.publish(out);
  }

  // 목표 오프셋별로 가장 비용이 낮은 후보 하나씩 그린다. 초록=선택, 빨강=충돌, 회색=가능.
  void publishCandidates(const frenet::RefPath& ref, const frenet::Ego& e, const frenet::Result& res) {
    visualization_msgs::MarkerArray arr;
    visualization_msgs::Marker del; del.action = visualization_msgs::Marker::DELETEALL;
    arr.markers.push_back(del);
    std::vector<int> pick;   // 목표별 최소 비용 후보
    for (std::size_t i = 0; i < res.cands.size(); ++i) {
      bool found = false;
      for (int& q : pick) {
        if (std::fabs(res.cands[q].target - res.cands[i].target) < 1e-6) {
          if (res.cands[i].cost < res.cands[q].cost) q = static_cast<int>(i);
          found = true; break;
        }
      }
      if (!found) pick.push_back(static_cast<int>(i));
    }
    int id = 0;
    for (int ci : pick) {
      const frenet::Candidate& c = res.cands[ci];
      const bool is_best = (ci == res.best);
      visualization_msgs::Marker m;
      m.header.frame_id = "map"; m.header.stamp = ros::Time::now();
      m.ns = "frenet"; m.id = id++;
      m.type = visualization_msgs::Marker::LINE_STRIP;
      m.action = visualization_msgs::Marker::ADD;
      m.scale.x = is_best ? 0.3 : 0.08;
      m.color.a = 0.9;
      if (is_best)                         { m.color.r = 0.1; m.color.g = 1.0; m.color.b = 0.1; }
      else if (!c.allowed || !c.feasible)  { m.color.r = 1.0; m.color.g = 0.1; m.color.b = 0.1; }
      else                                 { m.color.r = 0.6; m.color.g = 0.6; m.color.b = 0.6; }
      const auto pts = planner_.pathFor(ref, e, c);
      for (std::size_t i = 0; i < pts.size(); i += 3) {
        geometry_msgs::Point g; g.x = pts[i].x; g.y = pts[i].y; g.z = 0.25;
        m.points.push_back(g);
      }
      arr.markers.push_back(m);
    }
    pub_cand_.publish(arr);
  }

  // /lattice_path 가 기준경로 위에서 s 지점에 갖는 횡오프셋 (없으면 NaN)
  double latticeOffsetAt(const frenet::RefPath& ref, double s_target) const {
    if (!has_lattice_ || lattice_path_.poses.size() < 2) return std::nan("");
    double best = std::nan(""), best_ds = 1e9;
    for (const auto& ps : lattice_path_.poses) {
      const frenet::Projection p = frenet::project(ref, ps.pose.position.x, ps.pose.position.y);
      if (!p.valid) continue;
      const double ds = std::fabs(p.s - s_target);
      if (ds < best_ds) { best_ds = ds; best = p.d; }
    }
    return best_ds < 3.0 ? best : std::nan("");
  }

  // 10Hz 로 한 줄: 두 계획이 같은 장면에서 어떻게 다른지, 얼마나 흔들리는지 나중에 비교한다.
  void logShadow(const frenet::RefPath& ref, const frenet::Ego& e, const frenet::Result& res,
                 const frenet::Candidate& best) {
    if (!shadow_log_.is_open()) {
      const bool fresh = !std::ifstream(shadow_log_path_).good();
      shadow_log_.open(shadow_log_path_, std::ios::app);
      if (!shadow_log_.is_open()) { shadow_log_on_ = false; return; }
      if (fresh)
        shadow_log_ << "t,x,y,v_kph,d_ego,f_target,f_cost,f_start,f_len,f_minclear,f_all_blocked,"
                       "n_relevant,n_offroad,f_d20,l_d20\n";
    }
    const double s20 = e.s + 20.0;
    const double f_d20 = frenet::lateralAt(best, e, s20);
    const double l_d20 = latticeOffsetAt(ref, s20);
    shadow_log_ << std::fixed << std::setprecision(3) << ros::Time::now().toSec() << ','
                << odom_.pose.pose.position.x << ',' << odom_.pose.pose.position.y << ','
                << e.v * 3.6 << ',' << e.d << ',' << best.target << ',' << best.cost << ','
                << best.start << ',' << best.length << ','
                << (std::isfinite(best.min_clear) ? best.min_clear : -1.0) << ','
                << (res.all_blocked ? 1 : 0) << ',' << res.n_relevant << ',' << res.n_ignored_offroad << ','
                << f_d20 << ',' << l_d20 << '\n';
    shadow_log_.flush();
  }

  ros::Subscriber sub_path_, sub_odom_, sub_ego_, sub_obj_, sub_lat_;
  ros::Publisher pub_path_, pub_cand_, pub_avoid_;
  ros::Timer timer_;
  nav_msgs::Path local_path_, lattice_path_;
  nav_msgs::Odometry odom_;
  morai_msgs::EgoVehicleStatus ego_;
  morai_msgs::ObjectStatusList objs_;
  bool has_path_ = false, has_odom_ = false, has_ego_ = false, has_obj_ = false, has_lattice_ = false;

  double direct_ref_d_ = 0.8;   // 목표가 중앙이고 차가 이 안(차선 안)이면 기준경로를 그대로 낸다
  bool commit_valid_ = false;
  double commit_x_ = 0.0, commit_y_ = 0.0, commit_target_ = 0.0;
  bool mission_on_ = false, m_latched_ = false;
  double m_obs_x_ = -60.610, m_obs_y_ = -142.178, m_match_r_ = 5.0;
  double m_stop_x_ = -59.833, m_stop_y_ = -155.393;
  double m_clear_ = 1.6, m_margin_ = 0.7;
  double m_hold_after_ = 3.0, m_return_len_ = 8.0, m_return_accel_ = 7.0, m_return_speed_ = 1e6;
  double m_ret_len_eff_ = 0.0;
  double m_target_ = -2.8;
  bool m_target_valid_ = false;
  bool m_scripted_ = true;
  double m_len_ = 3.0, m_wid_ = 2.0, m_yaw_deg_ = 6.7;
  double m_span_ = 13.0, m_a_lat_ = 4.9, m_brake_ = 2.0, m_gate_tol_ = 1.15, m_offset_ = 3.0, m_pass_m_ = 6.0;
  frenet::Obstacle m_canon_;
  struct Mem { frenet::Obstacle o; double t; double t0; int n; };   // t0: 처음 본 시각, n: 본 횟수
  std::vector<Mem> mem_;
  bool mem_on_ = true;
  double mem_hold_s_ = 5.0, mem_pass_m_ = 4.0, mem_confirm_s_ = 2.0;
  int mem_confirm_n_ = 40;
  long n_mem_used_ = 0;

  frenet::Planner planner_;
  road::LaneTable lane_table_;
  bool use_road_edges_ = true;
  bool has_prev_ = false;
  double prev_target_ = 0.0;
  int tick_ = 0;
  bool shadow_log_on_ = true;
  std::string shadow_log_path_;
  std::ofstream shadow_log_;
};

int main(int argc, char** argv) {
  ros::init(argc, argv, "frenet_planner");
  FrenetPlanner fp;
  ros::spin();
  return 0;
}
