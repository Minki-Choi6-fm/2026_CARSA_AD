#pragma once
// Frenet 비용 기반 횡 궤적 계획 (순수 로직, ROS 의존 없음).
//
// 왜 만드는가 (2026-10-02)
//   lattice_planner 의 반응형 회피는 "막혔나?" 를 임계값 하나(차 반폭+여유 = 1.45m)로 이진 판정하고,
//   그 판정이 켜지면 후보 8개 중 하나로 갈아탄다. 물체 박스가 1.3~1.5m 근처에서 흔들리면 회피가
//   켜졌다 꺼지며 경로가 흔들린다(logs/avoid_events.csv: 회피 42번 중 32번이 0.27초 이하, 곡선 70%).
//   또 판정이 물체 의미(도로 밖인가, 가드레일 조각인가)를 모르고 숫자만 본다.
//
// 방식 (Werling 2010 / Apollo EM planner 계열의 횡 샘플링)
//   기준경로 위 (s, d) 좌표에서, 목표 횡오프셋 x 전이 길이 x 기동 시작 지연 조합마다 5차 다항식
//   횡 궤적을 만들고, 각 후보를 비용으로 평가해 최소 비용을 고른다.
//     비용 = 기준경로 이탈 + 횡가속 + 장애물 근접(연속 벌점) + 직전 선택에서 멀어짐(히스테리시스)
//   - 장애물은 이진 컷이 아니라 거리에 따른 연속 벌점이다. 박스가 조금 흔들리면 비용도 조금만 변해서
//     경로가 갑자기 갈아타지 않는다. 진짜로 부딪히는 후보(근접 < clear_hard)만 제외한다.
//   - 도로 밖 물체는 아예 무시한다(road_left/right 가 주어졌을 때). 가드레일이 후보를 막지 못한다.
//   - 직전 선택(prev_target)에서 멀어지는 후보에 벌점을 줘서 경계에서 왔다갔다하지 않는다.
//
// 좌표: 모두 map 프레임. d 는 기준경로 왼쪽이 +.
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace frenet {

struct Vec2 {
  double x = 0.0, y = 0.0;
};

struct Obstacle {
  int    id = -1;
  double x = 0.0, y = 0.0, yaw = 0.0;
  double length = 0.0, width = 0.0;   // 둘 다 0 이면 radius 로 본다
  double radius = 0.3;
  double vx = 0.0, vy = 0.0;          // [m/s]
  bool   moving = false;              // true 면 도착 시각에 맞춰 위치를 앞으로 민다
};

struct Params {
  // 거리 판정: 후보 경로 점에서 물체 "상자"까지의 거리.
  //   < clear_hard 면 충돌(후보 제외), clear_soft 이상이면 벌점 없음, 사이는 제곱 벌점.
  double clear_hard = 1.15;   // 차 반폭 0.95 + 0.20
  double clear_soft = 1.60;
  double road_margin = 0.30;  // 도로 가장자리에서 이만큼 안쪽 물체까지만 의미 있다고 본다

  // 후보 격자
  double max_offset = 3.51;                       // 최대 목표 횡오프셋 [m] (차로 폭)
  double offset_step = 0.5;                       // 목표 횡오프셋 격자 간격 [m] (+-max_offset 도 추가)
  std::vector<double> trans_times  = {1.2, 1.6, 2.0, 2.7, 3.6};   // 전이에 쓰는 시간 [s] -> 길이 = v*T
  std::vector<double> start_delays = {0.0, 10.0, 20.0}; // 기동 시작을 뒤로 미루는 거리 [m]
  double min_trans_len = 8.0;                     // [m] 저속에서도 이보다 짧게 꺾지 않는다
  double horizon_time  = 4.0;                     // [s]
  double horizon_min   = 30.0, horizon_max = 70.0;// [m]
  double nudge_max = 2.0;                         // [m] 옆 차로 정보가 없을 때 허용 오프셋

  // 횡가속: 후보 제외 한계와 비용 기준
  double a_lat_max = 4.0;     // [m/s^2]
  double a_lat_ref = 2.94;

  // 비용 가중치
  double w_dev  = 1.0;        // 평균 |d| [m]
  double w_lane = 12.0;       // 차선 이탈 벌점: 중심에서 d_free 를 넘은 만큼의 제곱 평균. 차선(차폭 1.9m, 차로 3.5m)을 밟지 않게
  double d_free = 0.2;        // [m] 이 안은 자유(벌점 없음). 차 반폭 0.95 + 0.4 + ... 차선까지 여유는 약 0.8m
  double w_end  = 1.0;        // 종점 |target| [m] (지평 너머로도 그 오프셋을 유지한다고 보므로 복귀를 유도)
  double w_acc  = 0.5;        // (a/a_ref)^2
  double w_obs  = 4.0;        // 근접 벌점(0~1)
  double obs_others = 0.15;   // 가장 큰 물체 외 나머지 물체 벌점의 반영 비율(0=최대만, 1=합산)
  double w_prev = 0.4;        // |target - prev_target| [m]
  double w_commit = 3.0;      // 진행 중인 기동을 이어가는 후보에 주는 비용 보너스

  double pred_t_max = 4.0;    // 움직이는 물체 예측 최대 시간 [s]
  int    sample_stride = 2;   // 후보 점 평가 간격(경로 점 단위)
  bool   fallback_hold = false; // 전부 충돌이면 횡위치를 유지(true) / 충돌이 가장 늦은 후보(false)
};

struct RefPath {
  std::vector<Vec2>   pts;
  std::vector<double> s;           // 누적 거리
  std::vector<double> yaw;         // 각 점의 진행 방향
  // 선택 입력 (없으면 비워둔다). 전부 기준경로 양수 거리.
  std::vector<double> road_left, road_right;   // 도로 가장자리까지 (이 밖의 물체는 무시)
  std::vector<double> max_left,  max_right;    // 차 중심이 갈 수 있는 한계 (옆 차로 유무 반영)

  bool valid() const { return pts.size() >= 3; }
  std::size_t size() const { return pts.size(); }

  void build() {
    s.assign(pts.size(), 0.0);
    yaw.assign(pts.size(), 0.0);
    for (std::size_t i = 1; i < pts.size(); ++i)
      s[i] = s[i - 1] + std::hypot(pts[i].x - pts[i - 1].x, pts[i].y - pts[i - 1].y);
    for (std::size_t i = 0; i + 1 < pts.size(); ++i)
      yaw[i] = std::atan2(pts[i + 1].y - pts[i].y, pts[i + 1].x - pts[i].x);
    if (pts.size() >= 2) yaw.back() = yaw[pts.size() - 2];
  }
};

struct Projection {
  bool valid = false;
  std::size_t idx = 0;    // 가장 가까운 선분의 시작점
  double s = 0.0;
  double d = 0.0;         // 왼쪽 +
  double yaw = 0.0;
};

inline Projection project(const RefPath& r, double px, double py) {
  Projection best;
  double best_dist = std::numeric_limits<double>::infinity();
  for (std::size_t i = 0; i + 1 < r.pts.size(); ++i) {
    const double vx = r.pts[i + 1].x - r.pts[i].x, vy = r.pts[i + 1].y - r.pts[i].y;
    const double l2 = vx * vx + vy * vy;
    if (l2 < 1e-12) continue;
    double t = ((px - r.pts[i].x) * vx + (py - r.pts[i].y) * vy) / l2;
    t = std::max(0.0, std::min(1.0, t));
    const double qx = r.pts[i].x + t * vx, qy = r.pts[i].y + t * vy;
    const double dist = std::hypot(px - qx, py - qy);
    if (dist < best_dist) {
      best_dist = dist;
      best.valid = true;
      best.idx = i;
      best.s = r.s[i] + t * std::sqrt(l2);
      best.d = (vx * (py - qy) - vy * (px - qx)) / std::sqrt(l2);   // cross(tangent, p - q)
      best.yaw = r.yaw[i];
    }
  }
  return best;
}

// 점에서 물체 상자까지의 실제 거리 (lattice_planner::boxClearance 와 같은 식).
inline double boxClearance(double px, double py, const Obstacle& o) {
  const double dx = px - o.x, dy = py - o.y;
  if (o.length <= 0.0 && o.width <= 0.0) return std::max(0.0, std::hypot(dx, dy) - o.radius);
  const double c = std::cos(o.yaw), s = std::sin(o.yaw);
  const double lx = c * dx + s * dy;
  const double ly = -s * dx + c * dy;
  const double qx = std::max(std::fabs(lx) - 0.5 * o.length, 0.0);
  const double qy = std::max(std::fabs(ly) - 0.5 * o.width, 0.0);
  return std::hypot(qx, qy);
}

// 물체가 기준경로 방향으로 차지하는 횡 반폭.
inline double lateralHalfExtent(const Obstacle& o, double path_yaw) {
  if (o.length <= 0.0 && o.width <= 0.0) return o.radius;
  const double rel = o.yaw - path_yaw;
  return std::fabs(std::cos(rel)) * 0.5 * o.width + std::fabs(std::sin(rel)) * 0.5 * o.length;
}

// 5차 smoothstep (양 끝 속도/가속도 0)
inline double quintic(double t) {
  t = std::max(0.0, std::min(1.0, t));
  return t * t * t * (10.0 - 15.0 * t + 6.0 * t * t);
}

struct Ego {
  double s = 0.0;   // 기준경로 위 위치
  double d = 0.0;   // 기준경로 횡위치(왼쪽 +)
  double v = 0.0;   // [m/s]
};

struct Candidate {
  double target = 0.0;       // 목표 횡오프셋
  double start  = 0.0;       // 기동 시작 지연 [m]
  double length = 0.0;       // 전이 길이 [m]
  double a_peak = 0.0;       // 최대 횡가속 [m/s^2]
  bool   allowed = true;     // 옆 차로/도로 한계 안인가
  bool   feasible = true;    // 충돌 없음 + 횡가속 한계 안
  bool   continued = false;  // 직전 기동의 끝점을 유지한 후보
  double c_lane = 0.0;
  double c_dev = 0.0, c_acc = 0.0, c_obs = 0.0, c_prev = 0.0, cost = 0.0;
  double min_clear = std::numeric_limits<double>::infinity();
  double s_collision = -1.0; // 처음 충돌하는 거리(자차 기준 앞). 없으면 -1
};

struct Result {
  int  best = -1;
  bool all_blocked = false;       // 가능한 후보가 전부 충돌
  int  n_relevant = 0;            // 비용에 반영한 물체 수
  int  n_ignored_offroad = 0;     // 도로 밖이라 무시한 물체 수
  std::vector<Candidate> cands;
};

// d(s) : 후보의 횡위치. s 는 기준경로 위 위치.
inline double lateralAt(const Candidate& c, const Ego& e, double s) {
  const double t = (s - e.s - c.start) / std::max(c.length, 1e-6);
  return e.d + (c.target - e.d) * quintic(t);
}

// 진행 중인 회피 기동 (직전 틱에서 이어받는다).
//   후보 곡선이 매 틱 "지금 차에서 앞으로 L 미터 뒤에 목표 도달" 이면 차가 가는 만큼 끝점도 도망가서
//   목표 오프셋에 못 닿는다(실주행: 계획 -2.0m, 실제 -1.1m 까지만 가서 장애물과 겹침).
//   그래서 목표에 닿는 도로 위 지점을 고정하고(end_rel = 그 지점까지 앞으로 남은 거리) 매 틱 남은 거리로
//   곡선을 다시 그린다. 가까워질수록 곡선이 가팔라져 실제로 수렴한다.
struct Commit {
  bool   valid = false;
  double target = 0.0;
  double end_rel = 0.0;
};

// 정적장애물 미션 입력 (data 로 주어진다. 좌표/값은 호출자가 정한다).
//   장애물 바로 앞 정지선까지는 교차로 밖이라 차선이 있고, 정지선 ~ 장애물 구간(span)은 교차로 안이라
//   차선이 없어 회피를 그 안에서 끝내야 한다. 그래서 (1) 정지선을 넘기 전에는 옆으로 안 나가고(게이트),
//   (2) 그 구간에서만 횡가속 한도를 완화(a_lat)해 span 안에 옮긴다.
struct Mission {
  bool   active = false;
  double gate_rel = -1.0;        // 정지선까지 앞으로 남은 거리 [m]. < 0 이면 게이트 없음(이미 지났거나 해제)
  double obs_rel  = -1.0;        // 장애물까지 앞으로 남은 거리 [m]
  double a_lat = 4.9;            // [m/s^2] 완화된 횡가속 예산 (0.5G)
  double finish_margin = 5.0;    // 회피를 장애물 이만큼 앞에서 끝낸다 [m]
  double max_offset = 3.51;      // 이 구간에서 허용하는 횡오프셋 [m] (교차로 안이라 지도에 옆 차로 정보가 없다)
  double left_penalty = 4.0;     // 왼쪽(반대 차로 쪽)으로 비키는 후보에 주는 벌점 [per m]
  double clear_hard = 1.6;       // 이 구간의 충돌 판정 거리 [m]. 차가 계획을 전방주시거리만큼 뒤처져 따라가므로 여유를 더 둔다
};

// ---- 정적장애물 미션: 도로 위 절대 위치로 정해진 기동 (비용 탐색을 쓰지 않는다) ----
//
// 비용 탐색은 매 틱 다시 고르기 때문에 목표가 0 / -0.5 / -1.5 / -2.0 으로 흔들리고, 정지선 게이트로
// 출발이 미뤄진 데다 끝점이 차를 따라 도망가서 실주행에서 목표(-2.0)에 못 닿았다(-1.1m 까지만).
// 여기서는 s(기준경로 위 거리)로 고정된 곡선을 쓴다: 장애물/정지선의 s 만 알면 d(s) 가 정해진다.
//
//   s0..s_start : 중앙(0)으로 돌아온다 (정지선 전에는 옆으로 안 나간다)
//   s_start..s_end : 5차 곡선으로 target 까지 (s_start = 정지선, s_end = 장애물 뒷면)
//   s_end..s_hold : target 유지 (차가 장애물을 완전히 지날 때까지)
//   s_hold..      : 중앙으로 복귀
struct MissionPlan {
  double s_ego = 0.0, d_ego = 0.0, v = 0.0;
  double s_gate = -1.0;       // 정지선 s. < s_ego 이면 이미 지났다.
  double s_obs = 0.0;         // 장애물 중심 s
  double obs_half_len = 1.5;  // 장애물 반길이 [m]
  double target = -3.0;       // 비켜 갈 횡오프셋 (오른쪽 -)
  double a_lat = 4.9;         // 횡가속 예산
  double hold_after = 6.0;    // 장애물 앞면 이후 유지하는 거리 [m] (차 뒤쪽이 지나도록)
  double return_len = 20.0;   // 복귀 길이 [m]
  double approach_len = 15.0; // 정지선 전에 중앙으로 모으는 길이 [m]
};

struct MissionGeom { double s_start, s_end, s_hold, d_start, length; };

inline MissionGeom missionGeometry(const MissionPlan& m) {
  MissionGeom g;
  const double s_end_nom = m.s_obs - m.obs_half_len;   // 장애물 뒷면
  g.s_hold = m.s_obs + m.obs_half_len + m.hold_after;
  if (m.s_ego >= s_end_nom - 0.5) {
    // 이미 장애물 옆(또는 지남): 비켜 가는 곡선을 새로 만들지 않는다(차 앞으로 끝점이 도망가 복귀가 시작 안 된다).
    // 지금 위치에서 목표를 유지하다가(hold) 복귀한다.
    g.s_start = g.s_end = m.s_ego;
    g.d_start = m.d_ego;
    g.length = 1.0;
    return g;   // s_hold 는 도로 위 절대 위치로 둔다(차를 따라 움직이면 복귀가 매 틱 다시 시작해 시작이 안 된다)
  }
  g.s_start = (m.s_gate > m.s_ego) ? m.s_gate : m.s_ego;
  // 시작 시점의 횡위치: 정지선 전에는 중앙으로 모이는 중
  g.d_start = (g.s_start > m.s_ego) ? m.d_ego * (1.0 - quintic((g.s_start - m.s_ego) / m.approach_len)) : m.d_ego;
  const double delta = std::fabs(m.target - g.d_start);
  g.s_end = s_end_nom;
  double need = std::max(m.v, 3.0) * std::sqrt(6.0 * delta / m.a_lat);   // 횡가속 예산이 요구하는 길이
  g.length = std::max(g.s_end - g.s_start, need);
  g.s_end = g.s_start + g.length;     // 너무 빠르면 장애물 뒤까지 늘어난다(속도 상한이 막아 줘야 한다)
  if (g.s_hold < g.s_end) g.s_hold = g.s_end;
  return g;
}

inline double missionD(const MissionPlan& m, const MissionGeom& g, double s) {
  if (s < g.s_start)
    return m.d_ego * (1.0 - quintic((s - m.s_ego) / m.approach_len));
  if (s < g.s_end)
    return g.d_start + (m.target - g.d_start) * quintic((s - g.s_start) / g.length);
  if (s < g.s_hold) {
    // 지금 위치(d_ego)에서 목표로 완만하게 모은다(이미 장애물 옆이면 몇 m 안에 목표로)
    if (g.s_start == g.s_end && g.s_start == m.s_ego) return m.d_ego + (m.target - m.d_ego) * quintic((s - m.s_ego) / 8.0);
    return m.target;
  }
  return m.target * (1.0 - quintic((s - g.s_hold) / m.return_len));
}

inline std::vector<Vec2> missionPath(const RefPath& ref, const MissionPlan& m) {
  const MissionGeom g = missionGeometry(m);
  std::vector<Vec2> out;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    if (ref.s[i] < m.s_ego - 1e-6) continue;
    const double d = missionD(m, g, ref.s[i]);
    const double nx = -std::sin(ref.yaw[i]), ny = std::cos(ref.yaw[i]);
    out.push_back({ref.pts[i].x + nx * d, ref.pts[i].y + ny * d});
  }
  return out;
}

class Planner {
 public:
  explicit Planner(const Params& p = Params()) : p_(p) {}
  const Params& params() const { return p_; }
  Params& params() { return p_; }

  // prev_target: 직전 틱에 고른 목표 횡오프셋 (없으면 has_prev=false)
  Result plan(const RefPath& ref, const Ego& ego, const std::vector<Obstacle>& obs,
              bool has_prev, double prev_target, const Mission* mission = nullptr,
              const Commit* commit = nullptr) const {
    Result res;
    if (!ref.valid()) return res;
    const bool mis = mission && mission->active;
    // 미션 구간에서는 횡가속 한도/기준을 완화한다. 이 구간 밖에서는 p_ 그대로다.
    Params pm = p_;
    if (mis) {
      pm.a_lat_max = std::max(pm.a_lat_max, mission->a_lat);
      pm.a_lat_ref = std::max(pm.a_lat_ref, mission->a_lat);
      pm.nudge_max = std::max(pm.nudge_max, mission->max_offset);
      pm.clear_hard = std::max(pm.clear_hard, mission->clear_hard);
      pm.clear_soft = std::max(pm.clear_soft, mission->clear_hard + 0.5);
    }
    const Params& p = pm;

    const double horizon = std::max(p.horizon_min, std::min(p.horizon_max, ego.v * p.horizon_time));
    const double s_end = ego.s + horizon;

    // 샘플 인덱스 (ego 앞 horizon 구간)
    std::vector<std::size_t> idx;
    for (std::size_t i = 0; i < ref.size(); i += static_cast<std::size_t>(std::max(1, p.sample_stride))) {
      if (ref.s[i] < ego.s - 1e-6) continue;
      if (ref.s[i] > s_end) break;
      idx.push_back(i);
    }
    if (idx.empty()) return res;

    // 의미 있는 물체만 고른다 (경로 앞쪽, 도로 안)
    std::vector<Obstacle> rel;
    for (const auto& o : obs) {
      const Projection pr = project(ref, o.x, o.y);
      if (!pr.valid) continue;
      if (pr.s < ego.s - 3.0 || pr.s > s_end + 5.0) continue;
      if (!ref.road_left.empty() && pr.idx < ref.road_left.size() && pr.idx < ref.road_right.size()) {
        const double h = lateralHalfExtent(o, pr.yaw);
        const bool beyond_left  = (pr.d - h) > ref.road_left[pr.idx] + p.road_margin;
        const bool beyond_right = (pr.d + h) < -(ref.road_right[pr.idx] + p.road_margin);
        if (beyond_left || beyond_right) { ++res.n_ignored_offroad; continue; }
      }
      rel.push_back(o);
    }
    res.n_relevant = static_cast<int>(rel.size());

    // 후보 생성
    std::vector<double> targets;
    const int kmax = static_cast<int>(std::floor(p.max_offset / p.offset_step + 1e-9));
    for (int k = -kmax; k <= kmax; ++k) targets.push_back(k * p.offset_step);
    if (std::fabs(kmax * p.offset_step - p.max_offset) > 1e-6) {
      targets.push_back(-p.max_offset);
      targets.push_back(p.max_offset);
    }
    const double v_eff = std::max(ego.v, 0.5);
    for (double target : targets) {
      // 주변에 물체가 없고 이미 옆으로 나가 있으면(복귀 중) 중심을 넘어 반대쪽으로 가는 후보는 뺀다.
      // 차선 벌점이 크면 중심을 빨리 지나가는 후보가 유리해져서 오버슈트를 하기 때문이다.
      if (rel.empty() && std::fabs(ego.d) > 0.8 && target * ego.d < 0.0) continue;
      const double delta = std::fabs(target - ego.d);
      const bool no_move = delta < 0.05;
      for (double T : p.trans_times) {
        for (double delay : p.start_delays) {
          Candidate c;
          c.target = target;
          c.start  = no_move ? 0.0 : delay;
          c.length = std::max(ego.v * T, p.min_trans_len);
          // 5차 smoothstep 의 최대 |d''| = 5.7735 * delta / L^2 (경로를 따라 간 거리 기준)
          c.a_peak = no_move ? 0.0 : 5.7735 * delta * ego.v * ego.v / (c.length * c.length);
          // 정지선 게이트: 정지선을 넘기 전에는 옆으로 나가지 않는다.
          if (mis && mission->gate_rel > 0.0 && !no_move) c.start = std::max(c.start, mission->gate_rel);
          res.cands.push_back(c);
          if (no_move) break;
        }
        if (no_move) break;
      }
      // 미션: span 안에 끝내는 전이 길이(완화한 횡가속 예산 기준)를 후보로 더한다.
      if (mis && !no_move && ego.v > 0.5) {
        Candidate c;
        c.target = target;
        c.length = std::max(ego.v * std::sqrt(6.0 * delta / mission->a_lat), p.min_trans_len);
        c.a_peak = 5.7735 * delta * ego.v * ego.v / (c.length * c.length);
        const double end_rel = (mission->obs_rel > 0.0) ? std::max(0.0, mission->obs_rel - mission->finish_margin) : c.length;
        c.start = std::max(0.0, end_rel - c.length);
        if (mission->gate_rel > 0.0) c.start = std::max(c.start, mission->gate_rel);
        res.cands.push_back(c);
      }
    }

    // 진행 중인 기동 이어가기: 끝점을 고정한 후보를 하나 더한다.
    if (commit && commit->valid && commit->end_rel > 1.0 && std::fabs(commit->target - ego.d) > 0.15 &&
        !(rel.empty() && std::fabs(ego.d) > 0.8 && commit->target * ego.d < 0.0)) {
      Candidate cc;
      cc.target = commit->target;
      cc.start = 0.0;
      cc.length = commit->end_rel;
      const double dl = std::fabs(commit->target - ego.d);
      cc.a_peak = 5.7735 * dl * ego.v * ego.v / (cc.length * cc.length);
      cc.continued = true;
      res.cands.push_back(cc);
    }

    // 후보별 평가
    for (auto& c : res.cands) {
      // 도로 한계
      if (!ref.max_left.empty() && !ref.max_right.empty()) {
        for (std::size_t i : idx) {
          if (i >= ref.max_left.size() || i >= ref.max_right.size()) break;
          const double d = lateralAt(c, ego, ref.s[i]);
          if (d > ref.max_left[i] + 1e-6 || d < -ref.max_right[i] - 1e-6) { c.allowed = false; break; }
        }
      } else if (std::fabs(c.target) > p.nudge_max + 1e-6 && std::fabs(c.target) > std::fabs(ego.d)) {
        c.allowed = false;   // 옆 차로 정보가 없으면 nudge_max 까지만
      }
      if (c.a_peak > p.a_lat_max) c.feasible = false;

      double dev = 0.0, lane_pen = 0.0;
      std::vector<double> pen_max(rel.size(), 0.0);
      for (std::size_t i : idx) {
        const double d = lateralAt(c, ego, ref.s[i]);
        dev += std::fabs(d);
        { const double ex = std::max(0.0, std::fabs(d) - p.d_free); lane_pen += ex * ex; }
        const double nx = -std::sin(ref.yaw[i]), ny = std::cos(ref.yaw[i]);
        const double px = ref.pts[i].x + nx * d, py = ref.pts[i].y + ny * d;
        const double t = std::min(p.pred_t_max, std::max(0.0, ref.s[i] - ego.s) / v_eff);
        for (std::size_t j = 0; j < rel.size(); ++j) {
          Obstacle o = rel[j];
          if (o.moving) { o.x += o.vx * t; o.y += o.vy * t; }
          const double reach = 0.5 * std::hypot(o.length, o.width) + o.radius + p.clear_soft + 1.0;
          if (std::fabs(px - o.x) > reach || std::fabs(py - o.y) > reach) continue;   // 빠른 제외
          const double cl = boxClearance(px, py, o);
          c.min_clear = std::min(c.min_clear, cl);
          if (cl < p.clear_hard) {
            c.feasible = false;
            const double sc = ref.s[i] - ego.s;
            if (c.s_collision < 0.0 || sc < c.s_collision) c.s_collision = sc;
          }
          if (cl < p.clear_soft) {
            const double q = (p.clear_soft - std::max(cl, p.clear_hard)) / (p.clear_soft - p.clear_hard);
            pen_max[j] = std::max(pen_max[j], q * q);
          }
        }
      }
      c.c_dev = p.w_dev * dev / static_cast<double>(idx.size()) + p.w_end * std::fabs(c.target);
      c.c_lane = p.w_lane * lane_pen / static_cast<double>(idx.size());
      c.c_acc = p.w_acc * (c.a_peak / p.a_lat_ref) * (c.a_peak / p.a_lat_ref);
      // 물체별 벌점을 합산하지 않고 가장 큰 것 중심으로 모은다. 가드레일 하나가 여러 조각으로 잡히면 합산은 벌점이
      // 조각 수만큼 부풀어서(실주행: 3~4개), 차선 이탈 비용을 이기고 차를 반대쪽으로 -0.9~-1.3m 밀어낸다.
      double pen_sum = 0.0, pen_top = 0.0;
      for (double q : pen_max) { pen_sum += q; pen_top = std::max(pen_top, q); }
      const double pen = pen_top + p.obs_others * (pen_sum - pen_top);
      c.c_obs = p.w_obs * pen;
      c.c_prev = has_prev ? p.w_prev * std::fabs(c.target - prev_target) : 0.0;
      if (c.continued) c.c_prev -= p.w_commit;   // 이어가는 후보 우대
      if (mis && c.target > 0.0) c.c_prev += mission->left_penalty * c.target;   // 미션: 오른쪽으로 비킨다
      c.cost = c.c_dev + c.c_lane + c.c_acc + c.c_obs + c.c_prev;
    }

    // 선택: 가능(allowed && feasible) 중 최소 비용. 없으면 가장 덜 위험한 후보.
    int best = -1;
    for (std::size_t i = 0; i < res.cands.size(); ++i) {
      const auto& c = res.cands[i];
      if (!c.allowed || !c.feasible) continue;
      if (best < 0 || c.cost < res.cands[best].cost) best = static_cast<int>(i);
    }
    if (best < 0) {
      res.all_blocked = true;
      if (p.fallback_hold) {
        // 전부 충돌 거리 안이면 지금 하던 대로 간다: 자차의 현재 횡위치에 가장 가까운 목표(=옆으로 더 꺾지 않음).
        // 이미 장애물 옆을 지나는 중이면 모든 후보가 시작 점부터 가까워서 판별력이 없다.
        for (std::size_t i = 0; i < res.cands.size(); ++i) {
          const auto& c = res.cands[i];
          if (!c.allowed) continue;
          const double dist = std::fabs(c.target - ego.d);
          if (best < 0 || dist < std::fabs(res.cands[best].target - ego.d) - 1e-9 ||
              (std::fabs(dist - std::fabs(res.cands[best].target - ego.d)) <= 1e-9 &&
               c.cost < res.cands[best].cost))
            best = static_cast<int>(i);
        }
      } else {
        // 충돌 거리가 가장 먼 후보(= 제동 시간을 가장 많이 버는 후보), 같으면 비용 낮은 쪽
        double best_sc = -2.0;
        for (std::size_t i = 0; i < res.cands.size(); ++i) {
          const auto& c = res.cands[i];
          if (!c.allowed) continue;
          const double sc = (c.s_collision < 0.0) ? 1e9 : c.s_collision;
          if (best < 0 || sc > best_sc + 1e-9 ||
              (std::fabs(sc - best_sc) <= 1e-9 && c.cost < res.cands[best].cost)) {
            best = static_cast<int>(i);
            best_sc = sc;
          }
        }
      }
    }
    res.best = best;
    return res;
  }

  // 선택한 후보를 map 프레임 점열로. ego 위치부터 기준경로 끝까지(끝 구간은 목표 오프셋 유지).
  std::vector<Vec2> pathFor(const RefPath& ref, const Ego& ego, const Candidate& c) const {
    std::vector<Vec2> out;
    for (std::size_t i = 0; i < ref.size(); ++i) {
      if (ref.s[i] < ego.s - 1e-6) continue;
      const double d = lateralAt(c, ego, ref.s[i]);
      const double nx = -std::sin(ref.yaw[i]), ny = std::cos(ref.yaw[i]);
      out.push_back({ref.pts[i].x + nx * d, ref.pts[i].y + ny * d});
    }
    return out;
  }

 private:
  Params p_;
};

}  // namespace frenet
