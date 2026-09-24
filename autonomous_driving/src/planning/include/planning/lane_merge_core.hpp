#pragma once
//
// lane_merge_core : 알려진 차로감소 구간(예: K-City 콘 구간, 4차로->1차로)에서
// 목표 차로로 "한 칸씩 순차적으로" 선제 합류하기 위한 순수 로직.
//
// ROS 를 쓰지 않는 순수 함수다. acc_core.hpp / road_core.hpp 와 같은 이유로
// gtest 로 시뮬/마스터 없이 검증한다.
//
// ---------------------------------------------------------------------------
// 왜 "한 번에 목표 차로"가 아니라 "한 칸씩" 인가 (2026-09-24)
//
//   lattice_planner 의 LANE_OFFSET 후보는 매 틱 "기록된 전역경로 기준 절대
//   오프셋" 이다(상태 없음 - lane-reduction-cone-false-block.md 에서 확인한
//   것과 같은 특성). 그렇다고 이 모듈이 처음부터 "3칸 왼쪽" 을 목표로 내면,
//   차로 4개를 건너뛰는 조향이 한 틱에 그대로 명령돼 칼치기가 된다.
//
//   그래서 이 모듈은 자차의 "실제 정착 위치"(odom 을 기록경로에 투영한 횡
//   거리)를 보고, 그 다음 한 칸만 목표로 내준다. 이전 칸에 실제로 정착한
//   게 확인돼야 다음 칸으로 넘어간다 - 사람이 "왼쪽 비었으면 한 칸, 자리잡고
//   또 한 칸" 하는 것과 같은 절차.
//
// 왜 lane_steps 를 지도에서 계산하지 않고 CSV 에 직접 넣는가
//   map/lane_table.csv 의 ego_lane 은 코스 전체에서 좌->우로 일관되게 매겨진
//   번호가 아니다(MGeo 링크별 번호를 그대로 가져온 것 - 실측: 코스 전체에서
//   1->5->4->2->3->1->2->1 로 왔다갔다 함). 그래서 "몇 칸 건너야 하는지"를
//   지도에서 자동 계산하면 이 구간이 아닌 곳에서도 잘못된 값을 낼 수 있다.
//   이 구간은 고정된 알려진 이벤트라, MISSION_OBS_X/Y 와 같은 성격으로
//   사람이 실측해서 CSV 에 직접 넣는다.
//
// ⚠️ 알려진 한계
//   road::offsetAllowed()/spanHasLeftLane() 은 "한 칸 옆에 차로가 있다"만
//   확인하지 "그 다음 칸도 있다"는 보장은 아니다 - 지도 데이터가 인접
//   여부만 갖고 있어서다. 한 칸씩 검증하며 가는 지금 설계에서도 이 부분은
//   근본적으로 지도 데이터의 한계라 완전히 없어지지 않는다. 실주행 검증
//   전에는 신뢰도 100%로 보지 말 것.
// ---------------------------------------------------------------------------

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "planning/acc_core.hpp"  // acc::Vec2, acc::Projection, acc::projectToPath

namespace lane_merge {

// 알려진 차로감소 구간 하나.
struct Zone {
  double start_x = 0.0, start_y = 0.0;   // 구간 시작 좌표 (전역, map 프레임)
  double end_x = 0.0, end_y = 0.0;       // 구간 끝 좌표
  int    lane_steps = 0;                 // 목표까지 건너야 할 차로 수 (좌측 기준)
  double match_r = 5.0;                  // [m] 좌표 매칭 허용 오차
};

// lane_merge_table.csv 를 읽는다. stopline_table.csv 와 같은 톤의 표.
class ZoneTable {
 public:
  bool loaded() const { return !zones_.empty(); }
  std::size_t size() const { return zones_.size(); }
  const std::vector<Zone>& zones() const { return zones_; }

  bool load(const std::string& csv_path) {
    zones_.clear();
    std::ifstream f(csv_path);
    if (!f.is_open()) return false;

    std::string line;
    if (!std::getline(f, line)) return false;  // 헤더

    while (std::getline(f, line)) {
      if (line.empty()) continue;
      std::stringstream ss(line);
      std::string id, sx0, sy0, sx1, sy1, steps, r;
      if (!std::getline(ss, id,    ',')) continue;
      if (!std::getline(ss, sx0,   ',')) continue;
      if (!std::getline(ss, sy0,   ',')) continue;
      if (!std::getline(ss, sx1,   ',')) continue;
      if (!std::getline(ss, sy1,   ',')) continue;
      if (!std::getline(ss, steps, ',')) continue;
      if (!std::getline(ss, r,     ',')) continue;

      Zone z;
      z.start_x    = std::atof(sx0.c_str());
      z.start_y    = std::atof(sy0.c_str());
      z.end_x      = std::atof(sx1.c_str());
      z.end_y      = std::atof(sy1.c_str());
      z.lane_steps = std::atoi(steps.c_str());
      z.match_r    = std::atof(r.c_str());
      zones_.push_back(z);
    }
    return !zones_.empty();
  }

 private:
  std::vector<Zone> zones_;
};

// 경로(폴리라인)에서 (x,y)에 가장 가까운 점의 누적거리[m]. 경로가 비었으면 -1.
// match_r 보다 멀면 -1 (road_core.hpp::nearestIndex 와 같은 이유 - "모른다"와
// "아니다"를 구분한다).
inline double nearestS(const std::vector<acc::Vec2>& path,
                       const std::vector<double>& cum,
                       double x, double y, double match_r) {
  if (path.empty() || path.size() != cum.size()) return -1.0;
  std::size_t best = 0;
  double best_d2 = std::numeric_limits<double>::infinity();
  for (std::size_t i = 0; i < path.size(); ++i) {
    const double dx = path[i].x - x, dy = path[i].y - y;
    const double d2 = dx * dx + dy * dy;
    if (d2 < best_d2) { best_d2 = d2; best = i; }
  }
  if (best_d2 > match_r * match_r) return -1.0;
  return cum[best];
}

// 지금 s_ego 가 걸쳐 있는 구간. 없으면 nullptr.
inline const Zone* activeZone(const ZoneTable& t, double s_ego,
                              const std::vector<acc::Vec2>& path,
                              const std::vector<double>& cum,
                              double* out_s0 = nullptr, double* out_s1 = nullptr) {
  for (const auto& z : t.zones()) {
    double s0 = nearestS(path, cum, z.start_x, z.start_y, z.match_r);
    double s1 = nearestS(path, cum, z.end_x, z.end_y, z.match_r);
    if (s0 < 0.0 || s1 < 0.0) continue;
    if (s0 > s1) std::swap(s0, s1);
    if (s_ego >= s0 && s_ego <= s1) {
      if (out_s0) *out_s0 = s0;
      if (out_s1) *out_s1 = s1;
      return &z;
    }
  }
  return nullptr;
}

struct MergeParams {
  double lane_width  = 3.51;  // [m] lattice_planner::LANE_WIDTH 와 같은 값이어야 한다
  double settle_tol  = 0.6;   // [m] "그 칸에 정착했다" 로 볼 허용오차
  double time_gap     = 1.5;  // [s] 목표 차로 앞뒤 차와 둘 걸리는 최소 시간여유
  double default_space = 8.0; // [m] time_gap 계산이 0에 가까울 때의 최소 거리여유

  // --- 1칸째 마감(deadline) 감속 ---
  // 이 구간이 끝나기 전(=물리적으로 차로 하나가 없어지기 전) 최소 1칸은
  // 반드시 넘어가 있어야 한다. 옆에 차가 계속 있어서 못 넘어가면 그냥
  // 기다리는 게 아니라 속도를 줄여서 빈틈을 만든다 - traffic_light_limit.py
  // 의 sqrt(2*a*d) 감속 프로파일과 같은 발상 (2026-09-24, 사용자 요청).
  double brake_accel     = 2.0;  // [m/s^2] 감속에 쓸 감속도
  double deadline_margin = 5.0;  // [m] 구간 끝 앞 여유
};

// 지금까지 확인된 진행도(몇 칸째 정착했는지)로부터 "다음 한 칸"의 절대
// 오프셋을 구한다. d_actual 은 acc::projectToPath 로 얻은 자차의 실제 횡거리
// (부호는 lattice_planner 규약과 동일: 왼쪽 +).
//
// 반환 offset 은 lattice_planner::LANE_OFFSET 후보 중 하나와 일치해야
// 실제로 선택될 수 있다 (0/±LANE_WIDTH/±2*LANE_WIDTH/±3*LANE_WIDTH 등,
// lane_steps 만큼 필요).
inline double nextStepOffset(int lane_steps, double d_actual, const MergeParams& p) {
  if (lane_steps <= 0) return 0.0;

  // 반올림(round)이 아니라 올림(ceil)을 쓴다 - 이 합류는 항상 "앞으로만"
  // 진행하지 뒤로 갈 일이 없다. round 를 쓰면 두 칸 사이 중간(예: 1칸의
  // 43%만 옮겨간 지점)에서 가까운 쪽인 "0칸"으로 반올림돼, 이미 1칸을
  // 향해 가던 중인데 목표가 뒤로 후퇴하는 버그가 있었다(2026-09-24,
  // gtest 로 재현: d=1.5, lane_width=3.51 에서 round 쓰면 off=0 이 나옴).
  // ceil 은 "아직 못 미친 칸"을 항상 다음 목표로 유지한다.
  int base_step = static_cast<int>(std::ceil(d_actual / p.lane_width - 1e-6));
  base_step = std::max(0, std::min(lane_steps, base_step));

  // base_step 에 실제로 정착했다고 볼 만큼 가까운가 (허용오차 안).
  const bool at_target =
      std::fabs(d_actual - base_step * p.lane_width) <= p.settle_tol;

  int next_step = at_target ? std::min(lane_steps, base_step + 1)
                            : std::max(base_step, 1);  // 아직 못 미쳤으면 그 칸 계속 겨냥
  return next_step * p.lane_width;
}

// 상태를 갖는 래칫형 진행도 추적기. nextStepOffset() 은 매 틱 d_actual 만
// 보고 목표를 다시 계산하는 순수함수라, 경계 근처에서 d_actual 이 노이즈로
// 살짝 왔다갔다 하면 **목표 자체가 매 틱 바뀌었다** (2026-09-24 실주행 확인:
// 목표가 흔들리니 /lattice_path 가 매 틱 다른 오프셋을 겨냥 -> pure_pursuit
// 이 그걸 쫓다 조향이 거칠어지고, 그 과정에서 차가 실제로 한 틱에 차로를
// 두 칸씩 넘어가기도 했다 - 그러면 이 트래커는 그걸 "오버슈트"로 보지 않고
// 그냥 2칸째에 정착한 걸로 받아들여서, 버스전용차로 침범 위험까지 이어졌다).
//
// 고치는 방법: "한 번 그 칸에 정착했다고 확정하면(committed_step_) 그 뒤로는
// 절대 되돌리지 않는다." 목표는 committed_step_+1 로 고정되고, 거기 실제로
// 도달했다고 확인될 때만 committed_step_ 이 1 올라간다 - 경계 근처에서
// d_actual 이 흔들려도 "아직 도달 전" 판정만 반복될 뿐 목표 자체는 안 바뀐다.
class StepTracker {
 public:
  void reset() { committed_step_ = 0; }
  int committedStep() const { return committed_step_; }

  double next(int lane_steps, double d_actual, const MergeParams& p) {
    if (lane_steps <= 0) return 0.0;
    committed_step_ = std::max(0, std::min(committed_step_, lane_steps));

    const int target_step = std::min(lane_steps, committed_step_ + 1);
    const double target = target_step * p.lane_width;
    if (std::fabs(d_actual - target) <= p.settle_tol)
      committed_step_ = target_step;   // 래칫 - 한 번 오르면 안 내려간다

    return std::min(lane_steps, committed_step_ + 1) * p.lane_width;
  }

 private:
  int committed_step_ = 0;
};

// behavior::kNoLimit(behavior_core.hpp)과 같은 값이어야 한다. 이 헤더는
// ROS/다른 planning 헤더에 안 얽히게 값만 복사해서 쓴다.
const double NO_LIMIT = 1e6;

// 구간이 끝나기(remaining_dist=0) 전까지 최소 1칸은 넘어가 있어야 한다.
// 아직 1칸도 못 넘었으면, 남은 거리가 줄어들수록 허용속도를 낮춘다(멀면
// 무시되고 가까울수록 저절로 낮아지는 sqrt(2*a*d) 프로파일 - "이제 감속
// 시작" 판단이 따로 필요 없다. traffic_light_limit.py::allowed_speed 와
// 같은 방식).
inline double deadlineSpeedLimit(int committed_step, double remaining_dist,
                                 const MergeParams& p) {
  if (committed_step >= 1) return NO_LIMIT;      // 이미 1칸 넘었다 - 제한 없음
  if (remaining_dist <= 0.0) return 0.0;         // 마감을 이미 지났다 - 정지
  const double d = remaining_dist - p.deadline_margin;
  if (d <= 0.0) return 0.0;
  return std::sqrt(2.0 * p.brake_accel * d);
}

// 목표 오프셋(next_step*lane_width)으로 넘어가도 되는가 - 그 차로에 있는
// NPC 와의 종방향 시간여유를 본다. 정적 스냅샷이 아니라 상대속도 기반이라,
// "지금은 비어 보여도 뒤에서 빠르게 다가오는" 경우를 잡아낸다.
//
// npc 하나당 (s, d, v_s) 를 이미 계산해서 넘겨받는다 (acc::projectToPath +
// 속도의 경로방향 성분 - 호출부(lattice_planner)가 acc_core.hpp 로 구해서
// 준다. 여기서는 순수하게 시간여유만 판단).
struct NpcState { double s = 0.0; double d = 0.0; double v_s = 0.0; };

inline bool gapAccepted(double target_offset, double s_ego, double v_ego,
                        const std::vector<NpcState>& npcs, const MergeParams& p,
                        double lane_half_width) {
  for (const auto& n : npcs) {
    if (std::fabs(n.d - target_offset) > lane_half_width) continue;  // 그 차로 아님

    const double gap = n.s - s_ego;              // +면 앞, -면 뒤
    const double rel_v = v_ego - n.v_s;           // ego 가 n 에 다가가는 속도(+)

    // 지금부터 gap 이 안전마진(요구 여유) 밑으로 줄어드는 시점이 있는가.
    const double required = p.default_space + p.time_gap * std::fabs(rel_v);
    if (std::fabs(gap) < required) return false;

    // 다가오는 중(부호가 gap 을 줄이는 방향)이면, 그 여유가 곧 required 를
    // 깨는지도 본다 - "지금은 넉넉해 보여도 빠르게 좁혀지는" 경우.
    const bool closing = (gap > 0.0 && rel_v > 0.0) || (gap < 0.0 && rel_v < 0.0);
    if (closing) {
      const double time_to_required =
          (std::fabs(gap) - required) / std::max(1e-6, std::fabs(rel_v));
      if (time_to_required < p.time_gap) return false;
    }
  }
  return true;
}

}  // namespace lane_merge
