#pragma once
//
// lane_merge_core : 실측한 차로별 경로(map/lane_profile.csv)를 따라 4차로에서 1차로로
// "한 칸씩" 합류하기 위한 순수 로직. ROS 비의존, gtest 로 검증한다.
//
// ---------------------------------------------------------------------------
// 설계 (2026-10-01, 이전의 zone/lane_steps/LANE_WIDTH 배수 방식을 대체)
//
//   처음엔 "기록경로에서 LANE_WIDTH x 칸수" 라는 상수로 목표를 잡았는데, 실제 도로는
//   중간에 차로가 하나 사라져 기준선이 통째로 한 칸 밀려서(실측) 상수 계산이 틀렸다.
//   그래서 사용자가 각 차로를 직접 몰며 찍은 경로(lane_survey.py)를 s(경로위치)별
//   오프셋 표로 가공해(build_lane_profile.py) 그걸 그대로 쓴다:
//     - 한 차로의 CSV 가 커버하는 s 범위 = 그 차로가 실제로 존재하는 범위
//     - 그 범위의 끝 = 그 차로를 벗어나 있어야 하는 마감선
//     - 목표 오프셋 = 그 차로 실측값을 그 s 에서 보간한 값
//   "구간(zone)" 같은 별도 개념은 없다 - 표 자체가 구간 정보를 담고 있다.
//
// 한 번에 여러 차로를 건너지 않는다(칼치기 방지): 지금 있는 차로(committed)의 바로 옆
// 한 칸만 목표로 하고, 거기 실제로 정착한 게 확인돼야 다음 칸으로 넘어간다. 한 번 넘어간
// 칸은 되돌리지 않는다(래칫) - 노이즈에 목표가 흔들리지 않게 하려는 것이다.
// ---------------------------------------------------------------------------

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace lane_merge {

struct MergeParams {
  // "그 차로에 정착했다" 로 볼 허용오차 [m]. 0.6 이었는데 실주행에서 조향 추종 오차(목표 3.5
  // 인데 2.7 에서 계속 주행, 약 0.8m)가 이보다 커서 끝까지 "정착 못 함" 으로 판정돼 다음
  // 차로로 못 넘어갔다(2026-10-01). 차폭 1.89m/차로 3.5m 라 차 중심이 차로 중심에서
  // 1.0m 안이면 차체 대부분이 그 차로 안이다.
  double settle_tol    = 1.0;
  double default_space = 8.0;   // [m] 옆 차로 차와 유지해야 할 최소 종방향 거리
  double merge_time    = 3.5;   // [s] 차로 변경에 걸리는 시간 - 이 시간 뒤까지 위치를 예측해 본다
  double lat_margin    = 0.3;   // [m] 옆 차로 점유 판정 여유(두 차 반폭 합에 더한다)
  double ego_half_w    = 0.95;  // [m] 자차 반폭 (Ioniq5 폭 1.892 / 2)
  // 속도를 모르는 물체(카메라 분류가 안 된 옆/뒤 차 - 라이다만 잡혀 obstacle 로 들어오고
  // 속도 0 으로 나온다)는 "움직일 수 있다" 고 가정해서, 목표 차로의 이 범위 안에 있으면
  // 이동하지 않는다. 뒤쪽을 더 길게 잡는 건 뒤에서 빠르게 다가오는 차가 제일 위험해서다.
  double unknown_behind = 30.0; // [m]
  double unknown_ahead  = 12.0; // [m]
  double brake_accel   = 2.0;   // [m/s^2] 마감 감속에 쓰는 감속도
  double deadline_margin = 5.0; // [m] 차로 끝 앞 여유
  double lookahead     = 20.0;  // [m] 목표 오프셋을 읽을 앞쪽 지점 (후보경로가 그 값을 유지)
  double bus_margin    = 1.5;   // [m] 버스전용차로 경계까지 남겨야 할 최소 여유
};

// 한 차로(또는 버스전용차로 경계)의 (s, 오프셋) 곡선. 오프셋은 좌측 +.
struct LaneCurve {
  std::vector<double> s;
  std::vector<double> off;

  bool valid() const { return !s.empty(); }
  double startS() const { return s.front(); }
  double endS() const { return s.back(); }

  // 선형 보간. 범위 밖은 끝값으로 clamp 한다(외삽 안 함).
  double at(double q) const {
    if (q <= s.front()) return off.front();
    if (q >= s.back()) return off.back();
    const std::size_t hi = std::upper_bound(s.begin(), s.end(), q) - s.begin();
    const std::size_t lo = hi - 1;
    const double t = (q - s[lo]) / (s[hi] - s[lo]);
    return off[lo] + t * (off[hi] - off[lo]);
  }
};

// lane_profile.csv : 헤더 s,lane4,lane3,lane2,lane1,bus. 빈 칸은 그 차로가 그 s 에 없다는 뜻.
class LaneProfile {
 public:
  bool loaded() const { return curves_[0].valid() && curves_[3].valid(); }

  // lane: 1~4 = n차로, 0 = 버스전용차로 경계.
  const LaneCurve& curve(int lane) const { return curves_[index(lane)]; }
  bool has(int lane) const { return lane >= 0 && lane <= 4 && curves_[index(lane)].valid(); }

  bool load(const std::string& path) {
    for (auto& c : curves_) { c.s.clear(); c.off.clear(); }
    std::ifstream f(path);
    if (!f.is_open()) return false;
    std::string line;
    if (!std::getline(f, line)) return false;   // 헤더
    while (std::getline(f, line)) {
      if (line.empty()) continue;
      std::vector<std::string> cell;
      std::stringstream ss(line);
      std::string tok;
      while (std::getline(ss, tok, ',')) cell.push_back(tok);
      if (line.back() == ',') cell.push_back("");     // 끝이 빈 칸이면 getline 이 놓친다
      if (cell.size() < 6) continue;
      const double s = std::atof(cell[0].c_str());
      for (int c = 0; c < 5; ++c) {
        if (cell[c + 1].empty()) continue;
        curves_[c].s.push_back(s);
        curves_[c].off.push_back(std::atof(cell[c + 1].c_str()));
      }
    }
    return loaded();
  }

  // 이 표가 다루는 전체 s 범위: 4차로가 시작하는 곳 ~ 1차로가 끝나는 곳.
  double rangeStart() const { return curve(4).startS(); }
  double rangeEnd() const { return curve(1).endS(); }

 private:
  // lane 4,3,2,1 -> 0,1,2,3 / 버스(0) -> 4
  static int index(int lane) { return lane == 0 ? 4 : 4 - lane; }
  LaneCurve curves_[5];
};

// 지금 어느 차로에 "정착"했는지 기억하는 래칫. 4차로에서 시작한다.
class LaneTracker {
 public:
  void reset() { lane_ = 4; }
  int lane() const { return lane_; }
  bool done() const { return lane_ <= 1; }

  // s: 경로위치, d_actual: 자차의 실제 횡오프셋(좌측+). 바로 옆 차로 곡선의 현재 값과
  // settle_tol 안이면 그 차로로 확정한다. 한 번 확정하면 되돌리지 않는다.
  // 반환: 지금 향해 가야 할 차로 번호(이미 1차로면 1).
  int update(const LaneProfile& prof, double s, double d_actual, const MergeParams& p) {
    if (lane_ > 1) {
      const int next = lane_ - 1;
      if (prof.has(next) && std::fabs(d_actual - prof.curve(next).at(s)) <= p.settle_tol)
        lane_ = next;
    }
    return lane_ > 1 ? lane_ - 1 : 1;
  }

 private:
  int lane_ = 4;
};

// behavior::kNoLimit(behavior_core.hpp)과 같은 값. 이 헤더는 다른 planning 헤더에 안
// 얽히게 값만 복사해서 쓴다.
const double NO_LIMIT = 1e6;

// 지금 차로가 끝나기(remaining_dist=0) 전에 옆 차로로 넘어가 있어야 한다. 아직 못
// 넘었으면 남은 거리가 줄어들수록 허용속도를 낮춘다(멀면 무시되고 가까울수록 저절로
// 낮아지는 sqrt(2*a*d) - traffic_light_limit.py::allowed_speed 와 같은 방식).
inline double deadlineSpeedLimit(bool already_done, double remaining_dist,
                                 const MergeParams& p) {
  if (already_done) return NO_LIMIT;
  if (remaining_dist <= 0.0) return 0.0;
  const double d = remaining_dist - p.deadline_margin;
  if (d <= 0.0) return 0.0;
  return std::sqrt(2.0 * p.brake_accel * d);
}

// 옆 차로 물체 한 대의 경로 기준 상태 (s, 횡오프셋 d, 경로방향 속도 v_s[m/s], 반폭).
// speed_known=false 면 v_s 는 믿을 수 없다(카메라 분류가 안 된 라이다 물체 - 속도 0 으로 옴).
struct NpcState {
  double s = 0.0; double d = 0.0; double v_s = 0.0;
  double half_w = 0.9;
  bool speed_known = true;
};

// 목표 오프셋으로 넘어가도 되는가.
//  - 횡방향: 자차 반폭 + 물체 반폭 + 여유 안에 물체가 있으면 "그 차로에 있다"(차선에 걸쳐
//    있는 차도 잡는다. 예전엔 차로 폭/2 안만 봐서 걸친 차를 놓쳤다).
//  - 속도를 아는 물체: 차로 변경에 걸리는 merge_time 동안 매 순간의 종방향 거리가
//    default_space 밑으로 내려가거나 앞뒤가 뒤바뀌면(=지나쳐 가면) 거절. "지금은 비어
//    보여도 변경하는 3초 사이에 붙는" 경우를 잡는다.
//  - 속도를 모르는 물체: 움직일 수 있다고 보고 뒤 unknown_behind ~ 앞 unknown_ahead 안이면 거절.
inline bool gapAccepted(double target_offset, double s_ego, double v_ego,
                        const std::vector<NpcState>& npcs, const MergeParams& p) {
  for (const auto& n : npcs) {
    if (std::fabs(n.d - target_offset) > p.ego_half_w + n.half_w + p.lat_margin) continue;

    const double gap0 = n.s - s_ego;           // +면 앞, -면 뒤
    if (!n.speed_known) {
      if (gap0 > -p.unknown_behind && gap0 < p.unknown_ahead) return false;
      continue;
    }
    const double rel = n.v_s - v_ego;          // 물체가 자차 대비 앞으로 나가는 속도
    for (double t = 0.0; t <= p.merge_time + 1e-9; t += 0.25) {
      const double g = gap0 + rel * t;
      if (std::fabs(g) < p.default_space) return false;
      if ((gap0 > 0.0) != (g > 0.0)) return false;   // 앞뒤가 뒤바뀜(추월/추월당함)
    }
  }
  return true;
}

}  // namespace lane_merge
