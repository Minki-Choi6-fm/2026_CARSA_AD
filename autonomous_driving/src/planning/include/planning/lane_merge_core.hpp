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
  // 마감(차로 끝) 상한은 이제 "합류가 막혀 있는 동안의 비상 제동" 용이다 (2026-10-01).
  // 합류가 가능하면 이 상한을 안 건다(lattice). 그래서 감속도를 크게 잡아 끝에 거의 다 가서야 걸린다.
  double brake_accel   = 4.5;   // [m/s^2] 마감 감속에 쓰는 감속도
  double deadline_margin = 3.0; // [m] 차로 끝 앞 여유
  // 마감 margin 안에서 이 속도까지는 허용한다 [m/s]. 기본 0 = margin 에서 완전 정지.
  // (옆 차로로 갈 수 있을 때는 lattice 가 이 상한 자체를 풀어서 가속하므로 여기서 기게 하지 않는다.)
  double creep_speed   = 0.0;
  double stop_dist     = 1.0;   // [m] 차로 끝까지 이만큼 남으면 기지 않고 선다
  double lookahead     = 20.0;  // [m] 목표 오프셋을 읽을 앞쪽 지점 (후보경로가 그 값을 유지)
  double bus_margin    = 1.5;   // [m] 버스전용차로 경계까지 남겨야 할 최소 여유

  // --- 시간 기반 양보 판단 (yieldSpeed) ---
  double v_cap          = 27.8; // [m/s] 후보 속도 상한 (고속도로 최고속도)
  double v_step         = 2.0;  // [m/s] 후보 속도 간격
  double a_go           = 2.0;  // [m/s^2] 가속 가정
  double a_brake        = 3.0;  // [m/s^2] 감속 가정
  double horizon        = 8.0;  // [s] 6.0 -> 8.0 (2026-10-25): 기다림을 4.5초까지 보려면 그 뒤 합류가 끝나는 시점까지 봐야 한다
  double dt             = 0.25; // [s]
  double ego_half_len   = 2.4;  // [m]
  double npc_half_len   = 2.2;  // [m]
  double headway_s      = 0.4;  // [s] 종방향 여유 = gap_base + headway_s * 자차속도
  double gap_base       = 2.0;  // [m]
  double min_move_speed = 1.0;  // [m/s] 이보다 낮은 양보속도면 이동하지 않고 현재 차로 유지

  // --- 고속도로 합류 개선 (2026-10-25, lap_light.bag: 진입 중 옆 차로 차 id256 과 접촉 추정) ---
  // 기다림 탐색 범위. 옆 차와의 접근 속도가 8m/s 로 줄면 "먼저 지나간 뒤 합류"에 약 4.5초가 걸리는데
  // 예전 탐색(1초 단위, 최대 3초)으로는 계획을 못 찾았다.
  double wait_step      = 0.5;  // [s]
  double wait_max       = 4.5;  // [s]
  // 상대 앞으로 들어가는 계획(= 합류가 끝났을 때 내가 상대보다 앞)은 필요 간격에 이만큼 더 둔다.
  double ahead_margin   = 5.0;  // [m]
  // 속도를 아는 차도 추정 오차가 있다. 이 값만큼 빠르거나 느린 경우까지 모두 안전해야 계획으로 인정한다.
  double known_v_sigma  = 2.0;  // [m/s]
  // 속도를 모르는 차는 0.7, 1.0, 1.3 x 자차속도 로 움직인다고 보고 전부 안전해야 한다.
  // (예전에는 "자차와 같은 속도" 하나만 가정해서, 앞에 있는 느린 차를 내가 따라잡는 경우를 놓쳤다.)
  // 단 속도를 모르는 차는 옆으로 겹치기 시작한 뒤 이 시간[s] 동안만 검사한다. 합류가 끝난 뒤의 앞차 간격은
  // ACC 몫이고, 그 뒤까지 최악 속도로 보면 멀리 있는 차 하나 때문에 크게 감속하게 된다.
  double unknown_check_s = 1.5;
  // 차로 끝 마감 가드: 합류를 시작하기 전에 기다리느라 지나가는 거리 + 이 길이가 마감까지 남은 거리 안에 들어와야
  // 우선 선택한다. 길이 = max(min_finish_len, 0.5 * 자차속도 * merge_time) (lattice 의 합류 곡선 길이 근사).
  double min_finish_len = 20.0; // [m]
  // "속도가 느려서 뒤로 들어가기"로 정했으면 이 시간 동안은 "앞으로 들어가기"로 번복하지 않는다 (lattice_planner 가 사용).
  double commit_s       = 1.0;  // [s] 2.0 -> 1.0 (2026-10-26: 느린 속도를 붙잡던 문제. 이제는 옆 이동만 막고 속도는 새 계획을 따른다)
  // 계획 속도의 하한 = 자차속도 x 이 비율. 이보다 더 줄여야만 안전한 계획은 "계획 없음"으로 본다.
  // (lap_merge_2.bag: 입구에서 v=1.8m/s(6km/h) 계획이 나와 54 -> 32km/h 로 줄었다)
  double min_plan_speed_ratio = 0.5;
  // 계획 고르기: 속도 손실이 가장 적은 계획을 고른다. 손실 = (자차속도 대비 줄이는 비율) x (대기 + merge_time) + wait_cost x 대기.
  // 같은 손실이면 대기가 짧은 쪽. (예전에는 "대기가 짧은 것 먼저"라서 대기 1초 + 6km/h 가 대기 2초 + 50km/h 보다 먼저 뽑혔다.)
  double wait_cost      = 0.15; // [s/s]

  // --- 고속도로 입구 (2026-10-26, hw_1.bag / 3개 bag 공통: 입구 옆 차로에 두 대가 서 있다가 출발) ---
  // 입구 구간 = 차로표 시작(rangeStart)부터 entry_len[m]. 이 안에서만 아래 두 가지를 적용한다.
  double entry_len      = 130.0;  // [m]
  // 1) 내 뒤나 나란히(내 앞 starter_ahead_max 이내) 있고 속도가 starter_max_speed 이하인 목표 차로 차는
  //    "정지에서 starter_accel 로 출발하는 차"로 예측한다 (예전: 속도 모름 -> 내 속도의 0.7~1.3배 가정 -> 계획 없음).
  double starter_accel     = 3.0;   // [m/s^2]
  double starter_max_speed = 5.6;   // [m/s] 20km/h
  double starter_ahead_max = 3.0;   // [m]
  // 2) 합류를 시작했으면 번복하지 않는다. 단 목표 차로 차가 종방향 abort_gap 이내이고 옆으로 겹치면 예외.
  double abort_gap         = 8.0;   // [m]
  // 속도를 모르거나(unknown) 대략만 아는(rough) 차의 가정 속도 상한 [m/s] (2026-10-26).
  // lap_merge_5.bag: 방금 앞지른 차(N326)가 분류를 잃고 정적 물체로 내 뒤 13~20m 에 남았는데, "내 속도의 1.3배로
  // 따라올 수 있다"고 가정해서 왼쪽 차로가 비었는데도 6초간 대기/계획 없음이 이어졌다. 대회 시나리오 차량의 실측 속도는
  // 대체로 70km/h 이하였다. 속도를 믿을 수 있는(known) 차에는 적용하지 않는다.
  double npc_speed_cap     = 20.0;  // [m/s] 72km/h
  double moving_offset     = 0.8;   // [m] 차로 중심에서 이만큼 옆으로 벗어났으면 "합류 중"으로 본다

  // --- 합류 안정화 (2026-10-29, lap_merge_2/5, tangent_1931 등 12개 bag 분석) ---
  // 합류 이동 결정을 번복하지 않는 기준. 예전에는 위 moving_offset(0.8 m) 이상 벗어난 뒤부터만 번복을 막아서, 그 전(첫 1초)에는 양보 계획이
  // 한 번 흔들리면 바로 원 차로로 돌아갔다(25 m 앞 경로가 "다음 차로 <-> 유지"로 0.1~0.5초마다 15~23번 뒤집힘, 한 단계에 7~16초).
  // 이만큼만 벗어나도 임박 충돌이 아니면 계속 간다. 또 이동 계획이 나온 뒤 move_commit_s 동안은 이동을 유지한다.
  double commit_offset     = 0.25;  // [m]
  double move_commit_s     = 1.5;   // [s]
  // 필요 간격의 속도 항을 "뒤에 서는 쪽의 속도"로 잰다 (true). 예전에는 항상 자차 속도 x headway_s 라서, 자차가 훨씬 빠르게 상대를 앞질러
  // 들어가는 계획에도 100km/h 기준 약 11 m 를 더 요구했다(앞질러 들어가기 계획이 거의 안 나와 속도를 죽이고 뒤로 들어감).
  // 앞질러 들어가면 합류 뒤 뒤에 남는 쪽은 상대이므로 상대 속도로 잰다. false 면 예전 동작.
  bool relative_headway    = true;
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
  if (remaining_dist <= p.stop_dist) return 0.0;
  const double d = remaining_dist - p.deadline_margin;
  const double brake = d > 0.0 ? std::sqrt(2.0 * p.brake_accel * d) : 0.0;
  return std::max(brake, p.creep_speed);
}

// 옆 차로 물체 한 대의 경로 기준 상태 (s, 횡오프셋 d, 경로방향 속도 v_s[m/s], 반폭).
// speed_known=false 면 v_s 는 믿을 수 없다(카메라 분류가 안 된 라이다 물체 - 속도 0 으로 옴).
struct NpcState {
  double s = 0.0; double d = 0.0; double v_s = 0.0;
  double half_w = 0.9;
  bool speed_known = true;
  // 속도를 믿지는 못하지만 위치 기록으로 구한 대략의 값(v_s)과 오차(v_sigma)가 있다 (speed_known=false 일 때만 의미).
  // 이때는 "완전히 모름"(비율 가정) 대신 v_s 를 중심으로 +-v_sigma 를 가정한다.
  bool rough = false;
  double v_sigma = 0.0;
  // > 0 이면 "정지/저속에서 이 가속도[m/s^2]로 출발하는 차"로 예측한다 (고속도로 입구에 서 있다 출발하는 두 대).
  // 속도는 v_s(없으면 0)에서 시작해 이 가속도로 늘어나고, 속도 상한은 MergeParams::v_cap.
  double accel = 0.0;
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

// 양보 계획: "언제부터 옆으로 움직이고, 그동안 몇 m/s 로 가는가".
//   wait  : 지금 현재 차로를 유지하며 기다릴 시간 [s]. 0 이면 지금 바로 옆으로 붙는다.
//   v     : 그 계획에서 가는 속도 [m/s] (후보 속도 상한 이내).
//   found : false 면 horizon 안에 안 겹치는 계획이 없다(예: 정지한 차가 옆 차로를 막고 있다).
//   clear : 목표 차로에 비교할 물체가 없다 (바로 합류해도 된다).
//   ahead : 이 계획이 끝났을 때 내가 상대(들)보다 앞이다 (= 앞으로 들어가기). clear 면 true.
struct YieldPlan {
  double v = 0.0;
  double wait = 0.0;
  bool found = true;
  bool clear = false;
  bool ahead = false;
};

// 말씀 그대로의 동작이 이 탐색 하나에서 나온다.
//  - 내가 더 빠르고 옆에 차가 있으면: 먼저 지나간 뒤(wait>0, 높은 v) 앞으로 합류하는 계획이 안 겹친다.
//  - 상대가 더 빠르거나 바로 옆에 같은 속도로 있으면: 속도를 줄이고 몇 초 기다렸다가 그 차 뒤로 붙는
//    계획(wait>0, 낮은 v)만 안 겹친다.
// 2026-10-25 변경: 계획은 "속도 손실이 가장 적은 것"을 고른다(손실 정의는 MergeParams::wait_cost 참고). 같으면 대기가 짧은 쪽.
// (이전: wait 가 가장 작은 계획을 먼저 고르고 그 안에서 v 가 가장 큰 것)
//
// 2026-10-25 변경 (고속도로 진입 합류 개선):
//  1) 기다림 탐색을 wait_step(0.5초) 단위, wait_max(4.5초)까지 확장했다.
//  2) 앞으로 들어가는 계획(끝났을 때 내가 상대보다 앞)은 필요 간격에 ahead_margin(5m)을 더 요구한다.
//  3) 상대 속도가 불확실하다고 보고 여러 속도 가정이 "전부" 안전해야 계획으로 인정한다.
//       - 속도를 아는 차: 보고 속도 -sigma, 보고 속도, +sigma (known_v_sigma, 기본 2m/s)
//       - 속도를 모르는 차: 대략의 속도(rough)가 있으면 그 값 -sigma, 그 값, +sigma, 없으면 0.7, 1.0, 1.3 x 자차속도
//         (둘 다 npc_speed_cap 을 넘지 않게 자른다)
//         (옆으로 겹친 뒤 unknown_check_s 동안만 검사)
//     (예전에는 속도를 모르는 차를 "자차와 같은 속도"로만 가정했다. 그러면 앞에 있는 느린 차를 내가
//      따라잡는 경우를 놓쳐서, 18m 앞 옆 차로 차 뒤로 합류하겠다고 판단했지만 실제로는 나란히 되었다.)
//  4) dist_to_deadline(차로 끝까지 남은 거리)이 주어지면, 합류를 시작하기 전 기다리느라 가는 거리가 마감
//     안에 들어오는 계획을 먼저 고른다. 그런 계획이 하나도 없으면 예전처럼 마감을 무시하고 고른다
//     (마감 감속은 deadlineSpeedLimit 이 따로 건다).
//
// 횡이동은 시간이 아니라 "기다린 뒤 간 거리"에 비례한다(서 있으면 옆으로 안 간다): 전이 길이
// L = max(v_ego * merge_time, 15m) 동안 smoothstep 으로 d_from -> d_to.
// 목표 차로에 물체가 없으면 (v_cap, wait 0, clear).
inline YieldPlan yieldPlan(double d_from, double d_to, double s_ego, double v_ego,
                           const std::vector<NpcState>& npcs, const MergeParams& p,
                           double dist_to_deadline = std::numeric_limits<double>::infinity()) {
  YieldPlan plan;
  plan.v = p.v_cap;
  const double L = std::max(v_ego * p.merge_time, 15.0);
  const double L_finish = std::max(p.min_finish_len, 0.5 * v_ego * p.merge_time);
  const int steps = static_cast<int>(p.horizon / p.dt) + 1;
  const double lat_sep = p.ego_half_w + p.lat_margin;

  // 목표 차로에 있는 물체만 본다 (같은 차로 뒤에서 오는 차까지 보면 항상 막힌다).
  struct Hyp { double v; double a; };
  struct Target { NpcState n; std::vector<Hyp> hyp; double nominal; double nominal_a; };
  std::vector<Target> target;
  static const double kUnknownFactors[] = {0.7, 1.0, 1.3};
  for (const auto& n : npcs) {
    if (std::fabs(n.d - d_to) > lat_sep + n.half_w) continue;
    Target t;
    t.n = n;
    t.nominal_a = 0.0;
    if (n.accel > 0.0) {
      // 출발하는 차: 지금 속도(없으면 0)로 계속 가거나, 최대 accel 로 가속한다. 둘 다 안전해야 한다.
      const double v0 = (n.speed_known || n.rough) ? std::max(n.v_s, 0.0) : 0.0;
      t.nominal = v0;
      t.nominal_a = n.accel;
      t.hyp = {{v0, 0.0}, {v0, n.accel}};
    } else if (n.speed_known) {
      t.nominal = std::max(n.v_s, 0.0);
      t.hyp = {{std::max(n.v_s - p.known_v_sigma, 0.0), 0.0}, {t.nominal, 0.0}, {n.v_s + p.known_v_sigma, 0.0}};
    } else if (n.rough) {
      const double sg = std::max(n.v_sigma, p.known_v_sigma);
      const double cap = p.npc_speed_cap;
      t.nominal = std::min(std::max(n.v_s, 0.0), cap);
      t.hyp = {{std::min(std::max(n.v_s - sg, 0.0), cap), 0.0}, {t.nominal, 0.0}, {std::min(n.v_s + sg, cap), 0.0}};
    } else {
      t.nominal = std::min(v_ego, p.npc_speed_cap);
      for (double f : kUnknownFactors) t.hyp.push_back({std::min(f * v_ego, p.npc_speed_cap), 0.0});
    }
    target.push_back(t);
  }
  if (target.empty()) {
    plan.clear = true;
    plan.ahead = true;
    return plan;
  }

  // 상대 차의 t 초 뒤 종방향 위치: 속도 v 에서 가속도 a 로 (속도 상한 v_cap).
  auto npos = [&](double s0, double v, double a, double t) {
    if (a <= 1e-9) return s0 + v * t;
    const double v_top = std::max(p.v_cap, v);
    const double t_top = (v_top - v) / a;
    if (t <= t_top) return s0 + v * t + 0.5 * a * t * t;
    return s0 + v * t_top + 0.5 * a * t_top * t_top + v_top * (t - t_top);
  };

  auto traveled = [&](double v_c, double t) {
    if (v_c >= v_ego) {
      const double t_acc = (v_c - v_ego) / p.a_go;
      if (t <= t_acc) return v_ego * t + 0.5 * p.a_go * t * t;
      return v_ego * t_acc + 0.5 * p.a_go * t_acc * t_acc + v_c * (t - t_acc);
    }
    const double t_dec = (v_ego - v_c) / p.a_brake;
    if (t <= t_dec) return v_ego * t - 0.5 * p.a_brake * t * t;
    return v_ego * t_dec - 0.5 * p.a_brake * t_dec * t_dec + v_c * (t - t_dec);
  };

  auto feasible = [&](double v_c, double wait, bool use_deadline, bool* ends_ahead) {
    const double trav_wait = traveled(v_c, wait);
    if (use_deadline && trav_wait + L_finish > dist_to_deadline) return false;
    const double s_end = s_ego + traveled(v_c, p.horizon);
    bool all_ahead = true;
    for (const auto& tg : target)
      if (npos(tg.n.s, tg.nominal, tg.nominal_a, p.horizon) >= s_end) all_ahead = false;   // 상대가 앞이면 "앞으로 들어가기"가 아니다
    const double gap_fixed = p.ego_half_len + p.npc_half_len + p.gap_base;
    const double ego_headway = p.headway_s * std::max(v_c, v_ego);
    std::vector<double> first_overlap(target.size(), -1.0);   // 목표 차로의 각 물체와 옆으로 겹치기 시작한 시각
    for (int k = 0; k < steps; ++k) {
      const double t = k * p.dt;
      const double trav = traveled(v_c, t);
      const double u = t < wait ? 0.0 : std::min(1.0, (trav - trav_wait) / L);
      const double d_e = d_from + (d_to - d_from) * (u * u * (3.0 - 2.0 * u));
      const double s_e = s_ego + trav;
      for (std::size_t i = 0; i < target.size(); ++i) {
        const auto& tg = target[i];
        if (std::fabs(tg.n.d - d_e) >= lat_sep + tg.n.half_w) continue;   // 아직 옆 차로에 안 들어갔다
        if (first_overlap[i] < 0.0) first_overlap[i] = t;
        if (!tg.n.speed_known && tg.n.accel <= 0.0 && t > first_overlap[i] + p.unknown_check_s + 1e-9) continue;   // 속도 모르는 차는 겹침 직후만 본다
        for (const auto& h : tg.hyp) {
          const bool ahead_h = s_end > npos(tg.n.s, h.v, h.a, p.horizon);
          const double n_s = npos(tg.n.s, h.v, h.a, t);
          // 간격의 속도 항: 지금 이 순간 뒤에 있는 쪽이 앞차와 지킬 시간 간격. 상대가 앞이면 자차(뒤), 상대가 뒤면 상대 속도.
          double headway = ego_headway;
          if (p.relative_headway && n_s < s_e)
            headway = p.headway_s * std::min(std::max(h.v + h.a * t, 0.0), std::max(p.v_cap, h.v));
          const double need = gap_fixed + headway + (ahead_h ? p.ahead_margin : 0.0);
          if (std::fabs(n_s - s_e) < need) return false;
        }
      }
    }
    if (ends_ahead) *ends_ahead = all_ahead;
    return true;
  };

  const double v_floor = std::max(p.min_move_speed, p.min_plan_speed_ratio * v_ego);
  const double v_ref = std::max(v_ego, 1.0);
  for (int pass = 0; pass < 2; ++pass) {
    const bool use_deadline = (pass == 0);
    if (!use_deadline && !std::isfinite(dist_to_deadline)) break;
    bool have = false;
    double best_loss = std::numeric_limits<double>::infinity();
    YieldPlan best;
    for (double wait = 0.0; wait <= p.wait_max + 1e-9; wait += p.wait_step)
      for (double v = p.v_cap; v >= v_floor - 1e-9 && v > 0.0; v -= p.v_step) {
        bool ahead = false;
        if (!feasible(v, wait, use_deadline, &ahead)) continue;
        const double loss = std::max(v_ego - v, 0.0) / v_ref * (wait + p.merge_time) + p.wait_cost * wait;
        if (loss < best_loss - 1e-9) {
          best_loss = loss;
          best.v = v; best.wait = wait; best.ahead = ahead; best.found = true;
          have = true;
        }
      }
    if (have) return best;
  }
  plan.found = false;
  plan.v = 0.0;
  plan.wait = p.horizon;
  return plan;
}

}  // namespace lane_merge
