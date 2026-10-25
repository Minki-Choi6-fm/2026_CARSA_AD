#pragma once
//
// npc_speed_filter : /Object_topic 의 타 차량 속도를 위치 기록으로 다시 구하고, 그 값을 믿어도 되는지 판정한다.
// ROS 비의존(시간은 초 단위 double 로 받는다). lane_merge 가 "속도 아는 차"로 다룰지 "속도 모르는 차"로
// 다룰지 가르는 데 쓴다.
//
// 배경 (2026-10-25, lap_light.bag 분석)
//   고속도로 진입 합류에서 옆 차로 차(id256)의 보고 속도가 1~73km/h 로 뒤집혔다. 원인은 입력 쪽이다.
//     - 위치가 0.2초(5Hz)마다만 바뀌고 그 사이 20Hz 메시지 3개는 같은 값이 반복된다.
//     - 차의 일부만 보일 때 박스가 커지며(길이 1.9 -> 4.7m, 폭 0.2 -> 0.7m) 중심이 움직인다.
//     - 박스 헤딩이 -91 -> -54 -> -76 도처럼 흔들린다.
//   인지 코드는 건드리지 않는다. planning 이 받는 쪽에서 방어한다:
//     1) 값이 직전과 완전히 같은 프레임(반복)은 기록에 넣지 않는다.
//     2) 최근 window_s 초 위치에 직선을 최소제곱으로 맞춰 속도를 구한다.
//     3) 기록이 모자라거나, 맞춤 잔차가 크거나, 박스 크기/헤딩이 크게 변하면 reliable=false 로 돌려준다.
//        (호출자는 이를 "속도 모름"으로 처리한다 = 보수적 가정)
//
// 한계: 속도는 메시지 도착 시각(벽시계) 기준이다. 시뮬 배속이 1 이 아니면 시뮬 기준 속도와 어긋난다.
//       인지의 보고 속도도 같은 기준이라 기존 동작과 같은 한계이고, 팀 방침(시뮬 배속 보정 삭제)을 따른다.
//
#include <algorithm>
#include <cmath>
#include <deque>
#include <unordered_map>

namespace npc_speed {

struct Params {
  double window_s       = 1.2;    // 속도 계산에 쓰는 최근 기록 길이 [s]
  int    min_samples    = 4;      // 서로 다른 값이 이만큼은 있어야 한다
  double min_span_s     = 0.6;    // 그 기록이 이만큼의 시간에 걸쳐 있어야 한다
  double stale_s        = 0.6;    // 이 시간 동안 값이 안 바뀌면(멈춘 채 반복) 믿지 않는다
  double max_resid_m    = 0.6;    // 직선 맞춤 잔차(RMS) 한도 [m]
  double max_len_change = 0.7;    // 기록 구간에서 박스 길이 변화 한도 [m] (차의 일부만 보이다 커지는 중)
  double max_wid_change = 0.35;   // 박스 폭 변화 한도 [m]
  double max_heading_dev_deg = 30.0;  // 최신 헤딩 대비 편차 한도 [deg]
  double max_speed_mps  = 60.0;   // 이보다 빠르게 나오면 오류로 본다
  double drop_after_s   = 1.5;    // 이만큼 안 보인 물체의 기록은 버린다
  // 신뢰 조건이 이만큼 연속으로 유지돼야 reliable 로 인정한다(깜빡임 방지). 믿을 수 없게 되면 바로 해제한다.
  // (bag: id256 이 신뢰/불신을 한 프레임씩 오가서 합류 판단이 앞으로/뒤로 뒤집힐 수 있었다)
  double confirm_s      = 0.4;
  // 신뢰하지 못하더라도(잔차 큼/박스 변화/헤딩 흔들림) 위치 기록이 이만큼 있으면 "대략의 속도"는 돌려준다.
  // 방향과 크기는 대체로 맞고 오차만 크기 때문에, 호출자는 이 값을 중심으로 큰 오차(rough_sigma)를 두고 판단한다.
  // (완전히 모른다고 가정하면 0.7~1.3배 속도가 동시에 안전해야 해서 거의 정지하는 계획이 나왔다: lap_merge_2.bag)
  int    rough_min_samples = 3;
  double rough_min_span_s  = 0.3;   // 갱신 간격 0.2초 x 2 = 0.4초에서 도착 시각 흔들림(+-0.05초)을 뺀 값
  double rough_sigma_min   = 4.0;   // [m/s]
  double rough_sigma_max   = 10.0;  // [m/s]
};

struct Obs {
  double x = 0.0, y = 0.0;          // 전역 위치 [m]
  double len = 0.0, wid = 0.0;      // 박스 크기 [m]
  double heading_deg = 0.0;         // 박스 헤딩 [deg]
};

struct Estimate {
  bool reliable = false;
  double vx = 0.0, vy = 0.0;        // 전역 속도 [m/s] (reliable 일 때만 의미 있음)
  const char* why = "none";         // 믿지 않는 이유 (진단용)
  // 대략의 속도: 믿지는 못해도 위치 기록으로 구한 값과 그 오차. reliable 이면 has_rough 도 true 이다.
  bool has_rough = false;
  double rvx = 0.0, rvy = 0.0;      // [m/s]
  double rsigma = 0.0;              // [m/s] 오차 크기 (이 범위까지 틀릴 수 있다고 본다)
};

class NpcSpeedFilter {
 public:
  explicit NpcSpeedFilter(const Params& p = Params()) : p_(p) {}

  // 물체 하나의 관측을 넣고 현재 추정을 돌려준다. t 는 도착 시각 [s].
  Estimate update(int id, double t, const Obs& o) {
    Track& tr = tracks_[id];
    tr.last_seen = t;
    if (tr.samples.empty() || differs(tr.samples.back().o, o)) {
      tr.samples.push_back({t, o});
      tr.last_change = t;
    }
    while (tr.samples.size() > 1 && t - tr.samples.front().t > p_.window_s) tr.samples.pop_front();
    Estimate e = estimate(tr, t);
    if (!e.reliable) {
      tr.reliable_since = -1.0;
    } else {
      if (tr.reliable_since < 0.0) tr.reliable_since = t;
      if (t - tr.reliable_since < p_.confirm_s) { e.reliable = false; e.why = "confirm"; }
    }
    return e;
  }

  // 오래 안 보인 물체의 기록을 버린다.
  void prune(double t) {
    for (auto it = tracks_.begin(); it != tracks_.end();) {
      if (t - it->second.last_seen > p_.drop_after_s) it = tracks_.erase(it);
      else ++it;
    }
  }

  void clear() { tracks_.clear(); }
  std::size_t size() const { return tracks_.size(); }

 private:
  struct Sample { double t; Obs o; };
  struct Track {
    std::deque<Sample> samples;
    double last_seen = 0.0;
    double last_change = 0.0;
    double reliable_since = -1.0;   // 신뢰 조건이 연속으로 만족된 시작 시각 (-1: 지금 불만족)
  };

  static double wrapDeg(double a) {
    while (a > 180.0) a -= 360.0;
    while (a < -180.0) a += 360.0;
    return a;
  }

  static bool differs(const Obs& a, const Obs& b) {
    const double e = 1e-6;
    return std::fabs(a.x - b.x) > e || std::fabs(a.y - b.y) > e || std::fabs(a.len - b.len) > e ||
           std::fabs(a.wid - b.wid) > e || std::fabs(a.heading_deg - b.heading_deg) > e;
  }

  Estimate estimate(const Track& tr, double t) const {
    Estimate e;
    const auto& s = tr.samples;
    const double n = static_cast<double>(s.size());
    const double span = s.empty() ? 0.0 : s.back().t - s.front().t;

    // 직선 맞춤은 대략의 속도에도 필요하다 (기록 3개, 0.4초부터).
    double slope[2] = {0.0, 0.0}, resid[2] = {0.0, 0.0};
    bool fitted = false;
    const bool fresh = (t - tr.last_change) <= p_.stale_s;
    if (static_cast<int>(s.size()) >= p_.rough_min_samples && span >= p_.rough_min_span_s && fresh) {
      double mt = 0.0;
      for (const auto& q : s) mt += q.t;
      mt /= n;
      double var = 0.0;
      for (const auto& q : s) var += (q.t - mt) * (q.t - mt);
      if (var > 1e-9) {
        for (int k = 0; k < 2; ++k) {
          double mv = 0.0;
          for (const auto& q : s) mv += (k == 0 ? q.o.x : q.o.y);
          mv /= n;
          double cov = 0.0;
          for (const auto& q : s) cov += (q.t - mt) * ((k == 0 ? q.o.x : q.o.y) - mv);
          slope[k] = cov / var;
          double ss = 0.0;
          for (const auto& q : s) {
            const double r = (k == 0 ? q.o.x : q.o.y) - (mv + slope[k] * (q.t - mt));
            ss += r * r;
          }
          resid[k] = std::sqrt(ss / n);
        }
        fitted = true;
      }
    }
    const double speed = std::hypot(slope[0], slope[1]);
    const double res = std::max(resid[0], resid[1]);
    if (fitted && speed <= p_.max_speed_mps) {
      e.has_rough = true;
      e.rvx = slope[0];
      e.rvy = slope[1];
      e.rsigma = std::min(p_.rough_sigma_max,
                          std::max(p_.rough_sigma_min, 3.0 + 4.0 * res / std::max(span, 0.5)));
    }

    if (static_cast<int>(s.size()) < p_.min_samples) { e.why = "samples"; return e; }
    if (span < p_.min_span_s) { e.why = "span"; return e; }
    if (!fresh) { e.why = "stale"; return e; }
    if (!fitted) { e.why = "span"; return e; }
    if (res > p_.max_resid_m) { e.why = "resid"; return e; }

    double lmin = s.front().o.len, lmax = lmin, wmin = s.front().o.wid, wmax = wmin, hdev = 0.0;
    for (const auto& q : s) {
      lmin = std::min(lmin, q.o.len); lmax = std::max(lmax, q.o.len);
      wmin = std::min(wmin, q.o.wid); wmax = std::max(wmax, q.o.wid);
      hdev = std::max(hdev, std::fabs(wrapDeg(q.o.heading_deg - s.back().o.heading_deg)));
    }
    if (lmax - lmin > p_.max_len_change || wmax - wmin > p_.max_wid_change) { e.why = "box"; return e; }
    if (hdev > p_.max_heading_dev_deg) { e.why = "heading"; return e; }
    if (speed > p_.max_speed_mps) { e.why = "speed"; return e; }

    e.reliable = true;
    e.vx = slope[0];
    e.vy = slope[1];
    e.why = "ok";
    return e;
  }

  Params p_;
  std::unordered_map<int, Track> tracks_;
};

}  // namespace npc_speed
