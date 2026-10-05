#pragma once
// road_core : 전역경로 웨이포인트별 차로 정보 조회 (ROS 비의존)
//
//   map/lane_table.csv (build_lane_table.py 가 만든다)
//        └─> LaneTable::load() -> offsetAllowed(표, 오프셋, 구간)
//
// 사용법
//   road::LaneTable t;
//   t.load(path);
//   std::size_t i0 = t.nearestIndex(x0, y0), i1 = t.nearestIndex(x1, y1);
//   bool ok = road::offsetAllowed(t, offset, i0, i1);   // offset: 좌측 +

#include <string>
#include <vector>
#include <fstream>
#include <sstream>
#include <cstdlib>
#include <cmath>
#include <limits>
#include <algorithm>

namespace road {

const std::size_t kNoIndex = static_cast<std::size_t>(-1);

// 옆 차로 없이 비켜갈 수 있는 기본 거리 [m]
const double kNudgeMax = 2.0;

struct LaneInfo {
  double x           = 0.0;
  double y           = 0.0;
  bool   right_ok    = false;
  bool   left_ok     = false;
  int    ego_lane    = -1;
  double road_width  = 0.0;
  int    zone        = 0;
  double left_nudge  = kNudgeMax;
  double right_nudge = kNudgeMax;
};

const int kZoneNormal = 0;
const int kZoneTunnel = 1;

class LaneTable {
 public:
  bool loaded() const { return !rows_.empty(); }
  std::size_t size() const { return rows_.size(); }

  bool load(const std::string& csv_path) {
    rows_.clear();
    std::ifstream f(csv_path);
    if (!f.is_open()) return false;

    std::string line;
    if (!std::getline(f, line)) return false;

    while (std::getline(f, line)) {
      if (line.empty()) continue;
      std::stringstream ss(line);
      std::string idx, sx, sy, r, l, lane, width, zone, link, ln, rn;
      if (!std::getline(ss, idx,   ',')) continue;
      if (!std::getline(ss, sx,    ',')) continue;
      if (!std::getline(ss, sy,    ',')) continue;
      if (!std::getline(ss, r,     ',')) continue;
      if (!std::getline(ss, l,     ',')) continue;
      if (!std::getline(ss, lane,  ',')) continue;
      if (!std::getline(ss, width, ',')) continue;
      if (!std::getline(ss, zone, ',')) zone = "0";
      std::getline(ss, link, ',');
      const bool has_nudge = std::getline(ss, ln, ',') && std::getline(ss, rn, ',');

      LaneInfo v;
      v.x           =  std::atof(sx.c_str());
      v.y           =  std::atof(sy.c_str());
      v.right_ok    = (std::atoi(r.c_str()) != 0);
      v.left_ok     = (std::atoi(l.c_str()) != 0);
      v.ego_lane    =  std::atoi(lane.c_str());
      v.road_width  =  std::atof(width.c_str());
      v.zone        =  std::atoi(zone.c_str());
      v.left_nudge  = has_nudge ? std::atof(ln.c_str()) : kNudgeMax;
      v.right_nudge = has_nudge ? std::atof(rn.c_str()) : kNudgeMax;
      rows_.push_back(v);
    }
    computeSpacing();
    return !rows_.empty();
  }

  // 거리 [m] -> 웨이포인트 개수 (올림)
  std::size_t indexSpan(double meters) const {
    if (spacing_ <= 1e-6) return 0;
    const double n = std::ceil(meters / spacing_);
    return (n < 0.0) ? 0u : static_cast<std::size_t>(n);
  }

  // 범위 밖이면 "옆 차로 없음"
  LaneInfo at(std::size_t i) const {
    if (i >= rows_.size()) return LaneInfo();
    return rows_[i];
  }

  // max_dist 보다 멀면 kNoIndex
  std::size_t nearestIndex(double x, double y, double max_dist = 3.0) const {
    if (rows_.empty()) return kNoIndex;
    std::size_t best = 0;
    double best_d2 = std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < rows_.size(); ++i) {
      const double dx = rows_[i].x - x;
      const double dy = rows_[i].y - y;
      const double d2 = dx * dx + dy * dy;
      if (d2 < best_d2) { best_d2 = d2; best = i; }
    }
    if (best_d2 > max_dist * max_dist) return kNoIndex;
    return best;
  }

  bool spanHasRightLane(std::size_t i0, std::size_t i1) const {
    return spanAll(i0, i1, true);
  }
  bool spanHasLeftLane(std::size_t i0, std::size_t i1) const {
    return spanAll(i0, i1, false);
  }

  bool spanAnyZone(std::size_t i0, std::size_t i1, int zone) const {
    return spanZone(i0, i1, zone, false);
  }
  bool spanAllZone(std::size_t i0, std::size_t i1, int zone) const {
    return spanZone(i0, i1, zone, true);
  }

  // 구간 [i0, i1] 에서 옆 차로 없이 비켜갈 수 있는 거리 중 가장 좁은 값
  double spanNudge(std::size_t i0, std::size_t i1, bool left) const {
    if (rows_.empty()) return kNudgeMax;
    if (i0 > i1) std::swap(i0, i1);
    if (i0 >= rows_.size()) return kNudgeMax;
    if (i1 >= rows_.size()) i1 = rows_.size() - 1;
    double m = std::numeric_limits<double>::infinity();
    for (std::size_t i = i0; i <= i1; ++i)
      m = std::min(m, left ? rows_[i].left_nudge : rows_[i].right_nudge);
    return m;
  }

 private:
  void computeSpacing() {
    double sum = 0.0;
    std::size_t cnt = 0;
    for (std::size_t i = 1; i < rows_.size(); ++i) {
      const double dx = rows_[i].x - rows_[i - 1].x;
      const double dy = rows_[i].y - rows_[i - 1].y;
      const double d = std::sqrt(dx * dx + dy * dy);
      if (d > 1e-3 && d < 5.0) { sum += d; ++cnt; }
    }
    spacing_ = (cnt > 0) ? sum / static_cast<double>(cnt) : 0.0;
  }

  bool spanZone(std::size_t i0, std::size_t i1, int zone, bool need_all) const {
    if (rows_.empty()) return false;
    if (i0 > i1) std::swap(i0, i1);
    if (i0 >= rows_.size()) return false;
    if (i1 >= rows_.size()) i1 = rows_.size() - 1;
    for (std::size_t i = i0; i <= i1; ++i) {
      const bool hit = (rows_[i].zone == zone);
      if (need_all && !hit) return false;
      if (!need_all && hit) return true;
    }
    return need_all;
  }

  bool spanAll(std::size_t i0, std::size_t i1, bool right) const {
    if (rows_.empty()) return false;
    if (i0 > i1) std::swap(i0, i1);
    if (i0 >= rows_.size()) return false;
    if (i1 >= rows_.size()) i1 = rows_.size() - 1;
    for (std::size_t i = i0; i <= i1; ++i) {
      if (right ? !rows_[i].right_ok : !rows_[i].left_ok) return false;
    }
    return true;
  }

  std::vector<LaneInfo> rows_;
  double spacing_ = 0.0;
};

inline bool isNudge(double offset) {
  return std::fabs(offset) <= kNudgeMax;
}

// 차로 안 비켜가기(표의 nudge 이하)면 허용, 넘으면 그쪽 차로가 구간 내내 있어야 허용
inline bool offsetAllowed(const LaneTable& t, double offset,
                          std::size_t i0, std::size_t i1) {
  const bool left = offset > 0.0;
  if (std::fabs(offset) <= t.spanNudge(i0, i1, left)) return true;
  return left ? t.spanHasLeftLane(i0, i1) : t.spanHasRightLane(i0, i1);
}

}  // namespace road
