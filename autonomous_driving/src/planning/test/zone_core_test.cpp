#include <gtest/gtest.h>
#include <fstream>
#include <string>
#include <utility>
#include <vector>
#include "planning/road_core.hpp"
#include "planning/zone_core.hpp"

namespace {

// 임시 lane_table.csv. rows = 각 웨이포인트의 zone 값.
// 웨이포인트를 x축 위 1m 간격으로 둔다.
std::string writeZoneTable(const std::vector<int>& zones) {
  const std::string path = "/tmp/lane_table_zone_test.csv";
  std::ofstream f(path);
  f << "waypoint_idx,x,y,right_ok,left_ok,ego_lane,road_width,zone,link_id\n";
  for (std::size_t i = 0; i < zones.size(); ++i) {
    f << i << "," << static_cast<double>(i) << ",0.0,0,0,1,3.50,"
      << zones[i] << ",TEST\n";
  }
  return path;
}

// zone 열이 없는 옛 표 (2026-09-13 이전)
std::string writeLegacyTable(std::size_t n) {
  const std::string path = "/tmp/lane_table_legacy_test.csv";
  std::ofstream f(path);
  f << "waypoint_idx,x,y,right_ok,left_ok,ego_lane,road_width,link_id\n";
  for (std::size_t i = 0; i < n; ++i) {
    f << i << "," << static_cast<double>(i) << ",0.0,0,0,1,3.50,TEST\n";
  }
  return path;
}

}  // namespace

// --- 규칙 자체 ---

TEST(ZoneRules, NormalZoneRestrictsNothing) {
  const zone::Rules r = zone::rulesFor(false, false);
  EXPECT_FALSE(r.forbid_right);
  EXPECT_DOUBLE_EQ(r.max_left_nudge, 0.0);          // 0 = road::kNudgeMax 를 쓴다
  EXPECT_DOUBLE_EQ(r.speed_limit, behavior::kNoLimit);
}

TEST(ZoneRules, TunnelNearForbidsRightAndSlowsDown) {
  const zone::Rules r = zone::rulesFor(true, false);
  EXPECT_TRUE(r.forbid_right);
  EXPECT_LT(r.speed_limit, behavior::kNoLimit);
  EXPECT_NEAR(r.speed_limit * 3.6, 10.0, 1e-9);
  // 아직 깊지 않으므로 좌측 상한은 열리지 않는다 (기본 kNudgeMax 로 남는다)
  EXPECT_DOUBLE_EQ(r.max_left_nudge, 0.0);
}

TEST(ZoneRules, TunnelDeepOpensLeftNudge) {
  const zone::Rules r = zone::rulesFor(true, true);
  EXPECT_TRUE(r.forbid_right);
  EXPECT_DOUBLE_EQ(r.max_left_nudge, zone::kTunnelMaxLeft);
  // NPC(폭 1.89m) 회피에 필요한 2.40m 를 실제로 낼 수 있어야 한다
  EXPECT_GE(r.max_left_nudge, 1.89 / 2.0 + 0.95 + 0.5);
}

// 가장 위험한 조합 - "좌측만 열리고 우측 금지가 빠진" 상태가 나오면 안 된다.
TEST(ZoneRules, DeepAlwaysImpliesRightForbidden) {
  const zone::Rules r = zone::rulesFor(false, true);   // 모순 입력
  EXPECT_TRUE(r.forbid_right);
  EXPECT_LT(r.speed_limit, behavior::kNoLimit);
}

TEST(ZoneRules, OffsetAllowedInZone) {
  const zone::Rules normal = zone::rulesFor(false, false);
  EXPECT_TRUE(zone::offsetAllowedInZone(normal, -2.0));
  EXPECT_TRUE(zone::offsetAllowedInZone(normal, +2.0));

  const zone::Rules tunnel = zone::rulesFor(true, true);
  EXPECT_FALSE(zone::offsetAllowedInZone(tunnel, -1.0));   // 벽
  EXPECT_FALSE(zone::offsetAllowedInZone(tunnel, -2.0));   // 벽 (kNudgeMax 우회분)
  EXPECT_TRUE(zone::offsetAllowedInZone(tunnel,  0.0));
  EXPECT_TRUE(zone::offsetAllowedInZone(tunnel, +2.5));
}

// --- 표 조회: any 는 넓게, all 은 좁게 ---

TEST(LaneTableZone, AnyIsWiderThanAll) {
  // 0~9 일반, 10~19 터널, 20~29 일반
  std::vector<int> z;
  for (int i = 0; i < 10; ++i) z.push_back(road::kZoneNormal);
  for (int i = 0; i < 10; ++i) z.push_back(road::kZoneTunnel);
  for (int i = 0; i < 10; ++i) z.push_back(road::kZoneNormal);

  road::LaneTable t;
  ASSERT_TRUE(t.load(writeZoneTable(z)));

  // 마진 ±3 웨이포인트를 흉내낸다.
  // 7 은 터널 밖이지만 [4,10] 에 터널이 걸친다 -> any 참, all 거짓
  EXPECT_TRUE (t.spanAnyZone(4, 10, road::kZoneTunnel));
  EXPECT_FALSE(t.spanAllZone(4, 10, road::kZoneTunnel));

  // 14 는 터널 한가운데 -> 둘 다 참
  EXPECT_TRUE(t.spanAnyZone(11, 17, road::kZoneTunnel));
  EXPECT_TRUE(t.spanAllZone(11, 17, road::kZoneTunnel));

  // 22 는 터널에서 충분히 멀다 -> 둘 다 거짓
  EXPECT_FALSE(t.spanAnyZone(19 + 3, 25, road::kZoneTunnel));
  EXPECT_FALSE(t.spanAllZone(19 + 3, 25, road::kZoneTunnel));
}

// 우측 금지는 터널 구간보다 **넓게**, 중앙선은 **좁게** 켜져야 한다.
TEST(LaneTableZone, WallRuleWiderThanCrossRule) {
  std::vector<int> z;
  for (int i = 0; i < 10; ++i) z.push_back(road::kZoneNormal);
  for (int i = 0; i < 10; ++i) z.push_back(road::kZoneTunnel);
  for (int i = 0; i < 10; ++i) z.push_back(road::kZoneNormal);

  road::LaneTable t;
  ASSERT_TRUE(t.load(writeZoneTable(z)));

  const std::size_t m = 3;   // 마진 [웨이포인트]
  int wall = 0, cross = 0;
  for (std::size_t i = 0; i < z.size(); ++i) {
    const std::size_t lo = (i > m) ? i - m : 0;
    const zone::Rules r = zone::rulesFor(t.spanAnyZone(lo, i + m, road::kZoneTunnel),
                                         t.spanAllZone(lo, i + m, road::kZoneTunnel));
    if (r.forbid_right)            ++wall;
    if (r.max_left_nudge > 0.0)    ++cross;
  }
  EXPECT_GT(wall, 10);      // 터널 10칸보다 넓다
  EXPECT_LT(cross, 10);     // 터널 10칸보다 좁다
  EXPECT_GT(wall, cross);
}

// zone 열이 없는 옛 표를 읽어도 깨지지 않고 전부 일반 구간이 된다.
TEST(LaneTableZone, LegacyTableIsAllNormal) {
  road::LaneTable t;
  ASSERT_TRUE(t.load(writeLegacyTable(5)));
  EXPECT_EQ(t.size(), 5u);
  for (std::size_t i = 0; i < t.size(); ++i) {
    EXPECT_EQ(t.at(i).zone, road::kZoneNormal);
  }
  EXPECT_FALSE(t.spanAnyZone(0, 4, road::kZoneTunnel));
}
