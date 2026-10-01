#include <gtest/gtest.h>
#include <cstdio>
#include <fstream>
#include <string>
#include "planning/lane_merge_core.hpp"

using namespace lane_merge;

namespace {

// s=0~100 5m 간격. lane4: 0m (s<=40 까지만 존재), lane3: 3.5m, lane2: 7.0m, lane1: 10.5m,
// bus: 14.0m. lane4 는 s=40 에서 끝난다 (빈 칸).
std::string writeProfile() {
  std::string path = "/tmp/lane_profile_test.csv";
  std::ofstream f(path);
  f << "s,lane4,lane3,lane2,lane1,bus\n";
  for (int s = 0; s <= 100; s += 5) {
    f << s << ",";
    if (s <= 40) f << "0.0"; f << ",";
    f << "3.5,7.0,10.5,14.0\n";
  }
  return path;
}

}  // namespace

// --- LaneProfile ---

TEST(LaneProfile, LoadsAndReportsRanges) {
  LaneProfile p;
  ASSERT_TRUE(p.load(writeProfile()));
  EXPECT_TRUE(p.has(4)); EXPECT_TRUE(p.has(1)); EXPECT_TRUE(p.has(0));
  EXPECT_DOUBLE_EQ(p.curve(4).startS(), 0.0);
  EXPECT_DOUBLE_EQ(p.curve(4).endS(), 40.0);   // 4차로는 s=40 에서 끝난다
  EXPECT_DOUBLE_EQ(p.curve(1).endS(), 100.0);
  EXPECT_DOUBLE_EQ(p.rangeStart(), 0.0);
  EXPECT_DOUBLE_EQ(p.rangeEnd(), 100.0);
}

TEST(LaneProfile, MissingFileNotLoaded) {
  LaneProfile p;
  EXPECT_FALSE(p.load("/tmp/does_not_exist_lane_profile.csv"));
  EXPECT_FALSE(p.loaded());
}

TEST(LaneProfile, InterpolatesLinearlyAndClamps) {
  LaneCurve c;
  c.s = {0.0, 10.0};
  c.off = {0.0, 4.0};
  EXPECT_NEAR(c.at(5.0), 2.0, 1e-9);
  EXPECT_NEAR(c.at(-3.0), 0.0, 1e-9);   // 범위 밖은 끝값(외삽 안 함)
  EXPECT_NEAR(c.at(50.0), 4.0, 1e-9);
}

// --- LaneTracker (4차로에서 시작, 한 칸씩, 래칫) ---

TEST(LaneTracker, StartsInLane4AndTargetsLane3) {
  LaneProfile prof; ASSERT_TRUE(prof.load(writeProfile()));
  MergeParams p; LaneTracker t; t.reset();
  EXPECT_EQ(t.update(prof, 10.0, 0.0, p), 3);
  EXPECT_EQ(t.lane(), 4);
}

TEST(LaneTracker, CommitsOnlyAfterSettlingInNextLane) {
  LaneProfile prof; ASSERT_TRUE(prof.load(writeProfile()));
  MergeParams p; LaneTracker t; t.reset();
  t.update(prof, 10.0, 1.5, p);          // 3차로(3.5m)까지 아직 멀다
  EXPECT_EQ(t.lane(), 4);
  EXPECT_EQ(t.update(prof, 10.0, 3.5, p), 2);   // 3차로 정착 -> 다음 목표는 2차로
  EXPECT_EQ(t.lane(), 3);
}

TEST(LaneTracker, NeverRegressesAfterCommit) {
  LaneProfile prof; ASSERT_TRUE(prof.load(writeProfile()));
  MergeParams p; LaneTracker t; t.reset();
  t.update(prof, 10.0, 3.5, p);
  ASSERT_EQ(t.lane(), 3);
  t.update(prof, 10.0, 0.1, p);          // 노이즈로 다시 원위치 근처
  EXPECT_EQ(t.lane(), 3);                // 되돌아가지 않는다
}

TEST(LaneTracker, WalksOneLaneAtATimeToLane1) {
  LaneProfile prof; ASSERT_TRUE(prof.load(writeProfile()));
  MergeParams p; LaneTracker t; t.reset();
  t.update(prof, 10.0, 3.5, p);   EXPECT_EQ(t.lane(), 3);
  t.update(prof, 10.0, 7.0, p);   EXPECT_EQ(t.lane(), 2);
  t.update(prof, 10.0, 10.5, p);  EXPECT_EQ(t.lane(), 1);
  EXPECT_TRUE(t.done());
  EXPECT_EQ(t.update(prof, 10.0, 10.5, p), 1);   // 이미 1차로면 계속 1
}

TEST(LaneTracker, DoesNotSkipLanesEvenIfFarOvershoot) {
  LaneProfile prof; ASSERT_TRUE(prof.load(writeProfile()));
  MergeParams p; LaneTracker t; t.reset();
  t.update(prof, 10.0, 10.5, p);   // 갑자기 1차로 위치로 튀어도(오버슈트)
  EXPECT_EQ(t.lane(), 4);          // 바로 옆(3차로) 정착이 아니라 커밋 안 함
}

TEST(LaneTracker, ResetGoesBackToLane4) {
  LaneProfile prof; ASSERT_TRUE(prof.load(writeProfile()));
  MergeParams p; LaneTracker t; t.reset();
  t.update(prof, 10.0, 3.5, p);
  ASSERT_EQ(t.lane(), 3);
  t.reset();
  EXPECT_EQ(t.lane(), 4);
}

// --- deadlineSpeedLimit ---

TEST(DeadlineSpeedLimit, AlreadyDoneMeansNoLimit) {
  MergeParams p;
  EXPECT_NEAR(deadlineSpeedLimit(true, 5.0, p), NO_LIMIT, 1e-6);
}

TEST(DeadlineSpeedLimit, FarFromDeadlineIsLoose) {
  MergeParams p;
  EXPECT_GT(deadlineSpeedLimit(false, 200.0, p), 20.0);
}

TEST(DeadlineSpeedLimit, PastDeadlineStops) {
  MergeParams p;
  EXPECT_NEAR(deadlineSpeedLimit(false, -1.0, p), 0.0, 1e-9);
  EXPECT_NEAR(deadlineSpeedLimit(false, p.deadline_margin, p), 0.0, 1e-9);
}

TEST(DeadlineSpeedLimit, MonotonicallyDecreasesAsDeadlineApproaches) {
  MergeParams p;
  double seq[] = {100.0, 60.0, 30.0, 15.0, 10.0};
  double prev = -1.0;
  for (double d : seq) {
    double v = deadlineSpeedLimit(false, d, p);
    if (prev >= 0.0) EXPECT_LT(v, prev);
    prev = v;
  }
}

// --- gapAccepted ---

TEST(GapAccepted, NoNpcsAccepted) {
  MergeParams p;
  std::vector<NpcState> npcs;
  EXPECT_TRUE(gapAccepted(3.5, 50.0, 15.0, npcs, p));
}

TEST(GapAccepted, NpcInOtherLaneIgnored) {
  MergeParams p;
  std::vector<NpcState> npcs = {{55.0, 7.0, 15.0}};
  EXPECT_TRUE(gapAccepted(3.5, 50.0, 15.0, npcs, p));
}

TEST(GapAccepted, NpcTooCloseRejected) {
  MergeParams p;
  std::vector<NpcState> npcs = {{53.0, 3.5, 15.0}};
  EXPECT_FALSE(gapAccepted(3.5, 50.0, 15.0, npcs, p));
}

TEST(GapAccepted, FastClosingNpcFromBehindRejected) {
  MergeParams p;
  std::vector<NpcState> npcs = {{20.0, 3.5, 30.0}};   // 30m 뒤, 30m/s 로 접근
  EXPECT_FALSE(gapAccepted(3.5, 50.0, 15.0, npcs, p));
}

TEST(GapAccepted, SlowFarNpcAccepted) {
  MergeParams p;
  std::vector<NpcState> npcs = {{150.0, 3.5, 15.0}};
  EXPECT_TRUE(gapAccepted(3.5, 50.0, 15.0, npcs, p));
}

TEST(GapAccepted, SlowCarAheadWeCatchUpDuringMergeRejected) {
  MergeParams p;
  // 25m 앞, 8m/s. 자차 15m/s 라 3.5초 사이 24.5m 좁혀져 거의 붙는다 -> 거절
  std::vector<NpcState> npcs = {{75.0, 3.5, 8.0}};
  EXPECT_FALSE(gapAccepted(3.5, 50.0, 15.0, npcs, p));
}

TEST(GapAccepted, CarStraddlingLaneLineIsCaught) {
  MergeParams p;
  // 목표 차로 중심(3.5)에서 1.9m 벗어나 차선에 걸친 차. 예전(차로폭/2=1.75)에는 놓쳤다.
  std::vector<NpcState> npcs = {{53.0, 5.4, 15.0}};
  EXPECT_FALSE(gapAccepted(3.5, 50.0, 15.0, npcs, p));
}

TEST(GapAccepted, UnknownSpeedCarBehindWithinWindowRejected) {
  MergeParams p;
  NpcState n; n.s = 30.0; n.d = 3.5; n.v_s = 0.0; n.speed_known = false;   // 20m 뒤
  EXPECT_FALSE(gapAccepted(3.5, 50.0, 15.0, {n}, p));
}

TEST(GapAccepted, UnknownSpeedCarFarBehindAccepted) {
  MergeParams p;
  NpcState n; n.s = 0.0; n.d = 3.5; n.v_s = 0.0; n.speed_known = false;    // 50m 뒤
  EXPECT_TRUE(gapAccepted(3.5, 50.0, 15.0, {n}, p));
}
