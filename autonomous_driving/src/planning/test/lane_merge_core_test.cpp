#include <gtest/gtest.h>
#include <cstdio>
#include <fstream>
#include <string>
#include "planning/lane_merge_core.hpp"
#include "planning/npc_speed_filter.hpp"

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

TEST(DeadlineSpeedLimit, PastLaneEndStops) {
  MergeParams p;
  EXPECT_NEAR(deadlineSpeedLimit(false, p.deadline_margin, p), 0.0, 1e-9);   // 기본은 margin 에서 정지
  EXPECT_NEAR(deadlineSpeedLimit(false, -1.0, p), 0.0, 1e-9);
  EXPECT_NEAR(deadlineSpeedLimit(false, p.stop_dist, p), 0.0, 1e-9);
}

TEST(DeadlineSpeedLimit, CreepSpeedAllowsMovingInsideMargin) {
  MergeParams p;
  p.creep_speed = 2.5;
  EXPECT_NEAR(deadlineSpeedLimit(false, p.deadline_margin, p), p.creep_speed, 1e-9);
  EXPECT_NEAR(deadlineSpeedLimit(false, p.stop_dist + 0.1, p), p.creep_speed, 1e-9);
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


// --- yieldPlan ---

TEST(YieldPlan, NoNpcsMeansMergeNowAtFullSpeed) {
  MergeParams p;
  std::vector<NpcState> npcs;
  YieldPlan r = yieldPlan(0.0, 3.5, 100.0, 20.0, npcs, p);
  EXPECT_NEAR(r.v, p.v_cap, 1e-9);
  EXPECT_NEAR(r.wait, 0.0, 1e-9);
}

TEST(YieldPlan, NpcInOtherLaneIgnored) {
  MergeParams p;
  std::vector<NpcState> npcs = {{100.0, 7.0, 20.0}};   // 두 차로 옆
  YieldPlan r = yieldPlan(0.0, 3.5, 100.0, 20.0, npcs, p);
  EXPECT_NEAR(r.wait, 0.0, 1e-9);
  EXPECT_NEAR(r.v, p.v_cap, 1e-9);
}

TEST(YieldPlan, SlowCarBehindUsFasterWeMergeAheadNowAtSpeed) {
  // 목표 차로 25m 뒤에 느린 차(15m/s). 우리는 22m/s 라 속도 줄일 필요 없이 바로 앞으로 들어간다.
  // (2026-10-25: 앞으로 들어갈 때는 필요 간격에 5m 를 더 둔다. 예전 10m 뒤 차는 이제 조금 기다린다.)
  MergeParams p;
  std::vector<NpcState> npcs = {{75.0, 3.5, 15.0}};
  YieldPlan r = yieldPlan(0.0, 3.5, 100.0, 22.0, npcs, p);
  EXPECT_NEAR(r.wait, 0.0, 1e-9);
  EXPECT_GT(r.v, 21.0);
}

TEST(YieldPlan, FastCarCatchingUpFromBehindMakesUsWaitAndSlowToGetBehind) {
  // 15m 뒤에서 30m/s 로 다가오는 차: 지금 붙으면 겹친다. 줄여서 기다렸다가 그 차 뒤로 붙는다.
  MergeParams p;
  std::vector<NpcState> npcs = {{85.0, 3.5, 30.0}};
  YieldPlan r = yieldPlan(0.0, 3.5, 100.0, 22.0, npcs, p);
  EXPECT_TRUE(r.found);
  EXPECT_GT(r.wait, 0.0);
  EXPECT_LT(r.v, 22.0);
}

TEST(YieldPlan, CarBesideAtSameSpeedMakesUsWaitAndSlowDown) {
  MergeParams p;
  std::vector<NpcState> npcs = {{100.0, 3.5, 20.0}};   // 바로 옆, 같은 속도
  YieldPlan r = yieldPlan(0.0, 3.5, 100.0, 20.0, npcs, p);
  EXPECT_TRUE(r.found);
  EXPECT_GT(r.wait, 0.0);
  EXPECT_LT(r.v, 20.0);
}

TEST(YieldPlan, ChosenPlanIsStableWhenRechecked) {
  // 나온 계획을 상한으로 다시 돌려도 같은 계획이 나와야 한다(일관성).
  MergeParams p;
  std::vector<NpcState> npcs = {{96.0, 3.5, 24.0}};
  YieldPlan r = yieldPlan(0.0, 3.5, 100.0, 22.0, npcs, p);
  p.v_cap = r.v;
  YieldPlan r2 = yieldPlan(0.0, 3.5, 100.0, 22.0, npcs, p);
  EXPECT_NEAR(r2.v, r.v, 1e-9);
  EXPECT_NEAR(r2.wait, r.wait, 1e-9);
}

TEST(YieldPlan, UnknownSpeedCarBesideForcesWaiting) {
  MergeParams p;
  NpcState n; n.s = 100.0; n.d = 3.5; n.speed_known = false;
  YieldPlan r = yieldPlan(0.0, 3.5, 100.0, 20.0, {n}, p);
  EXPECT_FALSE(r.wait == 0.0 && r.v >= 20.0);
}

TEST(DeadlineSpeedLimit, EmergencyEnvelopeOnlyBindsNearTheEnd) {
  // 비상 제동용이라 차로 끝 50m 전에서는 22m/s(80km/h) 를 안 막는다.
  MergeParams p;
  EXPECT_GT(deadlineSpeedLimit(false, 60.0, p), 22.0);
}


// ============================================================================
// 2026-10-25 고속도로 합류 개선 (lap_light.bag 분석 기반)
// ============================================================================

namespace {
NpcState npcAt(double s, double v, bool known = true) {
  NpcState n; n.s = s; n.d = 3.5; n.v_s = v; n.speed_known = known; return n;
}
}  // namespace

TEST(YieldPlanAhead, PassingSlowCarAheadThenMergingAheadIsFlaggedAhead) {
  // 18m 앞 옆 차로에서 14m/s 로 가는 차. 우리는 26m/s 로 먼저 지나간 뒤(기다림) 속도 유지한 채 앞으로 합류한다.
  MergeParams p;
  YieldPlan r = yieldPlan(0.0, 3.5, 100.0, 26.0, {npcAt(118.0, 14.0)}, p);
  EXPECT_TRUE(r.found);
  EXPECT_TRUE(r.ahead);
  EXPECT_GT(r.wait, 0.0);
  EXPECT_GT(r.v, 25.0);
}

TEST(YieldPlanAhead, CarAheadThatWeCannotPassFirstMakesUsYieldBehind) {
  // 18m 앞에서 22m/s: 접근 4m/s 라 먼저 지나가기 어렵다 -> 속도를 줄여 뒤로 합류(ahead=false).
  MergeParams p;
  YieldPlan r = yieldPlan(0.0, 3.5, 100.0, 26.0, {npcAt(118.0, 22.0)}, p);
  EXPECT_TRUE(r.found);
  EXPECT_FALSE(r.ahead);
  EXPECT_LT(r.v, 26.0);
}

TEST(YieldPlanAhead, ClearTargetLaneIsFlaggedClear) {
  MergeParams p;
  YieldPlan r = yieldPlan(0.0, 3.5, 100.0, 26.0, {}, p);
  EXPECT_TRUE(r.clear);
  EXPECT_TRUE(r.ahead);
  EXPECT_NEAR(r.wait, 0.0, 1e-9);
}

TEST(YieldPlanAhead, AheadMarginMakesTightMergeWaitLonger) {
  // 10m 뒤에서 17.5m/s 로 오는 차 앞으로 들어가기: 여유(ahead_margin)를 빼면 더 일찍 들어가도 된다.
  MergeParams a, b;
  b.ahead_margin = 0.0; b.known_v_sigma = 0.0;
  YieldPlan with = yieldPlan(0.0, 3.5, 100.0, 26.0, {npcAt(90.0, 17.5)}, a);
  YieldPlan without = yieldPlan(0.0, 3.5, 100.0, 26.0, {npcAt(90.0, 17.5)}, b);
  ASSERT_TRUE(with.found); ASSERT_TRUE(without.found);
  EXPECT_GE(with.wait, without.wait);
}

TEST(YieldPlanWait, SearchReachesPastThreeSeconds) {
  // 30m 앞, 14m/s: 먼저 지나가려면 3.5초를 기다려야 한다. 예전(1초 단위, 최대 3초)에는 이 계획을 못 찾았다.
  // (2026-10-29: 필요 간격을 뒤에 서는 쪽 속도로 재면서 같은 장면이 3.0초 대기로 줄었다. 예전 기준(relative_headway=false)은 그대로 3초 초과.)
  MergeParams p;
  p.relative_headway = false;
  YieldPlan r = yieldPlan(0.0, 3.5, 100.0, 26.0, {npcAt(130.0, 14.0)}, p);
  EXPECT_TRUE(r.found);
  EXPECT_GT(r.wait, 3.0);
  EXPECT_TRUE(r.ahead);
  EXPECT_LE(r.wait, p.wait_max + 1e-9);
  MergeParams q;
  YieldPlan r2 = yieldPlan(0.0, 3.5, 100.0, 26.0, {npcAt(130.0, 14.0)}, q);
  EXPECT_TRUE(r2.found);
  EXPECT_TRUE(r2.ahead);
  EXPECT_LE(r2.wait, r.wait + 1e-9);
}

TEST(YieldPlanUnknown, CarAheadOfUsIsNotAssumedToMatchOurSpeed) {
  // 18m 앞 속도 모르는 차: 예전에는 "우리와 같은 속도"로 보고 바로 합류(뒤에서 18m)했다.
  // 실제로 느린 차면 나란히 되므로, 이제는 기다리거나 줄인다.
  MergeParams p;
  YieldPlan r = yieldPlan(0.0, 3.5, 100.0, 26.0, {npcAt(118.0, 0.0, false)}, p);
  EXPECT_TRUE(r.found);
  EXPECT_FALSE(r.wait == 0.0 && r.v >= 26.0);
}

TEST(YieldPlanUnknown, FarAheadOrFarBehindDoesNotForceBigSlowdown) {
  MergeParams p;
  YieldPlan far_ahead = yieldPlan(0.0, 3.5, 100.0, 26.0, {npcAt(150.0, 0.0, false)}, p);
  EXPECT_NEAR(far_ahead.wait, 0.0, 1e-9);
  EXPECT_GT(far_ahead.v, 22.0);
  YieldPlan far_behind = yieldPlan(0.0, 3.5, 100.0, 26.0, {npcAt(60.0, 0.0, false)}, p);
  EXPECT_NEAR(far_behind.wait, 0.0, 1e-9);
  EXPECT_GT(far_behind.v, 26.0);
}

TEST(YieldPlanDeadline, InfiniteOrUnreachableDeadlineMatchesLegacyChoice) {
  MergeParams p;
  std::vector<NpcState> npcs = {npcAt(100.0, 26.0)};   // 바로 옆, 같은 속도
  YieldPlan base = yieldPlan(0.0, 3.5, 100.0, 26.0, npcs, p);
  YieldPlan inf = yieldPlan(0.0, 3.5, 100.0, 26.0, npcs, p, std::numeric_limits<double>::infinity());
  YieldPlan tiny = yieldPlan(0.0, 3.5, 100.0, 26.0, npcs, p, 1.0);   // 마감을 지킬 계획이 없으면 예전 선택으로 돌아간다
  EXPECT_NEAR(inf.v, base.v, 1e-9);   EXPECT_NEAR(inf.wait, base.wait, 1e-9);
  EXPECT_NEAR(tiny.v, base.v, 1e-9);  EXPECT_NEAR(tiny.wait, base.wait, 1e-9);
}

TEST(YieldPlanDeadline, NeverPicksFasterWaitingPlanThanLegacyWhenDeadlineIsTight) {
  // 마감이 가까우면 기다리는 동안 덜 가는(느린) 계획을 먼저 고른다.
  MergeParams p;
  std::vector<NpcState> npcs = {npcAt(100.0, 26.0)};
  YieldPlan legacy = yieldPlan(0.0, 3.5, 100.0, 26.0, npcs, p);
  YieldPlan tight = yieldPlan(0.0, 3.5, 100.0, 26.0, npcs, p, 120.0);
  ASSERT_TRUE(legacy.found); ASSERT_TRUE(tight.found);
  EXPECT_LE(tight.v, legacy.v + 1e-9);
}

// --- NpcSpeedFilter ---

namespace {
// 20Hz 메시지, 값은 0.2초마다만 바뀌는 계단 입력(인지 출력과 같은 형태). 직진 vx[m/s].
npc_speed::Estimate feedStair(npc_speed::NpcSpeedFilter& f, double t_end, double vx, double len = 4.5,
                              double wid = 1.8, double heading = 0.0, double noise = 0.0) {
  npc_speed::Estimate e;
  for (double t = 0.0; t <= t_end + 1e-9; t += 0.05) {
    const double t_upd = std::floor(t / 0.2 + 1e-9) * 0.2;
    npc_speed::Obs o;
    o.x = 100.0 + vx * t_upd + ((static_cast<int>(t_upd / 0.2) % 2) ? noise : -noise);
    o.y = 5.0;
    o.len = len; o.wid = wid; o.heading_deg = heading;
    e = f.update(7, t, o);
  }
  return e;
}
}  // namespace

TEST(NpcSpeedFilter, StairInputWithConstantSpeedGivesAccurateReliableEstimate) {
  npc_speed::NpcSpeedFilter f;
  npc_speed::Estimate e = feedStair(f, 2.0, 12.0);
  EXPECT_TRUE(e.reliable) << e.why;
  EXPECT_NEAR(e.vx, 12.0, 0.8);
  EXPECT_NEAR(e.vy, 0.0, 0.3);
}

TEST(NpcSpeedFilter, TooFewSamplesIsUnreliable) {
  npc_speed::NpcSpeedFilter f;
  npc_speed::Estimate e = feedStair(f, 0.35, 12.0);
  EXPECT_FALSE(e.reliable);
}

TEST(NpcSpeedFilter, RepeatedIdenticalFramesDoNotCountAsSamples) {
  npc_speed::NpcSpeedFilter f;
  npc_speed::Estimate e;
  for (int i = 0; i < 30; ++i) {   // 1.5초 동안 같은 값만 온다
    npc_speed::Obs o; o.x = 100.0; o.y = 5.0; o.len = 4.5; o.wid = 1.8;
    e = f.update(3, i * 0.05, o);
  }
  EXPECT_FALSE(e.reliable);
}

TEST(NpcSpeedFilter, FrozenValuesAfterMovingBecomeUnreliable) {
  npc_speed::NpcSpeedFilter f;
  EXPECT_TRUE(feedStair(f, 1.6, 12.0).reliable);
  npc_speed::Estimate e;
  for (double t = 1.65; t <= 2.6; t += 0.05) {   // 값이 멈춘 채 반복
    npc_speed::Obs o; o.x = 100.0 + 12.0 * 1.6; o.y = 5.0; o.len = 4.5; o.wid = 1.8;
    e = f.update(7, t, o);
  }
  EXPECT_FALSE(e.reliable);
}

TEST(NpcSpeedFilter, BoxGrowingWhileSeenPartiallyIsUnreliable) {
  // id256 처럼 길이 1.9 -> 4.7m, 폭 0.2 -> 0.7m 로 커지는 중
  npc_speed::NpcSpeedFilter f;
  npc_speed::Estimate e;
  for (double t = 0.0; t <= 1.8; t += 0.05) {
    const double t_upd = std::floor(t / 0.2 + 1e-9) * 0.2;
    npc_speed::Obs o;
    o.x = 100.0 + 12.0 * t_upd; o.y = 5.0;
    o.len = 1.9 + 1.5 * t_upd; o.wid = 0.2 + 0.28 * t_upd; o.heading_deg = -91.0;
    e = f.update(5, t, o);
  }
  EXPECT_FALSE(e.reliable);
  EXPECT_STREQ(e.why, "box");
}

TEST(NpcSpeedFilter, HeadingJumpsAreUnreliable) {
  npc_speed::NpcSpeedFilter f;
  npc_speed::Estimate e;
  const double heads[] = {-91.0, -54.0, -76.0, -67.0, -95.0, -60.0};
  for (double t = 0.0; t <= 1.2; t += 0.05) {
    const int k = static_cast<int>(std::floor(t / 0.2 + 1e-9));
    const double t_upd = k * 0.2;
    npc_speed::Obs o; o.x = 100.0 + 12.0 * t_upd; o.y = 5.0; o.len = 4.5; o.wid = 1.8;
    o.heading_deg = heads[k % 6];
    e = f.update(9, t, o);
  }
  EXPECT_FALSE(e.reliable);
  EXPECT_STREQ(e.why, "heading");
}

TEST(NpcSpeedFilter, JitteryPositionsAreUnreliable) {
  npc_speed::NpcSpeedFilter f;
  npc_speed::Estimate e = feedStair(f, 2.0, 12.0, 4.5, 1.8, 0.0, 1.3);   // 번갈아 +-1.3m 튐 (이동 2.4m/갱신과 상쇄돼 같은 값이 되지 않는 크기)
  EXPECT_FALSE(e.reliable);
  EXPECT_STREQ(e.why, "resid");
}

TEST(NpcSpeedFilter, HeadingWrapAroundIsNotAJump) {
  npc_speed::NpcSpeedFilter f;
  npc_speed::Estimate e = feedStair(f, 2.0, 12.0, 4.5, 1.8, 179.0);
  EXPECT_TRUE(e.reliable) << e.why;
  npc_speed::Estimate e2;
  for (double t = 2.05; t <= 2.6; t += 0.05) {   // 179 -> -179 도 (2도 차이)
    const double t_upd = std::floor(t / 0.2 + 1e-9) * 0.2;
    npc_speed::Obs o; o.x = 100.0 + 12.0 * t_upd; o.y = 5.0; o.len = 4.5; o.wid = 1.8; o.heading_deg = -179.0;
    e2 = f.update(7, t, o);
  }
  EXPECT_TRUE(e2.reliable) << e2.why;
}

TEST(NpcSpeedFilter, PruneDropsTracksNotSeenForAWhile) {
  npc_speed::NpcSpeedFilter f;
  feedStair(f, 1.0, 12.0);
  EXPECT_EQ(f.size(), 1u);
  f.prune(1.0 + 0.5);
  EXPECT_EQ(f.size(), 1u);
  f.prune(1.0 + 2.0);
  EXPECT_EQ(f.size(), 0u);
}

TEST(NpcSpeedFilter, ReliabilityNeedsToHoldForConfirmTimeBeforeBeingTrusted) {
  npc_speed::NpcSpeedFilter f;
  // 샘플 4개(0.6초)가 모이는 순간부터 조건은 만족하지만, confirm_s(0.4초) 동안 유지된 뒤에야 신뢰한다.
  npc_speed::Estimate early = feedStair(f, 0.7, 12.0);
  EXPECT_FALSE(early.reliable);
  EXPECT_STREQ(early.why, "confirm");
  npc_speed::Estimate later = feedStair(f, 1.3, 12.0);
  EXPECT_TRUE(later.reliable) << later.why;
}

TEST(NpcSpeedFilter, LosingReliabilityIsImmediateAndNeedsConfirmAgain) {
  npc_speed::NpcSpeedFilter f;
  ASSERT_TRUE(feedStair(f, 1.6, 12.0).reliable);
  // 한 번 박스가 튀면 바로 불신
  npc_speed::Obs o; o.x = 100.0 + 12.0 * 1.6 + 5.0; o.y = 5.0; o.len = 4.5; o.wid = 1.8;
  npc_speed::Estimate e = f.update(7, 1.8, o);
  EXPECT_FALSE(e.reliable);
}

// ============================================================================
// 2차 보완 (2026-10-25, lap_merge_2.bag: 입구에서 v=1.8m/s 계획, 판단 뒤집힘)
// ============================================================================

TEST(NpcSpeedFilterRough, RoughSpeedIsAvailableWhileBoxIsGrowing) {
  npc_speed::NpcSpeedFilter f;
  npc_speed::Estimate e;
  for (double t = 0.0; t <= 1.8; t += 0.05) {
    const double t_upd = std::floor(t / 0.2 + 1e-9) * 0.2;
    npc_speed::Obs o;
    o.x = 100.0 + 12.0 * t_upd; o.y = 5.0;
    o.len = 1.9 + 1.5 * t_upd; o.wid = 0.2 + 0.28 * t_upd; o.heading_deg = -91.0;
    e = f.update(5, t, o);
  }
  EXPECT_FALSE(e.reliable);
  ASSERT_TRUE(e.has_rough);
  EXPECT_NEAR(e.rvx, 12.0, 2.5);   // 믿지는 못해도 대략의 크기는 맞다
  EXPECT_GE(e.rsigma, 4.0);
}

TEST(NpcSpeedFilterRough, NeedsThreeSamples) {
  npc_speed::NpcSpeedFilter f1;
  EXPECT_FALSE(feedStair(f1, 0.25, 12.0).has_rough);   // 기록 2개
  npc_speed::NpcSpeedFilter f2;
  EXPECT_TRUE(feedStair(f2, 0.45, 12.0).has_rough);    // 기록 3개 (0.4초 간격)
}

TEST(NpcSpeedFilterRough, FrozenValuesGiveNoRoughSpeed) {
  npc_speed::NpcSpeedFilter f;
  feedStair(f, 1.6, 12.0);
  npc_speed::Estimate e;
  for (double t = 1.65; t <= 2.6; t += 0.05) {
    npc_speed::Obs o; o.x = 100.0 + 12.0 * 1.6; o.y = 5.0; o.len = 4.5; o.wid = 1.8;
    e = f.update(7, t, o);
  }
  EXPECT_FALSE(e.has_rough);
}

TEST(YieldPlanRough, RoughSpeedWithMarginAvoidsExtremeSlowdown) {
  // 18m 앞, 대략 10m/s(오차 5m/s)의 차. 완전히 모르는 차(0.7~1.3배)보다 훨씬 덜 줄여도 된다.
  MergeParams p;
  NpcState n = npcAt(118.0, 10.0, false);
  n.rough = true; n.v_sigma = 5.0;
  YieldPlan r = yieldPlan(0.0, 3.5, 100.0, 26.0, {n}, p);
  ASSERT_TRUE(r.found);
  EXPECT_GE(r.v, 0.5 * 26.0 - 1e-9);
}

TEST(YieldPlanFloor, NeverPlansBelowHalfOfOurSpeed) {
  MergeParams p;
  // 바로 옆에서 같은 속도로 가는 속도 모르는 차: 안전하려면 많이 줄여야 하지만 하한 아래로는 내려가지 않는다.
  for (double gap : {-10.0, 0.0, 10.0, 18.0}) {
    YieldPlan r = yieldPlan(0.0, 3.5, 100.0, 26.0, {npcAt(100.0 + gap, 0.0, false)}, p);
    if (r.found) EXPECT_GE(r.v, 0.5 * 26.0 - 1e-9) << "gap " << gap;
  }
}

TEST(YieldPlanLoss, PrefersLongerWaitAtFullSpeedOverShortWaitAtCrawl) {
  // 30m 앞에서 14m/s: 3.5초 기다렸다 속도 유지로 앞에 합류하는 계획이 있다.
  // 대기가 짧더라도 크게 줄이는 계획(예전 방식이 먼저 골랐을 수 있는)보다 이쪽이 낫다.
  MergeParams p;
  YieldPlan r = yieldPlan(0.0, 3.5, 100.0, 26.0, {npcAt(130.0, 14.0)}, p);
  ASSERT_TRUE(r.found);
  EXPECT_GT(r.v, 25.0);
}

// ============================================================================
// 2026-10-26: 고속도로 입구에 서 있다 출발하는 차 (hw_1.bag / 3개 bag 공통)
// ============================================================================

namespace {
NpcState starterAt(double s, double v0 = 0.0) {
  NpcState n; n.s = s; n.d = 3.5; n.speed_known = false; n.v_s = v0;
  n.accel = MergeParams().starter_accel;
  return n;
}
}  // namespace

TEST(Starter, BesideOrBehindAtEntrySpeedLetsUsMergeAheadNowAtFullSpeed) {
  // 입구 진입 속도 59km/h(16.4m/s). 옆 차로에 서 있다 출발하는 차가 12m 뒤 ~ 나란히: 가속해서 앞으로 합류한다.
  MergeParams p;
  for (double rel : {-12.0, -8.0, -4.0, 0.0}) {
    YieldPlan r = yieldPlan(0.0, 3.5, 100.0, 16.4, {starterAt(100.0 + rel)}, p);
    ASSERT_TRUE(r.found) << "rel " << rel;
    EXPECT_NEAR(r.wait, 0.0, 1e-9) << "rel " << rel;
    EXPECT_TRUE(r.ahead) << "rel " << rel;
    EXPECT_GT(r.v, 25.0) << "rel " << rel;
  }
}

TEST(Starter, SameObjectAsPlainUnknownGivesNoPlanAtEntrySpeed) {
  // 예전 방식(속도 모름 = 내 속도의 0.7~1.3배)에서는 이 장면의 계획이 안 나왔다 - 갔다 돌아오기 반복의 원인.
  MergeParams p;
  NpcState n = starterAt(96.0); n.accel = 0.0;
  YieldPlan r = yieldPlan(0.0, 3.5, 100.0, 16.4, {n}, p);
  EXPECT_FALSE(r.found);
}

TEST(Starter, SlowEgoRightBesideStarterWaitsABitInsteadOfMergingNow) {
  // 내가 느리면(29km/h) 출발 차를 바로 앞지르지 못한다: 잠깐 기다렸다가 합류한다.
  MergeParams p;
  YieldPlan r = yieldPlan(0.0, 3.5, 100.0, 8.0, {starterAt(100.0)}, p);
  ASSERT_TRUE(r.found);
  EXPECT_GT(r.wait, 0.0);
  EXPECT_TRUE(r.ahead);
}

TEST(Starter, ReportedSpeedIsTheStartingPoint) {
  // 이미 4m/s 로 움직이는 출발 차는 그 속도에서 가속한다 -> 정지 상태 가정보다 덜 여유롭다.
  MergeParams p;
  YieldPlan still = yieldPlan(0.0, 3.5, 100.0, 12.0, {starterAt(96.0, 0.0)}, p);
  YieldPlan moving = yieldPlan(0.0, 3.5, 100.0, 12.0, {starterAt(96.0, 4.0)}, p);
  ASSERT_TRUE(still.found); ASSERT_TRUE(moving.found);
  EXPECT_GE(moving.wait, still.wait);
}

TEST(Starter, CommitPlanSpeedFollowsNewPlan) {
  // 결정 유지 수정의 전제: 앞으로 계획은 속도가 높게 나온다. (lattice_planner 가 wait 만 올려서 이동을 막는다.)
  MergeParams p;
  YieldPlan r = yieldPlan(0.0, 3.5, 100.0, 26.0, {npcAt(130.0, 14.0)}, p);   // 30m 앞 14m/s: 먼저 지나간 뒤 앞으로
  ASSERT_TRUE(r.found);
  EXPECT_TRUE(r.ahead);
  EXPECT_GT(r.v, 25.0);
  EXPECT_NEAR(MergeParams().commit_s, 1.0, 1e-9);
}

// ============================================================================
// 2026-10-26: 속도 모르는 차의 가정 속도 상한 (lap_merge_5.bag t=237~247)
// ============================================================================

TEST(NpcSpeedCap, UnknownCarWeJustPassedBehindDoesNotBlockMergeAtHighSpeed) {
  // 내 뒤 15m 에 남은 속도 모르는 물체(방금 앞지른 차). 내 속도 25m/s. 상한(20m/s)이 있으면 따라잡을 수 없으니 바로 합류.
  MergeParams p;
  NpcState n = npcAt(85.0, 0.0, false);
  YieldPlan r = yieldPlan(0.0, 3.5, 100.0, 25.0, {n}, p);
  ASSERT_TRUE(r.found);
  EXPECT_NEAR(r.wait, 0.0, 1e-9);
  EXPECT_GT(r.v, 24.0);
  // 상한이 없던 예전 가정(내 속도의 1.3배)이면 바로 합류하지 못했다.
  MergeParams old = p; old.npc_speed_cap = 1e9;
  YieldPlan r_old = yieldPlan(0.0, 3.5, 100.0, 25.0, {n}, old);
  EXPECT_FALSE(r_old.found && r_old.wait <= 1e-9 && r_old.v > 24.0);
}

TEST(NpcSpeedCap, KnownFastCarBehindIsStillRespected) {
  // 속도를 믿을 수 있는 빠른 차(30m/s)가 뒤 15m 에서 오면 상한과 무관하게 바로 합류하지 않는다.
  MergeParams p;
  YieldPlan r = yieldPlan(0.0, 3.5, 100.0, 25.0, {npcAt(85.0, 30.0)}, p);
  EXPECT_FALSE(r.found && r.wait <= 1e-9 && r.v >= 25.0);
}

TEST(NpcSpeedCap, SlowUnknownCarAheadIsUnaffected) {
  // 상한은 "빠른 쪽" 가정만 자른다. 앞의 느린 차 가정(0.7배)은 그대로라 앞에서 따라잡는 경우는 여전히 조심한다.
  MergeParams p;
  YieldPlan r = yieldPlan(0.0, 3.5, 100.0, 26.0, {npcAt(118.0, 0.0, false)}, p);
  EXPECT_FALSE(r.wait == 0.0 && r.v >= 26.0);
}

// --- 2026-10-29: 필요 간격의 속도 항을 뒤에 서는 쪽 속도로 (relative_headway) ---
TEST(YieldPlanRelativeHeadway, PassingMuchSlowerCarAheadNeedsLessWaitThanLegacy) {
  // 18m 앞 옆 차로를 10m/s 로 가는 차를 27m/s 로 앞질러 들어간다. 합류 뒤 뒤에 남는 쪽은 느린 상대라 간격이 덜 필요하다.
  MergeParams legacy, rel;
  legacy.relative_headway = false;
  rel.relative_headway = true;
  YieldPlan a = yieldPlan(0.0, 3.5, 100.0, 27.0, {npcAt(118.0, 10.0)}, legacy);
  YieldPlan b = yieldPlan(0.0, 3.5, 100.0, 27.0, {npcAt(118.0, 10.0)}, rel);
  ASSERT_TRUE(a.found); ASSERT_TRUE(b.found);
  EXPECT_TRUE(b.ahead);
  EXPECT_LE(b.wait, a.wait);
  EXPECT_GE(b.v, a.v - 1e-9);
}

TEST(YieldPlanRelativeHeadway, FastCarBehindUsIsNotLoosened) {
  // 뒤 15m 에서 30m/s 로 오는 차 앞으로 들어가기: 뒤에 남는 쪽(상대)이 더 빠르므로 예전보다 느슨해지면 안 된다.
  MergeParams legacy, rel;
  legacy.relative_headway = false;
  rel.relative_headway = true;
  YieldPlan a = yieldPlan(0.0, 3.5, 100.0, 26.0, {npcAt(85.0, 30.0)}, legacy);
  YieldPlan b = yieldPlan(0.0, 3.5, 100.0, 26.0, {npcAt(85.0, 30.0)}, rel);
  ASSERT_TRUE(a.found); ASSERT_TRUE(b.found);
  EXPECT_GE(b.wait, a.wait - 1e-9);
}

TEST(YieldPlanRelativeHeadway, StationaryCarFarAheadStillBlocksImmediateFullSpeedMerge) {
  // 서 있는 차가 60m 앞 목표 차로에 있다: 그 차를 지나치기 전에 옆 차로로 들어가 전속력으로 가면 부딪힌다. 즉시 합류+전속은 안 된다.
  MergeParams rel;
  YieldPlan r = yieldPlan(0.0, 3.5, 100.0, 27.0, {npcAt(160.0, 0.0)}, rel);
  EXPECT_FALSE(r.found && r.wait <= 1e-9 && r.v >= 26.0);
}

TEST(YieldPlanRelativeHeadway, StationaryCarAlreadyPassedFarEnoughAllowsMerge) {
  // 서 있는 차를 이미 충분히(18m 앞에서 시작해 합류가 겹치기 전에 17m 이상) 지나친 뒤 들어가는 것은 물리적으로 안전하다.
  MergeParams rel;
  YieldPlan r = yieldPlan(0.0, 3.5, 100.0, 27.0, {npcAt(118.0, 0.0)}, rel);
  EXPECT_TRUE(r.found);
  EXPECT_TRUE(r.ahead);
}

TEST(MergeParamsDefaults, CommitSettings) {
  MergeParams p;
  EXPECT_NEAR(p.commit_offset, 0.25, 1e-9);
  EXPECT_NEAR(p.move_commit_s, 1.5, 1e-9);
  EXPECT_TRUE(p.relative_headway);
}
