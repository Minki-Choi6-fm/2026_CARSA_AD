#include <gtest/gtest.h>
#include <cstdio>
#include <fstream>
#include <string>
#include "planning/lane_merge_core.hpp"

using namespace lane_merge;

namespace {

std::string writeZoneCsv() {
  std::string path = "/tmp/lane_merge_table_test.csv";
  std::ofstream f(path);
  f << "zone_id,start_x,start_y,end_x,end_y,lane_steps,match_r\n";
  f << "cone_merge,0.0,0.0,100.0,0.0,3,5.0\n";
  return path;
}

// x축 위 1m 간격 직선 경로. cum[i] = i.
void straightPath(int n, std::vector<acc::Vec2>* path, std::vector<double>* cum) {
  path->clear(); cum->clear();
  for (int i = 0; i < n; ++i) {
    path->push_back({static_cast<double>(i), 0.0});
    cum->push_back(static_cast<double>(i));
  }
}

}  // namespace

// --- ZoneTable 로딩 ---

TEST(ZoneTable, LoadsRow) {
  ZoneTable t;
  ASSERT_TRUE(t.load(writeZoneCsv()));
  EXPECT_EQ(t.size(), 1u);
  EXPECT_EQ(t.zones()[0].lane_steps, 3);
  EXPECT_DOUBLE_EQ(t.zones()[0].start_x, 0.0);
  EXPECT_DOUBLE_EQ(t.zones()[0].end_x, 100.0);
}

TEST(ZoneTable, MissingFileNotLoaded) {
  ZoneTable t;
  EXPECT_FALSE(t.load("/tmp/does_not_exist_lane_merge.csv"));
  EXPECT_FALSE(t.loaded());
}

// --- activeZone ---

TEST(ActiveZone, InsideZoneFound) {
  ZoneTable t;
  ASSERT_TRUE(t.load(writeZoneCsv()));
  std::vector<acc::Vec2> path; std::vector<double> cum;
  straightPath(101, &path, &cum);

  const Zone* z = activeZone(t, 50.0, path, cum);
  ASSERT_NE(z, nullptr);
  EXPECT_EQ(z->lane_steps, 3);
}

TEST(ActiveZone, OutsideZoneNotFound) {
  ZoneTable t;
  ASSERT_TRUE(t.load(writeZoneCsv()));
  std::vector<acc::Vec2> path; std::vector<double> cum;
  straightPath(200, &path, &cum);

  EXPECT_EQ(activeZone(t, 150.0, path, cum), nullptr);
}

// --- nextStepOffset: 한 칸씩만 나간다 (칼치기 방지) ---

TEST(NextStepOffset, StartAtZeroGivesFirstStep) {
  MergeParams p;
  double off = nextStepOffset(3, /*d_actual=*/0.0, p);
  EXPECT_NEAR(off, p.lane_width, 1e-9);   // 정착 상태(0칸)에서 다음은 1칸
}

TEST(NextStepOffset, NotYetSettledRepeatsCurrentStep) {
  MergeParams p;
  // 1칸(3.51m)을 향해 가는 중, 아직 절반(1.5m)만 옮겨간 상태 -> settle_tol
  // 밖이라 "정착"으로 안 본다 -> settled_step=round(1.5/3.51)=0 -> 다음도 1칸
  double off = nextStepOffset(3, /*d_actual=*/1.5, p);
  EXPECT_NEAR(off, p.lane_width, 1e-9);
}

TEST(NextStepOffset, SettledAtFirstStepAdvancesToSecond) {
  MergeParams p;
  // 1칸에 실제로 정착(오차 이내)
  double off = nextStepOffset(3, /*d_actual=*/p.lane_width, p);
  EXPECT_NEAR(off, 2.0 * p.lane_width, 1e-9);
}

TEST(NextStepOffset, DoesNotOvershootBeyondLaneSteps) {
  MergeParams p;
  // 이미 목표(3칸)에 정착 -> 더 안 나간다
  double off = nextStepOffset(3, /*d_actual=*/3.0 * p.lane_width, p);
  EXPECT_NEAR(off, 3.0 * p.lane_width, 1e-9);
}

TEST(NextStepOffset, NeverJumpsMultipleStepsAtOnce) {
  MergeParams p;
  // 여러 시작 위치에서 "한 틱에 나온 목표"와 "정착 칸" 차이가 1칸을 넘지
  // 않는지 확인 (칼치기 방지 핵심 불변식).
  for (double d : {0.0, 0.2, p.lane_width * 0.9, p.lane_width,
                   p.lane_width * 1.5, 2.0 * p.lane_width}) {
    int settled_step = static_cast<int>(std::round(d / p.lane_width));
    double off = nextStepOffset(3, d, p);
    int target_step = static_cast<int>(std::round(off / p.lane_width));
    EXPECT_LE(target_step - settled_step, 1) << "d=" << d;
  }
}

// --- StepTracker (히스테리시스 래칫) ---

TEST(StepTracker, StartsAtStepOne) {
  MergeParams p;
  StepTracker t;
  EXPECT_NEAR(t.next(3, 0.0, p), p.lane_width, 1e-9);
  EXPECT_EQ(t.committedStep(), 0);
}

TEST(StepTracker, JitterNearBoundaryDoesNotFlipTarget) {
  // 2026-09-24 실주행 재현: 경계(1칸=3.51m) 바로 근처에서 d_actual 이 노이즈로
  // 왔다갔다해도(3.50 <-> 3.52 등, 둘 다 settle_tol 0.6 안이라 "도달"로는
  // 보이지만) 목표 자체(반환값)는 흔들리면 안 된다 - 아직 committed 되기
  // 전까지는 계속 1칸(3.51)을 겨냥해야 한다.
  MergeParams p;
  StepTracker t;
  double off1 = t.next(3, p.lane_width - 0.05, p);  // 거의 도달, 살짝 못 미침
  double off2 = t.next(3, p.lane_width + 0.05, p);  // 살짝 넘침 (노이즈)
  double off3 = t.next(3, p.lane_width - 0.05, p);  // 다시 살짝 못 미침
  // 셋 다 "1칸에 도달"로 판정되는 범위라 committed_step 이 1로 올라가고,
  // 그 뒤로는 다음 목표(2칸)를 겨냥한다 - 한번 올라간 뒤엔 안 내려간다.
  EXPECT_NEAR(off1, 2.0 * p.lane_width, 1e-9);
  EXPECT_NEAR(off2, 2.0 * p.lane_width, 1e-9);
  EXPECT_NEAR(off3, 2.0 * p.lane_width, 1e-9);
}

TEST(StepTracker, NeverRegressesAfterCommit) {
  // 1칸에 확정 정착한 뒤, d_actual 이 다시 0 근처로(노이즈나 일시적 밀림)
  // 떨어져도 목표는 2칸(다음 미달성 칸)을 계속 겨냥해야 한다 - 뒤로 안 간다.
  MergeParams p;
  StepTracker t;
  t.next(3, p.lane_width, p);   // 1칸 확정
  ASSERT_EQ(t.committedStep(), 1);
  double off = t.next(3, 0.1, p);  // 갑자기 원위치 근처로 (노이즈 가정)
  EXPECT_NEAR(off, 2.0 * p.lane_width, 1e-9);
  EXPECT_EQ(t.committedStep(), 1);
}

TEST(StepTracker, AdvancesThroughAllStepsThenStops) {
  MergeParams p;
  StepTracker t;
  EXPECT_NEAR(t.next(3, 0.0, p), 1 * p.lane_width, 1e-9);
  EXPECT_NEAR(t.next(3, 1 * p.lane_width, p), 2 * p.lane_width, 1e-9);
  EXPECT_NEAR(t.next(3, 2 * p.lane_width, p), 3 * p.lane_width, 1e-9);
  EXPECT_NEAR(t.next(3, 3 * p.lane_width, p), 3 * p.lane_width, 1e-9);  // 더 안 감
  EXPECT_EQ(t.committedStep(), 3);
}

TEST(StepTracker, ResetGoesBackToStepZero) {
  MergeParams p;
  StepTracker t;
  t.next(3, p.lane_width, p);
  ASSERT_EQ(t.committedStep(), 1);
  t.reset();
  EXPECT_EQ(t.committedStep(), 0);
  EXPECT_NEAR(t.next(3, 0.0, p), p.lane_width, 1e-9);
}

// --- deadlineSpeedLimit ---

TEST(DeadlineSpeedLimit, AlreadyAtStepOneMeansNoLimit) {
  MergeParams p;
  EXPECT_NEAR(deadlineSpeedLimit(1, 5.0, p), NO_LIMIT, 1e-6);
  EXPECT_NEAR(deadlineSpeedLimit(2, 0.0, p), NO_LIMIT, 1e-6);
}

TEST(DeadlineSpeedLimit, FarFromDeadlineIsLoose) {
  MergeParams p;
  double far = deadlineSpeedLimit(0, 200.0, p);
  EXPECT_GT(far, 20.0);  // 사실상 무제한 (크루즈 속도보다 훨씬 큼)
}

TEST(DeadlineSpeedLimit, PastDeadlineStops) {
  MergeParams p;
  EXPECT_NEAR(deadlineSpeedLimit(0, -1.0, p), 0.0, 1e-9);
  EXPECT_NEAR(deadlineSpeedLimit(0, p.deadline_margin, p), 0.0, 1e-9);
}

TEST(DeadlineSpeedLimit, MonotonicallyDecreasesAsDeadlineApproaches) {
  MergeParams p;
  double seq[] = {100.0, 60.0, 30.0, 15.0, 10.0};
  double prev = -1.0;
  for (double d : seq) {
    double v = deadlineSpeedLimit(0, d, p);
    if (prev >= 0.0) EXPECT_LT(v, prev);
    prev = v;
  }
}

// --- gapAccepted ---

TEST(GapAccepted, NoNpcsAccepted) {
  MergeParams p;
  std::vector<NpcState> npcs;
  EXPECT_TRUE(gapAccepted(3.51, /*s_ego=*/50.0, /*v_ego=*/15.0, npcs, p,
                         /*lane_half_width=*/1.75));
}

TEST(GapAccepted, NpcInOtherLaneIgnored) {
  MergeParams p;
  std::vector<NpcState> npcs = {{55.0, 7.0, 15.0}};  // d=7 -> 목표차로(3.51) 아님
  EXPECT_TRUE(gapAccepted(3.51, 50.0, 15.0, npcs, p, 1.75));
}

TEST(GapAccepted, NpcTooCloseRejected) {
  MergeParams p;
  // 목표차로(d=3.51)에 자차 바로 앞(3m)에 같은 속도 NPC -> required(8.0) 안
  std::vector<NpcState> npcs = {{53.0, 3.51, 15.0}};
  EXPECT_FALSE(gapAccepted(3.51, 50.0, 15.0, npcs, p, 1.75));
}

TEST(GapAccepted, FastClosingNpcFromBehindRejected) {
  MergeParams p;
  // 지금은 30m 뒤라 여유 있어 보이지만, ego(15m/s)보다 훨씬 빠른 NPC(30m/s)가
  // 따라잡는 중 -> time_gap(1.5s) 안에 required 를 깨므로 거절돼야 한다.
  std::vector<NpcState> npcs = {{20.0, 3.51, 30.0}};  // s_ego=50, npc s=20 (뒤)
  EXPECT_FALSE(gapAccepted(3.51, 50.0, 15.0, npcs, p, 1.75));
}

TEST(GapAccepted, SlowFarNpcAccepted) {
  MergeParams p;
  // 목표차로에 NPC가 있지만 멀고(100m) 상대속도도 작아 여유 충분.
  std::vector<NpcState> npcs = {{150.0, 3.51, 15.0}};
  EXPECT_TRUE(gapAccepted(3.51, 50.0, 15.0, npcs, p, 1.75));
}
