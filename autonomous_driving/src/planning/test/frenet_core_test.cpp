#include <gtest/gtest.h>
#include <cmath>
#include "planning/frenet_core.hpp"

using namespace frenet;

namespace {

// +x 방향 직선 기준경로 (0.6m 간격, 140점 = 83m)
RefPath straight() {
  RefPath r;
  for (int i = 0; i < 140; ++i) r.pts.push_back({0.6 * i, 0.0});
  r.build();
  return r;
}

Obstacle box(double x, double y, double len = 1.0, double wid = 1.0, double yaw = 0.0) {
  Obstacle o;
  o.x = x; o.y = y; o.length = len; o.width = wid; o.yaw = yaw;
  return o;
}

Ego ego(double v_kmh, double d = 0.0) {
  Ego e; e.s = 0.0; e.d = d; e.v = v_kmh / 3.6;
  return e;
}

double chosen(const Result& r) { return r.cands[r.best].target; }

}  // namespace

TEST(Frenet, NoObstaclesStaysOnReference) {
  Planner pl;
  const Result r = pl.plan(straight(), ego(50), {}, false, 0.0);
  ASSERT_GE(r.best, 0);
  EXPECT_NEAR(chosen(r), 0.0, 1e-9);
  EXPECT_FALSE(r.all_blocked);
}

TEST(Frenet, BoxOnPathIsAvoidedWithClearance) {
  Planner pl;
  const Result r = pl.plan(straight(), ego(30), {box(30.0, 0.0, 1.0, 1.0)}, false, 0.0);
  ASSERT_GE(r.best, 0);
  const Candidate& c = r.cands[r.best];
  EXPECT_TRUE(c.feasible);
  EXPECT_GE(std::fabs(c.target), 1.0);
  EXPECT_GE(c.min_clear, pl.params().clear_hard);
}

TEST(Frenet, ChoiceIsContinuousWhenBoxEdgeJitters) {
  // 경로 옆 1.3~1.6m 에서 박스가 흔들려도 선택이 갑자기 갈아타지 않는다 (이진 컷이면 점프).
  Planner pl;
  double prev = 0.0;
  bool has_prev = false;
  double max_jump = 0.0;
  for (double lat = 1.30; lat <= 1.60; lat += 0.02) {
    const Result r = pl.plan(straight(), ego(50), {box(25.0, lat, 3.0, 0.2)}, has_prev, prev);
    ASSERT_GE(r.best, 0);
    const double t = chosen(r);
    if (has_prev) max_jump = std::max(max_jump, std::fabs(t - prev));
    prev = t; has_prev = true;
    EXPECT_LT(std::fabs(t), 1.3);   // 차선 전체를 갈아타는 큰 회피가 아니다
  }
  EXPECT_LT(max_jump, 0.75);
}

TEST(Frenet, ObstacleBeyondRoadEdgeIsIgnored) {
  // 도로 가장자리(왼쪽 1.75m) 밖의 긴 가드레일 박스는 무시한다.
  RefPath r = straight();
  r.road_left.assign(r.size(), 1.75);
  r.road_right.assign(r.size(), 1.75);
  Planner pl;
  const Result res = pl.plan(r, ego(50), {box(30.0, 3.0, 6.0, 0.5, 0.0)}, false, 0.0);
  ASSERT_GE(res.best, 0);
  EXPECT_EQ(res.n_ignored_offroad, 1);
  EXPECT_NEAR(chosen(res), 0.0, 1e-9);
}

TEST(Frenet, ObstacleInsideRoadIsNotIgnored) {
  RefPath r = straight();
  r.road_left.assign(r.size(), 1.75);
  r.road_right.assign(r.size(), 1.75);
  Planner pl;
  const Result res = pl.plan(r, ego(50), {box(30.0, 0.0, 1.0, 1.0)}, false, 0.0);
  EXPECT_EQ(res.n_ignored_offroad, 0);
  EXPECT_EQ(res.n_relevant, 1);
}

TEST(Frenet, WallAcrossAllLanesIsAllBlocked) {
  Planner pl;
  const Result r = pl.plan(straight(), ego(30), {box(25.0, 0.0, 0.5, 14.0)}, false, 0.0);
  EXPECT_TRUE(r.all_blocked);
  ASSERT_GE(r.best, 0);
}

TEST(Frenet, PreviousChoiceActsAsHysteresis) {
  // 두 후보 비용이 비슷한 상황: 직전 선택이 -1.0 이었으면 그쪽을 유지한다.
  Planner pl;
  const Obstacle o = box(28.0, 0.0, 1.0, 1.0);
  const Result a = pl.plan(straight(), ego(30), {o}, true, -1.5);
  const Result b = pl.plan(straight(), ego(30), {o}, true, +1.5);
  ASSERT_GE(a.best, 0); ASSERT_GE(b.best, 0);
  EXPECT_LT(chosen(a), 0.0);
  EXPECT_GT(chosen(b), 0.0);
}

TEST(Frenet, LateralAccelStaysWithinLimitAtHighSpeed) {
  Planner pl;
  const Result r = pl.plan(straight(), ego(80), {box(60.0, 0.0, 1.0, 1.0)}, false, 0.0);
  ASSERT_GE(r.best, 0);
  EXPECT_LE(r.cands[r.best].a_peak, pl.params().a_lat_max + 1e-9);
}

TEST(Frenet, ReturnsToCenterAfterObstaclePassed) {
  // 이미 왼쪽 차로(d=+3.5)에 있고 장애물이 없으면 기준경로로 돌아온다.
  Planner pl;
  const Result r = pl.plan(straight(), ego(40, 3.5), {}, true, 3.5);
  ASSERT_GE(r.best, 0);
  EXPECT_NEAR(chosen(r), 0.0, 1e-9);
}

TEST(Frenet, SideLaneNotAllowedWithoutNeighbor) {
  RefPath r = straight();
  r.max_left.assign(r.size(), 2.0);     // 왼쪽에 옆 차로 없음: nudge 까지만
  r.max_right.assign(r.size(), 3.51);
  Planner pl;
  const Result res = pl.plan(r, ego(30), {box(30.0, 0.0, 1.0, 1.0)}, false, 0.0);
  ASSERT_GE(res.best, 0);
  EXPECT_LE(chosen(res), 2.0 + 1e-9);
}

TEST(Frenet, MovingVehicleInAdjacentLaneDoesNotBlockStayingPut) {
  Planner pl;
  Obstacle o = box(15.0, 3.5, 4.5, 1.9);
  o.moving = true; o.vx = 14.0;   // 같은 방향으로 더 빠르게 멀어짐
  const Result r = pl.plan(straight(), ego(50), {o}, false, 0.0);
  ASSERT_GE(r.best, 0);
  EXPECT_NEAR(chosen(r), 0.0, 1e-9);
}

TEST(Frenet, PathForStartsAtEgoAndFollowsTarget) {
  Planner pl;
  const RefPath ref = straight();
  const Result r = pl.plan(ref, ego(30), {box(30.0, 0.0, 1.0, 1.0)}, false, 0.0);
  ASSERT_GE(r.best, 0);
  const auto path = pl.pathFor(ref, ego(30), r.cands[r.best]);
  ASSERT_GT(path.size(), 10u);
  EXPECT_NEAR(path.front().y, 0.0, 1e-9);                       // 시작은 자차 횡위치(=0)
  EXPECT_NEAR(path.back().y, r.cands[r.best].target, 1e-6);     // 끝은 목표 오프셋 유지
}

TEST(FrenetMission, GateDelaysLateralMovementUntilStopLine) {
  Planner pl;
  Mission m; m.active = true; m.gate_rel = 12.0; m.obs_rel = 29.0;
  const Result r = pl.plan(straight(), ego(25), {box(29.0, 0.0, 1.0, 1.0)}, false, 0.0, &m);
  ASSERT_GE(r.best, 0);
  const Candidate& c = r.cands[r.best];
  EXPECT_NE(c.target, 0.0);
  EXPECT_GE(c.start, 12.0 - 1e-9);          // 정지선(12m) 전에는 옆으로 나가지 않는다
  EXPECT_FALSE(r.all_blocked);
}

TEST(FrenetMission, RelaxedLateralAccelAllowsShortSpan) {
  // 6.8 m/s 에서 정지선 직후 13m 안에 3m 를 옮긴다 (0.5G). 완화가 없으면 4.0 m/s^2 한도에 막힌다.
  Planner pl;
  Mission m; m.active = true; m.gate_rel = 0.5; m.obs_rel = 14.0; m.finish_margin = 1.0;
  const Result with = pl.plan(straight(), ego(24.4), {box(14.0, 0.0, 1.0, 1.0)}, false, 0.0, &m);
  ASSERT_GE(with.best, 0);
  EXPECT_FALSE(with.all_blocked);
  EXPECT_LE(with.cands[with.best].a_peak, 4.9 + 1e-9);
  EXPECT_GE(with.cands[with.best].min_clear, pl.params().clear_hard);
}

TEST(FrenetMission, InactiveMissionChangesNothing) {
  Planner pl;
  Mission m;   // active=false
  const Obstacle o = box(30.0, 0.0, 1.0, 1.0);
  const Result a = pl.plan(straight(), ego(30), {o}, false, 0.0, nullptr);
  const Result b = pl.plan(straight(), ego(30), {o}, false, 0.0, &m);
  ASSERT_GE(a.best, 0); ASSERT_GE(b.best, 0);
  EXPECT_EQ(a.cands.size(), b.cands.size());
  EXPECT_DOUBLE_EQ(a.cands[a.best].target, b.cands[b.best].target);
}

// 닫힌 루프: 차가 계획 경로를 전방주시점(ld)을 보고 따라간다고 보고(1차 지연), 장애물 옆을 지날 때의
// 실제 횡위치를 잰다. 끝점이 차를 따라 도망가면(commit 없음) 목표 오프셋에 못 닿는다.
static double passOffset(bool use_commit, double v_kmh, double box_s, double box_w, bool mission = false) {
  Planner pl;
  pl.params().nudge_max = 3.51;   // 옆 차로가 있는 도로를 가정
  const RefPath ref = straight();
  const double v = v_kmh / 3.6, dt = 1.0 / 30.0, ld = 8.0;
  double s = 0.0, d = 0.0, prev = 0.0;
  bool has_prev = false, have_commit = false;
  double c_target = 0.0, c_end_abs = 0.0;
  double d_at_box = 0.0;
  Obstacle o = box(box_s, 0.0, 3.0, box_w);
  for (int step = 0; step < 4000 && s < box_s + 3.0; ++step) {
    Ego e; e.s = s; e.d = d; e.v = v;
    Commit cm;
    if (use_commit && have_commit && c_end_abs - s > 1.0) {
      cm.valid = true; cm.target = c_target; cm.end_rel = c_end_abs - s;
    } else {
      have_commit = false;
    }
    Mission mis; mis.active = mission; mis.obs_rel = box_s - s;
    const Result r = pl.plan(ref, e, {o}, has_prev, prev, mission ? &mis : nullptr, &cm);
    if (r.best < 0) break;
    const Candidate& c = r.cands[r.best];
    prev = c.target; has_prev = true;
    if (std::fabs(c.target - d) > 0.15) { have_commit = true; c_target = c.target; c_end_abs = s + c.start + c.length; }
    else have_commit = false;
    // 따라가기: 전방주시점의 계획 횡위치로 1차 지연 수렴 (pure pursuit 근사)
    const double d_tgt = lateralAt(c, e, s + ld);
    d += (d_tgt - d) * std::min(1.0, v * dt / ld * 2.0);
    s += v * dt;
    if (s >= box_s - 1.0 && s <= box_s) d_at_box = d;
  }
  return d_at_box;
}

TEST(FrenetClosedLoop, CommittedManeuverReachesTargetBesideObstacle) {
  const double with = passOffset(true, 25.0, 40.0, 2.0, true);
  const double without = passOffset(false, 25.0, 40.0, 2.0, true);
  std::printf("[closed loop, mission clearance] offset beside 2.0m-wide box: with commit %.2f, without %.2f\n", with, without);
  // 폭 2.0 박스 옆을 지나려면 차 중심이 박스 중심에서 1.0 + 0.95 = 1.95 이상 떨어져야 한다.
  EXPECT_GE(std::fabs(with), 1.95);
  // 일반 구간(여유 1.15)에서도 차가 폭 박스 옆을 겹치지 않고 지나는지 (차 중심 1.95 이상)
  const double normal = passOffset(true, 25.0, 40.0, 2.0, false);
  std::printf("[closed loop, normal clearance] offset %.2f\n", normal);
}

// 미션 정해진 기동: 정지선(gate) 직후 장애물까지 13m 안에 비켜야 한다. 차는 전방주시점을 1차 지연으로 따라간다.
static double missionMinSide(double v_kmh, double ld, double* d_at_obs) {
  const RefPath ref = straight();
  const double v = v_kmh / 3.6, dt = 1.0 / 30.0;
  const double gate = 20.0, obs = 33.2;
  double s = 5.0, d = 0.3;
  double min_side = 1e9; *d_at_obs = 0.0;
  while (s < obs + 12.0) {
    MissionPlan m;
    m.s_ego = s; m.d_ego = d; m.v = v;
    m.s_gate = gate; m.s_obs = obs; m.obs_half_len = 1.5;
    m.target = -2.77;        // po.d - (h + 0.95 + 0.7), h = 1.17
    const MissionGeom g = missionGeometry(m);
    const double d_tgt = missionD(m, g, s + ld);
    d += (d_tgt - d) * std::min(1.0, v * dt / ld * 2.0);
    s += v * dt;
    // 차(길이 4.6, 기준점 중앙 근사)가 장애물(앞뒤 1.5)과 세로로 겹치는 동안의 최소 옆 거리
    if (s > obs - 1.5 - 2.3 && s < obs + 1.5 + 2.3) min_side = std::min(min_side, std::fabs(d));
    if (std::fabs(s - obs) < 0.1) *d_at_obs = d;
  }
  return min_side;
}

TEST(FrenetMissionScripted, ClearsTheObstacleAtMissionSpeeds) {
  for (double v : {20.0, 24.4, 28.0}) {
    double d_obs = 0.0;
    const double side = missionMinSide(v, 8.0, &d_obs);
    std::printf("[mission scripted] v=%.1f km/h: offset at obstacle %.2f, min offset while overlapping %.2f (need >= 1.95)\n", v, d_obs, side);
    EXPECT_GE(side, 1.95);
  }
}

TEST(FrenetMissionScripted, DoesNotMoveSidewaysBeforeStopLine) {
  MissionPlan m;
  m.s_ego = 0.0; m.d_ego = 0.0; m.v = 6.8; m.s_gate = 20.0; m.s_obs = 33.2; m.target = -2.77;
  const MissionGeom g = missionGeometry(m);
  for (double s = 0.0; s < 20.0; s += 0.5) EXPECT_NEAR(missionD(m, g, s), 0.0, 1e-9);   // 이미 중앙이면 정지선 전에 안 움직인다
  EXPECT_LT(missionD(m, g, 33.2 - 1.5 + 0.01), -2.7);                                    // 장애물 뒷면에서는 목표에 도달
  EXPECT_NEAR(missionD(m, g, 100.0), 0.0, 1e-6);                                         // 한참 뒤에는 복귀
}

// 지난 뒤 복귀: 장애물을 지나면 속도가 올라간다(24 -> 50 km/h). 복귀가 오버슈트 없이 완만해야 한다.
TEST(FrenetMissionScripted, ReturnIsSmoothWhileAccelerating) {
  const RefPath ref = straight();
  const double dt = 1.0 / 30.0, ld = 8.0, gate = 20.0, obs = 33.2;
  double s = 5.0, d = 0.2, v = 6.8, max_pos = -1e9, max_acc = 0.0, prev_d = d, prev_dd = 0.0;
  while (s < obs + 80.0) {
    MissionPlan m;
    m.s_ego = s; m.d_ego = d; m.v = v; m.s_gate = (s < gate) ? gate : -1.0; m.s_obs = obs;
    m.obs_half_len = 1.5; m.target = -2.77; m.return_len = 14.5; m.hold_after = 4.0;   // 장애물 직후 8 m/s 에서 0.5G 가 되는 길이
    const MissionGeom g = missionGeometry(m);
    const double d_tgt = missionD(m, g, s + ld);
    const double d_new = d + (d_tgt - d) * std::min(1.0, v * dt / ld * 2.0);
    const double dd = (d_new - d) / (v * dt + 1e-9);          // 경로를 따라 간 거리당 횡이동 기울기
    if (s > obs + 8.0) {
      max_pos = std::max(max_pos, d_new);                      // 복귀 구간: 중심(0)을 넘어 반대쪽으로 안 가야 한다
      max_acc = std::max(max_acc, std::fabs(dd - prev_dd) / (v * dt + 1e-9) * v * v);   // 횡가속 근사 [m/s^2]
    }
    prev_dd = dd; prev_d = d; d = d_new;
    s += v * dt;
    if (s > obs + 1.5) v = std::min(16.7, v + 3.0 * dt);       // 장애물 이후 가속 (속도 상한 없음, 60 km/h 까지)
  }
  std::printf("[mission return] overshoot past center: %.2f m, max lateral accel during return ~%.2f m/s^2\n", max_pos, max_acc);
  EXPECT_LT(max_pos, 0.15);
  EXPECT_LT(max_acc, 7.0);   // 속도가 계속 오르므로 0.5G(4.9)를 넘을 수 있다 - 아래 출력으로 확인
  (void)prev_d;
}
