#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <memory>
#include <string>
#include <thread>

#include "local_planner_fixture.h"
#include "voxel_runs_map.h"
#include "mgg_core/graph_expansion.h"
#include "mgg_core/local_route.h"
#include "mgg_core/planning_cancellation.h"
#include "mgg_core/planning_budget.h"
using namespace mgg;

namespace {
void expectProfilePartition(const LocalPlanResult& result) {
  const auto& p = result.profile;
  double sum = 0;
  for (double ms : {p.ground_ms, p.lattice_ms, p.dijkstra_ms,
                    p.certification_ms, p.other_ms}) {
    EXPECT_TRUE(std::isfinite(ms));
    EXPECT_GE(ms, 0);
    sum += ms;
  }
  EXPECT_NEAR(sum, result.cycle_ms, 1e-8);
}
}

TEST(LocalPlanner, ProfilePartitionsSuccessfulAndEarlyReturnWork) {
  mgg_test::LocalScene s;
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  auto in = s.inputs();
  const auto unprofiled = planner.plan(in, {});
  ASSERT_TRUE(unprofiled.path) << unprofiled.reason;
  EXPECT_FALSE(unprofiled.profile.grid_profile_enabled);
  EXPECT_EQ(unprofiled.profile.grid_work.projection.calls, 0u);
  EXPECT_EQ(unprofiled.profile.grid_build_total.calls, 0u);
  EXPECT_EQ(unprofiled.profile.edge_admissibility.calls, 0u);
  planner.reset();  // Exercise cold geometry, not the previous edge cache.
  in.profile_grid = true;
  const auto moving = planner.plan(in, {});
  ASSERT_TRUE(moving.path) << moving.reason;
  expectProfilePartition(moving);
  EXPECT_EQ(moving.profile.ground_ms, 0);  // Ground repair belongs to the driver.
  EXPECT_GT(moving.profile.lattice_ms, 0);
  EXPECT_GT(moving.profile.dijkstra_ms, 0);
  EXPECT_GT(moving.profile.certification_ms, 0);
  EXPECT_GT(moving.profile.lattice_vertices, 1u);
  EXPECT_GT(moving.profile.lattice_edges, 0u);
  EXPECT_GT(moving.profile.certification_calls, 0u);
  EXPECT_GE(moving.profile.certification_poses, moving.path->poses.size());
  const auto& p = moving.profile;
  EXPECT_GT(p.grid_build_total.calls, 0u);
  EXPECT_GT(p.grid_goal_link_total.calls, 0u);
  EXPECT_GT(p.grid_work.lattice.calls, 0u);
  EXPECT_LE(p.grid_work.lattice.ns, p.grid_build_total.ns + p.grid_goal_link_total.ns);
  EXPECT_LE(p.grid_build_total.ms() + p.grid_goal_link_total.ms(), p.lattice_ms);
  EXPECT_GT(p.grid_work.projection.calls, 0u);
  EXPECT_GT(p.grid_work.ground_rays.calls, 0u);
  EXPECT_GT(p.grid_work.edge_checks.calls, 0u);
  EXPECT_GT(p.edge_admissibility.calls, 0u);
  EXPECT_GT(p.edge_pending_queries.calls, 0u);
  EXPECT_GT(p.edge_refused_footprints.calls, 0u);
  EXPECT_LE(p.edge_pending_queries.ns + p.edge_refused_footprints.ns,
            p.edge_admissibility.ns);
  for (const auto* counter : {&p.grid_work.projection, &p.grid_work.ground_rays,
                             &p.grid_work.edge_checks, &p.edge_admissibility})
    EXPECT_LE(counter->ms(), p.lattice_ms);
  // Terminal certification projects ground, but must not leak into grid work.
  in.target = in.pose.head<3>();
  const auto terminal = planner.plan(in, {});
  ASSERT_TRUE(terminal.path) << terminal.reason;
  ASSERT_TRUE(terminal.path->reaches_goal);
  EXPECT_GT(terminal.profile.certification_calls, 0u);
  EXPECT_EQ(terminal.profile.grid_work.projection.calls, 0u);
  EXPECT_EQ(terminal.profile.grid_build_total.calls, 0u);
  EXPECT_EQ(terminal.profile.edge_admissibility.calls, 0u);
  in.target.reset();
  const auto waiting = planner.plan(in, {});
  expectProfilePartition(waiting);
  EXPECT_EQ(waiting.profile.lattice_ms, 0);
  EXPECT_EQ(waiting.profile.dijkstra_ms, 0);
  EXPECT_EQ(waiting.profile.certification_ms, 0);
  EXPECT_EQ(waiting.profile.certification_calls, 0u);
}

TEST(LocalPlanner, CorridorAndSplice) {
  mgg_test::LocalScene s;
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  auto in = s.inputs();
  auto first = planner.plan(in, {});
  ASSERT_TRUE(first.path) << first.reason;
  EXPECT_TRUE(first.candidate_count && *first.candidate_count > 0);
  EXPECT_GE(pathLength(*first.path), 6);
  EXPECT_LE(pathLength(*first.path), 10);
  in.executing_path = first.path;
  in.progress_m = 0.5;
  in.pose = first.path->poses[2];
  auto next = planner.plan(in, {});
  ASSERT_TRUE(next.path) << next.reason;
  auto prefix = committedPrefix(*first.path, in.progress_m,
                                commitmentLength(in.speed_mps, in.braking));
  ASSERT_EQ(next.path->prefix_length, prefix.poses.size());
  for (size_t i = 0; i < prefix.poses.size(); ++i)
    EXPECT_EQ(next.path->poses[i], prefix.poses[i]);
  EXPECT_EQ(next.path->kind, LocalPathKind::kExtend);
  EXPECT_EQ(next.path->extends_sequence_id, first.path->sequence_id);
  EXPECT_EQ(next.path->session_id, in.session_id);
  EXPECT_TRUE(planner.pathStillCertified(*next.path, 0));
  in.executing_invalid = true;
  auto broken = planner.plan(in, {});
  ASSERT_TRUE(broken.path) << broken.reason;
  EXPECT_EQ(broken.path->kind, LocalPathKind::kBreak);
  EXPECT_EQ(broken.path->poses.front(), in.pose);
}
TEST(LocalPlanner, StatusCompleteness) {
  mgg_test::LocalScene s;
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  auto in = s.inputs();
  s.layer.reset(in.pose.head<3>(), 0);
  auto pending = planner.plan(in, {});
  EXPECT_EQ(pending.status, LocalStatus::kWaitingForMap);
  EXPECT_FALSE(pending.checks_complete);
  s.layer.recheck(std::chrono::steady_clock::now() + std::chrono::seconds(20));
  in.target.reset();
  const auto waiting = planner.plan(in, {});
  EXPECT_EQ(waiting.status, LocalStatus::kBlocked);
  EXPECT_EQ(waiting.reason, "waiting for global target");
  EXPECT_TRUE(waiting.checks_complete);  // completed work, still no exploration completion
}

TEST(LocalPlanner, PendingElsewhereStillMoves) {
  mgg_test::LocalScene s;
  MapChange change{2,
                   {Eigen::AlignedBox3d(Eigen::Vector3d(-7.9, -7.9, -0.1),
                                        Eigen::Vector3d(-7.7, -7.7, 0.1))},
                   false};
  s.layer.withdraw(change);
  ASSERT_GT(s.layer.pendingCount(), 0);
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  auto result = planner.plan(s.inputs(), change);
  ASSERT_TRUE(result.path) << result.reason;
  EXPECT_EQ(result.status, LocalStatus::kMoving);
  auto in = s.inputs();
  in.target.reset();
  const auto waiting = planner.plan(in, {});
  EXPECT_NE(waiting.status, LocalStatus::kNoLocalTarget);
  EXPECT_FALSE(waiting.path);
  EXPECT_FALSE(waiting.checks_complete);  // Pending work elsewhere is still measured.
}
TEST(LocalPlanner, CertificationNotFallback) {
  mgg_test::LocalScene s;
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  auto in = s.inputs();
  s.map.narrow = true;
  in.pose = {2, 0, .5, 0};
  in.target = Eigen::Vector3d(6, 0, .5);
  ASSERT_TRUE(planner.plan(in, {}).path);
  in.no_go_zones.set({{4, 0}}, .85);  // Its edge clear of the lattice's cells, nudged or not.
  ASSERT_FALSE(in.no_go_zones.inside(in.pose.head<3>()));
  EXPECT_FALSE(planner.plan(in, {}).path);
  in.no_go_zones.set({}, 0);
  s.map.narrow = false;
  s.cache.flushAll();
  in = s.inputs();
  in.target.reset();
  s.map.boundary_unknown = true;
  EXPECT_FALSE(planner.plan(in, {}).path);
  // Translation is collision-free, but facing backwards requires a spin.
  LocalPathPlan sharp;
  sharp.poses = {{2, 0, .5, 0}, {1.75, 0, .5, M_PI}, {1.5, 0, .5, M_PI}};
  sharp.reverse = {false, false, false};
  s.map.narrow = true;
  s.cache.flushAll();
  GroundProjection ground(s.map, s.planning);
  ExpandContext ctx;
  ctx.map = &s.map;
  ctx.ground = &ground;
  ctx.robot = &s.robot;
  ctx.planning = &s.planning;
  ctx.robot_box_size = s.robot.getPlanningSize();
  ASSERT_TRUE(groundShortcutSegmentAdmissible(
      ctx, sharp.poses.front().head<3>(), sharp.poses.back().head<3>(), true));
  ASSERT_FALSE(roomToTurn(s.map, s.robot, s.planning, sharp.poses.front()));
  // No room to spin: refused, though translation is clear. A forward path
  // is certified for the turn on the spot the controller makes onto it.
  EXPECT_FALSE(planner.pathStillCertified(sharp, 0));
  s.map.narrow = false;
  s.cache.flushAll();
  ASSERT_TRUE(roomToTurn(s.map, s.robot, s.planning, sharp.poses.front()));
  EXPECT_TRUE(planner.pathStillCertified(sharp, 0));
}
TEST(LocalPlanner, FinalNotIntermediateGoal) {
  mgg_test::LocalScene s;
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  auto in = s.inputs();
  in.speed_mps = 0.3;
  in.target = Eigen::Vector3d(1, 0, 0.5);
  auto short_terminal = planner.plan(in, {});
  ASSERT_TRUE(short_terminal.path) << short_terminal.reason;
  EXPECT_TRUE(short_terminal.path->reaches_goal);
  EXPECT_LT(pathLength(*short_terminal.path), 6);
  in.target = Eigen::Vector3d(20, 0, 0.5);
  in.coarse_route = {{7, 0, 0.5}, {20, 0, 0.5}};
  auto exit = planner.plan(in, {});
  ASSERT_TRUE(exit.path) << exit.reason;
  EXPECT_FALSE(exit.path->reaches_goal);
  in.speed_mps = 0;
  in.goal_tolerance_m = 0.2;
  in.target = Eigen::Vector3d(0.2, 0, 0.5);
  auto at = planner.plan(in, {});
  ASSERT_TRUE(at.path);
  EXPECT_TRUE(at.path->reaches_goal);
  EXPECT_EQ(at.path->poses.size(), 1u);
  in.target = Eigen::Vector3d(0.201, 0, 0.5);
  auto beyond = planner.plan(in, {});
  ASSERT_TRUE(beyond.path);
  EXPECT_GT(beyond.path->poses.size(), 1u);
  // Nonterminal endpoint near an intermediate waypoint is not the final goal.
  EXPECT_FALSE(exit.path->reaches_goal);
}

TEST(LocalPlanner, StoppingCommitmentAndTooShortCandidate) {
  mgg_test::LocalScene s;
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  auto in = s.inputs();
  in.speed_mps = 1;
  in.braking.deceleration_mps2 = 0.3;
  in.target = Eigen::Vector3d(2.5, 0, 0.5);
  auto capped = planner.plan(in, {});
  ASSERT_TRUE(capped.path) << capped.reason;
  EXPECT_GE(capped.path->commit_length_m,
            commitmentLength(in.speed_mps, in.braking));
  in.target = Eigen::Vector3d(1, 0, 0.5);
  EXPECT_FALSE(planner.plan(in, {}).path);
  in.speed_mps = 0;
  auto stopped = planner.plan(in, {});
  ASSERT_TRUE(stopped.path) << stopped.reason;
  EXPECT_GT(stopped.path->commit_length_m, in.braking.margin_m);
}

TEST(LocalPlanner, DirtyOrPendingPrefixWithdrawsImmediately) {
  mgg_test::LocalScene s;
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  auto first = planner.plan(s.inputs(), {});
  ASSERT_TRUE(first.path);
  EXPECT_TRUE(planner.pathStillCertified(*first.path, 0));
  MapChange change{3,
                   {Eigen::AlignedBox3d(Eigen::Vector3d(1, -.1, -.1),
                                        Eigen::Vector3d(1.2, .1, .1))},
                   false};
  s.layer.withdraw(change);
  s.cache.withdraw(change);
  EXPECT_FALSE(planner.pathStillCertified(*first.path, 0));
  auto in = s.inputs();
  in.executing_path = first.path;
  auto pending = planner.plan(in, change);
  EXPECT_FALSE(pending.path);
  EXPECT_FALSE(pending.checks_complete);
  s.layer.recheck(std::chrono::steady_clock::now() + std::chrono::seconds(20));
  s.map.wall = true;
  EXPECT_FALSE(planner.pathStillCertified(*first.path, 0));
}

TEST(LocalPlanner, EndpointBeyondGoalToleranceIsNotTerminal) {
  mgg_test::LocalScene s;
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  auto in = s.inputs();
  in.target = Eigen::Vector3d(7.3, 7.3, 0.5);
  in.goal_tolerance_m = 0.1;
  auto beyond = planner.plan(in, {});
  ASSERT_TRUE(beyond.path) << beyond.reason;
  EXPECT_FALSE(beyond.path->reaches_goal);
  const double gap = (beyond.path->poses.back().head<3>() - *in.target).norm();
  EXPECT_GT(gap, in.goal_tolerance_m);
  in.goal_tolerance_m = gap + 1e-6;
  auto at = planner.plan(in, {});
  ASSERT_TRUE(at.path) << at.reason;
  EXPECT_TRUE(at.path->reaches_goal);
}

TEST(LocalPlanner, LocalGainCannotOverrideGlobalTarget) {
  mgg_test::LocalScene s;
  s.map.interior_unknown = true;
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  auto in = s.inputs();
  in.target = Eigen::Vector3d(-6, 0, .5);
  auto result = planner.plan(in, {});
  ASSERT_TRUE(result.path) << result.reason;
  EXPECT_LT(result.path->poses.back().x(), -5.5);
}

TEST(LocalPlanner, StationaryTerminalWhileSlowingDown) {
  mgg_test::LocalScene s;
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  auto in = s.inputs();
  auto previous = planner.plan(in, {});
  ASSERT_TRUE(previous.path);
  in.executing_path = previous.path;
  in.target = Eigen::Vector3d(.2, 0, .5);
  in.goal_tolerance_m = .2;
  for (double speed : {.2, 1e-6}) {
    in.speed_mps = speed;
    auto terminal = planner.plan(in, {});
    ASSERT_TRUE(terminal.path) << terminal.reason;
    EXPECT_EQ(terminal.status, LocalStatus::kMoving);
    EXPECT_TRUE(terminal.path->reaches_goal);
    ASSERT_EQ(terminal.path->poses.size(), 1u);
    EXPECT_EQ(terminal.path->poses.front(), in.pose);
    EXPECT_EQ(terminal.path->kind, LocalPathKind::kBreak);
    EXPECT_EQ(terminal.path->commit_length_m, 0);
    EXPECT_EQ(terminal.path->prefix_length, 1u);
  }
}

namespace {
using Tops = std::map<std::pair<std::int64_t, std::int64_t>, double>;
Tops surface(const std::function<double(double, double)>& height) {
  Tops tops;
  for (int x = -50; x <= 50; ++x)
    for (int y = -50; y <= 50; ++y)
      tops[{x, y}] = height(0.2 * (x + 0.5), 0.2 * (y + 0.5));
  return tops;
}
// A 0.16 m dome 2 m across centred on (cx, 0), as SubT's (dome1).
std::function<double(double, double)> dome(double cx) {
  return [cx](double x, double y) {
    const double r = std::hypot(x - cx, y);
    return r < 1.0 ? 0.16 * std::pow(std::cos(M_PI_2 * r), 2) : 0.0;
  };
}
const double kRamp = std::tan(16 * M_PI / 180);
// A Bunker's planning box.
const Eigen::Vector3d kBunkerBox{1.073, 0.828, 0.45};
// crestStart of a straight drive along +x from x0 to x1 at driving height
// over `height`, committed to its end, driven from x = robot (default x0).
std::optional<double> crestAt(const std::function<double(double, double)>& height,
                              double x0, double x1, std::optional<double> robot = {}) {
  const mgg_test::TerrainFixture map(0.2, surface(height));
  const PlanningParams planning = mgg_test::localPlanning();
  LocalPathPlan path;
  for (double x = x0; x <= x1 + 1e-9; x += 0.2) {
    path.poses.push_back(StateVec(x, 0, height(x, 0) + planning.max_ground_height, 0));
    path.reverse.push_back(false);
  }
  path.commit_length_m = pathLength(path);
  const double r = robot.value_or(x0);
  return crestStart(path, Eigen::Vector3d(r, 0, height(r, 0) + planning.max_ground_height),
                    GroundProjection(map, planning, true), kBunkerBox);
}
}  // namespace

// A Bunker stopped with its front over a crest's face from 0.5-1.5 m/s tipped
// (CrestSpeed 2026-11-23): it is to be at 0.4 m/s from where its front
// reaches the face, about a half body short of the 0.16 m dome's top (x 4).
TEST(CrestStart, ADomesCrestIsWhereTheFrontReachesItsFace) {
  const auto far = crestAt(dome(4), 0, 7);
  ASSERT_TRUE(far);
  EXPECT_GT(*far, 3.2);
  EXPECT_LT(*far, 3.8);
  EXPECT_EQ(crestAt(dome(4), 0, 7, 2.5), far) << "the same point from nearer";
}

// The bench's window runs to 0.2 m past the tip pose: a robot is held until
// it is a body length past the crest (cs2-after-dome1-r2 stopped from 0.87
// m/s 0.57 m past the top on a path that had no cap: 29.0 degrees).
TEST(CrestStart, ItHoldsUntilABodyLengthPastTheCrest) {
  const auto crest = crestAt(dome(4), 0, 7);
  ASSERT_TRUE(crest);
  EXPECT_EQ(crestAt(dome(4), 0, 7, 4.4), crest) << "past it on a path from before it";
  EXPECT_EQ(crestAt(dome(4), 4.4, 7), 0.0) << "a path from past it: from its start";
  EXPECT_FALSE(crestAt(dome(4), 5.6, 7)) << "a body length past the dome";
}

TEST(CrestStart, AUniformRampAndAFlatFloorHaveNone) {
  EXPECT_FALSE(crestAt([](double, double) { return 0.0; }, 0, 7));
  EXPECT_FALSE(crestAt([](double x, double) { return kRamp * x; }, 0, 7)) << "up";
  EXPECT_FALSE(crestAt([](double x, double) { return -kRamp * x; }, 0, 7)) << "down";
  // Onto the ramp from the floor and off it onto the floor: the ground
  // rises ahead, no crest.
  EXPECT_FALSE(crestAt([](double x, double) { return kRamp * std::max(0.0, x - 3); }, 0, 7));
  EXPECT_FALSE(crestAt([](double x, double) { return -kRamp * std::min(3.0, x); }, 0, 7));
}

TEST(CrestStart, TheRampLipHasOne) {
  // From its flat top down the 16 degree ramp, and up the ramp onto its top.
  const auto lip = crestAt([](double x, double) { return -kRamp * std::max(0.0, x - 3); }, 1.5, 7);
  ASSERT_TRUE(lip);
  EXPECT_GT(*lip, 0.5);
  EXPECT_LT(*lip, 1.5);
  const auto top = crestAt([](double x, double) { return kRamp * std::min(3.0, x); }, 1.5, 7);
  ASSERT_TRUE(top);
  EXPECT_GT(*top, 0.5);
  EXPECT_LT(*top, 1.6);
  // Commitment ends before the lip: the fence stops it there anyway.
  const mgg_test::TerrainFixture map(0.2, surface([](double x, double) {
    return -kRamp * std::max(0.0, x - 3);
  }));
  const PlanningParams planning = mgg_test::localPlanning();
  LocalPathPlan path;
  for (double x = 0; x <= 7; x += 0.2) {
    path.poses.push_back(StateVec(x, 0, planning.max_ground_height - kRamp * std::max(0.0, x - 3), 0));
    path.reverse.push_back(false);
  }
  path.commit_length_m = 1.0;
  EXPECT_FALSE(crestStart(path, path.poses.front().head<3>(),
                          GroundProjection(map, planning, true), kBunkerBox));
}

// robot_0's map of the 16 degree SubT ramp (2026-09-24, MOLA's 0.2 m grid
// with its noise): no crest along its steady climb, one over its top.
TEST(CrestStart, TheSubTRampsMapHasOneOnlyOverItsTop) {
  const mgg_test::TerrainFixture map(std::string(MGG_TEST_DATA_DIR) + "/subt_ramp.txt");
  const PlanningParams planning = mgg_test::localPlanning();
  const GroundProjection ground(map, planning, true);
  const auto start = [&](std::size_t from, std::size_t to) {
    LocalPathPlan path;
    for (std::size_t i = from; i <= to; ++i) {
      Eigen::Vector3d p = map.poses()[i] + Eigen::Vector3d(0, 0, 0.3);
      VoxelStatus status;
      p.z() -= ground.projectSample(p, status) - planning.max_ground_height;
      path.poses.push_back(StateVec(p.x(), p.y(), p.z(), 0));
      path.reverse.push_back(false);
    }
    path.commit_length_m = pathLength(path);
    return crestStart(path, path.poses.front().head<3>(), ground, kBunkerBox);
  };
  EXPECT_FALSE(start(0, 13)) << "its first 4.5 m";
  EXPECT_FALSE(start(19, 28)) << "8 to 12.4 m";
  EXPECT_TRUE(start(36, 43)) << "over its top";
}

// The planner's path over a dome carries the crest speed, not a speed it
// could brake from: one number held for the path crossed dome1 at 0.77-1.03
// m/s (cs2-after-dome1).
TEST(CrestSpeed, ThePlannerCapsItsPathOverADomeToTheCrestSpeed) {
  mgg_test::LocalScene s(surface(dome(1.6)));
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  auto in = s.inputs();
  in.speed_mps = 1.5;
  const auto over = planner.plan(in, {});
  ASSERT_TRUE(over.path) << over.reason;
  EXPECT_DOUBLE_EQ(over.path->speed_cap_mps, kCrestSpeedMps);
  mgg_test::LocalScene flat;
  LocalPlanner on_flat(flat.map, flat.layer, flat.cache, flat.planning, flat.robot);
  const auto level = on_flat.plan(in, {});
  ASSERT_TRUE(level.path) << level.reason;
  EXPECT_EQ(level.path->speed_cap_mps, 0);
}

// A robot standing on a dome's face just past its top is held there.
TEST(CrestSpeed, ThePlannerHoldsARobotStandingPastTheTop) {
  mgg_test::LocalScene s(surface(dome(-0.4)));
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  const auto past = planner.plan(s.inputs(), {});
  ASSERT_TRUE(past.path) << past.reason;
  EXPECT_DOUBLE_EQ(past.path->speed_cap_mps, kCrestSpeedMps);
}

// Where the crest speed holds, for the executor's braking.
TEST(CrestStart, ThePlannerPublishesWhereItHolds) {
  mgg_test::LocalScene ahead(surface(dome(1.6)));
  LocalPlanner over(ahead.map, ahead.layer, ahead.cache, ahead.planning, ahead.robot);
  const auto approach = over.plan(ahead.inputs(), {});
  ASSERT_TRUE(approach.path) << approach.reason;
  EXPECT_GT(approach.path->speed_cap_from_m, 0.8);
  EXPECT_LT(approach.path->speed_cap_from_m, 1.4);
  mgg_test::LocalScene behind(surface(dome(-0.4)));
  LocalPlanner past(behind.map, behind.layer, behind.cache, behind.planning, behind.robot);
  const auto held = past.plan(behind.inputs(), {});
  ASSERT_TRUE(held.path) << held.reason;
  EXPECT_EQ(held.path->speed_cap_from_m, 0);
}

TEST(LocalPlanner, ExpiredBudgetPublishesNothing) {
  mgg_test::LocalScene s;
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  auto in = s.inputs();
  in.deadline = std::chrono::steady_clock::now();
  auto result = planner.plan(in, {});
  EXPECT_FALSE(result.path);
  EXPECT_FALSE(result.checks_complete);
}

// mgg_local_replay --no-budgets: a cycle slower than its wall-clock budgets
// (the 170 ms lattice and certification budget, the planner's 0.3 s) still
// completes its checks, so its decisions depend on its inputs alone.
TEST(LocalPlanner, ACycleSlowerThanItsBudgetsCompletesOnlyWithBudgetsLifted) {
  const auto slow_cycle = [] {
    mgg_test::LocalScene s;
    s.map.slow_queries = true;
    LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
    return planner.plan(s.inputs(), {});
  };
  const auto budgeted = slow_cycle();
  EXPECT_FALSE(budgeted.checks_complete) << budgeted.cycle_ms << " ms: " << budgeted.reason;
  struct Lifted {
    Lifted() { detail::planning_budgets_lifted = true; }
    ~Lifted() { detail::planning_budgets_lifted = false; }
  } lifted_budgets;
  const auto lifted = slow_cycle();
  EXPECT_GT(lifted.cycle_ms, 300);
  EXPECT_TRUE(lifted.checks_complete) << lifted.reason;
  EXPECT_TRUE(lifted.path) << lifted.reason;
}

TEST(LocalPlanner, DijkstraDoesNotSwallowCancellation) {
  mgg_test::LocalScene s;
  s.map.interior_unknown = true;
  s.map.delay_voxel_queries = true;
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  auto in = s.inputs();
  in.profile_grid = true;
  bool cancelled = false;
  size_t checkpoints = 0;
  PlanningCancellationScope cancellation([&] {
    if (!cancelled && ++checkpoints >= 100) {
      cancelled = true;
      return true;
    }
    return false;
  });
  auto result = planner.plan(in, {});
  EXPECT_TRUE(cancelled);
  expectProfilePartition(result);
  EXPECT_GT(result.profile.lattice_ms, 0);
  EXPECT_GT(result.profile.grid_build_total.calls, 0u);
  EXPECT_GT(result.profile.grid_build_total.ns, 0u);
  EXPECT_GT(result.profile.grid_work.projection.calls, 0u);
  EXPECT_LE(result.profile.grid_work.lattice.ns, result.profile.grid_build_total.ns + result.profile.grid_goal_link_total.ns);
  EXPECT_FALSE(result.path);
  EXPECT_FALSE(result.checks_complete);
}

TEST(LocalPlanner, GroundGoalHeightIsAHint) {
  mgg_test::LocalScene s;
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  auto in = s.inputs();
  // A 2-D objective seeded at the base's height (floor 0, half the body
  // up), not at the 0.5 m driving height the lattice links at.
  in.target = Eigen::Vector3d(5, 0, 0.1);
  auto base_height = planner.plan(in, {});
  ASSERT_TRUE(base_height.path) << base_height.reason;
  EXPECT_TRUE(base_height.path->reaches_goal);
  EXPECT_NEAR(base_height.path->poses.back().z(), 0.5, 1e-9);
  EXPECT_LE((base_height.path->poses.back().head<2>() - Eigen::Vector2d(5, 0))
                .norm(),
            in.goal_tolerance_m);
  // The objective itself is never rewritten.
  EXPECT_EQ(*in.target, Eigen::Vector3d(5, 0, 0.1));

  // At the goal, a hint height off the driving height is still terminal.
  in.speed_mps = 0;
  in.target = Eigen::Vector3d(0.1, 0, 0.1);
  auto at = planner.plan(in, {});
  ASSERT_TRUE(at.path) << at.reason;
  EXPECT_TRUE(at.path->reaches_goal);
  EXPECT_EQ(at.path->poses.size(), 1u);
}

TEST(LocalPlanner, GlobalGroundEstimateDiffersFromLocal) {
  mgg_test::LocalScene s;
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  auto in = s.inputs();
  // Guidance planned on a map whose floor sits 0.4 m above the local one.
  in.target = Eigen::Vector3d(6, 0, 0.9);
  auto goal = planner.plan(in, {});
  ASSERT_TRUE(goal.path) << goal.reason;
  EXPECT_TRUE(goal.path->reaches_goal);
  EXPECT_NEAR(goal.path->poses.back().z(), 0.5, 1e-9);
  // Beyond the window, the route aim is placed on the local ground too.
  in.target = Eigen::Vector3d(20, 0, 0.9);
  in.coarse_route = {{7, 0, 0.9}, {20, 0, 0.9}};
  auto aim = planner.plan(in, {});
  ASSERT_TRUE(aim.path) << aim.reason;
  EXPECT_FALSE(aim.path->reaches_goal);
  EXPECT_NEAR(aim.path->poses.back().z(), 0.5, 1e-9);
  EXPECT_LT((aim.path->poses.back().head<2>() - Eigen::Vector2d(7, 0)).norm(),
            0.2);
}

TEST(LocalPlanner, UnknownGoalGroundAllowsOnlyCertifiedPartialProgress) {
  mgg_test::LocalScene s;
  s.map.unknown_ground = true;
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  auto in = s.inputs();
  in.target = Eigen::Vector3d(5.5, 2.5, 0.1);
  auto partial = planner.plan(in, {});
  ASSERT_TRUE(partial.path) << partial.reason;
  EXPECT_FALSE(partial.path->reaches_goal);
  EXPECT_TRUE(planner.pathStillCertified(*partial.path, 0));
  EXPECT_LT((partial.path->poses.back().head<2>() - in.target->head<2>()).norm(),
            (in.pose.head<2>() - in.target->head<2>()).norm());
}

TEST(LocalPlanner, StandingStartDepartsAcrossItsBlindDisk) {
  mgg_test::LocalScene s;
  s.map.blind_radius = 1.5;
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  auto in = s.inputs();
  // Without the prior the robot stands on unobserved ground: no departure.
  auto blind = planner.plan(in, MapChange{1, {}, true});
  EXPECT_FALSE(blind.path);
  const StandingStart standing{Eigen::Vector2d::Zero(), 2.0};
  planner.setStandingStart(standing);
  s.cache.flushAll();
  auto departure = planner.plan(in, MapChange{2, {}, true});
  ASSERT_TRUE(departure.path) << departure.reason;
  EXPECT_EQ(departure.status, LocalStatus::kMoving);
  EXPECT_TRUE(departure.path->reaches_goal);
  EXPECT_GE(pathLength(*departure.path), 6.5);
  // Re-certified from points along the departure, still in the disk.
  EXPECT_TRUE(planner.pathStillCertified(*departure.path, 0.6));
  // Legacy's first-goal arrival protection: never stop in the disk.
  auto inside = in;
  inside.target = Eigen::Vector3d(1.7, 0, 0.5);
  const auto partial = planner.plan(inside, {});
  ASSERT_TRUE(partial.path) << partial.reason;
  EXPECT_FALSE(partial.path->reaches_goal);
  EXPECT_TRUE(standing.admitsGoal(partial.path->poses.back().head<2>(),
                                 inside.goal_tolerance_m));
  EXPECT_TRUE(planner.pathStillCertified(*partial.path, 0));
  // An occupied obstacle in the unseen body band blocks the departure.
  s.map.solids.emplace_back(Eigen::Vector3d(0.9, -8, 0.3),
                            Eigen::Vector3d(1.1, 8, 0.5));
  s.cache.flushAll();
  auto obstacle = planner.plan(in, MapChange{3, {}, true});
  EXPECT_FALSE(obstacle.path) << obstacle.reason;
  EXPECT_FALSE(planner.pathStillCertified(*departure.path, 0));
  s.map.solids.clear();
  // An observed drop in the disk is refused even with the prior.
  s.map.pit = Eigen::AlignedBox2d(Eigen::Vector2d(0.8, -8),
                                  Eigen::Vector2d(1.2, 8));
  s.cache.flushAll();
  auto drop = planner.plan(in, MapChange{4, {}, true});
  EXPECT_FALSE(drop.path) << drop.reason;
  s.map.pit.reset();
  // Revoked, the same unknown floor and body band refuse again.
  planner.setStandingStart(std::nullopt);
  s.cache.flushAll();
  auto revoked = planner.plan(in, MapChange{5, {}, true});
  EXPECT_FALSE(revoked.path) << revoked.reason;
  EXPECT_FALSE(planner.pathStillCertified(*departure.path, 0));
}

TEST(LocalPlanner, BlindRootReachesObservedGridBeforeDemandingTargetProgress) {
  mgg_test::LocalScene s;
  s.map.blind_radius = 1.5;
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  planner.setStandingStart(StandingStart{Eigen::Vector2d::Zero(), 2.0});
  auto in = s.inputs();
  in.target = Eigen::Vector3d(.4, .4, .5);
  const auto departure = planner.plan(in, MapChange{1, {}, true});
  ASSERT_TRUE(departure.path) << departure.reason;
  EXPECT_FALSE(departure.path->reaches_goal);
  EXPECT_TRUE(planner.pathStillCertified(*departure.path, 0));
  const StateVec supported = departure.path->poses.back();
  const double supported_gap = (supported.head<2>() - in.target->head<2>()).norm();
  EXPECT_GT(supported_gap, (in.pose.head<2>() - in.target->head<2>()).norm());
  GroundProjection ground(s.map, s.planning, true);
  ground.setSupportedGroundOnly(true);
  Eigen::Vector3d sample = supported.head<3>();
  VoxelStatus status;
  ground.projectSample(sample, status);
  EXPECT_EQ(status, VoxelStatus::kOccupied);

  // The standing disk follows odometry, so being inside it is insufficient
  // for the exception. An observed root must never walk farther away.
  in.pose = supported;
  in.speed_mps = 0;
  planner.setStandingStart(StandingStart{supported.head<2>(), 2.0});
  s.cache.flushAll();
  const auto next = planner.plan(in, MapChange{2, {}, true});
  if (next.path) {
    EXPECT_LT((next.path->poses.back().head<2>() - in.target->head<2>()).norm(),
              supported_gap);
  }

  // Keeping the executing commitment must not extend the exception from
  // its already supported splice root, even while the segment is moving.
  in.executing_path = departure.path;
  in.progress_m = std::max(0.0, pathLength(*departure.path) - .25);
  in.pose = departure.path->poses[departure.path->poses.size() - 2];
  in.speed_mps = .6;
  const auto retained = planner.plan(in, {});
  if (retained.path) {
    EXPECT_LT((retained.path->poses.back().head<2>() - in.target->head<2>()).norm(),
              supported_gap);
    EXPECT_TRUE(planner.pathStillCertified(*retained.path, 0));
  }
  in.executing_path.reset();
  in.progress_m = 0;

  // Withdrawal of every observed endpoint gives no departure certificate.
  in.pose = s.inputs().pose;
  planner.setStandingStart(StandingStart{Eigen::Vector2d::Zero(), 2.0});
  s.map.blind_radius = 4.0;
  s.cache.flushAll();
  EXPECT_FALSE(planner.plan(in, MapChange{3, {}, true}).path);
  EXPECT_FALSE(planner.pathStillCertified(*departure.path, 0));

  // Observed support is not sufficient when the endpoint body is occupied.
  s.map.blind_radius = 1.5;
  // Keep the robot's starting body clear, but occupy all support beyond it.
  s.map.solids.emplace_back(Eigen::Vector3d(1, -8, .3), Eigen::Vector3d(8, 8, .8));
  s.map.solids.emplace_back(Eigen::Vector3d(-8, -8, .3), Eigen::Vector3d(-1, 8, .8));
  s.map.solids.emplace_back(Eigen::Vector3d(-1, 1, .3), Eigen::Vector3d(1, 8, .8));
  s.map.solids.emplace_back(Eigen::Vector3d(-1, -8, .3), Eigen::Vector3d(1, -1, .8));
  s.cache.flushAll();
  EXPECT_FALSE(planner.plan(in, MapChange{4, {}, true}).path);
  EXPECT_FALSE(planner.pathStillCertified(*departure.path, 0));
}

TEST(LocalPlanner, StandingStartUnknownBodyStaysInItsDisk) {
  // The disk is fixed round where the robot started (0, 0), radius 2; the
  // robot has since moved to x = 1.5, still in it. Its hanging departure
  // may reach 2 m from there, to x = 3.5: the unknown body volume it may
  // pass is the disk's, never a strip beyond the disk's edge, whatever the
  // ground under it.
  const StandingStart standing{Eigen::Vector2d::Zero(), 2.0};
  const Eigen::AlignedBox3d outside(Eigen::Vector3d(2.2, -8, 0.3),
                                    Eigen::Vector3d(2.6, 8, 0.6));
  const Eigen::AlignedBox3d inside(Eigen::Vector3d(1.6, -8, 0.3),
                                   Eigen::Vector3d(1.8, 8, 0.6));
  const auto line = [](const std::vector<double>& xs) {
    LocalPathPlan path;
    for (const double x : xs) path.poses.push_back(StateVec(x, 0, 0.5, 0));
    path.reverse.assign(path.poses.size(), false);
    return path;
  };
  for (const bool beyond : {true, false}) {
    SCOPED_TRACE(beyond ? "strip beyond the disk" : "strip in the disk");
    mgg_test::LocalScene s;
    s.map.unseen_volumes.push_back(beyond ? outside : inside);
    const double root_x = beyond ? 1.5 : 1.0;
    s.layer.setStandingStart(standing);
    s.layer.reset({root_x, 0, 0.5}, 0);
    s.layer.recheck(std::chrono::steady_clock::now() +
                    std::chrono::seconds(20));

    // Expansion: the root's hanging edge across the strip.
    GroundProjection ground(s.map, s.planning, true);
    ground.setStandingStart(standing);
    ExpandContext ctx;
    ctx.map = &s.map;
    ctx.ground = &ground;
    ctx.planning = &s.planning;
    ctx.robot = &s.robot;
    ctx.robot_box_size = s.robot.getPlanningSize();
    ctx.stop_at_unknown = true;
    ctx.root_is_robot = true;
    ctx.hanging_root_edge_length_max = standing.radius;
    ctx.preserve_hanging_root_start_height = true;
    ctx.hanging_root_unknown_body_disk = standing;
    GraphManager graph;
    auto* root = new Vertex(0, StateVec(root_x, 0, 0.5, 0));
    root->is_hanging = true;
    graph.addVertex(root);
    Vertex candidate(1, StateVec(root_x + 2.0, 0, 0.5, 0));
    ExpandGraphReport report;
    expandGraph(graph, candidate, report, ctx);
    EXPECT_EQ(report.num_vertices_added, beyond ? 0 : 1);

    // Certification: the same departure, then on to observed ground.
    LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
    planner.setStandingStart(standing);
    EXPECT_EQ(planner.pathStillCertified(line({root_x, root_x + 2.0, 7.0}), 0),
              !beyond);

    // The whole cycle, to a goal past the strip.
    auto in = s.inputs();
    in.pose = StateVec(root_x, 0, 0.5, 0);
    auto result = planner.plan(in, MapChange{1, {}, true});
    EXPECT_EQ(result.path.has_value(), !beyond) << result.reason;
    // Occupied in the disk blocks, as anywhere.
    if (!beyond) {
      s.map.solids.push_back(inside);
      s.cache.flushAll();
      EXPECT_FALSE(
          planner.pathStillCertified(line({root_x, root_x + 2.0, 7.0}), 0));
      EXPECT_FALSE(planner.plan(in, MapChange{2, {}, true}).path);
    }
  }
}

TEST(LocalPlanner, StandingStartTurnsSeeOnlyWholeDiskCellsAsObserved) {
  // The disk round the origin, radius 2. The robot at (1.5, 0.5) facing +x
  // turns about to drive off along -x: its turning circle (0.54 m) reaches
  // the cell at (1.7, 0.9), whose centre lies in the disk but whose square
  // reaches past its edge, and the cell at (1.3, 0.9), wholly in it. Its
  // straight sweep along -x meets neither. Ground is observed throughout.
  const StandingStart standing{Eigen::Vector2d::Zero(), 2.0};
  EXPECT_TRUE(standing.covers({1.7, 0.9}));
  EXPECT_FALSE(standing.coversCell({1.7, 0.9}, 0.2));
  EXPECT_TRUE(standing.coversCell({1.3, 0.9}, 0.2));
  const auto column = [](double x, double y) {
    return Eigen::AlignedBox3d(Eigen::Vector3d(x - 0.1, y - 0.1, 0.3),
                               Eigen::Vector3d(x + 0.1, y + 0.1, 0.7));
  };
  const StateVec at(1.5, 0.5, 0.5, 0);
  LocalPathPlan turn;
  for (const double x : {1.5, -0.5, -5.0})
    turn.poses.push_back(StateVec(x, 0.5, 0.5, x == 1.5 ? 0 : M_PI));
  turn.reverse.assign(turn.poses.size(), false);

  // Nothing unseen: the turn and the departure certify.
  {
    mgg_test::LocalScene s;
    LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
    planner.setStandingStart(standing);
    EXPECT_TRUE(planner.pathStillCertified(turn, 0));
  }
  // An unseen body column straddling the disk's edge in the turning circle:
  // observed for the legacy policy, never for the v2 one, and the turn is
  // refused.
  {
    mgg_test::LocalScene s;
    s.map.unseen_volumes.push_back(column(1.7, 0.9));
    EXPECT_TRUE(turnSpaceObserved(s.map, s.robot, s.planning, at, &standing,
                                  StandingTurnBody::kCellCentreInDisk));
    EXPECT_FALSE(turnSpaceObserved(s.map, s.robot, s.planning, at, &standing,
                                   StandingTurnBody::kWholeCellInDisk));
    LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
    planner.setStandingStart(standing);
    // The turn about is refused, and with it the path: the controller turns
    // on the spot onto a forward path, it does not back along it.
    EXPECT_FALSE(planner.pathStillCertified(turn, 0));
  }
  // The same unseen column wholly in the disk passes; made occupied, it
  // blocks the turn.
  {
    mgg_test::LocalScene s;
    s.map.unseen_volumes.push_back(column(1.3, 0.9));
    EXPECT_TRUE(turnSpaceObserved(s.map, s.robot, s.planning, at, &standing,
                                  StandingTurnBody::kWholeCellInDisk));
    LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
    planner.setStandingStart(standing);
    EXPECT_TRUE(planner.pathStillCertified(turn, 0));
    s.map.unseen_volumes.clear();
    s.map.solids.push_back(column(1.3, 0.9));
    s.cache.flushAll();
    EXPECT_FALSE(roomToTurn(s.map, s.robot, s.planning, at, &standing,
                            StandingTurnBody::kWholeCellInDisk));
    EXPECT_FALSE(planner.pathStillCertified(turn, 0));  // No room, as above.
  }
}

// Spec §4.4 (v2-motionfix): only an unsafe commitment breaks it. The rest of
// a path may lose its certificate while what the executor may still drive
// keeps it; the next path then extends from the rest of that commitment.
TEST(LocalPlanner, SuffixLossKeepsTheCommitment) {
  mgg_test::LocalScene s;
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  auto in = s.inputs();
  const auto first = planner.plan(in, {});
  ASSERT_TRUE(first.path) << first.reason;
  ASSERT_NEAR(first.path->commit_length_m, 1.2, 1e-6);
  ASSERT_GT(pathLength(*first.path), 4);
  for (const auto& p : first.path->poses) ASSERT_NEAR(p.y(), 0, 1e-6);
  // On the path, beyond where the body reaches by the commitment's end.
  s.map.solids.emplace_back(Eigen::Vector3d(3.0, -0.3, 0.1),
                            Eigen::Vector3d(3.4, 0.3, 0.9));
  s.cache.flushAll();
  EXPECT_FALSE(planner.pathStillCertified(*first.path, 0));
  EXPECT_TRUE(planner.commitmentStillCertified(*first.path, 0));
  // Faster now: this cycle's two-second horizon reaches the obstacle, the
  // commitment the executor is held to does not. Extend, never BREAK.
  in.executing_path = first.path;
  in.speed_mps = 1.0;
  ASSERT_GT(commitmentLength(in.speed_mps, in.braking) + 0.5, 3.0);
  const auto next = planner.plan(in, {});
  ASSERT_TRUE(next.path) << next.reason;
  EXPECT_EQ(next.path->kind, LocalPathKind::kExtend);
  EXPECT_EQ(next.path->extends_sequence_id, first.path->sequence_id);
  const auto rest = remainingCommitment(*first.path, 0);
  ASSERT_EQ(next.path->prefix_length, rest.poses.size());
  for (size_t i = 0; i < rest.poses.size(); ++i)
    EXPECT_EQ(next.path->poses[i], rest.poses[i]);
  EXPECT_TRUE(planner.pathStillCertified(*next.path, 0));

  // An obstacle the body meets within the commitment breaks it.
  s.map.solids.emplace_back(Eigen::Vector3d(1.3, -0.3, 0.1),
                            Eigen::Vector3d(1.5, 0.3, 0.9));
  s.cache.flushAll();
  EXPECT_FALSE(planner.commitmentStillCertified(*first.path, 0));
  in.speed_mps = 0.6;
  const auto broken = planner.plan(in, {});
  if (broken.path) EXPECT_EQ(broken.path->kind, LocalPathKind::kBreak);
}

// A blocked distant target still gets the nearest useful, certified progress.
TEST(LocalPlanner, ShorterCertifiedPathWhenNoSixMetreOne) {
  mgg_test::LocalScene s;
  s.map.unknown_beside_corridor = true;
  s.map.solids.emplace_back(Eigen::Vector3d(2.8, -1, 0.1),
                            Eigen::Vector3d(3.0, 1, 0.9));
  s.map.solids.emplace_back(Eigen::Vector3d(-3.0, -1, 0.1),
                            Eigen::Vector3d(-2.8, 1, 0.9));
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  auto in = s.inputs();
  in.target = Eigen::Vector3d(20, 0, .5);
  const auto result = planner.plan(in, {});
  ASSERT_TRUE(result.path) << result.reason;
  EXPECT_EQ(result.status, LocalStatus::kMoving);
  EXPECT_EQ(result.reason, "certified local path");
  EXPECT_FALSE(result.path->reaches_goal);
  const double length = pathLength(*result.path);
  EXPECT_LT(length, 6.0);
  EXPECT_GE(length + 1e-9, commitmentLength(in.speed_mps, in.braking));
  ASSERT_TRUE(result.refusals);
  EXPECT_TRUE(planner.pathStillCertified(*result.path, 0));
}

// MGG is the single terrain authority (v2-motionfix): Nav2's costmap carries
// the layer's refusals and MPPI checks the footprint against them, so a
// certified path must keep every footprint off them. A 0.38 m kerb beside
// the corridor refuses the columns next to it; the planner's own checks
// pass a body box riding over it, not the costmap.
TEST(LocalPlanner, CertifiedFootprintsStayOffRefusedTerrain) {
  auto tops = mgg_test::localFloor();
  for (int x = 10; x < 25; ++x)
    for (int y = 2; y < 4; ++y) tops[{x, y}] = 0.38;  // x 2-5 m, y 0.4-0.8 m
  struct KerbMap : mgg_test::TerrainFixture {
    using TerrainFixture::TerrainFixture;
    std::optional<Eigen::AlignedBox3d> windowBounds() const override {
      return Eigen::AlignedBox3d(Eigen::Vector3d(-8, -8, -2),
                                 Eigen::Vector3d(8, 8, 4));
    }
  } map(0.2, tops);
  const auto planning = mgg_test::localPlanning();
  const auto robot = mgg_test::localRobot();
  GroundLayer layer(map, planning, robot);
  layer.reset({0, 0, 0.5}, 0);
  layer.recheck(std::chrono::steady_clock::now() + std::chrono::seconds(20));
  ASSERT_EQ(layer.verdict({3.1, 0.5}), GroundVerdict::kRefusedStepGrade);
  ASSERT_EQ(layer.verdict({3.1, 0.3}), GroundVerdict::kAdmitted);
  CertificationCache cache{dependencyHalos(robot, planning, 0.2, 5)};
  LocalPlanner planner(map, layer, cache, planning, robot);
  LocalPathPlan straight;
  for (int i = 0; i <= 28; ++i) {
    straight.poses.emplace_back(i * 0.25, 0.3, 0.5, 0);  // body over the kerb
    straight.reverse.push_back(false);
  }
  EXPECT_FALSE(planner.pathStillCertified(straight, 0));
  mgg_test::LocalScene scene;
  auto in = scene.inputs();
  const auto result = planner.plan(in, {});
  ASSERT_TRUE(result.path) << result.reason;
  const Eigen::Vector2d size = robot.getPlanningSize().head<2>();
  for (const auto& pose : result.path->poses)
    EXPECT_FALSE(layer.refusedUnder(pose.head<2>(), pose[3], size))
        << pose.transpose();
}

TEST(LocalPlanner, DijkstraDistantTargetNeedsNoRouteOrGainSensor) {
  mgg_test::LocalScene s;
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  auto in = s.inputs();
  in.target = Eigen::Vector3d(30, 0, .5);
  in.coarse_route.clear();
  auto result = planner.plan(in, {});
  ASSERT_TRUE(result.path) << result.reason;
  EXPECT_GT(result.path->poses.back().x(), 7.0);
  EXPECT_NEAR(result.path->poses.back().y(), 0, .21);
  EXPECT_FALSE(result.path->reaches_goal);
  EXPECT_TRUE(planner.pathStillCertified(*result.path, 0));
}

TEST(LocalPlanner, DijkstraStopsAtClosestReachableCellBeforeWall) {
  mgg_test::LocalScene s;
  s.map.wall = true;
  s.map.wall_x = 4;
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  auto in = s.inputs();
  in.target = Eigen::Vector3d(7, 0, .5);
  auto result = planner.plan(in, {});
  ASSERT_TRUE(result.path) << result.reason;
  EXPECT_GT(result.path->poses.back().x(), 2.5);
  EXPECT_LT(result.path->poses.back().x(), 4);
  EXPECT_FALSE(result.path->reaches_goal);
  EXPECT_TRUE(planner.pathStillCertified(*result.path, 0));
  in.pose = result.path->poses.back();
  auto stopped = planner.plan(in, {});
  EXPECT_FALSE(stopped.path) << stopped.reason;
  EXPECT_NE(stopped.status, LocalStatus::kNoLocalTarget);
}

TEST(LocalPlanner, DijkstraUsesGlobalRouteToGoAwayFromFinalGoal) {
  mgg_test::LocalScene s;
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  auto in = s.inputs();
  in.target = Eigen::Vector3d(30, 0, .5);
  in.coarse_route = {{0, 0, .5}, {-6, 0, .5}, {-12, 0, .5}, {30, 0, .5}};
  auto result = planner.plan(in, {});
  ASSERT_TRUE(result.path) << result.reason;
  EXPECT_LT(result.path->poses.back().x(), -5.5);
  EXPECT_FALSE(result.path->reaches_goal);
}

TEST(LocalPlanner, ExploringWithoutATargetDrivesTowardUnvisitedUnknown) {
  mgg_test::LocalScene s;
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  auto in = s.inputs();
  in.target.reset();
  in.coarse_route.clear();
  const auto waiting = planner.plan(in, {});
  EXPECT_FALSE(waiting.path);
  EXPECT_EQ(waiting.reason, "waiting for global target");
  in.explore = true;
  // Robots have been everywhere behind the robot: only ahead is new.
  for (double x = -12; x <= 0; x += 1)
    for (double y = -12; y <= 12; y += 1) in.visited.push_back({x, y, .5});
  const auto ahead = planner.plan(in, {});
  ASSERT_TRUE(ahead.path) << ahead.reason;
  EXPECT_GT(ahead.path->poses.back().x(), 1);
  // Another robot's trail ahead lowers the gain there but does not remove it.
  auto shared = in;
  for (double x = 1; x <= 12; x += 1)
    for (double y = -12; y <= 12; y += 1) shared.visited_by_others.push_back({x, y, .5});
  planner.reset();
  const auto following = planner.plan(shared, {});
  ASSERT_TRUE(following.path) << following.reason;
  EXPECT_GT(following.path->poses.back().x(), 1);
  // Driven, and told to the global planner as nothing fresh: a frontier a
  // robot left open comes before another robot's trail.
  EXPECT_EQ(following.reason, "following another robot's trail: no_gain");
  EXPECT_EQ(ahead.reason, "certified local path");
  // Everywhere visited: nothing to gain, and it says so.
  for (double x = 1; x <= 12; x += 1)
    for (double y = -12; y <= 12; y += 1) in.visited.push_back({x, y, .5});
  planner.reset();
  const auto done = planner.plan(in, {});
  EXPECT_FALSE(done.path);
  EXPECT_EQ(done.blocked_cause, "no_gain");
}

namespace {
// A tunnel along x, 4 m wide, from the window's edge at x = -8 to `end`, and
// 3 m side tunnels off it to the window's edge: each its centre's x and its
// side (+1 towards +y, -1 towards -y).
void tunnels(mgg_test::LocalScene& s, const std::vector<std::pair<double, int>>& branches,
             double end = 8) {
  for (const int side : {1, -1}) {
    double from = -8;
    const auto wall = [&](double to) {
      if (to > from)
        s.map.solids.emplace_back(Eigen::Vector3d(from, side > 0 ? 2 : -8, .3),
                                  Eigen::Vector3d(to, side > 0 ? 8 : -2, .8));
    };
    for (const auto& branch : branches) {
      if (branch.second != side) continue;
      wall(branch.first - 1.5);
      from = branch.first + 1.5;
    }
    wall(8);
  }
  if (end < 8)
    s.map.solids.emplace_back(Eigen::Vector3d(end, -2, .3), Eigen::Vector3d(8, 2, .8));
  s.layer.reset({0, 0, 0.5}, 0);
  s.layer.recheck(std::chrono::steady_clock::now() + std::chrono::seconds(20));
  s.cache.flushAll();
}
// Exploring from the origin, having driven up the tunnel from -x.
LocalPlanInputs exploringUpTheTunnel(const mgg_test::LocalScene& s, LocalPlanner& planner) {
  planner.reset();
  for (double x = -3; x <= 0.0001; x += 0.05) planner.recordPose({x, 0, .5, 0});
  auto in = s.inputs();
  in.target.reset();
  in.coarse_route.clear();
  in.explore = true;
  for (double x = -14; x <= 0; x += 1) in.visited.push_back({x, 0, .5});
  return in;
}
// Where another robot is, its heading point and the line between, as the
// global planner hands them to the local one.
void otherRobot(LocalPlanInputs& in, const Eigen::Vector3d& at, const Eigen::Vector3d& heading) {
  in.visited_by_others.push_back(at);
  for (double along = 2; along < (heading - at).norm(); along += 2)
    in.visited_by_others.push_back(at + (heading - at).normalized() * along);
  in.visited_by_others.push_back(heading);
}
}  // namespace

TEST(LocalPlanner, ExploringAtAJunctionTakesTheBranchAnotherRobotIsNotHeadingFor) {
  for (const int side : {1, -1}) {
    SCOPED_TRACE(side);
    mgg_test::LocalScene s;
    // The tunnel ends in a T: a branch each way at x = 4.
    tunnels(s, {{4, 1}, {4, -1}}, 5.5);
    LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
    auto in = exploringUpTheTunnel(s, planner);
    // Another robot beside this one, heading into one branch.
    otherRobot(in, {2, double(side), .5}, {4, 9.0 * side, .5});
    const auto result = planner.plan(in, {});
    ASSERT_TRUE(result.path) << result.reason;
    EXPECT_LT(result.path->poses.back().y() * side, -1);
    EXPECT_EQ(result.reason, "certified local path");
  }
}

TEST(LocalPlanner, ExploringBehindALeaderTurnsOffInsteadOfChasingItsTip) {
  mgg_test::LocalScene s;
  // The tunnel runs on past a side branch at x = 3.
  tunnels(s, {{3, 1}});
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  auto in = exploringUpTheTunnel(s, planner);
  // The leader drove the same tunnel; its trail's last point is at x = 2.
  for (double x = -14; x <= 2; x += 2) in.visited_by_others.push_back({x, 0, .5});
  // Knowing only the trail, the follower drives on past the leader's tip.
  const auto chasing = planner.plan(in, {});
  ASSERT_TRUE(chasing.path) << chasing.reason;
  EXPECT_GT(chasing.path->poses.back().x(), 4.5);
  // Told that the leader is 6 m ahead and heading on: into the branch.
  in = exploringUpTheTunnel(s, planner);
  for (double x = -14; x <= 2; x += 2) in.visited_by_others.push_back({x, 0, .5});
  otherRobot(in, {6, 0, .5}, {16, 0, .5});
  const auto turned = planner.plan(in, {});
  ASSERT_TRUE(turned.path) << turned.reason;
  EXPECT_GT(turned.path->poses.back().y(), 2);
  EXPECT_EQ(turned.reason, "certified local path");
}

TEST(LocalPlanner, ExploringFindsNoGainOverADropItSawThrough) {
  mgg_test::LocalScene s;
  // Ahead the floor ends: seen through where it would be, its bottom unseen.
  s.map.hole = Eigen::AlignedBox2d(Eigen::Vector2d(2, -20), Eigen::Vector2d(20, 20));
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  auto in = s.inputs();
  in.target.reset();
  in.coarse_route.clear();
  in.explore = true;
  for (double x = -12; x <= 0; x += 1)
    for (double y = -12; y <= 12; y += 1) in.visited.push_back({x, y, .5});
  const auto result = planner.plan(in, {});
  EXPECT_FALSE(result.path);
  EXPECT_EQ(result.blocked_cause, "no_gain");

}

TEST(LocalPlanner, DrivesBackwardsOutOfAPocketTooNarrowToTurnIn) {
  mgg_test::LocalScene s;
  s.map.narrow = true;  // A 0.8 m corridor from x = 0.7 on.
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  for (double x = 0; x <= 4.0001; x += 0.05) planner.recordPose({x, 0, .5, 0});
  auto in = s.inputs();
  in.pose = {4, 0, .5, 0};
  in.target = Eigen::Vector3d(-3, 0, .5);
  ASSERT_FALSE(roomToTurn(s.map, s.robot, s.planning, in.pose));
  const auto result = planner.plan(in, {});
  ASSERT_TRUE(result.path) << result.reason << " / " << result.blocked_cause;
  ASSERT_GT(result.path->poses.size(), 1u);
  EXPECT_LT(result.path->poses.back().x(), 3.5);
}

// A dead end deeper than its last 10 m of track: backed out along that,
// the robot ran out of track 1 m short of where it could turn, every way
// back then refused for good. SubT's V-floored tubes at x = 62 and 82, 17 m
// deep: robots stood 620 to 855 s facing the dead end, 0.2 m from the
// oldest pose of their track (fleet6-integ12/13, 2026-11-21).
TEST(LocalPlanner, ItBacksOutOfADeadEndAllTheWayToWhereItCouldTurn) {
  mgg_test::LocalScene s;
  s.planning.departure_reverse_allowed = true;
  // A 0.8 m corridor from x = -6 to beyond the window, open floor west of it.
  s.map.solids.emplace_back(Eigen::Vector3d(-6, 0.4, 0.1), Eigen::Vector3d(9, 1, 1));
  s.map.solids.emplace_back(Eigen::Vector3d(-6, -1, 0.1), Eigen::Vector3d(9, -0.4, 1));
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  auto in = s.inputs();
  in.speed_mps = 0;
  // It planned where it set off, on the open floor, and drove 14.5 m in.
  in.pose = {-7, 0, .5, 0};
  ASSERT_TRUE(roomToTurn(s.map, s.robot, s.planning, in.pose));
  planner.plan(in, {});
  for (double x = -7; x <= 7.5001; x += 0.05) {
    planner.recordPose({x, 0, .5, 0});
    s.layer.markDriven({x, 0, .5}, 0, s.robot.getPlanningSize().head<2>());
  }
  // Backed out 9.5 m, it stands 5 m short of the open floor.
  for (double x = 7.5; x >= -1.9999; x -= 0.05) planner.recordPose({x, 0, .5, 0});
  in.pose = {-2, 0, .5, 0};
  in.target = Eigen::Vector3d(-7.5, 0, .5);
  ASSERT_FALSE(roomToTurn(s.map, s.robot, s.planning, in.pose));
  const auto back = planner.plan(in, {});
  ASSERT_TRUE(back.path) << back.blocked_cause << " / " << back.reverse_attempt;
  EXPECT_TRUE(back.path->reverse.front());
  EXPECT_LT(back.path->poses.back().x(), -2 - s.robot.size.x());
  EXPECT_NEAR(back.path->poses.back().y(), 0, 1e-9);
}

TEST(LocalPlanner, BacksOutFromWhereItDidNotMoveAsCommanded) {
  // Open floor, room to turn and a certified way on: what holds the robot
  // is under the map's resolution (5 to 14 cm planks at the SubT ramp's
  // foot stopped a Bunker's turn on the spot, 2026-11-14).
  mgg_test::LocalScene s;
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  for (double x = -3; x <= 0.0001; x += 0.05) planner.recordPose({x, 0, .5, 0});
  auto in = s.inputs();
  in.speed_mps = 0;
  ASSERT_TRUE(roomToTurn(s.map, s.robot, s.planning, in.pose));
  const auto on = planner.plan(in, {});
  ASSERT_TRUE(on.path) << on.reason;
  EXPECT_FALSE(on.path->reverse.front());
  // Commanded along it, the robot did not move: straight along its heading
  // first (WhereAPathDidNotMoveItItDrivesStraightFirst); that drive did not
  // move it either: back the way it came, to more than its length from there.
  planner.noteBlocked(in.pose, &*on.path);
  const auto straight = planner.plan(in, {});
  ASSERT_TRUE(straight.path) << straight.reason << " / " << straight.straight_attempt;
  EXPECT_EQ(straight.straight_attempt, "ahead");
  planner.noteBlocked(in.pose, &*straight.path);
  const auto back = planner.plan(in, {});
  ASSERT_TRUE(back.path) << back.reason << " / " << back.reverse_attempt;
  EXPECT_TRUE(back.path->reverse.front());
  EXPECT_EQ(back.straight_attempt, "not_tried");
  EXPECT_EQ(back.path->poses.front(), in.pose);
  EXPECT_LT(back.path->poses.back().x(), -s.robot.size.x());
  EXPECT_NEAR(back.path->poses.back().y(), 0, 1e-9);
  // Still there, it is still sent back.
  EXPECT_TRUE(planner.plan(in, {}).path->reverse.front());
  // The way back did not move it either: that is not tried again.
  planner.noteBlocked(in.pose, &*back.path);
  const auto forward = planner.plan(in, {});
  ASSERT_TRUE(forward.path) << forward.reason;
  EXPECT_FALSE(forward.path->reverse.front());
  // Out of its body's circle round where it did not move, the robot plans on.
  planner.noteBlocked(in.pose, &*on.path);
  in.pose.x() = -(s.robot.turningRadius() + 0.05);
  const auto away = planner.plan(in, {});
  ASSERT_TRUE(away.path) << away.reason;
  EXPECT_FALSE(away.path->reverse.front());
  in.pose.x() = 0;
  EXPECT_FALSE(planner.plan(in, {}).path->reverse.front());
}

TEST(LocalPlanner, WithNoTrackBackItPlansOnFromWhereItDidNotMove) {
  mgg_test::LocalScene s;
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  auto in = s.inputs();
  in.speed_mps = 0;
  planner.noteBlocked(in.pose);
  const auto result = planner.plan(in, {});
  ASSERT_TRUE(result.path) << result.reason;
  EXPECT_FALSE(result.path->reverse.front());
  EXPECT_EQ(result.reverse_attempt, "no_track");
}

TEST(LocalPlanner, WhereAPathDidNotMoveItItDrivesStraightFirst) {
  // Astride a rail head a Bunker turns only about 30 degrees off the rail,
  // and RPP's tight arcs onto paths 4-12 degrees off its heading jam there
  // too; backed out along the rail and sent on again it jammed again, for up
  // to 15 minutes (integ12 r1 robot_1, r2 robot_4, 2026-11-21; spot
  // rc-after-railramp-r2). Driven straight, ahead or back, it crosses.
  struct Case { Eigen::Vector3d target; bool wall; };
  // A path a few degrees off its heading; a turn to its left with a wall
  // half a body length ahead of it: straight back.
  for (const auto& c : {Case{{7, 0.8, .5}, false}, Case{{0, 7, .5}, true}}) {
    mgg_test::LocalScene s;
    if (c.wall) s.map.solids.emplace_back(Eigen::Vector3d(1.1, -1, 0), Eigen::Vector3d(1.5, 1, 1));
    LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
    for (double x = -3; x <= 0.0001; x += 0.05) planner.recordPose({x, 0, .5, 0});
    auto in = s.inputs();
    in.speed_mps = 0;
    in.target = c.target;
    const auto on = planner.plan(in, {});
    ASSERT_TRUE(on.path) << on.reason;
    if (!c.wall) {
      const auto ahead = std::find_if(on.path->poses.begin(), on.path->poses.end(),
                                      [](const StateVec& p) { return p.head<2>().norm() >= 1.0; });
      ASSERT_NE(ahead, on.path->poses.end());
      const double off = std::abs(std::atan2(ahead->y(), ahead->x())) * 180 / M_PI;
      EXPECT_GT(off, 3.0);
      EXPECT_LT(off, 13.0);
    }
    planner.noteBlocked(in.pose, &*on.path);
    const auto out = planner.plan(in, {});
    ASSERT_TRUE(out.path) << out.reason << " / " << out.straight_attempt;
    EXPECT_EQ(out.reason, "straight out of where it did not move");
    EXPECT_EQ(out.straight_attempt, c.wall ? "back" : "ahead");
    for (size_t i = 0; i < out.path->poses.size(); ++i) {
      EXPECT_EQ(out.path->reverse[i], c.wall);
      EXPECT_NEAR(out.path->poses[i].y(), 0, 1e-9);
      EXPECT_NEAR(out.path->poses[i][3], 0, 1e-9);
    }
    EXPECT_NEAR(out.path->poses.back().x(), c.wall ? -s.robot.size.x() : s.robot.size.x(), 1e-9);
    if (c.wall) continue;
    // The straight drive did not move it either: the way back along its track.
    planner.noteBlocked(in.pose, &*out.path);
    const auto back = planner.plan(in, {});
    ASSERT_TRUE(back.path) << back.reason << " / " << back.reverse_attempt;
    EXPECT_TRUE(back.path->reverse.front());
    EXPECT_EQ(back.straight_attempt, "not_tried");
  }
}

TEST(LocalPlanner, OnlyTheFirstBlockAfterAStraightDriveInItsCircleIsTakenForThatDrives) {
  // Out of a rail jam it drove straight back, the next path turned it into
  // the rail again 0.72 m on, and for 170 s every block there, within a
  // body length of where it had driven straight out, was taken for that
  // drive's: the way back (not certified), never straight
  // (rc-after2-railnorth-r2, 2026-11-22).
  ASSERT_LT(mgg_test::localRobot().turningRadius(), 0.7);
  ASSERT_LT(0.7, mgg_test::localRobot().size.x());
  for (const double driven : {0.3, 0.7}) {
    SCOPED_TRACE(driven);
    mgg_test::LocalScene s;
    LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
    for (double x = -3; x <= 0.0001; x += 0.05) planner.recordPose({x, 0, .5, 0});
    auto in = s.inputs();
    in.speed_mps = 0;
    in.target = Eigen::Vector3d(7, 0.8, .5);
    const auto on = planner.plan(in, {});
    ASSERT_TRUE(on.path) << on.reason;
    planner.noteBlocked(in.pose, &*on.path);
    const auto out = planner.plan(in, {});
    ASSERT_TRUE(out.path) << out.reason << " / " << out.straight_attempt;
    ASSERT_EQ(out.straight_attempt, "ahead");
    for (double x = 0.05; x <= driven + 1e-4; x += 0.05) planner.recordPose({x, 0, .5, 0});
    in.pose.x() = driven;
    const auto next = planner.plan(in, {});
    ASSERT_TRUE(next.path) << next.reason;
    EXPECT_FALSE(next.path->reverse.front());
    planner.noteBlocked(in.pose, &*next.path);
    if (driven < s.robot.turningRadius()) {
      // Still in its body's circle where it did not move, it drove straight
      // out again from there; that did not move it: the way back.
      EXPECT_EQ(next.straight_attempt, "ahead");
      const auto back = planner.plan(in, {});
      ASSERT_TRUE(back.path) << back.reason << " / " << back.reverse_attempt;
      EXPECT_TRUE(back.path->reverse.front());
      EXPECT_EQ(back.straight_attempt, "not_tried");
      // The way back did not move it (not tried again), nor the path on
      // after it: that block is not the straight drive's.
      planner.noteBlocked(in.pose, &*back.path);
      const auto again = planner.plan(in, {});
      ASSERT_TRUE(again.path) << again.reason;
      EXPECT_FALSE(again.path->reverse.front());
      planner.noteBlocked(in.pose, &*again.path);
    }
    // Out of the circle where the straight drive set off, or not the first
    // block since: straight along its heading again.
    const auto straight = planner.plan(in, {});
    ASSERT_TRUE(straight.path) << straight.reason << " / " << straight.straight_attempt;
    EXPECT_EQ(straight.reason, "straight out of where it did not move");
    EXPECT_EQ(straight.straight_attempt, "ahead");
    EXPECT_NEAR(straight.path->poses.back().x(), driven + s.robot.size.x(), 1e-9);
  }
}

TEST(LocalPlanner, GroundTheRobotHasDrivenStaysTraversable) {
  mgg_test::LocalScene s;
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  auto in = s.inputs();
  in.target = Eigen::Vector3d(-5, 0, .5);
  // The corridor closes in to 0.8 m around the robot after it drove in: too
  // narrow to turn, and its footprint no longer passes the strict checks.
  const auto size = s.robot.getPlanningSize().head<2>();
  for (double x = -5; x <= 4.0001; x += 0.05) {
    planner.recordPose({x, 0, .5, 0});
    s.layer.markDriven({x, 0, .5}, 0, size);
  }
  in.pose = {4, 0, .5, 0};
  EXPECT_TRUE(s.layer.driven({2, 0}));
  EXPECT_FALSE(s.layer.driven({2, 3}));
  EXPECT_EQ(s.layer.verdict({2, 0}), GroundVerdict::kAdmitted);
  s.map.narrow = true;
  s.cache.flushAll();
  const auto result = planner.plan(in, {});
  ASSERT_TRUE(result.path) << result.reason << " / " << result.blocked_cause << " / "
                           << result.reverse_attempt;
  EXPECT_LT(result.path->poses.back().x(), 3.5);
}

namespace {
/// A forward path along y 0 from centre x `from` to `to`, poses 0.1 m apart.
LocalPathPlan alongX(double from, double to) {
  LocalPathPlan p;
  for (double x = from; x <= to + 1e-9; x += 0.1) p.poses.push_back(StateVec(x, 0, .5, 0));
  p.reverse.assign(p.poses.size(), false);
  return p;
}
}  // namespace

TEST(LocalPlanner, DrivenGroundIsCertifiedForTheWholeBodyWhereItWouldStand) {
  // The robot's centre drove to x 1.5, its nose 7 cm short of a wall at
  // x 2.08 across its way. A centre at 1.6 is within a pose the body has
  // been in, but puts the nose 3 cm into the wall. A body two map cells
  // shorter put the nose of a robot giving way 7 cm into the robot it gave
  // way to (2026-11-20). The body never covered the wall's cells: the whole
  // body is checked against them.
  mgg_test::LocalScene s;
  s.planning.max_footprint_tilt = 0.35;  // the fleet's: poses it has been in count
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  const auto size = s.robot.getPlanningSize().head<2>();
  for (int k = 0; k <= 70; ++k) {
    const double x = -2 + 0.05 * k;
    planner.recordPose({x, 0, .5, 0}, 0);
    s.layer.markDriven({x, 0, .5}, 0, size);
  }
  s.map.solids.emplace_back(Eigen::Vector3d(2.08, -1, 0), Eigen::Vector3d(2.48, 1, 1));
  s.cache.flushAll();
  // Its nose 3 cm into the wall.
  EXPECT_FALSE(planner.pathStillCertified(alongX(1.3, 1.6), 0));
  // Its nose 0.12 m short of it.
  EXPECT_TRUE(planner.pathStillCertified(alongX(1.25, 1.45), 0));
}

TEST(LocalPlanner, ARobotParkedOnItsTrackSinceIsCheckedForTheWholeBody) {
  // The robot drove its centre to x 1.9, its nose to 2.4. Another robot has
  // parked across its track since, its face at x 2.0. Back over its track, a
  // centre at 1.65 puts the nose 0.15 m into the other robot, the body two
  // map cells short 5 cm clear of it: a Bunker going home drove into one
  // parked on its track (fleet6-integ7-r2, 2026-11-20).
  const Eigen::AlignedBox3d other(Eigen::Vector3d(2.0, -1, 0), Eigen::Vector3d(2.8, 1, 1));
  const auto drive = [](mgg_test::LocalScene& s, LocalPlanner& planner) {
    for (int k = 0; k <= 78; ++k) {
      const double x = -2 + 0.05 * k;
      planner.recordPose({x, 0, .5, 0}, 0);
      s.layer.markDriven({x, 0, .5}, 0, s.robot.getPlanningSize().head<2>());
    }
    s.cache.flushAll();
  };
  {
    mgg_test::LocalScene s;
    s.planning.max_footprint_tilt = 0.35;
    LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
    drive(s, planner);
    s.map.solids.push_back(other);
    s.cache.flushAll();
    EXPECT_FALSE(planner.pathStillCertified(alongX(1.25, 1.65), 0));
    // Its nose 5 cm short of it.
    EXPECT_TRUE(planner.pathStillCertified(alongX(1.25, 1.45), 0));
  }
  // Had the map held it there while the body drove through it (the map's
  // error, not something standing there), only the body two cells short is
  // checked against it.
  mgg_test::LocalScene s;
  s.planning.max_footprint_tilt = 0.35;
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  s.map.solids.push_back(other);
  drive(s, planner);
  EXPECT_TRUE(planner.pathStillCertified(alongX(1.25, 1.65), 0)) << planner.lastRefusal();
}

TEST(LocalPlanner, ItsWayBackIsCheckedAtTheHeadingItDroveThere) {
  // Tilted in SubT's crosswise passage, a Bunker slid 6 cm sideways at the end
  // of its track: turned along those 6 cm its body lay across the passage and
  // met the walls, and its way back was refused for 995 s (fleet6-integ9-r1,
  // 2026-11-20). Here walls 0.21 m beside the 0.4 m body, a dead end 0.2 m
  // before its nose.
  mgg_test::LocalScene s;
  s.planning.max_footprint_tilt = 0.35;  // the fleet's: poses it has been in count
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  s.map.solids.emplace_back(Eigen::Vector3d(-4, 0.41, 0), Eigen::Vector3d(1, 1, 1));
  s.map.solids.emplace_back(Eigen::Vector3d(-4, -1, 0), Eigen::Vector3d(1, -0.41, 1));
  s.map.solids.emplace_back(Eigen::Vector3d(0.7, -1, 0), Eigen::Vector3d(1, 1, 1));
  const auto size = s.robot.getPlanningSize().head<2>();
  const auto drive = [&](const StateVec& pose) {
    planner.recordPose(pose, 0);
    s.layer.markDriven(pose.head<3>(), pose[3], size);
  };
  for (int k = 0; k <= 60; ++k) drive({-3 + 0.05 * k, 0, .5, 0});
  drive({0, 0.06, .5, 0});
  s.cache.flushAll();
  auto in = s.inputs();
  in.pose = {0, 0.06, .5, 0};
  in.speed_mps = 0;
  planner.noteBlocked(in.pose);
  const auto back = planner.plan(in, {});
  ASSERT_TRUE(back.path) << back.reason << " / " << back.blocked_cause << " / "
                         << back.reverse_attempt;
  EXPECT_TRUE(back.path->reverse.front());
  EXPECT_LT(back.path->poses.back().x(), -s.robot.size.x());
}

TEST(LocalPlanner, WhatTheMapHoldsInsideItsStandingBodyDoesNotHoldItThere) {
  // Tilted in SubT's crosswise passage, a Bunker's every way back met cells
  // inside its own body that had turned occupied after it stopped: its own
  // returns or the ground it rests on; excusing them released all 154 refused
  // cycles of the replayed stand (fleet6-integ9-r1, dback-i9-r1, 2026-11-20).
  // Here a return inside its body, seen after it stopped, holds a column of
  // the cell under its middle.
  const auto wayBack = [](bool parked_behind) {
    mgg_test::LocalScene s;
    s.planning.max_footprint_tilt = 0.35;  // the fleet's: poses it has been in count
    LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
    const auto size = s.robot.getPlanningSize().head<2>();
    for (int k = 0; k <= 60; ++k) {
      const StateVec pose(-3 + 0.05 * k, 0, .5, 0);
      planner.recordPose(pose, 0);
      s.layer.markDriven(pose.head<3>(), pose[3], size);
    }
    s.map.solids.emplace_back(Eigen::Vector3d(-0.14, 0.06, 0), Eigen::Vector3d(-0.06, 0.14, 1));
    // Another robot come up behind it since, its face 6 cm off its tail.
    if (parked_behind)
      s.map.solids.emplace_back(Eigen::Vector3d(-0.9, -0.4, 0), Eigen::Vector3d(-0.56, 0.4, 1));
    s.cache.flushAll();
    auto in = s.inputs();
    in.speed_mps = 0;
    planner.plan(in, {});  // It stands there.
    LocalPathPlan back;
    for (double x = 0; x >= -1.5 - 1e-9; x -= 0.25) back.poses.push_back(StateVec(x, 0, .5, 0));
    back.reverse.assign(back.poses.size(), true);
    return planner.pathStillCertified(back, 0);
  };
  EXPECT_TRUE(wayBack(false));
  // Something just behind its body, where it would back into: refused.
  EXPECT_FALSE(wayBack(true));
}

TEST(LocalPlanner, APathOnFromItsOwnTrackCertifiesTheTrackAsDriven) {
  // Facing back out of a corridor it drove into, with rubble at the outline
  // of its track: the track fails the strict body checks, the open ground
  // beyond passes them.
  mgg_test::LocalScene s;
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  auto in = s.inputs();
  in.target = Eigen::Vector3d(-3, 0, .5);
  const auto size = s.robot.getPlanningSize().head<2>();
  for (double x = 0.8; x <= 4.0001; x += 0.05) {
    planner.recordPose({x, 0, .5, M_PI});
    s.layer.markDriven({x, 0, .5}, M_PI, size);
  }
  in.pose = {4, 0, .5, M_PI};
  s.map.narrow = true;
  s.map.solids.emplace_back(Eigen::Vector3d(2.0, 0.15, 0.1),
                            Eigen::Vector3d(2.4, 0.35, 0.9));
  s.cache.flushAll();
  const auto result = planner.plan(in, {});
  ASSERT_TRUE(result.path) << result.reason << " / " << result.blocked_cause << " / "
                           << result.reverse_attempt;
  EXPECT_FALSE(result.path->reverse.front());
  EXPECT_LT(result.path->poses.back().x(), 0.0);
}

TEST(LocalPlanner, AForwardPathBehindTheRobotIsCertifiedForTheTurnNotForBackingOut) {
  // Kerbs either side of a passage the 0.4 m body fits but cannot turn in.
  // The controller turns on the spot to a forward path behind the robot and
  // reverses only on a path marked reverse.
  mgg_test::LocalScene s;
  s.planning.departure_reverse_allowed = true;
  for (double side : {-1.0, 1.0})
    s.map.solids.emplace_back(Eigen::Vector3d(-2, side > 0 ? 0.4 : -1.0, -0.1),
                              Eigen::Vector3d(4, side > 0 ? 1.0 : -0.4, 0.12));
  s.layer.reset({0, 0, 0.5}, 0);
  s.layer.recheck(std::chrono::steady_clock::now() + std::chrono::seconds(20));
  const Eigen::Vector2d body = s.robot.getPlanningSize().head<2>();
  ASSERT_FALSE(s.layer.refusedUnder({0, 0}, M_PI, body));
  ASSERT_TRUE(s.layer.refusedUnder({0, 0}, M_PI / 2, body));
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  LocalPathPlan on;
  for (double x = 0; x <= 2.0001; x += 0.4) on.poses.push_back(StateVec(x, 0, .5, M_PI));
  on.reverse.assign(on.poses.size(), false);
  EXPECT_FALSE(planner.pathStillCertified(on, 0));
  on.reverse.assign(on.poses.size(), true);
  EXPECT_TRUE(planner.pathStillCertified(on, 0));
}

TEST(LocalPlanner, RubbleAtTheOutlineOfItsTrackDoesNotCloseTheWayBack) {
  // A map cell straddling the outline of the body that drove through is not
  // something now standing where the body was: the rubble was in the map
  // as the body drove through.
  mgg_test::LocalScene s;
  s.planning.max_footprint_tilt = 0.35;  // the fleet's: poses it has been in count
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  auto in = s.inputs();
  in.target = Eigen::Vector3d(-5, 0, .5);
  s.map.solids.emplace_back(Eigen::Vector3d(2.0, 0.15, 0.1),
                            Eigen::Vector3d(2.4, 0.35, 0.9));
  const auto size = s.robot.getPlanningSize().head<2>();
  for (double x = -5; x <= 4.0001; x += 0.05) {
    planner.recordPose({x, 0, .5, 0}, 0);
    s.layer.markDriven({x, 0, .5}, 0, size);
  }
  in.pose = {4, 0, .5, 0};
  s.map.narrow = true;
  s.cache.flushAll();
  const auto result = planner.plan(in, {});
  ASSERT_TRUE(result.path) << result.reason << " / " << result.blocked_cause << " / "
                           << result.reverse_attempt;
  EXPECT_LT(result.path->poses.back().x(), 3.5);
}

TEST(LocalPlanner, RouteWaypointsBehindTheRobotDoNotPullItBack) {
  mgg_test::LocalScene s;
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  auto in = s.inputs();
  in.target = Eigen::Vector3d(30, 0, .5);
  // The trail the robot drove, ending 2 m behind it, then a goal past the window.
  in.coarse_route = {{-10, 0, .5}, {-6, 0, .5}, {-2, 0, .5}, {30, 0, .5}};
  const auto result = planner.plan(in, {});
  ASSERT_TRUE(result.path) << result.reason;
  EXPECT_GT(result.path->poses.back().x(), 1);
}

TEST(LocalPlanner, HomewardProgressIgnoresNewReturnBreadcrumbs) {
  mgg_test::LocalScene s;
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  auto in = s.inputs();
  in.target = Eigen::Vector3d(-30, 0, .5);
  // Reversing actual history puts the previous return position and turnaround
  // ahead of the original outbound trail. Following that prefix would undo
  // the return already made; the earlier homeward point is still in-window.
  in.coarse_route = {{0, 0, .5}, {1, 0, .5}, {4, 0, .5},
                     {-6, 0, .5}, {-12, 0, .5}, {-30, 0, .5}};
  const auto result = planner.plan(in, {});
  ASSERT_TRUE(result.path) << result.reason;
  EXPECT_LT(result.path->poses.back().x(), -5.5);
  EXPECT_LT((result.path->poses.back().head<3>() - *in.target).norm(),
            (in.pose.head<3>() - *in.target).norm());
  EXPECT_FALSE(result.path->reaches_goal);
  EXPECT_TRUE(planner.pathStillCertified(*result.path, 0));
}

TEST(LocalPlanner, DijkstraMissingTargetWaitsForGuidanceWithoutGainScoring) {
  mgg_test::LocalScene s;
  s.map.interior_unknown = true;
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  auto in = s.inputs();
  in.target.reset();
  auto result = planner.plan(in, {});
  EXPECT_FALSE(result.path);
  EXPECT_EQ(result.status, LocalStatus::kBlocked);
  EXPECT_EQ(result.reason, "waiting for global target");
  EXPECT_EQ(result.checks_complete, s.layer.pendingCount() == 0);
}


TEST(LocalPlanner, DijkstraEqualTargetDistancePrefersShorterPath) {
  mgg_test::LocalScene s;
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  auto in = s.inputs();
  // y=0 and y=.4 are equally close; the straight route to y=0 is shorter.
  in.target = Eigen::Vector3d(30, .2, .5);
  const auto result = planner.plan(in, {});
  ASSERT_TRUE(result.path) << result.reason;
  EXPECT_GT(result.path->poses.back().x(), 7.0);
  EXPECT_NEAR(result.path->poses.back().y(), 0, 1e-9);
}

TEST(LocalPlanner, DijkstraMakesCertifiedProgressAroundObstacle) {
  mgg_test::LocalScene s;
  s.map.solids.emplace_back(Eigen::Vector3d(2, -.6, .1),
                            Eigen::Vector3d(3, .6, .9));
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  auto in = s.inputs();
  in.target = Eigen::Vector3d(6, 0, .5);
  const auto result = planner.plan(in, {});
  ASSERT_TRUE(result.path) << result.reason;
  // The detour may reach the goal or end at certified partial progress.
  // Arrival must agree with the endpoint, independently of grid topology.
  const double goal_gap =
      (result.path->poses.back().head<3>() - *in.target).norm();
  if (result.path->reaches_goal)
    EXPECT_LE(goal_gap, in.goal_tolerance_m + 1e-9);
  else
    EXPECT_GT(goal_gap, in.goal_tolerance_m);
  EXPECT_GT(result.path->poses.back().x(), 3.0);
  EXPECT_LT((result.path->poses.back().head<2>() - in.target->head<2>()).norm(),
            (in.pose.head<2>() - in.target->head<2>()).norm());
  EXPECT_TRUE(planner.pathStillCertified(*result.path, 0));
  EXPECT_TRUE(std::any_of(result.path->poses.begin(), result.path->poses.end(),
                          [](const StateVec& p) { return std::abs(p.y()) > .6; }));
}

TEST(LocalPlanner, RepeatedSearchWithdrawsAndRecoversAfterObstacleChanges) {
  mgg_test::LocalScene s;
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  const auto in = s.inputs();
  const auto clear = planner.plan(in, {});
  ASSERT_TRUE(clear.path) << clear.reason;
  ASSERT_TRUE(clear.path->reaches_goal);
  for (int repeat = 0; repeat < 2; ++repeat) {
    const auto unchanged = planner.plan(in, {});
    ASSERT_TRUE(unchanged.path) << unchanged.reason;
    EXPECT_EQ(unchanged.path->poses, clear.path->poses);
    EXPECT_TRUE(planner.pathStillCertified(*unchanged.path, 0));
  }

  // Change the same planner's map twice: stale successes must not cross
  // the wall, and stale failures must not survive its removal.
  const Eigen::AlignedBox3d wall(Eigen::Vector3d(4, -8, -2),
                                 Eigen::Vector3d(4.4, 8, 4));
  s.map.wall_x = 4;
  for (bool occupied : {true, false}) {
    SCOPED_TRACE(occupied);
    s.map.wall = occupied;
    const MapChange change{occupied ? 2u : 3u, {wall}, false};
    s.layer.withdraw(change);
    s.layer.recheck(std::chrono::steady_clock::now() + std::chrono::seconds(20));
    const auto changed = planner.plan(in, change);
    ASSERT_TRUE(changed.path) << changed.reason;
    EXPECT_TRUE(planner.pathStillCertified(*changed.path, 0));
    if (occupied) {
      EXPECT_FALSE(changed.path->reaches_goal);
      for (const auto& pose : changed.path->poses) EXPECT_LT(pose.x(), 4);
      EXPECT_FALSE(planner.pathStillCertified(*clear.path, 0));
    } else {
      EXPECT_TRUE(changed.path->reaches_goal);
      EXPECT_GT(changed.path->poses.back().x(), 6.5);
    }
  }
}

TEST(LocalPlanner, RepeatedSearchRecoversWhenNoGoPolicyIsRemoved) {
  mgg_test::LocalScene s;
  s.map.narrow = true;
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  auto in = s.inputs();
  in.pose = {2, 0, .5, 0};
  in.target = Eigen::Vector3d(6, 0, .5);
  const auto before = planner.plan(in, {});
  ASSERT_TRUE(before.path) << before.reason;
  ASSERT_TRUE(before.path->reaches_goal);
  in.no_go_zones.set({{4, 0}}, .85);  // Its edge clear of the lattice's cells, nudged or not.
  for (int repeat = 0; repeat < 2; ++repeat) {
    const auto blocked = planner.plan(in, {});
    EXPECT_FALSE(blocked.path) << blocked.reason;
  }
  // No map change and no planner/cache reset: policy changes alone must
  // invalidate both accepted and refused links from earlier searches.
  in.no_go_zones.set({}, 0);
  const auto restored = planner.plan(in, {});
  ASSERT_TRUE(restored.path) << restored.reason;
  EXPECT_TRUE(restored.path->reaches_goal);
  EXPECT_TRUE(planner.pathStillCertified(*restored.path, 0));
}

TEST(LocalPlanner, ScrolledUnknownWindowCannotReusePreviousFloorSearch) {
  struct MovingWindow : mgg_test::LocalMap {
    double shift = 0;
    std::optional<Eigen::AlignedBox3d> windowBounds() const override {
      return Eigen::AlignedBox3d(Eigen::Vector3d(shift - 8, -8, -2),
                                 Eigen::Vector3d(shift + 8, 8, 4));
    }
  } map;
  const auto planning = mgg_test::localPlanning();
  const auto robot = mgg_test::localRobot();
  GroundLayer layer(map, planning, robot);
  layer.reset({0, 0, .5}, 0);
  layer.recheck(std::chrono::steady_clock::now() + std::chrono::seconds(20));
  CertificationCache cache{dependencyHalos(robot, planning, .2, 5)};
  LocalPlanner planner(map, layer, cache, planning, robot);
  LocalPlanInputs in;
  in.pose = {0, 0, .5, 0};
  in.target = Eigen::Vector3d(7, 0, .5);
  in.speed_mps = .6;
  in.session_id = "scroll";
  ASSERT_TRUE(planner.plan(in, {}).path);
  const auto old_window = *map.windowBounds();
  map.shift = 20;
  const auto new_window = *map.windowBounds();
  in.pose.x() = 20;
  in.target->x() = 27;
  layer.recenter(in.pose.head<3>(), 0);
  layer.recheck(std::chrono::steady_clock::now() + std::chrono::seconds(20));
  const auto outside = planner.plan(in, MapChange{2, {old_window, new_window}, false});
  EXPECT_FALSE(outside.path) << outside.reason;
  // Scroll back into observed terrain, still using the same search object.
  map.shift = 0;
  in.pose.x() = 0;
  in.target->x() = 7;
  layer.recenter(in.pose.head<3>(), 0);
  layer.recheck(std::chrono::steady_clock::now() + std::chrono::seconds(20));
  const auto returned = planner.plan(in, MapChange{3, {old_window, new_window}, false});
  ASSERT_TRUE(returned.path) << returned.reason;
  EXPECT_TRUE(returned.path->reaches_goal);
  EXPECT_TRUE(planner.pathStillCertified(*returned.path, 0));
}

TEST(LocalPlanner, DepartureAvoidsAnUnobservedPatchAtTheStandingDiskEdge) {
  mgg_test::LocalScene s;
  // Floor in x(5,6), y(2,3) is unseen; body space remains observed free.
  // The robot is near the standing disk's edge, with observed ground below
  // it and room to depart diagonally below the unseen patch.
  s.map.unknown_ground = true;
  const StateVec root(4.6, 2.1, .5, 0);
  const StandingStart standing{Eigen::Vector2d(2.8, 2.1), 2.0};
  s.layer.setStandingStart(standing);
  s.layer.reset(root.head<3>(), 0);
  s.layer.recheck(std::chrono::steady_clock::now() + std::chrono::seconds(20));
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  planner.setStandingStart(standing);

  // A long hanging connector checks front support only at its observed
  // endpoint. The controller's intermediate samples expose the unseen
  // patch beyond the disk, so this apparent shortcut is not executable.
  GroundProjection ground(s.map, s.planning, true);
  ground.setSupportedGroundOnly(true);
  ground.setStandingStart(standing);
  ExpandContext ctx;
  ctx.map = &s.map;
  ctx.ground = &ground;
  ctx.planning = &s.planning;
  ctx.robot = &s.robot;
  ctx.robot_box_size = s.robot.getPlanningSize();
  ctx.stop_at_unknown = true;
  ctx.strict_projected_endpoint = true;
  ctx.root_is_robot = true;
  ctx.preserve_hanging_root_start_height = true;
  ctx.hanging_root_edge_length_max = standing.radius;
  ctx.hanging_root_unknown_body_disk = standing;
  const StateVec across(6.4, 2.1, .5, 0);
  ASSERT_TRUE(localGridEdgeTraversable(ctx, root, across, true));
  LocalPathPlan shortcut;
  for (int i = 0; i <= 8; ++i)
    shortcut.poses.push_back(root + (across - root) * (double(i) / 8));
  shortcut.reverse.assign(shortcut.poses.size(), false);
  ASSERT_FALSE(planner.pathStillCertified(shortcut, 0));

  auto in = s.inputs();
  in.pose = root;
  in.target = Eigen::Vector3d(7, 2.1, .5);
  const auto result = planner.plan(in, {});
  ASSERT_TRUE(result.path) << result.reason;
  EXPECT_TRUE(result.path->reaches_goal);
  EXPECT_TRUE(planner.pathStillCertified(*result.path, 0));
  EXPECT_TRUE(std::any_of(result.path->poses.begin(), result.path->poses.end(),
                         [](const StateVec& p) { return p.y() < 1.9; }));
}

TEST(LocalPlanner, StoppedObsoleteHairpinRestartsWithoutDroppingMovingCommitment) {
  mgg_test::LocalScene s;
  s.planning.v_max = 0.6;  // Deployed ground cruise commitment, not fixture default0.2.
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  auto in = s.inputs();
  in.target = Eigen::Vector3d(-4, 0, 0.5);
  LocalPathPlan old;
  old.session_id = in.session_id;
  old.request_id = in.request_id;
  old.epoch = in.epoch;
  old.sequence_id = 1;
  old.commit_length_m = 1.5;
  for (double x : {0., .1, .2, .3, .4}) {
    old.poses.emplace_back(x, 0, .5, 0);
    old.reverse.push_back(false);
  }
  for (double x : {.3, .2, .1, 0., -.1, -.2, -.3, -.4}) {
    old.poses.emplace_back(x, 0, .5, M_PI);
    old.reverse.push_back(false);
  }
  ASSERT_TRUE(planner.pathStillCertified(old, 0));
  in.executing_path = old;
  in.sequence_id = 2;
  in.speed_mps = 0.3;
  auto moving = planner.plan(in, {});
  ASSERT_TRUE(moving.path) << moving.reason;
  EXPECT_EQ(moving.path->kind, LocalPathKind::kExtend);
  in.speed_mps = 0.01;
  auto stopped = planner.plan(in, {});
  ASSERT_TRUE(stopped.path) << stopped.reason;
  EXPECT_EQ(stopped.path->kind, LocalPathKind::kBreak);
  EXPECT_EQ(stopped.path->poses.front(), in.pose);
  EXPECT_EQ(stopped.path->extends_sequence_id, old.sequence_id);
  EXPECT_TRUE(planner.pathStillCertified(*stopped.path, 0));
  for (const auto& pose : stopped.path->poses) EXPECT_LT(pose.x(), 0.3);
  in.executing_path = stopped.path;
  in.sequence_id = 3;
  auto ordinary = planner.plan(in, {});
  ASSERT_TRUE(ordinary.path) << ordinary.reason;
  EXPECT_EQ(ordinary.path->kind, LocalPathKind::kExtend);

  // A fresh search must never bypass pending terrain or a body obstruction.
  in.executing_path = old;
  s.layer.reset(in.pose.head<3>(), 1);
  auto pending = planner.plan(in, {});
  EXPECT_FALSE(pending.path);
  EXPECT_EQ(pending.status, LocalStatus::kWaitingForMap);
  s.layer.recheck(std::chrono::steady_clock::now() + std::chrono::seconds(20));
  s.map.solids.emplace_back(Eigen::Vector3d(-0.6, -0.6, 0.2),
                            Eigen::Vector3d(0.6, 0.6, 0.8));
  auto unsafe = planner.plan(in, MapChange{2, {}, true});
  EXPECT_FALSE(unsafe.path);
}

TEST(LocalPlanner, OperationalFailureRequiresCompletedObservedAimAndRoot) {
  mgg_test::LocalScene s;
  s.map.wall = true;
  s.map.wall_x = .6;
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  auto input = s.inputs();
  const auto blocked = planner.plan(input, {});
  ASSERT_FALSE(blocked.path);
  ASSERT_TRUE(blocked.checks_complete);
  EXPECT_TRUE(blocked.terminal_failure);
  EXPECT_EQ(blocked.blocked_cause, "terminal");
  input.target = Eigen::Vector3d(30, 0, .5);
  EXPECT_FALSE(planner.plan(input, {}).terminal_failure); // Unobserved aim.
  input.target.reset();
  EXPECT_FALSE(planner.plan(input, {}).terminal_failure);
  input.target=input.pose.head<3>();
  const auto reached=planner.plan(input,{});
  ASSERT_TRUE(reached.path);
  EXPECT_TRUE(reached.path->reaches_goal);
  EXPECT_FALSE(reached.terminal_failure); // Reaching the representative is not a failed attempt.
  s.map.wall_x=.4; // A new hit refuses the stationary stop despite admitted floor evidence.
  s.cache.flushAll();
  const auto occupied_stop=planner.plan(input,{});
  ASSERT_FALSE(occupied_stop.path);
  ASSERT_TRUE(occupied_stop.checks_complete);
  EXPECT_FALSE(occupied_stop.terminal_failure);
  EXPECT_EQ(occupied_stop.blocked_cause, "at_goal");
  input.target=Eigen::Vector3d(7,0,.5);
  const auto occupied_root=planner.plan(input,{});
  EXPECT_FALSE(occupied_root.terminal_failure); // Occupied root is not type reach failure.
  EXPECT_EQ(occupied_root.blocked_cause, "start_uncertified");
  input = s.inputs();
  input.deadline = std::chrono::steady_clock::now();
  EXPECT_FALSE(planner.plan(input, {}).terminal_failure); // Incomplete computation.
}

namespace {
void expectStoppedPrefixReturn(bool bent) {
    SCOPED_TRACE(bent);
    mgg_test::LocalScene s;
    s.planning.v_max = 0.6;
    s.map.solids.emplace_back(Eigen::Vector3d(-8, -8, .1), Eigen::Vector3d(8, -.59, 2));
    if (bent) {
      s.map.solids.emplace_back(Eigen::Vector3d(-8, .59, .1), Eigen::Vector3d(.41, 8, 2));
      s.map.solids.emplace_back(Eigen::Vector3d(1.59, -.59, .1), Eigen::Vector3d(8, 8, 2));
    } else {
      s.map.solids.emplace_back(Eigen::Vector3d(-8, .59, .1), Eigen::Vector3d(8, 8, 2));
    }
    LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
    auto in = s.inputs();
    in.target = Eigen::Vector3d(-2, 0, .5);
    LocalPathPlan old;
    old.session_id = in.session_id;
    old.request_id = in.request_id;
    old.epoch = in.epoch;
    old.sequence_id = 1;
    old.poses = {StateVec(0, 0, .5, 0), StateVec(.4, 0, .5, 0),
                 StateVec(.8, 0, .5, 0), StateVec(1, 0, .5, 0)};
    if (bent) {
      old.poses.push_back(StateVec(1, .4, .5, M_PI/2));
      old.poses.push_back(StateVec(1, .8, .5, M_PI/2));
    }
    old.reverse.assign(old.poses.size(), false);
    old.commit_length_m = std::min(1.2, pathLength(old));
    ASSERT_TRUE(planner.pathStillCertified(old, 0));
    const auto retained = committedPrefix(old, 0, commitmentLength(.6, in.braking));
    if (bent) {
      // The return through the corridor bend turns back at the prefix end.
      EXPECT_TRUE(extensionCrossesPrefix(retained, retained.poses.back(),
                                         StateVec(-2, 0, .5, 0)));
    }
    in.executing_path = old;
    in.sequence_id = 2;
    in.speed_mps = .3;
    const auto moving = planner.plan(in, {});
    ASSERT_TRUE(moving.checks_complete) << moving.reason;
    EXPECT_FALSE(moving.terminal_failure);
    if (moving.path) {
      EXPECT_EQ(moving.path->kind, LocalPathKind::kExtend);
      const auto prefix = committedPrefix(old, 0, commitmentLength(.6, in.braking));
      ASSERT_GE(moving.path->poses.size(), prefix.poses.size());
      for (size_t i=0; i<prefix.poses.size(); ++i) EXPECT_EQ(moving.path->poses[i], prefix.poses[i]);
    }
    in.speed_mps = .01;
    const auto stopped = planner.plan(in, {});
    ASSERT_TRUE(stopped.path) << stopped.reason;
    EXPECT_EQ(stopped.path->kind, LocalPathKind::kBreak);
    EXPECT_EQ(stopped.path->poses.front(), in.pose);
    EXPECT_EQ(stopped.path->extends_sequence_id, old.sequence_id);
    EXPECT_TRUE(stopped.path->reaches_goal);
    EXPECT_TRUE(planner.pathStillCertified(*stopped.path, 0));
    expectProfilePartition(stopped);
    EXPECT_GT(stopped.profile.lattice_vertices, 0u);
    in.deadline = std::chrono::steady_clock::now();
    const auto expired = planner.plan(in, {});
    EXPECT_FALSE(expired.path);
    EXPECT_FALSE(expired.checks_complete);
    EXPECT_FALSE(expired.terminal_failure);
    in.deadline = std::chrono::steady_clock::time_point::max();
    s.layer.reset(in.pose.head<3>(), 1);
    const auto pending = planner.plan(in, {});
    EXPECT_FALSE(pending.path);
    EXPECT_FALSE(pending.terminal_failure);
    EXPECT_EQ(pending.status, LocalStatus::kWaitingForMap);

}
}  // namespace

TEST(LocalPlanner, StraightPrefixReturnWaitsWhileMovingAndBreaksOnlyAtRest) {
  expectStoppedPrefixReturn(false);
}
TEST(LocalPlanner, BentPrefixReturnWaitsWhileMovingAndBreaksOnlyAtRest) {
  expectStoppedPrefixReturn(true);
}

TEST(LocalPlanner, ExtensionDoesNotCrossItsRetainedPrefix) {
  mgg_test::LocalScene s;
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  auto in = s.inputs();
  LocalPathPlan parent;
  parent.session_id = in.session_id;
  parent.request_id = in.request_id;
  parent.epoch = in.epoch;
  parent.sequence_id = 50;
  parent.poses = {StateVec(0, 0, .5, 0), StateVec(1, 0, .5, M_PI_2),
                  StateVec(1, 1, .5, M_PI_2)};
  parent.reverse.assign(parent.poses.size(), false);
  parent.commit_length_m = 2;
  parent.prefix_length = parent.poses.size();
  in.executing_path = parent;
  in.target = Eigen::Vector3d(.5, -2, .5);
  in.sequence_id = 51;
  const auto result = planner.plan(in, {});
  ASSERT_TRUE(result.path) << result.reason;
  const auto& path = *result.path;
  ASSERT_EQ(path.kind, LocalPathKind::kExtend);
  ASSERT_GE(path.poses.size(), parent.poses.size());
  for (size_t i = 0; i < parent.poses.size(); ++i)
    EXPECT_EQ(path.poses[i], parent.poses[i]);
  // The first retained edge lies on y=0, x in [0,1]. The suffix must
  // route around it, not cross it on the way to the target below it.
  for (size_t i = parent.poses.size(); i < path.poses.size(); ++i) {
    const auto& a = path.poses[i - 1];
    const auto& b = path.poses[i];
    if (std::min(a.y(), b.y()) <= 0 && std::max(a.y(), b.y()) >= 0 &&
        std::abs(a.y() - b.y()) > 1e-9) {
      const double x = a.x() + (b.x() - a.x()) * (-a.y()) / (b.y() - a.y());
      EXPECT_TRUE(x < 0 || x > 1) << "suffix crosses retained prefix at " << x;
    }
  }
  EXPECT_TRUE(path.reaches_goal);
  EXPECT_TRUE(planner.pathStillCertified(path, 0));
}

// A robot at rest with little ground seen ahead (a gate, a bend) must still
// creep onto it: a v_max horizon at 1.5 m/s is longer than what it can see.
TEST(LocalPlanner, AtRestCreepsOntoShortSeenGroundAtHighCruise) {
  mgg_test::LocalScene s;
  s.planning.v_max = 1.5;
  // Seen: a 0.8 m wide corridor from just behind the robot to x = 2.6.
  s.map.unseen_volumes.emplace_back(Eigen::Vector3d(2.6, -8, 0), Eigen::Vector3d(9, 8, 2));
  s.map.unseen_volumes.emplace_back(Eigen::Vector3d(-9, 0.4, 0), Eigen::Vector3d(9, 8, 2));
  s.map.unseen_volumes.emplace_back(Eigen::Vector3d(-9, -8, 0), Eigen::Vector3d(9, -0.4, 2));
  s.map.unseen_volumes.emplace_back(Eigen::Vector3d(-9, -8, 0), Eigen::Vector3d(-0.6, 8, 2));
  s.layer.reset({0, 0, 0.5}, 0);
  s.layer.recheck(std::chrono::steady_clock::now() + std::chrono::seconds(20));
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  auto in = s.inputs();
  in.speed_mps = 0;
  ASSERT_LT(2.6, commitmentLength(1.5, in.braking));
  const auto result = planner.plan(in, {});
  ASSERT_TRUE(result.path) << result.reason;
  EXPECT_GT(result.path->poses.back().x(), 0.5);
}

TEST(LocalPlanner, DrivenGroundOverADropIsNoWayOn) {
  mgg_test::LocalScene s;
  // A pit from x = 2, seen through. The robot drove up to its lip, nose over
  // it: the cells under its nose are marked driven, as the node marks the
  // whole footprint. A path on over them skips terrain checks as driven
  // ground; it still may not put the robot over the pit (SubT, 2026-10-22).
  s.map.hole = Eigen::AlignedBox2d(Eigen::Vector2d(2, -20), Eigen::Vector2d(20, 20));
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  planner.plan(s.inputs(), MapChange{1, {}, true});
  for (double x = 0; x <= 1.6 + 1e-9; x += 0.2)
    s.layer.markDriven({x, 0, 0.5}, 0, s.robot.getPlanningSize().head<2>());
  LocalPathPlan over;
  // To x = 2.2, its nose's marks: 0.2 m out over the pit, the robot's
  // centre never was. A BREAK path ended so, 0.5-1 m out (SubT, 2026-10-22).
  for (double x = 0; x <= 2.2 + 1e-9; x += 0.2) {
    over.poses.push_back(StateVec(x, 0, 0.5, 0));
    over.reverse.push_back(false);
  }
  EXPECT_FALSE(planner.pathStillCertified(over, 0)) << "certified over the pit";
  over.poses.resize(8);  // to x = 1.4, on the floor
  over.reverse.resize(8);
  EXPECT_TRUE(planner.pathStillCertified(over, 0)) << planner.lastRefusal();
}

TEST(LocalPlanner, NoBodyOverThePitsLip) {
  // The live map on the SubT pit's lip, 0.01 s before the planner published
  // this BREAK path over it, 1 m out over 5 m of air: the robot, facing away,
  // backed into the pit (2026-10-22).
  mgg_test::VoxelRunsMap map(std::string(MGG_TEST_DATA_DIR) + "/subt_pit_lip.txt");
  auto planning = mgg_test::localPlanning();
  planning.max_ground_height = 0.525;
  planning.max_step_height = 0.15;
  planning.max_inclination = 0.47123889803846897;
  planning.max_cross_slope = 0.3141592653589793;
  planning.max_footprint_tilt = 0.3490658503988659;
  planning.max_footprint_step = 0.1;
  mgg::RobotParams robot;
  robot.type = mgg::RobotType::kGroundRobot;
  robot.size = {1.023, 0.778, 0.4};
  robot.size_extension = {0.05, 0.05, 0.05};
  mgg::GroundLayer layer(map, planning, robot);
  mgg::CertificationCache cache{mgg::dependencyHalos(robot, planning, 0.2, 5)};
  layer.reset({116.557, -42.635, 0.375}, -0.15);
  layer.recheck(std::chrono::steady_clock::now() + std::chrono::seconds(20));
  // Its track along the lip, marked as the node marks it: the whole planning
  // footprint and a cell round it, the nose over the void included.
  for (const auto& p : std::vector<std::array<double, 3>>{
           {114.36, -43.66, 1.33}, {114.49, -43.32, 1.09}, {114.61, -43.09, 0.96},
           {114.79, -42.89, 0.9}, {115.02, -42.67, 0.67}, {115.23, -42.52, 0.52},
           {115.34, -42.46, 0.46}, {115.58, -42.36, 0.32}, {115.8, -42.31, 0.1},
           {115.98, -42.31, -0.14}, {116.14, -42.36, -0.37}, {116.33, -42.46, -0.57},
           {116.53, -42.61, -0.75}})
    layer.markDriven({p[0], p[1], 0.375}, p[2], robot.getPlanningSize().head<2>());
  LocalPlanner planner(map, layer, cache, planning, robot);
  LocalPathPlan fatal;
  for (const auto& p : std::vector<std::array<double, 4>>{
           {116.55, -42.63, 0.37, -0.75}, {116.48, -42.52, 0.39, 2.15}, {116.4, -42.4, 0.41, 2.15},
           {116.27, -42.27, 0.4, 2.36}, {116.13, -42.13, 0.38, 2.36}, {116.0, -42.0, 0.37, 2.36},
           {115.87, -41.87, 0.37, 2.36}, {115.73, -41.73, 0.37, 2.36}, {115.6, -41.6, 0.37, 2.36}}) {
    fatal.poses.push_back(StateVec(p[0], p[1], p[2], p[3]));
    fatal.reverse.push_back(false);
  }
  EXPECT_FALSE(planner.pathStillCertified(fatal, 0));
  // Its first poses, still on the lip's floor, stay drivable.
  fatal.poses.resize(4);
  fatal.reverse.resize(4);
  EXPECT_NE(layer.verdict(fatal.poses.back().head<2>()), mgg::GroundVerdict::kUnknown);
  // The pit's first row, seen through below the floor, is a drop, and a
  // path ending with the body's front over it is no way on (2026-10-22:
  // one did, and the robot, backing round to it, fell in).
  EXPECT_EQ(layer.verdict({114.4, -42.1}), mgg::GroundVerdict::kRefusedDrop);
  EXPECT_EQ(layer.verdict({114.4, -42.3}), mgg::GroundVerdict::kAdmitted);
  const auto drive = [&](double from_y, double to_y) {
    LocalPathPlan path;
    for (double y : {from_y, to_y}) {
      path.poses.push_back(StateVec(114.4, y, 0.375, to_y > from_y ? M_PI / 2 : -M_PI / 2));
      path.reverse.push_back(false);
    }
    return planner.pathStillCertified(path, 0);
  };
  EXPECT_FALSE(drive(-43.8, -42.6)) << "nose over the pit";
  // Nor within the follower's swing of it: reversing round a turn, it swung
  // the body 0.45-0.55 m off a path 0.6 m from the lip, and over it.
  EXPECT_FALSE(drive(-43.8, -42.9)) << "nose 0.14 m from the pit";
  EXPECT_TRUE(drive(-43.8, -43.5)) << planner.lastRefusal();
  // A robot already that near may still leave.
  EXPECT_TRUE(drive(-42.9, -43.6)) << planner.lastRefusal();
}

// Among SubT rocks every path from where a robot stood, its way back
// included, was refused for terrain under its own footprint, and it stood
// 254 s (2026-11-05). What lies under the body refuses no way off it; the
// rest of a drop, and the ground a way on needs, still refuse. A forward
// path is certified for the turn on the spot onto it, so with its nose over
// the drop only backing off is. The search does not back out on its own
// (that shuttled, 2026-11-14): it says the robot stands on refused terrain
// with somewhere to go, and the driver has it backed out as where it did
// not move as commanded (noteBlocked), once for the spot.
TEST(LocalPlanner, OverADropOnlyBackingOffIsCertified) {
  mgg_test::LocalScene s;
  // Seen through from x = 0.4: the body, to x = 0.5, is 0.1 m over it.
  s.map.hole = Eigen::AlignedBox2d(Eigen::Vector2d(0.4, -20), Eigen::Vector2d(20, 20));
  s.layer.reset({0, 0, 0.5}, 0);
  s.layer.recheck(std::chrono::steady_clock::now() + std::chrono::seconds(20));
  ASSERT_EQ(s.layer.verdict({0.5, 0.1}), GroundVerdict::kRefusedDrop);
  // Where it stands, as the node marks every pose, having driven in along +x.
  for (double x = -2.0; x <= 1e-9; x += 0.1)
    s.layer.markDriven({x, 0, 0.5}, 0, s.robot.getPlanningSize().head<2>());
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  for (double x = -2.0; x <= 1e-9; x += 0.1) planner.recordPose({x, 0, 0.5, 0});
  auto in = s.inputs();
  in.speed_mps = 0;
  in.target = Eigen::Vector3d(-5, 0, 0.5);
  const auto away = planner.plan(in, {});
  EXPECT_FALSE(away.path);
  EXPECT_EQ(away.reverse_attempt, "");
  EXPECT_TRUE(away.stands_on_refused_terrain) << away.reason << " / " << away.blocked_cause;
  ASSERT_TRUE(away.refusals);
  EXPECT_GT(away.refusals->terrain_here, 0u);
  ASSERT_FALSE(away.refusals->terrain.empty());
  EXPECT_EQ(away.refusals->terrain.front().column.verdict, GroundVerdict::kRefusedDrop);
  EXPECT_TRUE(away.refusals->terrain.front().turning);
  EXPECT_GT(away.refusals->terrain.front().offset.x(), 0.3);
  // Still moving, it does not.
  auto moving = in;
  moving.speed_mps = 0.6;
  EXPECT_FALSE(planner.plan(moving, {}).stands_on_refused_terrain);
  // As the driver has it: back the way it came, more than its length.
  planner.noteBlocked(in.pose);
  const auto back = planner.plan(in, {});
  ASSERT_TRUE(back.path) << back.reason << " / " << back.reverse_attempt;
  EXPECT_TRUE(back.path->reverse.front());
  EXPECT_LT(back.path->poses.back().x(), -s.robot.size.x());
  planner.noteBlocked(in.pose, &*back.path);
  const auto certified = [&](const StateVec& to, bool reverse) {
    LocalPathPlan path;
    path.poses = {StateVec(0, 0, 0.5, 0), to};
    path.reverse = {reverse, reverse};
    return planner.pathStillCertified(path, 0);
  };
  EXPECT_TRUE(certified(StateVec(-0.6, 0, 0.5, 0), true)) << planner.lastRefusal();
  EXPECT_FALSE(certified(StateVec(-0.6, 0, 0.5, 0), false)) << "turning over the drop";
  EXPECT_FALSE(certified(StateVec(0.2, 0, 0.5, 0), false)) << "further over the drop";
  EXPECT_FALSE(certified(StateVec(-0.4, -0.4, 0.5, 0), true))
      << "its nose swung over the drop beside";
}

// In SubT's V-floored tube a Bunker's way back set off along a 0.13 m first
// segment off the heading it stood at (the last odometry pose a few cm off
// its track), the footprint swung on the spot onto it and met the tube's
// raised side, and every way back was refused for 821 s (fleet6-integ11-r2
// robot_1). On its own track a pose its body rested on, at the heading it
// drove there with its tilt then within the limit, is not refused for the
// terrain under the footprint: it stood there.
namespace {
struct RestedScene {
  mgg_test::LocalMap map;
  PlanningParams planning = [] {
    auto p = mgg_test::localPlanning();
    p.max_footprint_tilt = 0.35;
    p.max_footprint_step = 0.1;
    return p;
  }();
  RobotParams robot = mgg_test::localRobot();
  GroundLayer layer{map, planning, robot};
  CertificationCache cache{dependencyHalos(robot, planning, 0.2, 5)};
  // A drop beside the track, 0.6 m off its centre line, beyond what its body
  // swept: a turn on the spot where it stands would put its corner within
  // the drop margin of it.
  RestedScene() { map.hole = Eigen::AlignedBox2d(Eigen::Vector2d(-5, 0.6), Eigen::Vector2d(2, 2)); }
  void judge() {
    layer.reset({0, 0, 0.5}, 0);
    layer.recheck(std::chrono::steady_clock::now() + std::chrono::seconds(20));
  }
  // Driven in along +x to x = 0, tilted `tilt` all the way.
  void driveIn(LocalPlanner& planner, double tilt) {
    for (double x = -3; x <= 1e-9; x += 0.05) {
      planner.recordPose({x, 0, 0.5, 0}, tilt);
      layer.markDriven({x, 0, 0.5}, 0, robot.getPlanningSize().head<2>());
    }
  }
  // The way back as back_out builds it: from the pose 4 cm off the track's
  // end, then along the track.
  static LocalPathPlan wayBack() {
    LocalPathPlan back;
    back.poses.push_back(StateVec(0, 0.04, 0.5, 0));
    for (double x = 0; x >= -2.5 - 1e-9; x -= 0.25) back.poses.push_back(StateVec(x, 0, 0.5, 0));
    back.reverse.assign(back.poses.size(), true);
    return back;
  }
};
}  // namespace

TEST(LocalPlanner, ItsWayBackOverWhereItRestedIsNotRefusedForTheTerrain) {
  RestedScene s;
  s.judge();
  ASSERT_EQ(s.layer.verdict({-1, 0.7}), GroundVerdict::kRefusedDrop);
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  s.driveIn(planner, 0.2);
  EXPECT_TRUE(planner.pathStillCertified(RestedScene::wayBack(), 0)) << planner.lastRefusal();
}

TEST(LocalPlanner, WhereItRestedTiltedPastTheLimitItsWayBackIsStillChecked) {
  RestedScene s;
  s.judge();
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  s.driveIn(planner, 0.4);
  EXPECT_FALSE(planner.pathStillCertified(RestedScene::wayBack(), 0));
  EXPECT_STREQ(planner.lastRefusal(), "footprint_on_refused_terrain");
  // No tilt measured: none rested within the limit.
  LocalPlanner unmeasured(s.map, s.layer, s.cache, s.planning, s.robot);
  for (double x = -3; x <= 1e-9; x += 0.05) unmeasured.recordPose({x, 0, 0.5, 0});
  EXPECT_FALSE(unmeasured.pathStillCertified(RestedScene::wayBack(), 0));
}

TEST(LocalPlanner, GroundThatChangedOnItsTrackSinceItRestedThereIsStillRefused) {
  RestedScene s;
  s.map.hole.reset();
  s.judge();
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  s.driveIn(planner, 0.2);
  auto back = RestedScene::wayBack();
  back.poses.front() = StateVec(0, 0, 0.5, 0);
  ASSERT_TRUE(planner.pathStillCertified(back, 0)) << planner.lastRefusal();
  // A pit has opened on the track since, under where the body stood.
  s.map.pit = Eigen::AlignedBox2d(Eigen::Vector2d(-1.6, -0.1), Eigen::Vector2d(-1.4, 0.1));
  s.layer.withdraw(MapChange{2, {Eigen::AlignedBox3d(Eigen::Vector3d(-2, -0.5, -2),
                                                     Eigen::Vector3d(-1, 0.5, 2))}, false});
  s.cache.flushAll();
  s.layer.recheck(std::chrono::steady_clock::now() + std::chrono::seconds(20));
  EXPECT_FALSE(planner.pathStillCertified(back, 0));
  EXPECT_STREQ(planner.lastRefusal(), "footprint_on_refused_terrain");
}

// A pose the robot's body has been in, its tilt there within the limit,
// needs no terrain check under the body unless the ground there is now a
// void or lower than the body's support by more than a step; any other pose
// is checked in full. Driven ground taken by the map cell round the centre
// excused a body set off 0.3 m beside its track over a 0.21 m stone no body
// had rested on, and Bunkers came back over it to 39 degrees (SubT (195.2,
// -39.3), fleet6-integ16-r1; KNOWN_GAPS 44).
namespace {
struct TrackScene {
  mgg_test::LocalScene s;
  // The fleet Bunker's footprint limits (SwarmDeck fleet.launch.py).
  TrackScene() {
    s.planning.max_footprint_tilt = 0.35;
    s.planning.max_footprint_step = 0.1;
    s.planning.max_footprint_cell_rise = 0.152;
  }
  void judge() {
    s.layer.reset({0, 0, 0.5}, 0);
    s.layer.recheck(std::chrono::steady_clock::now() + std::chrono::seconds(20));
  }
  /// Driven east from x -3 to 3 along `y(x)`, tilted `tilt` all the way.
  template <class Y>
  void drive(LocalPlanner& planner, double tilt, Y y) {
    for (double x = -3; x <= 3 + 1e-9; x += 0.05) {
      planner.recordPose({x, y(x), .5, 0}, tilt);
      s.layer.markDriven({x, y(x), .5}, 0, s.robot.getPlanningSize().head<2>());
    }
    s.cache.flushAll();
  }
  void drive(LocalPlanner& planner, double tilt) {
    drive(planner, tilt, [](double) { return 0.0; });
  }
};
/// Poses 0.1 m apart from (from, y) to (to, y), facing east.
LocalPathPlan alongXAt(double y, double from, double to, bool reverse = false) {
  LocalPathPlan p;
  const double step = from < to ? 0.1 : -0.1;
  for (double x = from; step > 0 ? x <= to + 1e-9 : x >= to - 1e-9; x += step)
    p.poses.push_back(StateVec(x, y, .5, 0));
  p.reverse.assign(p.poses.size(), reverse);
  return p;
}
}  // namespace

TEST(LocalPlanner, AStoneBesideItsTrackIsCheckedInFull) {
  // A 0.21 m stone, x 0.8-1.4 m, y 0.4-0.8 m: 0.1 m inside a body set off
  // 0.3 m beside the track, 0.2 m clear of the body on it.
  auto tops = mgg_test::localFloor();
  for (int x = 4; x < 7; ++x)
    for (int y = 2; y < 4; ++y) tops[{x, y}] = 0.21;
  struct StoneMap : mgg_test::TerrainFixture {
    using TerrainFixture::TerrainFixture;
    std::optional<Eigen::AlignedBox3d> windowBounds() const override {
      return Eigen::AlignedBox3d(Eigen::Vector3d(-8, -8, -2), Eigen::Vector3d(8, 8, 4));
    }
  } map(0.2, tops);
  const PlanningParams planning = TrackScene().s.planning;
  const auto robot = mgg_test::localRobot();
  GroundLayer layer(map, planning, robot);
  layer.reset({0, 0, 0.5}, 0);
  layer.recheck(std::chrono::steady_clock::now() + std::chrono::seconds(20));
  CertificationCache cache{dependencyHalos(robot, planning, 0.2, 5)};
  LocalPlanner planner(map, layer, cache, planning, robot);
  for (double x = -3; x <= 3 + 1e-9; x += 0.05) {
    planner.recordPose({x, 0, .5, 0}, 0);
    layer.markDriven({x, 0, .5}, 0, robot.getPlanningSize().head<2>());
  }
  EXPECT_TRUE(planner.pathStillCertified(alongXAt(0, -1, 2), 0)) << planner.lastRefusal();
  // Its centre on ground it drove, its edge over the stone.
  ASSERT_TRUE(layer.driven({1.1, 0.3}));
  EXPECT_FALSE(planner.pathStillCertified(alongXAt(0.3, -1, 2), 0));
  // As if it had never driven there.
  LocalPlanner fresh(map, layer, cache, planning, robot);
  EXPECT_FALSE(fresh.pathStillCertified(alongXAt(0.3, -1, 2), 0));
}

TEST(LocalPlanner, ItsWayBackBesideAWallAndOverAVTubesSideIsAdmitted) {
  // It drove along a 0.18 m kerb (a V-floored tube's raised side) and then
  // a wall, its outline 2 cm off them, and stopped 0.15 m further off: the
  // way back comes nearer them than where it stands, over the refused
  // columns its body's edge met as it drove.
  for (const bool wall : {false, true}) {
    TrackScene t;
    t.s.planning.departure_reverse_allowed = true;
    const double top = wall ? 2.0 : 0.18, side = wall ? 1.0 : -1.0;
    t.s.map.solids.emplace_back(Eigen::Vector3d(-4, side > 0 ? 0.25 : -1.0, -0.1),
                                Eigen::Vector3d(4, side > 0 ? 1.0 : -0.25, top));
    t.judge();
    LocalPlanner planner(t.s.map, t.s.layer, t.s.cache, t.s.planning, t.s.robot);
    const auto y = [&](double x) {
      return side * (x < 1 ? 0.03 : 0.03 - 0.18 * std::min(1.0, x - 1));
    };
    t.drive(planner, 0.2, y);
    LocalPathPlan back;
    for (double x = 3; x >= -2 - 1e-9; x -= 0.1) back.poses.push_back(StateVec(x, y(x), .5, 0));
    back.reverse.assign(back.poses.size(), true);
    EXPECT_TRUE(planner.pathStillCertified(back, 0)) << wall << " " << planner.lastRefusal();
    // Its body never in those poses (tilt unmeasured), the way is checked
    // in full, and refused.
    LocalPlanner unmeasured(t.s.map, t.s.layer, t.s.cache, t.s.planning, t.s.robot);
    for (double x = -3; x <= 3 + 1e-9; x += 0.05) unmeasured.recordPose({x, y(x), .5, 0});
    EXPECT_FALSE(unmeasured.pathStillCertified(back, 0)) << wall;
  }
}

TEST(LocalPlanner, APitOpenedOnItsTrackIsRefused) {
  TrackScene t;
  t.judge();
  LocalPlanner planner(t.s.map, t.s.layer, t.s.cache, t.s.planning, t.s.robot);
  t.drive(planner, 0);
  ASSERT_TRUE(planner.pathStillCertified(alongXAt(0, -2, 2), 0)) << planner.lastRefusal();
  ASSERT_TRUE(planner.pathStillCertified(alongXAt(0, 2, -2, true), 0)) << planner.lastRefusal();
  // A pit has opened under the track's middle since, its floor 1 m down.
  t.s.map.pit = Eigen::AlignedBox2d(Eigen::Vector2d(-0.2, -0.2), Eigen::Vector2d(0.2, 0.2));
  t.s.layer.withdraw(MapChange{2, {Eigen::AlignedBox3d(Eigen::Vector3d(-1, -1, -2),
                                                       Eigen::Vector3d(1, 1, 2))}, false});
  t.s.cache.flushAll();
  t.s.layer.recheck(std::chrono::steady_clock::now() + std::chrono::seconds(20));
  ASSERT_TRUE(t.s.layer.driven({0, 0}));
  EXPECT_FALSE(planner.pathStillCertified(alongXAt(0, -2, 2), 0));
  EXPECT_STREQ(planner.lastRefusal(), "footprint_on_refused_terrain");
  EXPECT_FALSE(planner.pathStillCertified(alongXAt(0, 2, -2, true), 0));
}

TEST(LocalPlanner, APoseItDroveTiltedPastTheLimitIsCheckedInFull) {
  // A 0.18 m kerb under its body's edge: tilted 0.2 rad over it, the pose
  // is one it has been in; tilted 0.4 rad (the limit 0.35), or unmeasured,
  // it is not.
  for (const double tilt : {0.2, 0.4, std::nan("")}) {
    TrackScene t;
    t.s.map.solids.emplace_back(Eigen::Vector3d(-4, 0.1, -0.1), Eigen::Vector3d(4, 1.0, 0.18));
    t.judge();
    const Eigen::Vector2d body = t.s.robot.getPlanningSize().head<2>();
    ASSERT_TRUE(t.s.layer.refusedUnder({0, 0}, 0, body));
    LocalPlanner planner(t.s.map, t.s.layer, t.s.cache, t.s.planning, t.s.robot);
    t.drive(planner, tilt);
    EXPECT_EQ(planner.pathStillCertified(alongXAt(0, -2, 2), 0), tilt < 0.35)
        << tilt << " " << planner.lastRefusal();
  }
}

// Its tilt retreat left a Bunker 0.5 m from where it tripped, in the no-go
// zone (2.2 m reach) round it: every root edge ended inside the zone, and
// it stood there to the end (SubT, 2026-11-05). It leaves outward.
TEST(LocalPlanner, LeavesANoGoZoneItStandsIn) {
  mgg_test::LocalScene s;
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  auto in = s.inputs();
  in.speed_mps = 0;
  const Eigen::Vector2d centre(-0.5, 0);
  in.no_go_zones.set({centre}, 2.2);
  ASSERT_TRUE(in.no_go_zones.inside(in.pose.head<3>()));
  const auto out = planner.plan(in, {});
  ASSERT_TRUE(out.path) << out.reason << " / " << out.blocked_cause;
  EXPECT_TRUE(planner.pathStillCertified(*out.path, 0)) << planner.lastRefusal();
  double from_centre = 0;
  for (const auto& pose : out.path->poses) {
    const double d = (pose.head<2>() - centre).norm();
    EXPECT_GE(d, from_centre - 1e-6) << pose.transpose();
    from_centre = std::max(from_centre, d);
  }
  EXPECT_GT(from_centre, 2.2);
}

// Where it cannot turn, a robot standing in a zone leaves it the way it
// came. Its way back was refused for the zone's whole life in SubT
// (2026-11-14): a keep-away spot's 300 s where the robot, reported not to
// move, had settled or crept past the reported spot (three robots), and a
// tilt zone's 600 s with the robot 0.15 m from the centre (integ2 robot_1,
// 165 to 718 s).
TEST(LocalPlanner, BacksOutOfAZoneItStandsInTheWayItCame) {
  struct Zone { Eigen::Vector2d centre; double reach; bool reported; const char* what; };
  for (const Zone& zone :
       {Zone{{3.95, 0}, 0.6, true, "a spot's centre a hair behind the robot on its track"},
        Zone{{3.6, 0}, 0.6, true, "a spot the robot has crept 0.4 m past"},
        Zone{{4.15, 0}, 4.0, false, "the first refuge on its track within the reach"}}) {
    mgg_test::LocalScene s;
    s.map.narrow = true;  // A 0.8 m corridor from x = 0.7 on.
    LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
    for (double x = 0; x <= 4.0001; x += 0.05) planner.recordPose({x, 0, .5, 0});
    auto in = s.inputs();
    in.pose = {4, 0, .5, 0};
    in.speed_mps = 0;
    in.target = Eigen::Vector3d(-3, 0, .5);
    in.no_go_zones.set({zone.centre}, zone.reach);
    ASSERT_TRUE(in.no_go_zones.inside(in.pose.head<3>()));
    ASSERT_FALSE(roomToTurn(s.map, s.robot, s.planning, in.pose));
    if (zone.reported) planner.noteBlocked(in.pose);
    const auto back = planner.plan(in, {});
    ASSERT_TRUE(back.path) << zone.what << ": " << back.reason << " / "
                           << back.blocked_cause << " / " << back.reverse_attempt;
    EXPECT_TRUE(back.path->reverse.front()) << zone.what;
    EXPECT_LT(back.path->poses.back().x(), 4 - s.robot.size.x()) << zone.what;
    EXPECT_GT((back.path->poses.back().head<2>() - zone.centre).norm(),
              (in.pose.head<2>() - zone.centre).norm()) << zone.what;
  }
}

// The SubT start gate: a strip of ground the robot never saw, beside it and
// out of the camera's view, closed the only way on (2026-10-23).
TEST(LocalPlanner, TurnsToLookAtUnseenGroundThatBlocksIt) {
  mgg_test::LocalScene s;
  s.planning.v_max = 1.5;  // the Bunker's: a 1.2 m commitment at rest
  // A corridor: nearer unseen ground behind its walls is out of sight.
  s.map.solids.emplace_back(Eigen::Vector3d(-8, -8, -.5), Eigen::Vector3d(8, -.81, 2));
  s.map.solids.emplace_back(Eigen::Vector3d(-8, .81, -.5), Eigen::Vector3d(8, 8, 2));
  // Seen past only through a cell at the wall, too narrow for the body.
  s.map.unseen_volumes.emplace_back(Eigen::Vector3d(1.3, -8, -0.5),
                                    Eigen::Vector3d(1.7, .6, 0.6));
  s.layer.reset({0, 0, 0.5}, 0);
  s.layer.recheck(std::chrono::steady_clock::now() + std::chrono::seconds(20));
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  auto in = s.inputs();
  in.speed_mps = 0;
  in.target = Eigen::Vector3d(5, 0, .5);
  in.pose[3] = -M_PI / 2;
  const auto look = planner.plan(in, {});
  ASSERT_TRUE(look.path) << look.reason;
  ASSERT_EQ(look.path->poses.size(), 2u);
  EXPECT_EQ(look.path->poses[0].head<3>(), look.path->poses[1].head<3>());
  EXPECT_NEAR(look.path->poses[1][3], 0, 0.3);
  EXPECT_FALSE(look.path->reaches_goal);
  auto turning = in;  // Part way round, the turn goes on.
  turning.executing_path = *look.path;
  turning.pose[3] = -0.8;
  EXPECT_FALSE(planner.plan(turning, {}).path);
  in.pose[3] = 0;  // Facing it, it has looked.
  const auto looked = planner.plan(in, {});
  EXPECT_FALSE(looked.path) << looked.reason;
  EXPECT_EQ(looked.blocked_cause, "terminal");
}

// A fleet Bunker stood 17.7 minutes beside the wall of a 1.7 m SubT passage
// that ran along its map's y axis, every edge out of its pose and its way
// back refused (2026-11-14): the driven-ground check swept its body as a
// map-aligned box, lengthwise across the passage. The same passage along
// the map's x axis it backed out of.
TEST(LocalPlanner, BacksOutBesideAWallWhicheverWayTheMapIsTurned) {
  for (bool along_y : {false, true}) {
    mgg_test::LocalScene s;
    s.planning.max_footprint_tilt = 0.35;  // the fleet's: poses it has been in count
    s.planning.departure_reverse_allowed = true;
    const double heading = along_y ? M_PI / 2 : 0;
    // (along, across) the passage, in the map.
    const auto at = [&](double along, double across) {
      return along_y ? Eigen::Vector2d(-across, along) : Eigen::Vector2d(along, across);
    };
    // 1.2 m between its walls.
    for (double side : {-1.0, 1.0}) {
      const Eigen::Vector2d p = at(-8, side * 0.6), q = at(8, side * 8);
      s.map.solids.emplace_back(Eigen::Vector3d(p.cwiseMin(q).x(), p.cwiseMin(q).y(), -.5),
                                Eigen::Vector3d(p.cwiseMax(q).x(), p.cwiseMax(q).y(), 2));
    }
    s.layer.reset({0, 0, 0.5}, 0);
    s.layer.recheck(std::chrono::steady_clock::now() + std::chrono::seconds(20));
    LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
    // It drove in drifting to one side, until its outline reached a wall cell.
    constexpr double kOff = 0.41;
    for (double along = -3; along <= 1e-9; along += 0.05) {
      const Eigen::Vector2d p = at(along, kOff * std::clamp((along + 2) / 1.5, 0.0, 1.0));
      planner.recordPose({p.x(), p.y(), .5, heading}, 0);
      s.layer.markDriven({p.x(), p.y(), .5}, heading, s.robot.getPlanningSize().head<2>());
    }
    auto in = s.inputs();
    in.pose = {at(0, kOff).x(), at(0, kOff).y(), .5, heading};
    in.speed_mps = 0;
    // Its goal lies back the way it came.
    in.target = Eigen::Vector3d(at(-3, 0).x(), at(-3, 0).y(), .5);
    ASSERT_FALSE(roomToTurn(s.map, s.robot, s.planning, in.pose));
    const auto result = planner.plan(in, {});
    ASSERT_TRUE(result.path) << (along_y ? "along y: " : "along x: ") << result.blocked_cause
                             << " / " << result.reverse_attempt;
    EXPECT_TRUE(result.path->reverse.front());
    const Eigen::Vector2d end = result.path->poses.back().head<2>();
    EXPECT_LT(along_y ? end.y() : end.x(), -s.robot.size.x());
  }
}

// Walled in on every side with no track to back along, the robot is boxed
// in, whatever it was looking for: reported as nothing left to gain, the
// fleet took a stuck robot for finished ground (2026-11-14).
TEST(LocalPlanner, NoEdgeOutOfItsPoseIsBoxedInNotNothingToGain) {
  mgg_test::LocalScene s;
  s.planning.departure_reverse_allowed = true;
  // Walls in the map cells next to the 1 x 0.4 m body, all round.
  s.map.solids.emplace_back(Eigen::Vector3d(-8, -8, -.5), Eigen::Vector3d(8, -.3, 2));
  s.map.solids.emplace_back(Eigen::Vector3d(-8, .3, -.5), Eigen::Vector3d(8, 8, 2));
  s.map.solids.emplace_back(Eigen::Vector3d(-8, -8, -.5), Eigen::Vector3d(-.6, 8, 2));
  s.map.solids.emplace_back(Eigen::Vector3d(.6, -8, -.5), Eigen::Vector3d(8, 8, 2));
  s.layer.reset({0, 0, 0.5}, 0);
  s.layer.recheck(std::chrono::steady_clock::now() + std::chrono::seconds(20));
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  auto in = s.inputs();
  in.speed_mps = 0;
  const auto to_target = planner.plan(in, {});
  EXPECT_FALSE(to_target.path);
  EXPECT_EQ(to_target.profile.root_edges.admitted, 0);
  EXPECT_EQ(to_target.blocked_cause, "boxed_in");
  EXPECT_FALSE(to_target.terminal_failure);
  in.target.reset();
  in.explore = true;
  const auto exploring = planner.plan(in, {});
  EXPECT_FALSE(exploring.path);
  EXPECT_EQ(exploring.blocked_cause, "boxed_in");
  EXPECT_EQ(exploring.reverse_attempt, "");
}

// Backing out is the way to somewhere the robot cannot turn to. With no
// room to turn and nowhere to go, it backed out all the same, saw its goal
// or the same gain again from the refuge and drove back in: 270 of 301
// back-outs in 32 SubT runs had no candidate behind them, and a Bunker sent
// to a point it could not reach made 35 laps in 172 s (2026-11-14).
TEST(LocalPlanner, WithNowhereToGoItStandsInsteadOfBackingOut) {
  mgg_test::LocalScene s;
  s.planning.departure_reverse_allowed = true;
  s.map.narrow = true;  // A 0.8 m corridor from x = 0.7 on,
  // closed a map cell ahead of the robot's nose.
  s.map.solids.emplace_back(Eigen::Vector3d(4.7, -1, -.5), Eigen::Vector3d(5.1, 1, 2));
  s.layer.reset({0, 0, 0.5}, 0);
  s.layer.recheck(std::chrono::steady_clock::now() + std::chrono::seconds(20));
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  for (double x = 0; x <= 4.0001; x += 0.05) {
    planner.recordPose({x, 0, .5, 0});
    s.layer.markDriven({x, 0, .5}, 0, s.robot.getPlanningSize().head<2>());
  }
  auto in = s.inputs();
  in.pose = {4, 0, .5, 0};
  in.speed_mps = 0;
  ASSERT_FALSE(roomToTurn(s.map, s.robot, s.planning, in.pose));
  // Its goal lies past the end: as near as it gets, it waits there. The
  // cells a few cm nearer the goal that a step back reaches are nowhere to go.
  in.target = Eigen::Vector3d(7, 0, .5);
  const auto short_of_goal = planner.plan(in, {});
  EXPECT_FALSE(short_of_goal.path) << "backed out to "
                                   << short_of_goal.path->poses.back().transpose();
  EXPECT_EQ(short_of_goal.reverse_attempt, "");
  // Exploring, with every place robots have been: nothing to gain, and it
  // says so where it stands.
  in.target.reset();
  in.explore = true;
  for (double x = -12; x <= 12; x += 1)
    for (double y = -12; y <= 12; y += 1) in.visited.push_back({x, y, .5});
  const auto done = planner.plan(in, {});
  EXPECT_FALSE(done.path);
  EXPECT_EQ(done.blocked_cause, "no_gain");
  EXPECT_EQ(done.reverse_attempt, "");
  // A goal behind it is somewhere to go: it backs out to turn.
  in.explore = false;
  in.target = Eigen::Vector3d(-3, 0, .5);
  const auto behind = planner.plan(in, {});
  ASSERT_TRUE(behind.path) << behind.blocked_cause << " / " << behind.reverse_attempt;
  EXPECT_TRUE(behind.path->reverse.front());
}

// A route costs every turn it asks of the robot as travel (0.6 rad/s at
// cruise speed), its first from the robot's heading. Routes of length only
// zigzagged over the lattice: toward a goal 7 m ahead, a robot at rest was
// sent turning 200 to 300 degrees on average (up to 531), where the
// controller turns on the spot to a path more than 15 degrees off; in a
// SubT fleet run 16 % of robot time went to turning on the spot
// (fleet6-integ7-r2).
TEST(LocalPlanner, TowardAGoalAheadTheRouteTurnsLessThanHalfARound) {
  mgg_test::LocalScene s;
  s.planning.v_max = 1.5;
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  for (const double off_deg : {0.0, 30.0})
    for (double heading_deg = -40; heading_deg <= 40.01; heading_deg += 10)
      for (double x = 0; x < 0.39; x += 0.2)
        for (double y = 0; y < 0.39; y += 0.2) {
          const double heading = heading_deg * M_PI / 180;
          const double aim = heading + off_deg * M_PI / 180;
          planner.reset();
          for (double back = 3; back >= -1e-9; back -= 0.05)
            planner.recordPose({x - back * std::cos(heading), y - back * std::sin(heading), .5,
                                heading});
          auto in = s.inputs();
          in.pose = {x, y, .5, heading};
          in.speed_mps = 0;
          in.target = Eigen::Vector3d(x + 7 * std::cos(aim), y + 7 * std::sin(aim), .5);
          const auto result = planner.plan(in, {});
          ASSERT_TRUE(result.path) << result.reason;
          // Every turn of the path, the first from where the robot faces.
          double facing = heading, turned = 0;
          for (size_t i = 1; i < result.path->poses.size(); ++i) {
            const Eigen::Vector2d step =
                (result.path->poses[i] - result.path->poses[i - 1]).head<2>();
            if (step.norm() < 1e-6) continue;
            const double along = std::atan2(step.y(), step.x());
            turned += std::abs(std::remainder(along - facing, 2 * M_PI));
            facing = along;
          }
          EXPECT_LT(turned, M_PI) << "goal " << off_deg << " deg off, heading " << heading_deg
                                  << " deg from (" << x << ", " << y << ")";
        }
}

namespace {
/// Total heading change along a path's driven segments, radians.
double turning(const std::vector<StateVec>& poses) {
  double total = 0, last = 0;
  bool first = true;
  for (std::size_t i = 1; i < poses.size(); ++i) {
    const Eigen::Vector2d d = (poses[i] - poses[i - 1]).head<2>();
    if (d.norm() < 1e-9) continue;
    const double heading = std::atan2(d.y(), d.x());
    if (!first) total += std::abs(std::remainder(heading - last, 2 * M_PI));
    first = false;
    last = heading;
  }
  return total;
}
}  // namespace

// Across open floor to a target 22.6 degrees off the lattice's headings, the
// published path is the straight line, not the eight-neighbour staircase
// (0 and 45 degree steps) the lattice routes it along.
TEST(LocalPlanner, PublishesTheStraightenedLatticeRoute) {
  mgg_test::LocalScene s;
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  auto in = s.inputs();
  in.target = Eigen::Vector3d(6, 2.5, .5);
  in.pose[3] = std::atan2(2.5, 6);
  const auto result = planner.plan(in, {});
  ASSERT_TRUE(result.path) << result.reason;
  EXPECT_LT(turning(result.path->poses), 0.2);
  EXPECT_TRUE(planner.pathStillCertified(*result.path, 0));
}

TEST(LocalPlanner, NarrowCorridorBesideDropPassesWithTighterMargin) {
  mgg_test::LocalScene s;
  s.robot.size = {1.023, 0.778, 0.4};
  s.robot.size_extension = {0.05, 0.05, 0.05};
  // A 1.7 m corridor (y in [-0.85, +0.85]) with a drop along the +y side
  // (y >= 0.85) and a wall along the -y side (y <= -0.85): planning half-width
  // 0.414 m + 0.30 m drop margin = 0.714 m < 0.85 m, so straight travel fits.
  s.map.hole = Eigen::AlignedBox2d(Eigen::Vector2d(1.0, 0.85), Eigen::Vector2d(8.0, 4.0));
  s.map.solids.emplace_back(Eigen::Vector3d(1.0, -3.0, -0.1), Eigen::Vector3d(8.0, -0.85, 2.0));
  s.layer.reset({0, 0, 0.5}, 0);
  s.layer.recheck(std::chrono::steady_clock::now() + std::chrono::seconds(20));
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  auto in = s.inputs();
  in.target = Eigen::Vector3d(5.0, 0.0, 0.5);
  const auto result = planner.plan(in, {});
  ASSERT_TRUE(result.path) << result.reason << " / " << result.blocked_cause;
  EXPECT_TRUE(planner.pathStillCertified(*result.path, 0)) << planner.lastRefusal();
}

TEST(LocalPlanner, LatticeNudgesAroundDropAlongCorridor) {
  mgg_test::LocalScene s;
  s.robot.size = {1.023, 0.778, 0.4};
  s.robot.size_extension = {0.05, 0.05, 0.05};
  // Drop along y >= 0.65 (within 0.414 + 0.30 = 0.714 m of the y = 0 grid line)
  // while open floor extends to y = -2.0: the lattice must nudge laterally
  // instead of proposing a y = 0 path that fails footprint_on_refused_terrain.
  s.map.hole = Eigen::AlignedBox2d(Eigen::Vector2d(1.5, 0.65), Eigen::Vector2d(6.0, 4.0));
  s.layer.reset({0, 0, 0.5}, 0);
  s.layer.recheck(std::chrono::steady_clock::now() + std::chrono::seconds(20));
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  auto in = s.inputs();
  in.target = Eigen::Vector3d(5.0, -0.5, 0.5);
  const auto result = planner.plan(in, {});
  ASSERT_TRUE(result.path) << result.reason << " / " << result.blocked_cause;
  EXPECT_TRUE(planner.pathStillCertified(*result.path, 0)) << planner.lastRefusal();
}

TEST(LocalPlanner, OffsetBodyDoesNotDoubleShiftProjectedEdgeAdmissibility) {
  mgg_test::LocalScene s;
  s.robot.size = {0.70, 0.62, 0.25};
  s.robot.size_extension = {0.0, 0.0, 0.05};
  s.robot.center_offset = {-0.12, 0.0, 0.0};
  // A refused wall/step right behind the robot's rear edge: at pose x = 0, the
  // true body center is at x = -0.12 (rear edge -0.47), which clears x <= -0.52.
  // Double-applying center_offset would shift the check to x = -0.24 (rear edge
  // -0.59) and falsely refuse the forward root edge.
  s.map.solids.emplace_back(Eigen::Vector3d(-1.5, -1.0, -0.1),
                            Eigen::Vector3d(-0.62, 1.0, 2.0));
  s.layer.reset({0, 0, 0.5}, 0);
  s.layer.recheck(std::chrono::steady_clock::now() + std::chrono::seconds(20));
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  auto in = s.inputs();
  in.speed_mps = 0;
  in.target = Eigen::Vector3d(3.0, 0.0, 0.5);
  const auto result = planner.plan(in, {});
  ASSERT_TRUE(result.path) << result.reason << " / " << result.blocked_cause;
  EXPECT_GT(result.path->poses.back().x(), 0.5);
  EXPECT_TRUE(planner.pathStillCertified(*result.path, 0)) << planner.lastRefusal();
}

TEST(LocalPlanner, RobotWithinDropMarginBesideCorridorDrivesForward) {
  mgg_test::LocalScene s;
  s.robot.size = {0.70, 0.62, 0.25};
  s.robot.size_extension = {0.0, 0.0, 0.05};
  s.robot.center_offset = {-0.12, 0.0, 0.0};
  // Drop along y >= 0.65 starting beside the robot (x >= -0.2), so a refused
  // drop column sits within half_y (0.31) + kDropMarginM (0.30) + half_res
  // (0.10) = 0.71 m of start, while a wall bounds y <= -0.60 (1.25 m corridor).
  // The drop-margin shrink loop must shrink margin to the clearance the robot
  // actually has instead of trapping it from moving straight ahead.
  s.map.hole = Eigen::AlignedBox2d(Eigen::Vector2d(-0.2, 0.65),
                                   Eigen::Vector2d(6.0, 4.0));
  s.map.solids.emplace_back(Eigen::Vector3d(-1.0, -3.0, -0.1),
                            Eigen::Vector3d(6.0, -0.60, 2.0));
  s.layer.reset({0, 0, 0.5}, 0);
  s.layer.recheck(std::chrono::steady_clock::now() + std::chrono::seconds(20));
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  auto in = s.inputs();
  in.speed_mps = 0;
  in.target = Eigen::Vector3d(3.0, 0.0, 0.5);
  const auto result = planner.plan(in, {});
  ASSERT_TRUE(result.path) << result.reason << " / " << result.blocked_cause;
  EXPECT_GT(result.path->poses.back().x(), 0.5);
  EXPECT_TRUE(planner.pathStillCertified(*result.path, 0)) << planner.lastRefusal();
}

TEST(LocalPlanner, BunkerPassesNarrowDoorwayAt10cmResolution) {
  std::map<std::pair<std::int64_t, std::int64_t>, double> tops;
  for (int x = -80; x <= 80; ++x)
    for (int y = -80; y <= 80; ++y) tops[{x, y}] = 0.0;
  mgg_test::LocalScene s(std::move(tops), 0.10);
  s.robot.size = {0.68, 0.60, 0.25};
  s.robot.size_extension = {0.06, 0.06, 0.05};
  s.robot.center_offset = {-0.12, 0.0, 0.0};
  // 0.90 m wide doorway at x in [1.0, 1.3], open for y in (-0.45, +0.45).
  s.map.solids.emplace_back(Eigen::Vector3d(1.0, 0.45, -0.1),
                            Eigen::Vector3d(1.3, 4.0, 2.0));
  s.map.solids.emplace_back(Eigen::Vector3d(1.0, -4.0, -0.1),
                            Eigen::Vector3d(1.3, -0.45, 2.0));
  s.layer.reset({0, 0, 0.5}, 0);
  s.layer.recheck(std::chrono::steady_clock::now() + std::chrono::seconds(20));
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  auto in = s.inputs();
  in.speed_mps = 0;
  in.target = Eigen::Vector3d(3.0, 0.0, 0.5);
  const auto result = planner.plan(in, {});
  ASSERT_TRUE(result.path) << result.reason << " / " << result.blocked_cause;
  EXPECT_TRUE(std::none_of(result.path->reverse.begin(),
                           result.path->reverse.end(),
                           [](bool r) { return r; }));
  EXPECT_GT(result.path->poses.back().x(), 1.3);
  EXPECT_TRUE(planner.pathStillCertified(*result.path, 0)) << planner.lastRefusal();
}

TEST(LocalPlanner, NinetyDegreeTurnInCorridorCornerTurnsOnSpotWithoutBackingOut) {
  std::map<std::pair<std::int64_t, std::int64_t>, double> tops;
  for (int x = -80; x <= 80; ++x)
    for (int y = -80; y <= 80; ++y) tops[{x, y}] = 0.0;
  mgg_test::LocalScene s(std::move(tops), 0.10);
  s.robot.size = {0.68, 0.60, 0.25};
  s.robot.size_extension = {0.0, 0.0, 0.05};
  s.robot.center_offset = {-0.12, 0.0, 0.0};
  // Robot faces +x at (0, 0, yaw=0), goal is 90 degrees to the right (-y).
  // A wall just ahead (x >= 0.42) and a wall on the left (y >= 0.48) make
  // full 360-degree roomToTurn fail (turningRadius 0.453 m from center (-0.12,0)
  // reaches y = +0.453 + voxel margin), while the 90-degree clockwise swept arc
  // from yaw=0 to yaw=-pi/2 stays completely clear.
  s.map.solids.emplace_back(Eigen::Vector3d(0.42, -4.0, -0.1),
                            Eigen::Vector3d(2.0, 4.0, 2.0));
  s.map.solids.emplace_back(Eigen::Vector3d(-4.0, 0.48, -0.1),
                            Eigen::Vector3d(2.0, 4.0, 2.0));
  s.layer.reset({0, 0, 0.5}, 0);
  s.layer.recheck(std::chrono::steady_clock::now() + std::chrono::seconds(20));
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  auto in = s.inputs();
  in.pose = {0.0, 0.0, 0.5, 0.0};
  in.speed_mps = 0;
  in.target = Eigen::Vector3d(0.0, -3.0, 0.5);
  const auto result = planner.plan(in, {});
  ASSERT_TRUE(result.path) << result.reason << " / " << result.blocked_cause;
  EXPECT_TRUE(std::none_of(result.path->reverse.begin(),
                           result.path->reverse.end(),
                           [](bool r) { return r; }));
  EXPECT_TRUE(planner.pathStillCertified(*result.path, 0)) << planner.lastRefusal();
}

TEST(LocalPlanner, HangingRootAt10cmResolutionExitsStandingDiskWithinBudget) {
  std::map<std::pair<std::int64_t, std::int64_t>, double> tops;
  for (int x = -80; x <= 80; ++x)
    for (int y = -80; y <= 80; ++y) tops[{x, y}] = 0.0;
  mgg_test::LocalScene s(std::move(tops), 0.10);
  s.robot.size = {0.68, 0.60, 0.25};
  s.robot.size_extension = {0.0, 0.0, 0.05};
  s.robot.center_offset = {-0.12, 0.0, 0.0};
  // 1.10 m corridor along x with a 1.6 m standing-start disk at the origin.
  s.map.solids.emplace_back(Eigen::Vector3d(-2.0, 0.55, -0.1),
                            Eigen::Vector3d(6.0, 4.0, 2.0));
  s.map.solids.emplace_back(Eigen::Vector3d(-2.0, -4.0, -0.1),
                            Eigen::Vector3d(6.0, -0.55, 2.0));
  s.layer.reset({0, 0, 0.5}, 0);
  s.layer.recheck(std::chrono::steady_clock::now() + std::chrono::seconds(20));
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  planner.setStandingStart(StandingStart{Eigen::Vector2d::Zero(), 1.6});
  auto in = s.inputs();
  in.pose = {0.0, 0.0, 0.5, 0.0};
  in.speed_mps = 0.0;
  in.target = Eigen::Vector3d(4.0, 0.0, 0.5);
  const auto result = planner.plan(in, MapChange{1, {}, true});
  ASSERT_TRUE(result.path) << result.reason << " / " << result.blocked_cause;
  EXPECT_TRUE(std::none_of(result.path->reverse.begin(),
                           result.path->reverse.end(),
                           [](bool r) { return r; }));
  EXPECT_GT(result.path->poses.back().x(), 1.6);
  EXPECT_TRUE(planner.pathStillCertified(*result.path, 0)) << planner.lastRefusal();
}

TEST(LocalPlanner, LowObstacleAbove12cmIsRefusedAt10cmResolution) {
  std::map<std::pair<std::int64_t, std::int64_t>, double> tops;
  for (int x = -80; x <= 80; ++x)
    for (int y = -80; y <= 80; ++y)
      tops[{x, y}] = (x >= 12 && x <= 15 && y >= -5 && y <= 5) ? 0.18 : 0.0;
  mgg_test::LocalScene s(std::move(tops), 0.10);
  s.planning.max_step_height = 0.12;
  s.robot.size = {0.68, 0.60, 0.25};
  s.robot.size_extension = {0.04, 0.04, 0.05};
  s.robot.center_offset = {-0.12, 0.0, 0.0};
  // GroundLayer stores planning_ by value: construct with the local 0.12 m
  // max_step_height (matching local_map.max_step_height at 0.10 m resolution).
  GroundLayer layer(s.map, s.planning, s.robot);
  layer.reset({0, 0, 0.5}, 0);
  layer.recheck(std::chrono::steady_clock::now() + std::chrono::seconds(20));
  const auto v = layer.verdict({1.35, 0.0});
  EXPECT_TRUE(v == GroundVerdict::kRefusedOverhang ||
              v == GroundVerdict::kRefusedStepGrade)
      << "expected refused verdict for 0.18 m obstacle at 0.10 m resolution";
}

TEST(LocalPlanner, PreBudgetPivotAlignsIntoTightCorridor) {
  std::map<std::pair<std::int64_t, std::int64_t>, double> tops;
  for (int x = -80; x <= 80; ++x)
    for (int y = -80; y <= 80; ++y) tops[{x, y}] = 0.0;
  mgg_test::LocalScene s(std::move(tops), 0.10);
  s.robot.size = {0.68, 0.60, 0.25};
  s.robot.size_extension = {0.06, 0.06, 0.05};
  s.robot.center_offset = {-0.12, 0.0, 0.0};
  // Corridor opens along +x (y in [-0.55, 0.55]) ahead of x = 0.6 while robot
  // starts at (0, 0) facing yaw = +1.57 (90 deg misaligned), matching the 20:33
  // operator pivot-then-drive scenario.
  s.map.solids.emplace_back(Eigen::Vector3d(-1.0, 0.65, -0.1),
                            Eigen::Vector3d(4.0, 4.0, 2.0));
  s.map.solids.emplace_back(Eigen::Vector3d(-1.0, -4.0, -0.1),
                            Eigen::Vector3d(4.0, -0.65, 2.0));
  s.layer.reset({0, 0, 0.5}, 0);
  s.layer.recheck(std::chrono::steady_clock::now() + std::chrono::seconds(20));
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  auto in = s.inputs();
  in.pose = {0.0, 0.12, 0.5, 1.57};
  in.speed_mps = 0.0;
  in.target = Eigen::Vector3d(3.0, 0.0, 0.5);
  const auto result = planner.plan(in, {});
  ASSERT_TRUE(result.path) << result.reason << " / " << result.blocked_cause;
  EXPECT_TRUE(planner.pathStillCertified(*result.path, 0)) << planner.lastRefusal();
  // Either aligns in place toward +x or directly certifies a path into the +x corridor.
  const bool pivoted =
      result.path->poses.size() == 2u &&
      (result.path->poses[1].head<2>() - result.path->poses[0].head<2>()).norm() < 1e-6 &&
      std::abs(std::remainder(result.path->poses.back()[3] - 0.0, 2 * M_PI)) <= 0.25;
  const bool drove_into_corridor = result.path->poses.back().x() > 1.0;
  EXPECT_TRUE(pivoted || drove_into_corridor);
}

TEST(LocalPlanner, CounterexampleTooNarrowDoorwayIsRefused) {
  std::map<std::pair<std::int64_t, std::int64_t>, double> tops;
  for (int x = -80; x <= 80; ++x)
    for (int y = -80; y <= 80; ++y) tops[{x, y}] = 0.0;
  mgg_test::LocalScene s(std::move(tops), 0.10);
  s.robot.size = {0.68, 0.60, 0.25};
  s.robot.size_extension = {0.06, 0.06, 0.05};
  s.robot.center_offset = {-0.12, 0.0, 0.0};
  // Full wall across x in [1.0, 1.3] with only a 0.64 m gap (smaller than 0.66 m
  // planning width): must NEVER certify a path crossing x = 1.15.
  s.map.solids.emplace_back(Eigen::Vector3d(1.0, 0.32, -0.1),
                            Eigen::Vector3d(1.3, 8.0, 2.0));
  s.map.solids.emplace_back(Eigen::Vector3d(1.0, -8.0, -0.1),
                            Eigen::Vector3d(1.3, -0.32, 2.0));
  s.layer.reset({0, 0, 0.5}, 0);
  s.layer.recheck(std::chrono::steady_clock::now() + std::chrono::seconds(20));
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  auto in = s.inputs();
  in.speed_mps = 0.0;
  in.target = Eigen::Vector3d(3.0, 0.0, 0.5);
  const auto result = planner.plan(in, {});
  if (result.path) {
    EXPECT_LT(result.path->poses.back().x(), 1.0);
  }
}

TEST(LocalPlanner, CounterexamplePitBesideDoorwayIsRefused) {
  std::map<std::pair<std::int64_t, std::int64_t>, double> tops;
  for (int x = -80; x <= 80; ++x)
    for (int y = -80; y <= 80; ++y) tops[{x, y}] = 0.0;
  mgg_test::LocalScene s(std::move(tops), 0.10);
  s.robot.size = {0.68, 0.60, 0.25};
  s.robot.size_extension = {0.06, 0.06, 0.05};
  s.robot.center_offset = {-0.12, 0.0, 0.0};
  // Doorway opens directly onto a full-width pit/drop beyond x = 1.4:
  // robot must NEVER certify a path into the pit (x >= 1.4).
  s.map.hole = Eigen::AlignedBox2d(Eigen::Vector2d(1.4, -4.0),
                                   Eigen::Vector2d(6.0, 4.0));
  s.map.solids.emplace_back(Eigen::Vector3d(1.0, 0.45, -0.1),
                            Eigen::Vector3d(1.3, 8.0, 2.0));
  s.map.solids.emplace_back(Eigen::Vector3d(1.0, -8.0, -0.1),
                            Eigen::Vector3d(1.3, -0.45, 2.0));
  s.layer.reset({0, 0, 0.5}, 0);
  s.layer.recheck(std::chrono::steady_clock::now() + std::chrono::seconds(20));
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  auto in = s.inputs();
  in.speed_mps = 0.0;
  in.target = Eigen::Vector3d(3.0, 0.0, 0.5);
  const auto result = planner.plan(in, {});
  if (result.path) {
    for (const auto& p : result.path->poses) {
      EXPECT_LT(p.x(), 1.4);
    }
  }
}

TEST(LocalPlanner, DeskOverhangDoesNotBleedStepGradeOntoAdjacentFloor) {
  std::map<std::pair<std::int64_t, std::int64_t>, double> tops;
  for (int x = -80; x <= 80; ++x)
    for (int y = -80; y <= 80; ++y) tops[{x, y}] = 0.0;
  mgg_test::LocalScene s(std::move(tops), 0.10);
  s.planning.max_ground_height = 0.63;
  s.planning.max_step_height = 0.12;
  s.robot.size = {0.68, 0.60, 0.25};
  s.robot.size_extension = {0.06, 0.06, 0.05};
  // Desk top overhanging at z in [0.65, 0.75] for y >= 0.60:
  // desk cell itself must be refused (overhang), while adjacent flat floor at
  // y = 0.45 must remain kAdmitted (not poisoned with kRefusedStepGrade).
  s.map.solids.emplace_back(Eigen::Vector3d(-1.0, 0.60, 0.65),
                            Eigen::Vector3d(3.0, 2.0, 0.75));
  GroundLayer layer(s.map, s.planning, s.robot);
  layer.reset({0, 0, 0.63}, 0);
  layer.recheck(std::chrono::steady_clock::now() + std::chrono::seconds(20));
  EXPECT_EQ(layer.verdict({1.0, 0.75}), GroundVerdict::kRefusedOverhang);
  EXPECT_EQ(layer.verdict({1.0, 0.45}), GroundVerdict::kAdmitted);
}

TEST(LocalPlanner, UnknownTargetBehindWallDetoursToGoalBiasedFrontier) {
  // Observed floor on x <= 0.8 and y in [-3.5, 2.0]; solid wall ahead at x in
  // [0.5, 0.9] blocks straight-line descent toward an unknown target at (12, 0),
  // while y >= 2.0 is unobserved frontier space. The planner must detour to the
  // goal-biased frontier instead of stalling.
  mgg_test::LocalScene s;
  s.map.solids.emplace_back(Eigen::Vector3d(1.2, -5.0, -0.1),
                            Eigen::Vector3d(1.6, 5.0, 2.0));
  s.map.hole = Eigen::AlignedBox2d(Eigen::Vector2d(-8.0, 2.0),
                                   Eigen::Vector2d(8.0, 8.0));
  s.map.hole_seen_to = 0.5;
  s.layer.reset({0.0, 0.0, 0.5}, 0.0);
  s.layer.recheck(std::chrono::steady_clock::now() + std::chrono::seconds(20));
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  auto in = s.inputs();
  in.pose = StateVec(0.0, 0.0, 0.5, 0.0);
  in.speed_mps = 0.0;
  in.target = Eigen::Vector3d(12.0, 0.0, 0.5);
  const auto result = planner.plan(in, {});
  ASSERT_TRUE(result.path) << result.reason;
  EXPECT_EQ(result.status, LocalStatus::kMoving);
  EXPECT_GT((result.path->poses.back().head<2>() - in.pose.head<2>()).norm(),
            s.robot.size.x());
}

TEST(LocalPlanner, GroundLayerEsdfMeasuresDistanceToWallsAndDrops) {
  mgg_test::LocalScene s;
  // Wall on y >= 1.6 and pit drop on y <= -1.6.
  s.map.solids.emplace_back(Eigen::Vector3d(-4.0, 1.6, -0.1),
                            Eigen::Vector3d(6.0, 4.0, 2.0));
  s.map.hole = Eigen::AlignedBox2d(Eigen::Vector2d(-4.0, -4.0),
                                   Eigen::Vector2d(6.0, -1.6));
  s.layer.reset({0.0, 0.0, 0.5}, 0.0);
  s.layer.recheck(std::chrono::steady_clock::now() + std::chrono::seconds(20));

  const auto near_wall = s.layer.distanceAndGradient({1.0, 0.8});
  ASSERT_TRUE(near_wall);
  EXPECT_GT(near_wall->distance, 0.2);
  EXPECT_LT(near_wall->distance, 1.0);
  EXPECT_LT(near_wall->gradient.y(), -0.7);  // pushes away from +y wall

  const auto near_drop = s.layer.distanceAndGradient({1.0, -0.8});
  ASSERT_TRUE(near_drop);
  EXPECT_GT(near_drop->distance, 0.2);
  EXPECT_LT(near_drop->distance, 1.0);
  EXPECT_GT(near_drop->gradient.y(), 0.7);  // pushes away from -y drop
}

TEST(LocalPlanner, FirstClassTurnOnSpotPivotsImmediatelyIntoRearCorridor) {
  std::map<std::pair<std::int64_t, std::int64_t>, double> tops;
  for (int x = -80; x <= 80; ++x)
    for (int y = -80; y <= 80; ++y) tops[{x, y}] = 0.0;
  mgg_test::LocalScene s(std::move(tops), 0.10);
  s.robot.size = {1.00, 0.50, 0.25};
  s.robot.size_extension = {0.0, 0.0, 0.05};
  s.robot.center_offset = {0.0, 0.0, 0.0};
  // Robot at (0, 0, yaw=0) with a corner wall in the front-left quadrant
  // [0.35, 2.0] x [0.35, 2.0]: distance to corner is 0.495 m < turningRadius
  // 0.559 m so full 360-degree roomToTurn fails, while the 90-degree clockwise
  // swept turn into the open -y corridor stays >= 0.10 m clear at every yaw.
  s.map.solids.emplace_back(Eigen::Vector3d(0.35, 0.35, -0.1),
                            Eigen::Vector3d(2.0, 2.0, 2.0));
  s.layer.reset({0.0, 0.0, 0.5}, 0.0);
  s.layer.recheck(std::chrono::steady_clock::now() + std::chrono::seconds(20));
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  auto in = s.inputs();
  in.pose = {0.0, 0.0, 0.5, 0.0};
  in.speed_mps = 0.0;
  in.target = Eigen::Vector3d(0.0, -3.0, 0.5);
  ASSERT_FALSE(roomToTurn(s.map, s.robot, s.planning, in.pose));
  const auto result = planner.plan(in, {});
  ASSERT_TRUE(result.path) << result.reason;
  EXPECT_EQ(result.pivot_attempt, "published:first_class");
  EXPECT_EQ(result.profile.lattice_vertices, 0u);  // No wasted lattice search!
  ASSERT_EQ(result.path->poses.size(), 2u);
  EXPECT_NEAR(result.path->poses[1][3], -M_PI / 2, 0.36);
  EXPECT_TRUE(planner.pathStillCertified(*result.path, 0));
}

TEST(LocalPlanner, SmoothedCorridorBendIsCertifiedAndSpeedProfiled) {
  mgg_test::LocalScene s;
  s.planning.v_max = 1.5;
  // L-shaped corridor: +x from x=-1 to x=4.5 (y in [-1.5, 1.5]), then turns
  // +y into x in [1.5, 4.5], y in [-1.5, 6.0]. Inner corner obstacle at
  // x in [-3, 1.5], y in [1.5, 6.0].
  s.map.solids.emplace_back(Eigen::Vector3d(-3.0, 1.5, -0.1),
                            Eigen::Vector3d(1.5, 6.0, 2.0));
  s.map.solids.emplace_back(Eigen::Vector3d(4.5, -3.0, -0.1),
                            Eigen::Vector3d(6.0, 6.0, 2.0));
  s.map.solids.emplace_back(Eigen::Vector3d(-3.0, -3.0, -0.1),
                            Eigen::Vector3d(6.0, -1.5, 2.0));
  s.layer.reset({0.0, 0.0, 0.5}, 0.0);
  s.layer.recheck(std::chrono::steady_clock::now() + std::chrono::seconds(20));
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  auto in = s.inputs();
  in.pose = {0.0, 0.0, 0.5, 0.0};
  in.speed_mps = 1.0;
  in.target = Eigen::Vector3d(3.0, 5.0, 0.5);
  const auto result = planner.plan(in, {});
  ASSERT_TRUE(result.path) << result.reason;
  EXPECT_TRUE(planner.pathStillCertified(*result.path, 0)) << planner.lastRefusal();
  EXPECT_GT(result.path->poses.back().y(), 4.0);
  EXPECT_GT(result.path->speed_cap_mps, 0.0);
  EXPECT_LT(result.path->speed_cap_mps, s.planning.v_max);
}

TEST(LocalPlanner, UnknownTargetBehindWallDoesNotSpinLoopInsteadOfFrontierDetour) {
  mgg_test::LocalScene s;
  // Wall immediately ahead along +x (x in [0.55, 0.95]), unobserved frontier
  // space on y >= 2.0, robot facing -y (-pi/2) with unknown target at (12, 0).
  s.map.solids.emplace_back(Eigen::Vector3d(0.55, -5.0, -0.1),
                            Eigen::Vector3d(0.95, 5.0, 2.0));
  s.map.hole = Eigen::AlignedBox2d(Eigen::Vector2d(-8.0, 2.0),
                                   Eigen::Vector2d(8.0, 8.0));
  s.map.hole_seen_to = 0.5;
  s.layer.reset({0.0, 0.0, 0.5}, 0.0);
  s.layer.recheck(std::chrono::steady_clock::now() + std::chrono::seconds(20));
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  auto in = s.inputs();
  in.pose = StateVec(0.0, 0.0, 0.5, -M_PI / 2);
  in.speed_mps = 0.0;
  in.target = Eigen::Vector3d(12.0, 0.0, 0.5);
  const auto result = planner.plan(in, {});
  ASSERT_TRUE(result.path) << result.reason;
  // Must detour toward an open frontier rather than spinning in place facing the wall.
  EXPECT_GT(result.path->poses.size(), 2u);
  EXPECT_GT((result.path->poses.back().head<2>() - in.pose.head<2>()).norm(),
            s.robot.size.x());
}

TEST(LocalPlanner, SlowdownSplicePreservesExistingCommitment) {
  // Regression for 620+ rejected splices ('changed or passed prefix'):
  // when a speed cap slows the robot down mid-path, the next EXTEND splice
  // must never cut short of the executing path's existing commit_length_m.
  mgg_test::LocalScene s;
  s.planning.v_max = 1.5;
  s.layer.reset({0.0, 0.0, 0.5}, 0.0);
  s.layer.recheck(std::chrono::steady_clock::now() + std::chrono::seconds(20));
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);

  auto in1 = s.inputs();
  in1.pose = {0.0, 0.0, 0.5, 0.0};
  in1.speed_mps = 1.4;
  in1.target = Eigen::Vector3d(7.5, 0.0, 0.5);
  const auto r1 = planner.plan(in1, {});
  ASSERT_TRUE(r1.path) << r1.reason;
  const LocalPathPlan& exec = *r1.path;
  ASSERT_GT(exec.commit_length_m, 2.5);

  // Robot advances 0.5 m and decelerates to 0.5 m/s (commitmentLength(0.5) = 1.0 m,
  // so progress + commit = 1.5 m < exec.commit_length_m ~ 2.8 m).
  auto in2 = s.inputs();
  in2.pose = {0.5, 0.0, 0.5, 0.0};
  in2.speed_mps = 0.5;
  in2.progress_m = 0.5;
  in2.executing_path = exec;
  in2.target = Eigen::Vector3d(7.5, 0.0, 0.5);
  const auto r2 = planner.plan(in2, {});
  ASSERT_TRUE(r2.path) << r2.reason;
  ASSERT_EQ(r2.path->kind, LocalPathKind::kExtend);

  // Verify the spliced prefix reaches at least exec.commit_length_m along exec.
  ASSERT_GE(r2.path->prefix_length, 2u);
  const Eigen::Vector3d prefix_end =
      r2.path->poses[r2.path->prefix_length - 1].head<3>();
  double arc_in_exec = 0.0;
  bool matched = false;
  for (size_t i = 0; i < exec.poses.size(); ++i) {
    if (i > 0) arc_in_exec += (exec.poses[i] - exec.poses[i - 1]).head<3>().norm();
    if ((exec.poses[i].head<3>() - prefix_end).norm() < 1e-6) {
      matched = true;
      break;
    }
  }
  ASSERT_TRUE(matched);
  EXPECT_GE(arc_in_exec + 1e-6, exec.commit_length_m);
}

TEST(LocalPlanner, SparseGlobalRouteProjectsOntoWindowExitInsteadOfAimingThroughWall) {
  // Wall at y in [2.0, 2.6] blocks straight-line motion toward goal (0, 12).
  // Sparse global route goes EAST out of the window to (10, 0) before turning north.
  // LocalPlanner must project the first leg onto the +x window boundary instead
  // of falling back to aiming north at in.target through the wall.
  mgg_test::LocalScene s;
  s.map.solids.emplace_back(Eigen::Vector3d(-6.0, 2.0, -0.1),
                            Eigen::Vector3d(6.0, 2.6, 2.0));
  s.layer.reset({0.0, 0.0, 0.5}, 0.0);
  s.layer.recheck(std::chrono::steady_clock::now() + std::chrono::seconds(20));
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);

  auto in = s.inputs();
  in.pose = {0.0, 0.0, 0.5, 0.0};
  in.speed_mps = 0.0;
  in.target = Eigen::Vector3d(0.0, 12.0, 0.5);
  in.coarse_route = {
      Eigen::Vector3d(0.0, 0.0, 0.5),
      Eigen::Vector3d(10.0, 0.0, 0.5),
      Eigen::Vector3d(10.0, 12.0, 0.5),
      Eigen::Vector3d(0.0, 12.0, 0.5),
  };
  const auto result = planner.plan(in, {});
  ASSERT_TRUE(result.path) << result.reason;
  EXPECT_GT(result.path->poses.back().x(), 3.0);
  EXPECT_LT(result.path->poses.back().y(), 1.5);
}

TEST(LocalPlanner, OccupiedIntermediateRouteWaypointDetoursAroundWithoutYoYo) {
  // Reproduces a parked peer sitting directly on coarse_route[1] while
  // coarse_route[2] is free past the peer and coarse_route[3] is a distant
  // out-of-window goal to the north. LocalPlanner must NOT stall on the
  // occupied waypoint (no_goal) and must NOT skip coarse_route[1..2] by
  // jumping north to route_exit (which caused a 180-degree yo-yo oscillation).
  mgg_test::LocalScene s;
  // Parked peer obstacle centered on (2.0, 0.0).
  s.map.solids.emplace_back(Eigen::Vector3d(1.5, -0.5, -0.1),
                            Eigen::Vector3d(2.5, 0.5, 1.2));
  s.layer.reset({0.0, 0.0, 0.5}, 0.0);
  s.layer.recheck(std::chrono::steady_clock::now() + std::chrono::seconds(20));
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);

  auto in = s.inputs();
  in.pose = {0.0, 0.0, 0.5, 0.0};
  in.speed_mps = 0.0;
  in.target = Eigen::Vector3d(0.0, 18.0, 0.5);
  in.coarse_route = {
      Eigen::Vector3d(0.0, 0.0, 0.5),
      Eigen::Vector3d(2.0, 0.0, 0.5),   // occupied by parked peer
      Eigen::Vector3d(4.5, 0.0, 0.5),   // open floor past peer
      Eigen::Vector3d(0.0, 18.0, 0.5),  // out-of-window target to the north
  };
  const auto result = planner.plan(in, {});
  ASSERT_TRUE(result.path) << result.reason;
  // Path must detour east past the peer toward (4.5, 0.0), NOT shoot north
  // to y > 4 (skipping coarse_route[1..2] onto route_exit).
  EXPECT_GT(result.path->poses.back().x(), 2.5);
  EXPECT_LT(result.path->poses.back().y(), 3.0);
}

TEST(LocalPlanner, SpliceElbowIsSmoothedWithC2Continuity) {
  // Executing a straight prefix east along y=0, then the target shifts 45 deg
  // north-east to (7.0, 5.0). Without C^2 junction-coupled smoothing, the tail
  // itself is straight (base_curv==0) and would leave a naked ~45-deg elbow at
  // the splice junction (prefix.back()). Verify the published spliced path
  // rounds the splice junction smoothly (junction turn < 20 deg).
  mgg_test::LocalScene s;
  s.planning.v_max = 1.5;
  s.layer.reset({0.0, 0.0, 0.5}, 0.0);
  s.layer.recheck(std::chrono::steady_clock::now() + std::chrono::seconds(20));
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);

  auto in1 = s.inputs();
  in1.pose = {0.0, 0.0, 0.5, 0.0};
  in1.speed_mps = 1.2;
  in1.target = Eigen::Vector3d(7.0, 0.0, 0.5);
  const auto r1 = planner.plan(in1, {});
  ASSERT_TRUE(r1.path) << r1.reason;
  const LocalPathPlan& exec = *r1.path;

  auto in2 = s.inputs();
  in2.pose = {0.5, 0.0, 0.5, 0.0};
  in2.speed_mps = 1.2;
  in2.progress_m = 0.5;
  in2.executing_path = exec;
  in2.target = Eigen::Vector3d(7.0, 5.0, 0.5);
  const auto r2 = planner.plan(in2, {});
  ASSERT_TRUE(r2.path) << r2.reason;
  ASSERT_EQ(r2.path->kind, LocalPathKind::kExtend);
  ASSERT_GE(r2.path->prefix_length, 2u);
  ASSERT_GT(r2.path->poses.size(), r2.path->prefix_length + 1);
  // Check junction turn angle at prefix_length - 1: must be smooth (< 20 deg).
  const std::size_t j = r2.path->prefix_length - 1;
  const Eigen::Vector2d v1 = (r2.path->poses[j] - r2.path->poses[j - 1]).head<2>().normalized();
  const Eigen::Vector2d v2 = (r2.path->poses[j + 1] - r2.path->poses[j]).head<2>().normalized();
  const double turn_deg = std::acos(std::clamp(v1.dot(v2), -1.0, 1.0)) * 180.0 / M_PI;
  EXPECT_LT(turn_deg, 20.0);
}

TEST(LocalPlanner, HangingRootBoxedInAtFineResolutionDoesNotRecurseInfinitely) {
  // Real robots (aslan/botman) run local_map_resolution_m = 0.15 m (< 0.20 m).
  // When stationary on a hanging root and boxed in, the fine-grid retry clamps
  // fine_res = max(0.20, map_res) = 0.20 m. Guarding the retry on
  // in.grid_resolution_m > fine_res prevents infinite recursion / stack overflow
  // and keeps the blocked cycle well under 50 ms.
  mgg_test::LocalScene s;
  s.map = mgg_test::LocalMap(mgg_test::localFloor(), 0.15);
  s.map.solids.push_back(
      Eigen::AlignedBox3d(Eigen::Vector3d(0.45, -1.5, 0.0), Eigen::Vector3d(0.9, 1.5, 1.5)));
  s.map.solids.push_back(
      Eigen::AlignedBox3d(Eigen::Vector3d(-0.9, -1.5, 0.0), Eigen::Vector3d(-0.55, 1.5, 1.5)));
  s.map.solids.push_back(
      Eigen::AlignedBox3d(Eigen::Vector3d(-1.5, 0.45, 0.0), Eigen::Vector3d(1.5, 0.9, 1.5)));
  s.map.solids.push_back(
      Eigen::AlignedBox3d(Eigen::Vector3d(-1.5, -0.9, 0.0), Eigen::Vector3d(1.5, -0.45, 1.5)));
  s.planning.max_ground_height = 0.63;
  s.layer.reset({0.0, 0.0, 0.63}, 0.0);
  StandingStart standing;
  standing.center = {0.0, 0.0};
  standing.radius = 1.2;
  s.layer.setStandingStart(standing);
  s.layer.recheck(std::chrono::steady_clock::now() + std::chrono::seconds(20));

  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  planner.setStandingStart(standing);
  auto in = s.inputs();
  in.pose = {0.0, 0.0, 0.63, 0.0};
  in.speed_mps = 0.0;
  in.grid_resolution_m = 0.5;
  in.target = Eigen::Vector3d(4.0, 0.0, 0.63);
  in.deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(300);

  const auto res = planner.plan(in, {});
  EXPECT_FALSE(res.path);
  EXPECT_EQ(res.status, LocalStatus::kBlocked);
  EXPECT_LT(res.cycle_ms, 80.0);
}

TEST(LocalPlanner, BunkerMiniThreadsRotatedCorridorAndTurnsLeftAtTJunction) {
  // Exact real-world Aslan geometry (2026-12-21): Bunker Mini (0.68x0.60x0.25m,
  // lidar center_offset=[-0.12,0,0], size_extension=0.01m) on a 0.10m voxel
  // grid in a 0.94m corridor rotated +21.2 deg off map axes that opens left at
  // bx=+0.45m with a dead-end wall at bx=+1.75m and goal around the left turn
  // at (bx=+1.04m, by=+2.35m).
  const double yaw = 21.2 * M_PI / 180.0;
  const double cy = std::cos(yaw), sy = std::sin(yaw);
  const auto bodyToWorld = [&](double bx, double by) {
    return Eigen::Vector2d(cy * bx - sy * by, sy * bx + cy * by);
  };

  std::map<std::pair<std::int64_t, std::int64_t>, double> tops;
  for (int x = -50; x <= 50; ++x)
    for (int y = -50; y <= 50; ++y) tops[{x, y}] = 0.0;
  mgg_test::LocalScene s;
  s.map = mgg_test::LocalMap(std::move(tops), 0.10);
  const auto addWallVoxel = [&](double bx, double by) {
    const Eigen::Vector2d w = bodyToWorld(bx, by);
    const double gx = std::floor(w.x() / 0.10) * 0.10;
    const double gy = std::floor(w.y() / 0.10) * 0.10;
    s.map.solids.push_back(Eigen::AlignedBox3d(
        Eigen::Vector3d(gx, gy, 0.05), Eigen::Vector3d(gx + 0.10, gy + 0.10, 1.2)));
  };
  // Left wall of throat (by = +0.50m) ending at bx = +0.15m where left hall opens.
  for (double bx = -1.6; bx <= 0.15; bx += 0.08) addWallVoxel(bx, 0.50);
  // Right wall along entire throat + T-junction (by = -0.50m).
  for (double bx = -1.6; bx <= 1.75; bx += 0.08) addWallVoxel(bx, -0.50);
  // Front wall across T-junction (bx = +1.75m).
  for (double by = -0.50; by <= 3.0; by += 0.08) addWallVoxel(1.75, by);

  s.robot.size = Eigen::Vector3d(0.68, 0.60, 0.25);
  s.robot.center_offset = Eigen::Vector3d(-0.12, 0.0, 0.0);
  s.robot.size_extension = Eigen::Vector3d(0.01, 0.01, 0.05);
  s.planning.max_ground_height = 0.63;
  s.planning.max_step_height = 0.16;
  s.planning.max_footprint_tilt = 22.0 * M_PI / 180.0;
  s.planning.max_footprint_step = 0.16;
  s.planning.max_footprint_cell_rise = 0.18;
  s.planning.path_clearance_margin = 0.25;
  s.planning.v_max = 1.5;

  GroundLayerParams gparams;
  gparams.window_size_m = {9.0, 9.0};
  GroundLayer layer(s.map, s.planning, s.robot, gparams);
  layer.reset({0.0, 0.0, 0.63}, 0.0);
  layer.recheck(std::chrono::steady_clock::now() + std::chrono::seconds(20));

  LocalPlanner planner(s.map, layer, s.cache, s.planning, s.robot);
  auto in = s.inputs();
  in.pose = StateVec(0.0, 0.0, 0.63, yaw);
  in.speed_mps = 0.0;
  in.grid_resolution_m = 0.40;
  const Eigen::Vector2d goal_xy = bodyToWorld(1.04, 2.35);
  in.target = Eigen::Vector3d(goal_xy.x(), goal_xy.y(), 0.63);
  in.deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(300);

  const auto res = planner.plan(in, {});
  ASSERT_TRUE(res.path) << res.reason << " / " << res.blocked_cause;
  EXPECT_EQ(res.status, LocalStatus::kMoving);
  EXPECT_GT(pathLength(*res.path), 0.5);
  EXPECT_LT(res.cycle_ms, 120.0);
}

TEST(LocalPlanner, StraightBackRefusesUndrivenSpaceBehindTurnedRobot) {
  // Robot drove east along y=0, turned 90 deg north, and stalled facing a wall
  // just ahead at y=+1.1. Straight-back points south (y<0) into undriven space
  // and must be refused in favor of backing along the driven track (west).
  mgg_test::LocalScene s;
  s.map.solids.emplace_back(Eigen::Vector3d(-1, 1.1, 0), Eigen::Vector3d(1, 1.5, 1));
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  for (double x = -3.0; x <= 0.0001; x += 0.05) planner.recordPose({x, 0, .5, 0});
  auto in = s.inputs();
  in.pose = StateVec(0, 0, .5, M_PI / 2);
  in.speed_mps = 0;
  in.target = Eigen::Vector3d(0, 7, .5);
  LocalPathPlan dummy;
  dummy.poses = {in.pose, StateVec(0, 1.0, .5, M_PI / 2)};
  dummy.reverse = {false, false};
  planner.noteBlocked(in.pose, &dummy);

  const auto out = planner.plan(in, {});
  ASSERT_TRUE(out.path) << out.reason << " / " << out.straight_attempt;
  EXPECT_NE(out.straight_attempt, "back");
  // Must not blindly drive straight south into undriven y < -0.2 space.
  for (const auto& p : out.path->poses) {
    EXPECT_GT(p.y(), -0.2) << "backed into undriven space at (" << p.x() << ", " << p.y() << ")";
  }
}

TEST(LocalPlanner, StraightAheadNextToWallNotPoisonedByClearanceTurn) {
  // Exact live aslan_0 incident (yaw=-169.7 deg, 0.35 m primary lattice):
  // Wall 46 cm to the right and 60 cm behind prevents a full 360 deg turn,
  // while straight ahead and left is wide open. clearanceCost must not divert
  // root edges into a >45 deg turn that PathTurnCheck refuses as unrouted.
  const double yaw = -169.7 * M_PI / 180.0;
  const Eigen::Vector2d fwd(std::cos(yaw), std::sin(yaw));
  const Eigen::Vector2d left(-fwd.y(), fwd.x());
  const auto bodyToWorld = [&](double bx, double by) {
    return bx * fwd + by * left;
  };
  std::map<std::pair<std::int64_t, std::int64_t>, double> tops;
  for (int x = -50; x <= 50; ++x)
    for (int y = -50; y <= 50; ++y) tops[{x, y}] = 0.0;
  mgg_test::LocalScene s;
  s.map = mgg_test::LocalMap(std::move(tops), 0.10);
  const auto addWallVoxel = [&](double bx, double by) {
    const Eigen::Vector2d w = bodyToWorld(bx, by);
    const double gx = std::floor(w.x() / 0.10) * 0.10;
    const double gy = std::floor(w.y() / 0.10) * 0.10;
    s.map.solids.push_back(Eigen::AlignedBox3d(
        Eigen::Vector3d(gx, gy, 0.05), Eigen::Vector3d(gx + 0.10, gy + 0.10, 1.2)));
  };
  // Right wall at by = -0.46 m (bx in [0.25..2.0]) and rear wall at bx = -0.60 m.
  for (double bx = 0.25; bx <= 2.0; bx += 0.08) addWallVoxel(bx, -0.46);
  for (double by = -0.6; by <= 0.6; by += 0.08) addWallVoxel(-0.60, by);

  s.robot.size = Eigen::Vector3d(0.68, 0.60, 0.25);
  s.robot.center_offset = Eigen::Vector3d(-0.12, 0.0, 0.0);
  s.robot.size_extension = Eigen::Vector3d(0.01, 0.01, 0.05);
  s.planning.max_ground_height = 0.63;
  s.planning.max_step_height = 0.16;
  s.planning.max_footprint_tilt = 22.0 * M_PI / 180.0;
  s.planning.max_footprint_step = 0.16;
  s.planning.max_footprint_cell_rise = 0.18;
  s.planning.path_clearance_margin = 0.25;
  s.planning.v_max = 1.5;

  GroundLayerParams gparams;
  gparams.window_size_m = {9.0, 9.0};
  GroundLayer layer(s.map, s.planning, s.robot, gparams);
  layer.reset({0.0, 0.0, 0.63}, 0.0);
  layer.recheck(std::chrono::steady_clock::now() + std::chrono::seconds(20));

  LocalPlanner planner(s.map, layer, s.cache, s.planning, s.robot);
  auto in = s.inputs();
  in.pose = StateVec(0.0, 0.0, 0.63, yaw);
  in.speed_mps = 0.0;
  in.grid_resolution_m = 0.35;
  const Eigen::Vector2d goal_xy = bodyToWorld(3.3, 0.25);
  in.target = Eigen::Vector3d(goal_xy.x(), goal_xy.y(), 0.63);
  in.deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(300);

  const auto res = planner.plan(in, {});
  ASSERT_TRUE(res.path) << res.reason << " / " << res.blocked_cause;
  EXPECT_EQ(res.status, LocalStatus::kMoving);
  EXPECT_FALSE(res.path->reverse.front());
  EXPECT_GT(pathLength(*res.path), 1.5);
  EXPECT_TRUE(planner.pathStillCertified(*res.path, 0.0)) << planner.lastRefusal();
  EXPECT_TRUE(planner.commitmentStillCertified(*res.path, 0.0)) << planner.lastRefusal();
  EXPECT_LT(res.cycle_ms, 120.0);
}

TEST(LocalPlanner, TurnOnSpotRemainsCertifiedAcrossRecheck) {
  // Asymmetric chassis (center_offset = -0.12 m) turning on the spot next to a
  // wall where sweptTurnClear passes around the fixed chassis center, whereas
  // slicing the 0-length turn down to {pose1} shifts the box by 2*offset into
  // the wall and falsely fails with pose_body_occupied.
  std::map<std::pair<std::int64_t, std::int64_t>, double> tops;
  for (int x = -30; x <= 30; ++x)
    for (int y = -30; y <= 30; ++y) tops[{x, y}] = 0.0;
  mgg_test::LocalScene s;
  s.map = mgg_test::LocalMap(std::move(tops), 0.10);
  // Wall at x = +0.42 m: clear of pivot_center (-0.12, 0) rotated 180 deg
  // (body extends to -0.12 + 0.35 = +0.23 m), but collides if pose1 shifts
  // center to +0.12 (body extends to +0.12 + 0.35 = +0.47 m > 0.42 m).
  s.map.solids.push_back(Eigen::AlignedBox3d(
      Eigen::Vector3d(0.42, -1.0, 0.05), Eigen::Vector3d(0.60, 1.0, 1.2)));

  s.robot.size = Eigen::Vector3d(0.68, 0.60, 0.25);
  s.robot.center_offset = Eigen::Vector3d(-0.12, 0.0, 0.0);
  s.robot.size_extension = Eigen::Vector3d(0.01, 0.01, 0.05);
  s.planning.max_ground_height = 0.63;
  s.planning.max_step_height = 0.16;

  GroundLayerParams gparams;
  gparams.window_size_m = {6.0, 6.0};
  GroundLayer layer(s.map, s.planning, s.robot, gparams);
  layer.reset({0.0, 0.0, 0.63}, 0.0);
  layer.recheck(std::chrono::steady_clock::now() + std::chrono::seconds(20));

  LocalPlanner planner(s.map, layer, s.cache, s.planning, s.robot);
  LocalPathPlan turn;
  turn.poses = {StateVec(0.0, 0.0, 0.63, 0.0), StateVec(0.0, 0.0, 0.63, M_PI)};
  turn.reverse = {false, false};

  EXPECT_TRUE(planner.pathStillCertified(turn, 0.0)) << planner.lastRefusal();
  EXPECT_TRUE(planner.commitmentStillCertified(turn, 0.0)) << planner.lastRefusal();
}

TEST(LocalPlanner, StoppedTightDoorwayPublishesShortForwardStep) {
  // Reproduces Botman tight-corridor stall: stopped Bunker Mini (v_max=1.5 ->
  // commit=1.20 m) without 360 deg turn room in a 0.90 m wide throat where
  // only ~0.75 m of clear forward floor exists before a wall/bend (< 1.20 m).
  // Previously discarded valid forward paths as too_short and angled_attempt
  // skipped all lengths (max_step=1.0 < min_step=1.20). Must publish a
  // certified short forward step (>= 0.45 m) instead of stalling.
  std::map<std::pair<std::int64_t, std::int64_t>, double> tops;
  for (int x = -30; x <= 30; ++x)
    for (int y = -30; y <= 30; ++y) tops[{x, y}] = 0.0;
  mgg_test::LocalScene s;
  s.map = mgg_test::LocalMap(std::move(tops), 0.10);
  // Narrow corridor walls at y = +-0.46 m and end wall at x = +1.30 m (leaving
  // ~0.85 m of forward chassis clearance from x=0 with center_offset=-0.12 m).
  s.map.solids.push_back(Eigen::AlignedBox3d(
      Eigen::Vector3d(-1.0, 0.46, 0.05), Eigen::Vector3d(1.6, 1.0, 1.2)));
  s.map.solids.push_back(Eigen::AlignedBox3d(
      Eigen::Vector3d(-1.0, -1.0, 0.05), Eigen::Vector3d(1.6, -0.46, 1.2)));
  s.map.solids.push_back(Eigen::AlignedBox3d(
      Eigen::Vector3d(1.30, -1.0, 0.05), Eigen::Vector3d(1.60, 1.0, 1.2)));

  s.robot.size = Eigen::Vector3d(0.68, 0.60, 0.25);
  s.robot.center_offset = Eigen::Vector3d(-0.12, 0.0, 0.0);
  s.robot.size_extension = Eigen::Vector3d(0.01, 0.01, 0.05);
  s.planning.max_ground_height = 0.63;
  s.planning.max_step_height = 0.16;
  s.planning.path_clearance_margin = 0.25;
  s.planning.v_max = 1.5;

  GroundLayerParams gparams;
  gparams.window_size_m = {8.0, 8.0};
  GroundLayer layer(s.map, s.planning, s.robot, gparams);
  layer.reset({0.0, 0.0, 0.63}, 0.0);
  layer.recheck(std::chrono::steady_clock::now() + std::chrono::seconds(20));

  LocalPlanner planner(s.map, layer, s.cache, s.planning, s.robot);
  auto in = s.inputs();
  in.pose = StateVec(0.0, 0.0, 0.63, 0.0);
  in.speed_mps = 0.0;
  in.grid_resolution_m = 0.35;
  in.target = Eigen::Vector3d(3.0, 0.0, 0.63);
  in.deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(300);

  const auto res = planner.plan(in, {});
  ASSERT_TRUE(res.path) << res.reason << " / " << res.blocked_cause;
  EXPECT_EQ(res.status, LocalStatus::kMoving);
  EXPECT_FALSE(res.path->reverse.front());
  EXPECT_GE(pathLength(*res.path), 0.45);
  EXPECT_LT(pathLength(*res.path), 1.20);
  EXPECT_GT(res.path->commit_length_m, in.braking.margin_m);
  EXPECT_TRUE(planner.pathStillCertified(*res.path, 0.0)) << planner.lastRefusal();
  EXPECT_TRUE(planner.commitmentStillCertified(*res.path, 0.0)) << planner.lastRefusal();
}

TEST(LocalPlanner, SlowdownApproachingCornerDoesNotStretchPrefixIntoWall) {
  // Executing a 1.6 m east path with commit_length_m = 1.20 m into a wall at
  // x = 2.2 m. After advancing 0.60 m and slowing to 0.15 m/s, remain_commit
  // is 0.60 m (to x=1.20) while speed_commit is ~0.36 m. Prefix must stop at
  // x=1.20 m rather than stretching to x=1.60 m (via kRestHorizonSpeedMps=0.6)
  // so the planner smoothly extends north around the corner without bc=prefix.
  mgg_test::LocalScene s;
  s.planning.v_max = 1.5;
  s.map.solids.push_back(Eigen::AlignedBox3d(
      Eigen::Vector3d(2.2, -2.0, 0.05), Eigen::Vector3d(2.6, 2.0, 1.5)));
  s.layer.reset({0.0, 0.0, 0.5}, 0.0);
  s.layer.recheck(std::chrono::steady_clock::now() + std::chrono::seconds(20));

  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  auto in = s.inputs();
  LocalPathPlan exec;
  exec.session_id = in.session_id;
  exec.request_id = in.request_id;
  exec.epoch = in.epoch;
  exec.sequence_id = 10;
  for (int i = 0; i <= 8; ++i) {
    exec.poses.push_back(StateVec(0.2 * i, 0.0, 0.5, 0.0));
  }
  exec.reverse.assign(exec.poses.size(), false);
  exec.commit_length_m = 1.20;
  exec.prefix_length = 7;
  ASSERT_TRUE(planner.pathStillCertified(exec, 0.0));

  in.executing_path = exec;
  in.pose = StateVec(0.60, 0.0, 0.5, 0.0);
  in.progress_m = 0.60;
  in.speed_mps = 0.15;
  in.sequence_id = 11;
  in.target = Eigen::Vector3d(1.2, 4.0, 0.5);

  const auto res = planner.plan(in, {});
  ASSERT_TRUE(res.path) << res.reason << " / " << res.blocked_cause;
  EXPECT_EQ(res.path->kind, LocalPathKind::kExtend);
  ASSERT_GE(res.path->prefix_length, 2u);
  const double prefix_end_x = res.path->poses[res.path->prefix_length - 1].x();
  EXPECT_LE(prefix_end_x, 1.25) << "Prefix was artificially stretched past remain_commit into the corner";
  EXPECT_GT(res.path->poses.back().y(), 2.5);
  EXPECT_TRUE(planner.pathStillCertified(*res.path, 0.0)) << planner.lastRefusal();
}

TEST(LocalPlanner, BackOutMarksForwardEscapeWhenRobotBackedIntoPose) {
  // Reproduces Botman backing into a spot (yaw=0, moving -X), then getting
  // noteBlocked(): retracing its track goes +X (forward relative to yaw=0), so
  // back_out() must emit reverse=false instead of reverse=true (which caused
  // RPP to command +v while local_motion_fence clamped +v to 0 forever).
  mgg_test::LocalScene s;
  LocalPlanner planner(s.map, s.layer, s.cache, s.planning, s.robot);
  for (double x = 0.0; x >= -2.0001; x -= 0.05) {
    planner.recordPose({x, 0.0, 0.5, 0.0});
  }
  auto in = s.inputs();
  in.pose = StateVec(-2.0, 0.0, 0.5, 0.0);
  in.speed_mps = 0.0;
  in.target = Eigen::Vector3d(4.0, 0.0, 0.5);
  // Trigger back_out() directly via noteBlocked(pose, nullptr).
  planner.noteBlocked(in.pose);
  const auto escape = planner.plan(in, {});
  ASSERT_TRUE(escape.path) << escape.reason << " / " << escape.reverse_attempt;
  ASSERT_GT(escape.path->poses.size(), 1u);
  EXPECT_GT(escape.path->poses.back().x(), in.pose.x() + s.robot.size.x());
  for (bool rev : escape.path->reverse) {
    EXPECT_FALSE(rev) << "Forward track escape must not be tagged reverse=true";
  }
  // If that forward track escape is also reported blocked, noteBlocked must
  // clear blocked_ instead of deadlocking on repeated back_out().
  planner.noteBlocked(in.pose, &*escape.path);
  const auto after = planner.plan(in, {});
  ASSERT_TRUE(after.path) << after.reason;
  EXPECT_GT(after.path->poses.back().x(), 2.0);
}

TEST(LocalPlanner, CompactHardwareWindowRoamSeesNearbyUnknownOpening) {
  // On hardware, local_map_window_size_m is 9 x 9 m (half-width 4.5 m), which
  // lies wholly inside kTrailSeenM (6.0 m). With walls flanking a 1.6 m opening
  // into unknown floor at x = 2.6 m, roam must still find fresh exploration
  // gain and certify a path instead of returning blocked_cause = no_gain.
  class CompactMap : public mgg_test::LocalMap {
   public:
    std::optional<Eigen::AlignedBox3d> windowBounds() const override {
      return Eigen::AlignedBox3d(Eigen::Vector3d(-4.5, -4.5, -2.0),
                                 Eigen::Vector3d(4.5, 4.5, 4.0));
    }
    mgg::VoxelStatus getRayStatus(const Eigen::Vector3d& a,
                                  const Eigen::Vector3d& b, bool stop,
                                  Eigen::Vector3d& end) const override {
      if (a.x() >= 2.6) {
        end = b;
        return mgg::VoxelStatus::kUnknown;
      }
      return mgg_test::LocalMap::getRayStatus(a, b, stop, end);
    }
  };
  CompactMap map;
  // Walled room except a 1.6 m doorway on +X at x = 2.6..4.5, y in [-0.8, 0.8].
  map.solids.emplace_back(Eigen::Vector3d(-4.5, -4.5, 0.1), Eigen::Vector3d(-2.5, 4.5, 1.5));
  map.solids.emplace_back(Eigen::Vector3d(-4.5, 2.2, 0.1), Eigen::Vector3d(4.5, 4.5, 1.5));
  map.solids.emplace_back(Eigen::Vector3d(-4.5, -4.5, 0.1), Eigen::Vector3d(4.5, -2.2, 1.5));
  map.solids.emplace_back(Eigen::Vector3d(2.4, 0.8, 0.1), Eigen::Vector3d(4.5, 2.2, 1.5));
  map.solids.emplace_back(Eigen::Vector3d(2.4, -2.2, 0.1), Eigen::Vector3d(4.5, -0.8, 1.5));
  // Floor and volume beyond x = 2.6 m are still unknown.
  map.unseen_volumes.emplace_back(Eigen::Vector3d(2.6, -4.5, -1.0), Eigen::Vector3d(4.5, 4.5, 2.0));

  mgg_test::LocalScene s;
  GroundLayerParams gp;
  gp.window_size_m = {9.0, 9.0};
  GroundLayer layer(map, s.planning, s.robot, gp);
  layer.reset({0.0, 0.0, 0.5}, 0.0);
  layer.recheck(std::chrono::steady_clock::now() + std::chrono::seconds(20));

  LocalPlanner planner(map, layer, s.cache, s.planning, s.robot);
  auto in = s.inputs();
  in.pose = StateVec(0.0, 0.0, 0.5, 0.0);
  in.target.reset();
  in.coarse_route.clear();
  in.explore = true;
  in.visited = {Eigen::Vector3d(0.0, 0.0, 0.5)};
  const auto res = planner.plan(in, {});
  ASSERT_TRUE(res.path) << res.reason << " / " << res.blocked_cause;
  EXPECT_GT(res.path->poses.back().x(), 0.8);
}

TEST(LocalPlanner, SweptTurnRefusesKneeHighOverhangUnderLidarBand) {
  // Raised-lidar hardware robot: planning body box sits at z in [0.505, 0.755],
  // while GroundLayer overhang check covers [0.15, 0.755]. A 0.30 m high curb /
  // low bench beside the chassis is invisible to the upper lidar box alone;
  // sweptTurnClear must still refuse swinging the chassis across it.
  std::map<std::pair<std::int64_t, std::int64_t>, double> tops;
  for (int x = -30; x <= 30; ++x)
    for (int y = -30; y <= 30; ++y) tops[{x, y}] = 0.0;
  mgg_test::LocalScene s;
  s.map = mgg_test::LocalMap(std::move(tops), 0.15);
  // Knee-high obstacle at y = +0.34..0.60, z = 0.18..0.42 (strictly below the
  // 0.505 m lidar body band bottom, so only GroundLayer kRefusedOverhang sees it).
  s.map.solids.push_back(Eigen::AlignedBox3d(
      Eigen::Vector3d(-0.6, 0.34, 0.18), Eigen::Vector3d(0.6, 0.65, 0.42)));

  s.robot.size = Eigen::Vector3d(0.68, 0.60, 0.25);
  s.robot.center_offset = Eigen::Vector3d(-0.12, 0.0, 0.0);
  s.robot.size_extension = Eigen::Vector3d(0.01, 0.01, 0.05);
  s.planning.max_ground_height = 0.63;
  s.planning.max_step_height = 0.17;

  GroundLayerParams gparams;
  gparams.window_size_m = {8.0, 8.0};
  GroundLayer layer(s.map, s.planning, s.robot, gparams);
  layer.reset({0.0, 0.0, 0.63}, 0.0);
  layer.recheck(std::chrono::steady_clock::now() + std::chrono::seconds(20));

  LocalPlanner planner(s.map, layer, s.cache, s.planning, s.robot);
  LocalPathPlan turn;
  turn.poses = {StateVec(0.0, 0.0, 0.63, 0.0), StateVec(0.0, 0.0, 0.63, M_PI / 2.0)};
  turn.reverse = {false, false};
  EXPECT_FALSE(planner.pathStillCertified(turn, 0.0));
}

TEST(LocalPlanner, StandingWallGrazeAllowsPullingAwayButBlocksMovingIntoWall) {
  // A robot parked with its rear edge grazing a wall cell must still be able
  // to drive forward away from the wall into wide-open space (instead of
  // failing all root edges as occupied), while moving toward the wall stays
  // strictly blocked.
  std::map<std::pair<std::int64_t, std::int64_t>, double> tops;
  for (int x = -30; x <= 30; ++x)
    for (int y = -30; y <= 30; ++y) tops[{x, y}] = 0.0;
  mgg_test::LocalScene s;
  s.map = mgg_test::LocalMap(std::move(tops), 0.15);
  // Wall at x <= -0.44 grazes the rear of the planning box (x in [-0.47, +0.23])
  // by 3 cm when standing at (0, 0, 0.63, yaw=0).
  s.map.solids.push_back(Eigen::AlignedBox3d(
      Eigen::Vector3d(-1.5, -2.0, 0.05), Eigen::Vector3d(-0.44, 2.0, 1.2)));

  s.robot.size = Eigen::Vector3d(0.68, 0.60, 0.25);
  s.robot.center_offset = Eigen::Vector3d(-0.12, 0.0, 0.0);
  s.robot.size_extension = Eigen::Vector3d(0.01, 0.01, 0.05);
  s.planning.max_ground_height = 0.63;
  s.planning.max_step_height = 0.17;
  s.planning.v_max = 1.5;

  GroundLayerParams gparams;
  gparams.window_size_m = {8.0, 8.0};
  GroundLayer layer(s.map, s.planning, s.robot, gparams);
  layer.reset({0.0, 0.0, 0.63}, 0.0);
  layer.recheck(std::chrono::steady_clock::now() + std::chrono::seconds(20));

  LocalPlanner planner(s.map, layer, s.cache, s.planning, s.robot);
  auto in = s.inputs();
  in.pose = StateVec(0.0, 0.0, 0.63, 0.0);
  in.speed_mps = 0.0;
  in.grid_resolution_m = 0.35;
  in.target = Eigen::Vector3d(2.5, 0.0, 0.63);
  in.deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(300);

  const auto forward = planner.plan(in, {});
  ASSERT_TRUE(forward.path) << forward.reason << " / " << forward.blocked_cause;
  EXPECT_FALSE(forward.path->reverse.front());
  EXPECT_GT(forward.path->poses.back().x(), 1.0);
  EXPECT_TRUE(planner.pathStillCertified(*forward.path, 0.0)) << planner.lastRefusal();

  // Moving backward into the wall must remain strictly refused.
  LocalPathPlan into_wall;
  into_wall.poses = {StateVec(0.0, 0.0, 0.63, 0.0), StateVec(-0.30, 0.0, 0.63, 0.0)};
  into_wall.reverse = {true, true};
  EXPECT_FALSE(planner.pathStillCertified(into_wall, 0.0));
}

TEST(LocalPlanner, StoppedRobotTurningOnValidExecutingPathContinuesWithoutBreak) {
  // While rotating in place or accelerating from rest (speed_mps == 0) on a
  // still-certified executing path that already reaches the goal past its
  // committed prefix, MGG must continue with EXTEND instead of firing repeated
  // BREAK restarts that zero cmd_vel every cycle.
  std::map<std::pair<std::int64_t, std::int64_t>, double> tops;
  for (int x = -30; x <= 30; ++x)
    for (int y = -30; y <= 30; ++y) tops[{x, y}] = 0.0;
  mgg_test::LocalScene s;
  s.map = mgg_test::LocalMap(std::move(tops), 0.15);
  // Dead-end wall right past the goal at x = 2.65 so lattice search from the
  // prefix end cannot extend further and hits prefix_rejected_edge.
  s.map.solids.push_back(Eigen::AlignedBox3d(
      Eigen::Vector3d(2.65, -2.0, 0.05), Eigen::Vector3d(3.2, 2.0, 1.2)));

  s.robot.size = Eigen::Vector3d(0.68, 0.60, 0.25);
  s.robot.center_offset = Eigen::Vector3d(-0.12, 0.0, 0.0);
  s.robot.size_extension = Eigen::Vector3d(0.01, 0.01, 0.05);
  s.planning.max_ground_height = 0.63;
  s.planning.max_step_height = 0.17;
  s.planning.v_max = 1.5;

  GroundLayerParams gparams;
  gparams.window_size_m = {8.0, 8.0};
  GroundLayer layer(s.map, s.planning, s.robot, gparams);
  layer.reset({0.0, 0.0, 0.63}, 0.0);
  layer.recheck(std::chrono::steady_clock::now() + std::chrono::seconds(20));

  LocalPlanner planner(s.map, layer, s.cache, s.planning, s.robot);
  auto in = s.inputs();
  in.pose = StateVec(0.0, 0.0, 0.63, 0.0);
  in.speed_mps = 0.0;
  in.grid_resolution_m = 0.35;
  in.target = Eigen::Vector3d(2.0, 0.0, 0.63);
  in.goal_tolerance_m = 0.15;
  in.allow_path_reuse = false;
  in.deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(300);

  const auto first = planner.plan(in, {});
  ASSERT_TRUE(first.path) << first.reason << " / " << first.blocked_cause;
  ASSERT_TRUE(first.path->reaches_goal);

  // Next cycle while still turning/starting from rest (speed_mps == 0,
  // progress == 0) with updated guidance_sequence_id: must EXTEND, not BREAK.
  auto next = in;
  next.executing_path = *first.path;
  next.executing_invalid = false;
  next.progress_m = 0.0;
  next.speed_mps = 0.0;
  next.guidance_sequence_id = first.path->guidance_sequence_id + 1;
  next.deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(300);

  const auto second = planner.plan(next, {});
  ASSERT_TRUE(second.path) << second.reason << " / " << second.blocked_cause;
  EXPECT_EQ(second.path->kind, LocalPathKind::kExtend);
  EXPECT_EQ(second.path->extends_sequence_id, first.path->sequence_id);
}
