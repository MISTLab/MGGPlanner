// The drone viewpoint selector: one state machine over incremental frontiers
// and sliced viewpoint gain. Rooms are observed densely through
// RollingVoxelMap::insertScan, so their only frontiers are the doors left
// unknown in their walls.

#include <gtest/gtest.h>

#include <cmath>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "drone_world.h"
#include "mgg_map_octomap/drone_selector.h"

namespace mgg {
namespace {

const Eigen::Vector3d kWindowCentre(0.1, 0.1, 1.7);

/// The controllable clock: the test sets every call's time, and a cycle's
/// budget expires after a fixed number of checks.
struct TestClock {
  double now_s = 0.0;
  double advance(double dt_s) { return now_s += dt_s; }
};

std::function<bool()> unlimited() {
  return [] { return false; };
}

/// A budget that expires once it has been checked `n` times.
std::function<bool()> checks(int n) {
  auto calls = std::make_shared<int>(0);
  return [calls, n] { return ++*calls > n; };
}

DroneSelectorParams selectorParams() {
  DroneSelectorParams p;
  p.viewpoint.band_low_m = 1.075;
  p.viewpoint.band_high_m = 2.475;
  p.viewpoint.vertical_fov_rad = M_PI / 2;
  p.handover_distance_m = 4.9;
  p.v_max_mps = 1.0;
  p.yaw_rate_max_rps = 1.0;
  return p;
}

RollingWindowParams selectorWindow() {
  auto p = test::droneWindowParams();
  p.window_size_m = {20, 20, 12};
  return p;
}

/// A 12 m long, 3 m tall room centred on x = y = 0, floor at z = 0. Its walls
/// are observed occupied except for the doors, left unknown: A in the east
/// wall (y in [-0.8, 0.8], 120 frontier voxels), B in the west wall
/// (y in [-0.4, 0.4], 60 frontier voxels) and, optionally, C in the west
/// wall too (y in [-2.4, -1.6], 60 frontier voxels).
struct Room {
  bool door_a = true;
  bool door_b = true;
  /// Half the width, in 0.2 m cells: 3 m by default.
  int half_width_cells = 15;
  bool door_c = false;
};

constexpr int kHalfLengthCells = 30;
constexpr int kHeightCells = 15;

double cell(int i) { return 0.2 * i + 0.1; }

void observe(RollingVoxelMap& map, const Room& room) {
  for (int ix = -kHalfLengthCells; ix < kHalfLengthCells; ++ix) {
    for (int iy = -room.half_width_cells; iy < room.half_width_cells; ++iy) {
      const Eigen::Vector3d origin(cell(ix), cell(iy), 1.5);
      std::vector<Eigen::Vector3d> ends;
      ends.emplace_back(origin.x(), origin.y(), -0.1);
      ends.emplace_back(origin.x(), origin.y(), 3.1);
      map.insertScan(ends, origin, kWindowCentre);
    }
  }
  // One axis-parallel ray per wall cell, from 1 m inside: no ray crosses a
  // door.
  const auto wall = [&](const Eigen::Vector3d& at,
                        const Eigen::Vector3d& inward) {
    map.insertScan(std::vector<Eigen::Vector3d>{at}, at + inward,
                   kWindowCentre);
  };
  for (int iz = 0; iz < kHeightCells; ++iz) {
    for (int iy = -room.half_width_cells; iy < room.half_width_cells; ++iy) {
      if (!(room.door_a && iy >= -4 && iy < 4))
        wall({cell(kHalfLengthCells), cell(iy), cell(iz)}, {-1, 0, 0});
      if (!(room.door_b && iy >= -2 && iy < 2) &&
          !(room.door_c && iy >= -12 && iy < -8))
        wall({cell(-kHalfLengthCells - 1), cell(iy), cell(iz)}, {1, 0, 0});
    }
    for (int ix = -kHalfLengthCells; ix < kHalfLengthCells; ++ix) {
      wall({cell(ix), cell(room.half_width_cells), cell(iz)}, {0, -1, 0});
      wall({cell(ix), cell(-room.half_width_cells - 1), cell(iz)}, {0, 1, 0});
    }
  }
}

MapChange whole(const RollingVoxelMap& map) {
  return MapChange{map.revision(), {}, true};
}

MapChange none(const RollingVoxelMap& map) {
  return MapChange{map.revision(), {}, false};
}

/// Cycles with an unlimited budget until no work is pending.
SelectorReport settle(DroneSelector& selector, const RollingVoxelMap& map,
                      const StateVec& pose, TestClock& clock) {
  SelectorReport report =
      selector.cycle(map, whole(map), pose, clock.advance(0.1), unlimited());
  for (int i = 0; i < 4 && !report.complete; ++i)
    report = selector.cycle(map, none(map), pose, clock.advance(0.1),
                            unlimited());
  EXPECT_TRUE(report.complete);
  return report;
}

/// The start: west in the room, facing east. A's best viewpoint is the one
/// 4.5 m in front of door A, facing it.
const StateVec kStart(-4.1, 0.1, 1.5, 0.0);
const StateVec kExpectedA(1.4, 0.0, 1.5, 0.0);

double distance(const StateVec& a, const StateVec& b) {
  return (a.head<3>() - b.head<3>()).norm();
}

// A new session drops a commitment the drone never reached (a stop, or a
// blocked exploration): that target is not offered again at once.
TEST(DroneSelector, NewSessionRetiresUnreachedCommitment) {
  RollingVoxelMap map(selectorWindow());
  observe(map, Room{});
  DroneSelector selector(selectorParams());
  TestClock clock;
  settle(selector, map, kStart, clock);
  const SelectorAnswer first =
      selector.answer(map, kStart, false, clock.advance(0.1));
  ASSERT_TRUE(first.goal);
  const StateVec A = first.goal->state;

  selector.resetSession();
  selector.cycle(map, none(map), kStart, clock.advance(0.1), unlimited());
  const SelectorAnswer again =
      selector.answer(map, kStart, false, clock.advance(0.1));
  ASSERT_TRUE(again.goal);
  EXPECT_GT(distance(again.goal->state, A), 1.0);
}

TEST(DroneSelector, Retirement) {
  RollingVoxelMap map(selectorWindow());
  observe(map, Room{});
  DroneSelector selector(selectorParams());
  TestClock clock;
  settle(selector, map, kStart, clock);

  const SelectorAnswer first =
      selector.answer(map, kStart, false, clock.advance(0.1));
  ASSERT_TRUE(first.goal);
  EXPECT_LT((first.goal->state - kExpectedA).norm(), 1e-9);
  const StateVec A = first.goal->state;
  EXPECT_EQ(first.goal->gain, 120);
  EXPECT_EQ(first.report.status, LocalStatus::kMoving);
  EXPECT_EQ(first.goal_id, 1u);

  // 5.5 m out, beyond the 4.9 m handover distance: the goal stays.
  const SelectorAnswer early =
      selector.answer(map, kStart, true, clock.advance(0.1));
  ASSERT_TRUE(early.goal);
  EXPECT_EQ(early.goal->state, A);
  EXPECT_EQ(early.goal_id, first.goal_id);

  // Unchanged scans; the continuation pose is 4.0 m from A.
  for (int i = 0; i < 3; ++i)
    selector.cycle(map, none(map), kStart, clock.advance(0.1), unlimited());
  const StateVec near_a(A.x() - 4.0, A.y(), A.z(), 0.0);
  const SelectorAnswer continuation =
      selector.answer(map, near_a, true, clock.advance(2.0));
  ASSERT_TRUE(continuation.goal);
  EXPECT_NE(continuation.goal->state, A);
  EXPECT_LT(continuation.goal->state.x(), -1.0);  // Door B's side.
  EXPECT_GT(distance(continuation.goal->state, A), 1.0);
  EXPECT_EQ(continuation.goal->gain, 60);
  EXPECT_EQ(continuation.goal_id, first.goal_id + 1);
  ASSERT_TRUE(continuation.report.commitment);
  EXPECT_EQ(continuation.report.commitment->state,
            continuation.goal->state);

  // A new session forgets the retirement and the commitment, never the
  // goal counter.
  selector.resetSession();
  selector.cycle(map, none(map), near_a, clock.advance(0.1), unlimited());
  const SelectorAnswer new_session =
      selector.answer(map, near_a, false, clock.advance(0.1));
  ASSERT_TRUE(new_session.goal);
  EXPECT_EQ(new_session.goal->state, A);
  EXPECT_EQ(new_session.goal_id, continuation.goal_id + 1);

  // Only door A: the continuation has nothing left to hand over.
  RollingVoxelMap only_a_map(selectorWindow());
  observe(only_a_map, Room{true, false});
  DroneSelector only_a(selectorParams());
  TestClock only_a_clock;
  settle(only_a, only_a_map, kStart, only_a_clock);
  const SelectorAnswer only_a_first =
      only_a.answer(only_a_map, kStart, false, only_a_clock.advance(0.1));
  ASSERT_TRUE(only_a_first.goal);
  EXPECT_EQ(only_a_first.goal->state, A);
  const SelectorAnswer only_A_continuation =
      only_a.answer(only_a_map, near_a, true, only_a_clock.advance(2.0));
  EXPECT_FALSE(only_A_continuation.goal);
  EXPECT_FALSE(only_A_continuation.report.commitment);
  EXPECT_EQ(only_A_continuation.report.status, LocalStatus::kNoLocalTarget);

  // The retirement holds over unchanged scans...
  for (int i = 0; i < 3; ++i)
    only_a.cycle(only_a_map, none(only_a_map), near_a,
                 only_a_clock.advance(0.1), unlimited());
  EXPECT_FALSE(
      only_a.answer(only_a_map, near_a, false, only_a_clock.advance(0.1))
          .goal);

  // ...until new frontier voxels appear and are seen: a ray through the
  // door observes two voxels beyond it. Cluster A takes a new id, and only
  // the two new voxels count.
  const MapChange through_door = only_a_map.insertScan(
      std::vector<Eigen::Vector3d>{Eigen::Vector3d(6.5, 0.1, 1.5)},
      Eigen::Vector3d(5.9, 0.1, 1.5), kWindowCentre);
  only_a.cycle(only_a_map, through_door, near_a, only_a_clock.advance(0.1),
               unlimited());
  only_a.cycle(only_a_map, none(only_a_map), near_a,
               only_a_clock.advance(0.1), unlimited());
  const SelectorAnswer lifted =
      only_a.answer(only_a_map, near_a, false, only_a_clock.advance(0.1));
  ASSERT_TRUE(lifted.goal);
  EXPECT_GT(lifted.goal->state.x(), 0.0);
  EXPECT_EQ(lifted.goal->gain, 2);
}

TEST(DroneSelector, CommitmentHolds) {
  RollingVoxelMap map(selectorWindow());
  observe(map, Room{});
  DroneSelector selector(selectorParams());
  TestClock clock;
  settle(selector, map, kStart, clock);
  const SelectorAnswer committed =
      selector.answer(map, kStart, false, clock.advance(0.1));
  ASSERT_TRUE(committed.goal);
  EXPECT_GT(committed.report.candidate_count, 0u);
  EXPECT_LT((committed.goal->state - kExpectedA).norm(), 1e-9);

  // Turned west, 1.4 m from B's best viewpoint: B now scores far better.
  const StateVec west(-3.0, 0.1, 1.5, M_PI);
  DroneSelector fresh(selectorParams());
  TestClock fresh_clock;
  settle(fresh, map, west, fresh_clock);
  const SelectorAnswer better =
      fresh.answer(map, west, false, fresh_clock.advance(0.1));
  ASSERT_TRUE(better.goal);
  EXPECT_LT(better.goal->state.x(), -1.0);

  const SelectorReport moved =
      selector.cycle(map, none(map), west, clock.advance(2.0), unlimited());
  ASSERT_TRUE(moved.commitment);
  EXPECT_EQ(moved.goal_id, committed.goal_id);
  const SelectorAnswer after_better_candidate =
      selector.answer(map, west, false, clock.advance(0.1));
  ASSERT_TRUE(after_better_candidate.goal);
  EXPECT_EQ(after_better_candidate.goal_id, committed.goal_id);
  EXPECT_EQ(after_better_candidate.goal->state, committed.goal->state);

  // A live exclusion over the committed goal drops it at once.
  NoGoZones no_go;
  no_go.set({committed.goal->state.head<2>()}, 0.5);
  selector.setExclusions({}, no_go);
  const SelectorAnswer excluded =
      selector.answer(map, west, false, clock.advance(0.1));
  ASSERT_TRUE(excluded.goal);
  EXPECT_EQ(excluded.goal->state, better.goal->state);
  EXPECT_EQ(excluded.goal_id, committed.goal_id + 1);
}

void growDoor(RollingVoxelMap& map) {
  for (int iy : {4, 5})
    for (int iz = 0; iz < kHeightCells; ++iz)
      for (int repeat = 0; repeat < 12; ++repeat)
        map.insertScan({Eigen::Vector3d(6.7, cell(iy), cell(iz))},
                       Eigen::Vector3d(5.1, cell(iy), cell(iz)), kWindowCentre);
}

TEST(DroneSelector, PrefersAGoalAtLeastTheMinimumDistanceAway) {
  RollingVoxelMap map(selectorWindow());
  observe(map, Room{});
  // 1.4 m from B's best viewpoint, which gain per travel time picks.
  const StateVec west(-3.0, 0.1, 1.5, M_PI);
  DroneSelector nearest(selectorParams());
  TestClock clock;
  settle(nearest, map, west, clock);
  const SelectorAnswer hop = nearest.answer(map, west, false, clock.advance(0.1));
  ASSERT_TRUE(hop.goal);
  ASSERT_LT((hop.goal->state - west).head<3>().norm(), 3.0);

  auto params = selectorParams();
  params.min_goal_distance_m = 3.0;
  DroneSelector far(params);
  TestClock far_clock;
  settle(far, map, west, far_clock);
  const SelectorAnswer leg = far.answer(map, west, false, far_clock.advance(0.1));
  ASSERT_TRUE(leg.goal);
  EXPECT_GE((leg.goal->state - west).head<3>().norm(), 3.0);

  // With nothing that far, the nearer goal is still taken.
  params.min_goal_distance_m = 100.0;
  DroneSelector none_far(params);
  TestClock none_clock;
  settle(none_far, map, west, none_clock);
  const SelectorAnswer fallback = none_far.answer(map, west, false, none_clock.advance(0.1));
  ASSERT_TRUE(fallback.goal);
  EXPECT_EQ(fallback.goal->state, hop.goal->state);
}

TEST(DroneSelector, AViewpointWhereARobotHasBeenIsNotAGoal) {
  RollingVoxelMap map(selectorWindow());
  observe(map, Room{});
  DroneSelector selector(selectorParams());
  TestClock clock;
  settle(selector, map, kStart, clock);
  // A robot has been through the east half: door A's viewpoints, the best
  // by score, are not goals; door B's is.
  selector.setOpen([](const Eigen::Vector3d& p) { return p.x() < -1.0; });
  const SelectorAnswer west = selector.answer(map, kStart, false, clock.advance(0.1));
  ASSERT_TRUE(west.goal);
  EXPECT_LT(west.goal->state.x(), -1.0);
  // A robot heads for door B too: the commitment is dropped, and with
  // nothing open there is no goal. (As a preference, the selector then
  // took the best of the rest: back along the trail, for ever.)
  selector.setOpen([](const Eigen::Vector3d&) { return false; });
  const SelectorAnswer none_open = selector.answer(map, kStart, false, clock.advance(0.1));
  EXPECT_FALSE(none_open.goal);
  EXPECT_NE(none_open.report.status, LocalStatus::kMoving);
  // Open again (the robot turned away): a goal again.
  selector.setOpen([](const Eigen::Vector3d&) { return true; });
  EXPECT_TRUE(selector.answer(map, kStart, false, clock.advance(0.1)).goal);
}

TEST(DroneSelector, BenignFrontierGrowthRecertifiesExactCommittedEndpoint) {
  RollingVoxelMap map(selectorWindow());
  observe(map, Room{});
  DroneSelector selector(selectorParams());
  TestClock clock;
  settle(selector, map, kStart, clock);
  const auto first = selector.answer(map, kStart, false, clock.advance(.1));
  ASSERT_TRUE(first.goal);
  // Observe through two previously closed cells beside the east doorway.
  // The cluster grows and its centroid/identity change; the flying endpoint
  // and all its clearance/support evidence remain valid.
  growDoor(map);
  ASSERT_TRUE(droneViewpointAdmissible(map, first.goal->state, selectorParams().viewpoint));
  DroneFrontiers current;
  const auto frontiers = current.update(map, whole(map), clock.advance(.1), unlimited());
  ASSERT_TRUE(frontiers.complete);
  int fresh_gain = 0;
  for (const auto& cluster : frontiers.clusters)
    fresh_gain += visibleFrontierGain(map, first.goal->state, cluster, selectorParams().viewpoint);
  ASSERT_GT(fresh_gain, 0);
  settle(selector, map, kStart, clock);
  const auto next = selector.answer(map, kStart, false, clock.advance(.1));
  ASSERT_TRUE(next.goal);
  EXPECT_EQ(next.goal_id, first.goal_id);
  EXPECT_EQ(next.goal->state, first.goal->state);
}

TEST(DroneSelector, FrontierGrowthNeverPreservesInvalidEndpointEvidence) {
  for (const std::string change : {"obstacle", "band", "exclusion", "no_overlap", "zero_gain"}) {
    SCOPED_TRACE(change);
    RollingVoxelMap map(selectorWindow());
    observe(map, Room{});
    DroneSelector selector(selectorParams());
    TestClock clock;
    settle(selector, map, kStart, clock);
    const auto first = selector.answer(map, kStart, false, clock.advance(.1));
    ASSERT_TRUE(first.goal);
    growDoor(map);
    const Eigen::Vector3d p = first.goal->state.head<3>();
    if (change == "obstacle" || change == "band") {
      const Eigen::Vector3d obstacle = change == "obstacle"
          ? p + Eigen::Vector3d(.5, .1, 0) : Eigen::Vector3d(p.x(), p.y(), .5);
      map.insertScan({obstacle}, obstacle + Eigen::Vector3d(0, 0, 1), kWindowCentre);
      ASSERT_FALSE(droneViewpointAdmissible(map, first.goal->state, selectorParams().viewpoint));
    } else if (change == "exclusion") {
      NoGoZones excluded;
      excluded.set({p.head<2>()}, .5);
      selector.setExclusions({}, excluded);
    } else if (change == "no_overlap") {
      map.reset(kWindowCentre);
      observe(map, Room{false, true});
    } else {
      observe(map, Room{false, false});
      DroneFrontiers current;
      const auto closed = current.update(map, whole(map), clock.advance(.1), unlimited());
      int gain = 0;
      for (const auto& cluster : closed.clusters)
        gain += visibleFrontierGain(map, first.goal->state, cluster, selectorParams().viewpoint);
      ASSERT_EQ(gain, 0);
    }
    settle(selector, map, kStart, clock);
    const auto after = selector.answer(map, kStart, false, clock.advance(.1));
    EXPECT_NE(after.goal_id, first.goal_id);
    if (after.goal) EXPECT_NE(after.goal->state, first.goal->state);
  }
}

TEST(DroneSelector, FrontierGrowthPendingWithholdsAndReachedSuccessorStaysRetired) {
  RollingVoxelMap map(selectorWindow());
  observe(map, Room{true, false});
  DroneSelector selector(selectorParams());
  TestClock clock;
  settle(selector, map, kStart, clock);
  const auto first = selector.answer(map, kStart, false, clock.advance(.1));
  ASSERT_TRUE(first.goal);
  growDoor(map);
  const auto pending = selector.cycle(map, whole(map), kStart, clock.advance(.1), checks(0));
  EXPECT_FALSE(pending.complete);
  EXPECT_FALSE(pending.commitment);
  EXPECT_FALSE(selector.answer(map, kStart, false, clock.advance(.1)).goal);
  settle(selector, map, kStart, clock);
  const auto recovered = selector.answer(map, kStart, false, clock.advance(.1));
  ASSERT_TRUE(recovered.goal);
  const StateVec reached = recovered.goal->state;
  EXPECT_FALSE(selector.answer(map, reached, false, clock.advance(10)).goal);
  settle(selector, map, reached, clock);
  EXPECT_FALSE(selector.answer(map, reached, false, clock.advance(.1)).goal);
}

TEST(DroneSelector, Pending) {
  RollingVoxelMap map(selectorWindow());
  observe(map, Room{true, false});
  DroneSelector selector(selectorParams());
  TestClock clock;
  settle(selector, map, kStart, clock);

  // Every viewpoint of A depends on the box up to 6 m above it.
  DroneSelector probe(selectorParams());
  TestClock probe_clock;
  settle(probe, map, kStart, probe_clock);
  const SelectorAnswer probed =
      probe.answer(map, kStart, false, probe_clock.advance(0.1));
  ASSERT_TRUE(probed.goal);
  const double top = probed.goal->dependency.max().z();

  // A change just above that box: it does not reach A's viewpoints, but
  // its one-voxel halo, left pending by an exhausted budget, does.
  MapChange above = none(map);
  above.boxes.emplace_back(Eigen::Vector3d(-9, -9, top + 0.1),
                           Eigen::Vector3d(9, 9, top + 0.3));
  const SelectorReport waiting =
      selector.cycle(map, above, kStart, clock.advance(0.1), checks(0));
  EXPECT_FALSE(waiting.complete);
  EXPECT_FALSE(waiting.pending_regions.empty());
  EXPECT_EQ(waiting.status, LocalStatus::kWaitingForMap);
  const SelectorAnswer answer =
      selector.answer(map, kStart, false, clock.advance(0.1));
  EXPECT_FALSE(answer.goal);
  EXPECT_EQ(answer.report.status, LocalStatus::kWaitingForMap);
  EXPECT_EQ(answer.goal_id, 0u);

  // Once the pending work is done, A is selectable again unchanged.
  const SelectorReport done =
      selector.cycle(map, none(map), kStart, clock.advance(0.1), unlimited());
  EXPECT_TRUE(done.complete);
  const SelectorAnswer after =
      selector.answer(map, kStart, false, clock.advance(0.1));
  ASSERT_TRUE(after.goal);
  EXPECT_EQ(after.goal->state, probed.goal->state);
  EXPECT_EQ(after.report.status, LocalStatus::kMoving);
  const StateVec A = after.goal->state;

  // The committed goal is withheld while its own dependency is pending,
  // and comes back unchanged once the work is done.
  const SelectorReport held =
      selector.cycle(map, above, kStart, clock.advance(0.1), checks(0));
  EXPECT_FALSE(held.commitment);
  EXPECT_EQ(held.goal_id, 0u);
  EXPECT_EQ(held.status, LocalStatus::kWaitingForMap);
  const SelectorAnswer withheld =
      selector.answer(map, kStart, false, clock.advance(0.1));
  EXPECT_FALSE(withheld.goal);
  EXPECT_EQ(withheld.goal_id, 0u);
  EXPECT_EQ(withheld.report.status, LocalStatus::kWaitingForMap);
  selector.cycle(map, none(map), kStart, clock.advance(0.1), unlimited());
  const SelectorAnswer resumed =
      selector.answer(map, kStart, false, clock.advance(0.1));
  ASSERT_TRUE(resumed.goal);
  EXPECT_EQ(resumed.goal->state, A);
  EXPECT_EQ(resumed.goal_id, after.goal_id);

  // A new obstacle 0.4 m from the committed goal, inside its 1 m dwell
  // clearance, with the goal voxel still free: the goal is withheld while
  // unchecked and dropped as soon as its admission is checked again.
  const Eigen::Vector3d goal = A.head<3>();
  const Eigen::Vector3d obstacle_at = goal + Eigen::Vector3d(0.5, 0.1, 0.0);
  const MapChange obstacle = map.insertScan(
      std::vector<Eigen::Vector3d>{obstacle_at},
      obstacle_at - Eigen::Vector3d(0, 0, 1.0), kWindowCentre);
  ASSERT_EQ(map.getVoxelStatus(obstacle_at), VoxelStatus::kOccupied);
  ASSERT_EQ(map.getVoxelStatus(goal), VoxelStatus::kFree);
  const SelectorReport unchecked =
      selector.cycle(map, obstacle, kStart, clock.advance(0.1), checks(0));
  EXPECT_FALSE(unchecked.commitment);
  EXPECT_NE(unchecked.status, LocalStatus::kMoving);
  const SelectorAnswer unchecked_answer =
      selector.answer(map, kStart, false, clock.advance(0.1));
  EXPECT_FALSE(unchecked_answer.goal);
  EXPECT_EQ(unchecked_answer.report.status, LocalStatus::kWaitingForMap);
  const SelectorReport checked =
      selector.cycle(map, none(map), kStart, clock.advance(0.1), unlimited());
  EXPECT_FALSE(checked.commitment);
  const SelectorAnswer replaced =
      selector.answer(map, kStart, false, clock.advance(0.1));
  ASSERT_TRUE(replaced.goal);
  EXPECT_NE(replaced.goal->state, A);
  EXPECT_EQ(replaced.goal_id, after.goal_id + 1);
}

/// The goal from `pose` without any pending work in `control_room`.
StateVec controlBest(const StateVec& pose, const Room& control_room,
                     const DroneSelectorParams& params = selectorParams()) {
  RollingVoxelMap control_map(selectorWindow());
  observe(control_map, control_room);
  DroneSelector control(params);
  TestClock control_clock;
  settle(control, control_map, pose, control_clock);
  const SelectorAnswer control_answer =
      control.answer(control_map, pose, false, control_clock.advance(0.1));
  EXPECT_TRUE(control_answer.goal);
  return control_answer.goal ? control_answer.goal->state
                             : StateVec::Constant(NAN);
}

/// R, beyond door A, is re-dirtied every cycle beyond the budget. It
/// reaches every viewpoint dependency of A (they extend past x = 7.4), so
/// A's evaluations restart every cycle and are skipped, but not A's 8^3
/// chunk (x < 6.4), so cluster A stays reported. B's viewpoint
/// dependencies end before x = 4.8. B's floor changes once, so B must be
/// re-evaluated under the same overload.
void overloadElsewhere(const StateVec& pose, const Room& control_room) {
  RollingVoxelMap map(selectorWindow());
  observe(map, Room{});

  const StateVec B = controlBest(pose, control_room);
  EXPECT_LT(B.x(), -1.0);

  DroneSelector selector(selectorParams());
  TestClock clock;
  settle(selector, map, pose, clock);
  const Eigen::AlignedBox3d region_r(Eigen::Vector3d(6.6, -9.8, -4.2),
                                     Eigen::Vector3d(14.0, 9.8, 7.6));
  const Eigen::AlignedBox3d b_floor(Eigen::Vector3d(-5.0, -1.0, -0.2),
                                    Eigen::Vector3d(-4.0, 1.0, 0.0));
  int no_local_target_count_over_20_cycles = 0;
  bool waited = false;
  for (int i = 0; i < 20; ++i) {
    MapChange change = none(map);
    change.boxes.push_back(region_r);
    if (i == 0) change.boxes.push_back(b_floor);
    const SelectorReport report =
        selector.cycle(map, change, pose, clock.advance(0.1), checks(300));
    if (report.status == LocalStatus::kNoLocalTarget)
      ++no_local_target_count_over_20_cycles;
    if (report.status == LocalStatus::kWaitingForMap) waited = true;
    EXPECT_FALSE(report.complete);
  }
  EXPECT_TRUE(waited);  // B was unavailable while being re-evaluated.
  const SelectorAnswer answer =
      selector.answer(map, pose, false, clock.advance(0.1));
  ASSERT_TRUE(answer.goal);
  EXPECT_EQ(answer.goal->state, B);
  EXPECT_EQ(answer.report.status, LocalStatus::kMoving);
  EXPECT_FALSE(answer.report.complete);
  EXPECT_EQ(no_local_target_count_over_20_cycles, 0);
}

/// Nearer cluster A (5.5 m) than B (6.1 m), and 1.1 m from A's best
/// viewpoint: beyond the arrival radius.
const StateVec kNearA(0.3, 0.1, 1.5, 0.0);

// Re-dirtied every cycle: beyond door A, outside its 8^3 chunk (x < 6.4),
// reaching every viewpoint dependency of A (they extend past x = 7.4) and
// none of B's or C's (they end before x = 4.6).
const Eigen::AlignedBox3d kRestartA(Eigen::Vector3d(6.6, -1.0, 1.0),
                                    Eigen::Vector3d(7.0, 1.0, 2.0));
// Sustained frontier overload far outside the window, beyond every
// viewpoint dependency: more frontier work than any budget below.
const Eigen::AlignedBox3d kFarOverload(Eigen::Vector3d(60, 60, -4),
                                       Eigen::Vector3d(75, 75, 7.6));
// Changed once: reaches the admission regions of B and C, so both must be
// evaluated again.
const Eigen::AlignedBox3d kWestFloor(Eigen::Vector3d(-5.0, -1.0, -0.2),
                                     Eigen::Vector3d(-4.0, 1.0, 0.0));

/// Cycles `count` times under kFarOverload with A restarted every cycle and
/// `budget` checks per cycle. No cycle may report no_local_target.
void restartAUnderOverload(DroneSelector& selector,
                           const RollingVoxelMap& map, TestClock& clock,
                           int count, int budget) {
  int no_local_target = 0;
  for (int i = 0; i < count; ++i) {
    MapChange change = none(map);
    change.boxes.push_back(kRestartA);
    change.boxes.push_back(kFarOverload);
    if (i == 0) change.boxes.push_back(kWestFloor);
    const SelectorReport report =
        selector.cycle(map, change, kNearA, clock.advance(0.1), checks(budget));
    if (report.status == LocalStatus::kNoLocalTarget) ++no_local_target;
    EXPECT_FALSE(report.complete);
    EXPECT_FALSE(report.commitment);  // A is never certified.
  }
  EXPECT_EQ(no_local_target, 0);
}

/// Candidate work stays fair across clusters under sustained overload.
void fairCandidateWork() {
  // Three clusters needing work, A's restarted every cycle, and a budget
  // below one 64-ray slice: an exhausted call must not spend a turn, so B
  // and C, outside every pending region, both finish (review r1, F1). Which
  // cluster a turn-skipping scheduler starves depends on where its cursor
  // stands when the overload starts, so two cycles first start a varying
  // number of turns. The budgets cover all three positions: with the
  // fixture's cluster ids, a scheduler that spends a turn on an exhausted
  // call starves B and C after the 160-check shift.
  const Room room{true, true, 15, true};
  const StateVec near_b(-3.1, 0.1, 1.5, M_PI);
  const StateVec near_c(-3.1, -2.0, 1.5, M_PI);
  const StateVec b = controlBest(near_b, room);
  const StateVec c = controlBest(near_c, room);
  EXPECT_LT(b.x(), -1.0);
  EXPECT_LT(c.x(), -1.0);
  EXPECT_NE(b, c);
  RollingVoxelMap map(selectorWindow());
  observe(map, room);
  for (const int shift_budget : {0, 70, 100, 130, 160, 200, 230}) {
    SCOPED_TRACE("three clusters, A restarted, shift budget " +
                 std::to_string(shift_budget));
    DroneSelector selector(selectorParams());
    TestClock clock;
    settle(selector, map, kNearA, clock);
    for (int i = 0; i < 2; ++i) {
      MapChange change = none(map);
      change.boxes = {kRestartA, kFarOverload, kWestFloor};
      selector.cycle(map, change, kNearA, clock.advance(0.1),
                     checks(shift_budget));
    }
    restartAUnderOverload(selector, map, clock, 200, 60);
    const SelectorAnswer to_b =
        selector.answer(map, near_b, false, clock.advance(10.0));
    EXPECT_TRUE(to_b.goal);
    if (to_b.goal) {
      EXPECT_EQ(to_b.goal->state, b);
    }
    selector.resetSession();
    const SelectorAnswer to_c =
        selector.answer(map, near_c, false, clock.advance(10.0));
    EXPECT_TRUE(to_c.goal);
    if (to_c.goal) {
      EXPECT_EQ(to_c.goal->state, c);
    }
  }

  // Committed to A, restarted every cycle, with A's first verified visible
  // voxel beyond its turn: with a 10 degree sensor the first 30 of A's
  // voxels (y = -0.7 and -0.5) are outside the committed viewpoint's view.
  // The commitment's work takes fair turns, so B, needing evaluation,
  // still replaces the unverified A (review r1, F2).
  {
    SCOPED_TRACE("committed A restarted, narrow sensor");
    DroneSelectorParams narrow = selectorParams();
    narrow.viewpoint.horizontal_fov_rad = 10 * M_PI / 180;
    const StateVec narrow_b = controlBest(kNearA, Room{false, true}, narrow);
    RollingVoxelMap map(selectorWindow());
    observe(map, Room{});
    DroneSelector selector(narrow);
    TestClock clock;
    settle(selector, map, kNearA, clock);
    const SelectorAnswer committed =
        selector.answer(map, kNearA, false, clock.advance(0.1));
    ASSERT_TRUE(committed.goal);
    EXPECT_LT((committed.goal->state - kExpectedA).norm(), 1e-9);
    EXPECT_EQ(committed.goal->gain, 60);
    restartAUnderOverload(selector, map, clock, 200, 20);
    const SelectorAnswer answer =
        selector.answer(map, kNearA, false, clock.advance(0.1));
    ASSERT_TRUE(answer.goal);
    EXPECT_EQ(answer.goal->state, narrow_b);
    EXPECT_EQ(answer.goal_id, committed.goal_id + 1);
  }
}

TEST(DroneSelector, PendingElsewhere) {
  // Nearer B: B's work comes first by any order.
  {
    SCOPED_TRACE("near B");
    overloadElsewhere(StateVec(-3.1, 0.1, 1.5, M_PI), Room{});
  }
  // Nearer A: A's work, restarted by R every cycle and larger than the
  // budget, must not starve B's.
  {
    SCOPED_TRACE("near A");
    overloadElsewhere(kNearA, Room{false, true});
  }

  // Committed to A, whose own dependency is left pending: the unverified
  // commitment is withheld and B, clear of the pending region, replaces it.
  RollingVoxelMap map(selectorWindow());
  observe(map, Room{});
  DroneSelector selector(selectorParams());
  TestClock clock;
  settle(selector, map, kNearA, clock);
  const SelectorAnswer committed =
      selector.answer(map, kNearA, false, clock.advance(0.1));
  ASSERT_TRUE(committed.goal);
  EXPECT_LT((committed.goal->state - kExpectedA).norm(), 1e-9);
  EXPECT_GT(distance(committed.goal->state, kNearA), 1.0);
  // Just above A's dependencies (top z = 7.5) and east of B's (x < 4.6):
  // only the one-voxel halo, left pending, reaches A's.
  const double top = committed.goal->dependency.max().z();
  MapChange above = none(map);
  above.boxes.emplace_back(Eigen::Vector3d(4.8, -9, top + 0.1),
                           Eigen::Vector3d(9, 9, top + 0.3));
  const SelectorReport pending_a =
      selector.cycle(map, above, kNearA, clock.advance(0.1), checks(0));
  EXPECT_FALSE(pending_a.complete);
  EXPECT_FALSE(pending_a.commitment);
  EXPECT_EQ(pending_a.status, LocalStatus::kMoving);
  const SelectorAnswer replaced =
      selector.answer(map, kNearA, false, clock.advance(0.1));
  ASSERT_TRUE(replaced.goal);
  EXPECT_EQ(replaced.goal->state, controlBest(kNearA, Room{false, true}));
  EXPECT_EQ(replaced.goal_id, committed.goal_id + 1);
  EXPECT_EQ(replaced.report.status, LocalStatus::kMoving);

  fairCandidateWork();
}

TEST(DroneSelector, PoseJump) {
  RollingVoxelMap map(selectorWindow());
  observe(map, Room{});
  const StateVec jumped = kStart + StateVec(15, 0, 0, 0);

  // Detected by a request: no goal until a cycle has seen the new pose.
  DroneSelector selector(selectorParams());
  TestClock clock;
  settle(selector, map, kStart, clock);
  const SelectorAnswer committed =
      selector.answer(map, kStart, false, clock.advance(0.1));
  ASSERT_TRUE(committed.goal);
  const SelectorAnswer after_jump =
      selector.answer(map, jumped, false, clock.advance(0.1));
  EXPECT_FALSE(after_jump.goal);
  EXPECT_FALSE(after_jump.report.commitment);
  EXPECT_EQ(after_jump.report.status, LocalStatus::kWaitingForMap);
  const SelectorReport seen =
      selector.cycle(map, none(map), jumped, clock.advance(0.1), unlimited());
  EXPECT_FALSE(seen.commitment);
  const SelectorAnswer recommitted =
      selector.answer(map, jumped, false, clock.advance(0.1));
  ASSERT_TRUE(recommitted.goal);
  EXPECT_EQ(recommitted.goal_id, committed.goal_id + 1);

  // Detected by a cycle.
  DroneSelector timer(selectorParams());
  TestClock timer_clock;
  settle(timer, map, kStart, timer_clock);
  ASSERT_TRUE(timer.answer(map, kStart, false, timer_clock.advance(0.1)).goal);
  const SelectorReport jump_cycle = timer.cycle(
      map, none(map), jumped, timer_clock.advance(0.1), unlimited());
  EXPECT_FALSE(jump_cycle.commitment);
  EXPECT_EQ(jump_cycle.goal_id, 0u);

  // Flying at v_max is not a jump.
  DroneSelector flying(selectorParams());
  TestClock flying_clock;
  settle(flying, map, kStart, flying_clock);
  const SelectorAnswer flying_goal =
      flying.answer(map, kStart, false, flying_clock.advance(0.1));
  ASSERT_TRUE(flying_goal.goal);
  const SelectorReport flown =
      flying.cycle(map, none(map), kStart + StateVec(1, 0, 0, 0),
                   flying_clock.advance(1.0), unlimited());
  ASSERT_TRUE(flown.commitment);
  EXPECT_EQ(flown.goal_id, flying_goal.goal_id);
}

TEST(DroneSelector, EmptyCycles) {
  // A closed room: exhaustion is no_local_target, counted per complete
  // timer cycle only.
  RollingVoxelMap closed_map(selectorWindow());
  observe(closed_map, Room{false, false});
  DroneSelector closed(selectorParams());
  TestClock clock;
  const SelectorReport settled = settle(closed, closed_map, kStart, clock);
  EXPECT_EQ(settled.status, LocalStatus::kNoLocalTarget);
  const int base = settled.empty_cycles;
  EXPECT_GE(base, 1);
  MapChange somewhere = none(closed_map);
  somewhere.boxes.emplace_back(Eigen::Vector3d(-1, -1, 0.5),
                               Eigen::Vector3d(1, 1, 1.5));
  const SelectorReport incomplete = closed.cycle(
      closed_map, somewhere, kStart, clock.advance(0.1), checks(0));
  EXPECT_FALSE(incomplete.complete);
  EXPECT_EQ(incomplete.status, LocalStatus::kWaitingForMap);
  EXPECT_EQ(incomplete.empty_cycles, 0);
  SelectorReport report;
  for (int i = 0; i < 3; ++i)
    report = closed.cycle(closed_map, none(closed_map), kStart,
                          clock.advance(0.1), unlimited());
  EXPECT_TRUE(report.complete);
  EXPECT_EQ(report.status, LocalStatus::kNoLocalTarget);
  EXPECT_EQ(report.empty_cycles, 3);

  // A corridor too narrow for the dwell clearance: frontiers without an
  // admissible viewpoint are blocked, which is not exhaustion.
  RollingVoxelMap narrow_map(selectorWindow());
  observe(narrow_map, Room{true, false, 4});
  DroneSelector narrow(selectorParams());
  TestClock narrow_clock;
  settle(narrow, narrow_map, kStart, narrow_clock);
  const SelectorReport blocked = narrow.cycle(
      narrow_map, none(narrow_map), kStart, narrow_clock.advance(0.1),
      unlimited());
  EXPECT_TRUE(blocked.complete);
  EXPECT_EQ(blocked.status, LocalStatus::kBlocked);
  EXPECT_EQ(blocked.empty_cycles, 0);
  EXPECT_FALSE(
      narrow.answer(narrow_map, kStart, false, narrow_clock.advance(0.1))
          .goal);

  DroneSelectorParams unset;
  EXPECT_THROW(DroneSelector{unset}, std::invalid_argument);
}

TEST(DroneSelector, CoverageEligibilityChangesCommitmentWithoutDiscardingCachedWork) {
  RollingVoxelMap map(selectorWindow());
  observe(map, Room{});
  DroneSelector selector(selectorParams());
  TestClock clock;
  settle(selector, map, kStart, clock);
  const auto east = selector.answer(map, kStart, false, clock.advance(.1));
  ASSERT_TRUE(east.goal);
  ASSERT_GT(east.goal->state.x(), 0);
  selector.setEligibility([](const Eigen::Vector3d& p) { return p.x() < 0; });
  const auto west = selector.answer(map, kStart, false, clock.advance(.1));
  ASSERT_TRUE(west.goal);
  EXPECT_LT(west.goal->state.x(), 0);
  EXPECT_GT(west.goal_id, east.goal_id);
  selector.setEligibility([](const Eigen::Vector3d&) { return false; });
  const auto withheld = selector.answer(map, kStart, false, clock.advance(.1));
  EXPECT_FALSE(withheld.goal);
  EXPECT_EQ(withheld.report.empty_cycles, 0);
  selector.setEligibility({});
  EXPECT_TRUE(selector.answer(map, kStart, false, clock.advance(.1)).goal);
}

TEST(DroneSelector, PeerSeenSoftPenaltyPrefersUncoveredSide) {
  RollingVoxelMap map(selectorWindow());
  observe(map, Room{});
  DroneSelector selector(selectorParams());
  TestClock clock;
  settle(selector, map, kStart, clock);
  const auto initial = selector.answer(map, kStart, false, clock.advance(.1));
  ASSERT_TRUE(initial.goal);
  const bool initially_east = initial.goal->state.x() > 0;
  selector.resetSession();
  selector.setPeerSeen([=](const Eigen::Vector3d& p) {
    return initially_east ? (p.x() > 0) : (p.x() < 0);
  });
  const auto shifted = selector.answer(map, kStart, false, clock.advance(.1));
  ASSERT_TRUE(shifted.goal);
  EXPECT_NE(shifted.goal->state.x() > 0, initially_east);
}

TEST(DroneSelector, StalledCommitmentRetiresAfterTimeout) {
  RollingVoxelMap map(selectorWindow());
  observe(map, Room{});
  DroneSelector selector(selectorParams());
  TestClock clock;
  settle(selector, map, kStart, clock);
  const auto first = selector.answer(map, kStart, false, clock.advance(.1));
  ASSERT_TRUE(first.goal);
  // Seed progress clock, then sit stationary for 16 s (>= 15 s stall timeout).
  const auto held = selector.answer(map, kStart, false, clock.advance(1.0));
  ASSERT_TRUE(held.goal);
  EXPECT_EQ(held.goal_id, first.goal_id);
  const auto retired = selector.answer(map, kStart, false, clock.advance(16.0));
  ASSERT_TRUE(retired.goal);
  EXPECT_GT(retired.goal_id, first.goal_id);
  EXPECT_GT((retired.goal->state.head<3>() - first.goal->state.head<3>()).norm(), 1.4);
}

}  // namespace
}  // namespace mgg
