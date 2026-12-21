// The ROS-free local planning cycle the node and the replay runner share:
// session-fenced feedback, no-go zones, inputs in other frames re-transformed
// every cycle, and retained paths withdrawn when the map changes under them.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <optional>

#include <gtest/gtest.h>

#include "local_planner_scene.h"
#include "mgg_ros/local_path_conversions.h"
#include "mgg_ros/local_planning_core.h"

using namespace mgg;
using mgg_test::basePose;
using mgg_test::drivingPoint;

namespace {

std::chrono::steady_clock::time_point soon(double s = 1.0) {
  return std::chrono::steady_clock::now() +
         std::chrono::duration_cast<std::chrono::steady_clock::duration>(
             std::chrono::duration<double>(s));
}

/// Scans until the ground under the corridor ahead is certified.
void observe(LocalPlanningCore& core, const mgg_test::Corridor& corridor,
             const StateVec& base, int scans = 12) {
  core.onOdometry(base, 0);  // The corridor is level: its tilt measured upright.
  for (int i = 0; i < scans; ++i) core.onScan(corridor.odomScan(base), base);
}

LocalModeRequest follow(const std::string& session, const std::string& request,
                        const Eigen::Vector3d& goal,
                        const std::string& frame = {}) {
  LocalModeRequest r;
  r.session_id = session;
  r.request_id = request;
  r.mode = LocalMode::kFollowRoute;
  r.frame_id = frame;
  r.goal = goal;
  r.tolerance_m = 0.3;
  return r;
}

/// A lidar 0.6 m over the floor whose lowest ring dips 22.5 degrees, as the
/// robots' do: it never sees the floor within 1.45 m of itself, nor the
/// body band under its lowest ring. Rings fall every 0.1 m of floor out to
/// 12 m, then every 0.01 rad from 0.15 rad down to the walls and ceiling.
OdomScan blindScan(const mgg_test::Corridor& corridor, const StateVec& base) {
  OdomScan scan;
  scan.origin = mgg_test::lidarOrigin(base);
  const double height = scan.origin.z() - mgg_test::kFloorTop;
  std::vector<double> elevations;
  for (double range = height / std::tan(0.3927); range <= 12; range += 0.1)
    elevations.push_back(-std::atan2(height, range));
  for (double elevation = -0.15; elevation <= 0.3927; elevation += 0.01)
    elevations.push_back(elevation);
  mgg::test::SyntheticScene scene{corridor.solids};
  for (const double elevation : elevations) {
    for (int a = 0; a < 720; ++a) {
      const double azimuth = 2 * M_PI * (a + 0.5) / 720;
      const Eigen::Vector3d direction(std::cos(elevation) * std::cos(azimuth),
                                      std::cos(elevation) * std::sin(azimuth),
                                      std::sin(elevation));
      double nearest = std::numeric_limits<double>::infinity();
      for (const auto& solid : scene.solids) {
        const auto d = mgg::test::rayBoxDistance(scan.origin, direction, solid);
        if (d && *d < nearest) nearest = *d;
      }
      if (nearest <= 20) scan.points.push_back(scan.origin + nearest * direction);
    }
  }
  return scan;
}

/// Rays from `origin` down onto every 0.1 m of floor within 0.6 m along x
/// and across the corridor: a view from above, into what the robot's own
/// lidar cannot see.
OdomScan surveyScan(const mgg_test::Corridor& corridor,
                    const Eigen::Vector3d& origin) {
  OdomScan scan;
  scan.origin = origin;
  for (double x = origin.x() - 0.6; x <= origin.x() + 0.6; x += 0.1) {
    for (double y = -mgg_test::kWallY + 0.05; y < mgg_test::kWallY; y += 0.1) {
      const Eigen::Vector3d direction =
          (Eigen::Vector3d(x, y, mgg_test::kFloorTop) - origin).normalized();
      double nearest = std::numeric_limits<double>::infinity();
      for (const auto& solid : corridor.solids) {
        const auto d = mgg::test::rayBoxDistance(origin, direction, solid);
        if (d && *d < nearest) nearest = *d;
      }
      if (nearest <= 20) scan.points.push_back(origin + nearest * direction);
    }
  }
  return scan;
}

void observeBlind(LocalPlanningCore& core, const mgg_test::Corridor& corridor,
                  const StateVec& base, int scans = 2) {
  core.onOdometry(base);
  for (int i = 0; i < scans; ++i) core.onScan(blindScan(corridor, base), base);
}

/// The scene's parameters with a standing disk of `radius` (the lidar's
/// ground blind radius is 1.45 m).
LocalPlanningParams standingParams(double radius = 2.0) {
  auto params = mgg_test::sceneParams();
  params.hanging_root_edge_length_max = radius;
  return params;
}

/// The scene's parameters with the fleet's tilt limit (20 degrees): poses
/// its body has been in, level, need no terrain check.
LocalPlanningParams trackParams() {
  auto params = mgg_test::sceneParams();
  params.planning.max_footprint_tilt = 0.35;
  return params;
}

/// The executor driving `path` from `from` to `to` metres along it, every
/// 0.25 m: feedback, odometry and a blind scan at each step. Returns the
/// pose reached.
StateVec drive(LocalPlanningCore& core, const mgg_test::Corridor& corridor,
               const LocalPathPlan& path, double from, double to) {
  StateVec moved = basePose(0, 0);
  for (double progress = from + 0.25; progress <= to + 1e-9; progress += 0.25) {
    LocalFeedback feedback;
    feedback.session_id = path.session_id;
    feedback.epoch = core.epoch();
    feedback.sequence_id = path.sequence_id;
    feedback.executing = true;
    feedback.progress_m = progress;
    feedback.speed_mps = 0.6;
    core.onFeedback(feedback);
    const StateVec at = mgg_test::poseAt(path.poses, progress);
    moved = basePose(at.x(), at.y(), at[3]);
    core.onOdometry(moved);
    core.onScan(blindScan(corridor, moved), moved);
  }
  return moved;
}

int admittedCells(const LocalPlanningCore& core) {
  const auto cells = core.ground().occupancy();
  return static_cast<int>(std::count(cells.begin(), cells.end(), 0));
}

}  // namespace

TEST(LocalPlanningCore, CallbackProfilePartitionsInputsAndExcludesPlan) {
  LocalPlanningCore core(mgg_test::sceneParams());
  mgg_test::Corridor corridor;
  const auto base = basePose(0.1, 0.1);
  core.onOdometry(base);
  ASSERT_TRUE(core.setMode(follow("s", "r", drivingPoint(6.1, 0.1))).accepted);
  EXPECT_EQ(core.callbackProfile().total.calls, 0u);  // Live default is off.
  core.setGridProfiling(true);
  core.onScan(corridor.odomScan(base), base);
  const auto before = core.callbackProfile();
  EXPECT_EQ(before.total.calls, 1u);
  EXPECT_EQ(before.scan_insertion.calls, 1u);
  EXPECT_GT(before.scan_insertion.ns, 0u);
  EXPECT_GT(before.withdrawal.ns, 0u);
  EXPECT_GT(before.ground_repair.ns, 0u);
  EXPECT_LE(before.scan_insertion.ns + before.withdrawal.ns +
                before.ground_repair.ns + before.retained_validation.ns,
            before.total.ns);
  EXPECT_NEAR(before.inputPrepMs() + before.scan_insertion.ms() +
                  before.withdrawal.ms() + before.ground_repair.ms() +
                  before.retained_validation.ms(), before.total.ms(), 1e-8);
  core.plan(soon());
  const auto after = core.callbackProfile();
  EXPECT_EQ(after.total.ns, before.total.ns);
  EXPECT_EQ(after.scan_insertion.ns, before.scan_insertion.ns);
  EXPECT_EQ(after.withdrawal.ns, before.withdrawal.ns);
  EXPECT_EQ(after.ground_repair.ns, before.ground_repair.ns);
  EXPECT_EQ(after.retained_validation.ns, before.retained_validation.ns);
  core.clearCallbackProfile();
  EXPECT_EQ(core.callbackProfile().total.ns, 0u);
  EXPECT_EQ(core.callbackProfile().ground_repair.calls, 0u);
  core.onOdometry(base);
  EXPECT_EQ(core.callbackProfile().total.calls, 1u);
  EXPECT_EQ(core.callbackProfile().scan_insertion.calls, 0u);
}

TEST(LocalPlanningCore, FeedbackIsSessionFenced) {
  LocalPlanningCore core(mgg_test::sceneParams());
  ASSERT_TRUE(
      core.setMode(follow("s1", "r1", drivingPoint(6.1, 0.1))).accepted);
  LocalFeedback old_session_fb;
  old_session_fb.session_id = "s0";
  old_session_fb.epoch = core.epoch();
  old_session_fb.sequence_id = 1;
  old_session_fb.executing = true;
  old_session_fb.progress_m = 2.5;
  core.onFeedback(old_session_fb);
  EXPECT_EQ(core.progress(), 0.0);
  LocalFeedback old_epoch_fb = old_session_fb;
  old_epoch_fb.session_id = "s1";
  old_epoch_fb.epoch = core.epoch() + 1;
  core.onFeedback(old_epoch_fb);
  EXPECT_EQ(core.progress(), 0.0);
  LocalFeedback fb = old_epoch_fb;
  fb.epoch = core.epoch();
  fb.progress_m = 1.25;
  core.onFeedback(fb);
  EXPECT_DOUBLE_EQ(core.progress(), fb.progress_m);
  EXPECT_EQ(core.executingSequenceId(), 1u);
}

namespace {

/// The executor's reports as the node hears them, and the robot driven
/// along the paths it reports on.
struct Executor {
  LocalPlanningCore& core;
  const mgg_test::Corridor& corridor;
  std::string session;
  StateVec at;

  void report(const std::string& state, std::uint64_t sequence,
              double progress = 0) {
    mgg_msgs::msg::LocalPathFeedback msg;
    msg.session_id = session;
    msg.epoch = core.epoch();
    msg.sequence_id = sequence;
    msg.state = state;
    msg.progress_m = progress;
    core.onFeedback(fromFeedbackMsg(msg));
  }
  /// Drives `metres` of `path`, keeping the heading it has (as backing does).
  void drive(const LocalPathPlan& path, double metres) {
    for (double progress = 0.25; progress <= metres + 1e-9; progress += 0.25) {
      report("executing", path.sequence_id, progress);
      const StateVec on = mgg_test::poseAt(path.poses, progress);
      at = basePose(on.x(), on.y(), at[3]);
      observe(core, corridor, at, 1);
    }
  }
  /// Where it has stood, oldest first, each pose its odometry reported.
  std::vector<Eigen::Vector2d> track{};
  /// The least gap its body (the planning box's footprint) has left to the
  /// corridor's obstacle across x, over every pose and every turn on the spot.
  double nearest_gap = std::numeric_limits<double>::infinity();
  void measureGap(const StateVec& pose) {
    if (!corridor.obstacle) return;
    const Eigen::Vector3d half = core.params().robot.size / 2;
    const double front = pose.x() + half.x() * std::abs(std::cos(pose[3])) +
                         half.y() * std::abs(std::sin(pose[3]));
    nearest_gap = std::min(nearest_gap, corridor.obstacle->min().x() - front);
  }
  /// Drives `metres` of `path` as the controller does: facing along a
  /// forward path (turning on the spot to it first), keeping its heading
  /// on a reverse one.
  void follow(const LocalPathPlan& path, double metres) {
    if (track.empty()) track.push_back(at.head<2>());
    for (double progress = 0.25; progress <= metres + 1e-9; progress += 0.25) {
      report("executing", path.sequence_id, progress);
      const StateVec on = mgg_test::poseAt(path.poses, progress);
      const StateVec before = mgg_test::poseAt(path.poses, progress - 0.25);
      const double yaw = path.reverse.front()
                             ? at[3]
                             : std::atan2(on.y() - before.y(), on.x() - before.x());
      const double turn = std::remainder(yaw - at[3], 2 * M_PI);
      for (int k = 1; k <= 32; ++k)
        measureGap(basePose(at.x(), at.y(), at[3] + turn * k / 32));
      at = basePose(on.x(), on.y(), yaw);
      measureGap(at);
      track.push_back(at.head<2>());
      observe(core, corridor, at, 1);
    }
  }
  /// The farthest any pose of `path` lies from the track it has driven.
  double offTrack(const LocalPathPlan& path) const {
    double worst = 0;
    for (const auto& pose : path.poses) {
      double near = (pose.head<2>() - track.front()).norm();
      for (size_t i = 1; i < track.size(); ++i)
        near = std::min(near, mgg_test::segmentDistance(track[i - 1], track[i], pose.head<2>()));
      worst = std::max(worst, near);
    }
    return worst;
  }
};

double nearest(const LocalPathPlan& path, const Eigen::Vector2d& point) {
  double distance = std::numeric_limits<double>::infinity();
  for (const auto& pose : path.poses)
    distance = std::min(distance, (pose.head<2>() - point).norm());
  return distance;
}

/// The first answer to a report that a forward path did not move the robot:
/// a straight drive along its heading, ahead, a body length (LocalPlanner);
/// reported as not moving it either.
void straightDidNotMoveIt(LocalPlanningCore& core, Executor& robot) {
  const auto straight = core.plan(soon(5));
  ASSERT_TRUE(straight.path) << straight.reason << " / " << straight.straight_attempt;
  EXPECT_EQ(straight.reason, "straight out of where it did not move");
  EXPECT_EQ(straight.straight_attempt, "ahead");
  const auto& poses = straight.path->poses;
  EXPECT_FALSE(straight.path->reverse.front());
  EXPECT_NEAR((poses.back() - poses.front()).head<2>().norm(), core.params().robot.size.x(), 1e-6);
  for (const auto& pose : poses) EXPECT_NEAR(pose[3], poses.front()[3], 1e-9);
  robot.report("executing", straight.path->sequence_id);
  robot.report("blocked", straight.path->sequence_id);
}

}  // namespace

TEST(LocalPlanningCore, ABlockedReportSendsTheRobotStraightThenBackTheWayItCame) {
  // The executor's report of a robot that did not move as commanded:
  // nothing in the map changed, and the way on is certified.
  mgg_test::Corridor corridor;
  LocalPlanningCore core(mgg_test::sceneParams());
  core.setGroundRecheckBudget(5);
  Executor robot{core, corridor, "s1", basePose(0.1, 0.1)};
  observe(core, corridor, robot.at);
  ASSERT_TRUE(
      core.setMode(follow("s1", "r1", drivingPoint(9.1, 0.1))).accepted);
  const auto first = core.plan(soon(5));
  ASSERT_TRUE(first.path) << first.reason;
  robot.drive(*first.path, 2.0);
  const Eigen::Vector2d held = robot.at.head<2>();
  robot.report("blocked", first.path->sequence_id);
  straightDidNotMoveIt(core, robot);
  const auto back = core.plan(soon(5));
  ASSERT_TRUE(back.path) << back.reason << " / " << back.reverse_attempt;
  EXPECT_EQ(back.path->kind, LocalPathKind::kStart);
  EXPECT_TRUE(back.path->reverse.front());
  // Back the way it came, to the planner's refuge: more than a body length
  // (1.0 m) from where it stood. Measured as the rule measures it, not along
  // x: a first path 0.8 degrees off the corridor's axis put the track sample
  // the rule takes 1.00001 m away, 0.9999 m of it along x.
  EXPECT_LT(back.path->poses.back().x(), held.x());
  EXPECT_GT((back.path->poses.back().head<2>() - held).norm(), 1.0);
  // The way back did not move it either: the next path leads on, and an
  // operator's route is not held away from where the robot did not move.
  robot.report("executing", back.path->sequence_id);
  robot.report("blocked", back.path->sequence_id);
  const auto on = core.plan(soon(5));
  ASSERT_TRUE(on.path) << on.reason;
  EXPECT_FALSE(on.path->reverse.front());
  EXPECT_GT(on.path->poses.back().x(), held.x() + 1.0);
  EXPECT_LT(nearest(*on.path, held), 0.05);
}

TEST(LocalPlanningCore, ExplorationKeepsABodysRadiusFromWhereTheRobotDidNotMove) {
  // What held it is under the map's resolution: the same path would lead
  // into it again (SubT's ramp foot, 2026-11-14).
  mgg_test::Corridor corridor;
  LocalPlanningCore core(mgg_test::sceneParams());
  core.setGroundRecheckBudget(5);
  Executor robot{core, corridor, "s1", basePose(0.1, 0.1)};
  observe(core, corridor, robot.at);
  auto request = follow("s1", "r1", Eigen::Vector3d::Zero());
  request.mode = LocalMode::kExplore;
  ASSERT_TRUE(core.setMode(request).accepted);
  LocalGuidance guidance;
  guidance.session_id = "s1";
  guidance.sequence_id = 1;
  guidance.kind = GuidanceKind::kTarget;
  guidance.target = drivingPoint(7.1, 0.1);
  guidance.route = {drivingPoint(0.1, 0.1), guidance.target};
  core.setGuidance(guidance);
  const auto first = core.plan(soon(5));
  ASSERT_TRUE(first.path) << first.reason;
  robot.drive(*first.path, 2.0);
  const Eigen::Vector2d held = robot.at.head<2>();
  EXPECT_LT(nearest(*first.path, held), 0.15);
  robot.report("blocked", first.path->sequence_id);
  straightDidNotMoveIt(core, robot);
  const auto back = core.plan(soon(5));
  ASSERT_TRUE(back.path) << back.reason << " / " << back.reverse_attempt;
  ASSERT_TRUE(back.path->reverse.front());
  robot.drive(*back.path, mgg_test::pathLength(back.path->poses));
  robot.report("idle", 0);
  const auto round = core.plan(soon(5));
  ASSERT_TRUE(round.path) << round.reason << " / " << round.blocked_cause;
  EXPECT_FALSE(round.path->reverse.front());
  EXPECT_GE(nearest(*round.path, held),
            mgg_test::sceneParams().robot.turningRadius() - 1e-6);
  EXPECT_GT(round.path->poses.back().x(), held.x() + 1.0);
  // An operator's route from here is not held away from it.
  ASSERT_TRUE(
      core.setMode(follow("s2", "r2", drivingPoint(7.1, 0.1))).accepted);
  const auto route = core.plan(soon(5));
  ASSERT_TRUE(route.path) << route.reason;
  EXPECT_LT(nearest(*route.path, held), 0.3);
}

TEST(LocalPlanningCore, AStraightDriveOutIsNotHeldAwayFromWhereTheRobotHadNotMovedJustBefore) {
  // Astride a rail a Bunker jams every 0.5 to 1 m as it creeps along it;
  // each spot kept exploration a turning radius away, so the straight drive
  // out of the newest spot, ahead and back, met an earlier one: refused
  // "no_go_zone" 1137 cycles of 1383 (fleet6-integ13 r1 robot_1 573 running,
  // rails at y -39.6 and -20, 2026-11-22).
  mgg_test::Corridor corridor;
  LocalPlanningCore core(mgg_test::sceneParams());
  core.setGroundRecheckBudget(5);
  Executor robot{core, corridor, "s1", basePose(0.1, 0.1)};
  observe(core, corridor, robot.at);
  auto request = follow("s1", "r1", Eigen::Vector3d::Zero());
  request.mode = LocalMode::kExplore;
  ASSERT_TRUE(core.setMode(request).accepted);
  LocalGuidance guidance;
  guidance.session_id = "s1";
  guidance.sequence_id = 1;
  guidance.kind = GuidanceKind::kTarget;
  guidance.target = drivingPoint(7.1, 0.1);
  guidance.route = {drivingPoint(0.1, 0.1), guidance.target};
  core.setGuidance(guidance);
  const auto first = core.plan(soon(5));
  ASSERT_TRUE(first.path) << first.reason;
  robot.drive(*first.path, 2.0);
  const Eigen::Vector2d held = robot.at.head<2>();
  robot.report("blocked", first.path->sequence_id);
  straightDidNotMoveIt(core, robot);
  const auto back = core.plan(soon(5));
  ASSERT_TRUE(back.path) << back.reason << " / " << back.reverse_attempt;
  ASSERT_TRUE(back.path->reverse.front());
  robot.drive(*back.path, mgg_test::pathLength(back.path->poses));
  robot.report("idle", 0);
  const auto round = core.plan(soon(5));
  ASSERT_TRUE(round.path) << round.reason << " / " << round.blocked_cause;
  ASSERT_FALSE(round.path->reverse.front());
  // It jams again short of the first spot, facing it: the straight drive
  // ahead passes within a turning radius of where it first did not move.
  robot.drive(*round.path, 0.25);
  const double gap = (held - robot.at.head<2>()).norm();
  ASSERT_GT(gap, core.params().robot.turningRadius());
  ASSERT_LT(gap, core.params().robot.size.x());
  robot.report("blocked", round.path->sequence_id);
  const auto out = core.plan(soon(5));
  ASSERT_TRUE(out.path) << out.reason << " / " << out.straight_attempt;
  EXPECT_EQ(out.reason, "straight out of where it did not move");
  EXPECT_EQ(out.straight_attempt, "ahead");
  // Exploration still keeps a turning radius from the newest spot.
  robot.report("executing", out.path->sequence_id);
  robot.report("blocked", out.path->sequence_id);
  const auto away = core.plan(soon(5));
  ASSERT_TRUE(away.path) << away.reason << " / " << away.reverse_attempt;
  robot.drive(*away.path, mgg_test::pathLength(away.path->poses));
  robot.report("idle", 0);
  const Eigen::Vector2d newest = mgg_test::poseAt(round.path->poses, 0.25).head<2>();
  const auto next = core.plan(soon(5));
  ASSERT_TRUE(next.path) << next.reason << " / " << next.blocked_cause;
  EXPECT_GE(nearest(*next.path, newest), core.params().robot.turningRadius() - 1e-6);
}

TEST(LocalPlanningCore, ARobotStillInTheSpotItDidNotMoveAtIsBackedOutOfIt) {
  // A disc centred where the report found the robot refused its way back
  // whenever the robot had since settled or crept past that centre: fleet
  // robot_3 stood wedged for the disc's whole 300 s, its back-out refused
  // "no_go_zone" 581 cycles running, and backed out 0.9 m the cycle the
  // disc was forgotten (SubT, fleet6-integ1-r1, 679.8 to 979.8 s); integ2's
  // robot_4 had crept 0.4 m on.
  for (const double crept : {1e-4, 0.02, 0.4}) {
    SCOPED_TRACE(crept);
    mgg_test::Corridor corridor;
    LocalPlanningCore core(mgg_test::sceneParams());
    core.setGroundRecheckBudget(5);
    Executor robot{core, corridor, "s1", basePose(0.1, 0.1)};
    observe(core, corridor, robot.at);
    auto request = follow("s1", "r1", Eigen::Vector3d::Zero());
    request.mode = LocalMode::kExplore;
    ASSERT_TRUE(core.setMode(request).accepted);
    LocalGuidance guidance;
    guidance.session_id = "s1";
    guidance.sequence_id = 1;
    guidance.kind = GuidanceKind::kTarget;
    guidance.target = drivingPoint(7.1, 0.1);
    guidance.route = {drivingPoint(0.1, 0.1), guidance.target};
    core.setGuidance(guidance);
    const auto first = core.plan(soon(5));
    ASSERT_TRUE(first.path) << first.reason;
    robot.drive(*first.path, 2.0);
    robot.report("blocked", first.path->sequence_id);
    const Eigen::Vector2d held = robot.at.head<2>();
    robot.at.x() += crept;
    observe(core, corridor, robot.at, 1);
    straightDidNotMoveIt(core, robot);
    const auto back = core.plan(soon(5));
    ASSERT_TRUE(back.path) << "crept " << crept << ": " << back.reason << " / "
                           << back.blocked_cause << " / " << back.reverse_attempt;
    EXPECT_TRUE(back.path->reverse.front()) << "crept " << crept;
    EXPECT_LT(back.path->poses.back().x(), held.x() - 0.5) << "crept " << crept;
  }
}

TEST(LocalPlanningCore, StandingOnRefusedTerrainIsABlockedReport) {
  // Every way to where it is sent refused for the terrain under its own
  // footprint, the robot found the same every cycle and stood: mid-ramp
  // 173 s, among rocks 182 s, on the lower level from 551 s to the end of
  // a fleet run (SubT, 2026-11-14). It is backed out the way it came, as
  // where it did not move as commanded, once for the spot.
  mgg_test::Corridor corridor;
  // The floor ends at x = 3.1 (its end face mid-voxel, in the lip's own
  // column): beyond, a pit seen to its floor 6 m down, which runs on under
  // the lip so that every ray into the pit returns.
  corridor.solids[0] = Eigen::AlignedBox3d(
      Eigen::Vector3d(-30, -10, mgg_test::kFloorTop - 0.2),
      Eigen::Vector3d(3.1, 10, mgg_test::kFloorTop));
  corridor.solids.emplace_back(Eigen::Vector3d(-30, -10, mgg_test::kFloorTop - 6.2),
                               Eigen::Vector3d(40, 10, mgg_test::kFloorTop - 6.0));
  LocalPlanningCore core(trackParams());
  core.setGroundRecheckBudget(5);
  Executor robot{core, corridor, "s1", basePose(1.0, 0.1)};
  observe(core, corridor, robot.at);
  // Driven up to it: its nose 0.25 m from the pit, with room to turn.
  for (double x = 1.1; x <= 2.45 + 1e-9; x += 0.1) {
    robot.at = basePose(std::min(x, 2.45), 0.1);
    observe(core, corridor, robot.at, 1);
  }
  robot.at = basePose(2.45, 0.1);
  observe(core, corridor, robot.at);
  // The pit seen into from above, as scans on the way in see into one.
  for (int i = 0; i < 3; ++i)
    core.onScan(surveyScan(corridor, Eigen::Vector3d(3.7, 0.1, 1.0)), robot.at);
  observe(core, corridor, robot.at, 2);
  // Exploring on its own: all there is to gain lies back the way it came,
  // a turn on the spot away, and the turn swings its nose within the drop
  // margin. (Sent to a goal behind it, it is first turned to look.)
  auto request = follow("s1", "r1", Eigen::Vector3d::Zero());
  request.mode = LocalMode::kExplore;
  ASSERT_TRUE(core.setMode(request).accepted);
  const auto stood = core.plan(soon(5));
  std::string verdicts;  // of the columns from x = 2.9 on, along the robot's line
  for (double x = 2.9; x < 4.0; x += 0.2)
    verdicts += std::to_string(static_cast<int>(core.ground().verdict({x, 0.1}))) + " ";
  ASSERT_EQ(core.ground().verdict({3.3, 0.1}), GroundVerdict::kRefusedDrop) << verdicts;
  ASSERT_FALSE(stood.path)
      << (stood.path->reverse.front() ? "backed out unprompted" : "a forward path") << ": "
      << stood.path->poses.size() << " poses from " << stood.path->poses.front().transpose()
      << " to " << stood.path->poses.back().transpose() << "; " << stood.reason << " / "
      << stood.blocked_cause << "; flag " << stood.stands_on_refused_terrain << "; refused "
      << (stood.refusals ? stood.refusals->uncertified : 0) << ", unrouted "
      << (stood.refusals ? stood.refusals->unrouted : 0) << "; verdicts " << verdicts;
  ASSERT_TRUE(stood.stands_on_refused_terrain)
      << stood.reason << " / " << stood.blocked_cause << ", terrain here "
      << (stood.refusals ? stood.refusals->terrain_here : 0) << " of "
      << (stood.refusals ? stood.refusals->uncertified : 0);
  const auto back = core.plan(soon(5));
  ASSERT_TRUE(back.path) << back.reason << " / " << back.reverse_attempt;
  EXPECT_TRUE(back.path->reverse.front());
  EXPECT_LT(back.path->poses.back().x(), robot.at.x() - 1.0);
  // The way back does not move it either, and is not tried again; nor is
  // the spot reported a second time: it stands, with no way on.
  robot.report("executing", back.path->sequence_id);
  robot.report("blocked", back.path->sequence_id);
  for (int cycle = 0; cycle < 2; ++cycle) {
    const auto again = core.plan(soon(5));
    EXPECT_FALSE(again.path) << "cycle " << cycle;
    EXPECT_TRUE(again.stands_on_refused_terrain) << "cycle " << cycle;
    EXPECT_EQ(again.status, LocalStatus::kBlocked);
  }
}

TEST(LocalPlanningCore, ExplorationTriesASpotAgainOnceItIsForgotten) {
  // A report where nothing holds the robot must not close a tunnel for
  // good: after kBlockedForgetS the way through is planned again.
  mgg_test::Corridor corridor;
  LocalPlanningCore core(mgg_test::sceneParams());
  core.setGroundRecheckBudget(5);
  Executor robot{core, corridor, "s1", basePose(0.1, 0.1)};
  observe(core, corridor, robot.at);
  auto request = follow("s1", "r1", Eigen::Vector3d::Zero());
  request.mode = LocalMode::kExplore;
  ASSERT_TRUE(core.setMode(request).accepted);
  LocalGuidance guidance;
  guidance.session_id = "s1";
  guidance.sequence_id = 1;
  guidance.kind = GuidanceKind::kTarget;
  guidance.target = drivingPoint(7.1, 0.1);
  guidance.route = {drivingPoint(0.1, 0.1), guidance.target};
  core.setGuidance(guidance);
  const auto first = core.plan(soon(5));
  ASSERT_TRUE(first.path) << first.reason;
  robot.drive(*first.path, 2.0);
  const Eigen::Vector2d held = robot.at.head<2>();
  robot.report("blocked", first.path->sequence_id);
  straightDidNotMoveIt(core, robot);
  const auto back = core.plan(soon(5));
  ASSERT_TRUE(back.path) << back.reason << " / " << back.reverse_attempt;
  robot.drive(*back.path, mgg_test::pathLength(back.path->poses));
  robot.report("idle", 0);
  core.setBlockedForget(0);
  const auto again = core.plan(soon(5));
  ASSERT_TRUE(again.path) << again.reason << " / " << again.blocked_cause;
  EXPECT_FALSE(again.path->reverse.front());
  EXPECT_LT(nearest(*again.path, held), 0.3);
}

TEST(LocalPlanningCore, ExplorationKeepsABodysRadiusFromWhereAnotherRobotDidNotMove) {
  mgg_test::Corridor corridor;
  LocalPlanningCore core(mgg_test::sceneParams());
  core.setGroundRecheckBudget(5);
  Executor robot{core, corridor, "s1", basePose(0.1, 0.1)};
  observe(core, corridor, robot.at);
  auto request = follow("s1", "r1", Eigen::Vector3d::Zero());
  request.mode = LocalMode::kExplore;
  ASSERT_TRUE(core.setMode(request).accepted);
  LocalGuidance guidance;
  guidance.session_id = "s1";
  guidance.sequence_id = 1;
  guidance.kind = GuidanceKind::kTarget;
  guidance.target = drivingPoint(7.1, 0.1);
  guidance.route = {drivingPoint(0.1, 0.1), guidance.target};
  core.setGuidance(guidance);
  // Straight on first: nothing is known of the spot at (3.1, 0.1).
  const Eigen::Vector2d spot(3.1, 0.1);
  const auto straight = core.plan(soon(5));
  ASSERT_TRUE(straight.path) << straight.reason;
  EXPECT_LT(nearest(*straight.path, spot), 0.15);
  EXPECT_TRUE(core.blockedSpots().empty());
  // Another robot, no narrower, was blocked there and keeps away for 200 s
  // more: so does this one, as from a spot of its own.
  core.setSharedBlocked({Eigen::Vector3d(spot.x(), spot.y(), 200)});
  const auto round = core.plan(soon(5));
  ASSERT_TRUE(round.path) << round.reason << " / " << round.blocked_cause;
  EXPECT_GE(nearest(*round.path, spot),
            mgg_test::sceneParams().robot.turningRadius() - 1e-6);
  EXPECT_GT(round.path->poses.back().x(), spot.x() + 1.0);
  // Its time over: straight on again.
  core.setSharedBlocked({Eigen::Vector3d(spot.x(), spot.y(), 0)});
  const auto again = core.plan(soon(5));
  ASSERT_TRUE(again.path) << again.reason;
  EXPECT_LT(nearest(*again.path, spot), 0.3);
  // This robot's own spot is told with the seconds it is still kept away from.
  robot.drive(*again.path, 2.0);
  robot.report("blocked", again.path->sequence_id);
  const auto own = core.blockedSpots();
  ASSERT_EQ(own.size(), 1u);
  EXPECT_NEAR((own[0].head<2>() - robot.at.head<2>()).norm(), 0, 1e-6);
  EXPECT_GT(own[0].z(), kBlockedForgetS - 5);
}

TEST(LocalPlanningCore, ARobotGivingWayKeepsThePeerGapAndBacksOnlyAlongItsTrack) {
  // SwarmDeck's give-way (adapters/local_execution.py): a robot standing
  // with no way on before a robot of lower id reports BLOCKED and names no
  // path (sequence 0), again each time the other has come on. Driven as the
  // controller drives it (facing along a forward path, turning on the spot
  // to it first), its body never comes nearer the other than the gap the
  // fleet keeps between robots, through every turn, and each back-out,
  // reported or its own (no room to turn toward a way that sets off behind
  // it), is a certified reverse path along its own track.
  // Driven without turning, the robot passed or failed the old form of this
  // test by which side of a lattice column a sideways creep left it: integ6
  // stood blocked 6 cm in front of one, the straightened creep backed out
  // 4 cm behind one (2026-11-20).
  // SwarmDeck's peer guard (adapters/peer_separation.py): the required centre
  // gap is both half-lengths plus DEFAULT_GAP_MARGIN_M, 0.1 m between bodies.
  constexpr double kPeerGapM = 0.1;
  mgg_test::Corridor corridor;
  LocalPlanningCore core(mgg_test::sceneParams());
  core.setGroundRecheckBudget(5);
  Executor robot{core, corridor, "s1", basePose(0.1, 0.1)};
  observe(core, corridor, robot.at);
  ASSERT_TRUE(
      core.setMode(follow("s1", "r1", drivingPoint(12.1, 0.1))).accepted);
  const auto first = core.plan(soon(5));
  ASSERT_TRUE(first.path) << first.reason;
  robot.follow(*first.path, 4.0);
  robot.report("idle", 0);
  // The other robot, filling the corridor from wall to wall 2 m ahead.
  corridor.obstacle = Eigen::AlignedBox3d(
      Eigen::Vector3d(robot.at.x() + 2.0, -mgg_test::kWallY,
                      mgg_test::kFloorTop),
      Eigen::Vector3d(robot.at.x() + 3.0, mgg_test::kWallY,
                      mgg_test::kFloorTop + 0.6));
  observe(core, corridor, robot.at);
  // Called with a published reverse path.
  const auto backs_along_its_track = [&](const LocalPathPlan& back, const std::string& reason,
                                         const std::string& when) {
    EXPECT_EQ(reason, "certified local path") << when;
    EXPECT_LT(robot.offTrack(back), 0.01) << when;
  };
  const auto keeps_the_gap = [&](const std::string& when) {
    EXPECT_GE(robot.nearest_gap, kPeerGapM) << when << " at " << robot.at.transpose();
  };
  // It drives on as far as it can. It does not then stand with no way on
  // (KNOWN_GAPS 36): with no room to turn before the other, which fills the
  // way, it shuttles between its own no-room back-out (a reverse path along
  // its track) and a forward creep toward the other again, a path every
  // cycle. This states what the planner does today (fleet-integ7 with
  // fleet-smooth2's straightening, 83bb587, 2026-11-20); the gap and the
  // track hold through it.
  int back_outs = 0, creeps_after_a_back_out = 0;
  for (int cycle = 0; cycle < 8; ++cycle) {
    const std::string when = "cycle " + std::to_string(cycle);
    const auto shuttle = core.plan(soon(5));
    ASSERT_TRUE(shuttle.path) << when << ": " << shuttle.reason << " / " << shuttle.blocked_cause;
    if (shuttle.path->reverse.front()) {
      backs_along_its_track(*shuttle.path, shuttle.reason, when);
      ++back_outs;
    } else if (back_outs > 0) {
      ++creeps_after_a_back_out;
    }
    robot.follow(*shuttle.path, mgg_test::pathLength(shuttle.path->poses));
    robot.report("idle", 0);
    keeps_the_gap(when);
  }
  EXPECT_GE(back_outs, 2);
  EXPECT_GE(creeps_after_a_back_out, 2);
  // Each report backs it out the way it came: most of a body length from
  // where it stood each time, and a body length further from the other
  // after two.
  const double held = robot.at.x();
  for (int round = 0; round < 2; ++round) {
    const std::string when = "round " + std::to_string(round);
    const StateVec stood = robot.at;
    robot.report("blocked", 0);
    const auto back = core.plan(soon(5));
    ASSERT_TRUE(back.path) << when << ": " << back.reason << " / " << back.reverse_attempt;
    ASSERT_TRUE(back.path->reverse.front()) << when;
    backs_along_its_track(*back.path, back.reason, when);
    robot.follow(*back.path, mgg_test::pathLength(back.path->poses));
    robot.report("idle", 0);
    keeps_the_gap(when);
    EXPECT_GT((robot.at - stood).head<2>().norm(), 0.8) << when;
    EXPECT_LT(robot.at.x(), stood.x()) << when;
  }
  EXPECT_LT(robot.at.x(), held - 0.9);
}

TEST(LocalPlanningCore, ARobotParkedOnItsTrackSinceIsNotDrivenInto) {
  // Sent back over its own track, where another robot has parked across
  // the corridor since it drove there, no pose it is sent to puts its body
  // into the other's (fleet6-integ7-r2: a Bunker going home drove into one
  // parked on its track, 2026-11-20).
  // With the body two map cells short, fleet-integ8 sends it to a pose
  // 0.17 m into the other (2026-11-20).
  mgg_test::Corridor corridor;
  LocalPlanningCore core(mgg_test::sceneParams());
  core.setGroundRecheckBudget(5);
  Executor robot{core, corridor, "s1", basePose(0.1, 0.1)};
  observe(core, corridor, robot.at);
  ASSERT_TRUE(
      core.setMode(follow("s1", "r1", drivingPoint(6.1, 0.1))).accepted);
  const auto out = core.plan(soon(5));
  ASSERT_TRUE(out.path) << out.reason;
  robot.follow(*out.path, 4.0);
  robot.report("idle", 0);
  // The other robot, from wall to wall, its face 1.15 m behind the tail.
  const double tail = robot.at.x() - 0.5;
  corridor.obstacle = Eigen::AlignedBox3d(
      Eigen::Vector3d(tail - 2.15, -mgg_test::kWallY, mgg_test::kFloorTop),
      Eigen::Vector3d(tail - 1.15, mgg_test::kWallY, mgg_test::kFloorTop + 0.6));
  observe(core, corridor, robot.at);
  ASSERT_TRUE(
      core.setMode(follow("s2", "r2", drivingPoint(-3.9, 0.1))).accepted);
  const Eigen::Vector3d body = core.params().robot.physicalSize();
  const auto gap = [&](const StateVec& pose) {
    const double reach = body.x() / 2 * std::abs(std::cos(pose[3])) +
                         body.y() / 2 * std::abs(std::sin(pose[3]));
    return pose.x() - reach - corridor.obstacle->max().x();
  };
  for (int cycle = 0; cycle < 6; ++cycle) {
    const auto result = core.plan(soon(5));
    if (!result.path) continue;
    for (const auto& pose : result.path->poses)
      EXPECT_GE(gap(pose), 0.0) << "cycle " << cycle << " pose " << pose.transpose();
    robot.follow(*result.path, mgg_test::pathLength(result.path->poses));
    robot.report("idle", 0);
  }
}

TEST(LocalPlanningCore, ItsWayBackThroughAPassageItDroveOutOfSightOfStaysOpen) {
  // A passage 2 cm narrower than the body, which its map has it driving
  // through with its outline 1 cm into each wall (the map's error: drift,
  // rounding). The robot drives on 10 m, out of its map's window, and is
  // sent back along its track: the walls, seen again, are the same walls
  // its body met. (A way back more than 0.1 m off the track is not a pose
  // its body has been in, and is checked in full: driven 0.12 m off the
  // lattice's line, the way back the lattice offered is.)
  mgg_test::Corridor corridor;
  corridor.solids.emplace_back(Eigen::Vector3d(2, 0.29, mgg_test::kFloorTop),
                               Eigen::Vector3d(4, mgg_test::kWallY, 2.1));
  corridor.solids.emplace_back(Eigen::Vector3d(2, -mgg_test::kWallY, mgg_test::kFloorTop),
                               Eigen::Vector3d(4, -0.29, 2.1));
  LocalPlanningCore core(trackParams());
  core.setGroundRecheckBudget(5);
  Executor robot{core, corridor, "s1", basePose(0.1, 0.0)};
  observe(core, corridor, robot.at);
  for (double x = 0.1; x <= 14.1 + 1e-9; x += 0.1) {
    robot.at = basePose(x, 0.0);
    robot.track.push_back(robot.at.head<2>());
    observe(core, corridor, robot.at, 1);
  }
  observe(core, corridor, robot.at);
  ASSERT_TRUE(
      core.setMode(follow("s1", "r1", drivingPoint(-3.9, 0.0))).accepted);
  std::string why;
  for (int cycle = 0; cycle < 16 && robot.at.x() > 1.5; ++cycle) {
    const auto result = core.plan(soon(5));
    if (!result.path) {
      why = result.reason + " / " + result.blocked_cause;
      continue;
    }
    robot.follow(*result.path, mgg_test::pathLength(result.path->poses));
    robot.report("idle", 0);
  }
  EXPECT_LT(robot.at.x(), 1.5) << why;
}

TEST(LocalPlanningCore, NoGoZonesBlockPath) {
  mgg_test::Corridor corridor;
  const StateVec base = basePose(0.1, 0.1);
  const Eigen::Vector2d zone(3.1, 0.1);
  const double reach = 0.8;
  LocalPlanningCore core(mgg_test::sceneParams());
  observe(core, corridor, base);
  ASSERT_TRUE(
      core.setMode(follow("s1", "r1", drivingPoint(6.1, 0.1))).accepted);
  const auto open = core.plan(soon());
  ASSERT_TRUE(open.path) << open.reason;
  // The straight corridor route runs through the zone.
  ASSERT_TRUE(mgg_test::pathCrosses(open.path->poses, zone, reach));

  NoGoZones zones;
  zones.set({zone}, reach);
  core.setNoGoZones(zones);
  ASSERT_TRUE(
      core.setMode(follow("s2", "r2", drivingPoint(6.1, 0.1))).accepted);
  const auto result = core.plan(soon());
  ASSERT_TRUE(result.path) << result.reason;
  EXPECT_FALSE(mgg_test::pathCrosses(result.path->poses, zone, reach));
}

TEST(LocalPlanningCore, GoalFramesFollowTransforms) {
  mgg_test::Corridor corridor;
  const StateVec base = basePose(0.1, 0.1);
  LocalPlanningCore core(mgg_test::sceneParams());
  observe(core, corridor, base);

  // An empty frame is the odometry frame; no lookup is needed.
  ASSERT_TRUE(
      core.setMode(follow("s1", "r1", drivingPoint(5.1, 0.1))).accepted);
  const auto odom_goal = core.plan(soon());
  ASSERT_TRUE(odom_goal.path) << odom_goal.reason;
  EXPECT_TRUE(odom_goal.path->reaches_goal);
  EXPECT_LT((odom_goal.path->poses.back().head<2>() - Eigen::Vector2d(5.1, 0.1))
                .norm(),
            0.31);

  // A map-frame goal moves with a later map-to-odometry correction.
  Eigen::Isometry3d odom_T_map = Eigen::Isometry3d::Identity();
  bool have_map = true;
  core.setFrameLookup(
      [&](const std::string& frame) -> std::optional<Eigen::Isometry3d> {
        if (frame != "map" || !have_map) return std::nullopt;
        return odom_T_map;
      });
  ASSERT_TRUE(
      core.setMode(follow("s2", "r2", drivingPoint(5.1, 0.1), "map")).accepted);
  const auto before = core.plan(soon());
  ASSERT_TRUE(before.path) << before.reason;
  EXPECT_LT(
      (before.path->poses.back().head<2>() - Eigen::Vector2d(5.1, 0.1)).norm(),
      0.31);
  odom_T_map.translation() = Eigen::Vector3d(0, 1.0, 0);
  const auto after = core.plan(soon());
  ASSERT_TRUE(after.path) << after.reason;
  EXPECT_TRUE(after.path->reaches_goal);
  EXPECT_LT(
      (after.path->poses.back().head<2>() - Eigen::Vector2d(5.1, 1.1)).norm(),
      0.31);

  // No transform: blocked, naming the frame, for goals and for no-go zones.
  have_map = false;
  const auto missing = core.plan(soon());
  EXPECT_FALSE(missing.path);
  EXPECT_EQ(missing.status, LocalStatus::kBlocked);
  EXPECT_EQ(missing.reason, "no_transform:map");
  ASSERT_TRUE(
      core.setMode(follow("s3", "r3", drivingPoint(5.1, 0.1))).accepted);
  NoGoZones zones;
  zones.set({Eigen::Vector2d(20, 20)}, 0.5);
  core.setNoGoZones(zones, "map");
  const auto zones_missing = core.plan(soon());
  EXPECT_FALSE(zones_missing.path);
  EXPECT_EQ(zones_missing.status, LocalStatus::kBlocked);
  EXPECT_EQ(zones_missing.reason, "no_transform:map");
}

TEST(LocalPlanningCore, TwoDimensionalObjectiveReachesGoal) {
  mgg_test::Corridor corridor;
  const StateVec base = basePose(0.1, 0.1);
  LocalPlanningCore core(mgg_test::sceneParams());
  observe(core, corridor, base);
  // As the adapter sends a 2-D objective: seeded at the robot's current
  // altitude (its base), never pre-projected to the driving height.
  const Eigen::Vector3d objective(5.1, 0.1, mgg_test::kBaseZ);
  ASSERT_TRUE(core.setMode(follow("s1", "r1", objective)).accepted);
  const auto result = core.plan(soon());
  ASSERT_TRUE(result.path) << result.reason;
  EXPECT_TRUE(result.path->reaches_goal);
  EXPECT_NEAR(result.path->poses.back().z(), mgg_test::kDrivingZ, 1e-9);
  EXPECT_LT(
      (result.path->poses.back().head<2>() - objective.head<2>()).norm(),
      0.31);
}

TEST(LocalPlanningCore, GlobalGroundEstimateDiffersFromLocal) {
  mgg_test::Corridor corridor;
  const StateVec base = basePose(0.1, 0.1);
  LocalPlanningCore core(mgg_test::sceneParams());
  observe(core, corridor, base);
  // The guidance map puts this floor 0.35 m higher than the local map does.
  const double offset = 0.35;
  auto request = follow("s1", "r1",
                        Eigen::Vector3d(14.1, 0.1, mgg_test::kBaseZ + offset));
  request.route = {Eigen::Vector3d(7.1, 0.1, mgg_test::kDrivingZ + offset),
                   Eigen::Vector3d(14.1, 0.1, mgg_test::kDrivingZ + offset)};
  ASSERT_TRUE(core.setMode(request).accepted);
  const auto aim = core.plan(soon());
  ASSERT_TRUE(aim.path) << aim.reason;
  EXPECT_FALSE(aim.path->reaches_goal);
  EXPECT_NEAR(aim.path->poses.back().z(), mgg_test::kDrivingZ, 1e-9);
  EXPECT_LT((aim.path->poses.back().head<2>() - Eigen::Vector2d(7.1, 0.1))
                .norm(),
            0.31);

  ASSERT_TRUE(core.setMode(follow("s2", "r2",
                                  Eigen::Vector3d(6.1, 0.1,
                                                  mgg_test::kBaseZ + offset)))
                  .accepted);
  const auto goal = core.plan(soon());
  ASSERT_TRUE(goal.path) << goal.reason;
  EXPECT_TRUE(goal.path->reaches_goal);
  EXPECT_NEAR(goal.path->poses.back().z(), mgg_test::kDrivingZ, 1e-9);
}

TEST(LocalPlanningCore, UnobservedGoalAllowsOnlyCertifiedPartialProgress) {
  mgg_test::Corridor corridor;
  const StateVec base = basePose(0.1, 0.1);
  LocalPlanningCore core(mgg_test::sceneParams());
  observe(core, corridor, base);
  // Behind the corridor wall: inside the window, never observed.
  ASSERT_TRUE(core.setMode(follow("s1", "r1",
                                  Eigen::Vector3d(3.1, 4.1, mgg_test::kBaseZ)))
                  .accepted);
  const auto result = core.plan(soon());
  ASSERT_TRUE(result.path) << result.reason;
  EXPECT_FALSE(result.path->reaches_goal);
  EXPECT_LT(result.path->poses.back().y(), 4.1);
}

TEST(LocalPlanningCore, ObstacleOnRetainedPathInvalidates) {
  mgg_test::Corridor corridor;
  const StateVec base = basePose(0.1, 0.1);
  LocalPlanningCore core(mgg_test::sceneParams());
  observe(core, corridor, base);
  ASSERT_TRUE(
      core.setMode(follow("s1", "r1", drivingPoint(6.1, 0.1))).accepted);
  const auto first = core.plan(soon());
  ASSERT_TRUE(first.path) << first.reason;
  EXPECT_TRUE(core.takeInvalidations().empty());

  // A box across the corridor, on the path where the body reaches before
  // the commitment ends (1.2 m on at 0.6 m/s, the body 0.5 m ahead).
  ASSERT_NEAR(first.path->commit_length_m, 1.2, 1e-6);
  corridor.obstacle = Eigen::AlignedBox3d(Eigen::Vector3d(1.5, -2.5, -0.1),
                                          Eigen::Vector3d(1.9, 2.5, 1.0));
  for (int i = 0; i < 4; ++i) core.onScan(corridor.odomScan(base), base);
  const auto invalidations = core.takeInvalidations();
  ASSERT_FALSE(invalidations.empty());
  EXPECT_EQ(invalidations.front().sequence_id, first.path->sequence_id);
  EXPECT_EQ(invalidations.front().session_id, "s1");
  EXPECT_EQ(invalidations.front().epoch, core.epoch());
  EXPECT_GT(core.retainedRechecks(), 0u);

  // The next path breaks from the current pose.
  const auto next = core.plan(soon());
  if (next.path) {
    EXPECT_EQ(next.path->kind, LocalPathKind::kBreak);
    EXPECT_EQ(next.path->extends_sequence_id, first.path->sequence_id);
  }
}

// p1a-acc-2: 99 live breaks, each a stop, came from map changes beyond the
// commitment (robot_2: an occupied segment 3 m on; a 1.2 m commitment still
// passed). The suffix alone is withdrawn: no invalidation, an immediate
// replan from the commitment, and motion goes on.
TEST(LocalPlanningCore, SuffixObstacleKeepsTheCommitment) {
  mgg_test::Corridor corridor;
  const StateVec base = basePose(0.1, 0.1);
  LocalPlanningCore core(mgg_test::sceneParams());
  observe(core, corridor, base);
  ASSERT_TRUE(
      core.setMode(follow("s1", "r1", drivingPoint(6.1, 0.1))).accepted);
  const auto first = core.plan(soon());
  ASSERT_TRUE(first.path) << first.reason;
  EXPECT_FALSE(core.takeReplanRequest());
  // On the path 3 m on, leaving a gap on the left wide enough for the body
  // between the refused rings the layer keeps round the box and the wall.
  const Eigen::AlignedBox3d box(Eigen::Vector3d(3.1, -2.5, -0.1),
                                Eigen::Vector3d(3.5, 0.3, 1.0));
  ASSERT_TRUE(mgg_test::pathCrosses(first.path->poses, {3.3, 0.1}, 0.5));
  corridor.obstacle = box;
  for (int i = 0; i < 4; ++i) core.onScan(corridor.odomScan(base), base);
  EXPECT_TRUE(core.takeInvalidations().empty());
  EXPECT_EQ(core.suffixWithdrawals(), 1u);
  EXPECT_TRUE(core.takeReplanRequest());
  EXPECT_FALSE(core.takeReplanRequest());
  const auto next = core.plan(soon());
  ASSERT_TRUE(next.path) << next.reason;
  EXPECT_EQ(next.path->kind, LocalPathKind::kExtend);
  EXPECT_EQ(next.path->extends_sequence_id, first.path->sequence_id);
  const auto rest = remainingCommitment(*first.path, 0);
  ASSERT_GE(next.path->prefix_length, rest.poses.size());
  for (size_t i = 0; i < rest.poses.size(); ++i)
    EXPECT_EQ(next.path->poses[i], rest.poses[i]);
  for (const auto& pose : next.path->poses)
    EXPECT_FALSE(mgg_test::footprintOverlaps(pose, {1.0, 0.6}, box));
}

// p1a-acc-2: all 109 live splice rejections were "wrong parent". However
// many reports naming an older path cross a publication in flight, none
// moves the tip back; only the executor's explicit refusal does, and it
// covers the refused path's undecided predecessors and its descendants, as
// the executor's splicer (one current path, decided in order) refuses them.
TEST(LocalPlanningCore, StaleFeedbackCannotMoveTheTipBack) {
  mgg_test::Corridor corridor;
  const StateVec base = basePose(0.1, 0.1);
  LocalPlanningCore core(mgg_test::sceneParams());
  observe(core, corridor, base);
  ASSERT_TRUE(
      core.setMode(follow("s1", "r1", drivingPoint(6.1, 0.1))).accepted);
  const auto report = [&](std::uint64_t sequence, bool refused = false) {
    LocalFeedback feedback;
    feedback.session_id = "s1";
    feedback.epoch = core.epoch();
    feedback.sequence_id = sequence;
    feedback.executing = sequence != 0 && !refused;
    feedback.refused = refused;
    core.onFeedback(feedback);
  };
  const auto plan = [&]() {
    auto result = core.plan(soon());
    EXPECT_TRUE(result.path) << result.reason;
    return result.path ? *result.path : LocalPathPlan{};
  };
  const auto p1 = plan();
  report(p1.sequence_id);
  const auto p2 = plan();
  EXPECT_EQ(p2.extends_sequence_id, p1.sequence_id);
  // Queued reports naming p1 that crossed p2 in flight, any number of them.
  for (int i = 0; i < 4; ++i) report(p1.sequence_id);
  EXPECT_EQ(core.executingSequenceId(), p2.sequence_id);
  EXPECT_EQ(core.acknowledgedSequenceId(), p1.sequence_id);
  const auto p3 = plan();
  EXPECT_EQ(p3.extends_sequence_id, p2.sequence_id);  // not a sibling of p2
  // p2 accepted while p3 is in flight; a later stale report naming p1 is
  // older than the acknowledged path and changes nothing.
  report(p2.sequence_id);
  report(p1.sequence_id);
  EXPECT_EQ(core.acknowledgedSequenceId(), p2.sequence_id);
  EXPECT_EQ(core.executingSequenceId(), p3.sequence_id);
  const auto p4 = plan();
  EXPECT_EQ(p4.extends_sequence_id, p3.sequence_id);
  // The executor refused p3 (so p4, extending it, is refused too) while
  // still on p2: the next plan extends p2.
  report(p2.sequence_id);
  EXPECT_EQ(core.executingSequenceId(), p4.sequence_id);
  report(p3.sequence_id, true);
  EXPECT_EQ(core.executingSequenceId(), p2.sequence_id);
  const auto p5 = plan();
  EXPECT_EQ(p5.extends_sequence_id, p2.sequence_id);
  // A refusal of p4 as it arrives changes nothing more: p5 stays in flight.
  report(p4.sequence_id, true);
  EXPECT_EQ(core.executingSequenceId(), p5.sequence_id);
  report(p5.sequence_id);
  // The executor finished p5: IDLE, with p6 in flight, which it refuses
  // (it extends p5). An IDLE sent before a START arrived does not undo it
  // either; the executor's acceptance of it is its report naming it.
  const auto p6 = plan();
  EXPECT_EQ(p6.extends_sequence_id, p5.sequence_id);
  report(0);
  EXPECT_EQ(core.executingSequenceId(), p6.sequence_id);
  report(p6.sequence_id, true);
  EXPECT_EQ(core.executingSequenceId(), 0u);
  const auto start = plan();
  EXPECT_EQ(start.kind, LocalPathKind::kStart);
  report(0);
  EXPECT_EQ(core.executingSequenceId(), start.sequence_id);
  report(start.sequence_id);
  EXPECT_EQ(core.acknowledgedSequenceId(), start.sequence_id);
}

TEST(LocalPlanningCore, NoGoUpdateWithdrawsRetainedPath) {
  mgg_test::Corridor corridor;
  const StateVec base = basePose(0.1, 0.1);
  const Eigen::Vector2d zone(3.1, 0.1);
  const double reach = 0.8;
  LocalPlanningCore core(mgg_test::sceneParams());
  observe(core, corridor, base);
  ASSERT_TRUE(
      core.setMode(follow("s1", "r1", drivingPoint(6.1, 0.1))).accepted);
  const auto first = core.plan(soon());
  ASSERT_TRUE(first.path) << first.reason;
  ASSERT_TRUE(mgg_test::pathCrosses(first.path->poses, zone, reach));

  // Same session: the new zone withdraws the path being driven at once.
  NoGoZones zones;
  zones.set({zone}, reach);
  core.setNoGoZones(zones);
  auto invalidations = core.takeInvalidations();
  ASSERT_EQ(invalidations.size(), 1u);
  EXPECT_EQ(invalidations[0].sequence_id, first.path->sequence_id);
  EXPECT_EQ(invalidations[0].session_id, "s1");
  const auto detour = core.plan(soon());
  ASSERT_TRUE(detour.path) << detour.reason;
  EXPECT_EQ(detour.path->kind, LocalPathKind::kBreak);
  EXPECT_EQ(detour.path->extends_sequence_id, first.path->sequence_id);
  EXPECT_FALSE(mgg_test::pathCrosses(detour.path->poses, zone, reach));

  // Zones re-placed by a later map-to-odometry correction withdraw too.
  Eigen::Isometry3d odom_T_map = Eigen::Isometry3d::Identity();
  bool have_map = true;
  core.setFrameLookup(
      [&](const std::string& frame) -> std::optional<Eigen::Isometry3d> {
        if (frame != "map" || !have_map) return std::nullopt;
        return odom_T_map;
      });
  NoGoZones outside;
  outside.set({Eigen::Vector2d(3.1, 4.1)}, reach);
  core.setNoGoZones(outside, "map");
  EXPECT_TRUE(core.takeInvalidations().empty());
  ASSERT_TRUE(
      core.setMode(follow("s2", "r2", drivingPoint(6.1, 0.1))).accepted);
  const auto straight = core.plan(soon());
  ASSERT_TRUE(straight.path) << straight.reason;
  ASSERT_TRUE(mgg_test::pathCrosses(straight.path->poses, zone, reach));
  odom_T_map.translation() = Eigen::Vector3d(0, -4.0, 0);
  const auto replaced = core.plan(soon());
  invalidations = core.takeInvalidations();
  ASSERT_EQ(invalidations.size(), 1u);
  EXPECT_EQ(invalidations[0].sequence_id, straight.path->sequence_id);
  ASSERT_TRUE(replaced.path) << replaced.reason;
  EXPECT_EQ(replaced.path->kind, LocalPathKind::kBreak);
  EXPECT_FALSE(mgg_test::pathCrosses(replaced.path->poses, zone, reach));

  // Zones without a transform cannot vouch for any path.
  have_map = false;
  core.setNoGoZones(outside, "map");
  invalidations = core.takeInvalidations();
  ASSERT_EQ(invalidations.size(), 1u);
  EXPECT_EQ(invalidations[0].sequence_id, replaced.path->sequence_id);
  EXPECT_EQ(invalidations[0].reason, "no_transform:map");
}

TEST(LocalPlanningCore, PendingDescendantsWithdrawRetainedPath) {
  mgg_test::Corridor corridor;
  LocalPlanningCore core(mgg_test::sceneParams());
  // The ground flood is seeded where the robot stood first; it then drives
  // 2 m in steps short of an odometry reset.
  observe(core, corridor, basePose(0.1, 0.1));
  for (double x = 0.35; x < 2.1; x += 0.25)
    observe(core, corridor, basePose(x, 0.1), 2);
  const StateVec base = basePose(2.1, 0.1);
  observe(core, corridor, base);
  ASSERT_TRUE(
      core.setMode(follow("s1", "r1", drivingPoint(7.1, 0.1))).accepted);
  const auto path = core.plan(soon());
  ASSERT_TRUE(path.path) << path.reason;
  ASSERT_TRUE(core.takeInvalidations().empty());
  ASSERT_FALSE(path.path->edge_dependencies.empty());

  // An obstacle on the flood seed, behind the robot and out of the path's
  // reach: the seed's withdrawal withdraws every descendant column, and
  // with no recheck budget they stay pending.
  core.setGroundRecheckBudget(0);
  corridor.obstacle = Eigen::AlignedBox3d(Eigen::Vector3d(-0.3, -0.3, -0.1),
                                          Eigen::Vector3d(0.1, 0.5, 0.9));
  MapChange changes;
  for (int i = 0; i < 4; ++i) {
    const auto change = core.onScan(corridor.odomScan(base), base);
    changes.boxes.insert(changes.boxes.end(), change.boxes.begin(),
                         change.boxes.end());
    changes.everything |= change.everything;
  }
  ASSERT_FALSE(changes.boxes.empty());
  ASSERT_FALSE(changes.everything);
  for (const auto& dep : path.path->edge_dependencies)
    ASSERT_FALSE(changeReaches(changes, dep));
  ASSERT_TRUE(std::any_of(path.path->edge_dependencies.begin(),
                          path.path->edge_dependencies.end(),
                          [&](const Eigen::AlignedBox3d& dep) {
                            return core.ground().pending(dep);
                          }));

  const auto invalidations = core.takeInvalidations();
  ASSERT_EQ(invalidations.size(), 1u);
  EXPECT_EQ(invalidations[0].sequence_id, path.path->sequence_id);
}

TEST(LocalPlanningCore, RetentionDoesNotInvalidateExtensionChain) {
  mgg_test::Corridor corridor;
  const StateVec base = basePose(0.1, 0.1);
  LocalPlanningCore core(mgg_test::sceneParams());
  observe(core, corridor, base);
  ASSERT_TRUE(
      core.setMode(follow("s1", "r1", drivingPoint(6.1, 0.1))).accepted);
  const auto revision = core.map().revision();
  // No feedback prunes the chain early: cross the retention boundary twice.
  const std::uint64_t last_sequence = kMaxRetained + 2;
  for (std::uint64_t sequence = 1; sequence <= last_sequence; ++sequence) {
    const auto result = core.plan(soon());
    ASSERT_TRUE(result.path) << result.reason;
    EXPECT_EQ(result.path->sequence_id, sequence);
    EXPECT_EQ(result.path->kind, sequence == 1 ? LocalPathKind::kStart
                                              : LocalPathKind::kExtend);
    EXPECT_EQ(result.path->extends_sequence_id, sequence - 1);
    EXPECT_EQ(core.map().revision(), revision);
    EXPECT_TRUE(core.takeInvalidations().empty()) << "sequence " << sequence;
  }
  // Retirement really bounds the retained set, without disabling genuine
  // withdrawals of its remaining paths (including non-executing ancestors).
  NoGoZones zones;
  zones.set({Eigen::Vector2d(3.1, 0.1)}, 0.8);
  core.setNoGoZones(zones);
  const auto invalidations = core.takeInvalidations();
  ASSERT_EQ(invalidations.size(), kMaxRetained);
  EXPECT_EQ(invalidations.front().sequence_id,
            last_sequence - kMaxRetained + 1);
  EXPECT_EQ(invalidations.back().sequence_id, last_sequence);
}

TEST(LocalPlanningCore, RetentionInvalidatesFeedbackConfirmedPath) {
  // Explicit refusals reproduce the rejected-sibling case. One-shot feedback
  // also has to survive intervening publications without another executor ack.
  for (const bool repeat_feedback : {false, true}) {
    SCOPED_TRACE(repeat_feedback);
    mgg_test::Corridor corridor;
    const StateVec base = basePose(0.1, 0.1);
    LocalPlanningCore core(mgg_test::sceneParams());
    observe(core, corridor, base);
    ASSERT_TRUE(
        core.setMode(follow("s1", "r1", drivingPoint(6.1, 0.1))).accepted);
    const auto first = core.plan(soon());
    ASSERT_TRUE(first.path) << first.reason;
    ASSERT_EQ(first.path->sequence_id, 1u);
    LocalFeedback feedback;
    feedback.session_id = "s1";
    feedback.epoch = core.epoch();
    feedback.sequence_id = first.path->sequence_id;
    feedback.executing = true;
    core.onFeedback(feedback);
    for (size_t i = 0; i < kMaxRetained; ++i) {
      // The executor refuses each new path and stays on the first.
      if (repeat_feedback && i > 0) {
        LocalFeedback refusal = feedback;
        refusal.executing = false;
        refusal.refused = true;
        refusal.sequence_id = core.executingSequenceId();
        core.onFeedback(refusal);
        core.onFeedback(feedback);
      }
      const auto next = core.plan(soon());
      ASSERT_TRUE(next.path) << next.reason;
      EXPECT_EQ(next.path->kind, LocalPathKind::kExtend);
      if (repeat_feedback)
        EXPECT_EQ(next.path->extends_sequence_id, first.path->sequence_id);
      if (i + 1 < kMaxRetained)
        EXPECT_TRUE(core.takeInvalidations().empty());
    }
    const auto invalidations = core.takeInvalidations();
    ASSERT_EQ(invalidations.size(), 1u);
    EXPECT_EQ(invalidations[0].sequence_id, first.path->sequence_id);
    EXPECT_EQ(invalidations[0].session_id, "s1");
    EXPECT_EQ(invalidations[0].epoch, core.epoch());
    EXPECT_EQ(invalidations[0].reason, "retention limit");
    const auto next = core.plan(soon());
    ASSERT_TRUE(next.path) << next.reason;
    EXPECT_TRUE(core.takeInvalidations().empty());
  }
}

TEST(LocalPlanningCore, RetentionFeedbackStopIsSessionAndEpochFenced) {
  for (const std::string stop_kind : {"current", "old_session", "old_epoch"}) {
    SCOPED_TRACE(stop_kind);
    mgg_test::Corridor corridor;
    const StateVec base = basePose(0.1, 0.1);
    LocalPlanningCore core(mgg_test::sceneParams());
    observe(core, corridor, base);
    ASSERT_TRUE(
        core.setMode(follow("s1", "r1", drivingPoint(6.1, 0.1))).accepted);
    const auto first = core.plan(soon());
    ASSERT_TRUE(first.path) << first.reason;
    LocalFeedback feedback;
    feedback.session_id = "s1";
    feedback.epoch = core.epoch();
    feedback.sequence_id = first.path->sequence_id;
    feedback.executing = true;
    core.onFeedback(feedback);
    feedback.executing = false;
    if (stop_kind == "old_session") feedback.session_id = "old";
    if (stop_kind == "old_epoch") ++feedback.epoch;
    core.onFeedback(feedback);
    for (size_t i = 0; i < kMaxRetained; ++i) {
      const auto next = core.plan(soon());
      ASSERT_TRUE(next.path) << next.reason;
    }
    const auto invalidations = core.takeInvalidations();
    if (stop_kind == "current") {
      EXPECT_TRUE(invalidations.empty());
    } else {
      ASSERT_EQ(invalidations.size(), 1u);
      EXPECT_EQ(invalidations[0].sequence_id, first.path->sequence_id);
      EXPECT_EQ(invalidations[0].reason, "retention limit");
    }
  }
}

TEST(LocalPlanningCore, StandingDiskStartsBlindAnywhere) {
  // Legacy's standing start, centred on the robot every cycle: wherever it
  // stands, its lidar blind to the floor within 1.45 m, it departs. Without
  // the disk it stays where it stands.
  mgg_test::Corridor corridor;
  for (const StateVec& base : {basePose(0.1, 0.1), basePose(-2.1, 0.1, 0.6),
                               basePose(5.9, 0.7, -2.0)}) {
    for (const double radius : {0.0, 2.0}) {
      SCOPED_TRACE(::testing::Message() << "at " << base.transpose()
                                        << ", radius " << radius);
      LocalPlanningCore core(standingParams(radius));
      core.setGroundRecheckBudget(5);
      observeBlind(core, corridor, base);
      ASSERT_TRUE(core.setMode(follow("s1", "r1",
                                      drivingPoint(base.x() + 4.5, 0.1)))
                      .accepted);
      const auto result = core.plan(soon(5));
      if (radius == 0) {
        EXPECT_FALSE(core.standingStart());
        // Only the ground under its own footprint: where it stands is driven.
        EXPECT_LT(admittedCells(core), 80);
        EXPECT_FALSE(result.path) << result.reason;
        continue;
      }
      ASSERT_TRUE(core.standingStart());
      EXPECT_TRUE(core.standingStart()->center.isApprox(base.head<2>()));
      EXPECT_DOUBLE_EQ(core.standingStart()->radius, 2.0);
      ASSERT_TRUE(result.path) << result.reason;
      EXPECT_EQ(result.status, LocalStatus::kMoving);
      EXPECT_TRUE(result.path->reaches_goal);
    }
  }
}

TEST(LocalPlanningCore, StandingDiskKeepsObservedDrops) {
  // A pit across the corridor 0.8 to 1.2 m ahead, in the robot's blind
  // ring and its disk, observed from above (surveyScan): still refused.
  // The same scans over an unbroken floor give a path to the goal.
  for (const bool pit : {false, true}) {
    SCOPED_TRACE(pit ? "pit" : "floor");
    mgg_test::Corridor corridor;
    const Eigen::AlignedBox3d hole(Eigen::Vector3d(0.9, -2.5, -1.1),
                                   Eigen::Vector3d(1.3, 2.5, 0.0));
    if (pit) {
      Eigen::AlignedBox3d beyond = corridor.solids.front();
      corridor.solids.front().max().x() = hole.min().x();
      beyond.min().x() = hole.max().x();
      corridor.solids.push_back(beyond);
      // Its bottom, 1 m down.
      corridor.solids.emplace_back(
          Eigen::Vector3d(-30, -10, mgg_test::kFloorTop - 1.2),
          Eigen::Vector3d(40, 10, mgg_test::kFloorTop - 1.0));
    }
    LocalPlanningCore core(standingParams());
    core.setGroundRecheckBudget(5);
    const StateVec base = basePose(0.1, 0.1);
    observeBlind(core, corridor, base);
    core.onScan(surveyScan(corridor, Eigen::Vector3d(1.1, 0.1, 1.9)), base);
    ASSERT_TRUE(
        core.setMode(follow("s1", "r1", drivingPoint(4.6, 0.1))).accepted);
    const auto result = core.plan(soon(5));
    ASSERT_TRUE(core.standingStart());
    if (!pit) {
      ASSERT_TRUE(result.path) << result.reason;
      EXPECT_TRUE(result.path->reaches_goal);
      continue;
    }
    if (result.path) {
      EXPECT_FALSE(result.path->reaches_goal);
      for (const auto& pose : result.path->poses)
        EXPECT_FALSE(mgg_test::footprintOverlaps(pose, {1.0, 0.6}, hole));
    }
  }
}

TEST(LocalPlanningCore, UnchangedOdometrySkipsCompletedGroundWork) {
  mgg_test::Corridor corridor;
  const StateVec base = basePose(0.1, 0.1);
  LocalPlanningCore core(mgg_test::sceneParams());
  core.setGroundRecheckBudget(5);
  observe(core, corridor, base);
  ASSERT_EQ(core.ground().pendingCount(), 0);
  const auto before = core.ground().occupancy();
  const auto revision = core.map().revision();
  int checkpoints = 0;
  {
    PlanningCancellationScope probe([&] { ++checkpoints; return false; });
    for (int i = 0; i < 20; ++i) {
      const auto change = core.onOdometry(base);
      EXPECT_FALSE(change.everything);
      EXPECT_TRUE(change.boxes.empty());
    }
  }
  EXPECT_EQ(checkpoints, 0);  // no ground traversal, even without geometry work
  EXPECT_EQ(core.map().revision(), revision);
  EXPECT_EQ(core.ground().pendingCount(), 0);
  EXPECT_EQ(core.ground().occupancy(), before);
}

TEST(LocalPlanningCore, UnknownBeyondTheStandingDiskStillRefuses) {
  // A disk smaller than the blind ring: the unseen ground between its edge
  // and the observed floor stays unknown, and nothing crosses it.
  mgg_test::Corridor corridor;
  const StateVec base = basePose(0.1, 0.1);
  LocalPlanningCore core(standingParams(1.0));
  core.setGroundRecheckBudget(5);
  observeBlind(core, corridor, base);
  ASSERT_TRUE(
      core.setMode(follow("s1", "r1", drivingPoint(4.6, 0.1))).accepted);
  const auto result = core.plan(soon(5));
  ASSERT_TRUE(core.standingStart());
  EXPECT_EQ(core.ground().verdict({0.3, 0.1}), GroundVerdict::kAdmitted);
  EXPECT_NE(core.ground().verdict({1.35, 0.1}), GroundVerdict::kAdmitted);
  EXPECT_FALSE(result.path) << result.reason;
}

TEST(LocalPlanningCore, StandingDiskIsFloorOnlyUntilTheRobotLeavesIt) {
  // Unseen ground round a standing start is the robot's floor; once the
  // robot has driven out of that disk, unseen ground is unknown again, even
  // where it comes back to.
  mgg_test::Corridor corridor;
  const StateVec base = basePose(0.1, 0.1);
  LocalPlanningCore core(standingParams());
  core.setGroundRecheckBudget(5);
  observeBlind(core, corridor, base);
  ASSERT_TRUE(
      core.setMode(follow("s1", "r1", drivingPoint(4.6, 0.1))).accepted);
  core.plan(soon(5));
  EXPECT_EQ(core.ground().verdict({1.2, 0.1}), GroundVerdict::kAdmitted);
  for (double y = 0.1; y > -2.31; y -= 0.2) core.onOdometry(basePose(0.1, y));
  core.plan(soon(5));
  for (double y = -2.3; y < 0.11; y += 0.2) core.onOdometry(basePose(0.1, y));
  core.onOdometry(base);
  core.plan(soon(5));
  EXPECT_FALSE(core.standingStart());
  EXPECT_NE(core.ground().verdict({1.2, 0.1}), GroundVerdict::kAdmitted);
}

TEST(LocalPlanningCore, StandingDiskSurvivesSessionStopAndRestart) {
  // The live failure: a session ended, guidance went idle, and Explore could
  // not restart. The disk belongs to the local core alone: after IDLE, a
  // drive and a new session, the robot departs again.
  mgg_test::Corridor corridor;
  LocalPlanningCore core(standingParams());
  core.setGroundRecheckBudget(5);
  observeBlind(core, corridor, basePose(0.1, 0.1));
  ASSERT_TRUE(
      core.setMode(follow("s1", "r1", drivingPoint(4.6, 0.1))).accepted);
  const auto first = core.plan(soon(5));
  ASSERT_TRUE(first.path) << first.reason;
  const StateVec stopped = drive(core, corridor, *first.path, 0, 1.0);

  LocalModeRequest idle;
  idle.session_id = "s1";
  idle.request_id = "r-idle";
  idle.mode = LocalMode::kIdle;
  ASSERT_TRUE(core.setMode(idle).accepted);
  LocalGuidance none;
  none.session_id = "s1";
  none.sequence_id = 9;
  none.reason = "idle";
  core.setGuidance(none);
  EXPECT_EQ(core.plan(soon(5)).status, LocalStatus::kNoLocalTarget);
  observeBlind(core, corridor, stopped);

  ASSERT_TRUE(
      core.setMode(follow("s2", "r2", drivingPoint(6.1, 0.1))).accepted);
  const auto restarted = core.plan(soon(5));
  ASSERT_TRUE(restarted.path) << restarted.reason;
  EXPECT_EQ(restarted.path->session_id, "s2");
  EXPECT_EQ(restarted.path->kind, LocalPathKind::kStart);
  ASSERT_TRUE(core.standingStart());
  EXPECT_TRUE(core.standingStart()->center.isApprox(
      (stopped.head<2>()), 1e-9));
}

TEST(LocalPlanningCore, MovingStandingDiskKeepsTheExecutingPath) {
  // The disk follows the robot each cycle across its blind departure; no
  // path is withdrawn, and every next path extends the executing one.
  mgg_test::Corridor corridor;
  LocalPlanningCore core(standingParams());
  core.setGroundRecheckBudget(5);
  observeBlind(core, corridor, basePose(0.1, 0.1));
  ASSERT_TRUE(
      core.setMode(follow("s1", "r1", drivingPoint(6.1, 0.1))).accepted);
  const auto first = core.plan(soon(5));
  ASSERT_TRUE(first.path) << first.reason;
  // The deployed recheck budget from here: each move's ground work fits it.
  core.setGroundRecheckBudget(LocalPlanningParams{}.ground_recheck_s);
  LocalPathPlan executing = *first.path;
  double progress = 0;
  for (int step = 0; step < 8; ++step) {
    SCOPED_TRACE(::testing::Message() << "step " << step);
    const StateVec at = drive(core, corridor, executing, progress, progress + 0.25);
    progress += 0.25;
    EXPECT_TRUE(core.takeInvalidations().empty());
    const auto next = core.plan(soon(5));
    ASSERT_TRUE(core.standingStart());
    EXPECT_TRUE(core.standingStart()->center.isApprox(at.head<2>(), 1e-9));
    EXPECT_EQ(core.ground().pendingCount(), 0);
    EXPECT_TRUE(core.takeInvalidations().empty());
    if (next.path) {
      EXPECT_EQ(next.path->kind, LocalPathKind::kExtend);
      EXPECT_EQ(next.path->extends_sequence_id, executing.sequence_id);
      executing = *next.path;
      progress = 0;
    }
  }
}

TEST(LocalPlanningCore, RetainedPathKeepsTheDiskItWasCertifiedWith) {
  // The executing departure was certified with the disk round its start.
  // The robot's odometry then moves 2.2 m aside, out of that disk, which
  // lapses, and the next path is refused. A map change
  // reaching the departure rechecks it with its own disk: it stays.
  mgg_test::Corridor corridor;
  LocalPlanningCore core(standingParams());
  core.setGroundRecheckBudget(5);
  observeBlind(core, corridor, basePose(0.1, 0.1));
  ASSERT_TRUE(
      core.setMode(follow("s1", "r1", drivingPoint(4.6, 0.1))).accepted);
  const auto first = core.plan(soon(5));
  ASSERT_TRUE(first.path) << first.reason;
  LocalFeedback feedback;
  feedback.session_id = "s1";
  feedback.epoch = core.epoch();
  feedback.sequence_id = first.path->sequence_id;
  feedback.executing = true;
  core.onFeedback(feedback);
  StateVec aside = basePose(0.1, 0.1);
  for (const double y : {-0.4, -0.9, -1.4, -1.9, -2.1}) {
    aside = basePose(0.1, y);
    core.onOdometry(aside);
  }
  const auto next = core.plan(soon(5));
  ASSERT_FALSE(core.standingStart());
  if (next.path) {
    LocalFeedback refusal = feedback;
    refusal.sequence_id = next.path->sequence_id;
    refusal.executing = false;
    refusal.refused = true;
    core.onFeedback(refusal);
  }
  ASSERT_EQ(core.executingSequenceId(), first.path->sequence_id);
  ASSERT_TRUE(core.takeInvalidations().empty());
  // A cable 1.2 m over the floor beside the departure, 1.5 m along it:
  // a change it depends on, harmless, and nothing seen of its blind start.
  OdomScan ahead;
  ahead.origin = mgg_test::lidarOrigin(aside);
  for (double x = 1.3; x <= 1.7; x += 0.1)
    ahead.points.emplace_back(x, 0.7, 1.1);
  const auto rechecks = core.retainedRechecks();
  core.onScan(ahead, aside);
  ASSERT_GT(core.retainedRechecks(), rechecks);
  for (const auto& invalidation : core.takeInvalidations())
    EXPECT_NE(invalidation.sequence_id, first.path->sequence_id);
}

TEST(LocalPlanningCore, MapChangeWithdrawsAPathAfterTheDiskMoved) {
  // The executing path keeps the disk it was certified with, but a real map
  // change that makes its commitment unsafe still withdraws it.
  mgg_test::Corridor corridor;
  LocalPlanningCore core(standingParams());
  core.setGroundRecheckBudget(5);
  observeBlind(core, corridor, basePose(0.1, 0.1));
  ASSERT_TRUE(
      core.setMode(follow("s1", "r1", drivingPoint(6.1, 0.1))).accepted);
  const auto first = core.plan(soon(5));
  ASSERT_TRUE(first.path) << first.reason;
  const StateVec at = drive(core, corridor, *first.path, 0, 0.5);
  const auto next = core.plan(soon(5));
  ASSERT_TRUE(next.path) << next.reason;
  ASSERT_TRUE(core.standingStart());
  ASSERT_FALSE(core.standingStart()->center.isApprox(
      first.path->poses.front().head<2>(), 1e-3));
  ASSERT_TRUE(core.takeInvalidations().empty());
  // A box across the corridor 1 m ahead, within the commitment (blindScan
  // sees solids only).
  corridor.solids.emplace_back(Eigen::Vector3d(at.x() + 0.9, -2.5, -0.1),
                               Eigen::Vector3d(at.x() + 1.3, 2.5, 1.0));
  for (int i = 0; i < 3; ++i) core.onScan(blindScan(corridor, at), at);
  const auto invalidations = core.takeInvalidations();
  ASSERT_FALSE(invalidations.empty());
  EXPECT_EQ(invalidations.back().sequence_id, next.path->sequence_id);
  EXPECT_EQ(invalidations.back().reason.rfind("map change withdrew the path\'s certification", 0), 0u);
}

TEST(LocalPlanningCore, RetriesOnceAfterInterruptedGroundRepairWithTheSameMap) {
  auto params = mgg_test::sceneParams();
  params.window.window_size_m = {6, 6, 3};
  params.ground_recheck_s = 0;  // Observe the map, leaving ground work pending.
  LocalPlanningCore core(params);
  const mgg_test::Corridor corridor;
  const StateVec base = basePose(.1, .1);
  observe(core, corridor, base);
  ASSERT_GT(core.ground().pendingCount(), 0);
  ASSERT_TRUE(core.setMode(follow("retry", "goal", drivingPoint(1.5, .1))).accepted);
  core.setGroundRecheckBudget(5);
  const auto revision = core.map().revision();
  std::size_t checkpoints = 0;
  LocalPlanResult result;
  {
    // Interrupt exactly the first repair checkpoint. GroundLayer's catch
    // sees cancellation cleared, leaving pending work for this same cycle.
    // No sleep, timing threshold, scan arrival or changed map is involved.
    PlanningCancellationScope once([&] { return checkpoints++ == 0; });
    result = core.plan(soon(5));
  }
  ASSERT_GT(checkpoints, 1u);
  ASSERT_TRUE(result.path) << result.reason;
  EXPECT_TRUE(result.path->reaches_goal);
  EXPECT_EQ(result.path->map_revision, revision);
  EXPECT_EQ(core.map().revision(), revision);
  EXPECT_EQ(core.executingSequenceId(), result.path->sequence_id);
  EXPECT_TRUE(core.takeInvalidations().empty());
}

TEST(LocalPlanningCore, GroundRetryRequiresBudgetAndUnexpiredDeadline) {
  enum Case { kZeroBudget, kExpiredDeadline };
  for (const auto scenario : {kZeroBudget, kExpiredDeadline}) {
    SCOPED_TRACE(scenario);
    auto params = mgg_test::sceneParams();
    params.window.window_size_m = {6, 6, 3};
    params.ground_recheck_s = 0;
    LocalPlanningCore core(params);
    const mgg_test::Corridor corridor;
    observe(core, corridor, basePose(.1, .1));
    const int pending = core.ground().pendingCount();
    ASSERT_GT(pending, 0);
    auto request = follow("no_retry", "goal", drivingPoint(1.5, .1));
    ASSERT_TRUE(core.setMode(request).accepted);
    if (scenario != kZeroBudget) core.setGroundRecheckBudget(5);
    const auto revision = core.map().revision();
    std::size_t checkpoints = 0;
    LocalPlanResult result;
    {
      // Neither case can start repair; targeted retry cannot extend budget.
      PlanningCancellationScope once([&] { return checkpoints++ == 0; });
      result = core.plan(scenario == kExpiredDeadline
                            ? std::chrono::steady_clock::time_point::min()
                            : soon(5));
    }
    EXPECT_FALSE(result.path);
    EXPECT_FALSE(result.checks_complete);
    EXPECT_EQ(core.ground().pendingCount(), pending);
    EXPECT_EQ(core.map().revision(), revision);
    EXPECT_EQ(core.executingSequenceId(), 0u);
  }
}

TEST(LocalPlanningCore, CancelledParentSkipsGroundRetryWithoutThrowing) {
  auto params = mgg_test::sceneParams();
  params.window.window_size_m = {6, 6, 3};
  params.ground_recheck_s = 0;
  LocalPlanningCore core(params);
  const mgg_test::Corridor corridor;
  observe(core, corridor, basePose(.1, .1));
  const int pending = core.ground().pendingCount();
  ASSERT_GT(pending, 0);
  ASSERT_TRUE(core.setMode(follow("cancelled", "goal", drivingPoint(1.5, .1))).accepted);
  core.setGroundRecheckBudget(5);
  const auto revision = core.map().revision();
  const auto* original_token = planning_cancelled;
  std::size_t calls = 0;
  LocalPlanResult result;
  {
    // Interrupt initial repair, then let its catch return pending work.
    // Cancellation becomes sticky before a retry can start. A repair retry
    // would propagate PlanningInterrupted instead of returning no path.
    PlanningCancellationScope cancellation([&] { return ++calls != 2; });
    const auto* caller_token = planning_cancelled;
    EXPECT_NO_THROW(result = core.plan(soon(5)));
    EXPECT_EQ(planning_cancelled, caller_token);
  }
  EXPECT_EQ(planning_cancelled, original_token);
  EXPECT_GE(calls, 3u);
  EXPECT_FALSE(result.path);
  EXPECT_EQ(core.ground().pendingCount(), pending);
  EXPECT_EQ(core.map().revision(), revision);
  EXPECT_EQ(core.executingSequenceId(), 0u);
  EXPECT_TRUE(core.takeInvalidations().empty());
}


TEST(LocalPlanningCore, CancellationDuringNoTargetDrainReturnsIncomplete) {
  auto params = mgg_test::sceneParams();
  params.window.window_size_m = {6, 6, 3};
  params.ground_recheck_s = 0;
  LocalPlanningCore core(params);
  const mgg_test::Corridor corridor;
  observe(core, corridor, basePose(.1, .1));
  auto request = follow("cancel_wait", "guidance", drivingPoint(1.5, .1));
  request.mode = LocalMode::kExplore;
  ASSERT_TRUE(core.setMode(request).accepted);
  core.setGroundRecheckBudget(.02);
  std::size_t calls = 0;
  LocalPlanResult result;
  {
    PlanningCancellationScope cancel([&] { ++calls; return calls == 1 || calls >= 4; });
    EXPECT_NO_THROW(result = core.plan(soon(5)));
  }
  EXPECT_GE(calls, 4u);
  EXPECT_FALSE(result.checks_complete);
  EXPECT_FALSE(result.path);
  EXPECT_GT(core.ground().pendingCount(), 0);
  EXPECT_EQ(core.executingSequenceId(), 0u);
}

namespace {

/// A drone in a tunnel 3 m high whose lower 2.2 m a wall closes at x 3.1.
struct DroneTunnel {
  Eigen::AlignedBox3d wall{Eigen::Vector3d(3.1, -2.5, -0.1),
                           Eigen::Vector3d(3.5, 2.5, 2.1)};
  mgg::test::SyntheticScene scene{
      {{Eigen::Vector3d(-30, -10, -0.3), Eigen::Vector3d(40, 10, -0.1)},
       {Eigen::Vector3d(-30, 2.5, -0.1), Eigen::Vector3d(40, 2.9, 3.1)},
       {Eigen::Vector3d(-30, -2.9, -0.1), Eigen::Vector3d(40, -2.5, 3.1)},
       {Eigen::Vector3d(-30, -10, 3.1), Eigen::Vector3d(40, 10, 3.3)},
       wall}};
  /// Half the lidar's vertical fan, and its rings.
  double fan_rad = 1.5;
  int rings = 60;
  OdomScan scan(const StateVec& pose) const {
    mgg::test::SyntheticLidar lidar;
    lidar.azimuth_rays = 180;
    lidar.elevation_rays = rings;
    lidar.min_elevation_rad = -fan_rad;
    lidar.max_elevation_rad = fan_rad;
    OdomScan s;
    s.origin = pose.head<3>();
    s.points = mgg::test::syntheticScan(scene, s.origin, lidar);
    return s;
  }
};

LocalPlanningParams droneParams() {
  auto p = mgg_test::sceneParams();
  p.robot.type = RobotType::kAerialRobot;
  p.robot.size = {0.6, 0.6, 0.3};
  p.planning.v_max = 1.5;
  p.window.follow_vertical = true;
  return p;
}

}  // namespace

TEST(LocalPlanningCoreAerial, ClimbsOverAWallThroughKnownFreeSpaceOnly) {
  // The wall 1.4 m high here: over it the drone keeps its 0.6 m underneath
  // (kUnderM), which the fixture's 1.0 m gap under the roof has no room for.
  DroneTunnel tunnel;
  tunnel.wall = Eigen::AlignedBox3d(Eigen::Vector3d(3.1, -2.5, -0.1),
                                    Eigen::Vector3d(3.5, 2.5, 1.3));
  tunnel.scene.solids.back() = {tunnel.wall.min(), tunnel.wall.max()};
  LocalPlanningCore core(droneParams());
  const StateVec pose(0, 0, 1.5, 0);
  core.onOdometry(pose);
  for (int i = 0; i < 3; ++i) core.onScan(tunnel.scan(pose), pose);
  ASSERT_TRUE(core.setMode(follow("s", "r", Eigen::Vector3d(6, 0, 1.5))).accepted);
  const auto result = core.plan(soon());
  ASSERT_TRUE(result.path) << result.reason;
  const auto& poses = result.path->poses;
  EXPECT_EQ(poses.front(), pose);
  // Over the wall, through the gap above it, its body never touching it;
  // the shadowed target behind the wall is unknown, so it stops short.
  EXPECT_GT(poses.back().x(), 3.5);
  EXPECT_FALSE(result.path->reaches_goal);
  const Eigen::Vector3d half(0.3, 0.3, 0.15);
  for (size_t i = 1; i < poses.size(); ++i)
    for (int k = 0; k <= 50; ++k) {
      const Eigen::Vector3d p =
          poses[i - 1].head<3>() + (poses[i] - poses[i - 1]).head<3>() * (k / 50.0);
      EXPECT_FALSE(tunnel.wall.intersects(Eigen::AlignedBox3d(p - half, p + half)))
          << p.transpose();
    }

  // The next cycle keeps the committed prefix and extends it.
  LocalFeedback fb;
  fb.session_id = "s";
  fb.epoch = core.epoch();
  fb.sequence_id = result.path->sequence_id;
  fb.executing = true;
  fb.progress_m = 0.3;
  fb.speed_mps = 0.5;
  core.onFeedback(fb);
  const StateVec moved(0.3, 0, 1.6, 0);
  core.onOdometry(moved);
  core.onScan(tunnel.scan(moved), moved);
  const auto next = core.plan(soon());
  ASSERT_TRUE(next.path) << next.reason;
  EXPECT_EQ(next.path->kind, LocalPathKind::kExtend);
  EXPECT_EQ(next.path->extends_sequence_id, result.path->sequence_id);
  EXPECT_EQ(next.path->poses.front(), poses.front());
}

TEST(LocalPlanningCoreAerial, HeadsForAGoalBeyondTheWindowAlongItsGuidance) {
  DroneTunnel tunnel;
  tunnel.scene.solids.pop_back();
  tunnel.scene.solids.push_back(
      {Eigen::Vector3d(-5.5, -10, -0.1), Eigen::Vector3d(-5.1, 10, 3.1)});
  tunnel.scene.solids.push_back(
      {Eigen::Vector3d(18.1, -10, -0.1), Eigen::Vector3d(18.5, 10, 3.1)});  // no wall, but an end 17 m on
  tunnel.scene.solids.push_back(
      {Eigen::Vector3d(17.1, -10, -0.1), Eigen::Vector3d(17.5, 10, 3.1)});
  // An OS1-32's fan: the column over and under the hovering drone is never
  // observed, and departures through it are excused (kBlindRadiusM).
  tunnel.fan_rad = 0.3927;
  tunnel.rings = 32;
  LocalPlanningCore core(droneParams());
  const StateVec pose(0, 0, 1.5, 0);
  core.onOdometry(pose);
  for (int i = 0; i < 3; ++i) core.onScan(tunnel.scan(pose), pose);
  // Guidance of the goal alone, 20 m down the tunnel: past the window.
  ASSERT_TRUE(core.setMode(follow("s", "r", Eigen::Vector3d(20, 0, 1.5))).accepted);
  const auto result = core.plan(soon());
  ASSERT_TRUE(result.path) << result.reason;
  EXPECT_GT(result.path->poses.back().x(), 5.0);
  EXPECT_FALSE(result.path->reaches_goal);
  // Poses a metre apart at most: the commitment is cut on one.
  const auto& poses = result.path->poses;
  for (size_t i = 1; i < poses.size(); ++i)
    EXPECT_LE((poses[i] - poses[i - 1]).head<3>().norm(), 1.0 + 1e-9);
  // Cruise-speed commitment extends beyond hover so the drone accelerates cleanly.
  EXPECT_GT(result.path->commit_length_m, 2.5);
  EXPECT_LE(result.path->commit_length_m, 6.0);
}

TEST(LocalPlanningCoreAerial, AimsWhereItsRouteFirstLeavesTheWindowNotAtALaterPassOfIt) {
  // Two lanes either side of a partition that ends 12 m on, beyond the
  // window. The route runs out along the drone's lane, round the end and
  // back along the other lane: its last waypoint in the window is abreast
  // of the drone, behind the partition. Aimed at that, the drone flew
  // backward along its own lane to the cell nearest it.
  DroneTunnel tunnel;
  tunnel.scene.solids.pop_back();
  tunnel.scene.solids.push_back(
      {Eigen::Vector3d(-5.5, -10, -0.1), Eigen::Vector3d(-5.1, 10, 3.1)});
  tunnel.scene.solids.push_back(
      {Eigen::Vector3d(18.1, -10, -0.1), Eigen::Vector3d(18.5, 10, 3.1)});
  tunnel.scene.solids.push_back(
      {Eigen::Vector3d(-30, -0.2, -0.1), Eigen::Vector3d(12, 0.2, 3.1)});
  LocalPlanningCore core(droneParams());
  const StateVec pose(0, 1.3, 1.5, 0);
  core.onOdometry(pose);
  for (int i = 0; i < 3; ++i) core.onScan(tunnel.scan(pose), pose);
  auto request = follow("s", "r", Eigen::Vector3d(-20, -1.3, 1.5));
  for (double x = 1; x <= 14; x += 1) request.route.emplace_back(x, 1.3, 1.5);
  for (double x = 14; x >= -20; x -= 1) request.route.emplace_back(x, -1.3, 1.5);
  ASSERT_TRUE(core.setMode(request).accepted);
  const auto result = core.plan(soon());
  ASSERT_TRUE(result.path) << result.reason;
  // Forward along its own lane toward where the route leaves the window
  // (aimed at the later pass it flew 4.4 m backward).
  EXPECT_GT(result.path->poses.back().x(), 3.0);
  for (const auto& p : result.path->poses) EXPECT_GT(p.y(), 0.5) << p.transpose();
}

TEST(LocalPlanningCoreAerial, ACommitmentEndingAtTheGoalIsTheFinalPath) {
  DroneTunnel tunnel;
  tunnel.scene.solids.pop_back();
  tunnel.scene.solids.push_back(
      {Eigen::Vector3d(-5.5, -10, -0.1), Eigen::Vector3d(-5.1, 10, 3.1)});
  tunnel.scene.solids.push_back(
      {Eigen::Vector3d(18.1, -10, -0.1), Eigen::Vector3d(18.5, 10, 3.1)});
  tunnel.scene.solids.push_back(
      {Eigen::Vector3d(17.1, -10, -0.1), Eigen::Vector3d(17.5, 10, 3.1)});
  LocalPlanningCore core(droneParams());
  StateVec pose(0, 0, 1.5, 0);
  core.onOdometry(pose);
  for (int i = 0; i < 3; ++i) core.onScan(tunnel.scan(pose), pose);
  const Eigen::Vector3d goal(1.5, 0, 1.5);
  ASSERT_TRUE(core.setMode(follow("s", "r", goal)).accepted);
  const auto first = core.plan(soon());
  ASSERT_TRUE(first.path) << first.reason;
  ASSERT_TRUE(first.path->reaches_goal);
  // Held 0.7 m short, where its commitment ends at the goal.
  LocalFeedback fb;
  fb.session_id = "s";
  fb.epoch = core.epoch();
  fb.sequence_id = first.path->sequence_id;
  fb.executing = true;
  fb.progress_m = 0.8;
  core.onFeedback(fb);
  pose = StateVec(0.8, 0, 1.5, 0);
  core.onOdometry(pose);
  core.onScan(tunnel.scan(pose), pose);
  const auto next = core.plan(soon());
  ASSERT_TRUE(next.path) << next.reason;
  EXPECT_TRUE(next.path->reaches_goal);
  EXPECT_EQ(next.path->kind, LocalPathKind::kExtend);
  EXPECT_LE((next.path->poses.back().head<3>() - goal).norm(), 1e-9);
}

TEST(LocalPlanningCoreAerial, RoundsAWallsEndWithoutCuttingItsCorner) {
  // A wall from the tunnel's side to y 0.25, full height; the target behind
  // it. A diagonal grid step past its end sweeps the body over the corner:
  // the search must not take one the published path's check refuses.
  for (double y0 = -0.4; y0 <= 0.0 + 1e-9; y0 += 0.05) {
    DroneTunnel tunnel;
    tunnel.scene.solids.pop_back();
    tunnel.scene.solids.push_back(
        {Eigen::Vector3d(1.5, 0.25, -0.1), Eigen::Vector3d(1.9, 2.5, 3.1)});
    LocalPlanningCore core(droneParams());
    const StateVec pose(0, y0, 1.5, 0);
    core.onOdometry(pose);
    for (int i = 0; i < 3; ++i) core.onScan(tunnel.scan(pose), pose);
    ASSERT_TRUE(core.setMode(follow("s", "r", Eigen::Vector3d(3.0, 1.5, 1.5))).accepted);
    const auto result = core.plan(soon());
    EXPECT_TRUE(result.path) << "start y " << y0 << ": " << result.reason;
  }
}

TEST(LocalPlanningCoreAerial, KeepsItsFreeSpaceUnderItOverARobot) {
  // A robot's height of obstacle (0.6 m) across the tunnel, between the drone,
  // 1.3 m above the floor, and its target. Before, it flew straight over,
  // its underside 0.55 m above it: a route flew as low as its body certified
  // (0.28 m over a parked Bunker on the way home: SubT, 2026-11-15).
  DroneTunnel tunnel;
  tunnel.scene.solids.pop_back();
  tunnel.scene.solids.push_back(
      {Eigen::Vector3d(-5.5, -10, -0.1), Eigen::Vector3d(-5.1, 10, 3.1)});
  tunnel.scene.solids.push_back(
      {Eigen::Vector3d(18.1, -10, -0.1), Eigen::Vector3d(18.5, 10, 3.1)});
  const Eigen::AlignedBox3d robot(Eigen::Vector3d(1.7, -2.5, -0.1),
                                  Eigen::Vector3d(2.3, 2.5, 0.5));
  tunnel.scene.solids.push_back({robot.min(), robot.max()});
  LocalPlanningCore core(droneParams());
  const StateVec pose(0, 0, 1.2, 0);
  core.onOdometry(pose);
  for (int i = 0; i < 3; ++i) core.onScan(tunnel.scan(pose), pose);
  ASSERT_TRUE(core.setMode(follow("s", "r", Eigen::Vector3d(4.0, 0, 1.2))).accepted);
  const auto result = core.plan(soon());
  ASSERT_TRUE(result.path) << result.reason;
  const auto& poses = result.path->poses;
  EXPECT_GT(poses.back().x(), 2.6);
  // Wherever the body is over the robot, its underside is 0.6 m above it
  // (AerialLocalPlanner::kUnderM).
  const Eigen::Vector3d half(0.3, 0.3, 0.15);
  for (size_t i = 1; i < poses.size(); ++i)
    for (int k = 0; k <= 50; ++k) {
      const Eigen::Vector3d p =
          poses[i - 1].head<3>() + (poses[i] - poses[i - 1]).head<3>() * (k / 50.0);
      if (std::abs(p.x() - 2.0) < 0.3 + half.x())
        EXPECT_GE(p.z() - half.z(), robot.max().z() + 0.6)
            << p.transpose();
    }
}

TEST(LocalPlanningCoreAerial, FliesOntoAnExplorationViewpoint) {
  // A viewpoint 1.5 m off is not reached yet: the selector retires it only
  // within 1 m, so a ground robot's 2 m arrival would hold the drone short.
  DroneTunnel tunnel;
  tunnel.scene.solids.pop_back();
  tunnel.scene.solids.push_back(
      {Eigen::Vector3d(-5.5, -10, -0.1), Eigen::Vector3d(-5.1, 10, 3.1)});
  tunnel.scene.solids.push_back(
      {Eigen::Vector3d(18.1, -10, -0.1), Eigen::Vector3d(18.5, 10, 3.1)});
  LocalPlanningCore core(droneParams());
  const StateVec pose(0, 0, 1.5, 0);
  core.onOdometry(pose);
  for (int i = 0; i < 3; ++i) core.onScan(tunnel.scan(pose), pose);
  auto request = follow("s", "r", Eigen::Vector3d::Zero());
  request.mode = LocalMode::kExplore;
  ASSERT_TRUE(core.setMode(request).accepted);
  LocalGuidance guidance;
  guidance.session_id = "s";
  guidance.sequence_id = 1;
  guidance.kind = GuidanceKind::kTarget;
  guidance.target = Eigen::Vector3d(1.5, 0, 1.5);
  guidance.route = {pose.head<3>(), guidance.target};
  core.setGuidance(guidance);
  const auto result = core.plan(soon());
  ASSERT_TRUE(result.path) << result.reason;
  EXPECT_TRUE(result.path->reaches_goal);
  EXPECT_LT((result.path->poses.back().head<3>() - guidance.target).norm(), 0.5);
}

TEST(LocalPlanningCoreAerial, NeverRefusesItsOwnSearch) {
  // Pillars at odd offsets in the tunnel: whatever the search finds, its
  // published pieces pass the same sweep check; it never refuses itself.
  int refused = 0, planned = 0;
  for (int seed = 0; seed < 60; ++seed) {
    DroneTunnel tunnel;
    tunnel.scene.solids.pop_back();
    for (int k = 0; k < 10; ++k) {
      const double x = 1.0 + k * 0.55 + 0.13 * ((seed * 7 + k * 3) % 5);
      const double y = -2.0 + 0.37 * ((seed * 5 + k * 11) % 11);
      tunnel.scene.solids.push_back(
          {Eigen::Vector3d(x, y, -0.1), Eigen::Vector3d(x + 0.23, y + 0.31, 3.1)});
    }
    LocalPlanningCore core(droneParams());
    const StateVec pose(0, 0.05 * seed - 0.3, 1.5, 0);
    core.onOdometry(pose);
    for (int i = 0; i < 3; ++i) core.onScan(tunnel.scan(pose), pose);
    ASSERT_TRUE(core.setMode(follow("s", "r", Eigen::Vector3d(7.0, 0.3, 1.5))).accepted);
    const auto result = core.plan(soon());
    if (result.path) ++planned;
    if (result.reason.rfind("route refused", 0) == 0) {
      ++refused;
      ADD_FAILURE() << "seed " << seed << ": " << result.reason;
    }
  }
  EXPECT_EQ(refused, 0);
  EXPECT_GT(planned, 30);
}

TEST(LocalPlanningCoreAerial, LeavesAWallItsBodyTouchesAndGoesNoNearerToIt) {
  // Flown a voxel wide of its path, the drone hovers with its body in the
  // wall's occupied voxels (the wall at y 2.5, its voxels from 2.4; the
  // body to 2.45). Every step from there swept through its own start and
  // was refused: it hung there for the rest of a Return Home (SubT fleet
  // run, 2026-11-14).
  DroneTunnel tunnel;
  tunnel.scene.solids.pop_back();
  tunnel.scene.solids.push_back(
      {Eigen::Vector3d(-5.5, -10, -0.1), Eigen::Vector3d(-5.1, 10, 3.1)});
  tunnel.scene.solids.push_back(
      {Eigen::Vector3d(18.1, -10, -0.1), Eigen::Vector3d(18.5, 10, 3.1)});
  LocalPlanningCore core(droneParams());
  const StateVec pose(0, 2.15, 1.5, 0);
  core.onOdometry(pose);
  for (int i = 0; i < 3; ++i) core.onScan(tunnel.scan(pose), pose);
  // Away from the wall: a path.
  ASSERT_TRUE(core.setMode(follow("s", "r", Eigen::Vector3d(4, 0, 1.5))).accepted);
  const auto away = core.plan(soon());
  ASSERT_TRUE(away.path) << away.reason;
  for (const auto& p : away.path->poses) EXPECT_LE(p.y(), pose.y() + 1e-9);
  EXPECT_LT(away.path->poses.back().y(), 1.0);
  // Into the wall: no step, the voxels it touches are no way through.
  ASSERT_TRUE(core.setMode(follow("t", "r", Eigen::Vector3d(0, 4, 1.5))).accepted);
  const auto into = core.plan(soon());
  EXPECT_FALSE(into.path);
}

TEST(LocalPlanningCoreAerial, FineGridEscapeFallbackLeavesNarrowSlot) {
  // Narrow slot (~1.3 m wide) with low roof (1.65 m): a 0.2 m fine-grid
  // escape fallback finds a certified path when a coarse 0.4 m step straddles.
  DroneTunnel tunnel;
  tunnel.scene.solids.clear();
  tunnel.scene.solids.push_back({Eigen::Vector3d(-10, -10, -0.1), Eigen::Vector3d(10, 10, 0.05)});
  tunnel.scene.solids.push_back({Eigen::Vector3d(-10, -10, 1.65), Eigen::Vector3d(10, 10, 1.9)});
  tunnel.scene.solids.push_back({Eigen::Vector3d(-10, -10, 0.0), Eigen::Vector3d(10, -0.68, 1.7)});
  tunnel.scene.solids.push_back({Eigen::Vector3d(-10, 0.68, 0.0), Eigen::Vector3d(10, 10, 1.7)});
  LocalPlanningCore core(droneParams());
  const StateVec pose(0, 0.05, 1.2, 0);
  core.onOdometry(pose);
  for (int i = 0; i < 3; ++i) core.onScan(tunnel.scan(pose), pose);
  ASSERT_TRUE(core.setMode(follow("s", "r", Eigen::Vector3d(4.0, 0.0, 1.2))).accepted);
  const auto out = core.plan(soon());
  ASSERT_TRUE(out.path) << out.reason;
  EXPECT_GT(out.path->poses.back().x(), 1.5);
}

TEST(LocalPlanningCoreAerial, FineGridEscapeLeavesLowRoofPocketWhereUnderMarginDoesNotFit) {
  // Low roof (1.35 m clear height): kUnderM = 0.6 cannot fit > 1 m out, so
  // the fine-grid escape fallback lifts only kUnderM while preserving full
  // body obstacle clearance so the drone can leave the pocket safely.
  DroneTunnel tunnel;
  tunnel.scene.solids.clear();
  tunnel.scene.solids.push_back({Eigen::Vector3d(-10, -10, -0.1), Eigen::Vector3d(10, 10, 0.05)});
  tunnel.scene.solids.push_back({Eigen::Vector3d(-10, -10, 1.40), Eigen::Vector3d(10, 10, 1.8)});
  tunnel.scene.solids.push_back({Eigen::Vector3d(-10, -10, 0.0), Eigen::Vector3d(10, -1.5, 1.6)});
  tunnel.scene.solids.push_back({Eigen::Vector3d(-10, 1.5, 0.0), Eigen::Vector3d(10, 10, 1.6)});
  LocalPlanningCore core(droneParams());
  const StateVec pose(0, 0.0, 0.85, 0);
  core.onOdometry(pose);
  for (int i = 0; i < 3; ++i) core.onScan(tunnel.scan(pose), pose);
  ASSERT_TRUE(core.setMode(follow("s", "r", Eigen::Vector3d(4.0, 0.0, 0.85))).accepted);
  const auto out = core.plan(soon());
  ASSERT_TRUE(out.path) << out.reason;
  EXPECT_GT(out.path->poses.back().x(), 1.5);
}

TEST(LocalPlanningCoreAerial, CommitExtendsAheadOfDroneWhenAtPrefixEnd) {
  DroneTunnel tunnel;
  tunnel.scene.solids.pop_back();
  tunnel.scene.solids.push_back(
      {Eigen::Vector3d(-5.5, -10, -0.1), Eigen::Vector3d(-5.1, 10, 3.1)});
  tunnel.scene.solids.push_back(
      {Eigen::Vector3d(18.1, -10, -0.1), Eigen::Vector3d(18.5, 10, 3.1)});
  const auto p = droneParams();
  mgg::RollingVoxelMap map(p.window);
  for (double x : {3.0, 6.5}) {
    const StateVec at(x, 0, 1.5, 0);
    for (int i = 0; i < 3; ++i)
      map.insertScan(tunnel.scan(at).points, at.head<3>(), at.head<3>());
  }
  mgg::AerialLocalPlanner planner(map, p.planning, p.robot);
  mgg::LocalPathPlan executing;
  executing.session_id = "s";
  executing.request_id = "r";
  executing.epoch = 1;
  executing.sequence_id = 1;
  for (int i = 3; i <= 6; ++i) {
    executing.poses.emplace_back(double(i), 0.0, 1.5, 0.0);
    executing.reverse.push_back(false);
  }
  executing.poses.emplace_back(6.5, 0.0, 1.5, 0.0);
  executing.reverse.push_back(false);
  executing.commit_length_m = 3.5;
  executing.prefix_length = executing.poses.size();

  mgg::LocalPlanInputs in;
  in.session_id = "s";
  in.request_id = "r";
  in.epoch = 1;
  in.sequence_id = 2;
  in.pose = StateVec(6.5, 0.0, 1.5, 0.0);
  in.target = Eigen::Vector3d(20.0, 0.0, 1.5);
  in.executing_path = executing;
  in.progress_m = 0.0;
  in.speed_mps = 0.0;
  in.braking.deceleration_mps2 = 1.5;
  in.deadline = soon();
  const auto result = planner.plan(in);
  ASSERT_TRUE(result.path) << result.reason;
  EXPECT_EQ(result.path->kind, mgg::LocalPathKind::kExtend);
  EXPECT_GT(result.path->commit_length_m, 5.5);
}

TEST(LocalPlanningCore, FollowRouteKeepsLastValidGuidanceRouteOnTransientNone) {
  mgg_test::Corridor corridor;
  const StateVec base = basePose(0.1, 0.1);
  LocalPlanningCore core(mgg_test::sceneParams());
  observe(core, corridor, base);
  ASSERT_TRUE(
      core.setMode(follow("s1", "r1", drivingPoint(14.1, 0.1))).accepted);
  LocalGuidance target;
  target.session_id = "s1";
  target.sequence_id = 1;
  target.kind = GuidanceKind::kTarget;
  target.target = drivingPoint(14.1, 0.1);
  target.route = {drivingPoint(0.1, 0.1), drivingPoint(3.1, 0.9),
                  drivingPoint(14.1, 0.1)};
  core.setGuidance(target);
  EXPECT_TRUE(core.hasActiveRouteGuidance());
  // Transient global-route refusal sends NONE with an empty route; FOLLOW_ROUTE
  // must retain the last valid corridor route instead of beelining to target.
  LocalGuidance none;
  none.session_id = "s1";
  none.sequence_id = 2;
  none.kind = GuidanceKind::kNone;
  core.setGuidance(none);
  EXPECT_TRUE(core.hasActiveRouteGuidance());
  const auto result = core.plan(soon());
  ASSERT_TRUE(result.path) << result.reason;
  EXPECT_GT(result.path->poses.back().y(), 0.45);
}

TEST(LocalPlanningCore, AerialUnknown3DTargetBehindWallDetoursTo3DFrontier) {
  // Drone hovering at (0, 0, 1.5) inside a known 3D chamber x in [-4, 0.6],
  // y in [-2, 2], z in [0.5, 2.5], with a solid wall at x = 0.6 blocking direct
  // progress toward an unknown 3D target at (10, 0, 3.5). Unknown air borders
  // the chamber's rear/sides, so AerialLocalPlanner must route to a 3D frontier
  // instead of returning blocked.
  const auto p = droneParams();
  mgg::RollingVoxelMap map(p.window);
  std::vector<Eigen::Vector3d> pts;
  // Rays terminating at x = 0.6 (wall) and y = ±2.0 (side walls) carve free 3D
  // interior while leaving x < -3.0 and z > 2.4 unknown frontiers.
  const Eigen::Vector3d origin(0.0, 0.0, 1.5);
  for (double y = -2.0; y <= 2.01; y += 0.2)
    for (double z = 0.6; z <= 2.41; z += 0.2)
      pts.emplace_back(0.6, y, z);
  for (double x = -3.0; x <= 0.61; x += 0.2)
    for (double z = 0.6; z <= 2.41; z += 0.2) {
      pts.emplace_back(x, -2.0, z);
      pts.emplace_back(x, 2.0, z);
    }
  for (double x = -3.0; x <= 0.61; x += 0.2)
    for (double y = -2.0; y <= 2.01; y += 0.2)
      pts.emplace_back(x, y, 0.4);
  for (int i = 0; i < 3; ++i) map.insertScan(pts, origin, origin);

  mgg::AerialLocalPlanner planner(map, p.planning, p.robot);
  mgg::LocalPlanInputs in;
  in.session_id = "drone-s1";
  in.request_id = "drone-r1";
  in.epoch = 1;
  in.sequence_id = 1;
  in.pose = StateVec(0.0, 0.0, 1.5, 0.0);
  in.target = Eigen::Vector3d(10.0, 0.0, 3.5);
  in.speed_mps = 0.0;
  in.braking.deceleration_mps2 = 1.5;
  in.deadline = soon();
  ASSERT_EQ(map.getVoxelStatus(*in.target), mgg::VoxelStatus::kUnknown);
  const auto result = planner.plan(in);
  ASSERT_TRUE(result.path) << result.reason;
  EXPECT_EQ(result.status, mgg::LocalStatus::kMoving);
  EXPECT_GT((result.path->poses.back().head<3>() - origin).norm(), 0.3);
}

TEST(LocalPlanningCore, AerialLocalPlannerFollowsCoarseRouteAroundWallEvenWhenTargetInsideWindow) {
  // Drone at (0, 0, 1.5), wall along y = 1.0 blocking direct travel to target
  // (0, 3.0, 1.5) which is inside the 20x20x8 window. Coarse route goes east
  // along y = 0 out to x = 14 (outside window) and comes back at y = 3.0.
  // AerialLocalPlanner must fly east along coarse_route instead of straight
  // north into the wall.
  const auto p = droneParams();
  mgg::RollingVoxelMap map(p.window);
  const Eigen::Vector3d origin(0.0, 0.0, 1.5);
  std::vector<Eigen::Vector3d> pts;
  for (double x = -3.0; x <= 6.01; x += 0.2)
    for (double z = 0.6; z <= 2.41; z += 0.2) {
      pts.emplace_back(x, 1.0, z);
      pts.emplace_back(x, -2.0, z);
    }
  for (double y = -2.0; y <= 1.01; y += 0.2)
    for (double z = 0.6; z <= 2.41; z += 0.2) {
      pts.emplace_back(-3.0, y, z);
      pts.emplace_back(6.0, y, z);
    }
  for (double x = -3.0; x <= 6.01; x += 0.2)
    for (double y = -2.0; y <= 1.01; y += 0.2)
      pts.emplace_back(x, y, 0.4);
  for (int i = 0; i < 3; ++i) map.insertScan(pts, origin, origin);

  mgg::AerialLocalPlanner planner(map, p.planning, p.robot);
  mgg::LocalPlanInputs in;
  in.session_id = "drone-wall-s1";
  in.request_id = "drone-wall-r1";
  in.epoch = 1;
  in.sequence_id = 1;
  in.pose = StateVec(0.0, 0.0, 1.5, 0.0);
  in.target = Eigen::Vector3d(0.0, 3.0, 1.5);
  in.coarse_route = {
      {0.0, 0.0, 1.5},  {2.0, 0.0, 1.5},  {4.0, 0.0, 1.5},
      {8.0, 0.0, 1.5},  {14.0, 0.0, 1.5}, {14.0, 3.0, 1.5},
      {0.0, 3.0, 1.5},
  };
  in.speed_mps = 0.0;
  in.braking.deceleration_mps2 = 1.5;
  in.deadline = soon();
  const auto result = planner.plan(in);
  ASSERT_TRUE(result.path) << result.reason;
  EXPECT_EQ(result.status, mgg::LocalStatus::kMoving);
  EXPECT_GT(result.path->poses.back().x(), 2.0);
}

TEST(LocalPlanningCore, AerialLocalPlannerSmoothsAndCenters3DCorridorWithEsdf) {
  auto p = droneParams();
  p.window.window_size_m = Eigen::Vector3d(16.0, 16.0, 6.0);
  p.window.resolution = 0.2;
  p.window.follow_vertical = true;
  p.planning.v_max = 3.0;
  mgg::RollingVoxelMap map(p.window);

  // Carve an L-shaped 3D corridor: +x leg (x in [-2, 5.5], y in [-1.5, 1.5],
  // z in [0.6, 3.6]) turning +y into (x in [2.5, 5.5], y in [-1.5, 6.0],
  // z in [0.6, 4.2]), with an inner corner block at x <= 2.3, y >= 1.5.
  std::vector<Eigen::Vector3d> pts;
  const Eigen::Vector3d sensor_a(0.0, 0.0, 1.8);
  const Eigen::Vector3d sensor_b(4.0, 0.0, 2.0);
  const Eigen::Vector3d sensor_c(4.0, 3.5, 2.4);
  for (double x = -2.0; x <= 5.61; x += 0.2) {
    for (double y = -1.6; y <= 6.01; y += 0.2) {
      const bool in_leg1 = (x >= -2.0 && x <= 5.5 && y >= -1.5 && y <= 1.5);
      const bool in_leg2 = (x >= 2.5 && x <= 5.5 && y >= -1.5 && y <= 6.0);
      if (in_leg1 || in_leg2) {
        pts.emplace_back(x, y, 0.4);   // floor
        pts.emplace_back(x, y, 4.2);   // ceiling
      } else {
        for (double z = 0.4; z <= 4.21; z += 0.2) pts.emplace_back(x, y, z);
      }
    }
  }
  for (const auto& origin : {sensor_a, sensor_b, sensor_c}) {
    for (int k = 0; k < 2; ++k) map.insertScan(pts, origin, sensor_b);
  }
  map.recenter(sensor_a);
  map.insertScan(pts, sensor_a, sensor_a);

  mgg::AerialLocalPlanner planner(map, p.planning, p.robot);
  mgg::LocalPlanInputs in;
  in.session_id = "drone-esdf-s1";
  in.request_id = "drone-esdf-r1";
  in.epoch = 1;
  in.sequence_id = 1;
  in.pose = StateVec(0.0, 0.0, 1.8, 0.0);
  in.target = Eigen::Vector3d(4.0, 5.0, 2.8);
  in.speed_mps = 1.0;
  in.braking.deceleration_mps2 = 2.5;
  in.deadline = soon();
  const auto result = planner.plan(in);
  ASSERT_TRUE(result.path) << result.reason;
  EXPECT_EQ(result.status, mgg::LocalStatus::kMoving);
  EXPECT_TRUE(planner.pathStillCertified(*result.path, 0.0)) << planner.lastRefusal();
  EXPECT_GT(result.path->poses.back().y(), 4.0);
  EXPECT_GT(result.path->poses.back().z(), 2.3);
  // Smooth 3D bend should trigger curvature/clearance speed regulation below v_max.
  EXPECT_GT(result.path->speed_cap_mps, 0.0);
  EXPECT_LT(result.path->speed_cap_mps, p.planning.v_max);
  // Every interior pose stays clear of obstacles via 3D ESDF centering.
  for (std::size_t i = 1; i + 1 < result.path->poses.size(); ++i) {
    const auto dg = map.distanceAndGradient(result.path->poses[i].head<3>());
    ASSERT_TRUE(dg);
    EXPECT_GT(dg->distance, 0.45);
  }
}

TEST(LocalPlanningCore, AerialLocalPlannerSmoothsSpliceElbowWithoutSharpBend) {
  // Drone executing a straight +x prefix; target shifts 50 deg north-east.
  // Verify C^2 splice smoothing eliminates the sharp elbow right at prefix.back().
  auto p = droneParams();
  p.window.window_size_m = Eigen::Vector3d(16.0, 16.0, 6.0);
  p.window.resolution = 0.2;
  p.window.follow_vertical = true;
  p.planning.v_max = 3.0;
  mgg::RollingVoxelMap map(p.window);

  // Carve an open 12x12x4 m room (floor z=0.4, ceiling z=4.2, perimeter walls
  // at x=-3/9 and y=-3/9 so lidar rays carve the full z=2.0 flight plane).
  std::vector<Eigen::Vector3d> pts;
  for (double x = -3.0; x <= 9.01; x += 0.2) {
    for (double y = -3.0; y <= 9.01; y += 0.2) {
      pts.emplace_back(x, y, 0.4);
      pts.emplace_back(x, y, 4.2);
      if (x <= -2.9 || x >= 8.9 || y <= -2.9 || y >= 8.9) {
        for (double z = 0.6; z <= 4.01; z += 0.2) pts.emplace_back(x, y, z);
      }
    }
  }
  const Eigen::Vector3d origin(0.0, 0.0, 2.0);
  for (const auto& s : {origin, Eigen::Vector3d(5.0, 0.0, 2.0),
                        Eigen::Vector3d(5.0, 4.0, 2.0)}) {
    for (int k = 0; k < 2; ++k) map.insertScan(pts, s, origin);
  }

  mgg::AerialLocalPlanner planner(map, p.planning, p.robot);
  mgg::LocalPlanInputs in1;
  in1.session_id = "drone-elbow-s1";
  in1.request_id = "drone-elbow-r1";
  in1.epoch = 1;
  in1.sequence_id = 1;
  in1.pose = StateVec(0.0, 0.0, 2.0, 0.0);
  in1.target = Eigen::Vector3d(7.0, 0.0, 2.0);
  in1.speed_mps = 1.5;
  in1.braking.deceleration_mps2 = 2.5;
  in1.deadline = soon();
  const auto r1 = planner.plan(in1);
  ASSERT_TRUE(r1.path) << r1.reason;

  mgg::LocalPlanInputs in2 = in1;
  in2.sequence_id = 2;
  in2.pose = StateVec(0.5, 0.0, 2.0, 0.0);
  in2.progress_m = 0.5;
  in2.executing_path = *r1.path;
  in2.target = Eigen::Vector3d(6.5, 5.5, 2.2);
  in2.deadline = soon();
  const auto r2 = planner.plan(in2);
  ASSERT_TRUE(r2.path) << r2.reason;
  ASSERT_EQ(r2.path->kind, mgg::LocalPathKind::kExtend);
  ASSERT_GE(r2.path->prefix_length, 2u);
  ASSERT_GT(r2.path->poses.size(), r2.path->prefix_length + 1);
  const std::size_t j = r2.path->prefix_length - 1;
  const Eigen::Vector3d v1 = (r2.path->poses[j] - r2.path->poses[j - 1]).head<3>().normalized();
  const Eigen::Vector3d v2 = (r2.path->poses[j + 1] - r2.path->poses[j]).head<3>().normalized();
  const double turn_deg = std::acos(std::clamp(v1.dot(v2), -1.0, 1.0)) * 180.0 / M_PI;
  EXPECT_LT(turn_deg, 25.0);
}

TEST(LocalPlanningCore, AerialLocalPlannerSnapsCeilingTargetInsteadOfStalling) {
  // Reproduces a 3D click whose z landed inside/above a corridor ceiling while
  // far ahead along the corridor (x=6, z=3.4 when ceiling is at z=3.2).
  // AerialLocalPlanner must snap aim.z down into clear corridor air instead of
  // exhausting its search budget against the ceiling.
  auto p = droneParams();
  p.window.window_size_m = Eigen::Vector3d(16.0, 16.0, 6.0);
  p.window.resolution = 0.2;
  p.window.follow_vertical = true;
  mgg::RollingVoxelMap map(p.window);

  std::vector<Eigen::Vector3d> pts;
  for (double x = -2.0; x <= 7.01; x += 0.2) {
    for (double y = -2.0; y <= 2.01; y += 0.2) {
      pts.emplace_back(x, y, 0.4);
      pts.emplace_back(x, y, 3.2);  // solid ceiling
      if (x <= -1.9 || x >= 6.9 || y <= -1.9 || y >= 1.9) {
        for (double z = 0.6; z <= 3.01; z += 0.2) pts.emplace_back(x, y, z);
      }
    }
  }
  const Eigen::Vector3d origin(0.0, 0.0, 1.8);
  for (const auto& s : {origin, Eigen::Vector3d(4.0, 0.0, 1.8)}) {
    for (int k = 0; k < 2; ++k) map.insertScan(pts, s, origin);
  }

  mgg::AerialLocalPlanner planner(map, p.planning, p.robot);
  for (const double target_z : {3.3, 3.8}) {
    mgg::LocalPlanInputs in;
    in.session_id = "drone-ceil-s1";
    in.request_id = "drone-ceil-r1";
    in.epoch = 1;
    in.sequence_id = 1;
    in.pose = StateVec(0.0, 0.0, 1.8, 0.0);
    in.target = Eigen::Vector3d(6.0, 0.0, target_z);  // inside/above ceiling!
    in.speed_mps = 0.0;
    in.braking.deceleration_mps2 = 2.5;
    in.deadline = soon();
    const auto result = planner.plan(in);
    ASSERT_TRUE(result.path) << "target_z=" << target_z << ": " << result.reason;
    EXPECT_EQ(result.status, mgg::LocalStatus::kMoving);
    EXPECT_GT(result.path->poses.back().x(), 4.0);
    EXPECT_LT(result.path->poses.back().z(), 2.9);
  }
}

TEST(LocalPlanningCore, AerialLocalPlannerExtensionNeverCrossesPrefixOnReversal) {
  // Drone flying east along a committed prefix when target flips 180 deg behind
  // it. Any published kExtend tail must never cross or fold back over prefix
  // (which triggers AmbiguousRouteProgress on the executor).
  auto p = droneParams();
  p.window.window_size_m = Eigen::Vector3d(16.0, 16.0, 6.0);
  p.window.resolution = 0.2;
  p.window.follow_vertical = true;
  p.planning.v_max = 3.0;
  mgg::RollingVoxelMap map(p.window);

  std::vector<Eigen::Vector3d> pts;
  for (double x = -5.0; x <= 7.01; x += 0.2) {
    for (double y = -5.0; y <= 5.01; y += 0.2) {
      pts.emplace_back(x, y, 0.4);
      pts.emplace_back(x, y, 4.2);
      if (x <= -4.9 || x >= 6.9 || y <= -4.9 || y >= 4.9) {
        for (double z = 0.6; z <= 4.01; z += 0.2) pts.emplace_back(x, y, z);
      }
    }
  }
  const Eigen::Vector3d origin(0.0, 0.0, 2.0);
  for (const auto& s : {origin, Eigen::Vector3d(3.0, 0.0, 2.0),
                        Eigen::Vector3d(-2.0, 0.0, 2.0),
                        Eigen::Vector3d(2.0, 2.5, 2.0)}) {
    for (int k = 0; k < 2; ++k) map.insertScan(pts, s, origin);
  }

  mgg::AerialLocalPlanner planner(map, p.planning, p.robot);
  mgg::LocalPlanInputs in1;
  in1.session_id = "drone-rev-s1";
  in1.request_id = "drone-rev-r1";
  in1.epoch = 1;
  in1.sequence_id = 1;
  in1.pose = StateVec(0.0, 0.0, 2.0, 0.0);
  in1.target = Eigen::Vector3d(5.0, 0.0, 2.0);
  in1.speed_mps = 1.5;
  in1.braking.deceleration_mps2 = 2.5;
  in1.deadline = soon();
  const auto r1 = planner.plan(in1);
  ASSERT_TRUE(r1.path) << r1.reason;

  mgg::LocalPlanInputs in2 = in1;
  in2.sequence_id = 2;
  in2.pose = StateVec(0.5, 0.0, 2.0, 0.0);
  in2.progress_m = 0.5;
  in2.executing_path = *r1.path;
  in2.target = Eigen::Vector3d(-3.5, 0.0, 2.0);  // 180-deg behind!
  in2.deadline = soon();
  const auto r2 = planner.plan(in2);
  if (r2.path && r2.path->kind == mgg::LocalPathKind::kExtend) {
    ASSERT_GE(r2.path->prefix_length, 2u);
    mgg::LocalPathPlan prefix = *r2.path;
    prefix.poses.resize(r2.path->prefix_length);
    for (std::size_t i = r2.path->prefix_length; i < r2.path->poses.size(); ++i) {
      EXPECT_FALSE(mgg::extensionCrossesPrefix(
          prefix, r2.path->poses[i - 1], r2.path->poses[i]))
          << "Extension segment " << (i - 1) << "->" << i << " crossed prefix!";
    }
  }
}

TEST(LocalPlanningCore, ExploreDrivesToShortDiscoveryTargetWithinTwoMetres) {
  // Hardware frontier-tour discovery targets can lie < 2.0 m from the robot.
  // LocalPlanningCore must NOT apply the 2.0 m coverage tolerance that caused
  // LocalPlanner to drop aim into roam -> no_gain and loop in waiting forever.
  mgg_test::Corridor corridor;
  LocalPlanningCore core(mgg_test::sceneParams());
  core.setGroundRecheckBudget(5);
  Executor robot{core, corridor, "s1", basePose(0.1, 0.1)};
  observe(core, corridor, robot.at);
  auto request = follow("s1", "r1", Eigen::Vector3d::Zero());
  request.mode = LocalMode::kExplore;
  ASSERT_TRUE(core.setMode(request).accepted);
  LocalGuidance guidance;
  guidance.session_id = "s1";
  guidance.sequence_id = 1;
  guidance.kind = GuidanceKind::kTarget;
  guidance.target = drivingPoint(1.5, 0.1);  // 1.4 m ahead (< 2.0 m!)
  guidance.route = {guidance.target};
  guidance.reason = "guidance frontier discovery; tour: 1 of 1 cluster(s); unclustered frontier target";
  core.setGuidance(guidance);
  const auto plan = core.plan(soon(5));
  ASSERT_TRUE(plan.path) << plan.reason << " / " << plan.blocked_cause;
  EXPECT_EQ(plan.status, LocalStatus::kMoving);
  EXPECT_GT(plan.path->poses.back().x(), 0.9);
}
