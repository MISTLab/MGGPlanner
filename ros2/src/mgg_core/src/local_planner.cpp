#include "mgg_core/local_planner.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <tuple>

#include "mgg_core/departure.h"
#include "mgg_core/rolling_ground_search.h"
#include "mgg_core/local_route.h"
#include "mgg_core/planning_cancellation.h"
namespace mgg {
namespace {
using Clock = std::chrono::steady_clock;
// Records partial work too when deadline cancellation unwinds the search.
struct PhaseTimer {
  double& elapsed;
  Clock::time_point start = Clock::now();
  ~PhaseTimer() {
    elapsed += std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  }
};
// Restore the previous observer on both normal return and cancellation.
struct GridProfileScope {
  GroundProjection& ground;
  PlanProfile* previous;
  GridProfileScope(GroundProjection& ground, PlanProfile* profile)
      : ground(ground), previous(ground.profile()) { ground.setProfile(profile); }
  ~GridProfileScope() { ground.setProfile(previous); }
};
std::vector<Eigen::Vector3d> points(const LocalPathPlan& path) {
  std::vector<Eigen::Vector3d> out;
  for (const auto& p : path.poses) out.push_back(p.head<3>());
  return out;
}
bool interior(const Eigen::AlignedBox3d& window, const Eigen::Vector3d& p,
              double margin = 0.6) {
  return p.x() >= window.min().x() + margin &&
         p.x() <= window.max().x() - margin &&
         p.y() >= window.min().y() + margin &&
         p.y() <= window.max().y() - margin && p.z() >= window.min().z() &&
         p.z() <= window.max().z();
}
// Use identical controller samples for search connectors and published paths.
void appendDrivingSegment(LocalPathPlan& path, const StateVec& end) {
  const StateVec start = path.poses.back();
  const double distance = (end - start).head<3>().norm();
  const int steps = std::max(1, static_cast<int>(std::ceil(distance / 0.25)));
  for (int k = 1; k <= steps; ++k) {
    StateVec pose = start + (end - start) * (double(k) / steps);
    pose[3] = std::atan2(end.y() - start.y(), end.x() - start.x());
    path.poses.push_back(pose);
    path.reverse.push_back(false);
  }
}
/// Whether ground is observed under `p`, at driving height.
bool groundObserved(const GroundProjection& ground, const Eigen::Vector3d& p) {
  Eigen::Vector3d sample = p;
  VoxelStatus status = VoxelStatus::kUnknown;
  ground.projectSample(sample, status);
  return status == VoxelStatus::kOccupied;
}
// Until a path exits the root radius, its whole prefix may hang. After
// that first exit, appending a suffix cannot change this boundary.
std::size_t hangingDepartureEnd(const std::vector<Eigen::Vector3d>& pts,
                                const GroundProjection& ground, double radius) {
  std::size_t reach = 1;
  while (reach < pts.size() &&
         (pts[reach] - pts.front()).norm() <= radius + 1e-9)
    ++reach;
  if (reach == pts.size()) return reach - 1;
  for (std::size_t k = reach - 1; k > 0; --k)
    if (groundObserved(ground, pts[k])) return k;
  return 0;
}
}  // namespace
LocalPlanner::LocalPlanner(const MapInterface& map, const GroundLayer& layer,
                           CertificationCache& cache,
                           const PlanningParams& planning,
                           const RobotParams& robot, const SensorParams&)
    : map_(map),
      layer_(layer),
      cache_(cache),
      planning_(planning),
      robot_(robot),
      halos_(dependencyHalos(
          robot, planning, map.getResolution(),
          GroundProjection(map, planning).max_projection_length)) {
  planning_.edge_length_min = 0.1;
  planning_.edge_length_max = 0.6;
  planning_.nearest_range = 0.61;
  planning_.nearest_range_min = 0.1;
  planning_.nearest_range_max = 0.61;
  planning_.edge_overshoot = 0;
  planning_.num_vertices_max = 3000;
  planning_.num_edges_max = 30000;
  planning_.num_loops_cutoff = 10000;
  planning_.num_loops_max = 20000;
}
Eigen::AlignedBox3d LocalPlanner::dependency(const StateVec& a,
                                             const StateVec& b) const {
  auto box = edgeDependency(a.head<3>(), b.head<3>(), halos_);
  box.extend(turnRoomDependency(a.head<3>(), halos_));
  box.extend(turnRoomDependency(b.head<3>(), halos_));
  box.extend(slopeDependency(a.head<3>(), halos_));
  box.extend(slopeDependency(b.head<3>(), halos_));
  return box;
}
bool LocalPlanner::certify(LocalPathPlan& path, const NoGoZones& zones) {
  // Attribution only: the first check that refused the last path.
  const auto refuse = [this](const char* step) { certify_refusal_ = step; return false; };
  certify_refusal_ = "";
  if (path.poses.empty() || path.reverse.size() != path.poses.size())
    return refuse("malformed");
  for (const auto& p : path.poses)
    if (!p.allFinite()) return refuse("malformed");
  const auto window = map_.windowBounds();
  if (window)
    for (const auto& p : path.poses)
      if (!window->contains(p.head<3>())) return refuse("outside_window");
  if (!zones.pathAdmissible(points(path))) return refuse("no_go_zone");
  GroundProjection ground(map_, planning_, true);
  ground.setSupportedGroundOnly(true);  // as the ground layer measures it
  ground.setStandingStart(standing_);
  ExpandContext ctx;
  ctx.map = &map_;
  ctx.ground = &ground;
  ctx.planning = &planning_;
  ctx.robot = &robot_;
  ctx.robot_box_size = robot_.getPlanningSize();
  ctx.stop_at_unknown = true;
  GraphManager graph;
  auto room = cache_.turnRoom([&](const StateVec& p) {
    return roomToTurn(map_, robot_, planning_, p,
                      standing_ ? &*standing_ : nullptr,
                      StandingTurnBody::kWholeCellInDisk);
  });
  auto slope = cache_.slope([&](const Eigen::Vector3d& p) {
    return groundSlope(ground, p, robot_.size.head<2>().maxCoeff(), nullptr);
  });
  const bool reversing = path.reverse.front();
  for (bool r : path.reverse)
    if (r != reversing) return refuse("mixed_direction");
  PathTurnCheck turns(graph, robot_, room, slope, reversing,
                      [&](const StateVec& a, const StateVec& b) {
                        return turnTransitionClear(map_, robot_, a, b);
                      });
  turns.setUnmeasuredSlope(standingSlope());
  // A path wholly over ground the robot has driven needs no terrain proof,
  // and backing along it needs no turning room either: it is the way it came.
  bool all_driven = path.poses.size() > 1;
  for (size_t i = 1; all_driven && i < path.poses.size(); ++i)
    all_driven = drivenEdgeClear(path.poses[i - 1], path.poses[i]);
  // The ground robots drive either way round: a path may set off backwards
  // as readily as forwards, so the first turn is measured from whichever
  // end of the body already points along it.
  if (!(reversing && all_driven) &&
      !turns.admissible(points(path), path.poses.front()[3]) &&
      !turns.admissible(points(path), path.poses.front()[3] + M_PI))
    return refuse("turn");
  path.edge_dependencies.clear();
  if (path.poses.size() == 1) {
    if (layer_.pending(dependency(path.poses.front(), path.poses.front())))
      return false;
    OrientedBox body;
    body.heading = path.poses.front()[3];
    body.size = robot_.getPlanningSize();
    const Eigen::Vector3d center =
        path.poses.front().head<3>() + robot_.offsetForHeading(body.heading);
    return layer_.verdict(path.poses.front().head<2>()) ==
               GroundVerdict::kAdmitted &&
           orientedBoxPathStatus(map_, center, center, body, true, nullptr) ==
               VoxelStatus::kFree;
  }
  // MGG is the single terrain authority: Nav2's costmap carries the layer's
  // refusals and checks the footprint against them (MPPI's CostCritic), so
  // no certified pose may stand on one, turning on the spot included.
  if (!footprintsOffRefusedTerrain(path)) return refuse("footprint_on_refused_terrain");
  if (all_driven) {
    for (size_t i = 1; i < path.poses.size(); ++i) {
      const auto dep = dependency(path.poses[i - 1], path.poses[i]);
      if (layer_.pending(dep)) return refuse("pending_map");
      path.edge_dependencies.push_back(dep);
    }
    return true;
  }
  // A departure from a hanging root is the lattice's hanging-root edge:
  // to the last pose over observed ground within the disk's radius of the
  // root (hanging_root_edge_length_max), or the whole path when it stays
  // within that (a committed prefix; publication keeps ends out of the
  // disk). Every resampled segment of it is certified as that edge is
  // (unobserved ground in the disk; unknown body volume only in the map
  // cells wholly in the fixed disk, occupied blocking everywhere), and the
  // whole path's terrain with the root's floor as evidence. Beyond it, the
  // strict checks.
  const auto pts = points(path);
  std::size_t hanging_end = 0;
  if (!reversing && hangingRoot(path.poses.front())) {
    hanging_end = hangingDepartureEnd(pts, ground, standing_->radius);
    if (hanging_end == 0) return refuse("hanging_departure");
    for (std::size_t k = 1; k < hanging_end; ++k)
      if (!standing_->covers(pts[k].head<2>()) &&
          !groundObserved(ground, pts[k]))
        return refuse("hanging_departure");
  }
  for (size_t i = 1; i < path.poses.size(); ++i) {
    planningCheckpoint();
    const auto& a = path.poses[i - 1];
    const auto& b = path.poses[i];
    auto dep = dependency(a, b);
    if (layer_.pending(dep)) return refuse("pending_map");
    if (reversing) {
      if (!planning_.departure_reverse_allowed ||
          !reverseExitEdgeAdmissible(map_, ground, robot_, planning_, a, b))
        return refuse("reverse_edge");
    } else if (!groundShortcutSegmentAdmissible(
                   ctx, pts[i - 1], pts[i], true, i <= hanging_end,
                   i == 1 && hanging_end > 0 ? &pts.front() : nullptr,
                   i <= hanging_end ? &*standing_ : nullptr))
      return refuse("edge");
    path.edge_dependencies.push_back(dep);
  }
  return ground.groundStepsAdmissible(pts, hanging_end > 0 ? &pts.front() : nullptr) ||
         refuse("ground_steps");
}
bool LocalPlanner::drivenEdgeClear(const StateVec& from, const StateVec& to) const {
  if (!layer_.drivenSegment(from.head<2>(), to.head<2>())) return false;
  const Eigen::Vector3d step = to.head<3>() - from.head<3>();
  const Eigen::Vector3d offset =
      robot_.offsetForHeading(std::atan2(step.y(), step.x()));
  return map_.getOccupiedOnlyPathStatus(from.head<3>() + offset, to.head<3>() + offset,
                                        robot_.getPlanningSize()) != VoxelStatus::kOccupied;
}
bool LocalPlanner::footprintOffRefusedTerrain(const Eigen::Vector3d& position,
                                              double heading) const {
  const Eigen::Vector3d body = position + robot_.offsetForHeading(heading);
  return !layer_.refusedUnder(body.head<2>(), heading,
                              robot_.getPlanningSize().head<2>());
}
bool LocalPlanner::footprintsOffRefusedTerrain(
    const LocalPathPlan& path) const {
  if (path.poses.empty()) return true;
  // The body's heading: the first pose's, then each segment's travel
  // (reversed when reversing). Turning on the spot sweeps those between.
  double heading = path.poses.front()[3];
  if (!footprintOffRefusedTerrain(path.poses.front().head<3>(), heading))
    return false;
  for (size_t i = 1; i < path.poses.size(); ++i) {
    const Eigen::Vector3d a = path.poses[i - 1].head<3>();
    const Eigen::Vector3d step = path.poses[i].head<3>() - a;
    const double length = step.head<2>().norm();
    if (length < 1e-9) continue;
    const double travel = std::atan2(step.y(), step.x()) +
                          (i - 1 < path.reverse.size() && path.reverse[i - 1]
                               ? M_PI
                               : 0.0);
    const double turn = std::remainder(travel - heading, 2 * M_PI);
    const int turns =
        static_cast<int>(std::ceil(std::abs(turn) / (M_PI / 12)));
    for (int k = 1; k <= turns; ++k)
      if (!footprintOffRefusedTerrain(a, heading + turn * k / turns))
        return false;
    heading = travel;
    // At most a map cell apart along the segment.
    const int samples = std::max(
        1, static_cast<int>(std::ceil(length / map_.getResolution())));
    for (int k = 1; k <= samples; ++k)
      if (!footprintOffRefusedTerrain(a + step * (double(k) / samples),
                                      heading))
        return false;
  }
  return true;
}
bool LocalPlanner::hangingRoot(const StateVec& pose) const {
  return standing_ && standing_->covers(pose.head<2>());
}
SlopeFn LocalPlanner::standingSlope() const {
  return [standing = standing_](const Eigen::Vector3d& p) {
    return standing && standing->covers(p.head<2>()) ? 0.0 : kUnknownSlopeRad;
  };
}
bool LocalPlanner::standingArrivalAdmissible(const StateVec& end,
                                             double tolerance) const {
  if (!standing_ || standing_->admitsGoal(end.head<2>(), tolerance)) return true;
  StateVec arrival = end;
  arrival[3] = kUnknownTurnHeading;
  return observedArrivalDisk(map_, robot_, planning_, arrival, tolerance);
}
bool LocalPlanner::pathStillCertified(const LocalPathPlan& path,
                                      double progress) {
  if (path.reverse.size() != path.poses.size()) return false;
  auto remaining = committedPrefix(path, progress, pathLength(path));
  return certify(remaining, zones_);
}
bool LocalPlanner::commitmentStillCertified(const LocalPathPlan& path,
                                            double progress) {
  if (path.reverse.size() != path.poses.size()) return false;
  auto remaining = remainingCommitment(path, progress);
  return certify(remaining, zones_);
}
LocalPlanResult LocalPlanner::plan(const LocalPlanInputs& in,
                                   const MapChange& change) {
  const auto start = Clock::now();
  const auto deadline = std::min(
      in.deadline, start + std::chrono::duration_cast<Clock::duration>(
                               std::chrono::duration<double>(
                                   kLocalPlanningBudgetS)));
  cache_.withdraw(change);
  if (change.everything) track_.clear();
  // No-go policy is not part of cache keys. Flushing avoids stale admissions
  // even when setMode/setNoGoZones changes policy without a map revision.
  if (zones_.centres() != in.no_go_zones.centres() ||
      zones_.reaches() != in.no_go_zones.reaches())
    cache_.flushAll();
  zones_ = in.no_go_zones;
  track_.add(in.pose);
  LocalPlanResult result;
  LocalPlanProfile profile;
  profile.grid_profile_enabled = in.profile_grid;
  const auto* parent = planning_cancelled;
  PlanningCancellationScope scope(
      [&] { return Clock::now() >= deadline || (parent && (*parent)()); });
  try {
    result = search(in, deadline, profile);
    if (result.path)
      result.path->map_revision = std::max(in.map_revision, change.revision);
  } catch (const std::invalid_argument& error) {
    result.reason = error.what();
  } catch (const PlanningInterrupted&) {
    result.reason =
        "local search budget exhausted; reachability not established";
    result.status = LocalStatus::kBlocked;
    result.checks_complete = false;
  }
  result.cycle_ms =
      std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  profile.finish(result.cycle_ms);
  result.profile = profile;
  return result;
}
LocalPlanResult LocalPlanner::search(const LocalPlanInputs& in,
                                     Clock::time_point deadline,
                                     LocalPlanProfile& profile) {
  LocalPlanResult result;
  result.reason = "no certified local route";
  const auto timed_certify = [&](LocalPathPlan& path, const NoGoZones& zones) {
    PhaseTimer timer{profile.certification_ms};
    ++profile.certification_calls;
    profile.certification_poses += path.poses.size();
    return certify(path, zones);
  };
  if (!in.pose.allFinite() || !std::isfinite(in.speed_mps) ||
      !std::isfinite(in.progress_m) || !std::isfinite(in.goal_tolerance_m) ||
      in.goal_tolerance_m < 0 || (in.target && !in.target->allFinite())) {
    result.reason = "invalid local inputs";
    return result;
  }
  if (!map_.getStatus()) {
    result.status = LocalStatus::kWaitingForMap;
    result.reason = "map is unavailable";
    return result;
  }
  // At rest, reserve a driving horizon too: a margin-only commitment would
  // leave the executor's braking fence permanently at zero speed.
  const double commit = commitmentLength(
      std::max(std::abs(in.speed_mps), planning_.v_max), in.braking);
  auto window = map_.windowBounds().value_or(
      Eigen::AlignedBox3d(in.pose.head<3>() - Eigen::Vector3d(8, 8, 3),
                          in.pose.head<3>() + Eigen::Vector3d(8, 8, 3)));
  GroundProjection ground(map_, planning_, true);
  ground.setSupportedGroundOnly(true);  // as the ground layer measures it
  ground.setStandingStart(standing_);
  // A goal's height is a hint (a 2-D objective is seeded at the robot's
  // altitude; guidance carries the global map's ground). Driving height over
  // the local ground at the same XY, or nothing: never a guessed height.
  const auto onLocalGround =
      [&](const Eigen::Vector3d& p) -> std::optional<Eigen::Vector3d> {
    const auto floor = layer_.observedGroundHeight(p.head<2>());
    if (!floor) return std::nullopt;
    return Eigen::Vector3d(p.x(), p.y(), *floor + planning_.max_ground_height);
  };
  // in.target placed on the local ground, for linking and terminal checks;
  // unset where the local map has no ground for it.
  const std::optional<Eigen::Vector3d> target =
      in.target ? onLocalGround(*in.target) : std::nullopt;
  LocalPathPlan identity;
  identity.session_id = in.session_id;
  identity.request_id = in.request_id;
  identity.epoch = in.epoch;
  identity.map_revision = in.map_revision;
  identity.guidance_sequence_id = in.guidance_sequence_id;
  identity.sequence_id = in.sequence_id ? in.sequence_id : ++sequence_;
  const bool same = in.executing_path &&
                    in.executing_path->session_id == in.session_id &&
                    in.executing_path->epoch == in.epoch;
  identity.kind = same ? LocalPathKind::kBreak : LocalPathKind::kStart;
  if (same) identity.extends_sequence_id = in.executing_path->sequence_id;
  LocalPathPlan prefix;
  if (same && !in.executing_invalid &&
      in.executing_path->reverse.size() == in.executing_path->poses.size()) {
    prefix = committedPrefix(*in.executing_path, in.progress_m, commit);
    if (!timed_certify(prefix, in.no_go_zones)) {
      // The executor is held to the path's own commitment, not to this
      // cycle's horizon. When only what lies beyond it lost certification,
      // extend from the rest of that commitment: no BREAK, no stop.
      prefix = remainingCommitment(*in.executing_path, in.progress_m);
      if (!timed_certify(prefix, in.no_go_zones)) prefix = LocalPathPlan{};
    }
  }
  // Match the measured stopped-speed definition used by exploration scoring.
  constexpr double kStoppedSpeedMps = 0.05;
  // A stopped executor can be trapped before an obsolete forward hairpin:
  // its retained horizon goes out and comes back, while the target is now
  // behind it. Keeping that loop prevents the controller from reaching the
  // turn. Re-root only this stopped, doubled-back commitment. The ordinary
  // fresh-root search still certifies every sweep and publishes BREAK, so
  // the executor cancels/brakes before accepting the replacement.
  if (in.target && std::abs(in.speed_mps) < kStoppedSpeedMps &&
      prefix.poses.size() > 2 && !prefix.reverse.front()) {
    const Eigen::Vector2d first =
        (prefix.poses[1] - prefix.poses.front()).head<2>();
    const Eigen::Vector2d remaining =
        (prefix.poses.back() - prefix.poses.front()).head<2>();
    const Eigen::Vector2d toward =
        in.target->head<2>() - in.pose.head<2>();
    if (first.squaredNorm() > 1e-12 && first.dot(remaining) < -1e-12 &&
        first.dot(toward) < -1e-12)
      prefix = LocalPathPlan{};
  }
  bool search_complete = true;
  const double speed = std::abs(in.speed_mps);
  const double stopping =
      speed * speed / (2 * in.braking.deceleration_mps2) +
      speed * (in.braking.latency_s + in.braking.planning_latency_s) +
      in.braking.margin_m;
  // Every check a published path passes; certify() fills its dependencies.
  auto admissible = [&](LocalPathPlan& path) -> bool {
    // Legacy's first-goal arrival protection: never stop in the disk.
    certify_refusal_ = "arrival_in_standing_disk";
    // Ground the robot has driven is a place it may stop.
    if (path.poses.size() > 1 && !layer_.driven(path.poses.back().head<2>()) &&
        !standingArrivalAdmissible(path.poses.back(), in.goal_tolerance_m))
      return false;
    if (!timed_certify(path, in.no_go_zones)) return false;
    certify_refusal_ = "stopping_distance";
    // A stationary terminal is a stop request, not a new motion segment.
    // Accept it even while slowing down; the executor fences velocity and
    // rechecks goal tolerance. Moving terminals still need stopping space.
    const bool stationary_terminal =
        path.reaches_goal && path.poses.size() == 1;
    return stationary_terminal || speed <= 0 ||
           pathLength(path) + 1e-9 >= stopping;
  };
  // Publishes an admissible path.
  auto emit = [&](LocalPathPlan path) {
    const double length = pathLength(path);
    const bool stationary_terminal =
        path.reaches_goal && path.poses.size() == 1;
    path.commit_length_m = std::min(length, commit);
    // Preserve the envelope, never silently shorten it to two seconds.
    // A cap lets subsequent cycles return to the nominal two-second horizon.
    if (stationary_terminal)
      result.speed_cap_mps = 0;
    else if (speed > 0 && stopping > 2 * speed)
      result.speed_cap_mps =
          commitmentSpeedCap(std::min(length, 2 * speed), in.braking);
    if (!stationary_terminal && !prefix.poses.empty())
      path.commit_length_m = std::max(path.commit_length_m, pathLength(prefix));
    if (path.prefix_length == 0) {
      path.prefix_length =
          committedPrefix(path, 0, path.commit_length_m).poses.size();
    }
    result.path = std::move(path);
    result.status = LocalStatus::kMoving;
    result.reason = result.path->reaches_goal ? "final goal certified"
                                              : "certified local path";
    result.checks_complete = search_complete;
  };
  auto publish = [&](LocalPathPlan path) -> bool {
    if (!admissible(path)) return false;
    emit(std::move(path));
    return true;
  };
  if (target &&
      (in.pose.head<3>() - *target).norm() <= in.goal_tolerance_m + 1e-9) {
    auto path = identity;
    path.poses = {in.pose};
    path.reverse = {false};
    path.reaches_goal = true;
    if (publish(path)) return result;
  }
  if (!prefix.poses.empty() && prefix.reverse.front()) {
    // Re-certify the original escape to its original end and keep backing
    // to it, whether or not the robot now has room to turn: dropping it as
    // soon as there is room cancels every back-out a cycle after it starts.
    // The newly recorded reverse odometry must not become a fresh backwards
    // escape, nor may a forward suffix be appended to a reverse commitment.
    auto remaining = committedPrefix(*in.executing_path, in.progress_m,
                                     pathLength(*in.executing_path));
    auto continuation = identity;
    continuation.kind = LocalPathKind::kExtend;
    continuation.poses = std::move(remaining.poses);
    continuation.reverse = std::move(remaining.reverse);
    continuation.prefix_length = prefix.poses.size();
    continuation.reaches_goal =
        target && (continuation.poses.back().head<3>() - *target).norm() <=
                      in.goal_tolerance_m;
    if (continuation.poses.size() > 1 && publish(continuation)) return result;
    // At its end (or after failed revalidation), start forward from the
    // current pose with BREAK instead of attempting a mixed-direction splice.
    prefix = LocalPathPlan{};
  }
  const StateVec root = prefix.poses.empty() ? in.pose : prefix.poses.back();
  if (layer_.pending(dependency(root, root))) {
    result.status = LocalStatus::kWaitingForMap;
    result.reason = "all departures depend on pending map";
    return result;
  }
  // Global guidance owns destination selection. A route waypoint can lead
  // away from the final goal to get around an obstacle beyond this window.
  // Otherwise even an out-of-window target directly guides the local grid.
  std::optional<Eigen::Vector3d> aim = in.target;
  if (!in.target || !interior(window, *in.target)) {
    // Only the route ahead: the waypoints before the one nearest the robot,
    // and that one too once the robot is past it, are behind; aiming at
    // them walks the robot back along its own trail.
    const auto& way = in.coarse_route;
    size_t ahead = 0;
    for (size_t i = 0; i < way.size(); ++i)
      if ((way[i].head<2>() - root.head<2>()).norm() <=
          (way[ahead].head<2>() - root.head<2>()).norm()) ahead = i;
    if (ahead + 1 < way.size() &&
        (root.head<2>() - way[ahead].head<2>()).dot(
            (way[ahead + 1] - way[ahead]).head<2>()) > 0) ++ahead;
    for (auto p = way.rbegin(); p != way.rend() - ahead; ++p) {
      if (p->allFinite() && interior(window, *p) &&
          (p->head<2>() - root.head<2>()).norm() > in.goal_tolerance_m) {
        aim = *p;
        break;
      }
    }
  }
  // Exploring on its own: no aim, candidates are ranked by gain below.
  const bool roam = !aim && in.explore;
  if (!aim && !roam) {
    result.reason = "waiting for global target";
    // Completion describes this cycle's work, never exploration exhaustion.
    // Without an aim no route search is requested, but pending ground still
    // makes the measured map/ground cycle incomplete.
    result.checks_complete = layer_.pendingCount() == 0;
    return result;
  }
  ExpandContext ctx;
  ctx.map = &map_;
  ctx.planning = &planning_;
  ctx.robot = &robot_;
  ctx.ground = &ground;
  ctx.robot_box_size = robot_.getPlanningSize();
  ctx.edge_verdicts = &cache_.edges();
  ctx.stop_at_unknown = true;
  ctx.strict_projected_endpoint = true;
  ctx.projected_edge_admissible =
      [&](const std::vector<Eigen::Vector3d>& edge) {
        ProfileScope timed(in.profile_grid ? &profile.edge_admissibility : nullptr);
        if (!in.no_go_zones.pathAdmissible(edge)) return false;
        for (size_t i = 1; i < edge.size(); ++i) {
          StateVec a, b;
          a << edge[i - 1], 0;
          b << edge[i], 0;
          {
            ProfileScope timed_pending(in.profile_grid ? &profile.edge_pending_queries : nullptr);
            if (layer_.pending(dependency(a, b))) return false;
          }
          // Routes keep the body off refused terrain, as certification
          // does, so the search goes round a refused ring.
          const Eigen::Vector3d step = edge[i] - edge[i - 1];
          const double heading = std::atan2(step.y(), step.x());
          const int samples = std::max(
              1, static_cast<int>(std::ceil(step.head<2>().norm() / 0.2)));
          for (int k = i == 1 ? 0 : 1; k <= samples; ++k) {
            ProfileScope timed_footprint(in.profile_grid ? &profile.edge_refused_footprints : nullptr);
            if (!footprintOffRefusedTerrain(
                    edge[i - 1] + step * (double(k) / samples), heading))
              return false;
          }
        }
        return true;
      };
  // The standing start's hanging root, as PlannerNode::makeContext and
  // buildLocalGraph make it: one edge out of the root may cross the blind
  // disk to observed ground, through the body band its lidar cannot see.
  const bool hanging_root = hangingRoot(root);
  if (hanging_root) {
    ctx.hanging_root_edge_length_max = standing_->radius;
    ctx.hanging_root_unknown_body_disk = standing_;
    ctx.preserve_hanging_root_start_height = true;
    ctx.root_is_robot = true;
  }
  Eigen::AlignedBox3d search_window = window;
  search_window.min().head<2>().array() += 0.6;
  search_window.max().head<2>().array() -= 0.6;
  if (!search_window.contains(root.head<3>())) {
    result.reason = "splice root outside planning interior";
    return result;
  }
  std::optional<StateVec> goal;
  if (aim && interior(window, *aim)) {
    if (const auto local = onLocalGround(*aim)) {
      StateVec state;
      state << *local, root[3];
      if (!layer_.pending(dependency(state, state))) goal = state;
    }
  }
  GroundGridSearch::Options options;
  options.deadline = std::min(deadline, Clock::now() + std::chrono::milliseconds(170));
  options.root_connection_radius_m = hanging_root
      ? std::max(0.6, standing_->radius) : 0.6;
  bool prefix_rejected_edge = false;
  const auto checked_edge = [&](const StateVec& from, const StateVec& to,
                                bool root_edge) -> std::optional<double> {
    PhaseTimer timer{profile.lattice_ms};
    const bool goal_edge = goal && to.head<3>() == goal->head<3>();
    ProfileScope timed(in.profile_grid ? (goal_edge ? &profile.grid_goal_link_total
                                                   : &profile.grid_build_total) : nullptr);
    GridProfileScope observer(ground, in.profile_grid ? &profile.grid_work : nullptr);
    ProfileScope lattice_time(in.profile_grid ? &profile.grid_work.lattice : nullptr);
    // Pending ground is never reusable merely because its old edge certificate
    // survived. The ground layer can withdraw descendants beyond changed voxels.
    auto& root_edges = profile.root_edges;
    if (root_edge) ++root_edges.tried;
    if (extensionCrossesPrefix(prefix, from, to)) {
      prefix_rejected_edge = true;
      if (root_edge) ++root_edges.prefix;
      return std::nullopt;
    }
    if (layer_.pending(dependency(from, to))) {
      if (root_edge) ++root_edges.pending;
      return std::nullopt;
    }
    // What the robot has driven over stays traversable: only something now
    // standing in the way, or a keep-out zone, refuses such an edge.
    if (drivenEdgeClear(from, to) &&
        in.no_go_zones.pathAdmissible({from.head<3>(), to.head<3>()})) {
      if (root_edge) ++root_edges.admitted;
      return (to.head<3>() - from.head<3>()).norm();
    }
    ExpandGraphReport edge_report;
    if (!localGridEdgeTraversable(ctx, from, to, root_edge, &edge_report)) {
      if (root_edge) {
        bool attributed = false;
        for (int i = 1; i < 8; ++i) {
          root_edges.status[i] += edge_report.edge_status[i];
          attributed |= edge_report.edge_status[i] != 0;
        }
        if (!attributed) ++root_edges.other;
      }
      return std::nullopt;
    }
    if (root_edge) {
      // Every descendant shares this connector. Check its actual controller
      // samples, including the retained prefix, before choosing a predecessor.
      // Whole-path turns, arrival and terrain checks remain at publication:
      // their lookahead can change when a suffix is appended.
      auto departure = identity;
      departure.poses = {from};
      departure.reverse = {false};
      appendDrivingSegment(departure, to);
      if (!prefix.poses.empty()) departure = splicePath(prefix, departure);
      if (!footprintsOffRefusedTerrain(departure)) {
        ++root_edges.refused_terrain;
        return std::nullopt;
      }
      const auto pts = points(departure);
      std::size_t hanging_end = 0;
      if (hangingRoot(departure.poses.front())) {
        hanging_end = hangingDepartureEnd(pts, ground, standing_->radius);
        if (hanging_end == 0) {
          ++root_edges.hanging_departure;
          return std::nullopt;
        }
      }
      // Match final certification, which checks the sampled path directly
      // and has no additional projected-curve admission callback.
      ExpandContext segment_ctx = ctx;
      segment_ctx.projected_edge_admissible = {};
      for (std::size_t i = 1; i < departure.poses.size(); ++i) {
        planningCheckpoint();
        if (layer_.pending(dependency(departure.poses[i - 1], departure.poses[i]))) {
          ++root_edges.pending;
          return std::nullopt;
        }
        if (!groundShortcutSegmentAdmissible(
                segment_ctx, pts[i - 1], pts[i], true, i <= hanging_end,
                i == 1 && hanging_end > 0 ? &pts.front() : nullptr,
                i <= hanging_end ? &*standing_ : nullptr)) {
          ++root_edges.departure_segment;
          return std::nullopt;
        }
      }
      ++root_edges.admitted;
    }
    return planning_.path_clearance_margin > 0
        ? ground.clearanceCost(from.head<3>(), to.head<3>(), ctx.robot_box_size)
        : (to.head<3>() - from.head<3>()).norm();
  };
  const auto search_started = Clock::now();
  const double geometry_before = profile.lattice_ms;
  const auto lattice = GroundGridSearch(layer_, planning_.max_ground_height)
      .search(search_window, root, goal, checked_edge, options);
  profile.dijkstra_ms += std::max(0.0,
      std::chrono::duration<double, std::milli>(Clock::now() - search_started).count()
      - (profile.lattice_ms - geometry_before));
  search_complete = !lattice.hit_limit;
  profile.lattice_vertices += lattice.settled_count;
  profile.lattice_edges += lattice.admitted_edges;
  if (in.profile_grid) profile.grid_work.budget_exhausted = lattice.hit_limit;
  auto room = cache_.turnRoom([&](const StateVec& p) {
    return roomToTurn(map_, robot_, planning_, p,
                      standing_ ? &*standing_ : nullptr,
                      StandingTurnBody::kWholeCellInDisk);
  });
  auto slope = cache_.slope([&](const Eigen::Vector3d& p) {
    return groundSlope(ground, p, robot_.size.head<2>().maxCoeff(), nullptr);
  });
  // PathTurnCheck uses the supplied map slope, not graph topology.
  GraphManager turn_context;
  PathTurnCheck turns(turn_context, robot_, room, slope);
  turns.setUnmeasuredSlope(standingSlope());
  struct Candidate {
    int id;
    double gap, cost;
  };
  std::vector<Candidate> candidates;
  // Exploration gain of standing at `p`: of 16 rays over the ground grid, the
  // ones that run off observed ground into unknown (or out of the window)
  // before a refused column, ending kSeenM from everywhere this robot has
  // been; near another robot's trail a ray counts kOthersGain.
  // ponytail: a 2D count on the ground grid, not OmniPlanner's 3D voxel
  // rays; upgrade if overhead structure hides or fakes gain.
  constexpr double kGainRangeM = 8.0, kSeenM = 4.0, kOthersGain = 0.3;
  const auto gain = [&](const Eigen::Vector3d& p) {
    double rays = 0;
    const double step = map_.getResolution();
    for (int k = 0; k < 16; ++k) {
      const Eigen::Vector2d direction(std::cos(k * M_PI / 8), std::sin(k * M_PI / 8));
      for (double r = step; r <= kGainRangeM; r += step) {
        const Eigen::Vector2d at = p.head<2>() + r * direction;
        const GroundVerdict verdict = layer_.verdict(at);
        if (verdict == GroundVerdict::kAdmitted) continue;
        if (verdict == GroundVerdict::kUnknown || verdict == GroundVerdict::kPending) {
          const auto near = [&](const Eigen::Vector3d& seen) {
            return (seen.head<2>() - at).norm() < kSeenM;
          };
          if (std::none_of(in.visited.begin(), in.visited.end(), near))
            rays += std::any_of(in.visited_by_others.begin(), in.visited_by_others.end(), near)
                ? kOthersGain : 1.0;
        }
        break;
      }
    }
    return rays;
  };
  const double root_gap = roam ? 0 : (root.head<2>() - aim->head<2>()).norm();
  // The blind standing root is a virtual graph attachment, not an observed
  // grid destination. Reach certified support even if that first departure
  // must move away from a target in that same blind disk. Observed or distant
  // targets, and supported roots, still require progress.
  const bool blind_target_departure = !roam &&
      hanging_root && !groundObserved(ground, root.head<3>()) &&
      standing_->covers(aim->head<2>()) && !groundObserved(ground, *aim);
  for (int id = 1; id < static_cast<int>(lattice.nodes.size()); ++id) {
    planningCheckpoint();
    const auto& node = lattice.nodes[id];
    if (!node.settled || node.parent < 0 || !std::isfinite(node.distance) ||
        !interior(window, node.state.head<3>())) continue;
    if (roam) {
      // Best first: gain, discounted by the drive there and by turning away
      // from the way the robot faces (OmniPlanner's path length and
      // direction penalties).
      const double seen = gain(node.state.head<3>());
      if (!(seen > 0)) continue;
      const Eigen::Vector2d to = node.state.head<2>() - root.head<2>();
      const double turn = to.norm() < 1e-6 ? 0 : 1 - to.normalized().dot(
          Eigen::Vector2d(std::cos(root[3]), std::sin(root[3])));
      candidates.push_back({id, -seen * std::exp(-0.05 * node.distance - 0.5 * turn),
                            node.distance});
      continue;
    }
    const double gap = (node.state.head<2>() - aim->head<2>()).norm();
    // Once the nearest reachable point is reached, wait for new guidance.
    if (gap + 1e-6 >= root_gap && !blind_target_departure) continue;
    if (blind_target_departure && !groundObserved(ground, node.state.head<3>())) continue;
    candidates.push_back({id, gap, node.distance});
  }
  std::sort(candidates.begin(), candidates.end(), [](const auto& a, const auto& b) {
    return std::tie(a.gap, a.cost, a.id) < std::tie(b.gap, b.cost, b.id);
  });
  result.candidate_count = candidates.size();
  CandidateRefusals refusals;
  for (const auto& candidate : candidates) {
    planningCheckpoint();
    const auto route = lattice.route(candidate.id);
    std::vector<Eigen::Vector3d> route_points;
    for (const auto& state : route) route_points.push_back(state.head<3>());
    // Geometric Dijkstra does not decide whether heading-dependent turns
    // are safe. Retain the same map-based turn and final path certificates.
    // Either end of the body may lead (see certify).
    if (route.size() < 2 || (!turns.admissible(route_points, root[3]) &&
                             !turns.admissible(route_points, root[3] + M_PI))) {
      ++refusals.unrouted;
      continue;
    }
    auto path = identity;
    path.poses = {root};
    path.reverse = {false};
    // Preserve Dijkstra's checked edges. Only resample for the controller.
    for (size_t i = 1; i < route.size(); ++i)
      appendDrivingSegment(path, route[i]);
    if (!prefix.poses.empty()) path = splicePath(prefix, path);
    if (pathLength(path) > kMaxPathM) {
      // Clip only the newly generated tail, never the exact retained prefix.
      double along = 0;
      size_t keep = 1;
      for (; keep < path.poses.size(); ++keep) {
        along += (path.poses[keep] - path.poses[keep - 1]).head<3>().norm();
        if (along > kMaxPathM) break;
      }
      if (keep < path.prefix_length) continue;
      path.poses.resize(keep);
      path.reverse.resize(keep);
    }
    path.reaches_goal =
        target && (path.poses.back().head<3>() - *target).norm() <=
                      in.goal_tolerance_m + 1e-9;
    if (!path.reaches_goal && pathLength(path) + 1e-9 < commit) {
      ++refusals.too_short;
      continue;
    }
    if (publish(path)) {
      result.refusals = refusals;
      return result;
    }
    ++refusals.uncertified;
  }
  result.refusals = refusals;
  // Reverse is an escape to the first turn refuge, never a new reverse plan
  // through unexplored space. Validate all of it against today's map.
  // ponytail: only where the robot cannot turn. Backing out of any pocket
  // (every route refused, or no admissible first step) was tried and is
  // off: the simulated controller reports a reverse path reached the moment
  // it gets one, so the robot sat still while reporting that it was moving.
  // Re-enable once the executor drives reverse paths.
  if (planning_.departure_reverse_allowed && !room(in.pose)) {
    auto back = track_.backFrom(in.pose, 3 * robot_.size.x());
    result.reverse_attempt = back.size() < 2 ? "no_track" : "refused";
    auto path = identity;
    for (const auto& p : back) {
      path.poses.push_back(p);
      path.reverse.push_back(true);
      // A refuge counts once it is clear of where the robot stands now.
      if (path.poses.size() > 1 &&
          ((room(p) && (p - in.pose).head<2>().norm() > robot_.size.x()) ||
           &p == &back.back())) {
        path.reaches_goal =
            target && (p.head<3>() - *target).norm() <= in.goal_tolerance_m;
        if (publish(path)) return result;
        result.reverse_attempt = std::string("refused:") + certify_refusal_;
        break;
      }
    }
  }
  // The moving executor still owns its commitment. Once measured stopped,
  // one fresh-root BREAK may replace a prefix that prevented extension.
  // Reuse this cycle's absolute deadline and identity; no prefix on the
  // second search means this branch cannot retry again.
  if (prefix_rejected_edge && std::abs(in.speed_mps) < kStoppedSpeedMps &&
      !lattice.hit_limit && layer_.pendingCount() == 0 && Clock::now() < deadline) {
    auto stopped = in;
    stopped.executing_invalid = true;
    stopped.sequence_id = identity.sequence_id;
    return search(stopped, deadline, profile);
  }
  result.checks_complete = !lattice.hit_limit && layer_.pendingCount() == 0;
  // Unknown support, synthetic standing starts and excluded aims are not
  // completed operational reach failures. Do not add any extra search.
  if (!result.checks_complete) {
  } else if (prefix_rejected_edge) {
    result.blocked_cause = "prefix";
  } else if (roam) {
    result.blocked_cause = "no_gain";
  } else if (!goal) {
    result.blocked_cause = "no_goal";
  } else if ((goal->head<2>() - root.head<2>()).norm() <= in.goal_tolerance_m) {
    result.blocked_cause = "at_goal";
  } else if (!layer_.observedGroundHeight(root.head<2>()).has_value()) {
    result.blocked_cause = "root_ground_unobserved";
  } else if (!in.no_go_zones.pathAdmissible({goal->head<3>()})) {
    result.blocked_cause = "goal_excluded";
  } else {
    // Failure to certify the current body is a temporary invalid start, not
    // evidence that this robot type failed to reach the cell's admitted aim.
    auto valid_start = identity;
    valid_start.poses = {root};
    valid_start.reverse = {false};
    result.terminal_failure = timed_certify(valid_start, in.no_go_zones);
    result.blocked_cause = result.terminal_failure ? "terminal" : "start_uncertified";
  }
  result.status = LocalStatus::kBlocked;
  result.reason = result.checks_complete
                      ? "no certified local progress toward global target"
                      : "bounded search incomplete; not physical unreachability";
  return result;
}
}  // namespace mgg
