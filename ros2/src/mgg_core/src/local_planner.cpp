#include "mgg_core/local_planner.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <tuple>

#include "mgg_core/departure.h"
#include "mgg_core/grid_graph.h"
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
/// Whether ground is observed under `p`, at driving height.
bool groundObserved(const GroundProjection& ground, const Eigen::Vector3d& p) {
  Eigen::Vector3d sample = p;
  VoxelStatus status = VoxelStatus::kUnknown;
  ground.projectSample(sample, status);
  return status == VoxelStatus::kOccupied;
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
  if (path.poses.empty() || path.reverse.size() != path.poses.size())
    return false;
  for (const auto& p : path.poses)
    if (!p.allFinite()) return false;
  const auto window = map_.windowBounds();
  if (window)
    for (const auto& p : path.poses)
      if (!window->contains(p.head<3>())) return false;
  if (!zones.pathAdmissible(points(path))) return false;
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
    if (r != reversing) return false;
  PathTurnCheck turns(graph, robot_, room, slope, reversing,
                      [&](const StateVec& a, const StateVec& b) {
                        return turnTransitionClear(map_, robot_, a, b);
                      });
  turns.setUnmeasuredSlope(standingSlope());
  if (!turns.admissible(points(path),
                        path.poses.front()[3] + (reversing ? M_PI : 0)))
    return false;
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
  if (!footprintsOffRefusedTerrain(path)) return false;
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
    std::size_t reach = 1;
    while (reach < pts.size() &&
           (pts[reach] - pts.front()).norm() <= standing_->radius + 1e-9)
      ++reach;
    if (reach == pts.size()) hanging_end = reach - 1;
    for (std::size_t k = reach - 1; k > 0 && hanging_end == 0; --k)
      if (groundObserved(ground, pts[k])) hanging_end = k;
    if (hanging_end == 0) return false;
    for (std::size_t k = 1; k < hanging_end; ++k)
      if (!standing_->covers(pts[k].head<2>()) &&
          !groundObserved(ground, pts[k]))
        return false;
  }
  for (size_t i = 1; i < path.poses.size(); ++i) {
    planningCheckpoint();
    const auto& a = path.poses[i - 1];
    const auto& b = path.poses[i];
    auto dep = dependency(a, b);
    if (layer_.pending(dep)) return false;
    if (reversing) {
      if (!planning_.departure_reverse_allowed ||
          !reverseExitEdgeAdmissible(map_, ground, robot_, planning_, a, b))
        return false;
    } else if (!groundShortcutSegmentAdmissible(
                   ctx, pts[i - 1], pts[i], true, i <= hanging_end,
                   i == 1 && hanging_end > 0 ? &pts.front() : nullptr,
                   i <= hanging_end ? &*standing_ : nullptr))
      return false;
    path.edge_dependencies.push_back(dep);
  }
  return ground.groundStepsAdmissible(pts,
                                      hanging_end > 0 ? &pts.front() : nullptr);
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
    Eigen::Vector3d sample = p;
    VoxelStatus status = VoxelStatus::kUnknown;
    const double below = ground.projectGoal(sample, status);
    if (status != VoxelStatus::kOccupied || !std::isfinite(below))
      return std::nullopt;
    return Eigen::Vector3d(p.x(), p.y(),
                           p.z() - below + planning_.max_ground_height);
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
  bool search_complete = true;
  const double speed = std::abs(in.speed_mps);
  const double stopping =
      speed * speed / (2 * in.braking.deceleration_mps2) +
      speed * (in.braking.latency_s + in.braking.planning_latency_s) +
      in.braking.margin_m;
  // Every check a published path passes; certify() fills its dependencies.
  auto admissible = [&](LocalPathPlan& path) -> bool {
    // Legacy's first-goal arrival protection: never stop in the disk.
    if (path.poses.size() > 1 &&
        !standingArrivalAdmissible(path.poses.back(), in.goal_tolerance_m))
      return false;
    if (!timed_certify(path, in.no_go_zones)) return false;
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
    // Re-certify the original escape to its original refuge. The newly
    // recorded reverse odometry must not become a fresh backwards escape,
    // nor may a forward suffix be appended to a reverse commitment.
    if (!roomToTurn(map_, robot_, planning_, in.pose,
                    standing_ ? &*standing_ : nullptr,
                    StandingTurnBody::kWholeCellInDisk)) {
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
    }
    // At the refuge (or after failed revalidation), start forward from the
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
    for (auto p = in.coarse_route.rbegin(); p != in.coarse_route.rend(); ++p) {
      if (p->allFinite() && interior(window, *p) &&
          (p->head<2>() - root.head<2>()).norm() > in.goal_tolerance_m) {
        aim = *p;
        break;
      }
    }
  }
  if (!aim) {
    result.reason = "waiting for global target";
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
  ctx.deadline =
      std::min(deadline, Clock::now() + std::chrono::milliseconds(170));
  GridGraphParams grid;
  grid.world_aligned = true;
  grid.resolution = {0.4, 0.4, 0.4};
  grid.min_val = window.min() - root.head<3>();
  grid.max_val = window.max() - root.head<3>();
  grid.min_val.x() += 0.6;
  grid.min_val.y() += 0.6;
  grid.max_val.x() -= 0.6;
  grid.max_val.y() -= 0.6;
  grid.min_val.z() = 0;
  grid.max_val.z() = 0;
  if ((grid.min_val.array() > 0).any() || (grid.max_val.array() < 0).any()) {
    result.reason = "splice root outside planning interior";
    return result;
  }
  GraphManager graph;
  auto* root_vertex = new Vertex(graph.generateVertexID(), root);
  root_vertex->is_hanging = hanging_root;
  graph.addVertex(root_vertex);
  const auto lattice = [&] {
    PhaseTimer timer{profile.lattice_ms};
    ProfileScope timed_build(in.profile_grid ? &profile.grid_build_total : nullptr);
    GridProfileScope observer(ground, in.profile_grid ? &profile.grid_work : nullptr);
    return buildGridGraph(graph, root, grid, ctx, 0);
  }();
  search_complete = !lattice.hit_limit;
  auto room = cache_.turnRoom([&](const StateVec& p) {
    return roomToTurn(map_, robot_, planning_, p,
                      standing_ ? &*standing_ : nullptr,
                      StandingTurnBody::kWholeCellInDisk);
  });
  auto slope = cache_.slope([&](const Eigen::Vector3d& p) {
    return groundSlope(ground, p, robot_.size.head<2>().maxCoeff(), nullptr);
  });
  PathTurnCheck turns(graph, robot_, room, slope);
  turns.setUnmeasuredSlope(standingSlope());
  // Add a locally observed exact endpoint so goal tolerance is independent
  // of grid spacing. A failed connector never prevents partial progress.
  if (interior(window, *aim)) {
    PhaseTimer timer{profile.lattice_ms};
    ProfileScope timed_link(in.profile_grid ? &profile.grid_goal_link_total : nullptr);
    GridProfileScope observer(ground, in.profile_grid ? &profile.grid_work : nullptr);
    if (const auto local = onLocalGround(*aim)) {
      StateVec goal;
      goal << *local, root[3];
      if (!layer_.pending(dependency(goal, goal)))
        linkGoalToLattice(graph, goal, ctx, [](const Vertex&) { return true; });
    }
  }
  profile.lattice_vertices = graph.getNumVertices();
  profile.lattice_edges = graph.getNumEdges();
  ShortestPathsReport shortest;
  const bool reached = [&] {
    PhaseTimer timer{profile.dijkstra_ms};
    return graph.findShortestPaths(0, shortest, deadline);
  }();
  if (!reached || !shortest.status) {
    result.reason = shortest.cut_short ? "local Dijkstra budget exhausted"
                                      : "local grid has no reachable departure";
    return result;
  }
  struct Candidate {
    int id;
    double gap, cost;
  };
  std::vector<Candidate> candidates;
  const double root_gap = (root.head<2>() - aim->head<2>()).norm();
  // The blind standing root is a virtual graph attachment, not an observed
  // grid destination. Reach certified support even if that first departure
  // must move away from a target in that same blind disk. Observed or distant
  // targets, and supported roots, still require progress.
  const bool blind_target_departure =
      hanging_root && !groundObserved(ground, root.head<3>()) &&
      standing_->covers(aim->head<2>()) && !groundObserved(ground, *aim);
  for (const auto& entry : graph.vertices_map_) {
    planningCheckpoint();
    const auto& v = *entry.second;
    const auto parent = shortest.parent_id_map.find(v.id);
    const auto cost = shortest.distance_map.find(v.id);
    if (v.id == 0 || parent == shortest.parent_id_map.end() ||
        parent->second == v.id || cost == shortest.distance_map.end() ||
        !std::isfinite(cost->second) || !interior(window, v.state.head<3>()))
      continue;
    const double gap = (v.state.head<2>() - aim->head<2>()).norm();
    // Once the nearest reachable point is reached, wait for new guidance or
    // observations instead of wandering sideways and declaring arrival.
    if (gap + 1e-6 >= root_gap && !blind_target_departure) continue;
    if (blind_target_departure && !groundObserved(ground, v.state.head<3>())) continue;
    candidates.push_back({v.id, gap, cost->second});
  }
  std::sort(candidates.begin(), candidates.end(), [](const auto& a, const auto& b) {
    return std::tie(a.gap, a.cost, a.id) < std::tie(b.gap, b.cost, b.id);
  });
  result.candidate_count = candidates.size();
  CandidateRefusals refusals;
  for (const auto& candidate : candidates) {
    planningCheckpoint();
    std::vector<Vertex*> vertices;
    graph.getShortestPath(candidate.id, shortest, true, vertices);
    // Dijkstra is geometric; certification remains the authority for
    // heading-dependent turns. Reject an unsafe shortest path, never
    // replace it with an unchecked fallback or a second route search.
    if (vertices.size() < 2 || !turns(vertices)) {
      ++refusals.unrouted;
      continue;
    }
    auto path = identity;
    path.poses = {root};
    path.reverse = {false};
    std::vector<StateVec> route;
    for (const auto* v : vertices) route.push_back(v->state);
    // Preserve Dijkstra's checked edges. Only resample for the controller.
    for (size_t i = 0; i + 1 < route.size(); ++i) {
      const size_t next = i + 1;
      const StateVec start = path.poses.back();
      const auto end = route[next];
      const double distance = (end - start).head<3>().norm();
      const int steps =
          std::max(1, static_cast<int>(std::ceil(distance / 0.25)));
      for (int k = 1; k <= steps; ++k) {
        StateVec p = start + (end - start) * (double(k) / steps);
        p[3] = std::atan2(end.y() - start.y(), end.x() - start.x());
        path.poses.push_back(p);
        path.reverse.push_back(false);
      }
    }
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
  if (planning_.departure_reverse_allowed && !room(in.pose)) {
    auto back = track_.backFrom(in.pose, 3 * robot_.size.x());
    auto path = identity;
    for (const auto& p : back) {
      path.poses.push_back(p);
      path.reverse.push_back(true);
      if (path.poses.size() > 1 && room(p)) {
        path.reaches_goal =
            target && (p.head<3>() - *target).norm() <= in.goal_tolerance_m;
        if (publish(path)) return result;
        break;
      }
    }
  }
  result.checks_complete = !lattice.hit_limit && layer_.pendingCount() == 0;
  result.status = LocalStatus::kBlocked;
  result.reason = result.checks_complete
                      ? "no certified local progress toward global target"
                      : "bounded search incomplete; not physical unreachability";
  return result;
}
}  // namespace mgg
