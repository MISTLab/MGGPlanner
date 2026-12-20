#include "mgg_core/aerial_local_planner.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <queue>
#include <vector>

#include "mgg_core/path_smoother.h"
#include "mgg_core/planning_budget.h"

namespace mgg {
namespace {
using Clock = std::chrono::steady_clock;

bool inside(const Eigen::AlignedBox3d& box, const Eigen::Vector3d& p) {
  return !box.isEmpty() && (p.array() >= box.min().array()).all() &&
         (p.array() <= box.max().array()).all();
}

/// The poses' yaw is their travel: toward the next pose, the last keeping
/// its predecessor's. The first keeps its own, the prefix's exact end.
void headings(std::vector<StateVec>& poses) {
  for (size_t i = 1; i < poses.size(); ++i) {
    const Eigen::Vector2d step = (poses[i] - poses[i - 1]).head<2>();
    poses[i][3] = step.norm() > 1e-6 ? std::atan2(step.y(), step.x())
                                     : poses[i - 1][3];
  }
}
}  // namespace

AerialLocalPlanner::AerialLocalPlanner(const MapInterface& map,
                                       const PlanningParams& planning,
                                       const RobotParams& robot)
    : map_(map), planning_(planning), body_(robot.getPlanningSize()) {}

bool AerialLocalPlanner::bodyClear(const Eigen::Vector3d& p,
                                   const Eigen::Vector3d& first,
                                   bool check_under) const {
  // Nothing occupied within kUnderM under the body, floor or robot alike,
  // except within kStartM of the path's first pose: the drone is there (on
  // its pad, or hovering low), and may leave. Before, only the body's own
  // box counted, and a route flew as low as it certified: 0.28 m over a
  // parked Bunker on the way home, and below 1.0 m above the floor for 26 s
  // of that flight (never while exploring: SubT, 2026-11-15).
  if (check_under && (p - first).head<2>().norm() > kStartM &&
      map_.getBoxStatus(p - Eigen::Vector3d(0, 0, (body_.z() + kUnderM) / 2),
                        Eigen::Vector3d(body_.x(), body_.y(), kUnderM),
                        false) == VoxelStatus::kOccupied)
    return false;
  if (map_.getBoxStatus(p, body_, true) == VoxelStatus::kFree) return true;
  const double res = map_.getResolution();
  if ((p - first).norm() > kBlindRadiusM + body_.norm() / 2 + res) return false;
  // Excused round the path's first pose only. Unknown voxels in its blind
  // ball. And the occupied voxels the body there already touches, wherever
  // the body is no nearer to them: the drone is there (a path flown a
  // voxel wide of its line, a wall mapped a voxel thicker), and may leave.
  // Every voxel the closed box touches, as getBoxStatus counts them.
  const auto reach = [&](const Eigen::Vector3d& at, Eigen::Array3i& low, Eigen::Array3i& high) {
    for (int a = 0; a < 3; ++a) {
      low[a] = static_cast<int>(std::floor((at[a] - body_[a] / 2) / res - 1e-9));
      high[a] = static_cast<int>(std::floor((at[a] + body_[a] / 2) / res + 1e-9));
    }
  };
  Eigen::Array3i low, high, first_low, first_high;
  reach(p, low, high);
  reach(first, first_low, first_high);
  for (int x = low.x(); x <= high.x(); ++x)
    for (int y = low.y(); y <= high.y(); ++y)
      for (int z = low.z(); z <= high.z(); ++z) {
        const Eigen::Array3i key(x, y, z);
        const Eigen::Vector3d centre = (key.cast<double>().matrix().array() + 0.5) * res;
        const auto voxel = map_.getVoxelStatus(centre);
        if (voxel == VoxelStatus::kOccupied &&
            ((key < first_low).any() || (key > first_high).any() ||
             (centre - p).norm() < (centre - first).norm() - 0.06))
          return false;
        if (voxel == VoxelStatus::kUnknown && (centre - first).norm() > kBlindRadiusM)
          return false;
      }
  return true;
}

bool AerialLocalPlanner::sweepClear(const Eigen::Vector3d& a,
                                    const Eigen::Vector3d& b,
                                    const Eigen::Vector3d& first,
                                    bool check_under) const {
  // Closed boxes at most half a voxel apart leave no gap between them.
  const double step = map_.getResolution() / 2;
  const int samples =
      std::max(1, static_cast<int>(std::ceil((b - a).norm() / step)));
  for (int k = 0; k <= samples; ++k)
    if (!bodyClear(a + (b - a) * (double(k) / samples), first, check_under))
      return false;
  return true;
}

bool AerialLocalPlanner::sweepClearInterior(const Eigen::Vector3d& a,
                                            const Eigen::Vector3d& b,
                                            const Eigen::Vector3d& first,
                                            bool check_under) const {
  const double step = map_.getResolution() / 2;
  const int samples =
      std::max(1, static_cast<int>(std::ceil((b - a).norm() / step)));
  for (int k = 1; k < samples; ++k)
    if (!bodyClear(a + (b - a) * (double(k) / samples), first, check_under))
      return false;
  return true;
}

bool AerialLocalPlanner::certify(LocalPathPlan& path, const NoGoZones& zones,
                                 bool check_under) {
  const auto refuse = [this](const char* step) { refusal_ = step; return false; };
  refusal_ = "";
  if (path.poses.empty() || path.reverse.size() != path.poses.size())
    return refuse("malformed");
  std::vector<Eigen::Vector3d> points;
  for (const auto& p : path.poses) {
    if (!p.allFinite()) return refuse("malformed");
    points.push_back(p.head<3>());
  }
  const auto window = map_.windowBounds();
  if (window)
    for (const auto& p : points)
      if (!inside(*window, p)) return refuse("outside_window");
  if (!zones.pathAdmissible(points)) return refuse("no_go_zone");
  const Eigen::Vector3d halo =
      body_ / 2 + Eigen::Vector3d::Constant(map_.getResolution());
  path.edge_dependencies.clear();
  if (points.size() == 1 && !bodyClear(points[0], points[0], check_under))
    return refuse("body_blocked");
  for (size_t i = 1; i < points.size(); ++i) {
    if (!sweepClear(points[i - 1], points[i], points[0], check_under))
      return refuse("sweep_blocked");
    Eigen::AlignedBox3d box(points[i - 1].cwiseMin(points[i]) - halo,
                            points[i - 1].cwiseMax(points[i]) + halo);
    path.edge_dependencies.push_back(box);
  }
  return true;
}

bool AerialLocalPlanner::pathStillCertified(const LocalPathPlan& path,
                                            double progress) {
  if (path.reverse.size() != path.poses.size()) return false;
  auto remaining = committedPrefix(path, progress, pathLength(path));
  return certify(remaining, zones_);
}

bool AerialLocalPlanner::commitmentStillCertified(const LocalPathPlan& path,
                                                  double progress) {
  if (path.reverse.size() != path.poses.size()) return false;
  auto remaining = remainingCommitment(path, progress);
  return certify(remaining, zones_);
}

LocalPlanResult AerialLocalPlanner::plan(const LocalPlanInputs& in) {
  const auto start = Clock::now();
  const auto deadline = std::min(
      in.deadline,
      budgetDeadline(std::chrono::duration<double>(kLocalPlanningBudgetS)));
  zones_ = in.no_go_zones;
  LocalPlanResult result;
  try {
    result = search(in, deadline);
  } catch (const std::invalid_argument& error) {
    result.reason = error.what();
  }
  result.cycle_ms =
      std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  result.profile.finish(result.cycle_ms);
  return result;
}

LocalPlanResult AerialLocalPlanner::search(const LocalPlanInputs& in,
                                           Clock::time_point deadline) {
  LocalPlanResult result;
  result.reason = "no certified local route";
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
  // Give the follower enough certified commitment to accelerate to cruise
  // speed; stopping still uses actual speed so departure works on short paths.
  const double speed = std::abs(in.speed_mps);
  const double commit = commitmentLength(
      std::max(speed, std::min(planning_.v_max, 3.5)),
      in.braking);
  const double stopping =
      speed * speed / (2 * in.braking.deceleration_mps2) +
      speed * (in.braking.latency_s + in.braking.planning_latency_s) +
      in.braking.margin_m;
  const auto window = map_.windowBounds().value_or(
      Eigen::AlignedBox3d(in.pose.head<3>() - Eigen::Vector3d(8, 8, 3),
                          in.pose.head<3>() + Eigen::Vector3d(8, 8, 3)));
  const Eigen::AlignedBox3d room(window.min() + body_ / 2,
                                 window.max() - body_ / 2);

  LocalPathPlan identity;
  identity.session_id = in.session_id;
  identity.request_id = in.request_id;
  identity.epoch = in.epoch;
  identity.map_revision = in.map_revision;
  identity.guidance_sequence_id = in.guidance_sequence_id;
  identity.sequence_id = in.sequence_id;
  const bool same = in.executing_path &&
                    in.executing_path->session_id == in.session_id &&
                    in.executing_path->epoch == in.epoch;
  identity.kind = same ? LocalPathKind::kBreak : LocalPathKind::kStart;
  if (same) identity.extends_sequence_id = in.executing_path->sequence_id;
  LocalPathPlan prefix;
  if (same && !in.executing_invalid &&
      in.executing_path->reverse.size() == in.executing_path->poses.size()) {
    const double remain_commit =
        std::max(0.0, in.executing_path->commit_length_m - in.progress_m);
    prefix = committedPrefix(*in.executing_path, in.progress_m,
                             std::max(commit, remain_commit));
    if (!certify(prefix, in.no_go_zones)) {
      prefix = remainingCommitment(*in.executing_path, in.progress_m);
      if (!certify(prefix, in.no_go_zones)) prefix = LocalPathPlan{};
    }
  }
  const double body_xy_radius = 0.5 * body_.head<2>().norm();
  const double safe_clearance = body_xy_radius + 0.55;
  const EsdfQueryFn esdf_fn = [this](const Eigen::Vector3d& p) {
    return map_.distanceAndGradient(p);
  };
  const auto publish = [&](LocalPathPlan path, bool check_under = true) -> bool {
    if (!certify(path, in.no_go_zones, check_under)) return false;
    const double length = pathLength(path);
    const bool stationary_terminal =
        path.reaches_goal && path.poses.size() == 1;
    if (!stationary_terminal && speed > 0 && length + 1e-9 < stopping) {
      refusal_ = "stopping_distance";
      return false;
    }
    double drone_arc = 0.0;
    if (!stationary_terminal && !prefix.poses.empty()) {
      double best_d2 = std::numeric_limits<double>::infinity();
      double arc = 0.0;
      for (size_t i = 0; i < prefix.poses.size(); ++i) {
        if (i > 0) arc += (prefix.poses[i] - prefix.poses[i - 1]).head<3>().norm();
        const double d2 = (prefix.poses[i] - in.pose).head<3>().squaredNorm();
        if (d2 < best_d2) {
          best_d2 = d2;
          drone_arc = arc;
        }
      }
    }
    path.commit_length_m = std::min(length, drone_arc + commit);
    if (!stationary_terminal && !prefix.poses.empty())
      path.commit_length_m = std::max(path.commit_length_m, pathLength(prefix));
    if (!stationary_terminal && path.poses.size() >= 3) {
      std::vector<Eigen::Vector3d> pts;
      pts.reserve(path.poses.size());
      for (const auto& p : path.poses) pts.push_back(p.head<3>());
      SpeedProfileOptions sp;
      sp.v_max_mps = std::max(0.5, planning_.v_max);
      sp.max_lateral_accel_mps2 = 2.2;
      sp.max_yaw_rate_radps = 0.0;
      sp.min_curve_speed_mps = 0.6;
      sp.clearance_min_dist_m = body_xy_radius;
      sp.clearance_slowdown_dist_m = body_xy_radius + 0.35;
      sp.min_clearance_speed_mps = 1.0;
      sp.braking_decel_mps2 = in.braking.deceleration_mps2;
      sp.curvature_window_m = 0.7;
      sp.planar = false;
      sp.deadband_mps = 0.15;
      if (const auto cap = computeSpeedProfileCap(
              pts, path.commit_length_m, sp, esdf_fn)) {
        path.speed_cap_mps = cap->speed_cap_mps;
        path.speed_cap_from_m = cap->speed_cap_from_m;
      }
    }
    if (path.prefix_length == 0)
      path.prefix_length =
          committedPrefix(path, 0, path.commit_length_m).poses.size();
    result.path = std::move(path);
    result.status = LocalStatus::kMoving;
    result.reason = result.path->reaches_goal ? "final goal certified"
                                              : "certified local path";
    result.checks_complete = true;
    return true;
  };
  if (in.target &&
      (in.pose.head<3>() - *in.target).norm() <= in.goal_tolerance_m + 1e-9) {
    auto path = identity;
    path.poses = {in.pose};
    path.reverse = {false};
    path.reaches_goal = true;
    if (publish(path)) return result;
  }
  if (in.allow_path_reuse && same && !in.executing_invalid &&
      !prefix.poses.empty() && last_full_search_time_ != Clock::time_point{}) {
    const auto remaining = committedPrefix(
        *in.executing_path, in.progress_m, pathLength(*in.executing_path));
    const double rem_len = pathLength(remaining);
    const bool same_guidance =
        in.guidance_sequence_id == in.executing_path->guidance_sequence_id;
    const bool same_target =
        (!in.target && !last_search_target_) ||
        (in.target && last_search_target_ &&
         (*in.target - *last_search_target_).norm() <= 0.5);
    const double elapsed_s = std::chrono::duration<double>(
        Clock::now() - last_full_search_time_).count();
    const bool reaches =
        in.target && !remaining.poses.empty() &&
        (remaining.poses.back().head<3>() - *in.target).norm() <=
            in.goal_tolerance_m + 1e-9;
    if (remaining.poses.size() > 1 && same_guidance && same_target &&
        elapsed_s < 1.5 && (reaches || rem_len >= std::max(commit + 3.5, 5.0))) {
      auto continuation = identity;
      continuation.kind = LocalPathKind::kExtend;
      continuation.poses = remaining.poses;
      continuation.reverse = remaining.reverse;
      continuation.prefix_length = prefix.poses.size();
      continuation.reaches_goal = reaches;
      if (publish(continuation)) return result;
    }
  }
  const StateVec root = prefix.poses.empty() ? in.pose : prefix.poses.back();
  // The blind ball is the published path's, round its first pose (certify).
  const Eigen::Vector3d first =
      (prefix.poses.empty() ? root : prefix.poses.front()).head<3>();
  // Follow the coarse topological route through the window first (so a target
  // on the far side of a wall inside the window still routes around the wall),
  // falling back to a direct target inside the window when no route leads on.
  std::optional<Eigen::Vector3d> aim;
  {
    const auto& way = in.coarse_route;
    size_t ahead = 0;
    for (size_t i = 0; i < way.size(); ++i)
      if ((way[i] - root.head<3>()).norm() <=
          (way[ahead] - root.head<3>()).norm()) ahead = i;
    if (ahead + 1 < way.size() &&
        (root.head<3>() - way[ahead]).dot(way[ahead + 1] - way[ahead]) > 0)
      ++ahead;
    // The last waypoint of the route's first run through the window: where
    // it first leaves. (The last one in the window at all may be a later
    // pass of the route, the far side of a wall: the drone flew to the
    // free cell nearest it and hovered there, 0.23 m from the wall and off
    // its way home: SubT, 2026-11-15.)
    for (size_t i = ahead; i < way.size() && way[i].allFinite() && inside(room, way[i]); ++i)
      if ((way[i] - root.head<3>()).norm() > in.goal_tolerance_m) aim = way[i];
    // A drone's guidance is a sparse skeleton, often the goal alone: where
    // none of it ahead is in the window, aim where the way to it leaves.
    std::vector<Eigen::Vector3d> legs{root.head<3>()};
    legs.insert(legs.end(), way.begin() + std::min(ahead, way.size()), way.end());
    if (way.empty() && in.target) legs.push_back(*in.target);
    for (size_t k = 1; !aim && k < legs.size(); ++k) {
      if (!legs[k].allFinite() || inside(room, legs[k])) continue;
      const Eigen::Vector3d a = legs[k - 1], d = legs[k] - a;
      if (!inside(room, a)) break;
      double exit = 1;
      for (int i = 0; i < 3; ++i)
        if (d[i] > 1e-9) exit = std::min(exit, (room.max()[i] - a[i]) / d[i]);
        else if (d[i] < -1e-9) exit = std::min(exit, (room.min()[i] - a[i]) / d[i]);
      if ((a + exit * d - root.head<3>()).norm() > in.goal_tolerance_m)
        aim = a + exit * d;
    }
    if (!aim && in.target && inside(room, *in.target)) aim = in.target;
  }
  // By design: no exploring without a target (the ground planner's gain
  // roaming); drone exploration takes its targets from the global planner.
  if (!aim) {
    result.status = LocalStatus::kNoLocalTarget;
    result.reason = "waiting for global target";
    return result;
  }

  // Extract stable 3D incoming tangent from the immutable prefix so both A*
  // departure and C^2 splice smoothing eliminate sharp elbows at root.
  std::optional<Eigen::Vector3d> prefix_tin;
  if (prefix.poses.size() >= 2) {
    Eigen::Vector3d tin = Eigen::Vector3d::Zero();
    for (size_t k = prefix.poses.size() - 1; k > 0; --k) {
      const Eigen::Vector3d d =
          (prefix.poses.back() - prefix.poses[k - 1]).head<3>();
      if (d.norm() >= 0.25) {
        tin = d.normalized();
        break;
      }
    }
    if (tin.norm() < 0.5) {
      const Eigen::Vector3d d =
          (prefix.poses.back() - prefix.poses[prefix.poses.size() - 2]).head<3>();
      if (d.norm() > 1e-6) tin = d.normalized();
    }
    if (tin.norm() > 0.5) prefix_tin = tin;
  }

  // A* over a grid anchored on the root, two voxels in XY and one voxel in Z
  // so low-roof openings (e.g. 1.64 m slots) are never straddled vertically.
  // If that fails to step off root (e.g. narrow/angled slot), retry with a
  // fine one-voxel XY grid in a local ±4 x ±4 x ±2 m escape box.
  const double res = map_.getResolution();
  const Eigen::Vector3d origin = root.head<3>();
  // When aim (e.g. a room-boundary projection or a 3D click inside/above a
  // ceiling or below a floor) is blocked by a vertical barrier in its column,
  // snap aim.z vertically into comfortable flyable corridor air within room so
  // A* advances smoothly instead of stalling against the ceiling/floor.
  // Open-sky climbs (unknown aim with NO occupied ceiling/floor between cand
  // and aim) are left untouched.
  const bool aim_occupied =
      map_.getVoxelStatus(*aim) == VoxelStatus::kOccupied ||
      map_.getBoxStatus(*aim, body_, false) == VoxelStatus::kOccupied;
  if (aim_occupied || map_.getBoxStatus(*aim, body_, true) != VoxelStatus::kFree) {
    const double primary_sign = (origin.z() <= aim->z()) ? -1.0 : 1.0;
    const double signs[2] = {primary_sign, -primary_sign};
    const Eigen::Vector3d padded_body(body_.x(), body_.y(), body_.z() + 2.0 * res);
    std::optional<Eigen::Vector3d> fallback_snap;
    std::optional<Eigen::Vector3d> comfortable_snap;
    for (double dz = res; dz <= 3.0 + 1e-6; dz += res) {
      for (const double sign : signs) {
        const Eigen::Vector3d cand(aim->x(), aim->y(), aim->z() + sign * dz);
        if (!inside(room, cand)) continue;
        if (map_.getBoxStatus(cand, body_, true) != VoxelStatus::kFree) continue;
        const bool barrier_between =
            aim_occupied ||
            map_.getPathStatus(cand, *aim, body_, false) == VoxelStatus::kOccupied;
        if (!barrier_between) continue;
        if (!fallback_snap) fallback_snap = cand;
        if (map_.getBoxStatus(cand, padded_body, true) == VoxelStatus::kFree) {
          comfortable_snap = cand;
          break;
        }
      }
      if (comfortable_snap) break;
    }
    if (comfortable_snap) {
      aim = *comfortable_snap;
    } else if (fallback_snap) {
      aim = *fallback_snap;
    }
  }
  const bool can_frontier_detour =
      in.target &&
      (map_.getVoxelStatus(*in.target) == VoxelStatus::kUnknown ||
       !inside(room, *in.target) ||
       map_.getVoxelStatus(*aim) != VoxelStatus::kFree) &&
      map_.getBoxStatus(origin, body_, false) != VoxelStatus::kOccupied;
  const bool has_esdf = map_.distanceAndGradient(origin).has_value();
  const auto runSearch = [&](double step_xy, double step_z,
                             const Eigen::AlignedBox3d& search_room,
                             bool check_under,
                             size_t max_expanded,
                             size_t stagnation_limit,
                             float heuristic_weight,
                             bool frontier_mode,
                             Clock::time_point search_deadline,
                             std::vector<Eigen::Vector3d>& raw_out,
                             bool& complete_out) {
    raw_out.clear();
    const Eigen::Vector3d step_vec(step_xy, step_xy, step_z);
    const bool straight_covered = step_xy < body_.minCoeff();
    Eigen::Array3i low, size;
    for (int a = 0; a < 3; ++a) {
      low[a] = -static_cast<int>(std::floor((origin[a] - search_room.min()[a]) / step_vec[a]));
      size[a] =
          std::max(1, static_cast<int>(std::floor((search_room.max()[a] - origin[a]) / step_vec[a])) -
                          low[a] + 1);
    }
    if (!inside(search_room, origin)) low.setZero(), size.setOnes();
    const auto cells = static_cast<size_t>(size.prod());
    const auto index = [&](const Eigen::Array3i& c) {
      const Eigen::Array3i u = c - low;
      return static_cast<size_t>((u.z() * size.y() + u.y()) * size.x() + u.x());
    };
    const auto centre = [&](const Eigen::Array3i& c) -> Eigen::Vector3d {
      return origin + c.cast<double>().matrix().cwiseProduct(step_vec);
    };
    const auto cellOf = [&](size_t i) -> Eigen::Array3i {
      const int x = static_cast<int>(i % size.x());
      const int y = static_cast<int>((i / size.x()) % size.y());
      const int z = static_cast<int>(i / (size.x() * size.y()));
      return Eigen::Array3i(x, y, z) + low;
    };
    constexpr std::uint8_t kUnchecked = 0, kClear = 1, kBlocked = 2;
    std::vector<std::uint8_t> state(cells, kUnchecked);
    std::vector<float> cost(cells, std::numeric_limits<float>::infinity());
    std::vector<std::int32_t> parent(cells, -1);
    using Entry = std::pair<float, size_t>;
    std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> open;
    const Eigen::Array3i root_cell = Eigen::Array3i::Zero();
    const size_t root_index = index(root_cell);
    cost[root_index] = 0;
    state[root_index] = kClear;
    open.push({heuristic_weight * static_cast<float>((origin - *aim).norm()), root_index});
    const double root_dist = (origin - *aim).norm();
    const double origin_target_dist =
        in.target ? (origin - *in.target).norm() : root_dist;
    const double prefix_len = pathLength(prefix);
    size_t best = root_index;
    size_t best_expanded = 0;
    double best_distance = root_dist;
    size_t best_frontier = root_index;
    size_t best_frontier_expanded = 0;
    double best_frontier_score = std::numeric_limits<double>::infinity();
    complete_out = true;
    const double min_frontier_move = std::max(step_xy, 0.8);
    for (size_t expanded = 0; !open.empty(); ++expanded) {
      if ((expanded & 63) == 0 && Clock::now() >= search_deadline) {
        complete_out = false;
        break;
      }
      if (expanded >= max_expanded) {
        complete_out = false;
        break;
      }
      if (!frontier_mode && best != root_index &&
          expanded - best_expanded >= stagnation_limit) {
        complete_out = false;
        break;
      }
      if (frontier_mode && best_frontier != root_index &&
          expanded - best_frontier_expanded >= stagnation_limit) {
        complete_out = false;
        break;
      }
      const auto [f, i] = open.top();
      open.pop();
      const Eigen::Array3i c = cellOf(i);
      const Eigen::Vector3d pos = centre(c);
      const double distance = (pos - *aim).norm();
      if (f > cost[i] + heuristic_weight * distance + 1e-4) continue;  // stale entry
      if (distance < best_distance - 1e-9) {
        // Guard against 360-deg lassos when extending a moving prefix: never
        // accept a long loop back around root just to shave a few cm off aim.
        const double progress_gain = root_dist - distance;
        const bool lasso_detour =
            !prefix.poses.empty() &&
            cost[i] > 3.5 * std::max(0.5, progress_gain) + 2.0;
        if (!lasso_detour) {
          if (distance < best_distance - 1e-3) best_expanded = expanded;
          best = i;
          best_distance = distance;
        }
      }
      // Track 3D frontier cells when navigating to an unknown/distant/blocked
      // target so a drone detours around walls/ceilings into open unknown air
      // instead of stalling.
      if (can_frontier_detour && i != root_index &&
          (pos - origin).norm() >= min_frontier_move) {
        static constexpr int kSixDirs[6][3] = {
            {1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
        bool borders_unknown = false;
        for (const auto& d : kSixDirs) {
          for (const int mult : {1, 2}) {
            const Eigen::Vector3d probe(
                pos.x() + d[0] * mult * step_xy,
                pos.y() + d[1] * mult * step_xy,
                pos.z() + d[2] * mult * step_z);
            const auto st = map_.getVoxelStatus(probe);
            if (st == VoxelStatus::kOccupied) break;
            if (st == VoxelStatus::kUnknown) {
              borders_unknown = true;
              break;
            }
          }
          if (borders_unknown) break;
        }
        if (borders_unknown) {
          const double target_dist = (pos - *in.target).norm();
          // While actively flying forward along a prefix, do not chase a
          // frontier behind the drone that pulls farther away from the goal.
          const bool backwards_frontier =
              prefix_len >= 1.5 && target_dist > origin_target_dist + 2.0;
          if (!backwards_frontier) {
            const double score = target_dist + 0.35 * cost[i];
            if (score < best_frontier_score) {
              best_frontier_score = score;
              best_frontier = i;
              best_frontier_expanded = expanded;
            }
          }
        }
      }
      if (!frontier_mode && distance <= step_xy / 2) break;
      const bool has_prev = (parent[i] >= 0);
      const Eigen::Vector3d prev_dir =
          has_prev ? (pos - centre(cellOf(static_cast<size_t>(parent[i])))).normalized()
                   : Eigen::Vector3d::Zero();
      for (int dz = -1; dz <= 1; ++dz)
        for (int dy = -1; dy <= 1; ++dy)
          for (int dx = -1; dx <= 1; ++dx) {
            if (!dx && !dy && !dz) continue;
            const Eigen::Array3i n = c + Eigen::Array3i(dx, dy, dz);
            if (((n - low) < 0).any() || ((n - low) >= size).any()) continue;
            const size_t j = index(n);
            const Eigen::Vector3d next_pos = centre(n);
            const Eigen::Vector3d step_dir = (next_pos - pos).normalized();
            // Prevent prefix self-crossings / XY cusps on kExtend (which would
            // trigger AmbiguousRouteProgress on the executor) as well as sharp
            // >110 deg 3D fold-backs right off a moving splice prefix.
            if (!prefix.poses.empty()) {
              StateVec from_sv, to_sv;
              from_sv << pos, root[3];
              to_sv << next_pos, root[3];
              if (extensionCrossesPrefix(prefix, from_sv, to_sv)) continue;
            }
            if (i == root_index && prefix_tin && speed > 0.3 && !frontier_mode &&
                step_dir.dot(*prefix_tin) < -0.35) {
              continue;
            }
            // Reject >120-deg XY fold-backs during 3D vertical climbs (e.g.
            // dx=-1,dz=+1 followed by dx=+1,dz=+1), which project to a 180-deg
            // hairpin in 2D XY and trigger AmbiguousRouteProgress on executors.
            if (has_prev) {
              const Eigen::Vector2d prev_xy = prev_dir.head<2>();
              const Eigen::Vector2d step_xy = step_dir.head<2>();
              if (prev_xy.norm() > 0.15 && step_xy.norm() > 0.15 &&
                  prev_xy.normalized().dot(step_xy.normalized()) < -0.5) {
                continue;
              }
            }
            if (state[j] == kUnchecked)
              state[j] =
                  bodyClear(next_pos, first, check_under) ? kClear : kBlocked;
            if (state[j] == kBlocked) continue;
            // A diagonal step sweeps the body past both cells' boxes (a wall's
            // corner); a straight one shorter than the body stays inside them.
            if ((std::abs(dx) + std::abs(dy) + std::abs(dz) > 1 || !straight_covered) &&
                !sweepClearInterior(pos, next_pos, first, check_under)) continue;
            const double edge_len = std::sqrt(
                double(dx * dx) * step_xy * step_xy +
                double(dy * dy) * step_xy * step_xy +
                double(dz * dz) * step_z * step_z);
            double clearance_penalty = 0.0;
            if (has_esdf) {
              if (const auto dg = map_.distanceAndGradient(next_pos)) {
                if (std::isfinite(dg->distance) && dg->distance < safe_clearance) {
                  const double ratio =
                      (safe_clearance - std::max(0.0, dg->distance)) / safe_clearance;
                  clearance_penalty = 0.8 * ratio * ratio;
                }
              }
            }
            double turn_penalty = 0.0;
            if (i == root_index && prefix_tin) {
              turn_penalty = 0.75 * (1.0 - std::clamp(step_dir.dot(*prefix_tin), -1.0, 1.0));
            } else if (has_prev) {
              turn_penalty = 0.22 * (1.0 - std::clamp(step_dir.dot(prev_dir), -1.0, 1.0));
            }
            // Mild vertical-change penalty so the drone prefers level cruise
            // over gratuitous ±0.4 m Z zig-zags when XY bypass is clear.
            const double z_penalty = (dz != 0) ? 0.35 : 0.0;
            const float g = cost[i] +
                            static_cast<float>(edge_len * (1.0 + clearance_penalty + turn_penalty + z_penalty));
            if (g >= cost[j]) continue;
            cost[j] = g;
            parent[j] = static_cast<std::int32_t>(i);
            open.push({g + heuristic_weight * static_cast<float>((next_pos - *aim).norm()), j});
          }
    }
    const double best_move =
        (best != root_index) ? (centre(cellOf(best)) - origin).norm() : 0.0;
    const double frontier_move =
        (best_frontier != root_index)
            ? (centre(cellOf(best_frontier)) - origin).norm()
            : 0.0;
    size_t chosen = root_index;
    if (frontier_mode && best_frontier != root_index) {
      chosen = best_frontier;
    } else if (best != root_index &&
               ((prefix_len + best_move >= std::max(1.0, stopping) &&
                 best_move >= 0.6) ||
                !can_frontier_detour || best_frontier == root_index ||
                frontier_move < best_move + 0.5)) {
      chosen = best;
    } else if (can_frontier_detour && best_frontier != root_index) {
      chosen = best_frontier;
    } else if (best != root_index) {
      chosen = best;
    }
    if (chosen != root_index) {
      for (auto i = static_cast<std::int32_t>(chosen); i >= 0; i = parent[i])
        raw_out.push_back(centre(cellOf(static_cast<size_t>(i))));
      std::reverse(raw_out.begin(), raw_out.end());
    }
  };
  last_full_search_time_ = Clock::now();
  last_search_target_ = in.target;
  std::vector<Eigen::Vector3d> raw;
  bool complete = true;
  bool check_under = true;
  const double prefix_len_outer = pathLength(prefix);
  runSearch(2 * res, res, room, true, 3500, 400, 1.25f, false,
            std::min(deadline, budgetDeadline(std::chrono::milliseconds(90))),
            raw, complete);
  // If greedy A* stalled against a wall/ceiling toward an unknown or distant
  // target without making real progress, run a low-heuristic radial 3D frontier
  // escape search so the drone detours around obstacles instead of hovering.
  const double raw_reach = raw.size() >= 2 ? (raw.back() - origin).norm() : 0.0;
  if (can_frontier_detour &&
      (raw_reach < 0.6 || prefix_len_outer + raw_reach < std::max(1.0, stopping)) &&
      Clock::now() < deadline) {
    std::vector<Eigen::Vector3d> frontier_raw;
    bool frontier_complete = true;
    runSearch(2 * res, res, room, true, 2500, 500, 0.25f, true,
              std::min(deadline, budgetDeadline(std::chrono::milliseconds(45))),
              frontier_raw, frontier_complete);
    if (frontier_raw.size() >= 2 &&
        (frontier_raw.back() - origin).norm() > raw_reach + 0.3) {
      raw = std::move(frontier_raw);
    }
  }
  if (raw.empty() && Clock::now() < deadline) {
    const Eigen::Vector3d half(4.0, 4.0, 2.0);
    const Eigen::AlignedBox3d escape_room(room.min().cwiseMax(origin - half),
                                          room.max().cwiseMin(origin + half));
    bool fine_complete = true;
    check_under = false;
    runSearch(res, res, escape_room, false, 800, 250, 1.25f, false,
              std::min(deadline, budgetDeadline(std::chrono::milliseconds(30))),
              raw, fine_complete);
    complete = complete && fine_complete;
  }
  if (raw.empty() && !prefix.poses.empty() && in.target &&
      (root.head<3>() - *in.target).norm() <= in.goal_tolerance_m + 1e-9) {
    // The commitment already ends at the goal: it is the whole path.
    auto end = identity;
    end.poses = {root};
    end.reverse = {false};
    end.reaches_goal = true;
    if (publish(splicePath(prefix, end))) return result;
  }
  if (raw.empty()) {
    result.status = LocalStatus::kBlocked;
    result.reason = complete ? "no certified local route"
                             : "local search budget exhausted";
    result.checks_complete = complete;
    return result;
  }
  // The exact target, when its cell was reached and it is clear to it.
  if (aim == in.target && (raw.back() - *aim).norm() > 1e-9 &&
      sweepClear(raw.back(), *aim, first, check_under))
    raw.push_back(*aim);
  // String-pulled: from each kept point, the farthest point clear to it.
  // At most a metre apart: the commitment ends on a pose (committedPrefix
  // rounds out), so a long straight would commit the drone to all of it.
  // The pieces are checked as certify checks them: sampled sweeps of a whole
  // and of its pieces need not agree.
  const auto piecesOf = [](const Eigen::Vector3d& a, const Eigen::Vector3d& b) {
    const int n = static_cast<int>(std::ceil((b - a).norm() / 1.0));
    std::vector<Eigen::Vector3d> out;
    for (int k = 1; k <= n; ++k) out.push_back(k == n ? b : (a + (b - a) * (double(k) / n)).eval());
    return out;
  };
  const auto piecesClear = [&](const Eigen::Vector3d& a, const Eigen::Vector3d& b) {
    Eigen::Vector3d at = a;
    for (const auto& p : piecesOf(a, b)) {
      if (!prefix.poses.empty()) {
        StateVec from_sv, to_sv;
        from_sv << at, root[3];
        to_sv << p, root[3];
        if (extensionCrossesPrefix(prefix, from_sv, to_sv)) return false;
      }
      if (!sweepClear(at, p, first, check_under)) return false;
      at = p;
    }
    return true;
  };
  std::vector<Eigen::Vector3d> baseline_pts{root.head<3>()};
  for (size_t from = 0; from + 1 < raw.size();) {
    size_t to = raw.size();
    for (size_t j = raw.size() - 1; j > from; --j)
      if (piecesClear(raw[from], raw[j])) {
        to = j;
        break;
      }
    if (to == raw.size()) break;  // not even the next cell: the path ends here
    for (const auto& p : piecesOf(raw[from], raw[to])) {
      baseline_pts.push_back(p);
    }
    from = to;
  }
  if (baseline_pts.size() <= 1) {
    result.status = LocalStatus::kBlocked;
    result.reason = "no certified local route";
    result.checks_complete = complete;
    return result;
  }
  const auto buildAerialPath = [&](const std::vector<Eigen::Vector3d>& pts) {
    std::vector<StateVec> poses;
    poses.reserve(pts.size());
    poses.push_back(root);
    for (size_t i = 1; i < pts.size(); ++i) {
      StateVec pose;
      pose << pts[i], 0;
      poses.push_back(pose);
    }
    headings(poses);
    auto path = identity;
    path.poses = std::move(poses);
    path.reverse.assign(path.poses.size(), false);
    path.reaches_goal =
        in.target && (path.poses.back().head<3>() - *in.target).norm() <=
                         in.goal_tolerance_m + 1e-9;
    if (!prefix.poses.empty()) path = splicePath(prefix, path);
    return path;
  };
  // Trim any short-range 2D XY lasso loop (which would trigger
  // AmbiguousRouteProgress on the executor) to the longest loop-free prefix.
  while (baseline_pts.size() > 1 &&
         pathHasAmbiguousLoop(buildAerialPath(baseline_pts).poses)) {
    baseline_pts.pop_back();
  }
  if (baseline_pts.size() <= 1) {
    result.status = LocalStatus::kBlocked;
    result.reason = "no certified local route";
    result.checks_complete = complete;
    return result;
  }
  bool published = false;
  // Smooth bends, splice elbows, and wall-hugging 3D segments toward the
  // corridor medial axis using the 3D ESDF, always verified by full 3D sweep
  // certification and guarded against prefix self-crossing or splice kinks.
  bool near_obstacle_3d = false;
  if (has_esdf) {
    for (size_t i = 1; i + 1 < baseline_pts.size(); ++i) {
      if (const auto dg = map_.distanceAndGradient(baseline_pts[i])) {
        if (std::isfinite(dg->distance) && dg->distance < safe_clearance) {
          near_obstacle_3d = true;
          break;
        }
      }
    }
  }
  const auto junctionTurn3D = [&](const std::vector<Eigen::Vector3d>& pts) {
    if (!prefix_tin || pts.size() < 2) return 0.0;
    const Eigen::Vector3d tout = pts[1] - pts[0];
    const double d = tout.norm();
    if (!(d > 1e-9)) return 0.0;
    return std::acos(std::clamp(prefix_tin->dot(tout / d), -1.0, 1.0));
  };
  const double base_jturn = junctionTurn3D(baseline_pts);
  const double spacing_3d = 0.45;
  const bool couple_prefix = prefix_tin.has_value();
  const size_t ctx_offset = couple_prefix ? 1 : 0;
  std::vector<Eigen::Vector3d> base_combined;
  if (couple_prefix && !baseline_pts.empty()) {
    base_combined.reserve(baseline_pts.size() + 1);
    base_combined.push_back(baseline_pts[0] - spacing_3d * (*prefix_tin));
  } else {
    base_combined.reserve(baseline_pts.size());
  }
  base_combined.insert(base_combined.end(), baseline_pts.begin(), baseline_pts.end());
  const auto resampled =
      resamplePolyline(base_combined, spacing_3d, 1 + ctx_offset);
  const double base_curv_3d = maxPathCurvature(resampled, 0.7, false);
  const bool needs_smoothing =
      baseline_pts.size() >= 2 &&
      (base_curv_3d > 0.05 || near_obstacle_3d || base_jturn > 0.14);
  if (needs_smoothing && Clock::now() < deadline) {
    SmoothPathOptions sopt;
    sopt.sample_spacing_m = spacing_3d;
    sopt.desired_clearance_m = safe_clearance;
    sopt.w_smooth = 0.68;
    sopt.w_obstacle = has_esdf ? 0.28 : 0.0;
    sopt.w_anchor = 0.04;
    sopt.max_displacement_m = couple_prefix ? 1.15 : 0.80;
    sopt.splice_blend_m = 3.0;
    sopt.step_size = 0.12;
    sopt.max_step_m = 0.06;
    sopt.iterations = 50;
    sopt.lock_start_count = 1 + ctx_offset;
    sopt.lock_end = true;
    sopt.planar = false;
    const auto crossesPrefix = [&](const std::vector<Eigen::Vector3d>& pts) {
      if (prefix.poses.empty() || pts.size() < 2) return false;
      StateVec prev = root;
      for (size_t i = 1; i < pts.size(); ++i) {
        StateVec cur;
        cur << pts[i], prev[3];
        if (extensionCrossesPrefix(prefix, prev, cur)) return true;
        prev = cur;
      }
      return false;
    };
    const auto smoothedOk = [&](const std::vector<Eigen::Vector3d>& full_pts,
                                std::vector<Eigen::Vector3d>& tail_out) {
      if (full_pts.size() <= ctx_offset + 1) return false;
      tail_out.assign(full_pts.begin() + ctx_offset, full_pts.end());
      if (crossesPrefix(tail_out)) return false;
      if (pathHasAmbiguousLoop(buildAerialPath(tail_out).poses)) return false;
      if (junctionTurn3D(tail_out) > base_jturn + 0.08) return false;
      if (!near_obstacle_3d &&
          maxPathCurvature(full_pts, 0.7, false) > base_curv_3d + 0.05)
        return false;
      return true;
    };
    const PointValidFn aerial_valid = [&](const Eigen::Vector3d& p) {
      return inside(room, p) && bodyClear(p, first, check_under);
    };
    const auto smoothed = smoothPath(
        base_combined, sopt, has_esdf ? esdf_fn : EsdfQueryFn{}, {}, aerial_valid);
    // Per-vertex sweep repair: if a smoothed segment grazes an unknown/occupied
    // corner (e.g. a doorway lintel), pull only the offending vertex back toward
    // the certified resampled polyline instead of discarding the entire smooth arc.
    const auto repairSweeps = [&](std::vector<Eigen::Vector3d> pts) {
      if (pts.size() != resampled.size()) return pts;
      for (int pass = 0; pass < 3; ++pass) {
        bool any_bad = false;
        for (size_t i = sopt.lock_start_count; i < pts.size(); ++i) {
          if (!sweepClear(pts[i - 1], pts[i], first, check_under)) {
            any_bad = true;
            if (i < pts.size() - 1)
              pts[i] = 0.5 * (pts[i] + resampled[i]);
            if (i - 1 >= sopt.lock_start_count)
              pts[i - 1] = 0.5 * (pts[i - 1] + resampled[i - 1]);
          }
        }
        if (!any_bad) break;
      }
      // Final snap-to-resampled for any segment that still fails sweepClear.
      for (size_t i = sopt.lock_start_count; i < pts.size(); ++i) {
        if (!sweepClear(pts[i - 1], pts[i], first, check_under)) {
          if (i < pts.size() - 1) pts[i] = resampled[i];
          if (i - 1 >= sopt.lock_start_count) pts[i - 1] = resampled[i - 1];
        }
      }
      return pts;
    };
    static constexpr double kBlends[4] = {1.0, 0.70, 0.40, 0.20};
    for (const double alpha : kBlends) {
      if (published) break;
      if (alpha < 0.99 && smoothed.size() != resampled.size()) break;
      std::vector<Eigen::Vector3d> cand_full;
      if (alpha >= 0.99) {
        cand_full = repairSweeps(smoothed);
      } else {
        cand_full.resize(smoothed.size());
        for (size_t i = 0; i < smoothed.size(); ++i) {
          cand_full[i] =
              (i < sopt.lock_start_count || i + 1 == smoothed.size())
                  ? resampled[i]
                  : (alpha * smoothed[i] + (1.0 - alpha) * resampled[i]).eval();
        }
        cand_full = repairSweeps(std::move(cand_full));
      }
      std::vector<Eigen::Vector3d> cand_tail;
      if (smoothedOk(cand_full, cand_tail)) {
        published = publish(buildAerialPath(cand_tail), check_under);
      }
    }
  }
  if (!published && !publish(buildAerialPath(baseline_pts), check_under)) {
    result.status = LocalStatus::kBlocked;
    result.reason = std::string("route refused: ") + refusal_;
  }
  result.checks_complete = complete;
  return result;
}
}  // namespace mgg
