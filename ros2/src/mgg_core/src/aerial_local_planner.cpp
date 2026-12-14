#include "mgg_core/aerial_local_planner.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <queue>
#include <vector>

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
      std::max(speed, std::min(planning_.v_max, 3.0)),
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
    prefix = committedPrefix(*in.executing_path, in.progress_m, commit);
    if (!certify(prefix, in.no_go_zones)) {
      prefix = remainingCommitment(*in.executing_path, in.progress_m);
      if (!certify(prefix, in.no_go_zones)) prefix = LocalPathPlan{};
    }
  }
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
  // The target, else the farthest guidance waypoint ahead in the window.
  std::optional<Eigen::Vector3d> aim;
  if (in.target && inside(room, *in.target)) aim = in.target;
  if (!aim) {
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
  }
  // By design: no exploring without a target (the ground planner's gain
  // roaming); drone exploration takes its targets from the global planner.
  if (!aim) {
    result.status = LocalStatus::kNoLocalTarget;
    result.reason = "waiting for global target";
    return result;
  }

  // A* over a grid anchored on the root, two voxels in XY and one voxel in Z
  // so low-roof openings (e.g. 1.64 m slots) are never straddled vertically.
  // If that fails to step off root (e.g. narrow/angled slot), retry with a
  // fine one-voxel XY grid in a local ±4 x ±4 x ±2 m escape box.
  const double res = map_.getResolution();
  const Eigen::Vector3d origin = root.head<3>();
  const auto runSearch = [&](double step_xy, double step_z,
                             const Eigen::AlignedBox3d& search_room,
                             bool check_under,
                             size_t max_expanded,
                             size_t stagnation_limit,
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
    constexpr float kHeuristicWeight = 1.25f;
    std::vector<std::uint8_t> state(cells, kUnchecked);
    std::vector<float> cost(cells, std::numeric_limits<float>::infinity());
    std::vector<std::int32_t> parent(cells, -1);
    using Entry = std::pair<float, size_t>;
    std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> open;
    const Eigen::Array3i root_cell = Eigen::Array3i::Zero();
    const size_t root_index = index(root_cell);
    cost[root_index] = 0;
    state[root_index] = kClear;
    open.push({kHeuristicWeight * static_cast<float>((origin - *aim).norm()), root_index});
    size_t best = root_index;
    size_t best_expanded = 0;
    double best_distance = (origin - *aim).norm();
    complete_out = true;
    for (size_t expanded = 0; !open.empty(); ++expanded) {
      if ((expanded & 63) == 0 && Clock::now() >= search_deadline) {
        complete_out = false;
        break;
      }
      if (expanded >= max_expanded ||
          (best != root_index && expanded - best_expanded >= stagnation_limit)) {
        complete_out = false;
        break;
      }
      const auto [f, i] = open.top();
      open.pop();
      const Eigen::Array3i c = cellOf(i);
      const double distance = (centre(c) - *aim).norm();
      if (f > cost[i] + kHeuristicWeight * distance + 1e-4) continue;  // stale entry
      if (distance < best_distance - 1e-9) {
        if (distance < best_distance - 1e-3) best_expanded = expanded;
        best = i;
        best_distance = distance;
      }
      if (distance <= step_xy / 2) break;
      for (int dz = -1; dz <= 1; ++dz)
        for (int dy = -1; dy <= 1; ++dy)
          for (int dx = -1; dx <= 1; ++dx) {
            if (!dx && !dy && !dz) continue;
            const Eigen::Array3i n = c + Eigen::Array3i(dx, dy, dz);
            if (((n - low) < 0).any() || ((n - low) >= size).any()) continue;
            const size_t j = index(n);
            if (state[j] == kUnchecked)
              state[j] =
                  bodyClear(centre(n), first, check_under) ? kClear : kBlocked;
            if (state[j] == kBlocked) continue;
            // A diagonal step sweeps the body past both cells' boxes (a wall's
            // corner); a straight one shorter than the body stays inside them.
            if ((std::abs(dx) + std::abs(dy) + std::abs(dz) > 1 || !straight_covered) &&
                !sweepClearInterior(centre(c), centre(n), first, check_under)) continue;
            const double edge_len = std::sqrt(
                double(dx * dx) * step_xy * step_xy +
                double(dy * dy) * step_xy * step_xy +
                double(dz * dz) * step_z * step_z);
            const float g = cost[i] + static_cast<float>(edge_len);
            if (g >= cost[j]) continue;
            cost[j] = g;
            parent[j] = static_cast<std::int32_t>(i);
            open.push({g + kHeuristicWeight * static_cast<float>((centre(n) - *aim).norm()), j});
          }
    }
    if (best != root_index) {
      for (auto i = static_cast<std::int32_t>(best); i >= 0; i = parent[i])
        raw_out.push_back(centre(cellOf(static_cast<size_t>(i))));
      std::reverse(raw_out.begin(), raw_out.end());
    }
  };
  last_full_search_time_ = Clock::now();
  last_search_target_ = in.target;
  std::vector<Eigen::Vector3d> raw;
  bool complete = true;
  bool check_under = true;
  runSearch(2 * res, res, room, true, 2000, 350,
            std::min(deadline, budgetDeadline(std::chrono::milliseconds(60))),
            raw, complete);
  if (raw.empty() && Clock::now() < deadline) {
    const Eigen::Vector3d half(4.0, 4.0, 2.0);
    const Eigen::AlignedBox3d escape_room(room.min().cwiseMax(origin - half),
                                          room.max().cwiseMin(origin + half));
    bool fine_complete = true;
    check_under = false;
    runSearch(res, res, escape_room, false, 800, 250,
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
      if (!sweepClear(at, p, first, check_under)) return false;
      at = p;
    }
    return true;
  };
  std::vector<StateVec> poses{root};
  for (size_t from = 0; from + 1 < raw.size();) {
    size_t to = raw.size();
    for (size_t j = raw.size() - 1; j > from; --j)
      if (piecesClear(raw[from], raw[j])) {
        to = j;
        break;
      }
    if (to == raw.size()) break;  // not even the next cell: the path ends here
    for (const auto& p : piecesOf(raw[from], raw[to])) {
      StateVec pose;
      pose << p, 0;
      poses.push_back(pose);
    }
    from = to;
  }
  if (poses.size() == 1) {
    result.status = LocalStatus::kBlocked;
    result.reason = "no certified local route";
    result.checks_complete = complete;
    return result;
  }
  headings(poses);
  auto path = identity;
  path.poses = std::move(poses);
  path.reverse.assign(path.poses.size(), false);
  path.reaches_goal =
      in.target && (path.poses.back().head<3>() - *in.target).norm() <=
                       in.goal_tolerance_m + 1e-9;
  if (!prefix.poses.empty()) path = splicePath(prefix, path);
  if (!publish(path, check_under)) {
    result.status = LocalStatus::kBlocked;
    result.reason = std::string("route refused: ") + refusal_;
  }
  result.checks_complete = complete;
  return result;
}
}  // namespace mgg
