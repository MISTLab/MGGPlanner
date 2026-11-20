#include "mgg_core/planning_cancellation.h"
#include "mgg_core/departure.h"

#include <algorithm>
#include <array>
#include <cmath>

#include "mgg_core/path_turns.h"

namespace mgg {

namespace {

/// Most map cells one step of the sweep considers: a Bunker's box and a
/// step span about 60 of 0.2 m.
constexpr std::size_t kMaxSweepCells = 4096;

}  // namespace

bool cellMeetsBox(const Eigen::Vector2d& cell_center, double resolution,
                  const OrientedBox& box, double touch) {
  const Eigen::Vector2d along(std::cos(box.heading), std::sin(box.heading));
  const Eigen::Vector2d across(-along.y(), along.x());
  const double half_length = 0.5 * box.size.x();
  const double half_width = 0.5 * box.size.y();
  const double half_cell = 0.5 * resolution;
  const Eigen::Vector2d offset = cell_center - box.center.head<2>();
  // Separating axes: the box's two and the cell's two.
  const double reach_along =
      half_length + half_cell * (std::abs(along.x()) + std::abs(along.y()));
  const double reach_across =
      half_width + half_cell * (std::abs(across.x()) + std::abs(across.y()));
  const double reach_x = half_cell + half_length * std::abs(along.x()) +
                         half_width * std::abs(across.x());
  const double reach_y = half_cell + half_length * std::abs(along.y()) +
                         half_width * std::abs(across.y());
  return reach_along - std::abs(offset.dot(along)) > touch &&
         reach_across - std::abs(offset.dot(across)) > touch &&
         reach_x - std::abs(offset.x()) > touch &&
         reach_y - std::abs(offset.y()) > touch;
}

bool pointInBox(const Eigen::Vector2d& point, const OrientedBox& box) {
  const Eigen::Vector2d along(std::cos(box.heading), std::sin(box.heading));
  const Eigen::Vector2d across(-along.y(), along.x());
  const Eigen::Vector2d offset = point - box.center.head<2>();
  return std::abs(offset.dot(along)) <= 0.5 * box.size.x() + 1e-9 &&
         std::abs(offset.dot(across)) <= 0.5 * box.size.y() + 1e-9;
}

namespace {

/// Whether the body `swept` reaches into a map cell's square anywhere the
/// robot does not already stand (`standing`). A cell whose centre lies
/// inside the standing body is the robot's own place and never is. For a
/// cell that only reaches into it, the square is sampled every
/// resolution / 8, edges included, for a point inside `swept` and outside
/// `standing`: a post just past the robot's front is met driving ahead but
/// not backing away, and a wall column beside it is not met driving along
/// it (review r0, I-1). A cell clear of the standing body always is.
bool entersBeyondStanding(const Eigen::Vector2d& cell_center,
                          double resolution, const OrientedBox& swept,
                          const OrientedBox& standing) {
  if (pointInBox(cell_center, standing)) return false;
  if (!cellMeetsBox(cell_center, resolution, standing, 1e-6)) return true;
  PlanningCheckpointThrottle checkpoint;
  constexpr int kSamples = 8;
  const double half = 0.5 * resolution;
  for (int i = 0; i <= kSamples; ++i) {
    checkpoint.check();
    for (int j = 0; j <= kSamples; ++j) {
      checkpoint.check();
      const Eigen::Vector2d point =
          cell_center + Eigen::Vector2d(-half + resolution * i / kSamples,
                                        -half + resolution * j / kSamples);
      if (pointInBox(point, swept) && !pointInBox(point, standing)) {
        return true;
      }
    }
  }
  return false;
}

/// The XY bounds of `box`'s part of a map cell's square: the box's
/// rectangle clipped to the square; a sliver where they only touch, and
/// the whole square should they not meet at all.
Eigen::AlignedBox2d cellFootprint(const Eigen::Vector2d& cell_center,
                                  double resolution, const OrientedBox& box) {
  const Eigen::Vector2d along(std::cos(box.heading), std::sin(box.heading));
  const Eigen::Vector2d across(-along.y(), along.x());
  const Eigen::Vector2d half_along = 0.5 * box.size.x() * along;
  const Eigen::Vector2d half_across = 0.5 * box.size.y() * across;
  const Eigen::Vector2d c = box.center.head<2>();
  // A convex quadrilateral clipped by four half-planes has at most 8 corners.
  std::array<Eigen::Vector2d, 12> poly{c + half_along + half_across,
                                       c - half_along + half_across,
                                       c - half_along - half_across,
                                       c + half_along - half_across};
  std::size_t n = 4;
  // Grown as cellMeetsBox's closed test, so rounding keeps a touch.
  const double half_cell = 0.5 * resolution + 1e-9;
  for (int axis = 0; axis < 2; ++axis) {
    for (double side : {-1.0, 1.0}) {
      // Inside where side * (p - cell)[axis] <= half_cell.
      const auto inside = [&](const Eigen::Vector2d& p) {
        return half_cell - side * (p[axis] - cell_center[axis]);
      };
      std::array<Eigen::Vector2d, 12> out;
      std::size_t m = 0;
      for (std::size_t i = 0; i < n; ++i) {
        const Eigen::Vector2d& a = poly[i];
        const Eigen::Vector2d& b = poly[(i + 1) % n];
        const double da = inside(a), db = inside(b);
        if (da >= 0) out[m++] = a;
        if ((da >= 0) != (db >= 0)) out[m++] = a + (b - a) * (da / (da - db));
      }
      poly = out;
      n = m;
    }
  }
  Eigen::AlignedBox2d footprint;
  for (std::size_t i = 0; i < n; ++i) footprint.extend(poly[i]);
  if (footprint.isEmpty())
    return Eigen::AlignedBox2d(
        cell_center - Eigen::Vector2d::Constant(half_cell),
        cell_center + Eigen::Vector2d::Constant(half_cell));
  return footprint;
}

}  // namespace

void KnownFreeBodyVolumes::add(const MapInterface& map, const OrientedBox& body) {
  if (!body.center.allFinite() || !body.size.allFinite() ||
      (body.size.array() <= 0).any() || !std::isfinite(body.heading)) return;
  std::vector<XYCellCenter> cells;
  if (!map.getCircleIntersectingXYCellCenters(body.center.head<2>(),
      body.size.head<2>().norm()/2, kMaxSweepCells, cells)) return;
  for (const auto& cell : cells) {
    // Unknown evidence covers only complete cells, not a centre-only
    // half-cell halo outside the actual chassis.
    const double half = map.getResolution()/2;
    bool inside = true;
    for (double dx : {-half, half}) for (double dy : {-half, half})
      inside &= pointInBox(cell.center + Eigen::Vector2d(dx,dy), body);
    if (!inside) continue;
    auto& intervals = columns_[key(cell.center)];
    intervals.emplace_back(body.center.z()-body.size.z()/2,
                           body.center.z()+body.size.z()/2);
    std::sort(intervals.begin(), intervals.end());
    std::vector<std::pair<double,double>> merged;
    for (const auto& interval : intervals) {
      if (merged.empty() || interval.first > merged.back().second)
        merged.push_back(interval);
      else merged.back().second = std::max(merged.back().second, interval.second);
    }
    intervals = std::move(merged);
  }
}

void KnownFreeBodyVolumes::addTrajectory(const MapInterface& map,
    const RobotParams& robot, const std::vector<StateVec>& poses) {
  double remaining = 20.0;
  std::size_t samples = 0;
  constexpr std::size_t kMaxHistorySamples = 2048;
  const auto add_pose = [&](const StateVec& pose) {
    add(map, {pose.head<3>() + robot.physicalOffsetForHeading(pose[3]),
              pose[3], robot.physicalSize()});
  };
  if (poses.empty()) return;
  add_pose(poses.back());
  for (std::size_t i = poses.size()-1; i > 0 && remaining > 0; --i) {
    planningCheckpoint();
    const auto& a = poses[i];
    const auto& b = poses[i-1];
    if (!a.allFinite() || !b.allFinite()) break;
    const double length = (a.head<3>()-b.head<3>()).norm();
    if (length > 1.0 + 1e-9) break;  // no chord across a missing track segment
    const double yaw = std::remainder(b[3]-a[3], 2*M_PI);
    const double fraction = length > remaining ? remaining/length : 1.0;
    const int steps = std::max(1, static_cast<int>(std::ceil(std::max(
        length*fraction/std::max(.01, map.getResolution()/2),
        std::abs(yaw)*fraction/(M_PI/36)))));
    for (int k = 1; k <= steps; ++k) {
      planningCheckpoint();
      if (++samples > kMaxHistorySamples) return;
      const double t = fraction*k/steps;
      StateVec pose = a + t*(b-a);
      pose[3] = a[3] + t*yaw;
      add_pose(pose);
    }
    remaining -= length;
  }
}

VoxelStatus KnownFreeBodyVolumes::strictColumnStatus(const MapInterface& map,
    const Eigen::Vector2d& cell, double lower, double upper,
    const Eigen::AlignedBox2d* footprint) const {
  const auto query = [&](double lo, double hi, bool strict) {
    const Eigen::Vector3d center(cell.x(), cell.y(), (lo+hi)/2), size(0,0,hi-lo);
    if (footprint)
      return map.getStaticCellStatus(center, hi - lo, false, strict, *footprint);
    return strict ? map.getStaticStrictBoxStatus(center, size)
                  : map.getStaticBoxStatus(center, size, false);
  };
  // Known-free evidence is NOT an occupancy override, including when the
  // complete queried column lies inside an old chassis pose.
  const auto occupied = query(lower, upper, false);
  if (occupied != VoxelStatus::kFree) return occupied;
  const auto found = columns_.find(key(cell));
  if (found == columns_.end()) return query(lower, upper, true);
  bool unknown = false;
  double from = lower;
  for (const auto& interval : found->second) {
    if (interval.second < from) continue;
    if (interval.first > upper) break;
    if (interval.first > from) {
      const auto status = query(from, std::min(upper, interval.first), true);
      if (status == VoxelStatus::kOccupied) return status;
      unknown |= status == VoxelStatus::kUnknown;
    }
    from = std::max(from, interval.second);
    if (from >= upper) break;
  }
  if (from < upper) {
    const auto status = query(from, upper, true);
    if (status == VoxelStatus::kOccupied) return status;
    unknown |= status == VoxelStatus::kUnknown;
  }
  return unknown ? VoxelStatus::kUnknown : VoxelStatus::kFree;
}

VoxelStatus orientedBoxPathStatus(const MapInterface& map,
                                  const Eigen::Vector3d& start,
                                  const Eigen::Vector3d& end,
                                  const OrientedBox& box,
                                  bool stop_at_unknown_voxel,
                                  const OrientedBox* standing,
                                  bool clearance_prefilter,
                                  std::optional<double> unknown_above_center,
                                  const KnownFreeBodyVolumes* known_free,
                                  bool standing_unknown_only,
                                  const StandingStart* unknown_body_disk,
                                  const OccupiedCellExcuse* occupied_excuse) {
  const double resolution = map.getResolution();
  if (!start.allFinite() || !end.allFinite() || !box.size.allFinite() ||
      (box.size.array() < 0.0).any() || !std::isfinite(box.heading) ||
      !std::isfinite(resolution) || resolution <= 0.0 ||
      (unknown_above_center && !std::isfinite(*unknown_above_center))) {
    return VoxelStatus::kUnknown;
  }
  // A plane at/below the body bottom must not turn into fully relaxed.
  if (unknown_above_center && *unknown_above_center <= -box.size.z()/2 + 1e-9)
    unknown_above_center.reset();
  KnownFreeBodyVolumes standing_free;
  if (standing && standing_unknown_only) standing_free.add(map, *standing);
  if (map.dynamicSweepBlocked(start, end,
                              0.5 * std::max(box.size.x(), box.size.y()))) {
    return VoxelStatus::kOccupied;
  }
  const double length = (end - start).norm();
  const double steps_d = std::max(1.0, std::ceil(length / resolution));
  if (!std::isfinite(steps_d) || steps_d > double(kMaxSweepCells)) {
    return VoxelStatus::kUnknown;
  }
  const int steps = static_cast<int>(steps_d);
  const Eigen::Vector3d step = (end - start) / steps_d;
  const Eigen::Vector2d along(std::cos(box.heading), std::sin(box.heading));
  const Eigen::Vector2d across(-along.y(), along.x());
  OrientedBox swept = box;
  swept.size += Eigen::Vector3d(std::abs(step.head<2>().dot(along)),
                                std::abs(step.head<2>().dot(across)),
                                std::abs(step.z()));
  if (clearance_prefilter && standing == nullptr && !unknown_above_center) {
    // Contains every conservative step box below (not an inscribed disc).
    // Padding also contains boundary-touching native XY cells.
    const Eigen::Vector3d span = (end - start).cwiseAbs();
    Eigen::Vector3d bound(
        std::abs(along.x()) * swept.size.x() + std::abs(across.x()) * swept.size.y(),
        std::abs(along.y()) * swept.size.x() + std::abs(across.y()) * swept.size.y(),
        swept.size.z());
    bound += span + Eigen::Vector3d(2 * resolution, 2 * resolution, 0);
    // A backend may tolerate unknown volume in ordinary boxes. Averaging
    // that over the bound cannot certify each swept column.
    const auto bound_status = stop_at_unknown_voxel
        ? map.getStaticStrictBoxStatus((start + end) / 2, bound)
        : map.getStaticBoxStatus((start + end) / 2, bound, false);
    if (bound_status == VoxelStatus::kFree) return VoxelStatus::kFree;
  }
  const double radius = 0.5 * swept.size.head<2>().norm();
  bool unknown = false;
  std::vector<XYCellCenter> cells;
  PlanningCheckpointThrottle checkpoint;
  for (int i = 0; i < steps; ++i) {
    planningCheckpoint();
    swept.center = start + (i + 0.5) * step;
    if (!map.getCircleIntersectingXYCellCenters(
            swept.center.head<2>(), radius, kMaxSweepCells, cells)) {
      return VoxelStatus::kUnknown;
    }
    for (const XYCellCenter& cell : cells) {
      checkpoint.check();
      if (!cellMeetsBox(cell.center, resolution, swept, -1e-9)) continue;
      if (standing != nullptr && !standing_unknown_only &&
          !entersBeyondStanding(cell.center, resolution, swept, *standing)) {
        continue;
      }
      const Eigen::AlignedBox2d footprint =
          cellFootprint(cell.center, resolution, swept);
      const Eigen::Vector3d column(cell.center.x(), cell.center.y(),
                                   swept.center.z());
      if (unknown_body_disk &&
          unknown_body_disk->coversCell(cell.center, resolution)) {
        // The standing lidar cannot see this column: only occupied counts.
        if (map.getStaticCellStatus(column, swept.size.z(), false, false,
                                    footprint) == VoxelStatus::kOccupied)
          return VoxelStatus::kOccupied;
        continue;
      }
      const bool masked = known_free || (standing && standing_unknown_only);
      const VoxelStatus status = map.getStaticCellStatus(
          column, swept.size.z(),
          unknown_above_center ? false : stop_at_unknown_voxel, false,
          footprint);
      if (status == VoxelStatus::kOccupied) {
        if (occupied_excuse && (*occupied_excuse)(column, swept.size.z(), footprint))
          continue;
        return status;
      }
      if (status == VoxelStatus::kUnknown && !masked) unknown = true;
      if (unknown_above_center || (masked && status == VoxelStatus::kUnknown)) {
        // Require every voxel up to the higher endpoint's sensor plane.
        // Occupancy above that plane was checked over the entire body.
        const double lower = swept.center.z() - swept.size.z() / 2;
        const double upper = unknown_above_center
            ? std::min(swept.center.z() + swept.size.z() / 2,
                swept.center.z() + *unknown_above_center + std::abs(step.z()) / 2)
            : swept.center.z() + swept.size.z()/2;
        if (upper >= lower) {
          auto below = known_free
              ? known_free->strictColumnStatus(map, cell.center, lower, upper,
                                               &footprint)
              : map.getStaticCellStatus(
                  {cell.center.x(), cell.center.y(), (lower + upper) / 2},
                  upper - lower, true, true, footprint);
          if (below == VoxelStatus::kUnknown && standing && standing_unknown_only)
            below = standing_free.strictColumnStatus(map, cell.center, lower,
                                                     upper, &footprint);
          if (below == VoxelStatus::kOccupied) return below;
          if (below == VoxelStatus::kUnknown) unknown = true;
        }
      }
    }
  }
  return unknown ? VoxelStatus::kUnknown : VoxelStatus::kFree;
}

// Only the physical aerial root may contain unknown air. Check occupied
// volume over the whole departure, then check the swept volume outside the
// root AABB strictly. Splitting each swept interval into slabs preserves the
// unknown check beside the root, not just after the body has left it.
bool aerialRootDepartureTraversable(const MapInterface& map,
                                     const Eigen::Vector3d& start,
                                     const Eigen::Vector3d& end,
                                     const Eigen::Vector3d& size) {
  const auto occupied = map.getOccupiedOnlyPathStatus(start, end, size);
  if (occupied == VoxelStatus::kOccupied)
    return map.aerialRootRecoveryTraversable(start, end, size);
  if (occupied != VoxelStatus::kFree) return false;
  const double resolution = map.getResolution();
  const double steps_d = std::ceil((end - start).norm() / resolution);
  constexpr int kMaxRootSweepIntervals = 4096;
  if (!std::isfinite(steps_d) || resolution <= 0.0 ||
      steps_d > kMaxRootSweepIntervals)
    return false;
  const int steps = std::max(1, static_cast<int>(steps_d));
  const Eigen::Vector3d step = (end - start) / steps;
  const Eigen::Vector3d root_lo = start - size / 2;
  const Eigen::Vector3d root_hi = start + size / 2;
  for (int i = 0; i < steps; ++i) {
    planningCheckpoint();
    const Eigen::Vector3d center = start + (i + 0.5) * step;
    const Eigen::Vector3d half = (size + step.cwiseAbs()) / 2;
    const Eigen::Vector3d lo = center - half, hi = center + half;
    for (int axis = 0; axis < 3; ++axis) {
      planningCheckpoint();
      for (bool upper : {false, true}) {
        planningCheckpoint();
        Eigen::Vector3d slab_lo = lo, slab_hi = hi;
        if (upper) slab_lo[axis] = std::max(lo[axis], root_hi[axis]);
        else slab_hi[axis] = std::min(hi[axis], root_lo[axis]);
        if (slab_hi[axis] <= slab_lo[axis]) continue;
        if (map.getStaticStrictBoxStatus((slab_lo + slab_hi) / 2,
                                        slab_hi - slab_lo) !=
            VoxelStatus::kFree) return false;
      }
    }
  }
  return true;
}

bool reverseExitEdgeAdmissible(
    const MapInterface& map, const GroundProjection& ground,
    const RobotParams& robot, const PlanningParams& planning,
    const StateVec& from, const StateVec& to,
    const std::function<bool(const Eigen::Vector3d&, const Eigen::Vector3d&)>&
        segment_admissible) {
  if (!planning.departure_reverse_allowed || ground.standingStart() ||
      robot.type != RobotType::kGroundRobot) return false;
  const Eigen::Vector3d delta = to.head<3>() - from.head<3>();
  if (delta.z() < -std::max(map.getResolution(), planning.max_step_height) &&
      std::atan2(-delta.z(), delta.head<2>().norm()) > planning.max_negative_inclination) {
    return false;
  }
  OrientedBox body;
  // Signed motion is backwards: chassis heading stays that of entry.
  body.heading = std::atan2(from.y() - to.y(), from.x() - to.x());
  body.size = robot.getPlanningSize();
  EdgeBodyCheck check;
  check.sweep = [&](const Eigen::Vector3d& a, const Eigen::Vector3d& b) {
    return orientedBoxPathStatus(map, a, b, body, false, nullptr);
  };
  std::vector<Eigen::Vector3d> projected;
  if (ground.getProjectedEdgeStatus(
          from.head<3>() + robot.offsetForHeading(body.heading),
          to.head<3>() + robot.offsetForHeading(body.heading),
          body.size, false, projected, false, false, &check,
          EdgeTravel::kForward) != ProjectedEdgeStatus::kAdmissible) return false;
  for (std::size_t i = 1; i < projected.size(); ++i) {
    planningCheckpoint();
    const Eigen::Vector3d delta = projected[i] - projected[i - 1];
    if (delta.z() < -planning.max_step_height - 1e-6 &&
        std::atan2(-delta.z(), delta.head<2>().norm()) >
            planning.max_negative_inclination) return false;
    if (segment_admissible && !segment_admissible(projected[i - 1], projected[i])) {
      return false;
    }
  }
  return true;
}

}  // namespace mgg
