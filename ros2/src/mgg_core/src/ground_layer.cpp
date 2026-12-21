#include "mgg_core/ground_layer.h"

#include "mgg_core/departure.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace mgg {
namespace {
bool refused(GroundVerdict verdict) {
  return verdict == GroundVerdict::kRefusedStepGrade ||
         verdict == GroundVerdict::kRefusedOverhang ||
         verdict == GroundVerdict::kRefusedDrop;
}
constexpr int kDirections[8][2] = {
    {1, 0}, {1, 1}, {0, 1}, {-1, 1},
    {-1, 0}, {-1, -1}, {0, -1}, {1, -1}};
}  // namespace

GroundLayer::GroundLayer(const MapInterface& map, const PlanningParams& planning,
                         const RobotParams& robot, const GroundLayerParams& params)
    : map_(map), planning_(planning),
      projection_length_(GroundProjection(map_, planning_).max_projection_length),
      robot_params_(robot), params_(params),
      resolution_(map.getResolution()) {
  if (!std::isfinite(resolution_) || resolution_ <= 0 ||
      !params_.window_size_m.allFinite() ||
      (params_.window_size_m.array() <= 0).any())
    throw std::invalid_argument("GroundLayer: invalid grid dimensions");
}

int GroundLayer::index(const Eigen::Vector2d& p) const {
  if (!p.allFinite() || width_ == 0 || height_ == 0) return -1;
  const Eigen::Vector2d ij = (p - origin_) / resolution_;
  if ((ij.array() < 0).any() || ij.x() > width_ || ij.y() > height_) return -1;
  const int x = std::min(width_ - 1, static_cast<int>(std::floor(ij.x())));
  const int y = std::min(height_ - 1, static_cast<int>(std::floor(ij.y())));
  return y * width_ + x;
}

Eigen::Vector2d GroundLayer::center(int i) const {
  return origin_ + resolution_ * Eigen::Vector2d(i % width_ + 0.5, i / width_ + 0.5);
}

double GroundLayer::dependencyRadius() const {
  const double probe = std::max(0.2, 2 * resolution_);
  return std::max(2 * resolution_ + probe + resolution_,
                 robot_params_.getPlanningSize().head<2>().norm() / 2 + resolution_);
}
Eigen::AlignedBox3d GroundLayer::dependency(int i, double z) const {
  const double probe = std::max(0.2, 2 * resolution_);
  const Eigen::Vector3d size = robot_params_.getPlanningSize();
  const double radius = dependencyRadius();
  const Eigen::Vector2d p = center(i);
  // Includes all eight native step/grade rays, their four offset probes,
  // and the body band. The parent's rays are added before projection.
  return Eigen::AlignedBox3d(
      Eigen::Vector3d(p.x() - radius, p.y() - radius,
                      z - projection_length_ - resolution_),
      Eigen::Vector3d(p.x() + radius, p.y() + radius,
       z + std::max(probe, planning_.max_ground_height +
                    std::abs(robot_params_.center_offset.z()) + size.z()) + resolution_));
}

void GroundLayer::reset(const Eigen::Vector3d& robot, double ground_z) {
  driven_.clear();  // A reset is a jump of the frame the memory is kept in.
  swept_.clear();
  occupied_under_body_.clear();
  body_recorded_at_ = Eigen::Vector4d::Constant(std::nan(""));
  place(robot, ground_z, true);
}
void GroundLayer::recenter(const Eigen::Vector3d& robot, double ground_z) {
  place(robot, ground_z, false);
}
void GroundLayer::place(const Eigen::Vector3d& robot, double ground_z, bool clear) {
  if (!robot.allFinite() || !std::isfinite(ground_z))
    throw std::invalid_argument("GroundLayer: invalid anchor");
  robot_ = robot;
  Eigen::Vector2d origin, extent;
  const auto bounds = map_.windowBounds();
  if (bounds) {
    if (bounds->isEmpty()) {
      columns_.clear();
      pending_count_ = 0;
      retained_dependency_drift_ = 0;
      width_ = height_ = 0;
      seed_ = -1;
      esdf_dirty_ = true;
      return;
    }
    origin = bounds->min().head<2>();
    extent = bounds->sizes().head<2>();
  } else {
    extent = params_.window_size_m;
    const Eigen::Vector2d cells = (extent / resolution_).array().round();
    origin = (robot.head<2>() / resolution_).array().floor().matrix() * resolution_ -
             (cells.array() / 2).floor().matrix() * resolution_;
  }
  const Eigen::Vector2d counts = (extent / resolution_).array().round();
  if (!origin.allFinite() || !counts.allFinite() || (counts.array() < 1).any() ||
      counts.x() * counts.y() > 1000000)
    throw std::invalid_argument("GroundLayer: invalid window bounds");
  const int width = static_cast<int>(counts.x());
  const int height = static_cast<int>(counts.y());
  if (!clear && origin.isApprox(origin_, 1e-12) && width == width_ && height == height_) {
    refreshUnsupportedSeed();
    return;
  }

  const auto old_origin = origin_;
  const int old_width = width_, old_height = height_, old_seed = seed_;
  auto old = std::move(columns_);
  origin_ = origin;
  width_ = width;
  height_ = height;
  columns_.assign(width_ * height_, Column{});
  esdf_dirty_ = true;
  pending_count_ = static_cast<int>(columns_.size());
  refused_count_ = 0;
  std::vector<int> remap(old.size(), -1);
  bool retained = false;
  double remap_drift = 0;
  if (!clear) {
    for (int i = 0; i < old_width * old_height; ++i) {
      const Eigen::Vector2d p = old_origin + resolution_ *
          Eigen::Vector2d(i % old_width + 0.5, i / old_width + 0.5);
      const int j = index(p);
      if (j >= 0 && center(j).isApprox(p, 1e-9)) {
        replaceColumn(j, old[i]);
        remap[i] = j;
        retained = true;
        remap_drift = std::max(remap_drift, (center(j) - p).lpNorm<Eigen::Infinity>());
      }
    }
  }
  if (!retained) retained_dependency_drift_ = 0;
  else if (remap_drift > 0)
    retained_dependency_drift_ = std::nextafter(
        retained_dependency_drift_ + remap_drift,
        std::numeric_limits<double>::infinity());
  seed_ = !clear && old_seed >= 0 ? remap[old_seed] : -1;
  for (int i = 0; i < static_cast<int>(columns_.size()); ++i) {
    auto& column = columns_[i];
    if (column.dependency.isEmpty()) column.dependency = dependency(i, ground_z);
    if (column.parent >= 0) {
      column.parent = remap[column.parent];
      if (column.parent < 0) markChanged(i);
    }
  }
  if (seed_ < 0) {
    seed_ = index(robot.head<2>());
    seed_ground_hint_ = robot.z() - planning_.max_ground_height;
    // Losing the flood anchor invalidates the entire retained tree.
    for (int i = 0; i < static_cast<int>(columns_.size()); ++i) markChanged(i);
    if (seed_ >= 0) columns_[seed_].parent = -1;
  }
  if (!clear && old_width > 0 && old_height > 0) {
    // Recenter is itself a withdrawal boundary, even before the driver's
    // MapChange arrives: retained columns can depend on evicted rays.
    const Eigen::Vector2d old_max = old_origin +
        resolution_ * Eigen::Vector2d(old_width, old_height);
    const Eigen::Vector2d new_max = origin_ +
        resolution_ * Eigen::Vector2d(width_, height_);
    const Eigen::Vector2d low = old_origin.cwiseMin(origin_);
    const Eigen::Vector2d high = old_max.cwiseMax(new_max);
    const double infinity = std::numeric_limits<double>::infinity();
    MapChange scroll;
    for (int axis = 0; axis < 2; ++axis) {
      for (int face = 0; face < 2; ++face) {
        const double before = face == 0 ? old_origin[axis] : old_max[axis];
        const double after = face == 0 ? origin_[axis] : new_max[axis];
        if (std::abs(before - after) < 1e-9) continue;
        Eigen::Vector3d slab_low(low.x(), low.y(), -infinity);
        Eigen::Vector3d slab_high(high.x(), high.y(), infinity);
        slab_low[axis] = std::min(before, after);
        slab_high[axis] = std::max(before, after);
        scroll.boxes.emplace_back(slab_low, slab_high);
      }
    }
    withdraw(scroll);
  } else {
    withdrawDescendants();
  }
  refreshUnsupportedSeed();
}

void GroundLayer::refreshUnsupportedSeed() {
  if (seed_ >= 0 && columns_[seed_].observed) return;
  const int seed = index(robot_.head<2>());
  const double hint = robot_.z() - planning_.max_ground_height;
  if (seed < 0 || (seed == seed_ && std::abs(hint - seed_ground_hint_) < 1e-9))
    return;
  seed_ = seed;
  seed_ground_hint_ = hint;
  columns_[seed_].parent = -1;
  markChanged(seed_);
  withdrawDescendants();
}

void GroundLayer::replaceColumn(int i, const Column& checked) {
  if (columns_[i].verdict != checked.verdict) esdf_dirty_ = true;
  pending_count_ += int(checked.dirty) - int(columns_[i].dirty);
  refused_count_ += int(refused(checked.verdict)) - int(refused(columns_[i].verdict));
  columns_[i] = checked;
}
void GroundLayer::markPending(int i) {
  auto& column = columns_[i];
  if (!column.dirty) ++pending_count_;
  column.dirty = true;
  if (column.verdict == GroundVerdict::kAdmitted) {
    column.verdict = GroundVerdict::kPending;
    esdf_dirty_ = true;
  }
}
void GroundLayer::markChanged(int i) {
  columns_[i].measured = false;
  markPending(i);
}
void GroundLayer::withdrawDescendants() {
  // Children by parent (in index order), counting-sorted into buffers kept
  // across calls: this runs on every map change.
  const int n = static_cast<int>(columns_.size());
  child_begin_.assign(n + 1, 0);
  for (const auto& column : columns_)
    if (column.parent >= 0) ++child_begin_[column.parent + 1];
  for (int i = 0; i < n; ++i) child_begin_[i + 1] += child_begin_[i];
  child_fill_.assign(child_begin_.begin(), child_begin_.end() - 1);
  children_.resize(child_begin_[n]);
  queue_.clear();
  for (int i = 0; i < n; ++i) {
    if (columns_[i].parent >= 0) children_[child_fill_[columns_[i].parent]++] = i;
    if (columns_[i].dirty) queue_.push_back(i);
  }
  for (std::size_t next = 0; next < queue_.size(); ++next) {
    const int i = queue_[next];
    for (int c = child_begin_[i]; c < child_begin_[i + 1]; ++c) {
      const int child = children_[c];
      if (!columns_[child].dirty) {
        markPending(child);
        queue_.push_back(child);
      }
    }
  }
}
void GroundLayer::setStandingStart(const std::optional<StandingStart>& standing) {
  const bool same =
      standing_.has_value() == standing.has_value() &&
      (!standing || (standing_->center == standing->center &&
                     standing_->radius == standing->radius));
  if (same) return;
  // A column reads the disk only through whether it covers the column's
  // centre and its whole cell; admissions resting on a column withdrawn
  // here go with it (withdrawDescendants). The v2 local planner moves the
  // disk with the robot every cycle: the columns both disks read alike
  // keep their verdicts.
  const auto reads = [this](const std::optional<StandingStart>& disk,
                            const Eigen::Vector2d& xy) {
    return std::make_pair(disk && disk->covers(xy),
                          disk && disk->coversCell(xy, resolution_));
  };
  const std::optional<StandingStart> old = standing_;
  standing_ = standing;
  for (int i = 0; i < static_cast<int>(columns_.size()); ++i)
    if (reads(old, center(i)) != reads(standing_, center(i))) markChanged(i);
  withdrawDescendants();
}
template <class Visit>
bool GroundLayer::anyColumnNear(const Eigen::AlignedBox3d& region, Visit visit) const {
  if (columns_.empty() || region.isEmpty()) return false;
  // Each dependency contains its column's halo and at most an adjacent
  // parent's halo. Scrolling keeps these world-coordinate dependencies.
  // Accumulated remap drift matters at large world origins, where relative
  // centre equality can preserve boxes across repeated sub-cell shifts.
  // The spare index on each side covers arithmetic rounding;
  // changeReaches remains the authority, including its inclusive-face slack.
  const double reach = dependencyRadius() + resolution_ +
                       retained_dependency_drift_ + 1e-9;
  const double coordinate = std::max(origin_.cwiseAbs().maxCoeff(),
      (origin_ + resolution_ * Eigen::Vector2d(width_, height_)).cwiseAbs().maxCoeff());
  const double ulp = std::nextafter(coordinate,
      std::numeric_limits<double>::infinity()) - coordinate;
  // When floating-point coordinates cannot resolve cells reliably, preserve
  // the full-scan predicate instead of relying on nominal index distances.
  if (!region.min().allFinite() || !region.max().allFinite() ||
      !std::isfinite(reach) || !std::isfinite(ulp) || ulp >= resolution_ / 4) {
    for (int i = 0; i < static_cast<int>(columns_.size()); ++i)
      if (visit(i)) return true;
    return false;
  }
  const auto bound = [&](double value, double origin, int count, int spare) {
    const double cell = std::floor((value - origin) / resolution_) + spare;
    return static_cast<int>(std::clamp(cell, 0.0, double(count - 1)));
  };
  const int x0 = bound(region.min().x() - reach, origin_.x(), width_, -1);
  const int x1 = bound(region.max().x() + reach, origin_.x(), width_, 1);
  const int y0 = bound(region.min().y() - reach, origin_.y(), height_, -1);
  const int y1 = bound(region.max().y() + reach, origin_.y(), height_, 1);
  for (int y = y0; y <= y1; ++y)
    for (int x = x0; x <= x1; ++x)
      if (visit(y * width_ + x)) return true;
  return false;
}

void GroundLayer::withdraw(const MapChange& change) {
  if (change.everything) {
    for (int i = 0; i < static_cast<int>(columns_.size()); ++i) markChanged(i);
  } else {
    // A column is withdrawn when one of the boxes reaches its dependency;
    // each box is tested against the columns near it only.
    for (const auto& box : change.boxes)
      anyColumnNear(box, [&](int i) {
        if (boxReaches(box, columns_[i].dependency)) markChanged(i);
        return false;
      });
  }
  withdrawDescendants();
}

void GroundLayer::recheck(std::chrono::steady_clock::time_point deadline,
                          const std::vector<Eigen::AlignedBox3d>& first) {
  using Clock = std::chrono::steady_clock;
  if (pending_count_ == 0 || seed_ < 0 || Clock::now() >= deadline) return;
  const auto* parent_cancelled = planning_cancelled;
  PlanningCancellationScope budget([&] {
    return Clock::now() >= deadline || (parent_cancelled && (*parent_cancelled)());
  });
  GroundProjection projection(map_, planning_);
  projection.max_projection_length = projection_length_;
  // A body standing on observed floor is an obstacle, not refused terrain,
  // and each column's verdict rests on the ground of the columns it checks.
  projection.setSupportedGroundOnly(true);
  projection.setOffsetProbes(false);
  // The map does not change during a recheck: a column's step checks, one
  // per direction, each project its centre again, answered from the first.
  projection.setRecentProjectionMemo(true);
  // (later tier, squared distance from the robot, column): the executing
  // commitment's columns form tier 0.
  using Work = std::tuple<int, double, int>;
  std::priority_queue<Work, std::vector<Work>, std::greater<Work>> queue;
  std::vector<bool> queued(columns_.size(), false);
  std::vector<int> parents(columns_.size(), -1);
  MapChange priority;
  priority.boxes = first;
  const auto enqueue = [&](int i, int parent) {
    if (i < 0 || queued[i] || !columns_[i].dirty) return;
    queued[i] = true;
    parents[i] = parent;
    const bool commitment =
        !first.empty() && changeReaches(priority, columns_[i].dependency);
    const int tier = commitment ? 0 : 1;
    queue.emplace(tier, (center(i) - robot_.head<2>()).squaredNorm(), i);
  };
  const auto neighbours = [&](int i, const auto& visit) {
    const int x = i % width_, y = i / width_;
    for (const auto& direction : kDirections) {
      const int nx = x + direction[0], ny = y + direction[1];
      if (nx >= 0 && nx < width_ && ny >= 0 && ny < height_)
        visit(ny * width_ + nx);
    }
  };
  // The flood goes on from observed ground `checked`, just rechecked at i.
  const auto floodFrom = [&](int i, const Column& checked) {
    neighbours(i, [&](int child) {
      // A completed flood can stop before these columns. Newly observed
      // support now makes them reachable without re-trying already
      // evaluated unknown cells on every budget cycle.
      if (!columns_[child].evaluated) markPending(child);
      enqueue(child, i);
      // A drop judged before this floor beside it was observed answers
      // to it now (the columns of one flood are judged nearest first).
      auto& drop = columns_[child];
      if (checked.standing || drop.dirty || drop.parent < 0 ||
          drop.verdict != GroundVerdict::kRefusedDrop)
        return;
      const double from = columns_[drop.parent].ground_z;
      if (checked.ground_z <= from && !stepDown(from - checked.ground_z) &&
          !seenUnder(child, checked.ground_z - resolution_)) {
        if (refused(drop.verdict)) --refused_count_;
        drop.verdict = GroundVerdict::kUnknown;
        drop.measured = false;
        esdf_dirty_ = true;
      }
    });
  };
  try {
    enqueue(seed_, -1);
    for (int i = 0; i < static_cast<int>(columns_.size()); ++i) {
      planningCheckpoint();
      if (!columns_[i].dirty && columns_[i].observed)
        neighbours(i, [&](int child) { enqueue(child, i); });
    }
    while (!queue.empty()) {
      planningCheckpoint();
      const int i = std::get<2>(queue.top());
      queue.pop();
      Column checked = columns_[i];
      checked.evaluated = true;
      checked.parent = parents[i];
      const double reference = checked.parent < 0
          ? seed_ground_hint_
          : columns_[checked.parent].ground_z;
      const bool parent_standing =
          checked.parent >= 0 && columns_[checked.parent].standing;
      // The lowest floor observed beside it, under the one it is measured
      // from: read where no ground is found under it (below).
      double beside = std::numeric_limits<double>::infinity();
      neighbours(i, [&](int other) {
        const auto& column = columns_[other];
        if (!column.dirty && column.observed && !column.standing &&
            column.ground_z <= reference)
          beside = std::min(beside, column.ground_z);
      });
      // Withdrawn only with an ancestor, from the same floor as before:
      // measuring it again would read what its last measurement read.
      if (checked.measured && checked.parent == columns_[i].parent &&
          checked.reference == reference &&
          checked.parent_standing == parent_standing &&
          checked.seed_hint == seed_ground_hint_ &&
          (checked.observed || checked.beside == beside)) {
        if (checked.verdict == GroundVerdict::kPending)
          checked.verdict = GroundVerdict::kAdmitted;
        checked.dirty = false;
        replaceColumn(i, checked);
        if (checked.observed) floodFrom(i, checked);
        continue;
      }
      checked.measured = true;
      checked.reference = reference;
      checked.parent_standing = parent_standing;
      checked.seed_hint = seed_ground_hint_;
      checked.beside = beside;
      checked.standing = false;
      checked.dependency = dependency(i, reference);
      if (checked.parent >= 0)
        checked.dependency.extend(dependency(checked.parent, reference));
      const Eigen::Vector2d xy = center(i);
      // In a standing start's disk, a column with no ground observed under
      // the seed floor hint, and not looked into, rests on the robot's floor.
      const auto standingGround = [&] {
        if (!standing_ || !standing_->covers(xy)) return false;
        Eigen::Vector3d deeper;
        if (projection.groundBelow({xy.x(), xy.y(), seed_ground_hint_ + 1e-6},
                                   deeper))
          return false;  // observed ground, even a drop, is used as observed
        return map_.getVoxelStatus({xy.x(), xy.y(),
                                    seed_ground_hint_ - kGroundBridgeHoleDepth}) !=
               VoxelStatus::kFree;
      };
      Eigen::Vector3d sample(xy.x(), xy.y(), reference);
      VoxelStatus status;
      const double below = projection.projectSample(sample, status);
      if (status != VoxelStatus::kOccupied && !standingGround()) {
        checked.observed = false;
        checked.dirty = false;
        // Seen through from the body's height over the floor beside it to
        // 0.3 m under it, here and a cell further out: a drop, not ground
        // yet unseen. Unknown, it passed the footprint check, and a path
        // ended with the body's front over a 5 m pit (SubT, 2026-10-22).
        // Clear over the floor, and wider than a cell, as a lip is: cracks
        // under a wall's foot and between floor tiles were drops too.
        const auto seen_through = [&](const Eigen::Vector2d& at, double from_z) {
          const double to_z = reference + 0.9;
          return map_.getBoxStatus(
                     {at.x(), at.y(), (from_z + to_z) / 2},
                     {resolution_ - 1e-6, resolution_ - 1e-6, to_z - from_z},
                     true) == VoxelStatus::kFree;
        };
        // And, where floor is observed beside it within a step under the
        // one it was reached from, seen through to under that floor. A voxel
        // is free once one ray has crossed any part of it, so a floor voxel
        // no return has landed in yet, crossed over its floor by the rays of
        // returns beyond it, is free. Where that voxel lay under the one
        // holding the floor the column was reached from (uneven floor), the
        // column read as seen through under that floor, and stayed a drop
        // inside the lidar's blind cone with floor observed all round it at
        // its own level: one, with its 0.6 m margin, refused every path of a
        // robot standing 1.4 m from it for 180 s (SubT rubble, 2026-11-09).
        // A point in the voxel under the one that floor lies in.
        const double under = beside - resolution_;
        const bool lip = checked.parent >= 0 &&
            seen_through(xy, reference - 0.3) &&
            seen_through(2 * xy - center(checked.parent), reference - 0.3);
        if (lip && seen_through(xy, std::min(reference - 0.3, under)))
          checked.verdict = GroundVerdict::kRefusedDrop;
        // Not seen under that floor, a lip's column, or one kept a drop, is
        // taken to stand at it, ground yet unseen; unless that floor is a
        // step or more down from the one it was reached from, a ledge whose
        // lower floor is seen beside the column: that stays a drop, and
        // keeps a body its margin from the edge.
        else if (std::isfinite(under) && !seenUnder(i, under) &&
                 (checked.verdict == GroundVerdict::kRefusedDrop ||
                  (lip && !refused(checked.verdict))))
          checked.verdict = stepDown(reference - beside)
              ? GroundVerdict::kRefusedDrop : GroundVerdict::kUnknown;
        // Any other refusal is kept until a complete certification
        // replaces it.
        else if (!refused(checked.verdict))
          checked.verdict = GroundVerdict::kUnknown;
        planningCheckpoint();
        replaceColumn(i, checked);  // complete unknown; retry only after a change
        continue;
      }
      checked.standing = status != VoxelStatus::kOccupied;
      checked.ground_z = checked.standing ? seed_ground_hint_ : sample.z() - below;
      if (!checked.standing && checked.ground_z > reference + 1e-6) {
        // projectSample starts above the floor hint. Prefer nearer observed
        // support underneath a ceiling. If the hint is slightly below the
        // floor, also look from below the hit voxel, not only from the hint.
        Eigen::Vector3d lower;
        const auto nearer_support = [&](double from_z) {
          return projection.groundBelow({xy.x(), xy.y(), from_z}, lower) &&
                 std::abs(lower.z() - reference) < checked.ground_z - reference &&
                 // A ray starting inside a thick floor can hit a buried
                 // voxel. Only a surface top can be the lower support.
                 map_.getVoxelStatus(lower + Eigen::Vector3d(0, 0, resolution_)) !=
                     VoxelStatus::kOccupied;
        };
        if (nearer_support(reference + 1e-6) ||
            nearer_support(checked.ground_z - resolution_ - 1e-6))
          checked.ground_z = lower.z();
      }
      checked.dependency.extend(dependency(i, checked.ground_z));
      // Offset projection rays may find a rim beside an unseen hole. Only
      // the column's own observed support can certify it as traversable,
      // and ground is seen from above: the voxel over it is known free. A
      // tunnel ceiling, unseen rock over it, became the floor of a SubT ramp
      // 3 m over the real one, a step that refused the ramp (2026-10-22).
      // The standing start's blind band is not seen yet either way.
      Eigen::Vector3d support;
      const bool blind = standing_ && standing_->coversCell(xy, resolution_);
      if (!checked.standing &&
          (!projection.groundBelow({xy.x(), xy.y(), checked.ground_z + 1e-6}, support) ||
           std::abs(support.z() - checked.ground_z) > 1e-6 ||
           (!blind && map_.getVoxelStatus(support + Eigen::Vector3d(0, 0, resolution_)) !=
                          VoxelStatus::kFree))) {
        checked.standing = standingGround();
        if (!checked.standing) {
          checked.observed = false;
          checked.dirty = false;
          if (!refused(checked.verdict)) checked.verdict = GroundVerdict::kUnknown;
          planningCheckpoint();
          replaceColumn(i, checked);
          continue;
        }
        checked.ground_z = seed_ground_hint_;
        checked.dependency.extend(dependency(i, checked.ground_z));
      }
      checked.observed = true;
      const Eigen::Vector3d ground(xy.x(), xy.y(), checked.ground_z);
      // Standing-start support is ground evidence only at its own column:
      // a root at driving height over it (groundStepsAdmissible).
      const auto standingRoot = [&](const Eigen::Vector2d& at, double z) {
        return Eigen::Vector3d(at.x(), at.y(), z + planning_.max_ground_height);
      };
      GroundVerdict verdict = GroundVerdict::kAdmitted;
      if (checked.parent >= 0) {
        const Eigen::Vector2d parent_xy = center(checked.parent);
        const double offset = std::max(0.2, 2 * resolution_) - 1e-6;
        // Anchor both endpoint probes on the actual observed supports. A
        // ceiling must not replace the parent's lower floor in this check.
        const Eigen::Vector3d start(parent_xy.x(), parent_xy.y(), reference - offset);
        const Eigen::Vector3d end(xy.x(), xy.y(), checked.ground_z - offset);
        const bool parent_standing = columns_[checked.parent].standing;
        bool admissible = true;
        if (parent_standing && !checked.standing) {
          const auto root = standingRoot(parent_xy, reference);
          admissible = projection.groundStepsAdmissible(start, end, &root);
        } else if (checked.standing && !parent_standing) {
          const auto root = standingRoot(xy, checked.ground_z);
          admissible = projection.groundStepsAdmissible(end, start, &root);
        } else if (!checked.standing) {
          admissible = projection.groundStepsAdmissible(start, end);
        }  // two standing columns share the seed floor hint
        if (!admissible) verdict = GroundVerdict::kRefusedStepGrade;
      }
      const auto own_root = standingRoot(xy, checked.ground_z);
      const Eigen::Vector3d psize = robot_params_.getPlanningSize();
      const double band_top = std::max(
          psize.z(),
          planning_.max_ground_height + robot_params_.center_offset.z() +
              psize.z() / 2);
      const Eigen::Vector3d body_band(
          resolution_ - 1e-6, resolution_ - 1e-6,
          std::max(0.0, band_top - planning_.max_step_height));
      for (const auto& direction : kDirections) {
        // Two native cells retain the certified step-AND-grade denominator;
        // serialization and diagonal pose spacing never substitute for it.
        Eigen::Vector3d end = ground;
        end.head<2>() += 2 * resolution_ *
            Eigen::Vector2d(direction[0], direction[1]).normalized();
        // An obstacle that way, standing over a step, is refused on its own.
        // Its rise refused the floor 0.4 m round every wall and rock, which
        // the robot's footprint, kept off refused ground, paid again: a
        // 1.45 m gap beside SubT rubble read 0.6 m (2026-10-23).
        const Eigen::Vector3d band_centre(0, 0, planning_.max_step_height +
                                                    body_band.z() / 2);
        if (map_.getPathStatus(ground + band_centre, end + band_centre, body_band,
                               false) == VoxelStatus::kOccupied)
          continue;
        if (!projection.groundStepsAdmissible(
                ground, end, checked.standing ? &own_root : nullptr)) {
          verdict = GroundVerdict::kRefusedStepGrade;
          break;
        }
      }
      if (verdict == GroundVerdict::kAdmitted) {
        const Eigen::Vector3d size = robot_params_.getPlanningSize();
        // Terrain support may report its measured surface rather than the
        // occupied voxel center. Keep the old exclusion of that support
        // voxel; a lower measured height must not label the floor itself
        // as an overhang. Physical body certificates still check all voxels.
        double support_top = checked.ground_z + 0.5 * resolution_;
        if (!checked.standing) {
          Eigen::Vector3d support_voxel;
          if (map_.getRayStatus(
                  {xy.x(), xy.y(), checked.ground_z + 1e-6},
                  {xy.x(), xy.y(), checked.ground_z - resolution_},
                  false, support_voxel) == VoxelStatus::kOccupied)
            support_top = std::max(support_top,
                                    support_voxel.z() + 0.5 * resolution_);
        }
        const double floor_band =
            resolution_ <= 0.15 + 1e-9
                ? std::min(planning_.max_step_height, 1.5 * resolution_)
                : 0.5 * resolution_;
        const double low =
            std::max(support_top, checked.ground_z + floor_band) + 1e-6;
        const double high = checked.ground_z + std::max(size.z(),
            planning_.max_ground_height + robot_params_.center_offset.z() + size.z() / 2);
        // The costmap carries terrain per column; Nav2 applies its own
        // footprint. A whole horizontal chassis box here would mislabel
        // an ordinary ramp under its uphill end as an overhang.
        const double column_size = resolution_ - 1e-6;
        // In the standing start's disk the lidar cannot see the body band
        // near itself: unknown volume passes in a column wholly in the
        // disk, occupied still refuses.
        const bool blind_band =
            standing_ && standing_->coversCell(xy, resolution_);
        const VoxelStatus body = map_.getBoxStatus(
            {xy.x(), xy.y(), (low + high) / 2},
            {column_size, column_size, std::max(0.0, high - low)}, !blind_band);
        if (body == VoxelStatus::kOccupied) {
          verdict = GroundVerdict::kRefusedOverhang;
        } else if (body == VoxelStatus::kUnknown) {
          verdict = GroundVerdict::kUnknown;
        }
      }
      planningCheckpoint();
      if (verdict != GroundVerdict::kUnknown || !refused(checked.verdict))
        checked.verdict = verdict;
      checked.dirty = false;
      replaceColumn(i, checked);
      floodFrom(i, checked);
    }
    // No interrupted work remains: columns unreachable from observed
    // support are unknown, not a permanent backlog. Keep lethal refusals.
    for (auto& column : columns_) {
      planningCheckpoint();
      if (!column.dirty) continue;
      --pending_count_;
      column.dirty = false;
      column.observed = false;
      column.standing = false;
      column.evaluated = false;
      column.measured = false;
      if (!refused(column.verdict)) {
        if (column.verdict != GroundVerdict::kUnknown) esdf_dirty_ = true;
        column.verdict = GroundVerdict::kUnknown;
      }
    }
  } catch (const PlanningInterrupted&) {
    if (parent_cancelled && (*parent_cancelled)()) throw;
    // The unfinished column has never been published; its old refusal or
    // withdrawn admission remains until a complete certification fits.
  }
}

int GroundLayer::pendingCount() const {
  return pending_count_;
}
bool GroundLayer::pending(const Eigen::AlignedBox3d& region) const {
  if (pending_count_ == 0) return false;
  return anyColumnNear(region, [&](int i) {
    return columns_[i].dirty && boxReaches(region, columns_[i].dependency);
  });
}
std::optional<double> GroundLayer::observedGroundHeight(
    const Eigen::Vector2d& position) const {
  const int i = index(position);
  if (i < 0) return std::nullopt;
  const auto& column = columns_[i];
  if (column.dirty || !column.observed || column.standing ||
      column.verdict != GroundVerdict::kAdmitted) {
    // Driven ground is observed ground: the robot stood on it.
    const auto found = driven_.find(drivenKey(position));
    if (found != driven_.end() && column.verdict != GroundVerdict::kPending)
      return found->second;
    return std::nullopt;
  }
  return column.ground_z;
}
bool GroundLayer::bodySupported(int i, const BodyThere& there) const {
  const auto& column = columns_[i];
  // A void under where the body was is a pit opened since.
  if (column.verdict == GroundVerdict::kRefusedDrop && !column.observed) return false;
  if (!column.observed) return true;
  // The body rested on its tracks tilted `there.tilt`: ground under it lies
  // that slope off its floor at the column's offset, and no step lower.
  const double slope = (center(i) - there.centre).norm() * std::tan(there.tilt);
  const double step_tol = planning_.max_footprint_step > 0.0
      ? planning_.max_footprint_step : planning_.max_step_height;
  return column.ground_z >= there.floor - slope - step_tol;
}

bool GroundLayer::refusedUnder(const Eigen::Vector2d& at, double heading,
                               const Eigen::Vector2d& size, double drop_margin,
                               const StateVec* standing, RefusedColumn* why,
                               const BodyThere* there) const {
  if (refused_count_ == 0 || columns_.empty() || !at.allFinite() || !std::isfinite(heading))
    return false;
  const Eigen::Vector2d half = size / 2;
  const Eigen::Vector2d u_at(std::cos(heading), std::sin(heading));
  const Eigen::Vector2d v_at(-u_at.y(), u_at.x());
  const Eigen::Vector2d u_st = standing
      ? Eigen::Vector2d(std::cos((*standing)[3]), std::sin((*standing)[3]))
      : Eigen::Vector2d::Zero();
  const Eigen::Vector2d v_st(-u_st.y(), u_st.x());
  // Separating axes of column i's square and a footprint of half size
  // `half_here` centred at `centre`, with precomputed frame `(u, v)`: only a
  // true overlap counts, not a shared edge.
  const auto overlaps = [&](int i, const Eigen::Vector2d& centre,
                            const Eigen::Vector2d& u, const Eigen::Vector2d& v,
                            const Eigen::Vector2d& half_here) {
    const Eigen::Vector2d d = center(i) - centre;
    const double hx = half_here.x(), hy = half_here.y();
    const double half_res = resolution_ / 2;
    if (std::abs(d.x()) >= hx * std::abs(u.x()) + hy * std::abs(v.x()) + half_res - 1e-9)
      return false;
    if (std::abs(d.y()) >= hx * std::abs(u.y()) + hy * std::abs(v.y()) + half_res - 1e-9)
      return false;
    const double sq_uv = half_res * (std::abs(u.x()) + std::abs(u.y()));
    if (std::abs(d.dot(u)) >= hx + sq_uv - 1e-9) return false;
    if (std::abs(d.dot(v)) >= hy + sq_uv - 1e-9) return false;
    return true;
  };
  const double reach = half.norm() + drop_margin + resolution_;
  const auto cell = [&](double value, double origin, int count) {
    const int i = static_cast<int>(std::floor((value - origin) / resolution_));
    return std::clamp(i, 0, count - 1);
  };
  const int x0 = cell(at.x() - reach, origin_.x(), width_);
  const int x1 = cell(at.x() + reach, origin_.x(), width_);
  const int y0 = cell(at.y() - reach, origin_.y(), height_);
  const int y1 = cell(at.y() + reach, origin_.y(), height_);
  for (int y = y0; y <= y1; ++y) {
    for (int x = x0; x <= x1; ++x) {
      const int i = y * width_ + x;
      if (!refused(columns_[i].verdict) || (there && bodySupported(i, *there)))
        continue;
      // Under the body where it stands: refuses no footprint no nearer it.
      const bool under = standing && overlaps(i, standing->head<2>(), u_st, v_st, half);
      if (under &&
          (center(i) - at).norm() >= (center(i) - standing->head<2>()).norm() - 1e-9)
        continue;
      const Eigen::Vector2d half_here = columns_[i].verdict == GroundVerdict::kRefusedDrop
          ? Eigen::Vector2d(half.array() + drop_margin) : half;
      if (overlaps(i, at, u_at, v_at, half_here)) {
        if (why) {
          why->verdict = columns_[i].verdict;
          why->centre = center(i);
          why->ground_z = columns_[i].observed
              ? std::optional<double>(columns_[i].ground_z) : std::nullopt;
          why->margin = !overlaps(i, at, u_at, v_at, half);
          why->under_standing = under;
          why->swept = swept(center(i));
        }
        return true;
      }
    }
  }
  return false;
}

GroundVerdict GroundLayer::verdict(const Eigen::Vector2d& p) const {
  const int i = index(p);
  if (i < 0) return GroundVerdict::kUnknown;
  // Pending stays pending: that is unfinished work, not a terrain opinion.
  // Nor is unknown ground driven: a nose over a pit's lip marked the void
  // under it, and the next path went on over the lip (2026-10-21 trials).
  if (columns_[i].verdict != GroundVerdict::kPending &&
      columns_[i].verdict != GroundVerdict::kUnknown && driven(p))
    return GroundVerdict::kAdmitted;
  return columns_[i].verdict;
}
void GroundLayer::markDriven(const Eigen::Vector3d& at, double heading,
                             const Eigen::Vector2d& size) {
  if (!at.allFinite() || !std::isfinite(heading)) return;
  const Eigen::Vector2d u(std::cos(heading), std::sin(heading)), v(-u.y(), u.x());
  // Floor only round the centre: the nose's cells marked as floor let a path
  // run on 0.5-1 m over a pit's lip, and the robot backed in (2026-10-22).
  const auto mark = [&](const Eigen::Vector2d& half, const auto& at_cell) {
    for (double a = -half.x(); a <= half.x() + 1e-9; a += resolution_ / 2)
      for (double b = -half.y(); b <= half.y() + 1e-9; b += resolution_ / 2)
        at_cell(drivenKey(at.head<2>() + a * u + b * v));
  };
  mark(Eigen::Vector2d::Constant(resolution_), [&](const auto& key) {
    driven_[key] = at.z() - planning_.max_ground_height;
  });
  // For the follower's costmap: a cell wider than the footprint, every
  // column a footprint check here would touch, the ones it only clips.
  mark(size / 2 + Eigen::Vector2d::Constant(resolution_),
       [&](const auto& key) { swept_.insert(key); });
  // The cells where the physical body meets returns the map holds occupied
  // (the column over the body's height, the body's part of the cell, as the
  // body sweeps test cells): the map's error, the body stands there. Read
  // once per pose: unchanged odometry does no map work (and what turns
  // occupied under a body standing still is refused, not excused).
  const Eigen::Vector4d pose(at.x(), at.y(), at.z(), heading);
  if (pose == body_recorded_at_) return;
  body_recorded_at_ = pose;
  OrientedBox body;
  body.center = at + robot_params_.physicalOffsetForHeading(heading);
  body.heading = heading;
  body.size = robot_params_.physicalSize();
  const Eigen::Vector2d reach =
      Eigen::Vector2d::Constant(body.size.head<2>().norm() / 2 + resolution_);
  const auto first = drivenKey(body.center.head<2>() - reach);
  const auto last = drivenKey(body.center.head<2>() + reach);
  for (long x = first.first; x <= last.first; ++x)
    for (long y = first.second; y <= last.second; ++y) {
      const Eigen::Vector2d cell = resolution_ * Eigen::Vector2d(x + 0.5, y + 0.5);
      if (!cellMeetsBox(cell, resolution_, body, -1e-9)) continue;
      if (occupied_under_body_.count({x, y})) continue;
      if (map_.getStaticCellStatus({cell.x(), cell.y(), body.center.z()}, body.size.z(), false,
                                   false, cellFootprint(cell, resolution_, body)) ==
          VoxelStatus::kOccupied)
        occupied_under_body_.insert({x, y});
    }
}
bool GroundLayer::driven(const Eigen::Vector2d& p) const {
  return p.allFinite() && driven_.count(drivenKey(p)) != 0;
}
bool GroundLayer::swept(const Eigen::Vector2d& p) const {
  return p.allFinite() && swept_.count(drivenKey(p)) != 0;
}
bool GroundLayer::occupiedUnderBody(const Eigen::Vector2d& p) const {
  return p.allFinite() && occupied_under_body_.count(drivenKey(p)) != 0;
}
std::vector<int8_t> GroundLayer::occupancy() const {
  std::vector<int8_t> result;
  result.reserve(columns_.size());
  for (std::size_t i = 0; i < columns_.size(); ++i) {
    const auto& column = columns_[i];
    result.push_back(column.verdict != GroundVerdict::kPending &&
                     column.verdict != GroundVerdict::kRefusedDrop && swept(center(int(i))) ? 0 :
                     refused(column.verdict) ? 100 :
                     column.verdict == GroundVerdict::kAdmitted ? 0 : -1);
  }
  return result;
}
void GroundLayer::ensureEsdf() const {
  if (!esdf_dirty_ && esdf_.size() == columns_.size()) return;
  const int n = width_ * height_;
  if (n <= 0 || columns_.size() != static_cast<std::size_t>(n)) {
    esdf_.clear();
    esdf_dirty_ = false;
    return;
  }
  std::vector<std::uint8_t> occ(static_cast<std::size_t>(n), 0);
  const Eigen::Vector3d psize = robot_params_.getPlanningSize();
  const double band_low_off =
      std::max(planning_.max_step_height, 0.5 * resolution_) + 1e-4;
  const double band_high_off = std::max(
      psize.z(),
      planning_.max_ground_height + robot_params_.center_offset.z() +
          0.5 * psize.z());
  const double band_h = std::max(0.0, band_high_off - band_low_off);
  const double col_xy = std::max(1e-4, resolution_ - 1e-6);
  static constexpr int kCard[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
  for (int y = 0; y < height_; ++y) {
    for (int x = 0; x < width_; ++x) {
      const int i = y * width_ + x;
      const auto v = columns_[i].verdict;
      if (refused(v)) {
        occ[i] = 1;
        continue;
      }
      if (v != GroundVerdict::kUnknown || band_h <= 0.0) continue;
      // Also catch sheer walls bordering admitted ground whose columns stayed
      // unknown because no floor return fell below them.
      for (const auto& d : kCard) {
        const int nx = x + d[0], ny = y + d[1];
        if (nx < 0 || nx >= width_ || ny < 0 || ny >= height_) continue;
        const auto& nb = columns_[ny * width_ + nx];
        if (nb.verdict != GroundVerdict::kAdmitted || !nb.observed) continue;
        const Eigen::Vector2d xy = center(i);
        const double z_mid = nb.ground_z + 0.5 * (band_low_off + band_high_off);
        if (map_.getBoxStatus({xy.x(), xy.y(), z_mid},
                              {col_xy, col_xy, band_h}, false) ==
            VoxelStatus::kOccupied) {
          occ[i] = 1;
        }
        break;
      }
    }
  }
  computeSignedEdt2D(occ, width_, height_, resolution_, esdf_);
  esdf_dirty_ = false;
}
std::optional<DistanceGradient> GroundLayer::distanceAndGradient(
    const Eigen::Vector2d& position) const {
  if (width_ <= 0 || height_ <= 0 || columns_.empty()) return std::nullopt;
  std::lock_guard<std::mutex> lock(esdf_lock_.mutex);
  ensureEsdf();
  return sampleEsdf2D(esdf_, width_, height_, origin_, resolution_, position);
}
GroundLayer::ColumnState GroundLayer::columnState(int i) const {
  const auto& column = columns_.at(i);
  return {center(i), column.verdict, column.observed, column.standing,
          column.dirty, column.ground_z, column.parent};
}
bool GroundLayer::seenUnder(int i, double z) const {
  const Eigen::Vector2d xy = center(i);
  return map_.getVoxelStatus({xy.x(), xy.y(), z}) == VoxelStatus::kFree;
}
bool GroundLayer::stepDown(double height) const {
  // groundStepsAdmissible's limit over its two cells.
  return height > planning_.max_step_height + 1e-6 &&
         std::atan2(height, 2 * resolution_) > planning_.max_inclination;
}
}  // namespace mgg
