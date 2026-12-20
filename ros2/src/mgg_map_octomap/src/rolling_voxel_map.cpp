#include "mgg_map_octomap/rolling_voxel_map.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
#include <unordered_map>

#include "mgg_core/planning_cancellation.h"
#include "mgg_core/voxel_walk.h"
#include "mgg_map_octomap/scan_walk.h"

namespace mgg {
namespace {

double logit(double p) { return std::log(p / (1.0 - p)); }

// Occupancy integration defaults.
const float kLogHit = float(logit(0.7));
const float kLogMiss = float(logit(0.4));
const float kLogClampMin = float(logit(0.12));
const float kLogClampMax = float(logit(0.97));
const float kLogOccupied = float(logit(0.5));
constexpr double kMaxRange = 20.0;

/// Bounds every query's voxel enumeration, as NativeMolaGrid does.
constexpr std::uint64_t kMaxWork = 1u << 22;
/// Largest dense window, in voxels (64 Mi: 320 MB of state).
constexpr long double kMaxWindowVoxels = 1u << 26;
/// Changed voxels are reported as the bounding box of the changed voxels of
/// each 4x4x4 block: at most 0.8 m boxes at 0.2 m, and a bounded box count.
constexpr std::int64_t kChangeBlock = 4;
/// How far a ground robot climbs or descends before its window follows, so
/// odometry jitter of a voxel never scrolls it. Fixed, the window lost the
/// floor 2.6 m below a robot's start down both SubT ramps (2026-10-24).
constexpr double kGroundVerticalSlackM = 1.0;

/// Return bounds resolution: eighths of a voxel, 2.5 cm at 0.2 m.
constexpr int kReturnSteps = 8;
constexpr std::array<std::uint8_t, 8> kNoReturns{
    kReturnSteps, 0, kReturnSteps, 0, kReturnSteps, 0, kReturnSteps, 0};

std::array<std::uint8_t, 8> mergeReturns(const std::array<std::uint8_t, 8>& a,
                                         const std::array<std::uint8_t, 8>& b) {
  std::array<std::uint8_t, 8> m;
  for (int i = 0; i < 8; i += 2) {
    m[i] = std::min(a[i], b[i]);
    m[i + 1] = std::max(a[i + 1], b[i + 1]);
  }
  return m;
}

std::int64_t floorDiv(std::int64_t a, std::int64_t b) {
  return a >= 0 ? a / b : -((-a + b - 1) / b);
}

std::int64_t positiveMod(std::int64_t a, std::int64_t n) {
  const std::int64_t m = a % n;
  return m < 0 ? m + n : m;
}
}  // namespace

RollingVoxelMap::RollingVoxelMap(const RollingWindowParams& params)
    : resolution_(params.resolution), follow_vertical_(params.follow_vertical) {
  if (!std::isfinite(resolution_) || resolution_ <= 0.0)
    throw std::invalid_argument("RollingVoxelMap: resolution must be positive");
  long double voxels = 1;
  for (int axis = 0; axis < 3; ++axis) {
    const double size = params.window_size_m[axis];
    if (!std::isfinite(size) || size <= 0.0)
      throw std::invalid_argument(
          "RollingVoxelMap: window size must be positive");
    const double cells = std::max(1.0, std::round(size / resolution_));
    if (!std::isfinite(cells) || cells > double(kMaxWindowVoxels))
      throw std::invalid_argument("RollingVoxelMap: window too large");
    dims_[axis] = std::int64_t(cells);
    voxels *= cells;
  }
  if (voxels > kMaxWindowVoxels)
    throw std::invalid_argument("RollingVoxelMap: window too large");
  const auto count = std::size_t(voxels);
  log_odds_.assign(count, 0.0f);
  status_.assign(count, VoxelStatus::kUnknown);
  surface_max_z_.assign(count, -std::numeric_limits<double>::infinity());
  scan_surface_max_z_.assign(count, -std::numeric_limits<double>::infinity());
  return_xy_.assign(count, kNoReturns);
  scan_return_xy_.assign(count, kNoReturns);
  scan_mark_.assign(count, 0);
  scan_hit_by_.assign(count, 0);
}

// ------------------------------------------------------------ geometry

bool RollingVoxelMap::inWindow(std::int64_t x, std::int64_t y,
                               std::int64_t z) const {
  return placed_ && x >= origin_.x && x < origin_.x + dims_[0] &&
         y >= origin_.y && y < origin_.y + dims_[1] && z >= origin_.z &&
         z < origin_.z + dims_[2];
}

bool RollingVoxelMap::windowSlot(std::int64_t x, std::int64_t y, std::int64_t z,
                                 std::size_t& s) const {
  // inWindow and slot from one offset per axis: in the window exactly when
  // 0 <= offset < dims, one unsigned compare.
  const auto dx = std::uint64_t(x - origin_.x), dy = std::uint64_t(y - origin_.y),
             dz = std::uint64_t(z - origin_.z);
  if (!placed_ || dx >= std::uint64_t(dims_[0]) || dy >= std::uint64_t(dims_[1]) ||
      dz >= std::uint64_t(dims_[2]))
    return false;
  const auto wrap = [](std::int64_t index, std::int64_t count) {
    return index >= count ? index - count : index;
  };
  s = std::size_t((wrap(std::int64_t(dx) + ring_[0], dims_[0]) * dims_[1] +
                   wrap(std::int64_t(dy) + ring_[1], dims_[1])) *
                      dims_[2] +
                  wrap(std::int64_t(dz) + ring_[2], dims_[2]));
  return true;
}

namespace {
// Whether the ray origin + t * ray, 0 <= t <= 1, passes over `surface` in the
// voxel at `lo`: its lowest point there is above it, allowing a descending
// ray for ground falling 30 degrees along its run through the voxel.
bool passesOver(const Eigen::Vector3d& origin, const Eigen::Vector3d& ray,
                const Eigen::Vector3d& lo, double resolution, double surface) {
  double first = 0, last = 1;
  for (int axis = 0; axis < 3; ++axis) {
    if (std::abs(ray[axis]) < 1e-12) continue;
    double a = (lo[axis] - origin[axis]) / ray[axis];
    double b = (lo[axis] + resolution - origin[axis]) / ray[axis];
    if (a > b) std::swap(a, b);
    first = std::max(first, a);
    last = std::min(last, b);
  }
  const double run = std::max(0.0, last - first) * ray.head<2>().norm();
  const double fall = ray.z() < 0 ? run * std::tan(M_PI / 6) : 0.0;
  return origin.z() + std::min(first * ray.z(), last * ray.z()) > surface - fall;
}
}  // namespace

std::size_t RollingVoxelMap::slot(std::int64_t x, std::int64_t y,
                                  std::int64_t z) const {
  // A window voxel's offset from the min voxel plus that voxel's slot
  // coordinate spans less than two periods: one subtraction wraps it,
  // where a modulo per axis cost a division per voxel visited.
  const auto wrap = [](std::int64_t index, std::int64_t count) {
    return index >= count ? index - count : index;
  };
  return std::size_t((wrap(x - origin_.x + ring_[0], dims_[0]) * dims_[1] +
                      wrap(y - origin_.y + ring_[1], dims_[1])) *
                         dims_[2] +
                     wrap(z - origin_.z + ring_[2], dims_[2]));
}

void RollingVoxelMap::setOrigin(const VoxelKey& origin) {
  origin_ = origin;
  ring_ = {positiveMod(origin.x, dims_[0]), positiveMod(origin.y, dims_[1]),
           positiveMod(origin.z, dims_[2])};
}

VoxelStatus RollingVoxelMap::status(std::int64_t x, std::int64_t y,
                                    std::int64_t z) const {
  std::size_t s;
  return windowSlot(x, y, z, s) ? status_[s] : VoxelStatus::kUnknown;
}

Eigen::AlignedBox3d RollingVoxelMap::windowAt(const VoxelKey& origin) const {
  const Eigen::Vector3d lo{double(origin.x), double(origin.y),
                           double(origin.z)};
  const Eigen::Vector3d n{double(dims_[0]), double(dims_[1]), double(dims_[2])};
  return Eigen::AlignedBox3d(resolution_ * lo, resolution_ * (lo + n));
}

Eigen::AlignedBox3d RollingVoxelMap::window() const {
  return placed_ ? windowAt(origin_) : Eigen::AlignedBox3d();
}

bool RollingVoxelMap::cellOf(const Eigen::Vector3d& p, VoxelKey& key) const {
  if (!placed_ || !p.allFinite() || !window().contains(p)) return false;
  key = mgg::keyOf(p, resolution_);
  // The max faces belong to the last voxel; rounding may also land a point
  // on a face just outside. Both stay inside the closed window.
  key.x = std::int32_t(std::clamp<std::int64_t>(key.x, origin_.x,
                                                origin_.x + dims_[0] - 1));
  key.y = std::int32_t(std::clamp<std::int64_t>(key.y, origin_.y,
                                                origin_.y + dims_[1] - 1));
  key.z = std::int32_t(std::clamp<std::int64_t>(key.z, origin_.z,
                                                origin_.z + dims_[2] - 1));
  return true;
}

VoxelKey RollingVoxelMap::originFor(const Eigen::Vector3d& robot) const {
  const VoxelKey k = mgg::keyOf(robot, resolution_);
  auto start = [](std::int32_t center, std::int64_t n) {
    constexpr std::int64_t lo = std::numeric_limits<std::int32_t>::min();
    const std::int64_t hi = std::numeric_limits<std::int32_t>::max() - n;
    return std::int32_t(std::clamp<std::int64_t>(center - n / 2, lo, hi));
  };
  return {start(k.x, dims_[0]), start(k.y, dims_[1]), start(k.z, dims_[2])};
}

VoxelKey RollingVoxelMap::keyOf(const Eigen::Vector3d& p) const {
  return mgg::keyOf(p, resolution_);
}

Eigen::Vector3d RollingVoxelMap::centerOf(const VoxelKey& key) const {
  return mgg::centerOf(key, resolution_);
}

void RollingVoxelMap::clearCell(std::size_t s) {
  log_odds_[s] = 0.0f;
  status_[s] = VoxelStatus::kUnknown;
  surface_max_z_[s] = -std::numeric_limits<double>::infinity();
  return_xy_[s] = kNoReturns;
}

void RollingVoxelMap::clearAll() {
  std::fill(log_odds_.begin(), log_odds_.end(), 0.0f);
  std::fill(status_.begin(), status_.end(), VoxelStatus::kUnknown);
  std::fill(surface_max_z_.begin(), surface_max_z_.end(),
            -std::numeric_limits<double>::infinity());
  std::fill(return_xy_.begin(), return_xy_.end(), kNoReturns);
  peer_held_.clear();
}

// ------------------------------------------------------------ mutation

MapChange RollingVoxelMap::recenter(const Eigen::Vector3d& robot) {
  MapChange change;
  change.revision = revision_;
  if (!robot.allFinite()) return change;
  VoxelKey target = originFor(robot);
  if (!placed_) {
    setOrigin(target);
    placed_ = true;
    clearAll();
    ++revision_;
    change.boxes.push_back(window());
    change.revision = revision_;
    return change;
  }
  if (!follow_vertical_ &&
      std::abs(target.z - origin_.z) * resolution_ < kGroundVerticalSlackM)
    target.z = origin_.z;
  if (target == origin_) return change;

  const VoxelKey old = origin_;
  const Eigen::AlignedBox3d old_box = window();
  setOrigin(target);
  const Eigen::AlignedBox3d new_box = window();
  const std::array<std::int64_t, 3> old_lo{old.x, old.y, old.z};
  const std::array<std::int64_t, 3> new_lo{target.x, target.y, target.z};
  bool disjoint = false;
  for (int axis = 0; axis < 3; ++axis)
    if (std::abs(new_lo[axis] - old_lo[axis]) >= dims_[axis]) disjoint = true;
  if (disjoint) {
    clearAll();
    change.boxes = {old_box, new_box};
  } else {
    for (int axis = 0; axis < 3; ++axis) {
      const std::int64_t shift = new_lo[axis] - old_lo[axis];
      if (shift == 0) continue;
      // Along `axis`, the old window's part outside the new one is evicted
      // and the new window's part outside the old one enters.
      const std::int64_t evict_lo =
          shift > 0 ? old_lo[axis] : new_lo[axis] + dims_[axis];
      const std::int64_t evict_hi =
          shift > 0 ? new_lo[axis] : old_lo[axis] + dims_[axis];
      const std::int64_t enter_lo =
          shift > 0 ? old_lo[axis] + dims_[axis] : new_lo[axis];
      const std::int64_t enter_hi =
          shift > 0 ? new_lo[axis] + dims_[axis] : old_lo[axis];
      Eigen::AlignedBox3d evicted = old_box;
      evicted.min()[axis] = resolution_ * double(evict_lo);
      evicted.max()[axis] = resolution_ * double(evict_hi);
      Eigen::AlignedBox3d entering = new_box;
      entering.min()[axis] = resolution_ * double(enter_lo);
      entering.max()[axis] = resolution_ * double(enter_hi);
      change.boxes.push_back(evicted);
      change.boxes.push_back(entering);
      // The entering voxels reuse the evicted voxels' slots.
      std::array<std::int64_t, 3> lo = new_lo;
      std::array<std::int64_t, 3> hi{new_lo[0] + dims_[0], new_lo[1] + dims_[1],
                                     new_lo[2] + dims_[2]};
      lo[axis] = enter_lo;
      hi[axis] = enter_hi;
      for (auto x = lo[0]; x < hi[0]; ++x)
        for (auto y = lo[1]; y < hi[1]; ++y)
          for (auto z = lo[2]; z < hi[2]; ++z) clearCell(slot(x, y, z));
    }
  }
  ++revision_;
  change.revision = revision_;
  return change;
}

MapChange RollingVoxelMap::reset(const Eigen::Vector3d& robot) {
  clearAll();
  has_data_ = false;
  placed_ = robot.allFinite();
  if (placed_) setOrigin(originFor(robot));
  ++revision_;
  MapChange change;
  change.everything = true;
  change.revision = revision_;
  return change;
}

void RollingVoxelMap::resetMap() {
  clearAll();
  has_data_ = false;
  ++revision_;
}

MapChange RollingVoxelMap::insertScan(const std::vector<Eigen::Vector3d>& points,
                                      const Eigen::Vector3d& origin,
                                      const Eigen::Vector3d& robot,
                                      const std::vector<PeerBody>& peers) {
  MapChange change = recenter(robot);
  if (!placed_ || !origin.allFinite()) return change;
  enum : std::uint8_t { kUntouched = 0, kMissed = 1, kHit = 2 };
  enum : std::uint8_t { kByPeer = 1, kByOther = 2 };
  // The reported body a return lies in, if any.
  const auto bodyAt = [&](const Eigen::Vector3d& p) -> const PeerBody* {
    for (const auto& peer : peers)
      if (p.z() >= peer.bottom && (p.head<2>() - peer.at).norm() <= peer.radius) return &peer;
    return nullptr;
  };
  // `s` is the slot of in-window voxel (x, y, z).
  const auto mark = [&](std::size_t s, std::int64_t x, std::int64_t y, std::int64_t z,
                        std::uint8_t what,
                        double hit_z = -std::numeric_limits<double>::infinity()) {
    if (scan_mark_[s] == kUntouched) {
      scan_touched_.emplace_back(
          s, VoxelKey{std::int32_t(x), std::int32_t(y), std::int32_t(z)});
      scan_surface_max_z_[s] = -std::numeric_limits<double>::infinity();
      scan_return_xy_[s] = kNoReturns;
    }
    scan_mark_[s] = std::max(scan_mark_[s], what);
    if (what == kHit)
      scan_surface_max_z_[s] = std::max(scan_surface_max_z_[s], hit_z);
  };
  // Past the window by three voxels the way a ray runs, it never comes back
  // in: the walk visits within a voxel of its current one and the end's
  // within two, and moves monotonically along each axis. Its remaining
  // voxels, to the 20 m range, change nothing.
  const auto beyond = [](std::int64_t v, std::int64_t lo, std::int64_t n, double d) {
    return (d >= 0 && v >= lo + n + 2) || (d <= 0 && v <= lo - 3);
  };
  const ScanWalkStart start = scanWalkStart(origin, resolution_);
  for (const Eigen::Vector3d& point : points) {
    if (!point.allFinite()) continue;
    const Eigen::Vector3d ray = point - origin;
    const double length = ray.norm();
    if (!std::isfinite(length) || length <= 0.0) continue;
    const bool hit = length <= kMaxRange;
    const Eigen::Vector3d end = hit ? point : origin + ray * (kMaxRange / length);
    const Eigen::Vector3d direction = end - origin;  // as the walk takes it
    has_data_ = true;
    walkScanVoxels(start, end, resolution_, kMaxWork, [&](const VoxelIndex& v) {
      std::size_t s;
      if (!windowSlot(v.x, v.y, v.z, s))
        return !(beyond(v.x, origin_.x, dims_[0], direction.x()) ||
                 beyond(v.y, origin_.y, dims_[1], direction.y()) ||
                 beyond(v.z, origin_.z, dims_[2], direction.z()));
      // A voxel this scan has marked already is settled for it: the mark
      // only rises, and a hit wins.
      if (scan_mark_[s] != kUntouched) return true;
      // Voxels whose closed box holds the end belong to the return, not to
      // the free space the ray crossed.
      const Eigen::Vector3d lo =
          resolution_ * Eigen::Vector3d(double(v.x), double(v.y), double(v.z));
      if ((end.array() >= lo.array()).all() &&
          (end.array() <= (lo.array() + resolution_)).all())
        return true;
      // A ray passing over the highest return in an occupied voxel does not
      // contradict it. Rays grazing a floor cross its voxels above the
      // returns in them: the lidar's lowest beam meets a 16 degree ramp going
      // down at 6.5 degrees, the depth camera the floor 3 m off at 5, and
      // both erased the floor they ran over (SubT, 2026-10-23).
      if (status_[s] == VoxelStatus::kOccupied &&
          passesOver(origin, ray, lo, resolution_, surface_max_z_[s]))
        return true;
      mark(s, v.x, v.y, v.z, kMissed);
      return true;
    });
    // The return's voxel as point queries resolve it: a return on the
    // window's max face belongs to its last voxel.
    VoxelKey k;
    if (hit && cellOf(end, k)) {
      const std::size_t s = slot(k.x, k.y, k.z);
      mark(s, k.x, k.y, k.z, kHit, end.z());
      scan_hit_by_[s] |= bodyAt(end) ? kByPeer : kByOther;
      // Rounded outward, so the bounds never cut into a return.
      const double step = resolution_ / kReturnSteps;
      const auto bound = [&](double offset, bool up) {
        const double q = up ? std::ceil(offset / step) : std::floor(offset / step);
        return std::uint8_t(std::clamp(q, 0.0, double(kReturnSteps)));
      };
      const double dx = end.x() - resolution_ * double(k.x);
      const double dy = end.y() - resolution_ * double(k.y);
      const bool upper = end.z() >= resolution_ * (double(k.z) + 0.5);
      const std::uint8_t x0 = bound(dx, false), x1 = bound(dx, true),
                         y0 = bound(dy, false), y1 = bound(dy, true);
      auto& bounds = scan_return_xy_[s];
      bounds = mergeReturns(bounds, {x0, x1, y0, y1,
                                     upper ? x0 : kNoReturns[4], upper ? x1 : kNoReturns[5],
                                     upper ? y0 : kNoReturns[6], upper ? y1 : kNoReturns[7]});
    }
  }

  // Each touched voxel is updated once; a hit anywhere in the scan wins.
  using Block = std::array<std::int64_t, 3>;
  std::map<Block, Eigen::AlignedBox3d> changed;
  const auto note = [&](const VoxelKey& key) {
    const Eigen::Vector3d lo =
        resolution_ * Eigen::Vector3d(double(key.x), double(key.y), double(key.z));
    const Eigen::AlignedBox3d cell(lo, lo + Eigen::Vector3d::Constant(resolution_));
    const Block block{floorDiv(key.x, kChangeBlock), floorDiv(key.y, kChangeBlock),
                      floorDiv(key.z, kChangeBlock)};
    auto [it, inserted] = changed.emplace(block, cell);
    if (!inserted) it->second.extend(cell);
  };
  for (const auto& [s, key] : scan_touched_) {
    const std::uint8_t what = scan_mark_[s];
    scan_mark_[s] = kUntouched;
    const std::uint8_t by = scan_hit_by_[s];
    scan_hit_by_[s] = 0;
    float value = status_[s] == VoxelStatus::kUnknown ? 0.0f : log_odds_[s];
    value = std::clamp(value + (what == kHit ? kLogHit : kLogMiss),
                       kLogClampMin, kLogClampMax);
    // A current obstacle return must not be hidden by earlier free-space
    // confidence. Repeated hits accumulate; misses keep their hysteresis.
    if (what == kHit) value = std::max(value, kLogHit);
    log_odds_[s] = value;
    const VoxelStatus now =
        value >= kLogOccupied ? VoxelStatus::kOccupied : VoxelStatus::kFree;
    // Held for a body while a return inside a reported body is among those
    // that made it what it is (its height above all): a floor cell a body's
    // bumper raised too.
    const std::tuple<std::int32_t, std::int32_t, std::int32_t> held{key.x, key.y, key.z};
    if (now != VoxelStatus::kOccupied) {
      peer_held_.erase(held);
    } else if (by & kByPeer) {
      const Eigen::Vector2d centre =
          resolution_ * Eigen::Vector2d(double(key.x) + 0.5, double(key.y) + 0.5);
      const PeerBody* body = nullptr;
      for (const auto& peer : peers)
        if (!body || (centre - peer.at).norm() < (centre - body->at).norm()) body = &peer;
      if (body) peer_held_[held] = *body;
    }
    double surface = surface_max_z_[s];
    if (now != VoxelStatus::kOccupied)
      surface = -std::numeric_limits<double>::infinity();
    else if (what == kHit)
      surface = std::max(surface, scan_surface_max_z_[s]);
    ReturnBounds returns = return_xy_[s];
    if (now != VoxelStatus::kOccupied)
      returns = kNoReturns;
    else if (what == kHit)
      returns = mergeReturns(returns, scan_return_xy_[s]);
    const bool changed_surface =
        surface != surface_max_z_[s] || returns != return_xy_[s];
    surface_max_z_[s] = surface;
    return_xy_[s] = returns;
    if (now == status_[s] && !changed_surface) continue;
    status_[s] = now;
    note(key);
  }
  // A body no longer reported within its diameter of where it stood has
  // moved on: what it held is unknown again, for the next scans to see.
  for (auto it = peer_held_.begin(); it != peer_held_.end();) {
    const auto& [x, y, z] = it->first;
    const PeerBody& was = it->second;
    if (inWindow(x, y, z) &&
        std::any_of(peers.begin(), peers.end(), [&](const PeerBody& peer) {
          return (peer.at - was.at).norm() <= 2 * was.radius;
        })) {
      ++it;
      continue;
    }
    if (inWindow(x, y, z)) {
      const std::size_t s = slot(x, y, z);
      if (status_[s] == VoxelStatus::kOccupied) {
        clearCell(s);
        note(VoxelKey{x, y, z});
      }
    }
    it = peer_held_.erase(it);
  }
  scan_touched_.clear();
  if (!changed.empty()) {
    ++revision_;
    for (const auto& entry : changed) change.boxes.push_back(entry.second);
  }
  change.revision = revision_;
  return change;
}

// ------------------------------------------------------------ queries

template <class F>
bool RollingVoxelMap::walk(const Eigen::Vector3d& a, const Eigen::Vector3d& b,
                           F visit) const {
  std::size_t visited = 0;
  return walkVoxels(a, b, resolution_, kMaxWork, [&](const VoxelIndex& v) {
    if ((visited++ & 63u) == 0) planningCheckpoint();
    return visit(v);
  });
}

bool RollingVoxelMap::getAxisAlignedXYCellCenter(const Eigen::Vector2d& p,
                                                 Eigen::Vector2d& c) const {
  VoxelIndex v;
  if (!voxelIndexOf({p.x(), p.y(), 0.0}, resolution_, v)) return false;
  c = resolution_ *
      (Eigen::Vector2d(double(v.x), double(v.y)) + Eigen::Vector2d::Constant(.5));
  return c.allFinite();
}

VoxelStatus RollingVoxelMap::getVoxelStatus(const Eigen::Vector3d& p) const {
  VoxelKey k;
  return cellOf(p, k) ? status_[slot(k.x, k.y, k.z)] : VoxelStatus::kUnknown;
}

VoxelStatus RollingVoxelMap::getRayStatus(const Eigen::Vector3d& a,
                                          const Eigen::Vector3d& b,
                                          bool stop_at_unknown) const {
  Eigen::Vector3d end;
  return getRayStatus(a, b, stop_at_unknown, end);
}

VoxelStatus RollingVoxelMap::getRayStatus(const Eigen::Vector3d& a,
                                          const Eigen::Vector3d& b,
                                          bool stop_at_unknown,
                                          Eigen::Vector3d& end) const {
  VoxelStatus out = VoxelStatus::kFree;
  end = b;
  if (!walk(a, b, [&](const VoxelIndex& v) {
        const VoxelStatus s = status(v.x, v.y, v.z);
        if (s == VoxelStatus::kOccupied ||
            (stop_at_unknown && s == VoxelStatus::kUnknown)) {
          out = s;
          end = resolution_ * (Eigen::Vector3d(double(v.x), double(v.y),
                                               double(v.z)) +
                               Eigen::Vector3d::Constant(.5));
          return false;
        }
        return true;
      })) {
    end = a;
    return VoxelStatus::kUnknown;
  }
  return out;
}

VoxelStatus RollingVoxelMap::getGroundRayStatus(
    const Eigen::Vector3d& a, const Eigen::Vector3d& b,
    bool stop_at_unknown, Eigen::Vector3d& end) const {
  const VoxelStatus result = getRayStatus(a, b, stop_at_unknown, end);
  VoxelKey key;
  if (result == VoxelStatus::kOccupied && cellOf(end, key)) {
    const double surface = surface_max_z_[slot(key.x, key.y, key.z)];
    if (std::isfinite(surface)) end.z() = surface;
  }
  return result;
}

VoxelStatus RollingVoxelMap::box(const Eigen::Vector3d& c,
                                 const Eigen::Vector3d& s,
                                 bool stop_at_unknown,
                                 const Eigen::AlignedBox2d* footprint) const {
  if (!c.allFinite() || !s.allFinite() || (s.array() < 0).any())
    return VoxelStatus::kUnknown;
  VoxelIndex first, last;
  if (!voxelIndexOf(c - s * .5 - Eigen::Vector3d::Constant(1e-12), resolution_,
                    first) ||
      !voxelIndexOf(c + s * .5 + Eigen::Vector3d::Constant(1e-12), resolution_,
                    last))
    return VoxelStatus::kUnknown;
  const long double work = static_cast<long double>(last.x - first.x + 1) *
                           static_cast<long double>(last.y - first.y + 1) *
                           static_cast<long double>(last.z - first.z + 1);
  if (work > kMaxWork) return VoxelStatus::kUnknown;
  bool saw_unknown = false;
  const double bottom = c.z() - s.z() / 2;
  // Whether a voxel's returns meet the footprint, closed; without returns,
  // the whole voxel does.
  const double step = resolution_ / kReturnSteps;
  const auto returns_meet = [&](std::int64_t x, std::int64_t y,
                                std::int64_t z) {
    // A body starting above the voxel's middle meets only its upper returns.
    const bool upper = bottom >= resolution_ * (double(z) + 0.5);
    const std::uint8_t* r = return_xy_[slot(x, y, z)].data() + (upper ? 4 : 0);
    if (r[0] > r[1] || r[2] > r[3]) return true;
    // A step wider each side: a surface seen by a few rays reaches past
    // them; a body grazed a fresh obstacle's corner by 5 mm without it.
    const double x0 = resolution_ * double(x), y0 = resolution_ * double(y);
    return x0 + step * (r[0] - 1) <= footprint->max().x() &&
           x0 + step * (r[1] + 1) >= footprint->min().x() &&
           y0 + step * (r[2] - 1) <= footprint->max().y() &&
           y0 + step * (r[3] + 1) >= footprint->min().y();
  };
  for (auto x = first.x; x <= last.x; ++x)
    for (auto y = first.y; y <= last.y; ++y) {
      planningCheckpoint();
      for (auto z = first.z; z <= last.z; ++z) {
        const VoxelStatus st = status(x, y, z);
        // Solid only up to the highest return in it: a level body over a
        // 16 degree ramp's floor voxels clips their tops, not the ramp.
        if (st == VoxelStatus::kOccupied) {
          const double surface = surface_max_z_[slot(x, y, z)];
          if (std::isfinite(surface) && surface < bottom) continue;
          if (footprint && !returns_meet(x, y, z)) continue;
          return st;
        }
        if (st == VoxelStatus::kUnknown) saw_unknown = true;
      }
    }
  return stop_at_unknown && saw_unknown ? VoxelStatus::kUnknown
                                        : VoxelStatus::kFree;
}

VoxelStatus RollingVoxelMap::getBoxStatus(const Eigen::Vector3d& c,
                                          const Eigen::Vector3d& s,
                                          bool stop_at_unknown) const {
  return box(c, s, stop_at_unknown);
}

VoxelStatus RollingVoxelMap::getStaticCellStatus(
    const Eigen::Vector3d& c, double height, bool stop_at_unknown, bool strict,
    const Eigen::AlignedBox2d& footprint) const {
  return box(c, Eigen::Vector3d(0.0, 0.0, height), stop_at_unknown || strict,
             &footprint);
}

VoxelStatus RollingVoxelMap::getPathStatus(const Eigen::Vector3d& a,
                                           const Eigen::Vector3d& b,
                                           const Eigen::Vector3d& s,
                                           bool stop_at_unknown) const {
  if (!a.allFinite() || !b.allFinite() || !s.allFinite() ||
      (s.array() < 0).any())
    return VoxelStatus::kUnknown;
  const double n_d = std::max(1.0, std::ceil((b - a).norm() / resolution_));
  if (!std::isfinite(n_d) || n_d > double(kMaxWork))
    return VoxelStatus::kUnknown;
  const Eigen::Vector3d step = (b - a) / n_d;
  const Eigen::Vector3d swept = s + step.cwiseAbs();
  long double cells = 1;
  for (int axis = 0; axis < 3; ++axis)
    cells *= std::ceil(swept[axis] / resolution_) + 3.0;
  if (cells * n_d > kMaxWork) return VoxelStatus::kUnknown;
  for (std::uint64_t i = 0; i < std::uint64_t(n_d); ++i) {
    const VoxelStatus st =
        box(a + (double(i) + .5) * step, swept, stop_at_unknown);
    if (st != VoxelStatus::kFree) return st;
  }
  return VoxelStatus::kFree;
}

void RollingVoxelMap::getScanStatus(
    const Eigen::Vector3d& p, const std::vector<Eigen::Vector3d>& ends,
    GainCounts& g, std::vector<std::pair<Eigen::Vector3d, VoxelStatus>>& log,
    const SensorModel&) {
  g = {};
  for (const auto& e : ends) {
    planningCheckpoint();
    ++g.rays_cast;
    const bool valid = walk(p, e, [&](const VoxelIndex& v) {
      ++g.voxel_visits;
      const VoxelStatus s = status(v.x, v.y, v.z);
      log.emplace_back(resolution_ * (Eigen::Vector3d(double(v.x), double(v.y),
                                                      double(v.z)) +
                                      Eigen::Vector3d::Constant(.5)),
                       s);
      if (s == VoxelStatus::kOccupied) {
        ++g.occupied;
        return false;
      }
      if (s == VoxelStatus::kUnknown)
        ++g.unknown;
      else
        ++g.free;
      return true;
    });
    if (!valid) {
      ++g.unknown;
      log.emplace_back(p, VoxelStatus::kUnknown);
    }
  }
}

void RollingVoxelMap::getScanStatusIterative(
    const Eigen::Vector3d& p, const std::vector<Eigen::Vector3d>& ends,
    GainCounts& g, std::vector<std::pair<Eigen::Vector3d, VoxelStatus>>& log,
    const SensorModel&) {
  g = {};
  // A voxel's status is counted on its first visit; a later ray only needs
  // to know whether it passes.
  std::unordered_map<VoxelKey, bool, VoxelKeyHash> passes;
  for (const auto& e : ends) {
    planningCheckpoint();
    ++g.rays_cast;
    const bool valid = walk(p, e, [&](const VoxelIndex& v) {
      ++g.voxel_visits;
      const VoxelKey key{std::int32_t(v.x), std::int32_t(v.y),
                         std::int32_t(v.z)};
      const auto found = passes.find(key);
      if (found != passes.end()) return found->second;
      const VoxelStatus s = status(v.x, v.y, v.z);
      passes.emplace(key, s != VoxelStatus::kOccupied);
      log.emplace_back(centerOf(key), s);
      if (s == VoxelStatus::kOccupied)
        ++g.occupied;
      else if (s == VoxelStatus::kUnknown)
        ++g.unknown;
      else
        ++g.free;
      return s != VoxelStatus::kOccupied;
    });
    if (!valid) {
      ++g.unknown;
      log.emplace_back(p, VoxelStatus::kUnknown);
    }
  }
}

void RollingVoxelMap::extractLocalMap(const Eigen::Vector3d& c,
                                      const Eigen::Vector3d& s,
                                      std::vector<Eigen::Vector3d>& occupied,
                                      std::vector<Eigen::Vector3d>& free) {
  occupied.clear();
  free.clear();
  if (!placed_ || !c.allFinite() || !s.allFinite() || (s.array() < 0).any())
    return;
  VoxelIndex first, last;
  if (!voxelIndexOf(c - s * .5, resolution_, first) ||
      !voxelIndexOf(c + s * .5, resolution_, last))
    return;
  const auto x0 = std::max<std::int64_t>(first.x, origin_.x);
  const auto x1 = std::min<std::int64_t>(last.x, origin_.x + dims_[0] - 1);
  const auto y0 = std::max<std::int64_t>(first.y, origin_.y);
  const auto y1 = std::min<std::int64_t>(last.y, origin_.y + dims_[1] - 1);
  const auto z0 = std::max<std::int64_t>(first.z, origin_.z);
  const auto z1 = std::min<std::int64_t>(last.z, origin_.z + dims_[2] - 1);
  for (auto x = x0; x <= x1; ++x)
    for (auto y = y0; y <= y1; ++y)
      for (auto z = z0; z <= z1; ++z) {
        const VoxelStatus st = status_[slot(x, y, z)];
        if (st == VoxelStatus::kUnknown) continue;
        const Eigen::Vector3d p =
            resolution_ * (Eigen::Vector3d(double(x), double(y), double(z)) +
                           Eigen::Vector3d::Constant(.5));
        if (((p - c).array().abs() > s.array() * .5).any()) continue;
        (st == VoxelStatus::kOccupied ? occupied : free).push_back(p);
      }
}

void RollingVoxelMap::extractLocalMapAlongAxis(
    const Eigen::Vector3d& c, const Eigen::Vector3d& axis,
    const Eigen::Vector3d& s, std::vector<Eigen::Vector3d>& occupied,
    std::vector<Eigen::Vector3d>& free) {
  const double radius = s.norm();
  extractLocalMap(c, Eigen::Vector3d::Constant(radius), occupied, free);
  const Eigen::Vector3d direction =
      axis.norm() > 1e-9 ? axis.normalized() : Eigen::Vector3d::UnitX();
  // The minimal rotation taking x onto `direction`, in closed form; opposite
  // to x, the half turn about z. (Quaterniond::FromTwoVectors gives the same
  // rotation but trips -Wmaybe-uninitialized in its SVD branch.)
  const double cos_angle = direction.x();
  const Eigen::Matrix3d frame =
      cos_angle > -1.0 + 1e-9
          ? Eigen::Quaterniond(1.0 + cos_angle, 0.0, -direction.z(),
                               direction.y())
                .normalized()
                .toRotationMatrix()
          : Eigen::Matrix3d(Eigen::AngleAxisd(M_PI, Eigen::Vector3d::UnitZ()));
  const auto outside = [&](const Eigen::Vector3d& p) {
    return ((frame.transpose() * (p - c)).array().abs() > s.array() * .5).any();
  };
  occupied.erase(std::remove_if(occupied.begin(), occupied.end(), outside),
                 occupied.end());
  free.erase(std::remove_if(free.begin(), free.end(), outside), free.end());
}

void RollingVoxelMap::getLocalPointcloud(const Eigen::Vector3d& c, double range,
                                         double,
                                         std::vector<Eigen::Vector3d>& points,
                                         bool include_unknown_voxels) {
  points.clear();
  if (!c.allFinite() || !std::isfinite(range) || range < 0) return;
  std::vector<Eigen::Vector3d> occupied, free;
  extractLocalMap(c, Eigen::Vector3d::Constant(2.0 * range), occupied, free);
  for (const auto& p : occupied)
    if ((p - c).norm() <= range) points.push_back(p);
  if (!include_unknown_voxels) return;
  for (const auto& p : free)
    if ((p - c).norm() <= range) points.push_back(p);
}

void RollingVoxelMap::getFreeSpacePointCloud(
    const std::vector<Eigen::Vector3d>& ends, const StateVec& state,
    std::vector<Eigen::Vector3d>& points) {
  points.clear();
  const Eigen::Vector3d origin = state.head<3>();
  for (const auto& e : ends) {
    planningCheckpoint();
    walk(origin, e, [&](const VoxelIndex& v) {
      const VoxelStatus st = status(v.x, v.y, v.z);
      if (st == VoxelStatus::kFree)
        points.push_back(resolution_ * (Eigen::Vector3d(double(v.x), double(v.y),
                                                        double(v.z)) +
                                        Eigen::Vector3d::Constant(.5)));
      return st != VoxelStatus::kOccupied;
    });
  }
}

void RollingVoxelMap::ensureEsdf() const {
  if (esdf_valid_ && esdf_revision_ == revision_) return;
  const std::int64_t nx = dims_[0], ny = dims_[1], nz = dims_[2];
  const std::size_t total = static_cast<std::size_t>(nx * ny * nz);
  std::vector<std::uint8_t> occ(total, 0);
  const auto wrap = [](std::int64_t idx, std::int64_t count) {
    return idx >= count ? idx - count : idx;
  };
  std::size_t dst = 0;
  for (std::int64_t dx = 0; dx < nx; ++dx) {
    const std::int64_t sx = wrap(dx + ring_[0], nx) * ny;
    for (std::int64_t dy = 0; dy < ny; ++dy) {
      const std::size_t sxy =
          static_cast<std::size_t>((sx + wrap(dy + ring_[1], ny)) * nz);
      for (std::int64_t dz = 0; dz < nz; ++dz) {
        const std::size_t s = sxy + static_cast<std::size_t>(wrap(dz + ring_[2], nz));
        occ[dst++] = status_[s] == VoxelStatus::kOccupied ? 1 : 0;
      }
    }
  }
  computeSignedEdt3D(occ, static_cast<int>(nx), static_cast<int>(ny),
                     static_cast<int>(nz), resolution_, esdf_);
  esdf_revision_ = revision_;
  esdf_valid_ = true;
}

std::optional<DistanceGradient> RollingVoxelMap::distanceAndGradient(
    const Eigen::Vector3d& position) const {
  if (!placed_ || !has_data_ || !position.allFinite()) return std::nullopt;
  std::lock_guard<std::mutex> lock(esdf_lock_.mutex);
  ensureEsdf();
  return sampleEsdf3D(esdf_, static_cast<int>(dims_[0]),
                      static_cast<int>(dims_[1]), static_cast<int>(dims_[2]),
                      window().min(), resolution_, position);
}

}  // namespace mgg
