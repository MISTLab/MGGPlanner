#include "mgg_map_octomap/drone_frontiers.h"

#include <algorithm>
#include <cmath>
#include <optional>
#include <utility>

namespace mgg {
namespace {

/// Queued work is merged into aligned chunks of this many voxels per axis,
/// so overlapping grown boxes are reclassified once and `expired()` is
/// checked at least every 512 voxels.
constexpr int kChunk = 8;
/// Slack when converting box faces to voxel keys: faces computed from keys
/// may be off by rounding.
constexpr double kFaceTolerance = 1e-6;
/// Keys stay well inside int range, so growing and chunking cannot overflow.
constexpr double kKeyLimit = double(1 << 30);

constexpr int kFaces[6][3] = {{1, 0, 0},  {-1, 0, 0}, {0, 1, 0},
                              {0, -1, 0}, {0, 0, 1},  {0, 0, -1}};

int floorDiv(int a, int b) { return a >= 0 ? a / b : -((-a + b - 1) / b); }

int keyBelow(double scaled) {
  return int(std::clamp(std::floor(scaled), -kKeyLimit, kKeyLimit));
}

bool lexLess(const VoxelKey& a, const VoxelKey& b) {
  if (a.x != b.x) return a.x < b.x;
  if (a.y != b.y) return a.y < b.y;
  return a.z < b.z;
}

int axisOf(const VoxelKey& k, int axis) {
  return axis == 0 ? k.x : axis == 1 ? k.y : k.z;
}

VoxelKey toKey(const Eigen::Vector3i& v) { return {v.x(), v.y(), v.z()}; }

Eigen::AlignedBox3d cellsBox(const Eigen::Vector3i& lo,
                             const Eigen::Vector3i& hi, double resolution) {
  return Eigen::AlignedBox3d(resolution * lo.cast<double>(),
                             resolution * (hi.cast<double>() +
                                           Eigen::Vector3d::Ones()));
}

bool isFrontier(const MapInterface& map, const VoxelKey& k, double resolution) {
  const auto status = [&](int x, int y, int z) {
    return map.getVoxelStatus(centerOf(VoxelKey{x, y, z}, resolution));
  };
  if (status(k.x, k.y, k.z) != VoxelStatus::kFree) return false;
  for (const auto& f : kFaces)
    if (status(k.x + f[0], k.y + f[1], k.z + f[2]) == VoxelStatus::kUnknown)
      return true;
  return false;
}

}  // namespace

Eigen::Vector3i droneVoxelKey(const MapInterface& map,
                              const Eigen::Vector3d& p) {
  const VoxelKey k = keyOf(p, map.getResolution());
  return Eigen::Vector3i(k.x, k.y, k.z);
}

DroneFrontiers::DroneFrontiers(int min_cluster_voxels, double max_extent_m)
    : min_cluster_voxels_(std::max(1, min_cluster_voxels)),
      max_extent_m_(max_extent_m) {}

void DroneFrontiers::enqueue(const MapInterface& map,
                             const Eigen::AlignedBox3d& box) {
  if (box.isEmpty() || !box.min().allFinite() || !box.max().allFinite())
    return;
  const double res = map.getResolution();
  Eigen::Vector3i lo, hi;
  for (int a = 0; a < 3; ++a) {
    lo[a] = keyBelow(box.min()[a] / res + kFaceTolerance);
    hi[a] = std::max(lo[a], keyBelow(box.max()[a] / res - kFaceTolerance));
  }
  // The one-voxel halo: a voxel across a face of the box may have lost or
  // gained its only unknown neighbour.
  lo.array() -= 1;
  hi.array() += 1;
  Eigen::Vector3i c_lo, c_hi;
  for (int a = 0; a < 3; ++a) {
    c_lo[a] = floorDiv(lo[a], kChunk);
    c_hi[a] = floorDiv(hi[a], kChunk);
  }
  for (int cx = c_lo.x(); cx <= c_hi.x(); ++cx)
    for (int cy = c_lo.y(); cy <= c_hi.y(); ++cy)
      for (int cz = c_lo.z(); cz <= c_hi.z(); ++cz) {
        const Eigen::Vector3i chunk(cx, cy, cz);
        const Eigen::Vector3i part_lo = lo.cwiseMax(chunk * kChunk);
        const Eigen::Vector3i part_hi =
            hi.cwiseMin(chunk * kChunk + Eigen::Vector3i::Constant(kChunk - 1));
        auto [it, inserted] =
            queue_.emplace(toKey(chunk), KeyBox{part_lo, part_hi});
        if (!inserted) {
          it->second.lo = it->second.lo.cwiseMin(part_lo);
          it->second.hi = it->second.hi.cwiseMax(part_hi);
        }
      }
}

void DroneFrontiers::split(std::vector<VoxelKey> voxels, double resolution,
                           std::vector<DroneCluster>& out) {
  VoxelKey mn = voxels.front(), mx = voxels.front();
  for (const VoxelKey& k : voxels) {
    mn = {std::min(mn.x, k.x), std::min(mn.y, k.y), std::min(mn.z, k.z)};
    mx = {std::max(mx.x, k.x), std::max(mx.y, k.y), std::max(mx.z, k.z)};
  }
  int axis = 0;
  for (int a = 1; a < 3; ++a)
    if (axisOf(mx, a) - axisOf(mn, a) > axisOf(mx, axis) - axisOf(mn, axis))
      axis = a;
  const int span = axisOf(mx, axis) - axisOf(mn, axis) + 1;
  if (span * resolution <= max_extent_m_ + 1e-9) {
    if (int(voxels.size()) < min_cluster_voxels_) return;
    std::sort(voxels.begin(), voxels.end(), lexLess);
    DroneCluster cluster;
    cluster.voxels.reserve(voxels.size());
    for (const VoxelKey& k : voxels) cluster.voxels.emplace_back(k.x, k.y, k.z);
    cluster.bounds = cellsBox(Eigen::Vector3i(mn.x, mn.y, mn.z),
                              Eigen::Vector3i(mx.x, mx.y, mx.z), resolution);
    out.push_back(std::move(cluster));
    return;
  }
  // Split at the median coordinate of the longest axis; when the median is
  // the minimum, the minimum's layer goes left so both halves are non-empty.
  std::vector<int> coords;
  coords.reserve(voxels.size());
  for (const VoxelKey& k : voxels) coords.push_back(axisOf(k, axis));
  std::nth_element(coords.begin(), coords.begin() + coords.size() / 2,
                   coords.end());
  int median = coords[coords.size() / 2];
  if (median == axisOf(mn, axis)) ++median;
  std::vector<VoxelKey> left, right;
  for (const VoxelKey& k : voxels)
    (axisOf(k, axis) < median ? left : right).push_back(k);
  voxels.clear();
  voxels.shrink_to_fit();
  split(std::move(left), resolution, out);
  split(std::move(right), resolution, out);
}

void DroneFrontiers::regrow(const std::vector<VoxelKey>& added,
                            const std::vector<uint64_t>& removed_from) {
  std::vector<uint64_t> affected = removed_from;
  for (const VoxelKey& k : added)
    for (int dx = -1; dx <= 1; ++dx)
      for (int dy = -1; dy <= 1; ++dy)
        for (int dz = -1; dz <= 1; ++dz) {
          const auto it = frontier_.find({k.x + dx, k.y + dy, k.z + dz});
          if (it != frontier_.end() && it->second != 0)
            affected.push_back(it->second);
        }
  std::sort(affected.begin(), affected.end());
  affected.erase(std::unique(affected.begin(), affected.end()), affected.end());

  // Seeds: the added voxels and what remains of every affected component.
  std::vector<VoxelKey> seeds = added;
  std::vector<DroneCluster> previous;
  for (const uint64_t id : affected) {
    const auto found = components_.find(id);
    if (found == components_.end()) continue;
    for (const VoxelKey& k : found->second.voxels) {
      const auto it = frontier_.find(k);
      if (it == frontier_.end() || it->second != id) continue;
      it->second = 0;
      seeds.push_back(k);
    }
    for (DroneCluster& c : found->second.clusters)
      previous.push_back(std::move(c));
    components_.erase(found);
  }
  if (seeds.empty()) return;
  std::sort(seeds.begin(), seeds.end(), lexLess);

  for (const VoxelKey& seed : seeds) {
    const auto start = frontier_.find(seed);
    if (start == frontier_.end() || start->second != 0) continue;
    const uint64_t id = next_component_++;
    Component component;
    start->second = id;
    component.voxels.push_back(seed);
    for (std::size_t i = 0; i < component.voxels.size(); ++i) {
      const VoxelKey k = component.voxels[i];
      for (int dx = -1; dx <= 1; ++dx)
        for (int dy = -1; dy <= 1; ++dy)
          for (int dz = -1; dz <= 1; ++dz) {
            const auto it = frontier_.find({k.x + dx, k.y + dy, k.z + dz});
            if (it == frontier_.end() || it->second != 0) continue;
            it->second = id;
            component.voxels.push_back(it->first);
          }
    }
    split(component.voxels, resolution_, component.clusters);
    for (DroneCluster& c : component.clusters) {
      const auto same = std::find_if(
          previous.begin(), previous.end(), [&](const DroneCluster& old) {
            return old.id != 0 && old.voxels.size() == c.voxels.size() &&
                   old.voxels == c.voxels;
          });
      if (same != previous.end()) {
        c.id = same->id;
        same->id = 0;
      } else {
        c.id = next_cluster_id_++;
      }
    }
    components_.emplace(id, std::move(component));
  }
}

FrontierUpdate DroneFrontiers::update(const MapInterface& map,
                                      const MapChange& change,
                                      double /*now_s*/,
                                      std::function<bool()> expired) {
  const double res = map.getResolution();
  const std::optional<Eigen::AlignedBox3d> window = map.windowBounds();
  if (change.everything || res != resolution_) {
    // Every voxel may have changed: start over from the window, if any.
    frontier_.clear();
    components_.clear();
    queue_.clear();
    resolution_ = res;
    if (window) enqueue(map, *window);
  }
  if (!change.everything)
    for (const Eigen::AlignedBox3d& box : change.boxes) enqueue(map, box);
  map_revision_ = std::max(map_revision_, change.revision);

  // Nearest to the vehicle first: the rolling window is centred on it.
  std::vector<std::pair<VoxelKey, KeyBox>> work(queue_.begin(), queue_.end());
  const bool has_vehicle = window && !window->isEmpty();
  const Eigen::Vector3d vehicle =
      has_vehicle ? Eigen::Vector3d(window->center()) : Eigen::Vector3d::Zero();
  std::vector<std::pair<double, std::size_t>> order;
  order.reserve(work.size());
  for (std::size_t i = 0; i < work.size(); ++i) {
    const double distance =
        has_vehicle ? cellsBox(work[i].second.lo, work[i].second.hi, res)
                          .squaredExteriorDistance(vehicle)
                    : 0.0;
    order.emplace_back(distance, i);
  }
  std::sort(order.begin(), order.end(), [&](const auto& a, const auto& b) {
    if (a.first != b.first) return a.first < b.first;
    return lexLess(work[a.second].first, work[b.second].first);
  });

  std::vector<VoxelKey> added;
  std::vector<uint64_t> removed_from;
  std::size_t done = 0;
  for (; done < order.size(); ++done) {
    if (expired && expired()) break;
    const auto& [chunk, box] = work[order[done].second];
    for (int x = box.lo.x(); x <= box.hi.x(); ++x)
      for (int y = box.lo.y(); y <= box.hi.y(); ++y)
        for (int z = box.lo.z(); z <= box.hi.z(); ++z) {
          const VoxelKey k{x, y, z};
          const bool now = isFrontier(map, k, res);
          const auto it = frontier_.find(k);
          if (now && it == frontier_.end()) {
            frontier_.emplace(k, 0);
            added.push_back(k);
          } else if (!now && it != frontier_.end()) {
            if (it->second != 0) removed_from.push_back(it->second);
            frontier_.erase(it);
          }
        }
    queue_.erase(chunk);
  }
  regrow(added, removed_from);

  FrontierUpdate out;
  out.map_revision = map_revision_;
  out.complete = queue_.empty();
  for (std::size_t i = done; i < order.size(); ++i) {
    const KeyBox& box = work[order[i].second].second;
    out.pending_regions.push_back(cellsBox(box.lo, box.hi, res));
  }
  for (const auto& [id, component] : components_) {
    (void)id;
    for (const DroneCluster& c : component.clusters) out.clusters.push_back(c);
  }
  std::sort(out.clusters.begin(), out.clusters.end(),
            [](const DroneCluster& a, const DroneCluster& b) {
              return a.id < b.id;
            });
  return out;
}

}  // namespace mgg
