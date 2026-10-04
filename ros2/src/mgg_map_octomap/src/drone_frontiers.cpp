#include "mgg_map_octomap/drone_frontiers.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace mgg {
namespace {

/// Queued work is merged into aligned chunks of this many voxels per axis,
/// so overlapping grown boxes are reclassified once and `expired()` is
/// checked at least every 512 voxels of reclassification.
constexpr int kChunk = 8;
/// Regrowth checks `expired()` at least every this many voxel operations.
constexpr std::size_t kRegrowCheck = 512;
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

Eigen::Vector3i toVector(const VoxelKey& k) {
  return Eigen::Vector3i(k.x, k.y, k.z);
}

VoxelKey chunkOf(const VoxelKey& k) {
  return {floorDiv(k.x, kChunk), floorDiv(k.y, kChunk), floorDiv(k.z, kChunk)};
}

Eigen::AlignedBox3d cellsBox(const Eigen::Vector3i& lo,
                             const Eigen::Vector3i& hi, double resolution) {
  return Eigen::AlignedBox3d(resolution * lo.cast<double>(),
                             resolution * (hi.cast<double>() +
                                           Eigen::Vector3d::Ones()));
}

std::size_t voxelsHash(const std::vector<Eigen::Vector3i>& voxels) {
  std::size_t h = voxels.size();
  for (const Eigen::Vector3i& v : voxels)
    h ^= VoxelKeyHash()(toKey(v)) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
  return h;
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
  return toVector(keyOf(p, map.getResolution()));
}

DroneFrontiers::DroneFrontiers(int min_cluster_voxels, double max_extent_m)
    : min_cluster_voxels_(min_cluster_voxels), max_extent_m_(max_extent_m) {
  if (min_cluster_voxels < 1)
    throw std::invalid_argument(
        "DroneFrontiers: min_cluster_voxels must be at least 1");
  if (!std::isfinite(max_extent_m) || max_extent_m <= 0.0)
    throw std::invalid_argument(
        "DroneFrontiers: max_extent_m must be finite and positive");
}

bool DroneFrontiers::Budget::stop() {
  if (out) return true;
  if (since_check >= kRegrowCheck) {
    since_check = 0;
    out = expired && expired();
  }
  return out;
}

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
  const VoxelKey c_lo = chunkOf(toKey(lo)), c_hi = chunkOf(toKey(hi));
  for (int cx = c_lo.x; cx <= c_hi.x; ++cx)
    for (int cy = c_lo.y; cy <= c_hi.y; ++cy)
      for (int cz = c_lo.z; cz <= c_hi.z; ++cz) {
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

void DroneFrontiers::release(const VoxelKey& key) {
  seeds_.push_back(key);
  ++unassigned_chunks_[chunkOf(key)];
}

void DroneFrontiers::claim(const VoxelKey& key) {
  const auto it = unassigned_chunks_.find(chunkOf(key));
  if (it != unassigned_chunks_.end() && --it->second == 0)
    unassigned_chunks_.erase(it);
}

void DroneFrontiers::markAffected(uint64_t id) {
  if (id == 0) return;
  if (building_ && building_->id == id) {
    abortBuilding();
    return;
  }
  if (dissolving_.count(id) || !components_.count(id)) return;
  dissolving_.insert(id);
  dissolve_.push_back(id);
}

void DroneFrontiers::abortBuilding() {
  // Ids already matched go back to the pool for the rebuilt clusters.
  for (std::size_t i = 0; i < building_->named; ++i)
    retired_.emplace(building_->hashes[i], std::move(building_->clusters[i]));
  // The partial component dissolves like any other: its voxels carry its id.
  Component partial;
  partial.voxels = std::move(building_->voxels);
  partial.bounds = cellsBox(building_->lo, building_->hi, resolution_);
  const uint64_t id = building_->id;
  building_.reset();
  components_[id] = std::move(partial);
  dissolving_.insert(id);
  dissolve_.push_back(id);
}

void DroneFrontiers::splitStep(std::vector<VoxelKey> voxels) {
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
  // A single voxel always fits, so splitting terminates for any extent.
  const double extent = std::max(max_extent_m_, resolution_);
  if (span * resolution_ <= extent + 1e-9) {
    if (int(voxels.size()) < min_cluster_voxels_) return;
    std::sort(voxels.begin(), voxels.end(), lexLess);
    DroneCluster cluster;
    cluster.voxels.reserve(voxels.size());
    for (const VoxelKey& k : voxels) cluster.voxels.push_back(toVector(k));
    cluster.bounds = cellsBox(toVector(mn), toVector(mx), resolution_);
    building_->clusters.push_back(std::move(cluster));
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
  building_->split_stack.push_back(std::move(right));
  building_->split_stack.push_back(std::move(left));
}

void DroneFrontiers::finishBuilding() {
  Building& b = *building_;
  Component component;
  component.clusters = std::move(b.clusters);
  component.hashes = std::move(b.hashes);
  component.voxels = std::move(b.voxels);
  component.bounds = cellsBox(b.lo, b.hi, resolution_);
  const uint64_t id = b.id;
  building_.reset();
  components_[id] = std::move(component);
}

void DroneFrontiers::regrow(Budget& budget) {
  while (true) {
    // Dissolve every affected component first: a flood must not stop at
    // voxels still assigned to a component about to be regrown.
    if (!dissolve_.empty()) {
      const uint64_t id = dissolve_.front();
      Component& component = components_.at(id);
      // Its clusters go to the id pool, one step each (hashes are cached).
      while (retire_pos_ < component.clusters.size()) {
        if (budget.stop()) return;
        ++budget.since_check;
        retired_.emplace(component.hashes[retire_pos_],
                         std::move(component.clusters[retire_pos_]));
        ++retire_pos_;
      }
      while (dissolve_pos_ < component.voxels.size()) {
        if (budget.stop()) return;
        ++budget.since_check;
        const VoxelKey k = component.voxels[dissolve_pos_++];
        const auto it = frontier_.find(k);
        if (it == frontier_.end() || it->second != id) continue;
        it->second = 0;
        release(k);
      }
      components_.erase(id);
      dissolving_.erase(id);
      dissolve_.pop_front();
      retire_pos_ = 0;
      dissolve_pos_ = 0;
      continue;
    }

    if (building_) {
      Building& b = *building_;
      while (b.flooded < b.voxels.size()) {
        if (budget.stop()) return;
        ++budget.since_check;
        const VoxelKey k = b.voxels[b.flooded++];
        for (int dx = -1; dx <= 1; ++dx)
          for (int dy = -1; dy <= 1; ++dy)
            for (int dz = -1; dz <= 1; ++dz) {
              const auto it = frontier_.find({k.x + dx, k.y + dy, k.z + dz});
              if (it == frontier_.end() || it->second != 0) continue;
              it->second = b.id;
              claim(it->first);
              b.voxels.push_back(it->first);
              b.lo = b.lo.cwiseMin(toVector(it->first));
              b.hi = b.hi.cwiseMax(toVector(it->first));
            }
      }
      if (!b.split_started) {
        if (budget.stop()) return;
        budget.since_check += b.voxels.size();
        b.split_started = true;
        b.split_stack.push_back(b.voxels);
      }
      while (!b.split_stack.empty()) {
        if (budget.stop()) return;
        std::vector<VoxelKey> item = std::move(b.split_stack.back());
        b.split_stack.pop_back();
        budget.since_check += item.size();
        splitStep(std::move(item));
      }
      // Each cluster takes back the id of an identical retired one, if any.
      while (b.named < b.clusters.size()) {
        if (budget.stop()) return;
        DroneCluster& c = b.clusters[b.named];
        budget.since_check += c.voxels.size();
        const std::size_t hash = voxelsHash(c.voxels);
        auto [first, last] = retired_.equal_range(hash);
        const auto same = std::find_if(first, last, [&](const auto& entry) {
          return entry.second.voxels == c.voxels;
        });
        if (same != last) {
          c.id = same->second.id;
          retired_.erase(same);
        } else {
          c.id = next_cluster_id_++;
        }
        b.hashes.push_back(hash);
        ++b.named;
      }
      finishBuilding();
      continue;
    }

    while (seed_pos_ < seeds_.size()) {
      if (budget.stop()) return;
      ++budget.since_check;
      const VoxelKey k = seeds_[seed_pos_++];
      const auto it = frontier_.find(k);
      if (it == frontier_.end() || it->second != 0) continue;
      Building b;
      b.id = next_component_++;
      it->second = b.id;
      claim(k);
      b.voxels.push_back(k);
      b.lo = b.hi = toVector(k);
      building_ = std::move(b);
      break;
    }
    if (building_) continue;

    // Nothing left: every seed is claimed (unassigned_chunks_ is empty), and
    // retired clusters without an identical successor are gone.
    seeds_.clear();
    seed_pos_ = 0;
    retired_.clear();
    return;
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
    dissolve_.clear();
    dissolving_.clear();
    retire_pos_ = 0;
    dissolve_pos_ = 0;
    seeds_.clear();
    seed_pos_ = 0;
    unassigned_chunks_.clear();
    building_.reset();
    retired_.clear();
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

  Budget budget{expired};
  std::size_t done = 0;
  for (; done < order.size(); ++done) {
    if (expired && expired()) {
      budget.out = true;
      break;
    }
    const auto& [chunk, box] = work[order[done].second];
    for (int x = box.lo.x(); x <= box.hi.x(); ++x)
      for (int y = box.lo.y(); y <= box.hi.y(); ++y)
        for (int z = box.lo.z(); z <= box.hi.z(); ++z) {
          const VoxelKey k{x, y, z};
          const bool now = isFrontier(map, k, res);
          const auto it = frontier_.find(k);
          if (now && it == frontier_.end()) {
            frontier_.emplace(k, 0);
            release(k);
            // A new voxel may join or bridge neighbouring components.
            for (int dx = -1; dx <= 1; ++dx)
              for (int dy = -1; dy <= 1; ++dy)
                for (int dz = -1; dz <= 1; ++dz) {
                  const auto n = frontier_.find({x + dx, y + dy, z + dz});
                  if (n != frontier_.end()) markAffected(n->second);
                }
          } else if (!now && it != frontier_.end()) {
            const uint64_t id = it->second;
            frontier_.erase(it);
            if (id == 0) claim(k);
            markAffected(id);
          }
        }
    queue_.erase(chunk);
  }
  // Force a check before regrowth starts.
  budget.since_check = kRegrowCheck;
  regrow(budget);

  FrontierUpdate out;
  out.map_revision = map_revision_;
  for (std::size_t i = done; i < order.size(); ++i) {
    const KeyBox& box = work[order[i].second].second;
    out.pending_regions.push_back(cellsBox(box.lo, box.hi, res));
  }
  for (const uint64_t id : dissolve_)
    out.pending_regions.push_back(components_.at(id).bounds);
  if (building_)
    out.pending_regions.push_back(
        cellsBox(building_->lo, building_->hi, resolution_));
  if (!unassigned_chunks_.empty()) {
    std::vector<VoxelKey> chunks;
    chunks.reserve(unassigned_chunks_.size());
    for (const auto& entry : unassigned_chunks_) chunks.push_back(entry.first);
    std::sort(chunks.begin(), chunks.end(), lexLess);
    const Eigen::Vector3i last = Eigen::Vector3i::Constant(kChunk - 1);
    for (const VoxelKey& c : chunks)
      out.pending_regions.push_back(cellsBox(toVector(c) * kChunk,
                                             toVector(c) * kChunk + last, res));
  }
  out.complete = out.pending_regions.empty();
  for (const auto& [id, component] : components_) {
    if (dissolving_.count(id)) continue;
    for (const DroneCluster& c : component.clusters) out.clusters.push_back(c);
  }
  std::sort(out.clusters.begin(), out.clusters.end(),
            [](const DroneCluster& a, const DroneCluster& b) {
              return a.id < b.id;
            });
  return out;
}

}  // namespace mgg
