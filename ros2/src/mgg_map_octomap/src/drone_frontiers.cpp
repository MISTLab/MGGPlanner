#include "mgg_map_octomap/drone_frontiers.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace mgg {
namespace {

/// Queued work is merged into aligned chunks of this many voxels per axis,
/// so overlapping grown boxes are reclassified once; reclassifying one chunk
/// (at most 512 voxels) is the classification's atomic item.
constexpr int kChunk = 8;
/// The budget consults `expired()` once this many work units have run.
constexpr std::size_t kCheckUnits = 512;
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
  if (since_check >= kCheckUnits) {
    since_check = 0;
    out = expired && expired();
  }
  return out;
}

bool DroneFrontiers::OrderLess::operator()(
    const std::pair<double, VoxelKey>& a,
    const std::pair<double, VoxelKey>& b) const {
  if (a.first != b.first) return a.first < b.first;
  return lexLess(a.second, b.second);
}

void DroneFrontiers::expandIntake(const MapInterface& map, Budget& budget) {
  const std::optional<Eigen::AlignedBox3d> window = map.windowBounds();
  const bool has_vehicle = window && !window->isEmpty();
  const Eigen::Vector3d vehicle =
      has_vehicle ? Eigen::Vector3d(window->center()) : Eigen::Vector3d::Zero();
  while (!intake_.empty()) {
    const KeyBox box = intake_.front();
    const VoxelKey c_lo = chunkOf(toKey(box.lo)), c_hi = chunkOf(toKey(box.hi));
    const std::int64_t nx = std::int64_t(c_hi.x) - c_lo.x + 1;
    const std::int64_t ny = std::int64_t(c_hi.y) - c_lo.y + 1;
    const std::int64_t nz = std::int64_t(c_hi.z) - c_lo.z + 1;
    const std::size_t chunks = std::size_t(nx * ny * nz);
    while (intake_pos_ < chunks) {
      if (budget.stop()) return;
      ++budget.since_check;
      const std::int64_t i = std::int64_t(intake_pos_++);
      const Eigen::Vector3i chunk(int(c_lo.x + i / (ny * nz)),
                                  int(c_lo.y + (i / nz) % ny),
                                  int(c_lo.z + i % nz));
      const Eigen::Vector3i part_lo = box.lo.cwiseMax(chunk * kChunk);
      const Eigen::Vector3i part_hi = box.hi.cwiseMin(
          chunk * kChunk + Eigen::Vector3i::Constant(kChunk - 1));
      const double priority =
          has_vehicle ? cellsBox(part_lo, part_hi, resolution_)
                            .squaredExteriorDistance(vehicle)
                      : 0.0;
      const VoxelKey key = toKey(chunk);
      auto [it, inserted] =
          queue_.emplace(key, Queued{KeyBox{part_lo, part_hi}, priority});
      if (inserted) {
        order_.emplace(priority, key);
        continue;
      }
      Queued& queued = it->second;
      queued.box.lo = queued.box.lo.cwiseMin(part_lo);
      queued.box.hi = queued.box.hi.cwiseMax(part_hi);
      if (priority < queued.priority) {
        order_.erase({queued.priority, key});
        queued.priority = priority;
        order_.emplace(priority, key);
      }
    }
    intake_.pop_front();
    intake_pos_ = 0;
  }
}

void DroneFrontiers::classify(const MapInterface& map, Budget& budget) {
  while (!order_.empty()) {
    if (budget.stop()) return;
    const VoxelKey chunk = order_.begin()->second;
    order_.erase(order_.begin());
    const auto queued = queue_.find(chunk);
    const KeyBox box = queued->second.box;
    queue_.erase(queued);
    const Eigen::Vector3i size = box.hi - box.lo + Eigen::Vector3i::Ones();
    budget.since_check += std::size_t(size.prod());
    for (int x = box.lo.x(); x <= box.hi.x(); ++x)
      for (int y = box.lo.y(); y <= box.hi.y(); ++y)
        for (int z = box.lo.z(); z <= box.hi.z(); ++z) {
          const VoxelKey k{x, y, z};
          const bool now = isFrontier(map, k, resolution_);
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
  // Every member moves, so this is O(1). The partial component dissolves
  // like any other: its voxels carry its id, and its named clusters (the
  // prefix `hashes` covers) return their ids to the pool in budgeted steps.
  Building& b = *building_;
  Component partial;
  partial.clusters = std::move(b.clusters);
  partial.hashes = std::move(b.hashes);
  partial.parts = std::move(b.split_stack);
  partial.voxels = std::move(b.voxels);
  partial.bounds = cellsBox(b.lo, b.hi, resolution_);
  const uint64_t id = b.id;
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
      // One step per leftover part (dropped), then per cluster: named ones
      // return their ids to the pool (hashes are cached), the rest drop.
      const std::size_t parts = component.parts.size();
      while (retire_pos_ < parts + component.clusters.size()) {
        if (budget.stop()) return;
        ++budget.since_check;
        if (retire_pos_ < parts) {
          std::vector<VoxelKey>().swap(component.parts[retire_pos_]);
        } else {
          const std::size_t c = retire_pos_ - parts;
          if (c < component.hashes.size())
            retired_.emplace(component.hashes[c],
                             std::move(component.clusters[c]));
          else
            component.clusters[c] = DroneCluster();
        }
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
      // What is left to destroy is empty: O(1) per retired step above.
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
        auto same = last;
        for (auto it = first; it != last; ++it) {
          if (it->second.voxels.size() != c.voxels.size()) continue;
          budget.since_check += c.voxels.size();
          if (it->second.voxels == c.voxels) {
            same = it;
            break;
          }
        }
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

    // Every seed is claimed (unassigned_chunks_ is empty). Retired clusters
    // without an identical successor are dropped, one step each.
    seeds_.clear();
    seed_pos_ = 0;
    while (!retired_.empty()) {
      if (budget.stop()) return;
      ++budget.since_check;
      retired_.erase(retired_.begin());
    }
    return;
  }
}

FrontierUpdate DroneFrontiers::update(const MapInterface& map,
                                      const MapChange& change,
                                      double /*now_s*/,
                                      std::function<bool()> expired) {
  const double res = map.getResolution();
  const std::optional<Eigen::AlignedBox3d> window = map.windowBounds();
  const auto grown = [&](const Eigen::AlignedBox3d& box) {
    std::optional<KeyBox> out;
    if (box.isEmpty() || !box.min().allFinite() || !box.max().allFinite())
      return out;
    Eigen::Vector3i lo, hi;
    for (int a = 0; a < 3; ++a) {
      lo[a] = keyBelow(box.min()[a] / res + kFaceTolerance);
      hi[a] = std::max(lo[a], keyBelow(box.max()[a] / res - kFaceTolerance));
    }
    // The one-voxel halo: a voxel across a face of the box may have lost
    // or gained its only unknown neighbour.
    out = KeyBox{lo - Eigen::Vector3i::Ones(), hi + Eigen::Vector3i::Ones()};
    return out;
  };
  if (change.everything || res != resolution_) {
    // Every voxel may have changed: start over from the window, if any.
    // The one atomic O(state) item, as the map's own reset is O(window).
    frontier_.clear();
    components_.clear();
    intake_.clear();
    intake_pos_ = 0;
    queue_.clear();
    order_.clear();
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
    if (window)
      if (const auto box = grown(*window)) intake_.push_back(*box);
  }
  // The change is consumed now: one O(1) record per box, split into chunks
  // later under the budget.
  if (!change.everything)
    for (const Eigen::AlignedBox3d& box : change.boxes)
      if (const auto grown_box = grown(box)) intake_.push_back(*grown_box);
  map_revision_ = std::max(map_revision_, change.revision);

  Budget budget{expired, false, kCheckUnits};
  expandIntake(map, budget);
  if (intake_.empty()) classify(map, budget);
  if (intake_.empty() && order_.empty()) {
    // Check once more before regrowth starts.
    budget.since_check = std::max(budget.since_check, kCheckUnits);
    regrow(budget);
  }

  // Result assembly: proportional to the FrontierUpdate returned.
  FrontierUpdate out;
  out.map_revision = map_revision_;
  for (const KeyBox& box : intake_)
    out.pending_regions.push_back(cellsBox(box.lo, box.hi, res));
  for (const auto& entry : order_) {
    const KeyBox& box = queue_.at(entry.second).box;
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
