#include "mgg_map_octomap/native_mola_grid.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace mgg {
namespace {
void hashValue(std::uint64_t& hash, std::uint64_t value) {
  // Explicit byte order makes the fingerprint independent of host endianness.
  for (int byte = 0; byte < 8; ++byte) {
    hash ^= value & 0xff;
    hash *= 1099511628211ULL;
    value >>= 8;
  }
}
std::uint64_t doubleBits(double value) {
  std::uint64_t bits;
  if (value == 0) value = 0;  // Normalize negative zero.
  static_assert(sizeof(bits) == sizeof(value));
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}
}  // namespace
std::optional<CoverageEvidence> NativeMolaGrid::coverageEvidence(
    const CoverageRevision& revision, const Eigen::Isometry3d& transform,
    double ground_height, const std::function<bool()>& expired) const {
  if ((expired && expired()) || revision.deployment_frame.empty() ||
      !std::isfinite(resolution_) || resolution_ <= 0 ||
      !std::isfinite(ground_height) || ground_height <= 0 ||
      !transform.matrix().allFinite() ||
      !(transform.linear().transpose() * transform.linear()).isApprox(
          Eigen::Matrix3d::Identity(), 1e-9) ||
      std::abs(transform.linear().determinant() - 1.0) > 1e-9 ||
      !transform.matrix().row(3).isApprox(Eigen::RowVector4d(0, 0, 0, 1), 1e-9))
    return std::nullopt;
  CoverageEvidence result{revision, {}, resolution_};
  CoverageGrid coordinates(revision);
  // Per-call cache only; map insertion never invalidates element addresses.
  std::optional<CoverageCellId> last_id[2];
  CoverageCellEvidence* last_evidence[2] = {nullptr, nullptr};
  const auto add = [&](const Eigen::Vector3d& point, CoverageLayer layer,
                       bool frontier, std::uint64_t voxel_hash) {
    const auto id = coordinates.id(point, layer);
    if (!id) return false;
    const unsigned slot = layer == CoverageLayer::kGround ? 0u : 1u;
    if (!last_id[slot] || !(*last_id[slot] == *id)) {
      last_id[slot] = *id;
      last_evidence[slot] = &result.cells[*id];
    }
    auto& evidence = *last_evidence[slot];
    // Sorted native keys make this reproducible. Prefer the first frontier
    // center; never average positions across unknown/occupied space.
    if (!evidence.observed_voxels || (frontier && !evidence.frontier_voxels))
      evidence.target = point;
    if (!evidence.observed_voxels) evidence.evidence_hash = 14695981039346656037ULL;
    hashValue(evidence.evidence_hash, voxel_hash);
    ++evidence.observed_voxels;
    if (frontier) ++evidence.frontier_voxels;
    return true;
  };
  struct Supported {
    const Cell* cell;
    std::uint64_t hash;
    unsigned free_neighbors;
    bool frontier;
    std::int64_t support_bucket;
    double surface_z;
  };
  // Known support is independent of the interest-height band: a neighboring
  // free voxel above that band can still have a fully observed floor below.
  // Reuse the native column index to query these bits in short vertical spans.
  std::vector<bool> known_support(free_.size(), false);
  std::vector<Supported> supported_cells;
  Cell previous{};
  bool have_previous = false, previous_free = false;
  std::int64_t run_start = 0, support_bucket = 0;
  double support_surface_z = 0;
  bool run_has_support = false;
  std::size_t work = 0;
  for (const Cell& cell : free_) {
    if ((work++ % 512 == 0) && expired && expired()) return std::nullopt;
    if (have_previous && !(previous < cell)) continue;  // Duplicate native record.
    const bool consecutive = have_previous && previous_free &&
        previous.x == cell.x && previous.y == cell.y &&
        previous.z != std::numeric_limits<std::int64_t>::max() &&
        previous.z + 1 == cell.z;
    previous = cell;
    have_previous = true;
    previous_free = status(cell) == VoxelStatus::kFree;  // Occupied wins.
    if (!previous_free) continue;
    if (!consecutive) {
      run_start = cell.z;
      // The same occupied floor supports the whole contiguous free run.
      run_has_support = [&] {
        const auto* column = column_index_.find(cell.x, cell.y);
        if (!column || column->occupied_begin == column->occupied_end) return false;
        auto begin = occupied_.begin() + column->occupied_begin;
        auto below = std::lower_bound(begin, occupied_.begin() + column->occupied_end, cell);
        if (below == begin) return false;
        --below;
        if (run_start == std::numeric_limits<std::int64_t>::min() ||
            below->z != run_start - 1) return false;
        support_bucket = below->z;
        support_surface_z = (double(below->z) + 1.0) * resolution_;
        const auto measured = surface_max_z_.find(*below);
        if (measured != surface_max_z_.end())
          support_surface_z = std::clamp(measured->second,
              double(below->z) * resolution_, support_surface_z);
        return true;
      }();
    }
    const Eigen::Vector3d point = transform * center(cell);
    std::uint64_t voxel_hash = 14695981039346656037ULL;
    for (auto key : {cell.x, cell.y, cell.z}) hashValue(voxel_hash, std::uint64_t(key));
    for (int axis = 0; axis < 3; ++axis) hashValue(voxel_hash, doubleBits(point[axis]));
    bool horizontal_frontier = false, aerial_frontier = false;
    unsigned free_neighbors = 0;
    for (int axis = 0; axis < 3; ++axis) {
      for (int sign : {-1, 1}) {
        Cell neighbor = cell;
        auto& coordinate = axis == 0 ? neighbor.x : axis == 1 ? neighbor.y : neighbor.z;
        bool unknown = (sign < 0 && coordinate == std::numeric_limits<std::int64_t>::min()) ||
                       (sign > 0 && coordinate == std::numeric_limits<std::int64_t>::max());
        VoxelStatus neighbor_status = VoxelStatus::kUnknown;
        if (!unknown) {
          coordinate += sign;
          neighbor_status = status(neighbor);
          unknown = neighbor_status == VoxelStatus::kUnknown;
        }
        hashValue(voxel_hash, static_cast<std::uint64_t>(neighbor_status));
        aerial_frontier |= unknown;
        if (axis < 2) {
          horizontal_frontier |= unknown;
          if (neighbor_status == VoxelStatus::kFree)
            free_neighbors |= 1u << (2 * axis + (sign > 0));
        }
      }
    }
    // Include support classification and surface geometry in both layer hashes.
    const bool supported = [&] {
      if (!run_has_support) return false;
      hashValue(voxel_hash, doubleBits(support_surface_z));
      const double height = center(cell).z() - support_surface_z;
      known_support[&cell - free_.data()] = height >= 0;
      return height >= 0 && height <= ground_height;
    }();
    hashValue(voxel_hash, supported ? 1 : 0);
    if (!add(point, CoverageLayer::kAerial, aerial_frontier, voxel_hash)) return std::nullopt;
    if (supported) supported_cells.push_back({&cell, voxel_hash, free_neighbors, horizontal_frontier,
                                                support_bucket, support_surface_z});
  }
  for (const auto& supported : supported_cells) {
    if ((work++ % 512 == 0) && expired && expired()) return std::nullopt;
    bool frontier = supported.frontier;
    auto hash = supported.hash;
    for (int axis = 0; axis < 2; ++axis) for (int sign : {-1, 1}) {
      const auto bit = 1u << (2 * axis + (sign > 0));
      if (!(supported.free_neighbors & bit)) continue; // Occupied is a barrier.
      Cell neighbor = *supported.cell;
      (axis == 0 ? neighbor.x : neighbor.y) += sign; // Free mask excludes overflow.
      const auto* column = column_index_.find(neighbor.x, neighbor.y);
      bool has_support = false;
      if (column) {
        const auto end = free_.begin() + column->free_end;
        const auto found = std::lower_bound(free_.begin() + column->free_begin, end, neighbor.z,
            [](const Cell& item, std::int64_t z) { return item.z < z; });
        has_support = found != end && found->z == neighbor.z && known_support[found - free_.begin()];
      }
      hashValue(hash, has_support ? 1 : 0);
      frontier |= !has_support;
    }
    const Eigen::Vector3d point = transform * center(*supported.cell);
    if (!add(point, CoverageLayer::kGround, frontier, hash)) return std::nullopt;
    if (frontier) {
      const auto id = coordinates.id(point, CoverageLayer::kGround);
      auto& representatives = result.cells.at(*id).ground_frontiers;
      const auto existing = std::find_if(representatives.begin(), representatives.end(),
          [&](const CoverageGroundFrontier& entry) {
            return entry.support_bucket == supported.support_bucket;
          });
      if (existing == representatives.end()) {
        Eigen::Vector3d surface = center(*supported.cell);
        surface.z() = supported.surface_z;
        representatives.push_back({supported.support_bucket, point, transform * surface});
      }
    }
  }
  if (expired && expired()) return std::nullopt;
  return result;
}
}  // namespace mgg
