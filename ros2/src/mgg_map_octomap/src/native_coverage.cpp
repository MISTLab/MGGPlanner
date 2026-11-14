#include "mgg_map_octomap/native_mola_grid.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <tuple>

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
    double ground_height, const std::function<bool()>& expired,
    std::size_t min_frontier_columns) const {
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
  // A ground frontier column is one (x, y, floor); columns touching in x, y
  // and floor height form a cluster, and a cluster narrower than
  // min_frontier_columns is sensor residue rather than work (FUEL cluster_min).
  struct Column { Cell key; std::size_t first; int cluster; };
  std::vector<Column> columns;  // Sorted: supported cells follow the native order.
  std::vector<int> column_of(supported_cells.size(), -1);
  for (std::size_t i = 0; i < supported_cells.size(); ++i) {
    auto& supported = supported_cells[i];
    if ((work++ % 512 == 0) && expired && expired()) return std::nullopt;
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
      // Seen through where its floor would be, and a voxel below: a drop, not
      // unexplored ground. A pit's lip stayed a frontier for good, and drew
      // robots to it and over it (2026-10-21 trials).
      const bool drop = !has_support &&
          status(Cell{neighbor.x, neighbor.y, supported.support_bucket}) == VoxelStatus::kFree &&
          status(Cell{neighbor.x, neighbor.y, supported.support_bucket - 1}) == VoxelStatus::kFree;
      hashValue(supported.hash, has_support ? 1 : drop ? 2 : 0);
      supported.frontier |= !has_support && !drop;
    }
    if (!supported.frontier) continue;
    const Cell key{supported.cell->x, supported.cell->y, supported.support_bucket};
    if (columns.empty() || columns.back().key < key) columns.push_back({key, i, -1});
    column_of[i] = int(columns.size()) - 1;
  }
  std::vector<std::size_t> cluster_columns;
  std::vector<std::size_t> open;
  for (std::size_t seed = 0; seed < columns.size(); ++seed) {
    if (columns[seed].cluster >= 0) continue;
    columns[seed].cluster = int(cluster_columns.size());
    cluster_columns.push_back(0);
    open.assign(1, seed);
    while (!open.empty()) {
      const Cell at = columns[open.back()].key;
      open.pop_back();
      ++cluster_columns.back();
      for (int dx : {-1, 0, 1}) for (int dy : {-1, 0, 1}) for (int dz : {-1, 0, 1}) {
        const Cell next{at.x + dx, at.y + dy, at.z + dz};
        const auto found = std::lower_bound(columns.begin(), columns.end(), next,
            [](const Column& item, const Cell& key) { return item.key < key; });
        if (found == columns.end() || next < found->key || found->cluster >= 0) continue;
        found->cluster = columns[seed].cluster;
        open.push_back(found - columns.begin());
      }
    }
  }
  // One representative per (coverage cell, cluster, floor height).
  std::map<std::tuple<CoverageCellId, int, std::int64_t>, std::vector<std::size_t>> parts;
  for (std::size_t i = 0; i < supported_cells.size(); ++i) {
    const auto& supported = supported_cells[i];
    if ((work++ % 512 == 0) && expired && expired()) return std::nullopt;
    const bool frontier = column_of[i] >= 0 &&
        cluster_columns[columns[column_of[i]].cluster] >= min_frontier_columns;
    const Eigen::Vector3d point = transform * center(*supported.cell);
    if (!add(point, CoverageLayer::kGround, frontier, supported.hash)) return std::nullopt;
    if (frontier && columns[column_of[i]].first == i)
      parts[{*coordinates.id(point, CoverageLayer::kGround),
             columns[column_of[i]].cluster, supported.support_bucket}].push_back(i);
  }
  for (const auto& part : parts) {
    // Known gap: the middle column in storage order stands for the part; use
    // the member nearest the centroid if targets land off the frontier.
    const auto& supported = supported_cells[part.second[part.second.size() / 2]];
    Eigen::Vector3d surface = center(*supported.cell);
    surface.z() = supported.surface_z;
    result.cells.at(std::get<0>(part.first)).ground_frontiers.push_back(
        {supported.support_bucket, transform * center(*supported.cell), transform * surface});
  }
  if (expired && expired()) return std::nullopt;
  return result;
}
}  // namespace mgg
