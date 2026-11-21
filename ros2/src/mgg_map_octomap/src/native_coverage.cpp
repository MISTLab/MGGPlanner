#include "mgg_map_octomap/native_mola_grid.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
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
constexpr std::uint64_t kFnvBasis = 14695981039346656037ULL;
}  // namespace

/// One tile's share of the coverage summary, under its four neighbours'
/// contents and one deployment transform. Every field but the frontier
/// clusters is the tile's own: those join across tiles, so the tile keeps the
/// cells of its frontier columns for the whole-map step.
struct NativeMolaGrid::CoveragePart {
  std::array<std::uint64_t, 5> serials{};  // The tile, then -x, +x, -y, +y.
  Eigen::Matrix4d transform = Eigen::Matrix4d::Zero();
  double ground_height = 0;
  bool valid = true;
  struct Sum {
    std::uint64_t observed = 0, frontier = 0, hash = kFnvBasis;
    Cell first_observed, first_frontier;
    Eigen::Vector3d observed_target = Eigen::Vector3d::Zero();
    Eigen::Vector3d frontier_target = Eigen::Vector3d::Zero();
  };
  // Aerial sums are complete; ground sums leave out frontier counts.
  std::map<CoverageCellId, Sum> cells;
  struct FrontierCell {
    Cell cell;          // A supported free voxel...
    Cell column;        // ...on this ground frontier column (x, y, floor).
    bool first;         // The column's first supported voxel.
    CoverageCellId id;  // Its ground cell.
    Eigen::Vector3d point, surface;
  };
  std::vector<FrontierCell> frontier;  // Native order.
};

std::shared_ptr<const NativeMolaGrid::CoveragePart> NativeMolaGrid::coveragePart(
    const TileKey& key, const Tile& tile, const Eigen::Isometry3d& transform,
    double ground_height, const std::function<bool()>& expired) const {
  std::array<std::uint64_t, 5> serials{tile.serial, 0, 0, 0, 0};
  const TileKey around[4] = {{key.x - 1, key.y}, {key.x + 1, key.y},
                             {key.x, key.y - 1}, {key.x, key.y + 1}};
  for (int i = 0; i < 4; ++i) {
    const auto found = tiles_.find(around[i]);
    if (found != tiles_.end()) serials[i + 1] = found->second->serial;
  }
  {
    std::lock_guard<std::mutex> lock(tile.coverage_mutex);
    const auto& cached = tile.coverage;
    if (cached && cached->serials == serials && cached->transform == transform.matrix() &&
        cached->ground_height == ground_height)
      return cached;
  }
  auto part = std::make_shared<CoveragePart>();
  part->serials = serials;
  part->transform = transform.matrix();
  part->ground_height = ground_height;
  // Cell ids depend on the position only, never on the revision.
  const CoverageGrid coordinates(CoverageRevision{"tile"});
  CoveragePart::Sum* last[2] = {nullptr, nullptr};
  std::optional<CoverageCellId> last_id[2];
  const auto add = [&](const Cell& cell, const Eigen::Vector3d& point, CoverageLayer layer,
                       bool frontier, std::uint64_t voxel_hash) {
    const auto id = coordinates.id(point, layer);
    if (!id) return false;
    const unsigned slot = layer == CoverageLayer::kGround ? 0u : 1u;
    if (!last_id[slot] || !(*last_id[slot] == *id)) {
      last_id[slot] = *id;
      last[slot] = &part->cells[*id];
    }
    auto& sum = *last[slot];
    // Native order within the tile: the first cell of each kind is its least.
    if (!sum.observed) {
      sum.first_observed = cell;
      sum.observed_target = point;
    }
    if (frontier && !sum.frontier) {
      sum.first_frontier = cell;
      sum.frontier_target = point;
    }
    hashValue(sum.hash, voxel_hash);
    ++sum.observed;
    if (frontier) ++sum.frontier;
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
  const auto& free = tile.free;
  std::vector<Supported> supported_cells;
  Cell previous{};
  bool have_previous = false, previous_free = false;
  std::int64_t run_start = 0, support_bucket = 0;
  double support_surface_z = 0;
  bool run_has_support = false;
  std::size_t work = 0;
  for (const Cell& cell : free) {
    if ((work++ % 512 == 0) && expired && expired()) return nullptr;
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
        ColumnView column;
        if (!this->column(cell.x, cell.y, column) || column.o_begin == column.o_end)
          return false;
        const Cell* below = std::lower_bound(column.o_begin, column.o_end, cell);
        if (below == column.o_begin) return false;
        --below;
        if (run_start == std::numeric_limits<std::int64_t>::min() ||
            below->z != run_start - 1) return false;
        support_bucket = below->z;
        support_surface_z = (double(below->z) + 1.0) * resolution_;
        if (const double* measured = surfaceMaxZ(*below))
          support_surface_z = std::clamp(*measured,
              double(below->z) * resolution_, support_surface_z);
        return true;
      }();
    }
    const Eigen::Vector3d point = transform * center(cell);
    std::uint64_t voxel_hash = kFnvBasis;
    for (auto key_value : {cell.x, cell.y, cell.z}) hashValue(voxel_hash, std::uint64_t(key_value));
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
      return height >= 0 && height <= ground_height;
    }();
    hashValue(voxel_hash, supported ? 1 : 0);
    if (!add(cell, point, CoverageLayer::kAerial, aerial_frontier, voxel_hash)) {
      part->valid = false;
      break;
    }
    if (supported) supported_cells.push_back({&cell, voxel_hash, free_neighbors, horizontal_frontier,
                                                support_bucket, support_surface_z});
  }
  // A horizontal neighbour is known ground when it is free and stands on a
  // floor of its own (the tile it lies in knows: Tile::known_support).
  Cell last_column{};
  bool have_column = false;
  for (const auto& supported : supported_cells) {
    if (!part->valid) break;
    if ((work++ % 512 == 0) && expired && expired()) return nullptr;
    bool frontier = supported.frontier;
    std::uint64_t hash = supported.hash;
    for (int axis = 0; axis < 2; ++axis) for (int sign : {-1, 1}) {
      const auto bit = 1u << (2 * axis + (sign > 0));
      if (!(supported.free_neighbors & bit)) continue; // Occupied is a barrier.
      Cell neighbor = *supported.cell;
      (axis == 0 ? neighbor.x : neighbor.y) += sign; // Free mask excludes overflow.
      const bool has_support = knownSupport(neighbor);
      // Seen through where its floor would be, and a voxel below: a drop, not
      // unexplored ground. A pit's lip stayed a frontier for good, and drew
      // robots to it and over it (2026-10-21 trials).
      const bool drop = !has_support &&
          status(Cell{neighbor.x, neighbor.y, supported.support_bucket}) == VoxelStatus::kFree &&
          status(Cell{neighbor.x, neighbor.y, supported.support_bucket - 1}) == VoxelStatus::kFree;
      hashValue(hash, has_support ? 1 : drop ? 2 : 0);
      frontier |= !has_support && !drop;
    }
    const Eigen::Vector3d point = transform * center(*supported.cell);
    // Frontier counts wait for the clusters; observation is the tile's own.
    if (!add(*supported.cell, point, CoverageLayer::kGround, false, hash)) {
      part->valid = false;
      break;
    }
    if (!frontier) continue;
    const Cell column{supported.cell->x, supported.cell->y, supported.support_bucket};
    const bool first = !have_column || last_column < column;
    if (first) {
      last_column = column;
      have_column = true;
    }
    Eigen::Vector3d surface = center(*supported.cell);
    surface.z() = supported.surface_z;
    part->frontier.push_back({*supported.cell, column, first,
                              *coordinates.id(point, CoverageLayer::kGround), point,
                              transform * surface});
  }
  std::lock_guard<std::mutex> lock(tile.coverage_mutex);
  tile.coverage = part;
  return part;
}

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
  // Tiles in native order of their first cells, so per-tile sums fold in the
  // same order every time. Tiles left from an interrupted summary are kept.
  std::vector<std::pair<TileKey, const Tile*>> ordered;
  ordered.reserve(tiles_.size());
  for (const auto& [key, tile] : tiles_) ordered.emplace_back(key, tile.get());
  std::sort(ordered.begin(), ordered.end(), [](const auto& a, const auto& b) {
    return std::tie(a.first.x, a.first.y) < std::tie(b.first.x, b.first.y);
  });
  std::vector<std::shared_ptr<const CoveragePart>> parts;
  parts.reserve(ordered.size());
  for (const auto& [key, tile] : ordered) {
    auto part = coveragePart(key, *tile, transform, ground_height, expired);
    if (!part || !part->valid) return std::nullopt;
    parts.push_back(std::move(part));
  }
  CoverageEvidence result{revision, {}, resolution_};
  // A cell's sums from several tiles: counts add, the least first cell wins,
  // and its change hint folds the tiles' hints (one tile's is its own).
  struct Merge {
    Cell first_observed, first_frontier;
    bool have_frontier = false;
  };
  std::map<CoverageCellId, Merge> merged;
  for (const auto& part : parts) {
    for (const auto& [id, sum] : part->cells) {
      auto [it, inserted] = result.cells.try_emplace(id);
      auto& evidence = it->second;
      auto& merge = merged[id];
      if (inserted) {
        evidence.evidence_hash = sum.hash;
        evidence.target = sum.observed_target;
        merge.first_observed = sum.first_observed;
      } else {
        hashValue(evidence.evidence_hash, sum.hash);
        if (sum.first_observed < merge.first_observed) {
          merge.first_observed = sum.first_observed;
          if (!merge.have_frontier) evidence.target = sum.observed_target;
        }
      }
      evidence.observed_voxels += sum.observed;
      if (sum.frontier) {
        if (!merge.have_frontier || sum.first_frontier < merge.first_frontier) {
          merge.first_frontier = sum.first_frontier;
          evidence.target = sum.frontier_target;
        }
        merge.have_frontier = true;
        evidence.frontier_voxels += sum.frontier;
      }
    }
  }
  if (expired && expired()) return std::nullopt;
  // A ground frontier column is one (x, y, floor); columns touching in x, y
  // and floor height form a cluster, and a cluster narrower than
  // min_frontier_columns is sensor residue rather than work (FUEL cluster_min).
  std::vector<const CoveragePart::FrontierCell*> frontier_cells;
  for (const auto& part : parts)
    for (const auto& cell : part->frontier) frontier_cells.push_back(&cell);
  std::sort(frontier_cells.begin(), frontier_cells.end(),
            [](const auto* a, const auto* b) { return a->cell < b->cell; });
  struct Column { Cell key; std::size_t first; int cluster; };
  std::vector<Column> columns;
  for (std::size_t i = 0; i < frontier_cells.size(); ++i)
    if (frontier_cells[i]->first) columns.push_back({frontier_cells[i]->column, i, -1});
  std::sort(columns.begin(), columns.end(),
            [](const Column& a, const Column& b) { return a.key < b.key; });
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
  const auto clusterOf = [&](const Cell& column) {
    const auto found = std::lower_bound(columns.begin(), columns.end(), column,
        [](const Column& item, const Cell& key) { return item.key < key; });
    return found->cluster;
  };
  // One representative per (coverage cell, cluster, floor height).
  std::map<std::tuple<CoverageCellId, int, std::int64_t>, std::vector<std::size_t>> groups;
  for (std::size_t i = 0; i < frontier_cells.size(); ++i) {
    if ((i % 512 == 0) && expired && expired()) return std::nullopt;
    const auto& cell = *frontier_cells[i];
    const int cluster = clusterOf(cell.column);
    if (cluster_columns[cluster] < min_frontier_columns) continue;
    auto& evidence = result.cells.at(cell.id);
    auto& merge = merged[cell.id];
    // Native order: the first frontier voxel of the cell is its target.
    if (!merge.have_frontier || cell.cell < merge.first_frontier) {
      merge.first_frontier = cell.cell;
      evidence.target = cell.point;
    }
    merge.have_frontier = true;
    ++evidence.frontier_voxels;
    if (cell.first) groups[{cell.id, cluster, cell.column.z}].push_back(i);
  }
  for (const auto& group : groups) {
    // Known gap: the middle column in storage order stands for the part; use
    // the member nearest the centroid if targets land off the frontier.
    const auto& cell = *frontier_cells[group.second[group.second.size() / 2]];
    result.cells.at(std::get<0>(group.first)).ground_frontiers.push_back(
        {cell.column.z, cell.point, cell.surface});
  }
  if (expired && expired()) return std::nullopt;
  return result;
}
}  // namespace mgg
