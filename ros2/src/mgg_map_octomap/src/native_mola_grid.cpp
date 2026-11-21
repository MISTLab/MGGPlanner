#include "mgg_core/planning_cancellation.h"
#include "mgg_map_octomap/native_mola_grid.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "mgg_core/voxel_walk.h"
#include "mgg_map_octomap/scan_walk.h"

namespace mgg {
namespace {
struct CellHash {
  std::size_t operator()(const NativeMolaGrid::Cell& k) const {
    std::uint64_t h = std::uint64_t(k.x) * 0x9e3779b97f4a7c15ULL;
    h ^= std::uint64_t(k.y) * 0xc2b2ae3d27d4eb4fULL + (h << 6) + (h >> 2);
    h ^= std::uint64_t(k.z) * 0x165667b19e3779f9ULL + (h << 6) + (h >> 2);
    return std::size_t(h);
  }
};
struct CellEqual {
  bool operator()(const NativeMolaGrid::Cell& a,
                  const NativeMolaGrid::Cell& b) const {
    return a.x == b.x && a.y == b.y && a.z == b.z;
  }
};
/// What a scan has made of each cell it visited: every visit of every ray
/// goes through it, about 65k cells for the 648-ray, 20 m simulated VLP16,
/// so it is open-addressed, and it is kept per thread and emptied by
/// advancing a generation rather than by clearing megabytes per scan.
/// It starts at kInitialSlots and doubles as the distinct cells a scan
/// visits fill half of it, so its size follows what scans visit, not how
/// many rays they cast: 29 bytes a slot, 0.9 MB to start, 7.6 MB for the
/// simulated VLP16. A cell's state is 0 until the scan assigns it one.
class ScanCells {
 public:
  static constexpr std::size_t kInitialSlots = std::size_t(1) << 15;
  void reset() {
    count_ = 0;
    if (++generation_ == 0) {
      std::fill(generations_.begin(), generations_.end(), 0);
      generation_ = 1;
    }
    if (cells_.empty()) rehash(kInitialSlots);
  }
  std::uint8_t& operator[](const NativeMolaGrid::Cell& k) {
    if (2 * (count_ + 1) > cells_.size()) rehash(2 * cells_.size());
    const std::size_t mask = cells_.size() - 1;
    std::size_t pos = CellHash()(k) & mask;
    while (generations_[pos] == generation_) {
      if (CellEqual()(cells_[pos], k)) return states_[pos];
      pos = (pos + 1) & mask;
    }
    generations_[pos] = generation_;
    cells_[pos] = k;
    states_[pos] = 0;
    ++count_;
    return states_[pos];
  }

 private:
  void rehash(std::size_t wanted) {
    std::size_t capacity = 64;
    while (capacity < wanted) capacity *= 2;
    std::vector<NativeMolaGrid::Cell> cells(capacity);
    std::vector<std::uint32_t> generations(capacity, 0);
    std::vector<std::uint8_t> states(capacity, 0);
    for (std::size_t i = 0; i < cells_.size(); ++i) {
      if (generations_[i] != generation_) continue;
      std::size_t pos = CellHash()(cells_[i]) & (capacity - 1);
      while (generations[pos] == generation_) pos = (pos + 1) & (capacity - 1);
      generations[pos] = generation_;
      cells[pos] = cells_[i];
      states[pos] = states_[i];
    }
    cells_.swap(cells);
    generations_.swap(generations);
    states_.swap(states);
  }
  std::vector<NativeMolaGrid::Cell> cells_;
  std::vector<std::uint32_t> generations_;
  std::vector<std::uint8_t> states_;
  std::uint32_t generation_ = 0;
  std::size_t count_ = 0;
};

double pointSegmentDistance2(const Eigen::Vector2d& p, const Eigen::Vector2d& a,
                             const Eigen::Vector2d& b) {
  const auto d = b - a;
  const double n = d.squaredNorm();
  const double t = n <= 1e-24 ? 0.0 : std::clamp((p - a).dot(d) / n, 0.0, 1.0);
  return (p - (a + t * d)).squaredNorm();
}
double segmentCellDistance2(const Eigen::Vector2d& a, const Eigen::Vector2d& b,
                            const Eigen::Vector2d& c, double h) {
  const Eigen::Vector2d lo = c - Eigen::Vector2d::Constant(h),
                        hi = c + Eigen::Vector2d::Constant(h);
  double first = 0, last = 1;
  const auto d = b - a;
  bool intersects = true;
  for (int q = 0; q < 2; ++q) {
    if (std::abs(d[q]) <= 1e-15) {
      if (a[q] < lo[q] || a[q] > hi[q]) intersects = false;
    } else {
      double x = (lo[q] - a[q]) / d[q], y = (hi[q] - a[q]) / d[q];
      if (x > y) std::swap(x, y);
      first = std::max(first, x);
      last = std::min(last, y);
      if (first > last) intersects = false;
    }
  }
  if (intersects) return 0;
  double best = std::numeric_limits<double>::infinity();
  for (double x : {lo.x(), hi.x()})
    for (double y : {lo.y(), hi.y()})
      best = std::min(best, pointSegmentDistance2({x, y}, a, b));
  auto pd = [&](const Eigen::Vector2d& p) {
    auto o = (lo - p).cwiseMax(0.0) + (p - hi).cwiseMax(0.0);
    return o.squaredNorm();
  };
  return std::min({best, pd(a), pd(b)});
}
}  // namespace

namespace {
std::atomic<std::uint64_t> next_tile_serial{1};

/// Whether each free cell of a tile lies in a free run standing on one of
/// its occupied cells, as the coverage summary reads its supports.
std::vector<bool> knownSupportOf(const NativeMolaGrid::Tile& tile) {
  using Cell = NativeMolaGrid::Cell;
  std::vector<bool> known(tile.free.size(), false);
  Cell previous{};
  bool have_previous = false, previous_free = false, run_has_support = false;
  for (std::size_t i = 0; i < tile.free.size(); ++i) {
    const Cell& cell = tile.free[i];
    if (have_previous && !(previous < cell)) continue;  // Duplicate native record.
    const bool consecutive = have_previous && previous_free &&
        previous.x == cell.x && previous.y == cell.y &&
        previous.z != std::numeric_limits<std::int64_t>::max() &&
        previous.z + 1 == cell.z;
    previous = cell;
    have_previous = true;
    previous_free = tile.cell_index.status(cell, tile.occupied, tile.free) == 1;
    if (!previous_free) continue;
    if (!consecutive) {
      run_has_support = false;
      const auto* span = tile.column_index.find(cell.x, cell.y);
      if (span && span->occupied_begin != span->occupied_end &&
          cell.z != std::numeric_limits<std::int64_t>::min()) {
        const auto begin = tile.occupied.begin() + span->occupied_begin;
        auto below = std::lower_bound(begin, tile.occupied.begin() + span->occupied_end, cell);
        run_has_support = below != begin && (--below)->z == cell.z - 1;
      }
    }
    // A supported free voxel's centre is always above its floor's surface.
    known[i] = run_has_support;
  }
  return known;
}
}  // namespace

NativeMolaGrid::TileKey NativeMolaGrid::tileOf(std::int64_t x, std::int64_t y) {
  const auto down = [](std::int64_t v) {
    std::int64_t q = v / kTileColumns;
    if (v % kTileColumns < 0) --q;
    return q;
  };
  return {down(x), down(y)};
}

NativeMolaGrid::NativeMolaGrid(double r, std::vector<Cell> o,
                               std::vector<Cell> f, std::vector<Surface> s,
                               Tiles* reuse,
                               const std::function<void()>& checkpoint)
    : resolution_(r) {
  struct Bucket {
    std::vector<Cell> occupied, free;
    std::vector<std::pair<Cell, double>> surfaces;
  };
  std::unordered_map<TileKey, Bucket, TileKeyHash> buckets;
  const auto spread = [&](std::vector<Cell>& cells, std::vector<Cell> Bucket::*member) {
    Bucket* bucket = nullptr;
    TileKey last;
    for (const auto& cell : cells) {
      const auto key = tileOf(cell.x, cell.y);
      if (!bucket || !(key == last)) {
        bucket = &buckets[key];
        last = key;
      }
      (bucket->*member).push_back(cell);
    }
    std::vector<Cell>().swap(cells);
  };
  spread(o, &Bucket::occupied);
  spread(f, &Bucket::free);
  for (const auto& v : s)
    if (std::isfinite(v.max_z))
      buckets[tileOf(v.cell.x, v.cell.y)].surfaces.emplace_back(v.cell, v.max_z);
  std::vector<Surface>().swap(s);
  tiles_.reserve(buckets.size());
  std::size_t built = 0;
  for (auto& [key, bucket] : buckets) {
    if (!std::is_sorted(bucket.occupied.begin(), bucket.occupied.end()))
      std::sort(bucket.occupied.begin(), bucket.occupied.end());
    if (!std::is_sorted(bucket.free.begin(), bucket.free.end()))
      std::sort(bucket.free.begin(), bucket.free.end());
    // Keep each cell's highest surface.
    auto& surfaces = bucket.surfaces;
    std::sort(surfaces.begin(), surfaces.end(), [](const auto& a, const auto& b) {
      return a.first < b.first || (a.first == b.first && a.second > b.second);
    });
    surfaces.erase(std::unique(surfaces.begin(), surfaces.end(),
                               [](const auto& a, const auto& b) { return a.first == b.first; }),
                   surfaces.end());
    if (reuse) {
      const auto found = reuse->find(key);
      if (found != reuse->end() && found->second->occupied == bucket.occupied &&
          found->second->free == bucket.free && found->second->surface_max_z == surfaces) {
        tiles_.emplace(key, found->second);
        ++shared_tiles_;
        continue;
      }
    }
    // Every build makes at least one tile, so an interrupted install resumes.
    if (built++ > 0 && checkpoint) checkpoint();
    auto tile = std::make_shared<Tile>();
    tile->serial = next_tile_serial.fetch_add(1, std::memory_order_relaxed);
    tile->occupied = std::move(bucket.occupied);
    tile->free = std::move(bucket.free);
    tile->surface_max_z = std::move(surfaces);
    tile->cell_index.build(tile->occupied, tile->free);
    tile->column_index.build(tile->occupied, tile->free);
    tile->known_support = knownSupportOf(*tile);
    tiles_.emplace(key, tile);
    if (reuse) (*reuse)[key] = tile;
  }
}
const NativeMolaGrid::Tile* NativeMolaGrid::tile(std::int64_t x, std::int64_t y) const {
  const auto found = tiles_.find(tileOf(x, y));
  return found == tiles_.end() ? nullptr : found->second.get();
}
bool NativeMolaGrid::column(std::int64_t x, std::int64_t y, ColumnView& view) const {
  const Tile* t = tile(x, y);
  if (t == nullptr) return false;
  const auto* span = t->column_index.find(x, y);
  if (span == nullptr) return false;
  view = {t->occupied.data() + span->occupied_begin, t->occupied.data() + span->occupied_end,
          t->free.data() + span->free_begin, t->free.data() + span->free_end};
  return true;
}
const double* NativeMolaGrid::surfaceMaxZ(const Cell& k) const {
  const Tile* t = tile(k.x, k.y);
  if (t == nullptr) return nullptr;
  const auto found = std::lower_bound(
      t->surface_max_z.begin(), t->surface_max_z.end(), k,
      [](const std::pair<Cell, double>& item, const Cell& key) { return item.first < key; });
  return found != t->surface_max_z.end() && found->first == k ? &found->second : nullptr;
}
bool NativeMolaGrid::knownSupport(const Cell& k) const {
  const Tile* t = tile(k.x, k.y);
  if (t == nullptr) return false;
  const auto* span = t->column_index.find(k.x, k.y);
  if (span == nullptr) return false;
  const auto end = t->free.begin() + span->free_end;
  const auto found = std::lower_bound(t->free.begin() + span->free_begin, end, k.z,
      [](const Cell& item, std::int64_t z) { return item.z < z; });
  return found != end && found->z == k.z && t->known_support[found - t->free.begin()];
}
bool NativeMolaGrid::key(const Eigen::Vector3d& p, Cell& k) const {
  VoxelIndex v;
  if (!voxelIndexOf(p, resolution_, v)) return false;
  k = {v.x, v.y, v.z};
  return true;
}
Eigen::Vector3d NativeMolaGrid::center(const Cell& k) const {
  return resolution_ * (Eigen::Vector3d(double(k.x), double(k.y), double(k.z)) +
                        Eigen::Vector3d::Constant(.5));
}
VoxelStatus NativeMolaGrid::status(const Cell& k) const {
  const Tile* t = tile(k.x, k.y);
  if (t == nullptr) return VoxelStatus::kUnknown;
  switch (t->cell_index.status(k, t->occupied, t->free)) {
    case 2: return VoxelStatus::kOccupied;
    case 1: return VoxelStatus::kFree;
    default: return VoxelStatus::kUnknown;
  }
}
bool NativeMolaGrid::getAxisAlignedXYCellCenter(const Eigen::Vector2d& p,
                                                Eigen::Vector2d& c) const {
  Cell k;
  if (!key({p.x(), p.y(), 0}, k)) return false;
  c = resolution_ * (Eigen::Vector2d(double(k.x), double(k.y)) +
                     Eigen::Vector2d::Constant(.5));
  return c.allFinite();
}
VoxelStatus NativeMolaGrid::getVoxelStatus(const Eigen::Vector3d& p) const {
  Cell k;
  return key(p, k) ? status(k) : VoxelStatus::kUnknown;
}

template <class F>
bool NativeMolaGrid::walk(const Eigen::Vector3d& a, const Eigen::Vector3d& b,
                          F visit) const {
  std::size_t visited = 0;
  return walkVoxels(a, b, resolution_, kMaxWork, [&](const VoxelIndex& v) {
    if ((visited++ & 63u) == 0) planningCheckpoint();
    return visit(Cell{v.x, v.y, v.z});
  });
}
VoxelStatus NativeMolaGrid::getRayStatus(const Eigen::Vector3d& a,
                                         const Eigen::Vector3d& b,
                                         bool u) const {
  Eigen::Vector3d e;
  return getRayStatus(a, b, u, e);
}
VoxelStatus NativeMolaGrid::columnStatus(const Cell& k,
                                         ColumnCursor& cursor) const {
  if (!cursor.valid || cursor.x != k.x || cursor.y != k.y) {
    cursor.valid = true;
    cursor.x = k.x;
    cursor.y = k.y;
    cursor.found = column(k.x, k.y, cursor.view);
  }
  if (!cursor.found) return VoxelStatus::kUnknown;
  const auto below = [](const Cell& cell, std::int64_t z) { return cell.z < z; };
  const auto& view = cursor.view;
  const Cell* o = std::lower_bound(view.o_begin, view.o_end, k.z, below);
  if (o != view.o_end && o->z == k.z) return VoxelStatus::kOccupied;
  const Cell* f = std::lower_bound(view.f_begin, view.f_end, k.z, below);
  if (f != view.f_end && f->z == k.z) return VoxelStatus::kFree;
  return VoxelStatus::kUnknown;
}

VoxelStatus NativeMolaGrid::getRayStatus(const Eigen::Vector3d& a,
                                         const Eigen::Vector3d& b, bool u,
                                         Eigen::Vector3d& e) const {
  VoxelStatus out = VoxelStatus::kFree;
  e = b;
  // A ray down a column, as ground rays are, reads one column's sorted cells
  // rather than hashing each voxel; the status is the same either way.
  ColumnCursor cursor;
  if (!walk(a, b, [&](const Cell& k) {
        auto s = columnStatus(k, cursor);
        if (s == VoxelStatus::kOccupied || (u && s == VoxelStatus::kUnknown)) {
          out = s;
          e = center(k);
          return false;
        }
        return true;
      })) {
    e = a;
    return VoxelStatus::kUnknown;
  }
  return out;
}
VoxelStatus NativeMolaGrid::getGroundRayStatus(const Eigen::Vector3d& a,
                                               const Eigen::Vector3d& b, bool u,
                                               Eigen::Vector3d& e) const {
  auto s = getRayStatus(a, b, u, e);
  if (s == VoxelStatus::kOccupied) {
    Cell k;
    if (key(e, k))
      if (const double* surface = surfaceMaxZ(k)) e.z() = *surface;
  }
  return s;
}

namespace {
// An OBB translated along a segment, minus a voxel cube, is a zonotope.
// Its facet normals are the pairwise cross products of its generators:
// three body axes, three voxel axes and the translation. SAT on these axes
// is exact for the complete continuous sweep (not sampled poses or AABBs).
class BoxVoxelSweep {
 public:
  BoxVoxelSweep(const Eigen::Matrix3d& rotation, const Eigen::Vector3d& size,
                const Eigen::Vector3d& delta, double resolution) {
    std::vector<Eigen::Vector3d> generators;
    for (int i = 0; i < 3; ++i) {
      generators.push_back(rotation.col(i) * (size[i] / 2));
      generators.push_back(Eigen::Vector3d::Unit(i) * (resolution / 2));
    }
    generators.push_back(delta / 2);
    for (std::size_t i = 0; i < generators.size(); ++i) {
      for (std::size_t j = i + 1; j < generators.size(); ++j) {
        Eigen::Vector3d axis = generators[i].cross(generators[j]);
        const double norm = axis.norm();
        if (norm < 1e-14) continue;
        axis /= norm;
        double reach = 0;
        for (const auto& g : generators) reach += std::abs(axis.dot(g));
        axes_.push_back({axis, reach});
      }
    }
  }
  bool meets(const Eigen::Vector3d& offset, bool positive_volume) const {
    for (const auto& axis : axes_) {
      const double overlap = axis.second - std::abs(axis.first.dot(offset));
      if (positive_volume ? overlap <= 1e-9 : overlap < -1e-9) return false;
    }
    return true;
  }
 private:
  std::vector<std::pair<Eigen::Vector3d, double>> axes_;
};
}  // namespace

bool NativeMolaGrid::aerialRootRecoveryTraversable(
    const Eigen::Vector3d& start, const Eigen::Vector3d& end,
    const Eigen::Vector3d& size) const {
  std::size_t exempted = 0;
  return aerialRootRecovery(start, end, size, Eigen::Matrix3d::Identity(), exempted);
}

bool NativeMolaGrid::aerialRootRecovery(
    const Eigen::Vector3d& start, const Eigen::Vector3d& end,
    const Eigen::Vector3d& size, const Eigen::Matrix3d& rotation,
    std::size_t& exempted_cells) const {
  exempted_cells = 0;
  if (!start.allFinite() || !end.allFinite() || !size.allFinite() ||
      (size.array() <= 0).any() || !rotation.allFinite() ||
      !(rotation.transpose() * rotation).isApprox(Eigen::Matrix3d::Identity(), 1e-9) ||
      std::abs(rotation.determinant() - 1.0) > 1e-9 ||
      !std::isfinite(resolution_) || resolution_ <= 0) return false;
  const Eigen::Vector3d delta = end - start;
  if (!delta.allFinite() || !std::isfinite(delta.norm()) || delta.norm() < 1e-9)
    return false;
  const Eigen::Vector3d aabb = rotation.cwiseAbs() * size;
  const Eigen::Vector3d lo = start.cwiseMin(end) - aabb / 2;
  const Eigen::Vector3d hi = start.cwiseMax(end) + aabb / 2;
  Cell first, last;
  if (!key(lo - Eigen::Vector3d::Constant(1e-9), first) ||
      !key(hi + Eigen::Vector3d::Constant(1e-9), last)) return false;
  // Bound all enumerated cells, including free air, before entering a loop.
  constexpr long double kMaxRecoveryCells = 65536;
  const long double work = (static_cast<long double>(last.x) - first.x + 1) *
                           (static_cast<long double>(last.y) - first.y + 1) *
                           (static_cast<long double>(last.z) - first.z + 1);
  if (work <= 0 || work > kMaxRecoveryCells) return false;
  if (getStrictBoxStatus(end, aabb) != VoxelStatus::kFree) return false;
  const BoxVoxelSweep root(rotation, size, Eigen::Vector3d::Zero(), resolution_);
  const BoxVoxelSweep sweep(rotation, size, delta, resolution_);
  const Eigen::Vector3d midpoint = start + delta / 2;
  std::size_t exempted = 0;
  for (auto x = first.x; x <= last.x; ++x)
    for (auto y = first.y; y <= last.y; ++y)
      for (auto z = first.z; z <= last.z; ++z) {
        const Cell cell{x, y, z};
        const Eigen::Vector3d c = center(cell);
        if (!sweep.meets(c - midpoint, false)) continue;
        const auto st = status(cell);
        if (st == VoxelStatus::kFree) continue;
        if (st != VoxelStatus::kOccupied || !root.meets(c - start, true))
          return false;
        if (++exempted > 16) return false;
        const Eigen::Vector3d half = Eigen::Vector3d::Constant(resolution_ / 2);
        const Eigen::Vector3d closest = start.cwiseMax(c - half).cwiseMin(c + half);
        // Squared distance to a convex voxel is convex along a line. A
        // positive initial derivative guarantees strictly increasing distance
        // throughout the segment. Tangential/inward/centre-in-voxel starts fail.
        if ((start - closest).dot(delta) <= 1e-9) return false;
      }
  if (exempted == 0) return false;
  exempted_cells = exempted;
  return true;
}

VoxelStatus NativeMolaGrid::box(const Eigen::Vector3d& c,
                                const Eigen::Vector3d& s, bool unknown,
                                bool measured) const {
  if (!c.allFinite() || !s.allFinite() || (s.array() < 0).any())
    return VoxelStatus::kUnknown;
  const Eigen::Vector3d lo = c - s * .5;
  const Eigen::Vector3d hi = c + s * .5;
  Cell first, last;
  if (!key(lo - Eigen::Vector3d::Constant(1e-12), first) ||
      !key(hi + Eigen::Vector3d::Constant(1e-12), last))
    return VoxelStatus::kUnknown;
  const long double work = static_cast<long double>(last.x - first.x + 1) *
                           static_cast<long double>(last.y - first.y + 1) *
                           static_cast<long double>(last.z - first.z + 1);
  if (work > kMaxWork) return VoxelStatus::kUnknown;
  // Column by column: the cells of a column lie together, sorted by z, in
  // occupied_ and in free_ (column_index_). The verdict is the voxel-by-
  // voxel one: any occupied cell not relieved by its measured surface is
  // kOccupied; otherwise, with `unknown`, any cell in neither list (a z the
  // column's known cells do not cover) is kUnknown.
  const std::int64_t span = last.z - first.z + 1;
  const auto below = [](const Cell& cell, std::int64_t z) { return cell.z < z; };
  bool saw_unknown = false;
  for (auto x = first.x; x <= last.x; ++x)
    for (auto y = first.y; y <= last.y; ++y) {
      planningCheckpoint();
      ColumnView column;
      if (!this->column(x, y, column)) {
        saw_unknown = true;
        continue;
      }
      const Cell* o = std::lower_bound(column.o_begin, column.o_end, first.z, below);
      const Cell* const o_end = column.o_end;
      const Cell* f = column.f_begin;
      const Cell* const f_end = column.f_end;
      if (unknown && !saw_unknown) f = std::lower_bound(f, f_end, first.z, below);
      else f = f_end;
      std::int64_t known = 0;
      std::int64_t last_known = std::numeric_limits<std::int64_t>::min();
      for (;;) {
        const bool have_o = o != o_end && o->z <= last.z;
        const bool have_f = f != f_end && f->z <= last.z;
        if (!have_o && !have_f) break;
        std::int64_t z;
        if (have_o && (!have_f || o->z <= f->z)) {
          if (measured) {
            const double* surface = surfaceMaxZ(*o);
            if (surface == nullptr || !(*surface < lo.z() - 1e-12))
              return VoxelStatus::kOccupied;
          } else {
            return VoxelStatus::kOccupied;
          }
          z = o->z;
          ++o;
        } else {
          z = f->z;
          ++f;
        }
        if (z != last_known) {
          ++known;
          last_known = z;
        }
      }
      if (unknown && !saw_unknown && known < span) saw_unknown = true;
    }
  return unknown && saw_unknown ? VoxelStatus::kUnknown : VoxelStatus::kFree;
}
VoxelStatus NativeMolaGrid::getBoxStatus(const Eigen::Vector3d& c,
                                         const Eigen::Vector3d& s,
                                         bool u) const {
  return box(c, s, u, !u);
}
VoxelStatus NativeMolaGrid::getStrictBoxStatus(const Eigen::Vector3d& c,
                                               const Eigen::Vector3d& s) const {
  return box(c, s, true, false);
}
VoxelStatus NativeMolaGrid::path(const Eigen::Vector3d& a,
                                 const Eigen::Vector3d& b,
                                 const Eigen::Vector3d& s, bool u,
                                 bool measured) const {
  if (!a.allFinite() || !b.allFinite() || !s.allFinite() ||
      (s.array() < 0).any())
    return VoxelStatus::kUnknown;
  double n_d = std::max(1.0, std::ceil((b - a).norm() / resolution_));
  if (!std::isfinite(n_d) || n_d > double(kMaxWork))
    return VoxelStatus::kUnknown;
  auto step = (b - a) / n_d;
  auto swept = s + step.cwiseAbs();
  long double cells = 1;
  for (int axis = 0; axis < 3; ++axis)
    cells *= std::ceil(swept[axis] / resolution_) + 3.0;
  if (cells * n_d > kMaxWork) return VoxelStatus::kUnknown;
  for (std::uint64_t i = 0; i < std::uint64_t(n_d); ++i) {
    planningCheckpoint();
    auto st = box(a + (double(i) + .5) * step, swept, u, measured);
    if (st != VoxelStatus::kFree) return st;
  }
  return VoxelStatus::kFree;
}
VoxelStatus NativeMolaGrid::getPathStatus(const Eigen::Vector3d& a,
                                          const Eigen::Vector3d& b,
                                          const Eigen::Vector3d& s,
                                          bool u) const {
  return path(a, b, s, u, !u);
}
VoxelStatus NativeMolaGrid::getOccupiedOnlyPathStatus(
    const Eigen::Vector3d& a, const Eigen::Vector3d& b,
    const Eigen::Vector3d& s) const {
  // Unknown air is allowed, not measured-surface relief of occupied voxels.
  return path(a, b, s, false, false);
}
VoxelStatus NativeMolaGrid::getStrictPathStatus(
    const Eigen::Vector3d& a, const Eigen::Vector3d& b,
    const Eigen::Vector3d& s) const {
  return path(a, b, s, true, false);
}

namespace {
// An upright box aligned with the grid, swept along a segment, meets a
// voxel exactly when the segment meets the voxel grown by half the box:
// the Minkowski sum of two axis-aligned boxes is one. Touching counts.
bool segmentMeetsBox(const Eigen::Vector3d& a, const Eigen::Vector3d& b,
                     const Eigen::Vector3d& lo, const Eigen::Vector3d& hi) {
  double first = 0, last = 1;
  for (int q = 0; q < 3; ++q) {
    const double d = b[q] - a[q];
    if (std::abs(d) <= 1e-15) {
      if (a[q] < lo[q] || a[q] > hi[q]) return false;
      continue;
    }
    double x = (lo[q] - a[q]) / d, y = (hi[q] - a[q]) / d;
    if (x > y) std::swap(x, y);
    first = std::max(first, x);
    last = std::min(last, y);
    if (first > last) return false;
  }
  return true;
}
}  // namespace

VoxelStatus NativeMolaGrid::getSweptBoxStatus(const Eigen::Vector3d& a,
                                              const Eigen::Vector3d& b,
                                              const Eigen::Vector3d& s,
                                              bool unknown,
                                              bool measured) const {
  if (!a.allFinite() || !b.allFinite() || !s.allFinite() ||
      (s.array() < 0).any())
    return VoxelStatus::kUnknown;
  const double n_d = std::max(1.0, std::ceil((b - a).norm() / resolution_));
  if (!std::isfinite(n_d) || n_d > double(kMaxWork)) return VoxelStatus::kUnknown;
  const Eigen::Vector3d step = (b - a) / n_d;
  long double cells = 1;
  for (int axis = 0; axis < 3; ++axis)
    cells *= std::ceil((s[axis] + std::abs(step[axis])) / resolution_) + 3.0;
  if (cells * n_d > kMaxWork) return VoxelStatus::kUnknown;
  const Eigen::Vector3d grow =
      (s + Eigen::Vector3d::Constant(resolution_)) * .5 +
      Eigen::Vector3d::Constant(1e-12);
  for (std::uint64_t i = 0; i < std::uint64_t(n_d); ++i) {
    // One step of the sweep at a time: the union of the steps' exact
    // sweeps is the segment's, and each enumerates only its own cells.
    const Eigen::Vector3d p = a + double(i) * step, q = p + step;
    const Eigen::Vector3d lo = p.cwiseMin(q) - s * .5;
    const Eigen::Vector3d hi = p.cwiseMax(q) + s * .5;
    Cell first, last;
    if (!key(lo - Eigen::Vector3d::Constant(1e-12), first) ||
        !key(hi + Eigen::Vector3d::Constant(1e-12), last))
      return VoxelStatus::kUnknown;
    bool saw_unknown = false;
    for (auto x = first.x; x <= last.x; ++x)
      for (auto y = first.y; y <= last.y; ++y)
        for (auto z = first.z; z <= last.z; ++z) {
          const Cell k{x, y, z};
          const VoxelStatus st = status(k);
          if (st == VoxelStatus::kFree) continue;
          const Eigen::Vector3d c = center(k);
          if (!segmentMeetsBox(p, q, c - grow, c + grow)) continue;
          if (st == VoxelStatus::kOccupied) {
            if (measured) {
              const double* surface = surfaceMaxZ(k);
              if (surface != nullptr && *surface < lo.z() - 1e-12)
                continue;
            }
            return st;
          }
          saw_unknown = true;
        }
    if (unknown && saw_unknown) return VoxelStatus::kUnknown;
  }
  return VoxelStatus::kFree;
}

VoxelStatus NativeMolaGrid::getOccupiedOnlyCylinderPathStatus(
    const Eigen::Vector3d& a, const Eigen::Vector3d& b, double radius,
    double height) const {
  if (!a.allFinite() || !b.allFinite() || !std::isfinite(radius) ||
      radius < 0 || !std::isfinite(height) || height < 0)
    return VoxelStatus::kUnknown;
  double n_d = std::max(1.0, std::ceil((b - a).norm() / resolution_));
  if (!std::isfinite(n_d) || n_d > double(kMaxWork))
    return VoxelStatus::kUnknown;
  auto step = (b - a) / n_d;
  std::uint64_t work = 0;
  const double half = resolution_ * .5;
  for (std::uint64_t i = 0; i < std::uint64_t(n_d); ++i) {
    planningCheckpoint();
    const Eigen::Vector3d p = a + double(i) * step;
    const Eigen::Vector3d q = p + step;
    Eigen::Vector3d lo(std::min(p.x(), q.x()) - radius,
                       std::min(p.y(), q.y()) - radius,
                       std::min(p.z(), q.z()) - height * .5),
        hi(std::max(p.x(), q.x()) + radius, std::max(p.y(), q.y()) + radius,
           std::max(p.z(), q.z()) + height * .5);
    Cell first, last;
    if (!key(lo - Eigen::Vector3d::Constant(resolution_), first) ||
        !key(hi + Eigen::Vector3d::Constant(resolution_), last))
      return VoxelStatus::kUnknown;
    const long double count = static_cast<long double>(last.x - first.x + 1) *
                              static_cast<long double>(last.y - first.y + 1) *
                              static_cast<long double>(last.z - first.z + 1);
    if (count > kMaxWork - work) return VoxelStatus::kUnknown;
    work += std::uint64_t(count);
    for (auto x = first.x; x <= last.x; ++x)
      for (auto y = first.y; y <= last.y; ++y)
        for (auto z = first.z; z <= last.z; ++z) {
          Cell k{x, y, z};
          if (status(k) != VoxelStatus::kOccupied) continue;
          auto cc = center(k);
          if (segmentCellDistance2(p.head<2>(), q.head<2>(), cc.head<2>(),
                                   half) > (radius + 1e-12) * (radius + 1e-12))
            continue;
          double top = cc.z() + half;
          if (const double* surface = surfaceMaxZ(k)) top = std::min(top, *surface);
          if (top < lo.z() - 1e-12 || cc.z() - half > hi.z() + 1e-12) continue;
          return VoxelStatus::kOccupied;
        }
  }
  return VoxelStatus::kFree;
}

void NativeMolaGrid::getScanStatus(
    const Eigen::Vector3d& p, const std::vector<Eigen::Vector3d>& ends,
    GainCounts& g, std::vector<std::pair<Eigen::Vector3d, VoxelStatus>>& log,
    const SensorModel&) {
  g = {};
  for (const auto& e : ends) {
    planningCheckpoint();
    const bool valid = walk(p, e, [&](const Cell& k) {
      const auto s = status(k);
      log.emplace_back(center(k), s);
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

void NativeMolaGrid::getScanStatusIterative(
    const Eigen::Vector3d& p, const std::vector<Eigen::Vector3d>& ends,
    GainCounts& g, std::vector<std::pair<Eigen::Vector3d, VoxelStatus>>& log,
    const SensorModel&) {
  scanUnique(p, ends, g, log);
}
void NativeMolaGrid::getScanStatusInBounds(
    const Eigen::Vector3d& p, const std::vector<Eigen::Vector3d>& ends,
    GainCounts& g, std::vector<std::pair<Eigen::Vector3d, VoxelStatus>>& log,
    const SensorModel&, const ScanBounds& bounds) {
  scanUnique(p, ends, g, log, &bounds);
}
void NativeMolaGrid::scanUnique(
    const Eigen::Vector3d& p, const std::vector<Eigen::Vector3d>& ends,
    GainCounts& g,
    std::vector<std::pair<Eigen::Vector3d, VoxelStatus>>& log,
    const ScanBounds* bounds) const {
  g = {};
  // A cell's status is decided on its first visit; a later ray only needs
  // to know whether it passes.
  enum : std::uint8_t { kNew = 0, kCounted, kCountedOccupied };
  thread_local ScanCells cells;
  cells.reset();
  // Preserve original endpoints and DDA arithmetic: shortening a ray changes
  // floating-point edge/corner ties and can change even in-band counts.
  // Half a cube diagonal covers the offset from its centre to a touched ray.
  const double padding = std::sqrt(3.0) * 0.5 * resolution_ + 1e-6;
  const Eigen::Vector3d start = bounds ? bounds->bounds_from_map * p : p;
  for (const auto& e : ends) {
    planningCheckpoint();
    const Eigen::Vector3d direction = e - p;
    double stop_projection = std::numeric_limits<double>::infinity();
    if (bounds && p.allFinite() && e.allFinite()) {
      const Eigen::Vector3d delta = bounds->bounds_from_map.linear() * direction;
      double first = 0, last = 1;
      for (int axis = 0; axis < 3; ++axis) {
        const double low = bounds->low[axis] - padding;
        const double high = bounds->high[axis] + padding;
        if (delta[axis] == 0) {
          if (start[axis] < low || start[axis] > high) last = -1;
        } else {
          double a = (low - start[axis]) / delta[axis];
          double b = (high - start[axis]) / delta[axis];
          if (a > b) std::swap(a, b);
          first = std::max(first, a);
          last = std::min(last, b);
        }
      }
      if (first > last) continue;
      // Retain another half-diagonal for the centre/line offset at the stop
      // test, including cells visited in any order at a DDA corner tie.
      stop_projection = last * direction.squaredNorm() + padding * direction.norm();
    }
    ++g.rays_cast;
    auto visit = [&](const Cell& k) {
      ++g.voxel_visits;
      if (bounds && direction.dot(center(k) - p) > stop_projection) return false;
      std::uint8_t& state = cells[k];
      if (state != kNew) return state == kCounted;
      const auto s = status(k);
      state = s == VoxelStatus::kOccupied ? kCountedOccupied : kCounted;
      log.emplace_back(center(k), s);
      if (s == VoxelStatus::kOccupied)
        ++g.occupied;
      else if (s == VoxelStatus::kUnknown)
        ++g.unknown;
      else
        ++g.free;
      return s != VoxelStatus::kOccupied;
    };
    // The pruned walk keeps the throttle contract: the per-ray check above
    // precedes its first voxel, then one check at most every 64 visits.
    // Unlike walk(), it does not check again at the first voxel: short band
    // rays (~24 visits) made that double check ~7% of a room request.
    std::size_t visited = 0;
    const bool valid = bounds
        ? walkScanVoxels(p, e, resolution_, kMaxWork,
                         [&](const VoxelIndex& k) {
                           if ((++visited & 63u) == 0) planningCheckpoint();
                           return visit(Cell{k.x, k.y, k.z});
                         })
        : walk(p, e, visit);
    if (!valid) {
      ++g.unknown;
      log.emplace_back(p, VoxelStatus::kUnknown);
    }
  }
}
void NativeMolaGrid::extractLocalMap(const Eigen::Vector3d& c,
                                     const Eigen::Vector3d& s,
                                     std::vector<Eigen::Vector3d>& o,
                                     std::vector<Eigen::Vector3d>& f) {
  o.clear();
  f.clear();
  cellsWhere(true, [&](const Eigen::Vector3d& p) {
    return ((p - c).array().abs() <= s.array() * .5).all();
  }, o);
  cellsWhere(false, [&](const Eigen::Vector3d& p) {
    return ((p - c).array().abs() <= s.array() * .5).all();
  }, f);
}
void NativeMolaGrid::extractLocalMapAlongAxis(const Eigen::Vector3d& c,
                                              const Eigen::Vector3d& axis,
                                              const Eigen::Vector3d& s,
                                              std::vector<Eigen::Vector3d>& o,
                                              std::vector<Eigen::Vector3d>& f) {
  const double radius = s.norm();
  extractLocalMap(c, Eigen::Vector3d::Constant(radius), o, f);
  const Eigen::Vector3d direction =
      axis.norm() > 1e-9 ? axis.normalized() : Eigen::Vector3d::UnitX();
  const Eigen::Matrix3d frame =
      Eigen::Quaterniond::FromTwoVectors(Eigen::Vector3d::UnitX(), direction)
          .toRotationMatrix();
  auto outside = [&](const Eigen::Vector3d& p) {
    return ((frame.transpose() * (p - c)).array().abs() > s.array() * .5).any();
  };
  o.erase(std::remove_if(o.begin(), o.end(), outside), o.end());
  f.erase(std::remove_if(f.begin(), f.end(), outside), f.end());
}
void NativeMolaGrid::getLocalPointcloud(const Eigen::Vector3d& c, double range,
                                        double,
                                        std::vector<Eigen::Vector3d>& points,
                                        bool include_free) {
  points.clear();
  if (!c.allFinite() || !std::isfinite(range) || range < 0) return;
  const auto near = [&](const Eigen::Vector3d& p) { return (p - c).norm() <= range; };
  cellsWhere(true, near, points);
  std::vector<Eigen::Vector3d> free_points;
  if (include_free) cellsWhere(false, near, free_points);
  points.insert(points.end(), free_points.begin(), free_points.end());
}
template <class F>
void NativeMolaGrid::cellsWhere(bool occupied, F inside,
                                std::vector<Eigen::Vector3d>& out) const {
  std::vector<Cell> cells;
  for (const auto& entry : tiles_)
    for (const auto& k : occupied ? entry.second->occupied : entry.second->free)
      if (inside(center(k))) cells.push_back(k);
  std::sort(cells.begin(), cells.end());
  out.clear();
  for (const auto& k : cells) out.push_back(center(k));
}
void NativeMolaGrid::getFreeSpacePointCloud(
    const std::vector<Eigen::Vector3d>& ends, const StateVec& s,
    std::vector<Eigen::Vector3d>& p) {
  p.clear();
  for (const auto& e : ends)
    walk(s.head<3>(), e, [&](const Cell& k) {
      auto st = status(k);
      if (st == VoxelStatus::kFree) p.push_back(center(k));
      return st != VoxelStatus::kOccupied;
    });
}
}  // namespace mgg
