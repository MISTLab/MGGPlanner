#ifndef MGG_MAP_OCTOMAP_NATIVE_MOLA_GRID_H_
#define MGG_MAP_OCTOMAP_NATIVE_MOLA_GRID_H_

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <Eigen/Geometry>
#include "mgg_core/coverage_evidence.h"
#include <unordered_map>
#include <utility>
#include <vector>

#include "mgg_core/map_interface.h"
#include "mgg_map_octomap/cell_index.h"

namespace mgg {

/// Immutable, bounded adapter for the native SDMGRID1 ternary grid.
///
/// The grid is held in fixed tiles of kTileColumns x kTileColumns XY columns
/// (16 m at 0.2 m). A build given the previous grid's tiles shares every tile
/// whose cells did not change, so installing a generation costs one pass that
/// sorts the cells into tiles plus the tiles that changed, and the coverage
/// summary recomputes only tiles whose own or neighbouring cells changed.
class NativeMolaGrid final : public MapInterface {
 public:
  struct Cell {
    std::int64_t x = 0, y = 0, z = 0;
    friend bool operator<(const Cell& a, const Cell& b) {
      if (a.x != b.x) return a.x < b.x;
      if (a.y != b.y) return a.y < b.y;
      return a.z < b.z;
    }
    friend bool operator==(const Cell& a, const Cell& b) {
      return a.x == b.x && a.y == b.y && a.z == b.z;
    }
  };
  struct Surface {
    Cell cell;
    double max_z = 0.0;
  };
  static constexpr std::int64_t kTileColumns = 80;
  struct TileKey {
    std::int64_t x = 0, y = 0;
    friend bool operator==(const TileKey& a, const TileKey& b) {
      return a.x == b.x && a.y == b.y;
    }
  };
  struct TileKeyHash {
    std::size_t operator()(const TileKey& key) const {
      return std::size_t(std::uint64_t(key.x) * 0x9e3779b97f4a7c15ULL ^
                         std::uint64_t(key.y) * 0xc2b2ae3d27d4eb4fULL);
    }
  };
  struct CoveragePart;
  /// One tile's cells; immutable once built, shared between grids.
  struct Tile {
    std::uint64_t serial = 0;  // Unique among the tiles this process built.
    std::vector<Cell> occupied, free;  // Sorted.
    /// The highest measured surface of each occupied cell that has one.
    std::vector<std::pair<Cell, double>> surface_max_z;  // Sorted by cell.
    /// Per free cell: it lies in a free run standing on an occupied cell.
    std::vector<bool> known_support;
    CellIndex<Cell> cell_index;
    ColumnIndex<Cell> column_index;
    /// This tile's coverage work under the neighbours it was computed with.
    mutable std::mutex coverage_mutex;
    mutable std::shared_ptr<const CoveragePart> coverage;
  };
  using Tiles = std::unordered_map<TileKey, std::shared_ptr<const Tile>, TileKeyHash>;

  /// `reuse`, when given, offers tiles to share and receives every tile this
  /// build makes, also when `checkpoint` (called before each tile it builds
  /// after the first) throws: a later build then resumes with those tiles.
  NativeMolaGrid(double resolution, std::vector<Cell> occupied,
                 std::vector<Cell> free, std::vector<Surface> surfaces,
                 Tiles* reuse = nullptr,
                 const std::function<void()>& checkpoint = {});
  const Tiles& tiles() const { return tiles_; }
  /// Tiles this grid shares with the `reuse` it was built from.
  std::size_t sharedTiles() const { return shared_tiles_; }
  // Complete observation summary; nullopt on invalid input or cancellation.
  // Targets are observed free voxel centers in the deployment frame. Tiles
  // summarised before a cancellation are kept for the next call.
  std::optional<CoverageEvidence> coverageEvidence(
      const CoverageRevision&, const Eigen::Isometry3d& deployment_from_component,
      double ground_interest_height_m = 2.0,
      const std::function<bool()>& expired = {},
      std::size_t min_frontier_columns = 1) const;
  double getResolution() const override { return resolution_; }
  bool getAxisAlignedXYCellCenter(const Eigen::Vector2d&,
                                  Eigen::Vector2d&) const override;
  bool getStatus() const override { return true; }
  VoxelStatus getVoxelStatus(const Eigen::Vector3d&) const override;
  VoxelStatus getRayStatus(const Eigen::Vector3d&, const Eigen::Vector3d&,
                           bool) const override;
  VoxelStatus getRayStatus(const Eigen::Vector3d&, const Eigen::Vector3d&, bool,
                           Eigen::Vector3d&) const override;
  VoxelStatus getGroundRayStatus(const Eigen::Vector3d&, const Eigen::Vector3d&,
                                 bool, Eigen::Vector3d&) const override;
  VoxelStatus getBoxStatus(const Eigen::Vector3d&, const Eigen::Vector3d&,
                           bool) const override;
  VoxelStatus getPathStatus(const Eigen::Vector3d&, const Eigen::Vector3d&,
                            const Eigen::Vector3d&, bool) const override;
  VoxelStatus getOccupiedOnlyPathStatus(const Eigen::Vector3d&,
                                         const Eigen::Vector3d&,
                                         const Eigen::Vector3d&) const override;
  VoxelStatus getOccupiedOnlyCylinderPathStatus(const Eigen::Vector3d&,
                                                const Eigen::Vector3d&, double,
                                                double) const override;
  VoxelStatus getStrictBoxStatus(const Eigen::Vector3d&,
                                 const Eigen::Vector3d&) const override;
  VoxelStatus getStrictPathStatus(const Eigen::Vector3d&,
                                  const Eigen::Vector3d&,
                                  const Eigen::Vector3d&) const override;
  /// The upright box `size`, aligned with this grid, swept exactly from
  /// `start` to `end` (no sampled poses, no growth by the step): occupied
  /// when a voxel it meets, touching included, is occupied; unknown when
  /// `unknown` and it meets an unknown one. `measured` lets a measured
  /// surface below the box's underside pass, as getBoxStatus does.
  VoxelStatus getSweptBoxStatus(const Eigen::Vector3d& start,
                                const Eigen::Vector3d& end,
                                const Eigen::Vector3d& size, bool unknown,
                                bool measured) const;
  bool aerialRootRecoveryTraversable(const Eigen::Vector3d&,
                                      const Eigen::Vector3d&,
                                      const Eigen::Vector3d&) const override;
  /// Exact translated OBB/voxel sweep in native coordinates. `rotation` maps
  /// the navigation planning-box axes into this grid, including pitch/roll.
  /// At most 16 positively intersecting root occupied cells may be left.
  bool aerialRootRecovery(const Eigen::Vector3d& start,
                          const Eigen::Vector3d& end,
                          const Eigen::Vector3d& size,
                          const Eigen::Matrix3d& rotation,
                          std::size_t& exempted_cells) const;
  void getScanStatus(const Eigen::Vector3d&,
                     const std::vector<Eigen::Vector3d>&, GainCounts&,
                     std::vector<std::pair<Eigen::Vector3d, VoxelStatus>>&,
                     const SensorModel&) override;
  void getScanStatusIterative(
      const Eigen::Vector3d&, const std::vector<Eigen::Vector3d>&, GainCounts&,
      std::vector<std::pair<Eigen::Vector3d, VoxelStatus>>&,
      const SensorModel&) override;
  void getScanStatusInBounds(
      const Eigen::Vector3d&, const std::vector<Eigen::Vector3d>&,
      GainCounts&, std::vector<std::pair<Eigen::Vector3d, VoxelStatus>>&,
      const SensorModel&, const ScanBounds&) override;

  bool augmentFreeBox(const Eigen::Vector3d&, const Eigen::Vector3d&) override {
    return false;
  }
  void augmentFreeFrustum() override {}
  void resetMap() override {}
  void extractLocalMap(const Eigen::Vector3d&, const Eigen::Vector3d&,
                       std::vector<Eigen::Vector3d>&,
                       std::vector<Eigen::Vector3d>&) override;
  void extractLocalMapAlongAxis(const Eigen::Vector3d&, const Eigen::Vector3d&,
                                const Eigen::Vector3d&,
                                std::vector<Eigen::Vector3d>&,
                                std::vector<Eigen::Vector3d>&) override;
  void getLocalPointcloud(const Eigen::Vector3d&, double, double,
                          std::vector<Eigen::Vector3d>&, bool = false) override;
  void getFreeSpacePointCloud(const std::vector<Eigen::Vector3d>&,
                              const StateVec&,
                              std::vector<Eigen::Vector3d>&) override;
  void setRaycastingParams(bool, double) override {}
  void setRobotRadius(double) override {}

 private:
  static constexpr std::uint64_t kMaxWork = 1u << 22;
  bool key(const Eigen::Vector3d&, Cell&) const;
  Eigen::Vector3d center(const Cell&) const;
  VoxelStatus status(const Cell&) const;
  static TileKey tileOf(std::int64_t x, std::int64_t y);
  const Tile* tile(std::int64_t x, std::int64_t y) const;
  /// A column's cells, sorted by z, in its tile's vectors.
  struct ColumnView {
    const Cell *o_begin = nullptr, *o_end = nullptr;
    const Cell *f_begin = nullptr, *f_end = nullptr;
  };
  bool column(std::int64_t x, std::int64_t y, ColumnView&) const;
  /// The highest measured surface of an occupied cell, or null.
  const double* surfaceMaxZ(const Cell&) const;
  /// Whether `cell` is free and stands on a floor (Tile::known_support).
  bool knownSupport(const Cell&) const;
  /// status() through column(), remembering the last column looked up.
  struct ColumnCursor {
    bool valid = false, found = false;
    std::int64_t x = 0, y = 0;
    ColumnView view;
  };
  VoxelStatus columnStatus(const Cell&, ColumnCursor&) const;
  VoxelStatus box(const Eigen::Vector3d&, const Eigen::Vector3d&, bool,
                  bool) const;
  VoxelStatus path(const Eigen::Vector3d&, const Eigen::Vector3d&,
                   const Eigen::Vector3d&, bool, bool) const;
  void scanUnique(const Eigen::Vector3d&, const std::vector<Eigen::Vector3d>&,
                  GainCounts&,
                  std::vector<std::pair<Eigen::Vector3d, VoxelStatus>>&,
                  const ScanBounds* bounds = nullptr) const;
  template <class F>
  bool walk(const Eigen::Vector3d&, const Eigen::Vector3d&, F) const;
  /// Every cell of `which` (occupied or free) whose centre `inside` accepts,
  /// in native (x, y, z) order.
  template <class F>
  void cellsWhere(bool occupied, F inside, std::vector<Eigen::Vector3d>& out) const;
  std::shared_ptr<const CoveragePart> coveragePart(
      const TileKey&, const Tile&, const Eigen::Isometry3d&, double,
      const std::function<bool()>& expired) const;
  double resolution_;
  Tiles tiles_;
  std::size_t shared_tiles_ = 0;
};
}  // namespace mgg
#endif
