// The tiled NativeMolaGrid: a grid built from its predecessor's tiles shares
// the tiles whose cells did not change and answers, and summarises, exactly
// as a grid built from nothing.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <set>
#include <stdexcept>
#include <tuple>
#include <vector>

#include "mgg_map_octomap/native_mola_grid.h"

namespace {
using mgg::NativeMolaGrid;
using mgg::VoxelStatus;
using Cell = NativeMolaGrid::Cell;
constexpr std::int64_t kTile = NativeMolaGrid::kTileColumns;

struct Map {
  std::vector<Cell> occupied, free;
  std::vector<NativeMolaGrid::Surface> surfaces;
};

// A tunnel floor across eight tiles (x -100..99, y -30..29), with walls, a pit
// at the origin and unknown patches, so frontiers and supports cross borders.
Map tunnel() {
  Map map;
  std::mt19937_64 random(7);
  for (std::int64_t x = -kTile - 20; x < kTile + 20; ++x)
    for (std::int64_t y = -30; y < 30; ++y) {
      if ((x * 7 + y * 3) % 23 == 0) continue;  // Unknown column.
      const bool wall = y == -30 || y == 29 || (x % 37 == 0 && y > 0);
      const bool pit = x > -6 && x < 6 && y > -6 && y < 6;
      if (!pit) {
        map.occupied.push_back({x, y, -1});
        map.surfaces.push_back({{x, y, -1}, -0.2 + 0.05 * double(random() % 4)});
      }
      for (std::int64_t z = pit ? -3 : 0; z < 8; ++z) {
        if (wall) map.occupied.push_back({x, y, z});
        else if (random() % 17 != 0) map.free.push_back({x, y, z});
      }
    }
  std::sort(map.occupied.begin(), map.occupied.end());
  std::sort(map.free.begin(), map.free.end());
  return map;
}

mgg::CoverageRevision revision() { return {"deployment", 1, 2, 3, 4, 5}; }

Eigen::Isometry3d turned() {
  Eigen::Isometry3d transform = Eigen::Isometry3d::Identity();
  transform.linear() = Eigen::AngleAxisd(0.5, Eigen::Vector3d::UnitZ()).toRotationMatrix();
  transform.translation() = Eigen::Vector3d(1.3, -2.7, 0.4);
  return transform;
}

void expectSameEvidence(const mgg::CoverageEvidence& a, const mgg::CoverageEvidence& b) {
  ASSERT_EQ(a.cells.size(), b.cells.size());
  for (auto i = a.cells.begin(), j = b.cells.begin(); i != a.cells.end(); ++i, ++j) {
    ASSERT_TRUE(i->first == j->first);
    EXPECT_EQ(i->second.observed_voxels, j->second.observed_voxels);
    EXPECT_EQ(i->second.frontier_voxels, j->second.frontier_voxels);
    EXPECT_EQ(i->second.target, j->second.target);
    EXPECT_EQ(i->second.evidence_hash, j->second.evidence_hash);
    ASSERT_EQ(i->second.ground_frontiers.size(), j->second.ground_frontiers.size());
    for (std::size_t k = 0; k < i->second.ground_frontiers.size(); ++k) {
      EXPECT_EQ(i->second.ground_frontiers[k].support_bucket,
                j->second.ground_frontiers[k].support_bucket);
      EXPECT_EQ(i->second.ground_frontiers[k].point, j->second.ground_frontiers[k].point);
      EXPECT_EQ(i->second.ground_frontiers[k].surface, j->second.ground_frontiers[k].surface);
    }
  }
}

Eigen::Vector3d centre(const Cell& c) { return 0.2 * Eigen::Vector3d(c.x + .5, c.y + .5, c.z + .5); }

TEST(NativeMolaTiles, PointAndBoxQueriesAcrossTileBordersMatchTheCells) {
  const Map map = tunnel();
  const NativeMolaGrid grid(0.2, map.occupied, map.free, map.surfaces);
  EXPECT_EQ(grid.tiles().size(), 8u);
  const std::set<std::tuple<std::int64_t, std::int64_t, std::int64_t>> occupied = [&] {
    std::set<std::tuple<std::int64_t, std::int64_t, std::int64_t>> s;
    for (const auto& c : map.occupied) s.insert({c.x, c.y, c.z});
    return s;
  }();
  const std::set<std::tuple<std::int64_t, std::int64_t, std::int64_t>> free = [&] {
    std::set<std::tuple<std::int64_t, std::int64_t, std::int64_t>> s;
    for (const auto& c : map.free) s.insert({c.x, c.y, c.z});
    return s;
  }();
  const auto expected = [&](std::int64_t x, std::int64_t y, std::int64_t z) {
    if (occupied.count({x, y, z})) return VoxelStatus::kOccupied;
    return free.count({x, y, z}) ? VoxelStatus::kFree : VoxelStatus::kUnknown;
  };
  for (std::int64_t x = -kTile - 22; x < kTile + 22; x += 3)
    for (std::int64_t y = -32; y < 32; ++y)
      for (std::int64_t z = -4; z < 9; ++z)
        ASSERT_EQ(grid.getVoxelStatus(centre({x, y, z})), expected(x, y, z)) << x << " " << y << " " << z;
  // Strict boxes straddling the tile borders at x = 0 and y = 0.
  std::mt19937_64 random(3);
  for (int i = 0; i < 2000; ++i) {
    const Cell low{std::int64_t(random() % 12) - 6, std::int64_t(random() % 12) - 6,
                   std::int64_t(random() % 10) - 3};
    const Cell high{low.x + std::int64_t(random() % 5), low.y + std::int64_t(random() % 5),
                    low.z + std::int64_t(random() % 3)};
    VoxelStatus truth = VoxelStatus::kFree;
    bool unknown = false;
    for (auto x = low.x; x <= high.x; ++x)
      for (auto y = low.y; y <= high.y; ++y)
        for (auto z = low.z; z <= high.z; ++z) {
          const auto s = expected(x, y, z);
          if (s == VoxelStatus::kOccupied) truth = VoxelStatus::kOccupied;
          unknown |= s == VoxelStatus::kUnknown;
        }
    if (truth != VoxelStatus::kOccupied && unknown) truth = VoxelStatus::kUnknown;
    const Eigen::Vector3d lo = 0.2 * Eigen::Vector3d(low.x, low.y, low.z);
    const Eigen::Vector3d hi = 0.2 * Eigen::Vector3d(high.x + 1, high.y + 1, high.z + 1);
    const Eigen::Vector3d inset = Eigen::Vector3d::Constant(0.01);
    ASSERT_EQ(grid.getStrictBoxStatus((lo + hi) / 2, hi - lo - 2 * inset), truth) << i;
  }
}

TEST(NativeMolaTiles, AGridBuiltFromItsPredecessorSharesTheTilesThatDidNotChange) {
  Map map = tunnel();
  NativeMolaGrid::Tiles store;
  const NativeMolaGrid before(0.2, map.occupied, map.free, map.surfaces, &store);
  EXPECT_EQ(before.sharedTiles(), 0u);
  // A free voxel of the tile at (-1, -1) becomes a wall voxel.
  const auto at = std::find_if(map.free.begin(), map.free.end(), [](const Cell& c) {
    return c.x == -3 && c.y == -20 && c.z >= 2;
  });
  ASSERT_NE(at, map.free.end());
  const Cell wall = *at;
  map.free.erase(at);
  map.occupied.insert(std::upper_bound(map.occupied.begin(), map.occupied.end(), wall), wall);
  const NativeMolaGrid after(0.2, map.occupied, map.free, map.surfaces, &store);
  EXPECT_EQ(after.tiles().size(), 8u);
  EXPECT_EQ(after.sharedTiles(), 7u);
  for (const auto& [key, tile] : after.tiles())
    EXPECT_EQ(tile == before.tiles().at(key), !(key.x == -1 && key.y == -1));
  EXPECT_EQ(after.getVoxelStatus(centre(wall)), VoxelStatus::kOccupied);
  EXPECT_EQ(before.getVoxelStatus(centre(wall)), VoxelStatus::kFree);
}

TEST(NativeMolaTiles, TheSummaryFromSharedTilesEqualsAColdBuild) {
  for (const auto& transform : {Eigen::Isometry3d(Eigen::Isometry3d::Identity()), turned()}) {
    Map map = tunnel();
    NativeMolaGrid::Tiles store;
    const NativeMolaGrid before(0.2, map.occupied, map.free, map.surfaces, &store);
    ASSERT_TRUE(before.coverageEvidence(revision(), transform));
    // Open the pit's floor next to the x = 0 border: the neighbouring tile's
    // frontier and drop verdicts change although its cells did not.
    map.free.erase(std::remove_if(map.free.begin(), map.free.end(), [](const Cell& c) {
                     return c.x == 1 && c.y > -6 && c.y < 6 && c.z < 0;
                   }), map.free.end());
    const NativeMolaGrid after(0.2, map.occupied, map.free, map.surfaces, &store);
    EXPECT_EQ(after.sharedTiles(), 6u);
    const auto incremental = after.coverageEvidence(revision(), transform);
    const NativeMolaGrid cold(0.2, map.occupied, map.free, map.surfaces);
    const auto reference = cold.coverageEvidence(revision(), transform);
    ASSERT_TRUE(incremental && reference);
    std::size_t frontiers = 0;
    for (const auto& cell : reference->cells) frontiers += cell.second.ground_frontiers.size();
    EXPECT_GT(frontiers, 0u);
    expectSameEvidence(*incremental, *reference);
  }
}

TEST(NativeMolaTiles, AnInterruptedSummaryResumesWithTheTilesItSummarised) {
  const Map map = tunnel();
  const NativeMolaGrid grid(0.2, map.occupied, map.free, map.surfaces);
  int calls = 0;
  EXPECT_FALSE(grid.coverageEvidence(revision(), turned(), 2.0, [&] { return ++calls > 300; }));
  const auto resumed = grid.coverageEvidence(revision(), turned());
  const NativeMolaGrid cold(0.2, map.occupied, map.free, map.surfaces);
  const auto reference = cold.coverageEvidence(revision(), turned());
  ASSERT_TRUE(resumed && reference);
  expectSameEvidence(*resumed, *reference);
}

TEST(NativeMolaTiles, ABuildThatRunsOutOfTimeKeepsTheTilesItMadeForTheNextBuild) {
  const Map map = tunnel();
  NativeMolaGrid::Tiles store;
  int checkpoints = 0;
  EXPECT_THROW(NativeMolaGrid(0.2, map.occupied, map.free, map.surfaces, &store,
                              [&] { if (++checkpoints == 2) throw std::runtime_error("late"); }),
               std::runtime_error);
  EXPECT_EQ(store.size(), 2u);  // The first tile, and the second before the third.
  int resumed_checkpoints = 0;
  const NativeMolaGrid resumed(0.2, map.occupied, map.free, map.surfaces, &store,
                               [&] { ++resumed_checkpoints; });
  EXPECT_EQ(resumed.sharedTiles(), 2u);
  EXPECT_EQ(resumed_checkpoints, 5);  // Before each of the six tiles left but the first.
}
}  // namespace
