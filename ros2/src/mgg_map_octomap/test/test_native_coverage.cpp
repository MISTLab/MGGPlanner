#include <gtest/gtest.h>
#include "mgg_map_octomap/native_mola_grid.h"

namespace mgg {
namespace {
using Cell = NativeMolaGrid::Cell;
CoverageRevision stamp() { return {"deployment", 1, 2, 3, 4, 5}; }
const CoverageCellEvidence* evidence(const CoverageEvidence& value, CoverageLayer layer,
                                   int x = 0, int y = 0, int z = 0) {
  auto it = value.cells.find({x, y, z, layer});
  return it == value.cells.end() ? nullptr : &it->second;
}
TEST(NativeCoverage, OpenFreeHasFrontiersButRequiresSupportForGround) {
  NativeMolaGrid air(1, {}, {{0,0,0}}, {});
  auto a = air.coverageEvidence(stamp(), Eigen::Isometry3d::Identity());
  ASSERT_TRUE(a); ASSERT_EQ(a->cells.size(), 1u);
  EXPECT_EQ(evidence(*a, CoverageLayer::kAerial)->frontier_voxels, 1u);
  NativeMolaGrid ground(1, {{0,0,-1}}, {{0,0,0},{0,0,0},{0,0,1},{0,0,2}}, {});
  auto g = ground.coverageEvidence(stamp(), Eigen::Isometry3d::Identity());
  ASSERT_TRUE(g); ASSERT_TRUE(evidence(*g, CoverageLayer::kGround));
  EXPECT_EQ(evidence(*g, CoverageLayer::kGround)->observed_voxels, 2u);
  EXPECT_EQ(evidence(*g, CoverageLayer::kGround)->frontier_voxels, 2u);
  EXPECT_EQ(evidence(*g, CoverageLayer::kAerial)->observed_voxels, 3u);
}
TEST(NativeCoverage, GroundRepresentativesKeepStackedFloorsWithoutDuplicatingFreeHeight) {
  NativeMolaGrid grid(.2, {{0,0,-1}, {0,0,19}},
      {{0,0,0}, {0,0,1}, {0,0,2}, {0,0,20}, {0,0,21}},
      {{{0,0,-1}, -.03}, {{0,0,19}, 3.97}});
  Eigen::Isometry3d placement = Eigen::Isometry3d::Identity();
  placement.translation() = Eigen::Vector3d(4, 0, 2);
  const auto summary = grid.coverageEvidence(stamp(), placement);
  ASSERT_TRUE(summary);
  EXPECT_DOUBLE_EQ(summary->resolution_m, .2);
  const auto* ground = evidence(*summary, CoverageLayer::kGround, 1);
  ASSERT_TRUE(ground);
  ASSERT_EQ(ground->ground_frontiers.size(), 2u);
  EXPECT_EQ(ground->frontier_voxels, 5u);
  EXPECT_NEAR(ground->ground_frontiers[0].surface.z(), 1.97, 1e-12);
  EXPECT_NEAR(ground->ground_frontiers[1].surface.z(), 5.97, 1e-12);
  EXPECT_NEAR(ground->ground_frontiers[0].point.z(), 2.1, 1e-12);
  EXPECT_NEAR(ground->ground_frontiers[1].point.z(), 6.1, 1e-12);
  EXPECT_TRUE(evidence(*summary, CoverageLayer::kAerial, 1)->ground_frontiers.empty());
}
TEST(NativeCoverage, GroundRepresentativesKeepUnevenObservedSupportBuckets) {
  NativeMolaGrid grid(.2, {{0,0,-1}, {1,0,0}, {2,0,1}},
      {{0,0,0}, {0,0,1}, {1,0,1}, {1,0,2}, {2,0,2}},
      {{{0,0,-1}, -.02}, {{1,0,0}, .17}, {{2,0,1}, .36}});
  const auto summary = grid.coverageEvidence(stamp(), Eigen::Isometry3d::Identity());
  ASSERT_TRUE(summary);
  const auto* ground = evidence(*summary, CoverageLayer::kGround);
  ASSERT_TRUE(ground);
  ASSERT_EQ(ground->ground_frontiers.size(), 3u);
  EXPECT_NEAR(ground->ground_frontiers[0].surface.z(), -.02, 1e-12);
  EXPECT_NEAR(ground->ground_frontiers[1].surface.z(), .17, 1e-12);
  EXPECT_NEAR(ground->ground_frontiers[2].surface.z(), .36, 1e-12);
}
TEST(NativeCoverage, GroundFrontierClusterBelowMinimumSizeIsNotWork) {
  // A floor strip three columns long and, four cells away, a lone column.
  NativeMolaGrid grid(.2, {{0,0,-1}, {1,0,-1}, {2,0,-1}, {6,0,-1}},
      {{0,0,0}, {1,0,0}, {2,0,0}, {6,0,0}}, {});
  const auto run = [&](std::size_t minimum) {
    return grid.coverageEvidence(stamp(), Eigen::Isometry3d::Identity(), 2.0, {}, minimum);
  };
  const auto all = run(1), strip = run(3), none = run(4);
  ASSERT_TRUE(all && strip && none);
  EXPECT_EQ(evidence(*all, CoverageLayer::kGround)->frontier_voxels, 4u);
  EXPECT_EQ(evidence(*all, CoverageLayer::kGround)->ground_frontiers.size(), 2u);
  const auto* kept = evidence(*strip, CoverageLayer::kGround);
  EXPECT_EQ(kept->frontier_voxels, 3u);
  ASSERT_EQ(kept->ground_frontiers.size(), 1u);
  EXPECT_NEAR(kept->ground_frontiers[0].point.x(), .3, 1e-12);  // Middle of the strip.
  EXPECT_EQ(kept->observed_voxels, 4u);
  EXPECT_EQ(evidence(*none, CoverageLayer::kGround)->frontier_voxels, 0u);
  EXPECT_TRUE(evidence(*none, CoverageLayer::kGround)->ground_frontiers.empty());
}
TEST(NativeCoverage, EnclosureHasNoFrontierAndUnknownGapHasNoSupport) {
  std::vector<Cell> shell{{-1,0,0},{1,0,0},{0,-1,0},{0,1,0},{0,0,-1},{0,0,1}};
  NativeMolaGrid enclosed(1, shell, {{0,0,0}}, {});
  auto a = enclosed.coverageEvidence(stamp(), Eigen::Isometry3d::Identity());
  ASSERT_TRUE(a); ASSERT_EQ(a->cells.size(), 2u);
  for (const auto& item : a->cells) EXPECT_EQ(item.second.frontier_voxels, 0u);
  NativeMolaGrid gap(0.5, {{0,0,0}}, {{0,0,2}}, {});
  auto b = gap.coverageEvidence(stamp(), Eigen::Isometry3d::Identity());
  ASSERT_TRUE(b); EXPECT_FALSE(evidence(*b, CoverageLayer::kGround));
}
TEST(NativeCoverage, OccupiedWinsAndEmptyIsOnlyEmptyEvidence) {
  for (bool overlap : {false, true}) {
    NativeMolaGrid grid(1, {{0,0,0}}, overlap ? std::vector<Cell>{{0,0,0}} : std::vector<Cell>{}, {});
    auto a = grid.coverageEvidence(stamp(), Eigen::Isometry3d::Identity());
    ASSERT_TRUE(a); EXPECT_TRUE(a->cells.empty());
    EXPECT_EQ(a->revision.solution_optimizer, 4u);
  }
}
TEST(NativeCoverage, DeploymentTransformUsesNegativeCoordinatesAndObservedTarget) {
  NativeMolaGrid grid(1, {{0,0,-1}}, {{0,0,0}}, {});
  Eigen::Isometry3d transform = Eigen::Isometry3d::Identity();
  transform.linear() = Eigen::AngleAxisd(1.5707963267948966, Eigen::Vector3d::UnitZ()).toRotationMatrix();
  transform.translation() = Eigen::Vector3d(-4,-5,-6);
  auto a = grid.coverageEvidence(stamp(), transform);
  ASSERT_TRUE(a);
  auto* air = evidence(*a, CoverageLayer::kAerial, -2,-2,-2);
  auto* ground = evidence(*a, CoverageLayer::kGround, -2,-2,0);
  ASSERT_TRUE(air); ASSERT_TRUE(ground);
  EXPECT_TRUE(air->target.isApprox(transform * Eigen::Vector3d(.5,.5,.5)));
  EXPECT_TRUE(ground->target.isApprox(air->target));
}
TEST(NativeCoverage, RepresentativePrefersActualFrontierAndIsDeterministic) {
  std::vector<Cell> occupied{{-1,0,0},{1,0,0},{0,-1,0},{0,1,0},{0,0,-1},{0,0,1}};
  NativeMolaGrid grid(1, occupied, {{2,2,0},{0,0,0}}, {});
  auto a = grid.coverageEvidence(stamp(), Eigen::Isometry3d::Identity());
  ASSERT_TRUE(a); const auto* air = evidence(*a, CoverageLayer::kAerial);
  ASSERT_TRUE(air); EXPECT_EQ(air->observed_voxels, 2u);
  EXPECT_EQ(air->frontier_voxels, 1u);
  EXPECT_TRUE(air->target.isApprox(Eigen::Vector3d(2.5,2.5,.5)));
}
TEST(NativeCoverage, FingerprintDetectsGeometryWithoutCountOrTargetChange) {
  const auto summarize = [](std::vector<Cell> free, std::vector<Cell> occupied = {}) {
    return NativeMolaGrid(1, occupied, free, {}).coverageEvidence(
        stamp(), Eigen::Isometry3d::Identity());
  };
  auto a = summarize({{0,0,0},{2,2,0}});
  auto same = summarize({{2,2,0},{0,0,0},{2,2,0}});
  auto moved = summarize({{0,0,0},{2,3,0}});
  auto neighbor = summarize({{0,0,0},{2,2,0}}, {{3,2,0}});
  ASSERT_TRUE(a); ASSERT_TRUE(same); ASSERT_TRUE(moved); ASSERT_TRUE(neighbor);
  const auto* original = evidence(*a, CoverageLayer::kAerial);
  ASSERT_TRUE(original);
  EXPECT_EQ(original->evidence_hash, evidence(*same, CoverageLayer::kAerial)->evidence_hash);
  for (const auto* changed : {&*moved, &*neighbor}) {
    const auto* item = evidence(*changed, CoverageLayer::kAerial);
    ASSERT_TRUE(item);
    EXPECT_EQ(original->observed_voxels, item->observed_voxels);
    EXPECT_EQ(original->frontier_voxels, item->frontier_voxels);
    EXPECT_TRUE(original->target.isApprox(item->target));
    EXPECT_NE(original->evidence_hash, item->evidence_hash);
  }
}
TEST(NativeCoverage, CancellationNeverPublishesPartialEvidence) {
  std::vector<Cell> free;
  for (int x=0; x<1100; ++x) free.push_back({x,0,0});
  NativeMolaGrid grid(1, {}, free, {});
  for (int abort_at : {1,2,3,4,5}) {
    int calls = 0;
    auto a = grid.coverageEvidence(stamp(), Eigen::Isometry3d::Identity(), 2,
                                  [&] { return ++calls >= abort_at; });
    EXPECT_FALSE(a) << abort_at; EXPECT_EQ(calls, abort_at);
  }
  EXPECT_TRUE(grid.coverageEvidence(stamp(), Eigen::Isometry3d::Identity(), 2, [] { return false; }));
}
TEST(NativeCoverage, RejectsInvalidGeometryAndUsesMeasuredSurface) {
  NativeMolaGrid grid(1, {{0,0,0}}, {{0,0,1}}, {{{0,0,0}, .1}});
  auto a = grid.coverageEvidence(stamp(), Eigen::Isometry3d::Identity(), 1);
  ASSERT_TRUE(a); EXPECT_FALSE(evidence(*a, CoverageLayer::kGround));
  EXPECT_FALSE(grid.coverageEvidence(stamp(), Eigen::Isometry3d::Identity(), 0));
  auto transform = Eigen::Isometry3d::Identity(); transform.linear()(0,0)=2;
  EXPECT_FALSE(grid.coverageEvidence(stamp(), transform));
  auto invalid = stamp(); invalid.deployment_frame.clear();
  EXPECT_FALSE(grid.coverageEvidence(invalid, Eigen::Isometry3d::Identity()));
}
}  // namespace
}  // namespace mgg

namespace mgg { namespace {
TEST(NativeCoverage, UnsupportedObservedFreeHaloKeepsGroundFrontier) {
  const std::vector<Cell> halo{{1,1,0},{0,1,0},{2,1,0},{1,0,0},{1,2,0}};
  NativeMolaGrid open(1, {{1,1,-1},{1,1,1}}, halo, {});
  const auto result = open.coverageEvidence(stamp(), Eigen::Isometry3d::Identity());
  ASSERT_TRUE(result);
  const auto* ground = evidence(*result, CoverageLayer::kGround);
  ASSERT_TRUE(ground);
  EXPECT_EQ(ground->observed_voxels, 1u);
  EXPECT_EQ(ground->frontier_voxels, 1u); // Known air does not prove neighboring floor.
  EXPECT_EQ(evidence(*result, CoverageLayer::kAerial)->frontier_voxels, 4u);

  NativeMolaGrid blocked(1,
      {{1,1,-1},{1,1,1},{0,1,0},{2,1,0},{1,0,0},{1,2,0}}, {{1,1,0}}, {});
  const auto closed = blocked.coverageEvidence(stamp(), Eigen::Isometry3d::Identity());
  ASSERT_TRUE(closed);
  EXPECT_EQ(evidence(*closed, CoverageLayer::kGround)->frontier_voxels, 0u);
}
TEST(NativeCoverage, GroundSeenThroughBelowTheFloorIsADropNotAFrontier) {
  // Walls on three sides; on the fourth, air where the floor would go on.
  const std::vector<Cell> walls{{1,1,-1},{1,1,1},{0,1,0},{1,0,0},{1,2,0}};
  const auto edge = [&](std::vector<Cell> free) {
    free.insert(free.begin(), Cell{1,1,0});
    return NativeMolaGrid(1, walls, free, {}).coverageEvidence(
        stamp(), Eigen::Isometry3d::Identity());
  };
  const auto unseen = edge({{2,1,0}});                    // Its floor not yet seen.
  const auto drop = edge({{2,1,0},{2,1,-1},{2,1,-2}});    // Seen through: no floor.
  ASSERT_TRUE(unseen); ASSERT_TRUE(drop);
  EXPECT_EQ(evidence(*unseen, CoverageLayer::kGround)->frontier_voxels, 1u);
  EXPECT_EQ(evidence(*drop, CoverageLayer::kGround)->frontier_voxels, 0u);
}
TEST(NativeCoverage, NeighborSupportAcrossCoverageBoundaryChangesOnlyGroundClassification) {
  std::vector<Cell> occupied{{3,1,-1},{3,1,1},{2,1,0},{3,0,0},{3,2,0},
      {4,1,1},{5,1,0},{4,0,0},{4,2,0}};
  const std::vector<Cell> free{{3,1,0},{4,1,0}};
  const auto missing = NativeMolaGrid(1, occupied, free, {}).coverageEvidence(
      stamp(), Eigen::Isometry3d::Identity());
  occupied.push_back({4,1,-1});
  const auto supported = NativeMolaGrid(1, occupied, free, {}).coverageEvidence(
      stamp(), Eigen::Isometry3d::Identity());
  ASSERT_TRUE(missing); ASSERT_TRUE(supported);
  const auto* before = evidence(*missing, CoverageLayer::kGround);
  const auto* after = evidence(*supported, CoverageLayer::kGround);
  ASSERT_TRUE(before); ASSERT_TRUE(after);
  EXPECT_EQ(before->observed_voxels, after->observed_voxels);
  EXPECT_EQ(before->frontier_voxels, 1u);
  EXPECT_EQ(after->frontier_voxels, 0u);
  EXPECT_NE(before->evidence_hash, after->evidence_hash);
  EXPECT_EQ(evidence(*missing, CoverageLayer::kAerial)->evidence_hash,
            evidence(*supported, CoverageLayer::kAerial)->evidence_hash);
}
TEST(NativeCoverage, UnknownVerticalGapCannotSupplyNeighborGround) {
  NativeMolaGrid grid(1,
      {{3,1,-1},{3,1,1},{2,1,0},{3,0,0},{3,2,0},{4,1,-2}},
      {{3,1,0},{4,1,0}}, {});
  const auto result = grid.coverageEvidence(stamp(), Eigen::Isometry3d::Identity());
  ASSERT_TRUE(result);
  EXPECT_EQ(evidence(*result, CoverageLayer::kGround)->frontier_voxels, 1u);
  EXPECT_FALSE(evidence(*result, CoverageLayer::kGround, 1));
}
TEST(NativeCoverage, CancellationDuringGroundNeighborPassWithholdsWholeSnapshot) {
  std::vector<Cell> free, occupied;
  for (int x = 0; x < 1100; ++x) { free.push_back({x,0,0}); occupied.push_back({x,0,-1}); }
  NativeMolaGrid grid(1, occupied, free, {});
  int calls = 0;
  EXPECT_FALSE(grid.coverageEvidence(stamp(), Eigen::Isometry3d::Identity(), 2,
      [&] { return ++calls == 5; }));
  EXPECT_EQ(calls, 5); // Beyond all first-pass checkpoints, inside the support pass.
}
} }  // namespace mgg

namespace mgg { namespace {
TEST(NativeCoverage, KnownNeighborFloorBeyondInterestBandIsNotUnknownGround) {
  // The left voxel is 1.5 m above its floor; the right voxel is 2.5 m above
  // its lower floor. Both floors and every voxel between them are observed.
  std::vector<Cell> occupied{{3,1,-1},{4,1,-2},{3,1,2},{4,1,2}};
  std::vector<Cell> free;
  for (int z = -1; z <= 1; ++z) {
    free.push_back({4,1,z});
    occupied.push_back({5,1,z}); occupied.push_back({4,0,z}); occupied.push_back({4,2,z});
    if (z >= 0) {
      free.push_back({3,1,z});
      occupied.push_back({2,1,z}); occupied.push_back({3,0,z}); occupied.push_back({3,2,z});
    }
  }
  const auto result = NativeMolaGrid(1, occupied, free, {}).coverageEvidence(
      stamp(), Eigen::Isometry3d::Identity(), 2);
  ASSERT_TRUE(result);
  const auto* left = evidence(*result, CoverageLayer::kGround);
  const auto* right = evidence(*result, CoverageLayer::kGround, 1);
  ASSERT_TRUE(left); ASSERT_TRUE(right);
  EXPECT_EQ(left->observed_voxels, 2u);
  EXPECT_EQ(right->observed_voxels, 2u); // High right voxel still outside candidate band.
  EXPECT_EQ(left->frontier_voxels, 0u);
}

TEST(NativeCoverage, RevisitedCellsKeepBaselineHashesTargetsAndLayerIdentity) {
  // Sorted input revisits coverage cells after another y cell, while z alternates
  // aerial layers. Ground aggregates both floors under the same x/y identity.
  std::vector<Cell> occupied, free;
  for (int x : {0, 1}) for (int y : {0, 4}) for (int z : {0, 4}) {
    occupied.push_back({x,y,z-1});
    free.push_back({x,y,z});
  }
  NativeMolaGrid grid(1, occupied, free, {});
  struct Expected { int mode, layer, x, y, z; std::uint64_t count, hash; double px, py, pz; };
  // Captured from the unchanged exhaustive producer before the cache change.
  const Expected expected[] = {
      {0,0,0,0,0,4,1607327751974412258ULL,0.5,0.5,0.5},
      {0,0,0,1,0,4,17197733521828265795ULL,0.5,4.5,0.5},
      {0,1,0,0,0,2,5910529066991391228ULL,0.5,0.5,0.5},
      {0,1,0,0,1,2,16102210772021449505ULL,0.5,0.5,4.5},
      {0,1,0,1,0,2,18436234373692778228ULL,0.5,4.5,0.5},
      {0,1,0,1,1,2,6083210386916792522ULL,0.5,4.5,4.5},
      {1,0,-3,-1,0,4,13468463950683039494ULL,-8.5,-3.5,-3.5},
      {1,0,-2,-1,0,4,2672276319583607272ULL,-4.5,-3.5,-3.5},
      {1,1,-3,-1,-1,2,15246410235819602748ULL,-8.5,-3.5,-3.5},
      {1,1,-3,-1,0,2,81321758776724239ULL,-8.5,-3.5,0.5},
      {1,1,-2,-1,-1,2,5185092383106968525ULL,-4.5,-3.5,-3.5},
      {1,1,-2,-1,0,2,15084994671780088354ULL,-4.5,-3.5,0.5},
  };
  for (int mode : {0, 1}) {
    Eigen::Isometry3d transform = Eigen::Isometry3d::Identity();
    if (mode) {
      transform.linear() << 0,-1,0, 1,0,0, 0,0,1;
      transform.translation() = Eigen::Vector3d(-4,-4,-4);
    }
    for (int repeat : {0, 1}) {
      auto revision = stamp(); revision.map_revision += repeat;
      const auto result = grid.coverageEvidence(revision, transform);
      ASSERT_TRUE(result); ASSERT_EQ(result->cells.size(), 6u);
      EXPECT_EQ(result->revision.map_revision, revision.map_revision);
      for (const auto& e : expected) {
        if (e.mode != mode) continue;
        const auto layer = e.layer ? CoverageLayer::kAerial : CoverageLayer::kGround;
        const auto* value = evidence(*result, layer, e.x, e.y, e.z);
        ASSERT_TRUE(value);
        EXPECT_EQ(value->observed_voxels, e.count);
        EXPECT_EQ(value->frontier_voxels, e.count);
        EXPECT_EQ(value->evidence_hash, e.hash);
        EXPECT_EQ(value->target, Eigen::Vector3d(e.px,e.py,e.pz));
        if (e.layer) { EXPECT_TRUE(value->ground_frontiers.empty()); continue; }
        ASSERT_EQ(value->ground_frontiers.size(), 2u);
        for (std::size_t floor = 0; floor != 2; ++floor) {
          const auto& representative = value->ground_frontiers[floor];
          EXPECT_EQ(representative.support_bucket, std::int64_t(floor)*4-1);
          // The cluster's middle column, so only the height is the baseline's.
          EXPECT_EQ(representative.point.z(), e.pz+4*floor);
          EXPECT_EQ(representative.surface.z(), e.pz+4*floor-.5);
        }
      }
    }
  }
}
} }  // namespace mgg
