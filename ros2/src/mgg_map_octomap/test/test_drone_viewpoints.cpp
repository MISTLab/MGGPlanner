#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <vector>

#include "drone_world.h"
#include "mgg_map_octomap/drone_viewpoints.h"

namespace mgg {
namespace {

DroneViewpointParams params() {
  DroneViewpointParams p;
  p.band_low_m = 1.075;
  p.band_high_m = 2.475;
  p.vertical_fov_rad = M_PI / 2;
  return p;
}

// Dense, observed columns: no augmentFreeBox and no hits-only fake map.
// An omitted half-column remains unknown, including its missing surface.
void observeRoom(RollingVoxelMap& map, bool floor = true,
                 bool ceiling = true, double floor_z = -0.1) {
  const Eigen::Vector3d robot(0.1, 0.1, 3.1);
  for (int x = -35; x <= 35; ++x) {
    for (int y = -35; y <= 35; ++y) {
      const Eigen::Vector3d origin(0.2 * x + 0.1, 0.2 * y + 0.1, 1.7);
      std::vector<Eigen::Vector3d> ends;
      if (floor) ends.emplace_back(origin.x(), origin.y(), floor_z);
      if (ceiling) ends.emplace_back(origin.x(), origin.y(), 4.1);
      map.insertScan(ends, origin, robot);
    }
  }
}

RollingWindowParams viewpointWindow(double width = 20) {
  auto p = test::droneWindowParams();
  p.window_size_m = {width, width, 12};
  return p;
}

DroneCluster clusterAt(const Eigen::Vector3d& centre) {
  DroneCluster c;
  c.id = 17;
  c.voxels.push_back((centre.array() / 0.2).floor().cast<int>());
  c.bounds = Eigen::AlignedBox3d(centre - Eigen::Vector3d::Constant(0.1),
                                 centre + Eigen::Vector3d::Constant(0.1));
  return c;
}

std::optional<DroneViewpoint> eastCandidate(
    const MapInterface& map, const DroneViewpointParams& p = params(),
    const NoGoZones& scouting = {}, const NoGoZones& no_go = {},
    double cluster_z = 1.7) {
  const auto c = clusterAt({0.1, 0.1, cluster_z});
  const auto views = droneViewpoints(map, c, p, scouting, no_go);
  for (const auto& view : views) {
    if ((view.state.head<2>() - Eigen::Vector2d(1.6, 0.1)).norm() < 1e-8)
      return view;
  }
  return std::nullopt;
}

void wall(RollingVoxelMap& map, double x) {
  std::vector<Eigen::Vector3d> points;
  for (int y = -20; y <= 20; ++y)
    for (int z = 0; z < 20; ++z)
      points.emplace_back(x, y * 0.2 + 0.1, z * 0.2 + 0.1);
  map.insertScan(points, {1.6, 0.1, 1.7}, {0.1, 0.1, 3.1});
}

class UnboundedRoom : public RollingVoxelMap {
 public:
  UnboundedRoom() : RollingVoxelMap(viewpointWindow()) {}
  std::optional<Eigen::AlignedBox3d> windowBounds() const override {
    return std::nullopt;
  }
};

TEST(DroneViewpoints, Admission) {
  RollingVoxelMap free_map(viewpointWindow());
  observeRoom(free_map);
  const auto candidates = droneViewpoints(
      free_map, clusterAt({0.1, 0.1, 1.7}), params(), {}, {});
  ASSERT_EQ(candidates.size(), 36u);
  for (std::size_t i = 0; i < candidates.size(); ++i) {
    const auto& state = candidates[i].state;
    EXPECT_NEAR((state.head<2>() - Eigen::Vector2d(0.1, 0.1)).norm(),
                1.5 * (1 + i / 12), 1e-8);
    EXPECT_NEAR(std::remainder(state[3] - std::atan2(0.1 - state.y(),
                                                   0.1 - state.x()),
                               2 * M_PI), 0, 1e-8);
  }
  const auto view = eastCandidate(free_map);
  ASSERT_TRUE(view);
  EXPECT_GE(view->state.z(), params().band_low_m);
  EXPECT_LE(view->state.z(), params().band_high_m);
  EXPECT_EQ(view->gain, -1);
  EXPECT_EQ(view->cluster_id, 17u);
  EXPECT_NEAR(std::abs(view->state[3]), M_PI, 1e-8);
  EXPECT_TRUE(view->dependency.contains(Eigen::Vector3d(1.6, 0.1, -0.1)));
  EXPECT_TRUE(view->dependency.contains(view->state.head<3>() +
                                        Eigen::Vector3d(6, 0, 0)));
  // A changed ground voxel intersects the dependency used for invalidation.
  const Eigen::AlignedBox3d ground_change(Eigen::Vector3d(1.4, 0, -0.2),
                                         Eigen::Vector3d(1.8, 0.2, 0));
  EXPECT_TRUE(view->dependency.intersects(ground_change));

  RollingVoxelMap unknown_floor(viewpointWindow());
  observeRoom(unknown_floor, false, true);
  EXPECT_FALSE(eastCandidate(unknown_floor));
  RollingVoxelMap unknown_ceiling(viewpointWindow());
  observeRoom(unknown_ceiling, true, false);
  EXPECT_FALSE(eastCandidate(unknown_ceiling));

  RollingVoxelMap near_wall(viewpointWindow());
  observeRoom(near_wall);
  wall(near_wall, 2.5);  // Occupied cell starts at 2.4: 0.8 m away.
  EXPECT_FALSE(eastCandidate(near_wall));
  RollingVoxelMap far_wall(viewpointWindow());
  observeRoom(far_wall);
  wall(far_wall, 2.9);  // Occupied cell starts at 2.8: 1.2 m away.
  EXPECT_TRUE(eastCandidate(far_wall));

  auto p = params();
  p.band_low_m = 4.5;
  p.band_high_m = 5;
  EXPECT_FALSE(eastCandidate(free_map, p));
  // Clamping a low/high cluster height never produces an out-of-band goal.
  const auto low = eastCandidate(free_map, params(), {}, {}, 0.5);
  ASSERT_TRUE(low);
  EXPECT_NEAR(low->state.z(), 1.075, 1e-8);
  const auto high = eastCandidate(free_map, params(), {}, {}, 3.5);
  ASSERT_TRUE(high);
  EXPECT_NEAR(high->state.z(), 2.475, 1e-8);

  NoGoZones excluded;
  excluded.set({Eigen::Vector2d(1.6, 0.1)}, 0.2);
  EXPECT_FALSE(eastCandidate(free_map, params(), excluded, {}));
  EXPECT_FALSE(eastCandidate(free_map, params(), {}, excluded));

  UnboundedRoom unbounded;
  observeRoom(unbounded, true, true, -1.1);
  EXPECT_FALSE(eastCandidate(unbounded));  // Ground below descent limit.

  // A nearer observed platform, not the older floor below, sets the band.
  RollingVoxelMap platform = free_map;
  observeRoom(platform, true, true, 1.1);
  const auto on_platform = eastCandidate(platform);
  ASSERT_TRUE(on_platform);
  EXPECT_NEAR(on_platform->state.z(), 1.2 + params().band_low_m, 1e-8);
  auto unsafe = params();
  unsafe.dwell_clearance_m = 0.8;
  EXPECT_THROW(eastCandidate(free_map, unsafe), std::invalid_argument);
}

DroneCluster interleavedCluster() {
  DroneCluster c;
  c.id = 65;
  for (int i = 0; i < 33; ++i) {
    c.voxels.emplace_back(15 + i % 3, 2 + i / 3, 8);
    if (i < 32) c.voxels.emplace_back(15 + i % 3, -3 - i / 3, 8);
  }
  for (const auto& k : c.voxels) {
    c.bounds.extend(k.cast<double>() * 0.2);
    c.bounds.extend((k.cast<double>().array() + 1).matrix() * 0.2);
  }
  return c;
}

void occludeNegativeY(RollingVoxelMap& map) {
  std::vector<Eigen::Vector3d> wall_points;
  for (int y = -20; y < 0; ++y)
    for (int z = 0; z < 20; ++z)
      wall_points.emplace_back(1.5, 0.2 * y + 0.1, 0.2 * z + 0.1);
  map.insertScan(wall_points, {0.1, 0.1, 1.7}, {0.1, 0.1, 3.1});
}

TEST(DroneViewpoints, VisibleOnly65) {
  const auto c = interleavedCluster();
  const StateVec view(0.1, 0.1, 1.7, 0);
  for (double width : {20.0, 28.0}) {
    RollingVoxelMap map(viewpointWindow(width));
    observeRoom(map);
    occludeNegativeY(map);
    // Assert which rays see their endpoints, not only the aggregate count.
    for (std::size_t i = 0; i < c.voxels.size(); ++i) {
      const Eigen::Vector3d target =
          (c.voxels[i].cast<double>().array() + 0.5).matrix() * 0.2;
      EXPECT_EQ(map.getVoxelStatus(target), VoxelStatus::kFree);
      EXPECT_EQ(map.getRayStatus(view.head<3>(), target, true),
                i % 2 == 0 ? VoxelStatus::kFree : VoxelStatus::kOccupied);
    }
    // Enlarging the surrounding unknown volume must add no gain.
    EXPECT_EQ(visibleFrontierGain(map, view, c, params()), 33);
  }
}

TEST(DroneViewpoints, FovAndYaw) {
  RollingVoxelMap map(viewpointWindow());
  observeRoom(map);
  DroneCluster c;
  for (int i = 0; i < 20; ++i) c.voxels.emplace_back(15 + i % 5, i / 5, 8);
  const StateVec facing(0.1, 0.1, 1.7, 0), away(0.1, 0.1, 1.7, M_PI);
  auto p = params();
  EXPECT_EQ(visibleFrontierGain(map, facing, c, p), 20);
  EXPECT_EQ(visibleFrontierGain(map, away, c, p), 20);
  p.horizontal_fov_rad = M_PI / 2;
  EXPECT_EQ(visibleFrontierGain(map, facing, c, p), 20);
  EXPECT_EQ(visibleFrontierGain(map, away, c, p), 0);
  // Independently exercise vertical FOV and range; never count unknown or
  // occupied endpoints even when their keys are retained in an old cluster.
  c.voxels = {{1, 0, 18}, {34, 0, 8}, {0, 0, 20}, {40, 0, 8}};
  EXPECT_EQ(visibleFrontierGain(map, facing, c, p), 0);

  RollingVoxelMap gap(viewpointWindow());
  for (double x : {0.1, 3.1}) {
    const Eigen::Vector3d origin(x, 0.1, 1.7);
    gap.insertScan({{x, 0.1, -0.1}, {x, 0.1, 4.1}}, origin,
                   {0.1, 0.1, 3.1});
  }
  c.voxels = {{15, 0, 8}};
  ASSERT_EQ(gap.getVoxelStatus({3.1, 0.1, 1.7}), VoxelStatus::kFree);
  // An observed endpoint behind an unknown prefix is not visible.
  EXPECT_EQ(visibleFrontierGain(gap, facing, c, p), 0);
  c.voxels = {{5, 0, 8}};  // Unknown endpoint, in range and in the FOV.
  EXPECT_EQ(visibleFrontierGain(gap, facing, c, p), 0);
  gap.insertScan({{1.1, 0.1, 1.7}}, facing.head<3>(), {0.1, 0.1, 3.1});
  ASSERT_EQ(gap.getVoxelStatus({1.1, 0.1, 1.7}), VoxelStatus::kOccupied);
  EXPECT_EQ(visibleFrontierGain(gap, facing, c, p), 0);
}

TEST(DroneViewpoints, SlicedGainEqualsReference) {
  RollingVoxelMap map(viewpointWindow());
  observeRoom(map);
  occludeNegativeY(map);
  const auto c = interleavedCluster();
  DroneViewpoint view;
  view.state = StateVec(0.1, 0.1, 1.7, 0);
  const int reference = visibleFrontierGain(map, view.state, c, params());
  GainEvaluation sliced(view, c);
  EXPECT_FALSE(sliced.advance(map, params(), [] { return true; }));
  EXPECT_EQ(sliced.visible(), 0);
  int checks = 0;
  EXPECT_FALSE(sliced.advance(map, params(), [&] { return ++checks > 1; }));
  EXPECT_FALSE(sliced.complete());
  EXPECT_EQ(sliced.visible(), 1);
  int slices = 1;
  while (!sliced.complete() && slices < 100) {
    checks = 0;
    sliced.advance(map, params(), [&] { return ++checks > 1; });
    ++slices;
  }
  EXPECT_TRUE(sliced.complete());
  EXPECT_EQ(slices, 65);
  EXPECT_EQ(sliced.visible(), reference);
  EXPECT_EQ(reference, 33);
  EXPECT_TRUE(sliced.advance(map, params(), [] { return true; }));
  EXPECT_EQ(sliced.visible(), reference);
  GainEvaluation empty(view, DroneCluster{});
  EXPECT_TRUE(empty.complete());
  EXPECT_TRUE(empty.advance(map, params(), {}));
  EXPECT_EQ(empty.visible(), 0);
}

TEST(DroneViewpoints, LCorner) {
  // Densely observe the two arms of a 3 m wide L-corridor. The endpoint
  // around the corner is admissible even though the straight chord is not.
  RollingVoxelMap map(viewpointWindow());
  const Eigen::Vector3d robot(0.1, 0.1, 1.7);
  for (int x = -10; x <= 30; ++x) {
    for (int y = -10; y <= 30; ++y) {
      const Eigen::Vector3d origin(0.2 * x + 0.1, 0.2 * y + 0.1, 1.7);
      if (!((origin.y() >= 0 && origin.y() < 3) ||
            (origin.x() >= 3 && origin.x() < 6))) continue;
      map.insertScan({{origin.x(), origin.y(), -0.1},
                      {origin.x(), origin.y(), 3.1}}, origin, robot);
    }
  }
  std::vector<Eigen::Vector3d> inner_wall;
  for (int x = -10; x < 15; ++x)
    for (int z = 0; z < 15; ++z)
      inner_wall.emplace_back(0.2 * x + 0.1, 3.1, 0.2 * z + 0.1);
  map.insertScan(inner_wall, {1.5, 1.5, 1.7}, robot);
  const auto c = clusterAt({4.5, 4.6, 1.7});
  const auto views = droneViewpoints(map, c, params(), {}, {});
  const Eigen::Vector3d endpoint(4.5, 6.1, 1.7);
  EXPECT_TRUE(std::any_of(views.begin(), views.end(), [&](const DroneViewpoint& v) {
    return (v.state.head<3>() - endpoint).norm() < 1e-8;
  }));
  EXPECT_NE(map.getRayStatus({0.1, 1.5, 1.7}, endpoint, true), VoxelStatus::kFree);
  StateVec home_goal; home_goal << endpoint, 0;
  EXPECT_TRUE(droneDwellAdmissible(map, home_goal, 1.0));
}

}  // namespace

TEST(DroneViewpoints, ExactFallbackEndpointSharesBandAndDwellAdmission) {
  RollingVoxelMap map(viewpointWindow());
  observeRoom(map);
  StateVec endpoint; endpoint << 1.5, .1, 1.7, 0;
  EXPECT_TRUE(droneViewpointAdmissible(map, endpoint, params()));
  endpoint[2] = .45;
  EXPECT_FALSE(droneViewpointAdmissible(map, endpoint, params()));
  endpoint[2] = 2.8;
  EXPECT_FALSE(droneViewpointAdmissible(map, endpoint, params()));
  endpoint[2] = 1.7;
  map.insertScan({Eigen::Vector3d(1.9, .1, 1.7)}, Eigen::Vector3d(1.5, .1, 1.7),
                 Eigen::Vector3d(.1, .1, 3.1));
  EXPECT_FALSE(droneViewpointAdmissible(map, endpoint, params()));
}

TEST(DroneViewpoints, HomeDwellDoesNotApplyExplorationBandOrInventUnknownClearance) {
  RollingVoxelMap map(viewpointWindow());
  observeRoom(map);
  StateVec goal(1.5, .1, 1.7, 0);
  auto narrow = params(); narrow.band_low_m = 1.9;
  EXPECT_FALSE(droneViewpointAdmissible(map, goal, narrow));
  EXPECT_TRUE(droneDwellAdmissible(map, goal, 1.0));
  EXPECT_FALSE(droneDwellAdmissible(map, StateVec(8, 8, 1.7, 0), 1.0));
  EXPECT_FALSE(droneDwellAdmissible(map, goal, .5));
  map.insertScan({Eigen::Vector3d(1.9, .1, 1.7)}, goal.head<3>(),
                 Eigen::Vector3d(.1, .1, 3.1));
  EXPECT_FALSE(droneDwellAdmissible(map, goal, 1.0));
}

TEST(DroneViewpoints, TransitViewpointsFallbackOpensNarrowLowSlot) {
  RollingVoxelMap map(viewpointWindow());
  const Eigen::Vector3d robot(0.5, 0.5, 1.0);
  // Narrow slot: inner clear width ~1.6 m (walls at y = +-0.85), roof at z = 1.65 m.
  std::vector<Eigen::Vector3d> hits;
  for (double x = -1.0; x <= 4.0; x += 0.2) {
    for (double y = -0.7; y <= 0.7; y += 0.2) {
      hits.emplace_back(x, y, 0.05);
      hits.emplace_back(x, y, 1.65);
    }
    for (double z = 0.1; z <= 1.6; z += 0.2) {
      hits.emplace_back(x, -0.85, z);
      hits.emplace_back(x, 0.85, z);
    }
  }
  map.insertScan(hits, {0.5, 0.0, 1.15}, robot);
  map.insertScan(hits, {2.0, 0.0, 1.15}, robot);
  const auto c = clusterAt({3.5, 0.0, 1.15});
  auto strict = params();
  strict.allow_transit_viewpoints = false;
  EXPECT_TRUE(droneViewpoints(map, c, strict, {}, {}).empty());
  auto transit = params();
  transit.allow_transit_viewpoints = true;
  const auto views = droneViewpoints(map, c, transit, {}, {});
  EXPECT_FALSE(views.empty());
}

TEST(DroneViewpoints, VerticalDropAndChimneyAdmittedWithWallsAndSkyRejected) {
  // 4 x 4 m vertical shaft (walls at x = +-2.1, y = +-2.1) with free air from
  // z = -4 to z = +6 and NO observed floor within band_high_m.
  RollingVoxelMap shaft(viewpointWindow());
  const Eigen::Vector3d robot(0.0, 0.0, 1.5);
  std::vector<Eigen::Vector3d> wall_hits;
  for (double t = -2.1; t <= 2.1 + 1e-6; t += 0.2) {
    for (double z = -3.9; z <= 5.9 + 1e-6; z += 0.2) {
      wall_hits.emplace_back(-2.1, t, z);
      wall_hits.emplace_back(2.1, t, z);
      wall_hits.emplace_back(t, -2.1, z);
      wall_hits.emplace_back(t, 2.1, z);
    }
  }
  for (double z : {-2.5, -0.5, 1.5, 3.5}) {
    shaft.insertScan(wall_hits, {0.0, 0.0, z}, robot);
    shaft.insertScan({{0.0, 0.0, -4.5}, {0.0, 0.0, 6.5}}, {0.0, 0.0, z}, robot);
  }
  const auto drop_cluster = clusterAt({0.0, 0.0, -0.5});
  auto strict = params();
  strict.allow_vertical_viewpoints = false;
  EXPECT_TRUE(droneViewpoints(shaft, drop_cluster, strict, {}, {}).empty());
  EXPECT_FALSE(droneViewpointAdmissible(shaft, StateVec(0.0, 0.0, 1.0, 0.0), strict));

  auto vertical = params();
  vertical.allow_vertical_viewpoints = true;
  const auto views = droneViewpoints(shaft, drop_cluster, vertical, {}, {});
  EXPECT_FALSE(views.empty());
  for (const auto& v : views)
    EXPECT_TRUE(droneViewpointAdmissible(shaft, v.state, vertical));

  // Unbounded open sky: observed free air, NO walls and NO ceiling within 5 m.
  RollingVoxelMap sky(viewpointWindow());
  std::vector<Eigen::Vector3d> far_hits;
  for (int i = 0; i < 16; ++i) {
    const double a = i * (2 * M_PI / 16);
    for (double z = -1.5; z <= 4.5; z += 0.4)
      far_hits.emplace_back(8.5 * std::cos(a), 8.5 * std::sin(a), z);
  }
  sky.insertScan(far_hits, {0.0, 0.0, 1.5}, robot);
  sky.insertScan({{0.0, 0.0, -4.5}, {0.0, 0.0, 8.5}}, {0.0, 0.0, 1.5}, robot);
  EXPECT_FALSE(droneViewpointAdmissible(sky, StateVec(0.0, 0.0, 1.5, 0.0), vertical));
}

}  // namespace mgg
