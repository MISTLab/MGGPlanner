// The rolling voxel map shared by ground and drone local planning: a fixed
// window centred on the robot, voxels forgotten as they scroll out, and a
// MapChange per call naming every region whose ternary state changed.

#include <gtest/gtest.h>

#include <vector>
#include <map>
#include <random>

#include "mgg_core/voxel_walk.h"

#include "mgg_core/dirty_region.h"
#include "mgg_map_octomap/rolling_voxel_map.h"
#include "synthetic_scan.h"

namespace {

using mgg::MapChange;
using mgg::RollingVoxelMap;
using mgg::RollingWindowParams;
using mgg::VoxelKey;
using mgg::VoxelStatus;

// Cell centres of the 0.2 m grid, so axis-parallel rays never run along a
// voxel face.
const Eigen::Vector3d kRobot(0.1, 0.1, 1.1);

Eigen::AlignedBox3d probe(const Eigen::Vector3d& center) {
  const Eigen::Vector3d half = Eigen::Vector3d::Constant(0.05);
  return Eigen::AlignedBox3d(center - half, center + half);
}

TEST(RollingVoxelMap, BoundsThroughMapInterface) {
  RollingWindowParams params;
  params.window_size_m = {6, 4, 3};
  RollingVoxelMap map(params);
  const mgg::MapInterface& interface = map;
  ASSERT_TRUE(interface.windowBounds());
  EXPECT_TRUE(interface.windowBounds()->isEmpty());
  map.reset(kRobot);
  ASSERT_TRUE(interface.windowBounds());
  EXPECT_TRUE(interface.windowBounds()->min().isApprox(map.window().min()));
  EXPECT_TRUE(interface.windowBounds()->sizes().isApprox(params.window_size_m));
  map.recenter({2.1, 0.1, 1.1});
  EXPECT_TRUE(interface.windowBounds()->min().isApprox(map.window().min()));
}

TEST(RollingVoxelMap, CurrentHitOverridesSaturatedFreeAndInvalidatesRegion) {
  const Eigen::Vector3d obstacle(1.1, .1, 1.1);
  const Eigen::Vector3d beyond(3.1, .1, 1.1);
  for (bool hit_first : {false, true}) {
    SCOPED_TRACE(hit_first);
    RollingVoxelMap map(RollingWindowParams{});
    for (int i = 0; i < 20; ++i) map.insertScan({beyond}, kRobot, kRobot);
    ASSERT_EQ(map.getVoxelStatus(obstacle), VoxelStatus::kFree);
    const auto before = map.revision();
    // Duplicate returns and a crossing miss in either order still apply
    // exactly one hit to this voxel in the current scan.
    const std::vector<Eigen::Vector3d> scan = hit_first
        ? std::vector<Eigen::Vector3d>{obstacle, obstacle, beyond}
        : std::vector<Eigen::Vector3d>{beyond, obstacle, obstacle};
    const auto hit = map.insertScan(scan, kRobot, kRobot);
    EXPECT_EQ(map.getVoxelStatus(obstacle), VoxelStatus::kOccupied);
    EXPECT_GT(hit.revision, before);
    EXPECT_TRUE(mgg::changeReaches(hit, probe(obstacle)));
    // One hit retains the normal three-miss clearing hysteresis. Duplicate
    // rays above must not have accumulated extra confidence.
    for (int i = 0; i < 2; ++i) {
      map.insertScan({beyond}, kRobot, kRobot);
      EXPECT_EQ(map.getVoxelStatus(obstacle), VoxelStatus::kOccupied);
    }
    const auto cleared = map.insertScan({beyond}, kRobot, kRobot);
    EXPECT_EQ(map.getVoxelStatus(obstacle), VoxelStatus::kFree);
    EXPECT_TRUE(mgg::changeReaches(cleared, probe(obstacle)));
    EXPECT_GT(cleared.revision, hit.revision);
  }
}

TEST(RollingVoxelMap, RepeatedHitsStillAccumulateConfidence) {
  RollingVoxelMap map(RollingWindowParams{});
  const Eigen::Vector3d obstacle(1.1, .1, 1.1);
  const Eigen::Vector3d beyond(3.1, .1, 1.1);
  for (int i = 0; i < 3; ++i) map.insertScan({obstacle}, kRobot, kRobot);
  for (int i = 0; i < 3; ++i) map.insertScan({beyond}, kRobot, kRobot);
  EXPECT_EQ(map.getVoxelStatus(obstacle), VoxelStatus::kOccupied);
  for (int i = 0; i < 10; ++i) map.insertScan({beyond}, kRobot, kRobot);
  EXPECT_EQ(map.getVoxelStatus(obstacle), VoxelStatus::kFree);
}

TEST(RollingVoxelMap, RollAndForget) {
  RollingVoxelMap map(RollingWindowParams{});
  const Eigen::Vector3d wall(-6.9, 0.1, 1.1);
  const Eigen::Vector3d evicted(-5.9, 0.1, 1.1);
  map.insertScan({wall}, kRobot, kRobot);
  ASSERT_EQ(map.getVoxelStatus(evicted), VoxelStatus::kFree);
  ASSERT_EQ(map.getVoxelStatus(wall), VoxelStatus::kOccupied);

  // Window [-8, 8] in x becomes [-4, 12].
  const MapChange change = map.recenter({4.1, 0.1, 1.1});
  EXPECT_EQ(map.getVoxelStatus(evicted), VoxelStatus::kUnknown);
  EXPECT_FALSE(change.boxes.empty());
  EXPECT_TRUE(mgg::changeReaches(change, probe(evicted)));
  EXPECT_EQ(change.revision, map.revision());

  // Forgotten, not hidden: scrolling back does not bring them back.
  map.recenter(kRobot);
  EXPECT_EQ(map.getVoxelStatus(evicted), VoxelStatus::kUnknown);
  EXPECT_EQ(map.getVoxelStatus(wall), VoxelStatus::kUnknown);
}

TEST(RollingVoxelMap, EnteringSlabAndInclusiveBounds) {
  RollingVoxelMap map(RollingWindowParams{});
  map.recenter(kRobot);
  const Eigen::AlignedBox3d before = map.window();
  EXPECT_NEAR(before.min().x(), -8.0, 1e-9);
  EXPECT_NEAR(before.max().x(), 8.0, 1e-9);

  // A scan taken 1 m further along x, with one return beyond the window.
  const Eigen::Vector3d moved = kRobot + Eigen::Vector3d(1.0, 0, 0);
  const MapChange change =
      map.insertScan({Eigen::Vector3d(15.1, 0.1, 1.1)}, moved, moved);
  EXPECT_NEAR(map.window().min().x(), -7.0, 1e-9);
  EXPECT_NEAR(map.window().max().x(), 9.0, 1e-9);

  // Probes away from the ray, so only the slabs can reach them.
  const auto entering_slab = probe({8.5, -5.0, 2.5});
  const auto evicted_slab = probe({-7.5, -5.0, 2.5});
  const auto untouched = probe({3.5, -5.0, 2.5});
  EXPECT_TRUE(mgg::changeReaches(change, entering_slab));
  EXPECT_TRUE(mgg::changeReaches(change, evicted_slab));
  EXPECT_FALSE(mgg::changeReaches(change, untouched));

  // The window is closed: its max face belongs to its last cell.
  const Eigen::Vector3d on_max_bound(map.window().max().x(), 0.1, 1.1);
  EXPECT_EQ(map.getVoxelStatus(on_max_bound), VoxelStatus::kFree);
  EXPECT_EQ(map.getVoxelStatus(on_max_bound + Eigen::Vector3d(1e-6, 0, 0)),
            VoxelStatus::kUnknown);
}

TEST(RollingVoxelMap, HitOnMaxFaceMarksLastVoxel) {
  // A 4 m window of 1 m voxels around (0.5, 0.5, 0.5) spans [-2, 2] on each
  // axis; a return exactly on a max face belongs to the last voxel.
  RollingWindowParams params;
  params.resolution = 1.0;
  params.window_size_m = Eigen::Vector3d(4, 4, 4);
  const Eigen::Vector3d robot(0.5, 0.5, 0.5);
  for (int axis = 0; axis < 3; ++axis) {
    SCOPED_TRACE(axis);
    RollingVoxelMap map(params);
    Eigen::Vector3d beyond = robot;
    beyond[axis] = 3.5;
    map.insertScan({beyond}, robot, robot);
    Eigen::Vector3d last_voxel = robot;
    last_voxel[axis] = 1.5;
    ASSERT_EQ(map.getVoxelStatus(last_voxel), VoxelStatus::kFree);

    Eigen::Vector3d on_max_face = robot;
    on_max_face[axis] = map.window().max()[axis];
    const std::uint64_t before = map.revision();
    const MapChange change = map.insertScan({on_max_face}, robot, robot);
    EXPECT_EQ(map.getVoxelStatus(last_voxel), VoxelStatus::kOccupied);
    EXPECT_EQ(map.getVoxelStatus(on_max_face), VoxelStatus::kOccupied);
    EXPECT_GT(change.revision, before);
    EXPECT_TRUE(mgg::changeReaches(change, probe(last_voxel)));
  }
}

TEST(RollingVoxelMap, StableKeys) {
  RollingVoxelMap map(RollingWindowParams{});
  const Eigen::Vector3d p(-3.33, 2.71, 0.47);
  map.insertScan({p}, kRobot, kRobot);
  const VoxelKey key_before_scroll = map.keyOf(p);
  ASSERT_EQ(map.getVoxelStatus(map.centerOf(key_before_scroll)),
            VoxelStatus::kOccupied);

  // Scroll on two axes, keeping p inside; the ring buffer wraps.
  map.recenter({1.7, -1.3, 1.1});
  map.recenter({1.9, -1.9, 1.1});
  ASSERT_TRUE(map.window().contains(p));
  EXPECT_EQ(map.keyOf(p), key_before_scroll);
  const Eigen::Vector3d keyOf_center = mgg::centerOf(
      mgg::keyOf(p, map.getResolution()), map.getResolution());
  EXPECT_TRUE(map.centerOf(key_before_scroll).isApprox(keyOf_center));
  EXPECT_EQ(map.getVoxelStatus(map.centerOf(key_before_scroll)),
            VoxelStatus::kOccupied);
}

TEST(RollingVoxelMap, VerticalPolicyAndHalo) {
  RollingVoxelMap ground(RollingWindowParams{});
  ground.recenter(kRobot);
  const double old_z = ground.window().min().z();
  ground.recenter({0.1, 0.1, 4.1});
  EXPECT_EQ(ground.window().min().z(), old_z);

  RollingWindowParams drone_params;
  drone_params.follow_vertical = true;
  RollingVoxelMap drone(drone_params);
  drone.recenter(kRobot);
  drone.recenter({0.1, 0.1, 4.0});
  EXPECT_NEAR(drone.window().center().z(), 4, 0.2);

  // One ray one voxel long: the origin voxel turns free, the next occupied.
  const MapChange change = ground.insertScan(
      {Eigen::Vector3d(0.1, 0.1, 1.3)}, kRobot, kRobot);
  ASSERT_EQ(change.boxes.size(), 1u);
  const Eigen::Vector3d neighbour(0.1, 0.1, 1.5);
  EXPECT_FALSE(mgg::changeReaches(change, probe(neighbour)));
  EXPECT_TRUE(mgg::dirtyRegions(change, 0.2)[0].contains(neighbour));
  EXPECT_FALSE(mgg::dirtyRegions(change, 0.2)[0].contains(
      Eigen::Vector3d(0.1, 0.1, 1.7)));
}

TEST(RollingVoxelMap, StableScanAndSingleContraryRay) {
  RollingVoxelMap map(RollingWindowParams{});
  mgg::test::SyntheticScene scene;
  scene.solids.emplace_back(Eigen::Vector3d(3.05, -3.0, -0.5),
                            Eigen::Vector3d(3.45, 3.0, 3.0));
  const auto points = mgg::test::syntheticScan(scene, kRobot);
  ASSERT_FALSE(points.empty());
  for (int i = 0; i < 3; ++i) map.insertScan(points, kRobot, kRobot);
  const Eigen::Vector3d wall_voxel(3.1, 0.1, 1.1);
  ASSERT_EQ(map.getVoxelStatus(wall_voxel), VoxelStatus::kOccupied);

  const std::uint64_t before = map.revision();
  const MapChange repeated = map.insertScan(points, kRobot, kRobot);
  EXPECT_EQ(repeated.revision, before);
  EXPECT_TRUE(repeated.boxes.empty());
  EXPECT_FALSE(repeated.everything);

  // Grazing flicker: one return passes straight through the wall voxel.
  map.insertScan({Eigen::Vector3d(5.1, 0.1, 1.1)}, kRobot, kRobot);
  const VoxelStatus after_one_miss = map.getVoxelStatus(wall_voxel);
  EXPECT_EQ(after_one_miss, VoxelStatus::kOccupied);
}

TEST(RollingVoxelMap, ResetForgetsEverything) {
  RollingVoxelMap map(RollingWindowParams{});
  const Eigen::Vector3d wall(2.1, 0.1, 1.1);
  map.insertScan({wall}, kRobot, kRobot);
  ASSERT_TRUE(map.getStatus());
  const std::uint64_t before = map.revision();
  const MapChange change = map.reset({0.3, 0.1, 3.1});
  EXPECT_TRUE(change.everything);
  EXPECT_GT(change.revision, before);
  EXPECT_EQ(map.getVoxelStatus(wall), VoxelStatus::kUnknown);
  // Reset re-places the ground window vertically as well.
  EXPECT_NEAR(map.window().center().z(), 3.1, 0.2);
}

TEST(RollingVoxelMap, MapInterfaceQueries) {
  RollingVoxelMap map(RollingWindowParams{});
  EXPECT_FALSE(map.getStatus());
  const Eigen::Vector3d wall(2.1, 0.1, 1.1);
  map.insertScan({wall}, kRobot, kRobot);
  EXPECT_TRUE(map.getStatus());
  EXPECT_DOUBLE_EQ(map.getResolution(), 0.2);

  Eigen::Vector3d end;
  EXPECT_EQ(map.getRayStatus(kRobot, Eigen::Vector3d(3.1, 0.1, 1.1), false,
                             end),
            VoxelStatus::kOccupied);
  EXPECT_TRUE(end.isApprox(wall));
  EXPECT_EQ(map.getRayStatus(kRobot, Eigen::Vector3d(1.9, 0.1, 1.1), true),
            VoxelStatus::kFree);
  const Eigen::Vector3d cell = Eigen::Vector3d::Constant(0.1);
  EXPECT_EQ(map.getBoxStatus({1.1, 0.1, 1.1}, cell, true), VoxelStatus::kFree);
  EXPECT_EQ(map.getBoxStatus({2.1, 0.1, 1.1}, cell, true),
            VoxelStatus::kOccupied);
  EXPECT_EQ(map.getBoxStatus({1.1, 0.5, 1.1}, cell, true),
            VoxelStatus::kUnknown);
  EXPECT_EQ(map.getBoxStatus({1.1, 0.5, 1.1}, cell, false),
            VoxelStatus::kFree);
  EXPECT_EQ(map.getPathStatus(kRobot, {1.9, 0.1, 1.1}, cell, true),
            VoxelStatus::kFree);
  EXPECT_EQ(map.getPathStatus(kRobot, {2.5, 0.1, 1.1}, cell, false),
            VoxelStatus::kOccupied);
  // Beyond the window everything is unknown.
  EXPECT_EQ(map.getVoxelStatus({30.1, 0.1, 1.1}), VoxelStatus::kUnknown);
  EXPECT_EQ(map.getBoxStatus({30.1, 0.1, 1.1}, cell, true),
            VoxelStatus::kUnknown);

  Eigen::Vector2d center;
  ASSERT_TRUE(map.getAxisAlignedXYCellCenter({-0.05, 0.31}, center));
  EXPECT_TRUE(center.isApprox(Eigen::Vector2d(-0.1, 0.3)));

  std::vector<Eigen::Vector3d> occupied, free;
  map.extractLocalMap(kRobot, Eigen::Vector3d::Constant(6.0), occupied, free);
  ASSERT_EQ(occupied.size(), 1u);
  EXPECT_TRUE(occupied[0].isApprox(wall));
  EXPECT_EQ(free.size(), 10u);
  // A thin box along the ray holds it all; turned across the ray, only the
  // robot's own voxel.
  const Eigen::Vector3d thin(6.0, 0.3, 0.3);
  map.extractLocalMapAlongAxis(kRobot, Eigen::Vector3d::UnitX(), thin,
                               occupied, free);
  EXPECT_EQ(occupied.size(), 1u);
  EXPECT_EQ(free.size(), 10u);
  map.extractLocalMapAlongAxis(kRobot, Eigen::Vector3d::UnitY(), thin,
                               occupied, free);
  EXPECT_EQ(occupied.size(), 0u);
  EXPECT_EQ(free.size(), 1u);
  map.extractLocalMapAlongAxis(kRobot, -Eigen::Vector3d::UnitX(), thin,
                               occupied, free);
  EXPECT_EQ(occupied.size(), 1u);
  EXPECT_EQ(free.size(), 10u);

  mgg::GainCounts gain;
  std::vector<std::pair<Eigen::Vector3d, VoxelStatus>> log;
  map.getScanStatusIterative(kRobot, {Eigen::Vector3d(3.1, 0.1, 1.1)}, gain,
                             log, mgg::SensorModel{});
  EXPECT_EQ(gain.occupied, 1);
  EXPECT_EQ(gain.free, 10);
  EXPECT_EQ(gain.unknown, 0);

  // Mutations outside a scan would bypass MapChange and stay unsupported.
  EXPECT_FALSE(map.augmentFreeBox(kRobot, Eigen::Vector3d::Constant(1.0)));
}

// Independent scan integration oracle: always walks the whole capped ray,
// then restricts observations to the window. No early-exit predicate here.
using ScanCell = std::array<std::int64_t, 3>;
struct FullWalkScanOracle {
  struct Cell { float odds = 0; VoxelStatus status = VoxelStatus::kUnknown; };
  std::map<ScanCell, Cell> cells;
  Eigen::AlignedBox3d window;
  double resolution;
  std::uint64_t revision;
  std::size_t visits = 0;

  MapChange insert(const std::vector<Eigen::Vector3d>& points,
                   const Eigen::Vector3d& origin) {
    std::map<ScanCell, bool> observations;
    for (const auto& point : points) {
      if (!point.allFinite()) continue;
      const auto ray = (point - origin).eval();
      const double length = ray.norm();
      if (!std::isfinite(length) || length <= 0) continue;
      const bool hit = length <= 20.0;
      const Eigen::Vector3d end = hit ? point : origin + ray * (20.0 / length);
      mgg::walkVoxels(origin, end, resolution, 1u << 22,
                     [&](const mgg::VoxelIndex& v) {
        ++visits;
        const Eigen::Vector3d lo = resolution * Eigen::Vector3d(v.x, v.y, v.z);
        if (!window.contains(lo + Eigen::Vector3d::Constant(resolution * .5)))
          return true;
        if ((end.array() >= lo.array()).all() &&
            (end.array() <= (lo.array() + resolution)).all()) return true;
        observations.try_emplace({v.x, v.y, v.z}, false);
        return true;
      });
      if (hit && window.contains(end)) {
        mgg::VoxelIndex key;
        mgg::voxelIndexOf(end, resolution, key);
        ScanCell at{key.x, key.y, key.z};
        for (int axis = 0; axis < 3; ++axis)
          at[axis] = std::clamp(at[axis],
              std::int64_t(std::llround(window.min()[axis] / resolution)),
              std::int64_t(std::llround(window.max()[axis] / resolution)) - 1);
        observations[at] = true;
      }
    }
    std::map<ScanCell, Eigen::AlignedBox3d> blocks;
    for (const auto& [at, hit] : observations) {
      auto& cell = cells[at];
      cell.odds = std::clamp(cell.odds + float(std::log(hit ? .7 / .3 : .4 / .6)),
                            float(std::log(.12 / .88)), float(std::log(.97 / .03)));
      // Current hits override historical free confidence, independently of
      // the full-ray traversal used by this reference integrator.
      if (hit) cell.odds = std::max(cell.odds, float(std::log(.7 / .3)));
      const auto next = cell.odds >= 0 ? VoxelStatus::kOccupied : VoxelStatus::kFree;
      if (next == cell.status) continue;
      cell.status = next;
      const Eigen::Vector3d lo = resolution * Eigen::Vector3d(at[0], at[1], at[2]);
      const Eigen::AlignedBox3d bounds(lo, lo + Eigen::Vector3d::Constant(resolution));
      ScanCell block;
      for (int axis = 0; axis < 3; ++axis)
        block[axis] = std::int64_t(std::floor(double(at[axis]) / 4));
      auto [it, added] = blocks.emplace(block, bounds);
      if (!added) it->second.extend(bounds);
    }
    MapChange result;
    if (!blocks.empty()) ++revision;
    result.revision = revision;
    for (const auto& [block, bounds] : blocks) result.boxes.push_back(bounds);
    return result;
  }
};

TEST(RollingVoxelMap, ScanInsertionMatchesFullWalkThroughScrollingWindows) {
  std::mt19937 random(73821);
  std::uniform_real_distribution<double> coordinate(-25, 25);
  for (double resolution : {.2, 1.0}) {
    for (const Eigen::Vector3d& robot : {Eigen::Vector3d(.1, .1, .1),
                                        Eigen::Vector3d(-5.1, 3.1, -2.1)}) {
      SCOPED_TRACE(::testing::Message() << resolution << " robot " << robot.transpose());
      RollingWindowParams params;
      params.resolution = resolution;
      params.window_size_m = {4, 4, 4};
      RollingVoxelMap map(params);
      map.reset(robot);
      FullWalkScanOracle oracle{{}, map.window(), resolution, map.revision()};
      Eigen::Vector3d current_robot = robot;
      for (int scan = 0; scan < 90; ++scan) {
        SCOPED_TRACE(scan);
        if (scan % 10 == 0) {
          // Scroll through positive/negative ring residues, retaining only
          // observations still inside the window; revisit evicted regions.
          current_robot = robot + resolution * Eigen::Vector3d(
              (scan / 10 % 3 - 1) * 7, (scan / 10 % 4 - 2) * 5, 0);
          map.recenter(current_robot);
          oracle.window = map.window();
          oracle.revision = map.revision();
          for (auto it = oracle.cells.begin(); it != oracle.cells.end();) {
            const auto& key = it->first;
            if (!oracle.window.contains(resolution * Eigen::Vector3d(
                    key[0] + .5, key[1] + .5, key[2] + .5)))
              it = oracle.cells.erase(it);
            else
              ++it;
          }
        }
        const auto center = map.window().center().eval();
        Eigen::Vector3d origin = center;
        if (scan % 3 == 0)
          origin += Eigen::Vector3d(coordinate(random), coordinate(random), coordinate(random));
        else if (scan % 3 == 1) origin = map.window().min();
        std::vector<Eigen::Vector3d> points;
        for (int i = 0; i < 7; ++i) {
          Eigen::Vector3d delta(coordinate(random), coordinate(random), coordinate(random));
          if (scan % 2 == 0) delta = (delta / resolution).array().round().matrix() * resolution;
          points.push_back(center + delta);
        }
        // Exact face/corner returns, stationary planes, entering rays and
        // mixed signs; endpoints just below/at/above the 20 m hit cutoff.
        points.push_back(map.window().min());
        points.push_back(map.window().max());
        points.push_back(center);
        for (int axis = 0; axis < 3; ++axis)
          for (double distance : {-30., -20., -19.999, 19.999, 20., 30.}) {
            Eigen::Vector3d end = origin;
            end[axis] += distance;
            points.push_back(end);
          }
        if (scan % 5 == 0) points.push_back(origin);
        const auto expected = oracle.insert(points, origin);
        const auto actual = map.insertScan(points, origin, current_robot);
        ASSERT_EQ(actual.revision, expected.revision);
        ASSERT_EQ(actual.everything, expected.everything);
        ASSERT_EQ(actual.boxes.size(), expected.boxes.size());
        for (std::size_t i = 0; i < expected.boxes.size(); ++i) {
          EXPECT_TRUE(actual.boxes[i].min().isApprox(expected.boxes[i].min()));
          EXPECT_TRUE(actual.boxes[i].max().isApprox(expected.boxes[i].max()));
        }
        const Eigen::Vector3d low = (map.window().min() / resolution).array().round();
        const int n = int(std::llround(4 / resolution));
        for (int x = 0; x < n; ++x)
          for (int y = 0; y < n; ++y)
            for (int z = 0; z < n; ++z) {
              const ScanCell key{std::int64_t(low.x()) + x,
                                 std::int64_t(low.y()) + y,
                                 std::int64_t(low.z()) + z};
              const auto found = oracle.cells.find(key);
              const auto state = found == oracle.cells.end() ? VoxelStatus::kUnknown : found->second.status;
              EXPECT_EQ(map.getVoxelStatus(resolution * Eigen::Vector3d(
                            key[0] + .5, key[1] + .5, key[2] + .5)), state);
            }
      }
    }
  }
}

TEST(RollingVoxelMap, ScanInsertionKeepsNearPlaneEndpointCleanup) {
  // The walk's boundary tolerance can expand an initial negative-side
  // cell twice below the low face, then visit the low-face cell during
  // endpoint cleanup. A one-cell exit halo would drop that final miss.
  for (double resolution : {.2, 1.0}) {
    for (double robot_coordinate : {2.1, -1.9}) {
      for (int axis = 0; axis < 3; ++axis) {
        for (bool high : {false, true}) {
          RollingWindowParams params;
          params.resolution = resolution;
          params.window_size_m = {4, 4, 4};
          const Eigen::Vector3d robot = Eigen::Vector3d::Constant(robot_coordinate);
          RollingVoxelMap map(params);
          map.reset(robot);
          FullWalkScanOracle oracle{{}, map.window(), resolution, map.revision()};
          const double face = high ? map.window().max()[axis] : map.window().min()[axis];
          const double toward = high ? INFINITY : -INFINITY;
          Eigen::Vector3d a = robot, b = robot;
          a[axis] = face == 0 ? (high ? 1e-16 : -1e-16) : std::nextafter(face, toward);
          b[axis] = face == 0 ? 2 * a[axis] : std::nextafter(a[axis], toward);
          SCOPED_TRACE(::testing::Message() << resolution << " " << a.transpose()
                       << " -> " << b.transpose());
          const auto expected = oracle.insert({b}, a);
          const auto actual = map.insertScan({b}, a, robot);
          ASSERT_EQ(actual.revision, expected.revision);
          ASSERT_EQ(actual.boxes.size(), expected.boxes.size());
          for (std::size_t i = 0; i < expected.boxes.size(); ++i) {
            EXPECT_TRUE(actual.boxes[i].min().isApprox(expected.boxes[i].min()));
            EXPECT_TRUE(actual.boxes[i].max().isApprox(expected.boxes[i].max()));
          }
          for (const auto& [key, cell] : oracle.cells)
            EXPECT_EQ(map.getVoxelStatus(resolution * Eigen::Vector3d(
                          key[0] + .5, key[1] + .5, key[2] + .5)), cell.status);
        }
      }
    }
  }
}


}  // namespace

// Reproduces the recorded robot2 departure: a slightly lower support return
// quantizes one cell below surrounding floor, lowering the projected body
// until its conservative sweep touches the surrounding floor voxel.
#include "mgg_core/departure.h"
#include "mgg_core/ground_projection.h"
TEST(RollingVoxelMap, MeasuredSupportAvoidsQuantizedFloorContact) {
  mgg::RollingVoxelMap map(mgg::RollingWindowParams{});
  const Eigen::Vector3d robot(.1, .1, .3);
  for (int x = -3; x <= 3; ++x)
    for (int y = -3; y <= 3; ++y) {
      const double height = x == 0 && y == 0 ? -.201 : -.159;
      const Eigen::Vector3d hit(.2*x+.1, .2*y+.1, height);
      map.insertScan({hit}, {hit.x(), hit.y(), 2.1}, robot);
    }
  mgg::PlanningParams params;
  params.max_ground_height = .4475;
  mgg::GroundProjection ground(map, params);
  Eigen::Vector3d point(.1, .1, .3475);
  mgg::VoxelStatus status;
  const double below = ground.projectSample(point, status);
  ASSERT_EQ(status, mgg::VoxelStatus::kOccupied);
  point.z() -= below - params.max_ground_height;
  EXPECT_NEAR(point.z(), -.201 + .4475, 1e-9);
  mgg::OrientedBox body;
  body.heading = 0;
  body.size = {.662, .63, .295};
  // Unknown air remains permitted only in this isolated body-occupancy test.
  // Occupied cells, including the surrounding floor, remain conservative.
  EXPECT_EQ(mgg::orientedBoxPathStatus(map, point, point, body, false, nullptr),
            mgg::VoxelStatus::kFree);
  const Eigen::Vector3d obstacle(.3, .1, .25);
  map.insertScan({obstacle}, {.3, .1, 2.1}, robot);
  EXPECT_EQ(mgg::orientedBoxPathStatus(map, point, point, body, false, nullptr),
            mgg::VoxelStatus::kOccupied);
}

TEST(RollingVoxelMap, MeasuredSurfaceMaxInvalidatesWithoutChangingOccupancy) {
  for (bool reverse : {false, true}) {
    mgg::RollingVoxelMap map(mgg::RollingWindowParams{});
    const Eigen::Vector3d origin(.1, .1, 1.1);
    const Eigen::Vector3d low(.1, .1, .21), high(.1, .1, .36);
    auto points = std::vector<Eigen::Vector3d>{low, high, low};
    if (reverse) std::reverse(points.begin(), points.end());
    map.insertScan(points, origin, origin);
    Eigen::Vector3d hit, ordinary;
    ASSERT_EQ(map.getGroundRayStatus(origin, {.1, .1, -1}, false, hit),
              mgg::VoxelStatus::kOccupied);
    EXPECT_DOUBLE_EQ(hit.z(), .36);
    ASSERT_EQ(map.getRayStatus(origin, {.1, .1, -1}, false, ordinary),
              mgg::VoxelStatus::kOccupied);
    EXPECT_NEAR(ordinary.z(), .3, 1e-12);
    const auto revision = map.revision();
    const auto changed = map.insertScan({{.1, .1, .38}}, origin, origin);
    EXPECT_GT(changed.revision, revision);
    EXPECT_TRUE(mgg::changeReaches(changed, probe(high)));
    EXPECT_EQ(map.getVoxelStatus(low), mgg::VoxelStatus::kOccupied);
    ASSERT_EQ(map.getGroundRayStatus(origin, {.1, .1, -1}, false, hit),
              mgg::VoxelStatus::kOccupied);
    EXPECT_DOUBLE_EQ(hit.z(), .38);
    const auto after = map.revision();
    map.insertScan({low}, origin, origin);
    EXPECT_EQ(map.revision(), after);
    map.getGroundRayStatus(origin, {.1, .1, -1}, false, hit);
    EXPECT_DOUBLE_EQ(hit.z(), .38);
    // Conservative occupied lifetime ends only when misses clear the cell.
    for (int i = 0; i < 20; ++i)
      map.insertScan({{.1, .1, -.9}}, origin, origin);
    ASSERT_EQ(map.getVoxelStatus(low), mgg::VoxelStatus::kFree);
    map.insertScan({low}, origin, origin);
    map.getGroundRayStatus(origin, {.1, .1, -1}, false, hit);
    EXPECT_DOUBLE_EQ(hit.z(), .21);
  }
}

TEST(RollingVoxelMap, MeasuredSurfaceFollowsResetAndScrollAndUnknownContract) {
  mgg::RollingWindowParams params;
  params.window_size_m = {2, 2, 2};
  mgg::RollingVoxelMap map(params);
  const Eigen::Vector3d robot(.1, .1, .1), origin(.1, .1, .8);
  const Eigen::Vector3d high(.1, .1, .36), low(.1, .1, .21);
  Eigen::Vector3d hit, ordinary;
  map.insertScan({high}, origin, robot);
  map.recenter({.3, .1, .1});
  map.getGroundRayStatus(origin, {.1, .1, -.8}, false, hit);
  EXPECT_DOUBLE_EQ(hit.z(), .36);
  EXPECT_EQ(map.getGroundRayStatus({.1, .1, 1.5}, {.1, .1, -.8}, true, hit),
            map.getRayStatus({.1, .1, 1.5}, {.1, .1, -.8}, true, ordinary));
  EXPECT_TRUE(hit.isApprox(ordinary));
  map.recenter({3.1, .1, .1});
  map.recenter(robot);
  EXPECT_EQ(map.getVoxelStatus(high), mgg::VoxelStatus::kUnknown);
  map.insertScan({low}, origin, robot);
  map.getGroundRayStatus(origin, {.1, .1, -.8}, false, hit);
  EXPECT_DOUBLE_EQ(hit.z(), .21);
  map.reset(robot);
  EXPECT_EQ(map.getVoxelStatus(low), mgg::VoxelStatus::kUnknown);
  map.insertScan({high}, origin, robot);
  map.resetMap();
  map.insertScan({low}, origin, robot);
  map.getGroundRayStatus(origin, {.1, .1, -.8}, false, hit);
  EXPECT_DOUBLE_EQ(hit.z(), .21);
}

#include "mgg_core/ground_layer.h"
TEST(RollingVoxelMap, MeasuredSupportTerrainBandKeepsFloorAndRefusesOverhang) {
  mgg::RollingVoxelMap map(mgg::RollingWindowParams{});
  const Eigen::Vector3d anchor(.1, .1, .2885);
  for (int x = -4; x <= 4; ++x)
    for (int y = -4; y <= 4; ++y) {
      const Eigen::Vector3d hit(.2*x+.1, .2*y+.1, -.159);
      map.insertScan({hit}, {hit.x(), hit.y(), 2.1}, anchor);
    }
  mgg::PlanningParams planning;
  planning.max_ground_height = .4475;
  planning.max_step_height = .08;
  planning.max_inclination = .47123;
  mgg::RobotParams robot;
  robot.size = {.612, .58, .245};
  robot.size_extension = {.05, .05, .05};
  mgg::GroundLayer layer(map, planning, robot);
  layer.reset(anchor, -.159);
  layer.recheck(std::chrono::steady_clock::now()+std::chrono::seconds(5));
  EXPECT_EQ(layer.verdict(anchor.head<2>()), mgg::GroundVerdict::kAdmitted);
  const auto change = map.insertScan({{.1, .1, .25}}, {.1, .1, 2.1}, anchor);
  layer.withdraw(change);
  layer.recheck(std::chrono::steady_clock::now()+std::chrono::seconds(5));
  EXPECT_EQ(layer.verdict(anchor.head<2>()), mgg::GroundVerdict::kRefusedOverhang);
}

TEST(RollingVoxelMap, MeasuredSupportTerrainKeepsStepAndUnknownRefusals) {
  for (bool unknown_band : {false, true}) {
    SCOPED_TRACE(unknown_band);
    mgg::RollingVoxelMap map(mgg::RollingWindowParams{});
    const Eigen::Vector3d anchor(.1, .1, .2885);
    for (int x = -4; x <= 4; ++x)
      for (int y = -4; y <= 4; ++y) {
        const double floor = !unknown_band && x >= 2 ? .35 : -.159;
        const Eigen::Vector3d hit(.2*x+.1, .2*y+.1, floor);
        map.insertScan({hit}, {hit.x(), hit.y(), unknown_band ? .01 : 2.1}, anchor);
      }
    mgg::PlanningParams planning;
    planning.max_ground_height = .4475;
    planning.max_step_height = .08;
    planning.max_inclination = .47123;
    mgg::RobotParams robot;
    robot.size = {.612, .58, .245};
    robot.size_extension = {.05, .05, .05};
    mgg::GroundLayer layer(map, planning, robot);
    layer.reset(anchor, -.159);
    layer.recheck(std::chrono::steady_clock::now()+std::chrono::seconds(5));
    EXPECT_EQ(layer.verdict({.3, .1}), unknown_band
        ? mgg::GroundVerdict::kUnknown : mgg::GroundVerdict::kRefusedStepGrade);
  }
}
