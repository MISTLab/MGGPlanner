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

// fleet6-integ9-r1 (2026-11-20): standing at the back of the hangar, robot_4
// kept the faces of the robots that had stood before it as walls 0.35 m high
// across its way for two minutes after they had gone: rays passing over a
// face's top return never clear it.
TEST(RollingVoxelMap, AReportedBodyIsKeptWhileItStandsAndForgottenOnceItHasMovedOn) {
  const Eigen::Vector3d sensor(0.1, 0.1, 0.7);
  // Another robot's face 1.4 m ahead, its top return 0.21 m up, and floor
  // seen beyond it, every ray to it passing over the face.
  std::vector<Eigen::Vector3d> face, floor;
  for (double y = -0.3; y <= 0.301; y += 0.05)
    for (double z = 0.05; z <= 0.211; z += 0.04) face.emplace_back(1.5, y, z);
  for (double x = 2.5; x <= 6.001; x += 0.1)
    for (double y = -1; y <= 1.001; y += 0.1) floor.emplace_back(x, y, 0);
  std::vector<Eigen::Vector3d> both = face;
  both.insert(both.end(), floor.begin(), floor.end());
  const Eigen::Vector3d face_voxel(1.5, 0.05, 0.21);
  using Body = RollingVoxelMap::PeerBody;
  const std::vector<Body> standing{{Eigen::Vector2d(2.0, 0), 1.1, 0.05}};
  const std::vector<Body> gone{{Eigen::Vector2d(6.0, 0), 1.1, 0.05}};
  for (const bool reported : {true, false}) {
    SCOPED_TRACE(reported);
    RollingVoxelMap map(RollingWindowParams{});
    const auto bodies = [&](const std::vector<Body>& b) {
      return reported ? b : std::vector<Body>{};
    };
    for (int i = 0; i < 5; ++i) map.insertScan(both, sensor, sensor, bodies(standing));
    ASSERT_EQ(map.getVoxelStatus(face_voxel), VoxelStatus::kOccupied);
    EXPECT_EQ(map.peerHeldCount() > 0, reported);
    // Still there, unseen for a while: still an obstacle.
    for (int i = 0; i < 10; ++i) map.insertScan(floor, sensor, sensor, bodies(standing));
    EXPECT_EQ(map.getVoxelStatus(face_voxel), VoxelStatus::kOccupied);
    // Gone 4 m on: reported, its face is forgotten and the next rays clear
    // it; unreported, it stays a wall.
    for (int i = 0; i < 3; ++i) map.insertScan(floor, sensor, sensor, bodies(gone));
    EXPECT_EQ(map.getVoxelStatus(face_voxel),
              reported ? VoxelStatus::kFree : VoxelStatus::kOccupied);
    EXPECT_EQ(map.peerHeldCount(), 0u);
  }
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
  ground.recenter({0.1, 0.1, kRobot.z() - 0.9});
  EXPECT_EQ(ground.window().min().z(), old_z);
  RollingVoxelMap ramp(RollingWindowParams{});
  ramp.recenter(kRobot);
  ramp.recenter({0.1, 0.1, kRobot.z() - 2.0});  // down a ramp
  EXPECT_NEAR(ramp.window().center().z(), kRobot.z() - 2.0, 0.2);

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
  struct Cell {
    float odds = 0;
    VoxelStatus status = VoxelStatus::kUnknown;
    double surface = -INFINITY;  // highest return while occupied
  };
  std::map<ScanCell, Cell> cells;
  Eigen::AlignedBox3d window;
  double resolution;
  std::uint64_t revision;
  std::size_t visits = 0;

  MapChange insert(const std::vector<Eigen::Vector3d>& points,
                   const Eigen::Vector3d& origin) {
    std::map<ScanCell, bool> observations;
    std::map<ScanCell, double> highest_hit;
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
        // As the map: a ray passing over an occupied voxel's surface leaves it.
        const auto known = cells.find({v.x, v.y, v.z});
        if (known != cells.end() && known->second.status == VoxelStatus::kOccupied) {
          double first = 0, last = 1;
          for (int axis = 0; axis < 3; ++axis) {
            if (std::abs(ray[axis]) < 1e-12) continue;
            double a = (lo[axis] - origin[axis]) / ray[axis];
            double b = (lo[axis] + resolution - origin[axis]) / ray[axis];
            if (a > b) std::swap(a, b);
            first = std::max(first, a);
            last = std::min(last, b);
          }
          const double run = std::max(0.0, last - first) * ray.head<2>().norm();
          const double fall = ray.z() < 0 ? run * std::tan(M_PI / 6) : 0.0;
          if (origin.z() + std::min(first * ray.z(), last * ray.z()) >
              known->second.surface - fall)
            return true;
        }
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
        auto [h, fresh] = highest_hit.try_emplace(at, end.z());
        if (!fresh) h->second = std::max(h->second, end.z());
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
      if (next != VoxelStatus::kOccupied) cell.surface = -INFINITY;
      else if (hit) cell.surface = std::max(cell.surface, highest_hit[at]);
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
    if (unknown_band) {
      EXPECT_EQ(layer.verdict({.3, .1}), mgg::GroundVerdict::kUnknown);
    } else {  // the floor before the step is floor; the step is refused
      EXPECT_EQ(layer.verdict({.3, .1}), mgg::GroundVerdict::kAdmitted);
      EXPECT_EQ(layer.verdict({.5, .1}), mgg::GroundVerdict::kRefusedStepGrade);
    }
  }
}

// Rays grazing a floor, from the depth camera 0.3 m over it, run through its
// voxels above the returns in them. They must not erase it; a ray down
// through its returns still clears it.
TEST(RollingVoxelMap, RaysOverASurfaceKeepIt) {
  RollingVoxelMap map(RollingWindowParams{});
  const Eigen::Vector3d camera(0.1, 0.1, 0.3), robot(0.1, 0.1, 1.1);
  const Eigen::Vector3d floor(2.1, 0.1, 0.05);
  for (int i = 0; i < 3; ++i) map.insertScan({floor}, camera, robot);
  ASSERT_EQ(map.getVoxelStatus(floor), VoxelStatus::kOccupied);
  for (int i = 0; i < 10; ++i)
    map.insertScan({Eigen::Vector3d(3.1, 0.1, 0.07)}, camera, robot);
  EXPECT_EQ(map.getVoxelStatus(floor), VoxelStatus::kOccupied);
  EXPECT_EQ(map.getVoxelStatus({1.1, 0.1, 0.25}), VoxelStatus::kFree);  // the air over it
  for (int i = 0; i < 10; ++i)  // down through the returns it holds
    map.insertScan({Eigen::Vector3d(2.1, 0.1, -0.6)}, Eigen::Vector3d(2.1, 0.1, 1.5), robot);
  EXPECT_EQ(map.getVoxelStatus(floor), VoxelStatus::kFree);
}

// The SubT corridor's ramps, 16 degrees: an OS1-32 0.71 m up meets the ramp
// going down at 6.5 degrees, and a level body over it clips its floor voxels.
// Both had the robot refuse the ramp from its crest and sit still on it
// (2026-10-23).
#include "mgg_core/certification_cache.h"
#include "mgg_core/ground_layer.h"
#include "mgg_core/local_planner.h"
TEST(RollingVoxelMap, ARampTheLidarScannedIsDrivenDown) {
  const double slope = std::tan(16 * M_PI / 180);
  const auto floor_at = [&](double x) { return x <= 0 ? 0.0 : -slope * x; };
  mgg::test::SyntheticScene scene;  // a 4.5 m tunnel, 3 m high, down from x 0
  scene.solids.emplace_back(Eigen::Vector3d(-20, -2.25, -0.5), Eigen::Vector3d(0, 2.25, 0));
  scene.solids.emplace_back(Eigen::Vector3d(-20, -2.25, 3), Eigen::Vector3d(0, 2.25, 3.5));
  for (double x = 0; x < 12; x += 0.05) {
    const double f = floor_at(x + 0.025);
    scene.solids.emplace_back(Eigen::Vector3d(x, -2.25, -6), Eigen::Vector3d(x + 0.05, 2.25, f));
    scene.solids.emplace_back(Eigen::Vector3d(x, -2.25, f + 3), Eigen::Vector3d(x + 0.05, 2.25, f + 3.5));
  }
  scene.solids.emplace_back(Eigen::Vector3d(12, -3, -6), Eigen::Vector3d(12.5, 3, 4));
  scene.solids.emplace_back(Eigen::Vector3d(-20.5, -3, -6), Eigen::Vector3d(-20, 3, 4));
  scene.solids.emplace_back(Eigen::Vector3d(-20, -3, -6), Eigen::Vector3d(20, -2.25, 3));
  scene.solids.emplace_back(Eigen::Vector3d(-20, 2.25, -6), Eigen::Vector3d(20, 3, 3));
  mgg::test::SyntheticLidar lidar;
  lidar.azimuth_rays = 512;
  lidar.elevation_rays = 32;
  lidar.min_elevation_rad = -0.3927;
  lidar.max_elevation_rad = 0.3927;
  RollingWindowParams params;
  params.resolution = 0.2;
  params.window_size_m = {16, 16, 8};
  mgg::PlanningParams planning;  // the Bunker's
  planning.max_ground_height = 0.525;
  planning.max_step_height = 0.15;
  planning.max_inclination = 0.471;
  planning.max_negative_inclination = 0.471;
  planning.min_observed_ground_fraction = 0.75;
  planning.v_max = 1.5;
  mgg::RobotParams robot;
  robot.type = mgg::RobotType::kGroundRobot;
  robot.size = {1.023, 0.778, 0.4};
  robot.size_extension = {0.05, 0.05, 0.05};
  robot.size_extension_min.setZero();
  robot.bound_mode = mgg::BoundModeType::kExactBound;
  for (double start : {-1.0, 2.0}) {  // before the crest, and on the ramp
    SCOPED_TRACE(start);
    RollingVoxelMap map(params);
    for (double x = -6; x <= start + 1e-9; x += 0.1) {  // a scan every 0.1 m
      const Eigen::Vector3d sensor(x - 0.15, 0, floor_at(x) + 0.71);
      map.insertScan(mgg::test::syntheticScan(scene, sensor, lidar), sensor,
                     Eigen::Vector3d(x, 0, floor_at(x) + 0.525));
    }
    mgg::GroundLayer layer{map, planning, robot};
    mgg::CertificationCache cache{mgg::dependencyHalos(robot, planning, 0.2, 5)};
    mgg::LocalPlanInputs in;
    in.pose = {start, 0, floor_at(start) + 0.525, 0};
    layer.reset(in.pose.head<3>(), 0);
    layer.recheck(std::chrono::steady_clock::now() + std::chrono::seconds(20));
    mgg::LocalPlanner planner(map, layer, cache, planning, robot);
    in.session_id = "session";
    in.request_id = "request";
    in.target = Eigen::Vector3d(6, 0, floor_at(6) + 0.525);
    const auto result = planner.plan(in, {});
    ASSERT_TRUE(result.path) << result.reason << " " << result.blocked_cause;
    EXPECT_GT(result.path->poses.back().x(), 1.5);  // down onto the ramp
  }
}

// Ground beside a wall or a rock is floor; only the obstacle is refused.
// Probing 0.4 m into them refused a robot's half-width round every one,
// which its footprint paid again: a 1.45 m gap beside SubT rubble read
// 0.6 m (2026-10-23).
TEST(RollingVoxelMap, ObstaclesAreRefusedOnlyWhereTheyStand) {
  mgg::test::SyntheticScene scene;
  scene.solids.emplace_back(Eigen::Vector3d(-20, -2.25, -0.5), Eigen::Vector3d(20, 2.25, 0));
  scene.solids.emplace_back(Eigen::Vector3d(-20, -2.25, 3), Eigen::Vector3d(20, 2.25, 3.5));
  scene.solids.emplace_back(Eigen::Vector3d(-20, -3, -1), Eigen::Vector3d(20, -2.25, 3.5));
  scene.solids.emplace_back(Eigen::Vector3d(-20, 2.25, -1), Eigen::Vector3d(20, 3, 3.5));
  scene.solids.emplace_back(Eigen::Vector3d(-20.5, -3, -1), Eigen::Vector3d(-20, 3, 4));
  scene.solids.emplace_back(Eigen::Vector3d(20, -3, -1), Eigen::Vector3d(20.5, 3, 4));
  scene.solids.emplace_back(Eigen::Vector3d(2.03, -0.47, 0), Eigen::Vector3d(3.03, 0.53, 0.5));  // rubble
  mgg::test::SyntheticLidar lidar;
  lidar.azimuth_rays = 512; lidar.elevation_rays = 32;
  lidar.min_elevation_rad = -0.3927; lidar.max_elevation_rad = 0.3927;
  RollingWindowParams params; params.resolution = 0.2; params.window_size_m = {16, 16, 8};
  mgg::PlanningParams planning;
  planning.max_ground_height = 0.525; planning.max_step_height = 0.15;
  planning.max_inclination = 0.471; planning.max_negative_inclination = 0.471;
  planning.min_observed_ground_fraction = 0.75; planning.v_max = 1.5;
  mgg::RobotParams robot;
  robot.type = mgg::RobotType::kGroundRobot;
  robot.size = {1.023, 0.778, 0.4}; robot.size_extension = {0.05, 0.05, 0.05};
  robot.size_extension_min.setZero();
  robot.bound_mode = mgg::BoundModeType::kExactBound;
  RollingVoxelMap map(params);
  for (double x = -4; x <= 0 + 1e-9; x += 0.1) {
    const Eigen::Vector3d sensor(x - 0.15, 0.7, 0.71);
    map.insertScan(mgg::test::syntheticScan(scene, sensor, lidar), sensor, Eigen::Vector3d(x, 0.7, 0.525));
  }
  mgg::GroundLayer layer{map, planning, robot};
  layer.reset({0, 0.7, 0.525}, 0);
  layer.recheck(std::chrono::steady_clock::now() + std::chrono::seconds(20));
  using mgg::GroundVerdict;
  for (double x : {0.5, 1.5, 3.5})  // the wall at y 2.25
    EXPECT_EQ(layer.verdict({x, 2.1}), GroundVerdict::kAdmitted) << x;
  EXPECT_EQ(layer.verdict({1.9, 0.1}), GroundVerdict::kAdmitted);  // box from x 2.03
  EXPECT_EQ(layer.verdict({2.3, 0.1}), GroundVerdict::kRefusedStepGrade);
  EXPECT_EQ(layer.verdict({2.5, 0.7}), GroundVerdict::kAdmitted);  // its side at y 0.53
  EXPECT_EQ(layer.verdict({2.5, 0.3}), GroundVerdict::kRefusedStepGrade);
}

TEST(RollingVoxelMap, ABodyAboveAVoxelsMiddleMeetsOnlyItsUpperReturns) {
  // A round tube's wall through one voxel (x 0.4..0.6, z 0.2..0.4): 0.45 m
  // out at its foot, 0.58 m at its top.
  RollingVoxelMap map(RollingWindowParams{});
  const Eigen::Vector3d sensor(0.0, 0.1, 0.3);
  map.insertScan({{0.45, 0.1, 0.22}, {0.58, 0.1, 0.38}}, sensor, sensor);
  const Eigen::AlignedBox2d body_side(Eigen::Vector2d(0.4, 0.0),
                                      Eigen::Vector2d(0.5, 0.2));
  // From 0.32 m up the body clears the wall; from 0.22 m it meets its foot.
  EXPECT_EQ(map.getStaticCellStatus({0.5, 0.1, 0.42}, 0.2, false, false, body_side),
            VoxelStatus::kFree);
  EXPECT_EQ(map.getStaticCellStatus({0.5, 0.1, 0.32}, 0.2, false, false, body_side),
            VoxelStatus::kOccupied);
  const Eigen::AlignedBox2d farther(Eigen::Vector2d(0.4, 0.0),
                                    Eigen::Vector2d(0.6, 0.2));
  EXPECT_EQ(map.getStaticCellStatus({0.5, 0.1, 0.42}, 0.2, false, false, farther),
            VoxelStatus::kOccupied);
}

TEST(RollingVoxelMap, TheBodyMeetsWallReturnsNotTheirWholeVoxels) {
  // Walls 1.06 m apart, faces 0.13 m into their voxels: whole voxels leave
  // 0.8 m between them.
  RollingVoxelMap map(RollingWindowParams{});
  std::vector<Eigen::Vector3d> wall;
  for (double x = -1.0; x <= 1.0 + 1e-9; x += 0.05)
    for (double z = 0.2; z <= 0.8 + 1e-9; z += 0.1)
      for (double y : {-0.53, 0.53}) wall.emplace_back(x, y, z);
  const Eigen::Vector3d sensor(0.0, 0.0, 0.5);
  map.insertScan(wall, sensor, sensor);
  mgg::OrientedBox body;
  body.size = {1.0, 0.82, 0.4};
  const Eigen::Vector3d a(-0.3, 0.0, 0.5), b(0.3, 0.0, 0.5);
  EXPECT_EQ(mgg::orientedBoxPathStatus(map, a, b, body, false, nullptr),
            VoxelStatus::kFree);
  body.size.y() = 1.1;
  EXPECT_EQ(mgg::orientedBoxPathStatus(map, a, b, body, false, nullptr),
            VoxelStatus::kOccupied);
  // Turned 30 degrees, the 0.82 m body's corners reach the walls.
  body.size.y() = 0.82;
  body.heading = M_PI / 6;
  EXPECT_EQ(mgg::orientedBoxPathStatus(map, a, a, body, false, nullptr),
            VoxelStatus::kOccupied);
  // Axis-aligned box queries keep whole voxels.
  EXPECT_EQ(map.getBoxStatus(a, {1.0, 0.82, 0.4}, false), VoxelStatus::kOccupied);
  // Returns are forgotten with occupancy: a lone return later bounds alone.
  const Eigen::Vector3d post(0.1, 0.3, 0.5);
  map.insertScan({post}, sensor, sensor);
  const Eigen::AlignedBox2d left(Eigen::Vector2d(0.0, 0.2), Eigen::Vector2d(0.05, 0.4));
  const Eigen::AlignedBox2d middle(Eigen::Vector2d(0.08, 0.2), Eigen::Vector2d(0.12, 0.4));
  EXPECT_EQ(map.getStaticCellStatus({0.1, 0.3, 0.5}, 0.1, true, true, left),
            VoxelStatus::kFree);
  EXPECT_EQ(map.getStaticCellStatus({0.1, 0.3, 0.5}, 0.1, true, true, middle),
            VoxelStatus::kOccupied);
}

TEST(RollingVoxelMap, DistanceAndGradientTracksWallsScrollingAndReset) {
  RollingWindowParams params;
  params.window_size_m = Eigen::Vector3d(8.0, 8.0, 4.0);
  params.resolution = 0.2;
  params.follow_vertical = true;
  RollingVoxelMap map(params);

  // Unplaced / empty map returns nullopt.
  EXPECT_FALSE(map.distanceAndGradient({0.0, 0.0, 1.0}));

  // Insert a vertical wall at x = 2.1 (voxel [2.0, 2.2]), spanning y, z.
  std::vector<Eigen::Vector3d> wall;
  for (double y = -2.0; y <= 2.0 + 1e-9; y += 0.1)
    for (double z = 0.0; z <= 2.4 + 1e-9; z += 0.1)
      wall.emplace_back(2.1, y, z);
  const Eigen::Vector3d sensor(0.0, 0.0, 1.2);
  map.insertScan(wall, sensor, sensor);

  // Query at x = 0.9 (1.1 m from wall face at x = 2.0): distance ~ 1.1 m, -x gradient.
  const auto free_dg = map.distanceAndGradient({0.9, 0.0, 1.2});
  ASSERT_TRUE(free_dg);
  EXPECT_NEAR(free_dg->distance, 1.1, 0.05);
  EXPECT_LT(free_dg->gradient.x(), -0.9);
  EXPECT_NEAR(free_dg->gradient.y(), 0.0, 0.1);
  EXPECT_NEAR(free_dg->gradient.z(), 0.0, 0.1);

  // Inside wall voxel center x = 2.1: negative distance.
  const auto wall_dg = map.distanceAndGradient({2.1, 0.0, 1.2});
  ASSERT_TRUE(wall_dg);
  EXPECT_LT(wall_dg->distance, 0.0);

  // Scroll the window forward by 1.0 m: ESDF stays exact in world coordinates.
  map.recenter({1.0, 0.0, 1.2});
  const auto scrolled_dg = map.distanceAndGradient({0.9, 0.0, 1.2});
  ASSERT_TRUE(scrolled_dg);
  EXPECT_NEAR(scrolled_dg->distance, 1.1, 0.05);
  EXPECT_LT(scrolled_dg->gradient.x(), -0.9);

  // Reset forgets everything -> returns nullopt again until next scan.
  map.reset({1.0, 0.0, 1.2});
  EXPECT_FALSE(map.distanceAndGradient({0.9, 0.0, 1.2}));
}
