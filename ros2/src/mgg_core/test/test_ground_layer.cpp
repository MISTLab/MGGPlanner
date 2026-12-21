#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <new>
#include <optional>
#include <queue>
#include <random>
#include <limits>
#include <thread>
#include <tuple>

#include "mgg_core/ground_layer.h"
#include "mgg_core/planning_cancellation.h"
#include "terrain_fixture.h"
#include "voxel_runs_map.h"

// Every allocation of this test binary, counted (a work measure that does
// not depend on timing: AWithdrawalAllocatesNothingOnceWarm).
static std::atomic<std::size_t> g_allocations{0};
void* operator new(std::size_t size) {
  g_allocations.fetch_add(1, std::memory_order_relaxed);
  if (void* p = std::malloc(size ? size : 1)) return p;
  throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

namespace mgg {
// The old implementation is the oracle: inspect every stored dependency,
// including parent halos retained across rolling-window remaps.
struct GroundLayerPendingTestPeer {
  static bool exhaustive(const GroundLayer& layer, const Eigen::AlignedBox3d& box) {
    MapChange change;
    change.boxes.push_back(box);
    return std::any_of(layer.columns_.begin(), layer.columns_.end(),
        [&](const auto& c) { return c.dirty && changeReaches(change, c.dependency); });
  }
  static std::vector<Eigen::AlignedBox3d> dependencies(const GroundLayer& layer) {
    std::vector<Eigen::AlignedBox3d> out;
    for (const auto& c : layer.columns_) out.push_back(c.dependency);
    return out;
  }
  static int count(const GroundLayer& layer) {
    return std::count_if(layer.columns_.begin(), layer.columns_.end(),
                         [](const auto& c) { return c.dirty; });
  }
  static void onlyDirty(GroundLayer& layer, size_t index) {
    for (size_t i = 0; i < layer.columns_.size(); ++i)
      layer.columns_[i].dirty = i == index;
    layer.pending_count_ = index < layer.columns_.size() ? 1 : 0;
  }
  static size_t parents(const GroundLayer& layer) {
    return std::count_if(layer.columns_.begin(), layer.columns_.end(),
                         [](const auto& c) { return c.parent >= 0; });
  }
  static size_t reached(const GroundLayer& layer, const MapChange& change) {
    return std::count_if(layer.columns_.begin(), layer.columns_.end(),
        [&](const auto& c) { return changeReaches(change, c.dependency); });
  }
  // The cascade: every withdrawn column is measured again when rechecked.
  static void forgetMeasurements(GroundLayer& layer) {
    for (auto& c : layer.columns_) c.measured = false;
  }
  // What a later withdrawal or flood reads of a column besides ColumnState.
  static std::pair<bool, Eigen::AlignedBox3d> withdrawal(const GroundLayer& layer,
                                                        int index) {
    return {layer.columns_[index].evaluated, layer.columns_[index].dependency};
  }
  // The old withdrawal: every column tested against every box, then the
  // descendants of every pending column.
  static void exhaustiveWithdraw(GroundLayer& layer, const MapChange& change) {
    auto& columns = layer.columns_;
    for (int i = 0; i < static_cast<int>(columns.size()); ++i)
      if (changeReaches(change, columns[i].dependency)) layer.markChanged(i);
    std::vector<std::vector<int>> children(columns.size());
    std::queue<int> queue;
    for (int i = 0; i < static_cast<int>(columns.size()); ++i) {
      if (columns[i].parent >= 0) children[columns[i].parent].push_back(i);
      if (columns[i].dirty) queue.push(i);
    }
    for (; !queue.empty(); queue.pop())
      for (const int child : children[queue.front()])
        if (!columns[child].dirty) {
          layer.markPending(child);
          queue.push(child);
        }
  }
  // What a withdrawal leaves: each column's pending, measured and verdict.
  static std::vector<std::tuple<bool, bool, GroundVerdict>> withdrawn(const GroundLayer& layer) {
    std::vector<std::tuple<bool, bool, GroundVerdict>> out;
    for (const auto& c : layer.columns_) out.emplace_back(c.dirty, c.measured, c.verdict);
    return out;
  }
};
namespace {
using Clock = std::chrono::steady_clock;

std::map<std::pair<std::int64_t, std::int64_t>, double> terrain(
    const std::function<double(double)>& height) {
  std::map<std::pair<std::int64_t, std::int64_t>, double> tops;
  for (int x = -20; x < 20; ++x)
    for (int y = -20; y < 20; ++y)
      tops[{x, y}] = height((x + 0.5) * 0.2);
  return tops;
}

class LayerMap : public mgg_test::TerrainFixture {
 public:
  explicit LayerMap(const std::function<double(double)>& height)
      : TerrainFixture(0.2, terrain(height)) {}
  std::optional<Eigen::AlignedBox3d> windowBounds() const override {
    return bounds;
  }
  VoxelStatus getRayStatus(const Eigen::Vector3d& a, const Eigen::Vector3d& b,
                           bool stop, Eigen::Vector3d& end) const override {
    ++ray_queries;
    if (!support_visible) {
      end = b;
      return VoxelStatus::kUnknown;
    }
    if (ceiling && a.z() >= 0.3 && b.z() <= 0.3) {
      end = {a.x(), a.y(), 0.3};
      return VoxelStatus::kOccupied;
    }
    return TerrainFixture::getRayStatus(a, b, stop, end);
  }
  VoxelStatus getBoxStatus(const Eigen::Vector3d& p,
                           const Eigen::Vector3d& size, bool stop) const override {
    if (slow_body) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    if (!sweeping) checked_bodies.push_back(p);  // a column's own body check
    if (unknown_body) return VoxelStatus::kUnknown;
    if (ceiling && (p.z() - size.z() / 2 <= 0.3) &&
        (p.z() + size.z() / 2 >= 0.3)) return VoxelStatus::kOccupied;
    return TerrainFixture::getBoxStatus(p, size, stop);
  }
  VoxelStatus getPathStatus(const Eigen::Vector3d& a, const Eigen::Vector3d& b,
                            const Eigen::Vector3d& size, bool stop) const override {
    sweeping = true;
    const VoxelStatus status = TerrainFixture::getPathStatus(a, b, size, stop);
    sweeping = false;
    return status;
  }
  std::optional<Eigen::AlignedBox3d> bounds =
      Eigen::AlignedBox3d(Eigen::Vector3d(-2, -2, -2), Eigen::Vector3d(2, 2, 3));
  mutable bool sweeping = false;
  bool ceiling = false;
  bool support_visible = true;
  bool unknown_body = false;
  mutable int ray_queries = 0;
  bool slow_body = false;
  mutable std::vector<Eigen::Vector3d> checked_bodies;
};
// Voxel-centre ray hits, including an occupied start voxel, as in the
// production rolling map. Unlike TerrainFixture, the floor has thickness.
class StackedGroundMap : public LayerMap {
 public:
  explicit StackedGroundMap(bool raised_floor = false)
      : LayerMap([](double) { return 0.0; }), raised_floor_(raised_floor) {}

  VoxelStatus getVoxelStatus(const Eigen::Vector3d& p) const override {
    return occupied(keyOf(p, getResolution())) ? VoxelStatus::kOccupied
                                               : VoxelStatus::kFree;
  }
  VoxelStatus getRayStatus(const Eigen::Vector3d& a, const Eigen::Vector3d& b,
                           bool, Eigen::Vector3d& end) const override {
    // GroundLayer casts only vertical downward rays. Include the start
    // cell, even when a starts inside a buried occupied floor voxel.
    VoxelKey cell = keyOf(a, getResolution());
    const int last_z = keyOf(b, getResolution()).z;
    for (; cell.z >= last_z; --cell.z) {
      if (occupied(cell)) {
        end = centerOf(cell, getResolution());
        return VoxelStatus::kOccupied;
      }
    }
    end = b;
    return VoxelStatus::kFree;
  }
  VoxelStatus getBoxStatus(const Eigen::Vector3d& p,
                           const Eigen::Vector3d& size, bool) const override {
    const VoxelKey low = keyOf(p - size / 2, getResolution());
    const VoxelKey high = keyOf(p + size / 2, getResolution());
    for (int x = low.x; x <= high.x; ++x)
      for (int y = low.y; y <= high.y; ++y)
        for (int z = low.z; z <= high.z; ++z)
          if (occupied({x, y, z})) return VoxelStatus::kOccupied;
    return VoxelStatus::kFree;
  }

 private:
  bool occupied(const VoxelKey& cell) const {
    const int top = raised_floor_ && cell.x >= 4 ? 1 : 0;
    // A single-voxel neighbour alongside the two-voxel-thick seed column
    // also catches a false parent-height discontinuity after projection.
    return cell.z == top || (cell.x != 1 && cell.z == top - 1);
  }
  const bool raised_floor_;
};

PlanningParams planning() {
  PlanningParams p;
  p.max_ground_height = 0.6;
  p.max_step_height = 0.15;
  p.max_inclination = 20 * M_PI / 180;
  return p;
}
RobotParams robot() {
  RobotParams r;
  r.size = {1.2, 0.8, 0.5};
  return r;
}
void finish(GroundLayer& layer) { layer.recheck(Clock::now() + std::chrono::seconds(5)); }
int cost(const GroundLayer& layer, const Eigen::Vector2d& p) {
  const int width = static_cast<int>(std::sqrt(layer.occupancy().size()));
  const Eigen::Vector2d index = (p - layer.origin()) / 0.2;
  return layer.occupancy().at(static_cast<int>(std::floor(index.y())) * width +
                             static_cast<int>(std::floor(index.x())));
}
MapChange changeAt(const Eigen::Vector3d& p) {
  MapChange c;
  c.boxes.emplace_back(p - Eigen::Vector3d::Constant(0.01),
                       p + Eigen::Vector3d::Constant(0.01));
  return c;
}

void expectPendingOracle(const GroundLayer& layer) {
  EXPECT_EQ(layer.pendingCount(), GroundLayerPendingTestPeer::count(layer));
  const auto check = [&](const Eigen::AlignedBox3d& box) {
    EXPECT_EQ(layer.pending(box), GroundLayerPendingTestPeer::exhaustive(layer, box))
        << "query " << box.min().transpose() << " -> " << box.max().transpose();
  };
  std::mt19937 random(721);
  std::uniform_real_distribution<double> position(-12, 12), size(0, 4);
  for (int i = 0; i < 500; ++i) {
    Eigen::Vector3d low(position(random), position(random), position(random));
    check({low, low + Eigen::Vector3d(size(random), size(random), size(random))});
  }
  for (const auto& dependency : GroundLayerPendingTestPeer::dependencies(layer)) {
    if (dependency.isEmpty()) continue;
    // All corners, both exactly touching and within/outside the inclusive slack.
    for (int corner = 0; corner < 8; ++corner) {
      Eigen::Vector3d point;
      for (int axis = 0; axis < 3; ++axis)
        point[axis] = corner & (1 << axis) ? dependency.max()[axis] : dependency.min()[axis];
      for (double delta : {-2e-9, -0.5e-9, 0.0, 0.5e-9, 2e-9}) {
        const Eigen::Vector3d at = point + Eigen::Vector3d::Constant(delta);
        check({at, at});
      }
    }
  }
  check(Eigen::AlignedBox3d{});
  check({Eigen::Vector3d(1, 1, 1), Eigen::Vector3d(-1, -1, -1)});
  const double inf = std::numeric_limits<double>::infinity();
  check({Eigen::Vector3d::Constant(-inf), Eigen::Vector3d::Constant(inf)});
  check({Eigen::Vector3d(-inf, 0, -1), Eigen::Vector3d(0, inf, 1)});
  const double nan = std::numeric_limits<double>::quiet_NaN();
  check({Eigen::Vector3d(nan, 0, -1), Eigen::Vector3d(1, 1, 1)});
  check({Eigen::Vector3d::Constant(-1e300), Eigen::Vector3d::Constant(1e300)});
}

TEST(GroundLayer, BoundedPendingMatchesFullScanThroughWindowLifecycle) {
  for (double width : {1.2, 4.0}) {
    LayerMap map([](double x) { return x > 0.8 ? 0.3 : 0.0; });
    auto body = robot();
    body.size.x() = width;  // probe-dominated and body-dominated dependency halos
    GroundLayer layer(map, planning(), body);
    expectPendingOracle(layer);  // no grid yet
    layer.reset({0.1, 0.1, 0.6}, 0);
    expectPendingOracle(layer);
    finish(layer);
    expectPendingOracle(layer);
    layer.withdraw(changeAt({1.8, 1.2, -0.1}));
    expectPendingOracle(layer);
    layer.recheck(Clock::now());  // expired repair keeps withdrawn dependencies
    expectPendingOracle(layer);
    map.bounds->translate(Eigen::Vector3d(0.4, -0.2, 0));
    layer.recenter({0.5, -0.1, 0.6}, 0);
    expectPendingOracle(layer);
    layer.recheck(Clock::now() + std::chrono::milliseconds(1));
    expectPendingOracle(layer);
    map.bounds->translate(Eigen::Vector3d(1e-11, -1e-11, 0));
    layer.recenter({0.5, -0.1, 0.6}, 0);  // tolerated centre remapping
    expectPendingOracle(layer);
    layer.reset({0.5, -0.1, 0.6}, 0.2);
    expectPendingOracle(layer);
  }
}

TEST(GroundLayer, BoundedPendingFindsIsolatedParentHaloAtFaces) {
  LayerMap map([](double) { return 0.0; });
  GroundLayer layer(map, planning(), robot());
  layer.reset({0.1, 0.1, 0.6}, 0);
  finish(layer);
  ASSERT_GT(GroundLayerPendingTestPeer::parents(layer), 0u);
  for (int scroll = 0; scroll < 2; ++scroll) {
    const auto dependencies = GroundLayerPendingTestPeer::dependencies(layer);
    for (size_t i = 0; i < dependencies.size(); ++i) {
      auto isolated = layer;
      GroundLayerPendingTestPeer::onlyDirty(isolated, i);
      const auto& box = dependencies[i];
      for (int axis = 0; axis < 3; ++axis) {
        for (bool high : {false, true}) {
          auto point = box.center().eval();
          point[axis] = high ? box.max()[axis] : box.min()[axis];
          const Eigen::AlignedBox3d face(point, point);
          ASSERT_TRUE(GroundLayerPendingTestPeer::exhaustive(isolated, face));
          EXPECT_TRUE(isolated.pending(face)) << "column " << i << " axis " << axis;
          point[axis] += high ? 2e-9 : -2e-9;
          const Eigen::AlignedBox3d outside(point, point);
          EXPECT_FALSE(isolated.pending(outside));
        }
      }
    }
    map.bounds->translate(Eigen::Vector3d(-0.4, 0.2, 0));
    layer.recenter({-0.3, 0.3, 0.6}, 0);
  }
}

TEST(GroundLayer, BoundedPendingPreservesAccumulatedRemapDriftAtLargeOrigin) {
  LayerMap map([](double) { return 0.0; });
  const double world = 1e9;
  map.bounds->translate(Eigen::Vector3d(world, 0, 0));
  GroundLayer layer(map, planning(), robot());
  layer.reset({world + 0.1, 0.1, 0.6}, 0);
  // Relative isApprox permits sub-cell remapping here. Every individual
  // displacement fits one spare cell, but a retained dependency does not
  // move, so repeated remaps accumulate more drift than that spare cell.
  for (int i = 0; i < 40; ++i) {
    map.bounds->translate(Eigen::Vector3d(0.09, 0, 0));
    layer.recenter({world + 0.1 + (i + 1) * 0.09, 0.1, 0.6}, 0);
  }
  const auto dependencies = GroundLayerPendingTestPeer::dependencies(layer);
  ASSERT_GT(dependencies.size(), 210u);
  GroundLayerPendingTestPeer::onlyDirty(layer, 210);
  const Eigen::Vector3d at = dependencies[210].center();
  const Eigen::AlignedBox3d old_dependency(at, at);
  ASSERT_TRUE(GroundLayerPendingTestPeer::exhaustive(layer, old_dependency));
  ASSERT_TRUE(layer.pending(old_dependency));
  expectPendingOracle(layer);
}

TEST(GroundLayer, PendingFallsBackWhenWorldCoordinatesCannotResolveCells) {
  for (double world : {-1e16, 1e16}) {
    LayerMap map([](double) { return 0.0; });
    map.bounds->translate(Eigen::Vector3d(world, 0, 0));
    GroundLayer layer(map, planning(), robot());
    layer.reset({world, 0.1, 0.6}, 0);
    const auto dependencies = GroundLayerPendingTestPeer::dependencies(layer);
    for (size_t i = 0; i < dependencies.size(); ++i) {
      auto isolated = layer;
      GroundLayerPendingTestPeer::onlyDirty(isolated, i);
      const auto& box = dependencies[i];
      for (const Eigen::Vector3d at : {box.min().eval(), box.max().eval()}) {
        const Eigen::AlignedBox3d face(at, at);
        ASSERT_TRUE(GroundLayerPendingTestPeer::exhaustive(isolated, face));
        EXPECT_TRUE(isolated.pending(face));
      }
    }
  }
}

// withdraw tests each box against the columns near it only (anyColumnNear,
// as pending does): it must leave what testing every column against every
// box left, through the window's lifecycle, at accumulated remap drift and
// where coordinates cannot resolve cells (a full pass then).
void expectWithdrawOracle(const GroundLayer& layer, const Eigen::Vector3d& at) {
  std::mt19937 random(523);
  std::uniform_real_distribution<double> position(-3, 3), size(0, 1.5);
  const double inf = std::numeric_limits<double>::infinity();
  const auto dependencies = GroundLayerPendingTestPeer::dependencies(layer);
  for (int i = 0; i < 120; ++i) {
    MapChange change;
    for (int b = 0; b <= i % 4; ++b) {
      const Eigen::Vector3d low =
          at + Eigen::Vector3d(position(random), position(random), position(random) / 2);
      change.boxes.emplace_back(low, low + Eigen::Vector3d(size(random), size(random), size(random)));
    }
    if (i % 10 == 1) change.boxes.emplace_back();  // empty
    if (i % 10 == 2)  // a scroll slab, unbounded across the window
      change.boxes.emplace_back(Eigen::Vector3d(at.x() + 1.0, -inf, -inf),
                                Eigen::Vector3d(at.x() + 1.2, inf, inf));
    const auto& d = dependencies[(i * 37) % dependencies.size()];
    if (i % 10 == 3 && !d.isEmpty()) {  // touching a dependency's corner, and just off one
      change.boxes.emplace_back(d.max(), d.max());
      const Eigen::Vector3d off = d.min() - Eigen::Vector3d::Constant(2e-9);
      change.boxes.emplace_back(off, off);
    }
    auto bounded = layer, exhaustive = layer;
    bounded.withdraw(change);
    GroundLayerPendingTestPeer::exhaustiveWithdraw(exhaustive, change);
    EXPECT_EQ(GroundLayerPendingTestPeer::withdrawn(bounded),
              GroundLayerPendingTestPeer::withdrawn(exhaustive)) << "change " << i;
    EXPECT_EQ(bounded.pendingCount(), exhaustive.pendingCount()) << "change " << i;
  }
}

TEST(GroundLayer, BoundedWithdrawMatchesFullScan) {
  LayerMap map([](double x) { return x > 0.8 ? 0.3 : 0.0; });
  GroundLayer layer(map, planning(), robot());
  layer.reset({0.1, 0.1, 0.6}, 0);
  finish(layer);
  expectWithdrawOracle(layer, {0, 0, 0});
  map.bounds->translate(Eigen::Vector3d(0.4, -0.2, 0));
  layer.recenter({0.5, -0.1, 0.6}, 0);
  expectWithdrawOracle(layer, {0.4, -0.2, 0});
  finish(layer);
  expectWithdrawOracle(layer, {0.4, -0.2, 0});
  for (double world : {1e9, 1e16}) {
    LayerMap far([](double) { return 0.0; });
    far.bounds->translate(Eigen::Vector3d(world, 0, 0));
    GroundLayer distant(far, planning(), robot());
    distant.reset({world + 0.1, 0.1, 0.6}, 0);
    for (int i = 0; i < 40 && world < 1e10; ++i) {
      far.bounds->translate(Eigen::Vector3d(0.09, 0, 0));
      distant.recenter({world + 0.1 + (i + 1) * 0.09, 0.1, 0.6}, 0);
    }
    expectWithdrawOracle(distant, {world + 1.0, 0, 0});
  }
}

// Every scan and odometry step withdraws ground. Its work must not allocate
// per column: it built a child list per parent column on every call, and
// the local planner node's input callbacks paid for it (2026-11-22).
TEST(GroundLayer, AWithdrawalAllocatesNothingOnceWarm) {
  LayerMap map([](double) { return 0.0; });
  map.bounds = Eigen::AlignedBox3d(Eigen::Vector3d(-4, -4, -2), Eigen::Vector3d(4, 4, 3));
  GroundLayer layer(map, planning(), robot());
  layer.reset({0.1, 0.1, 0.6}, 0);
  finish(layer);
  ASSERT_GT(GroundLayerPendingTestPeer::parents(layer), 1000u);
  const MapChange change = changeAt({1.1, 0.7, -0.1});
  layer.withdraw(change);
  finish(layer);
  const std::size_t before = g_allocations.load();
  layer.withdraw(change);
  EXPECT_EQ(g_allocations.load() - before, 0u);
  EXPECT_GT(layer.pendingCount(), 0);
}

// Each column's step checks, one per direction, all project its own centre
// from its ground first: the same sample, the same map, the same answer.
// A recheck casts it once (GroundProjection::setRecentProjectionMemo): on
// this 400-column floor it cast 11959 ground rays, its centre 1 + 8 times a
// column (2026-11-22); 7 of those 9 are answered from the first now.
TEST(GroundLayer, ARecheckCastsAColumnsOwnProjectionOnce) {
  LayerMap map([](double) { return 0.0; });
  GroundLayer layer(map, planning(), robot());
  layer.reset({0.1, 0.1, 0.6}, 0);
  const auto before = map.ray_queries;
  finish(layer);
  ASSERT_EQ(layer.pendingCount(), 0);
  ASSERT_EQ(layer.columnCount(), 400);
  EXPECT_LE(map.ray_queries - before, 11959u - 7 * 400);
}

TEST(GroundLayer, CleanRecheckReturnsBeforeVisitingColumns) {
  LayerMap map([](double) { return 0.0; });
  GroundLayer layer(map, planning(), robot());
  layer.reset({0.1, 0.1, 0.6}, 0);
  finish(layer);
  ASSERT_EQ(layer.pendingCount(), 0);
  const auto rays = map.ray_queries;
  int checkpoints = 0;
  PlanningCancellationScope watch([&] { ++checkpoints; return false; });
  layer.recheck(Clock::now() + std::chrono::seconds(1));
  EXPECT_EQ(checkpoints, 0);  // Old code visited both whole-grid loops.
  EXPECT_EQ(map.ray_queries, rays);
  EXPECT_FALSE(layer.pending(*map.bounds));
  EXPECT_EQ(layer.pendingCount(), GroundLayerPendingTestPeer::count(layer));
}

TEST(GroundLayer, PendingCountMatchesDirtyColumnsThroughInterruptedRepairs) {
  for (bool visible : {true, false}) {
    LayerMap map([](double) { return 0.0; });
    map.support_visible = visible;
    GroundLayer layer(map, planning(), robot());
    const auto check = [&] {
      EXPECT_EQ(layer.pendingCount(), GroundLayerPendingTestPeer::count(layer));
      EXPECT_GE(layer.pendingCount(), 0);
    };
    check();
    layer.reset({0.1, 0.1, 0.6}, 0);
    check();
    finish(layer);
    check();
    ASSERT_EQ(layer.pendingCount(), 0);
    MapChange all;
    all.everything = true;
    layer.withdraw(all);
    check();
    layer.withdraw(all);  // Repeated withdrawal must not double-count.
    check();
    int checkpoints = 0;
    {
      PlanningCancellationScope cancel([&] { return ++checkpoints >= 450; });
      EXPECT_THROW(layer.recheck(Clock::now() + std::chrono::seconds(5)), PlanningInterrupted);
    }
    check();
    EXPECT_GT(layer.pendingCount(), 0);
    finish(layer);
    check();
    ASSERT_EQ(layer.pendingCount(), 0);
    layer.setStandingStart(StandingStart{{0.1, 0.1}, 0.8});
    check();
    layer.setStandingStart(StandingStart{{0.3, 0.1}, 0.8});
    check();
    layer.recheck(Clock::now());  // Budget interruption before repair begins.
    check();
    finish(layer);
    check();
    map.bounds->translate(Eigen::Vector3d(0.4, -0.2, 0));
    layer.recenter({0.5, -0.1, 0.6}, 0);
    check();
    finish(layer);
    check();
    layer.reset({0.5, -0.1, 0.6}, 0);
    check();
    map.bounds = Eigen::AlignedBox3d{};
    layer.recenter({0.5, -0.1, 0.6}, 0);
    check();
    EXPECT_EQ(layer.pendingCount(), 0);
  }
}

TEST(GroundLayer, CertifiedTerrainMapping) {
  LayerMap flat([](double) { return 0.0; });
  GroundLayer flat_layer(flat, planning(), robot());
  flat_layer.reset({0.1, 0.1, 0.6}, 0);
  finish(flat_layer);
  EXPECT_EQ(cost(flat_layer, {0.1, 0.1}), 0);
  EXPECT_EQ(cost(flat_layer, {1.1, 0.1}), 0);

  LayerMap ramp([](double x) { return x * std::tan(16 * M_PI / 180); });
  GroundLayer ramp_layer(ramp, planning(), robot());
  ramp_layer.reset({0.1, 0.1, 0.6 + 0.1 * std::tan(16 * M_PI / 180)}, 0);
  finish(ramp_layer);
  EXPECT_EQ(cost(ramp_layer, {1.1, 0.1}), 0);

  LayerMap step([](double x) { return x >= 0.8 ? 0.3 : 0.0; });
  GroundLayer step_layer(step, planning(), robot());
  step_layer.reset({0.1, 0.1, 0.6}, 0);
  finish(step_layer);
  // The floor before the step is floor; the step's edge is refused.
  EXPECT_EQ(cost(step_layer, {0.7, 0.1}), 0);
  EXPECT_EQ(cost(step_layer, {0.9, 0.1}), 100);
  EXPECT_EQ(step_layer.verdict({0.9, 0.1}), GroundVerdict::kRefusedStepGrade);

  flat.ceiling = true;
  GroundLayer ceiling_layer(flat, planning(), robot());
  ceiling_layer.reset({0.1, 0.1, 0.6}, 0);
  finish(ceiling_layer);
  EXPECT_EQ(cost(ceiling_layer, {0.1, 0.1}), 100);
  EXPECT_EQ(cost(ceiling_layer, {1.1, 0.1}), 100);
  EXPECT_EQ(ceiling_layer.verdict({0.1, 0.1}), GroundVerdict::kRefusedOverhang);

  mgg_test::TerrainFixture unseen(0.2, {});
  GroundLayer unseen_layer(unseen, planning(), robot());
  unseen_layer.reset({0.1, 0.1, 0.6}, 0);
  finish(unseen_layer);
  EXPECT_EQ(cost(unseen_layer, {0.1, 0.1}), -1);
  EXPECT_EQ(unseen_layer.verdict({0.1, 0.1}), GroundVerdict::kUnknown);
}

TEST(GroundLayer, SeedToleratesLowAnchorAndRefreshesBeforeCertification) {
  LayerMap map([](double) { return 0.0; });
  GroundLayer layer(map, planning(), robot());
  layer.reset({0.1, 0.1, 0.57}, 0);
  finish(layer);
  EXPECT_EQ(cost(layer, {0.1, 0.1}), 0);  // hint 3 cm below the voxel bottom

  map.ceiling = true;
  layer.reset({0.1, 0.1, 0.57}, 0);
  finish(layer);
  EXPECT_EQ(cost(layer, {0.1, 0.1}), 100);
  map.ceiling = false;

  layer.reset({0.1, 0.1, -0.1}, 0);
  finish(layer);
  EXPECT_EQ(layer.verdict({0.1, 0.1}), GroundVerdict::kUnknown);
  layer.recenter({0.1, 0.1, 0.57}, 0);  // unchanged XY bounds, corrected odometry
  finish(layer);
  EXPECT_EQ(cost(layer, {0.1, 0.1}), 0);

  auto tops = terrain([](double) { return 0.0; });
  for (auto it = tops.begin(); it != tops.end();) {
    if (it->first.first < 5) it = tops.erase(it);
    else ++it;
  }
  mgg_test::TerrainFixture offset_support(0.2, tops);
  GroundLayer moved(offset_support, planning(), robot());
  moved.reset({0.1, 0.1, 0.6}, 0);
  finish(moved);
  EXPECT_EQ(moved.verdict({0.1, 0.1}), GroundVerdict::kUnknown);
  moved.recenter({1.1, 0.1, 0.6}, 0);
  finish(moved);
  EXPECT_EQ(cost(moved, {1.1, 0.1}), 0);
}

TEST(GroundLayer, StackedVoxelsKeepSurfaceAboveBuriedSupport) {
  StackedGroundMap map;
  Eigen::Vector3d buried;
  ASSERT_EQ(map.getRayStatus({0.1, 0.1, -0.02}, {0.1, 0.1, -1}, false, buried),
            VoxelStatus::kOccupied);
  EXPECT_NEAR(buried.z(), -0.1, 1e-9);  // the ray starts inside the lower voxel
  GroundLayer layer(map, planning(), robot());
  layer.reset({0.1, 0.1, 0.58}, 0);  // floor hint -0.02, surface centre +0.1
  finish(layer);
  EXPECT_EQ(cost(layer, {0.1, 0.1}), 0);
  EXPECT_EQ(cost(layer, {0.1, 0.3}), 0);  // stacked neighbour
  EXPECT_EQ(cost(layer, {0.3, 0.1}), 0);  // single-voxel neighbour
  layer.withdraw(changeAt({0.1, 0.1, 0.1}));
  finish(layer);
  EXPECT_EQ(cost(layer, {0.1, 0.1}), 0);
  EXPECT_EQ(cost(layer, {0.3, 0.1}), 0);
}

TEST(GroundLayer, StackedUphillChildUsesObservedSurface) {
  StackedGroundMap map(true);
  auto params = planning();
  params.max_step_height = 0.25;  // the quantised 0.2 m rise is admissible
  GroundLayer layer(map, params, robot());
  layer.reset({0.1, 0.1, 0.7}, 0.1);
  finish(layer);
  EXPECT_EQ(cost(layer, {0.1, 0.1}), 0);
  EXPECT_EQ(cost(layer, {0.9, 0.1}), 0);  // floor centres rise from 0.1 to 0.3
  EXPECT_EQ(layer.verdict({0.9, 0.1}), GroundVerdict::kAdmitted);
}

TEST(GroundLayer, ACeilingSeenFromBelowIsNotGround) {
  // Beyond the crest (x 146.4) no beam reached the ramp's floor: its columns
  // hold free space and the tunnel ceiling 3 m up. The search for ground
  // climbed the walls to that ceiling and took it for the ramp's floor, a
  // 3 m step that refused the whole ramp, so the robot never went down it.
  mgg_test::VoxelRunsMap map(std::string(MGG_TEST_DATA_DIR) + "/subt_ceiling_ramp.txt");
  auto params = planning();
  params.max_ground_height = 0.525;
  params.max_inclination = 0.47123889803846897;
  auto bunker = robot();
  bunker.size = {1.023, 0.778, 0.4};
  GroundLayer layer(map, params, bunker);
  layer.reset({141.725, -60.006, 0.575}, 0.0);
  finish(layer);
  EXPECT_EQ(layer.verdict({145.9, -59.9}), GroundVerdict::kAdmitted);  // before the crest
  for (double y = -61.1; y < -58.8; y += 0.2)
    for (double x = 146.5; x < 150; x += 0.2) {
      EXPECT_NE(layer.verdict({x, y}), GroundVerdict::kRefusedStepGrade) << x << ", " << y;
      EXPECT_NE(layer.verdict({x, y}), GroundVerdict::kRefusedOverhang) << x << ", " << y;
    }
}

TEST(GroundLayer, CompletedUnknownIsNotPendingAndWaitsForChanges) {
  LayerMap map([](double) { return 0.0; });
  map.support_visible = false;
  GroundLayer layer(map, planning(), robot());
  layer.reset({0.1, 0.1, 0.6}, 0);
  finish(layer);
  EXPECT_EQ(layer.pendingCount(), 0);
  EXPECT_EQ(layer.verdict({0.1, 0.1}), GroundVerdict::kUnknown);
  const Eigen::AlignedBox3d region(Eigen::Vector3d(-2, -2, -1),
                                   Eigen::Vector3d(2, 2, 1));
  EXPECT_FALSE(layer.pending(region));
  const int queries = map.ray_queries;
  layer.recenter({0.1, 0.1, 0.6}, 0);  // same pose must not re-dirty unknown
  finish(layer);
  EXPECT_EQ(map.ray_queries, queries);

  map.support_visible = true;
  layer.withdraw(changeAt({0.1, 0.1, 0}));
  EXPECT_GT(layer.pendingCount(), 0);
  finish(layer);
  EXPECT_EQ(cost(layer, {1.7, 1.7}), 0);  // resumes into previously unreached cells
  EXPECT_EQ(layer.pendingCount(), 0);

  // Every column's body turns unknown: a change of the whole map.
  map.unknown_body = true;
  MapChange everywhere;
  everywhere.everything = true;
  layer.withdraw(everywhere);
  finish(layer);
  EXPECT_EQ(layer.verdict({0.1, 0.1}), GroundVerdict::kUnknown);
  EXPECT_EQ(layer.verdict({1.7, 1.7}), GroundVerdict::kUnknown);
  EXPECT_EQ(layer.pendingCount(), 0);
  const int body_queries = map.ray_queries;
  finish(layer);
  EXPECT_EQ(map.ray_queries, body_queries);
}

TEST(GroundLayer, DropEdgeCannotBorrowSupportFromRim) {
  auto tops = terrain([](double) { return 0.0; });
  for (auto it = tops.begin(); it != tops.end();) {
    if (it->first.first >= 4) it = tops.erase(it);
    else ++it;
  }
  mgg_test::TerrainFixture map(0.2, tops);
  GroundLayer layer(map, planning(), robot());
  layer.reset({0.1, 0.1, 0.6}, 0);
  finish(layer);
  EXPECT_EQ(cost(layer, {0.5, 0.1}), 0);
  // Seen through beside the rim: a drop.
  EXPECT_EQ(cost(layer, {0.9, 0.1}), 100);
  EXPECT_EQ(layer.verdict({0.9, 0.1}), GroundVerdict::kRefusedDrop);
  EXPECT_EQ(layer.pendingCount(), 0);
}

// Exact 0.2 m voxels, as the production rolling map stores them: a floor
// voxel layer whose top is z = 0 and whose underside was never seen, air
// observed free above it, and occupied boxes. Optionally a strip of floor
// at 0.8 <= x < 1.2 the lidar never saw, or an observed drop to a floor
// 0.4 m lower from drop_from_x on. Downward rays stop in the first occupied
// voxel, the one they start in included.
class VoxelSceneMap : public LayerMap {
 public:
  VoxelSceneMap() : LayerMap([](double) { return 0.0; }) {}
  bool observesFreeSpace() const override { return true; }
  VoxelStatus getVoxelStatus(const Eigen::Vector3d& p) const override {
    return status(keyOf(p, getResolution()));
  }
  VoxelStatus getRayStatus(const Eigen::Vector3d& a, const Eigen::Vector3d& b,
                           bool, Eigen::Vector3d& end) const override {
    VoxelKey cell = keyOf(a, getResolution());
    const int last_z = keyOf(b, getResolution()).z;
    for (; cell.z >= last_z; --cell.z) {
      if (status(cell) == VoxelStatus::kOccupied) {
        end = centerOf(cell, getResolution());
        return VoxelStatus::kOccupied;
      }
    }
    end = b;
    return VoxelStatus::kFree;
  }
  VoxelStatus getBoxStatus(const Eigen::Vector3d& p, const Eigen::Vector3d& size,
                           bool stop) const override {
    checked_bodies.push_back(p);
    const VoxelKey low = keyOf(p - size / 2, getResolution());
    const VoxelKey high = keyOf(p + size / 2, getResolution());
    bool unknown = false;
    for (int x = low.x; x <= high.x; ++x)
      for (int y = low.y; y <= high.y; ++y)
        for (int z = low.z; z <= high.z; ++z) {
          const VoxelStatus s = status({x, y, z});
          if (s == VoxelStatus::kOccupied) return s;
          unknown |= s == VoxelStatus::kUnknown;
        }
    return stop && unknown ? VoxelStatus::kUnknown : VoxelStatus::kFree;
  }
  std::vector<Eigen::AlignedBox3d> solids;
  bool unseen_strip = true;
  std::optional<double> drop_from_x;
  int drop_floor = -3;  // its floor's voxel row
  bool drop_floor_seen = true;

 private:
  VoxelStatus status(const VoxelKey& cell) const {
    const Eigen::Vector3d c = centerOf(cell, getResolution());
    for (const auto& solid : solids)
      if (solid.contains(c)) return VoxelStatus::kOccupied;
    const int floor = drop_from_x && c.x() >= *drop_from_x ? drop_floor : -1;
    const bool unseen_floor = (unseen_strip && (cell.x == 4 || cell.x == 5)) ||
                              (floor != -1 && !drop_floor_seen);
    if (cell.z == floor)
      return unseen_floor ? VoxelStatus::kUnknown : VoxelStatus::kOccupied;
    return cell.z < floor ? VoxelStatus::kUnknown : VoxelStatus::kFree;
  }
};

// p1a-acc-2 robot_1 (Bunker): a parked Spot's torso, 0.2-0.6 m over observed
// floor 1.3 m behind it, was met from inside by a 0.4 m offset ray of a step
// check sample 0.4 m along, whose own floor was unseen: ground 0.46 m up, so
// the columns under the Bunker's rear were refused and MPPI could not start.
TEST(GroundLayer, FloatingBodyIsAnObstacleNotRefusedTerrain) {
  VoxelSceneMap peer;
  // Over observed free air: the torso of a peer standing on the floor.
  peer.solids.emplace_back(Eigen::Vector3d(1.2, -0.4, 0.2),
                           Eigen::Vector3d(1.6, 0.6, 0.6));
  GroundLayer layer(peer, planning(), robot());
  layer.reset({0.1, 0.1, 0.5}, 0);  // floor voxel centre -0.1
  finish(layer);
  EXPECT_EQ(layer.verdict({0.1, 0.1}), GroundVerdict::kAdmitted);
  EXPECT_EQ(layer.verdict({0.5, 0.1}), GroundVerdict::kAdmitted);
  EXPECT_EQ(layer.verdict({0.7, 0.1}), GroundVerdict::kAdmitted);
  EXPECT_EQ(layer.verdict({0.9, 0.1}), GroundVerdict::kUnknown);  // unseen
}

// A column's step check reads the ground of the columns it samples, not of
// columns 0.4 m beside them: offset probes from samples whose own floor was
// unseen turned solid things within 0.8 m into a refused ring (robot_2's
// map at 127.1 s: 32/34/52 refused cells round three parked robots). A real
// 0.38 m box is still a step at its riser, and an observed drop a drop.
TEST(GroundLayer, StepCheckReadsEachColumnsOwnGround) {
  const Eigen::AlignedBox3d box(Eigen::Vector3d(1.2, -0.4, 0.0),
                                Eigen::Vector3d(1.6, 0.6, 0.38));
  VoxelSceneMap shadowed;  // the floor in front of the box unseen
  shadowed.solids.push_back(box);
  GroundLayer ring(shadowed, planning(), robot());
  ring.reset({0.1, 0.1, 0.5}, 0);
  finish(ring);
  EXPECT_EQ(ring.verdict({0.1, 0.1}), GroundVerdict::kAdmitted);
  EXPECT_EQ(ring.verdict({0.5, 0.1}), GroundVerdict::kAdmitted);
  EXPECT_EQ(ring.verdict({0.7, 0.1}), GroundVerdict::kAdmitted);

  VoxelSceneMap seen;
  seen.unseen_strip = false;
  seen.solids.push_back(box);
  GroundLayer riser(seen, planning(), robot());
  riser.reset({0.1, 0.1, 0.5}, 0);
  finish(riser);
  EXPECT_EQ(riser.verdict({0.7, 0.1}), GroundVerdict::kAdmitted);
  // The floor before the riser is floor; the box itself is refused.
  EXPECT_EQ(riser.verdict({0.9, 0.1}), GroundVerdict::kAdmitted);
  EXPECT_EQ(riser.verdict({1.1, 0.1}), GroundVerdict::kAdmitted);
  EXPECT_EQ(riser.verdict({1.3, 0.1}), GroundVerdict::kRefusedStepGrade);

  VoxelSceneMap drop;
  drop.unseen_strip = false;
  drop.drop_from_x = 1.2;
  GroundLayer edge(drop, planning(), robot());
  edge.reset({0.1, 0.1, 0.5}, 0);
  finish(edge);
  EXPECT_EQ(edge.verdict({0.7, 0.1}), GroundVerdict::kAdmitted);
  EXPECT_EQ(edge.verdict({0.9, 0.1}), GroundVerdict::kRefusedStepGrade);
  EXPECT_EQ(edge.verdict({1.1, 0.1}), GroundVerdict::kRefusedStepGrade);
}

TEST(GroundLayer, ADropIsOpenOverItsEdge) {
  // A pit 3 m deep from x = 1.2, seen through: a drop.
  VoxelSceneMap pit;
  pit.unseen_strip = false;
  pit.drop_from_x = 1.2;
  pit.drop_floor = -15;
  pit.drop_floor_seen = false;
  GroundLayer open(pit, planning(), robot());
  open.reset({0.1, 0.1, 0.5}, 0);
  finish(open);
  EXPECT_EQ(open.verdict({1.3, 0.1}), GroundVerdict::kRefusedDrop);
  // The same, seen through under a wall standing 0.25 m off the floor: a
  // crack at the wall's foot (every SubT corridor had them), not a drop.
  pit.solids.emplace_back(Eigen::Vector3d(1.2, -2, 0.25), Eigen::Vector3d(3, 2, 1.5));
  GroundLayer walled(pit, planning(), robot());
  walled.reset({0.1, 0.1, 0.5}, 0);
  finish(walled);
  EXPECT_NE(walled.verdict({1.3, 0.1}), GroundVerdict::kRefusedDrop);
  // Nor is a crack between floor tiles, the floor on beyond it.
  pit.solids = {Eigen::AlignedBox3d(Eigen::Vector3d(1.4, -2, -0.2), Eigen::Vector3d(3, 2, 0))};
  GroundLayer cracked(pit, planning(), robot());
  cracked.reset({0.1, 0.1, 0.5}, 0);
  finish(cracked);
  EXPECT_NE(cracked.verdict({1.3, 0.1}), GroundVerdict::kRefusedDrop);
}

// The Bunker's limits and the anchor its local planner gives the layer for a
// base pose: max_ground_height over the floor, the base half a body over it.
PlanningParams bunkerPlanning() {
  auto p = planning();
  p.max_ground_height = 0.525;
  p.max_step_height = 0.15;
  p.max_inclination = 0.47123889803846897;
  p.max_cross_slope = 0.3141592653589793;
  p.max_footprint_tilt = 0.3490658503988659;
  p.max_footprint_step = 0.1;
  return p;
}
RobotParams bunker() {
  RobotParams r;
  r.type = RobotType::kGroundRobot;
  r.size = {1.023, 0.778, 0.4};
  r.size_extension = {0.05, 0.05, 0.05};
  return r;
}
Eigen::Vector3d bunkerAnchor(double x, double y, double base_z) {
  return {x, y, base_z + 0.525 - 0.2};
}
std::string excerpt(const char* name) {
  return std::string(MGG_TEST_DATA_DIR) + "/" + name;
}
/// The ground the layer observed in the column holding `at`, if any.
std::optional<double> observedFloor(const GroundLayer& layer, const Eigen::Vector2d& at) {
  for (int i = 0; i < layer.columnCount(); ++i) {
    const auto column = layer.columnState(i);
    if ((column.centre - at).norm() < 0.05)
      return column.observed && !column.standing
          ? std::optional<double>(column.ground_z) : std::nullopt;
  }
  return std::nullopt;
}
// Two recorded SubT maps of a column with no ground of its own beside a
// rock's top, 0.45 m and 0.8 m over the floor observed in the column on its
// other side (2026-11-09 and -14): from the rock it is a ledge with its
// lower floor seen beside it. The column is not seen under that floor, but
// the floor is more than a step down: it stays a drop, and a footprint
// heading for it from any of eight sides is stopped as far from it as it was
// before the floor beside a column was read at all (measured on the ground
// layer of fad2aa6).
TEST(GroundLayer, ALedgeWithItsLowerFloorSeenBesideItKeepsItsDropAndMargin) {
  struct Scene {
    const char* file;
    Eigen::Vector3d seed;    // observed floor near the robot, to flood from
    Eigen::Vector2d column;
    Eigen::Vector3d beside;  // the lower floor beside it, and its height
    double upper;            // the floor it is reached from
    std::array<double, 8> kept;  // from the east, counter-clockwise (m)
  };
  for (const Scene& scene : {
           // A rock 0.3 m high lying on the SubT west ramp.
           Scene{"subt_ramp_shadow.txt", {16.3, -0.9, -4.13}, {17.1, 0.3},
                 {17.3, 0.3, -4.47}, -3.977,
                 {2.00, 1.55, 0.95, 2.00, 1.15, 0.60, 2.00, 0.60}},
           // A rock 0.9 m high against a wall.
           Scene{"subt_rock_wall_foot.txt", {-29.185, -8.781, -0.149}, {-27.7, -9.7},
                 {-27.7, -9.9, -0.13}, 0.698,
                 {0.75, 0.75, 2.00, 2.00, 2.00, 0.60, 0.55, 1.15}}}) {
    mgg_test::VoxelRunsMap map(excerpt(scene.file));
    GroundLayer layer(map, bunkerPlanning(), bunker());
    layer.reset({scene.seed.x(), scene.seed.y(), scene.seed.z() + 0.525}, scene.seed.z());
    finish(layer);
    const auto beside = observedFloor(layer, scene.beside.head<2>());
    ASSERT_TRUE(beside) << scene.file;
    EXPECT_NEAR(*beside, scene.beside.z(), 0.03) << scene.file;
    EXPECT_GT(scene.upper - *beside, 0.3) << scene.file;
    EXPECT_EQ(layer.verdict(scene.column), GroundVerdict::kRefusedDrop) << scene.file;
    const Eigen::Vector2d size = bunker().getPlanningSize().head<2>();
    for (int side = 0; side < 8; ++side) {
      // The footprint's front this far from the column's near edge, facing
      // it: how near it comes before it is refused (0.6 m margin).
      const double bearing = side * M_PI / 4;
      const Eigen::Vector2d from(std::cos(bearing), std::sin(bearing));
      double kept = -1;
      for (int step = 40; step >= -6 && kept < 0; --step) {
        const double clear = 0.05 * step;
        if (layer.refusedUnder(scene.column + from * (0.1 + clear + size.x() / 2),
                               bearing + M_PI, size, 0.6))
          kept = clear;
      }
      // To a step of the scan.
      EXPECT_NEAR(kept, scene.kept[side], 0.05 + 1e-6) << scene.file << " side " << side;
    }
  }
}

// The column that held a Bunker 180 s at the SubT rubble (replay-rubble-r4,
// 2026-11-09). From 4.3 m it lay between two lidar rings, no return in it
// and none in the floor beyond it, a voxel under the floor before it: a
// drop on what was seen then. Six seconds later the robot stood 1.4 m from
// it, floor observed on every side of it at its own level; inside the
// lidar's blind cone no return landed in it, and the drop was kept.
TEST(GroundLayer, ADropNotSeenUnderTheFloorObservedBesideItSinceIsReleased) {
  mgg_test::VoxelRunsMap map(excerpt("subt_rubble_far.txt"));
  GroundLayer layer(map, bunkerPlanning(), bunker());
  layer.reset(bunkerAnchor(1.446, 0.512, 0.050), 0.050 - 0.2);
  finish(layer);
  const Eigen::Vector2d column(4.3, -2.7);
  ASSERT_EQ(layer.verdict(column), GroundVerdict::kRefusedDrop);
  map.read(excerpt("subt_rubble_near.txt"));
  layer.recenter(bunkerAnchor(3.584, -1.529, 0.231), 0.231 - 0.2);
  MapChange everything;
  everything.everything = true;
  layer.withdraw(everything);
  finish(layer);
  for (const Eigen::Vector2d& beside :
       {Eigen::Vector2d(4.5, -2.7), Eigen::Vector2d(4.1, -2.7),
        Eigen::Vector2d(4.3, -2.5), Eigen::Vector2d(4.3, -2.9)})
    EXPECT_EQ(layer.verdict(beside), GroundVerdict::kAdmitted) << beside.transpose();
  // The floor beside it lies within a step of the floor it was reached from.
  EXPECT_EQ(layer.verdict(column), GroundVerdict::kUnknown);
  EXPECT_FALSE(layer.refusedUnder({3.584, -1.529}, 0.365, bunker().getPlanningSize().head<2>(),
                                  0.6));
}

// The SubT deployment-area pit (5 m deep) from its lip, 0.01 s before a path
// was planned over it (2026-10-22): its first row is seen through only a
// voxel under the lip's floor, as the floor voxels above are, but no floor
// is observed beside it that low. Every column of that row stays a drop.
TEST(GroundLayer, ThePitsFirstRowSeenAVoxelUnderItsLipStaysADrop) {
  mgg_test::VoxelRunsMap map(excerpt("subt_pit_lip.txt"));
  GroundLayer layer(map, bunkerPlanning(), bunker());
  layer.reset({116.557, -42.635, 0.375}, -0.15);
  finish(layer);
  for (double x = 112.9; x < 117.4; x += 0.2)
    EXPECT_EQ(layer.verdict({x, -42.1}), GroundVerdict::kRefusedDrop) << x;
  EXPECT_EQ(layer.verdict({114.4, -42.3}), GroundVerdict::kAdmitted);
  EXPECT_TRUE(layer.refusedUnder({116.557, -42.635}, -0.75,
                                 bunker().getPlanningSize().head<2>(), 0.6));
}

TEST(GroundLayer, RefusedUnderAFootprint) {
  VoxelSceneMap seen;
  seen.unseen_strip = false;
  seen.solids.emplace_back(Eigen::Vector3d(1.2, -0.4, 0.0),
                           Eigen::Vector3d(1.6, 0.6, 0.38));
  GroundLayer layer(seen, planning(), robot());
  layer.reset({0.1, 0.1, 0.5}, 0);
  finish(layer);
  ASSERT_EQ(layer.verdict({1.3, 0.1}), GroundVerdict::kRefusedStepGrade);
  const Eigen::Vector2d size(1.0, 0.4);
  // The body's front edge at 1.19 m stays off the refused column at 1.2 m.
  EXPECT_FALSE(layer.refusedUnder({0.69, 0.1}, 0, size));
  EXPECT_TRUE(layer.refusedUnder({0.8, 0.1}, 0, size));
  // Turned across the axis, the same centre clears it.
  EXPECT_FALSE(layer.refusedUnder({0.8, 0.1}, M_PI / 2, size));
}

TEST(GroundLayer, DrivenGroundClearsARefusalButIsNoFloorWhereNoneWasSeen) {
  VoxelSceneMap seen;
  seen.unseen_strip = false;
  seen.solids.emplace_back(Eigen::Vector3d(1.2, -0.4, 0.0),
                           Eigen::Vector3d(1.6, 0.6, 0.38));
  GroundLayer layer(seen, planning(), robot());
  layer.reset({0.1, 0.1, 0.5}, 0);
  finish(layer);
  ASSERT_EQ(layer.verdict({1.3, 0.1}), GroundVerdict::kRefusedStepGrade);
  layer.markDriven({1.3, 0.1, 0.5}, 0, {1.0, 0.4});
  EXPECT_EQ(layer.verdict({1.3, 0.1}), GroundVerdict::kAdmitted);
  // A nose over a pit's lip is driven over nothing: no floor there.
  mgg_test::TerrainFixture unseen(0.2, {});
  GroundLayer void_layer(unseen, planning(), robot());
  void_layer.reset({0.1, 0.1, 0.6}, 0);
  finish(void_layer);
  void_layer.markDriven({0.1, 0.1, 0.6}, 0, {1.0, 0.4});
  EXPECT_EQ(void_layer.verdict({0.1, 0.1}), GroundVerdict::kUnknown);
}

// The executing commitment's columns come first, however far along the
// flood they lie; without it the nearest come first (the test below).
TEST(GroundLayer, RechecksTheExecutingCommitmentFirst) {
  const Eigen::AlignedBox3d commitment(Eigen::Vector3d(1.5, -0.1, -0.5),
                                       Eigen::Vector3d(1.7, 0.1, 0.5));
  for (const bool first : {false, true}) {
    SCOPED_TRACE(first);
    LayerMap map([](double) { return 0.0; });
    GroundLayer layer(map, planning(), robot());
    layer.reset({0.1, 0.1, 0.6}, 0);
    finish(layer);
    MapChange all;
    all.everything = true;
    layer.withdraw(all);
    ASSERT_TRUE(layer.pending(commitment));
    map.checked_bodies.clear();
    // Interrupted after as many columns as a third of the window.
    try {
      PlanningCancellationScope budget(
          [&] { return map.checked_bodies.size() >= 140; });
      layer.recheck(Clock::now() + std::chrono::seconds(5),
                    first ? std::vector<Eigen::AlignedBox3d>{commitment}
                          : std::vector<Eigen::AlignedBox3d>{});
    } catch (const PlanningInterrupted&) {
    }
    EXPECT_EQ(layer.pending(commitment), !first);
    EXPECT_GT(layer.pendingCount(), 0);
  }
}

TEST(GroundLayer, RampAdmissionExercisesGradeLimit) {
  LayerMap map([](double x) { return x * std::tan(16 * M_PI / 180); });
  auto params = planning();
  params.max_step_height = 0.05;  // native two-cell rise exceeds the step limit
  const Eigen::Vector3d anchor(0.1, 0.1, 0.6 + 0.1 * std::tan(16 * M_PI / 180));
  GroundLayer admitted(map, params, robot());
  admitted.reset(anchor, 0);
  finish(admitted);
  EXPECT_EQ(cost(admitted, {1.1, 0.1}), 0);
  params.max_inclination = 10 * M_PI / 180;
  GroundLayer refused(map, params, robot());
  refused.reset(anchor, 0);
  finish(refused);
  EXPECT_EQ(cost(refused, {1.1, 0.1}), 100);
  EXPECT_EQ(refused.verdict({1.1, 0.1}), GroundVerdict::kRefusedStepGrade);
}

TEST(GroundLayer, ResetAndScrollWithdraw) {
  LayerMap map([](double) { return 0.0; });
  GroundLayer layer(map, planning(), robot());
  layer.reset({0.1, 0.1, 0.6}, 0);
  finish(layer);
  ASSERT_EQ(cost(layer, {0.1, 0.1}), 0);
  const Eigen::Vector2d before = layer.origin();
  map.bounds = Eigen::AlignedBox3d(Eigen::Vector3d(-1, -2, -2), Eigen::Vector3d(3, 2, 3));
  layer.recenter({1.1, 0.1, 0.6}, 0);
  EXPECT_NE(layer.origin(), before);
  EXPECT_EQ(cost(layer, {2.1, 0.1}), -1);
  // Its own column remains, but a ground-ray dependency was evicted.
  EXPECT_EQ(cost(layer, {-0.7, 0.1}), -1);
  EXPECT_GT(layer.pendingCount(), 0);
  EXPECT_EQ(cost(layer, {0.1, 0.1}), 0);  // safe overlap survives scrolling
  layer.reset({1.1, 0.1, 0.6}, 0);
  EXPECT_EQ(cost(layer, {0.1, 0.1}), -1);
  EXPECT_GT(layer.pendingCount(), 0);
}

TEST(GroundLayer, DeadlineNeverExportsPendingFree) {
  LayerMap map([](double x) { return x >= 0.8 ? 0.3 : 0.0; });
  GroundLayer layer(map, planning(), robot());
  layer.reset({0.1, 0.1, 0.6}, 0);
  finish(layer);
  ASSERT_EQ(cost(layer, {0.1, 0.1}), 0);
  ASSERT_EQ(cost(layer, {0.9, 0.1}), 100);
  MapChange all;
  all.everything = true;
  layer.withdraw(all);
  EXPECT_EQ(layer.verdict({0.1, 0.1}), GroundVerdict::kPending);
  layer.recheck(Clock::now() - std::chrono::seconds(1));
  EXPECT_EQ(cost(layer, {0.1, 0.1}), -1);
  EXPECT_EQ(cost(layer, {0.9, 0.1}), 100);
  EXPECT_TRUE(layer.pending(Eigen::AlignedBox3d(Eigen::Vector3d(0, 0, -1), Eigen::Vector3d(0.2, 0.2, 1))));
  EXPECT_FALSE(layer.pending(Eigen::AlignedBox3d(Eigen::Vector3d(20, 20, -1), Eigen::Vector3d(21, 21, 1))));
  finish(layer);
  EXPECT_EQ(cost(layer, {0.1, 0.1}), 0);
}

TEST(GroundLayer, ParentGroundRayWithdrawsDescendants) {
  LayerMap map([](double) { return 0.0; });
  GroundLayer layer(map, planning(), robot());
  layer.reset({0.1, 0.1, 0.6}, 0);
  finish(layer);
  ASSERT_EQ(cost(layer, {1.7, 1.7}), 0);
  layer.withdraw(changeAt({0.1, 0.1, -3.0}));
  EXPECT_EQ(cost(layer, {1.7, 1.7}), -1);
  finish(layer);
  EXPECT_EQ(cost(layer, {1.7, 1.7}), 0);
}

// A change at the flood's root withdraws the whole window with it, but a
// column is measured again only where the map under it changed or the floor
// it is measured from moved. Measuring every descendant again cost a fleet's
// Bunkers 31 % of their time stopped for "pending_map" when the CPU share
// ran short (fleet6-integ4-r1; replays at 1, 1/2, 1/3 of a core).
TEST(GroundLayer, MeasuresAgainOnlyWhereTheMapOrTheFloorUnderneathChanged) {
  LayerMap map([](double) { return 0.0; });
  GroundLayer layer(map, planning(), robot());
  layer.reset({0.1, 0.1, 0.6}, 0);
  finish(layer);
  const MapChange change = changeAt({0.1, 0.1, -3.0});
  const size_t reached = GroundLayerPendingTestPeer::reached(layer, change);
  ASSERT_GT(reached, 0u);
  ASSERT_LT(reached, 400u);
  layer.withdraw(change);
  ASSERT_EQ(layer.pendingCount(), 400);  // every column rests on the seed's
  map.checked_bodies.clear();
  finish(layer);
  EXPECT_EQ(map.checked_bodies.size(), reached);
  EXPECT_EQ(layer.pendingCount(), 0);
  EXPECT_EQ(cost(layer, {1.7, 1.7}), 0);
  EXPECT_EQ(cost(layer, {-1.7, -1.7}), 0);
}

// Its oracle is the cascade it replaces: through changes to the terrain, the
// window and the standing disk, a layer that keeps unchanged measurements
// holds the same columns as one that measures every withdrawn column again.
TEST(GroundLayer, KeptMeasurementsMatchMeasuringAgain) {
  std::mt19937 random(1120);
  std::uniform_real_distribution<double> at(-2.2, 2.2), extent(0.2, 1.2);
  std::uniform_int_distribution<int> kind(0, 8), pick(0, 1000), step(-2, 2);
  const std::array<double, 4> heights{0.1, 0.2, 0.3, 0.5};
  VoxelSceneMap map;
  map.unseen_strip = false;
  GroundLayer kept(map, planning(), robot()), measured(map, planning(), robot());
  Eigen::Vector2d centre(0, 0);
  for (auto* layer : {&kept, &measured}) {
    layer->reset({0.1, 0.1, 0.5}, 0);
    finish(*layer);
  }
  const double inf = std::numeric_limits<double>::infinity();
  size_t saved = 0;
  for (int round = 0; round < 300; ++round) {
    SCOPED_TRACE(round);
    MapChange change;
    const Eigen::Vector3d low(at(random), at(random), -0.2);
    const Eigen::Vector3d size(extent(random), extent(random), 0);
    const auto changed = [&](const Eigen::AlignedBox3d& box) {
      change.boxes.emplace_back(box.min() - Eigen::Vector3d::Constant(0.01),
                                box.max() + Eigen::Vector3d::Constant(0.01));
    };
    std::optional<Eigen::Vector3d> robot;
    const int what = kind(random);
    SCOPED_TRACE(what);
    switch (what) {
      case 0:  // a step or a platform
        map.solids.emplace_back(low, low + size +
            Eigen::Vector3d(0, 0, 0.2 + heights[pick(random) % heights.size()]));
        changed(map.solids.back());
        break;
      case 1:  // something over the floor: an overhang
        map.solids.emplace_back(low + Eigen::Vector3d(0, 0, 0.5),
                                low + size + Eigen::Vector3d(0, 0, 1.1));
        changed(map.solids.back());
        break;
      case 2:  // gone again
        if (map.solids.empty()) continue;
        {
          const auto gone = map.solids.begin() + pick(random) % map.solids.size();
          changed(*gone);
          map.solids.erase(gone);
        }
        break;
      case 3: {  // a ledge down to a lower floor, or none
        const std::optional<double> before = map.drop_from_x;
        map.drop_from_x = before ? std::nullopt : std::optional<double>(low.x());
        map.drop_floor = -2 - pick(random) % 3;
        change.boxes.emplace_back(
            Eigen::Vector3d(std::min(before.value_or(inf), low.x()), -inf, -inf),
            Eigen::Vector3d::Constant(inf));
        break;
      }
      case 4:  // the window scrolls with the robot
        centre += 0.2 * Eigen::Vector2d(step(random), step(random));
        centre = centre.cwiseMax(-1).cwiseMin(1);
        map.bounds = Eigen::AlignedBox3d(Eigen::Vector3d(centre.x() - 2, centre.y() - 2, -2),
                                         Eigen::Vector3d(centre.x() + 2, centre.y() + 2, 3));
        robot = Eigen::Vector3d(centre.x() + 0.1, centre.y() + 0.1, 0.5);
        break;
      case 5: {  // the standing disk moves, or lapses
        const auto disk = pick(random) % 3 == 0
            ? std::nullopt
            : std::optional<StandingStart>(StandingStart{low.head<2>() / 4, 0.6});
        for (auto* layer : {&kept, &measured}) layer->setStandingStart(disk);
        break;
      }
      case 6:  // a strip of floor seen, or not yet
        map.unseen_strip = !map.unseen_strip;
        change.boxes.emplace_back(Eigen::Vector3d(0.8, -inf, -inf),
                                  Eigen::Vector3d(1.2, inf, inf));
        break;
      case 7:  // the floor under a ledge seen, or not yet
        map.drop_floor_seen = !map.drop_floor_seen;
        if (map.drop_from_x)
          change.boxes.emplace_back(Eigen::Vector3d(*map.drop_from_x, -inf, -inf),
                                    Eigen::Vector3d::Constant(inf));
        break;
      default:  // a change that leaves the ground as it was, under the root
        change = changeAt({centre.x() + 0.1, centre.y() + 0.1, -3.0});
        break;
    }
    for (auto* layer : {&kept, &measured}) {
      if (robot) layer->recenter(*robot, 0);
      layer->withdraw(change);
    }
    GroundLayerPendingTestPeer::forgetMeasurements(measured);
    map.checked_bodies.clear();
    finish(measured);
    const size_t all = map.checked_bodies.size();
    map.checked_bodies.clear();
    finish(kept);
    ASSERT_LE(map.checked_bodies.size(), all);
    saved += all - map.checked_bodies.size();
    ASSERT_EQ(kept.columnCount(), measured.columnCount());
    for (int i = 0; i < kept.columnCount(); ++i) {
      const auto a = kept.columnState(i), b = measured.columnState(i);
      ASSERT_EQ(a.verdict, b.verdict) << i << " at " << a.centre.transpose();
      ASSERT_EQ(a.observed, b.observed) << i;
      ASSERT_EQ(a.standing, b.standing) << i;
      ASSERT_EQ(a.dirty, b.dirty) << i;
      ASSERT_EQ(a.ground_z, b.ground_z) << i;
      ASSERT_EQ(a.parent, b.parent) << i;
      const auto x = GroundLayerPendingTestPeer::withdrawal(kept, i);
      const auto y = GroundLayerPendingTestPeer::withdrawal(measured, i);
      ASSERT_EQ(x.first, y.first) << i;
      ASSERT_TRUE(x.second.isApprox(y.second, 1e-12)) << i;
    }
  }
  EXPECT_GT(saved, 0u);
}

TEST(GroundLayer, InterruptedColumnNeverPublishesAdmission) {
  LayerMap map([](double) { return 0.0; });
  GroundLayer layer(map, planning(), robot());
  layer.reset({0.1, 0.1, 0.6}, 0);
  map.slow_body = true;
  layer.recheck(Clock::now() + std::chrono::milliseconds(2));
  EXPECT_EQ(cost(layer, {0.1, 0.1}), -1);
  EXPECT_EQ(layer.pendingCount(), 400);
  map.slow_body = false;
  finish(layer);
  EXPECT_EQ(cost(layer, {0.1, 0.1}), 0);
  EXPECT_EQ(layer.pendingCount(), 0);
}

TEST(GroundLayer, RechecksNearestFirstAndRetainsUnchangedAdmissions) {
  LayerMap map([](double) { return 0.0; });
  GroundLayer layer(map, planning(), robot());
  layer.reset({0.1, 0.1, 0.6}, 0);
  finish(layer);
  ASSERT_FALSE(map.checked_bodies.empty());
  EXPECT_TRUE(map.checked_bodies.front().head<2>().isApprox(Eigen::Vector2d(0.1, 0.1)));
  double distance = 0;
  for (const auto& body : map.checked_bodies) {
    const double next = (body.head<2>() - Eigen::Vector2d(0.1, 0.1)).norm();
    ASSERT_GE(next + 1e-9, distance);
    distance = next;
  }
  layer.withdraw(changeAt({1.9, 1.9, 0}));
  EXPECT_EQ(cost(layer, {-1.7, -1.7}), 0);
  EXPECT_FALSE(layer.pending(Eigen::AlignedBox3d(
      Eigen::Vector3d(-1.8, -1.8, -0.1), Eigen::Vector3d(-1.6, -1.6, 0.1))));
}

TEST(GroundLayer, BoundsAndExplicitFallback) {
  LayerMap map([](double) { return 0.0; });
  GroundLayer layer(map, planning(), robot());
  layer.reset({0.1, 0.1, 0.6}, 0);
  EXPECT_EQ(layer.occupancy().size(), 400u);
  EXPECT_TRUE(layer.origin().isApprox(Eigen::Vector2d(-2, -2)));
  map.bounds.reset();
  GroundLayer default_extent(map, planning(), robot());
  default_extent.reset({0.1, 0.1, 0.6}, 0);
  EXPECT_EQ(default_extent.occupancy().size(), 6400u);
  GroundLayerParams params;
  params.window_size_m = {6, 4};
  GroundLayer fallback(map, planning(), robot(), params);
  fallback.reset({1.1, 0.1, 0.6}, 0);
  EXPECT_EQ(fallback.occupancy().size(), 600u);
  EXPECT_TRUE(fallback.origin().isApprox(Eigen::Vector2d(-2, -2)));
}

// A flat floor a lidar standing at the origin sees only beyond `blind` m,
// as a mounted lidar leaves it: unknown floor and body band nearer. In the
// blind disk a pit's floor 1 m down was seen (an observed drop), and a hole
// was looked into (free under the floor, no ground).
class BlindStartMap : public mgg_test::TerrainFixture {
 public:
  BlindStartMap() : TerrainFixture(0.2, tops()) {}
  static std::map<std::pair<std::int64_t, std::int64_t>, double> tops() {
    auto t = terrain([](double) { return 0.0; });
    for (int x = 4; x <= 5; ++x)
      for (int y = -6; y <= -5; ++y) t[{x, y}] = -1.0;  // the pit
    t.erase({-6, 0});                                  // the hole
    return t;
  }
  std::optional<Eigen::AlignedBox3d> windowBounds() const override {
    return Eigen::AlignedBox3d(Eigen::Vector3d(-4, -4, -2), Eigen::Vector3d(4, 4, 3));
  }
  VoxelStatus getVoxelStatus(const Eigen::Vector3d& p) const override {
    if (blind(p) && p.z() <= 0.05) return VoxelStatus::kUnknown;
    return TerrainFixture::getVoxelStatus(p);
  }
  VoxelStatus getRayStatus(const Eigen::Vector3d& a, const Eigen::Vector3d& b,
                           bool stop, Eigen::Vector3d& end) const override {
    if (blind(a)) {
      end = b;
      return VoxelStatus::kUnknown;
    }
    return TerrainFixture::getRayStatus(a, b, stop, end);
  }
  VoxelStatus getBoxStatus(const Eigen::Vector3d& p, const Eigen::Vector3d& size,
                           bool stop) const override {
    const VoxelStatus seen = TerrainFixture::getBoxStatus(p, size, stop);
    if (seen == VoxelStatus::kOccupied || !stop) return seen;
    return p.head<2>().norm() < blind_radius ? VoxelStatus::kUnknown : seen;
  }
  double blind_radius = 1.5;

 private:
  bool blind(const Eigen::Vector3d& p) const {
    const Eigen::Vector2d xy = p.head<2>();
    const bool pit = xy.x() >= 0.8 && xy.x() < 1.2 && xy.y() >= -1.2 && xy.y() < -0.8;
    const bool hole = xy.x() >= -1.2 && xy.x() < -1.0 && xy.y() >= 0 && xy.y() < 0.2;
    return !pit && !hole && xy.norm() < blind_radius;
  }
};

int admitted(const GroundLayer& layer) {
  const auto cells = layer.occupancy();
  return static_cast<int>(std::count(cells.begin(), cells.end(), 0));
}

TEST(GroundLayer, StandingStartSeedsBlindDisk) {
  BlindStartMap map;
  GroundLayer layer(map, planning(), robot());
  layer.reset({0.1, 0.1, 0.6}, 0);
  finish(layer);
  // A failed seed outside a standing start stays unknown.
  EXPECT_EQ(admitted(layer), 0);
  EXPECT_EQ(layer.verdict({0.1, 0.1}), GroundVerdict::kUnknown);

  layer.setStandingStart(StandingStart{Eigen::Vector2d::Zero(), 2.0});
  EXPECT_GT(layer.pendingCount(), 0);
  finish(layer);
  // The seed rests on the robot's floor; the flood crosses the disk to the
  // observed ground beyond it, and the disk's unseen body band passes.
  EXPECT_EQ(layer.verdict({0.1, 0.1}), GroundVerdict::kAdmitted);
  EXPECT_EQ(layer.verdict({0.7, 0.1}), GroundVerdict::kAdmitted);
  EXPECT_EQ(layer.verdict({2.5, 0.1}), GroundVerdict::kAdmitted);
  EXPECT_EQ(layer.verdict({-3.1, 0.1}), GroundVerdict::kAdmitted);
  // An observed drop in the disk stays a drop: its rim and the way down
  // are refused.
  EXPECT_EQ(layer.verdict({0.7, -0.9}), GroundVerdict::kRefusedStepGrade);
  EXPECT_EQ(layer.verdict({0.9, -0.9}), GroundVerdict::kRefusedStepGrade);
  // A column the lidar looked into is not the robot's floor.
  EXPECT_NE(layer.verdict({-1.1, 0.1}), GroundVerdict::kAdmitted);

  // Unknown outside the disk stays unknown, and the flood cannot cross it.
  layer.setStandingStart(StandingStart{Eigen::Vector2d::Zero(), 1.0});
  finish(layer);
  EXPECT_EQ(layer.verdict({0.5, 0.1}), GroundVerdict::kAdmitted);
  // A column whose centre lies in the disk but whose square reaches past
  // its edge: the unseen body band there stays unknown.
  EXPECT_EQ(layer.verdict({0.9, 0.1}), GroundVerdict::kUnknown);
  EXPECT_EQ(layer.verdict({1.3, 0.1}), GroundVerdict::kUnknown);
  EXPECT_EQ(layer.verdict({2.5, 0.1}), GroundVerdict::kUnknown);

  // Revoked: every admission that rested on it is withdrawn.
  layer.setStandingStart(std::nullopt);
  EXPECT_GT(layer.pendingCount(), 0);
  finish(layer);
  EXPECT_EQ(admitted(layer), 0);
}

TEST(GroundLayer, MovingStandingDiskMatchesAFreshLayer) {
  // The v2 local planner centres the disk on the robot every cycle. A move
  // withdraws only what reads either disk and what rests on that, and
  // certifies what a layer given the new disk from the start would.
  BlindStartMap map;
  GroundLayer moved(map, planning(), robot());
  moved.reset({0.1, 0.1, 0.6}, 0);
  moved.setStandingStart(StandingStart{Eigen::Vector2d(0.1, 0.1), 2.0});
  finish(moved);
  const auto columns = moved.occupancy().size();
  moved.setStandingStart(StandingStart{Eigen::Vector2d(0.3, 0.1), 2.0});
  EXPECT_GT(moved.pendingCount(), 0);
  EXPECT_LT(moved.pendingCount(), static_cast<int>(columns));
  finish(moved);

  GroundLayer fresh(map, planning(), robot());
  fresh.reset({0.1, 0.1, 0.6}, 0);
  fresh.setStandingStart(StandingStart{Eigen::Vector2d(0.3, 0.1), 2.0});
  finish(fresh);
  EXPECT_GT(admitted(fresh), 0);
  EXPECT_EQ(moved.occupancy(), fresh.occupancy());
}

TEST(GroundLayer, FloorStraddlingFineVoxelBoundaryIsNotMarkedOverhang) {
  // Real-robot Botman regression (2026-12-21): on a 0.10 m voxel grid, a flat
  // floor straddling a voxel boundary puts returns just above support_top
  // (within max_step_height = 0.16 m). Overhang checking must start at
  // max(support_top, ground_z + max_step_height) so floor noise is admitted
  // while genuine low obstacles above max_step_height are still refused.
  struct StraddleMap : mgg_test::TerrainFixture {
    StraddleMap() : mgg_test::TerrainFixture(0.10, makeTops()) {}
    static std::map<std::pair<std::int64_t, std::int64_t>, double> makeTops() {
      std::map<std::pair<std::int64_t, std::int64_t>, double> t;
      for (int x = -30; x <= 30; ++x)
        for (int y = -30; y <= 30; ++y) t[{x, y}] = 0.0;
      return t;
    }
    std::optional<Eigen::AlignedBox3d> windowBounds() const override {
      return Eigen::AlignedBox3d(Eigen::Vector3d(-3, -3, -2),
                                 Eigen::Vector3d(3, 3, 2));
    }
    VoxelStatus getBoxStatus(const Eigen::Vector3d& p,
                             const Eigen::Vector3d& size,
                             bool stop) const override {
      const double zmin = p.z() - size.z() / 2.0;
      const double zmax = p.z() + size.z() / 2.0;
      // Floor noise straddling +0.06..+0.12 m at x in [0.5, 0.9] (within 0.16 m step).
      if (p.x() >= 0.5 && p.x() <= 0.9 && std::abs(p.y()) <= 0.3 &&
          zmin <= 0.12 && zmax >= 0.06)
        return VoxelStatus::kOccupied;
      // Genuine low overhang at +0.20..+0.35 m at x in [1.2, 1.6] (above 0.16 m step).
      if (p.x() >= 1.2 && p.x() <= 1.6 && std::abs(p.y()) <= 0.3 &&
          zmin <= 0.35 && zmax >= 0.20)
        return VoxelStatus::kOccupied;
      return mgg_test::TerrainFixture::getBoxStatus(p, size, stop);
    }
  };
  StraddleMap map;
  PlanningParams p = planning();
  p.max_step_height = 0.16;
  p.max_ground_height = 0.63;
  RobotParams r = robot();
  r.size = {0.68, 0.60, 0.25};
  GroundLayer layer(map, p, r);
  layer.reset({0.0, 0.0, 0.63}, 0.0);
  finish(layer);
  EXPECT_EQ(layer.verdict({0.75, 0.05}), GroundVerdict::kAdmitted);
  EXPECT_EQ(layer.verdict({1.45, 0.05}), GroundVerdict::kRefusedOverhang);
}

TEST(GroundLayer, FloorStraddling015mVoxelBoundaryIsNotMarkedOverhang) {
  // Real-robot Aslan/Botman regression (2026-12-21): at 0.15 m resolution the
  // legacy `resolution_ < 0.15` guard dropped floor_band to 0.075 m, causing
  // flat floor returns straddling the -0.600 m boundary (within max_step_height
  // = 0.17 m) to be refused as kRefusedOverhang.
  struct Straddle015Map : mgg_test::TerrainFixture {
    Straddle015Map() : mgg_test::TerrainFixture(0.15, makeTops()) {}
    static std::map<std::pair<std::int64_t, std::int64_t>, double> makeTops() {
      std::map<std::pair<std::int64_t, std::int64_t>, double> t;
      for (int x = -25; x <= 25; ++x)
        for (int y = -25; y <= 25; ++y) t[{x, y}] = -0.608;
      return t;
    }
    std::optional<Eigen::AlignedBox3d> windowBounds() const override {
      return Eigen::AlignedBox3d(Eigen::Vector3d(-3.75, -3.75, -2.1),
                                 Eigen::Vector3d(3.75, 3.75, 1.95));
    }
    VoxelStatus getBoxStatus(const Eigen::Vector3d& p,
                             const Eigen::Vector3d& size,
                             bool stop) const override {
      const double zmin = p.z() - size.z() / 2.0;
      const double zmax = p.z() + size.z() / 2.0;
      // Floor noise straddling -0.600 m up to -0.50 m (+0.108 m above -0.608 m,
      // strictly within max_step_height = 0.17 m).
      if (p.x() >= 0.45 && p.x() <= 1.05 && std::abs(p.y()) <= 0.30 &&
          zmin <= -0.50 && zmax >= -0.60)
        return VoxelStatus::kOccupied;
      // Genuine knee-high obstacle at -0.40..-0.20 m (+0.208 m above floor).
      if (p.x() >= 1.50 && p.x() <= 2.10 && std::abs(p.y()) <= 0.30 &&
          zmin <= -0.20 && zmax >= -0.40)
        return VoxelStatus::kOccupied;
      return mgg_test::TerrainFixture::getBoxStatus(p, size, stop);
    }
  };
  Straddle015Map map;
  PlanningParams p = planning();
  p.max_step_height = 0.17;
  p.max_ground_height = 0.63;
  RobotParams r = robot();
  r.size = {0.68, 0.60, 0.25};
  GroundLayer layer(map, p, r);
  layer.reset({0.0, 0.0, 0.022}, -0.608);
  finish(layer);
  EXPECT_EQ(layer.verdict({0.75, 0.075}), GroundVerdict::kAdmitted);
  EXPECT_EQ(layer.verdict({1.80, 0.075}), GroundVerdict::kRefusedOverhang);
}
}  // namespace
}  // namespace mgg
