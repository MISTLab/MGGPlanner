#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <limits>
#include <map>

#include "local_planner_fixture.h"
#include "mgg_core/rolling_ground_search.h"

using namespace mgg;
namespace {
using Clock = std::chrono::steady_clock;
Eigen::AlignedBox3d window(double low = -1.6, double high = 1.6) {
  return Eigen::AlignedBox3d(Eigen::Vector3d(low, -1.6, -1),
                             Eigen::Vector3d(high, 1.6, 2));
}
std::optional<double> distance(const StateVec& a, const StateVec& b, bool) {
  return (b - a).head<3>().norm();
}
int at(const GroundGridSearchResult& result, double x, double y) {
  for (int i = 1; i < static_cast<int>(result.nodes.size()); ++i)
    if (result.nodes[i].settled &&
        result.nodes[i].state.head<2>().isApprox(Eigen::Vector2d(x, y), 1e-8)) return i;
  return -1;
}
void expectSettledRoutes(const GroundGridSearchResult& result) {
  for (int i = 0; i < static_cast<int>(result.nodes.size()); ++i) {
    const auto route = result.route(i);
    if (!result.nodes[i].settled) { EXPECT_TRUE(route.empty()); continue; }
    ASSERT_FALSE(route.empty());
    EXPECT_EQ(route.front(), result.nodes[0].state);
    EXPECT_EQ(route.back(), result.nodes[i].state);
    if (i > 0) {
      ASSERT_GE(result.nodes[i].parent, 0);
      EXPECT_TRUE(result.nodes[result.nodes[i].parent].settled);
      EXPECT_LE(result.nodes[result.nodes[i].parent].distance, result.nodes[i].distance);
    }
  }
}
}

TEST(GroundGridSearch, DirectDijkstraUsesWorldAlignedCellsAndTransientGoal) {
  mgg_test::LocalScene scene;
  GroundGridSearch search(scene.layer, scene.planning.max_ground_height);
  const StateVec root(0, 0, .5, .3), goal(1.3, .1, .5, 0);
  const auto result = search.search(window(), root, goal, distance);
  ASSERT_TRUE(result.exact_goal_id);
  ASSERT_TRUE(result.nodes[*result.exact_goal_id].settled);
  EXPECT_FALSE(result.hit_limit);
  EXPECT_GT(result.settled_count, 20u);
  EXPECT_GT(result.admitted_edges, 0u);
  expectSettledRoutes(result);
  const auto repeated = search.search(window(), root, goal, distance);
  ASSERT_EQ(result.nodes.size(), repeated.nodes.size());
  for (size_t i = 0; i < result.nodes.size(); ++i) {
    EXPECT_EQ(result.nodes[i].settled, repeated.nodes[i].settled);
    EXPECT_EQ(result.nodes[i].parent, repeated.nodes[i].parent);
    EXPECT_EQ(result.nodes[i].distance, repeated.nodes[i].distance);
  }
  ASSERT_GE(at(result, 1.6, 1.6), 0);  // Search continues beyond settled exact goal.
}

TEST(GroundGridSearch, EdgePolicyAndUnsettledNodesNeverBecomeRoutes) {
  mgg_test::LocalScene scene;
  GroundGridSearch search(scene.layer, .5);
  const StateVec root(0, 0, .5, 0);
  const auto blocked = search.search(window(), root, std::nullopt,
      [](const StateVec& a, const StateVec& b, bool edge) -> std::optional<double> {
        if (b.x() > .6) return std::nullopt;
        return distance(a, b, edge);
      });
  for (const auto& node : blocked.nodes)
    if (node.settled) EXPECT_LE(node.state.x(), .6);
  GroundGridSearchOptions options;
  options.max_settled = 3;
  const auto limited = search.search(window(), root, std::nullopt, distance, options);
  EXPECT_TRUE(limited.hit_limit);
  EXPECT_EQ(limited.settled_count, 3u);
  expectSettledRoutes(limited);
  options.deadline = Clock::now();
  size_t calls = 0;
  const auto expired = search.search(window(), root, std::nullopt,
      [&](const auto&, const auto&, bool) -> std::optional<double> { ++calls; return 1; }, options);
  EXPECT_TRUE(expired.hit_limit);
  EXPECT_EQ(expired.settled_count, 0u);
  EXPECT_EQ(calls, 0u);
}

TEST(GroundGridSearch, CellsStepAcrossIntoALaneNarrowerThanTheGrid) {
  // Bodies fit only 0.05 to 0.15 m east of x 0: between grid columns.
  mgg_test::LocalScene scene;
  GroundGridSearch search(scene.layer, .5);
  const StateVec root(.1, -1.2, .5, M_PI / 2);
  const auto result = search.search(window(), root, std::nullopt,
      [](const StateVec& a, const StateVec& b, bool root_edge) -> std::optional<double> {
        if (!root_edge && std::abs(b.x() - .1) > .05 + 1e-9) return std::nullopt;
        return distance(a, b, root_edge);
      });
  expectSettledRoutes(result);
  double north = -2;
  for (const auto& node : result.nodes)
    if (node.settled && node.parent > 0) {
      EXPECT_NEAR(node.state.x(), .1, .05 + 1e-9);
      north = std::max(north, node.state.y());
    }
  EXPECT_GT(north, 1.0);  // Root edges alone end by y -0.6.
}

TEST(GroundGridSearch, LiveGroundWithdrawalAndRecoveryNeedNoSearchCacheInvalidation) {
  mgg_test::LocalScene scene;
  GroundGridSearch search(scene.layer, .5);
  const StateVec root(0, 0, .5, 0);
  ASSERT_GT(search.search(window(), root, std::nullopt, distance).settled_count, 1u);
  scene.layer.withdraw(MapChange{0, {}, true});
  const auto pending = search.search(window(), root, std::nullopt, distance);
  EXPECT_EQ(pending.settled_count, 1u);
  EXPECT_EQ(pending.checked_edges, 0u);
  scene.layer.recheck(Clock::now() + std::chrono::seconds(5));
  EXPECT_GT(search.search(window(), root, std::nullopt, distance).settled_count, 1u);
  const auto moved = search.search(window(-.8, 2.4), root, std::nullopt, distance);
  EXPECT_LT(at(moved, -1.6, 0), 0);
  ASSERT_GE(at(moved, 2, 0), 0);
}

TEST(GroundGridSearch, BlindRootSpokesAreTransientAndEuclideanBounded) {
  mgg_test::LocalScene scene;
  scene.map.blind_radius = 1.0;
  scene.layer.withdraw(MapChange{0, {}, true});
  scene.layer.setStandingStart(StandingStart{{0, 0}, 1.5});
  scene.layer.recheck(Clock::now() + std::chrono::seconds(5));
  ASSERT_FALSE(scene.layer.observedGroundHeight({0, 0}));
  GroundGridSearch search(scene.layer, .5);
  GroundGridSearchOptions options;
  options.root_connection_radius_m = 1.5;
  size_t root_edges = 0;
  const StateVec root(0, 0, .5, 0);
  const auto result = search.search(window(), root, std::nullopt,
      [&](const StateVec& a, const StateVec& b, bool root_edge) -> std::optional<double> {
        if (root_edge) {
          ++root_edges;
          EXPECT_EQ(a, root);
          EXPECT_LE((b-a).head<3>().norm(), 1.5 + 1e-9);
          EXPECT_TRUE(scene.layer.observedGroundHeight(b.head<2>()));
        }
        return distance(a, b, root_edge);
      }, options);
  EXPECT_GT(root_edges, 0u);
  EXPECT_GT(result.settled_count, 1u);
  for (size_t i = 1; i < result.nodes.size(); ++i)
    if (result.nodes[i].settled)
      EXPECT_TRUE(scene.layer.observedGroundHeight(result.nodes[i].state.head<2>()));
  EXPECT_LT(at(result, 0, 0), 0);  // Synthetic standing column is never a grid destination.
}

TEST(GroundGridSearch, InvalidEdgeCostsCannotCreateReachability) {
  mgg_test::LocalScene scene;
  GroundGridSearch search(scene.layer, .5);
  for (double cost : {-1.0, std::numeric_limits<double>::infinity(),
                      std::numeric_limits<double>::quiet_NaN()}) {
    const auto result = search.search(window(), StateVec(0, 0, .5, 0), std::nullopt,
        [&](const auto&, const auto&, bool) -> std::optional<double> { return cost; });
    EXPECT_EQ(result.settled_count, 1u);
    EXPECT_EQ(result.admitted_edges, 0u);
  }
}

TEST(GroundGridSearch, RootAndOrdinaryEdgesRespectEuclideanRadius) {
  mgg_test::LocalScene scene;
  GroundGridSearch search(scene.layer, .5);
  GroundGridSearchOptions options;
  options.root_connection_radius_m = .4;
  options.connection_radius_m = .39;
  size_t normal_edges = 0;
  const auto result = search.search(window(), StateVec(0, 0, .3, 0), std::nullopt,
      [&](const StateVec& a, const StateVec& b, bool root_edge) -> std::optional<double> {
        if (!root_edge) ++normal_edges;
        EXPECT_LE((b-a).head<3>().norm(), root_edge ? .4 + 1e-9 : .39 + 1e-9);
        return distance(a, b, root_edge);
      }, options);
  EXPECT_EQ(normal_edges, 0u);
  EXPECT_EQ(result.settled_count, 2u);  // Only the observed cell directly above root.
}

TEST(GroundGridSearch, UsesActiveFloorHeightsOnARamp) {
  std::map<std::pair<std::int64_t, std::int64_t>, double> tops;
  for (int x = -30; x <= 30; ++x)
    for (int y = -30; y <= 30; ++y) tops[{x,y}] = .05 * (x + .5) * .2;
  mgg_test::TerrainFixture map(.2, tops);
  auto planning = mgg_test::localPlanning();
  GroundLayerParams params;
  params.window_size_m = {4, 4};
  GroundLayer layer(map, planning, mgg_test::localRobot(), params);
  layer.reset({0, 0, .5}, 0);
  layer.recheck(Clock::now() + std::chrono::seconds(5));
  GroundGridSearch search(layer, .5);
  const auto result = search.search(window(), StateVec(0, 0, .505, 0), std::nullopt, distance);
  ASSERT_GT(result.settled_count, 10u);
  for (size_t i = 1; i < result.nodes.size(); ++i) {
    const auto& node = result.nodes[i];
    if (!node.settled) continue;
    const auto height = layer.observedGroundHeight(node.state.head<2>());
    ASSERT_TRUE(height);
    EXPECT_DOUBLE_EQ(node.state.z(), *height + .5);
  }
  ASSERT_GE(at(result, -.8, 0), 0);
  ASSERT_GE(at(result, .8, 0), 0);
  EXPECT_LT(result.nodes[at(result, -.8, 0)].state.z(),
            result.nodes[at(result, .8, 0)].state.z());
}

TEST(GroundGridSearch, SixteenConnectedThreadsNarrowRotatedCorridor) {
  // Edges only pass when travel heading is within 10 deg of 21.2 deg (or
  // once past x >= 1.2 m). Eight-neighbor headings (0/45 deg) are >= 21 deg
  // off axis, whereas knight's moves (2,1) at 26.6 deg pass cleanly.
  mgg_test::LocalScene scene;
  GroundGridSearch search(scene.layer, .5);
  const double corridor_yaw = 21.2 * M_PI / 180.0;
  const auto corridor_edge = [&](const StateVec& a, const StateVec& b,
                                 bool) -> std::optional<double> {
    const Eigen::Vector2d d = (b - a).head<2>();
    if (d.norm() < 1e-6) return 0.0;
    const double h = std::atan2(d.y(), d.x());
    const double err = std::abs(std::remainder(h - corridor_yaw, 2 * M_PI));
    if (a.x() < 1.2 && err > 10.0 * M_PI / 180.0) return std::nullopt;
    return d.norm();
  };
  const StateVec root(0.0, 0.0, 0.5, corridor_yaw);
  const StateVec goal(1.6, 0.8, 0.5, corridor_yaw);

  GroundGridSearchOptions opt8;
  opt8.resolution_m = 0.4;
  opt8.connection_radius_m = 0.6;
  opt8.root_connection_radius_m = 0.6;
  opt8.nudge_radius_m = 0.0;
  opt8.sixteen_connected = false;
  const auto res8 = search.search(window(-0.8, 2.4), root, goal, corridor_edge, opt8);
  ASSERT_TRUE(res8.exact_goal_id);
  EXPECT_FALSE(res8.nodes[*res8.exact_goal_id].settled);

  GroundGridSearchOptions opt16 = opt8;
  opt16.sixteen_connected = true;
  opt16.connection_radius_m = 0.95;
  opt16.root_connection_radius_m = 0.95;
  const auto res16 = search.search(window(-0.8, 2.4), root, goal, corridor_edge, opt16);
  ASSERT_TRUE(res16.exact_goal_id);
  EXPECT_TRUE(res16.nodes[*res16.exact_goal_id].settled);
  expectSettledRoutes(res16);
}
