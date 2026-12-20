#include <gtest/gtest.h>

#include <cmath>

#include "mgg_core/flown_graph.h"

namespace {
using mgg::FlownGraph;
using Eigen::Vector3d;

double length(const std::vector<Vector3d>& way) {
  double sum = 0;
  for (std::size_t i = 1; i < way.size(); ++i) sum += (way[i] - way[i - 1]).norm();
  return sum;
}

void fly(FlownGraph& trail, const Vector3d& from, const Vector3d& to) {
  const int steps = static_cast<int>(std::ceil((to - from).norm() / 0.1));
  for (int i = 0; i <= steps; ++i) trail.add(from + (to - from) * (double(i) / steps));
}

TEST(FlownGraph, TheWayBackSkipsADeadEndFlownOutAndBack) {
  // East 20 m, a 30 m dead end north and back, then east 20 m more.
  FlownGraph trail;
  fly(trail, {0, 0, 1.5}, {20, 0, 1.5});
  fly(trail, {20, 0, 1.5}, {20, 30, 1.5});
  fly(trail, {20, 30, 1.5}, {20.3, 0, 1.5});  // back, 0.3 m beside the way out
  fly(trail, {20.3, 0, 1.5}, {40, 0, 1.5});
  const auto home = trail.route({40, 0, 1.5}, {0, 0, 1.5});
  ASSERT_FALSE(home.empty());
  EXPECT_LT((home.front() - Vector3d(40, 0, 1.5)).norm(), FlownGraph::kStepM);
  EXPECT_LT((home.back() - Vector3d(0, 0, 1.5)).norm(), 1e-9);
  EXPECT_LT(length(home), 45.0);  // 40 m straight; 100 m by the trail reversed
  for (const auto& point : home) EXPECT_LT(point.y(), 2.0);
}

TEST(FlownGraph, FlyingTheSamePlaceAgainAddsNothing) {
  FlownGraph trail;
  fly(trail, {0, 0, 1.5}, {30, 0, 1.5});
  const auto once = trail.nodes().size();
  for (int lap = 0; lap < 10; ++lap) {
    fly(trail, {30, 0.4, 1.5}, {0, 0.4, 1.5});
    fly(trail, {0, -0.4, 1.5}, {30, -0.4, 1.5});
  }
  EXPECT_EQ(trail.nodes().size(), once);
  EXPECT_LT(length(trail.route({30, 0, 1.5}, {0, 0, 1.5})), 32.0);
}

TEST(FlownGraph, KeepsHeightsApart) {
  // Down a shaft: the way back climbs it, it does not cut through the rock.
  FlownGraph trail;
  fly(trail, {0, 0, 1.5}, {10, 0, 1.5});
  fly(trail, {10, 0, 1.5}, {10, 0, -3.5});
  fly(trail, {10, 0, -3.5}, {0, 0, -3.5});
  const auto up = trail.route({0, 0, -3.5}, {0, 0, 1.5});
  ASSERT_FALSE(up.empty());
  EXPECT_GT(length(up), 23.0);
}

TEST(FlownGraph, AJumpIsNotAFlownLink) {
  FlownGraph trail;
  fly(trail, {0, 0, 1.5}, {5, 0, 1.5});
  trail.add({50, 0, 1.5});  // an odometry reset
  fly(trail, {50, 0, 1.5}, {55, 0, 1.5});
  EXPECT_TRUE(trail.route({55, 0, 1.5}, {0, 0, 1.5}).empty());
  EXPECT_FALSE(trail.route({55, 0, 1.5}, {50, 0, 1.5}).empty());
  const auto reach = trail.distances({55, 0, 1.5});
  EXPECT_FALSE(std::isfinite(reach[trail.nearest({0, 0, 1.5})]));
}

TEST(FlownGraph, AddTrailBridgesSameLevelCorridorAndKeepsDifferentLevelsApart) {
  FlownGraph graph;
  fly(graph, {0, 0, 1.5}, {10, 0, 1.5});
  // Peer trail on same level overlapping at x = 8..10 and extending to x = 40.
  std::vector<Eigen::Vector3d> same_level;
  for (double x = 8; x <= 40; x += 2.0) same_level.emplace_back(x, 0.5, 1.5);
  graph.addTrail(same_level);
  const auto route_same = graph.route({0, 0, 1.5}, {40, 0.5, 1.5});
  ASSERT_FALSE(route_same.empty());
  EXPECT_LT(length(route_same), 45.0);
  // Peer trail 5 m below (different level): must not bridge vertically.
  std::vector<Eigen::Vector3d> lower_level;
  for (double x = 0; x <= 20; x += 2.0) lower_level.emplace_back(x, 0, -3.5);
  graph.addTrail(lower_level);
  EXPECT_TRUE(graph.route({0, 0, 1.5}, {20, 0, -3.5}).empty());
}

TEST(FlownGraph, AddTrailHandlesSparsePeerStepsAndRouteClosestReachableIgnoresDisconnected) {
  FlownGraph graph;
  fly(graph, {0, 0, 9.0}, {10, 0, 9.0});
  // Sparse ground trail (3.5 m consecutive steps, matching coverage_visited_
  // sampling) descending down a ramp from z=9.0 to z=2.0.
  std::vector<Eigen::Vector3d> ramp_trail{
      {10.5, 0.5, 9.0}, {14.0, 0.5, 8.2}, {17.5, 0.5, 7.0},
      {21.0, 0.5, 5.5}, {24.5, 0.5, 3.8}, {28.0, 0.5, 2.2}};
  // Disconnected component closer to a far target must not break reachability.
  std::vector<Eigen::Vector3d> island{{40.0, 0.5, 2.2}, {43.5, 0.5, 2.2}};
  graph.addTrail(island);
  graph.addTrail(ramp_trail);

  const auto to_bottom = graph.routeClosestReachable({0, 0, 9.0}, {28.2, 0.5, 2.2});
  ASSERT_GE(to_bottom.size(), 5u);
  EXPECT_LT((to_bottom.back() - Vector3d(28.0, 0.5, 2.2)).norm(), 0.5);

  // Target near the disconnected island still routes to the farthest reachable
  // node at (28.0, 0.5, 2.2) instead of returning empty.
  const auto to_island = graph.routeClosestReachable({0, 0, 9.0}, {42.0, 0.5, 2.2});
  ASSERT_GE(to_island.size(), 5u);
  EXPECT_LT((to_island.back() - Vector3d(28.0, 0.5, 2.2)).norm(), 0.5);
}
}  // namespace
