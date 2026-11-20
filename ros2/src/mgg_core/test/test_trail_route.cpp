// The route over the fleet's driven trails (Navigate and Return Home): over
// a peer's trail, on two levels, and where a no-go zone lies across a trail.
// Fleet baseline fleet6-base-r1 (2026-11-14): a robot going home tripped its
// tilt guard in a rubble lane on its own trail, the route still led through
// the zone put there, and it stood on it until the 120 s idle timeout.

#include <cmath>
#include <limits>
#include <vector>

#include <gtest/gtest.h>

#include "mgg_core/trail_route.h"

namespace {

using mgg::NoGoZones;
using mgg::Trail;
using mgg::trailRoute;
using Point = Eigen::Vector3d;

constexpr double kStep = 2.0, kReach = 6.0;

// A trail through `corners`, a point every 2 m.
Trail trail(const std::vector<Point>& corners) {
  Trail out{corners.front()};
  for (std::size_t i = 1; i < corners.size(); ++i) {
    const Point leg = corners[i] - corners[i - 1];
    const int steps = std::max(1, int(std::lround(leg.head<2>().norm() / kStep)));
    for (int k = 1; k <= steps; ++k) out.push_back(corners[i - 1] + leg * (double(k) / steps));
  }
  return out;
}

double length(const Point& from, const std::vector<Point>& route) {
  double sum = 0;
  Point at = from;
  for (const auto& point : route) {
    sum += (point - at).head<2>().norm();
    at = point;
  }
  return sum;
}

bool passes(const std::vector<Point>& route, double x, double y) {
  for (const auto& point : route)
    if ((point.head<2>() - Eigen::Vector2d(x, y)).norm() < 1e-6) return true;
  return false;
}

NoGoZones zone(double x, double y, double reach) {
  NoGoZones zones;
  zones.set({Eigen::Vector2d(x, y)}, reach);
  return zones;
}

TEST(TrailRoute, GoesHomeOverAPeersTrailAndItsOwn) {
  // Its own trail runs 20 m east of home. A peer drove a branch north from
  // x = 10; the robot stands at that branch's end.
  const Trail own = trail({{0, 0, 0}, {20, 0, 0}});
  const Trail peer = trail({{10, 1, 0}, {10, 21, 0}});
  const Point robot(10, 21, 0), home(0, 0, 0);
  const auto route = trailRoute({own, peer}, robot, home, NoGoZones{}, kStep, kReach);
  ASSERT_FALSE(route.empty());
  EXPECT_TRUE(passes(route, 10, 11));
  EXPECT_LT((route.back() - home).norm(), 1e-9);
  EXPECT_NEAR(length(robot, route), 30.0, 1.0);
  // Without the peer's trail the robot is not within reach of any trail.
  EXPECT_TRUE(trailRoute({own}, robot, home, NoGoZones{}, kStep, kReach).empty());
  // The end of one trail is not joined to the start of the next.
  const Trail far = trail({{40, 40, 0}, {60, 40, 0}});
  EXPECT_TRUE(trailRoute({own, far}, Point(60, 40, 0), home, NoGoZones{}, kStep, kReach).empty());
}

TEST(TrailRoute, DoesNotJoinTwoLevelsWhereOneLiesUnderTheOther) {
  // Out 20 m at z 0, down a ramp to z -5, and back under the way out: the
  // robot ends 1 m in plan from home, 5 m below it.
  const Trail own = trail({{0, 0, 0}, {20, 0, 0}, {30, 0, -5}, {30, 1, -5}, {0, 1, -5}});
  const Point robot(0, 1, -5), home(0, 0, 0);
  const auto route = trailRoute({own}, robot, home, NoGoZones{}, kStep, kReach);
  ASSERT_FALSE(route.empty());
  EXPECT_LT((route.back() - home).norm(), 1e-9);
  // Back along the lower level and up the ramp (joined at its foot, where
  // the two run side by side), not the 1 m straight up.
  EXPECT_NEAR(length(robot, route), 57.0, 1.5);
  EXPECT_TRUE(passes(route, 24, 0));
  // A robot on the lower level is not on the upper trail above it.
  const Trail upper = trail({{0, 0, 0}, {20, 0, 0}});
  EXPECT_TRUE(trailRoute({upper}, robot, home, NoGoZones{}, kStep, kReach).empty());
  // A goal on the lower level ends at the lower point, not the one above it.
  const auto down = trailRoute({own}, home, Point(0, 1, -5), NoGoZones{}, kStep, kReach);
  ASSERT_FALSE(down.empty());
  EXPECT_NEAR(down.back().z(), -5, 1e-9);
  EXPECT_NEAR(length(home, down), 57.0, 1.5);
}

TEST(TrailRoute, PointsOfUnknownHeightAreOnEveryLevel) {
  const double unknown = std::numeric_limits<double>::quiet_NaN();
  const Trail own = trail({{0, 0, 0}, {20, 0, 0}});
  const Trail peer = trail({{10, 1, unknown}, {10, 21, unknown}});
  const Point robot(10, 21, 0), home(0, 0, 0);
  const auto route = trailRoute({own, peer}, robot, home, NoGoZones{}, kStep, kReach);
  ASSERT_FALSE(route.empty());
  EXPECT_NEAR(length(robot, route), 30.0, 1.0);
}

TEST(TrailRoute, ANoGoZoneAcrossTheOnlyTrailLeavesNoRoute) {
  const Trail own = trail({{0, 0, 0}, {40, 0, 0}});
  const Point robot(40, 0, 0), home(0, 0, 0);
  ASSERT_FALSE(trailRoute({own}, robot, home, NoGoZones{}, kStep, kReach).empty());
  EXPECT_TRUE(trailRoute({own}, robot, home, zone(20, 0.5, 2.2), kStep, kReach).empty());
  // Nor where the goal itself lies in the zone's reach.
  EXPECT_TRUE(trailRoute({own}, robot, home, zone(1, 0, 2.2), kStep, kReach).empty());
}

TEST(TrailRoute, GoesRoundANoGoZoneOverAnotherTrail) {
  // A peer drove a loop round the place: north at x = 30, west along y = 10,
  // south again at x = 10.
  const Trail own = trail({{0, 0, 0}, {40, 0, 0}});
  const Trail peer = trail({{30, 1, 0}, {30, 10, 0}, {10, 10, 0}, {10, 1, 0}});
  const Point robot(40, 0, 0), home(0, 0, 0);
  const auto zones = zone(20, 0.5, 2.2);
  const auto direct = trailRoute({own, peer}, robot, home, NoGoZones{}, kStep, kReach);
  EXPECT_NEAR(length(robot, direct), 40.0, 1e-6);
  const auto round = trailRoute({own, peer}, robot, home, zones, kStep, kReach);
  ASSERT_FALSE(round.empty());
  EXPECT_TRUE(passes(round, 20, 10));
  EXPECT_NEAR(length(robot, round), 60.0, 3.0);  // Corners cut where trails meet.
  std::vector<Point> driven{robot};
  driven.insert(driven.end(), round.begin(), round.end());
  EXPECT_TRUE(zones.pathAdmissible(driven));
}

TEST(TrailRoute, LeavesAZoneItStandsInOutwardOnly) {
  // The robot tripped on its way home at x = 20 and stands 0.3 m back from
  // the zone put there: home lies through the zone's centre.
  const Trail own = trail({{0, 0, 0}, {40, 0, 0}});
  const Point robot(20.3, 0, 0), home(0, 0, 0);
  const auto zones = zone(20, 0, 2.2);
  EXPECT_TRUE(trailRoute({own}, robot, home, zones, kStep, kReach).empty());
  // Away from home it may go: outward, the way it came.
  const auto back = trailRoute({own}, robot, Point(40, 0, 0), zones, kStep, kReach);
  ASSERT_FALSE(back.empty());
  EXPECT_GT(back.front().x(), robot.x());
  // With a loop round the place, home is reached by leaving outward first.
  const Trail peer = trail({{30, 1, 0}, {30, 10, 0}, {10, 10, 0}, {10, 1, 0}});
  const auto round = trailRoute({own, peer}, robot, home, zones, kStep, kReach);
  ASSERT_FALSE(round.empty());
  EXPECT_GT(round.front().x(), robot.x());
  EXPECT_TRUE(passes(round, 20, 10));
  std::vector<Point> driven{robot};
  driven.insert(driven.end(), round.begin(), round.end());
  EXPECT_TRUE(zones.pathAdmissible(driven));
}

TEST(TrailGraph, MeasuresRoutesOverTheTrailsNotStraightLines) {
  // One robot drove 20 m east and 20 m north; another, on a floor 4 m up,
  // over the same ground in plan.
  const Trail own = trail({{0, 0, 0}, {20, 0, 0}, {20, 20, 0}});
  const Trail upper = trail({{0, 0, 4}, {20, 20, 4}});
  const mgg::TrailGraph graph({own, upper}, kStep);
  const auto from = graph.lengthsFrom(Point(0, 0, 0), kReach);
  // To a frontier 8 m west of the trail's end: round the corner to the
  // trail point nearest it, not across.
  EXPECT_NEAR(graph.lengthTo(from, Point(12, 20, 0), 15), 48, 1e-6);
  // Nothing on its level within reach of the goal: none.
  EXPECT_TRUE(std::isinf(graph.lengthTo(from, Point(60, 60, 0), 15)));
  // From a robot standing 3 m off the trail, joined at the nearest point.
  const auto off = graph.lengthsFrom(Point(23, 10, 0), kReach);
  EXPECT_NEAR(graph.lengthTo(off, Point(20, 0, 0), 15), 13, 1e-6);
  // A point of unknown height is on every level.
  const auto anywhere = graph.lengthsFrom(Point(20, 20, std::nan("")), kReach);
  EXPECT_NEAR(graph.lengthTo(anywhere, Point(20, 20, 4), 15), 0, 1e-6);
  // Beyond reach of every trail point: none.
  const auto far = graph.lengthsFrom(Point(60, 60, 0), kReach);
  EXPECT_TRUE(std::isinf(graph.lengthTo(far, Point(20, 0, 0), 15)));
}

}  // namespace
