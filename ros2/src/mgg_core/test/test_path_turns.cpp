// Tests for where a path turns and whether it may turn there.

#include <algorithm>
#include <cmath>
#include <functional>
#include <optional>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "mgg_core/path_selection.h"
#include "mgg_core/path_turns.h"
#include "mgg_core/trajectory.h"

namespace {

using mgg::GraphManager;
using mgg::PathTurnCheck;
using mgg::RobotParams;
using mgg::StateVec;
using mgg::Vertex;
using mgg::VoxelStatus;

constexpr double kDeg = M_PI / 180.0;

double maxOf(const std::vector<double>& v) {
  return v.empty() ? 0.0 : *std::max_element(v.begin(), v.end());
}

TEST(PathTurns, StraightPathHasNoTurns) {
  const std::vector<Eigen::Vector3d> line = {
      {0, 0, 0}, {0.4, 0, 0}, {0.8, 0, 0.1}, {1.2, 0, 0.2}};
  EXPECT_DOUBLE_EQ(maxOf(mgg::pathTurns(line, 0.0, 0.0)), 0.0);
  EXPECT_DOUBLE_EQ(maxOf(mgg::pathTurns(line, 0.0, 1.0)), 0.0);
}

TEST(PathTurns, FirstPointTurnsFromTheRobotsHeading) {
  const std::vector<Eigen::Vector3d> line = {{0, 0, 0}, {0.4, 0, 0}};
  const auto turns = mgg::pathTurns(line, M_PI, 1.0);
  ASSERT_EQ(turns.size(), 2u);
  EXPECT_NEAR(turns[0], M_PI, 1e-9);
  EXPECT_DOUBLE_EQ(turns[1], 0.0);  // the end: no way out
}

TEST(PathTurns, LatticeStaircaseReadsAsTheLineItApproximates) {
  // Steps of 0 and 45 degrees: a line at 22.5 degrees on the lattice.
  std::vector<Eigen::Vector3d> stairs = {{0, 0, 0}};
  for (int i = 0; i < 6; ++i) {
    const Eigen::Vector3d last = stairs.back();
    stairs.push_back(last + (i % 2 == 0 ? Eigen::Vector3d(0.4, 0, 0)
                                        : Eigen::Vector3d(0.4, 0.4, 0)));
  }
  const double heading = std::atan2(1.2, 2.4);
  EXPECT_NEAR(maxOf(mgg::pathTurns(stairs, 0.0, 0.0)), 45.0 * kDeg, 1e-9);
  // Over a metre each way no turn is sharp; near the ends, where the window
  // is cut short, the reading is coarser.
  const auto over_a_metre = mgg::pathTurns(stairs, heading, 1.0);
  EXPECT_LT(maxOf(over_a_metre), 35.0 * kDeg);
}

TEST(PathTurns, CornerSplitOverTwoVerticesIsOneSharpTurn) {
  // Two 45 degree steps 0.57 m apart: a right-angle corner.
  const std::vector<Eigen::Vector3d> corner = {
      {0, 0, 0},     {0.4, 0, 0},   {0.8, 0, 0},  {1.2, 0.4, 0},
      {1.2, 0.8, 0}, {1.2, 1.2, 0}, {1.2, 1.6, 0}};
  EXPECT_NEAR(maxOf(mgg::pathTurns(corner, 0.0, 0.0)), 45.0 * kDeg, 1e-9);
  EXPECT_GT(maxOf(mgg::pathTurns(corner, 0.0, 0.8)), 60.0 * kDeg);
}

/// Ground rising at 16 degrees along +x from x = 0 to x = 3, level before
/// and after.
double rampGround(double x) {
  return std::tan(16.0 * kDeg) * std::min(std::max(x, 0.0), 3.0);
}

RobotParams robot() {
  RobotParams r;
  r.type = mgg::RobotType::kGroundRobot;
  r.size = Eigen::Vector3d(0.8, 0.6, 0.4);
  return r;
}

TEST(PathTurnCheck, ASharpTurnWithoutRoomIsRefused) {
  GraphManager graph;
  Vertex a(0, StateVec(0, 0, 0.5, 0));
  Vertex b(1, StateVec(0, 1, 0.5, 0));
  PathTurnCheck check(graph, robot(), [](const StateVec&) { return false; });
  EXPECT_FALSE(check({&a, &b}));
  EXPECT_EQ(check.refused_without_room, 1);
}

/// Vertices at the given (x, y) lattice points over the ramp, chained.
std::vector<Vertex*> rampPath(const std::vector<Eigen::Vector2d>& at,
                              double heading, int first_id = 0) {
  std::vector<Vertex*> path;
  for (const Eigen::Vector2d& p : at) {
    path.push_back(new Vertex(first_id++, StateVec(p.x(), p.y(),
                                                   rampGround(p.x()) + 0.5,
                                                   heading)));
  }
  return path;
}

std::vector<Eigen::Vector2d> line(Eigen::Vector2d from, Eigen::Vector2d step,
                                  int count) {
  std::vector<Eigen::Vector2d> out;
  for (int i = 0; i < count; ++i) out.push_back(from + i * step);
  return out;
}

/// Flat ground with walls, 0 to 2 m tall, standing on the map's 0.2 m cells.
/// Only what turnClear asks is answered: cell centres, and whether a column
/// of a cell is occupied.
class Walls : public mgg::MapInterface {
 public:
  explicit Walls(std::function<bool(double, double)> wall)
      : wall_(std::move(wall)) {}
  double getResolution() const override { return 0.2; }
  bool getStatus() const override { return true; }
  bool getAxisAlignedXYCellCenter(const Eigen::Vector2d& p,
                                  Eigen::Vector2d& center) const override {
    center = ((p / 0.2).array().floor() + 0.5) * 0.2;
    return true;
  }
  VoxelStatus getVoxelStatus(const Eigen::Vector3d& p) const override {
    Eigen::Vector2d c;
    getAxisAlignedXYCellCenter(p.head<2>(), c);
    return wall_(c.x(), c.y()) && p.z() >= 0.0 && p.z() <= 2.0
               ? VoxelStatus::kOccupied
               : VoxelStatus::kFree;
  }
  VoxelStatus getBoxStatus(const Eigen::Vector3d& c, const Eigen::Vector3d& s,
                           bool) const override {
    // A column: occupied when its cell is a wall and its span meets 0 to 2.
    return wall_(c.x(), c.y()) && c.z() - s.z() / 2 <= 2.0 &&
                   c.z() + s.z() / 2 >= 0.0
               ? VoxelStatus::kOccupied
               : VoxelStatus::kFree;
  }
  VoxelStatus getRayStatus(const Eigen::Vector3d& a, const Eigen::Vector3d& b,
                           bool u) const override {
    Eigen::Vector3d e;
    return getRayStatus(a, b, u, e);
  }
  VoxelStatus getRayStatus(const Eigen::Vector3d&, const Eigen::Vector3d& b,
                           bool, Eigen::Vector3d& e) const override {
    e = b;
    return VoxelStatus::kFree;
  }
  VoxelStatus getPathStatus(const Eigen::Vector3d&, const Eigen::Vector3d&,
                            const Eigen::Vector3d&, bool) const override {
    return VoxelStatus::kFree;
  }
  void getScanStatus(const Eigen::Vector3d&,
                     const std::vector<Eigen::Vector3d>&, mgg::GainCounts&,
                     std::vector<std::pair<Eigen::Vector3d, VoxelStatus>>&,
                     const mgg::SensorModel&) override {}
  void getScanStatusIterative(
      const Eigen::Vector3d&, const std::vector<Eigen::Vector3d>&,
      mgg::GainCounts&, std::vector<std::pair<Eigen::Vector3d, VoxelStatus>>&,
      const mgg::SensorModel&) override {}
  bool augmentFreeBox(const Eigen::Vector3d&,
                      const Eigen::Vector3d&) override {
    return true;
  }
  void augmentFreeFrustum() override {}
  void resetMap() override {}
  void extractLocalMap(const Eigen::Vector3d&, const Eigen::Vector3d&,
                       std::vector<Eigen::Vector3d>&,
                       std::vector<Eigen::Vector3d>&) override {}
  void extractLocalMapAlongAxis(const Eigen::Vector3d&, const Eigen::Vector3d&,
                                const Eigen::Vector3d&,
                                std::vector<Eigen::Vector3d>&,
                                std::vector<Eigen::Vector3d>&) override {}
  void getLocalPointcloud(const Eigen::Vector3d&, double, double,
                          std::vector<Eigen::Vector3d>&, bool) override {}
  void getFreeSpacePointCloud(const std::vector<Eigen::Vector3d>&,
                              const StateVec&,
                              std::vector<Eigen::Vector3d>&) override {}
  void setRaycastingParams(bool, double) override {}
  void setRobotRadius(double) override {}

 private:
  std::function<bool(double, double)> wall_;
};

TEST(TurnClear, PhysicalChassisCentreRotatesWithIncomingHeading) {
  class RecordCircle : public Walls {
   public:
    RecordCircle() : Walls([](double,double) { return false; }) {}
    mutable Eigen::Vector3d center;
    mutable double radius = 0;
    VoxelStatus getOccupiedOnlyCylinderPathStatus(const Eigen::Vector3d& a,
        const Eigen::Vector3d&, double r, double) const override {
      center = a; radius = r; return VoxelStatus::kFree;
    }
  } map;
  RobotParams bot;
  bot.size = {1.344,.778,1.22};
  bot.physical_size = Eigen::Vector3d(1.023,.778,1.22);
  bot.physical_center_offset = Eigen::Vector3d(-.16,0,0);
  EXPECT_TRUE(mgg::turnClear(map,bot,StateVec(1,2,3,M_PI/2)));
  EXPECT_NEAR(map.center.x(),1,1e-12);
  EXPECT_NEAR(map.center.y(),1.84,1e-12);
  EXPECT_NEAR(map.radius,std::hypot(1.023,.778)/2,1e-12);
}

TEST(PathTurnCheck, ChecksIncomingAndOutgoingCentresAndCachesByHeading) {
  GraphManager graph;
  RobotParams bot;
  bot.size = {1,.6,.5};
  std::vector<double> checked;
  PathTurnCheck check(graph,bot,[&](const StateVec& s) {
    checked.push_back(s[3]); return std::abs(s[3]-M_PI/2) > .01;
  });
  EXPECT_FALSE(check.admissible({{-2,0,0},{0,0,0},{0,2,0}},0));
  ASSERT_EQ(checked.size(),2u);
  EXPECT_NEAR(checked[0],0,1e-12); EXPECT_NEAR(checked[1],M_PI/2,1e-12);
}

TEST(PathTurnCheck, StartSpinUsesOnlyIncomingChassisCentre) {
  GraphManager graph;
  auto bot = robot();
  bot.physical_center_offset = Eigen::Vector3d(-.16,0,0);
  PathTurnCheck check(graph,bot,[](const StateVec& s) {
    return std::abs(std::remainder(s[3]-M_PI,2*M_PI)) < .01;
  });
  EXPECT_TRUE(check.admissible({{0,0,0},{2,0,0}},M_PI));
}

TEST(ViewpointClear, OffsetChassisCoversEveryArrivalHeading) {
  const Walls wall([](double x,double) { return x > .75; });
  auto bot = robot();
  bot.physical_size = Eigen::Vector3d(1.023,.778,.4);
  bot.physical_center_offset = Eigen::Vector3d(-.16,0,0);
  mgg::PlanningParams planning;
  planning.viewpoint_clearance_margin = 0;
  planning.min_observed_ground_fraction = 0;
  EXPECT_FALSE(mgg::viewpointClear(wall,bot,planning,StateVec(0,0,.5,0)));
}

TEST(PathTurnCheck, ReverseCornerChecksChassisNotTravelHeading) {
  GraphManager graph;
  auto bot=robot();
  bot.physical_center_offset = Eigen::Vector3d(-.16,0,0);
  class OffsetWall : public Walls {
   public:
    OffsetWall() : Walls([](double,double) { return false; }) {}
    VoxelStatus getOccupiedOnlyCylinderPathStatus(const Eigen::Vector3d& a,
        const Eigen::Vector3d&, double r, double) const override {
      return a.x()+r > .6 ? VoxelStatus::kOccupied : VoxelStatus::kFree;
    }
  } wall;
  auto room = [&](const StateVec& pose) { return mgg::turnClear(wall,bot,pose); };
  PathTurnCheck forward(graph,bot,room);
  PathTurnCheck reverse(graph,bot,room,true);
  const std::vector<Eigen::Vector3d> path{{-2,0,.5},{0,0,.5},{0,2,.5}};
  EXPECT_TRUE(forward.admissible(path,0));
  EXPECT_FALSE(reverse.admissible(path,0));
}

TEST(TurnClear, TranslatingTurnSweepsBetweenCentres) {
  class RecordSweep : public Walls {
   public:
    RecordSweep() : Walls([](double,double) { return false; }) {}
    mutable Eigen::Vector3d from, to;
    VoxelStatus getOccupiedOnlyCylinderPathStatus(const Eigen::Vector3d& a,
        const Eigen::Vector3d& b, double, double) const override {
      from=a; to=b; return VoxelStatus::kFree;
    }
  } map;
  auto bot=robot();
  bot.physical_center_offset=Eigen::Vector3d(-.16,0,-.3);
  EXPECT_TRUE(mgg::turnTransitionClear(map,bot,StateVec(0,0,.5,0),StateVec(0,0,.5,M_PI)));
  EXPECT_NEAR(map.from.x(),-.16,1e-9); EXPECT_NEAR(map.to.x(),.16,1e-9);
  EXPECT_NEAR(map.from.z(),.5,1e-9); // physical mask Z cannot shrink the collision band
}

TEST(PathTurnCheck, SearchRequestsYawIndependentEnvelope) {
  GraphManager graph;
  bool unknown=false;
  PathTurnCheck check(graph,robot(),[&](const StateVec& s) {
    unknown=!std::isfinite(s[3]); return true;
  });
  EXPECT_TRUE(check.sharpTurnAllowedAt({0,0,0})); EXPECT_TRUE(unknown);
}

TEST(TurnClear, NeedsTheCircleThroughTheRobotsCorners) {
  // The robot is 0.8 by 0.6: its corners reach 0.5 m from its centre.
  // Walls from |y| = 0.4 leave room to drive (0.3 m each side) but not to
  // turn; walls from |y| = 0.6 leave both.
  const Walls narrow([](double, double y) { return std::abs(y) > 0.4; });
  const Walls wide([](double, double y) { return std::abs(y) > 0.6; });
  const StateVec centre(0.1, 0.0, 0.5, 0.0);
  EXPECT_FALSE(mgg::turnClear(narrow, robot(), centre));
  EXPECT_TRUE(mgg::turnClear(wide, robot(), centre));
  // Only the body's height counts: riding above the walls clears them.
  EXPECT_TRUE(mgg::turnClear(narrow, robot(), StateVec(0.1, 0.0, 2.5, 0.0)));
}

TEST(ViewpointClear, AGroundRobotsPathEndsOnlyWhereItCanTurn) {
  // Run 5: path ends 0.49 to 0.64 m from a wall were clear for a Bunker,
  // whose corners reach 0.643 m, and it was boxed in on arriving there. A
  // wall's face at y = 0.6.
  const Walls wall([](double, double y) { return y > 0.65; });
  RobotParams bunker;
  bunker.type = mgg::RobotType::kGroundRobot;
  bunker.size = Eigen::Vector3d(1.023, 0.778, 0.4);
  mgg::PlanningParams planning;
  planning.viewpoint_clearance_margin = 0.0;
  // Walls answers no ground: the observed-space part is tested on its own.
  planning.min_observed_ground_fraction = 0.0;
  // 0.55 m from the wall: no room to turn, so not a path end.
  const StateVec at_055(0.1, 0.05, 0.5, 0.0);
  EXPECT_FALSE(mgg::turnClear(wall, bunker, at_055));
  EXPECT_FALSE(mgg::viewpointClear(wall, bunker, planning, at_055));
  // 0.67 m: room to turn, but not the arrival slack past it.
  const StateVec at_067(0.1, -0.07, 0.5, 0.0);
  EXPECT_TRUE(mgg::turnClear(wall, bunker, at_067));
  EXPECT_FALSE(mgg::viewpointClear(wall, bunker, planning, at_067));
  // 0.70 m: both; and the margin is on top of them.
  const StateVec at_070(0.1, -0.1, 0.5, 0.0);
  EXPECT_TRUE(mgg::viewpointClear(wall, bunker, planning, at_070));
  planning.viewpoint_clearance_margin = 0.1;
  EXPECT_FALSE(mgg::viewpointClear(wall, bunker, planning, at_070));
  // No clear path end fails turnClear.
  planning.viewpoint_clearance_margin = 0.0;
  for (double y = -0.5; y <= 0.5; y += 0.01) {
    const StateVec end(0.1, y, 0.5, 0.0);
    if (mgg::viewpointClear(wall, bunker, planning, end)) {
      EXPECT_TRUE(mgg::turnClear(wall, bunker, end)) << "y " << y;
    }
  }
  // A negative margin never takes the radius below the turning radius
  // (review r0, M-2): 0.55 m is still not clear, 0.67 m is.
  planning.viewpoint_clearance_margin = -0.3;
  EXPECT_FALSE(mgg::viewpointClear(wall, bunker, planning, at_055));
  EXPECT_TRUE(mgg::viewpointClear(wall, bunker, planning, at_067));
  planning.viewpoint_clearance_margin = 0.0;
  // The aerial margin is not a ground robot's.
  planning.aerial_viewpoint_clearance_margin = 5.0;
  EXPECT_TRUE(mgg::viewpointClear(wall, bunker, planning, at_070));
}

TEST(ViewpointClear, ADronesPathEndsItsRadiusAndTheAerialMarginFromWalls) {
  // Drone smoke test (drone scout Task 15): path ends kept only the
  // inscribed radius plus 0.1 m clear, and the drone arrived 0.7 m from the
  // wall. A drone needs its circumscribed radius, 0.354 m for the 0.5 m
  // square, plus aerial_viewpoint_clearance_margin (0.65 m): ends at least
  // 1.0 m from an occupied cell. A wall's face at y = 0.6.
  const Walls wall([](double, double y) { return y > 0.65; });
  RobotParams drone;
  drone.type = mgg::RobotType::kAerialRobot;
  drone.size = Eigen::Vector3d(0.5, 0.5, 0.25);
  mgg::PlanningParams planning;
  const StateVec at_070(0.1, -0.1, 0.5, 0.0);
  const StateVec at_095(0.1, -0.35, 0.5, 0.0);
  const StateVec at_105(0.1, -0.45, 0.5, 0.0);
  EXPECT_FALSE(mgg::viewpointClear(wall, drone, planning, at_070));
  EXPECT_FALSE(mgg::viewpointClear(wall, drone, planning, at_095));
  EXPECT_TRUE(mgg::viewpointClear(wall, drone, planning, at_105));
  // The ground robots' margin does not apply to it.
  planning.viewpoint_clearance_margin = 1.0;
  EXPECT_TRUE(mgg::viewpointClear(wall, drone, planning, at_105));
  // The aerial margin is configurable: 0.25 m admits 0.7 m.
  planning.aerial_viewpoint_clearance_margin = 0.25;
  EXPECT_TRUE(mgg::viewpointClear(wall, drone, planning, at_070));
  // A negative one never takes the drone's own radius in: 0.40 m from the
  // wall is clear, 0.30 m is not.
  planning.aerial_viewpoint_clearance_margin = -1.0;
  EXPECT_TRUE(mgg::viewpointClear(wall, drone, planning,
                                  StateVec(0.1, 0.2, 0.5, 0.0)));
  EXPECT_FALSE(mgg::viewpointClear(wall, drone, planning,
                                   StateVec(0.1, 0.3, 0.5, 0.0)));
}

TEST(FindTurnCompliantRoutes, StopsAtItsBound) {
  GraphManager graph;
  const auto path = rampPath(line({-1.2, 0.0}, {0.4, 0.0}, 6), 0.0);
  graph.addVertex(path.front());
  for (std::size_t i = 1; i < path.size(); ++i) {
    graph.addVertex(path[i]);
    graph.addEdge(path[i], path[i - 1], 0.4);
  }
  const mgg::SharpTurnAllowedFn anywhere = [](const Vertex&) { return true; };
  const auto all = mgg::findTurnCompliantRoutes(graph, 0.0, 0.8, {5}, anywhere,
                                                100);
  ASSERT_EQ(all.to.count(5), 1u);
  EXPECT_EQ(all.to.at(5).path.size(), 6u);
  EXPECT_NEAR(all.to.at(5).along.back(), 2.0, 1e-9);
  EXPECT_FALSE(all.capped);
  const auto bounded =
      mgg::findTurnCompliantRoutes(graph, 0.0, 0.8, {5}, anywhere, 3);
  EXPECT_TRUE(bounded.capped);
  EXPECT_EQ(bounded.states_expanded, 3);
  EXPECT_EQ(bounded.to.count(5), 0u);
}

TEST(PathTurnCheck, ArrivalTurningWhereItMayNotLeavesTheSearchLooking) {
  // Review r1, P1: flat ground, a 0.8 m window, root yaw 0. The short way
  // R-A-F turns 90 degrees at A, where sharp turns are forbidden, but its
  // last edge is 0.4 m, so that turn is settled only on arrival at F. The
  // arrival must be refused and R-B-C-F found.
  GraphManager graph;
  const auto add = [&graph](int id, double x, double y) {
    auto* v = new Vertex(id, StateVec(x, y, 0.5, 0.0));
    graph.addVertex(v);
    return v;
  };
  Vertex* r = add(0, -2.0, 0.0);
  Vertex* a = add(1, 0.0, 0.0);
  Vertex* f = add(2, 0.0, 0.4);
  Vertex* b = add(3, -2.0, 2.0);
  Vertex* c = add(4, 0.0, 2.0);
  const auto link = [&graph](Vertex* u, Vertex* v) {
    graph.addEdge(u, v, 5 * (u->state - v->state).head<3>().norm());
  };
  link(r, a);
  link(a, f);
  link(r, b);
  link(b, c);
  link(c, f);
  f->vol_gain.gain = 100.0;

  const mgg::SharpTurnAllowedFn not_at_a = [a](const Vertex& v) {
    return v.id != a->id;
  };
  const auto routes =
      mgg::findTurnCompliantRoutes(graph, 0.0, 0.8, {f->id}, not_at_a, 100);
  ASSERT_EQ(routes.to.count(f->id), 1u);
  EXPECT_EQ(routes.to.at(f->id).path,
            (std::vector<Vertex*>{r, b, c, f}));
  EXPECT_NEAR(routes.to.at(f->id).along.back(), 28.0, 1e-9);
  EXPECT_EQ(routes.arrivals_refused, 1);
  EXPECT_FALSE(routes.capped);
}

// Review r0, I-2: the turn-compliant search walked edge_map_ and ignored
// the edges a graph closes to its searches (a no-go zone,
// GraphManager::setEdgeBlocked). The shortest route R-A-F turns sharply at
// A, where it may not; the long way R-B-C-F crosses a zone on B-C. With the
// zone there is no route; without it, the long way.
TEST(PathTurns, TheTurnCompliantSearchLeavesOutBlockedEdges) {
  GraphManager graph;
  const auto add = [&graph](int id, double x, double y) {
    auto* v = new Vertex(id, StateVec(x, y, 0.5, 0.0));
    graph.addVertex(v);
    return v;
  };
  Vertex* r = add(0, -2.0, 0.0);
  Vertex* a = add(1, 0.0, 0.0);
  Vertex* f = add(2, 0.0, 0.4);
  Vertex* b = add(3, -2.0, 2.0);
  Vertex* c = add(4, 0.0, 2.0);
  const auto link = [&graph](Vertex* u, Vertex* v) {
    graph.addEdge(u, v, (u->state - v->state).head<3>().norm());
  };
  link(r, a);
  link(a, f);
  link(r, b);
  link(b, c);
  link(c, f);
  const mgg::SharpTurnAllowedFn not_at_a = [a](const Vertex& v) {
    return v.id != a->id;
  };
  const Eigen::Vector2d zone(-1.0, 2.0);
  graph.setEdgeBlocked([&zone](const Vertex& u, const Vertex& v) {
    const Eigen::Vector2d p = u.state.head<2>(), d = v.state.head<2>() - p;
    const double t = std::clamp((zone - p).dot(d) / d.squaredNorm(), 0.0, 1.0);
    return (zone - (p + t * d)).norm() < 0.5;
  });
  const auto blocked =
      mgg::findTurnCompliantRoutes(graph, 0.0, 0.8, {f->id}, not_at_a, 100);
  EXPECT_EQ(blocked.to.count(f->id), 0u);
  graph.setEdgeBlocked(nullptr);
  const auto open =
      mgg::findTurnCompliantRoutes(graph, 0.0, 0.8, {f->id}, not_at_a, 100);
  ASSERT_EQ(open.to.count(f->id), 1u);
  EXPECT_EQ(open.to.at(f->id).path, (std::vector<Vertex*>{r, b, c, f}));
}

}  // namespace
