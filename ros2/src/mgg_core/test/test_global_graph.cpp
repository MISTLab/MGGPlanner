#include <chrono>
#include "mgg_core/planning_cancellation.h"
// Tests for the global roadmap: path ingestion (Rrg::addRefPathToGraph),
// frontier ingestion (Rrg::addFrontiers), the global frontier search
// (Rrg::runGlobalPlanner's ranking), the timed expansion into observed space
// (Rrg::expandGlobalGraphTimerCallback) and the odometry ingestion of
// Rrg::timerCallback. The ROS 1 versions ran only inside a full planning
// cycle or a live timer.

#include <algorithm>
#include <cmath>
#include <chrono>
#include <thread>
#include <functional>
#include <map>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "mgg_core/global_graph.h"
#include "mgg_core/no_go_zones.h"
#include "mgg_core/path_turns.h"
#include "mgg_core/planning_cancellation.h"
#include "terrain_fixture.h"

namespace {

using mgg::ExpandContext;
using mgg::GainCounts;
using mgg::GraphManager;
using mgg::MapInterface;
using mgg::PlanningParams;
using mgg::RobotParams;
using mgg::RobotType;
using mgg::SensorModel;
using mgg::ShortestPathsReport;
using mgg::StateVec;
using mgg::TrajectoryKeyframe;
using mgg::Vertex;
using mgg::VertexType;
using mgg::VoxelStatus;

/// Open space, with an optional half-space y >= blocked_y that is occupied,
/// or unknown when `unknown_instead` is set.
class OpenSpace : public MapInterface {
 public:
  explicit OpenSpace(double blocked_y = 1e9, bool unknown_instead = false)
      : blocked_y_(blocked_y), unknown_instead_(unknown_instead) {}

  double getResolution() const override { return 0.2; }
  bool getStatus() const override { return true; }
  VoxelStatus getVoxelStatus(const Eigen::Vector3d& p) const override {
    if (p.y() < blocked_y_) return VoxelStatus::kFree;
    return unknown_instead_ ? VoxelStatus::kUnknown : VoxelStatus::kOccupied;
  }
  VoxelStatus getRayStatus(const Eigen::Vector3d& a, const Eigen::Vector3d& b,
                           bool s) const override {
    Eigen::Vector3d ignored;
    return getRayStatus(a, b, s, ignored);
  }
  VoxelStatus getRayStatus(const Eigen::Vector3d& a, const Eigen::Vector3d& b,
                           bool stop_at_unknown,
                           Eigen::Vector3d& end_voxel) const override {
    const double len = (b - a).norm();
    Eigen::Vector3d dir = Eigen::Vector3d::Zero();
    if (len > 1e-12) dir = (b - a) / len;
    for (double d = 0.0; d <= len + 1e-9; d += 0.1) {
      const Eigen::Vector3d p = a + std::min(d, len) * dir;
      const VoxelStatus status = getVoxelStatus(p);
      if (status == VoxelStatus::kOccupied ||
          (status == VoxelStatus::kUnknown && stop_at_unknown)) {
        end_voxel = p;
        return status;
      }
    }
    end_voxel = b;
    return VoxelStatus::kFree;
  }
  VoxelStatus getBoxStatus(const Eigen::Vector3d& c, const Eigen::Vector3d&,
                           bool s) const override {
    const VoxelStatus status = getVoxelStatus(c);
    return status == VoxelStatus::kUnknown && !s ? VoxelStatus::kFree : status;
  }
  VoxelStatus getPathStatus(const Eigen::Vector3d& a, const Eigen::Vector3d& b,
                            const Eigen::Vector3d&, bool s) const override {
    return getRayStatus(a, b, s);
  }
  void getScanStatus(const Eigen::Vector3d&,
                     const std::vector<Eigen::Vector3d>&, GainCounts&,
                     std::vector<std::pair<Eigen::Vector3d, VoxelStatus>>&,
                     const SensorModel&) override {}
  void getScanStatusIterative(
      const Eigen::Vector3d&, const std::vector<Eigen::Vector3d>&, GainCounts&,
      std::vector<std::pair<Eigen::Vector3d, VoxelStatus>>&,
      const SensorModel&) override {}
  bool augmentFreeBox(const Eigen::Vector3d&,
                      const Eigen::Vector3d&) override { return true; }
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
  double blocked_y_;
  bool unknown_instead_;
};

/// A thin wall: the slab y in [wall_y0, wall_y1] is occupied.
class SlabSpace : public OpenSpace {
 public:
  SlabSpace(double wall_y0, double wall_y1) : y0_(wall_y0), y1_(wall_y1) {}
  VoxelStatus getVoxelStatus(const Eigen::Vector3d& p) const override {
    return p.y() >= y0_ && p.y() <= y1_ ? VoxelStatus::kOccupied
                                        : VoxelStatus::kFree;
  }

 private:
  double y0_;
  double y1_;
};

/// A column: the square |x - x0|, |y - y0| < half_width is occupied.
class ColumnSpace : public OpenSpace {
 public:
  ColumnSpace(double x0, double y0, double half_width)
      : x0_(x0), y0_(y0), half_width_(half_width) {}
  VoxelStatus getVoxelStatus(const Eigen::Vector3d& p) const override {
    return std::abs(p.x() - x0_) < half_width_ &&
                   std::abs(p.y() - y0_) < half_width_
               ? VoxelStatus::kOccupied
               : VoxelStatus::kFree;
  }

 private:
  double x0_;
  double y0_;
  double half_width_;
};

/// An aerial robot keeps ground projection out of most roadmap tests.
/// Tests of ground-only departure allowances override the type explicitly.
struct Roadmap {
  explicit Roadmap(double blocked_y = 1e9, bool unknown_instead = false)
      : map(blocked_y, unknown_instead) {
    robot.type = RobotType::kAerialRobot;
    robot.size = Eigen::Vector3d(0.4, 0.4, 0.4);
    robot.size_extension.setZero();
    robot.size_extension_min.setZero();
    robot.safety_extension.setZero();
    planning.rr_mode = mgg::RRModeType::kGraph;
    planning.edge_length_min = 0.1;
    planning.edge_length_max = 2.0;
    planning.edge_overshoot = 0.0;
    planning.nearest_range = 1.1;
    planning.nearest_range_min = 0.1;
    planning.nearest_range_max = 100.0;
    planning.nearest_range_z = 100.0;
    ctx.map = &map;
    ctx.planning = &planning;
    ctx.robot = &robot;
    ctx.robot_id = 0;
    ctx.robot_box_size = robot.getPlanningSize();
    global.addVertex(new Vertex(0, StateVec(0.0, 0.0, 0.0, 0.0)));
  }

  Vertex* add(GraphManager& graph, const StateVec& state, Vertex* parent,
              VertexType type = VertexType::kUnvisited) {
    auto* vertex = new Vertex(graph.generateVertexID(), state);
    vertex->type = type;
    vertex->vol_gain.is_frontier = type == VertexType::kFrontier;
    graph.addVertex(vertex);
    if (parent != nullptr) {
      graph.addEdge(vertex, parent,
                    (vertex->state.head<3>() - parent->state.head<3>()).norm());
    }
    return vertex;
  }

  static std::vector<StateVec> line(double x0, double x1, double step) {
    std::vector<StateVec> path;
    for (double x = x0; x <= x1 + 1e-9; x += step) {
      path.emplace_back(x, 0.0, 0.0, 0.0);
    }
    return path;
  }

  double distanceFromRoot(int id) {
    ShortestPathsReport rep;
    if (!global.findShortestPaths(rep)) return -1.0;
    return global.getShortestDistance(id, rep);
  }

  Vertex* nearest(const Eigen::Vector3d& p) {
    const StateVec state(p.x(), p.y(), p.z(), 0.0);
    Vertex* vertex = nullptr;
    return global.getNearestVertexInRange(&state, 1e-6, &vertex) ? vertex
                                                                 : nullptr;
  }

  OpenSpace map;
  RobotParams robot;
  PlanningParams planning;
  ExpandContext ctx;
  GraphManager global;
};

TEST(AddRefPathToGraph, PathVerticesJoinTheGlobalGraphWithEdgesAlongIt) {
  Roadmap fixture;
  std::vector<Vertex*> path_vertices;
  ASSERT_TRUE(mgg::addRefPathToGraph(fixture.global,
                                     Roadmap::line(0.0, 3.0, 0.5), fixture.ctx,
                                     1.0, &path_vertices));
  // The first pose sits on the root, so the root stands for it; the six
  // remaining poses at half-metre steps are resampled to one per metre.
  ASSERT_EQ(path_vertices.size(), 4u);
  EXPECT_EQ(path_vertices.front()->id, 0);
  EXPECT_EQ(fixture.global.getNumVertices(), 4);
  EXPECT_EQ(fixture.global.getNumEdges(), 3);
  for (int i = 1; i <= 3; ++i) {
    ASSERT_NE(fixture.nearest(Eigen::Vector3d(i, 0.0, 0.0)), nullptr);
  }
  // Routable end to end over the new chain.
  EXPECT_NEAR(fixture.distanceFromRoot(path_vertices.back()->id), 3.0, 1e-9);
  EXPECT_EQ(path_vertices.back()->parent, path_vertices[2]);
}

TEST(AddRefPathToGraph, LongSegmentsAreDensifiedAtTheSpacing) {
  Roadmap fixture;
  ASSERT_TRUE(mgg::addRefPathToGraph(
      fixture.global,
      {StateVec(0.0, 0.0, 0.0, 0.0), StateVec(3.0, 0.0, 0.0, 0.0)},
      fixture.ctx, 1.0));
  // One chain vertex at 3 m, plus two intermediate vertices at 1 m and 2 m.
  EXPECT_EQ(fixture.global.getNumVertices(), 4);
  EXPECT_NE(fixture.nearest(Eigen::Vector3d(1.0, 0.0, 0.0)), nullptr);
  EXPECT_NE(fixture.nearest(Eigen::Vector3d(2.0, 0.0, 0.0)), nullptr);
  const int edges = fixture.global.getNumEdges();
  // The intermediate vertices are reused on a repeat as well.
  ASSERT_TRUE(mgg::addRefPathToGraph(
      fixture.global,
      {StateVec(0.0, 0.0, 0.0, 0.0), StateVec(3.0, 0.0, 0.0, 0.0)},
      fixture.ctx, 1.0));
  EXPECT_EQ(fixture.global.getNumVertices(), 4);
  EXPECT_EQ(fixture.global.getNumEdges(), edges);
}

TEST(AddRefPathToGraph, NeighbourEdgesOnlyThroughKnownFreeSpace) {
  const auto run = [](Roadmap& fixture) {
    Vertex* root = fixture.global.getVertex(0);
    fixture.add(fixture.global, StateVec(1.0, 0.6, 0.0, 0.0), root);
    EXPECT_TRUE(mgg::addRefPathToGraph(fixture.global,
                                       Roadmap::line(0.0, 2.0, 1.0),
                                       fixture.ctx, 1.0));
    return fixture.global.getNumEdges();
  };
  // root-side, root-(1,0), (1,0)-(2,0), and the extra edge (1,0)-side.
  Roadmap open;
  EXPECT_EQ(run(open), 4);
  // The side vertex is behind an obstacle: no extra edge.
  Roadmap walled(0.3);
  EXPECT_EQ(run(walled), 3);
  // Unobserved space blocks a roadmap edge, unlike a lattice edge.
  Roadmap unmapped(0.3, /*unknown_instead=*/true);
  EXPECT_EQ(run(unmapped), 3);
}

TEST(AddRefPathToGraph, FirstPoseAwayFromTheGraphIsLinkedOrRefused) {
  // Within the blind radius: a plain edge to the nearest vertex.
  Roadmap near;
  std::vector<Vertex*> vertices;
  ASSERT_TRUE(mgg::addRefPathToGraph(
      near.global,
      {StateVec(0.4, 0.0, 0.0, 0.0), StateVec(1.4, 0.0, 0.0, 0.0)}, near.ctx,
      1.0, &vertices));
  ASSERT_EQ(vertices.size(), 2u);
  EXPECT_EQ(vertices.front()->parent, near.global.getVertex(0));
  EXPECT_NEAR(vertices.front()->state.x(), 0.4, 1e-9);

  // Beyond it: a checked expandGraph link, which the map can refuse.
  Roadmap far;
  ASSERT_TRUE(mgg::addRefPathToGraph(
      far.global,
      {StateVec(0.0, 1.5, 0.0, 0.0), StateVec(0.0, 2.5, 0.0, 0.0)}, far.ctx,
      1.0));
  EXPECT_EQ(far.global.getNumVertices(), 3);
  Roadmap blocked(1.0);
  EXPECT_FALSE(mgg::addRefPathToGraph(
      blocked.global,
      {StateVec(0.0, 1.5, 0.0, 0.0), StateVec(0.0, 2.5, 0.0, 0.0)},
      blocked.ctx, 1.0));
  EXPECT_EQ(blocked.global.getNumVertices(), 1);

  Roadmap empty;
  EXPECT_FALSE(mgg::addRefPathToGraph(empty.global, std::vector<StateVec>{},
                                      empty.ctx, 1.0));
}

TEST(AddRefPathToGraph, RepeatedPathReusesItsOwnVertices) {
  Roadmap fixture;
  const std::vector<StateVec> path = Roadmap::line(0.0, 3.0, 1.0);
  ASSERT_TRUE(mgg::addRefPathToGraph(fixture.global, path, fixture.ctx, 1.0));
  const int vertices = fixture.global.getNumVertices();
  const int edges = fixture.global.getNumEdges();
  // A replan from the same place repeats the same lattice; the roadmap must
  // not grow by one copy of it per cycle.
  std::vector<Vertex*> again;
  ASSERT_TRUE(mgg::addRefPathToGraph(fixture.global, path, fixture.ctx, 1.0,
                                     &again));
  EXPECT_EQ(fixture.global.getNumVertices(), vertices);
  EXPECT_EQ(fixture.global.getNumEdges(), edges);
  ASSERT_EQ(again.size(), 4u);
  EXPECT_EQ(again.back(), fixture.nearest(Eigen::Vector3d(3.0, 0.0, 0.0)));
  // Another robot's vertex on the same spot is not reused: its placement
  // carries the inter-robot transform error.
  fixture.nearest(Eigen::Vector3d(2.0, 0.0, 0.0))->robot_id = 3;
  ASSERT_TRUE(mgg::addRefPathToGraph(fixture.global, path, fixture.ctx, 1.0));
  EXPECT_EQ(fixture.global.getNumVertices(), vertices + 1);
}

TEST(AddRefPathToGraph, LinkSkipsANearerVertexBehindAThinWall) {
  Roadmap fixture;
  SlabSpace wall(0.25, 0.35);
  fixture.ctx.map = &wall;
  Vertex* root = fixture.global.getVertex(0);
  root->state = StateVec(0.0, -0.2, 0.0, 0.0);
  fixture.global.updateVertexState(0, root->state);
  // Nearer to the path start than the root, but across the wall from it.
  Vertex* behind = fixture.add(fixture.global, StateVec(0.0, 0.45, 0.0, 0.0),
                               nullptr);
  std::vector<Vertex*> vertices;
  ASSERT_TRUE(mgg::addRefPathToGraph(
      fixture.global,
      {StateVec(0.0, 0.2, 0.0, 0.0), StateVec(1.0, 0.2, 0.0, 0.0)},
      fixture.ctx, 1.0, &vertices));
  ASSERT_EQ(vertices.size(), 2u);
  EXPECT_EQ(vertices.front()->parent, root);
  EXPECT_FALSE(fixture.global.graph_->edgeExists(vertices.front()->id,
                                                  behind->id));
}

TEST(AddRefPathToGraph, StartThatCannotBeLinkedLinksAtTheFirstReachablePose) {
  // The planner's start is where the robot stood: pinned against a wall or
  // tilted on a ramp crest, its body box overlaps mapped geometry and no link
  // to the graph's tip is free (robot_2 and robot_1 on the SubT finals,
  // 2026-09-23). The path's later poses are free, so the path joins there.
  Roadmap fixture;
  ColumnSpace column(1.3, 0.0, 0.1);
  fixture.ctx.map = &column;
  Vertex* tip = fixture.add(fixture.global, StateVec(1.0, 0.0, 0.0, 0.0),
                            fixture.global.getVertex(0));
  const std::vector<StateVec> path = {StateVec(1.3, 0.0, 0.0, 0.0),
                                      StateVec(1.3, 0.8, 0.0, 0.0),
                                      StateVec(1.3, 1.6, 0.0, 0.0)};
  std::vector<Vertex*> vertices;
  ASSERT_TRUE(mgg::addRefPathToGraph(fixture.global, path, fixture.ctx, 0.5,
                                     &vertices));
  // The unlinked start stays out; the rest is a chain off the tip.
  EXPECT_EQ(fixture.nearest(Eigen::Vector3d(1.3, 0.0, 0.0)), nullptr);
  ASSERT_EQ(vertices.size(), 2u);
  EXPECT_EQ(vertices.front(), fixture.nearest(Eigen::Vector3d(1.3, 0.8, 0.0)));
  EXPECT_EQ(vertices.front()->parent, tip);
  EXPECT_EQ(vertices.back(), fixture.nearest(Eigen::Vector3d(1.3, 1.6, 0.0)));
  EXPECT_EQ(fixture.global.getNumVertices(), 4);
  EXPECT_GT(fixture.distanceFromRoot(vertices.back()->id), 0.0);

  // The next start, free and 1.5 m from the tip, links as well.
  ASSERT_TRUE(mgg::addRefPathToGraph(
      fixture.global,
      {StateVec(1.0, -1.5, 0.0, 0.0), StateVec(1.0, -2.5, 0.0, 0.0)},
      fixture.ctx, 1.0));
  EXPECT_EQ(fixture.global.getNumVertices(), 6);

  // Joined at a lattice vertex, that vertex keeps its frontier mark.
  GraphManager local;
  local.addVertex(new Vertex(0, StateVec(1.3, 0.0, 0.0, 0.0)));
  Vertex* leaf = fixture.add(local, StateVec(2.0, 0.8, 0.0, 0.0),
                             local.getVertex(0), VertexType::kFrontier);
  leaf->vol_gain.gain = 7.0;
  std::vector<Vertex*> added;
  ASSERT_TRUE(mgg::addRefPathToGraph(
      fixture.global, std::vector<Vertex*>{local.getVertex(0), leaf},
      fixture.ctx, 1.0, &added));
  ASSERT_EQ(added.size(), 1u);
  EXPECT_EQ(added.front()->type, VertexType::kFrontier);
  EXPECT_DOUBLE_EQ(added.front()->vol_gain.gain, 7.0);
}

TEST(AddRefPathToGraph, StartRaisedOnARampCrestLinksWhereThePathLevelsOut) {
  // bistro.yaml's bounds on a link's height change: away from home (graph
  // distance over nearest_range_max) a link may not climb more than
  // nearest_range_z. A start raised on a ramp crest, 0.3 m above the graph's
  // tip, does not link (robot_2 at 16:14:03 on the SubT finals); the path's
  // next pose, level with the tip again, does.
  Roadmap fixture;
  fixture.planning.nearest_range_z = 0.15;
  fixture.planning.nearest_range_max = 1.0;
  Vertex* tip = fixture.add(fixture.global, StateVec(1.0, 0.0, 0.0, 0.0),
                            fixture.global.getVertex(0));
  tip->distance = 5.0;
  const std::vector<StateVec> path = {StateVec(1.8, 0.0, 0.3, 0.0),
                                      StateVec(1.8, 0.7, 0.1, 0.0),
                                      StateVec(1.8, 1.5, 0.1, 0.0)};
  std::vector<Vertex*> vertices;
  ASSERT_TRUE(mgg::addRefPathToGraph(fixture.global, path, fixture.ctx, 0.5,
                                     &vertices));
  EXPECT_EQ(fixture.nearest(Eigen::Vector3d(1.8, 0.0, 0.3)), nullptr);
  ASSERT_EQ(vertices.size(), 2u);
  EXPECT_EQ(vertices.front()->parent, tip);
  EXPECT_EQ(fixture.global.getNumVertices(), 4);
}

TEST(AddRefPathToGraph, LinkablePoseIsFoundBeforeSpacingDropsIt) {
  // The ramp crest again, with the path's only linkable pose closer than
  // the spacing to the start: the start fails the height rule and the last
  // pose is beyond reach, so the middle one must be tried (review r0, P1).
  Roadmap fixture;
  fixture.planning.nearest_range_z = 0.15;
  fixture.planning.nearest_range_max = 1.0;
  Vertex* tip = fixture.add(fixture.global, StateVec(1.0, 0.0, 0.0, 0.0),
                            fixture.global.getVertex(0));
  tip->distance = 5.0;
  const std::vector<StateVec> path = {StateVec(1.8, 0.0, 0.3, 0.0),
                                      StateVec(1.8, 0.7, 0.1, 0.0),
                                      StateVec(3.0, 0.0, 0.3, 0.0)};
  std::vector<Vertex*> vertices;
  ASSERT_TRUE(mgg::addRefPathToGraph(fixture.global, path, fixture.ctx, 1.0,
                                     &vertices));
  ASSERT_EQ(vertices.size(), 2u);
  EXPECT_EQ(vertices.front(), fixture.nearest(Eigen::Vector3d(1.8, 0.7, 0.1)));
  EXPECT_EQ(vertices.front()->parent, tip);
  EXPECT_EQ(vertices.back(), fixture.nearest(Eigen::Vector3d(3.0, 0.0, 0.3)));
  EXPECT_EQ(fixture.nearest(Eigen::Vector3d(1.8, 0.0, 0.3)), nullptr);
  EXPECT_EQ(fixture.global.getNumVertices(), 4);
}

TEST(AddRefPathToGraph, PathOutOfReachIsRefusedUntilItComesBackWithinReach) {
  Roadmap fixture;
  fixture.add(fixture.global, StateVec(1.0, 0.0, 0.0, 0.0),
              fixture.global.getVertex(0));
  // Every pose is farther from the graph than one edge. A link clipped short
  // of the start would leave the chain's first edge, from the clipped vertex
  // to the next pose, unchecked; nothing is added instead.
  EXPECT_FALSE(mgg::addRefPathToGraph(fixture.global,
                                      Roadmap::line(10.0, 12.0, 1.0),
                                      fixture.ctx, 1.0));
  EXPECT_EQ(fixture.global.getNumVertices(), 2);

  // A path that returns within reach joins where it arrives.
  std::vector<Vertex*> vertices;
  ASSERT_TRUE(mgg::addRefPathToGraph(
      fixture.global,
      {StateVec(10.0, 0.0, 0.0, 0.0), StateVec(6.0, 0.0, 0.0, 0.0),
       StateVec(2.5, 0.0, 0.0, 0.0)},
      fixture.ctx, 1.0, &vertices));
  ASSERT_EQ(vertices.size(), 1u);
  EXPECT_EQ(vertices.front(), fixture.nearest(Eigen::Vector3d(2.5, 0.0, 0.0)));
  EXPECT_EQ(fixture.nearest(Eigen::Vector3d(6.0, 0.0, 0.0)), nullptr);
  EXPECT_EQ(fixture.global.getNumVertices(), 3);
}

TEST(AddRefPathToGraph, VertexOverloadCarriesTypeAndStopsAtHangingVertices) {
  Roadmap fixture;
  GraphManager local;
  local.addVertex(new Vertex(0, StateVec(0.0, 0.0, 0.0, 0.0)));
  Vertex* middle = fixture.add(local, StateVec(1.0, 0.0, 0.0, 0.0),
                               local.getVertex(0));
  Vertex* leaf = fixture.add(local, StateVec(2.0, 0.0, 0.0, 0.0), middle,
                             VertexType::kFrontier);
  leaf->vol_gain.gain = 42.0;
  Vertex* hanging = fixture.add(local, StateVec(3.0, 0.0, 0.0, 0.0), leaf);
  hanging->is_hanging = true;
  std::vector<Vertex*> added;
  ASSERT_TRUE(mgg::addRefPathToGraph(
      fixture.global, {local.getVertex(0), middle, leaf, hanging},
      fixture.ctx, 1.0, &added));
  ASSERT_EQ(added.size(), 3u);
  EXPECT_EQ(added[1]->type, VertexType::kUnvisited);
  EXPECT_EQ(added[2]->type, VertexType::kFrontier);
  EXPECT_DOUBLE_EQ(added[2]->vol_gain.gain, 42.0);
  EXPECT_EQ(fixture.nearest(Eigen::Vector3d(3.0, 0.0, 0.0)), nullptr);
}

TEST(AddRefPathToGraph, AVertexRefusedGainNeitherMarksNorOverwrites) {
  // Task 16 review r1, m1: a lattice computed inside an exploration region
  // leaves the frontier at (2, 0), outside it, without gain. Carried
  // across, that gain would demote the roadmap's own frontier for good.
  for (const bool refused : {false, true}) {
    SCOPED_TRACE(refused ? "outside vertices refused" : "every vertex carries");
    Roadmap fixture;
    Vertex* frontier = fixture.add(fixture.global, StateVec(2.0, 0.0, 0.0, 0.0),
                                   fixture.add(fixture.global,
                                               StateVec(1.0, 0.0, 0.0, 0.0),
                                               fixture.global.getVertex(0)),
                                   VertexType::kFrontier);
    frontier->vol_gain.gain = 9.0;
    GraphManager local;
    local.addVertex(new Vertex(0, StateVec(0.0, 0.0, 0.0, 0.0)));
    Vertex* middle = fixture.add(local, StateVec(1.0, 0.0, 0.0, 0.0),
                                 local.getVertex(0));
    Vertex* seen = fixture.add(local, StateVec(2.0, 0.0, 0.0, 0.0), middle);
    Vertex* beyond = fixture.add(local, StateVec(3.0, 0.0, 0.0, 0.0), seen,
                                 VertexType::kFrontier);
    beyond->vol_gain.gain = 5.0;
    const mgg::UsableVertexFn inside =
        refused ? mgg::UsableVertexFn([](const Vertex& vertex) {
                    return vertex.state.x() < 1.5;
                  })
                : mgg::UsableVertexFn();
    std::vector<Vertex*> added;
    ASSERT_TRUE(mgg::addRefPathToGraph(
        fixture.global, {local.getVertex(0), middle, seen, beyond},
        fixture.ctx, 1.0, &added, inside));
    ASSERT_EQ(added.size(), 4u);
    EXPECT_EQ(added[2], frontier);
    EXPECT_EQ(frontier->type,
              refused ? VertexType::kFrontier : VertexType::kUnvisited);
    EXPECT_DOUBLE_EQ(frontier->vol_gain.gain, refused ? 9.0 : 0.0);
    // A new vertex refused its gain is left unmarked.
    EXPECT_EQ(added[3]->type,
              refused ? VertexType::kUnvisited : VertexType::kFrontier);
  }
}

TEST(ConnectStateToGraph, LinksTheCurrentStateAndWiresItsNeighbours) {
  Roadmap fixture;
  fixture.planning.nearest_range = 1.5;
  Vertex* root = fixture.global.getVertex(0);
  // Farther from the state than the root, so the root is the link, but
  // within nearest_range, so it gets the extra edge.
  Vertex* side = fixture.add(fixture.global, StateVec(1.2, 1.3, 0.0, 0.0), root);
  Vertex* linked = mgg::connectStateToGraph(
      fixture.global, StateVec(1.2, 0.0, 0.0, 0.0), fixture.ctx, 1.5, false);
  ASSERT_NE(linked, nullptr);
  EXPECT_EQ(linked->parent, root);
  // root-side, root-linked and the extra linked-side edge.
  EXPECT_EQ(fixture.global.getNumEdges(), 3);
  EXPECT_TRUE(fixture.global.graph_->edgeExists(linked->id, side->id));
  // On a vertex already: that vertex.
  EXPECT_EQ(mgg::connectStateToGraph(fixture.global,
                                     StateVec(1.2, 0.02, 0.0, 0.0),
                                     fixture.ctx, 1.5, false),
            linked);
}

TEST(ConnectStateToGraph, ExactAttachmentRoutesToGoalBesideExistingVertex) {
  Roadmap fixture;
  Vertex* root = fixture.global.getVertex(0);
  fixture.add(fixture.global, StateVec(1.2, 0.0, 0.0, 0.0), root);
  const StateVec goal(1.2, 0.02, 0.0, 0.0);
  Vertex* linked = mgg::connectStateToGraph(
      fixture.global, goal, fixture.ctx, 1.5, true);
  ASSERT_NE(linked, nullptr);
  ShortestPathsReport report;
  ASSERT_TRUE(fixture.global.findShortestPaths(0, report));
  std::vector<StateVec> path;
  fixture.global.getShortestPath(linked->id, report, true, path);
  ASSERT_GE(path.size(), 2u);
  EXPECT_DOUBLE_EQ(path.back().x(), goal.x());
  EXPECT_DOUBLE_EQ(path.back().y(), goal.y());
  EXPECT_DOUBLE_EQ(path.back().z(), goal.z());
}

TEST(ConnectStateToGraph, ExactAttachmentRejectsOccupiedShortLink) {
  Roadmap fixture(/*blocked_y=*/0.0);
  // A stale roadmap vertex is not proof that its vicinity remains clear.
  EXPECT_EQ(mgg::connectStateToGraph(
                fixture.global, StateVec(0.02, 0.0, 0.0, 0.0),
                fixture.ctx, 1.5, true),
            nullptr);
}

TEST(ConnectStateToGraph, ExactAttachmentRejectsClippedGoalExtension) {
  Roadmap fixture;
  EXPECT_EQ(mgg::connectStateToGraph(
                fixture.global, StateVec(4.0, 0.0, 0.0, 0.0),
                fixture.ctx, 1.5, true),
            nullptr);
}

/// A thin wall, the slab y in [wall_y0, wall_y1], whose sweep check honours
/// the box: a swept box is blocked when any part of it touches the slab.
class BoxSweptSlab : public SlabSpace {
 public:
  BoxSweptSlab(double wall_y0, double wall_y1)
      : SlabSpace(wall_y0, wall_y1), y0_(wall_y0), y1_(wall_y1) {}
  VoxelStatus getPathStatus(const Eigen::Vector3d& a, const Eigen::Vector3d& b,
                            const Eigen::Vector3d& box,
                            bool) const override {
    const double half = 0.5 * box.y();
    for (double t = 0.0; t <= 1.0 + 1e-9; t += 0.01) {
      const double y = a.y() + std::min(t, 1.0) * (b.y() - a.y());
      if (y + half >= y0_ && y - half <= y1_) return VoxelStatus::kOccupied;
    }
    return VoxelStatus::kFree;
  }

 private:
  double y0_;
  double y1_;
};

TEST(AerialDepartureGuidance, OccupiedRetreatRootCanRequestObservedEndpointWithoutStoringEdge) {
  Roadmap fixture;
  BoxSweptSlab wall(0.15, 0.55);
  fixture.ctx.map = &wall;
  Vertex* root = fixture.global.getVertex(0);
  root->state = StateVec(0.0, -0.5, 0.0, 0.0);
  fixture.global.updateVertexState(0, root->state);
  const StateVec current(0.0, 0.4, 0.0, 0.0);
  ASSERT_EQ(wall.getVoxelStatus(current.head<3>()), VoxelStatus::kOccupied);
  ASSERT_EQ(wall.getStrictBoxStatus(root->state.head<3>(), fixture.ctx.robot_box_size),
            VoxelStatus::kFree);
  const int vertices = fixture.global.getNumVertices();
  const int edges = fixture.global.getNumEdges();
  // Legacy strict linkage remains blocked; only EGO guidance can ask for
  // this observed endpoint. Neither query inserts an unverified edge.
  ASSERT_EQ(mgg::linkDeparture(fixture.global, current, fixture.ctx, 1.5).vertex, nullptr);
  const auto guidance = mgg::aerialDepartureGuidance(fixture.global, current, fixture.ctx, 1.5);
  EXPECT_EQ(guidance.vertex, root);
  EXPECT_TRUE(guidance.query_local);
  EXPECT_EQ(fixture.global.getNumVertices(), vertices);
  EXPECT_EQ(fixture.global.getNumEdges(), edges);
}

TEST(AerialDepartureGuidance, RefusesUnknownOccupiedDistantAndGroundEndpoints) {
  for (bool unknown : {false, true}) {
    Roadmap fixture(-0.1, unknown);
    EXPECT_EQ(mgg::aerialDepartureGuidance(fixture.global,
        StateVec(0, .3, 0, 0), fixture.ctx, 1.5).vertex, nullptr);
  }
  Roadmap fixture;
  EXPECT_EQ(mgg::aerialDepartureGuidance(fixture.global,
      StateVec(0, 0, 2, 0), fixture.ctx, 1.5).vertex, nullptr);
  fixture.global.getVertex(0)->robot_id = 2;
  fixture.global.disconnectNeighbourGraph(2);
  EXPECT_EQ(mgg::aerialDepartureGuidance(fixture.global,
      StateVec(0, .3, 0, 0), fixture.ctx, 1.5).vertex, nullptr);
  fixture.global.releaseNeighbourGraph(2);
  fixture.robot.type = RobotType::kGroundRobot;
  EXPECT_EQ(mgg::aerialDepartureGuidance(fixture.global,
      StateVec(0, .3, 0, 0), fixture.ctx, 1.5).vertex, nullptr);
}

TEST(LinkDeparture, AGroundRobotAgainstAWallDepartsToAVertexBehindIt) {
  // The robot stopped with its box touching a wall (robot_1 on the SubT
  // return, 2026-09-23). Where it stands is not in question; it departs
  // along a centre line to the free vertex behind it, and since the box was
  // not checked on that segment, the graph does not keep it.
  Roadmap fixture;
  BoxSweptSlab wall(0.25, 0.35);
  fixture.ctx.map = &wall;
  // This occupied-body departure allowance is ground-only; aerial roots
  // may excuse unknown air, never an occupied part of their body.
  fixture.robot.type = RobotType::kGroundRobot;
  mgg::GroundProjection ground(wall, fixture.planning);
  fixture.ctx.ground = &ground;
  Vertex* root = fixture.global.getVertex(0);
  root->state = StateVec(0.0, -0.9, 0.0, 0.0);
  fixture.global.updateVertexState(0, root->state);
  // The 0.4 m box at the robot reaches y = 0.3, into the wall.
  const StateVec robot(0.0, 0.1, 0.0, 0.0);
  ASSERT_EQ(wall.getPathStatus(root->state.head<3>(), robot.head<3>(),
                               fixture.ctx.robot_box_size, false),
            VoxelStatus::kOccupied);
  ASSERT_EQ(mgg::connectStateToGraph(fixture.global, robot, fixture.ctx, 1.5,
                                     false),
            nullptr);
  const mgg::DepartureLink link =
      mgg::linkDeparture(fixture.global, robot, fixture.ctx, 1.5);
  EXPECT_EQ(link.vertex, root);
  EXPECT_TRUE(link.query_local);
  EXPECT_EQ(fixture.global.getNumVertices(), 1);
  EXPECT_EQ(fixture.global.getNumEdges(), 0);
}

TEST(LinkDeparture, AGroundRobotAgainstAWallDoesNotDepartThroughIt) {
  Roadmap fixture;
  BoxSweptSlab wall(0.25, 0.35);
  fixture.ctx.map = &wall;
  // This occupied-body departure allowance is ground-only; aerial roots
  // may excuse unknown air, never an occupied part of their body.
  fixture.robot.type = RobotType::kGroundRobot;
  mgg::GroundProjection ground(wall, fixture.planning);
  fixture.ctx.ground = &ground;
  // The only vertex in reach is on the far side of the wall.
  Vertex* root = fixture.global.getVertex(0);
  root->state = StateVec(0.0, 0.6, 0.0, 0.0);
  fixture.global.updateVertexState(0, root->state);
  const StateVec robot(0.0, 0.1, 0.0, 0.0);
  EXPECT_EQ(mgg::linkDeparture(fixture.global, robot, fixture.ctx, 1.5).vertex,
            nullptr);

  // With a free vertex behind the robot as well, that one is the departure.
  Vertex* behind = fixture.add(fixture.global, StateVec(0.0, -0.9, 0.0, 0.0),
                               nullptr);
  const mgg::DepartureLink link =
      mgg::linkDeparture(fixture.global, robot, fixture.ctx, 1.5);
  EXPECT_EQ(link.vertex, behind);
  EXPECT_TRUE(link.query_local);
  EXPECT_EQ(fixture.global.getNumEdges(), 0);
}

TEST(LinkDeparture, ARobotMoreThanAnEdgeFromTheGraphIsNotLinkedShortOfIt) {
  // mgg-flown: driven or flown 5 m from a graph whose edges reach 2 m,
  // the robot's approximate link clipped its edge and returned a vertex
  // 3 m short of it, which Return Home routed from: the route started
  // where the robot was not, and the keyframe rebuild that would have
  // linked it never ran.
  Roadmap fixture;
  const mgg::DepartureLink link = mgg::linkDeparture(
      fixture.global, StateVec(5.0, 0.0, 0.0, 0.0), fixture.ctx, 1.5);
  EXPECT_EQ(link.vertex, nullptr);
  // Within an edge, it links where it stands, as before.
  const mgg::DepartureLink near = mgg::linkDeparture(
      fixture.global, StateVec(1.8, 0.0, 0.0, 0.0), fixture.ctx, 1.5);
  ASSERT_NE(near.vertex, nullptr);
  EXPECT_NEAR(near.vertex->state.x(), 1.8, 1e-9);
}

TEST(LinkDeparture, AClearDepartureIsStoredAsBefore) {
  Roadmap fixture;
  BoxSweptSlab wall(0.25, 0.35);
  fixture.ctx.map = &wall;
  Vertex* root = fixture.global.getVertex(0);
  const mgg::DepartureLink link = mgg::linkDeparture(
      fixture.global, StateVec(0.8, -0.3, 0.0, 0.0), fixture.ctx, 1.5);
  ASSERT_NE(link.vertex, nullptr);
  EXPECT_FALSE(link.query_local);
  EXPECT_EQ(link.vertex->parent, root);
  EXPECT_EQ(fixture.global.getNumVertices(), 2);
}

TEST(LinkDeparture, ARelaxedGroundDepartureIsNotReusedAsAGoalLink) {
  // Depart from against the wall, drive away from it, then ask for that
  // same pose as an exact goal: the goal's link sweeps the box and is
  // refused, as it would be in a graph that never saw the departure
  // (review r0).
  Roadmap fixture;
  BoxSweptSlab wall(0.25, 0.35);
  fixture.ctx.map = &wall;
  // This occupied-body departure allowance is ground-only; aerial roots
  // may excuse unknown air, never an occupied part of their body.
  fixture.robot.type = RobotType::kGroundRobot;
  mgg::GroundProjection ground(wall, fixture.planning);
  fixture.ctx.ground = &ground;
  Vertex* root = fixture.global.getVertex(0);
  root->state = StateVec(0.0, -0.9, 0.0, 0.0);
  fixture.global.updateVertexState(0, root->state);
  const StateVec against(0.0, 0.1, 0.0, 0.0);
  ASSERT_TRUE(
      mgg::linkDeparture(fixture.global, against, fixture.ctx, 1.5).query_local);

  const mgg::DepartureLink retreat = mgg::linkDeparture(
      fixture.global, StateVec(0.0, -0.4, 0.0, 0.0), fixture.ctx, 1.5);
  ASSERT_NE(retreat.vertex, nullptr);
  EXPECT_FALSE(retreat.query_local);

  EXPECT_EQ(mgg::connectStateToGraph(fixture.global, against, fixture.ctx,
                                     1.5, true),
            nullptr);
  EXPECT_EQ(mgg::connectStateToGraph(fixture.global, against, fixture.ctx,
                                     1.5, false),
            nullptr);
}

TEST(ConnectStateToGraph, AnExactGoalLinkStillSweepsTheBox) {
  // A goal is somewhere the robot has yet to fit; its link keeps the box.
  Roadmap fixture;
  BoxSweptSlab wall(0.25, 0.35);
  fixture.ctx.map = &wall;
  Vertex* root = fixture.global.getVertex(0);
  root->state = StateVec(0.0, -0.9, 0.0, 0.0);
  fixture.global.updateVertexState(0, root->state);
  EXPECT_EQ(mgg::connectStateToGraph(fixture.global,
                                     StateVec(0.0, 0.1, 0.0, 0.0),
                                     fixture.ctx, 1.5, true),
            nullptr);
}

/// A wall y in [1.0, 1.4] everywhere except a gap at x >= 4.5.
class WallWithGap : public OpenSpace {
 public:
  VoxelStatus getVoxelStatus(const Eigen::Vector3d& p) const override {
    return p.y() >= 1.0 && p.y() <= 1.4 && p.x() < 4.5 ? VoxelStatus::kOccupied
                                                       : VoxelStatus::kFree;
  }
};

/// A roadmap along y = 0 from home to x = 4, as an odometry trail leaves it,
/// checked with a roadmap context (unobserved space blocks), and the paper's
/// lattice scaled to the fixture: +/-6 m in one layer at 0.5 m.
struct GoalLatticeScene {
  explicit GoalLatticeScene(const MapInterface& map_in) {
    fixture.ctx.map = &map_in;
    fixture.ctx.stop_at_unknown = true;
    fixture.planning.num_vertices_max = 5000;
    fixture.planning.num_edges_max = 50000;
    Vertex* parent = fixture.global.getVertex(0);
    for (double x = 1.0; x <= 4.0 + 1e-9; x += 1.0) {
      parent = fixture.add(fixture.global, StateVec(x, 0.0, 0.0, 0.0), parent);
    }
    grid.min_val = Eigen::Vector3d(-6.0, -6.0, 0.0);
    grid.max_val = Eigen::Vector3d(6.0, 6.0, 0.0);
    grid.resolution = Eigen::Vector3d(0.5, 0.5, 0.5);
  }

  std::vector<StateVec> routeFromHome(const Vertex* goal) {
    ShortestPathsReport rep;
    std::vector<StateVec> path;
    if (!fixture.global.findShortestPaths(0, rep)) return path;
    fixture.global.getShortestPath(goal->id, rep, true, path);
    return path;
  }

  Roadmap fixture;
  mgg::GridGraphParams grid;
};

TEST(ConnectGoalThroughLattice, RoutesAroundAWallNoSingleEdgeCrosses) {
  WallWithGap map;
  GoalLatticeScene scene(map);
  // Behind the wall and more than one edge from the trail: no single edge
  // attaches the goal.
  const StateVec goal(3.0, 2.5, 0.0, 0.0);
  ASSERT_EQ(mgg::connectStateToGraph(scene.fixture.global, goal,
                                     scene.fixture.ctx, 0.1, true),
            nullptr);
  const int before = scene.fixture.global.getNumVertices();

  mgg::GoalLatticeReport report;
  Vertex* linked = mgg::connectGoalThroughLattice(
      scene.fixture.global, goal, scene.grid, scene.fixture.ctx, 0.0, nullptr,
      &report);
  ASSERT_NE(linked, nullptr);
  EXPECT_DOUBLE_EQ(linked->state.x(), goal.x());
  EXPECT_DOUBLE_EQ(linked->state.y(), goal.y());
  EXPECT_DOUBLE_EQ(linked->state.z(), goal.z());
  EXPECT_GE(report.passes, 1);
  EXPECT_GT(report.lattice_vertices, 1);
  EXPECT_GT(report.chain_vertices, 2);
  EXPECT_GT(scene.fixture.global.getNumVertices(), before);

  // The route from home ends exactly on the goal, turns through the gap,
  // and no segment of it crosses the wall.
  const std::vector<StateVec> path = scene.routeFromHome(linked);
  ASSERT_GE(path.size(), 2u);
  EXPECT_DOUBLE_EQ(path.back().x(), goal.x());
  EXPECT_DOUBLE_EQ(path.back().y(), goal.y());
  int crossings = 0;
  for (std::size_t i = 0; i + 1 < path.size(); ++i) {
    const StateVec& a = path[i];
    const StateVec& b = path[i + 1];
    EXPECT_EQ(map.getRayStatus(a.head<3>(), b.head<3>(), true),
              VoxelStatus::kFree)
        << "segment " << i << " crosses the wall";
    // Where the route crosses the wall's centre line, it is in the gap.
    if ((a.y() - 1.2) * (b.y() - 1.2) < 0.0) {
      const double t = (1.2 - a.y()) / (b.y() - a.y());
      EXPECT_GE(a.x() + t * (b.x() - a.x()), 4.5);
      ++crossings;
    }
  }
  EXPECT_EQ(crossings, 1);

  // The lattice path stays in the roadmap: a goal beside it now attaches
  // with a single edge.
  EXPECT_NE(mgg::connectStateToGraph(scene.fixture.global,
                                     StateVec(3.4, 2.5, 0.0, 0.0),
                                     scene.fixture.ctx, 0.1, true),
            nullptr);
}

TEST(ConnectGoalThroughLattice, UnobservedSpaceIsNotCrossed) {
  // Everything from y = 1 on is unobserved: known space does not reach it.
  OpenSpace map(/*blocked_y=*/1.0, /*unknown_instead=*/true);
  GoalLatticeScene scene(map);
  const int before = scene.fixture.global.getNumVertices();
  EXPECT_EQ(mgg::connectGoalThroughLattice(
                scene.fixture.global, StateVec(2.0, 2.5, 0.0, 0.0),
                scene.grid, scene.fixture.ctx, 0.0, nullptr),
            nullptr);
  EXPECT_EQ(scene.fixture.global.getNumVertices(), before);
}

TEST(ConnectGoalThroughLattice, BridgesOnlyToUsableRoadmapVertices) {
  WallWithGap map;
  GoalLatticeScene scene(map);
  const StateVec goal(3.0, 2.5, 0.0, 0.0);
  const int before = scene.fixture.global.getNumVertices();
  // Nothing the robot can reach: the goal stays unattached and the roadmap
  // unchanged.
  EXPECT_EQ(mgg::connectGoalThroughLattice(
                scene.fixture.global, goal, scene.grid, scene.fixture.ctx, 0.0,
                [](const Vertex&) { return false; }),
            nullptr);
  EXPECT_EQ(scene.fixture.global.getNumVertices(), before);
  // Only home usable, 4.5 m west of the gap: a single sweep never reaches
  // round the wall's end to it; the repeated sweeps do.
  mgg::GoalLatticeReport report;
  Vertex* linked = mgg::connectGoalThroughLattice(
      scene.fixture.global, goal, scene.grid, scene.fixture.ctx, 0.0,
      [](const Vertex& vertex) { return vertex.id == 0; }, &report);
  ASSERT_NE(linked, nullptr);
  EXPECT_GT(report.passes, 1);
  EXPECT_GE(scene.routeFromHome(linked).size(), 2u);
}

/// A local grid graph with three frontier arms, plus a global graph whose
/// existing vertices surround two of them.
struct FrontierScene {
  FrontierScene() {
    local.addVertex(new Vertex(0, StateVec(0.0, 0.0, 0.0, 0.0)));
    Vertex* root = local.getVertex(0);
    // Arm A: open, should be added.
    arm_a = fixture.add(local, StateVec(2.0, 0.0, 0.0, 0.0),
                        fixture.add(local, StateVec(1.0, 0.0, 0.0, 0.0), root),
                        VertexType::kFrontier);
    arm_a->vol_gain.gain = 50.0;
    // Arm B: a global vertex already stands within 1 m of its leaf.
    arm_b = fixture.add(local, StateVec(0.0, 2.0, 0.0, 0.0),
                        fixture.add(local, StateVec(0.0, 1.0, 0.0, 0.0), root),
                        VertexType::kFrontier);
    // Arm C: the robot has passed within 3 m of its leaf.
    arm_c = fixture.add(local, StateVec(-2.0, 0.0, 0.0, 0.0),
                        fixture.add(local, StateVec(-1.0, 0.0, 0.0, 0.0), root),
                        VertexType::kFrontier);

    Vertex* global_root = fixture.global.getVertex(0);
    fixture.add(fixture.global, StateVec(0.0, 2.2, 0.0, 0.0), global_root);
    visited = fixture.add(fixture.global, StateVec(-2.0, 1.5, 0.0, 0.0),
                          global_root, VertexType::kVisited);
    stale = fixture.add(fixture.global, StateVec(5.0, 5.0, 0.0, 0.0),
                        global_root, VertexType::kFrontier);
  }

  Roadmap fixture;
  GraphManager local;
  Vertex* arm_a = nullptr;
  Vertex* arm_b = nullptr;
  Vertex* arm_c = nullptr;
  Vertex* visited = nullptr;
  Vertex* stale = nullptr;
};

TEST(AddFrontiers, PrincipalFrontierPathIsAddedAndSurroundedOnesAreNot) {
  FrontierScene scene;
  int rechecked = 0;
  const auto recompute = [&rechecked](Vertex& vertex) {
    ++rechecked;
    vertex.vol_gain.is_frontier = false;  // the stale frontier has been seen
  };
  const int before = scene.fixture.global.getNumVertices();
  const mgg::FrontierAdditionReport report = mgg::addFrontiers(
      scene.fixture.global, scene.local, scene.fixture.ctx, recompute, 1.0);

  EXPECT_EQ(report.global_frontiers_rechecked, 1);
  EXPECT_EQ(report.global_frontiers_demoted, 1);
  EXPECT_EQ(rechecked, 1);
  EXPECT_EQ(scene.stale->type, VertexType::kUnvisited);
  EXPECT_EQ(report.local_frontiers, 3);
  EXPECT_EQ(report.clusters, 3);
  EXPECT_EQ(report.paths_added, 1);

  // Arm A joined as a chain whose leaf is the only frontier on it.
  EXPECT_EQ(scene.fixture.global.getNumVertices(), before + 2);
  Vertex* middle = scene.fixture.nearest(Eigen::Vector3d(1.0, 0.0, 0.0));
  Vertex* leaf = scene.fixture.nearest(Eigen::Vector3d(2.0, 0.0, 0.0));
  ASSERT_NE(middle, nullptr);
  ASSERT_NE(leaf, nullptr);
  EXPECT_EQ(middle->type, VertexType::kUnvisited);
  EXPECT_EQ(leaf->type, VertexType::kFrontier);
  EXPECT_DOUBLE_EQ(leaf->vol_gain.gain, 50.0);
  EXPECT_NEAR(scene.fixture.distanceFromRoot(leaf->id), 2.0, 1e-9);
  // The surrounded arms stayed out.
  EXPECT_EQ(scene.fixture.nearest(Eigen::Vector3d(0.0, 2.0, 0.0)), nullptr);
  EXPECT_EQ(scene.fixture.nearest(Eigen::Vector3d(-2.0, 0.0, 0.0)), nullptr);
  // Running again adds nothing: arm A's leaf now has a global vertex on it.
  const mgg::FrontierAdditionReport again = mgg::addFrontiers(
      scene.fixture.global, scene.local, scene.fixture.ctx, nullptr, 1.0);
  EXPECT_EQ(again.paths_added, 0);
  EXPECT_EQ(scene.fixture.global.getNumVertices(), before + 2);
}

TEST(AddFrontiers, APeersFrontierIsRecheckedOnlyNearTheNewLocalGraph) {
  // Run 6: merged peers' frontiers were re-checked on this robot's map at
  // every plan, where the peers' explored space is unknown, so none was
  // ever demoted; robot_3 re-checked 529 of them in 4.3 s a plan. This
  // robot's own frontiers are all re-checked; a peer's only within the
  // update radius (3 m) of the new local graph, whose farthest vertex is
  // at x = 2.
  FrontierScene scene;
  const auto peer_frontier = [&scene](double x, double y) {
    auto* vertex = new Vertex(scene.fixture.global.generateVertexID(),
                              StateVec(x, y, 0.0, 0.0));
    vertex->robot_id = 2;
    vertex->type = VertexType::kFrontier;
    vertex->vol_gain.is_frontier = true;
    scene.fixture.global.addVertex(vertex);
    return vertex;
  };
  Vertex* near_peer = peer_frontier(4.5, 0.0);
  Vertex* far_peer = peer_frontier(20.0, 0.0);
  std::vector<int> rechecked;
  const auto recompute = [&rechecked](Vertex& vertex) {
    rechecked.push_back(vertex.id);
    vertex.vol_gain.is_frontier = false;
  };
  const mgg::FrontierAdditionReport report = mgg::addFrontiers(
      scene.fixture.global, scene.local, scene.fixture.ctx, recompute, 1.0);
  EXPECT_EQ(report.global_frontiers_rechecked, 2);
  EXPECT_EQ(report.global_frontiers_left_to_owners, 1);
  EXPECT_EQ(report.global_frontiers_demoted, 2);
  EXPECT_EQ(rechecked.size(), 2u);
  // Its own, far from the local graph, and the peer's near it.
  EXPECT_EQ(scene.stale->type, VertexType::kUnvisited);
  EXPECT_EQ(near_peer->type, VertexType::kUnvisited);
  // The far peer's is its owner's to re-check.
  EXPECT_EQ(far_peer->type, VertexType::kFrontier);
  EXPECT_TRUE(far_peer->vol_gain.is_frontier);
}

TEST(PerformShortestPathsClustering, SimilarPathsShareAClusterAndShortOnesFold) {
  Roadmap fixture;
  GraphManager local;
  local.addVertex(new Vertex(0, StateVec(0.0, 0.0, 0.0, 0.0)));
  Vertex* root = local.getVertex(0);
  Vertex* stem = fixture.add(local, StateVec(1.0, 0.0, 0.0, 0.0), root);
  Vertex* east = fixture.add(local, StateVec(2.0, 0.0, 0.0, 0.0), stem);
  Vertex* east_twin = fixture.add(local, StateVec(2.0, 0.1, 0.0, 0.0), stem);
  Vertex* north = fixture.add(local, StateVec(0.0, 2.0, 0.0, 0.0),
                              fixture.add(local, StateVec(0.0, 1.0, 0.0, 0.0),
                                          root));
  Vertex* stub = fixture.add(local, StateVec(0.5, -0.5, 0.0, 0.0), root);
  ShortestPathsReport rep;
  ASSERT_TRUE(local.findShortestPaths(rep));
  std::vector<Vertex*> leaves{east, east_twin, north, stub};
  const std::vector<int> principal =
      mgg::performShortestPathsClustering(local, rep, leaves);
  // Two clusters: the twin eastern paths (the longer twin leads) and north.
  // The stub's own path is under a metre, so it folds into the nearest.
  ASSERT_EQ(principal.size(), 2u);
  EXPECT_EQ(principal[0], east_twin->id);
  EXPECT_EQ(principal[1], north->id);
  EXPECT_EQ(east->cluster_id, east_twin->id);
  EXPECT_EQ(east_twin->cluster_id, east_twin->id);
  EXPECT_EQ(north->cluster_id, north->id);
  EXPECT_TRUE(stub->cluster_id == east_twin->id || stub->cluster_id == north->id);
}

/// A global graph with frontiers of every kind the search must tell apart.
struct FrontierGraph {
  FrontierGraph() {
    Vertex* root = fixture.global.getVertex(0);
    near_ = fixture.add(fixture.global, StateVec(5.0, 0.0, 0.0, 0.0), root,
                        VertexType::kFrontier);
    far_ = fixture.add(fixture.global, StateVec(10.0, 0.0, 0.0, 0.0), near_,
                       VertexType::kFrontier);
    isolated_ = fixture.add(fixture.global, StateVec(0.0, 5.0, 0.0, 0.0),
                            nullptr, VertexType::kFrontier);
    theirs_ = fixture.add(fixture.global, StateVec(0.0, -5.0, 0.0, 0.0), root,
                          VertexType::kFrontier);
    theirs_->robot_id = 7;
    excluded_ = fixture.add(fixture.global, StateVec(5.0, 5.0, 0.0, 0.0), root,
                            VertexType::kFrontier);
    seen_ = fixture.add(fixture.global, StateVec(-5.0, 0.0, 0.0, 0.0), root,
                        VertexType::kFrontier);
    gains_ = {{near_->id, 100.0}, {far_->id, 150.0}, {isolated_->id, 1e6},
              {theirs_->id, 100.0}, {excluded_->id, 1e6}, {seen_->id, 1e6}};
  }

  mgg::RecomputeGainFn recompute() {
    return [this](Vertex& vertex) {
      vertex.vol_gain.gain = gains_.at(vertex.id);
      vertex.vol_gain.is_frontier = vertex.id != seen_->id;
    };
  }

  Roadmap fixture;
  Vertex* near_ = nullptr;
  Vertex* far_ = nullptr;
  Vertex* isolated_ = nullptr;
  Vertex* theirs_ = nullptr;
  Vertex* excluded_ = nullptr;
  Vertex* seen_ = nullptr;
  std::map<int, double> gains_;
};

/// This robot's (1) frontier at (x, y, z) and a peer's (2) vertex, its
/// owner's visited mark as given.
Vertex* ownFrontierAt(GraphManager& graph, double x, double y, double z = 0.0) {
  auto* v = new Vertex(graph.generateVertexID(), StateVec(x, y, z, 0.0));
  v->robot_id = 1;
  v->type = VertexType::kFrontier;
  v->vol_gain.is_frontier = true;
  v->vol_gain.gain = 20000.0;
  graph.addVertex(v);
  return v;
}

Vertex* peerVertexAt(GraphManager& graph, double x, double y, double z,
                     bool visited) {
  auto* v = new Vertex(graph.generateVertexID(), StateVec(x, y, z, 0.0));
  v->robot_id = 2;
  v->owner_visited = visited;
  graph.addNeighbourVertex(v, v->id);
  return v;
}

/// A roadmap edge between `a` and `b` as long as they are apart.
void joinVertices(GraphManager& graph, Vertex* a, Vertex* b) {
  graph.addEdge(a, b, (a->state - b->state).head<3>().norm());
}

TEST(DemoteFleetCoveredFrontiers, AnOwnFrontierWhereAPeerDroveIsNoLongerOne) {
  // Operator, run 12: four robots going round an area explore it. A peer's
  // vertex its owner marked visited, 2.5 m off horizontally and 0.8 m up,
  // covers this robot's frontier; one 4 m off does not cover another. Open
  // space: each frontier has a roadmap edge straight to the peer's vertex.
  GraphManager graph;
  graph.setRobotId(1);
  Vertex* covered = ownFrontierAt(graph, 0.0, 0.0);
  Vertex* kept = ownFrontierAt(graph, 10.0, 0.0);
  joinVertices(graph, covered, peerVertexAt(graph, 2.5, 0.0, 0.8, true));
  joinVertices(graph, kept, peerVertexAt(graph, 14.0, 0.0, 0.0, true));
  EXPECT_EQ(mgg::demoteFleetCoveredFrontiers(graph, 1, 3.0), 1);
  EXPECT_TRUE(covered->fleet_covered);
  EXPECT_EQ(covered->type, VertexType::kUnvisited);
  EXPECT_FALSE(covered->vol_gain.is_frontier);
  EXPECT_EQ(covered->vol_gain.gain, 0.0);
  EXPECT_FALSE(kept->fleet_covered);
  EXPECT_EQ(kept->type, VertexType::kFrontier);
  // One-way: typed a frontier again (a lattice path passing it), it is
  // demoted again, even with the peer's vertex gone from the index.
  covered->type = VertexType::kFrontier;
  covered->vol_gain.is_frontier = true;
  graph.retireNeighbourGraph(2);
  EXPECT_EQ(mgg::demoteFleetCoveredFrontiers(graph, 1, 3.0), 1);
  EXPECT_EQ(covered->type, VertexType::kUnvisited);
  EXPECT_EQ(mgg::demoteFleetCoveredFrontiers(graph, 1, 3.0), 0);
}

TEST(DemoteFleetCoveredFrontiers, OnlyAVisitedPeerVertexAtTheFrontiersLevelCovers) {
  // A peer vertex without its owner's visited mark (a sender built before
  // the field, or one it only mapped), one 2 m above (an aerial peer
  // flying over), this robot's own visited vertex, and a peer's frontier
  // near a visited one: none is covered, though each is joined to it. A
  // radius of zero covers nothing.
  GraphManager graph;
  graph.setRobotId(1);
  Vertex* a = ownFrontierAt(graph, 0.0, 0.0);
  joinVertices(graph, a, peerVertexAt(graph, 1.0, 0.0, 0.0, false));
  Vertex* b = ownFrontierAt(graph, 20.0, 0.0);
  joinVertices(graph, b, peerVertexAt(graph, 20.5, 0.0, 2.0, true));
  Vertex* c = ownFrontierAt(graph, 40.0, 0.0);
  auto* mine = new Vertex(graph.generateVertexID(), StateVec(40.5, 0, 0, 0));
  mine->robot_id = 1;
  mine->owner_visited = true;
  mine->type = VertexType::kVisited;
  graph.addVertex(mine);
  joinVertices(graph, c, mine);
  Vertex* theirs = peerVertexAt(graph, 60.0, 0.0, 0.0, false);
  theirs->type = VertexType::kFrontier;
  theirs->vol_gain.is_frontier = true;
  joinVertices(graph, theirs, peerVertexAt(graph, 60.5, 0.0, 0.0, true));
  EXPECT_EQ(mgg::demoteFleetCoveredFrontiers(graph, 1, 3.0), 0);
  for (const Vertex* v : {a, b, c, theirs}) {
    EXPECT_EQ(v->type, VertexType::kFrontier);
    EXPECT_FALSE(v->fleet_covered);
  }
  joinVertices(graph, a, peerVertexAt(graph, 0.5, 0.0, 0.0, true));
  EXPECT_EQ(mgg::demoteFleetCoveredFrontiers(graph, 1, 0.0), 0);
  EXPECT_EQ(a->type, VertexType::kFrontier);
  EXPECT_EQ(mgg::demoteFleetCoveredFrontiers(graph, 1, 3.0), 1);
}

TEST(DemoteFleetCoveredFrontiers, APeerVertexAcrossAWallDoesNotCover) {
  // Review r0, I-1: a peer drove along a corridor, and its vertex at
  // (2.5, 0) is marked visited. This robot's frontier at (5, 0) lies
  // behind a partition at x = 3, 2.5 m from that vertex but reachable only
  // around the partition (13.7 m of roadmap): the peer saw none of it, and
  // the frontier is kept. A peer vertex joined by no edge covers nothing
  // either. Joined within 1.5 times the radius (4.5 m), as through a
  // doorway, the peer's vertex covers the frontier.
  GraphManager graph;
  graph.setRobotId(1);
  Vertex* frontier = ownFrontierAt(graph, 5.0, 0.0);
  Vertex* peer = peerVertexAt(graph, 2.5, 0.0, 0.0, true);
  auto own_vertex_at = [&graph](double x, double y) {
    auto* v = new Vertex(graph.generateVertexID(), StateVec(x, y, 0.0, 0.0));
    v->robot_id = 1;
    graph.addVertex(v);
    return v;
  };
  Vertex* round_start = own_vertex_at(5.0, 4.0);
  Vertex* round_end = own_vertex_at(0.0, 4.0);
  joinVertices(graph, frontier, round_start);
  joinVertices(graph, round_start, round_end);
  joinVertices(graph, round_end, peer);
  peerVertexAt(graph, 5.5, 1.0, 0.0, true);  // no edge at all
  EXPECT_EQ(mgg::demoteFleetCoveredFrontiers(graph, 1, 3.0), 0);
  EXPECT_EQ(frontier->type, VertexType::kFrontier);
  EXPECT_FALSE(frontier->fleet_covered);

  Vertex* doorway = own_vertex_at(3.75, 1.5);  // 2 x 1.95 m = 3.9 m
  joinVertices(graph, frontier, doorway);
  joinVertices(graph, doorway, peer);
  EXPECT_EQ(mgg::demoteFleetCoveredFrontiers(graph, 1, 3.0), 1);
  EXPECT_TRUE(frontier->fleet_covered);
}

TEST(DemoteFleetCoveredFrontiers, OneLinkToANearPeerVertexNotSeenBlockedJoinsThem) {
  // Review r1: a peer's later extension beside this robot's frontier gets
  // no edge to it once the roadmaps have merged. A query-only link from the
  // frontier to a peer vertex (any type) within 1.5 m joins them, when this
  // robot's map shows nothing occupied along it; unknown space passes. The
  // walk on from there counts the link: 1.5 times the radius in all.
  struct Case {
    const char* name;
    double link_y;     // the linked peer vertex, at (0, link_y)
    double visited_y;  // the visited one past it, joined to it, at (0, y)
    const MapInterface* map;
    bool covered;
  };
  const OpenSpace open_space;
  const OpenSpace unknown(0.3, /*unknown_instead=*/true);
  const SlabSpace wall(0.45, 0.55);
  for (const Case& c : {
           Case{"visited, open", 1.0, 0.0, &open_space, true},
           Case{"visited, unknown between", 1.0, 0.0, &unknown, true},
           Case{"visited, a wall seen between", 1.0, 0.0, &wall, false},
           Case{"visited, 1.6 m off", 1.6, 0.0, &open_space, false},
           Case{"unvisited, a visited one 1.8 m on", 1.2, 3.0, &open_space,
                true},
           Case{"unvisited, 5.8 m in all", 1.4, -1.6, &open_space, false},
       }) {
    SCOPED_TRACE(c.name);
    Roadmap fixture;
    fixture.ctx.map = c.map;
    GraphManager graph;
    graph.setRobotId(1);
    Vertex* frontier = ownFrontierAt(graph, 0.0, 0.0);
    if (c.visited_y == 0.0) {
      peerVertexAt(graph, 0.0, c.link_y, 0.0, true);
    } else {
      Vertex* link = peerVertexAt(graph, 0.0, c.link_y, 0.0, false);
      Vertex* visited = peerVertexAt(graph, 0.0, c.visited_y, 0.0, true);
      if (c.visited_y > 0.0) {
        joinVertices(graph, link, visited);
      } else {
        // From the linked vertex 4.4 m round, within the 4.5 m, but 5.8 m
        // with the 1.4 m link. Every vertex but the linked one is over
        // 1.5 m from the frontier.
        Vertex* round = peerVertexAt(graph, 1.6, 0.0, 0.0, false);
        joinVertices(graph, link, round);
        joinVertices(graph, round, visited);
      }
    }
    // Without a map to check it against, no link is made.
    EXPECT_EQ(mgg::demoteFleetCoveredFrontiers(graph, 1, 3.0), 0);
    mgg::FleetCoverageLinks links{&fixture.ctx};
    EXPECT_EQ(mgg::demoteFleetCoveredFrontiers(graph, 1, 3.0, &links),
              c.covered ? 1 : 0);
    EXPECT_EQ(frontier->fleet_covered, c.covered);
  }
}

/// A thin wall (SlabSpace) that counts the swept checks made against it.
/// A thin wall (SlabSpace) that counts the map queries made of it: box
/// queries (a static sweep is made of them) and swept path queries.
class CountingSlab : public SlabSpace {
 public:
  using SlabSpace::SlabSpace;
  VoxelStatus getBoxStatus(const Eigen::Vector3d& c, const Eigen::Vector3d& s,
                           bool u) const override {
    ++calls;
    return SlabSpace::getBoxStatus(c, s, u);
  }
  VoxelStatus getPathStatus(const Eigen::Vector3d& a, const Eigen::Vector3d& b,
                            const Eigen::Vector3d& box,
                            bool s) const override {
    ++calls;
    return SlabSpace::getPathStatus(a, b, box, s);
  }
  mutable int calls = 0;
};

/// The map queries one coverage link of up to kFleetCoverageLinkM may make
/// on the Roadmap fixture's 0.2 m grid: a box per cell along it.
constexpr int kQueriesPerLinkMax = 8;

TEST(DemoteFleetCoveredFrontiers, TheRoadmapFirstThenLinksNearestFirstUpToOneThatJoins) {
  // Review r2, M-1: a frontier the roadmap joins to a peer's visited
  // vertex needs no swept check; otherwise links are checked nearest
  // first, and no further once one joins. At (0, 0) an edge joins; at
  // (20, 0) the nearest of three visited vertices joins; at (40, 0) the
  // nearest, clear, leads nowhere, and the next joins.
  Roadmap fixture;
  CountingSlab map(50.0, 50.1);  // nowhere near: every link is clear
  fixture.ctx.map = &map;
  GraphManager graph;
  graph.setRobotId(1);
  Vertex* joined = ownFrontierAt(graph, 0.0, 0.0);
  joinVertices(graph, joined, peerVertexAt(graph, 1.0, 0.0, 0.0, true));
  ownFrontierAt(graph, 20.0, 0.0);
  for (const double d : {1.4, 0.5, 1.0}) {
    peerVertexAt(graph, 20.0, d, 0.0, true);
  }
  ownFrontierAt(graph, 40.0, 0.0);
  peerVertexAt(graph, 40.0, 0.5, 0.0, false);
  peerVertexAt(graph, 40.0, -1.0, 0.0, true);
  mgg::FleetCoverageLinks links{&fixture.ctx};
  EXPECT_EQ(mgg::demoteFleetCoveredFrontiers(graph, 1, 3.0, &links), 3);
  EXPECT_EQ(links.checks, 3);
  EXPECT_GT(map.calls, 0);
  EXPECT_LE(map.calls, 3 * kQueriesPerLinkMax);
  EXPECT_EQ(links.deferred, 0);
}

/// A frontier of this robot at (x, 0) with 12 peer vertices, marked
/// visited, within 1.5 m: behind the wall (y 0.25 to 0.45) at (x, 0.60),
/// (x, 0.65), ... (x, 1.15), nearest first, except that the one at rank
/// `clear_rank` (1-based; 0 for none) stands clear at (x, -d) instead.
Vertex* frontierWithTwelvePeers(GraphManager& graph, double x,
                                int clear_rank) {
  Vertex* frontier = ownFrontierAt(graph, x, 0.0);
  for (int rank = 1; rank <= 12; ++rank) {
    const double d = 0.55 + 0.05 * rank;
    peerVertexAt(graph, x, rank == clear_rank ? -d : d, 0.0, true);
  }
  return frontier;
}

TEST(DemoteFleetCoveredFrontiers, OnlyTheNearestKPeerVerticesAreLinkCandidates) {
  // Review r4: a frontier's links run to its K (8) nearest peer vertices
  // within 1.5 m, not to all of them. Of 12, a clear one 8th nearest
  // covers the frontier after 8 checks; one 9th nearest is no candidate,
  // and the frontier stays after the same 8.
  for (const int clear_rank : {8, 9}) {
    SCOPED_TRACE(clear_rank);
    Roadmap fixture;
    CountingSlab wall(0.25, 0.45);
    fixture.ctx.map = &wall;
    GraphManager graph;
    graph.setRobotId(1);
    Vertex* frontier = frontierWithTwelvePeers(graph, 0.0, clear_rank);
    mgg::FleetCoverageLinks links{&fixture.ctx};
    ASSERT_EQ(links.max_links_per_frontier, 8);
    EXPECT_EQ(mgg::demoteFleetCoveredFrontiers(graph, 1, 3.0, &links),
              clear_rank <= 8 ? 1 : 0);
    EXPECT_EQ(frontier->fleet_covered, clear_rank <= 8);
    EXPECT_EQ(links.checks, 8);
    EXPECT_EQ(links.deferred, 0);
  }
}

TEST(DemoteFleetCoveredFrontiers, ARotatingCursorReachesEveryFrontierWithinTheBudgetsPasses) {
  // Review r4: with a budget of one frontier's candidates (K = 8), three
  // frontiers whose 12 nearby peer vertices all stand behind a wall come
  // first, then three whose 8th nearest is clear. The cursor was pinned
  // on a frontier with more candidates than the budget, and restarted its
  // list every pass. A frontier is now started only when its K candidates
  // fit the budget left, and finished: each pass judges one frontier
  // whole, and every frontier is reached within ceil(6 x 8 / 8) = 6
  // passes, though the map is a new one every pass (its revision changes
  // each time, as a cloud map's does). The coverable three are covered in
  // passes 4 to 6. Starting over each pass instead, the first walled
  // frontier takes the budget every time.
  for (const bool rotating : {true, false}) {
    SCOPED_TRACE(rotating ? "rotating cursor" : "starting over");
    Roadmap fixture;
    GraphManager graph;
    graph.setRobotId(1);
    std::vector<Vertex*> walled;
    std::vector<Vertex*> coverable;
    for (int i = 0; i < 6; ++i) {
      (i < 3 ? walled : coverable)
          .push_back(frontierWithTwelvePeers(graph, 5.0 * i, i < 3 ? 0 : 8));
    }
    mgg::FleetCoverageCursor cursor;
    std::vector<long> covered_after;
    for (int pass = 0; pass < 6; ++pass) {
      CountingSlab wall(0.25, 0.45);  // a new map every pass
      fixture.ctx.map = &wall;
      mgg::FleetCoverageLinks links{&fixture.ctx, rotating ? &cursor : nullptr};
      links.max_checks = mgg::kFleetCoverageMaxLinksPerFrontier;
      mgg::demoteFleetCoveredFrontiers(graph, 1, 3.0, &links);
      EXPECT_EQ(links.checks, 8);
      EXPECT_LE(wall.calls, links.checks * kQueriesPerLinkMax);
      covered_after.push_back(std::count_if(
          coverable.begin(), coverable.end(),
          [](const Vertex* v) { return v->fleet_covered; }));
    }
    if (rotating) {
      EXPECT_EQ(covered_after, (std::vector<long>{0, 0, 0, 1, 2, 3}));
    } else {
      EXPECT_EQ(covered_after, (std::vector<long>{0, 0, 0, 0, 0, 0}));
    }
    for (const Vertex* v : walled) EXPECT_EQ(v->type, VertexType::kFrontier);
  }
}

/// Open space but for an occupied column, square in plan, found by a box
/// query whose box reaches into it.
class ColumnForBoxes : public OpenSpace {
 public:
  ColumnForBoxes(double x, double y, double half_width)
      : x_(x), y_(y), half_(half_width) {}
  VoxelStatus getVoxelStatus(const Eigen::Vector3d& p) const override {
    return std::abs(p.x() - x_) < half_ && std::abs(p.y() - y_) < half_
               ? VoxelStatus::kOccupied
               : VoxelStatus::kFree;
  }
  VoxelStatus getBoxStatus(const Eigen::Vector3d& c, const Eigen::Vector3d& s,
                           bool) const override {
    return std::abs(c.x() - x_) < half_ + 0.5 * s.x() &&
                   std::abs(c.y() - y_) < half_ + 0.5 * s.y()
               ? VoxelStatus::kOccupied
               : VoxelStatus::kFree;
  }

 private:
  double x_;
  double y_;
  double half_;
};

TEST(DemoteFleetCoveredFrontiers, TheLinkIsSweptWithTheNominalBoxWhateverTheBoundMode) {
  // Review r3, P1: a request's bound mode sets the planning box, and a
  // link judged with a narrow one could cover what a wide one finds
  // walled. The link from (0, 0) to the peer's visited vertex at (0, 1.2)
  // passes 0.3 m from a column: the nominal (extended) 0.8 m box meets
  // it, the exact 0.2 m box would not. Whichever box the request set, the
  // link is blocked. In open space it covers.
  for (const mgg::BoundModeType mode :
       {mgg::BoundModeType::kExactBound, mgg::BoundModeType::kExtendedBound,
        mgg::BoundModeType::kNoBound}) {
    for (const bool column : {true, false}) {
      SCOPED_TRACE(static_cast<int>(mode));
      SCOPED_TRACE(column ? "column" : "open");
      Roadmap fixture;
      fixture.robot.type = RobotType::kGroundRobot;
      fixture.robot.size = Eigen::Vector3d(0.2, 0.2, 0.2);
      fixture.robot.size_extension = Eigen::Vector3d(0.6, 0.6, 0.0);
      fixture.robot.bound_mode = mode;
      fixture.ctx.robot_box_size = fixture.robot.getPlanningSize();
      const ColumnForBoxes map(column ? 0.35 : 20.0, 0.6, 0.05);
      fixture.ctx.map = &map;
      GraphManager graph;
      graph.setRobotId(1);
      Vertex* frontier = ownFrontierAt(graph, 0.0, 0.0);
      peerVertexAt(graph, 0.0, 1.2, 0.0, true);
      // The caller's nominal box; the request's (ctx.robot_box_size) is
      // not the one swept.
      mgg::FleetCoverageLinks links{&fixture.ctx};
      links.box = fixture.robot.size + fixture.robot.size_extension;
      EXPECT_EQ(mgg::demoteFleetCoveredFrontiers(graph, 1, 3.0, &links),
                column ? 0 : 1);
      EXPECT_EQ(frontier->fleet_covered, !column);
    }
  }
}

TEST(DemoteFleetCoveredFrontiers, AGraphRebuiltWithTheSameIdsIsJudgedAfresh) {
  // Review r3, P1: a roadmap rebuilt from the keyframes numbers its
  // vertices from zero again. Nothing of a link's check outlives the pass
  // that made it, so the same ids naming other places are checked anew:
  // walled in the first graph, clear in the rebuilt one.
  Roadmap fixture;
  CountingSlab wall(0.25, 0.45);
  fixture.ctx.map = &wall;
  mgg::FleetCoverageCursor cursor;
  GraphManager first;
  first.setRobotId(1);
  Vertex* walled = ownFrontierAt(first, 0.0, 0.0);
  Vertex* beyond = peerVertexAt(first, 0.0, 1.0, 0.0, true);
  mgg::FleetCoverageLinks links{&fixture.ctx, &cursor};
  EXPECT_EQ(mgg::demoteFleetCoveredFrontiers(first, 1, 3.0, &links), 0);
  EXPECT_EQ(links.checks, 1);

  GraphManager rebuilt;
  rebuilt.setRobotId(1);
  Vertex* open = ownFrontierAt(rebuilt, 10.0, 0.0);
  Vertex* below = peerVertexAt(rebuilt, 10.0, -1.0, 0.0, true);
  ASSERT_EQ(open->id, walled->id);
  ASSERT_EQ(below->id, beyond->id);
  links = mgg::FleetCoverageLinks{&fixture.ctx, &cursor};
  EXPECT_EQ(mgg::demoteFleetCoveredFrontiers(rebuilt, 1, 3.0, &links), 1);
  EXPECT_EQ(links.checks, 1);
  EXPECT_TRUE(open->fleet_covered);
}

TEST(SearchGlobalFrontier, PicksTheReachableFrontierWithTheBestDiscountedGain) {
  FrontierGraph graph;
  const mgg::GlobalFrontierReport report = mgg::searchGlobalFrontier(
      graph.fixture.global, 0, 0, graph.recompute(),
      {Eigen::Vector3d(5.0, 5.0, 0.0)}, 1.0);
  // The re-check demoted the frontier that has since been seen.
  EXPECT_EQ(report.demoted, 1);
  EXPECT_EQ(graph.seen_->type, VertexType::kUnvisited);
  EXPECT_EQ(report.frontiers, 5);
  // Reachable and not excluded: near, far and the other robot's.
  EXPECT_EQ(report.feasible, 3);
  // 150 * exp(-0.05 * 10) beats 100 * exp(-0.05 * 5); the isolated frontier
  // is unreachable, the excluded one is a peer's reservation, and the other
  // robot's frontier is discounted a thousandfold.
  ASSERT_NE(report.best_frontier, nullptr);
  EXPECT_EQ(report.best_frontier, graph.far_);
  EXPECT_NEAR(report.best_gain, 150.0 * std::exp(-0.5), 1e-9);
  EXPECT_NEAR(report.best_distance, 10.0, 1e-9);
}

TEST(SearchGlobalFrontier, ARegionPredicateFiltersSelectionWithoutDemotingFrontiers) {
  FrontierGraph graph;
  const mgg::GlobalFrontierReport report = mgg::searchGlobalFrontier(
      graph.fixture.global, 0, 0, graph.recompute(), {}, 0.0, nullptr,
      std::numeric_limits<double>::infinity(), nullptr, 0.0,
      [](const Vertex& vertex) { return vertex.state.x() >= 9.0; });
  ASSERT_EQ(report.best_frontier, graph.far_);
  EXPECT_EQ(report.feasible, 1);
  EXPECT_EQ(report.demoted, 0);
  EXPECT_EQ(graph.near_->type, VertexType::kFrontier);
  EXPECT_EQ(graph.seen_->type, VertexType::kFrontier);
  // Clearing the filter makes the other candidates eligible again.
  const auto cleared = mgg::searchGlobalFrontier(
      graph.fixture.global, 0, 0, graph.recompute());
  EXPECT_EQ(cleared.best_frontier, graph.excluded_);
}

TEST(SearchGlobalFrontier, SkipsFrontiersWithinPlanarReachOfTheRobotNotItsGraphLink) {
  FrontierGraph graph;
  graph.gains_[graph.near_->id] = 1e9;
  // Source vertex is at (0,0), but the robot is 0.25 m from near_. Height
  // must not affect PCI's planar tolerance, including its exact boundary.
  const Eigen::Vector3d robot(5.25, 0.0, 10.0);
  auto report = mgg::searchGlobalFrontier(
      graph.fixture.global, 0, 0, graph.recompute(),
      {Eigen::Vector3d(5.0, 5.0, 0.0)}, 1.0, nullptr,
      std::numeric_limits<double>::infinity(), &robot, 0.25);
  EXPECT_EQ(report.best_frontier, graph.far_);
  EXPECT_EQ(report.within_reach, 1);
  EXPECT_EQ(graph.near_->type, VertexType::kFrontier);
  EXPECT_GT(graph.near_->vol_gain.gain, 0.0);
  report = mgg::searchGlobalFrontier(
      graph.fixture.global, 0, 0, graph.recompute(),
      {Eigen::Vector3d(5.0, 5.0, 0.0)}, 1.0, nullptr,
      std::numeric_limits<double>::infinity(), &robot, 0.24);
  EXPECT_EQ(report.best_frontier, graph.near_);
  EXPECT_EQ(report.within_reach, 0);
}

TEST(SearchGlobalFrontier, OnlyFrontiersTheRegionAdmitsCountAsWithinReach) {
  // The drone's exploration region with run 11's reach skip: a frontier
  // within the robot's planar reach is skipped and counted (so the search
  // is no answer, not exploration complete) only when the region admits
  // it; one outside the region is neither taken nor counted.
  const Eigen::Vector3d robot(5.25, 0.0, 0.0);
  const std::vector<Eigen::Vector3d> reserved{Eigen::Vector3d(5.0, 5.0, 0.0)};
  {
    SCOPED_TRACE("the near frontier inside the region, the far one outside");
    FrontierGraph graph;
    const auto report = mgg::searchGlobalFrontier(
        graph.fixture.global, 0, 0, graph.recompute(), reserved, 1.0, nullptr,
        std::numeric_limits<double>::infinity(), &robot, 0.25,
        [&graph](const Vertex& vertex) { return &vertex == graph.near_; });
    EXPECT_EQ(report.best_frontier, nullptr);
    EXPECT_EQ(report.within_reach, 1);
    EXPECT_EQ(report.demoted, 0);
    EXPECT_EQ(graph.near_->type, VertexType::kFrontier);
    EXPECT_EQ(graph.far_->type, VertexType::kFrontier);
  }
  {
    SCOPED_TRACE("the near frontier outside the region, the far one inside");
    FrontierGraph graph;
    const auto report = mgg::searchGlobalFrontier(
        graph.fixture.global, 0, 0, graph.recompute(), reserved, 1.0, nullptr,
        std::numeric_limits<double>::infinity(), &robot, 0.25,
        [&graph](const Vertex& vertex) { return &vertex == graph.far_; });
    EXPECT_EQ(report.best_frontier, graph.far_);
    EXPECT_EQ(report.within_reach, 0);
    EXPECT_EQ(graph.near_->type, VertexType::kFrontier);
  }
}

TEST(SearchGlobalFrontier, AnExplorationTargetPullsTowardTheNearerFrontier) {
  FrontierGraph graph;
  // Without a target the far frontier wins (the test above). Toward a goal
  // beside the near one: 100 * exp(-0.05 * 5) * exp(-0.05 * 1) beats
  // 150 * exp(-0.05 * 10) * exp(-0.05 * sqrt(26)).
  const Eigen::Vector3d target(5.0, -1.0, 0.0);
  const mgg::GlobalFrontierReport report = mgg::searchGlobalFrontier(
      graph.fixture.global, 0, 0, graph.recompute(),
      {Eigen::Vector3d(5.0, 5.0, 0.0)}, 1.0, &target);
  ASSERT_NE(report.best_frontier, nullptr);
  EXPECT_EQ(report.best_frontier, graph.near_);
  EXPECT_NEAR(report.best_gain, 100.0 * std::exp(-0.25) * std::exp(-0.05),
              1e-9);
  // Soft: an unreachable frontier stays out however close it is to the
  // target, and the ranking still covers every reachable one.
  const Eigen::Vector3d beside_isolated(0.0, 5.0, 0.0);
  const mgg::GlobalFrontierReport soft = mgg::searchGlobalFrontier(
      graph.fixture.global, 0, 0, graph.recompute(),
      {Eigen::Vector3d(5.0, 5.0, 0.0)}, 1.0, &beside_isolated);
  EXPECT_EQ(soft.feasible, 3);
  ASSERT_NE(soft.best_frontier, nullptr);
  EXPECT_NE(soft.best_frontier, graph.isolated_);
}

TEST(SearchGlobalFrontier, OtherRobotsFrontierIsTakenOnlyWhenNothingElseIs) {
  FrontierGraph graph;
  graph.gains_[graph.near_->id] = 0.0;
  graph.gains_[graph.far_->id] = 0.0;
  const mgg::GlobalFrontierReport report = mgg::searchGlobalFrontier(
      graph.fixture.global, 0, 0, graph.recompute(),
      {Eigen::Vector3d(5.0, 5.0, 0.0)}, 1.0);
  ASSERT_NE(report.best_frontier, nullptr);
  EXPECT_EQ(report.best_frontier, graph.theirs_);
  EXPECT_NEAR(report.best_gain, 100.0 * std::exp(-0.25) * 0.001, 1e-12);
}

// Run 8: robot_1's search re-checked 496 frontiers for 6 to 16 s, and its
// neighbour transforms expired meanwhile. With a time budget the re-check
// takes the most promising reachable frontier first and stops once the
// budget is spent, after one frontier at least.
TEST(SearchGlobalFrontier, DijkstraAndPeerScoringDoNotSpendTheRecheckBudget) {
  FrontierGraph graph;
  for (auto& entry : graph.fixture.global.vertices_map_)
    entry.second->vol_gain.gain = 1.0;
  graph.theirs_->vol_gain.gain = 1e12;  // peer ranked first
  bool delayed = false;
  graph.fixture.global.setEdgeBlocked([&](const Vertex&, const Vertex&) {
    if (!delayed) {
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
      delayed = true;
    }
    return false;
  });
  int own_rechecks = 0;
  const auto report = mgg::searchGlobalFrontier(
      graph.fixture.global, 0, 0, [&](Vertex& v) {
        if (v.robot_id != 0) {
          std::this_thread::sleep_for(std::chrono::milliseconds(50));
        } else {
          ++own_rechecks;
        }
        graph.recompute()(v);
      }, {}, 0.0, nullptr, 0.02);
  EXPECT_GT(own_rechecks, 0);
  EXPECT_EQ(report.rechecked, own_rechecks);
  EXPECT_FALSE(report.cut_short());
}

TEST(SearchGlobalFrontier, ATimeBudgetRechecksTheMostPromisingFrontierFirst) {
  FrontierGraph graph;
  // Gains as an earlier search left them.
  for (const auto& [id, gain] : graph.gains_) {
    graph.fixture.global.getVertex(id)->vol_gain.gain = gain;
  }
  int rechecks = 0;
  const mgg::RecomputeGainFn counted = [&](Vertex& vertex) {
    ++rechecks;
    graph.recompute()(vertex);
  };
  // The seen frontier promised most, and its re-check demotes it: nothing
  // found, and the search says it was cut short, so that is no answer.
  mgg::GlobalFrontierReport report = mgg::searchGlobalFrontier(
      graph.fixture.global, 0, 0, counted, {Eigen::Vector3d(5.0, 5.0, 0.0)},
      1.0, nullptr, 0.0);
  EXPECT_EQ(rechecks, 1);
  EXPECT_EQ(report.demoted, 1);
  EXPECT_EQ(graph.seen_->type, VertexType::kUnvisited);
  EXPECT_EQ(report.best_frontier, nullptr);
  EXPECT_TRUE(report.cut_short());
  EXPECT_EQ(report.unchecked, 5);
  EXPECT_EQ(report.frontiers, 5);

  // Next time the far frontier promises most (150 exp(-0.5) over
  // 100 exp(-0.25)) and is the one found.
  rechecks = 0;
  report = mgg::searchGlobalFrontier(graph.fixture.global, 0, 0, counted,
                                     {Eigen::Vector3d(5.0, 5.0, 0.0)}, 1.0,
                                     nullptr, 0.0);
  EXPECT_EQ(rechecks, 1);
  EXPECT_EQ(report.best_frontier, graph.far_);
  EXPECT_EQ(report.unchecked, 4);

  // Without a budget every frontier is re-checked, as before.
  rechecks = 0;
  report = mgg::searchGlobalFrontier(graph.fixture.global, 0, 0, counted,
                                     {Eigen::Vector3d(5.0, 5.0, 0.0)}, 1.0);
  EXPECT_EQ(rechecks, 5);
  EXPECT_FALSE(report.cut_short());
  EXPECT_EQ(report.best_frontier, graph.far_);
}

TEST(SearchGlobalFrontier, RequestSoftDeadlineReturnsCompletedBestGain) {
  FrontierGraph graph;
  graph.seen_->type = VertexType::kUnvisited;
  for (auto& entry : graph.fixture.global.vertices_map_) entry.second->vol_gain.gain = 1;
  graph.far_->vol_gain.gain = 1e6;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(20);
  const auto hard = deadline + std::chrono::milliseconds(100);
  int rechecks = 0;
  mgg::PlanningCancellationScope request([&] { return std::chrono::steady_clock::now() >= hard; });
  const auto report = mgg::searchGlobalFrontier(graph.fixture.global, 0, 0,
      [&](Vertex& v) {
        if (++rechecks == 1) { graph.recompute()(v); return; }
        v.vol_gain.gain = 1e9;  // incomplete work must not win
        while (true) { mgg::planningCheckpoint(); }
      }, {}, 0, nullptr, 1.0, nullptr, 0, {}, deadline);
  EXPECT_EQ(report.best_frontier, graph.far_);
  EXPECT_TRUE(report.cut_short());
  EXPECT_EQ(report.rechecked, 1);
  EXPECT_LT(std::chrono::steady_clock::now(), hard);
}

TEST(SearchGlobalFrontier, NoReachableFrontierReportsNone) {
  Roadmap fixture;
  // Nothing typed as a frontier at all.
  EXPECT_EQ(mgg::searchGlobalFrontier(fixture.global, 0, 0, nullptr)
                .best_frontier,
            nullptr);
  // A frontier the graph cannot reach from the source.
  Vertex* island = fixture.add(fixture.global, StateVec(0.0, 5.0, 0.0, 0.0),
                               nullptr, VertexType::kFrontier);
  island->vol_gain.gain = 1e6;
  const mgg::GlobalFrontierReport report =
      mgg::searchGlobalFrontier(fixture.global, 0, 0, nullptr);
  EXPECT_EQ(report.frontiers, 1);
  EXPECT_EQ(report.feasible, 0);
  EXPECT_EQ(report.best_frontier, nullptr);
  // An unknown source vertex cannot be routed from.
  EXPECT_EQ(mgg::searchGlobalFrontier(fixture.global, 99, 0, nullptr)
                .best_frontier,
            nullptr);
}

/// A sampler over a square local box in the plane, seeded so a run repeats.
mgg::RandomSampler boxSampler(double half_width, unsigned seed = 7) {
  return mgg::RandomSampler(Eigen::Vector3d(-half_width, -half_width, 0.0),
                            Eigen::Vector3d(half_width, half_width, 0.0),
                            seed);
}

/// A visited root at the origin and one unvisited vertex 30 m east: one
/// cluster, well clear of everything else.
struct ExpansionScene {
  ExpansionScene() {
    fixture.global.getVertex(0)->type = VertexType::kVisited;
    unvisited = fixture.add(fixture.global, StateVec(30.0, 0.0, 0.0, 0.0),
                            nullptr);
  }

  int degree(int id) const {
    const auto edges = fixture.global.edge_map_.find(id);
    return edges == fixture.global.edge_map_.end()
               ? 0
               : static_cast<int>(edges->second.size());
  }

  Roadmap fixture;
  Vertex* unvisited = nullptr;
  mgg::RobotStateHistory history;
};

TEST(ExpandGlobalGraph, GrowsAroundUnvisitedClustersOnly) {
  ExpansionScene scene;
  mgg::RandomSampler sampler = boxSampler(10.0);
  int scored = 0;
  const auto gain = [&scored](Vertex& vertex) {
    ++scored;
    vertex.vol_gain.is_frontier = false;
  };
  const mgg::GlobalGraphExpansionReport report = mgg::expandGlobalGraph(
      scene.fixture.global, scene.fixture.ctx, sampler, scene.history, gain,
      0.02);
  EXPECT_EQ(report.unvisited_vertices, 1);
  EXPECT_EQ(report.clusters, 1);
  EXPECT_GE(report.passes, 2);
  EXPECT_GT(report.samples, 0);
  EXPECT_GT(report.vertices_added, 0);
  EXPECT_EQ(report.edges_added, report.vertices_added);
  EXPECT_EQ(report.frontiers_added, 0);
  EXPECT_EQ(scored, report.vertices_added);
  EXPECT_EQ(scene.fixture.global.getNumVertices(), 2 + report.vertices_added);
  // Every new vertex grew out of the cluster's box, wired into the graph and
  // typed unvisited; nothing was sampled around the visited root.
  for (const auto& entry : scene.fixture.global.vertices_map_) {
    if (entry.first <= 1) continue;
    EXPECT_GT(entry.second->state.x(), 15.0);
    EXPECT_EQ(entry.second->type, VertexType::kUnvisited);
    EXPECT_GE(scene.degree(entry.first), 1);
  }

  // With nothing unvisited there is no cluster and no pass: a frontier or a
  // visited vertex is not sampled around.
  Roadmap quiet;
  quiet.global.getVertex(0)->type = VertexType::kVisited;
  quiet.add(quiet.global, StateVec(30.0, 0.0, 0.0, 0.0), nullptr,
            VertexType::kFrontier);
  const mgg::GlobalGraphExpansionReport none = mgg::expandGlobalGraph(
      quiet.global, quiet.ctx, sampler, scene.history, gain, 0.02);
  EXPECT_EQ(none.unvisited_vertices, 0);
  EXPECT_EQ(none.clusters, 0);
  EXPECT_EQ(none.passes, 0);
  EXPECT_EQ(quiet.global.getNumVertices(), 2);
}

TEST(ExpandGlobalGraph, ClustersUnvisitedVerticesByTheLocalBoxRadius) {
  ExpansionScene scene;
  // Within kLocalBoxRadius of the first unvisited vertex: the same cluster.
  scene.fixture.add(scene.fixture.global, StateVec(36.0, 0.0, 0.0, 0.0),
                    nullptr);
  // Farther than that from both: a cluster of its own.
  scene.fixture.add(scene.fixture.global, StateVec(30.0, 40.0, 0.0, 0.0),
                    nullptr);
  mgg::RandomSampler sampler = boxSampler(10.0);
  const mgg::GlobalGraphExpansionReport report = mgg::expandGlobalGraph(
      scene.fixture.global, scene.fixture.ctx, sampler, scene.history,
      nullptr, 0.0);
  EXPECT_EQ(report.unvisited_vertices, 3);
  EXPECT_EQ(report.clusters, 2);
}

TEST(ExpandGlobalGraph, LiftedPeerTargetsAreNotRoadmapEvidenceOrRendezvous) {
  Roadmap scene;
  scene.global.getVertex(0)->type = VertexType::kVisited;
  auto* target = new Vertex(scene.global.generateVertexID(), StateVec(30, 0, 0, 0));
  target->lifted_peer_target = true;
  scene.global.addVertex(target);
  Vertex* nearest = nullptr;
  ASSERT_TRUE(scene.global.getNearestVertex(&target->state, &nearest));
  EXPECT_EQ(nearest->id, 0);
  scene.global.rebuildNearestIndex();
  ASSERT_TRUE(scene.global.getNearestVertex(&target->state, &nearest));
  EXPECT_EQ(nearest->id, 0);
  mgg::RandomSampler sampler = boxSampler(10.0);
  mgg::RobotStateHistory history;
  const auto report = mgg::expandGlobalGraph(scene.global, scene.ctx, sampler, history, nullptr, 0.0);
  EXPECT_EQ(report.unvisited_vertices, 0);
  EXPECT_EQ(report.clusters, 0);
}

TEST(ExpandGlobalGraph, TypesNewVerticesAsFrontiersWhenTheirGainSaysSo) {
  ExpansionScene scene;
  mgg::RandomSampler sampler = boxSampler(10.0);
  const auto gain = [](Vertex& vertex) {
    vertex.vol_gain.gain = 12.0;
    vertex.vol_gain.is_frontier = true;
  };
  const mgg::GlobalGraphExpansionReport report = mgg::expandGlobalGraph(
      scene.fixture.global, scene.fixture.ctx, sampler, scene.history, gain,
      0.02);
  ASSERT_GT(report.vertices_added, 0);
  EXPECT_EQ(report.frontiers_added, report.vertices_added);
  for (const auto& entry : scene.fixture.global.vertices_map_) {
    if (entry.first <= 1) continue;
    EXPECT_EQ(entry.second->type, VertexType::kFrontier);
    EXPECT_DOUBLE_EQ(entry.second->vol_gain.gain, 12.0);
  }
}

TEST(ExpandGlobalGraph, SkipsSamplesNearVerticesRecordedStatesOrFrontiers) {
  // A box small enough that every sample lies within kSparseRadius of the
  // cluster's own vertex: nothing is offered to expandGraph.
  {
    ExpansionScene scene;
    mgg::RandomSampler sampler = boxSampler(2.0);
    const mgg::GlobalGraphExpansionReport report = mgg::expandGlobalGraph(
        scene.fixture.global, scene.fixture.ctx, sampler, scene.history,
        nullptr, 0.005);
    EXPECT_GE(report.passes, 1);
    EXPECT_EQ(report.samples, 0);
    EXPECT_EQ(report.vertices_added, 0);
    EXPECT_EQ(scene.fixture.global.getNumVertices(), 2);
  }
  // The robot has already driven through the box: states recorded every
  // metre or so leave no sample farther than kSparseRadius from one.
  {
    ExpansionScene scene;
    for (double x = 15.0; x <= 45.0 + 1e-9; x += 5.0) {
      for (double y = -15.0; y <= 15.0 + 1e-9; y += 5.0) {
        scene.history.addState(StateVec(x, y, 0.0, 0.0));
      }
    }
    mgg::RandomSampler sampler = boxSampler(10.0);
    const mgg::GlobalGraphExpansionReport report = mgg::expandGlobalGraph(
        scene.fixture.global, scene.fixture.ctx, sampler, scene.history,
        nullptr, 0.005);
    EXPECT_GE(report.passes, 1);
    EXPECT_EQ(report.samples, 0);
    EXPECT_EQ(scene.fixture.global.getNumVertices(), 2);
  }
  // Frontiers around the box: no sample lies farther than
  // kOverlappedFrontierRadius from one, so none is expanded and the
  // frontiers keep the space to themselves.
  {
    ExpansionScene scene;
    for (double x = 15.0; x <= 45.0 + 1e-9; x += 5.0) {
      for (double y = -15.0; y <= 15.0 + 1e-9; y += 5.0) {
        if (std::abs(x - 30.0) < 1e-9 && std::abs(y) < 1e-9) continue;
        scene.fixture.add(scene.fixture.global, StateVec(x, y, 0.0, 0.0),
                          nullptr, VertexType::kFrontier);
      }
    }
    const int before = scene.fixture.global.getNumVertices();
    mgg::RandomSampler sampler = boxSampler(10.0);
    const mgg::GlobalGraphExpansionReport report = mgg::expandGlobalGraph(
        scene.fixture.global, scene.fixture.ctx, sampler, scene.history,
        nullptr, 0.005);
    EXPECT_EQ(report.unvisited_vertices, 1);
    EXPECT_GE(report.passes, 1);
    EXPECT_EQ(report.samples, 0);
    EXPECT_EQ(scene.fixture.global.getNumVertices(), before);
  }
}

TEST(ExpandGlobalGraph, TimeBudgetBoundsTheWork) {
  // Zero budget: the clusters are formed but no pass is made (rrg.cpp:2613).
  {
    ExpansionScene scene;
    mgg::RandomSampler sampler = boxSampler(10.0);
    const mgg::GlobalGraphExpansionReport report = mgg::expandGlobalGraph(
        scene.fixture.global, scene.fixture.ctx, sampler, scene.history,
        nullptr, 0.0);
    EXPECT_EQ(report.clusters, 1);
    EXPECT_EQ(report.passes, 0);
    EXPECT_EQ(report.samples, 0);
    EXPECT_EQ(scene.fixture.global.getNumVertices(), 2);
  }
  // A budget: passes are made while it lasts, and the run ends soon after.
  // The bound is loose because a pass over one cluster in open space takes
  // microseconds, so the run cannot be timed to the millisecond.
  {
    ExpansionScene scene;
    mgg::RandomSampler sampler = boxSampler(10.0);
    const double budget = 0.02;
    const mgg::GlobalGraphExpansionReport report = mgg::expandGlobalGraph(
        scene.fixture.global, scene.fixture.ctx, sampler, scene.history,
        nullptr, budget);
    EXPECT_GE(report.passes, 2);
    EXPECT_GE(report.elapsed_s, budget);
    EXPECT_LT(report.elapsed_s, 1.0);
  }
}

TEST(ExpandGlobalGraph, HistoryAnswersRangeQueries) {
  mgg::RobotStateHistory history;
  std::vector<const StateVec*> found;
  EXPECT_FALSE(history.getNearestStates(StateVec::Zero(), 100.0, &found));
  for (int i = 0; i < 300; ++i) {
    history.addState(StateVec(i * 1.0, 0.0, 0.0, 0.0));
  }
  EXPECT_EQ(history.size(), 300u);
  ASSERT_TRUE(history.getNearestStates(StateVec(10.0, 0.0, 0.0, 0.0), 2.5,
                                       &found));
  EXPECT_EQ(found.size(), 5u);
  for (const StateVec* state : found) {
    EXPECT_LE(std::abs(state->x() - 10.0), 2.5);
  }
  EXPECT_FALSE(history.getNearestStates(StateVec(500.0, 0.0, 0.0, 0.0), 2.5,
                                        &found));
  history.reset();
  EXPECT_EQ(history.size(), 0u);
  EXPECT_FALSE(history.getNearestStates(StateVec(10.0, 0.0, 0.0, 0.0), 2.5,
                                        &found));
}

TEST(SampleVertex, DrawsAFreeStateInTheBoxAroundTheRoot) {
  Roadmap open;
  mgg::RandomSampler sampler = boxSampler(3.0);
  const StateVec root(30.0, 40.0, 0.0, 0.0);
  for (int i = 0; i < 50; ++i) {
    Vertex vertex(-1, StateVec::Zero());
    ASSERT_TRUE(mgg::sampleVertex(sampler, root, open.ctx, vertex));
    EXPECT_LE(std::abs(vertex.state.x() - root.x()), 3.0);
    EXPECT_LE(std::abs(vertex.state.y() - root.y()), 3.0);
    EXPECT_DOUBLE_EQ(vertex.state.z(), 0.0);
    EXPECT_FALSE(vertex.is_hanging);
  }
  // Every draw of the box lands in occupied space: no vertex.
  Roadmap blocked(0.0);
  Vertex vertex(-1, StateVec::Zero());
  EXPECT_FALSE(mgg::sampleVertex(sampler, StateVec(0.0, 10.0, 0.0, 0.0),
                                 blocked.ctx, vertex));
}

TEST(OdometryIngestion, EventE1MarksVerticesWithinThreeMetresVisited) {
  // rrg.cpp:5279 and 5285: every kMinLength of travel, the vertices within
  // kUpdateRadius of the robot are visited, frontiers included.
  Roadmap fixture;
  Vertex* previous = fixture.global.getVertex(0);
  for (int x = 1; x <= 6; ++x) {
    previous = fixture.add(fixture.global, StateVec(x, 0.0, 0.0, 0.0),
                           previous,
                           x == 2 ? VertexType::kFrontier
                                  : VertexType::kUnvisited);
  }
  StateVec robot(0.0, 0.0, 0.0, 0.0);
  fixture.global.updateVertexTypeInRange(robot, 3.0);
  for (int x = 0; x <= 6; ++x) {
    const Vertex* vertex = fixture.nearest(Eigen::Vector3d(x, 0.0, 0.0));
    ASSERT_NE(vertex, nullptr);
    EXPECT_EQ(vertex->type, x <= 3 ? VertexType::kVisited
                                   : VertexType::kUnvisited)
        << "x = " << x;
  }
}

TEST(OdometryIngestion, ExpandGraphWiresTheOdometryStateToEveryReachableNeighbour) {
  // rrg.cpp:5263: the robot's state joins the global graph through
  // expandGraph, which in graph mode adds an edge to every vertex within
  // nearest_range it can reach, not only to the nearest one.
  struct Wiring {
    bool to_root = false;
    bool to_side = false;
  };
  const auto run = [](Roadmap& fixture) {
    fixture.planning.nearest_range = 1.5;
    Vertex* root = fixture.global.getVertex(0);
    Vertex* side = fixture.add(fixture.global, StateVec(0.0, 1.0, 0.0, 0.0),
                               root);
    mgg::ExpandGraphReport rep;
    Vertex state(-1, StateVec(1.0, 0.4, 0.0, 0.0));
    mgg::expandGraph(fixture.global, state, rep, fixture.ctx);
    EXPECT_EQ(rep.status, mgg::ExpandGraphStatus::kSuccess);
    EXPECT_EQ(rep.num_vertices_added, 1);
    Wiring wiring;
    if (rep.vertex_added != nullptr) {
      EXPECT_EQ(rep.vertex_added->parent, root);
      wiring.to_root =
          fixture.global.graph_->edgeExists(rep.vertex_added->id, root->id);
      wiring.to_side =
          fixture.global.graph_->edgeExists(rep.vertex_added->id, side->id);
    }
    return wiring;
  };
  // Nearest is the root (1.08 m); the side vertex (1.17 m) is in range too.
  Roadmap open;
  const Wiring meshed = run(open);
  EXPECT_TRUE(meshed.to_root);
  EXPECT_TRUE(meshed.to_side);
  EXPECT_EQ(open.global.getNumEdges(), 3);
  // A thin wall between the state and the side vertex: only the root edge.
  Roadmap walled;
  SlabSpace wall(0.7, 0.8);
  walled.ctx.map = &wall;
  const Wiring chained = run(walled);
  EXPECT_TRUE(chained.to_root);
  EXPECT_FALSE(chained.to_side);
  EXPECT_EQ(walled.global.getNumEdges(), 2);
}

/// A Bunker on mapped level ground (0.2 m columns, top at z = 0) over
/// x in [-2, 14) and y in [-2, 4). `obstacle` raises chosen columns: a
/// rock, or a wall. Keyframes are base poses 0.1 m above the ground.
struct TrajectoryScene {
  using Tops = std::map<std::pair<std::int64_t, std::int64_t>, double>;
  using Raise = std::function<double(std::int64_t, std::int64_t)>;

  explicit TrajectoryScene(const Raise& obstacle = nullptr)
      : map(0.2, tops(obstacle)), ground(map, planning_for(planning)) {
    robot.type = RobotType::kGroundRobot;
    robot.size = Eigen::Vector3d(1.023, 0.778, 0.4);
    robot.size_extension.setZero();
    robot.size_extension_min.setZero();
    robot.safety_extension.setZero();
    ctx.map = &map;
    ctx.planning = &planning;
    ctx.robot = &robot;
    ctx.ground = &ground;
    ctx.robot_box_size = robot.getPlanningSize();
    ctx.stop_at_unknown = true;
  }

  static Tops tops(const Raise& obstacle) {
    Tops t;
    for (std::int64_t x = -10; x < 70; ++x) {
      for (std::int64_t y = -10; y < 20; ++y) {
        t[{x, y}] = obstacle ? obstacle(x, y) : 0.0;
      }
    }
    return t;
  }
  static PlanningParams& planning_for(PlanningParams& p) {
    p.rr_mode = mgg::RRModeType::kGraph;
    p.max_ground_height = 0.525;
    p.max_step_height = 0.15;
    p.max_inclination = 0.47;
    p.edge_length_min = 0.05;
    p.edge_length_max = 2.0;
    p.edge_overshoot = 0.0;
    p.nearest_range_min = 0.05;
    p.nearest_range_max = 1.0;
    p.nearest_range_z = 0.15;
    p.max_footprint_tilt = 20.0 * M_PI / 180.0;
    p.max_footprint_step = 0.10;
    return p;
  }

  /// Base poses every 0.3 m from (x0, y) to (x1, y), level.
  static void drive(std::vector<TrajectoryKeyframe>& keyframes, double x0,
                    double x1, double y) {
    const int steps = static_cast<int>(std::round(std::abs(x1 - x0) / 0.3));
    for (int i = 0; i <= steps; ++i) {
      TrajectoryKeyframe keyframe;
      keyframe.pose = StateVec(x0 + (x1 - x0) * i / steps, y, 0.1, 0.0);
      keyframes.push_back(keyframe);
    }
  }

  mgg::RoadmapRebuildReport rebuild(
      const std::vector<TrajectoryKeyframe>& keyframes) {
    mgg::RoadmapRebuildParams params;
    params.vertex_spacing = 1.0;
    params.max_offset = 0.8;
    params.link_radius = 2.0;
    return mgg::rebuildRoadmapFromTrajectory(graph, keyframes, ctx, params);
  }

  Vertex* vertexNear(double x, double y, double within) {
    Vertex* best = nullptr;
    double best_d = within;
    for (auto& [id, vertex] : graph.vertices_map_) {
      (void)id;
      const double d = std::hypot(vertex->state.x() - x, vertex->state.y() - y);
      if (d <= best_d) {
        best_d = d;
        best = vertex;
      }
    }
    return best;
  }

  bool reachable(int from, int to) {
    ShortestPathsReport rep;
    if (!graph.findShortestPaths(from, rep)) return false;
    const auto parent = rep.parent_id_map.find(to);
    return parent != rep.parent_id_map.end() && parent->second != to;
  }

  RobotParams robot;
  PlanningParams planning;
  mgg_test::TerrainFixture map;
  mgg::GroundProjection ground;
  ExpandContext ctx;
  GraphManager graph;
};

/// A 0.3 m rock across x in [4.0, 4.4), from y = -2 up to y = 0.8.
double rockUpToY08(std::int64_t x, std::int64_t y) {
  return (x == 20 || x == 21) && y < 4 ? 0.3 : 0.0;
}

TEST(RebuildRoadmapFromTrajectory, AChainFromHomeWithVertexZeroAtHome) {
  // An MGG restart re-seeded the graph where the robot stood (run 5,
  // 2026-09-25): the rebuild puts vertex 0 back at home and chains the
  // track to where the robot is now, a vertex per metre or so: keyframes
  // 0.3 m apart are kept at x = 0, 1.2, 2.4, ... 8.4 and at 9.0.
  TrajectoryScene scene;
  std::vector<TrajectoryKeyframe> keyframes;
  TrajectoryScene::drive(keyframes, 0.0, 9.0, 0.0);
  const mgg::RoadmapRebuildReport report = scene.rebuild(keyframes);

  EXPECT_TRUE(report.home_supported);
  EXPECT_EQ(report.keyframes, static_cast<int>(keyframes.size()));
  EXPECT_EQ(report.unsupported_keyframes, 0);
  EXPECT_EQ(report.vertices, 9);
  EXPECT_EQ(report.offset_vertices, 0);
  EXPECT_EQ(report.chain_edges, 8);
  EXPECT_EQ(report.chain_edges_refused, 0);
  EXPECT_EQ(report.components, 1);
  EXPECT_EQ(report.home_component_vertices, report.vertices);
  const Vertex* home = scene.graph.getVertex(0);
  ASSERT_NE(home, nullptr);
  EXPECT_NEAR(home->state.x(), 0.0, 1e-9);
  EXPECT_NEAR(home->state.y(), 0.0, 1e-9);
  EXPECT_NEAR(home->state.z(), 0.525, 1e-6);
  EXPECT_EQ(home->type, VertexType::kVisited);
  // The latest keyframe is always kept: it is where the robot is.
  Vertex* now = scene.vertexNear(9.0, 0.0, 1e-6);
  ASSERT_NE(now, nullptr);
  EXPECT_TRUE(scene.reachable(0, now->id));
}

TEST(RebuildRoadmapFromTrajectory, ASegmentOverARockIsDroppedAndSplitsTheGraph) {
  // The robot drove over a 0.3 m rock (or was wedged on it): the keyframes
  // there are real poses, but no roadmap edge may cross it, and there is no
  // room beside it, so the graph splits there and the far side is not
  // reachable from home.
  TrajectoryScene scene(rockUpToY08);
  std::vector<TrajectoryKeyframe> keyframes;
  TrajectoryScene::drive(keyframes, 0.0, 9.0, 0.0);
  for (TrajectoryKeyframe& keyframe : keyframes) {
    if (keyframe.pose.x() >= 4.0 && keyframe.pose.x() < 4.4) {
      keyframe.pose.z() = 0.4;
    }
  }
  const mgg::RoadmapRebuildReport report = scene.rebuild(keyframes);

  EXPECT_TRUE(report.home_supported);
  EXPECT_GE(report.chain_edges_refused, 1);
  int refusals = report.chain_refusals_geofence + report.chain_refusals_tilted;
  for (int s = 1; s < 8; ++s) refusals += report.chain_refusals_by_status[s];
  EXPECT_EQ(refusals, report.chain_edges_refused);
  EXPECT_GE(report.components, 2);
  EXPECT_LT(report.home_component_vertices, report.vertices);
  Vertex* now = scene.vertexNear(9.0, 0.0, 1e-6);
  ASSERT_NE(now, nullptr);
  EXPECT_FALSE(scene.reachable(0, now->id));
  // Without the rock the same trajectory is one piece.
  TrajectoryScene flat;
  EXPECT_EQ(flat.rebuild(keyframes).components, 1);
}

TEST(RebuildRoadmapFromTrajectory, APassBackBesideARockJoinsTheTrackRoundIt) {
  // Out over the rock along y = 0, back beside it along y = 1.8: the
  // outward track is split at the rock, but vertices of the two passes
  // within link_radius are joined where their edge passes, so the far side
  // of the rock is reachable from home by the way back.
  TrajectoryScene scene(rockUpToY08);
  std::vector<TrajectoryKeyframe> keyframes;
  TrajectoryScene::drive(keyframes, 0.0, 8.0, 0.0);
  TrajectoryScene::drive(keyframes, 8.0, 0.0, 1.8);
  for (TrajectoryKeyframe& keyframe : keyframes) {
    if (keyframe.pose.x() >= 4.0 && keyframe.pose.x() < 4.4 &&
        keyframe.pose.y() < 1.0) {
      keyframe.pose.z() = 0.4;
    }
  }
  const mgg::RoadmapRebuildReport report = scene.rebuild(keyframes);
  EXPECT_GE(report.chain_edges_refused, 1);
  EXPECT_GT(report.link_edges, 0);
  Vertex* far = scene.vertexNear(7.6, 0.0, 0.7);
  ASSERT_NE(far, nullptr);
  EXPECT_TRUE(scene.reachable(0, far->id));
}

TEST(RebuildRoadmapFromTrajectory, AVertexAgainstAWallMovesOutToWhereTheBoxHasRoom) {
  // From x = 2 on, a 0.6 m wall starts at y = 0.2, and the robot drove
  // along y = 0 with the side of its box 0.19 m into it (a map wall is
  // where the cells are, not where the wall is). The vertices sit out
  // from the wall instead, where the box has room, and the track stays one
  // piece.
  TrajectoryScene scene([](std::int64_t x, std::int64_t y) {
    return x >= 10 && y >= 1 ? 0.6 : 0.0;
  });
  std::vector<TrajectoryKeyframe> keyframes;
  TrajectoryScene::drive(keyframes, 0.0, 9.0, 0.0);
  const mgg::RoadmapRebuildReport report = scene.rebuild(keyframes);
  EXPECT_GT(report.offset_vertices, 0);
  EXPECT_EQ(report.boxed_vertices, 0);
  EXPECT_EQ(report.components, 1);
  EXPECT_EQ(scene.vertexNear(6.0, 0.0, 0.1), nullptr);
  Vertex* now = scene.vertexNear(9.0, -0.3, 0.3);
  ASSERT_NE(now, nullptr);
  EXPECT_TRUE(scene.reachable(0, now->id));
}

TEST(RebuildRoadmapFromTrajectory, WhereTheRobotTippedNoEdgePassesThoughTheMapIsLevel) {
  // Review r0, I-2: the robot tipped 34 degrees nose-up over something the
  // map never observed; the map shows level floor there. The keyframes'
  // pitch is the evidence: they get no vertex, the chain breaks, and no
  // link joins the two sides across that stretch.
  TrajectoryScene scene;
  std::vector<TrajectoryKeyframe> keyframes;
  TrajectoryScene::drive(keyframes, 0.0, 9.0, 0.0);
  int tipped = 0;
  for (TrajectoryKeyframe& keyframe : keyframes) {
    if (keyframe.pose.x() >= 4.0 && keyframe.pose.x() < 4.7) {
      keyframe.pitch = 0.6;
      ++tipped;
    }
  }
  const mgg::RoadmapRebuildReport report = scene.rebuild(keyframes);
  EXPECT_EQ(report.tilted_keyframes, tipped);
  EXPECT_GE(report.chain_refusals_tilted, 1);
  EXPECT_GE(report.components, 2);
  EXPECT_EQ(scene.vertexNear(4.35, 0.0, 0.35), nullptr);
  Vertex* now = scene.vertexNear(9.0, 0.0, 1e-6);
  ASSERT_NE(now, nullptr);
  EXPECT_FALSE(scene.reachable(0, now->id));
  // Level, the same trajectory is one piece.
  for (TrajectoryKeyframe& keyframe : keyframes) keyframe.pitch = 0.0;
  TrajectoryScene level;
  EXPECT_EQ(level.rebuild(keyframes).components, 1);
}

TEST(RebuildRoadmapFromTrajectory, ARobotTippedNowKeepsItsVertexToLeaveFrom) {
  // The latest keyframe is tipped (the robot is tilted where it stands):
  // its vertex stays, with no chain edge into it, and joins the track by
  // its links so the robot's pose can link there.
  TrajectoryScene scene;
  std::vector<TrajectoryKeyframe> keyframes;
  TrajectoryScene::drive(keyframes, 0.0, 6.0, 0.0);
  keyframes.back().roll = 0.55;
  const mgg::RoadmapRebuildReport report = scene.rebuild(keyframes);
  EXPECT_EQ(report.tilted_keyframes, 1);
  EXPECT_EQ(report.chain_refusals_tilted, 1);
  Vertex* now = scene.vertexNear(6.0, 0.0, 1e-6);
  ASSERT_NE(now, nullptr);
  EXPECT_TRUE(scene.reachable(0, now->id));
}

TEST(RebuildRoadmapFromTrajectory, GroundMoreThanAStepAboveTheBaseIsNotTheRobotsGround) {
  // Review r0, M-4: over x in [4.0, 4.4) the ground the probes find is a
  // 0.3 m top, 0.2 m above the keyframes' base: the robot's base was not
  // standing on it (a probe starting inside a table or wall beside it).
  // Those keyframes are left out rather than put on top of it.
  TrajectoryScene scene(rockUpToY08);
  std::vector<TrajectoryKeyframe> keyframes;
  TrajectoryScene::drive(keyframes, 0.0, 9.0, 0.0);
  int under = 0;
  for (const TrajectoryKeyframe& keyframe : keyframes) {
    if (keyframe.pose.x() >= 4.0 && keyframe.pose.x() < 4.4) ++under;
  }
  ASSERT_GT(under, 0);
  const mgg::RoadmapRebuildReport report = scene.rebuild(keyframes);
  EXPECT_EQ(report.unsupported_keyframes, under);
  for (const auto& [id, vertex] : scene.graph.vertices_map_) {
    (void)id;
    EXPECT_LT(vertex->state.z(), 0.6) << "a vertex on top of the rock";
  }
}

TEST(RebuildRoadmapFromTrajectory, ASegmentOverALedgeIsDropped) {
  // Review r0, M-4: from x = 5 the floor is 1 m lower, and the robot went
  // over the edge (robot_0 in run 5, into a pit). The keyframes below are
  // real poses, but no edge joins them to the track above.
  TrajectoryScene scene([](std::int64_t x, std::int64_t) {
    return x >= 25 ? -1.0 : 0.0;
  });
  std::vector<TrajectoryKeyframe> keyframes;
  TrajectoryScene::drive(keyframes, 0.0, 8.0, 0.0);
  for (TrajectoryKeyframe& keyframe : keyframes) {
    if (keyframe.pose.x() >= 5.0) keyframe.pose.z() = -0.9;
  }
  const mgg::RoadmapRebuildReport report = scene.rebuild(keyframes);
  EXPECT_GE(report.chain_edges_refused, 1);
  EXPECT_GE(report.components, 2);
  Vertex* below = scene.vertexNear(8.0, 0.0, 1e-6);
  ASSERT_NE(below, nullptr);
  EXPECT_LT(below->state.z(), 0.0);
  EXPECT_FALSE(scene.reachable(0, below->id));
}

TEST(RebuildRoadmapFromTrajectory, GeofenceRefusalsAreCountedAsSuch) {
  // Review r0, M-5: a keep-out zone across the track refuses the chain
  // there, and the refusals by reason add up to the refusals.
  TrajectoryScene scene;
  mgg::GeofenceManager geofence;
  mgg::Polygon2d zone(std::vector<Eigen::Vector2d>{
      {4.0, -2.5}, {4.6, -2.5}, {4.6, 2.5}, {4.0, 2.5}});
  geofence.addGeofenceArea(zone);
  scene.planning.geofence_checking_enable = true;
  scene.ctx.geofence = &geofence;
  std::vector<TrajectoryKeyframe> keyframes;
  TrajectoryScene::drive(keyframes, 0.0, 9.0, 0.0);
  const mgg::RoadmapRebuildReport report = scene.rebuild(keyframes);
  EXPECT_GE(report.chain_refusals_geofence, 1);
  int by_reason = report.chain_refusals_geofence + report.chain_refusals_tilted;
  for (int s = 1; s < 8; ++s) by_reason += report.chain_refusals_by_status[s];
  EXPECT_EQ(by_reason, report.chain_edges_refused);
}

TEST(RebuildRoadmapFromTrajectory, NothingIsBuiltWithoutGroundUnderHome) {
  // Home off the mapped ground: vertex 0 cannot be placed, so the caller
  // keeps the graph it has.
  TrajectoryScene scene;
  std::vector<TrajectoryKeyframe> keyframes(1);
  keyframes[0].pose = StateVec(-5.0, 0.0, 0.1, 0.0);
  TrajectoryScene::drive(keyframes, 0.0, 3.0, 0.0);
  const mgg::RoadmapRebuildReport report = scene.rebuild(keyframes);
  EXPECT_FALSE(report.home_supported);
  EXPECT_EQ(report.vertices, 0);
  EXPECT_EQ(scene.graph.getNumVertices(), 0);
}

TEST(GraphDeadline, APassedDeadlineCutsALargeSearchShort) {
  // Review r0, I4: the peer diagnoses search with a deadline. On a chain
  // of 500 vertices a deadline already passed stops the search at its
  // first check; none completes it.
  GraphManager graph;
  Vertex* previous = new Vertex(0, StateVec(0.0, 0.0, 0.0, 0.0));
  graph.addVertex(previous);
  for (int i = 1; i < 500; ++i) {
    Vertex* next = new Vertex(i, StateVec(0.5 * i, 0.0, 0.0, 0.0));
    graph.addVertex(next);
    graph.addEdge(previous, next, 0.5);
    previous = next;
  }
  ShortestPathsReport report;
  EXPECT_FALSE(graph.findShortestPaths(0, report,
                                       std::chrono::steady_clock::now()));
  EXPECT_TRUE(report.cut_short);
  EXPECT_FALSE(report.status);
  EXPECT_TRUE(graph.findShortestPaths(
      0, report, std::chrono::steady_clock::now() + std::chrono::hours(1)));
  EXPECT_FALSE(report.cut_short);
  EXPECT_NEAR(report.distance_map.at(499), 249.5, 1e-9);
}

TEST(ConnectGoalThroughLattice, ExpiredRequestBudgetInterruptsBridges) {
  WallWithGap map;
  GoalLatticeScene scene(map);
  // No sweep: this exercises the bridge loop, not lattice cancellation.
  scene.fixture.planning.num_vertices_max = 1;
  mgg::GoalLatticeReport report;
  mgg::PlanningCancellationScope budget([&] { return report.passes > 0; });
  EXPECT_THROW(mgg::connectGoalThroughLattice(
      scene.fixture.global, StateVec(3.0, 0.5, 0, 0), scene.grid,
      scene.fixture.ctx, 0.0, nullptr, &report), mgg::PlanningInterrupted);
}

/// Open space the map has observed only up to x = observed_x, as a map
/// lagging the flight: unknown beyond, until the map catches up.
class LaggingSpace : public OpenSpace {
 public:
  VoxelStatus getVoxelStatus(const Eigen::Vector3d& p) const override {
    return p.x() <= observed_x ? VoxelStatus::kFree : VoxelStatus::kUnknown;
  }
  double observed_x = 1e9;
};

/// Samples poses every `step` along x from x0 to x1 (facing +x, or -x
/// when x1 < x0), one per 0.25 s from `stamp_s` on; returns the last stamp.
double flyAlongX(mgg::FlownTrail& trail, const mgg::FlownTrailParams& params,
                 double x0, double x1, double stamp_s, double step = 0.25) {
  const double yaw = x1 < x0 ? M_PI : 0.0;
  const int steps = static_cast<int>(std::round(std::abs(x1 - x0) / step));
  for (int k = 0; k <= steps; ++k) {
    const double x = x0 + (x1 - x0) * k / std::max(steps, 1);
    stamp_s += 0.25;
    mgg::sampleFlownPose(trail, StateVec(x, 0.0, 0.0, yaw), stamp_s, params);
  }
  return stamp_s;
}

TEST(FlownTrail, APoseIsSampledEverySpacingOfFlightOrTurnOfHeading) {
  mgg::FlownTrail trail;
  const mgg::FlownTrailParams params;  // 1 m, 30 degrees
  EXPECT_TRUE(mgg::sampleFlownPose(trail, StateVec(0, 0, 0, 0), 1.0, params));
  EXPECT_FALSE(mgg::sampleFlownPose(trail, StateVec(0.5, 0, 0, 0), 1.5, params));
  EXPECT_TRUE(mgg::sampleFlownPose(trail, StateVec(1.0, 0, 0, 0), 2.0, params));
  EXPECT_FALSE(mgg::sampleFlownPose(trail, StateVec(1.2, 0, 0, 0.4), 2.2, params));
  EXPECT_TRUE(mgg::sampleFlownPose(trail, StateVec(1.2, 0, 0, 0.6), 2.4, params));
  // The same heading, wrapped round.
  EXPECT_FALSE(mgg::sampleFlownPose(
      trail, StateVec(1.2, 0, 0, 0.6 - 2.0 * M_PI + 0.1), 2.6, params));
  ASSERT_EQ(trail.pending.size(), 3u);
  EXPECT_NEAR(trail.pending.back().stamp_s, 2.4, 1e-12);
}

TEST(FlownTrail, BreadcrumbsChainWhereTheRobotFlewAndAreNoFrontiers) {
  Roadmap fixture;
  mgg::FlownTrail trail;
  const mgg::FlownTrailParams params;
  double stamp = flyAlongX(trail, params, 0.0, 5.0, 0.0);
  mgg::FlownTrailReport report = mgg::addFlownBreadcrumbs(
      fixture.global, trail, fixture.ctx, params, stamp);
  // Its first sample is home, where the chain starts.
  EXPECT_EQ(report.merged, 1);
  EXPECT_EQ(report.added, 5);
  EXPECT_EQ(report.chain_edges, 5);
  EXPECT_TRUE(trail.pending.empty());
  EXPECT_EQ(fixture.global.getNumVertices(), 6);
  EXPECT_EQ(fixture.global.getNumEdges(), 5);
  for (int i = 1; i <= 5; ++i) {
    const Vertex* crumb = fixture.nearest(Eigen::Vector3d(i, 0.0, 0.0));
    ASSERT_NE(crumb, nullptr) << i;
    EXPECT_EQ(crumb->type, VertexType::kVisited);
    EXPECT_FALSE(crumb->vol_gain.is_frontier);
  }
  EXPECT_NEAR(fixture.distanceFromRoot(
                  fixture.nearest(Eigen::Vector3d(5.0, 0.0, 0.0))->id),
              5.0, 1e-9);
  // Flown back the same way, it adds nothing: every sample is a breadcrumb.
  stamp = flyAlongX(trail, params, 5.0, 0.0, stamp);
  report = mgg::addFlownBreadcrumbs(fixture.global, trail, fixture.ctx,
                                    params, stamp);
  EXPECT_EQ(report.added, 0);
  EXPECT_GT(report.merged, 0);
  EXPECT_EQ(fixture.global.getNumVertices(), 6);
  EXPECT_EQ(fixture.global.getNumEdges(), 5);
  EXPECT_EQ(trail.head_vertex_id, 0);
}

TEST(FlownTrail, SamplesTheMapHasNotObservedWaitForItThenChain) {
  Roadmap fixture;
  LaggingSpace lagging;
  lagging.observed_x = 1.5;
  fixture.ctx.map = &lagging;
  mgg::FlownTrail trail;
  const mgg::FlownTrailParams params;
  const double stamp = flyAlongX(trail, params, 0.0, 4.0, 0.0);
  mgg::FlownTrailReport report = mgg::addFlownBreadcrumbs(
      fixture.global, trail, fixture.ctx, params, stamp);
  EXPECT_TRUE(report.waiting);
  EXPECT_EQ(report.added, 1);
  EXPECT_EQ(trail.pending.size(), 3u);
  EXPECT_EQ(fixture.global.getNumVertices(), 2);
  // The map catches up: the chain goes on where it stopped.
  lagging.observed_x = 10.0;
  report = mgg::addFlownBreadcrumbs(fixture.global, trail, fixture.ctx,
                                    params, stamp + 1.0);
  EXPECT_FALSE(report.waiting);
  EXPECT_EQ(report.added, 3);
  EXPECT_EQ(report.chain_edges, 3);
  EXPECT_TRUE(trail.pending.empty());
  EXPECT_NEAR(fixture.distanceFromRoot(
                  fixture.nearest(Eigen::Vector3d(4.0, 0.0, 0.0))->id),
              4.0, 1e-9);
}

TEST(FlownTrail, ASampleNeverObservedIsGivenUpAndTheChainRejoinsWhereItCan) {
  Roadmap fixture;
  LaggingSpace lagging;
  lagging.observed_x = 1.5;
  fixture.ctx.map = &lagging;
  mgg::FlownTrail trail;
  const mgg::FlownTrailParams params;
  double stamp = flyAlongX(trail, params, 0.0, 3.0, 0.0);
  mgg::FlownTrailReport report = mgg::addFlownBreadcrumbs(
      fixture.global, trail, fixture.ctx, params, stamp);
  ASSERT_TRUE(report.waiting);
  ASSERT_EQ(trail.pending.size(), 2u);
  // Still unobserved past their patience: given up, the chain broken, and
  // nothing stored for them.
  stamp += params.patience_s + 1.0;
  report = mgg::addFlownBreadcrumbs(fixture.global, trail, fixture.ctx,
                                    params, stamp);
  EXPECT_EQ(report.expired, 2);
  EXPECT_FALSE(report.waiting);
  EXPECT_TRUE(trail.pending.empty());
  EXPECT_EQ(trail.head_vertex_id, -1);
  EXPECT_EQ(fixture.global.getNumVertices(), 2);
  // Observed now, but 3.5 m from the graph, beyond any link: no island of
  // breadcrumbs is started there.
  lagging.observed_x = 10.0;
  mgg::sampleFlownPose(trail, StateVec(5.0, 0.0, 0.0, 0.0), stamp, params);
  report = mgg::addFlownBreadcrumbs(fixture.global, trail, fixture.ctx,
                                    params, stamp);
  EXPECT_TRUE(report.waiting);
  report = mgg::addFlownBreadcrumbs(fixture.global, trail, fixture.ctx,
                                    params, stamp + params.patience_s + 1.0);
  EXPECT_EQ(report.expired, 1);
  EXPECT_EQ(fixture.global.getNumVertices(), 2);
  // Within an edge of the graph, the next sample joins it there.
  stamp += params.patience_s + 2.0;
  mgg::sampleFlownPose(trail, StateVec(2.5, 0.0, 0.0, M_PI), stamp, params);
  report = mgg::addFlownBreadcrumbs(fixture.global, trail, fixture.ctx,
                                    params, stamp);
  EXPECT_EQ(report.joined, 1);
  EXPECT_EQ(report.added, 1);
  EXPECT_EQ(fixture.global.getNumVertices(), 3);
  const Vertex* joined = fixture.nearest(Eigen::Vector3d(2.5, 0.0, 0.0));
  ASSERT_NE(joined, nullptr);
  EXPECT_EQ(trail.head_vertex_id, joined->id);
  EXPECT_EQ(joined->type, VertexType::kVisited);
  EXPECT_NEAR(fixture.distanceFromRoot(joined->id), 2.5, 1e-9);
}

TEST(FlownTrail, AnEdgeThroughAWallIsNeverStored) {
  // An odometry jump across a wall: the robot did not fly through it.
  Roadmap fixture;
  SlabSpace wall(0.4, 0.6);
  fixture.ctx.map = &wall;
  mgg::FlownTrail trail;
  const mgg::FlownTrailParams params;
  mgg::sampleFlownPose(trail, StateVec(0.0, 0.0, 0.0, 0.0), 1.0, params);
  mgg::sampleFlownPose(trail, StateVec(0.0, 1.0, 0.0, 0.0), 2.0, params);
  mgg::FlownTrailReport report = mgg::addFlownBreadcrumbs(
      fixture.global, trail, fixture.ctx, params, 2.0);
  EXPECT_EQ(report.merged, 1);
  EXPECT_GT(report.refused, 0);
  EXPECT_TRUE(report.waiting);
  report = mgg::addFlownBreadcrumbs(fixture.global, trail, fixture.ctx,
                                    params, 2.0 + params.patience_s + 1.0);
  EXPECT_EQ(report.expired, 1);
  EXPECT_EQ(fixture.global.getNumVertices(), 1);
  EXPECT_EQ(fixture.global.getNumEdges(), 0);
}

TEST(FlownTrail, TooManyWaitingSamplesAreGivenUpOldestFirst) {
  Roadmap fixture;
  LaggingSpace lagging;
  lagging.observed_x = 0.5;
  fixture.ctx.map = &lagging;
  mgg::FlownTrail trail;
  mgg::FlownTrailParams params;
  params.max_pending = 4;
  const double stamp = flyAlongX(trail, params, 0.0, 6.0, 0.0);
  const mgg::FlownTrailReport report = mgg::addFlownBreadcrumbs(
      fixture.global, trail, fixture.ctx, params, stamp);
  EXPECT_TRUE(report.waiting);
  EXPECT_EQ(report.expired, 3);  // bounded before even merging the root sample
  ASSERT_EQ(trail.pending.size(), 4u);
  EXPECT_NEAR(trail.pending.front().pose.x(), 3.0, 1e-9);
}

TEST(FlownTrail, ATrailAddsAtMostItsCapThenOnlyMerges) {
  Roadmap fixture;
  mgg::FlownTrail trail;
  mgg::FlownTrailParams params;
  params.max_vertices = 3;
  double stamp = flyAlongX(trail, params, 0.0, 6.0, 0.0);
  mgg::FlownTrailReport report = mgg::addFlownBreadcrumbs(
      fixture.global, trail, fixture.ctx, params, stamp);
  EXPECT_EQ(report.added, 3);
  EXPECT_EQ(report.capped, 3);
  EXPECT_EQ(fixture.global.getNumVertices(), 4);
  // Back over its breadcrumbs it still follows them.
  stamp = flyAlongX(trail, params, 3.0, 0.0, stamp);
  report = mgg::addFlownBreadcrumbs(fixture.global, trail, fixture.ctx,
                                    params, stamp);
  EXPECT_EQ(report.added, 0);
  EXPECT_EQ(report.capped, 0);
  EXPECT_EQ(trail.head_vertex_id, 0);
}

TEST(TransformRoadmap, OwnVerticesTrailAndHistoryMoveRigidlyPeersAndLiftedStay) {
  Roadmap fixture;
  Vertex* root = fixture.global.getVertex(0);
  Vertex* one = fixture.add(fixture.global, StateVec(1, 0, 0, 0), root);
  fixture.add(fixture.global, StateVec(2, 0, 0, 0), one);
  auto* lifted = new Vertex(fixture.global.generateVertexID(), StateVec(3, 3, 1, 0));
  lifted->lifted_peer_target = true;
  fixture.global.addVertex(lifted);
  auto* peer = new Vertex(fixture.global.generateVertexID(), StateVec(5, 5, 0, 0));
  peer->robot_id = 7;
  fixture.global.addNeighbourVertex(peer, 1);
  const double before = fixture.distanceFromRoot(
      fixture.nearest(Eigen::Vector3d(2, 0, 0))->id);

  Eigen::Isometry3d delta = Eigen::Isometry3d::Identity();
  delta.linear() = Eigen::AngleAxisd(M_PI / 2.0, Eigen::Vector3d::UnitZ())
                       .toRotationMatrix();
  delta.translation() = Eigen::Vector3d(1, 2, 0);
  EXPECT_EQ(mgg::transformRoadmap(fixture.global, 0, delta), 3);
  EXPECT_TRUE(fixture.global.getVertex(0)->state.isApprox(
      StateVec(1, 2, 0, M_PI / 2.0), 1e-12));
  const Vertex* far = fixture.nearest(Eigen::Vector3d(1, 4, 0));
  ASSERT_NE(far, nullptr);
  EXPECT_NEAR(far->state[3], M_PI / 2.0, 1e-12);
  fixture.global.setEdgeRecertifier([&](const Vertex& a, const Vertex& b, bool full) {
    mgg::ExpandGraphReport report;
    return mgg::correctedRoadmapEdgeTraversable(fixture.ctx, a, b, full, report);
  });
  EXPECT_NEAR(fixture.distanceFromRoot(far->id), before, 1e-12);
  EXPECT_TRUE(lifted->state.isApprox(StateVec(3, 3, 1, 0)));
  EXPECT_TRUE(peer->state.isApprox(StateVec(5, 5, 0, 0)));
  EXPECT_NE(fixture.nearest(Eigen::Vector3d(5, 5, 0)), nullptr);

  mgg::FlownTrail trail;
  const mgg::FlownTrailParams params;
  mgg::sampleFlownPose(trail, StateVec(1, 0, 0, 0), 1.0, params);
  mgg::transformFlownTrail(trail, delta);
  EXPECT_TRUE(trail.pending.front().pose.isApprox(
      StateVec(1, 3, 0, M_PI / 2.0), 1e-12));
  // The next sample is measured in odometry, which did not move.
  EXPECT_TRUE(trail.last_sample.isApprox(StateVec(1, 0, 0, 0)));

  mgg::RobotStateHistory history;
  history.addState(StateVec(1, 0, 0, 0));
  history.transform(delta);
  std::vector<const StateVec*> found;
  ASSERT_TRUE(history.getNearestStates(StateVec(1, 3, 0, 0), 1e-6, &found));
  EXPECT_EQ(found.size(), 1u);
}

}  // namespace

TEST(RobotStateHistory, InterruptedNeighborResultsUnwindAndCanBeQueriedAgain) {
  mgg::RobotStateHistory history;
  for (int i = 0; i < 64; ++i) history.addState(mgg::StateVec(i, 0, 0, 0));
  std::vector<const mgg::StateVec*> found;
  for (int attempt = 0; attempt < 100; ++attempt) {
    int checkpoints = 0;
    mgg::PlanningCancellationScope scope([&] { return ++checkpoints == 10; });
    EXPECT_THROW(history.getNearestStates(mgg::StateVec::Zero(), 100, &found),
                 mgg::PlanningInterrupted);
  }
  ASSERT_TRUE(history.getNearestStates(mgg::StateVec::Zero(), 100, &found));
  EXPECT_EQ(found.size(), 64u);
}

TEST(FlownTrail, ExpiredSamplesAreNotCertifiedEvenWhenTheMapIsFree) {
  Roadmap fixture;
  mgg::FlownTrail trail;
  mgg::FlownTrailParams params;
  trail.head_vertex_id = 0;
  mgg::sampleFlownPose(trail, StateVec(1, 0, 0, 0), 1, params);
  const auto report = mgg::addFlownBreadcrumbs(
      fixture.global, trail, fixture.ctx, params, 12);
  EXPECT_EQ(report.expired, 1);
  EXPECT_EQ(report.added, 0);
  EXPECT_EQ(trail.head_vertex_id, -1);
  EXPECT_EQ(fixture.global.getNumVertices(), 1);
}

TEST(TransformRoadmap, RollMakesAGroundEdgeTooSteepOnNextSearch) {
  TrajectoryScene scene;
  auto* a = new Vertex(0, StateVec(0, 0, 0.525, 0));
  auto* b = new Vertex(1, StateVec(0, 1.5, 0.525, 0));
  scene.graph.addVertex(a);
  scene.graph.addVertex(b);
  mgg::ExpandGraphReport initial;
  ASSERT_TRUE(mgg::drivenEdgeTraversable(scene.ctx, *a, *b, initial));
  scene.graph.addEdge(a, b, 1.5);
  int full_checks = 0;
  scene.graph.setEdgeRecertifier([&](const Vertex& from, const Vertex& to, bool full) {
    if (full) ++full_checks;
    mgg::ExpandGraphReport report;
    return mgg::correctedRoadmapEdgeTraversable(scene.ctx, from, to, full, report);
  });
  Eigen::Isometry3d delta = Eigen::Isometry3d::Identity();
  delta.linear() = Eigen::AngleAxisd(0.6, Eigen::Vector3d::UnitX()).toRotationMatrix();
  mgg::transformRoadmap(scene.graph, 0, delta);
  // The corrected map must carry the tilted floor too. Endpoint pose tilt
  // alone over an unchanged flat map is no longer a terrain refusal: the
  // shared native window certifies projected ground, not raw pose pairs.
  scene.map = mgg_test::TerrainFixture(0.2, TrajectoryScene::tops(
      [](std::int64_t, std::int64_t y) { return (y + .5) * .2 * std::tan(.6); }));
  EXPECT_FALSE(scene.ground.groundStepsAdmissible(a->state.head<3>(), b->state.head<3>()));
  EXPECT_TRUE(scene.graph.graph_->edgeExists(0, 1));  // lazy, not at correction
  EXPECT_EQ(full_checks, 0);
  EXPECT_FALSE(scene.reachable(0, 1));
  EXPECT_EQ(full_checks, 1);
  EXPECT_FALSE(scene.graph.graph_->edgeExists(0, 1));
  EXPECT_TRUE(scene.graph.edge_map_[0].empty());
  EXPECT_TRUE(scene.graph.edge_map_[1].empty());
}

TEST(TransformRoadmap, YawOnlyChecksGroundClearanceNotTerrain) {
  TrajectoryScene scene;
  auto* a = new Vertex(0, StateVec(0, 0, 0.525, 0));
  auto* b = new Vertex(1, StateVec(1.5, 0, 0.525, 0));
  scene.graph.addVertex(a);
  scene.graph.addVertex(b);
  scene.graph.addEdge(a, b, 1.5);
  int checks = 0;
  scene.graph.setEdgeRecertifier([&](const Vertex& from, const Vertex& to, bool full) {
    ++checks;
    EXPECT_FALSE(full);
    mgg::ExpandGraphReport report;
    return mgg::correctedRoadmapEdgeTraversable(scene.ctx, from, to, full, report);
  });
  Eigen::Isometry3d delta = Eigen::Isometry3d::Identity();
  delta.linear() = Eigen::AngleAxisd(0.3, Eigen::Vector3d::UnitZ()).toRotationMatrix();
  mgg::transformRoadmap(scene.graph, 0, delta);
  EXPECT_EQ(checks, 0);
  EXPECT_TRUE(scene.reachable(0, 1));
  EXPECT_EQ(checks, 1);
  EXPECT_TRUE(scene.reachable(1, 0));
  EXPECT_EQ(checks, 1);
}

TEST(TransformRoadmap, AerialCorrectionResweepsAndRemovesBlockedEdges) {
  Roadmap fixture;
  auto* a = fixture.global.getVertex(0);
  fixture.add(fixture.global, StateVec(1, 0, 0, 0), a);
  int checks = 0;
  fixture.global.setEdgeRecertifier([&](const Vertex& from, const Vertex& to, bool full) {
    ++checks;
    mgg::ExpandGraphReport report;
    return mgg::correctedRoadmapEdgeTraversable(fixture.ctx, from, to, full, report);
  });
  OpenSpace blocked(-1);
  fixture.ctx.map = &blocked;
  mgg::transformRoadmap(fixture.global, 0, Eigen::Isometry3d::Identity());
  ShortestPathsReport rep;
  ASSERT_TRUE(fixture.global.findShortestPaths(rep));
  EXPECT_EQ(checks, 1);
  EXPECT_EQ(rep.parent_id_map.at(1), 1);
  EXPECT_FALSE(fixture.global.graph_->edgeExists(0, 1));
}

TEST(TransformRoadmap, PendingTiltSurvivesALaterGravityPreservingCorrection) {
  Roadmap fixture;
  fixture.add(fixture.global, StateVec(1, 0, 0, 0), fixture.global.getVertex(0));
  bool full_check = false;
  fixture.global.setEdgeRecertifier([&](const Vertex&, const Vertex&, bool full) {
    full_check = full;
    return false;
  });
  Eigen::Isometry3d tilt = Eigen::Isometry3d::Identity();
  tilt.linear() = Eigen::AngleAxisd(0.01, Eigen::Vector3d::UnitX()).toRotationMatrix();
  mgg::transformRoadmap(fixture.global, 0, tilt);
  mgg::transformRoadmap(fixture.global, 0, Eigen::Isometry3d::Identity());
  ShortestPathsReport rep;
  ASSERT_TRUE(fixture.global.findShortestPaths(rep));
  EXPECT_TRUE(full_check);
  EXPECT_EQ(fixture.global.getNumEdges(), 0);
}

TEST(TransformRoadmap, OldRouteExtractionCannotBypassRecertification) {
  Roadmap fixture;
  fixture.add(fixture.global, StateVec(1, 0, 0, 0), fixture.global.getVertex(0));
  ShortestPathsReport rep;
  ASSERT_TRUE(fixture.global.findShortestPaths(rep));
  fixture.global.setEdgeRecertifier([](const Vertex&, const Vertex&, bool) { return false; });
  mgg::transformRoadmap(fixture.global, 0, Eigen::Isometry3d::Identity());
  std::vector<int> route;
  fixture.global.getShortestPath(1, rep, true, route);
  EXPECT_TRUE(route.empty());
  EXPECT_EQ(fixture.global.getNumEdges(), 0);
}

TEST(TransformRoadmap, InterruptedCheckStaysDirtyUntilItCanBeCertified) {
  Roadmap fixture;
  fixture.add(fixture.global, StateVec(1, 0, 0, 0), fixture.global.getVertex(0));
  fixture.global.setEdgeRecertifier([](const Vertex&, const Vertex&, bool) -> bool {
    throw mgg::PlanningInterrupted();
  });
  mgg::transformRoadmap(fixture.global, 0, Eigen::Isometry3d::Identity());
  ShortestPathsReport rep;
  EXPECT_THROW(fixture.global.findShortestPaths(rep), mgg::PlanningInterrupted);
  EXPECT_EQ(fixture.global.getNumEdges(), 1);
  int retried = 0;
  fixture.global.setEdgeRecertifier([&](const Vertex&, const Vertex&, bool) {
    ++retried;
    return false;
  });
  ASSERT_TRUE(fixture.global.findShortestPaths(rep));
  EXPECT_EQ(retried, 1);
  EXPECT_EQ(fixture.global.getNumEdges(), 0);
}

TEST(TransformRoadmap, YawOnlyGroundClearanceRejectsANewObstacle) {
  TrajectoryScene scene;
  Vertex a(0, StateVec(0, 0, 0.525, 0));
  Vertex b(1, StateVec(1.5, 0, 0.525, 0));
  mgg::ExpandGraphReport report;
  ASSERT_TRUE(mgg::correctedRoadmapEdgeTraversable(scene.ctx, a, b, false, report));
  TrajectoryScene obstructed([](std::int64_t, std::int64_t) { return 0.5; });
  EXPECT_FALSE(mgg::correctedRoadmapEdgeTraversable(obstructed.ctx, a, b, false, report));
}

TEST(TransformRoadmap, NonDijkstraRoutesCannotUseAnUncertifiedEdge) {
  for (bool turns : {false, true}) {
    Roadmap fixture;
    fixture.add(fixture.global, StateVec(1, 0, 0, 0), fixture.global.getVertex(0));
    fixture.global.setEdgeRecertifier([](const Vertex&, const Vertex&, bool) { return false; });
    mgg::transformRoadmap(fixture.global, 0, Eigen::Isometry3d::Identity());
    if (turns) {
      const auto routes = mgg::findTurnCompliantRoutes(
          fixture.global, 0.0, 0.8, {1},
          [](const Vertex&) { return true; }, 100);
      EXPECT_TRUE(routes.to.empty());
    } else {
      mgg::NoGoZones zones;
      const auto route = mgg::zoneRespectingRoute(
          fixture.global, 0, 1, Eigen::Vector3d::Zero(), zones);
      EXPECT_TRUE(route.empty());
    }
    EXPECT_FALSE(fixture.global.graph_->edgeExists(0, 1));
    EXPECT_TRUE(fixture.global.edge_map_[0].empty());
  }
}

TEST(TransformRoadmap, ZoneRespectingRouteSkipsANoGoEdgeWithoutRecertifyingIt) {
  // mgg-flown review r1 P2: the certifier meets operator no-go discs (MolaMap
  // applies them to every check), so a dirty edge across a zone certified
  // before the zone step was removed for good. The zone closes it for this
  // search only; once the zone is cleared it routes.
  Roadmap fixture;
  fixture.add(fixture.global, StateVec(2, 0, 0, 0), fixture.global.getVertex(0));
  mgg::NoGoZones zones;
  zones.set({Eigen::Vector2d(1.0, 0.0)}, 0.3);
  int checks = 0;
  fixture.global.setEdgeRecertifier([&](const Vertex& from, const Vertex& to, bool) {
    ++checks;
    return !zones.blocksEdge(from.state.head<3>(), to.state.head<3>(),
                             from.state.head<3>());
  });
  mgg::transformRoadmap(fixture.global, 0, Eigen::Isometry3d::Identity());
  EXPECT_TRUE(mgg::zoneRespectingRoute(fixture.global, 0, 1,
                                       Eigen::Vector3d::Zero(), zones).empty());
  EXPECT_EQ(checks, 0);
  EXPECT_TRUE(fixture.global.graph_->edgeExists(0, 1));
  zones.set({}, 0.3);
  EXPECT_EQ(mgg::zoneRespectingRoute(fixture.global, 0, 1,
                                     Eigen::Vector3d::Zero(), zones).size(), 2u);
  EXPECT_EQ(checks, 1);
  EXPECT_TRUE(fixture.global.graph_->edgeExists(0, 1));
}

TEST(TransformRoadmap, ResetDoesNotReuseDirtyEdgeIds) {
  Roadmap fixture;
  fixture.add(fixture.global, StateVec(1, 0, 0, 0), fixture.global.getVertex(0));
  fixture.global.setEdgeRecertifier([](const Vertex&, const Vertex&, bool) { return false; });
  mgg::transformRoadmap(fixture.global, 0, Eigen::Isometry3d::Identity());
  fixture.global.reset();
  fixture.global.addVertex(new Vertex(0, StateVec::Zero()));
  fixture.add(fixture.global, StateVec(1, 0, 0, 0), fixture.global.getVertex(0));
  EXPECT_NEAR(fixture.distanceFromRoot(1), 1.0, 1e-9);
}
