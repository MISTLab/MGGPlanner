// Tests for the multi-robot graph merge, the part of MGG that makes it
// multi-robot at all. The ROS 1 version had none: exercising it needed two
// simulated robots driving until their graphs overlapped.

#include <cmath>
#include <memory>
#include <vector>

#include <gtest/gtest.h>

#include "mgg_core/graph_merge.h"

namespace {

using mgg::EdgeAdmissibleFn;
using mgg::GraphExchange;
using mgg::GraphExchangeEdge;
using mgg::GraphExchangeVertex;
using mgg::GraphManager;
using mgg::StateVec;
using mgg::StaticPoseSource;
using mgg::Vertex;

/// Our own graph: a chain along +x at y=0. Ids come from the manager, as the
/// planner's do, so merged vertices never reuse one.
void buildOwnGraph(GraphManager& gm, int n = 4) {
  Vertex* prev = nullptr;
  for (int i = 0; i < n; ++i) {
    const int id = i == 0 ? 0 : gm.generateVertexID();
    auto* v = new Vertex(id, StateVec(i * 1.0, 0.0, 0.0, 0.0));
    v->robot_id = 1;
    gm.addVertex(v);
    if (prev != nullptr) gm.addEdge(v, prev, 1.0);
    prev = v;
  }
}

/// Robot 2's graph, expressed in robot 2's own frame.
GraphExchange neighbourGraph(int n = 3, int robot_id = 2) {
  GraphExchange g;
  for (int i = 0; i < n; ++i) {
    GraphExchangeVertex v;
    v.id = i;
    v.robot_id = robot_id;
    v.state = StateVec(i * 1.0, 0.0, 0.0, 0.0);
    g.vertices.push_back(v);
  }
  for (int i = 1; i < n; ++i) {
    g.edges.push_back(GraphExchangeEdge{i - 1, i, 1.0});
  }
  return g;
}

const EdgeAdmissibleFn kAlwaysAdmissible =
    [](const Eigen::Vector3d&, const Eigen::Vector3d&) { return true; };
const EdgeAdmissibleFn kNeverAdmissible =
    [](const Eigen::Vector3d&, const Eigen::Vector3d&) { return false; };

TEST(GraphMerge, WithoutATransformNothingIsMerged) {
  // A SLAM-backed PoseSource has no transform until the robots have seen the
  // same place, which must be a quiet no-op rather than an error.
  GraphManager gm;
  buildOwnGraph(gm);
  StaticPoseSource poses;  // deliberately empty
  const auto r = mergeNeighbourGraph(gm, neighbourGraph(), poses,
                                     kAlwaysAdmissible);
  EXPECT_TRUE(r.transform_unavailable);
  EXPECT_FALSE(r.merged);
  EXPECT_EQ(r.vertices_added, 0);
}

TEST(GraphMerge, MergesWhenGraphsOverlapAndTheEdgeIsDrivable) {
  GraphManager gm;
  buildOwnGraph(gm);
  StaticPoseSource poses;
  poses.setOffset(2, 0.0, 1.0);  // robot 2 sits 1 m to our left

  const int before = gm.getNumVertices();
  const auto r = mergeNeighbourGraph(gm, neighbourGraph(), poses,
                                     kAlwaysAdmissible);
  EXPECT_TRUE(r.merged);
  EXPECT_EQ(r.vertices_added, 3);
  EXPECT_EQ(r.edges_added, 2);
  EXPECT_EQ(r.edges_unresolved, 0);
  EXPECT_GT(gm.getNumVertices(), before);
}

TEST(GraphMerge, NoMergeWhenNoEdgeIsDrivable) {
  // Graphs can overlap in space while a wall stands between them.
  GraphManager gm;
  buildOwnGraph(gm);
  StaticPoseSource poses;
  poses.setOffset(2, 0.0, 1.0);
  const auto r = mergeNeighbourGraph(gm, neighbourGraph(), poses,
                                     kNeverAdmissible);
  EXPECT_FALSE(r.merged);
  EXPECT_EQ(r.vertices_added, 0);
}

TEST(GraphMerge, NoMergeWhenTheNeighbourIsFarAway) {
  GraphManager gm;
  buildOwnGraph(gm);
  StaticPoseSource poses;
  poses.setOffset(2, 1000.0, 1000.0);
  const auto r = mergeNeighbourGraph(gm, neighbourGraph(), poses,
                                     kAlwaysAdmissible);
  EXPECT_FALSE(r.merged);
}

// REGRESSION: the ROS 1 merge resolved edge endpoints with getNeighbourVertex,
// which goes through unordered_map::operator[] and so returns nullptr for an
// unknown id, then handed that to addEdge, which dereferences it. A graph
// message naming a vertex it did not carry was a null dereference. Graphs
// arrive from other robots over a link we do not control.
TEST(GraphMerge, EdgeNamingAnAbsentVertexIsSkippedNotDereferenced) {
  GraphManager gm;
  buildOwnGraph(gm);
  StaticPoseSource poses;
  poses.setOffset(2, 0.0, 1.0);

  GraphExchange g = neighbourGraph();
  g.edges.push_back(GraphExchangeEdge{0, 999, 1.0});  // 999 is not in g

  const auto r = mergeNeighbourGraph(gm, g, poses, kAlwaysAdmissible);
  EXPECT_TRUE(r.merged);
  EXPECT_EQ(r.edges_unresolved, 1);
  EXPECT_EQ(r.edges_added, 2);
}

TEST(GraphMerge, SecondCallUpdatesRatherThanDuplicates) {
  GraphManager gm;
  buildOwnGraph(gm);
  StaticPoseSource poses;
  poses.setOffset(2, 0.0, 1.0);

  mergeNeighbourGraph(gm, neighbourGraph(), poses, kAlwaysAdmissible);
  const int after_first = gm.getNumVertices();

  GraphExchange again = neighbourGraph();
  again.vertices[1].is_frontier = true;  // the neighbour learned something
  const auto r = mergeNeighbourGraph(gm, again, poses, kAlwaysAdmissible);

  EXPECT_TRUE(r.merged);
  EXPECT_EQ(r.vertices_added, 0);
  EXPECT_EQ(r.vertices_updated, 3);
  EXPECT_EQ(gm.getNumVertices(), after_first);
  EXPECT_TRUE(gm.getNeighbourVertex(1, 2)->vol_gain.is_frontier);
}

TEST(GraphMerge, AFrontierItsOwnerDemotedIsNoLongerAFrontierHere) {
  // Review r0, M-1: a merged vertex was only ever promoted to a frontier.
  // When its owner found it surrounded by known space, the receiver kept it
  // as a frontier, and, re-checked on its own map where the owner's
  // explored space is unknown, it stayed one and drew robots there.
  GraphManager gm;
  buildOwnGraph(gm);
  StaticPoseSource poses;
  poses.setOffset(2, 0.0, 1.0);
  GraphExchange first = neighbourGraph();
  first.vertices[2].is_frontier = true;
  mergeNeighbourGraph(gm, first, poses, kAlwaysAdmissible);
  ASSERT_EQ(gm.getNeighbourVertex(2, 2)->type, mgg::VertexType::kFrontier);

  const auto r = mergeNeighbourGraph(gm, neighbourGraph(), poses,
                                     kAlwaysAdmissible);
  EXPECT_TRUE(r.merged);
  EXPECT_EQ(r.vertices_updated, 3);
  EXPECT_EQ(gm.getNeighbourVertex(2, 2)->type, mgg::VertexType::kUnvisited);
  EXPECT_FALSE(gm.getNeighbourVertex(2, 2)->vol_gain.is_frontier);
}

TEST(GraphMerge, TheOwnersVisitedMarkIsKeptBesideTheRoutingType) {
  // Fleet coverage reads where a peer drove (Vertex::owner_visited); the
  // merged vertex's type stays what routing over it needs. The mark
  // follows the owner's latest broadcast, and a sender without the field
  // (visited left false) marks nothing.
  GraphManager gm;
  buildOwnGraph(gm);
  StaticPoseSource poses;
  poses.setOffset(2, 0.0, 1.0);
  GraphExchange first = neighbourGraph();
  first.vertices[1].visited = true;
  first.vertices[2].is_frontier = true;
  mergeNeighbourGraph(gm, first, poses, kAlwaysAdmissible);
  EXPECT_FALSE(gm.getNeighbourVertex(0, 2)->owner_visited);
  EXPECT_TRUE(gm.getNeighbourVertex(1, 2)->owner_visited);
  EXPECT_EQ(gm.getNeighbourVertex(1, 2)->type, mgg::VertexType::kUnvisited);
  EXPECT_EQ(gm.getNeighbourVertex(2, 2)->type, mgg::VertexType::kFrontier);

  GraphExchange second = neighbourGraph();
  second.vertices[0].visited = true;
  mergeNeighbourGraph(gm, second, poses, kAlwaysAdmissible);
  EXPECT_TRUE(gm.getNeighbourVertex(0, 2)->owner_visited);
  EXPECT_FALSE(gm.getNeighbourVertex(1, 2)->owner_visited);
  EXPECT_EQ(gm.getNeighbourVertex(0, 2)->type, mgg::VertexType::kUnvisited);
}

// The ROS 1 offsets translated x and y only, so two robots facing different
// directions merged their graphs rotated. A full transform fixes that.
TEST(GraphMerge, RotationBetweenRobotFramesIsApplied) {
  GraphManager gm;
  buildOwnGraph(gm);

  StaticPoseSource poses;
  Eigen::Isometry3d t = Eigen::Isometry3d::Identity();
  t.linear() = Eigen::Matrix3d(
      Eigen::AngleAxisd(M_PI / 2.0, Eigen::Vector3d::UnitZ()));
  t.translation() = Eigen::Vector3d(0.0, 0.0, 0.0);
  poses.setTransform(2, t);

  const auto r = mergeNeighbourGraph(gm, neighbourGraph(), poses,
                                     kAlwaysAdmissible);
  ASSERT_TRUE(r.merged);
  // Their vertex 2 sat at (2, 0) in their frame; a quarter turn puts it at
  // (0, 2) in ours. The ROS 1 offset-only merge would have left it at (2, 0).
  const Vertex* v = gm.getNeighbourVertex(2, 2);
  ASSERT_NE(v, nullptr);
  EXPECT_NEAR(v->state[0], 0.0, 1e-9);
  EXPECT_NEAR(v->state[1], 2.0, 1e-9);
}

TEST(GraphMerge, ZOffsetIsCarriedThrough) {
  // The ROS 1 merge copied z straight across, ignoring any height difference
  // between the robots' origins.
  GraphManager gm;
  buildOwnGraph(gm);
  StaticPoseSource poses;
  poses.setOffset(2, 0.0, 1.0, 0.5);
  const auto r = mergeNeighbourGraph(gm, neighbourGraph(), poses,
                                     kAlwaysAdmissible);
  ASSERT_TRUE(r.merged);
  EXPECT_NEAR(gm.getNeighbourVertex(0, 2)->state[2], 0.5, 1e-9);
}

TEST(GraphMerge, ExchangedGroundHeightIsPlacedAtTheReceiversDrivingHeight) {
  // A Spot drives 0.5 m above the floor, a Bunker 0.3 m: the neighbour sends
  // ground height and each receiver adds its own driving height.
  GraphManager gm;
  buildOwnGraph(gm);
  StaticPoseSource poses;
  poses.setOffset(2, 0.0, 1.0, 0.2);
  mgg::ReceiverPlatform bunker;
  bunker.driving_height = 0.3;
  const auto r = mergeNeighbourGraph(gm, neighbourGraph(), poses,
                                     kAlwaysAdmissible, 5.0, bunker);
  ASSERT_TRUE(r.merged);
  EXPECT_NEAR(gm.getNeighbourVertex(1, 2)->state[2], 0.5, 1e-9);
}

TEST(GraphMerge, EdgesTooSteepForTheReceiverAreNotTakenOver) {
  // The neighbour climbed a 0.3 m step its platform allows; ours does not.
  GraphManager gm;
  buildOwnGraph(gm);
  StaticPoseSource poses;
  poses.setOffset(2, 0.0, 1.0);
  GraphExchange g = neighbourGraph();
  g.vertices[2].state[2] = 0.3;
  mgg::ReceiverPlatform scout;
  scout.max_step_height = 0.15;
  scout.max_inclination = 0.2;
  const auto r =
      mergeNeighbourGraph(gm, g, poses, kAlwaysAdmissible, 5.0, scout);
  ASSERT_TRUE(r.merged);
  EXPECT_EQ(r.edges_too_steep, 1);
  EXPECT_EQ(r.edges_added, 1);

  // A platform that takes the step keeps the edge.
  GraphManager spot_graph;
  buildOwnGraph(spot_graph);
  mgg::ReceiverPlatform spot;
  spot.max_step_height = 0.35;
  spot.max_inclination = 0.2;
  const auto s = mergeNeighbourGraph(spot_graph, g, poses, kAlwaysAdmissible,
                                     5.0, spot);
  EXPECT_EQ(s.edges_too_steep, 0);
  EXPECT_EQ(s.edges_added, 2);
}

TEST(GraphMerge, IncomingEdgesKeepTheNativeGroundWindowRule) {
  // review-r1 P2: an incoming ground edge is judged by the native two-cell
  // window over straight ground between its vertex ground heights, not by
  // its raw endpoint grade. A Bunker receiver on 0.2 m cells.
  mgg::ReceiverPlatform bunker;
  bunker.max_step_height = 0.15;
  bunker.max_inclination = 27 * M_PI / 180;
  bunker.map_resolution = 0.2;
  // Flat 1 m lead-in, then the edge under test: `run` along, `rise` up.
  const auto too_steep = [](double run, double rise, const mgg::ReceiverPlatform& platform) {
    GraphManager gm;
    buildOwnGraph(gm);
    StaticPoseSource poses;
    poses.setOffset(2, 0.0, 1.0);
    GraphExchange g = neighbourGraph();
    g.vertices[2].state = StateVec(1.0 + run, 0.0, rise, 0.0);
    const auto r = mergeNeighbourGraph(gm, g, poses, kAlwaysAdmissible, 5.0, platform);
    EXPECT_TRUE(r.merged);
    return r.edges_too_steep;
  };
  // Short edge, 0.3 m: a 0.18 m riser is 24.2 degrees over the 0.4 m window
  // (the raw pair grade, 31 degrees, used to refuse it); 0.215 m is 28.3.
  EXPECT_EQ(too_steep(0.3, 0.18, bunker), 0);
  EXPECT_EQ(too_steep(0.3, 0.215, bunker), 1);
  // Long edge, 1 m: a uniform 31 degree climb rises 0.24 m per window and
  // is refused; 24.2 degrees is admitted.
  EXPECT_EQ(too_steep(1.0, 0.6, bunker), 1);
  EXPECT_EQ(too_steep(1.0, 0.45, bunker), 0);
  // Long edge, 2 m, steeper than a 0.2 rad limit: refused only where a
  // window rises past the step, as on mapped ground.
  mgg::ReceiverPlatform gentle = bunker;
  gentle.max_inclination = 0.2;
  EXPECT_EQ(too_steep(2.0, 0.5, gentle), 0);   // 0.10 m per window
  EXPECT_EQ(too_steep(2.0, 0.9, gentle), 1);   // 0.18 m per window
  // Without the receiver's resolution the window is the whole edge.
  mgg::ReceiverPlatform unset = bunker;
  unset.map_resolution = 0.0;
  EXPECT_EQ(too_steep(0.3, 0.18, unset), 1);
}

TEST(GraphMerge, MergedVerticesFollowAMovedTransform) {
  GraphManager gm;
  buildOwnGraph(gm);
  StaticPoseSource poses;
  poses.setOffset(2, 0.0, 1.0);
  mergeNeighbourGraph(gm, neighbourGraph(), poses, kAlwaysAdmissible);
  ASSERT_NEAR(gm.getNeighbourVertex(2, 2)->state[1], 1.0, 1e-9);

  // Below the tolerance nothing moves.
  poses.setOffset(2, 0.0, 1.02);
  auto r = mergeNeighbourGraph(gm, neighbourGraph(), poses, kAlwaysAdmissible);
  EXPECT_EQ(r.vertices_replaced, 0);
  EXPECT_NEAR(gm.getNeighbourVertex(2, 2)->state[1], 1.0, 1e-9);

  // C-SLAM corrected the estimate by 0.5 m: every merged vertex moves, and
  // the nearest-neighbour index follows.
  poses.setOffset(2, 0.0, 1.5);
  r = mergeNeighbourGraph(gm, neighbourGraph(), poses, kAlwaysAdmissible);
  EXPECT_EQ(r.vertices_replaced, 3);
  EXPECT_FALSE(r.neighbour_restarted);
  EXPECT_NEAR(gm.getNeighbourVertex(2, 2)->state[1], 1.5, 1e-9);
  const StateVec probe(2.0, 1.5, 0.0, 0.0);
  Vertex* nearest = nullptr;
  ASSERT_TRUE(gm.getNearestVertexInRange(&probe, 0.01, &nearest));
  EXPECT_EQ(nearest, gm.getNeighbourVertex(2, 2));
}

TEST(GraphMerge, LinksAreJudgedAgainWhereTheTransformMovedTheRoadmap) {
  GraphManager gm;
  buildOwnGraph(gm);
  StaticPoseSource poses;
  poses.setOffset(2, 0.0, 1.0);
  mergeNeighbourGraph(gm, neighbourGraph(), poses, kAlwaysAdmissible);
  mgg::ShortestPathsReport rep;
  const auto reaches = [&gm, &rep](const Vertex* v) {
    gm.findShortestPaths(0, rep);
    const auto parent = rep.parent_id_map.find(v->id);
    return parent != rep.parent_id_map.end() && parent->second != v->id;
  };
  ASSERT_TRUE(reaches(gm.getNeighbourVertex(2, 2)));

  // The corrected transform puts robot 2's roadmap behind a wall: the old
  // links would now cross it, so none survives, and none is made.
  poses.setOffset(2, 0.0, 3.0);
  auto r = mergeNeighbourGraph(gm, neighbourGraph(), poses, kNeverAdmissible);
  EXPECT_EQ(r.vertices_replaced, 3);
  EXPECT_FALSE(r.merged);
  EXPECT_FALSE(reaches(gm.getNeighbourVertex(2, 2)));

  // Once a link is drivable again the roadmap rejoins without duplicates.
  const int vertices = gm.getNumVertices();
  r = mergeNeighbourGraph(gm, neighbourGraph(), poses, kAlwaysAdmissible);
  EXPECT_TRUE(r.merged);
  EXPECT_EQ(r.vertices_added, 0);
  EXPECT_EQ(gm.getNumVertices(), vertices);
  EXPECT_TRUE(reaches(gm.getNeighbourVertex(2, 2)));
}

/// Adjacency entries over the whole graph, both directions of every edge.
std::size_t adjacencyEntries(const GraphManager& gm) {
  std::size_t entries = 0;
  for (const auto& entry : gm.edge_map_) entries += entry.second.size();
  return entries;
}

TEST(GraphMerge, RepeatedReplacementKeepsOneAdjacencyEntryPerEdge) {
  GraphManager gm;
  buildOwnGraph(gm);
  StaticPoseSource poses;
  poses.setOffset(2, 0.0, 1.0);
  mergeNeighbourGraph(gm, neighbourGraph(), poses, kAlwaysAdmissible);
  const std::size_t entries = adjacencyEntries(gm);
  ASSERT_EQ(entries, 2u * static_cast<std::size_t>(gm.getNumEdges()));
  for (int i = 0; i < 4; ++i) {
    poses.setOffset(2, 0.0, i % 2 == 0 ? 1.5 : 1.0);
    const auto r =
        mergeNeighbourGraph(gm, neighbourGraph(), poses, kAlwaysAdmissible);
    ASSERT_EQ(r.vertices_replaced, 3);
    EXPECT_EQ(adjacencyEntries(gm),
              2u * static_cast<std::size_t>(gm.getNumEdges()));
  }
  EXPECT_LE(adjacencyEntries(gm), entries + 4u);
}

TEST(GraphMerge, AnEdgeListedTwiceInASnapshotIsAddedOnce) {
  // Isolates the deduplication: no re-placement or withdrawal cuts edges
  // here, so only addEdges can keep the adjacency lists single. Another
  // sender may list an undirected edge in both directions.
  GraphManager gm;
  buildOwnGraph(gm);
  StaticPoseSource poses;
  poses.setOffset(2, 0.0, 1.0);
  GraphExchange g = neighbourGraph();
  g.edges.push_back(GraphExchangeEdge{1, 0, 1.0});
  g.edges.push_back(GraphExchangeEdge{1, 2, 1.0});
  const auto r = mergeNeighbourGraph(gm, g, poses, kAlwaysAdmissible);
  ASSERT_TRUE(r.merged);
  EXPECT_EQ(adjacencyEntries(gm),
            2u * static_cast<std::size_t>(gm.getNumEdges()));
  mergeNeighbourGraph(gm, g, poses, kAlwaysAdmissible);
  EXPECT_EQ(adjacencyEntries(gm),
            2u * static_cast<std::size_t>(gm.getNumEdges()));
}

TEST(GraphMerge, AnEdgeATiltedTransformMakesTooSteepIsDropped) {
  GraphManager gm;
  buildOwnGraph(gm);
  StaticPoseSource poses;
  poses.setOffset(2, 0.0, 1.0);
  // Robot 2's edge 1-2 rises 0.1 m over 1 m (0.10 rad): within our limits.
  GraphExchange g = neighbourGraph();
  g.vertices[2].state[2] = 0.1;
  mgg::ReceiverPlatform platform;
  platform.max_step_height = 0.05;
  platform.max_inclination = 0.2;
  auto r = mergeNeighbourGraph(gm, g, poses, kAlwaysAdmissible, 5.0, platform);
  ASSERT_TRUE(r.merged);
  ASSERT_EQ(r.edges_too_steep, 0);
  Vertex* one = gm.getNeighbourVertex(1, 2);
  Vertex* two = gm.getNeighbourVertex(2, 2);
  ASSERT_TRUE(gm.graph_->edgeExists(one->id, two->id));

  // C-SLAM's corrected estimate pitches robot 2's frame by 0.15 rad: the
  // same edge now climbs at 0.25 rad, which this robot cannot.
  Eigen::Isometry3d pitched = Eigen::Isometry3d::Identity();
  pitched.linear() =
      Eigen::Matrix3d(Eigen::AngleAxisd(-0.15, Eigen::Vector3d::UnitY()));
  pitched.translation() = Eigen::Vector3d(0.0, 1.0, 0.0);
  poses.setTransform(2, pitched);
  r = mergeNeighbourGraph(gm, g, poses, kAlwaysAdmissible, 5.0, platform);
  EXPECT_GT(r.vertices_replaced, 0);
  EXPECT_EQ(r.edges_too_steep, 1);
  EXPECT_FALSE(gm.graph_->edgeExists(one->id, two->id));
  for (const auto& [other, weight] : gm.edge_map_[one->id]) {
    (void)weight;
    EXPECT_NE(other, two->id);
  }
}

TEST(GraphMerge, ARestartedNeighbourIsCutOutAndMergedAfresh) {
  GraphManager gm;
  buildOwnGraph(gm);
  StaticPoseSource poses;
  poses.setOffset(2, 0.0, 1.0);
  mergeNeighbourGraph(gm, neighbourGraph(), poses, kAlwaysAdmissible);
  const int edges_before = gm.getNumEdges();
  Vertex* old_two = gm.getNeighbourVertex(2, 2);
  ASSERT_NE(old_two, nullptr);

  // Its planner restarted elsewhere: the same ids now name a line along y.
  GraphExchange restarted = neighbourGraph();
  for (auto& v : restarted.vertices) {
    v.state = StateVec(0.0, v.id * 1.0, 0.0, 0.0);
  }
  const auto r =
      mergeNeighbourGraph(gm, restarted, poses, kAlwaysAdmissible);
  EXPECT_TRUE(r.neighbour_restarted);
  EXPECT_TRUE(r.merged);
  EXPECT_TRUE(gm.isRetired(old_two->id));
  // No edge of the old run survives, and the new vertices stand where the
  // new run put them.
  EXPECT_EQ(gm.edge_map_.count(old_two->id), 0u);
  EXPECT_NEAR(gm.getNeighbourVertex(2, 2)->state[1], 3.0, 1e-9);
  EXPECT_NE(gm.getNeighbourVertex(2, 2), old_two);
  EXPECT_LE(gm.getNumEdges(), edges_before + 1);
  // A retired vertex is never a nearest neighbour again.
  const StateVec probe(2.0, 1.0, 0.0, 0.0);
  Vertex* nearest = nullptr;
  ASSERT_TRUE(gm.getNearestVertex(&probe, &nearest));
  EXPECT_NE(nearest, old_two);
}

TEST(GraphMerge, ARestartedNeighboursRootOnlySnapshotRetiresItsOldGraph) {
  GraphManager gm;
  buildOwnGraph(gm);
  StaticPoseSource poses;
  poses.setOffset(2, 0.0, 1.0);
  mergeNeighbourGraph(gm, neighbourGraph(), poses, kAlwaysAdmissible);
  Vertex* old_two = gm.getNeighbourVertex(2, 2);
  ASSERT_NE(old_two, nullptr);

  // Restarted and parked: its snapshot is its new root alone.
  const auto r = mergeNeighbourGraph(gm, neighbourGraph(1), poses,
                                     kAlwaysAdmissible);
  EXPECT_TRUE(r.neighbour_restarted);
  EXPECT_FALSE(r.merged);
  EXPECT_TRUE(gm.isRetired(old_two->id));
  EXPECT_EQ(gm.edge_map_.count(old_two->id), 0u);
}

TEST(GraphMerge, TinyGraphsAreIgnored) {
  GraphManager gm;
  buildOwnGraph(gm, 1);
  StaticPoseSource poses;
  poses.setOffset(2, 0.0, 1.0);
  const auto r = mergeNeighbourGraph(gm, neighbourGraph(), poses,
                                     kAlwaysAdmissible);
  EXPECT_FALSE(r.merged);
}

TEST(GraphMerge, PlanarDriftPreservesInternalPeerEdgesWhenBridgeFails) {
  GraphManager gm;
  buildOwnGraph(gm);
  StaticPoseSource poses;
  poses.setOffset(2, 0.0, 1.0);
  ASSERT_TRUE(
      mergeNeighbourGraph(gm, neighbourGraph(), poses, kAlwaysAdmissible).merged);
  Vertex* p0 = gm.getNeighbourVertex(0, 2);
  Vertex* p1 = gm.getNeighbourVertex(1, 2);
  Vertex* p2 = gm.getNeighbourVertex(2, 2);
  ASSERT_TRUE(gm.graph_->edgeExists(p0->id, p1->id));
  ASSERT_TRUE(gm.graph_->edgeExists(p1->id, p2->id));

  // Pure horizontal drift (> kNeighbourReplaceToleranceM) without tilt change:
  // even if the cross-robot bridge is momentarily refused, the peer's internal
  // roadmap edges stay intact instead of fragmenting to zero edges.
  poses.setOffset(2, 0.0, 3.0);
  const auto r =
      mergeNeighbourGraph(gm, neighbourGraph(), poses, kNeverAdmissible);
  EXPECT_EQ(r.vertices_replaced, 3);
  EXPECT_FALSE(r.merged);
  EXPECT_TRUE(gm.graph_->edgeExists(p0->id, p1->id));
  EXPECT_TRUE(gm.graph_->edgeExists(p1->id, p2->id));
}

}  // namespace
