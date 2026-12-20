// Vertex store for the exploration graphs: owns the vertices, keeps a kd-tree
// for nearest-neighbour lookup, and wraps Graph for shortest paths.
//
// Ported from planner_common/graph_manager.h. Left behind at the ROS
// boundary, where they belong:
//
//   * convertGraphToMsg / convertThisRobotGraphNodesToMsg / convertMsgToGraph
//     and UpdateNeighbourGraph, which all take a planner_msgs::Graph. Section
//     2.2 of ROS2_PORT_PLAN.md keeps the multi-robot exchange as a message and
//     converts at the edge, so the merge stays swappable (DDS today, Zenoh or
//     a radio link on deployment).
//   * saveGraph / loadGraph, which used ros::serialization.
//
// Not carried across at all: existVertexInRange, which the ROS 1 header
// declared but no translation unit defined and nothing called. Reproducing a
// declaration that would fail at link time is not worth it; the same question
// is answered by getNearestVertexInRange.

#ifndef MGG_CORE_GRAPH_MANAGER_H_
#define MGG_CORE_GRAPH_MANAGER_H_

#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include "mgg_kdtree/kdtree.h"

#include "mgg_core/graph.h"
#include "mgg_core/graph_base.h"
#include "mgg_core/types.h"

namespace mgg {

class GraphManager {
 public:
  GraphManager();
  ~GraphManager();

  // Non-copyable: it owns raw Vertex pointers.
  GraphManager(const GraphManager&) = delete;
  GraphManager& operator=(const GraphManager&) = delete;

  /// Drops every vertex and starts a fresh graph.
  void reset();

  void setRobotId(int robot_id);

  int generateVertexID();

  /// Takes ownership: the vertex is deleted by reset() or the destructor.
  /// This was implicit in the ROS 1 class and is easy to get wrong.
  void addVertex(Vertex* v);
  /// Adds a vertex belonging to another robot's graph, keyed by that robot's
  /// own vertex id.
  void addNeighbourVertex(Vertex* v, int neighbour_vertex_id);
  void addEdge(Vertex* v, Vertex* u, double weight);
  void addNeighbourEdge(Vertex* v, Vertex* u, double weight);
  void removeEdge(Vertex* v, Vertex* u);

  /// Replace a vertex pose and rebuild the nearest-neighbour index.
  ///
  /// Vertex states are normally immutable after addVertex().  The trajectory
  /// root is the exception: it is captured before the map sees the floor, then
  /// corrected to driving height once support is observed.  Rebuilding keeps
  /// nearest-neighbour queries consistent with the corrected state.
  bool updateVertexState(int id, const StateVec& state);

  /// Rebuild the nearest-neighbour index after vertex states were changed in
  /// place, once for the whole batch.
  void rebuildNearestIndex();

  /// Removes every edge touching a neighbour's merged vertices, its own and
  /// those joining it to other robots' vertices. Returns how many.
  int cutNeighbourEdges(int robot_id);
  /// Removes only cross-robot bridge edges joining `robot_id`'s vertices to
  /// other robots' vertices, keeping `robot_id`'s internal roadmap edges intact.
  int cutNeighbourBridgeEdges(int robot_id);
  /// Removes only edges installed by an aerial merge, not this robot's
  /// independently checked connections to the neighbour's vertices.
  int cutMergeOwnedEdges(int robot_id);
  /// Quarantines a neighbour's roadmap whose transform was withdrawn: its
  /// edges are cut, its merged flag cleared, and its vertices leave the
  /// nearest-neighbour index and every search (inService) until a merge with
  /// a current transform joins it again (releaseNeighbourGraph). Its vertices
  /// and placement are kept for that merge. Returns the edges cut.
  int disconnectNeighbourGraph(int robot_id);
  /// Ends a quarantine: the neighbour's vertices return to the index.
  void releaseNeighbourGraph(int robot_id);
  bool isQuarantined(int robot_id) const {
    return quarantined_robots_.count(robot_id) > 0;
  }
  /// How many neighbours' roadmaps are quarantined.
  int numQuarantined() const {
    return static_cast<int>(quarantined_robots_.size());
  }
  /// Neither retired nor quarantined: a vertex attachment, expansion and
  /// search may use.
  bool inService(const Vertex& vertex) const {
    return !isRetired(vertex.id) && !isQuarantined(vertex.robot_id);
  }

  /// Cut a neighbour's merged graph out: every edge touching its vertices is
  /// removed, its vertices leave the nearest-neighbour index for good and its
  /// id map and merged flag are forgotten, so its next message merges afresh.
  /// Vertex ids are Boost indices and must stay dense, so the vertices
  /// themselves remain as isolated, visited entries. Returns how many were
  /// retired.
  int retireNeighbourGraph(int robot_id);
  bool isRetired(int id) const { return retired_vertex_ids_.count(id) > 0; }

  int getNumVertices() { return graph_->getNumVertices(); }
  int getNumEdges() { return graph_->getNumEdges(); }

  Vertex* getVertex(int id) { return vertices_map_[id]; }
  Vertex* getNeighbourVertex(int neighbour_vertex_id, int robot_id) {
    return vertex_by_robot_id_[robot_id][neighbour_vertex_id];
  }

  void getLeafVertices(std::vector<Vertex*>& leaf_vertices);
  void findLeafVertices(const ShortestPathsReport& rep);

  bool findShortestPaths(ShortestPathsReport& rep);
  bool findShortestPaths(int source_id, ShortestPathsReport& rep);
  /// Stopped once `deadline` passes: false, rep.cut_short
  /// (Graph::findDijkstraShortestPaths).
  bool findShortestPaths(int source_id, ShortestPathsReport& rep,
                         std::chrono::steady_clock::time_point deadline);
  /// Called lazily for an edge moved by a map correction. The bool requests
  /// full terrain checks; false still requires body clearance. Without a
  /// certifier a dirty edge is unavailable, never trusted implicitly.
  using EdgeRecertifyFn = std::function<bool(const Vertex&, const Vertex&, bool)>;
  void setEdgeRecertifier(EdgeRecertifyFn check) { edge_recertifier_ = std::move(check); }
  void markOwnEdgesForRecertification(int robot_id, bool terrain_changed);
  bool edgeCertified(const Vertex& a, const Vertex& b) const;
  /// Searches defer physical deletion until their adjacency iterators die,
  /// including on cancellation. Failed edges are blocked immediately.
  class EdgeValidationScope {
   public:
    explicit EdgeValidationScope(GraphManager& graph) : graph_(graph) {}
    ~EdgeValidationScope() { graph_.removeRejectedEdges(); }
   private:
    GraphManager& graph_;
  };
  /// Whether the edge between two vertices is closed to every search
  /// (findShortestPaths), though it stays in the graph: an edge through a
  /// no-go zone. An empty function opens them all.
  using EdgeBlockedFn = std::function<bool(const Vertex&, const Vertex&)>;
  void setEdgeBlocked(EdgeBlockedFn blocked);
  /// Whether setEdgeBlocked closes the edge between `a` and `b`: for
  /// searches that walk edge_map_ themselves (findTurnCompliantRoutes).
  bool edgeBlocked(const Vertex& a, const Vertex& b) const {
    return (edge_blocked_ && edge_blocked_(a, b)) || !edgeCertified(a, b);
  }

  void getShortestPath(int target_id, const ShortestPathsReport& rep,
                       bool source_to_target_order, std::vector<int>& path);
  void getShortestPath(int target_id, const ShortestPathsReport& rep,
                       bool source_to_target_order, std::vector<Vertex*>& path);
  void getShortestPath(int target_id, const ShortestPathsReport& rep,
                       bool source_to_target_order,
                       std::vector<Eigen::Vector3d>& path);
  void getShortestPath(int target_id, const ShortestPathsReport& rep,
                       bool source_to_target_order, std::vector<StateVec>& path);
  double getShortestDistance(int target_id, const ShortestPathsReport& rep);
  int getParentIDFromShortestPath(int target_id,
                                  const ShortestPathsReport& rep);

  bool getNearestVertex(const StateVec* state, Vertex** v_res);
  bool getNearestVertexInRange(const StateVec* state, double range,
                               Vertex** v_res);
  bool getNearestVertices(const StateVec* state, double range,
                          std::vector<Vertex*>* v_res);

  void updateVertexTypeInRange(StateVec& state, double range);

  /// Boost.Graph wrapper holding ids and weights.
  std::shared_ptr<Graph> graph_;
  /// Vertex id to vertex.
  std::unordered_map<int, Vertex*> vertices_map_;
  /// id -> [(neighbour id, edge cost)]
  std::map<int, std::vector<std::pair<int, double>>> edge_map_;
  /// Other robots' graphs: robot id -> (their vertex id -> our vertex).
  std::unordered_map<int, std::unordered_map<int, Vertex*>> vertex_by_robot_id_;
  /// Which neighbours' graphs have been merged already.
  std::unordered_map<int, bool> merged_graphs_;
  /// Each merged neighbour vertex's state as the neighbour sent it (its own
  /// frame, ground height), keyed by the neighbour's vertex id. Lets the
  /// merge re-place them when the transform moves and notice when the
  /// neighbour restarted.
  struct NeighbourPlacement {
    std::unordered_map<int, StateVec> sent_states;
    std::set<std::pair<int, int>> merge_owned_edges;
    /// Connection announcement survives a temporarily inadmissible refresh;
    /// retiring the neighbour's old run resets it with the placement.
    bool aerial_connection_announced = false;
    /// Last gravity-up axis under the neighbour's transform, so rigid planar/yaw
    /// drift preserves internal peer edges while tilt changes still re-check grade.
    Eigen::Vector3d placed_up = Eigen::Vector3d::UnitZ();
    bool has_placed_up = false;
  };
  std::unordered_map<int, NeighbourPlacement> neighbour_placements_;

 private:
  /// Puts edge_blocked_ on graph_, which reset() replaces.
  void installEdgeBlocked();
  EdgeBlockedFn edge_blocked_;
  EdgeRecertifyFn edge_recertifier_;
  mutable std::map<std::pair<int, int>, bool> edges_needing_certification_;
  mutable std::set<std::pair<int, int>> rejected_edges_;
  void removeRejectedEdges();
  /// Nearest-neighbour index over the vertices.
  kdtree* kd_tree_ = nullptr;
  int id_count_ = -1;
  int robot_id_ = 0;

  /// Vertices of a neighbour graph cut out by retireNeighbourGraph.
  std::unordered_set<int> retired_vertex_ids_;
  /// Neighbours whose roadmap is quarantined by disconnectNeighbourGraph.
  std::unordered_set<int> quarantined_robots_;

  /// Boost-local id to <subgraph id, vertex id>. Debug aid.
  std::unordered_map<int, std::pair<int, int>> local_id_map_;
};

}  // namespace mgg

#endif  // MGG_CORE_GRAPH_MANAGER_H_
