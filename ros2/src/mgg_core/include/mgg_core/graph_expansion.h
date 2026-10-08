// Connecting a new sample into an exploration graph.
//
// Ported from Rrg::expandGraph (the Vertex& overload, which is the one the
// grid builder uses and the richer of the two: it propagates is_hanging into
// the ground projection).
//
// The ROS 1 function reached into eight Rrg members. Those become an explicit
// ExpandContext, which is what lets the grid builder and the merge be tested
// without a planner object, a map server or a robot.

#ifndef MGG_CORE_GRAPH_EXPANSION_H_
#define MGG_CORE_GRAPH_EXPANSION_H_

#include <Eigen/Dense>

#include <array>
#include <chrono>
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <functional>
#include <optional>
#include <vector>

#include "mgg_core/geofence_manager.h"
#include "mgg_core/departure.h"
#include "mgg_core/graph_base.h"
#include "mgg_core/graph_manager.h"
#include "mgg_core/ground_projection.h"
#include "mgg_core/map_interface.h"
#include "mgg_core/path_selection.h"
#include "mgg_core/params.h"
#include "mgg_core/types.h"

namespace mgg {

/// Ground edge verdicts of one graph build, keyed by every input of the
/// check (both ends, hanging, start height, unknown policy, travel and
/// body size), so the z levels of a lattice column that drop onto the same
/// ground, from the same vertex, are checked once. Valid while the map,
/// the context and the GroundProjection stay as they were: one build,
/// under one map lease, unless a CertificationCache withdraws the verdicts a
/// map change reaches. Root edges bypass this cache: their physical terrain
/// anchor is independent of the keyed collision sweep. Not thread-safe.
class EdgeVerdictCache {
 public:
  /// Elements 0-2 and 3-5 are the exact IEEE-754 bits of the swept start
  /// and end points (CertificationCache decodes them); the rest are policy.
  using Key = std::array<std::int64_t, 12>;
  struct Verdict {
    ProjectedEdgeStatus status = ProjectedEdgeStatus::kAdmissible;
    std::vector<Eigen::Vector3d> projected_edge;
  };
  const Verdict* find(const Key& key) const {
    const auto it = verdicts_.find(key);
    return it == verdicts_.end() ? nullptr : &it->second;
  }
  void add(const Key& key, Verdict verdict) {
    verdicts_.emplace(key, std::move(verdict));
  }
  std::size_t size() const { return verdicts_.size(); }
  /// Erases every verdict whose key satisfies `reached`; returns how many.
  std::size_t eraseIf(const std::function<bool(const Key&)>& reached) {
    std::size_t erased = 0;
    for (auto it = verdicts_.begin(); it != verdicts_.end();) {
      if (reached(it->first)) {
        it = verdicts_.erase(it);
        ++erased;
      } else {
        ++it;
      }
    }
    return erased;
  }
  void clear() { verdicts_.clear(); }

 private:
  struct KeyHash {
    std::size_t operator()(const Key& key) const {
      std::size_t hash = 0;
      for (const std::int64_t part : key) {
        hash ^= std::hash<std::int64_t>()(part) + 0x9e3779b97f4a7c15ULL +
                (hash << 6) + (hash >> 2);
      }
      return hash;
    }
  };
  std::unordered_map<Key, Verdict, KeyHash> verdicts_;
};

/// Everything expandGraph needs from its surroundings.
struct ExpandContext {
  const MapInterface* map = nullptr;
  const PlanningParams* planning = nullptr;
  const RobotParams* robot = nullptr;
  /// Required when robot->type is kGroundRobot.
  const GroundProjection* ground = nullptr;
  /// May be null when planning->geofence_checking_enable is false.
  const GeofenceManager* geofence = nullptr;
  /// Optional. Receives the ground-following polyline of each accepted edge,
  /// which the ROS 1 code always built for RViz. Null skips that work
  /// entirely, which is the common case off-robot.
  GraphManager* projected_graph = nullptr;

  /// Optional. Receives the average inclination of each accepted edge, which
  /// selectBestPath needs for its negative-slope check. Without it that check
  /// falls back to straight-line geometry and misses terrain undulating
  /// between the endpoints.
  EdgeInclinations* inclinations = nullptr;

  /// Optional soft routing cost; never used for physical reach or admission.
  std::function<double(const Eigen::Vector3d&, const Eigen::Vector3d&)> edge_cost;
  /// True only when reversing endpoints preserves edge_cost. This allows
  /// graph wiring to reuse an already inserted parent edge without invoking
  /// the cost callback in the reverse direction. Custom costs default false.
  bool symmetric_edge_cost = false;
  int robot_id = 0;
  /// Planning footprint, i.e. robot->getPlanningSize().
  Eigen::Vector3d robot_box_size = Eigen::Vector3d::Zero();
  /// A hanging root may make one longer candidate connection across a
  /// sensor's near-field ground blind spot. The edge is only topology here;
  /// explicit objectives revalidate it with strict body/unknown checks.
  double hanging_root_edge_length_max = 0.0;
  /// Edges out of that hanging root may meet unknown body volume in the map
  /// cells lying wholly in this disk (orientedBoxPathStatus's
  /// unknown_body_disk); occupied blocks there, and the rest of the swept
  /// body is checked as stop_at_unknown says. The ground local planner sets
  /// it to the applied standing start, whose lidar cannot see the body band
  /// near itself.
  std::optional<StandingStart> hanging_root_unknown_body_disk;
  /// Qualified ground simulation exploration may offer a lattice candidate whose
  /// body volume is partly unobserved. Known occupied volume still rejects
  /// the candidate, and ground projection plus the edge policy remain
  /// mandatory before it can enter the graph. False keeps the hardware and
  /// legacy strict-volume prefilter.
  bool allow_unknown_lattice_body = false;
  /// Ground local lattice only: unknown air may occur above the configured
  /// lidar mounting plane, relative to the planning body centre. Below it
  /// every voxel must be observed. Occupancy and ground support stay strict.
  /// No value preserves the legacy strict/relaxed policy; global contexts
  /// must clear this. Validated sensor configuration is required by the node.
  std::optional<double> unknown_body_above_center;
  /// Pinned-request own-body evidence, never other robots or occupied cells.
  std::shared_ptr<const KnownFreeBodyVolumes> own_body_known_free;
  std::optional<OrientedBox> standing_body;
  /// Unobserved space blocks the candidate's edge and its neighbour edges,
  /// as upstream's expandGraph always had it (stop_at_unknown_voxel true at
  /// rrg.cpp:725, 813 and 820). The local lattice leaves this false and
  /// keeps its own ground unknown policy; aerial edges are always strict.
  /// The global roadmap sets it, so a roadmap
  /// edge is one the map has seen traversable, not one it has not seen.
  bool stop_at_unknown = false;
  /// Qualified simulation bootstrap keeps the physical root at its odometry
  /// height while the first edge is projected. This applies only when vertex
  /// zero is the edge start; all later samples and endpoints remain projected.
  /// Terrain evidence separately uses the unoffset, unclipped root state,
  /// and only when that root is the hanging physical robot.
  bool preserve_hanging_root_start_height = false;
  /// Edges out of vertex zero (the robot) are swept from the edge of the
  /// robot's own footprint: where the robot stands is not an obstacle to it.
  /// Aerial departures allow root-only unknown volume, or backend-qualified
  /// outward recovery from occupied root cells; root_is_robot must be true.
  bool root_footprint_exempt = false;
  /// Vertex zero is the robot, where it stands: an edge out of it is only
  /// ever driven outwards, so the ground ahead is checked one way only
  /// (EdgeTravel::kForward). True for the local lattice only. In the global
  /// roadmap vertex zero is home, and in connectGoalThroughLattice's
  /// scratch lattice it is the goal; the robot drives into both, so their
  /// edges are checked both ways (review r3, I-1b).
  bool root_is_robot = false;
  /// Explicit-objective graph builds require a ground-projected candidate's
  /// final body box to be observed free. Explore leaves this false to retain
  /// its legacy frontier policy; explicit refinement still validates the full
  /// swept route independently.
  bool strict_projected_endpoint = false;
  /// Optional final policy check for a ground-projected edge. This is applied
  /// before either its candidate vertex or a graph-mode neighbour edge is
  /// admitted. The points use the same coordinates passed to GroundProjection.
  std::function<bool(const std::vector<Eigen::Vector3d>&)>
      projected_edge_admissible;
  /// Optional: ground edge verdicts shared by the edges this context checks
  /// (buildGridGraph supplies one per build when none is given).
  EdgeVerdictCache* edge_verdicts = nullptr;
  /// When set, a lattice sweep (buildGridGraph) stops adding cells once it
  /// passes, keeping what it built: the planning call's time budget.
  std::optional<std::chrono::steady_clock::time_point> deadline;
};

/// Attaches `new_vertex` to `graph`: finds the nearest existing vertex, checks
/// that the robot could actually travel between them, and if so inserts the
/// vertex plus an edge. In kGraph mode it then adds edges to every other
/// vertex within nearest_range that is likewise reachable.
///
/// `new_vertex.state` may be adjusted: the edge is clipped to edge_length_max,
/// and ground robots have the result dropped onto the terrain.
void expandGraph(GraphManager& graph, Vertex& new_vertex,
                 ExpandGraphReport& rep, const ExpandContext& ctx,
                 bool allow_short_edge = false);

/// expandGraph with the edge from `parent`, a vertex of `graph`, in place of
/// the one from the nearest vertex: the same clipping, projection, checks
/// and graph-mode neighbour edges. A lattice cell whose edge from its
/// nearest vertex is refused may still join from another vertex beside it
/// (buildGridGraph), and a goal from any vertex that reaches it.
void expandGraphFrom(GraphManager& graph, Vertex& new_vertex, Vertex* parent,
                     ExpandGraphReport& rep, const ExpandContext& ctx,
                     bool allow_short_edge = false);

/// Checks an existing lattice edge with the lattice unknown policy (unlike
/// the strict roadmap check). Used by lazy ground Dijkstra, which creates
/// and validates neighbours only as their source is settled.
bool latticeEdgeTraversable(const ExpandContext& ctx, const Vertex& from,
                             const Vertex& to, ExpandGraphReport& rep);

/// Checks a direct single-floor grid connection without allocating graph
/// vertices. A transient root retains the local standing-start departure
/// policy; ordinary edges reuse the spatially invalidated certificate cache.
bool localGridEdgeTraversable(const ExpandContext& ctx, const StateVec& from,
                              const StateVec& to, bool root_edge,
                              ExpandGraphReport* report_out = nullptr);

/// Adds edges from `new_vertex`, already in `graph`, to every vertex within
/// nearest_range whose straight connection is between edge_length_min and
/// edge_length_max and runs through space the map knows to be free
/// (rrg.cpp:867 Rrg::expandGraphEdges). Used to wire a verified path into the
/// global roadmap; unknown space blocks, unlike the lattice's own edges.
void expandGraphEdges(GraphManager& graph, Vertex* new_vertex,
                      ExpandGraphReport& rep, const ExpandContext& ctx);

/// The check expandGraphEdges applies to one candidate edge between two
/// vertices already at driving height: the geofence, then a sweep through
/// space the map has seen traversable (overshooting both ends, except into
/// vertex zero). Length bounds and graph-distance rules stay with the caller.
/// Adds nothing to any graph. `projected_edge`, when given, receives the
/// ground-following polyline of an admissible edge.
bool roadmapEdgeTraversable(const ExpandContext& ctx, const Vertex& from,
                            const Vertex& to, ExpandGraphReport& rep,
                            std::vector<Eigen::Vector3d>* projected_edge =
                                nullptr);

}  // namespace mgg

#endif  // MGG_CORE_GRAPH_EXPANSION_H_
