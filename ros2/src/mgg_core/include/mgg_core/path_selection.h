// Where a path may end: whether a viewpoint is clear of known obstacles, and
// cutting a route back to its last clear pose. Also the sparse edge
// inclinations graph expansion records.

#ifndef MGG_CORE_PATH_SELECTION_H_
#define MGG_CORE_PATH_SELECTION_H_

#include <cstdint>
#include <functional>
#include <unordered_map>
#include <vector>

#include <Eigen/Dense>

#include "mgg_core/gain.h"
#include "mgg_core/graph_manager.h"
#include "mgg_core/map_interface.h"
#include "mgg_core/params.h"
#include "mgg_core/path_turns.h"
#include "mgg_core/types.h"

namespace mgg {

/// Inclination of each graph edge, keyed by the vertex pair.
///
/// Sparse. The ROS 1 code used a dense num_vertices_max squared matrix of
/// doubles, rebuilt every planning cycle, which at the shipped
/// num_vertices_max of 8000 meant 512 MB of allocation churn per iteration to
/// hold an entry per real edge.
///
/// Entries are stored both ways round. The original wrote only
/// [new][nearest] while the path walk reads [further][closer]; those coincide
/// for the primary link but not for RRG neighbour edges, which then read back
/// as flat and escaped the negative-slope check entirely.
class EdgeInclinations {
 public:
  void set(int a, int b, double value) {
    values_[key(a, b)] = value;
    values_[key(b, a)] = value;
  }
  /// Unknown edges read as flat, matching the zero-filled matrix.
  double get(int a, int b) const {
    auto it = values_.find(key(a, b));
    return it == values_.end() ? 0.0 : it->second;
  }
  void clear() { values_.clear(); }
  size_t size() const { return values_.size(); }

 private:
  static uint64_t key(int a, int b) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) |
           static_cast<uint32_t>(b);
  }
  std::unordered_map<uint64_t, double> values_;
};

/// How much farther from an obstacle than its turning radius a ground
/// robot's path may end, metres: where a controller stops the robot within
/// its goal tolerance, it still has room to turn.
inline constexpr double kViewpointArrivalSlack = 0.05;

/// Whether the robot, stopped at `viewpoint`, keeps its footprint clear of
/// known obstacles: no occupied voxel within a radius, in the xy plane, over
/// the height of its collision box. For a ground robot the radius is its
/// turning radius (RobotParams::turningRadius) plus kViewpointArrivalSlack
/// plus PlanningParams::viewpoint_clearance_margin, and never less than the
/// turning radius whatever the margin, so a robot that reaches
/// a clear path end can turn there (roomToTurn; with
/// PlanningParams::min_observed_ground_fraction set, a ground robot's end
/// also needs turnSpaceObserved): in run 5 (2026-09-25) path
/// ends allowed 0.49 m from a wall left Bunkers, whose corners reach
/// 0.64 m, boxed in. For an aerial robot it is its circumscribed radius
/// (half the diagonal of RobotParams::size x and y) plus
/// PlanningParams::aerial_viewpoint_clearance_margin, and never less than
/// that radius: with the inscribed radius and 0.1 m, the drone smoke test's
/// first goal ended 0.7 m from a wall the drone struck on the way (drone
/// scout Task 15). The lattice's body check is a box aligned with the map
/// and only size_extension larger than the robot, so a vertex it admits
/// can still end a path with the robot's flank or corner against a wall:
/// routes on the SubT finals ended
/// 0.08 and 0.11 m from a lethal cell of the controller's costmap
/// (2026-09-23). Unknown space passes, as it does for the lattice's body
/// check, and so does a query the map cannot answer.
///
/// `slope` is the ground's measured slope at the viewpoint, radians
/// (terrainSlope, PathTurnCheck::slopeAt). Where it is steeper than
/// kLevelGroundSlopeRad the robot may not turn (PathTurnCheck), so the end
/// does not need turnSpaceObserved (slopeExemptsTurnSpace): on a ramp down
/// past a crest the air over the ground is carved in patches, and every end
/// on it had a wholly unknown column in its turning circle (diag-ramp, run
/// 7). A slope that was not measured (kUnknownSlopeRad, the default) is
/// not exempt.
bool viewpointClear(const MapInterface& map, const RobotParams& robot,
                    const PlanningParams& planning, const StateVec& viewpoint,
                    double slope = kUnknownSlopeRad);

/// Whether a ground robot's `slope` at a path end, measured (terrainSlope),
/// exempts the end from turnSpaceObserved in viewpointClear: steeper than
/// kLevelGroundSlopeRad, where the robot may not turn, and not
/// kUnknownSlopeRad.
inline bool slopeExemptsTurnSpace(double slope) {
  return slope > kLevelGroundSlopeRad && slope < kUnknownSlopeRad;
}

/// Ends `route` at its last pose that passes `clear`, dropping the poses
/// after it; the first pose, where the robot stands, is never asked. Returns
/// false, leaving `route` untouched, when no pose after the first passes.
bool pullBackToClearViewpoint(
    std::vector<StateVec>& route,
    const std::function<bool(const StateVec&)>& clear);

/// Bound on findTurnCompliantRoutes, in states: one per
/// directed edge at most; a Bunker lattice of 979 vertices on a ramp had
/// 18973 edges, 37946 directed.
constexpr int kMaxDetourSearchStates = 100000;

}  // namespace mgg

#endif  // MGG_CORE_PATH_SELECTION_H_
