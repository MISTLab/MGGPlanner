#ifndef MGG_CORE_ROLLING_GROUND_SEARCH_H_
#define MGG_CORE_ROLLING_GROUND_SEARCH_H_

#include <chrono>
#include <functional>
#include <limits>
#include <optional>
#include <vector>

#include "mgg_core/ground_layer.h"
#include "mgg_core/types.h"

namespace mgg {
struct GroundGridSearchOptions {
  double resolution_m = 0.4;
  double connection_radius_m = 0.6;
  double root_connection_radius_m = 0.6;
  /// When true and sqrt(5)*resolution_m <= connection_radius_m, also expand
  /// the 8 knight's-move neighbours (±2, ±1) and (±1, ±2). Halves the worst-
  /// case heading quantization error (22.5° -> 11.25°) so rectangular bodies
  /// can thread narrow corridors at arbitrary map orientations.
  bool sixteen_connected = false;
  /// Whether root edges' cells are nudged too (see GroundGridSearch). Not
  /// from a hanging root: they crossed unseen volume past its disk.
  bool nudge_root_edges = true;
  /// Cells farther than this from the root are not nudged.
  double nudge_radius_m = std::numeric_limits<double>::infinity();
  std::size_t max_settled = 3000;
  /// Metres a route is charged per radian it turns: from the root's heading
  /// (root[3]) to its first step, and at every cell where it changes
  /// direction. 0 costs length only.
  double turn_cost_m_per_rad = 0;
  /// Optional 2-D A* heuristic target; when set, priority ordering is
  /// distance + ||xy - heuristic_target|| (strictly admissible).
  std::optional<Eigen::Vector2d> heuristic_target;
  /// When > 0 and exact_goal_id settles, stop expanding after settling this
  /// many additional fallback nodes.
  std::size_t stop_after_goal_settled = 0;
  std::chrono::steady_clock::time_point deadline =
      std::chrono::steady_clock::time_point::max();
};
struct GroundGridNode {
  StateVec state = StateVec::Zero();
  double distance = std::numeric_limits<double>::infinity();
  int parent = -1;
  bool settled = false;
  /// The direction it was reached in; the root's is its heading.
  double heading = 0;
};
struct GroundGridSearchResult {
  // Root is 0; grid IDs are row-major. Unavailable/unsettled cells are not routes.
  std::vector<GroundGridNode> nodes;
  std::optional<int> exact_goal_id;
  bool hit_limit = false;
  std::size_t settled_count = 0, checked_edges = 0, admitted_edges = 0;
  std::vector<StateVec> route(int id) const;
};

/// Ordinary Dijkstra over implicit eight-neighbour XY topology; where an edge
/// between cells to one nothing has reached is refused, that cell is offered
/// again an eighth of a cell further to each side across the edge, out to
/// half a cell, and stands mid-way along the run of places admitted from
/// the first. GroundLayer
/// owns persistent surface evidence; this class stores no second validity or
/// projection cache. The map/layer must remain unchanged during search.
/// A step's turn (turn_cost_m_per_rad) is measured from the direction its
/// cell was reached in, fixed when that cell settles: the search is not
/// exact over headings, a cell reached straight keeps that way.
class GroundGridSearch {
 public:
  using Options = GroundGridSearchOptions;
  using CheckedEdge = std::function<std::optional<double>(
      const StateVec&, const StateVec&, bool root_edge)>;
  GroundGridSearch(const GroundLayer& layer, double max_ground_height)
      : layer_(layer), max_ground_height_(max_ground_height) {}
  /// window is the permitted planning interior. Root and an already projected
  /// exact goal are transient. checked_edge certifies every connector and
  /// neighbour transition and supplies its finite nonnegative Dijkstra cost.
  GroundGridSearchResult search(const Eigen::AlignedBox3d& window,
      const StateVec& root, const std::optional<StateVec>& goal,
      const CheckedEdge& checked_edge,
      const GroundGridSearchOptions& options = {}) const;
 private:
  const GroundLayer& layer_;
  double max_ground_height_;
};
}  // namespace mgg
#endif
