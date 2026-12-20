#ifndef MGG_CORE_FLOWN_GRAPH_H_
#define MGG_CORE_FLOWN_GRAPH_H_
#include <cstddef>
#include <vector>

#include <Eigen/Core>

namespace mgg {
/// Where a drone has flown, as a graph: a node every kStepM, joined to the
/// node it was flown from. A place flown again joins the nodes already
/// there, so the graph holds the space flown, not the time spent in it,
/// and a way back never retraces a loop.
class FlownGraph {
 public:
  static constexpr double kStepM = 1.0;
  /// A pose farther than this from the last one was not flown from it
  /// (an odometry gap or a reset): it starts apart, joined to nothing.
  static constexpr double kGapM = 3.0;

  void add(const Eigen::Vector3d& position);
  /// Append an external trail (e.g. a lifted ground robot's trail) without
  /// joining across separate trails, linking consecutive trail points within
  /// `max_step_m` and bridging nodes within `bridge_m` in 3D onto pre-existing
  /// nodes of this graph.
  void addTrail(const std::vector<Eigen::Vector3d>& trail,
                double bridge_m = 3.0, double max_step_m = 5.0);
  void clear();
  bool empty() const { return nodes_.empty(); }
  const std::vector<Eigen::Vector3d>& nodes() const { return nodes_; }
  /// The shortest way along flown space from the node nearest `from` to the
  /// node nearest `to`, both included. Empty when they are not joined.
  std::vector<Eigen::Vector3d> route(const Eigen::Vector3d& from,
                                     const Eigen::Vector3d& to) const;
  /// The shortest way from the node nearest `from` to the reachable node
  /// nearest `to`, both included. Never returns empty when non-empty.
  std::vector<Eigen::Vector3d> routeClosestReachable(
      const Eigen::Vector3d& from, const Eigen::Vector3d& to) const;
  /// The length of each node's shortest way along flown space from the
  /// node nearest `from` (infinite where not joined).
  std::vector<double> distances(const Eigen::Vector3d& from) const;
  /// The node nearest `position`; the trail must not be empty.
  std::size_t nearest(const Eigen::Vector3d& position) const;

 private:
  std::vector<int> search(std::size_t from, std::vector<double>& cost) const;

  std::vector<Eigen::Vector3d> nodes_;
  std::vector<std::vector<std::size_t>> links_;
  /// The node the drone was last at.
  std::size_t at_ = 0;
};
}  // namespace mgg
#endif
