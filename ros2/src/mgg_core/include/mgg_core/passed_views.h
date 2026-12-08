#ifndef MGG_CORE_PASSED_VIEWS_H_
#define MGG_CORE_PASSED_VIEWS_H_
#include <array>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <vector>

#include <Eigen/Core>

#include "mgg_core/flown_graph.h"

namespace mgg {
/// The open viewpoints a drone has flown past: what its selector offered
/// where no robot has been, and the drone left behind when its window moved
/// on. With nothing open in its window, the drone flies back along its own
/// trail to the nearest of them.
///
/// One frame throughout (the caller's; the planner uses the deployment frame).
class PassedViews {
 public:
  /// A target the drone has come no nearer to, along its way, by
  /// kProgressM in kStalledS is forgotten: the ground robots' rule for a
  /// target they stall on the way to. Resumed after the selector's goals,
  /// it is judged from where they took the drone.
  static constexpr double kStalledS = 10.0, kProgressM = 0.5;

  /// `open`: the selector's current open viewpoints. Remembered viewpoints
  /// that `settled` holds (inside the window, no selector work pending
  /// there) are replaced by them; those `covered` holds are forgotten.
  void update(const std::vector<Eigen::Vector3d>& open,
              const std::function<bool(const Eigen::Vector3d&)>& settled,
              const std::function<bool(const Eigen::Vector3d&)>& covered);
  /// The shortest way along `flown` from `here` to a remembered viewpoint
  /// that `in_window` does not hold, the viewpoint last; empty without one.
  /// When `prefer` is given, viewpoints satisfying it are chosen before
  /// others (falling back to any remaining viewpoint rather than returning
  /// empty). The target is kept until it is forgotten.
  std::vector<Eigen::Vector3d> wayBack(
      const FlownGraph& flown, const Eigen::Vector3d& here, double now_s,
      const std::function<bool(const Eigen::Vector3d&)>& in_window,
      const std::function<bool(const Eigen::Vector3d&)>& prefer = {},
      bool only_preferred = false);
  /// Whether any remembered viewpoint outside `in_window` satisfies `prefer`.
  bool hasPreferred(
      const std::function<bool(const Eigen::Vector3d&)>& in_window,
      const std::function<bool(const Eigen::Vector3d&)>& prefer) const;
  /// With nothing remembered: places others shared (the ground robots'
  /// frontiers, at the drone's flight height), remembered as passed views
  /// but for one already forgotten as stalled on the way to it.
  void offerShared(const std::vector<Eigen::Vector3d>& shared);
  /// Whether the target is a place offerShared gave.
  bool targetShared() const { return target_ && shared_.count(*target_); }
  std::size_t size() const { return views_.size(); }
  void clear();

 private:
  /// One viewpoint a kCellM cube: a frontier offers dozens side by side.
  static constexpr double kCellM = 2.0;
  using Key = std::array<long, 3>;
  static Key key(const Eigen::Vector3d& position);

  std::map<Key, Eigen::Vector3d> views_;
  /// Of views_, those offerShared gave; and the places it gave that were
  /// forgotten as stalled on the way (never offered again).
  std::set<Key> shared_, stalled_shared_;
  std::optional<Key> target_;
  /// The target's way at its shortest, and when it last got kProgressM shorter.
  double target_way_m_ = 0.0, target_since_s_ = 0.0;
  /// When wayBack was last asked; asked again within kAskedS, the drone
  /// has been flying it since.
  static constexpr double kAskedS = 2.0;
  double asked_s_ = -std::numeric_limits<double>::infinity();
};
}  // namespace mgg
#endif
