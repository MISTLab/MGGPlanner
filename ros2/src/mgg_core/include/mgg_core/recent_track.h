#ifndef MGG_CORE_RECENT_TRACK_H_
#define MGG_CORE_RECENT_TRACK_H_
#include <limits>
#include <optional>
#include <vector>

#include "mgg_core/types.h"
namespace mgg {
// Chronological odometry only: never populate from planned geometry.
class RecentTrack {
 public:
  /// `tilt`: the body's measured tilt there (radians from upright); NaN
  /// when not measured.
  void add(const StateVec&, double tilt = std::numeric_limits<double>::quiet_NaN());
  std::vector<StateVec> backFrom(const StateVec&, double max_m) const;
  /// The newest pose is a place the body had room to turn round. The track
  /// keeps its last kKeepM and, past that, reaches back to the newest such
  /// place: a dead end deeper than kKeepM is left backing out to it.
  void markRefuge();
  /// The pose of the track nearest `at`, within kRestedM, where the body
  /// rested with its measured tilt at most `max_tilt`: its position and the
  /// heading it drove there. None if there is no such pose.
  std::optional<StateVec> restedAt(const Eigen::Vector2d& at, double max_tilt) const;
  void clear() {
    poses_.clear();
    tilts_.clear();
    refuges_.clear();
  }

  /// Half a 0.2 m map cell: a point of the way back this near a pose of the
  /// track is that pose.
  static constexpr double kRestedM = 0.1;

 private:
  /// A pose this near one already on the track closes a loop there.
  static constexpr double kLoopM = 0.3;
  /// The track kept behind the robot, at least.
  static constexpr double kKeepM = 10;
  std::vector<StateVec> poses_;
  /// The largest tilt measured at each pose (NaN: none measured).
  std::vector<double> tilts_;
  /// Whether the body had room to turn round at each pose (markRefuge).
  std::vector<bool> refuges_;
};
}  // namespace mgg
#endif
