#ifndef MGG_CORE_RECENT_TRACK_H_
#define MGG_CORE_RECENT_TRACK_H_
#include <vector>

#include "mgg_core/types.h"
namespace mgg {
// Chronological odometry only: never populate from planned geometry.
class RecentTrack {
 public:
  void add(const StateVec&);
  std::vector<StateVec> backFrom(const StateVec&, double max_m) const;
  /// The newest pose is a place the body had room to turn round. The track
  /// keeps its last kKeepM and, past that, reaches back to the newest such
  /// place: a dead end deeper than kKeepM is left backing out to it.
  void markRefuge();
  void clear() {
    poses_.clear();
    refuges_.clear();
  }

 private:
  /// A pose this near one already on the track closes a loop there.
  static constexpr double kLoopM = 0.3;
  /// The track kept behind the robot, at least.
  static constexpr double kKeepM = 10;
  std::vector<StateVec> poses_;
  /// Whether the body had room to turn round at each pose (markRefuge).
  std::vector<bool> refuges_;
};
}  // namespace mgg
#endif
