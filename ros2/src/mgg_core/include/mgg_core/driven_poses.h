#ifndef MGG_CORE_DRIVEN_POSES_H_
#define MGG_CORE_DRIVEN_POSES_H_
#include <cmath>
#include <optional>
#include <unordered_map>
#include <vector>

#include "mgg_core/types.h"
namespace mgg {
/// Every pose the robot's body has been in since the last reset, by where its
/// footprint lay: its centre, the heading of its long axis, and the largest
/// tilt measured there (NaN: none measured). A footprint is the same either
/// way round, so a heading matches its opposite too. Chronological odometry
/// only: never planned geometry.
class DrivenPoses {
 public:
  struct Pose {
    StateVec pose;  // the robot's pose (x, y, z, yaw) when its body was there
    double tilt;
  };
  /// `centre`: the footprint's centre with the robot at `pose`.
  void add(const StateVec& pose, const Eigen::Vector2d& centre, double tilt);
  /// The pose nearest a footprint centred at `centre`, facing `heading`, within
  /// kPositionM and kHeadingRad, whose tilt was at most `max_tilt`.
  std::optional<Pose> near(const Eigen::Vector2d& centre, double heading, double max_tilt) const;
  void clear();

  /// Half a 0.2 m map cell, and the turn that moves a Bunker's corner as far.
  static constexpr double kPositionM = 0.1;
  static constexpr double kHeadingRad = 10 * M_PI / 180;

 private:
  /// A pose is kept when the footprint moved or turned this much since the last.
  static constexpr double kSpacingM = 0.02, kSpacingRad = 0.02;
  static constexpr double kCellM = 2 * kPositionM;
  struct Entry {
    Pose pose;
    Eigen::Vector2d centre;
  };
  static long long key(long x, long y) {
    return (static_cast<long long>(x) << 32) ^ (static_cast<long long>(y) & 0xffffffffLL);
  }
  long cell(double v) const { return std::lround(std::floor(v / kCellM)); }
  std::vector<Entry> entries_;
  std::unordered_map<long long, std::vector<std::size_t>> cells_;
};
}  // namespace mgg
#endif
