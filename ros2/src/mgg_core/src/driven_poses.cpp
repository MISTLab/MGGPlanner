#include "mgg_core/driven_poses.h"

namespace mgg {
void DrivenPoses::add(const StateVec& pose, const Eigen::Vector2d& centre, double tilt) {
  if (!pose.allFinite() || !centre.allFinite()) return;
  if (!entries_.empty()) {
    Entry& last = entries_.back();
    if ((centre - last.centre).norm() < kSpacingM &&
        std::abs(std::remainder(pose[3] - last.pose.pose[3], 2 * M_PI)) < kSpacingRad) {
      // The largest tilt measured there: once past a limit there, past it.
      if (std::isnan(last.pose.tilt) || tilt > last.pose.tilt) last.pose.tilt = tilt;
      return;
    }
  }
  entries_.push_back({{pose, tilt}, centre});
  cells_[key(cell(centre.x()), cell(centre.y()))].push_back(entries_.size() - 1);
}
std::optional<DrivenPoses::Pose> DrivenPoses::near(const Eigen::Vector2d& centre, double heading,
                                                   double max_tilt) const {
  std::optional<Pose> best;
  double nearest = kPositionM;
  const long cx = cell(centre.x()), cy = cell(centre.y());
  for (long x = cx - 1; x <= cx + 1; ++x)
    for (long y = cy - 1; y <= cy + 1; ++y) {
      const auto found = cells_.find(key(x, y));
      if (found == cells_.end()) continue;
      for (const std::size_t i : found->second) {
        const Entry& e = entries_[i];
        const double d = (e.centre - centre).norm();
        // Unmeasured tilt (NaN) never qualifies.
        if (d > nearest || !(e.pose.tilt <= max_tilt)) continue;
        if (std::abs(std::remainder(heading - e.pose.pose[3], M_PI)) > kHeadingRad) continue;
        nearest = d;
        best = e.pose;
      }
    }
  return best;
}
void DrivenPoses::clear() {
  entries_.clear();
  cells_.clear();
}
}  // namespace mgg
