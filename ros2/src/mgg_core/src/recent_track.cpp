#include "mgg_core/recent_track.h"

#include <algorithm>
#include <cmath>
namespace mgg {
void RecentTrack::add(const StateVec& pose, double tilt) {
  if (!pose.allFinite()) return;
  if (!poses_.empty() && (pose - poses_.back()).head<3>().norm() < 0.01) {
    poses_.back() = pose;
    // The largest tilt measured there: once past a limit there, past it.
    if (std::isnan(tilts_.back()) || tilt > tilts_.back()) tilts_.back() = tilt;
    return;
  }
  // The way back, loops cut out: back where it has been, the track resumes
  // from there. A robot that had shuffled to and fro backed along a track
  // that folded over itself, and its executor lost its place on it.
  const auto again = std::find_if(poses_.begin(), poses_.end(), [&](const StateVec& p) {
    return (pose - p).head<3>().norm() < kLoopM;
  });
  if (again != poses_.end() && again + 1 != poses_.end()) {
    // The stretch cut out is the new last segment's: its tilts stay with it
    // (one unmeasured, the segment's is unmeasured).
    for (auto t = tilts_.begin() + (again + 1 - poses_.begin()); t != tilts_.end(); ++t)
      tilt = std::isnan(tilt) || std::isnan(*t) ? std::nan("") : std::max(tilt, *t);
    tilts_.erase(tilts_.begin() + (again + 1 - poses_.begin()), tilts_.end());
    refuges_.erase(refuges_.begin() + (again + 1 - poses_.begin()), refuges_.end());
    poses_.erase(again + 1, poses_.end());
  }
  poses_.push_back(pose);
  tilts_.push_back(tilt);
  refuges_.push_back(false);
  double length = 0;
  for (size_t i = poses_.size() - 1; i > 0; --i) {
    length += (poses_[i] - poses_[i - 1]).head<3>().norm();
    if (length > kKeepM) {
      // Not past the newest place it could turn round: backed out of SubT's
      // V-floored tubes, 17 m deep, robots ran out of track 1 to 2 m short
      // of it and stood 620 to 855 s facing the dead end (fleet6-integ12/13).
      size_t first = i;
      if (std::find(refuges_.begin() + i, refuges_.end(), true) == refuges_.end()) {
        const auto refuge =
            std::find(refuges_.rbegin() + (refuges_.size() - i), refuges_.rend(), true);
        if (refuge != refuges_.rend()) first = refuges_.rend() - refuge - 1;
      }
      poses_.erase(poses_.begin(), poses_.begin() + first);
      tilts_.erase(tilts_.begin(), tilts_.begin() + first);
      refuges_.erase(refuges_.begin(), refuges_.begin() + first);
      break;
    }
  }
}
void RecentTrack::markRefuge() {
  if (!refuges_.empty()) refuges_.back() = true;
}
std::optional<StateVec> RecentTrack::restedAt(const Eigen::Vector2d& at,
                                              double max_tilt) const {
  // Along the track between its poses, as backFrom samples it: the body
  // rested on every point of a segment, at the heading turned in between,
  // with the larger tilt of its two ends (NaN, unmeasured, never within).
  std::optional<StateVec> rested;
  double nearest = kRestedM;
  const auto consider = [&](const StateVec& pose, double tilt) {
    const double distance = (pose.head<2>() - at).norm();
    if (distance <= nearest && tilt <= max_tilt) {
      nearest = distance;
      rested = pose;
    }
  };
  if (poses_.size() == 1) consider(poses_.front(), tilts_.front());
  for (size_t i = 1; i < poses_.size(); ++i) {
    const StateVec& a = poses_[i - 1];
    const StateVec& b = poses_[i];
    const double tilt = std::isnan(tilts_[i - 1]) || std::isnan(tilts_[i])
        ? std::nan("") : std::max(tilts_[i - 1], tilts_[i]);
    const Eigen::Vector2d d = b.head<2>() - a.head<2>();
    const double length2 = d.squaredNorm();
    const double f = length2 > 0 ? std::clamp((at - a.head<2>()).dot(d) / length2, 0.0, 1.0) : 0.0;
    StateVec point = a + (b - a) * f;
    point[3] = a[3] + std::remainder(b[3] - a[3], 2 * M_PI) * f;
    consider(point, tilt);
  }
  return rested;
}
std::vector<StateVec> RecentTrack::backFrom(const StateVec& pose,
                                            double max_m) const {
  if (poses_.empty() || !(max_m > 0) || !pose.allFinite()) return {};
  // Prefer the most recent visit; never bridge from a different track.
  size_t at = poses_.size();
  for (size_t i = poses_.size(); i > 0; --i)
    if ((pose - poses_[i - 1]).head<3>().norm() <= 0.05) {
      at = i - 1;
      break;
    }
  if (at == poses_.size()) return {};
  std::vector<StateVec> out{pose};
  double length = 0;
  for (size_t i = at + 1; i > 0; --i) {
    const auto& next = poses_[i - 1];
    const double segment = (next - out.back()).head<3>().norm();
    if (segment < 1e-9) continue;
    const StateVec start = out.back();
    const double take = std::min(segment, max_m - length);
    const int steps = std::max(1, static_cast<int>(std::ceil(take / 0.25)));
    const double yaw_delta =
        std::atan2(std::sin(next[3] - start[3]), std::cos(next[3] - start[3]));
    for (int step = 1; step <= steps; ++step) {
      const double fraction = take * step / (steps * segment);
      StateVec sample = start + (next - start) * fraction;
      sample[3] = start[3] + yaw_delta * fraction;
      out.push_back(sample);
    }
    length += take;
    if (length >= max_m) break;
  }
  return out;
}
}  // namespace mgg
