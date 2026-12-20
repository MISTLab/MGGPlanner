#include "mgg_core/local_path.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace mgg {
namespace {
void validate(const BrakingBounds& b) {
  if (!std::isfinite(b.deceleration_mps2) || b.deceleration_mps2 <= 0 ||
      !std::isfinite(b.latency_s) || b.latency_s < 0 ||
      !std::isfinite(b.planning_latency_s) || b.planning_latency_s < 0 ||
      !std::isfinite(b.margin_m) || b.margin_m < 0)
    throw std::invalid_argument("invalid braking bounds");
}
}  // namespace
double pathLength(const LocalPathPlan& p) {
  double length = 0;
  for (size_t i = 1; i < p.poses.size(); ++i)
    length += (p.poses[i] - p.poses[i - 1]).head<3>().norm();
  return length;
}
double commitmentLength(double speed, const BrakingBounds& b) {
  validate(b);
  if (!std::isfinite(speed)) throw std::invalid_argument("nonfinite speed");
  const double v = std::abs(speed);
  return std::max(2 * v, v * v / (2 * b.deceleration_mps2) +
                             v * (b.latency_s + b.planning_latency_s) +
                             b.margin_m);
}
LocalPathPlan committedPrefix(const LocalPathPlan& p, double progress,
                              double length) {
  LocalPathPlan out = p;
  if (p.poses.empty()) return out;
  size_t first = 0, last = 0;
  double along = 0;
  progress = std::max(0.0, progress);
  for (size_t i = 1; i < p.poses.size(); ++i) {
    along += (p.poses[i] - p.poses[i - 1]).head<3>().norm();
    if (along <= progress + 1e-9) first = i;
    last = i;
    if (along >= progress + length - 1e-9) break;
  }
  out.poses.assign(p.poses.begin() + first, p.poses.begin() + last + 1);
  out.reverse.clear();
  for (size_t i = first; i <= last; ++i)
    out.reverse.push_back(i < p.reverse.size() && p.reverse[i]);
  out.edge_dependencies.clear();
  if (p.edge_dependencies.size() + 1 == p.poses.size())
    out.edge_dependencies.assign(p.edge_dependencies.begin() + first,
                                 p.edge_dependencies.begin() + last);
  out.prefix_length = out.poses.size();
  out.commit_length_m = pathLength(out);
  out.reaches_goal = p.reaches_goal && last + 1 == p.poses.size();
  return out;
}
LocalPathPlan remainingCommitment(const LocalPathPlan& p, double progress) {
  progress = std::max(0.0, progress);
  return committedPrefix(p, progress,
                         std::max(0.0, p.commit_length_m - progress));
}
bool extensionCrossesPrefix(const LocalPathPlan& prefix,
                            const StateVec& from, const StateVec& to) {
  if (prefix.poses.size() < 2) return false;
  const Eigen::Vector2d a = from.head<2>(), step = (to - from).head<2>();
  const double length2 = step.squaredNorm();
  if (length2 < 1e-18) return false;
  const auto cross = [](const Eigen::Vector2d& u, const Eigen::Vector2d& v) {
    return u.x() * v.y() - u.y() * v.x();
  };
  constexpr double epsilon = 1e-9;
  // Repeated endpoint samples do not turn an ordinary departure into a revisit.
  size_t last_edge = prefix.poses.size() - 1;
  while (last_edge > 0 &&
         (prefix.poses[last_edge] - prefix.poses[last_edge - 1]).head<2>().squaredNorm()
             <= epsilon * epsilon) --last_edge;
  // Turning back at the prefix end leaves a cusp just ahead of the robot, which
  // MPPI held still short of until its progress timeout (2026-10-21 trials).
  // Refused, the robot brakes to its commitment's end and starts afresh there.
  // Within a lattice edge (0.6 m) of the end, an edge turning back is that
  // cusp too: a lattice cell nudged across ran one back beside the prefix.
  constexpr double kCuspRadiusM = 0.6;
  if (last_edge > 0 &&
      (a - prefix.poses.back().head<2>()).norm() <= kCuspRadiusM + epsilon &&
      step.dot((prefix.poses[last_edge] - prefix.poses[last_edge - 1]).head<2>()) < 0)
    return true;
  for (size_t i = 1; i <= last_edge; ++i) {
    const Eigen::Vector2d p = prefix.poses[i - 1].head<2>();
    const Eigen::Vector2d side = (prefix.poses[i] - prefix.poses[i - 1]).head<2>();
    const double denominator = cross(step, side);
    const bool departure = i == last_edge &&
        (a - prefix.poses.back().head<2>()).squaredNorm() <= epsilon * epsilon;
    if (std::abs(denominator) > epsilon * std::sqrt(length2 * side.squaredNorm())) {
      const double t = cross(p - a, side) / denominator;
      const double u = cross(p - a, step) / denominator;
      if (t >= -epsilon && t <= 1 + epsilon && u >= -epsilon && u <= 1 + epsilon &&
          !(departure && t <= epsilon && u >= 1 - epsilon)) return true;
    } else if (std::abs(cross(p - a, step)) <= epsilon * std::sqrt(length2)) {
      const double first = (p - a).dot(step) / length2;
      const double last = (p + side - a).dot(step) / length2;
      const double low = std::max(0.0, std::min(first, last));
      const double high = std::min(1.0, std::max(first, last));
      if (low <= high + epsilon && !(departure && high <= epsilon)) return true;
    }
  }
  return false;
}
bool pathHasAmbiguousLoop(const std::vector<StateVec>& poses, double window_m) {
  if (poses.size() < 4 || !(window_m > 0.0)) return false;
  for (size_t i = 0; i + 2 < poses.size(); ++i) {
    const Eigen::Vector2d pi = poses[i].head<2>();
    double arc_xy = 0.0;
    double max_d = 0.0;
    for (size_t j = i + 1; j < poses.size(); ++j) {
      arc_xy += (poses[j].head<2>() - poses[j - 1].head<2>()).norm();
      if (arc_xy > window_m) break;
      const double d = (poses[j].head<2>() - pi).norm();
      if (d > max_d) {
        max_d = d;
      } else if (max_d > 0.65 && d < 0.70 * max_d && d < max_d - 0.35 &&
                 d < 1.1) {
        return true;
      }
    }
  }
  return false;
}
LocalPathPlan splicePath(const LocalPathPlan& prefix,
                         const LocalPathPlan& extension) {
  if (prefix.poses.empty()) return extension;
  if (extension.poses.empty() || prefix.poses.back() != extension.poses.front())
    throw std::invalid_argument(
        "extension must start at exact prefix endpoint");
  LocalPathPlan out = extension;
  out.kind = LocalPathKind::kExtend;
  out.extends_sequence_id = prefix.sequence_id;
  out.poses = prefix.poses;
  out.poses.insert(out.poses.end(), extension.poses.begin() + 1,
                   extension.poses.end());
  out.reverse = prefix.reverse;
  if (!out.reverse.empty() && !extension.reverse.empty())
    out.reverse.back() = extension.reverse.front();
  if (!extension.reverse.empty())
    out.reverse.insert(out.reverse.end(), extension.reverse.begin() + 1,
                       extension.reverse.end());
  out.edge_dependencies = prefix.edge_dependencies;
  out.edge_dependencies.insert(out.edge_dependencies.end(),
                               extension.edge_dependencies.begin(),
                               extension.edge_dependencies.end());
  out.prefix_length = prefix.poses.size();
  out.commit_length_m = prefix.commit_length_m;
  return out;
}
}  // namespace mgg
