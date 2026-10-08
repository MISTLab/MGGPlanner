#include "mgg_ros/aerial_home_leg.h"
#include <algorithm>
#include <cmath>
namespace mgg {
AerialHomeLeg aerialHomeLeg(const CoverageRoute& home,
    const Eigen::Isometry3d& transform, const StateVec& current,
    const StateVec& hover_home, const AerialHomeAdmit& admit) {
  const auto blocked = [](const char* reason) { return AerialHomeLeg{
      AerialHomeLegStatus::kBlocked, {}, reason}; };
  if (home.status != CoverageRouteStatus::kReached || home.points.empty() ||
      !transform.matrix().allFinite() || !transform.linear().isUnitary(1e-9) ||
      transform.linear().determinant() < .999999 ||
      !transform.matrix().row(3).isApprox(Eigen::RowVector4d(0,0,0,1), 1e-9) ||
      !current.allFinite() ||
      !hover_home.allFinite() || !admit) return blocked("anchored home unavailable");
  std::vector<Eigen::Vector3d> points;
  for (const auto& p : home.points) {
    const Eigen::Vector3d placed = transform * p;
    if (!placed.allFinite()) return blocked("nonfinite home trail");
    points.push_back(placed);
  }
  // The startup tail can contain takeoff from ground level. Stop at an
  // actual airborne home approach and admit the final hover goal.
  std::size_t end = points.size();
  while (end && ((points[end-1] - hover_home.head<3>()).norm() > .5 ||
                 points[end-1].z() < hover_home.z() - .05)) --end;
  if (!end) return blocked("no recorded airborne home approach");
  points.resize(end);
  const auto admittedPrefix = [&](const std::vector<StateVec>& input) {
    auto output = admit(input);
    if (output.size() > input.size()) return std::vector<StateVec>{};
    for (std::size_t i=0; i<output.size(); ++i)
      if (!output[i].allFinite() || !output[i].isApprox(input[i], 1e-10))
        return std::vector<StateVec>{};
    return output;
  };
  // A growing actual trail includes the already flown return legs. Attach
  // to the furthest homeward nearby recorded point, but only through an
  // admitted goal, so return progress does not get undone next cycle.
  std::size_t begin = points.size();
  while (begin) {
    --begin;
    if ((points[begin] - current.head<3>()).norm() > .35) continue;
    StateVec point = current;
    point.head<3>() = points[begin];
    if ((point.head<3>() - current.head<3>()).norm() < 1e-9 ||
        admittedPrefix({current, point}).size() == 2) break;
  }
  if ((points[begin] - current.head<3>()).norm() > .35) return blocked("home trail not attached to current pose");
  StateVec attached = current;
  attached.head<3>() = points[begin];
  // The physical start is not a new dwell goal. EGO owns occupied-start
  // recovery; every nonzero future handoff still requires admission.
  if ((attached.head<3>() - current.head<3>()).norm() >= 1e-9 &&
      admittedPrefix({current, attached}).size() != 2)
    return blocked("home attachment not admitted");
  double estimated_length = (current.head<3>() - points[begin]).norm();
  for (std::size_t i=begin+1; i<points.size(); ++i)
    estimated_length += (points[i] - points[i-1]).norm();
  estimated_length += (points.back() - hover_home.head<3>()).norm();
  if (!std::isfinite(estimated_length)) return blocked("invalid home length estimate");
  std::vector<StateVec> sampled{current};
  double remaining = 20.0;
  const auto append = [&](const Eigen::Vector3d& destination) {
    const StateVec start = sampled.back();
    const Eigen::Vector3d delta = destination - start.head<3>();
    const double length = delta.norm();
    if (length < 1e-9 || remaining <= 1e-9) return;
    const double keep = std::min(length, remaining);
    const int count = std::max(1, int(std::ceil(keep / .5)));
    for (int i=1; i<=count; ++i) {
      StateVec next = start;
      next.head<3>() += delta * (keep * i / count / length);
      if (delta.head<2>().norm() > 1e-9) next[3] = std::atan2(delta.y(), delta.x());
      sampled.push_back(next);
    }
    remaining -= keep;
  };
  for (std::size_t i=begin; i<points.size(); ++i) append(points[i]);
  if ((sampled.back().head<3>() - points.back()).norm() < 1e-8) append(hover_home.head<3>());
  if (sampled.size() == 1 && (current.head<3>() - hover_home.head<3>()).norm() < 1e-8)
    sampled.push_back(current);
  auto path = admittedPrefix(sampled);
  if (path.size() < 2) return blocked("home prefix not admitted");
  const bool complete = (path.back().head<3>() - hover_home.head<3>()).norm() <= 1e-8;
  if (!complete && (path.back().head<3>() - current.head<3>()).norm() < .05)
    return blocked("home prefix makes no endpoint progress");
  return {complete ? AerialHomeLegStatus::kComplete : AerialHomeLegStatus::kContinue,
          std::move(path), complete ? "admitted home route" : "admitted home continuation",
          true, estimated_length};
}
}  // namespace mgg
