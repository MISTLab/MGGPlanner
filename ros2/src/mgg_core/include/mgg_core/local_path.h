#ifndef MGG_CORE_LOCAL_PATH_H_
#define MGG_CORE_LOCAL_PATH_H_
#include <cstdint>
#include <string>
#include <vector>

#include <Eigen/Geometry>

#include "mgg_core/types.h"
namespace mgg {
enum class LocalPathKind { kStart, kExtend, kBreak };
// ROS-free counterpart of LocalPath. The driver supplies frame/stamp and
// process epoch/sequence; dependency boxes are local, not transmitted.
struct LocalPathPlan {
  std::string frame_id, session_id, request_id;
  uint64_t stamp_ns = 0, epoch = 0, sequence_id = 0, extends_sequence_id = 0;
  uint64_t map_revision = 0, guidance_sequence_id = 0;
  LocalPathKind kind = LocalPathKind::kStart;
  uint32_t prefix_length = 0;
  double commit_length_m = 0;
  std::vector<StateVec> poses;
  // One flag per pose, describing travel leaving that pose; last repeats.
  std::vector<bool> reverse;
  bool reaches_goal = false;
  // The highest speed the planner admits from speed_cap_from_m (arc length,
  // as commit_length_m) on, m/s; the executor brakes to it before, as for the
  // commitment's end. 0: no cap (the braking fence still holds it to the
  // commitment).
  double speed_cap_mps = 0;
  double speed_cap_from_m = 0;
  std::vector<Eigen::AlignedBox3d> edge_dependencies;
};
struct BrakingBounds {
  double deceleration_mps2 = 0.25;
  double latency_s = 0.2;
  double planning_latency_s = 0.3;
  double margin_m = 0.05;
};
double pathLength(const LocalPathPlan& path);
double commitmentLength(double speed_mps, const BrakingBounds& bounds);
// Keep original vertices (including the vertex just before progress), rounding
// the end outward. No interpolation may alter an already certified prefix.
LocalPathPlan committedPrefix(const LocalPathPlan&, double progress_m,
                              double length_m);
// What the executor may still drive of `path` without a newer one: from
// progress_m to its commit_length_m (at least the segment it is on).
LocalPathPlan remainingCommitment(const LocalPathPlan& path, double progress_m);
// Whether a new XY edge revisits the retained prefix. Only departure from
// its final endpoint is allowed; the rolling ground map has one floor. An
// edge within 0.6 m of that endpoint may not head back along the prefix.
bool extensionCrossesPrefix(const LocalPathPlan& prefix,
                            const StateVec& from, const StateVec& to);
// Whether `poses` contains a short-range 2D XY lasso/hairpin (moves > 0.65 m
// away from an earlier pose and loops back closer within `window_m` XY arc),
// which would trigger AmbiguousRouteProgress on monotone route-progress trackers.
bool pathHasAmbiguousLoop(const std::vector<StateVec>& poses,
                          double window_m = 3.2);
LocalPathPlan splicePath(const LocalPathPlan& prefix,
                         const LocalPathPlan& extension);
}  // namespace mgg
#endif
