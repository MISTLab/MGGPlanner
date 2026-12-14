#ifndef MGG_CORE_AERIAL_LOCAL_PLANNER_H_
#define MGG_CORE_AERIAL_LOCAL_PLANNER_H_
#include <chrono>

#include "mgg_core/local_planner.h"
#include "mgg_core/map_interface.h"
#include "mgg_core/params.h"
namespace mgg {
/// The drones' receding local planner: the ground planner's contract
/// (LocalPlanInputs in, a committed, extendable, certified LocalPathPlan
/// out) over 3-D free space instead of ground. A grid search through
/// voxels known free around the planning body, toward the target or the
/// guidance route, string-pulled into straight sweeps. No terrain, no
/// turns: a drone flies any way, and each pose's yaw is its travel.
///
/// Known free only: unknown voxels block, except within kBlindRadiusM of a
/// path's first pose: the column over and under a hovering drone, outside
/// its lidar's fan, is never observed (an OS1-32's ±22.5° sees the next
/// 0.2 m layer only 0.5 m out). There only occupied space blocks; and of
/// that, not the voxels the body at the first pose already touches,
/// wherever the body is no nearer to them (the drone is there: it may leave).
// Known gap: an unseen obstacle within that ball of a climb is not refused;
// a depth camera's up/down view would close it.
class AerialLocalPlanner {
 public:
  static constexpr double kBlindRadiusM = 0.8;
  /// The free space kept under the body, three voxels: over the floor (the
  /// lowest viewpoint, 1.07 m above it, still certifies with the floor's
  /// voxel 0.2 m thick) and over a robot (the body's centre then 0.8 m or
  /// more above a Bunker's top). Not within kStartM horizontally of a
  /// path's first pose: the take-off, or a drone already low.
  static constexpr double kUnderM = 0.6, kStartM = 1.0;
  AerialLocalPlanner(const MapInterface&, const PlanningParams&,
                     const RobotParams&);
  LocalPlanResult plan(const LocalPlanInputs&);
  /// As LocalPlanner's: the rest of the path, and only its commitment.
  bool pathStillCertified(const LocalPathPlan&, double progress_m);
  bool commitmentStillCertified(const LocalPathPlan&, double progress_m);
  const char* lastRefusal() const { return refusal_; }

 private:
  LocalPlanResult search(const LocalPlanInputs&,
                         std::chrono::steady_clock::time_point deadline);
  bool certify(LocalPathPlan&, const NoGoZones&, bool check_under = true);
  /// The body at `p` touches no unknown voxel farther than kBlindRadiusM
  /// from `first`, and nothing occupied but what the body at `first`
  /// touches, no nearer.
  bool bodyClear(const Eigen::Vector3d& p, const Eigen::Vector3d& first,
                 bool check_under = true) const;
  bool sweepClear(const Eigen::Vector3d& a, const Eigen::Vector3d& b,
                  const Eigen::Vector3d& first, bool check_under = true) const;
  bool sweepClearInterior(const Eigen::Vector3d& a, const Eigen::Vector3d& b,
                          const Eigen::Vector3d& first,
                          bool check_under = true) const;

  const MapInterface& map_;
  PlanningParams planning_;
  Eigen::Vector3d body_;
  NoGoZones zones_;
  const char* refusal_ = "";
  std::chrono::steady_clock::time_point last_full_search_time_{};
  std::optional<Eigen::Vector3d> last_search_target_;
};
}  // namespace mgg
#endif
