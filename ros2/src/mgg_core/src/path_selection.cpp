#include "mgg_core/path_selection.h"

#include <algorithm>
#include <cmath>

#include "mgg_core/path_turns.h"

namespace mgg {

bool viewpointClear(const MapInterface& map, const RobotParams& robot,
                    const PlanningParams& planning, const StateVec& viewpoint,
                    double slope) {
  // Lattice vertices carry a build-time yaw, not an arrival yaw. Ground
  // viewpoints use the reference-centred envelope covering every spin centre.
  // This is larger than turnClear's heading-aware chassis-centred circle.
  double radius = 0.0;
  if (robot.type == RobotType::kGroundRobot) {
    const double envelope = robot.turningRadius() +
        robot.physicalOffsetForHeading(0).head<2>().norm();
    radius = std::max(envelope + kViewpointArrivalSlack +
                          planning.viewpoint_clearance_margin, envelope);
  } else {
    const double drone_radius = 0.5 * robot.size.head<2>().norm();
    radius = drone_radius +
             std::max(0.0, planning.aerial_viewpoint_clearance_margin);
  }
  // Where it can turn, as roomToTurn has it: with the space it would turn
  // in observed (item 7). Not on a measured slope, where it may not turn.
  StateVec unknown_arrival = viewpoint;
  unknown_arrival[3] = kUnknownTurnHeading;
  if (robot.type == RobotType::kGroundRobot && !slopeExemptsTurnSpace(slope) &&
      !turnSpaceObserved(map, robot, planning, unknown_arrival)) {
    return false;
  }
  Eigen::Vector3d center = viewpoint.head<3>() + robot.center_offset;
  if (robot.type == RobotType::kGroundRobot) center.head<2>() = viewpoint.head<2>();
  return map.getOccupiedOnlyCylinderPathStatus(
             center, center, radius, robot.getPlanningSize().z()) !=
         VoxelStatus::kOccupied;
}

bool pullBackToClearViewpoint(
    std::vector<StateVec>& route,
    const std::function<bool(const StateVec&)>& clear) {
  std::size_t end = route.empty() ? 0 : route.size() - 1;
  while (end > 0 && !clear(route[end])) --end;
  if (end == 0) return false;
  route.resize(end + 1);
  return true;
}

}  // namespace mgg
