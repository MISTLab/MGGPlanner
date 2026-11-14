// The route over the ground the fleet has driven: every robot's trail, a
// point every few metres in driving order, joined into one graph. Navigate
// and Return Home follow it, so a robot goes back the way some robot came.

#ifndef MGG_CORE_TRAIL_ROUTE_H_
#define MGG_CORE_TRAIL_ROUTE_H_

#include <vector>

#include <Eigen/Dense>

#include "mgg_core/no_go_zones.h"

namespace mgg {

/// One robot's trail in driving order. A point's z is NaN when its height is
/// not known (a peer that sent none); such a point is on every level.
using Trail = std::vector<Eigen::Vector3d>;

/// Trail points farther apart in height than this are on different levels:
/// two points 2.5 m apart on one floor differ by under 1.5 m up to the
/// 30 degree terminal tilt, and floors lie farther apart than that.
constexpr double kTrailLevelM = 1.5;

/// The shortest way from `robot` to `goal` over `trails`, all in one frame
/// with `zones`: the trail points to drive through, ending at the one
/// nearest the goal on the goal's level. Empty when there is none.
///
/// Links, by distance in plan: consecutive points of a trail up to
/// 2.5 `step` apart; any two points on one level within 1.25 `step`, where
/// the ground between them was driven or seen; and the robot to the points
/// on its level within that distance, else to the nearest one within
/// `reach`. The route is driven from the robot, so it leaves a no-go zone
/// the robot stands in outward only and passes within reach of no other
/// (NoGoZones::step).
std::vector<Eigen::Vector3d> trailRoute(const std::vector<Trail>& trails,
                                        const Eigen::Vector3d& robot,
                                        const Eigen::Vector3d& goal,
                                        const NoGoZones& zones, double step,
                                        double reach);

}  // namespace mgg

#endif  // MGG_CORE_TRAIL_ROUTE_H_
