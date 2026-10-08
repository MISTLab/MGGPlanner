#ifndef MGG_ROS_AERIAL_HOME_LEG_H_
#define MGG_ROS_AERIAL_HOME_LEG_H_
#include <functional>
#include <string>
#include "mgg_core/coverage_skeleton.h"
#include "mgg_core/types.h"
namespace mgg {
enum class AerialHomeLegStatus { kBlocked, kContinue, kComplete };
struct AerialHomeLeg {
  AerialHomeLegStatus status = AerialHomeLegStatus::kBlocked;
  std::vector<StateVec> path;
  std::string reason;
  bool home_route_length_available = false;
  double estimated_home_route_length_m = 0.0;
};
using AerialHomeAdmit = std::function<std::vector<StateVec>(const std::vector<StateVec>&)>;
// Input is recorded homeward trail in deployment coordinates. Output is navigation-frame goal guidance; EGO owns connecting motion.
// Each supplied goal must be admitted; complete means exact home.
AerialHomeLeg aerialHomeLeg(const CoverageRoute& home,
    const Eigen::Isometry3d& navigation_from_deployment, const StateVec& current,
    const StateVec& hover_home, const AerialHomeAdmit& admit);
}  // namespace mgg
#endif
