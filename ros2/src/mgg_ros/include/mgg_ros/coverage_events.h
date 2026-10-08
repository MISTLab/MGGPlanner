#ifndef MGG_ROS_COVERAGE_EVENTS_H_
#define MGG_ROS_COVERAGE_EVENTS_H_
#include <optional>
#include <string>
#include <nlohmann/json.hpp>
#include "mgg_core/coverage_grid.h"
namespace mgg {
// One bounded 1 Hz observation, including unavailable/pending intervals.
// Counts are ledger diagnostics, never an estimate of observed surface area.
nlohmann::json coverageProgressPayload(
    const CoverageGrid* grid, const std::optional<Eigen::Vector3d>& deployment_pose,
    int coverage_type, bool authoritative, bool pending, bool completion_declared,
    const std::string& session_id, bool active = true);
}  // namespace mgg
#endif
