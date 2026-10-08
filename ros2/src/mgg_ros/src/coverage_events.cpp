#include "mgg_ros/coverage_events.h"
namespace mgg {
namespace {
const char* stateName(CoverageState state) {
  switch (state) {
    case CoverageState::kUnseen: return "unseen";
    case CoverageState::kExploring: return "exploring";
    case CoverageState::kCovered: return "covered";
    case CoverageState::kBlocked: return "blocked";
    case CoverageState::kUnreachable: return "unreachable";
  }
  return "unseen";
}
}  // namespace
nlohmann::json coverageProgressPayload(
    const CoverageGrid* grid, const std::optional<Eigen::Vector3d>& deployment_pose,
    int coverage_type, bool authoritative, bool pending, bool completion_declared,
    const std::string& session_id, bool active) {
  const bool valid_type = coverage_type >= 0 && coverage_type <= 3;
  nlohmann::json out = {{"session_id", session_id}, {"active", active}, {"coverage_type", coverage_type},
      {"authoritative", authoritative && grid && valid_type}, {"pending", pending},
      {"completion_declared", completion_declared}, {"revision", nullptr},
      {"pose", nullptr}, {"cell", nullptr},
      {"counts", {{"unseen", 0}, {"exploring", 0}, {"covered", 0},
                   {"blocked", 0}, {"unreachable", 0}, {"pending", 0},
                   {"eligible_work", 0}, {"observed", 0}}}};
  if (!grid) return out;
  const auto& r = grid->revision();
  out["revision"] = {{"deployment_frame", r.deployment_frame}, {"map_epoch", r.map_epoch},
      {"solution_revision", r.solution_revision}, {"map_revision", r.map_revision},
      {"solution_optimizer", r.solution_optimizer}, {"solution_origin", r.solution_origin}};
  if (!valid_type) return out;
  const auto layer = coverage_type == 3 ? CoverageLayer::kAerial : CoverageLayer::kGround;
  const std::uint32_t eligible = std::uint32_t(1) << coverage_type;
  for (const auto& entry : grid->cells()) {
    if (entry.first.layer != layer || entry.second.retired) continue;
    const auto& cell = entry.second;
    auto increment = [&](const char* field) {
      out["counts"][field] = out["counts"][field].get<std::uint64_t>() + 1;
    };
    increment(stateName(cell.state));
    if (cell.evidence) increment("observed");
    if (!cell.work_complete) increment("pending");
    if ((cell.eligible_types & eligible) && (!cell.work_complete ||
        (cell.state != CoverageState::kCovered && cell.state != CoverageState::kUnreachable)))
      increment("eligible_work");
  }
  if (deployment_pose && deployment_pose->allFinite()) {
    const auto& pose = *deployment_pose;
    out["pose"] = {{"x", pose.x()}, {"y", pose.y()}, {"z", pose.z()}};
    const auto id = grid->id(pose, layer);
    if (id) {
      const auto* cell = grid->find(*id);
      if (cell && cell->retired) cell = nullptr;
      out["cell"] = {{"x", id->x}, {"y", id->y}, {"z", id->z},
          {"layer", layer == CoverageLayer::kGround ? "ground" : "aerial"},
          {"state", cell ? stateName(cell->state) : "unseen"},
          {"work_complete", cell && cell->work_complete}};
    }
  }
  return out;
}
}  // namespace mgg
