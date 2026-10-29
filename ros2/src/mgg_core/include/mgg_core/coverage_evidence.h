#ifndef MGG_CORE_COVERAGE_EVIDENCE_H_
#define MGG_CORE_COVERAGE_EVIDENCE_H_

#include <cmath>

#include "mgg_core/coverage_grid.h"

namespace mgg {
// Observations only: neither robot eligibility nor global completion follows
// from an empty summary. A producer publishes this only after its entire scan.
struct CoverageGroundFrontier {
  // Native occupied-height bucket; multiple free voxels above one floor share
  // a representative. Positions below are in the deployment frame.
  std::int64_t support_bucket = 0;
  Eigen::Vector3d point = Eigen::Vector3d::Zero();
  Eigen::Vector3d surface = Eigen::Vector3d::Zero();
};
struct CoverageCellEvidence {
  std::uint64_t observed_voxels = 0;
  std::uint64_t frontier_voxels = 0;
  Eigen::Vector3d target = Eigen::Vector3d::Zero();
  // Internal change hint for failure cooldowns, never a safety certificate.
  std::uint64_t evidence_hash = 0;
  std::vector<CoverageGroundFrontier> ground_frontiers;
};
struct CoverageEvidence {
  CoverageRevision revision;
  std::map<CoverageCellId, CoverageCellEvidence> cells;
  double resolution_m = 0;
};

// Whether the fleet has explored the floor round `deployment_position`: its
// 4 m ground cell and the observed ones next to it hold no frontier. Cells
// never observed (rock, mostly) neither open nor close the floor.
inline bool groundExplored(const CoverageEvidence& evidence,
                           const Eigen::Vector3d& deployment_position) {
  const auto x = static_cast<std::int64_t>(
      std::floor(deployment_position.x() / CoverageGrid::kCellSizeM));
  const auto y = static_cast<std::int64_t>(
      std::floor(deployment_position.y() / CoverageGrid::kCellSizeM));
  bool observed = false;
  for (std::int64_t dx = -1; dx <= 1; ++dx) for (std::int64_t dy = -1; dy <= 1; ++dy) {
    const auto cell = evidence.cells.find({x + dx, y + dy, 0, CoverageLayer::kGround});
    if (cell == evidence.cells.end() || !cell->second.observed_voxels) continue;
    if (cell->second.frontier_voxels) return false;
    observed = true;
  }
  return observed;
}
}  // namespace mgg
#endif
