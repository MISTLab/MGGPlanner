#ifndef MGG_CORE_COVERAGE_EVIDENCE_H_
#define MGG_CORE_COVERAGE_EVIDENCE_H_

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
}  // namespace mgg
#endif
