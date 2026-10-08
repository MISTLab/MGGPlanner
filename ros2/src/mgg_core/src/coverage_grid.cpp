#include "mgg_core/coverage_grid.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace mgg {
CoverageGrid::CoverageGrid(CoverageRevision initial) : revision_(std::move(initial)) {
  if (revision_.deployment_frame.empty())
    throw std::invalid_argument("coverage requires a deployment frame");
}

bool CoverageGrid::validId(const CoverageCellId& id) {
  return (id.layer == CoverageLayer::kGround && id.z == 0) ||
         id.layer == CoverageLayer::kAerial;
}

std::optional<CoverageCellId> CoverageGrid::id(const Eigen::Vector3d& p,
                                             CoverageLayer layer) const {
  if (!p.allFinite() || (layer != CoverageLayer::kGround && layer != CoverageLayer::kAerial))
    return std::nullopt;
  const Eigen::Vector3d scaled = p / kCellSizeM;
  // Conservative bound keeps floor-to-integer conversion defined even at
  // floating-point extremes; ordinary deployment coordinates are far inside.
  if (std::abs(scaled.x()) > 0x1p61 || std::abs(scaled.y()) > 0x1p61 ||
      (layer == CoverageLayer::kAerial && std::abs(scaled.z()) > 0x1p61))
    return std::nullopt;
  return CoverageCellId{static_cast<std::int64_t>(std::floor(scaled.x())),
                        static_cast<std::int64_t>(std::floor(scaled.y())),
                        layer == CoverageLayer::kGround ? 0 :
                            static_cast<std::int64_t>(std::floor(scaled.z())), layer};
}

const CoverageCell* CoverageGrid::find(const CoverageCellId& id) const {
  const auto it = cells_.find(id);
  return it == cells_.end() ? nullptr : &it->second;
}

bool CoverageGrid::currentAuthority(const CoverageRevision& stamp) const {
  return stamp.deployment_frame == revision_.deployment_frame &&
         stamp.map_epoch == revision_.map_epoch &&
         sameCoverageSolution(stamp, revision_);
}

void CoverageGrid::updateState(CoverageCell& cell) {
  if (cell.retired || !cell.evidence) {
    cell.state = CoverageState::kUnseen;
    return;
  }
  if (cell.work_complete && !cell.has_frontiers) {
    cell.state = CoverageState::kCovered;
    return;
  }
  bool blocked = false;
  bool all_failed = cell.eligible_types != 0;
  for (unsigned type = 0; type < cell.failures.size(); ++type) {
    if ((cell.eligible_types & (std::uint32_t{1} << type)) == 0) continue;
    blocked |= cell.failures[type].blocked;
    all_failed &= cell.failures[type].blocked && cell.failures[type].complete;
  }
  cell.state = cell.work_complete && cell.has_frontiers && all_failed
      ? CoverageState::kUnreachable
      : blocked ? CoverageState::kBlocked : CoverageState::kExploring;
}

bool CoverageGrid::observe(const CoverageCellId& id, const CoverageRevision& stamp,
                           bool frontiers, bool complete, std::uint32_t eligible) {
  if (!validId(id) || !currentAuthority(stamp)) return false;
  const auto old = cells_.find(id);
  if (old != cells_.end()) {
    const auto& cell = old->second;
    if (stamp.map_revision < cell.required_map_revision ||
        (cell.evidence && cell.evidence->map_epoch == stamp.map_epoch &&
         stamp.map_revision < cell.evidence->map_revision)) return false;
  }
  auto& cell = cells_[id];
  cell.id = id;
  const bool new_evidence = !cell.evidence ||
      cell.evidence->map_epoch != stamp.map_epoch ||
      !sameCoverageSolution(*cell.evidence, stamp) ||
      cell.evidence->map_revision != stamp.map_revision ||
      cell.has_frontiers != frontiers || cell.work_complete != complete ||
      cell.eligible_types != eligible;
  if (new_evidence) cell.failures = {};
  cell.evidence = stamp;
  cell.retired = false;
  cell.has_frontiers = frontiers;
  cell.work_complete = complete;
  cell.eligible_types = eligible;
  revision_.map_revision = std::max(revision_.map_revision, stamp.map_revision);
  updateState(cell);
  return true;
}

bool CoverageGrid::retire(const CoverageCellId& id, const CoverageRevision& stamp) {
  if (!currentAuthority(stamp)) return false;
  const auto it = cells_.find(id);
  if (it == cells_.end() || stamp.map_revision < it->second.required_map_revision ||
      (it->second.evidence && stamp.map_revision < it->second.evidence->map_revision)) return false;
  auto& cell = it->second;
  cell.retired = true;
  cell.evidence = stamp;
  cell.required_map_revision = stamp.map_revision;
  cell.work_complete = true;
  cell.has_frontiers = false;
  cell.eligible_types = 0;
  cell.failures = {};
  updateState(cell);
  return true;
}

bool CoverageGrid::reportFailure(const CoverageCellId& id, const CoverageRevision& stamp,
                                 unsigned type, bool complete_failure,
                                 double now_s, double cooldown_s,
                                 const CoverageAttempt& attempt) {
  if (!currentAuthority(stamp) || type >= 32 || !std::isfinite(now_s) ||
      !std::isfinite(cooldown_s) || cooldown_s < 0 ||
      !std::isfinite(now_s + cooldown_s)) return false;
  const auto it = cells_.find(id);
  if (it == cells_.end()) return false;
  auto& cell = it->second;
  if (!cell.evidence || !cell.has_frontiers ||
      (cell.eligible_types & (std::uint32_t{1} << type)) == 0 ||
      cell.evidence->map_epoch != stamp.map_epoch ||
      !sameCoverageSolution(*cell.evidence, stamp) ||
      cell.evidence->map_revision != stamp.map_revision ||
      stamp.map_revision < cell.required_map_revision) return false;
  cell.failures[type] = {true, complete_failure && cell.work_complete, now_s + cooldown_s, attempt};
  updateState(cell);
  return true;
}

bool CoverageGrid::withdrawFailure(const CoverageCellId& id, unsigned type) {
  const auto found = cells_.find(id);
  if (found == cells_.end() || type >= 32 || !found->second.failures[type].blocked) return false;
  found->second.failures[type] = {};
  updateState(found->second);
  return true;
}

bool CoverageGrid::retryAvailable(const CoverageCellId& id, unsigned type, double now_s) const {
  const auto* cell = find(id);
  if (!cell || type >= 32 || !std::isfinite(now_s) ||
      (cell->eligible_types & (std::uint32_t{1} << type)) == 0 ||
      cell->state == CoverageState::kCovered || cell->state == CoverageState::kUnreachable)
    return false;
  return !cell->failures[type].blocked || now_s >= cell->failures[type].retry_after_s;
}

bool CoverageGrid::setClaim(const CoverageCellId& id, int owner, std::uint64_t version) {
  if (!validId(id) || owner < -1) return false;
  const auto old = cells_.find(id);
  if (version == 0 || (old != cells_.end() && version <= old->second.claim_version))
    return false;
  auto& cell = cells_[id];
  cell.id = id;
  cell.owner = owner;
  cell.claim_version = version;
  return true;
}

bool CoverageGrid::correct(const CoverageRevision& stamp,
                           const std::vector<CoverageCellId>& affected) {
  if (stamp.deployment_frame != revision_.deployment_frame ||
      stamp.map_epoch < revision_.map_epoch ||
      (stamp.map_epoch == revision_.map_epoch &&
       (coverageSolutionRank(stamp) < coverageSolutionRank(revision_) ||
        stamp.map_revision < revision_.map_revision)) ||
      std::any_of(affected.begin(), affected.end(),
                  [](const auto& id) { return !validId(id); })) return false;
  const bool new_epoch = stamp.map_epoch != revision_.map_epoch;
  const auto reopen = [&](CoverageCell& cell) {
    cell.work_complete = false;
    cell.retired = false;
    cell.failures = {};
    cell.required_map_revision = stamp.map_revision;
    updateState(cell);
  };
  if (new_epoch) {
    for (auto& entry : cells_) reopen(entry.second);
  } else {
    for (const auto& id : affected) {
      auto& cell = cells_[id];
      cell.id = id;
      reopen(cell);  // Also fence delayed evidence for previously unseen cells.
    }
  }
  revision_ = stamp;
  return true;
}
}  // namespace mgg
