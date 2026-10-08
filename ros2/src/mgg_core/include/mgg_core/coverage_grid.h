#ifndef MGG_CORE_COVERAGE_GRID_H_
#define MGG_CORE_COVERAGE_GRID_H_

#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include <Eigen/Core>

namespace mgg {

enum class CoverageLayer { kGround, kAerial };
enum class CoverageState { kUnseen, kExploring, kCovered, kBlocked, kUnreachable };

// Coordinates in one deployment frame. Ground has one unbounded Z column;
// aerial cells have 4 m Z layers. The layer is part of the stable identity.
struct CoverageCellId {
  std::int64_t x = 0, y = 0, z = 0;
  CoverageLayer layer = CoverageLayer::kGround;
  bool operator<(const CoverageCellId& other) const {
    return std::tie(layer, x, y, z) < std::tie(other.layer, other.x, other.y, other.z);
  }
  bool operator==(const CoverageCellId& other) const {
    return layer == other.layer && x == other.x && y == other.y && z == other.z;
  }
};

struct CoverageRevision {
  std::string deployment_frame;
  std::uint64_t map_epoch = 0;
  std::uint64_t solution_revision = 0;
  std::uint64_t map_revision = 0;
  // C-SLAM authority identity; kept after map_revision for existing aggregate callers.
  std::uint32_t solution_optimizer = 0;
  std::uint32_t solution_origin = 0;
};

// Same election order as autonomy/solution_rank.py: larger clock wins;
// at equal clocks lower origin, then lower optimizer wins. Promote before
// negation so every uint32 identifier has a defined signed representation.
inline auto coverageSolutionRank(const CoverageRevision& stamp) {
  return std::make_tuple(stamp.solution_revision,
                        -static_cast<std::int64_t>(stamp.solution_origin),
                        -static_cast<std::int64_t>(stamp.solution_optimizer));
}
inline bool sameCoverageSolution(const CoverageRevision& a, const CoverageRevision& b) {
  return coverageSolutionRank(a) == coverageSolutionRank(b);
}

struct CoverageAttempt {
  int source_robot = -1;
  std::string reason;
  std::uint64_t planner_epoch = 0, attempt_sequence = 0;
  std::string offer_id;
  std::optional<CoverageRevision> source_evidence;
};

struct CoverageFailure {
  bool blocked = false;
  // Explicit completed reachability failure for this robot type, never
  // inferred from timeouts, missing observations, or another type's failure.
  bool complete = false;
  double retry_after_s = 0;
  CoverageAttempt attempt;
};

struct CoverageCell {
  CoverageCellId id;
  CoverageState state = CoverageState::kUnseen;
  // Stable caller-assigned robot-type indices 0..31, not robot instances.
  std::uint32_t eligible_types = 0;
  int owner = -1;
  std::uint64_t claim_version = 0;
  std::optional<CoverageRevision> evidence;
  bool has_frontiers = false;
  bool work_complete = false;
  // A complete current snapshot no longer observes this cell. Retain its
  // revision fence without treating obsolete geometry as unfinished work.
  bool retired = false;
  std::uint64_t required_map_revision = 0;
  std::array<CoverageFailure, 32> failures{};
};

// Sparse, deterministic coverage bookkeeping only. Callers supply completed
// map/frontier evidence; this class does not infer visibility or plan routes.
class CoverageGrid {
 public:
  static constexpr double kCellSizeM = 4.0;
  explicit CoverageGrid(CoverageRevision initial);

  std::optional<CoverageCellId> id(const Eigen::Vector3d& deployment_position,
                                  CoverageLayer layer) const;
  const CoverageCell* find(const CoverageCellId& id) const;
  const std::map<CoverageCellId, CoverageCell>& cells() const { return cells_; }
  const CoverageRevision& revision() const { return revision_; }

  // Reject another frame/epoch/solution and older per-cell map evidence.
  // Repeating identical evidence preserves cooldowns and failures.
  bool observe(const CoverageCellId&, const CoverageRevision&, bool has_frontiers,
               bool work_complete, std::uint32_t eligible_types);
  bool retire(const CoverageCellId&, const CoverageRevision&);
  bool reportFailure(const CoverageCellId&, const CoverageRevision&,
                     unsigned robot_type, bool complete_failure,
                     double now_s, double cooldown_s,
                     const CoverageAttempt& attempt = {});
  bool withdrawFailure(const CoverageCellId&, unsigned robot_type);
  bool retryAvailable(const CoverageCellId&, unsigned robot_type, double now_s) const;
  // A new claim must strictly increase the version, including releasing it
  // (owner=-1). Claims do not make a cell observed or complete.
  bool setClaim(const CoverageCellId&, int owner, std::uint64_t version);

  // Advance map/solution authority. Reopen only affected cells; a new map
  // epoch reopens all cells. Unaffected solution evidence remains valid at
  // its recorded revision. Old-solution updates are nevertheless fenced.
  bool correct(const CoverageRevision&, const std::vector<CoverageCellId>& affected);

 private:
  static bool validId(const CoverageCellId&);
  bool currentAuthority(const CoverageRevision&) const;
  static void updateState(CoverageCell&);
  CoverageRevision revision_;
  std::map<CoverageCellId, CoverageCell> cells_;
};
}  // namespace mgg
#endif  // MGG_CORE_COVERAGE_GRID_H_
