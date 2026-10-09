#ifndef MGG_CORE_LOCAL_PLANNER_H_
#define MGG_CORE_LOCAL_PLANNER_H_
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <functional>
#include <optional>

#include "mgg_core/certification_cache.h"
#include "mgg_core/ground_layer.h"
#include "mgg_core/local_path.h"
#include "mgg_core/local_planner_status.h"
#include "mgg_core/no_go_zones.h"
#include "mgg_core/path_turns.h"
#include "mgg_core/plan_profile.h"
#include "mgg_core/recent_track.h"
#include "mgg_core/sensor_params.h"
namespace mgg {
inline constexpr double kLocalPlanningPeriodS = 0.5;
inline constexpr double kLocalPlanningBudgetS = 0.3;
inline constexpr double kMaxPathM = 10;
/// Why the routed candidates of one search were not published. Telemetry,
/// not policy.
struct CandidateRefusals {
  /// The reconstructed Dijkstra path failed the turn check.
  std::size_t unrouted = 0;
  /// Shorter than one commitment without reaching the final goal.
  std::size_t too_short = 0;
  /// Its route did not pass the final certificate.
  std::size_t uncertified = 0;
};
struct LocalPlanInputs {
  /// Expensive nested geometry timers are opt-in for offline diagnosis.
  bool profile_grid = false;
  // All positions are driving-height references in the same odometry frame.
  StateVec pose = StateVec::Zero();
  double speed_mps = 0, progress_m = 0;
  std::string session_id, request_id;
  uint64_t map_revision = 0, epoch = 0, sequence_id = 0,
           guidance_sequence_id = 0;
  std::optional<LocalPathPlan> executing_path;
  bool executing_invalid = false;
  std::optional<Eigen::Vector3d> target;
  std::vector<Eigen::Vector3d> coarse_route;
  /// Without a target, choose where to go by exploration gain (OmniPlanner's
  /// local step) instead of waiting for one.
  bool explore = false;
  /// Where this robot has already been; unknown ground near these is not gain.
  std::vector<Eigen::Vector3d> visited;
  /// Where other robots have been; unknown ground near these is reduced
  /// gain, so robots may share a tunnel but prefer the branch nobody took.
  std::vector<Eigen::Vector3d> visited_by_others;
  double goal_tolerance_m = 0.2;
  NoGoZones no_go_zones;
  BrakingBounds braking;
  /// The driver's cycle deadline, capped by kLocalPlanningBudgetS.
  /// An interrupted search publishes no uncertified path.
  std::chrono::steady_clock::time_point deadline =
      std::chrono::steady_clock::time_point::max();
};
/// Disjoint wall-clock phases within cycle_ms. Lattice includes exact-goal
/// linking; certification includes retained-prefix and candidate certificates.
/// Other includes projection/setup, candidate routing/turn checks and bookkeeping.
/// Callback work before plan() is deliberately outside these phases.
struct LocalPlanProfile {
  double ground_ms = 0, lattice_ms = 0, dijkstra_ms = 0,
         certification_ms = 0, other_ms = 0;
  std::size_t lattice_vertices = 0, lattice_edges = 0,
              certification_calls = 0, certification_poses = 0;
  /// Inclusive, overlapping geometry work inside direct grid search.
  /// These counters are children of lattice_ms, never additional phases.
  /// grid_build_total counts ordinary connection checks; grid_goal_link_total
  /// counts exact-goal connectors. Dijkstra queue/array work is separate.
  bool grid_profile_enabled = false;
  PlanProfile grid_work;
  ProfileCounter grid_build_total, grid_goal_link_total;
  ProfileCounter edge_admissibility, edge_pending_queries, edge_refused_footprints;
  /// Attribution only: why edges leaving the search root were refused.
  /// `status` is indexed by ProjectedEdgeStatus (0 counts admitted sweeps);
  /// `other` is a strict endpoint or an over-long hanging edge.
  struct RootEdges {
    int tried = 0, admitted = 0, prefix = 0, pending = 0, other = 0,
        refused_terrain = 0, hanging_departure = 0, departure_segment = 0;
    int status[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  } root_edges;
  void finish(double cycle_ms) {
    other_ms = std::max(0.0, cycle_ms - ground_ms - lattice_ms -
                                dijkstra_ms - certification_ms);
  }
};
struct LocalPlanResult {
  std::optional<LocalPathPlan> path;
  LocalStatus status = LocalStatus::kBlocked;
  std::string reason;
  bool checks_complete = false;
  // Completed configured grid attempt to an observed admitted aim. This is
  // operational failure, never a proof that no physical route exists.
  bool terminal_failure = false;
  // Attribution only, of a completed blocked search: "terminal", or why it
  // was not one: "prefix", "no_goal", "at_goal", "root_ground_unobserved",
  // "goal_excluded", "start_uncertified", or "no_gain" (exploring without a
  // target and nothing worth driving to in the window). Empty otherwise.
  std::string blocked_cause;
  // Attribution only: a backing-out escape was tried and found "no_track"
  // to follow or was "refused" by certification. Empty when not tried.
  std::string reverse_attempt;
  double cycle_ms = 0;
  LocalPlanProfile profile;
  // Driver exposes this cap through its feedback/control boundary. It does
  // not replace the executor's instantaneous remaining-distance fence.
  std::optional<double> speed_cap_mps;
  // Reachable grid destinations making progress toward the global aim.
  std::optional<std::size_t> candidate_count;
  // Legacy telemetry fields, left unset: local planning no longer scores gain.
  std::optional<std::size_t> viewpoints_offered, viewpoints_scored;
  // Set when the search reached candidate routing.
  std::optional<CandidateRefusals> refusals;
};
class LocalPlanner {
 public:
  // Sensor argument retained for existing callers; local planning does not score gain.
  LocalPlanner(const MapInterface&, const GroundLayer&, CertificationCache&,
               const PlanningParams&, const RobotParams&, const SensorParams&);
  LocalPlanResult plan(const LocalPlanInputs&, const MapChange&);
  // Driver withdraws map/ground/cache changes before this check. No pending
  // admission is reusable, even if the old path carries a dependency box.
  // The whole rest of the path, from progress_m on.
  bool pathStillCertified(const LocalPathPlan&, double progress_m);
  // Only the rest of its commitment (commit_length_m from the path's start):
  // all the executor may drive without a newer path. Failing this breaks
  // the commitment; failing only pathStillCertified withdraws the suffix.
  bool commitmentStillCertified(const LocalPathPlan&, double progress_m);
  // Node calls for every odometry sample, not only each planning cycle.
  void recordPose(const StateVec& pose) { track_.add(pose); }
  void reset() {
    track_.clear();
    cache_.flushAll();
  }
  /// The robot stands in the standing disk (StandingStart, which the v2
  /// local core centres on the robot): unobserved ground in it counts as
  /// ground, and from a root in the disk a departure may hang across it up
  /// to the disk's radius (hanging_root_edge_length_max) to observed
  /// ground, through the body band the lidar cannot see where that lies
  /// wholly in the disk
  /// (StandingStart::coversCell; occupied still blocks, and unknown body
  /// volume past the disk's edge blocks as anywhere). Turns use it as
  /// legacy does, and a path may not end in it (StandingStart::admitsGoal)
  /// unless its arrival disk is observed. The driver withdraws the cache
  /// where the disk was and is on a change.
  void setStandingStart(const std::optional<StandingStart>& standing) {
    standing_ = standing;
  }

 private:
  LocalPlanResult search(const LocalPlanInputs&,
                         std::chrono::steady_clock::time_point,
                         LocalPlanProfile&);
  bool certify(LocalPathPlan&, const NoGoZones&);
  /// The segment lies on ground the robot has driven and nothing occupied
  /// stands in the body's sweep along it.
  bool drivenEdgeClear(const StateVec& from, const StateVec& to) const;
  /// Whether the planning footprint at `position` (driving height), facing
  /// `heading`, stays off every column the ground layer exports as refused.
  bool footprintOffRefusedTerrain(const Eigen::Vector3d& position,
                                  double heading) const;
  /// No planning footprint along the path, at most a map cell apart and
  /// turning on the spot at its vertices included, overlaps a column the
  /// ground layer exports as refused.
  bool footprintsOffRefusedTerrain(const LocalPathPlan&) const;
  Eigen::AlignedBox3d dependency(const StateVec&, const StateVec&) const;
  /// Whether a root at `pose` departs as a hanging root: in the standing
  /// start's disk, where the lidar sees neither the ground nor the body
  /// band near the robot, whether or not some ground under it is observed.
  bool hangingRoot(const StateVec& pose) const;
  /// Where too little ground is observed to measure the slope, the standing
  /// start's disk is level: its unobserved ground is the robot's floor.
  SlopeFn standingSlope() const;
  /// A path's last pose may not stop in the standing start's disk.
  bool standingArrivalAdmissible(const StateVec& end, double tolerance) const;
  const MapInterface& map_;
  const GroundLayer& layer_;
  CertificationCache& cache_;
  PlanningParams planning_;
  RobotParams robot_;
  std::optional<StandingStart> standing_;
  DependencyHalos halos_;
  RecentTrack track_;
  NoGoZones zones_;
  uint64_t sequence_ = 0;
  const char* certify_refusal_ = "";
};
}  // namespace mgg
#endif
