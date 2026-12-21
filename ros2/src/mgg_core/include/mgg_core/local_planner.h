#ifndef MGG_CORE_LOCAL_PLANNER_H_
#define MGG_CORE_LOCAL_PLANNER_H_
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <functional>
#include <map>
#include <optional>
#include <string>

#include "mgg_core/certification_cache.h"
#include "mgg_core/ground_layer.h"
#include "mgg_core/local_path.h"
#include "mgg_core/local_planner_status.h"
#include "mgg_core/no_go_zones.h"
#include "mgg_core/path_turns.h"
#include "mgg_core/plan_profile.h"
#include "mgg_core/driven_poses.h"
#include "mgg_core/recent_track.h"
namespace mgg {
inline constexpr double kLocalPlanningPeriodS = 0.5;
inline constexpr double kLocalPlanningBudgetS = 0.3;
inline constexpr double kMaxPathM = 10;
/// The ground controller's turn rate cap: SwarmDeck's RPP turns on the spot
/// at it and never faster while driving (faster turns tipped Bunkers).
inline constexpr double kTurnRateRadps = 0.85;
/// Unknown ground this near a robot's trail is not new: its lidar covered it.
/// The local planner's gain ignores it, and global ground targets begin past it.
inline constexpr double kTrailSeenM = 6.0;
/// A crest (KNOWN_GAPS 7, 41): where the footprint plane's grade along the
/// travel falls by more than kCrestFallRad from kCrestReachM behind to
/// kCrestReachM ahead (a body length). Bunkers stopped there with the front
/// over the face at 1.0-1.5 m/s tipped (30-43 degrees on the bench); at
/// kCrestSpeedMps no stop from 0.8 m before their tip pose to 0.2 m past it
/// passed 24 (CrestSpeed 2026-11-23). The first point that reads the fall is
/// where the front reaches the face (0.7-0.8 m before the tip pose on dome1).
inline constexpr double kCrestFallRad = 8 * M_PI / 180;
inline constexpr double kCrestReachM = 0.5;
inline constexpr double kCrestSpeedMps = 0.4;
/// Where on `path` driven from `robot` the robot is to be at kCrestSpeedMps
/// (the executor brakes to it before, as for the commitment's end): the arc
/// length of the first crest from a body length behind the robot to the end
/// of the path's commitment, 0 if that is behind the path's start (its first
/// segment extended back); none where there is none.
std::optional<double> crestStart(const LocalPathPlan& path, const Eigen::Vector3d& robot,
                                 const GroundProjection& ground, const Eigen::Vector3d& box);
/// Why the routed candidates of one search were not published. Telemetry,
/// not policy.
struct CandidateRefusals {
  /// The reconstructed Dijkstra path failed the turn check.
  std::size_t unrouted = 0;
  /// Shorter than one commitment without reaching the final goal.
  std::size_t too_short = 0;
  /// Its route did not pass the final certificate.
  std::size_t uncertified = 0;
  /// The certificate's refusing step for each of those (lastRefusal).
  std::map<std::string, std::size_t> uncertified_by;
  /// Attribution only: the ground columns that refused candidates for the
  /// terrain under their footprints (at most kTerrainColumns of them).
  struct Terrain {
    GroundLayer::RefusedColumn column;
    /// How far along the candidate's path its footprint met the column, and
    /// whether while turning on the spot there.
    double along_m = 0;
    bool turning = false;
    /// The column from the robot: ahead and to its left, and its ground
    /// over the robot's floor where it was observed.
    Eigen::Vector2d offset = Eigen::Vector2d::Zero();
    std::optional<double> rise;
    std::size_t count = 0;
  };
  static constexpr std::size_t kTerrainColumns = 12;
  std::vector<Terrain> terrain;
  /// Of those, refused within a body length of where the robot stands.
  std::size_t terrain_here = 0;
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
  /// When true, the planner may fast-path re-emit an unchanged, certified
  /// remaining executing path without running a full lattice search.
  bool allow_path_reuse = false;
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
  /// The ground search's cell. A stopped robot with no way on searches once
  /// more at the map's own resolution, within 4 m (LocalPlanner::search).
  double grid_resolution_m = 0.4;
  NoGoZones no_go_zones;
  BrakingBounds braking;
  /// The driver's cycle deadline, capped by kLocalPlanningBudgetS.
  /// An interrupted search publishes no uncertified path.
  std::chrono::steady_clock::time_point deadline =
      std::chrono::steady_clock::time_point::max();
};
/// Disjoint wall-clock phases within cycle_ms. Lattice includes exact-goal
/// linking; certification includes retained-prefix and candidate
/// certificates and the leaps that straighten a lattice route. Other
/// includes projection/setup, candidate routing/turn checks and bookkeeping.
/// Callback work before plan() is deliberately outside these phases.
struct LocalPlanProfile {
  double ground_ms = 0, lattice_ms = 0, dijkstra_ms = 0,
         certification_ms = 0, other_ms = 0;
  std::size_t lattice_vertices = 0, lattice_edges = 0,
              certification_calls = 0, certification_poses = 0,
              certification_leaps = 0;
  /// Inclusive, overlapping geometry work inside direct grid search.
  /// These counters are children of lattice_ms, never additional phases.
  /// grid_build_total counts ordinary connection checks; grid_goal_link_total
  /// counts exact-goal connectors. Dijkstra queue/array work is separate.
  bool grid_profile_enabled = false;
  PlanProfile grid_work;
  ProfileCounter grid_build_total, grid_goal_link_total;
  ProfileCounter edge_admissibility, edge_pending_queries, edge_refused_footprints;
  /// crestStart on the published path; part of other_ms.
  ProfileCounter crest_cap;
  /// Attribution only: why edges leaving the search root were refused.
  /// `status` is indexed by ProjectedEdgeStatus (0 counts admitted sweeps);
  /// `other` is a strict endpoint or an over-long hanging edge.
  struct RootEdges {
    int tried = 0, admitted = 0, prefix = 0, pending = 0, other = 0,
        refused_terrain = 0, hanging_departure = 0, departure_segment = 0;
    int status[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  } root_edges;
  /// Attribution only: why any lattice edge of the search was refused,
  /// indexed by ProjectedEdgeStatus; [0] counts refusals it does not name.
  int refused_edges[8] = {0, 0, 0, 0, 0, 0, 0, 0};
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
  // was not one: "prefix", "at_goal", "boxed_in" (not one edge out of where
  // the robot stands was admitted: its trouble, whatever it was looking
  // for), "no_goal", "root_ground_unobserved", "goal_excluded",
  // "start_uncertified", or "no_gain" (exploring without a target and
  // nothing worth driving to in the window). Empty otherwise.
  std::string blocked_cause;
  // Attribution only: a backing-out escape was tried and found "no_track"
  // to follow or was "refused" by certification. Empty when not tried.
  std::string reverse_attempt;
  // Attribution only, where the robot did not move (noteBlocked): the
  // straight drive out of there went "ahead" or "back", or was "refused"
  // (each way's refusal), or was "not_tried" (no path known, or the first
  // block since a straight drive, in its body's circle where the drive set
  // off). Empty when not judged.
  std::string straight_attempt;
  // Attribution only: summary of failed angled_forward_step attempts (last
  // certification refusal and, if footprint_on_refused_terrain, offending column).
  std::string angled_attempt;
  std::string pivot_attempt;
  std::string fresh_root_attempt;
  // A stopped robot with somewhere to go and refused terrain under its
  // footprint on every way there: every candidate refused at its
  // certificate was refused for that (footprint_on_refused_terrain), or for
  // its turn. The driver treats it as the executor's report that the robot
  // did not move (noteBlocked).
  bool stands_on_refused_terrain = false;
  // Attribution only, when exploring without a target: the chosen point's
  // gain, its offset from the robot, and how many points had any gain.
  std::optional<std::array<double, 4>> explore_choice;
  double cycle_ms = 0;
  LocalPlanProfile profile;
  // Reachable grid destinations making progress toward the global aim.
  std::optional<std::size_t> candidate_count;
  // Set when the search reached candidate routing.
  std::optional<CandidateRefusals> refusals;
};
class LocalPlanner {
 public:
  LocalPlanner(const MapInterface&, const GroundLayer&, CertificationCache&,
               const PlanningParams&, const RobotParams&);
  LocalPlanResult plan(const LocalPlanInputs&, const MapChange&);
  // Driver withdraws map/ground/cache changes before this check. No pending
  // admission is reusable, even if the old path carries a dependency box.
  // The whole rest of the path, from progress_m on.
  bool pathStillCertified(const LocalPathPlan&, double progress_m);
  // Only the rest of its commitment (commit_length_m from the path's start):
  // all the executor may drive without a newer path. Failing this breaks
  // the commitment; failing only pathStillCertified withdraws the suffix.
  bool commitmentStillCertified(const LocalPathPlan&, double progress_m);
  // Node calls for every odometry sample, not only each planning cycle;
  // `tilt`, the body's measured tilt (radians from upright), NaN if unknown.
  void recordPose(const StateVec& pose,
                  double tilt = std::numeric_limits<double>::quiet_NaN()) {
    track_.add(pose);
    driven_poses_.add(pose, footprintCentre(pose), tilt);
    // The direction of travel, low-pass filtered and updated every 0.75 m
    // driven (OmniPlanner's exploring direction): which way "onward" is,
    // whichever end of the body leads.
    if (!travel_from_) travel_from_ = pose.head<2>();
    const Eigen::Vector2d moved = pose.head<2>() - *travel_from_;
    if (moved.norm() >= 0.75) {
      travel_ = (0.7 * travel_ + 0.3 * moved.normalized());
      travel_from_ = pose.head<2>();
    }
  }
  /// The certification check that refused the last path checked ("" if none).
  const char* lastRefusal() const { return certify_refusal_; }
  /// The executor's report that the robot, commanded along `path` (null
  /// when not known), did not move at `pose`: until it is out of its body's
  /// circle there (RobotParams::turningRadius), the next path is the way
  /// back along its own track (search). A path marked reverse was that way
  /// back: it is not tried again. Any other known path is first followed by
  /// a straight drive along its heading, ahead else back, a body length
  /// within certified space, unless it is the first block since the last
  /// straight drive and the robot is still in its body's circle where that
  /// drive set off (that drive's: the way back then).
  void noteBlocked(const StateVec& pose, const LocalPathPlan* path = nullptr);
  void reset() {
    track_.clear();
    driven_poses_.clear();
    travel_.setZero();
    travel_from_.reset();
    blocked_.reset();
    straight_from_.reset();
    back_out_sequence_ = 0;
    last_full_search_time_ = {};
    last_search_target_.reset();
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
  /// The segment lies on poses the robot's body has been in (bodyHasBeenAt,
  /// every half cell), nothing occupied stands in the bare body's sweep along
  /// it, and nothing occupied stands in the whole physical body's sweep but in
  /// cells where the body, when it drove there, met what the map then held
  /// (GroundLayer::occupiedUnderBody). On its own track (`own_track`: the
  /// poses are the track's, headings as it drove) the body is at the poses'
  /// headings, not turned along the segment. Cells inside the robot's own
  /// body where it stands, while it stands, are passed over (standing_pose_).
  bool roomToTurnAt(const StateVec& p) const;
  bool drivenEdgeClear(const StateVec& from, const StateVec& to, bool own_track = false) const;
  /// The pose the robot's body has been in whose footprint lies within
  /// DrivenPoses' tolerance of the body's at `position` facing `heading`,
  /// its tilt then within max_footprint_tilt.
  std::optional<DrivenPoses::Pose> bodyHasBeenAt(const Eigen::Vector2d& position,
                                                 double heading) const;
  Eigen::Vector2d footprintCentre(const StateVec& pose) const {
    return pose.head<2>() + robot_.physicalOffsetForHeading(pose[3]).head<2>();
  }
  /// The body less a map cell each side: a cell straddling the outline of a
  /// body that stands or drove there is not something in its way.
  Eigen::Vector3d bareBody() const;
  /// Whether the planning footprint at `position` (driving height), facing
  /// `heading`, stays off every column the ground layer exports as refused,
  /// and `drop_margin` clear of a drop, bar those under the footprint at
  /// `standing`, where the robot stands, while it comes no nearer them.
  /// With `there`, a pose the robot's body has been in: its physical
  /// footprint, refused only where the ground changed since
  /// (GroundLayer::refusedUnder).
  bool footprintOffRefusedTerrain(const Eigen::Vector3d& position,
                                  double heading, double drop_margin = 0,
                                  const StateVec* standing = nullptr,
                                  const DrivenPoses::Pose* there = nullptr) const;
  /// No planning footprint along the path, at most a map cell apart and
  /// turning on the spot at its vertices included, overlaps a column the
  /// ground layer exports as refused, nor comes within kDropMarginM of a
  /// drop (nor nearer one than its first pose stands), bar the columns
  /// under its first pose's footprint while it comes no nearer them. A
  /// footprint the robot's body has been in (bodyHasBeenAt) is checked as
  /// that pose, for ground changed since only. Backing, the body is at a
  /// pose's own heading where it has been in that pose (its track), else
  /// facing away from its travel, whichever end of it is nearer the first
  /// pose's heading.
  bool footprintsOffRefusedTerrain(const LocalPathPlan&) const;
  bool sweptTurnClear(const StateVec& from, double target_yaw) const;
  Eigen::AlignedBox3d dependency(const StateVec&, const StateVec&) const;
  /// Whether a root at `pose` departs as a hanging root: in the standing
  /// start's disk, where the lidar sees neither the ground nor the body
  /// band near the robot, whether or not some ground under it is observed.
  bool hangingRoot(const StateVec& pose) const;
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
  DrivenPoses driven_poses_;
  /// Where the robot stands, while it stands (plan(), below the stopped
  /// speed): what the map holds inside its body there is its own returns or
  /// the ground it rests on (drivenEdgeClear).
  std::optional<StateVec> standing_pose_;
  std::optional<StateVec> current_robot_pose_;
  /// Margin kept from refused drop cells beside the planning footprint.
  /// 0.30 m (1.5 map cells) protects against pit lips while letting Bunkers
  /// enter 1.5-1.9 m corridors and approach downward ramp crests.
  static constexpr double kDropMarginM = 0.3;
  /// How far a blocked robot looks for unseen ground to turn to, and how far
  /// off its heading that ground may lie before it turns: inside the forward
  /// camera's 75 degree view.
  static constexpr double kLookRangeM = 3.0;
  static constexpr double kLookToleranceRad = 0.5;
  NoGoZones zones_;
  uint64_t sequence_ = 0;
  const char* certify_refusal_ = "";
  /// Attribution only: the column that refused the last footprint checked,
  /// and where along its path (footprintsOffRefusedTerrain).
  mutable CandidateRefusals::Terrain footprint_refusal_;
  Eigen::Vector2d travel_ = Eigen::Vector2d::Zero();
  std::optional<Eigen::Vector2d> travel_from_;
  /// Where the robot last did not move as commanded (noteBlocked), whether
  /// it drives straight out of there first, and where it last drove
  /// straight out (until the next such report).
  std::optional<Eigen::Vector2d> blocked_;
  bool straight_next_ = false;
  std::optional<Eigen::Vector2d> straight_from_;
  uint64_t back_out_sequence_ = 0;
  std::chrono::steady_clock::time_point last_full_search_time_{};
  std::optional<Eigen::Vector3d> last_search_target_;
};
}  // namespace mgg
#endif
