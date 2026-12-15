// The drone viewpoint selector: one state machine over incremental frontier
// clusters (DroneFrontiers) and their admissible viewpoints with sliced,
// visible-only gain (droneViewpoints, GainEvaluation). No path search: EGO
// and the adapter decide trajectory feasibility.
//
// cycle() is the timer cycle. Its budget `expired` covers frontier,
// candidate and gain work; the driver builds it from `deadline_ms`. Cycles
// alternate which of frontier work and candidate/gain work runs first, and
// candidate/gain work visits the clusters round robin in bounded slices,
// the commitment's cluster included (its committed viewpoint first). A
// cluster's turn is spent only when it did work. So under sustained
// overload no kind of work and no cluster starves another (C10).
// Unfinished gain evaluations persist across cycles and are never ranked.
//
// answer() serves a request from cached work only. A certified commitment
// is returned unchanged: a better score never replaces it. Certified means
// its viewpoint is still admitted, sees at least one verified frontier
// voxel, and its dependency has no pending map work. An uncertified
// commitment is withheld (no goal) while its checks are pending, is
// dropped as soon as they fail, and is replaced when a certified goal
// exists elsewhere (C10). A continuation
// within `handover_distance_m` of the committed goal retires it and scores
// from its endpoint and yaw, excluding its cluster and endpoints within
// `retire_radius_m` (EGO_NO_REPLAN_M, adapters/ego_route.py). Arrival within
// `retire_radius_m` retires the commitment as well.
//
// A retirement covers its cluster's frontier voxels: they earn no gain until
// they stop being frontier voxels. New frontier voxels count as usual, and a
// new cluster id alone changes nothing.
//
// C10: map work pending in a region skips only the candidates whose
// dependency intersects it, and withholds exhaustion.

#ifndef MGG_MAP_OCTOMAP_DRONE_SELECTOR_H_
#define MGG_MAP_OCTOMAP_DRONE_SELECTOR_H_

#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "mgg_core/dirty_region.h"
#include "mgg_core/local_planner_status.h"
#include "mgg_core/map_interface.h"
#include "mgg_core/no_go_zones.h"
#include "mgg_map_octomap/drone_frontiers.h"
#include "mgg_map_octomap/drone_viewpoints.h"

namespace mgg {

/// Consecutive complete cycles without a local target before done (§5.5).
constexpr int kDroneDoneEmptyCycles = 3;

struct DroneSelectorParams {
  DroneViewpointParams viewpoint;
  /// Fields without a default must be set: construction throws otherwise.
  double handover_distance_m = std::numeric_limits<double>::quiet_NaN();
  double retire_radius_m = 1.0;
  /// A goal this far away is preferred to any nearer one (0: no preference).
  double min_goal_distance_m = 0.0;
  double v_max_mps = std::numeric_limits<double>::quiet_NaN();
  double yaw_rate_max_rps = std::numeric_limits<double>::quiet_NaN();
  /// The cycle budget the driver turns into cycle()'s `expired`.
  double deadline_ms = 60;
};

struct SelectorReport {
  LocalStatus status = LocalStatus::kWaitingForMap;
  std::string reason;
  uint64_t map_revision = 0;
  /// Cached candidates considered when reporting selection/pending work.
  std::size_t candidate_count = 0;
  /// Frontier work still pending, plus clusters and viewpoints whose
  /// candidate or gain work is unfinished.
  std::vector<Eigen::AlignedBox3d> pending_regions;
  /// Consecutive complete timer cycles that ended with no_local_target.
  int empty_cycles = 0;
  /// No frontier, candidate or gain work is pending.
  bool complete = false;
  /// The certified commitment's goal id; 0 without one.
  uint64_t goal_id = 0;
  /// Set only while the commitment is certified.
  std::optional<DroneViewpoint> commitment;
};

struct SelectorAnswer {
  std::optional<DroneViewpoint> goal;
  /// The goal's id; 0 without a goal.
  uint64_t goal_id = 0;
  SelectorReport report;
};

class DroneSelector {
 public:
  /// Throws std::invalid_argument for an unset or invalid parameter.
  explicit DroneSelector(const DroneSelectorParams& params,
                         std::function<uint64_t()> allocate_goal_id = {});
  /// Completed, positive-gain candidates with no pending dependencies.
  /// Reads cached work only; never casts rays or advances evaluation.
  std::vector<DroneViewpoint> validatedViewpoints(const MapInterface& map) const;

  SelectorReport cycle(const MapInterface& map, const MapChange& change,
                       const StateVec& pose, double now_s,
                       const std::function<bool()>& expired);
  SelectorAnswer answer(const MapInterface& map, const StateVec& pose,
                        bool continuation, double now_s);
  /// Live exclusions: a commitment inside either set is dropped at once.
  void setExclusions(const NoGoZones& scouting, const NoGoZones& no_go);
  /// Clears the commitment and the retirements; goal ids keep counting.
  void resetSession();
  /// Restrict selection without discarding cached frontier work. The caller
  /// invokes this only when the target scope changes; empty means unrestricted.
  void setEligibility(std::function<bool(const Eigen::Vector3d&)> eligible);
  /// Only viewpoints passing this are goals: where no robot has been or is
  /// heading. It changes as trails grow: a commitment that stops passing
  /// is dropped at the next cycle or request.
  void setOpen(std::function<bool(const Eigen::Vector3d&)> open) {
    open_ = std::move(open);
  }
  /// Soft penalty for viewpoints over ground already seen by peers (never
  /// blocks departure from the hangar, but steers the drone ahead of peers).
  void setPeerSeen(std::function<bool(const Eigen::Vector3d&)> peer_seen) {
    peer_seen_ = std::move(peer_seen);
  }
  /// A skipped/incomplete driver cycle breaks consecutive completion evidence.
  void withholdCompletion() { empty_cycles_ = 0; }

 private:
  struct Candidate {
    DroneViewpoint view;
    GainEvaluation gain;
  };
  struct Entry {
    DroneCluster cluster;
    /// The cluster's voxels that are not retired: the gain's targets.
    DroneCluster counted;
    /// Where a change can alter which viewpoints are admissible.
    Eigen::AlignedBox3d admission;
    bool regenerate = true;
    std::vector<Candidate> candidates;
  };
  struct Commitment {
    DroneViewpoint view;
    uint64_t goal_id = 0;
  };

  /// Records the pose; true when it moved faster than flight allows.
  bool poseJumped(const StateVec& pose, double now_s);
  void applyChange(const MapChange& change);
  void syncClusters(const FrontierUpdate& update);
  void addEntry(const DroneCluster& cluster);
  void removeEntry(std::map<uint64_t, Entry>::iterator it);
  /// Candidate and gain work over the clusters, round robin.
  void work(const MapInterface& map, const std::function<bool()>& stop);
  struct Turn {
    /// Regeneration ran or at least one ray was cast.
    bool worked = false;
    /// The budget has expired.
    bool out = false;
  };
  /// One cluster's turn: regeneration, then at most kEntrySliceRays rays of
  /// gain, the committed viewpoint's first.
  Turn slice(const MapInterface& map, Entry& entry,
             const std::function<bool()>& stop);
  static bool needsWork(const Entry& entry);
  void generate(const MapInterface& map, Entry& entry);
  void recount(Entry& entry);
  void retire(Entry& entry);
  void pruneRetired();
  /// Drops an invalid commitment; retires one the pose has arrived at.
  void checkCommitment(const MapInterface& map, const StateVec& pose);
  const Candidate* committedCandidate() const;
  bool certified(const MapInterface& map) const;
  void commit(const DroneViewpoint& view);
  /// The best ranked viewpoint scored from `from`, or null. A continuation
  /// passes the `outgoing` endpoint, whose surroundings are excluded.
  const Candidate* best(const MapInterface& map, const StateVec& from,
                        const Eigen::Vector3d* outgoing) const;
  bool dependsOnPending(const Eigen::AlignedBox3d& dependency) const;
  bool excluded(const Eigen::Vector3d& position) const;
  bool workPending() const;
  SelectorReport report(const MapInterface& map, const StateVec& pose) const;

  std::function<bool(const Eigen::Vector3d&)> eligible_;
  std::function<bool(const Eigen::Vector3d&)> open_;
  std::function<bool(const Eigen::Vector3d&)> peer_seen_;
  Eigen::Vector2d travel_ = Eigen::Vector2d::Zero();
  DroneSelectorParams params_;
  DroneFrontiers frontiers_;
  NoGoZones scouting_;
  NoGoZones no_go_;
  std::map<uint64_t, Entry> entries_;
  /// Frontier voxel -> the id of the reported cluster holding it.
  std::unordered_map<VoxelKey, uint64_t, VoxelKeyHash> owner_;
  std::unordered_set<VoxelKey, VoxelKeyHash> retired_;
  // Committed viewpoints a new session dropped unreached, and the radius
  // round each that is offered no more.
  std::vector<Eigen::Vector3d> unreached_;
  static constexpr double kUnreachedRadiusM = 1.5;
  static constexpr double kCommitStalledS = 15.0;
  static constexpr double kCommitProgressM = 0.5;
  double commit_best_dist_ = std::numeric_limits<double>::infinity();
  double commit_progress_s_ = 0.0;
  std::vector<Eigen::AlignedBox3d> frontier_pending_;
  bool frontier_complete_ = false;
  /// The map's resolution at the last cycle.
  double resolution_ = 0.0;
  uint64_t map_revision_ = 0;
  std::optional<Commitment> commitment_;
  uint64_t last_goal_id_ = 0;  // Standalone algorithm users only.
  std::function<uint64_t()> allocate_goal_id_;
  int empty_cycles_ = 0;
  bool frontiers_first_ = true;
  /// The cluster id the next round of candidate/gain work starts from.
  uint64_t work_cursor_ = 0;
  std::optional<StateVec> last_pose_;
  double last_time_s_ = 0.0;
  /// Set when a request saw a pose jump or an invalid pose: no goal until
  /// a cycle has run at a valid pose.
  std::string pose_hold_;
};

}  // namespace mgg

#endif  // MGG_MAP_OCTOMAP_DRONE_SELECTOR_H_
