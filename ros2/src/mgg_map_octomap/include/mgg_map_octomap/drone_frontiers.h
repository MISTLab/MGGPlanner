// Incremental frontier clusters for the drone viewpoint selector.
//
// A frontier voxel is a free voxel with an unknown face neighbour; outside
// a rolling window every voxel is unknown. Each update reclassifies only the
// MapChange boxes grown by one voxel, so a voxel whose only unknown
// neighbour lies across a dirty box's face is reclassified too. Only the
// 26-connected components that lost or gained a voxel are regrown; each is
// split at the median of its longest axis until no cluster spans more than
// `max_extent_m` (never below one voxel), and clusters under
// `min_cluster_voxels` are dropped. Clusters whose voxels did not change keep
// their ids.
//
// All work is sliced by one budget per update. `expired()` is consulted
// whenever 512 work units have run since the last check, and before any work
// in an update. Each unit is one O(1) step (queueing one chunk, retiring or
// dropping one cluster or part, dissolving, flooding or seeding one voxel),
// or the voxel count of an atomic item. The atomic items are reclassifying
// one 8^3-voxel chunk, splitting one part of a component (linear in that
// part), and naming one cluster (at most (max_extent_m / resolution)^3
// voxels). An expired budget does no further work. Unfinished work stays
// queued for the next update, and chunks are reclassified nearest to the
// vehicle (the window centre when they are queued) first.
//
// Pending work is reported in `pending_regions`:
//   - boxes and chunks still to classify;
//   - components being dissolved or built;
//   - chunks holding frontier voxels not yet in any component.
// A component awaiting regrowth reports no clusters until it is rebuilt.
// So a reported cluster is never stale outside a pending region, and a
// finished component is never inside one because of work elsewhere (C10).
//
// Frontier state changes only with observations. Space that scrolls back
// into the window is unknown until a scan observes it; time alone never
// changes it.
//
// Sees only MapInterface and MapChange (C1a): voxel keys are those of the
// world-anchored grid floor(p / resolution).

#ifndef MGG_MAP_OCTOMAP_DRONE_FRONTIERS_H_
#define MGG_MAP_OCTOMAP_DRONE_FRONTIERS_H_

#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <optional>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <Eigen/Geometry>

#include "mgg_core/dirty_region.h"
#include "mgg_core/map_interface.h"

namespace mgg {

/// The world-anchored key of the voxel of `map` holding `p`.
Eigen::Vector3i droneVoxelKey(const MapInterface& map,
                              const Eigen::Vector3d& p);

struct DroneCluster {
  uint64_t id = 0;
  /// Keys of the cluster's frontier voxels, sorted lexicographically.
  std::vector<Eigen::Vector3i> voxels;
  /// The closed box of the voxels' cells, in metres.
  Eigen::AlignedBox3d bounds;
};

struct FrontierUpdate {
  /// Every current cluster, ordered by id.
  std::vector<DroneCluster> clusters;
  /// Regions with unfinished work: frontiers inside may be stale or missing.
  std::vector<Eigen::AlignedBox3d> pending_regions;
  uint64_t map_revision = 0;
  /// True when no work is pending.
  bool complete = true;
};

class DroneFrontiers {
 public:
  /// Throws std::invalid_argument unless `min_cluster_voxels` >= 1 and
  /// `max_extent_m` is finite and positive. An extent below the map's
  /// resolution yields single-voxel clusters.
  explicit DroneFrontiers(int min_cluster_voxels = 10,
                          double max_extent_m = 4.0);

  /// Applies `change` to the frontier set within the budget `expired`
  /// (an empty function never expires). `now_s` is part of the C1a
  /// signature; frontier state never depends on it.
  FrontierUpdate update(const MapInterface& map, const MapChange& change,
                        double now_s, std::function<bool()> expired);

 private:
  /// An inclusive range of voxel keys.
  struct KeyBox {
    Eigen::Vector3i lo;
    Eigen::Vector3i hi;
  };
  struct Component {
    std::vector<DroneCluster> clusters;
    /// voxelsHash of the clusters that have ids, a prefix of `clusters`.
    /// Retirement returns these to the id pool and drops the rest.
    std::vector<std::size_t> hashes;
    /// Split parts left over by a cancelled build, dropped at retirement.
    std::vector<std::vector<VoxelKey>> parts;
    std::vector<VoxelKey> voxels;
    Eigen::AlignedBox3d bounds;
  };
  /// A component being regrown: flooded from a seed, then split.
  struct Building {
    uint64_t id = 0;
    std::vector<VoxelKey> voxels;
    std::size_t flooded = 0;
    bool split_started = false;
    std::vector<std::vector<VoxelKey>> split_stack;
    std::vector<DroneCluster> clusters;
    /// Clusters whose ids and hashes are assigned, in order.
    std::size_t named = 0;
    std::vector<std::size_t> hashes;
    Eigen::Vector3i lo, hi;
  };
  /// The update's budget: once expired, every later stop() is true.
  struct Budget {
    const std::function<bool()>& expired;
    bool out = false;
    /// Work units since the last check; starts due, so an update checks
    /// before its first unit.
    std::size_t since_check;
    bool stop();
  };
  /// A chunk awaiting reclassification: the box to do in it, and its
  /// priority (squared distance to the vehicle when it was queued).
  struct Queued {
    KeyBox box;
    double priority = 0.0;
  };
  struct OrderLess {
    bool operator()(const std::pair<double, VoxelKey>& a,
                    const std::pair<double, VoxelKey>& b) const;
  };

  /// Queues the chunks of the front intake boxes, one unit per chunk.
  void expandIntake(const MapInterface& map, Budget& budget);
  /// Reclassifies queued chunks, nearest first, one atomic item per chunk.
  void classify(const MapInterface& map, Budget& budget);
  /// The component `id` lost a voxel or touches a new one: it is regrown.
  void markAffected(uint64_t id);
  /// O(1): the build in progress becomes a component to dissolve.
  void abortBuilding();
  /// Runs queued regrowth until done or out of budget.
  void regrow(Budget& budget);
  void splitStep(std::vector<VoxelKey> voxels);
  void finishBuilding();
  /// `key`'s frontier entry just became unassigned (component 0): it is
  /// queued as a seed and counted in its chunk.
  void release(const VoxelKey& key);
  /// An unassigned entry was claimed by a component or erased.
  void claim(const VoxelKey& key);

  friend struct DroneFrontiersTestAccess;

  int min_cluster_voxels_;
  double max_extent_m_;
  double resolution_ = 0.0;
  uint64_t map_revision_ = 0;
  uint64_t next_component_ = 1;
  uint64_t next_cluster_id_ = 1;
  /// Frontier voxel -> its component (0 while awaiting regrowth).
  std::unordered_map<VoxelKey, uint64_t, VoxelKeyHash> frontier_;
  std::unordered_map<uint64_t, Component> components_;
  /// Grown change boxes not yet split into chunks; `intake_pos_` chunks of
  /// the front box are queued.
  std::deque<KeyBox> intake_;
  std::size_t intake_pos_ = 0;
  /// Pending reclassification: aligned chunk -> its box and priority, and
  /// the same chunks ordered by priority.
  std::unordered_map<VoxelKey, Queued, VoxelKeyHash> queue_;
  std::set<std::pair<double, VoxelKey>, OrderLess> order_;
  /// Components whose voxels are being returned to the seeds, in order.
  std::deque<uint64_t> dissolve_;
  std::unordered_set<uint64_t> dissolving_;
  /// Progress through the front component: parts dropped and clusters
  /// retired (one index over both), then voxels dissolved.
  std::size_t retire_pos_ = 0;
  std::size_t dissolve_pos_ = 0;
  /// Voxels that were unassigned when queued; entries may be stale.
  std::vector<VoxelKey> seeds_;
  std::size_t seed_pos_ = 0;
  /// Chunk -> number of frontier entries in it with component 0.
  std::unordered_map<VoxelKey, std::size_t, VoxelKeyHash> unassigned_chunks_;
  std::optional<Building> building_;
  /// Clusters of regrown components, by voxel hash, whose ids an identical
  /// rebuilt cluster takes back.
  std::unordered_multimap<std::size_t, DroneCluster> retired_;
};

}  // namespace mgg

#endif  // MGG_MAP_OCTOMAP_DRONE_FRONTIERS_H_
