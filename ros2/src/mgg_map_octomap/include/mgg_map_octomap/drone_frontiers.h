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
// All work is sliced by `expired()`: it is checked before each reclassified
// chunk of the grown boxes, nearest to the vehicle (the window centre) first,
// and during regrowth before each step (retiring or naming one cluster,
// splitting one part) and at least every 512 voxels. An expired budget does
// no further work. Unfinished work stays queued for the next update. Its
// regions are reported in `pending_regions`: the chunks still to classify,
// the components being dissolved or built, and the chunks holding frontier
// voxels not yet in any component. A component awaiting regrowth reports no
// clusters until it is rebuilt, so a reported cluster is never stale outside
// a pending region, and a finished component is never inside one because of
// work elsewhere (C10).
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
#include <unordered_map>
#include <unordered_set>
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
    /// voxelsHash of each cluster, cached for retirement.
    std::vector<std::size_t> hashes;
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
    std::size_t since_check = 0;
    bool stop();
  };

  void enqueue(const MapInterface& map, const Eigen::AlignedBox3d& box);
  /// The component `id` lost a voxel or touches a new one: it is regrown.
  void markAffected(uint64_t id);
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
  /// Pending reclassification: aligned chunk -> the box still to do in it.
  std::unordered_map<VoxelKey, KeyBox, VoxelKeyHash> queue_;
  /// Components whose voxels are being returned to the seeds, in order.
  std::deque<uint64_t> dissolve_;
  std::unordered_set<uint64_t> dissolving_;
  /// Progress through the front component: clusters retired, then voxels.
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
