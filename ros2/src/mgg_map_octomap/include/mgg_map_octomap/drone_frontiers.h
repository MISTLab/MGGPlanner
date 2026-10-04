// Incremental frontier clusters for the drone viewpoint selector.
//
// A frontier voxel is a free voxel with an unknown face neighbour; outside
// a rolling window every voxel is unknown. Each update reclassifies only the
// MapChange boxes grown by one voxel, so a voxel whose only unknown
// neighbour lies across a dirty box's face is reclassified too. Only the
// 26-connected components that lost or gained a voxel are regrown; each is
// split at the median of its longest axis until no cluster spans more than
// `max_extent_m`, and clusters under `min_cluster_voxels` are dropped.
// Clusters whose voxels did not change keep their ids.
//
// Work is sliced: `expired()` is checked before each grown box, nearest to
// the vehicle (the window centre) first, and boxes not reached stay queued
// and are reported in `pending_regions` until a later update finishes them.
//
// Frontier state changes only with observations. Space that scrolls back
// into the window is unknown until a scan observes it; time alone never
// changes it.
//
// Sees only MapInterface and MapChange (C1a): voxel keys are those of the
// world-anchored grid floor(p / resolution).

#ifndef MGG_MAP_OCTOMAP_DRONE_FRONTIERS_H_
#define MGG_MAP_OCTOMAP_DRONE_FRONTIERS_H_

#include <cstdint>
#include <functional>
#include <unordered_map>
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
  /// Grown dirty boxes not yet reclassified: frontiers inside may be stale.
  std::vector<Eigen::AlignedBox3d> pending_regions;
  uint64_t map_revision = 0;
  /// True when no region is pending.
  bool complete = true;
};

class DroneFrontiers {
 public:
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
    std::vector<VoxelKey> voxels;
  };

  void enqueue(const MapInterface& map, const Eigen::AlignedBox3d& box);
  void regrow(const std::vector<VoxelKey>& added,
              const std::vector<uint64_t>& affected);
  void split(std::vector<VoxelKey> voxels, double resolution,
             std::vector<DroneCluster>& out);

  int min_cluster_voxels_;
  double max_extent_m_;
  double resolution_ = 0.0;
  uint64_t map_revision_ = 0;
  uint64_t next_component_ = 1;
  uint64_t next_cluster_id_ = 1;
  /// Frontier voxel -> its component (0 before regrowth assigns one).
  std::unordered_map<VoxelKey, uint64_t, VoxelKeyHash> frontier_;
  std::unordered_map<uint64_t, Component> components_;
  /// Pending work: aligned chunk -> the box still to reclassify inside it.
  std::unordered_map<VoxelKey, KeyBox, VoxelKeyHash> queue_;
};

}  // namespace mgg

#endif  // MGG_MAP_OCTOMAP_DRONE_FRONTIERS_H_
