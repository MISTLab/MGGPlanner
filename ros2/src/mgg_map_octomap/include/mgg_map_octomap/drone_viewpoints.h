// Observed-surface drone goals and resumable, ray-verified frontier gain.
// These units see only MapInterface; they do not test trajectory feasibility.
#ifndef MGG_MAP_OCTOMAP_DRONE_VIEWPOINTS_H_
#define MGG_MAP_OCTOMAP_DRONE_VIEWPOINTS_H_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

#include "mgg_core/no_go_zones.h"
#include "mgg_map_octomap/drone_frontiers.h"

namespace mgg {

/// Largest candidate radius around a cluster's centre.
inline constexpr double kViewpointRadiusM = 4.5;

struct DroneViewpointParams {
  double band_low_m = 1.075;
  double band_high_m = 2.475;
  double dwell_clearance_m = 1.0;
  double vertical_fov_rad = 1.5707963267948966;
  double gain_range_m = 6.0;
  // Spinning lidar is yaw-independent. A directional sensor uses +/- half
  // this angle around StateVec's yaw; vertical FOV is always +/- half.
  double horizontal_fov_rad = 6.283185307179586;
  // Optional narrow-opening transit viewpoints when a frontier cluster has no
  // standard dwell_clearance_m viewpoint (e.g. 1.4-1.6 m x 1.64 m slots).
  // The aerial local planner still enforces full body + under-body clearance.
  bool allow_transit_viewpoints = false;
  double transit_lateral_clearance_m = 0.55;
  double transit_overhead_clearance_m = 0.40;
  double transit_band_low_m = 0.90;
  // Optional mid-air vertical drop/chimney viewpoints when a frontier lies
  // over a deep drop or up a shaft where no floor exists within band_high_m.
  // Requires observed free air, clearance, under-body clearance, and nearby
  // surrounding structure (walls/ceiling) so unbounded open sky is never admitted.
  bool allow_vertical_viewpoints = false;
  double vertical_enclosure_radius_m = 5.0;
};

struct DroneViewpoint {
  StateVec state = StateVec::Zero();
  uint64_t cluster_id = 0;
  // Unevaluated views must not be ranked.
  int gain = -1;
  Eigen::AlignedBox3d dependency;
};

// 36 candidates: three radii (1.5/3/4.5 m), twelve azimuths. Ground search
// starts at cluster-centre height and stops at the first non-free voxel.
// Unknown ground refuses a goal. The occupied cell's top is the surface;
// height is clamped to the ground-relative band, then checked again.
// Invalid parameters (including clearance < 1 m) throw invalid_argument.
std::vector<DroneViewpoint> droneViewpoints(
    const MapInterface& map, const DroneCluster& cluster,
    const DroneViewpointParams& params, const NoGoZones& scouting,
    const NoGoZones& no_go);

// Admit an exact exploration endpoint without moving it: observed support,
// ground-relative band, free overhead and the selector's dwell clearance.
bool droneViewpointAdmissible(const MapInterface& map, const StateVec& state,
                              const DroneViewpointParams& params);

// Exact goal admission shared by exploration and explicit home: observed
// free goal, 1 m minimum dwell and observed overhead. No trajectory test or
// exploration-height rewrite; the execution flight band remains authoritative.
bool droneDwellAdmissible(const MapInterface& map, const StateVec& state,
                          double clearance_m);

int visibleFrontierGain(const MapInterface& map, const StateVec& view,
                        const DroneCluster& cluster,
                        const DroneViewpointParams& params);

class GainEvaluation {
 public:
  // Owns a snapshot, so sliced work survives caller temporaries. The selector
  // must discard it when the viewpoint's dependency or cluster changes.
  GainEvaluation(const DroneViewpoint& view, const DroneCluster& cluster);
  // Checks expired before each frontier voxel (at most one ray per item).
  // An empty function never expires. Returns true exactly when complete.
  bool advance(const MapInterface& map, const DroneViewpointParams& params,
               const std::function<bool()>& expired);
  bool complete() const { return next_ == voxels_.size(); }
  // Partial count until complete(); never an estimate of untested voxels.
  int visible() const { return visible_; }

 private:
  StateVec state_;
  std::vector<Eigen::Vector3i> voxels_;
  std::size_t next_ = 0;
  int visible_ = 0;
};

}  // namespace mgg

#endif  // MGG_MAP_OCTOMAP_DRONE_VIEWPOINTS_H_
