// Unified ESDF-guided path smoother and analytic curvature/clearance speed
// profiler shared by ground (2.5D) and aerial (full 3D) local planners.
#ifndef MGG_CORE_PATH_SMOOTHER_H_
#define MGG_CORE_PATH_SMOOTHER_H_

#include <cstddef>
#include <functional>
#include <optional>
#include <vector>

#include <Eigen/Core>

#include "mgg_core/distance_transform.h"

namespace mgg {

using EsdfQueryFn =
    std::function<std::optional<DistanceGradient>(const Eigen::Vector3d&)>;
using TerrainProjectFn =
    std::function<std::optional<double>(const Eigen::Vector2d&)>;
using PointValidFn = std::function<bool(const Eigen::Vector3d&)>;

struct SmoothPathOptions {
  /// Maximum spacing between consecutive resampled vertices (metres).
  double sample_spacing_m = 0.25;
  /// Obstacle clearance distance below which ESDF repulsion activates (metres).
  double desired_clearance_m = 0.85;
  /// Elastic + biharmonic smoothness weight.
  double w_smooth = 0.35;
  /// ESDF obstacle repulsion weight.
  double w_obstacle = 0.45;
  /// Tether weight toward the original certified polyline.
  double w_anchor = 0.08;
  /// Maximum per-vertex displacement from the resampled baseline (metres).
  double max_displacement_m = 0.55;
  /// Gradient descent step size.
  double step_size = 0.15;
  /// Maximum displacement per iteration per vertex (metres).
  double max_step_m = 0.08;
  /// Number of gradient sweeps.
  int iterations = 30;
  /// Number of leading vertices pinned (>= 1 pins the exact root).
  std::size_t lock_start_count = 1;
  /// Pin the final vertex.
  bool lock_end = true;
  /// Optimize XY only (ground 2.5D) instead of full 3D XYZ (drone).
  bool planar = false;
  /// Optional incoming unit tangent at points[0] for C^1 splice continuity.
  std::optional<Eigen::Vector3d> start_tangent;
  /// Arc-length window (metres) for analytical C^1 cubic Hermite splice
  /// transition initialization when splicing onto a locked prefix (<= 0 disables).
  double splice_blend_m = 2.0;
};

struct SpeedCap {
  double speed_cap_mps = 0.0;
  double speed_cap_from_m = 0.0;
};

struct SpeedProfileOptions {
  double v_max_mps = 1.5;
  /// Lateral acceleration budget v^2 * kappa <= max_lateral_accel_mps2.
  double max_lateral_accel_mps2 = 0.75;
  /// Angular rate cap v * kappa <= max_yaw_rate_radps; <= 0 disables.
  double max_yaw_rate_radps = 0.85;
  /// Minimum curvature-regulated speed floor (m/s).
  double min_curve_speed_mps = 0.35;
  /// Distance below which clearance speed regulation engages; <= 0 disables.
  double clearance_slowdown_dist_m = 0.0;
  /// Clearance distance at which speed reaches min_clearance_speed_mps.
  double clearance_min_dist_m = 0.0;
  double min_clearance_speed_mps = 0.65;
  /// Braking deceleration used to select the most constraining upcoming cap.
  double braking_decel_mps2 = 0.8;
  /// Half-window arc length (metres) for Menger curvature estimation.
  double curvature_window_m = 0.5;
  /// Planar (2D) curvature for ground vs full 3D curvature for drones.
  bool planar = false;
  /// Suppress micro-caps within this margin of v_max_mps.
  double deadband_mps = 0.10;
};

/// Uniformly resamples `points` so consecutive segments are <= `spacing_m`.
/// Keeps the first `lock_prefix_count` vertices untouched when > 1.
std::vector<Eigen::Vector3d> resamplePolyline(
    const std::vector<Eigen::Vector3d>& points, double spacing_m,
    std::size_t lock_prefix_count = 1);

/// Smooths a certified polyline using elastic + biharmonic smoothness and
/// ESDF obstacle repulsion while preserving pinned endpoints and optional
/// incoming tangent continuity. For 2.5D ground paths (`planar = true`),
/// `project_z` re-projects moved XY points onto observed ground and rejects
/// moves off admitted ground.
std::vector<Eigen::Vector3d> smoothPath(
    const std::vector<Eigen::Vector3d>& points,
    const SmoothPathOptions& options,
    const EsdfQueryFn& esdf = {},
    const TerrainProjectFn& project_z = {},
    const PointValidFn& valid_point = {});

/// Maximum Menger curvature (1/m) along `points` using chord window `window_m`.
double maxPathCurvature(const std::vector<Eigen::Vector3d>& points,
                        double window_m = 0.5, bool planar = false);

/// Computes the tightest curvature/clearance braking speed cap along the
/// committed prefix `[0, commit_length_m]` of `points`, or std::nullopt if
/// full `v_max_mps` is admissible throughout.
std::optional<SpeedCap> computeSpeedProfileCap(
    const std::vector<Eigen::Vector3d>& points, double commit_length_m,
    const SpeedProfileOptions& options, const EsdfQueryFn& esdf = {});

}  // namespace mgg

#endif  // MGG_CORE_PATH_SMOOTHER_H_
