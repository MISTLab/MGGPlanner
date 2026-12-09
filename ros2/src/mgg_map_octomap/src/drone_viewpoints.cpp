#include "mgg_map_octomap/drone_viewpoints.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace mgg {
namespace {

constexpr double kPi = 3.14159265358979323846;

void validate(const MapInterface& map, const DroneViewpointParams& p) {
  if (!std::isfinite(map.getResolution()) || map.getResolution() <= 0 ||
      !std::isfinite(p.band_low_m) || p.band_low_m <= 0 ||
      !std::isfinite(p.band_high_m) || p.band_high_m < p.band_low_m ||
      !std::isfinite(p.dwell_clearance_m) || p.dwell_clearance_m < 1.0 ||
      !std::isfinite(p.vertical_fov_rad) || p.vertical_fov_rad <= 0 ||
      p.vertical_fov_rad > kPi || !std::isfinite(p.horizontal_fov_rad) ||
      p.horizontal_fov_rad <= 0 || p.horizontal_fov_rad > 2 * kPi ||
      !std::isfinite(p.gain_range_m) || p.gain_range_m <= 0) {
    throw std::invalid_argument("invalid drone viewpoint parameters");
  }
}

Eigen::Vector3d voxelCenter(const Eigen::Vector3i& key, double resolution) {
  return (key.cast<double>().array() + 0.5).matrix() * resolution;
}

bool visibleVoxel(const MapInterface& map, const StateVec& view,
                  const Eigen::Vector3i& key, const DroneViewpointParams& p) {
  if (!view.allFinite()) return false;
  const Eigen::Vector3d target = voxelCenter(key, map.getResolution());
  const Eigen::Vector3d delta = target - view.head<3>();
  if (delta.squaredNorm() > p.gain_range_m * p.gain_range_m) return false;
  if (std::abs(std::atan2(delta.z(), delta.head<2>().norm())) >
      p.vertical_fov_rad / 2) return false;
  if (p.horizontal_fov_rad < 2 * kPi &&
      std::abs(std::remainder(std::atan2(delta.y(), delta.x()) - view[3],
                              2 * kPi)) > p.horizontal_fov_rad / 2) return false;
  // Stale occupied/unknown endpoints and unknown ray prefixes earn no gain.
  return map.getVoxelStatus(target) == VoxelStatus::kFree &&
         map.getRayStatus(view.head<3>(), target, true) == VoxelStatus::kFree;
}

bool dwellClear(const MapInterface& map, const Eigen::Vector3d& position,
                double clearance) {
  const double resolution = map.getResolution();
  const Eigen::Vector3d margin = Eigen::Vector3d::Constant(clearance);
  // Clearance is distance to the occupied cell volume, not its centre. A
  // spherical check avoids refusing diagonal cells outside the dwell radius.
  const Eigen::Vector3i lo = droneVoxelKey(map, position - margin);
  const Eigen::Vector3i hi = droneVoxelKey(map, position + margin);
  for (int x = lo.x(); x <= hi.x(); ++x) {
    for (int y = lo.y(); y <= hi.y(); ++y) {
      for (int z = lo.z(); z <= hi.z(); ++z) {
        const Eigen::Vector3d centre = voxelCenter({x, y, z}, resolution);
        const Eigen::Vector3d outside =
            ((position - centre).cwiseAbs().array() - resolution / 2)
                .max(0.0).matrix();
        if (outside.squaredNorm() + 1e-12 < clearance * clearance &&
            map.getVoxelStatus(centre) == VoxelStatus::kOccupied) return false;
      }
    }
  }
  // Unknown air at the sides earns no clearance evidence but need not reject
  // an endpoint. The overhead column, unlike lateral space, must be observed.
  return map.getRayStatus(position,
                          position + Eigen::Vector3d(0, 0, clearance), true) ==
         VoxelStatus::kFree;
}

bool transitClear(const MapInterface& map, const Eigen::Vector3d& position,
                  double lateral_clearance, double overhead_clearance) {
  const double resolution = map.getResolution();
  const Eigen::Vector3d margin(lateral_clearance, lateral_clearance, 0.25);
  const Eigen::Vector3i lo = droneVoxelKey(map, position - margin);
  const Eigen::Vector3i hi = droneVoxelKey(map, position + margin);
  for (int x = lo.x(); x <= hi.x(); ++x) {
    for (int y = lo.y(); y <= hi.y(); ++y) {
      for (int z = lo.z(); z <= hi.z(); ++z) {
        const Eigen::Vector3d centre = voxelCenter({x, y, z}, resolution);
        const Eigen::Vector2d outside_xy =
            ((position.head<2>() - centre.head<2>()).cwiseAbs().array() - resolution / 2)
                .max(0.0).matrix();
        const double outside_z =
            std::max(0.0, std::abs(position.z() - centre.z()) - resolution / 2);
        if (outside_xy.squaredNorm() + 1e-12 < lateral_clearance * lateral_clearance &&
            outside_z + 1e-12 < 0.25 &&
            map.getVoxelStatus(centre) == VoxelStatus::kOccupied) return false;
      }
    }
  }
  return map.getRayStatus(position,
                          position + Eigen::Vector3d(0, 0, overhead_clearance), true) ==
         VoxelStatus::kFree;
}

bool admittedAboveSurface(const MapInterface& map, const Eigen::Vector3d& position,
                          double surface, const DroneViewpointParams& params) {
  const double height = position.z() - surface;
  const Eigen::Vector3d above(position.x(), position.y(),
                              surface + map.getResolution() * 1e-6);
  return height >= params.band_low_m - 1e-9 &&
         height <= params.band_high_m + 1e-9 &&
         map.getVoxelStatus(position) == VoxelStatus::kFree &&
         map.getRayStatus(position, above, true) == VoxelStatus::kFree &&
         dwellClear(map, position, params.dwell_clearance_m);
}

bool admittedTransitAboveSurface(const MapInterface& map, const Eigen::Vector3d& position,
                                 double surface, const DroneViewpointParams& params) {
  const double height = position.z() - surface;
  const Eigen::Vector3d above(position.x(), position.y(),
                              surface + map.getResolution() * 1e-6);
  return height >= params.transit_band_low_m - 1e-9 &&
         height <= params.band_high_m + 1e-9 &&
         map.getVoxelStatus(position) == VoxelStatus::kFree &&
         map.getRayStatus(position, above, true) == VoxelStatus::kFree &&
         transitClear(map, position, params.transit_lateral_clearance_m,
                      params.transit_overhead_clearance_m);
}

bool hasNearbyStructure(const MapInterface& map, const Eigen::Vector3d& position,
                        double radius_m) {
  if (!std::isfinite(radius_m) || radius_m <= 0) return false;
  for (int i = 0; i < 8; ++i) {
    const double angle = i * (2 * kPi / 8);
    const Eigen::Vector3d end =
        position + radius_m * Eigen::Vector3d(std::cos(angle), std::sin(angle), 0.0);
    if (map.getRayStatus(position, end, false) == VoxelStatus::kOccupied) return true;
  }
  return map.getRayStatus(position, position + Eigen::Vector3d(0.0, 0.0, radius_m), false) ==
         VoxelStatus::kOccupied;
}

bool admittedVerticalShaft(const MapInterface& map, const Eigen::Vector3d& position,
                           const DroneViewpointParams& params, bool transit) {
  if (map.getVoxelStatus(position) != VoxelStatus::kFree) return false;
  const auto window = map.windowBounds();
  if (window && !window->contains(position)) return false;
  const double low_m = transit ? params.transit_band_low_m : params.band_low_m;
  if (map.getRayStatus(position, position - Eigen::Vector3d(0.0, 0.0, low_m), true) !=
      VoxelStatus::kFree)
    return false;
  const bool clear = transit
      ? transitClear(map, position, params.transit_lateral_clearance_m,
                     params.transit_overhead_clearance_m)
      : dwellClear(map, position, params.dwell_clearance_m);
  return clear && hasNearbyStructure(map, position, params.vertical_enclosure_radius_m);
}

}  // namespace

bool droneDwellAdmissible(const MapInterface& map, const StateVec& state,
                          double clearance_m) {
  if (!state.allFinite() || !std::isfinite(clearance_m) || clearance_m < 1.0 ||
      !std::isfinite(map.getResolution()) || map.getResolution() <= 0)
    return false;
  return map.getVoxelStatus(state.head<3>()) == VoxelStatus::kFree &&
         dwellClear(map, state.head<3>(), clearance_m);
}

bool droneViewpointAdmissible(const MapInterface& map, const StateVec& state,
                              const DroneViewpointParams& params) {
  validate(map, params);
  if (!state.allFinite() || map.getVoxelStatus(state.head<3>()) != VoxelStatus::kFree)
    return false;
  const auto window = map.windowBounds();
  if (window && window->isEmpty()) return false;
  Eigen::Vector3d bottom = state.head<3>();
  bottom.z() = window ? window->min().z() : state[2] - params.band_high_m;
  if (bottom.z() < state[2]) {
    Eigen::Vector3d ground;
    if (map.getRayStatus(state.head<3>(), bottom, true, ground) == VoxelStatus::kOccupied) {
      const double surface = ground.z() + map.getResolution() / 2;
      if (admittedAboveSurface(map, state.head<3>(), surface, params)) return true;
      if (params.allow_transit_viewpoints &&
          admittedTransitAboveSurface(map, state.head<3>(), surface, params))
        return true;
    }
  }
  if (!params.allow_vertical_viewpoints) return false;
  return admittedVerticalShaft(map, state.head<3>(), params, false) ||
         (params.allow_transit_viewpoints &&
          admittedVerticalShaft(map, state.head<3>(), params, true));
}

std::vector<DroneViewpoint> droneViewpoints(
    const MapInterface& map, const DroneCluster& cluster,
    const DroneViewpointParams& params, const NoGoZones& scouting,
    const NoGoZones& no_go) {
  validate(map, params);
  std::vector<DroneViewpoint> result;
  if (cluster.voxels.empty() || cluster.bounds.isEmpty() ||
      !cluster.bounds.min().allFinite() || !cluster.bounds.max().allFinite())
    return result;
  const auto window = map.windowBounds();
  if (window && window->isEmpty()) return result;
  const Eigen::Vector3d centre = cluster.bounds.center();
  const double resolution = map.getResolution();
  const auto collect = [&](bool transit) {
    const double low_m = transit ? params.transit_band_low_m : params.band_low_m;
    const double clear_m = transit ? params.transit_lateral_clearance_m : params.dwell_clearance_m;
    for (double radius : {1.5, 3.0, kViewpointRadiusM}) {
      for (int azimuth = 0; azimuth < 12; ++azimuth) {
        const double angle = azimuth * (2 * kPi / 12);
        const Eigen::Vector3d initial =
            centre + radius * Eigen::Vector3d(std::cos(angle), std::sin(angle), 0);
        if (map.getVoxelStatus(initial) != VoxelStatus::kFree) continue;
        Eigen::Vector3d bottom = initial;
        // A rolling window bounds search. An unbounded backend is deliberately
        // conservative: never infer ground beyond one flight-band height.
        bottom.z() = window ? window->min().z() : initial.z() - params.band_high_m;
        if (bottom.z() >= initial.z()) continue;
        Eigen::Vector3d ground;
        if (map.getRayStatus(initial, bottom, true, ground) !=
            VoxelStatus::kOccupied) continue;
        const double surface_z = ground.z() + resolution / 2;
        if (surface_z >= initial.z()) continue;
        Eigen::Vector3d position = initial;
        position.z() = std::clamp(initial.z(), surface_z + low_m,
                                  surface_z + params.band_high_m);
        // Both generated viewpoints and exact fallback endpoints share this
        // admission; only generated candidates may clamp their proposed height.
        const bool ok = transit
            ? admittedTransitAboveSurface(map, position, surface_z, params)
            : admittedAboveSurface(map, position, surface_z, params);
        if (!ok || scouting.inside(position) || no_go.inside(position)) continue;

        DroneViewpoint view;
        view.state << position, std::atan2(centre.y() - position.y(),
                                           centre.x() - position.x());
        view.cluster_id = cluster.id;
        view.dependency = cluster.bounds;
        const Eigen::Vector3d reach = Eigen::Vector3d::Constant(
            std::max(clear_m, params.gain_range_m));
        view.dependency.extend(position - reach);
        view.dependency.extend(position + reach);
        view.dependency.extend(initial);
        // The whole ground-search column, including the surface cell, is an
        // admission dependency even when it lies outside the gain sphere.
        view.dependency.extend(Eigen::Vector3d(initial.x(), initial.y(),
                                               surface_z - resolution));
        result.push_back(std::move(view));
      }
    }
  };
  const auto collectVertical = [&](bool transit) {
    const double clear_m = transit ? params.transit_lateral_clearance_m : params.dwell_clearance_m;
    const double dep_reach = std::max(
        std::max(clear_m, params.gain_range_m), params.vertical_enclosure_radius_m);
    const auto tryCandidate = [&](const Eigen::Vector3d& position, double yaw) {
      if (scouting.inside(position) || no_go.inside(position)) return;
      for (const auto& existing : result)
        if ((existing.state.head<3>() - position).norm() < 0.5) return;
      if (!admittedVerticalShaft(map, position, params, transit)) return;
      DroneViewpoint view;
      view.state << position, yaw;
      view.cluster_id = cluster.id;
      view.dependency = cluster.bounds;
      const Eigen::Vector3d reach = Eigen::Vector3d::Constant(dep_reach);
      view.dependency.extend(position - reach);
      view.dependency.extend(position + reach);
      result.push_back(std::move(view));
    };
    for (double dz : {-1.5, 0.0, 1.5}) {
      tryCandidate(centre + Eigen::Vector3d(0.0, 0.0, dz), 0.0);
      for (double radius : {1.5, 3.0}) {
        for (int azimuth = 0; azimuth < 8; ++azimuth) {
          const double angle = azimuth * (2 * kPi / 8);
          const Eigen::Vector3d pos =
              centre + Eigen::Vector3d(radius * std::cos(angle), radius * std::sin(angle), dz);
          tryCandidate(pos, std::atan2(centre.y() - pos.y(), centre.x() - pos.x()));
        }
      }
    }
  };
  collect(false);
  if (result.empty() && params.allow_transit_viewpoints) collect(true);
  if (params.allow_vertical_viewpoints) {
    const bool had_floor_views = !result.empty();
    collectVertical(false);
    if (!had_floor_views && result.empty() && params.allow_transit_viewpoints)
      collectVertical(true);
  }
  return result;
}

int visibleFrontierGain(const MapInterface& map, const StateVec& view,
                        const DroneCluster& cluster,
                        const DroneViewpointParams& params) {
  validate(map, params);
  int gain = 0;
  for (const auto& key : cluster.voxels)
    if (visibleVoxel(map, view, key, params)) ++gain;
  return gain;
}

GainEvaluation::GainEvaluation(const DroneViewpoint& view,
                               const DroneCluster& cluster)
    : state_(view.state), voxels_(cluster.voxels) {}

bool GainEvaluation::advance(const MapInterface& map,
                             const DroneViewpointParams& params,
                             const std::function<bool()>& expired) {
  validate(map, params);
  while (!complete()) {
    if (expired && expired()) return false;
    if (visibleVoxel(map, state_, voxels_[next_], params)) ++visible_;
    ++next_;
  }
  return true;
}

}  // namespace mgg
