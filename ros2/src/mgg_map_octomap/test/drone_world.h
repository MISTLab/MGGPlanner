// Test-only drone worlds: ray-cast scenes of solid boxes, scanned into a
// RollingVoxelMap with the drone's window through insertScan.
//
// Interiors are bounded by 0.4 m solids. Robot poses in the tests sit on
// voxel centres (0.1 + k * 0.2) so axis-parallel rays never run along a
// voxel face.

#ifndef MGG_MAP_OCTOMAP_TEST_DRONE_WORLD_H_
#define MGG_MAP_OCTOMAP_TEST_DRONE_WORLD_H_

#include <vector>

#include <Eigen/Geometry>

#include "mgg_core/dirty_region.h"
#include "mgg_map_octomap/rolling_voxel_map.h"
#include "synthetic_scan.h"

namespace mgg::test {

constexpr double kDroneWall = 0.4;

/// The drone's rolling window: 20 x 20 x 8 m, 0.2 m voxels, following z.
inline RollingWindowParams droneWindowParams() {
  RollingWindowParams params;
  params.window_size_m = {20, 20, 8};
  params.follow_vertical = true;
  params.resolution = 0.2;
  return params;
}

/// A drone lidar: wider vertical field than the ground default.
inline SyntheticLidar droneLidar() {
  SyntheticLidar lidar;
  lidar.azimuth_rays = 180;
  lidar.elevation_rays = 31;
  lidar.min_elevation_rad = -M_PI / 4;
  lidar.max_elevation_rad = M_PI / 4;
  lidar.max_range_m = 20.0;
  return lidar;
}

inline Eigen::AlignedBox3d solid(double x0, double y0, double z0, double x1,
                                 double y1, double z1) {
  return Eigen::AlignedBox3d(Eigen::Vector3d(x0, y0, z0),
                             Eigen::Vector3d(x1, y1, z1));
}

/// Floor, ceiling and four walls around the closed box `interior`.
inline void addShell(SyntheticScene& scene, const Eigen::AlignedBox3d& in) {
  const Eigen::Vector3d lo = in.min(), hi = in.max();
  const double t = kDroneWall;
  scene.solids.push_back(solid(lo.x() - t, lo.y() - t, lo.z() - t,
                               hi.x() + t, hi.y() + t, lo.z()));
  scene.solids.push_back(solid(lo.x() - t, lo.y() - t, hi.z(), hi.x() + t,
                               hi.y() + t, hi.z() + t));
  scene.solids.push_back(
      solid(lo.x() - t, lo.y() - t, lo.z(), lo.x(), hi.y() + t, hi.z()));
  scene.solids.push_back(
      solid(hi.x(), lo.y() - t, lo.z(), hi.x() + t, hi.y() + t, hi.z()));
  scene.solids.push_back(
      solid(lo.x(), lo.y() - t, lo.z(), hi.x(), lo.y(), hi.z()));
  scene.solids.push_back(
      solid(lo.x(), hi.y(), lo.z(), hi.x(), hi.y() + t, hi.z()));
}

/// An 8 x 6 x 3 m room centred on the origin in x and y, floor at z = 0.
inline SyntheticScene droneRoom() {
  SyntheticScene scene;
  addShell(scene, solid(-4, -3, 0, 4, 3, 3));
  return scene;
}

/// A 60 x 4 x 3 m tunnel along x from x = -5, floor at z = 0.
inline SyntheticScene droneTunnel() {
  SyntheticScene scene;
  addShell(scene, solid(-5, -2, 0, 55, 2, 3));
  return scene;
}

/// A 3 m wide, 3 m tall L-corridor: east along y in [-1.5, 1.5] from
/// x = -1.5 to 20, then north along x in [17, 20] to y = 20.
inline SyntheticScene droneLCorridor() {
  const double t = kDroneWall;
  SyntheticScene scene;
  scene.solids.push_back(solid(-1.5 - t, -1.5 - t, -t, 20 + t, 20 + t, 0));
  scene.solids.push_back(solid(-1.5 - t, -1.5 - t, 3, 20 + t, 20 + t, 3 + t));
  // South and east outer walls.
  scene.solids.push_back(solid(-1.5 - t, -1.5 - t, 0, 20 + t, -1.5, 3));
  scene.solids.push_back(solid(20, -1.5, 0, 20 + t, 20 + t, 3));
  // Inner corner: north wall of the first leg, west wall of the second.
  scene.solids.push_back(solid(-1.5 - t, 1.5, 0, 17, 1.5 + t, 3));
  scene.solids.push_back(solid(17 - t, 1.5, 0, 17, 20 + t, 3));
  // End walls.
  scene.solids.push_back(solid(-1.5 - t, -1.5, 0, -1.5, 1.5, 3));
  scene.solids.push_back(solid(17, 20, 0, 20, 20 + t, 3));
  return scene;
}

/// A 12 x 12 x 12 m chamber centred on the origin in x and y, floor at
/// z = 0, with a 3 x 3 m pit 3 m deep in the middle of its floor.
inline SyntheticScene droneChamberWithPit() {
  const double t = kDroneWall;
  SyntheticScene scene;
  // Ceiling and the four chamber walls.
  scene.solids.push_back(solid(-6 - t, -6 - t, 12, 6 + t, 6 + t, 12 + t));
  scene.solids.push_back(solid(-6 - t, -6 - t, -3 - t, -6, 6 + t, 12));
  scene.solids.push_back(solid(6, -6 - t, -3 - t, 6 + t, 6 + t, 12));
  scene.solids.push_back(solid(-6, -6 - t, -3 - t, 6, -6, 12));
  scene.solids.push_back(solid(-6, 6, -3 - t, 6, 6 + t, 12));
  // The floor around the pit, solid down to the pit's bottom.
  scene.solids.push_back(solid(-6, -6, -3 - t, -1.5, 6, 0));
  scene.solids.push_back(solid(1.5, -6, -3 - t, 6, 6, 0));
  scene.solids.push_back(solid(-1.5, -6, -3 - t, 1.5, -1.5, 0));
  scene.solids.push_back(solid(-1.5, 1.5, -3 - t, 1.5, 6, 0));
  // The pit's bottom.
  scene.solids.push_back(solid(-1.5, -1.5, -3 - t, 1.5, 1.5, -3));
  return scene;
}

/// One drone lidar sweep of `scene` from `robot`, integrated into `map`.
inline MapChange droneScan(RollingVoxelMap& map, const SyntheticScene& scene,
                           const Eigen::Vector3d& robot) {
  return map.insertScan(syntheticScan(scene, robot, droneLidar()), robot,
                        robot);
}

}  // namespace mgg::test

#endif  // MGG_MAP_OCTOMAP_TEST_DRONE_WORLD_H_
