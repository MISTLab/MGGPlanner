// The rolling local voxel map shared by ground and drone local planning.
//
// A dense ring buffer of ternary voxels over a fixed window centred on the
// robot, in its odometry frame. Voxels that scroll out of the window are
// forgotten; outside the window every status is kUnknown. Keys are those of
// the world-anchored grid (mgg::keyOf), so they survive scrolling.
//
// Every mutating call returns the MapChange it made: the regions whose
// ternary state or measured support height changed, plus the slabs evicted
// from and entering the window
// on a scroll. The revision changes only with such a change. There are no
// per-consumer cursors: the driver hands each consumer the MapChange of the
// call it made.
//
// Occupancy uses: hit/miss probability .7/.4,
// clamping .12/.97, occupied threshold .5, maximum range 20 m. Each scan
// updates a voxel at most once, and a hit in the scan outranks a miss, so a
// single grazing ray cannot flip a voxel that is solidly observed occupied.
//
// Independent of the persistent map backend.

#ifndef MGG_MAP_OCTOMAP_ROLLING_VOXEL_MAP_H_
#define MGG_MAP_OCTOMAP_ROLLING_VOXEL_MAP_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <mutex>
#include <tuple>
#include <utility>
#include <vector>

#include <Eigen/Geometry>

#include "mgg_core/dirty_region.h"
#include "mgg_core/map_interface.h"
#include "mgg_core/types.h"

namespace mgg {

struct RollingWindowParams {
  Eigen::Vector3d window_size_m{16, 16, 6};
  /// Drones set this: the window then recentres in z on the vehicle. Ground
  /// robots leave it unset, and the window's z follows only once the robot
  /// is a metre off its centre.
  bool follow_vertical = false;
  double resolution = 0.2;
};

class RollingVoxelMap : public MapInterface {
 public:
  /// Throws std::invalid_argument for a non-positive or non-finite size or
  /// resolution, or a window too large to allocate densely.
  explicit RollingVoxelMap(const RollingWindowParams& params);

  /// Another robot's body as reported: a vertical cylinder of `radius`
  /// round `at`, from `bottom` up, in this map's frame.
  struct PeerBody {
    Eigen::Vector2d at = Eigen::Vector2d::Zero();
    double radius = 0;
    double bottom = -std::numeric_limits<double>::infinity();
  };
  /// Recentres on `robot`, then integrates rays from `origin` to each point.
  /// A ray passing over the measured surface in an occupied voxel leaves it.
  /// Returns that fell inside another robot's reported body (`peers`) are
  /// kept while it stands there and forgotten once it has moved more than a
  /// body length away: an occupied voxel such a return hit is held for the
  /// body where it then stood, and turns unknown once no reported body is
  /// within its diameter of there. A ray passing over a body's top never
  /// clears it, and a robot that stood behind four others in a hangar kept
  /// their faces as walls across its way for two minutes after they had
  /// gone (fleet6-integ9-r1, 2026-11-20).
  MapChange insertScan(const std::vector<Eigen::Vector3d>& points,
                       const Eigen::Vector3d& origin,
                       const Eigen::Vector3d& robot,
                       const std::vector<PeerBody>& peers = {});
  /// Occupied voxels held for a reported body (insertScan).
  std::size_t peerHeldCount() const { return peer_held_.size(); }
  /// Scrolls the window to centre on `robot` (in z only with
  /// follow_vertical). The first call places the window.
  MapChange recenter(const Eigen::Vector3d& robot);
  /// Forgets every voxel and places the window on `robot`, z included.
  MapChange reset(const Eigen::Vector3d& robot);

  /// The closed window: a point on its max face belongs to its last voxel.
  /// Empty before the window is placed.
  Eigen::AlignedBox3d window() const;
  std::optional<Eigen::AlignedBox3d> windowBounds() const override {
    return window();
  }
  /// Continuous 3D signed distance (metres) and gradient to the nearest
  /// occupied voxel in the rolling window, rebuilt lazily on revision change.
  std::optional<DistanceGradient> distanceAndGradient(
      const Eigen::Vector3d& position) const override;
  std::uint64_t revision() const { return revision_; }
  VoxelKey keyOf(const Eigen::Vector3d& p) const;
  Eigen::Vector3d centerOf(const VoxelKey& key) const;

  // ------------------------------------------------------ MapInterface

  double getResolution() const override { return resolution_; }
  /// Every cell starts unknown; scans carve free space and mark returns.
  bool observesFreeSpace() const override { return true; }
  bool getAxisAlignedXYCellCenter(const Eigen::Vector2d& position,
                                  Eigen::Vector2d& center) const override;
  /// True once a scan has been integrated since construction or reset.
  bool getStatus() const override { return placed_ && has_data_; }
  VoxelStatus getVoxelStatus(const Eigen::Vector3d& position) const override;
  VoxelStatus getRayStatus(const Eigen::Vector3d& view_point,
                           const Eigen::Vector3d& voxel_to_test,
                           bool stop_at_unknown_voxel) const override;
  VoxelStatus getRayStatus(const Eigen::Vector3d& view_point,
                           const Eigen::Vector3d& voxel_to_test,
                           bool stop_at_unknown_voxel,
                           Eigen::Vector3d& end_voxel) const override;
  /// Same occupied voxel as getRayStatus, with its highest measured return
  /// height instead of its quantized center. Ordinary collision queries keep
  /// their conservative whole-voxel semantics.
  VoxelStatus getGroundRayStatus(const Eigen::Vector3d& view_point,
                                 const Eigen::Vector3d& voxel_to_test,
                                 bool stop_at_unknown_voxel,
                                 Eigen::Vector3d& end_voxel) const override;
  /// Any occupied voxel the closed box touches: kOccupied; otherwise, with
  /// `stop_at_unknown_voxel`, any unknown one: kUnknown.
  VoxelStatus getBoxStatus(const Eigen::Vector3d& center,
                           const Eigen::Vector3d& size,
                           bool stop_at_unknown_voxel) const override;
  /// As the column box query, but an occupied voxel counts only where the
  /// XY bounds of its returns meet `footprint`.
  VoxelStatus getStaticCellStatus(const Eigen::Vector3d& center, double height,
                                  bool stop_at_unknown_voxel, bool strict,
                                  const Eigen::AlignedBox2d& footprint) const override;
  VoxelStatus getPathStatus(const Eigen::Vector3d& start,
                            const Eigen::Vector3d& end,
                            const Eigen::Vector3d& box_size,
                            bool stop_at_unknown_voxel) const override;
  void getScanStatus(
      const Eigen::Vector3d& pos,
      const std::vector<Eigen::Vector3d>& multiray_endpoints, GainCounts& gain,
      std::vector<std::pair<Eigen::Vector3d, VoxelStatus>>& voxel_log,
      const SensorModel& sensor) override;
  void getScanStatusIterative(
      const Eigen::Vector3d& pos,
      const std::vector<Eigen::Vector3d>& multiray_endpoints, GainCounts& gain,
      std::vector<std::pair<Eigen::Vector3d, VoxelStatus>>& voxel_log,
      const SensorModel& sensor) override;
  /// Unsupported: a mutation outside insertScan/recenter/reset would bypass
  /// the MapChange consumers rely on.
  bool augmentFreeBox(const Eigen::Vector3d&,
                      const Eigen::Vector3d&) override {
    return false;
  }
  void augmentFreeFrustum() override {}
  /// Forgets every voxel and bumps the revision, keeping the window. Drivers
  /// that need the MapChange call reset() instead.
  void resetMap() override;
  void extractLocalMap(const Eigen::Vector3d& center,
                       const Eigen::Vector3d& bounding_box_size,
                       std::vector<Eigen::Vector3d>& occupied_voxels,
                       std::vector<Eigen::Vector3d>& free_voxels) override;
  void extractLocalMapAlongAxis(const Eigen::Vector3d& center,
                                const Eigen::Vector3d& axis,
                                const Eigen::Vector3d& bounding_box_size,
                                std::vector<Eigen::Vector3d>& occupied_voxels,
                                std::vector<Eigen::Vector3d>& free_voxels) override;
  /// Occupied voxel centres within `range`; known free ones as well with
  /// `include_unknown_voxels`.
  void getLocalPointcloud(const Eigen::Vector3d& center, double range,
                          double yaw, std::vector<Eigen::Vector3d>& points,
                          bool include_unknown_voxels = false) override;
  void getFreeSpacePointCloud(
      const std::vector<Eigen::Vector3d>& multiray_endpoints,
      const StateVec& state, std::vector<Eigen::Vector3d>& points) override;
  void setRaycastingParams(bool, double) override {}
  void setRobotRadius(double) override {}

 private:
  bool inWindow(std::int64_t x, std::int64_t y, std::int64_t z) const;
  /// The storage slot of a voxel in the window (only those).
  std::size_t slot(std::int64_t x, std::int64_t y, std::int64_t z) const;
  /// inWindow and slot together: false outside the window, else `s` is
  /// slot(x, y, z).
  bool windowSlot(std::int64_t x, std::int64_t y, std::int64_t z, std::size_t& s) const;
  void setOrigin(const VoxelKey& origin);
  VoxelStatus status(std::int64_t x, std::int64_t y, std::int64_t z) const;
  /// The window voxel holding `p`, max faces included.
  bool cellOf(const Eigen::Vector3d& p, VoxelKey& key) const;
  VoxelKey originFor(const Eigen::Vector3d& robot) const;
  void clearAll();
  void clearCell(std::size_t slot);
  Eigen::AlignedBox3d windowAt(const VoxelKey& origin) const;
  VoxelStatus box(const Eigen::Vector3d& center, const Eigen::Vector3d& size,
                  bool stop_at_unknown,
                  const Eigen::AlignedBox2d* footprint = nullptr) const;
  template <class F>
  bool walk(const Eigen::Vector3d& a, const Eigen::Vector3d& b, F visit) const;

  double resolution_;
  bool follow_vertical_;
  std::array<std::int64_t, 3> dims_{};
  bool placed_ = false;
  bool has_data_ = false;
  /// Key of the window's min voxel, and its slot coordinates (the key
  /// modulo dims_), kept with it by setOrigin.
  VoxelKey origin_;
  std::array<std::int64_t, 3> ring_{};
  std::uint64_t revision_ = 0;
  std::vector<float> log_odds_;
  std::vector<VoxelStatus> status_;
  /// Highest observed return while this voxel remains occupied. Cleared
  /// with occupancy, reset, and scrolling; height changes invalidate users.
  std::vector<double> surface_max_z_;
  std::vector<double> scan_surface_max_z_;
  /// XY bounds of the returns while this voxel remains occupied, in eighths
  /// of a voxel rounded outward from its min corner: min x, max x, min y,
  /// max y; of all its returns, then of those in its upper half (a round
  /// tube's wall slopes through a voxel; a body starting above its middle
  /// meets only the upper ones). kNoReturns when none. Cleared and reported
  /// as surface_max_z_.
  using ReturnBounds = std::array<std::uint8_t, 8>;
  std::vector<ReturnBounds> return_xy_;
  std::vector<ReturnBounds> scan_return_xy_;
  /// Per-scan scratch: 0 untouched, 1 miss, 2 hit; reset after each scan.
  std::vector<std::uint8_t> scan_mark_;
  /// Per-scan scratch: which returns hit the voxel, kByPeer (inside a
  /// reported body) and/or kByOther; reset after each scan.
  std::vector<std::uint8_t> scan_hit_by_;
  std::vector<std::pair<std::size_t, VoxelKey>> scan_touched_;
  /// Occupied voxels only returns inside a reported body hold: the body as
  /// it stood then, by voxel key.
  std::map<std::tuple<std::int32_t, std::int32_t, std::int32_t>, PeerBody> peer_held_;
  void ensureEsdf() const;
  struct EsdfLock {
    std::mutex mutex;
    EsdfLock() = default;
    EsdfLock(const EsdfLock&) {}
    EsdfLock& operator=(const EsdfLock&) { return *this; }
  };
  mutable EsdfLock esdf_lock_;
  mutable std::uint64_t esdf_revision_ = 0;
  mutable bool esdf_valid_ = false;
  mutable std::vector<float> esdf_;
};

}  // namespace mgg

#endif  // MGG_MAP_OCTOMAP_ROLLING_VOXEL_MAP_H_
