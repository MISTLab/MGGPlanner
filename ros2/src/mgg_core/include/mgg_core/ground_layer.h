// Incrementally certified 2.5D terrain over a rolling MapInterface window.
#ifndef MGG_CORE_GROUND_LAYER_H_
#define MGG_CORE_GROUND_LAYER_H_

#include <map>
#include <mutex>
#include <set>
#include <utility>
#include <chrono>
#include <cstdint>
#include <optional>
#include <vector>

#include "mgg_core/dirty_region.h"
#include "mgg_core/distance_transform.h"
#include "mgg_core/ground_projection.h"

namespace mgg {

enum class GroundVerdict {
  kUnknown,
  kPending,
  kAdmitted,
  kRefusedStepGrade,
  kRefusedOverhang,
  /// No ground there at all: seen through, with the cell beyond it, to
  /// 0.3 m under the floor it was reached from; and, where floor is
  /// observed beside it within a step under that one, to under that floor
  /// too (else it is taken to stand at it: unknown).
  kRefusedDrop
};

struct GroundLayerParams {
  /// Used only by maps without windowBounds(); resolution still follows map.
  Eigen::Vector2d window_size_m{16, 16};
};

class GroundLayer {
 public:
  GroundLayer(const MapInterface& map, const PlanningParams& planning,
              const RobotParams& robot,
              const GroundLayerParams& params = GroundLayerParams{});
  /// robot is the driving anchor: the seed floor hint is its z minus
  /// max_ground_height. ground_z only initializes unseen dependency boxes;
  /// it does not substitute for observed support or override that hint.
  void reset(const Eigen::Vector3d& robot, double ground_z);
  /// Refreshes an unsupported seed from corrected odometry as well as
  /// scrolling the grid. ground_z has the same meaning as in reset().
  void recenter(const Eigen::Vector3d& robot, double ground_z);
  void withdraw(const MapChange& change);
  /// The robot stands in the disk where it started (StandingStart): its
  /// lidar cannot see the ground near itself. A disk column with no ground
  /// found under it then counts as supported at the seed floor hint; ground
  /// observed in the disk is used as observed, so a drop stays refused, and
  /// so does a column the lidar looked into (free kGroundBridgeHoleDepth
  /// below the hint). In a column wholly in the disk an unknown body band
  /// passes; occupied still refuses. Elsewhere unknown stays unknown, in
  /// the body band of a column reaching past the disk's edge too. A change
  /// withdraws the columns the two disks read differently, and every
  /// column whose admission rests on one of them.
  void setStandingStart(const std::optional<StandingStart>& standing);
  /// Rechecks dirty columns, nearest the robot first, except that columns
  /// whose dependency reaches one of `first` (an executing commitment's
  /// dependencies) come before all others. A column is measured again only
  /// when the map under it changed or the floor it is measured from moved;
  /// otherwise its last measurement stands.
  void recheck(std::chrono::steady_clock::time_point deadline,
               const std::vector<Eigen::AlignedBox3d>& first = {});
  /// Pending means work since the last change, not completed unknown space.
  int pendingCount() const;
  bool pending(const Eigen::AlignedBox3d& region) const;
  GroundVerdict verdict(const Eigen::Vector2d& position) const;
  /// The floor round the robot's centre `at` (driving height) is ground it
  /// stood on: observed, and a place to stop (driven()). The columns under a
  /// footprint of `size`, facing `heading`, are exported admitted to the
  /// follower's costmap (occupancy()); they excuse nothing in certification.
  /// Where its physical body meets returns the map holds, the map is wrong
  /// (occupiedUnderBody()).
  void markDriven(const Eigen::Vector3d& at, double heading, const Eigen::Vector2d& size);
  bool driven(const Eigen::Vector2d& position) const;
  /// Under a footprint the robot has driven (the follower's costmap).
  bool swept(const Eigen::Vector2d& position) const;
  /// Whether the robot's physical body, at some pose it drove, met returns
  /// the map then held occupied in the cell holding `position` (the column
  /// over the body's height, the body's part of the cell): the map's error.
  bool occupiedUnderBody(const Eigen::Vector2d& position) const;
  /// Current-floor support for direct grid search. Pending, refused, unknown
  /// and synthetic standing-start columns never provide a search destination.
  /// Reads the same retained columns as the exported terrain layer.
  std::optional<double> observedGroundHeight(const Eigen::Vector2d& position) const;
  /// Attribution only: the column that refused a footprint (refusedUnder).
  struct RefusedColumn {
    GroundVerdict verdict = GroundVerdict::kUnknown;
    Eigen::Vector2d centre = Eigen::Vector2d::Zero();
    /// Its own ground, where it was observed.
    std::optional<double> ground_z;
    /// A drop the footprint clears, but by less than the margin.
    bool margin = false;
    /// Under the footprint where the robot stands, and nearer.
    bool under_standing = false;
    /// Under a footprint the robot has driven (attribution only).
    bool swept = false;
  };
  /// A footprint the robot's body has been in (DrivenPoses): the floor under
  /// its centre then (driving height less max_ground_height), its tilt then
  /// and its centre.
  struct BodyThere {
    double floor = 0;
    double tilt = 0;
    Eigen::Vector2d centre = Eigen::Vector2d::Zero();
  };
  /// Whether a footprint of `size` centred at `at`, facing `heading`,
  /// overlaps a column exported as refused (occupancy 100): Nav2's costmap
  /// would put that footprint on lethal terrain. A drop counts within
  /// `drop_margin` of the footprint too. A column under the same footprint
  /// at `standing` (its centre, and heading in [3]), where the robot stands,
  /// counts only once the footprint's centre comes nearer it: the robot is
  /// on it, and may leave it, but not go further onto it. With `there`, the
  /// footprint is one the robot's body has been in: a column under it
  /// refuses it only if the ground there has changed since, a void now or
  /// ground lower than the body's support was by more than
  /// max_footprint_step (bodySupported). `why`, if given, names the column
  /// that refused.
  bool refusedUnder(const Eigen::Vector2d& at, double heading,
                    const Eigen::Vector2d& size, double drop_margin = 0,
                    const StateVec* standing = nullptr,
                    RefusedColumn* why = nullptr, const BodyThere* there = nullptr) const;
  /// Row-major, x fastest: admitted 0, refused 100, unknown/pending -1.
  std::vector<int8_t> occupancy() const;
  /// Continuous 2D signed distance (metres) and planar gradient (z = 0) to
  /// the nearest refused terrain column (or bordering body-height wall),
  /// rebuilt lazily when terrain verdicts change. Returns std::nullopt outside
  /// the grid or before placement.
  std::optional<DistanceGradient> distanceAndGradient(
      const Eigen::Vector2d& position) const;
  Eigen::Vector2d origin() const { return origin_; }
  /// Diagnostics only (mgg_local_replay --ground-dump): a column as the
  /// flood left it. `parent` is the column its floor was judged from (the
  /// reference of a drop), or -1.
  struct ColumnState {
    Eigen::Vector2d centre = Eigen::Vector2d::Zero();
    GroundVerdict verdict = GroundVerdict::kUnknown;
    bool observed = false, standing = false, dirty = false;
    double ground_z = 0;
    int parent = -1;
  };
  int columnCount() const { return static_cast<int>(columns_.size()); }
  ColumnState columnState(int index) const;

 private:
  friend struct GroundLayerPendingTestPeer;
  struct Column {
    GroundVerdict verdict = GroundVerdict::kUnknown;
    bool dirty = true;
    bool observed = false;
    bool evaluated = false;  // clean but unreached columns may join a later flood
    bool standing = false;   // supported only by the standing start
    double ground_z = 0;
    int parent = -1;
    Eigen::AlignedBox3d dependency;
    // What its last measurement read besides the map under it (dependency):
    // the floor it was measured from, the seed floor hint, and the lowest
    // floor beside it (read only where no ground was found). `measured` is
    // cleared when the map under it, the standing disk at it or its parent
    // changes otherwise than in a flood, and when its verdict is changed
    // otherwise than by measuring it (a drop answered by the floor beside it).
    bool measured = false;
    bool parent_standing = false;
    double reference = 0, seed_hint = 0, beside = 0;
  };
  int index(const Eigen::Vector2d& position) const;
  Eigen::Vector2d center(int index) const;
  double dependencyRadius() const;
  Eigen::AlignedBox3d dependency(int index, double ground_z) const;
  void place(const Eigen::Vector3d& robot, double ground_z, bool clear);
  void refreshUnsupportedSeed();
  void markPending(int index);
  /// Pending, and measured again when rechecked.
  void markChanged(int index);
  void replaceColumn(int index, const Column& checked);
  void withdrawDescendants();
  /// Calls visit(i) for every column whose dependency may reach `region`
  /// (and possibly others), until one returns true; whether one did.
  template <class Visit>
  bool anyColumnNear(const Eigen::AlignedBox3d& region, Visit visit) const;
  /// Whether the voxel of column `index` holding height z is known free.
  bool seenUnder(int index, double z) const;
  /// Whether a floor `height` under another is a step down from it by the
  /// step-and-grade limit.
  bool stepDown(double height) const;
  const MapInterface& map_;
  const PlanningParams planning_;
  const double projection_length_;  // one depth for rays and their dependencies
  const RobotParams robot_params_;
  const GroundLayerParams params_;
  const double resolution_;
  Eigen::Vector2d origin_ = Eigen::Vector2d::Zero();
  Eigen::Vector3d robot_ = Eigen::Vector3d::Zero();
  double seed_ground_hint_ = 0;
  std::optional<StandingStart> standing_;
  int width_ = 0, height_ = 0, seed_ = -1;
  int pending_count_ = 0;
  int refused_count_ = 0;
  // Retained dependency boxes do not move when near-equal grid centres remap.
  // Bound their accumulated XY displacement without adding a spatial index.
  double retained_dependency_drift_ = 0;
  std::vector<Column> columns_;
  void ensureEsdf() const;
  struct EsdfLock {
    std::mutex mutex;
    EsdfLock() = default;
    EsdfLock(const EsdfLock&) {}
    EsdfLock& operator=(const EsdfLock&) { return *this; }
  };
  mutable EsdfLock esdf_lock_;
  mutable bool esdf_dirty_ = true;
  mutable std::vector<float> esdf_;
  // withdrawDescendants' scratch, kept to spare an allocation per change:
  // each column's children (child_begin_ ranges into children_) and the
  // columns withdrawn.
  std::vector<int> child_begin_, child_fill_, children_, queue_;
  // World cell -> the floor height the robot stood on there.
  std::map<std::pair<long, long>, double> driven_;
  std::set<std::pair<long, long>> swept_;
  std::set<std::pair<long, long>> occupied_under_body_;
  // Column i's ground has not changed since the body was there: not a void
  // now, and nowhere lower than the body's support by more than a step.
  bool bodySupported(int column, const BodyThere& there) const;
  // The pose (x, y, z, heading) occupied_under_body_ was last read at.
  Eigen::Vector4d body_recorded_at_ = Eigen::Vector4d::Constant(std::nan(""));
  std::pair<long, long> drivenKey(const Eigen::Vector2d& p) const {
    return {std::lround(std::floor(p.x() / resolution_)),
            std::lround(std::floor(p.y() / resolution_))};
  }
};

}  // namespace mgg
#endif  // MGG_CORE_GROUND_LAYER_H_
