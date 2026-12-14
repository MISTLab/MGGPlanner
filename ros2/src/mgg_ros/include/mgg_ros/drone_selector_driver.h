// The drone viewpoint selector's ROS driver (exploration v2, aerial only).
//
// Owns the drone's RollingVoxelMap and the DroneSelector. Inputs, relative to
// the planner's namespace: `scan_points` (PointCloud2) and `scan_origin`
// (PointStamped), both already in the planning frame (the drone's
// scan/points_odom and scan/origin_odom), and `odometry`. Output: the typed
// selector status, mgg_msgs/LocalPlannerStatus on `viewpoint_selector/status`.
//
// Scans: a cloud and an origin pair by exact stamp. Each queue holds at most
// kSelectorScanQueueDepth entries, and an entry older than
// kSelectorScanMaxAgeS at a tick is dropped unpaired. A cloud or origin in
// another frame is rejected. Pairs are integrated inside the timed tick, so
// scan integration counts against the cycle's deadline_ms budget. Until a
// paired scan has been integrated the selector does not run: an unpaired or
// wrong-frame scan never builds a hits-only map or certifies exhaustion.
//
// Odometry missing, in another frame or older than kSelectorOdometryStaleS
// gives waiting_for_map: the tick then neither integrates nor selects, and
// answer() returns no goal (keeping the commitment). A rejected odometry
// message holds until a valid one arrives.
//
// The window follows fresh odometry on every tick, scans or not. A move that
// leaves nothing of the old window resets the map: it waits for a scan
// again rather than reporting unobserved space as exhausted.
//
// Sessions: a request with a new session_id resets the selector's session
// (commitment and retirements). The status carries the latest accepted
// session_id and request_id.
//
// Invalidation: a commitment handed out by answer() and then dropped by
// setExclusions or a cycle (not by arrival) publishes a status at once with
// reason "commitment_invalidated". It keeps its original stamp while the
// reason persists, which is until the next answer() or a new session. The
// status is otherwise published when it changes, and at least every
// kSelectorHeartbeatS.
//
// Locking: one driver mutex guards everything here. A caller holding the
// planner mutex may call in (planner mutex, then driver mutex); the driver's
// own timer and subscriptions never take the planner mutex.

#ifndef MGG_ROS_DRONE_SELECTOR_DRIVER_H_
#define MGG_ROS_DRONE_SELECTOR_DRIVER_H_

#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include <geometry_msgs/msg/point_stamped.hpp>
#include <mgg_msgs/msg/local_planner_status.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>

#include "mgg_core/no_go_zones.h"
#include "mgg_core/params.h"
#include "mgg_core/coverage_grid.h"
#include "mgg_core/types.h"
#include "mgg_map_octomap/drone_selector.h"
#include "mgg_map_octomap/rolling_voxel_map.h"

namespace mgg_ros {

/// The selector timer's period: at most 10 Hz.
constexpr double kSelectorPeriodS = 0.15;
constexpr std::size_t kSelectorScanQueueDepth = 10;
constexpr double kSelectorScanMaxAgeS = 0.5;
constexpr double kSelectorOdometryStaleS = 0.5;
constexpr double kSelectorHeartbeatS = 1.0;

/// The identity of one drone plan request (C6a).
struct SelectorRequest {
  std::string session_id;
  std::string request_id;
  bool continuation = false;
};

/// One atomic, read-only view of cached selector evidence: the frontiers a
/// drone without coverage evidence adds to the global graph and exports.
struct SelectorFrontierSnapshot {
  std::vector<mgg::DroneViewpoint> viewpoints;
  Eigen::AlignedBox3d window;
  std::vector<Eigen::AlignedBox3d> pending_regions;
};

class DroneSelectorDriver {
 public:
  /// Throws std::invalid_argument for invalid selector or window parameters.
  DroneSelectorDriver(rclcpp::Node& node, const std::string& planning_frame,
                      const mgg::DroneSelectorParams& selector,
                      const mgg::RollingWindowParams& window);

  /// Must be spun separately from the planner pool.
  void addCallbackGroupTo(rclcpp::Executor& executor);

  void onScanPoints(sensor_msgs::msg::PointCloud2::ConstSharedPtr msg);
  void onScanOrigin(geometry_msgs::msg::PointStamped::ConstSharedPtr msg);
  void onOdometry(nav_msgs::msg::Odometry::ConstSharedPtr msg);
  /// One timed cycle: scan integration, then the selector's cycle.
  void tick(const rclcpp::Time& now);
  void setExclusions(const mgg::NoGoZones& scouting,
                     const mgg::NoGoZones& no_go);
  mgg::SelectorAnswer answer(const mgg::StateVec& state,
                             const SelectorRequest& request,
                             const rclcpp::Time& now);

  /// A missing cell withholds local goals; clear restores unrestricted P1
  /// selection or the final all-window completion check.
  void setCoverageTarget(std::optional<mgg::CoverageCellId> cell,
                         const Eigen::Isometry3d& deployment_from_navigation);
  void clearCoverageTarget();
  /// DroneSelector::setOpen, under the driver's lock.
  void setOpen(std::function<bool(const Eigen::Vector3d&)> open);
  /// DroneSelector::setPeerSeen, under the driver's lock.
  void setPeerSeen(std::function<bool(const Eigen::Vector3d&)> peer_seen);
  /// Current rolling observations must certify every segment, including any
  /// connector from the physical pose. A skeleton alone is not a certificate.
  std::vector<mgg::StateVec> certifiedGuidance(
      const std::vector<mgg::StateVec>& route, const mgg::RobotParams& robot,
      const rclcpp::Time& now) const;
  // Home goals keep explicit hover altitude; EGO owns connecting motion.
  bool homeEndpointAdmissible(const mgg::StateVec& endpoint,
                              const rclcpp::Time& now) const;
  bool explorationEndpointAdmissible(const mgg::StateVec& endpoint,
                                    const rclcpp::Time& now) const;
  std::vector<mgg::DroneViewpoint> validatedViewpoints() const;
  SelectorFrontierSnapshot frontierSnapshot() const;
  /// Far answers share the driver's sequence with local commitments.
  std::uint64_t allocateGoalId();

  /// The latest status, published or not.
  mgg_msgs::msg::LocalPlannerStatus status() const;

 private:
  friend struct DroneSelectorDriverTestPeer;
  struct QueuedPoints {
    std::int64_t stamp_ns = 0;
    std::vector<Eigen::Vector3d> points;
  };
  struct QueuedOrigin {
    std::int64_t stamp_ns = 0;
    Eigen::Vector3d origin;
  };
  /// A goal answer() handed out, while the selector holds it.
  struct Handed {
    std::uint64_t goal_id = 0;
    Eigen::Vector3d position;
  };

  /// Why odometry is unusable at `now_ns`; empty when it is fresh.
  std::string odometryProblem(std::int64_t now_ns) const;
  /// Why a request cannot be answered from the map now: odometry, then no
  /// map data or a map change the selector has not cycled over; empty when
  /// ready.
  std::string readiness(std::int64_t now_ns) const;
  /// Recentres the window on fresh odometry, scans or not. A move leaving
  /// nothing of the old window resets the map, which then waits for a scan.
  void followOdometry();
  /// Why no scan has been integrated: a rejected frame, then an unpaired
  /// scan, else no_scan.
  std::string scanProblem() const;
  void dropExpiredScans(std::int64_t now_ns);
  /// Pairs the queued scans by exact stamp and integrates them, oldest
  /// first; the change they made.
  mgg::MapChange integrateScans();
  /// After a cycle: a handed goal the selector no longer holds, and not
  /// reached, was invalidated.
  void checkHanded(const mgg::SelectorReport& report);
  void markInvalidated();
  /// Advances the driver's time, which never goes backwards.
  void observeTime(std::int64_t now_ns);
  void updateStatus(mgg::LocalStatus status, const std::string& reason,
                    std::uint64_t map_revision, bool force);

  rclcpp::Node& node_;
  const std::string planning_frame_;
  const mgg::DroneSelectorParams params_;
  mutable std::mutex mutex_;
  mgg::RollingVoxelMap map_;
  mgg::DroneSelector selector_;
  bool coverage_restricted_ = false;
  std::optional<mgg::CoverageCellId> coverage_target_;
  Eigen::Isometry3d coverage_from_navigation_ = Eigen::Isometry3d::Identity();
  std::uint64_t last_goal_id_ = 0;
  /// Called with mutex_ held (including from the selector's commit callback).
  std::uint64_t allocateGoalIdLocked();
  /// Map changes made since the selector's last cycle.
  mgg::MapChange undelivered_;
  std::vector<Eigen::AlignedBox3d> pending_regions_;

  std::deque<QueuedPoints> points_;
  std::deque<QueuedOrigin> origins_;
  /// Why the latest rejected cloud or origin was rejected for its frame.
  std::string frame_problem_;
  /// A cloud was dropped without its origin.
  bool unpaired_ = false;
  std::optional<mgg::StateVec> pose_;
  std::int64_t pose_stamp_ns_ = 0;
  /// Why the latest odometry message was rejected; empty after a good one.
  std::string odometry_rejected_;

  std::string session_id_;
  std::string request_id_;
  std::optional<Handed> handed_;
  /// The invalidation's stamp while its reason persists.
  std::optional<std::int64_t> invalidated_ns_;
  std::int64_t last_invalidation_ns_ = 0;
  /// The latest status, reason and revision the selector or the inputs
  /// gave, before an invalidation overrides the reason.
  mgg::LocalStatus last_status_ = mgg::LocalStatus::kWaitingForMap;
  std::string last_reason_ = "no_odometry";
  std::uint64_t last_revision_ = 0;
  std::optional<std::int64_t> now_ns_;
  std::optional<std::int64_t> published_ns_;
  mgg_msgs::msg::LocalPlannerStatus status_;

  rclcpp::CallbackGroup::SharedPtr group_;
  rclcpp::Publisher<mgg_msgs::msg::LocalPlannerStatus>::SharedPtr status_pub_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr points_sub_;
  rclcpp::Subscription<geometry_msgs::msg::PointStamped>::SharedPtr origin_sub_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odometry_sub_;
  rclcpp::TimerBase::SharedPtr timer_;
};

}  // namespace mgg_ros

#endif  // MGG_ROS_DRONE_SELECTOR_DRIVER_H_
