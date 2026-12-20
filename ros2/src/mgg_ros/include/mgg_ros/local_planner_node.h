// The ground local planner process (mgg_local_planner_node): drives
// LocalPlanningCore from the robot's own cloud, odometry, guidance, no-go
// zones, executor feedback and set_mode, and publishes certified local
// paths, their invalidations, status and the traversability grid.
//
// Name mggplanner_node (it reads the planner's parameter file), namespace
// <robot>/mgg/local_planner. Relative topics: local_path,
// local_path_feedback, local_path_invalidation, status, traversability,
// global_guidance, pointcloud, odometry, no_go_zones; service set_mode.
// With depth.enabled, depth_image and camera_info feed the same rolling map;
// depth_image_used publishes accepted images for bounded, faithful replay.
//
// Callbacks are serialized: one mutex guards the core. A scan without TF at
// its stamp is dropped and counted. The odometry frame is the first
// odometry header's frame; outputs are in it.
//
// Native events (C4a, mgg_ros/local_events.h), logged through RCLCPP_INFO
// for the namespace's robot: local_request per accepted set_mode,
// local_plan per planning cycle of a session in EXPLORE or FOLLOW_ROUTE,
// local_status when status, reason, session or request changes. local_plan
// carries input_callbacks_ms: the wall time the node's thread spent in input
// callbacks since the previous cycle, the plans they ran excluded.

#ifndef MGG_ROS_LOCAL_PLANNER_NODE_H_
#define MGG_ROS_LOCAL_PLANNER_NODE_H_

#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>

#include <geometry_msgs/msg/pose_array.hpp>
#include <mgg_msgs/msg/global_guidance.hpp>
#include <mgg_msgs/msg/local_path.hpp>
#include <mgg_msgs/msg/local_path_feedback.hpp>
#include <mgg_msgs/msg/local_path_invalidation.hpp>
#include <mgg_msgs/msg/local_planner_status.hpp>
#include <mgg_msgs/srv/set_local_planner_mode.hpp>
#include <nav_msgs/msg/occupancy_grid.hpp>
#include <nlohmann/json.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

#include "mgg_ros/local_planning_core.h"

namespace mgg {

class LocalPlannerNode : public rclcpp::Node {
 public:
  using SetMode = mgg_msgs::srv::SetLocalPlannerMode;

  explicit LocalPlannerNode(
      const rclcpp::NodeOptions& options = rclcpp::NodeOptions());

  // The subscription and service callbacks, public so a test can drive
  // them in a chosen order.
  void onPointCloud(const sensor_msgs::msg::PointCloud2& msg);
  void onDepth(const sensor_msgs::msg::Image& msg);
  void onCameraInfo(const sensor_msgs::msg::CameraInfo& msg);
  void onOdometry(const nav_msgs::msg::Odometry& msg);
  void onFeedback(const mgg_msgs::msg::LocalPathFeedback& msg);
  void onGuidance(const mgg_msgs::msg::GlobalGuidance& msg);
  void onNoGoZones(const geometry_msgs::msg::PoseArray& msg);
  void onSharedBlocked(const geometry_msgs::msg::PoseArray& msg);
  void onSetMode(const SetMode::Request& request, SetMode::Response& response);
  /// One planning cycle, as the planning_period_s timer runs it.
  void planCycle();

  /// The TF buffer scans and frame lookups read.
  tf2::BufferCore& tfBuffer() { return *tf_buffer_; }
  /// Scans dropped: before odometry, or without TF at their stamp.
  std::uint64_t droppedScans() const;
  /// For tests, between callbacks only: the core is not locked.
  const LocalPlanningCore& core() const { return core_; }

 private:
  void integrateCloud(const sensor_msgs::msg::PointCloud2& msg,
                      const sensor_msgs::msg::Image* depth = nullptr);
  LocalPlanningParams loadParameters();
  /// A planning cycle; it stops the input timer of a callback it runs in.
  void runPlan();
  void planAndPublish(double input_callbacks_ms);
  /// Times one input callback (input_time_), from construction under the
  /// lock to destruction.
  struct InputTimer {
    explicit InputTimer(LocalPlannerNode& node);
    ~InputTimer();
    LocalPlannerNode& node;
  };
  void publishInvalidations(bool plan_after);
  void publishGrid(bool force = false);
  std::optional<Eigen::Isometry3d> lookup(const std::string& frame) const;
  /// Logs one native event stamped `seconds` (node clock); a payload p0's
  /// envelope refuses is a warning, never a planning failure.
  void emitEvent(const std::string& kind, const nlohmann::json& payload,
                 double seconds);

  mutable std::mutex mutex_;
  std::unique_ptr<tf2_ros::Buffer> tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;
  double no_go_radius_m_ = 0;
  double planning_budget_s_ = 0;
  LocalPlanningCore core_;
  std::string odom_frame_;
  std::optional<StateVec> base_;
  bool follow_needs_guidance_ = false;
  std::chrono::steady_clock::time_point follow_requested_at_{};
  Eigen::Vector3d follow_goal_ = Eigen::Vector3d::Zero();
  std::string follow_goal_frame_;
  std::uint64_t dropped_scans_ = 0;
  std::string robot_id_;
  /// Status, reason, session and request of the last local_status event.
  std::string last_status_event_;
  std::uint64_t attempt_sequence_ = 0;
  std::optional<sensor_msgs::msg::CameraInfo> camera_info_;
  bool depth_body_frame_ = false;
  std::int64_t last_depth_ns_ = 0;
  std::int64_t scan_min_period_ns_ = 0;
  std::int64_t last_scan_ns_ = 0;
  std::chrono::steady_clock::time_point last_grid_pub_{};
  /// Input callback time since the last planning cycle, and when the open
  /// callback (or its part after a plan it ran) began.
  std::chrono::steady_clock::duration input_time_{};
  std::optional<std::chrono::steady_clock::time_point> input_since_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr depth_used_pub_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr depth_sub_;
  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr camera_info_sub_;

  rclcpp::Publisher<mgg_msgs::msg::LocalPath>::SharedPtr path_pub_;
  rclcpp::Publisher<mgg_msgs::msg::LocalPathInvalidation>::SharedPtr
      invalidation_pub_;
  rclcpp::Publisher<mgg_msgs::msg::LocalPlannerStatus>::SharedPtr status_pub_;
  rclcpp::Publisher<nav_msgs::msg::OccupancyGrid>::SharedPtr grid_pub_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_sub_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odometry_sub_;
  rclcpp::Subscription<mgg_msgs::msg::LocalPathFeedback>::SharedPtr
      feedback_sub_;
  rclcpp::Subscription<mgg_msgs::msg::GlobalGuidance>::SharedPtr guidance_sub_;
  rclcpp::Subscription<geometry_msgs::msg::PoseArray>::SharedPtr no_go_sub_;
  // Trouble spots: this robot's blocked spots go to the global planner,
  // which sends them to the other robots; theirs come back.
  rclcpp::Publisher<geometry_msgs::msg::PoseArray>::SharedPtr blocked_pub_;
  rclcpp::Subscription<geometry_msgs::msg::PoseArray>::SharedPtr shared_blocked_sub_;
  rclcpp::Subscription<geometry_msgs::msg::PoseArray>::SharedPtr peer_positions_sub_;
  std::size_t blocked_published_ = 0;
  rclcpp::Service<SetMode>::SharedPtr set_mode_srv_;
  rclcpp::TimerBase::SharedPtr timer_;
};

}  // namespace mgg

#endif  // MGG_ROS_LOCAL_PLANNER_NODE_H_
