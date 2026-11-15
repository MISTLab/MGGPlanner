#include "mgg_ros/planner_node.h"

#include <algorithm>
#include <tf2/exceptions.h>

namespace mgg_ros {
namespace {
bool samePlacement(const mgg::MolaSnapshotRequest& a, const mgg::MolaSnapshotRequest& b) {
  return a.coverage_revision && b.coverage_revision &&
      a.component_id == b.component_id && a.epoch == b.epoch &&
      a.coverage_revision->deployment_frame == b.coverage_revision->deployment_frame &&
      a.coverage_revision->map_epoch == b.coverage_revision->map_epoch &&
      mgg::sameCoverageSolution(*a.coverage_revision, *b.coverage_revision) &&
      a.deployment_from_component.matrix() == b.deployment_from_component.matrix() &&
      a.component_from_navigation.matrix() == b.component_from_navigation.matrix();
}
}  // namespace

void PlannerNode::setupCoverageRoutes() {
  rclcpp::SubscriptionOptions options;
  options.callback_group = callback_group_;
  coverage_route_sub_ = create_subscription<mgg_msgs::msg::LocalPath>(
      "local_planner/local_path", rclcpp::QoS(10).reliable(),
      [this](mgg_msgs::msg::LocalPath::ConstSharedPtr message) { onCoverageLocalPath(message); }, options);
  // Trouble spots: the local planner's blocked spots come in; the other
  // robots' go out to it.
  blocked_spots_sub_ = create_subscription<geometry_msgs::msg::PoseArray>(
      "local_planner/blocked_spots", rclcpp::QoS(1).reliable().transient_local(),
      [this](geometry_msgs::msg::PoseArray::ConstSharedPtr message) { onBlockedSpots(message); }, options);
  shared_blocked_pub_ = create_publisher<geometry_msgs::msg::PoseArray>(
      "local_planner/shared_blocked_spots", rclcpp::QoS(1).reliable().transient_local());
}

bool PlannerNode::coverageRouteAuthorityMatches(const mgg::MolaSnapshotRequest& authority) const {
  if (!coverageSkeletonReady()) return false;
  const auto active = mola_map_->activeRequest();
  const auto latest = mola_map_->latestCoverageRequest();
  return active && latest && samePlacement(authority, *active) && samePlacement(authority, *latest);
}

void PlannerNode::rememberCoverageGuidance(const mgg_msgs::msg::GlobalGuidance& message) {
  if (!objectiveRouteIsGuidance() || message.kind != message.TARGET || !coverageSkeletonReady()) return;
  const auto authority = mola_map_->activeRequest();
  if (!authority || !coverageRouteAuthorityMatches(*authority)) return;
  const auto& mode = guidance_.mode();
  if (!coverage_route_authorities_.empty() && coverage_route_authorities_.back().session != mode.session_id)
    coverage_route_authorities_.clear();
  coverage_route_authorities_.push_back({mode.session_id, mode.request_id, message.sequence_id,
      rclcpp::Time(message.header.stamp).nanoseconds(), *authority,
      coverage_target_cell_,
      coverage_target_cell_ && coverage_->find(*coverage_target_cell_)
          ? coverage_->find(*coverage_target_cell_)->evidence : std::nullopt,
      coverage_target_cell_ ? currentCoverageOfferId(*coverage_target_cell_) : ""});
  while (coverage_route_authorities_.size() > 8) coverage_route_authorities_.pop_front();
}

bool PlannerNode::addCoverageCertifiedRoute(const std::vector<mgg::StateVec>& route,
                                           const mgg::MolaSnapshotRequest& authority) {
  if (route.size() < 2 || route.size() > 4096 || !coverageRouteAuthorityMatches(authority) ||
      coverage_skeleton_poses_.empty()) return false;
  auto anchor = coverage_skeleton_poses_.rbegin()->first;
  const auto& trail = coverage_skeleton_->trail();
  if (!trail.empty() && coverage_skeleton_poses_.count(trail.back().keyframe)) anchor = trail.back().keyframe;
  const Eigen::Isometry3d deployment_from_navigation =
      authority.deployment_from_component * authority.component_from_navigation;
  const Eigen::Isometry3d anchor_from_navigation =
      coverage_skeleton_poses_.at(anchor).inverse() * deployment_from_navigation;
  std::vector<mgg::CoverageAnchor> samples;
  samples.reserve(route.size());
  for (const auto& point : route) {
    if (!point.allFinite()) return false;
    samples.push_back({anchor, anchor_from_navigation * point.head<3>()});
  }
  if (!coverageRouteAuthorityMatches(authority) ||
      !coverage_skeleton_->addCertifiedRoute(samples, coverage_skeleton_->revision())) return false;
  coverage_skeleton_distances_.clear();
  return true;
}

void PlannerNode::onCoverageLocalPath(mgg_msgs::msg::LocalPath::ConstSharedPtr message) {
  const std::lock_guard<std::recursive_mutex> lock(planner_mutex_);
  const auto& mode = guidance_.mode();
  if (!objectiveRouteIsGuidance() || mode.mode == mode.IDLE || message->session_id.empty() ||
      message->session_id != mode.session_id || message->request_id != mode.request_id ||
      message->header.frame_id.empty() || message->epoch == 0 || message->sequence_id == 0 ||
      message->guidance_sequence_id == 0 || message->map_revision == 0 || message->poses.size() < 2 || message->poses.size() > 4096 ||
      message->reverse.size() != message->poses.size() || message->kind > message->BREAK ||
      message->prefix_length > message->poses.size()) return;
  const auto stamp = rclcpp::Time(message->header.stamp).nanoseconds();
  const auto current = now().nanoseconds();
  if (stamp < 0 || stamp > current || current - stamp > 2000000000LL) return;
  Eigen::Isometry3d navigation_from_path = Eigen::Isometry3d::Identity();
  if (message->header.frame_id != world_frame_) {
    try {
      const auto transform = tf_buffer_->lookupTransform(world_frame_, message->header.frame_id,
          rclcpp::Time(message->header.stamp), rclcpp::Duration::from_seconds(0));
      const auto& t = transform.transform.translation;
      const auto& q = transform.transform.rotation;
      const Eigen::Quaterniond rotation(q.w, q.x, q.y, q.z);
      if (!rotation.coeffs().allFinite() || std::abs(rotation.norm() - 1) > 1e-6) return;
      navigation_from_path.linear() = rotation.toRotationMatrix();
      navigation_from_path.translation() = Eigen::Vector3d(t.x, t.y, t.z);
      if (!navigation_from_path.matrix().allFinite()) return;
    } catch (const tf2::TransformException&) { return; }
  }
  // Where the robot is heading, whether or not the path extends the skeleton.
  {
    const auto& p = message->poses.back().position;
    noteCoveragePathEnd(navigation_from_path * Eigen::Vector3d(p.x, p.y, p.z));
  }
  const auto remembered = std::find_if(coverage_route_authorities_.begin(), coverage_route_authorities_.end(),
      [&](const auto& item) { return item.session == message->session_id && item.request == message->request_id &&
          item.guidance_sequence == message->guidance_sequence_id && item.stamp_ns <= stamp; });
  if (remembered == coverage_route_authorities_.end() || !coverageRouteAuthorityMatches(remembered->authority)) return;
  if (coverage_route_session_ == message->session_id) {
    if (stamp < coverage_route_stamp_ ||
        (message->epoch == coverage_route_epoch_ && message->sequence_id <= coverage_route_sequence_) ||
        (message->epoch != coverage_route_epoch_ &&
         (message->kind != message->START || stamp <= coverage_route_stamp_))) return;
  }
  std::vector<mgg::StateVec> route;
  route.reserve(message->poses.size());
  for (const auto& pose : message->poses) {
    const auto& p = pose.position;
    const Eigen::Vector3d placed = navigation_from_path * Eigen::Vector3d(p.x, p.y, p.z);
    route.emplace_back(placed.x(), placed.y(), placed.z(), 0);
  }
  if (!addCoverageCertifiedRoute(route, remembered->authority)) return;
  coverage_route_session_ = message->session_id;
  coverage_route_epoch_ = message->epoch;
  coverage_route_sequence_ = message->sequence_id;
  coverage_route_stamp_ = stamp;
}
}  // namespace mgg_ros
