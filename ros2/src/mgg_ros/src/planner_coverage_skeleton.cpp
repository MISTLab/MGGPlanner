#include "mgg_ros/planner_node.h"

#include <algorithm>
#include <limits>
#include <nlohmann/json.hpp>

namespace mgg_ros {
namespace {
bool sameSkeletonPlacement(const mgg::MolaSnapshotRequest& a,
                           const mgg::MolaSnapshotRequest& b) {
  if (!a.coverage_revision || !b.coverage_revision) return false;
  const auto& x = *a.coverage_revision;
  const auto& y = *b.coverage_revision;
  return a.component_id == b.component_id && a.epoch == b.epoch &&
      x.deployment_frame == y.deployment_frame && x.map_epoch == y.map_epoch &&
      x.solution_revision == y.solution_revision &&
      x.solution_optimizer == y.solution_optimizer && x.solution_origin == y.solution_origin &&
      a.deployment_from_component.matrix() == b.deployment_from_component.matrix() &&
      a.component_from_navigation.matrix() == b.component_from_navigation.matrix();
}
}  // namespace

void PlannerNode::recordCoverageOdometry(nav_msgs::msg::Odometry::ConstSharedPtr msg) {
  std::lock_guard<std::mutex> lock(coverage_odometry_mutex_);
  const auto stamp = rclcpp::Time(msg->header.stamp).nanoseconds();
  if (msg->header.frame_id != world_frame_ || stamp < 0 ||
      (coverage_odometry_stamp_ >= 0 && stamp < coverage_odometry_stamp_)) {
    coverage_odometry_gap_ = true;
    coverage_odometry_.clear();
    coverage_odometry_stamp_ = -1;
    return;
  }
  if (stamp == coverage_odometry_stamp_) return;
  if ((coverage_odometry_stamp_ >= 0 && stamp - coverage_odometry_stamp_ > 1000000000LL) ||
      coverage_odometry_.size() >= 2048) {
    coverage_odometry_gap_ = true;
    coverage_odometry_.clear();
  }
  coverage_odometry_stamp_ = stamp;
  if (droneExplorationV2()) {
    // Every quarter metre flown, whatever flies it: exploring, an objective
    // or the operator. Bounded while no map placement takes them.
    const auto& p = msg->pose.pose.position;
    const Eigen::Vector3d position(p.x, p.y, p.z);
    if (drone_flown_pending_.empty() || (drone_flown_pending_.back() - position).norm() >= 0.25)
      drone_flown_pending_.push_back(position);
    if (drone_flown_pending_.size() > 4096) drone_flown_pending_.pop_front();
  }
  coverage_odometry_.push_back(std::move(msg));
}

bool PlannerNode::coverageSkeletonReady() const {
  if (!coverage_skeleton_ready_ || !coverage_skeleton_ || !mola_map_ ||
      !coverage_skeleton_request_ || !mola_map_->authorityValid()) return false;
  const auto active = mola_map_->activeRequest();
  const auto latest = mola_map_->latestCoverageRequest();
  return active && latest && sameSkeletonPlacement(*active, *coverage_skeleton_request_) &&
      sameSkeletonPlacement(*latest, *coverage_skeleton_request_);
}

void PlannerNode::refreshCoverageSkeleton() {
  const auto refresh = [&]() {
  if (!mola_map_ || !keyframe_source_) {
    coverage_skeleton_ready_ = false;
    return;
  }
  auto evidence = mola_map_->coverageEvidence();
  const auto request = mola_map_->activeRequest();
  // Geometry publication may lag without changing any anchored placement.
  // Keep consuming actual odometry in that case; this evidence is used only
  // to stamp the skeleton, never to ingest coverage or claim completion.
  if (!evidence && coverageSkeletonReady()) evidence = coverage_skeleton_evidence_;
  if (!evidence || !request || !request->coverage_revision) {
    coverage_skeleton_ready_ = false;
    return;
  }
  const auto now = std::chrono::steady_clock::now();
  if (evidence == coverage_skeleton_evidence_ && coverage_skeleton_read_at_ &&
      now - *coverage_skeleton_read_at_ < std::chrono::seconds(1)) return;
  coverage_skeleton_read_at_ = now;
  coverage_skeleton_ready_ = false;
  KeyframeTrajectory trajectory;
  std::string error;
  if (!keyframe_source_->read(trajectory, error) || trajectory.poses.empty() ||
      trajectory.identities.size() != trajectory.poses.size() ||
      trajectory.component_id != request->component_id || trajectory.epoch != request->epoch ||
      trajectory.revision < request->graph_revision || !trajectory.solution_identity) return;
  const auto& revision = evidence->revision;
  const auto& identity = *trajectory.solution_identity;
  if (identity[0] != revision.solution_revision || identity[1] != revision.solution_optimizer ||
      identity[2] != revision.solution_origin) return;
  const auto layer = robot_params_.type == mgg::RobotType::kGroundRobot
      ? mgg::CoverageLayer::kGround : mgg::CoverageLayer::kAerial;
  const bool reset = !coverage_skeleton_ ||
      coverage_skeleton_->revision().deployment_frame != revision.deployment_frame ||
      coverage_skeleton_->revision().map_epoch != revision.map_epoch;
  if (reset) {
    coverage_skeleton_ = std::make_unique<mgg::CoverageSkeleton>(revision, layer);
    coverage_skeleton_ids_.clear();
    coverage_skeleton_next_id_ = 1;
    coverage_skeleton_poses_.clear();
    coverage_home_continuous_ = true;
    coverage_home_check_pending_ = true;
    coverage_home_loss_reason_.clear();
  }
  mgg::CoverageSkeleton::Keyframes poses;
  for (std::size_t i = 0; i < trajectory.poses.size(); ++i) {
    auto entry = coverage_skeleton_ids_.find(trajectory.identities[i]);
    if (entry == coverage_skeleton_ids_.end())
      entry = coverage_skeleton_ids_.emplace(trajectory.identities[i], coverage_skeleton_next_id_++).first;
    poses.emplace(entry->second, request->deployment_from_component * trajectory.poses[i]);
  }
  bool changed = poses.size() != coverage_skeleton_poses_.size();
  for (const auto& [id, pose] : poses) {
    const auto old = coverage_skeleton_poses_.find(id);
    if (old == coverage_skeleton_poses_.end() || old->second.matrix() != pose.matrix()) changed = true;
  }
  if (!coverage_skeleton_->applySolution(revision, poses)) return;
  coverage_skeleton_poses_ = std::move(poses);
  std::deque<nav_msgs::msg::Odometry::ConstSharedPtr> samples;
  bool gap = false;
  {
    std::lock_guard<std::mutex> lock(coverage_odometry_mutex_);
    samples.swap(coverage_odometry_);
    gap = coverage_odometry_gap_;
    coverage_odometry_gap_ = false;
  }
  if (gap) {
    coverage_skeleton_->breakTrail();
    coverage_home_continuous_ = false;
    coverage_home_loss_reason_ = "odometry_gap";
    gap = false;
  }
  const auto deployment_from_navigation =
      request->deployment_from_component * request->component_from_navigation;
  const auto anchor_id = coverage_skeleton_ids_.at(trajectory.identities.back());
  const auto anchor_from_deployment = coverage_skeleton_poses_.at(anchor_id).inverse();
  std::vector<mgg::CoverageAnchor> chain;
  if (!coverage_skeleton_->trail().empty()) chain.push_back(coverage_skeleton_->trail().back());
  for (const auto& sample : samples) {
    const auto& p = sample->pose.pose.position;
    // Store the same reference point as certified LocalPath poses. This is
    // a fixed body-to-driving-height conversion, not additional motion.
    const Eigen::Vector3d navigation = physicalAnchorAtDrivingHeight(
        mgg::StateVec(p.x, p.y, p.z, 0)).head<3>();
    if (!navigation.allFinite()) { gap = true; break; }
    const mgg::CoverageAnchor anchor{anchor_id,
        anchor_from_deployment * (deployment_from_navigation * navigation)};
    if (chain.empty() || !(chain.back() == anchor)) chain.push_back(anchor);
  }
  if (coverage_home_check_pending_ && !samples.empty()) {
    coverage_home_check_pending_ = false;
    const auto& p = samples.front()->pose.pose.position;
    const Eigen::Vector3d component = request->component_from_navigation * Eigen::Vector3d(p.x, p.y, p.z);
    const Eigen::Vector3d delta = component - trajectory.poses.front().translation();
    // A restarted node away from the recorded home must not rename its start home.
    if ((layer == mgg::CoverageLayer::kGround ? delta.head<2>().norm() : delta.norm()) > reach_distance_)
      { coverage_home_continuous_ = false;
        coverage_home_loss_reason_ = "restarted_away_from_home"; }
  }
  const std::size_t overlap = coverage_skeleton_->trail().empty() ? 0 : 1;
  if (chain.size() > overlap) {
    if (gap || !coverage_skeleton_->appendTrail(chain, revision).accepted) {
      coverage_skeleton_->breakTrail();
      coverage_home_continuous_ = false;
      coverage_home_loss_reason_ = "odometry_gap";
    } else changed = true;
  }
  if (changed || reset) coverage_skeleton_distances_.clear();
  coverage_skeleton_request_ = request;
  coverage_skeleton_evidence_ = evidence;
  coverage_skeleton_ready_ = true;
  };
  refresh();
  publishCoverageHomeConnectivity();
}

void PlannerNode::publishCoverageHomeConnectivity() {
  if (!coverage_home_status_pub_)
    coverage_home_status_pub_ = create_publisher<std_msgs::msg::String>(
        "home_connectivity", rclcpp::QoS(1).reliable().transient_local());
  nlohmann::json payload = {{"status", "pending"}, {"reason", "awaiting_current_home_evidence"}};
  const auto active = mola_map_ ? mola_map_->activeRequest() : std::nullopt;
  if (active && active->coverage_revision) {
    const auto& revision = *active->coverage_revision;
    payload["deployment_frame"] = revision.deployment_frame;
    payload["component_id"] = active->component_id;
    payload["map_epoch"] = active->epoch;
    payload["mapping_graph_revision"] = active->graph_revision;
    payload["geometry_revision"] = active->geometry_revision;
    payload["solution_order"] = {revision.solution_revision, revision.solution_optimizer};
    payload["solution_origin"] = revision.solution_origin;
  }
  if (coverageSkeletonReady() && coverage_skeleton_ &&
      !coverage_home_check_pending_ &&
      (!coverage_skeleton_->trail().empty() || !coverage_home_loss_reason_.empty())) {
    const auto home = coverageSkeletonHomeRoute();
    const bool available = home.status == mgg::CoverageRouteStatus::kReached && !home.points.empty();
    payload["status"] = available ? "available" : "lost";
    payload["reason"] = available ? "recorded_home_connected" :
        (coverage_home_loss_reason_.empty() ? "home_anchor_unavailable" : coverage_home_loss_reason_);
  }
  const auto encoded = payload.dump();
  if (encoded == coverage_home_last_status_) return;
  coverage_home_last_status_ = encoded;
  std_msgs::msg::String message;
  message.data = encoded;
  coverage_home_status_pub_->publish(message);
}

const std::map<mgg::CoveragePortalId, double>& PlannerNode::coverageSkeletonDistances(mgg::CoveragePortalId from) {
  static const std::map<mgg::CoveragePortalId, double> empty;
  if (!coverageSkeletonReady()) return empty;
  auto cached = coverage_skeleton_distances_.find(from);
  if (cached == coverage_skeleton_distances_.end())
    cached = coverage_skeleton_distances_.emplace(from, coverage_skeleton_->distances(from)).first;
  return cached->second;
}
std::optional<Eigen::Vector3d> PlannerNode::coverageSkeletonPortalPosition(mgg::CoveragePortalId id) const {
  if (!coverageSkeletonReady()) return std::nullopt;
  const auto portal = coverage_skeleton_->portals().find(id);
  if (portal == coverage_skeleton_->portals().end() || !portal->second.active) return std::nullopt;
  const auto frame = coverage_skeleton_poses_.find(portal->second.anchor.keyframe);
  if (frame == coverage_skeleton_poses_.end()) return std::nullopt;
  return frame->second * portal->second.anchor.local;
}
mgg::CoverageRoute PlannerNode::coverageSkeletonRoute(mgg::CoveragePortalId from, mgg::CoveragePortalId to) const {
  return coverageSkeletonReady() ? coverage_skeleton_->route(from, to) : mgg::CoverageRoute{};
}
mgg::CoverageRoute PlannerNode::coverageSkeletonHomeRoute() const {
  if (!coverageSkeletonReady() || !coverage_home_continuous_) return {};
  {
    std::lock_guard<std::mutex> lock(coverage_odometry_mutex_);
    if (coverage_odometry_gap_) return {};
  }
  auto route = coverage_skeleton_->routeHome();
  mgg::CoverageGrid cells(coverage_skeleton_->revision());
  const auto layer = robot_params_.type == mgg::RobotType::kGroundRobot
      ? mgg::CoverageLayer::kGround : mgg::CoverageLayer::kAerial;
  std::optional<mgg::CoverageCellId> previous;
  for (const auto& point : route.points) {
    const auto cell = cells.id(point, layer);
    if (!cell || (previous && (std::abs(cell->x - previous->x) > 1 ||
        std::abs(cell->y - previous->y) > 1 || std::abs(cell->z - previous->z) > 1))) return {};
    previous = cell;
  }
  return route;
}

bool PlannerNode::coverageObjectiveRoute(const Eigen::Vector3d& goal,
    std::vector<geometry_msgs::msg::Point>& route, bool require_home) const {
  route.clear();
  if (!coverageSkeletonReady()) return false;
  const auto active = mola_map_->activeRequest();
  if (!active) return false;
  const Eigen::Isometry3d navigation_from_deployment =
      active->component_from_navigation.inverse() * active->deployment_from_component.inverse();
  const auto home = coverageSkeletonHomeRoute();
  // Home requests use the physical base reference; trail samples use the
  // driving reference. Keep the caller's coordinates unchanged on the wire.
  const Eigen::Vector3d matching_goal = goal.allFinite()
      ? physicalAnchorAtDrivingHeight(mgg::StateVec(goal.x(), goal.y(), goal.z(), 0)).head<3>().eval()
      : goal;
  // A drone's home is recorded landed, on its pad; its goal is a hover over it.
  const auto atHome = [&](const Eigen::Vector3d& end) {
    const Eigen::Vector3d delta = navigation_from_deployment * end - matching_goal;
    return (robot_params_.type == mgg::RobotType::kAerialRobot
        ? delta.head<2>().norm() : delta.norm()) <= .5;
  };
  mgg::CoverageRoute selected;
  if (require_home || !goal.allFinite()) {
    if (home.status != mgg::CoverageRouteStatus::kReached || home.points.empty() ||
        (goal.allFinite() && !atHome(home.points.back()))) return false;
    selected = home;
  } else if (home.status == mgg::CoverageRouteStatus::kReached && !home.points.empty() &&
      atHome(home.points.back())) {
    selected = home;
  } else {
    std::optional<mgg::CoveragePortalId> source;
    for (auto i = coverage_skeleton_->trail().rbegin();
         i != coverage_skeleton_->trail().rend() && !source; ++i)
      source = coverage_skeleton_->portal(*i);
    if (!source) return false;
    const auto reachable = coverage_skeleton_->distances(*source);
    std::optional<mgg::CoveragePortalId> target;
    double nearest = std::numeric_limits<double>::infinity();
    for (const auto& entry : reachable) {
      const auto point = coverageSkeletonPortalPosition(entry.first);
      if (!point) continue;
      const double distance = (navigation_from_deployment * *point - goal).squaredNorm();
      if (distance < nearest) { nearest = distance; target = entry.first; }
    }
    if (!target) return false;
    selected = coverageSkeletonRoute(*source, *target);
  }
  if (selected.status != mgg::CoverageRouteStatus::kReached) return false;
  for (const auto& point : selected.points) {
    const Eigen::Vector3d navigation = navigation_from_deployment * point;
    geometry_msgs::msg::Point output;
    output.x = navigation.x(); output.y = navigation.y(); output.z = navigation.z();
    route.push_back(output);
  }
  if (goal.allFinite()) {
    geometry_msgs::msg::Point output;
    output.x = goal.x(); output.y = goal.y(); output.z = goal.z();
    route.push_back(output);
  }
  return !route.empty() && coverageSkeletonReady();
}
}  // namespace mgg_ros
