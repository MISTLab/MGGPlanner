#include "mgg_ros/drone_selector_driver.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <utility>

#include <sensor_msgs/point_cloud2_iterator.hpp>

#include "mgg_ros/conversions.h"
#include "mgg_ros/exploration_event.h"
#include "mgg_ros/local_path_conversions.h"

namespace mgg_ros {
namespace {

using Clock = std::chrono::steady_clock;
using Status = mgg_msgs::msg::LocalPlannerStatus;

std::int64_t toNs(double s) {
  return static_cast<std::int64_t>(std::llround(s * 1e9));
}

std::int64_t stampNs(const builtin_interfaces::msg::Time& stamp) {
  return static_cast<std::int64_t>(stamp.sec) * 1000000000LL + stamp.nanosec;
}

/// Appends `more` to `change`; the revision is the later one.
void merge(mgg::MapChange& change, const mgg::MapChange& more) {
  change.revision = std::max(change.revision, more.revision);
  change.everything = change.everything || more.everything;
  change.boxes.insert(change.boxes.end(), more.boxes.begin(), more.boxes.end());
}

/// Whether two closed windows share interior volume.
bool overlap(const Eigen::AlignedBox3d& a, const Eigen::AlignedBox3d& b) {
  for (int axis = 0; axis < 3; ++axis)
    if (a.min()[axis] >= b.max()[axis] || b.min()[axis] >= a.max()[axis])
      return false;
  return true;
}

bool hasFloatField(const sensor_msgs::msg::PointCloud2& cloud,
                   const std::string& name) {
  for (const auto& field : cloud.fields)
    if (field.name == name)
      return field.datatype == sensor_msgs::msg::PointField::FLOAT32;
  return false;
}

}  // namespace

void DroneSelectorDriver::addCallbackGroupTo(rclcpp::Executor& executor) {
  executor.add_callback_group(group_, node_.get_node_base_interface());
}

std::uint64_t DroneSelectorDriver::allocateGoalIdLocked() { return ++last_goal_id_; }

std::uint64_t DroneSelectorDriver::allocateGoalId() {
  const std::lock_guard<std::mutex> lock(mutex_);
  return allocateGoalIdLocked();
}

std::vector<mgg::DroneViewpoint> DroneSelectorDriver::validatedViewpoints() const {
  return frontierSnapshot().viewpoints;
}

SelectorFrontierSnapshot DroneSelectorDriver::frontierSnapshot() const {
  const std::lock_guard<std::mutex> lock(mutex_);
  SelectorFrontierSnapshot snapshot;
  snapshot.window = map_.window();
  snapshot.pending_regions = pending_regions_;
  if (!now_ns_ || !readiness(node_.now().nanoseconds()).empty()) {
    snapshot.pending_regions.push_back(snapshot.window);
  } else {
    snapshot.viewpoints = selector_.validatedViewpoints(map_);
  }
  return snapshot;
}

DroneSelectorDriver::DroneSelectorDriver(
    rclcpp::Node& node, const std::string& planning_frame,
    const mgg::DroneSelectorParams& selector,
    const mgg::RollingWindowParams& window)
    : node_(node),
      planning_frame_(planning_frame),
      params_(selector),
      map_(window),
      selector_(selector, [this] { return allocateGoalIdLocked(); }) {
  if (planning_frame_.empty())
    throw std::invalid_argument("DroneSelectorDriver: empty planning frame");
  status_.status = Status::WAITING_FOR_MAP;
  status_.reason = last_reason_;

  group_ = node_.create_callback_group(
      rclcpp::CallbackGroupType::MutuallyExclusive, false);
  rclcpp::SubscriptionOptions options;
  options.callback_group = group_;
  status_pub_ = node_.create_publisher<Status>(
      "viewpoint_selector/status", rclcpp::QoS(1).reliable().transient_local());
  points_sub_ = node_.create_subscription<sensor_msgs::msg::PointCloud2>(
      "scan_points", rclcpp::SensorDataQoS().keep_last(kSelectorScanQueueDepth),
      [this](sensor_msgs::msg::PointCloud2::ConstSharedPtr msg) {
        onScanPoints(msg);
      },
      options);
  origin_sub_ = node_.create_subscription<geometry_msgs::msg::PointStamped>(
      "scan_origin", rclcpp::QoS(kSelectorScanQueueDepth),
      [this](geometry_msgs::msg::PointStamped::ConstSharedPtr msg) {
        onScanOrigin(msg);
      },
      options);
  odometry_sub_ = node_.create_subscription<nav_msgs::msg::Odometry>(
      "odometry", rclcpp::QoS(10),
      [this](nav_msgs::msg::Odometry::ConstSharedPtr msg) { onOdometry(msg); },
      options);
  // Node time: simulated time in simulation, as the scans' stamps are.
  timer_ = node_.create_timer(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::duration<double>(kSelectorPeriodS)),
      [this] { tick(node_.now()); }, group_);
}

void DroneSelectorDriver::onScanPoints(
    sensor_msgs::msg::PointCloud2::ConstSharedPtr msg) {
  const std::int64_t stamp = stampNs(msg->header.stamp);
  if (msg->header.frame_id != planning_frame_) {
    RCLCPP_WARN_THROTTLE(node_.get_logger(), *node_.get_clock(), 5000,
                         "selector: rejecting scan points in frame '%s' "
                         "(planning in '%s')",
                         msg->header.frame_id.c_str(), planning_frame_.c_str());
    const std::lock_guard<std::mutex> lock(mutex_);
    frame_problem_ = "scan_frame:" + msg->header.frame_id;
    return;
  }
  // Pairing is by exact stamp: an unstamped cloud cannot pair.
  if (stamp == 0 || !hasFloatField(*msg, "x") || !hasFloatField(*msg, "y") ||
      !hasFloatField(*msg, "z"))
    return;
  QueuedPoints queued;
  queued.stamp_ns = stamp;
  queued.points.reserve(static_cast<std::size_t>(msg->width) * msg->height);
  sensor_msgs::PointCloud2ConstIterator<float> x(*msg, "x"), y(*msg, "y"),
      z(*msg, "z");
  for (; x != x.end(); ++x, ++y, ++z)
    if (std::isfinite(*x) && std::isfinite(*y) && std::isfinite(*z))
      queued.points.emplace_back(*x, *y, *z);
  if (queued.points.empty()) return;
  const std::lock_guard<std::mutex> lock(mutex_);
  points_.push_back(std::move(queued));
  if (points_.size() > kSelectorScanQueueDepth) {
    points_.pop_front();
    unpaired_ = true;
  }
}

void DroneSelectorDriver::onScanOrigin(
    geometry_msgs::msg::PointStamped::ConstSharedPtr msg) {
  const std::int64_t stamp = stampNs(msg->header.stamp);
  const Eigen::Vector3d origin(msg->point.x, msg->point.y, msg->point.z);
  const std::lock_guard<std::mutex> lock(mutex_);
  if (msg->header.frame_id != planning_frame_) {
    frame_problem_ = "scan_origin_frame:" + msg->header.frame_id;
    return;
  }
  if (stamp == 0 || !origin.allFinite()) return;
  origins_.push_back(QueuedOrigin{stamp, origin});
  if (origins_.size() > kSelectorScanQueueDepth) origins_.pop_front();
}

void DroneSelectorDriver::onOdometry(
    nav_msgs::msg::Odometry::ConstSharedPtr msg) {
  const mgg::StateVec pose = fromPoseMsg(msg->pose.pose);
  const std::lock_guard<std::mutex> lock(mutex_);
  if (msg->header.frame_id != planning_frame_) {
    odometry_rejected_ = "odometry_frame:" + msg->header.frame_id;
    return;
  }
  if (!pose.allFinite()) {
    odometry_rejected_ = "invalid_odometry";
    return;
  }
  odometry_rejected_.clear();
  pose_ = pose;
  pose_stamp_ns_ = stampNs(msg->header.stamp);
}

void DroneSelectorDriver::tick(const rclcpp::Time& now) {
  const std::lock_guard<std::mutex> lock(mutex_);
  // The cycle's budget starts here: scan integration counts against it.
  const auto start = Clock::now();
  // Capture the actual cycle before formatting/logging, including readiness
  // and scan integration even when no selector work can run.
  const auto emit_cycle = [&](const mgg::SelectorReport& report, bool selected,
                              const Clock::time_point& end) {
    const double duration_ms = std::chrono::duration<double, std::milli>(
        end - start).count();
    if (session_id_.empty() || request_id_.empty()) return;
    nlohmann::json payload = {
        {"duration_ms", duration_ms},
        {"outcome", report.commitment ? "goal" :
            (report.status == mgg::LocalStatus::kWaitingForMap ? "waiting_for_map" : "no_goal")},
        {"goal_id", report.commitment ? nlohmann::json(report.goal_id) : nlohmann::json(nullptr)},
        {"map_revision", report.map_revision}, {"session_id", session_id_},
        {"request_id", request_id_},
        {"measured_scope", "scan_integration+frontiers+candidates+selection"},
        {"pending_regions", report.pending_regions.size()}, {"complete", report.complete}};
    if (selected) payload["frontier_count"] = report.candidate_count;
    const std::string robot = robotIdFromNamespace(node_.get_namespace(), node_.get_name());
    RCLCPP_INFO(node_.get_logger(), "%s", explorationEventLine(
        "selector_cycle", robot, payload, now.seconds()).c_str());
  };
  const std::int64_t now_ns = now.nanoseconds();
  observeTime(now_ns);
  dropExpiredScans(now_ns);
  const std::string odometry = odometryProblem(now_ns);
  if (!odometry.empty()) {
    selector_.withholdCompletion();
    const auto end = Clock::now();
    updateStatus(mgg::LocalStatus::kWaitingForMap, odometry, map_.revision(),
                 false);
    mgg::SelectorReport report;
    report.map_revision = map_.revision();
    emit_cycle(report, false, end);
    return;
  }
  followOdometry();
  merge(undelivered_, integrateScans());
  if (!map_.getStatus()) {
    selector_.withholdCompletion();
    const auto end = Clock::now();
    updateStatus(mgg::LocalStatus::kWaitingForMap, scanProblem(),
                 map_.revision(), false);
    mgg::SelectorReport report;
    report.map_revision = map_.revision();
    emit_cycle(report, false, end);
    return;
  }
  const auto budget = std::chrono::duration_cast<Clock::duration>(
      std::chrono::duration<double, std::milli>(params_.deadline_ms));
  const auto expired = [start, budget] { return Clock::now() - start >= budget; };
  const mgg::MapChange change = std::exchange(undelivered_, mgg::MapChange{});
  const mgg::SelectorReport report =
      selector_.cycle(map_, change, *pose_, now.seconds(), expired);
  const auto end = Clock::now();
  pending_regions_ = report.pending_regions;
  checkHanded(report);
  updateStatus(report.status, report.reason, report.map_revision, false);
  emit_cycle(report, true, end);
}

void DroneSelectorDriver::setExclusions(const mgg::NoGoZones& scouting,
                                        const mgg::NoGoZones& no_go) {
  const std::lock_guard<std::mutex> lock(mutex_);
  selector_.setExclusions(scouting, no_go);
  // The selector drops a commitment inside either set at once.
  if (!handed_ || !(scouting.inside(handed_->position) ||
                    no_go.inside(handed_->position)))
    return;
  handed_.reset();
  markInvalidated();
  updateStatus(last_status_, last_reason_, last_revision_, true);
}

void DroneSelectorDriver::setCoverageTarget(
    std::optional<mgg::CoverageCellId> cell, const Eigen::Isometry3d& placement) {
  const std::lock_guard<std::mutex> lock(mutex_);
  if (coverage_restricted_ && coverage_target_ == cell &&
      coverage_from_navigation_.matrix() == placement.matrix()) return;
  coverage_restricted_ = true;
  coverage_target_ = cell;
  coverage_from_navigation_ = placement;
  const auto eligible = [cell, placement](const Eigen::Vector3d& point) {
    if (!cell || !placement.matrix().allFinite()) return false;
    mgg::CoverageGrid grid(mgg::CoverageRevision{"selector-index"});
    const auto id = grid.id(placement * point, cell->layer);
    return id && *id == *cell;
  };
  selector_.setEligibility(eligible);
  if (handed_ && !eligible(handed_->position)) {
    handed_.reset();
    markInvalidated();
    updateStatus(last_status_, last_reason_, last_revision_, true);
  }
}

void DroneSelectorDriver::setOpen(
    std::function<bool(const Eigen::Vector3d&)> open) {
  const std::lock_guard<std::mutex> lock(mutex_);
  selector_.setOpen(std::move(open));
}

void DroneSelectorDriver::setPeerSeen(
    std::function<bool(const Eigen::Vector3d&)> peer_seen) {
  const std::lock_guard<std::mutex> lock(mutex_);
  selector_.setPeerSeen(std::move(peer_seen));
}

void DroneSelectorDriver::clearCoverageTarget() {
  const std::lock_guard<std::mutex> lock(mutex_);
  if (!coverage_restricted_) return;
  coverage_restricted_ = false;
  coverage_target_.reset();
  selector_.setEligibility({});
}

std::vector<mgg::StateVec> DroneSelectorDriver::certifiedGuidance(
    const std::vector<mgg::StateVec>& route, const mgg::RobotParams& robot,
    const rclcpp::Time& now) const {
  const std::lock_guard<std::mutex> lock(mutex_);
  const Eigen::Vector3d body_size = robot.getPlanningSize();
  if (!readiness(now.nanoseconds()).empty() || route.size() < 2 ||
      !body_size.allFinite() || (body_size.array() <= 0).any() ||
      !robot.center_offset.allFinite()) return {};
  std::vector<mgg::StateVec> certified{route.front()};
  const Eigen::Vector3d half = body_size / 2;
  for (std::size_t i = 1; i < route.size(); ++i) {
    const Eigen::Vector3d a = route[i - 1].head<3>() + robot.center_offset;
    const Eigen::Vector3d b = route[i].head<3>() + robot.center_offset;
    if (!route[i - 1].allFinite() || !route[i].allFinite()) break;
    const Eigen::AlignedBox3d dependency(a.cwiseMin(b) - half, a.cwiseMax(b) + half);
    const bool pending = std::any_of(pending_regions_.begin(), pending_regions_.end(),
        [&](const auto& region) { return region.intersects(dependency); });
    if (pending || map_.getStrictPathStatus(a, b, body_size) != mgg::VoxelStatus::kFree) break;
    certified.push_back(route[i]);
  }
  return certified.size() >= 2 ? certified : std::vector<mgg::StateVec>{};
}

bool DroneSelectorDriver::homeEndpointAdmissible(
    const mgg::StateVec& endpoint, const rclcpp::Time& now) const {
  const std::lock_guard<std::mutex> lock(mutex_);
  if (!readiness(now.nanoseconds()).empty() || !endpoint.allFinite()) return false;
  const Eigen::Vector3d reach = Eigen::Vector3d::Constant(params_.viewpoint.dwell_clearance_m);
  const Eigen::AlignedBox3d dependency(endpoint.head<3>() - reach,
                                      endpoint.head<3>() + reach);
  if (std::any_of(pending_regions_.begin(), pending_regions_.end(),
      [&](const auto& region) { return region.intersects(dependency); })) return false;
  return mgg::droneDwellAdmissible(map_, endpoint, params_.viewpoint.dwell_clearance_m);
}

bool DroneSelectorDriver::explorationEndpointAdmissible(
    const mgg::StateVec& endpoint, const rclcpp::Time& now) const {
  const std::lock_guard<std::mutex> lock(mutex_);
  if (!readiness(now.nanoseconds()).empty() || !endpoint.allFinite()) return false;
  const auto window = map_.windowBounds();
  if (!window || window->isEmpty()) return false;
  const Eigen::Vector3d reach = Eigen::Vector3d::Constant(params_.viewpoint.dwell_clearance_m);
  Eigen::AlignedBox3d dependency(endpoint.head<3>() - reach, endpoint.head<3>() + reach);
  dependency.extend(Eigen::Vector3d(endpoint[0], endpoint[1], window->min().z()));
  if (std::any_of(pending_regions_.begin(), pending_regions_.end(),
      [&](const auto& region) { return region.intersects(dependency); })) return false;
  return mgg::droneViewpointAdmissible(map_, endpoint, params_.viewpoint);
}

mgg::SelectorAnswer DroneSelectorDriver::answer(const mgg::StateVec& state,
                                                const SelectorRequest& request,
                                                const rclcpp::Time& now) {
  const std::lock_guard<std::mutex> lock(mutex_);
  observeTime(now.nanoseconds());
  if (request.session_id != session_id_) {
    selector_.resetSession();
    session_id_ = request.session_id;
    handed_.reset();
  }
  request_id_ = request.request_id;
  // This request answers any invalidation reported before it.
  invalidated_ns_.reset();
  // Unusable odometry or no map: waiting, the commitment kept for later.
  const std::string problem = readiness(now.nanoseconds());
  if (!problem.empty()) {
    selector_.withholdCompletion();
    mgg::SelectorAnswer waiting;
    waiting.report.status = mgg::LocalStatus::kWaitingForMap;
    waiting.report.reason = problem;
    waiting.report.map_revision = map_.revision();
    updateStatus(waiting.report.status, problem, map_.revision(), false);
    return waiting;
  }
  mgg::SelectorAnswer result =
      selector_.answer(map_, state, request.continuation, now.seconds());
  pending_regions_ = result.report.pending_regions;
  if (result.goal) {
    handed_ = Handed{result.goal_id, result.goal->state.head<3>()};
  } else if (result.report.reason != "commitment_unverified") {
    // Withheld while unverified, still held; anything else ended it.
    handed_.reset();
  }
  updateStatus(result.report.status, result.report.reason,
               result.report.map_revision, false);
  return result;
}

mgg_msgs::msg::LocalPlannerStatus DroneSelectorDriver::status() const {
  const std::lock_guard<std::mutex> lock(mutex_);
  return status_;
}

std::string DroneSelectorDriver::odometryProblem(std::int64_t now_ns) const {
  // A rejected message holds until a valid one replaces it.
  if (!odometry_rejected_.empty()) return odometry_rejected_;
  if (!pose_) return "no_odometry";
  if (now_ns - pose_stamp_ns_ > toNs(kSelectorOdometryStaleS))
    return "stale_odometry";
  return "";
}

std::string DroneSelectorDriver::readiness(std::int64_t now_ns) const {
  const std::string odometry = odometryProblem(now_ns);
  if (!odometry.empty()) return odometry;
  // Changes the selector has not seen yet (a scroll or reset without a
  // cycle since) would make its cached goals stale.
  if (!map_.getStatus() || !undelivered_.boxes.empty() ||
      undelivered_.everything)
    return map_.getStatus() ? "map_update_pending" : scanProblem();
  return "";
}

void DroneSelectorDriver::followOdometry() {
  // Placement waits for the first paired scan, so an empty map stays at
  // revision 0.
  if (!map_.getStatus()) return;
  const Eigen::AlignedBox3d before = map_.window();
  const Eigen::Vector3d robot = pose_->head<3>();
  mgg::MapChange change = map_.recenter(robot);
  if (!overlap(before, map_.window())) {
    // Nothing observed is left in the window: it is unobserved space, so
    // the map waits for a scan again rather than reporting exhaustion.
    merge(change, map_.reset(robot));
    if (handed_) {
      handed_.reset();
      markInvalidated();
    }
  }
  merge(undelivered_, change);
}

std::string DroneSelectorDriver::scanProblem() const {
  if (!frame_problem_.empty()) return frame_problem_;
  return unpaired_ ? "unpaired_scan" : "no_scan";
}

void DroneSelectorDriver::dropExpiredScans(std::int64_t now_ns) {
  const std::int64_t oldest = now_ns - toNs(kSelectorScanMaxAgeS);
  const auto before = points_.size();
  points_.erase(std::remove_if(points_.begin(), points_.end(),
                               [oldest](const QueuedPoints& p) {
                                 return p.stamp_ns < oldest;
                               }),
                points_.end());
  if (points_.size() != before) unpaired_ = true;
  origins_.erase(std::remove_if(origins_.begin(), origins_.end(),
                                [oldest](const QueuedOrigin& o) {
                                  return o.stamp_ns < oldest;
                                }),
                 origins_.end());
}

mgg::MapChange DroneSelectorDriver::integrateScans() {
  mgg::MapChange change{map_.revision(), {}, false};
  std::stable_sort(points_.begin(), points_.end(),
                   [](const QueuedPoints& a, const QueuedPoints& b) {
                     return a.stamp_ns < b.stamp_ns;
                   });
  const Eigen::Vector3d robot = pose_->head<3>();
  for (auto it = points_.begin(); it != points_.end();) {
    const auto origin = std::find_if(
        origins_.begin(), origins_.end(),
        [&](const QueuedOrigin& o) { return o.stamp_ns == it->stamp_ns; });
    if (origin == origins_.end()) {
      ++it;
      continue;
    }
    const mgg::MapChange scan =
        map_.insertScan(it->points, origin->origin, robot);
    change.revision = scan.revision;
    change.everything = change.everything || scan.everything;
    change.boxes.insert(change.boxes.end(), scan.boxes.begin(),
                        scan.boxes.end());
    origins_.erase(origin);
    it = points_.erase(it);
    frame_problem_.clear();
    unpaired_ = false;
  }
  return change;
}

void DroneSelectorDriver::checkHanded(const mgg::SelectorReport& report) {
  if (!handed_) return;
  if (report.goal_id == handed_->goal_id ||
      report.reason == "commitment_unverified")
    return;
  // DroneSelector retires a commitment the pose has arrived at.
  const bool arrived = (pose_->head<3>() - handed_->position).norm() <=
                       params_.retire_radius_m;
  handed_.reset();
  if (!arrived) markInvalidated();
}

void DroneSelectorDriver::markInvalidated() {
  const std::int64_t now_ns =
      now_ns_ ? *now_ns_ : node_.now().nanoseconds();
  // Strictly increasing: a consumer tells invalidations apart by stamp.
  last_invalidation_ns_ = std::max(now_ns, last_invalidation_ns_ + 1);
  invalidated_ns_ = last_invalidation_ns_;
}

void DroneSelectorDriver::observeTime(std::int64_t now_ns) {
  now_ns_ = now_ns_ ? std::max(*now_ns_, now_ns) : now_ns;
}

void DroneSelectorDriver::updateStatus(mgg::LocalStatus status,
                                       const std::string& reason,
                                       std::uint64_t map_revision, bool force) {
  last_status_ = status;
  last_reason_ = reason;
  last_revision_ = map_revision;
  const std::int64_t now_ns = now_ns_ ? *now_ns_ : node_.now().nanoseconds();
  Status msg;
  msg.status = mgg::statusName(status);
  msg.reason = invalidated_ns_ ? "commitment_invalidated" : reason;
  msg.map_revision = map_revision;
  msg.session_id = session_id_;
  msg.request_id = request_id_;
  msg.stamp = rclcpp::Time(invalidated_ns_ ? *invalidated_ns_ : now_ns,
                           RCL_ROS_TIME);
  const bool changed =
      msg.status != status_.status || msg.reason != status_.reason ||
      msg.session_id != status_.session_id ||
      msg.request_id != status_.request_id ||
      (invalidated_ns_ && msg.stamp != status_.stamp);
  status_ = msg;
  if (force || changed || !published_ns_ ||
      now_ns - *published_ns_ >= toNs(kSelectorHeartbeatS)) {
    status_pub_->publish(msg);
    if (!msg.session_id.empty() && !msg.request_id.empty()) {
      const nlohmann::json payload = {
          {"status", msg.status}, {"reason", msg.reason},
          {"map_revision", msg.map_revision}, {"session_id", msg.session_id},
          {"request_id", msg.request_id}, {"stamp", rclcpp::Time(msg.stamp).seconds()},
          {"coverage_available", false}, {"scouting_available", false},
          {"reachability_available", false}};
      const std::string robot = robotIdFromNamespace(node_.get_namespace(), node_.get_name());
      RCLCPP_INFO(node_.get_logger(), "%s", explorationEventLine(
          "selector_status", robot, payload, static_cast<double>(now_ns) / 1e9).c_str());
    }
    published_ns_ = now_ns;
  }
}

}  // namespace mgg_ros
