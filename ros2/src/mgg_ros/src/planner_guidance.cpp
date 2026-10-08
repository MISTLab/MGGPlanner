#include <algorithm>
#include "mgg_ros/planner_node.h"

#include <geometry_msgs/msg/point_stamped.hpp>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include "mgg_core/planning_cancellation.h"

namespace mgg_ros {

bool PlannerNode::objectiveRouteIsGuidance() const {
  return exploration_architecture_ == "v2" &&
         robot_params_.type == mgg::RobotType::kGroundRobot;
}

void PlannerNode::setupGuidance() {
  setupCoverageRoutes();
  guidance_pub_ = create_publisher<mgg_msgs::msg::GlobalGuidance>(
      "global_guidance", rclcpp::QoS(1).reliable().transient_local());
  rclcpp::SubscriptionOptions options;
  options.callback_group = callback_group_;
  local_status_sub_ = create_subscription<mgg_msgs::msg::LocalPlannerStatus>(
      "local_planner/status", rclcpp::QoS(1).reliable().transient_local(),
      [this](mgg_msgs::msg::LocalPlannerStatus::ConstSharedPtr msg) {
        onLocalPlannerStatus(msg);
      }, options);
  guidance_mode_service_ = create_service<mgg_msgs::srv::SetLocalPlannerMode>(
      "guidance/set_mode",
      [this](std::shared_ptr<mgg_msgs::srv::SetLocalPlannerMode::Request> request,
             std::shared_ptr<mgg_msgs::srv::SetLocalPlannerMode::Response> response) {
        const std::lock_guard<std::recursive_mutex> lock(planner_mutex_);
        response->epoch = planner_config_state_.incarnation;
        const auto previous = guidance_.mode();
        response->accepted = guidance_.setMode(*request);
        response->reason = response->accepted ? "accepted" : "invalid mode or identity";
        if (!response->accepted) return;
        if (previous.mode == previous.EXPLORE &&
            (request->mode != request->EXPLORE || request->session_id != previous.session_id))
          emitCoverageProgress(previous.session_id, false);
        guidance_target_.reset();
        // Maintenance previously starts only after a legacy plan request.
        if (request->mode != request->IDLE) ++planner_trigger_count_;
        guidanceTick();
      }, rclcpp::ServicesQoS(), callback_group_);
  guidance_timer_ = create_timer(std::chrono::seconds(1),
      [this] { guidanceTick(); }, callback_group_);
}

void PlannerNode::onLocalPlannerStatus(
    mgg_msgs::msg::LocalPlannerStatus::ConstSharedPtr msg) {
  const std::lock_guard<std::recursive_mutex> lock(planner_mutex_);
  if (!objectiveRouteIsGuidance() || !guidance_target_ ||
      !guidance_.setsTargetAside(*msg)) return;
  // A local search failure is not physical unreachability. Reuse the tour's
  // expiring retry entry; never demote the graph's frontier or mark it covered.
  if (coverage_ && coverage_target_cell_ && robot_params_.coverage_type >= 0 &&
      robot_params_.coverage_type <= 3) {
    const auto* cell = coverage_->find(*coverage_target_cell_);
    bool recorded = false;
    const auto stamp = rclcpp::Time(msg->stamp).nanoseconds();
    const auto current = now().nanoseconds();
    if (msg->guidance_sequence_id && stamp >= 0 && stamp <= current &&
        current - stamp <= 2000000000LL) {
      const auto remembered = std::find_if(coverage_route_authorities_.begin(), coverage_route_authorities_.end(),
          [&](const auto& item) { return item.session == msg->session_id && item.request == msg->request_id &&
              item.guidance_sequence == msg->guidance_sequence_id && item.stamp_ns <= stamp; });
      if (remembered != coverage_route_authorities_.end() && remembered->cell && remembered->evidence &&
          *remembered->cell == *coverage_target_cell_)
        recorded = recordCoverageAttempt(*remembered->cell, remembered->authority, *remembered->evidence,
            msg->checks_complete && msg->terminal_failure,
            msg->terminal_failure ? "local_grid_no_progress" : "local_attempt_incomplete",
            msg->planner_epoch, msg->attempt_sequence, remembered->offer_id);
    }
    if (!recorded && cell && cell->evidence && !msg->terminal_failure)
      coverage_->reportFailure(*coverage_target_cell_, *cell->evidence,
          robot_params_.coverage_type, false, now().seconds(), tour_params_.route_retry_s,
          mgg::CoverageAttempt{static_cast<int>(planning_params_.robot_id), "temporary_local_failure",
              msg->planner_epoch, msg->attempt_sequence, "", *cell->evidence});
    tour_planner_->releaseTarget();
    // Repeated refusals of a cell that does not change set it aside for longer.
    const auto dwell = coverage_dwell_.find(*coverage_target_cell_);
    if (coverage_target_cell_->layer == mgg::CoverageLayer::kGround &&
        dwell != coverage_dwell_.end() && ++dwell->second.refusals >= kSettleRefusals) {
      coverage_settled_[*coverage_target_cell_] =
          {dwell->second.observed_voxels, now().seconds() + kSettleRefusedS};
      coverage_dwell_.erase(dwell);
    }
  } else {
    setTourClusterAside(*guidance_target_, tour_params_.route_retry_s);
  }
  coverage_target_cell_.reset();
  coverage_target_position_.reset();
  guidance_target_.reset();
  guidanceTick();
}

void PlannerNode::guidanceTick() {
  const std::lock_guard<std::recursive_mutex> lock(planner_mutex_);
  const auto& mode = guidance_.mode();
  if (mode.session_id.empty()) return;
  std::vector<geometry_msgs::msg::Point> route;
  std::string reason = mode.mode == mode.IDLE ? "idle" : "objective route";
  bool complete = false;
  guidance_target_.reset();
  if (mode.mode != mode.IDLE) {
    try {
      applyLatestOdometry();
      auto map_read = mapReadLease();
      const auto map_generation = mola_map_ ? mola_map_->activeGeneration() : 0;
      refreshMapRevision();
      refreshCoverageSkeleton();
      refreshNoGoZones();
      withdrawUnplacedNeighbours();
      const bool fresh = have_odometry_ &&
          std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                        last_odometry_received_).count() <= odometry_stale_s_;
      if (!fresh || !map_->getStatus()) {
        reason = "waiting for current odometry and map";
      } else {
        auto request = std::make_shared<mgg_msgs::srv::PlanObjective::Request>();
        // A finite RETURN_HOME goal uses the existing certified global route
        // search, without invoking the legacy local exploration/departure loop.
        request->objective = request->RETURN_HOME;
        request->component_id = mapping_snapshot_.component_id;
        request->map_epoch = mapping_snapshot_.epoch;
        request->goal.orientation.w = 1;
        bool have_target = false;
        if (mode.mode == mode.EXPLORE && coverage_) {
          guidance_target_ = selectCoverageTarget(route);
          reason = guidance_target_ ? "committed coverage cell" :
              "waiting for reachable coverage work";
          complete = !guidance_target_ && coverageComplete() &&
              completionWithheld().empty();
        } else if (mode.mode == mode.EXPLORE) {
          // Phase 1a retains the current frontier mechanism. buildLocalGraph
          // owns lattice_time_budget_s and returns before path selection in v2;
          // only its frontier vertices/routes enter the global graph.
          guidance_discovery_complete_ = false;
          reason = buildLocalGraph();
          std::string tour_reason;
          bool discovery_target = false;
          guidance_target_ = refreshTour(tour_reason, &discovery_target);
          reason += tour_reason;
          if (guidance_target_ && discovery_target)
            reason += "; unclustered frontier target";
          if (guidance_target_) {
            const auto& p = guidance_target_->position;
            request->goal.position.x = p.x();
            request->goal.position.y = p.y();
            request->goal.position.z = p.z();
            if (discovery_target)
              route.push_back(request->goal.position);
            else
              have_target = true;
          } else {
            // Set-aside, disconnected or unplaced frontiers are not exhausted.
            complete = coverageComplete() && guidance_discovery_complete_ &&
                tour_set_aside_.empty() &&
                globalFrontierClusters().empty() && completionWithheld().empty();
          }
        } else {
          geometry_msgs::msg::PointStamped goal;
          goal.point = mode.goal;
          goal.header.frame_id = mode.frame_id;
          if (goal.header.frame_id.empty() && applied_odometry_)
            goal.header.frame_id = applied_odometry_->header.frame_id;
          if (goal.header.frame_id.empty()) goal.header.frame_id = world_frame_;
          if (goal.header.frame_id != world_frame_) {
            const auto transform = tf_buffer_->lookupTransform(
                world_frame_, goal.header.frame_id, tf2::TimePointZero);
            tf2::doTransform(goal, goal, transform);
          }
          request->goal.position = goal.point;
          if (coverage_) request->objective = request->NAVIGATE;
          have_target = true;
        }
        if (have_target) {
          auto response = std::make_shared<mgg_msgs::srv::PlanObjective::Response>();
          const auto cancellations = cancellations_.load();
          onObjectiveRequest(request, response);
          if (!response->reason.empty()) reason += "; " + response->reason;
          if (response->status == response->SUCCEEDED) {
            for (const auto& pose : response->path) route.push_back(pose.position);
          }
          if (route.empty() && mode.mode == mode.EXPLORE && guidance_target_ &&
              (response->status == response->SUCCEEDED ||
               response->status == response->UNREACHABLE ||
               response->status == response->BLOCKED) &&
              cancellations_.load() == cancellations && have_odometry_ &&
              map_->getStatus() &&
              std::chrono::duration<double>(std::chrono::steady_clock::now() -
                  last_odometry_received_).count() <= odometry_stale_s_) {
            // This single point is destination guidance, not an executable
            // route. The rolling grid owns local reachability and motion
            // certification; a failed global route must not starve it.
            // Only a matching local BLOCKED report sets the target aside.
            route.push_back(request->goal.position);
            reason += "; target-only guidance; global route unavailable";
          }
          // Stale authority, cancellation and missing observations remain
          // NONE. None of these failures is evidence of global completion.
        }
      }
      // Apply the objective route's authority fence to discovery-only targets
      // and completion too: a pinned snapshot may have expired while scoring.
      mgg::planningCheckpoint();
      if ((mola_map_ && (!mola_map_->authorityValid() ||
                        mola_map_->activeGeneration() != map_generation)) ||
          (coverage_ && ((!route.empty() && !coverageSkeletonReady()) ||
                         (complete && !coverageComplete())))) {
        route.clear();
        complete = false;
        guidance_target_.reset();
        reason = "waiting for current map authority";
      }
    } catch (const tf2::TransformException& ex) {
      reason = std::string("no_transform:") + ex.what();
    } catch (const mgg::PlanningInterrupted&) {
      route.clear();
      complete = false;
      guidance_target_.reset();
      reason = "guidance search interrupted";
    }
  }
  const auto message = guidance_.message(route, complete, world_frame_, reason, now());
  rememberCoverageGuidance(message);
  guidance_pub_->publish(message);
  emitCoverageProgress(mode.session_id, mode.mode == mode.EXPLORE, complete);
}

}  // namespace mgg_ros
