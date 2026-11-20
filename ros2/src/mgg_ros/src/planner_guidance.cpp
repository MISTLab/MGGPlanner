#include <algorithm>
#include <cmath>
#include "mgg_ros/planner_node.h"
#include "mgg_ros/param_loader.h"

#include <geometry_msgs/msg/point_stamped.hpp>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include "mgg_core/planning_cancellation.h"

namespace mgg_ros {

bool PlannerNode::objectiveRouteIsGuidance() const {
  return robot_params_.type == mgg::RobotType::kGroundRobot;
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
        // A new mode starts from where the robot is now: a target held from
        // before the operator drove it elsewhere would pull it back.
        coverage_target_cell_.reset();
        coverage_target_position_.reset();
        coverage_local_exhausted_ = false;
        coverage_no_gain_since_.reset();
        // Graph maintenance waits for the first exploration or objective mode.
        if (request->mode != request->IDLE) ++planner_trigger_count_;
        guidanceTick();
      }, rclcpp::ServicesQoS(), callback_group_);
  if (declareOrGet<std::string>(this, "explore.target_source", std::string()) == "omniplanner")
    external_target_sub_ = create_subscription<mgg_msgs::msg::GlobalGuidance>(
        "omniplanner/target", rclcpp::QoS(1).reliable().transient_local(),
        [this](mgg_msgs::msg::GlobalGuidance::ConstSharedPtr msg) {
          const std::lock_guard<std::recursive_mutex> lock(planner_mutex_);
          external_target_ = *msg;
        }, options);
  guidance_timer_ = create_timer(std::chrono::seconds(1),
      [this] { guidanceTick(); }, callback_group_);
}

void PlannerNode::onLocalPlannerStatus(
    mgg_msgs::msg::LocalPlannerStatus::ConstSharedPtr msg) {
  const std::lock_guard<std::recursive_mutex> lock(planner_mutex_);
  const std::string no_gain = ": no_gain";
  if (msg->reason.size() >= no_gain.size() && msg->reason.compare(
          msg->reason.size() - no_gain.size(), no_gain.size(), no_gain) == 0) {
    if (!coverage_no_gain_since_) coverage_no_gain_since_ = now().seconds();
  } else if (msg->status == msg->MOVING) {
    // Only a path ends it. A search the local planner did not finish says
    // nothing about gain: taken as an end, alternating with `no_gain` at a
    // tunnel's end under load, it kept a robot standing 178 s with no
    // target (disp-r1, 2026-11-17).
    coverage_no_gain_since_.reset();
    // Fresh gain again before a target was found: the local planner explores
    // on. Left set, a spell of following another robot's trail would hand
    // the robot targets from then on, fresh ways in its window or not.
    if (!coverage_target_cell_) coverage_local_exhausted_ = false;
  }
  coverage_following_ = msg->reason.rfind("following another robot's trail", 0) == 0;
  coverage_local_blocked_ = msg->status == msg->BLOCKED;
  // A path while a target is held: the robot is commanded toward it.
  if (msg->status == msg->MOVING && coverage_target_cell_ && coverage_progress_)
    coverage_progress_->commanded = true;
  if (!objectiveRouteIsGuidance() || !guidance_target_ ||
      !guidance_.setsTargetAside(*msg)) return;
  // A held coverage target outlives refusals; a ground one is dropped by
  // selection once the robot has come no nearer to it for kTargetStalledS.
  if (coverage_ && coverage_target_cell_) return;
  setTourClusterAside(*guidance_target_, tour_params_.route_retry_s);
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
      if (objectiveRouteIsGuidance()) noteCoverageVisited();
      if (objectiveRouteIsGuidance()) publishSharedBlocked();
      const bool fresh = have_odometry_ &&
          std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                        last_odometry_received_).count() <= odometry_stale_s_;
      if (!fresh || !map_->getStatus()) {
        reason = "waiting for current odometry and map";
      } else {
        auto request = std::make_shared<mgg_msgs::srv::PlanObjective::Request>();
        // A finite RETURN_HOME goal uses the existing certified global route
        // search.
        request->objective = request->RETURN_HOME;
        request->component_id = mapping_snapshot_.component_id;
        request->map_epoch = mapping_snapshot_.epoch;
        request->goal.orientation.w = 1;
        bool have_target = false;
        std::vector<geometry_msgs::msg::Point> external_route;
        if (mode.mode == mode.EXPLORE && external_target_sub_) {
          // OmniPlanner chooses; MGG routes and its local planner drives.
          // OmniPlanner sets aside the targets the robot makes no progress to.
          reason = "waiting for an OmniPlanner target";
          if (external_target_ && external_target_->kind == external_target_->TARGET) {
            const auto& frame = external_target_->header.frame_id;
            const auto transform = frame.empty() || frame == world_frame_
                ? geometry_msgs::msg::TransformStamped()
                : tf_buffer_->lookupTransform(world_frame_, frame, tf2::TimePointZero);
            const auto toWorld = [&](const geometry_msgs::msg::Point& point) {
              if (frame.empty() || frame == world_frame_) return point;
              geometry_msgs::msg::Point out;
              tf2::doTransform(point, out, transform);
              return out;
            };
            // Without a global route MGG falls back to OmniPlanner's own path:
            // its waypoints lead the local grid round bends that the target
            // alone, seen in a straight line, would aim into a wall.
            external_route.clear();
            for (const auto& point : external_target_->route) external_route.push_back(toWorld(point));
            request->goal.position = toWorld(external_target_->target);
            if (coverage_) request->objective = request->NAVIGATE;
            reason = "OmniPlanner target";
            have_target = true;
          }
          complete = external_target_ && external_target_->kind == external_target_->COMPLETE;
        } else if (mode.mode == mode.EXPLORE && droneExplorationV2()) {
          // A drone's next goal is its viewpoint selector's, as an EGO-flown
          // drone's request gets it; the aerial local planner flies there.
          auto plan_request = std::make_shared<mgg_msgs::srv::PlannerSrv::Request>();
          plan_request->session_id = mode.session_id;
          auto plan_response = std::make_shared<mgg_msgs::srv::PlannerSrv::Response>();
          onPlanRequestImpl(plan_request, plan_response);
          for (const auto& pose : plan_response->path) route.push_back(pose.position);
          complete = plan_response->status == kStatusComplete;
          reason = route.empty() ? "waiting for a viewpoint" : "selector viewpoint";
        } else if (mode.mode == mode.EXPLORE && coverage_) {
          const auto began = std::chrono::steady_clock::now();
          guidance_target_ = selectCoverageTarget(route);
          coverage_select_ms_ = std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - began).count();
          reason = guidance_target_ ? "committed coverage cell" :
              "waiting for reachable coverage work";
          complete = !guidance_target_ && coverageComplete() &&
              completionWithheld().empty();
        } else if (mode.mode == mode.EXPLORE) {
          // No coverage evidence yet: the frontier tour guides instead.
          // buildLocalGraph owns lattice_time_budget_s and selects no path;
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
          if (route.empty() && mode.mode == mode.EXPLORE &&
              (guidance_target_ || external_target_sub_) &&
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
            if (external_route.size() > 1) {
              route = external_route;
              reason += "; OmniPlanner's path; global route unavailable";
            } else {
              route.push_back(request->goal.position);
              reason += "; target-only guidance; global route unavailable";
            }
          }
          // Stale authority, cancellation and missing observations remain
          // NONE. None of these failures is evidence of global completion.
        }
      }
      // Apply the objective route's authority fence to discovery-only targets
      // and completion too: a pinned snapshot may have expired while scoring.
      // Only a ground robot's routes are drawn over the skeleton. A drone's
      // are its selector's viewpoint, from its live window, or a way over
      // its own flown trail (back to a viewpoint, to a goal, home): placed by
      // no skeleton, and onObjectiveRequest does not hold them up either.
      // Held up here, a drone whose map product had stopped lost its way
      // home the moment the keyframe solution moved on, aimed straight at
      // the pad and stood against a wall for 540 s (SubT fleet, 2026-11-17).
      mgg::planningCheckpoint();
      if ((mola_map_ && (!mola_map_->authorityValid() ||
                        mola_map_->activeGeneration() != map_generation)) ||
          (coverage_ && ((!route.empty() && objectiveRouteIsGuidance() &&
                          !coverageSkeletonReady()) ||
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
  auto message = guidance_.message(route, complete, world_frame_, reason, now());
  if (objectiveRouteIsGuidance() && mode.mode == mode.EXPLORE) message.visited = coverageVisited();
  rememberCoverageGuidance(message);
  guidance_pub_->publish(message);
  emitCoverageProgress(mode.session_id, mode.mode == mode.EXPLORE, complete);
}

}  // namespace mgg_ros
