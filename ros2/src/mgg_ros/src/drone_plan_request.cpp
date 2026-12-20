// Aerial exploration requests: the viewpoint selector's goal first; without
// one, a route over the global graph and flown trail to a coverage cell or,
// with no coverage evidence, to a tour frontier. Objective routing is separate.
#include "mgg_ros/planner_node.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <tuple>

#include "mgg_core/global_graph.h"
#include "mgg_ros/conversions.h"
#include "mgg_ros/exploration_event.h"
#include "mgg_ros/local_path_conversions.h"

namespace mgg_ros {
namespace {

bool sameGain(const mgg::VolumetricGain& a, const mgg::VolumetricGain& b) {
  const auto fields = [](const mgg::VolumetricGain& gain) {
    return std::tie(gain.gain, gain.accumulative_gain, gain.num_unknown_voxels,
        gain.num_total_unknown_voxels, gain.gain_rays_cast, gain.gain_voxel_visits,
        gain.num_free_voxels, gain.num_occupied_voxels, gain.num_unknown_surf_voxels,
        gain.is_frontier, gain.unseen_voxel_hash_keys);
  };
  return fields(a) == fields(b);
}

}  // namespace

std::shared_ptr<const std::vector<Eigen::Vector2d>> PlannerNode::droneTrail() const {
  // The drone's own trail only: what the other robots have driven, where
  // they stand and where they head never closes a viewpoint. (With their
  // trails counted, every viewpoint in the hangar and in the one tunnel out
  // of it lay within kDroneVisitedM of a ground robot's trail, and the drone
  // hovered beside its pad for 19 of 20 minutes: SubT, five ground robots
  // and the drone, 2026-11-14.)
  // Its own trail counts bar its last two points, 4 m of trail: a goal just
  // ahead is not yet somewhere it has been. (Barring five points, 10 m,
  // left a dead end open for the first 10 m of the way back, and the drone
  // turned round into it three times. Barring the points within 4 m of the
  // drone instead opened the holes beside its old trail again whenever it
  // came back past them: 36 turns in 10 minutes. SubT single-drone runs,
  // 2026-11-14.)
  constexpr std::size_t kRecentPoints = 2;
  auto trail = std::make_shared<std::vector<Eigen::Vector2d>>();
  if (const auto active = mola_map_ ? mola_map_->activeRequest() : std::nullopt) {
    const Eigen::Isometry3d navigation_from_deployment =
        (active->deployment_from_component * active->component_from_navigation).inverse();
    for (std::size_t i = 0; i + kRecentPoints < coverage_visited_.size(); ++i)
      trail->push_back((navigation_from_deployment * Eigen::Vector3d(
          coverage_visited_[i].x(), coverage_visited_[i].y(), 0)).head<2>());
  }
  return trail;
}

std::shared_ptr<const std::vector<Eigen::Vector3d>> PlannerNode::droneTrail3D() const {
  constexpr std::size_t kRecentPoints = 2;
  auto trail = std::make_shared<std::vector<Eigen::Vector3d>>();
  if (const auto active = mola_map_ ? mola_map_->activeRequest() : std::nullopt) {
    const Eigen::Isometry3d navigation_from_deployment =
        (active->deployment_from_component * active->component_from_navigation).inverse();
    const bool has_z = coverage_visited_z_.size() == coverage_visited_.size();
    for (std::size_t i = 0; i + kRecentPoints < coverage_visited_.size(); ++i) {
      const double z = has_z ? coverage_visited_z_[i]
                             : std::numeric_limits<double>::quiet_NaN();
      if (std::isfinite(z)) {
        trail->push_back(navigation_from_deployment *
            Eigen::Vector3d(coverage_visited_[i].x(), coverage_visited_[i].y(), z));
      } else {
        const Eigen::Vector3d p = navigation_from_deployment *
            Eigen::Vector3d(coverage_visited_[i].x(), coverage_visited_[i].y(), 0.0);
        trail->emplace_back(p.x(), p.y(), std::numeric_limits<double>::quiet_NaN());
      }
    }
  }
  return trail;
}

bool PlannerNode::droneExplorationV2() const {
  return robot_params_.type == mgg::RobotType::kAerialRobot;
}

bool PlannerNode::refreshDroneFlown() {
  const auto active = mola_map_ ? mola_map_->activeRequest() : std::nullopt;
  if (!active) return false;
  const std::string frame = active->coverage_revision
      ? active->coverage_revision->deployment_frame + "#" +
            std::to_string(active->coverage_revision->map_epoch)
      : std::string();
  if (frame != drone_flown_frame_) {
    // A new deployment frame or map epoch: the old places are not in it.
    drone_flown_.clear();
    drone_passed_.clear();
    drone_last_was_viewpoint_ = false;
    drone_viewpoint_empty_since_s_.reset();
    drone_flown_frame_ = frame;
  }
  std::deque<Eigen::Vector3d> pending;
  {
    std::lock_guard<std::mutex> lock(coverage_odometry_mutex_);
    pending.swap(drone_flown_pending_);
  }
  const Eigen::Isometry3d deployment_from_navigation =
      active->deployment_from_component * active->component_from_navigation;
  for (const auto& position : pending) drone_flown_.add(deployment_from_navigation * position);
  return true;
}

bool PlannerNode::droneFlownRoute(const Eigen::Vector3d& goal,
                                  std::vector<geometry_msgs::msg::Point>& route) {
  route.clear();
  const auto active = mola_map_ ? mola_map_->activeRequest() : std::nullopt;
  if (!active || !refreshDroneFlown()) return false;
  const Eigen::Isometry3d deployment_from_navigation =
      active->deployment_from_component * active->component_from_navigation;
  const Eigen::Isometry3d navigation_from_deployment = deployment_from_navigation.inverse();
  const Eigen::Vector3d dep_here = deployment_from_navigation * current_state_.head<3>();
  const Eigen::Vector3d dep_goal = deployment_from_navigation * goal;
  auto way = drone_flown_.routeClosestReachable(dep_here, dep_goal);
  // If the goal is not on/near the drone's own flown trail (e.g., operator
  // clicked on terrain explored by ground or other aerial peers), augment with
  // peer trails (aerial as flown, ground lifted by aerial_home_height_m) so the
  // drone routes along explored corridors and stairwells instead of into walls.
  const double own_gap = way.empty()
      ? std::numeric_limits<double>::infinity()
      : (way.back() - dep_goal).norm();
  if (own_gap > 2.5) {
    const auto peer_trails = dronePeerTrails();
    if (!peer_trails.empty()) {
      mgg::FlownGraph combined = drone_flown_;
      if (combined.empty()) combined.add(dep_here);
      for (const auto& trail : peer_trails) combined.addTrail(trail);
      const auto peer_way = combined.routeClosestReachable(dep_here, dep_goal);
      if (!peer_way.empty() &&
          (peer_way.back() - dep_goal).norm() + 1e-3 < own_gap) {
        way = peer_way;
      }
    }
  }
  if (way.empty()) return false;
  const auto add = [&](const Eigen::Vector3d& placed) {
    geometry_msgs::msg::Point point;
    point.x = placed.x(); point.y = placed.y(); point.z = placed.z();
    route.push_back(point);
  };
  // Skip way[0] when it is within a step of the drone (flying back to it would
  // backtrack); keep it when the drone drifted off the trail so it rejoins
  // cleanly instead of cutting across a wall.
  const std::size_t start_i =
      ((way.front() - dep_here).norm() <= 1.5) ? 1 : 0;
  for (std::size_t i = start_i; i < way.size(); ++i)
    add(navigation_from_deployment * way[i]);
  add(goal);
  return true;
}

bool PlannerNode::explorationEndpointProgress(const Eigen::Vector3d& endpoint) const {
  const Eigen::Vector3d delta = endpoint - current_state_.head<3>();
  return delta.norm() > reach_distance_;
}

bool PlannerNode::answerDronePlanRequest(
    const std::shared_ptr<mgg_msgs::srv::PlannerSrv::Request>& request,
    std::shared_ptr<mgg_msgs::srv::PlannerSrv::Response>& response) {
  const auto started = std::chrono::steady_clock::now();
  response->session_id = request->session_id;
  response->request_id = request->request_id;
  response->goal_id = 0;
  response->path.clear();
  best_path_.clear();
  refreshNoGoZones();
  const auto stamp = now();
  if (!request->session_id.empty() && !request->request_id.empty()) {
    const nlohmann::json payload = {
        {"request_id", request->request_id}, {"session_id", request->session_id},
        {"continuation", request->continuation},
        {"pose", {{"x", current_state_.x()}, {"y", current_state_.y()},
                  {"z", current_state_.z()}, {"yaw", current_state_[3]}}},
        {"stamp", stamp.seconds()}};
    const std::string robot = robotIdFromNamespace(get_namespace(), get_name());
    RCLCPP_INFO(get_logger(), "%s", explorationEventLine(
        "selector_request", robot, payload, stamp.seconds()).c_str());
  }
  refreshCoverage();
  refreshCoverageSkeleton();
  const bool coverage_mode = static_cast<bool>(coverage_);
  // An identified request (the EGO adapter's) still commits a coverage
  // cell: its attempt feedback and the failure retries below are booked
  // against it. The cell no longer leads the drone anywhere.
  std::vector<geometry_msgs::msg::Point> coverage_route;
  const auto coverage_target = coverage_mode && !request->request_id.empty()
      ? selectCoverageTarget(coverage_route) : std::nullopt;
  // A viewpoint is a goal only where the drone itself has not been
  // (droneTrail). A filter: as a preference, the holes and shadows beside
  // the drone's own trail were its goals whenever its window held nothing
  // else, and it flew the same tunnel back and forth for the rest of the
  // run (SubT, 2026-11-14).
  noteCoverageVisited();
  const auto trail3d = droneTrail3D();
  const auto active = mola_map_ ? mola_map_->activeRequest() : std::nullopt;
  const Eigen::Isometry3d deployment_from_navigation = active
      ? Eigen::Isometry3d(active->deployment_from_component * active->component_from_navigation)
      : Eigen::Isometry3d::Identity();
  constexpr double kDroneVisitedVerticalM = 2.5;
  const std::function<bool(const Eigen::Vector3d&)> open =
      [trail3d](const Eigen::Vector3d& position) {
    for (const auto& point : *trail3d) {
      if ((point.head<2>() - position.head<2>()).norm() < kDroneVisitedM &&
          (!std::isfinite(point.z()) ||
           std::abs(point.z() - position.z()) < kDroneVisitedVerticalM))
        return false;
    }
    return true;
  };
  const auto all_ground_trails = groundTrails();
  auto ground_points_3d = std::make_shared<std::vector<Eigen::Vector3d>>();
  for (std::size_t i = 1; i < all_ground_trails.size(); ++i)
    for (const auto& pt : all_ground_trails[i]) ground_points_3d->push_back(pt);
  const auto ground_covered = [ground_points_3d](const Eigen::Vector3d& dep_pos) {
    for (const auto& pt : *ground_points_3d) {
      if ((pt.head<2>() - dep_pos.head<2>()).norm() >= kViewRangeM) continue;
      if (!std::isfinite(pt.z()) || std::abs(pt.z() - dep_pos.z()) < 3.0) return true;
    }
    return false;
  };
  const auto peer_seen = [ground_covered, deployment_from_navigation](
                             const Eigen::Vector3d& nav_pos) {
    return ground_covered(deployment_from_navigation * nav_pos);
  };
  selector_driver_->setOpen(open);
  selector_driver_->setPeerSeen(peer_seen);
  const auto answer = selector_driver_->answer(current_state_,
      {request->session_id, request->request_id, request->continuation}, stamp);
  // The open viewpoints the window leaves behind are remembered. With
  // nothing open in its window, the drone flies back along its own trail
  // (or lifted ground-peer trails) to the nearest uncovered viewpoint or
  // shared peer frontier, falling back to any remaining passed view.
  const auto snapshot = selector_driver_->frontierSnapshot();
  std::size_t open_views = 0;
  std::vector<Eigen::Vector3d> way_back;
  bool prefer_uncovered_way_back = false;
  bool way_back_uncovered = false;
  bool settle_wait = false;
  if (active && refreshDroneFlown()) {
    const Eigen::Isometry3d navigation_from_deployment = deployment_from_navigation.inverse();
    std::vector<Eigen::Vector3d> offered;
    for (const auto& view : snapshot.viewpoints) {
      const Eigen::Vector3d p = view.state.head<3>();
      if (open(p) && !no_go_.inside(p) && p.head<2>().norm() >= 12.0)
        offered.push_back(deployment_from_navigation * p);
    }
    open_views = offered.size();
    const auto in_window = [&](const Eigen::Vector3d& position) {
      return snapshot.window.contains(navigation_from_deployment * position);
    };
    drone_passed_.update(offered, [&](const Eigen::Vector3d& position) {
      const Eigen::Vector3d placed = navigation_from_deployment * position;
      return snapshot.window.contains(placed) &&
          std::none_of(snapshot.pending_regions.begin(), snapshot.pending_regions.end(),
              [&](const auto& region) { return region.contains(placed); });
    }, [&](const Eigen::Vector3d& position) {
      return !open(navigation_from_deployment * position);
    });
    const Eigen::Vector3d dep_here = deployment_from_navigation * current_state_.head<3>();
    const Eigen::Vector3d dep_start = drone_flown_.empty()
        ? dep_here : drone_flown_.nodes().front();
    const double here_depth = (dep_here - dep_start).norm();
    const auto uncovered = [&](const Eigen::Vector3d& p) { return !ground_covered(p); };
    const auto deep_uncovered = [&](const Eigen::Vector3d& p) {
      return !ground_covered(p) &&
             (p - dep_start).norm() >= std::min(35.0, here_depth);
    };
    const bool goal_peer_seen = answer.goal && peer_seen(answer.goal->state.head<3>());
    prefer_uncovered_way_back =
        goal_peer_seen && drone_passed_.hasPreferred(in_window, deep_uncovered);
    constexpr double kViewpointSettleGraceS = 2.5;
    if (!answer.goal && drone_last_was_viewpoint_) {
      if (!drone_viewpoint_empty_since_s_)
        drone_viewpoint_empty_since_s_ = stamp.seconds();
      if (stamp.seconds() - *drone_viewpoint_empty_since_s_ < kViewpointSettleGraceS)
        settle_wait = true;
    }
    if (!settle_wait && (!answer.goal || prefer_uncovered_way_back)) {
      const std::function<bool(const Eigen::Vector3d&)> way_prefer =
          prefer_uncovered_way_back
              ? std::function<bool(const Eigen::Vector3d&)>(deep_uncovered)
              : std::function<bool(const Eigen::Vector3d&)>(uncovered);
      auto dep_way = drone_passed_.wayBack(
          drone_flown_, dep_here, stamp.seconds(), in_window, way_prefer,
          prefer_uncovered_way_back);
      // Last-resort fallback: if wayBack over drone_flown_ is empty, offer
      // uncovered peer frontiers and route over drone_flown_ + lifted ground trails.
      if (!answer.goal && aerial_home_height_m_ > 0 && dep_way.empty()) {
        mgg::FlownGraph route_graph = drone_flown_;
        for (std::size_t i = 1; i < all_ground_trails.size(); ++i) {
          std::vector<Eigen::Vector3d> lifted_trail;
          lifted_trail.reserve(all_ground_trails[i].size());
          for (const auto& pt : all_ground_trails[i]) {
            if (!std::isfinite(pt.z())) continue;
            lifted_trail.emplace_back(pt.x(), pt.y(), pt.z() + aerial_home_height_m_);
          }
          if (!lifted_trail.empty()) route_graph.addTrail(lifted_trail);
        }
        std::vector<Eigen::Vector3d> shared;
        for (const auto& frontier : peerFrontiers()) {
          if (ground_covered(frontier)) continue;
          const Eigen::Vector3d lifted = frontier + Eigen::Vector3d(0, 0, aerial_home_height_m_);
          if (open(navigation_from_deployment * lifted)) shared.push_back(lifted);
        }
        if (!shared.empty()) {
          drone_passed_.offerShared(shared);
          dep_way = drone_passed_.wayBack(
              route_graph, dep_here, stamp.seconds(), in_window, uncovered);
        }
      }
      if (!dep_way.empty()) {
        double dep_way_len = (dep_way.front() - dep_here).norm();
        for (std::size_t i = 1; i < dep_way.size(); ++i)
          dep_way_len += (dep_way[i] - dep_way[i - 1]).norm();
        way_back_uncovered = deep_uncovered(dep_way.back()) &&
            (!prefer_uncovered_way_back || dep_way_len <= 220.0);
      }
      for (const auto& point : dep_way)
        way_back.push_back(navigation_from_deployment * point);
    }
  }
  bool used_viewpoint = false;
  if (answer.goal &&
      !(prefer_uncovered_way_back && way_back_uncovered && coverage_mode &&
        way_back.size() >= 2 && map_->getStatus())) {
    best_path_ = {current_state_, answer.goal->state};
    response->goal_id = answer.goal_id;
    used_viewpoint = true;
  } else if (coverage_mode && way_back.size() >= 2 && map_->getStatus()) {
    // From the drone, not from the trail's node nearest it (it is within a
    // step of it). The whole way, the viewpoint its end: guidance whose
    // target moved with the drone was a new route every second. An
    // identified request (the EGO adapter's) gets kFarLegM of it at a time:
    // EGO plans its trajectory to the end of what it is given.
    constexpr double kFarLegM = 20.0;
    const double leg = request->request_id.empty()
        ? std::numeric_limits<double>::infinity() : kFarLegM;
    best_path_ = {current_state_};
    double ahead = 0.0;
    for (std::size_t i = 1; i < way_back.size() && ahead < leg; ++i) {
      const Eigen::Vector3d step = way_back[i] - best_path_.back().head<3>();
      if (step.norm() < 1e-6) continue;
      ahead += step.norm();
      best_path_.emplace_back(way_back[i].x(), way_back[i].y(), way_back[i].z(),
                              std::atan2(step.y(), step.x()));
    }
    if (best_path_.size() < 2 || !no_go_.wayBackAdmissible([&] {
          std::vector<Eigen::Vector3d> points;
          for (const auto& state : best_path_) points.push_back(state.head<3>());
          return points;
        }())) {
      best_path_.clear();
      if (answer.goal) {
        best_path_ = {current_state_, answer.goal->state};
        response->goal_id = answer.goal_id;
        used_viewpoint = true;
      }
    } else {
      response->goal_id = selector_driver_->allocateGoalId();
    }
  } else if (!coverage_mode && map_->getStatus()) {
    refreshSelectorFrontiers(selector_driver_->frontierSnapshot());
    // The selector's waiting status is local, not a ban on valid guidance
    // elsewhere. The existing router checks the observed graph/trail edges.
    std::string reason;
    const auto target = refreshTour(reason);
    bool routed = runGlobalPlanner(target ? target->representative_vertex_id : -1, reason);
    if (!routed && target) routed = runGlobalPlanner(-1, reason);
    if (routed) {
      // Keep intermediate turns. Interpolate the last segment at exactly
      // 20 m of 3D arc length, not 20 m of displacement.
      double remaining = 20.0;
      for (std::size_t i = 1; i < best_path_.size(); ++i) {
        const double length = (best_path_[i] - best_path_[i - 1]).head<3>().norm();
        if (length >= remaining && length > 0.0) {
          const double t = remaining / length;
          const auto previous = best_path_[i - 1];
          const auto endpoint = best_path_[i];
          best_path_[i] = previous + t * (endpoint - previous);
          best_path_[i][3] = previous[3] + t * std::remainder(endpoint[3] - previous[3], 2 * M_PI);
          best_path_.resize(i + 1);
          break;
        }
        remaining -= length;
      }
      // Truncation makes a new dwell endpoint. Keep the retained aerial
      // clearance/exclusion checks; a graph chain is not a straight shortcut.
      std::vector<Eigen::Vector3d> points;
      for (const auto& state : best_path_) points.push_back(state.head<3>());
      if (best_path_.size() < 2 ||
          !explorationEndpointProgress(best_path_.back().head<3>()) ||
          !mgg::viewpointClear(*map_, robot_params_, planning_params_, best_path_.back()) ||
          !no_go_.pathAdmissible(points) || !scoutingPathAdmissible(best_path_)) {
        best_path_.clear();
      } else {
        response->goal_id = selector_driver_->allocateGoalId();
      }
    }
  }
  if (used_viewpoint) {
    drone_last_was_viewpoint_ = true;
    drone_viewpoint_empty_since_s_.reset();
  } else if (!settle_wait) {
    drone_last_was_viewpoint_ = false;
    drone_viewpoint_empty_since_s_.reset();
  }
  {
    // What the drone was sent to, and why.
    nlohmann::json payload = {
        {"source", used_viewpoint ? "viewpoint" :
            best_path_.empty() ? "none" :
            !coverage_mode ? "roadmap" :
            drone_passed_.targetShared() ? "shared_frontier" : "passed_view"},
        {"settle_wait", settle_wait},
        {"selector", {mgg::statusName(answer.report.status), answer.report.reason}},
        {"views", {open_views, snapshot.viewpoints.size()}},
        {"passed_views", drone_passed_.size()}, {"flown_nodes", drone_flown_.nodes().size()},
        {"pose", {current_state_.x(), current_state_.y(), current_state_.z()}},
        {"stamp", stamp.seconds()},
        // Wall time of this answer so far: the drone's planning cycle.
        {"answer_ms", std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - started).count()}};
    if (!best_path_.empty()) {
      const Eigen::Vector3d goal = !used_viewpoint && coverage_mode
          ? way_back.back() : Eigen::Vector3d(best_path_.back().head<3>());
      payload["goal"] = {goal.x(), goal.y(), goal.z()};
      if (used_viewpoint) payload["gain"] = answer.goal->gain;
    }
    RCLCPP_INFO(get_logger(), "%s", explorationEventLine("drone_goal",
        robotIdFromNamespace(get_namespace(), get_name()), payload, stamp.seconds()).c_str());
  }
  if (best_path_.empty()) {
    // A complete local search and failed certified approach may make this
    // cell unusable for now. Try another cell without asserting unreachability.
    // Missing observations or withdrawn authority must not spend its retry.
    if (coverage_mode && coverage_target && coverage_target_cell_ &&
        !answer.goal && !settle_wait && answer.report.complete && answer.report.pending_regions.empty() &&
        (answer.report.status == mgg::LocalStatus::kBlocked ||
         answer.report.status == mgg::LocalStatus::kNoLocalTarget) &&
        coverage_ready_ && coverage_evidence_ && coverageSkeletonReady() &&
        mola_map_ && mola_map_->coverageEvidence() == coverage_evidence_ &&
        robot_params_.coverage_type >= 0 && robot_params_.coverage_type <= 3) {
      const auto* cell = coverage_->find(*coverage_target_cell_);
      if (cell && cell->evidence && coverage_->reportFailure(*coverage_target_cell_,
          *cell->evidence, robot_params_.coverage_type, false, stamp.seconds(),
          tour_params_.route_retry_s)) {
        tour_planner_->releaseTarget();
        coverage_target_cell_.reset();
        coverage_target_position_.reset();
      }
    }
    response->status = answer.report.status == mgg::LocalStatus::kWaitingForMap
        ? kStatusNotReady : kStatusNoPath;
    if (coverage_mode && coverageComplete() && answer.report.complete &&
        answer.report.status == mgg::LocalStatus::kNoLocalTarget &&
        answer.report.pending_regions.empty() &&
        answer.report.empty_cycles >= mgg::kDroneDoneEmptyCycles)
      response->status = kStatusComplete;
    return false;
  }
  for (const auto& state : best_path_) response->path.push_back(toPoseMsg(state));
  response->status = mgg_msgs::srv::PlannerSrv::Response::FORWARD;
  rememberCoverageDroneGoal(*request, *response);
  noteCoveragePathEnd(best_path_.back().head<3>());
  return true;
}

void PlannerNode::refreshSelectorFrontiers(const SelectorFrontierSnapshot& snapshot) {
  if (selector_export_graph_.lock() != global_graph_) {
    selector_exports_.clear();
    selector_export_graph_ = global_graph_;
  }
  for (auto it = selector_exports_.begin(); it != selector_exports_.end();) {
    auto* vertex = findGlobalVertex(it->first);
    const auto& view = it->second;
    if (!vertex || (vertex->state - view.state).norm() > 1e-6) {
      it = selector_exports_.erase(it);
      continue;
    }
    // Only our pending demotions may be restored. Fleet coverage and visits
    // belong to other lifecycle owners; retain the merge slot without
    // overwriting their evidence, even while our dependency is pending.
    if (vertex->fleet_covered || vertex->type == mgg::VertexType::kVisited) {
      ++it;
      continue;
    }
    const auto previous_type = vertex->type;
    const auto previous_gain = vertex->vol_gain;
    const bool pending = std::any_of(snapshot.pending_regions.begin(),
        snapshot.pending_regions.end(), [&](const auto& region) {
          return region.intersects(view.dependency);
        });
    const auto validated = std::find_if(snapshot.viewpoints.begin(),
        snapshot.viewpoints.end(), [&](const auto& candidate) {
          return (candidate.state - view.state).norm() < 1e-6;
        });
    const bool invalid = !pending && snapshot.window.contains(view.state.head<3>()) &&
                         validated == snapshot.viewpoints.end();
    if (pending || invalid) {
      vertex->type = mgg::VertexType::kUnvisited;
      vertex->vol_gain = mgg::VolumetricGain();
    } else {
      if (validated != snapshot.viewpoints.end()) it->second = *validated;
      vertex->type = mgg::VertexType::kFrontier;
      vertex->vol_gain.is_frontier = true;
      vertex->vol_gain.num_unknown_voxels = it->second.gain;
      vertex->vol_gain.gain = std::max(it->second.gain * planning_params_.unknown_voxel_gain,
                                      tour_params_.min_cluster_gain);
    }
    if (vertex->type != previous_type || !sameGain(vertex->vol_gain, previous_gain))
      ++graph_revision_;
    // Retired or invalidated evidence cannot resurrect after leaving the
    // window. Pending evidence, unlike invalid evidence, remains cached.
    it = invalid ? selector_exports_.erase(it) : std::next(it);
  }
}

void PlannerNode::exportSelectorFrontiersTick() {
  std::unique_lock<std::recursive_mutex> lock(planner_mutex_, std::try_to_lock);
  if (!lock.owns_lock() || !selector_driver_) return;
  applyLatestOdometry();
  refreshScoutingExclusions();
  auto map_read = mapReadLease();
  if (!have_odometry_ || home_state_wait_started_ || !map_->getStatus()) return;
  refreshMapRevision();
  exportSelectorFrontiers(selector_driver_->frontierSnapshot());
}

void PlannerNode::exportSelectorFrontiers(const SelectorFrontierSnapshot& snapshot) {
  refreshSelectorFrontiers(snapshot);
  for (const auto& view : snapshot.viewpoints) {
    if (std::any_of(snapshot.pending_regions.begin(), snapshot.pending_regions.end(),
        [&](const auto& region) { return region.intersects(view.dependency); })) continue;
    mgg::Vertex* vertex = nullptr;
    double nearest = 3.0;
    for (const auto& [id, candidate] : global_graph_->vertices_map_) {
      if (!candidate || candidate->robot_id != static_cast<int>(planning_params_.robot_id) ||
          (candidate->type != mgg::VertexType::kFrontier &&
           selector_exports_.count(id) == 0)) continue;
      const double distance = (candidate->state - view.state).head<3>().norm();
      if (distance <= nearest) { nearest = distance; vertex = candidate; }
    }
    if (vertex) continue;
    vertex = mgg::connectStateToGraph(*global_graph_, view.state,
        makeGlobalContext(), 0.0, true);
    // Unlinkable cached candidates are retried on the next 2 s tick; never
    // turn an unlinked viewpoint into an apparently reachable frontier.
    if (!vertex || global_graph_->edge_map_[vertex->id].empty() ||
        vertex->fleet_covered || vertex->type == mgg::VertexType::kVisited ||
        vertex->robot_id != static_cast<int>(planning_params_.robot_id) ||
        (vertex->state - view.state).norm() > 1e-6) continue;
    selector_exports_[vertex->id] = view;
    vertex->robot_id = static_cast<int>(planning_params_.robot_id);
    vertex->type = mgg::VertexType::kFrontier;
    vertex->vol_gain.is_frontier = true;
    vertex->vol_gain.num_unknown_voxels = view.gain;
    vertex->vol_gain.gain = std::max(view.gain * planning_params_.unknown_voxel_gain,
                                    tour_params_.min_cluster_gain);
    ++graph_revision_;
  }
  noteGlobalGraphEdges();
}

}  // namespace mgg_ros
