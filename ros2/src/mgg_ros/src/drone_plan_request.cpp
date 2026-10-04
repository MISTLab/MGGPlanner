// Aerial v2 exploration: local selector goals first, then temporary graph/
// flown-trail guidance. Objective routing remains on the existing D3 path.
#include "mgg_ros/planner_node.h"

#include <algorithm>
#include <cmath>
#include <tuple>

#include "mgg_core/global_graph.h"
#include "mgg_ros/conversions.h"
#include "mgg_ros/exploration_event.h"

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

bool PlannerNode::droneExplorationV2() const {
  return exploration_architecture_ == "v2" &&
         robot_params_.type == mgg::RobotType::kAerialRobot;
}

bool PlannerNode::explorationEndpointProgress(const Eigen::Vector3d& endpoint) const {
  const Eigen::Vector3d delta = endpoint - current_state_.head<3>();
  return (droneExplorationV2() ? delta.norm() : delta.head<2>().norm()) > reach_distance_;
}

bool PlannerNode::answerDronePlanRequest(
    const std::shared_ptr<mgg_msgs::srv::PlannerSrv::Request>& request,
    std::shared_ptr<mgg_msgs::srv::PlannerSrv::Response>& response) {
  response->session_id = request->session_id;
  response->request_id = request->request_id;
  response->goal_id = 0;
  response->path.clear();
  best_path_.clear();
  best_path_from_global_graph_ = false;
  refreshNoGoZones();
  const auto stamp = now();
  if (!request->session_id.empty() && !request->request_id.empty()) {
    const nlohmann::json payload = {
        {"request_id", request->request_id}, {"session_id", request->session_id},
        {"continuation", request->continuation},
        {"pose", {{"x", current_state_.x()}, {"y", current_state_.y()},
                  {"z", current_state_.z()}, {"yaw", current_state_[3]}}},
        {"stamp", stamp.seconds()}};
    std::string robot = get_namespace();
    robot = robot.size() > 1 ? robot.substr(1, robot.find('/', 1) - 1) : get_name();
    RCLCPP_INFO(get_logger(), "%s", explorationEventLine(
        "selector_request", robot, payload, stamp.seconds()).c_str());
  }
  const auto answer = selector_driver_->answer(current_state_,
      {request->session_id, request->request_id, request->continuation}, stamp);
  if (answer.goal) {
    best_path_ = {current_state_, answer.goal->state};
    response->goal_id = answer.goal_id;
    global_exploration_ongoing_ = false;
  } else if (map_->getStatus()) {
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
  if (best_path_.empty()) {
    best_path_from_global_graph_ = false;
    global_exploration_ongoing_ = false;
    response->status = answer.report.status == mgg::LocalStatus::kWaitingForMap
        ? kStatusNotReady : kStatusNoPath;
    // D5: aerial coverage and scouting counts are unavailable in phase 1b.
    // Neither empty local space nor a missing far chain certifies done.
    return false;
  }
  for (const auto& state : best_path_) response->path.push_back(toPoseMsg(state));
  response->status = mgg_msgs::srv::PlannerSrv::Response::FORWARD;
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
