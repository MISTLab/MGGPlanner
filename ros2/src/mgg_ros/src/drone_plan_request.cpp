// Aerial exploration requests: the viewpoint selector's goal first; without
// one, a route over the global graph and flown trail to a coverage cell or,
// with no coverage evidence, to a tour frontier. Objective routing is separate.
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

std::shared_ptr<const std::vector<Eigen::Vector2d>> PlannerNode::droneTrail() const {
  constexpr std::size_t kRecentPoints = 5;
  auto trail = std::make_shared<std::vector<Eigen::Vector2d>>();
  for (const auto& other : coverageVisited()) trail->emplace_back(other.x, other.y);
  if (const auto active = mola_map_ ? mola_map_->activeRequest() : std::nullopt) {
    const Eigen::Isometry3d navigation_from_deployment =
        (active->deployment_from_component * active->component_from_navigation).inverse();
    for (std::size_t i = 0; i + kRecentPoints < coverage_visited_.size(); ++i)
      trail->push_back((navigation_from_deployment * Eigen::Vector3d(
          coverage_visited_[i].x(), coverage_visited_[i].y(), 0)).head<2>());
  }
  return trail;
}

bool PlannerNode::droneExplorationV2() const {
  return robot_params_.type == mgg::RobotType::kAerialRobot;
}

bool PlannerNode::explorationEndpointProgress(const Eigen::Vector3d& endpoint) const {
  const Eigen::Vector3d delta = endpoint - current_state_.head<3>();
  return delta.norm() > reach_distance_;
}

bool PlannerNode::answerDronePlanRequest(
    const std::shared_ptr<mgg_msgs::srv::PlannerSrv::Request>& request,
    std::shared_ptr<mgg_msgs::srv::PlannerSrv::Response>& response) {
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
  std::vector<geometry_msgs::msg::Point> coverage_route;
  std::optional<mgg::FrontierCluster> coverage_target;
  const bool coverage_mode = static_cast<bool>(coverage_);
  if (coverage_mode) {
    coverage_target = selectCoverageTarget(coverage_route);
  }
  // The selector chooses among every viewpoint in its window. Holding it to
  // the coverage target's one 4 m cell gave it only goals a metre or two
  // long, and walked the drone cell by cell in the tour's order, back into
  // the start room. The target is the fallback below, when the selector
  // has nothing.
  selector_driver_->clearCoverageTarget();
  // Prefer viewpoints no robot has been near (droneTrail) over floor the
  // fleet has not explored (mgg::groundExplored on the shared map's coverage
  // evidence, so what the ground robots saw counts). A preference, not a
  // filter: filtering left the drone hovering at the start, where every
  // robot's trail runs, or turning back and forth between local goals and
  // the coverage target. The coverage target, open floor first, is the
  // fallback when the window has nothing.
  noteCoverageVisited();
  {
    const auto trail = droneTrail();
    const auto active = mola_map_ ? mola_map_->activeRequest() : std::nullopt;
    const auto evidence = active ? coverage_evidence_ : nullptr;
    const Eigen::Isometry3d placement = active
        ? Eigen::Isometry3d(active->deployment_from_component * active->component_from_navigation)
        : Eigen::Isometry3d::Identity();
    selector_driver_->setPreference([trail, evidence, placement](const Eigen::Vector3d& position) {
      for (const auto& point : *trail)
        if ((point - position.head<2>()).norm() < kDroneVisitedM) return false;
      return !evidence || !mgg::groundExplored(*evidence, placement * position);
    });
  }
  const auto answer = selector_driver_->answer(current_state_,
      {request->session_id, request->request_id, request->continuation}, stamp);
  if (answer.goal) {
    best_path_ = {current_state_, answer.goal->state};
    response->goal_id = answer.goal_id;
  } else if (coverage_mode && coverage_target && coverageSkeletonReady() && map_->getStatus()) {
    // Skeleton points guide the next endpoint; EGO owns the transfer.
    // Each endpoint still needs current observed-ground band and dwell checks.
    std::vector<mgg::StateVec> sampled{current_state_};
    double remaining = 20.0;
    for (const auto& point : coverage_route) {
      const Eigen::Vector3d end(point.x, point.y, point.z);
      const mgg::StateVec start = sampled.back();
      const Eigen::Vector3d delta = end - start.head<3>();
      const double length = delta.norm();
      if (!std::isfinite(length)) { sampled.clear(); break; }
      if (length < 1e-9) continue;
      const double keep = std::min(length, remaining);
      const int steps = std::max(1, static_cast<int>(std::ceil(keep / .5)));
      for (int i = 1; i <= steps; ++i) {
        mgg::StateVec next = start;
        next.head<3>() += delta * (keep * i / steps / length);
        next[3] = std::atan2(delta.y(), delta.x());
        sampled.push_back(next);
      }
      remaining -= keep;
      if (remaining <= 1e-9) break;
    }
    // Retain the skeleton's actual turns as endpoint guidance. Each emitted
    // goal needs admission, but EGO owns the transfer between goals. An
    // inadmissible turn limits the prefix; it cannot be skipped to a farther goal.
    std::vector<std::size_t> turns;
    std::vector<mgg::StateVec> prefix{current_state_};
    std::size_t limit = sampled.size();
    for (std::size_t i = 1; i + 1 < sampled.size(); ++i) {
      const Eigen::Vector3d before = sampled[i].head<3>() - sampled[i-1].head<3>();
      const Eigen::Vector3d after = sampled[i+1].head<3>() - sampled[i].head<3>();
      if (before.dot(after) > 0 &&
          before.cross(after).norm() <= 1e-9 * before.norm() * after.norm()) continue;
      auto proposal = prefix;
      proposal.push_back(sampled[i]);
      std::vector<Eigen::Vector3d> transfer;
      for (const auto& state : proposal) transfer.push_back(state.head<3>());
      if (!selector_driver_->explorationEndpointAdmissible(sampled[i], stamp) ||
          !no_go_.pathAdmissible(transfer) || !scoutingPathAdmissible(proposal)) {
        limit = i;
        break;
      }
      turns.push_back(i);
      prefix.push_back(sampled[i]);
    }
    for (std::size_t end = limit; end > 1;) {
      --end;
      const auto& point = sampled[end];
      std::vector<mgg::StateVec> goal{current_state_};
      for (const auto turn : turns) if (turn < end) goal.push_back(sampled[turn]);
      goal.push_back(point);
      std::vector<Eigen::Vector3d> transfer;
      for (const auto& state : goal) transfer.push_back(state.head<3>());
      if (!explorationEndpointProgress(point.head<3>()) ||
          !selector_driver_->explorationEndpointAdmissible(point, stamp) ||
          !no_go_.pathAdmissible(transfer) || !scoutingPathAdmissible(goal)) continue;
      if (coverageSkeletonReady()) {
        best_path_ = std::move(goal);
        response->goal_id = selector_driver_->allocateGoalId();
      }
      break;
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
  // Recheck authority after selector work; an asynchronous map update must
  // not serialize a local goal under a withdrawn coverage placement.
  if (coverage_mode && !coverageComplete() &&
      (!coverage_target || !coverageSkeletonReady())) best_path_.clear();
  if (best_path_.empty()) {
    // A complete local search and failed certified approach may make this
    // cell unusable for now. Try another cell without asserting unreachability.
    // Missing observations or withdrawn authority must not spend its retry.
    if (coverage_mode && coverage_target && coverage_target_cell_ &&
        !answer.goal && answer.report.complete && answer.report.pending_regions.empty() &&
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
