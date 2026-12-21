#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <queue>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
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
        discovery_committed_.reset();
        if (tour_was_discovery_) tour_planner_->releaseTarget();
        // Graph maintenance waits for the first exploration or objective mode.
        if (request->mode != request->IDLE) ++planner_trigger_count_;
        // Return the service call immediately (< 1 ms): IDLE publishes NONE
        // right away (no planning), while EXPLORE / FOLLOW_ROUTE are dispatched
        // asynchronously on the 20 ms guidance timer.
        if (request->mode == request->IDLE) {
          guidance_pending_ = false;
          last_guidance_tick_ = std::chrono::steady_clock::now();
          guidanceTick();
        } else {
          guidance_pending_ = true;
        }
      }, rclcpp::ServicesQoS(), callback_group_);
  if (declareOrGet<std::string>(this, "explore.target_source", std::string()) == "omniplanner")
    external_target_sub_ = create_subscription<mgg_msgs::msg::GlobalGuidance>(
        "omniplanner/target", rclcpp::QoS(1).reliable().transient_local(),
        [this](mgg_msgs::msg::GlobalGuidance::ConstSharedPtr msg) {
          const std::lock_guard<std::recursive_mutex> lock(planner_mutex_);
          external_target_ = *msg;
        }, options);
  guidance_timer_ = create_timer(std::chrono::milliseconds(20),
      [this] {
        const std::lock_guard<std::recursive_mutex> lock(planner_mutex_);
        const auto now_tp = std::chrono::steady_clock::now();
        const bool due = guidance_pending_ ||
            last_guidance_tick_.time_since_epoch().count() == 0 ||
            std::chrono::duration<double>(now_tp - last_guidance_tick_).count() >= 1.0;
        if (!due) return;
        guidance_pending_ = false;
        last_guidance_tick_ = now_tp;
        guidanceTick();
      }, callback_group_);
}

bool PlannerNode::fastTopologicalGuidanceRoute(
    const Eigen::Vector3d& goal,
    std::vector<geometry_msgs::msg::Point>& route,
    std::string& reason) {
  route.clear();
  if (!goal.allFinite()) {
    reason = "goal is not finite";
    return false;
  }
  const Eigen::Vector3d current_pos = current_state_.head<3>();
  if (!current_pos.allFinite()) {
    reason = "odometry pose is not finite";
    return false;
  }
  if (!no_go_.pathAdmissible({goal})) {
    reason = "the route enters a no-go zone";
    return false;
  }
  const bool aerial = robot_params_.type == mgg::RobotType::kAerialRobot;
  const bool check_map = map_ && map_->getStatus();
  const Eigen::Vector3d body = robot_params_.getPlanningSize();
  const auto isAerialPeer = [this](int robot_id) {
    return std::find(aerial_peer_robot_ids_.begin(), aerial_peer_robot_ids_.end(),
                     robot_id) != aerial_peer_robot_ids_.end();
  };
  // Clicking unknown space on a 2D map can supply a nominal z (e.g. world z=0)
  // far from the robot's floor. Only treat goal.z as floor-selecting when the
  // map actually has observed geometry near that elevation.
  bool goal_z_observed = aerial;
  if (!aerial && check_map) {
    const double res = std::max(0.1, map_->getResolution());
    for (double dz = -1.5; dz <= 1.5 + 1e-6; dz += res) {
      if (map_->getVoxelStatus(Eigen::Vector3d(goal.x(), goal.y(), goal.z() + dz)) !=
          mgg::VoxelStatus::kUnknown) {
        goal_z_observed = true;
        break;
      }
    }
  }
  const auto metric = [aerial, goal_z_observed](const Eigen::Vector3d& a,
                                                const Eigen::Vector3d& b,
                                                bool b_is_goal = false) -> double {
    if (aerial) return (a - b).norm();
    const double xy = (a.head<2>() - b.head<2>()).norm();
    if (b_is_goal && !goal_z_observed) return xy;
    const double dz = std::abs(a.z() - b.z());
    return dz > 1.5 ? xy + 10.0 * dz : xy;
  };
  const auto toPoint = [](const Eigen::Vector3d& p) {
    geometry_msgs::msg::Point out;
    out.x = p.x();
    out.y = p.y();
    out.z = p.z();
    return out;
  };
  const double map_res = check_map ? std::max(0.1, map_->getResolution()) : 0.2;
  const Eigen::Vector3d wall_probe(
      std::max(0.3, 2.0 * map_res), std::max(0.3, 2.0 * map_res),
      std::max(map_res, 0.5 * body.z()));
  const Eigen::Vector3d edge_wall_probe(
      map_res, map_res, std::max(map_res, 0.5 * body.z()));
  const Eigen::Vector3d wall_probe_lift(0.0, 0.0, 0.15);
  const double drive_z_hint =
      current_pos.z() + std::max(0.0, planning_params_.max_ground_height - 0.15);
  const auto projectAerialToGround =
      [&](const Eigen::Vector3d& aerial_pos) -> std::optional<Eigen::Vector3d> {
    if (!check_map) {
      if (aerial_pos.z() < current_pos.z() - 0.8 ||
          aerial_pos.z() > current_pos.z() + 5.0)
        return std::nullopt;
      return Eigen::Vector3d(aerial_pos.x(), aerial_pos.y(), drive_z_hint);
    }
    if (map_->getVoxelStatus(aerial_pos) == mgg::VoxelStatus::kOccupied)
      return std::nullopt;
    bool saw_free = false;
    bool saw_unknown = false;
    for (double drop = map_res; drop <= 6.0 + 1e-6; drop += map_res) {
      const Eigen::Vector3d probe(aerial_pos.x(), aerial_pos.y(),
                                  aerial_pos.z() - drop);
      const auto st = map_->getVoxelStatus(probe);
      if (st == mgg::VoxelStatus::kOccupied) {
        // Drone skimming immediately over an obstacle/wall top: exclude.
        if (drop < 0.35) return std::nullopt;
        const double placed_z = std::max(
            probe.z() + planning_params_.max_ground_height,
            probe.z() + 0.5 * map_res + 0.5 * wall_probe.z() + 0.05);
        const Eigen::Vector3d placed(aerial_pos.x(), aerial_pos.y(), placed_z);
        const Eigen::Vector3d probe_center =
            placed + robot_params_.center_offset + wall_probe_lift;
        if (map_->getBoxStatus(probe_center, wall_probe,
                               /*stop_at_unknown=*/false) ==
            mgg::VoxelStatus::kOccupied)
          return std::nullopt;
        return placed;
      }
      if (st == mgg::VoxelStatus::kFree) {
        saw_free = true;
      } else {
        saw_unknown = true;
      }
    }
    // Observed open pit/shaft with no floor below: exclude.
    if (saw_free && !saw_unknown) return std::nullopt;
    // Unmapped region explored by a drone whose voxel map is not yet merged
    // with this ground robot: keep corridor-altitude hints projected onto the
    // robot's driving height (LocalPlanner still strictly certifies ground
    // before driving onto it).
    if (aerial_pos.z() >= current_pos.z() - 0.8 &&
        aerial_pos.z() <= current_pos.z() + 5.0) {
      const Eigen::Vector3d placed(aerial_pos.x(), aerial_pos.y(), drive_z_hint);
      if (map_->getBoxStatus(placed + robot_params_.center_offset + wall_probe_lift,
                             wall_probe, /*stop_at_unknown=*/false) !=
          mgg::VoxelStatus::kOccupied) {
        return placed;
      }
    }
    return std::nullopt;
  };

  struct TopoNode {
    Eigen::Vector3d pos;
    int owner = 0;
    bool projected_aerial = false;
  };
  std::vector<TopoNode> nodes;
  std::vector<std::vector<std::pair<int, double>>> adj;
  std::unordered_map<int, int> global_to_local;
  std::unordered_set<int> merged_owners;
  const int own_id = static_cast<int>(planning_params_.robot_id);
  bool added_overlay = false;
  // For ground receivers, prefer the raw un-pruned neighbour_roadmaps_ copy of
  // an aerial peer whenever available: graph_merge drops steep 3D flight-altitude
  // edges (e.g. a drone climbing over an obstacle on flat floor) BEFORE ground
  // projection can reveal that the floor underneath is flat and connected.
  std::unordered_set<int> raw_aerial_peers;
  if (!aerial && poses_ && !neighbour_roadmaps_.empty()) {
    for (const auto& [sender, roadmap] : neighbour_roadmaps_) {
      if (sender == own_id || roadmap.vertices.empty()) continue;
      if (!isAerialPeer(sender) || global_graph_->isQuarantined(sender)) continue;
      Eigen::Isometry3d t_check = Eigen::Isometry3d::Identity();
      if (poses_->getRobotTransform(sender, t_check)) {
        raw_aerial_peers.insert(sender);
      }
    }
  }
  nodes.reserve(global_graph_->vertices_map_.size());
  adj.reserve(global_graph_->vertices_map_.size());
  for (const auto& [id, v] : global_graph_->vertices_map_) {
    if (v == nullptr || id < 0) continue;
    if (!global_graph_->inService(*v)) continue;
    if (raw_aerial_peers.count(v->robot_id) > 0) continue;
    Eigen::Vector3d node_pos = v->state.head<3>();
    bool projected_aerial = false;
    if (!aerial && isAerialPeer(v->robot_id)) {
      // Ground robots may reuse drone-explored corridors ONLY where observed
      // traversable floor supports the ground chassis directly below the drone
      // (automatically excluding flights over pits, walls, or barriers).
      const auto grounded = projectAerialToGround(node_pos);
      if (!grounded) continue;
      node_pos = *grounded;
      projected_aerial = true;
      added_overlay = true;
    }
    const int idx = static_cast<int>(nodes.size());
    global_to_local[id] = idx;
    nodes.push_back({node_pos, v->robot_id, projected_aerial});
    adj.emplace_back();
    merged_owners.insert(v->robot_id);
  }
  for (const auto& [u_gid, u_idx] : global_to_local) {
    const auto adj_it = global_graph_->edge_map_.find(u_gid);
    if (adj_it == global_graph_->edge_map_.end()) continue;
    for (const auto& [v_gid, weight] : adj_it->second) {
      const auto v_it = global_to_local.find(v_gid);
      if (v_it == global_to_local.end()) continue;
      const int v_idx = v_it->second;
      if (!aerial && (nodes[u_idx].projected_aerial || nodes[v_idx].projected_aerial)) {
        const Eigen::Vector3d delta = nodes[v_idx].pos - nodes[u_idx].pos;
        const double xy = delta.head<2>().norm();
        if (std::abs(delta.z()) > std::max(0.45, 0.35 * xy)) continue;
        if (check_map &&
            map_->getPathStatus(
                nodes[u_idx].pos + robot_params_.center_offset + wall_probe_lift,
                nodes[v_idx].pos + robot_params_.center_offset + wall_probe_lift,
                edge_wall_probe, /*stop_at_unknown_voxel=*/false) ==
                mgg::VoxelStatus::kOccupied) {
          continue;
        }
      }
      const double w = (weight > 0.0 && std::isfinite(weight))
          ? weight : (nodes[v_idx].pos - nodes[u_idx].pos).norm();
      adj[u_idx].emplace_back(v_idx, w);
    }
  }

  // Overlay this robot's continuous non-tipped driven/flown keyframe chains
  // so voxel-quantized rebuild refusals on steep ramps or tight doorways never
  // sever the robot from home or peer roadmaps during fast topological routing.
  constexpr int kKeyframeChainOwner = -1000;
  for (const auto& chain : keyframe_chains_) {
    int prev_idx = -1;
    for (const auto& pos : chain) {
      if (!pos.allFinite()) {
        prev_idx = -1;
        continue;
      }
      const int idx = static_cast<int>(nodes.size());
      nodes.push_back({pos, kKeyframeChainOwner, false});
      adj.emplace_back();
      if (prev_idx >= 0) {
        const double w = (pos - nodes[prev_idx].pos).norm();
        if (w > 1e-6) {
          adj[prev_idx].emplace_back(idx, w);
          adj[idx].emplace_back(prev_idx, w);
        }
      }
      prev_idx = idx;
      added_overlay = true;
    }
  }

  // Overlay placed peer roadmaps from neighbour_roadmaps_ whenever a peer is
  // not yet merged into global_graph_ (or is an aerial peer whose flight-altitude
  // edges were pruned during ground graph_merge): aerial receivers lift ground
  // peers to cruise height, while ground receivers project aerial peers onto
  // observed ground (or floor-level hints when unmapped) and enforce ground
  // climbability on the projected floor elevations.
  if (poses_ && !neighbour_roadmaps_.empty()) {
    const double ground_lift =
        aerial_home_height_m_ > 0.35 ? (aerial_home_height_m_ - 0.35) : 0.85;
    const double ground_drive_h = receiverPlatform().driving_height;
    for (const auto& [sender, roadmap] : neighbour_roadmaps_) {
      if (sender == own_id || roadmap.vertices.empty()) continue;
      if (merged_owners.count(sender) > 0 && raw_aerial_peers.count(sender) == 0)
        continue;
      if (global_graph_->isQuarantined(sender)) continue;
      Eigen::Isometry3d t_ours_theirs = Eigen::Isometry3d::Identity();
      if (!poses_->getRobotTransform(sender, t_ours_theirs)) continue;
      const bool peer_aerial = isAerialPeer(sender);
      const Eigen::Vector3d offset_vec(
          0.0, 0.0,
          aerial ? (peer_aerial ? 0.0 : ground_lift)
                 : (peer_aerial ? 0.0 : ground_drive_h));
      std::unordered_map<int, int> peer_to_local;
      peer_to_local.reserve(roadmap.vertices.size());
      for (const auto& pv : roadmap.vertices) {
        Eigen::Vector3d pos = t_ours_theirs * pv.state.head<3>() + offset_vec;
        if (!pos.allFinite()) continue;
        bool is_proj = false;
        if (!aerial && peer_aerial) {
          const auto grounded = projectAerialToGround(pos);
          if (!grounded) continue;
          pos = *grounded;
          is_proj = true;
        }
        const int idx = static_cast<int>(nodes.size());
        peer_to_local[pv.id] = idx;
        nodes.push_back({pos, sender, !aerial ? true : is_proj});
        adj.emplace_back();
      }
      for (const auto& pe : roadmap.edges) {
        const auto u_it = peer_to_local.find(pe.source_id);
        const auto v_it = peer_to_local.find(pe.target_id);
        if (u_it == peer_to_local.end() || v_it == peer_to_local.end()) continue;
        const int u_idx = u_it->second;
        const int v_idx = v_it->second;
        if (u_idx == v_idx) continue;
        if (!aerial) {
          const Eigen::Vector3d delta = nodes[v_idx].pos - nodes[u_idx].pos;
          const double xy = delta.head<2>().norm();
          if (std::abs(delta.z()) > std::max(0.45, 0.35 * xy)) continue;
          if (check_map &&
              map_->getPathStatus(
                  nodes[u_idx].pos + robot_params_.center_offset + wall_probe_lift,
                  nodes[v_idx].pos + robot_params_.center_offset + wall_probe_lift,
                  edge_wall_probe, /*stop_at_unknown_voxel=*/false) ==
                  mgg::VoxelStatus::kOccupied) {
            continue;
          }
        }
        const double w = (pe.weight > 0.0 && std::isfinite(pe.weight))
            ? pe.weight : (nodes[v_idx].pos - nodes[u_idx].pos).norm();
        adj[u_idx].emplace_back(v_idx, w);
        adj[v_idx].emplace_back(u_idx, w);
      }
      if (!peer_to_local.empty()) added_overlay = true;
    }
  }
  // Bridge cross-owner roadmaps (own graph, merged peer graphs, keyframe
  // chains, and projected overlays) wherever their corridors overlap on the
  // same floor with no intervening wall. graph_merge only adds rendezvous
  // links on the first merge, so dynamic cross-owner bridging here prevents
  // multi-robot routes from detouring back through an old rendezvous point.
  if ((added_overlay || merged_owners.size() >= 2) && nodes.size() >= 2) {
    const double cell_size = aerial ? 3.5 : 4.0;
    struct CellKey {
      std::int64_t x, y, z;
      bool operator==(const CellKey& o) const { return x == o.x && y == o.y && z == o.z; }
    };
    struct CellHash {
      std::size_t operator()(const CellKey& k) const {
        std::size_t h = std::hash<std::int64_t>{}(k.x);
        h ^= std::hash<std::int64_t>{}(k.y) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= std::hash<std::int64_t>{}(k.z) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return h;
      }
    };
    auto cellOf = [cell_size](const Eigen::Vector3d& p) -> CellKey {
      return {static_cast<std::int64_t>(std::floor(p.x() / cell_size)),
              static_cast<std::int64_t>(std::floor(p.y() / cell_size)),
              static_cast<std::int64_t>(std::floor(p.z() / cell_size))};
    };
    std::unordered_map<CellKey, std::vector<int>, CellHash> grid;
    grid.reserve(nodes.size());
    for (int i = 0; i < static_cast<int>(nodes.size()); ++i)
      grid[cellOf(nodes[i].pos)].push_back(i);
    for (int u = 0; u < static_cast<int>(nodes.size()); ++u) {
      const CellKey ck = cellOf(nodes[u].pos);
      std::unordered_map<int, std::pair<double, int>> nearest_by_owner;
      for (int dx = -1; dx <= 1; ++dx)
        for (int dy = -1; dy <= 1; ++dy)
          for (int dz = -1; dz <= 1; ++dz) {
            const auto it = grid.find({ck.x + dx, ck.y + dy, ck.z + dz});
            if (it == grid.end()) continue;
            for (int v : it->second) {
              if (nodes[v].owner == nodes[u].owner) continue;
              const bool involves_kf =
                  nodes[u].owner == kKeyframeChainOwner ||
                  nodes[v].owner == kKeyframeChainOwner;
              const bool involves_proj =
                  nodes[u].projected_aerial || nodes[v].projected_aerial;
              const Eigen::Vector3d delta = nodes[v].pos - nodes[u].pos;
              const double max_dz =
                  involves_kf ? (aerial ? 1.5 : 1.0)
                              : (aerial ? 2.0 : 0.8);
              if (std::abs(delta.z()) > max_dz) continue;
              if (!aerial && !involves_kf &&
                  std::abs(delta.z()) > std::max(0.45, 0.35 * delta.head<2>().norm()))
                continue;
              const double max_r =
                  involves_kf ? (aerial ? 2.5 : 2.0)
                              : (involves_proj ? 4.0 : (aerial ? 3.5 : 3.0));
              const double sq = delta.squaredNorm();
              if (sq > max_r * max_r) continue;
              auto it_best = nearest_by_owner.find(nodes[v].owner);
              if (it_best == nearest_by_owner.end() || sq < it_best->second.first) {
                nearest_by_owner[nodes[v].owner] = {sq, v};
              }
            }
          }
      for (const auto& [owner_id, best_pair] : nearest_by_owner) {
        const int v = best_pair.second;
        const double dist_uv = std::sqrt(best_pair.first);
        const bool involves_kf =
            nodes[u].owner == kKeyframeChainOwner ||
            owner_id == kKeyframeChainOwner;
        // Within 0.8 m of a driven keyframe the vertex IS the same corridor
        // spot (offset only from base_link to driving_height); beyond that,
        // reject known solid walls between them.
        if (check_map && (!involves_kf || dist_uv > 0.8) &&
            map_->getPathStatus(
                nodes[u].pos + robot_params_.center_offset + wall_probe_lift,
                nodes[v].pos + robot_params_.center_offset + wall_probe_lift,
                edge_wall_probe, /*stop_at_unknown_voxel=*/false) ==
                mgg::VoxelStatus::kOccupied) {
          continue;
        }
        adj[u].emplace_back(v, dist_uv);
        adj[v].emplace_back(u, dist_uv);
      }
    }
  }

  int start_id = -1;
  double best_start = std::numeric_limits<double>::infinity();
  for (int i = 0; i < static_cast<int>(nodes.size()); ++i) {
    const double d = metric(nodes[i].pos, current_pos);
    if (d < best_start) {
      best_start = d;
      start_id = i;
    }
  }
  if (start_id < 0) {
    if (!no_go_.pathAdmissible({current_pos, goal})) {
      reason = "the route enters a no-go zone";
      return false;
    }
    route.push_back(toPoint(current_pos));
    route.push_back(toPoint(goal));
    reason = "direct topological guidance (empty global graph)";
    return true;
  }

  const std::size_t n = nodes.size();
  constexpr double kInf = std::numeric_limits<double>::infinity();
  std::vector<double> dist(n, kInf);
  std::vector<int> parent(n, -1);
  using Item = std::pair<double, int>;
  std::priority_queue<Item, std::vector<Item>, std::greater<Item>> pq;
  dist[start_id] = 0.0;
  pq.emplace(0.0, start_id);
  const bool check_zones = !no_go_.empty();

  while (!pq.empty()) {
    const auto [d, u_id] = pq.top();
    pq.pop();
    if (d > dist[u_id]) continue;
    for (const auto& [v_id, weight] : adj[u_id]) {
      if (check_zones && !no_go_.pathAdmissible({nodes[u_id].pos, nodes[v_id].pos}))
        continue;
      const double nd = d + weight;
      if (nd < dist[v_id]) {
        dist[v_id] = nd;
        parent[v_id] = u_id;
        pq.emplace(nd, v_id);
      }
    }
  }

  // Check whether a known solid wall blocks the line strictly between `from`
  // and `goal` (stopping 0.9 m before `goal` so clicks right on a wall edge are
  // not falsely treated as blocked from the adjacent corridor).
  const auto wallBlockedToGoal = [&](const Eigen::Vector3d& from) -> bool {
    if (!check_map) return false;
    const Eigen::Vector3d target_pt =
        (!aerial && !goal_z_observed)
            ? Eigen::Vector3d(goal.x(), goal.y(), from.z())
            : goal;
    if (!aerial && std::abs(target_pt.z() - from.z()) > 1.5) return true;
    const Eigen::Vector3d delta = target_pt - from;
    const double len = delta.norm();
    if (len <= 1.3) return false;
    const Eigen::Vector3d dir = delta / len;
    const Eigen::Vector3d p0 = from + 0.4 * dir + robot_params_.center_offset;
    const Eigen::Vector3d p1 = target_pt - 0.9 * dir + robot_params_.center_offset;
    if ((p1 - p0).dot(dir) <= 0.05) return false;
    const double res = std::max(0.1, map_->getResolution());
    const Eigen::Vector3d ray_box(res, res, std::max(res, 0.6 * body.z()));
    if (map_->getPathStatus(p0, p1, ray_box, /*stop_at_unknown=*/false) ==
        mgg::VoxelStatus::kOccupied) {
      return true;
    }
    // For ground unobserved-z 2D clicks, a vertex strictly above the robot's
    // current floor (z > current_pos.z + 1.0) casting a horizontal ray through
    // unmapped air above a lower chamber is NOT proven unblocked.
    if (!aerial && !goal_z_observed && from.z() > current_pos.z() + 1.0 &&
        map_->getPathStatus(p0, p1, ray_box, /*stop_at_unknown=*/true) !=
            mgg::VoxelStatus::kFree) {
      return true;
    }
    return false;
  };
  // Whether a node borders open unknown space (not walled in on all sides).
  const auto isFrontierNode = [&](const Eigen::Vector3d& pos) -> bool {
    if (!check_map) return false;
    const double res = std::max(0.1, map_->getResolution());
    const Eigen::Vector3d center = pos + robot_params_.center_offset;
    static constexpr double kDirs[8][2] = {
        {1, 0}, {-1, 0}, {0, 1}, {0, -1},
        {0.7071, 0.7071}, {0.7071, -0.7071},
        {-0.7071, 0.7071}, {-0.7071, -0.7071}};
    for (const auto& d : kDirs) {
      bool hit_wall = false;
      for (double r = 0.6; r <= 2.4 + 1e-6; r += std::max(0.4, 2.0 * res)) {
        const Eigen::Vector3d p(center.x() + r * d[0], center.y() + r * d[1],
                                center.z());
        const auto st = map_->getVoxelStatus(p);
        if (st == mgg::VoxelStatus::kOccupied) {
          hit_wall = true;
          break;
        }
        if (st == mgg::VoxelStatus::kUnknown) return true;
      }
      if (hit_wall) continue;
    }
    if (aerial) {
      for (const double dz_dir : {1.0, -1.0}) {
        for (double r = 0.6; r <= 2.4 + 1e-6; r += std::max(0.4, 2.0 * res)) {
          const Eigen::Vector3d p(center.x(), center.y(), center.z() + r * dz_dir);
          const auto st = map_->getVoxelStatus(p);
          if (st == mgg::VoxelStatus::kOccupied) break;
          if (st == mgg::VoxelStatus::kUnknown) return true;
        }
      }
    }
    return false;
  };

  std::vector<std::tuple<double, double, int>> reachable;
  reachable.reserve(n);
  for (std::size_t id = 0; id < n; ++id) {
    if (!std::isfinite(dist[id])) continue;
    reachable.emplace_back(metric(nodes[id].pos, goal, true), dist[id],
                           static_cast<int>(id));
  }
  std::sort(reachable.begin(), reachable.end());

  int best_id = start_id;
  double best_goal_dist = metric(nodes[start_id].pos, goal, true);
  int best_tier = 3;  // 1=unblocked to goal, 2=frontier detour, 3=euclidean fallback
  // Tier 1: closest reachable vertex with no known wall strictly between it and
  // goal. For ground unobserved-z 2D clicks, wallBlockedToGoal already rejects
  // higher-floor vertices (z > current_pos.z + 1.0) shooting through unknown
  // air over lower walls, while same-floor, lower-floor, and 3D aerial detours
  // remain unrestricted.
  for (const auto& [gd, gdist, id] : reachable) {
    if (!wallBlockedToGoal(nodes[id].pos)) {
      best_id = id;
      best_goal_dist = gd;
      best_tier = 1;
      break;
    }
  }
  // Tier 2: when all reachable vertices have a wall between them and the goal
  // (e.g. unknown target beyond a wall), route to the best open frontier vertex
  // while blocking climb-back to higher floors for ground unobserved-z clicks.
  if (best_tier > 1 && check_map) {
    double best_frontier_score = std::numeric_limits<double>::infinity();
    for (const auto& [gd, gdist, id] : reachable) {
      const double dz_above = nodes[id].pos.z() - current_pos.z();
      if (!aerial && !goal_z_observed && dz_above > 1.2) continue;
      if (!isFrontierNode(nodes[id].pos)) continue;
      double score = gd + 0.35 * gdist;
      if (!aerial && dz_above > 0.8) score += 5.0 * dz_above;
      if (score < best_frontier_score) {
        best_frontier_score = score;
        best_id = id;
        best_goal_dist = gd;
        best_tier = 2;
      }
    }
  }
  // Tier 3: fallback to nearest reachable Euclidean vertex (preferring vertices
  // at or below current_pos.z + 1.2 for ground unobserved-z clicks so a rover
  // descending ramps never climbs back to an unrelated upper-floor dead end).
  if (best_tier > 2 && !reachable.empty()) {
    bool found_same_or_lower = false;
    if (!aerial && !goal_z_observed) {
      for (const auto& [gd, gdist, id] : reachable) {
        if (nodes[id].pos.z() <= current_pos.z() + 1.2) {
          best_goal_dist = gd;
          best_id = id;
          found_same_or_lower = true;
          break;
        }
      }
    }
    if (!found_same_or_lower) {
      best_goal_dist = std::get<0>(reachable.front());
      best_id = std::get<2>(reachable.front());
    }
  }

  const Eigen::Vector3d effective_goal =
      (!aerial && !goal_z_observed)
          ? Eigen::Vector3d(goal.x(), goal.y(), nodes[best_id].pos.z())
          : goal;
  const double direct_dist = metric(current_pos, goal, true);
  const bool direct_blocked = wallBlockedToGoal(current_pos);
  // Prevent 180-deg same-corridor boomerang hops (e.g. a fast drone grazing a
  // corridor wall hopping backwards to an earlier vertex in the same corridor
  // only to fly right back past current_pos toward effective_goal).
  bool same_corridor_boomerang = false;
  if (best_id != start_id && direct_dist + 0.5 < best_goal_dist &&
      dist[best_id] <= metric(current_pos, nodes[best_id].pos) + 4.0) {
    const Eigen::Vector3d a = nodes[best_id].pos;
    const Eigen::Vector3d ab = aerial
        ? (effective_goal - a)
        : Eigen::Vector3d(effective_goal.x() - a.x(), effective_goal.y() - a.y(), 0.0);
    const Eigen::Vector3d ap = aerial
        ? (current_pos - a)
        : Eigen::Vector3d(current_pos.x() - a.x(), current_pos.y() - a.y(), 0.0);
    const double len2 = ab.squaredNorm();
    if (len2 > 1e-6) {
      const double alpha = ap.dot(ab) / len2;
      const double perp = (ap - std::clamp(alpha, 0.0, 1.0) * ab).norm();
      if (alpha > 0.0 && alpha < 1.0 && perp <= 2.5) {
        same_corridor_boomerang = true;
      }
    }
  }
  if ((best_id == start_id || same_corridor_boomerang ||
       (!direct_blocked && direct_dist <= best_goal_dist + 0.5)) &&
      no_go_.pathAdmissible({current_pos, effective_goal})) {
    route.push_back(toPoint(current_pos));
    route.push_back(toPoint(effective_goal));
    reason = "direct topological guidance";
    return true;
  }

  std::vector<Eigen::Vector3d> pts;
  for (int cur = best_id; cur >= 0; cur = parent[cur]) {
    pts.push_back(nodes[cur].pos);
    if (cur == start_id) break;
  }
  std::reverse(pts.begin(), pts.end());

  // Trim start/end overshoot when current_pos or goal projects onto the first
  // or last graph segment, identically in 2D (ground) and 3D (drone).
  const auto projectsOnto = [aerial](const Eigen::Vector3d& p,
                                     const Eigen::Vector3d& a,
                                     const Eigen::Vector3d& b,
                                     double& alpha, double& perp_dist) -> bool {
    const Eigen::Vector3d ab = aerial ? (b - a) : Eigen::Vector3d(b.x() - a.x(), b.y() - a.y(), 0.0);
    const Eigen::Vector3d ap = aerial ? (p - a) : Eigen::Vector3d(p.x() - a.x(), p.y() - a.y(), 0.0);
    const double len2 = ab.squaredNorm();
    if (len2 < 1e-9) return false;
    alpha = ap.dot(ab) / len2;
    perp_dist = (ap - std::clamp(alpha, 0.0, 1.0) * ab).norm();
    return true;
  };
  while (pts.size() >= 2) {
    double alpha = 0.0, perp = 0.0;
    if (projectsOnto(current_pos, pts[0], pts[1], alpha, perp) &&
        alpha > 0.0 && alpha <= 1.0 &&
        perp <= metric(current_pos, pts[0]) + 1e-6 &&
        (!check_zones || no_go_.pathAdmissible({current_pos, pts[1]}))) {
      pts.erase(pts.begin());
    } else {
      break;
    }
  }
  while (pts.size() >= 2) {
    double alpha = 0.0, perp = 0.0;
    const auto& a = pts[pts.size() - 2];
    const auto& b = pts.back();
    if (projectsOnto(effective_goal, a, b, alpha, perp) &&
        alpha >= 0.0 && alpha < 1.0 &&
        perp <= metric(effective_goal, b) + 1e-6 &&
        (!check_zones || no_go_.pathAdmissible({a, effective_goal}))) {
      pts.pop_back();
    } else {
      break;
    }
  }

  std::vector<Eigen::Vector3d> final_pts;
  final_pts.reserve(pts.size() + 2);
  if (pts.empty() || (pts.front() - current_pos).norm() > 0.25)
    final_pts.push_back(current_pos);
  for (const auto& p : pts) {
    if (final_pts.empty() || (p - final_pts.back()).norm() > 0.05)
      final_pts.push_back(p);
  }
  if (final_pts.empty() || (effective_goal - final_pts.back()).norm() > 0.05) {
    if (!check_zones || no_go_.pathAdmissible({final_pts.back(), effective_goal})) {
      final_pts.push_back(effective_goal);
    } else if (final_pts.size() < 2) {
      reason = "the route enters a no-go zone";
      return false;
    }
  }
  if (final_pts.empty()) {
    reason = "no topological guidance route";
    return false;
  }
  for (const auto& p : final_pts) route.push_back(toPoint(p));
  reason = aerial ? "fast 3D topological graph guidance"
                  : "fast topological graph guidance";
  return true;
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
          const Eigen::Vector3d goal_vec(goal.point.x, goal.point.y, goal.point.z);
          const Eigen::Vector3d here_vec = current_state_.head<3>();
          const bool aerial = robot_params_.type == mgg::RobotType::kAerialRobot;
          const bool map_ok = map_ && map_->getStatus();
          bool goal_z_seen = aerial;
          if (!aerial && map_ok) {
            const double res = std::max(0.1, map_->getResolution());
            for (double dz = -1.5; dz <= 1.5 + 1e-6; dz += res) {
              if (map_->getVoxelStatus(
                      Eigen::Vector3d(goal_vec.x(), goal_vec.y(), goal_vec.z() + dz)) !=
                  mgg::VoxelStatus::kUnknown) {
                goal_z_seen = true;
                break;
              }
            }
          }
          const auto goalMetric = [aerial, goal_z_seen](const Eigen::Vector3d& a,
                                                        const Eigen::Vector3d& b) -> double {
            if (aerial) return (a - b).norm();
            const double xy = (a.head<2>() - b.head<2>()).norm();
            if (!goal_z_seen) return xy;
            const double dz = std::abs(a.z() - b.z());
            return dz > 1.5 ? xy + 10.0 * dz : xy;
          };
          const auto routeAnchor = [&](const std::vector<geometry_msgs::msg::Point>& r)
              -> Eigen::Vector3d {
            if (r.size() < 2) return here_vec;
            const auto& last = r.back();
            const Eigen::Vector3d last_v(last.x, last.y, last.z);
            const bool ends_at_goal = goalMetric(last_v, goal_vec) <= 0.25;
            if (!ends_at_goal) return last_v;
            const auto& prev = r[r.size() - 2];
            const Eigen::Vector3d prev_v(prev.x, prev.y, prev.z);
            if (r.size() == 2 && (prev_v - here_vec).norm() <= 0.5)
              return here_vec;
            return prev_v;
          };
          const auto anchorGap = [&](const std::vector<geometry_msgs::msg::Point>& r) -> double {
            return goalMetric(routeAnchor(r), goal_vec);
          };
          const auto anchorWallBlocked = [&](const Eigen::Vector3d& anchor) -> bool {
            if (!map_ok) return false;
            const Eigen::Vector3d target_pt =
                (!aerial && !goal_z_seen)
                    ? Eigen::Vector3d(goal_vec.x(), goal_vec.y(), anchor.z())
                    : goal_vec;
            if (!aerial && std::abs(target_pt.z() - anchor.z()) > 1.5) return true;
            const Eigen::Vector3d delta = target_pt - anchor;
            const double len = delta.norm();
            if (len <= 1.3) return false;
            const Eigen::Vector3d dir = delta / len;
            const Eigen::Vector3d p0 = anchor + 0.4 * dir + robot_params_.center_offset;
            const Eigen::Vector3d p1 = target_pt - 0.9 * dir + robot_params_.center_offset;
            if ((p1 - p0).dot(dir) <= 0.05) return false;
            const double res = std::max(0.1, map_->getResolution());
            const Eigen::Vector3d ray_box(
                res, res, std::max(res, 0.6 * robot_params_.getPlanningSize().z()));
            return map_->getPathStatus(p0, p1, ray_box, false) ==
                   mgg::VoxelStatus::kOccupied;
          };
          std::vector<geometry_msgs::msg::Point> cov_route;
          std::string cov_reason;
          bool have_cov = false;
          if (coverage_) {
            const bool cov_ok = droneExplorationV2()
                ? droneFlownRoute(goal_vec, cov_route)
                : (coverageTrailRoute(goal_vec, cov_route) ||
                   coverageObjectiveRoute(goal_vec, cov_route, false));
            if (cov_ok && !cov_route.empty()) {
              std::vector<Eigen::Vector3d> pts{here_vec};
              for (const auto& p : cov_route) pts.emplace_back(p.x, p.y, p.z);
              if (no_go_.pathAdmissible(pts)) {
                cov_reason = droneExplorationV2()
                    ? "the drone's flown trail; local planner owns the motion"
                    : "anchored skeleton guidance; local planner owns the motion";
                have_cov = true;
              } else {
                cov_route.clear();
              }
            }
          }
          std::vector<geometry_msgs::msg::Point> fast_route;
          std::string fast_reason;
          const bool have_fast =
              fastTopologicalGuidanceRoute(goal_vec, fast_route, fast_reason) &&
              !fast_route.empty();
          if (have_cov && have_fast) {
            const Eigen::Vector3d cov_anchor = routeAnchor(cov_route);
            const Eigen::Vector3d fast_anchor = routeAnchor(fast_route);
            const bool cov_blocked = anchorWallBlocked(cov_anchor);
            const bool fast_blocked = anchorWallBlocked(fast_anchor);
            const double cov_gap = anchorGap(cov_route);
            const double fast_gap = anchorGap(fast_route);
            const auto routeLen = [&](const std::vector<geometry_msgs::msg::Point>& r) {
              double total = 0.0;
              Eigen::Vector3d prev = here_vec;
              for (const auto& pt : r) {
                const Eigen::Vector3d cur(pt.x, pt.y, pt.z);
                total += goalMetric(prev, cur);
                prev = cur;
              }
              return total;
            };
            const double cov_len = routeLen(cov_route);
            const double fast_len = routeLen(fast_route);
            const bool cross_floor_illusion =
                !aerial && !goal_z_seen &&
                fast_anchor.z() > here_vec.z() + 1.0 &&
                fast_gap > cov_gap + 2.0;
            const bool fast_meaningfully_shorter =
                !cross_floor_illusion &&
                cov_blocked == fast_blocked &&
                fast_gap <= cov_gap + 1.0 &&
                fast_len + 2.0 < 0.85 * cov_len;
            if ((cov_blocked && !fast_blocked && !cross_floor_illusion) ||
                (cov_blocked == fast_blocked && fast_gap + 1.0 < cov_gap) ||
                fast_meaningfully_shorter ||
                (cov_blocked && fast_blocked && !cross_floor_illusion &&
                 fast_gap <= cov_gap + 8.0 &&
                 (fast_anchor - cov_anchor).head<2>().norm() > 1.5 &&
                 (fast_anchor - here_vec).head<2>().norm() > 1.0)) {
              route = std::move(fast_route);
              reason = fast_reason;
            } else {
              route = std::move(cov_route);
              reason = cov_reason;
            }
          } else if (have_cov) {
            route = std::move(cov_route);
            reason = cov_reason;
          } else if (have_fast) {
            route = std::move(fast_route);
            reason = fast_reason;
          } else {
            route.clear();
            reason = fast_reason;
          }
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
