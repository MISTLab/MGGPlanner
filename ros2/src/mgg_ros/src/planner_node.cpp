#include "mgg_core/planning_cancellation.h"
#include "mgg_ros/planner_node.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <limits>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <random>
#include <regex>
#include <unordered_set>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <tf2/exceptions.hpp>

#include "mgg_core/local_route.h"
#include "mgg_core/log.h"
#include "mgg_core/path_turns.h"
#include "mgg_core/trajectory.h"
#include "mgg_ros/conversions.h"
#include "mgg_ros/aerial_home_leg.h"
#include "mgg_ros/fleet_conversions.h"
#include "mgg_ros/param_loader.h"

namespace mgg_ros {

namespace {

// rrg.cpp:5206 and 5252: how far the robot travels between joining the global
// graph, and rrg.cpp:5270: between recorded states with event E1.
constexpr double kOdoUpdateMinLength = 0.5;
constexpr double kMinLength = 1.0;
// rrg.cpp:5285: the roadmap within this of a recorded state is visited.
constexpr double kUpdateRadius = 3.0;
// rrg.cpp:5651: the current state links blind to a global vertex this close.
constexpr double kLinkRadius = 1.5;
// A goal only stands for a vertex it practically coincides with; any farther
// and it gets its own vertex with checked edges.
constexpr double kGoalLinkRadius = 0.1;
/// A cluster set aside from the tour (setTourClusterAside) returns once the
/// robot is this far from where it was set aside.
constexpr double kTourSetAsideMoveM = 2.0;
/// It returns too once its gain has risen by more than this fraction of
/// its scored gain when set aside, and by more than tour.min_cluster_gain:
/// new evidence about the cluster itself.
constexpr double kTourSetAsideGainRise = 0.25;
/// A robot that has moved less than this from its first odometry, and whose
/// keyframes all lie within this of its home keyframe, has not left its
/// start (PlannerNode::standingStart).
constexpr double kStandingStartMoveM = 0.5;
/// seedGlobalGraph creates the global graph's root, home, as vertex 0.
constexpr int kHomeVertexId = 0;
/// The flight_state SwarmDeck's adapter publishes for a drone on the ground
/// (PlannerNode::home_seeded_landed_).
constexpr const char* kFlightStateLanded = "landed";

bool sameRoadmapSnapshot(const mgg::GraphExchange& a, const mgg::GraphExchange& b) {
  if (a.vertices.size() != b.vertices.size() || a.edges.size() != b.edges.size()) return false;
  for (std::size_t i = 0; i < a.vertices.size(); ++i) {
    const auto& x = a.vertices[i];
    const auto& y = b.vertices[i];
    if (x.id != y.id || x.robot_id != y.robot_id || x.state != y.state ||
        x.num_unknown_voxels != y.num_unknown_voxels ||
        x.num_free_voxels != y.num_free_voxels ||
        x.num_occupied_voxels != y.num_occupied_voxels ||
        x.is_frontier != y.is_frontier || x.visited != y.visited) return false;
  }
  for (std::size_t i = 0; i < a.edges.size(); ++i) {
    const auto& x = a.edges[i];
    const auto& y = b.edges[i];
    if (x.source_id != y.source_id || x.target_id != y.target_id || x.weight != y.weight)
      return false;
  }
  return true;
}

/// The in-service vertices of `graph` a route from home reaches: Dijkstra
/// over its edges, those a no-go zone blocks left out and other robots'
/// vertices passed through, as routeOverGlobalGraph searches (the caller
/// respects the no-go zones). Home itself is always in it when the
/// graph has one.
std::unordered_set<int> reachedFromHome(mgg::GraphManager& graph) {
  std::unordered_set<int> reached;
  if (graph.vertices_map_.count(kHomeVertexId) == 0) return reached;
  reached.insert(kHomeVertexId);
  mgg::ShortestPathsReport report;
  if (graph.getNumVertices() < 2 ||
      !graph.findShortestPaths(kHomeVertexId, report) || !report.status) {
    return reached;
  }
  for (const auto& entry : graph.vertices_map_) {
    if (entry.second != nullptr && graph.inService(*entry.second) &&
        std::isfinite(mgg::reachedDistance(report, entry.first))) {
      reached.insert(entry.first);
    }
  }
  return reached;
}

/// Why a keyframe rebuild must not replace `current` with `rebuilt`, or
/// empty when it may. In the drone smoke test (drone scout Task 17, C) a
/// rebuild swapped a graph whose home Return Home reached for one of three
/// parts with home alone in one, and Return Home failed from then on. So
/// when a route from home reaches another of this robot's vertices in
/// `current` (reachedFromHome), a route from home in `rebuilt` must reach
/// `linked` (what the rebuild was for; without it, any other vertex), and
/// every such place: the rebuilt vertex nearest it, within
/// `match_radius`, where there is one.
std::string rebuildLosesHome(mgg::GraphManager& current,
                             mgg::GraphManager& rebuilt,
                             const mgg::Vertex* linked, int robot_id,
                             double match_radius) {
  std::vector<const mgg::Vertex*> places;
  for (const int id : reachedFromHome(current)) {
    const mgg::Vertex* vertex = current.vertices_map_.at(id);
    if (id != kHomeVertexId && vertex->robot_id == robot_id) {
      places.push_back(vertex);
    }
  }
  if (places.empty()) return "";
  const std::unordered_set<int> reached = reachedFromHome(rebuilt);
  if (reached.empty()) return "has no home";
  if (linked != nullptr) {
    if (reached.count(linked->id) == 0) {
      return "would not reach home from where it links";
    }
  } else if (reached.size() < 2) {
    return "would cut home off";
  }
  for (const mgg::Vertex* place : places) {
    mgg::StateVec state = place->state;
    mgg::Vertex* nearest = nullptr;
    if (rebuilt.getNearestVertexInRange(&state, match_radius, &nearest) &&
        nearest != nullptr && reached.count(nearest->id) == 0) {
      return "would cut off places the current graph connects to home";
    }
  }
  return "";
}

/// Restore temporary planner state on every exit, including interruption.
template <typename T>
struct RestoreScope {
  explicit RestoreScope(T& value) : value_(value), previous_(value) {}
  ~RestoreScope() { value_ = previous_; }
  RestoreScope(const RestoreScope&) = delete;
  RestoreScope& operator=(const RestoreScope&) = delete;
  T& value_;
  T previous_;
};

struct RequestActivity {
  std::atomic<bool>& active;
  explicit RequestActivity(std::atomic<bool>& flag) : active(flag) { active = true; }
  ~RequestActivity() { active = false; }
};

/// Sets a flag for a scope and restores it after.
struct FlagScope {
  explicit FlagScope(bool& flag) : flag_(flag), previous_(flag) { flag_ = true; }
  ~FlagScope() { flag_ = previous_; }
  FlagScope(const FlagScope&) = delete;
  FlagScope& operator=(const FlagScope&) = delete;
  bool& flag_;
  bool previous_;
};

/// Sets a request's lattice deadline `budget_s` from now, 0 none, and
/// restores the one before it.
struct DeadlineScope {
  DeadlineScope(std::optional<std::chrono::steady_clock::time_point>& deadline,
                double budget_s)
      : deadline_(deadline), previous_(deadline),
        outer_(mgg::planning_cancelled), started_(std::chrono::steady_clock::now()),
        cancellation_([this] {
          if (outer_ && (*outer_)()) { cancelled_ = true; return true; }
          exhausted_ = !certified_result_ && deadline_ &&
                       std::chrono::steady_clock::now() >= *deadline_;
          return exhausted_;
        }) {
    if (budget_s > 0.0 && !deadline_) {
      deadline_ = std::chrono::steady_clock::now() +
                  std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                      std::chrono::duration<double>(budget_s));
    }
  }
  ~DeadlineScope() { deadline_ = previous_; }
  DeadlineScope(const DeadlineScope&) = delete;
  DeadlineScope& operator=(const DeadlineScope&) = delete;
  std::optional<std::chrono::steady_clock::time_point>& deadline_;
  std::optional<std::chrono::steady_clock::time_point> previous_;
  const std::function<bool()>* outer_;
  std::chrono::steady_clock::time_point started_;
  bool exhausted_ = false;
  bool cancelled_ = false;
  bool certified_result_ = false;
  // A global fallback gets the long-route budget from the original start,
  // never a fresh five seconds. An enclosing deadline is still authoritative.
  void useBudget(double seconds) {
    if (previous_) return;
    deadline_.reset();
    if (seconds > 0.0) {
      deadline_ = started_ + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
          std::chrono::duration<double>(seconds));
    }
  }
  // Only after full certification: no more geometry work, just serialize and
  // fence the result. The outer cancellation/authority predicate stays active.
  void finishCertifiedResult() { certified_result_ = true; }
  mgg::PlanningCancellationScope cancellation_;
  std::string reason() const {
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - started_).count();
    return std::string(cancelled_ ? "cancelled" : "planning budget exceeded") +
           " after " + std::to_string(ms) + " ms";
  }
};

// Inner searches must yield with time left to validate/publish best-so-far.
// Reserve a fifth of remaining request time (at most 50 ms).
std::chrono::steady_clock::time_point innerDeadline(
    const std::optional<std::chrono::steady_clock::time_point>& request,
    double budget_s) {
  const auto now = std::chrono::steady_clock::now();
  auto deadline = now + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
      std::chrono::duration<double>(std::max(0.0, budget_s)));
  if (request) {
    const auto remaining = std::max(*request - now, std::chrono::steady_clock::duration::zero());
    const auto reserve = std::min(remaining / 5,
        std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::milliseconds(50)));
    deadline = std::min(deadline, *request - reserve);
  }
  return deadline;
}

double secondsSince(const std::chrono::steady_clock::time_point& then) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - then)
      .count();
}

}  // namespace

PlannerNode::PlannerNode(const rclcpp::NodeOptions& options)
    : rclcpp::Node("mggplanner_node", options) {
  // Route mgg_core's warnings into the ROS log. The core deliberately does not
  // depend on rclcpp, so it emits through a sink instead.
  mgg::setLogSink([this](mgg::LogLevel level, const std::string& message) {
    switch (level) {
      case mgg::LogLevel::kError:
        RCLCPP_ERROR(get_logger(), "%s", message.c_str());
        break;
      case mgg::LogLevel::kWarn:
        RCLCPP_WARN(get_logger(), "%s", message.c_str());
        break;
      default:
        RCLCPP_INFO(get_logger(), "%s", message.c_str());
        break;
    }
  });

  planner_config_state_.incarnation = static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::system_clock::now().time_since_epoch()).count());
  RCLCPP_INFO(get_logger(), "planner configuration incarnation: %llu (wall-clock ns)",
              static_cast<unsigned long long>(planner_config_state_.incarnation));

  loadParameters();

  // Persistent MOLA products are placed in the planning frame by snapshot heartbeats.
  const double map_resolution = declareOrGet<double>(this, "map.resolution", 0.2);
  map_backend_ = declareOrGet<std::string>(this, "map.backend", map_backend_);
  if (map_backend_ == "mola_snapshot") {
    mgg::MolaMapConfig map_cfg;
    map_cfg.resolution = map_resolution;
    map_cfg.peer_root = declareOrGet<std::string>(this, "map.mola.peer_root", "");
    map_cfg.snapshot_ttl_sec = std::clamp(
        declareOrGet<double>(this, "map.mola.snapshot_ttl_sec", 3.0), 0.1, 60.0);
    map_cfg.max_snapshot_bytes = static_cast<std::size_t>(std::clamp(
        declareOrGet<std::int64_t>(this, "map.mola.max_snapshot_bytes", 67108864),
        std::int64_t{1024}, std::int64_t{64 * 1024 * 1024}));
    map_cfg.max_index_bytes = static_cast<std::size_t>(std::clamp(
        declareOrGet<std::int64_t>(this, "map.mola.max_index_bytes", 4194304),
        std::int64_t{1024}, std::int64_t{4 * 1024 * 1024}));
    map_cfg.max_grid_bytes = static_cast<std::size_t>(std::clamp(
        declareOrGet<std::int64_t>(this, "map.mola.max_grid_bytes", 268435456),
        std::int64_t{1024}, std::int64_t{256 * 1024 * 1024}));
    map_cfg.max_voxels = static_cast<std::size_t>(std::clamp(
        declareOrGet<std::int64_t>(this, "map.mola.max_voxels", 4000000),
        std::int64_t{1}, std::int64_t{4000000}));
    map_cfg.max_load_time = std::chrono::milliseconds(std::clamp(
        declareOrGet<std::int64_t>(this, "map.mola.max_load_ms", 2000),
        std::int64_t{1}, std::int64_t{10000}));
    // Map freshness, one line per grid installed (run-9 measurement):
    // steady-clock time from the authority heartbeat to installation, and
    // the node clock (sim time in simulation) less the product's newest
    // keyframe stamp. Captures no `this`: it runs on the map's worker.
    // The robot is the namespace's first segment (/robot_1/mgg), else the
    // node's name.
    std::string robot = get_namespace();
    const std::size_t first = robot.find_first_not_of('/');
    robot = first == std::string::npos ? "" : robot.substr(first);
    robot = robot.substr(0, robot.find('/'));
    if (robot.empty()) robot = get_name();
    map_cfg.on_install = [logger = get_logger(), clock = get_clock(),
                          robot](const mgg::MolaInstallation& installed) {
      char source_age[32] = "null";
      if (installed.source_stamp_ns > 0) {
        std::snprintf(source_age, sizeof(source_age), "%.3f",
                      clock->now().seconds() -
                          static_cast<double>(installed.source_stamp_ns) * 1e-9);
      }
      RCLCPP_INFO(logger,
                  "mapping_age {\"robot_id\":\"%s\",\"authority_to_mgg_age_s\":%.3f,"
                  "\"source_to_mgg_age_s\":%s}",
                  robot.c_str(), installed.authority_to_install_s, source_age);
    };
    auto backend = std::make_unique<mgg::MolaMap>(map_cfg);
    mola_map_ = backend.get();
    // A drone's box is the square its footprint circumscribes: held along
    // the map's grid and swept exactly (lane drone-door).
    mola_map_->setGridAlignedBody(robot_params_.type ==
                                  mgg::RobotType::kAerialRobot);
    map_ = std::move(backend);
    RCLCPP_INFO(get_logger(),
                "map backend '%s': source '%s', resolution %.3f m, TTL %.1f s",
                map_backend_.c_str(), map_cfg.peer_root.c_str(),
                map_cfg.resolution, map_cfg.snapshot_ttl_sec);
  } else {
    throw std::invalid_argument(
        "map.backend must be mola_snapshot");
  }
  ground_ = std::make_unique<mgg::GroundProjection>(*map_, planning_params_);
  local_graph_ = std::make_shared<mgg::GraphManager>();
  global_graph_ = std::make_shared<mgg::GraphManager>();
  global_graph_->setEdgeBlocked(
      [this](const mgg::Vertex& a, const mgg::Vertex& b) {
        return globalEdgeBlocked(a, b);
      });
  local_graph_->setRobotId(static_cast<int>(planning_params_.robot_id));
  global_graph_->setRobotId(static_cast<int>(planning_params_.robot_id));
  // The global graph expansion (rrg.cpp:80 to 82) samples in the local box
  // the lattice is built in, seeded as upstream's sampler was
  // (random_sampler.cpp:242).
  random_sampler_.setBound(grid_params_.min_val, grid_params_.max_val);
  random_sampler_.reset(std::random_device{}());

  aerial_peer_robot_ids_ = declareOrGet<std::vector<std::int64_t>>(
      this, "aerial_peer_robot_ids", std::vector<std::int64_t>{});
  std::string aerial_ids;
  for (const auto id : aerial_peer_robot_ids_) {
    if (id < 0 || id > std::numeric_limits<int>::max()) {
      throw std::invalid_argument("aerial_peer_robot_ids must be non-negative int32 robot IDs");
    }
    if (!aerial_ids.empty()) aerial_ids += ", ";
    aerial_ids += std::to_string(id);
  }
  RCLCPP_INFO(get_logger(), "aerial_peer_robot_ids: [%s]; ground receivers exclude these frontier owners",
              aerial_ids.c_str());

  // Inter-robot transforms. `static` reads fixed ones from
  // neighbour_offsets (bring-up with known spawn poses); `topic` takes live
  // estimates on neighbour_transforms, each T_ours_theirs from our planning
  // frame to a neighbour's, and holds them for neighbour_transform_ttl_sec.
  poses_ = std::make_unique<mgg::StaticPoseSource>();
  neighbour_pose_source_ = declareOrGet<std::string>(
      this, "neighbour_pose_source", neighbour_pose_source_);
  if (neighbour_pose_source_ != "static" && neighbour_pose_source_ != "topic") {
    throw std::invalid_argument("neighbour_pose_source must be static or topic");
  }
  neighbour_transform_ttl_s_ = std::max(
      0.1, declareOrGet<double>(this, "neighbour_transform_ttl_sec",
                                neighbour_transform_ttl_s_));
  const auto offsets = declareOrGet<std::vector<double>>(
      this, "neighbour_offsets", std::vector<double>{});
  if (offsets.size() % 4 != 0) {
    RCLCPP_ERROR(get_logger(),
                 "neighbour_offsets must be groups of 4 (robot_id, dx, dy, dz)"
                 "; got %zu values", offsets.size());
  } else {
    for (size_t i = 0; i + 3 < offsets.size(); i += 4) {
      poses_->setOffset(static_cast<int>(offsets[i]), offsets[i + 1],
                        offsets[i + 2], offsets[i + 3]);
      RCLCPP_INFO(get_logger(), "neighbour %d at (%.2f, %.2f, %.2f)",
                  static_cast<int>(offsets[i]), offsets[i + 1], offsets[i + 2],
                  offsets[i + 3]);
    }
  }

  tf_buffer_ = std::make_unique<tf2_ros::Buffer>(get_clock());
  tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);

  callback_group_ =
      create_callback_group(rclcpp::CallbackGroupType::Reentrant);
  input_callback_group_ =
      create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive, false);
  rclcpp::SubscriptionOptions input_opts;
  input_opts.callback_group = input_callback_group_;
  planning_status_pub_ = create_publisher<std_msgs::msg::String>(
      "planning_status", rclcpp::QoS(1).transient_local());
  setAcquiringObservations(true);
  planning_status_timer_ = create_wall_timer(std::chrono::milliseconds(250),
      [this]() { publishPlanningStatus(); }, input_callback_group_);
  input_timer_ = create_wall_timer(std::chrono::milliseconds(20), [this]() {
    std::unique_lock<std::recursive_mutex> lock(planner_mutex_, std::try_to_lock);
    if (lock.owns_lock()) {
      applyPendingCancel();
      applyLatestOdometry();
      if (robot_params_.type == mgg::RobotType::kAerialRobot) refreshScoutingExclusions();
    }
  }, callback_group_);
  rclcpp::SubscriptionOptions sub_opts;
  sub_opts.callback_group = callback_group_;

  odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(
      "odometry", rclcpp::QoS(10),
      [this](nav_msgs::msg::Odometry::ConstSharedPtr m) { onOdometry(m); },
      input_opts);

  if (mola_map_ != nullptr) {
    snapshot_callback_group_ = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive, false);
    rclcpp::SubscriptionOptions snapshot_opts;
    snapshot_opts.callback_group = snapshot_callback_group_;
    mapping_snapshot_sub_ = create_subscription<mgg_msgs::msg::MappingSnapshot>(
        "mapping_snapshot", rclcpp::QoS(1).transient_local(),
        [this](mgg_msgs::msg::MappingSnapshot::ConstSharedPtr m) {
          onMappingSnapshot(m);
        },
        snapshot_opts);
  }

  neighbour_sub_ = create_subscription<mgg_msgs::msg::Graph>(
      "neighbour_graph_in", rclcpp::QoS(10),
      [this](mgg_msgs::msg::Graph::ConstSharedPtr m) { onNeighbourGraph(m); },
      sub_opts);
  if (neighbour_pose_source_ == "topic") {
    neighbour_transforms_sub_ = create_subscription<tf2_msgs::msg::TFMessage>(
        "neighbour_transforms", rclcpp::QoS(10),
        [this](tf2_msgs::msg::TFMessage::ConstSharedPtr m) {
          onNeighbourTransforms(m);
        },
        sub_opts);
  }

  // Fleet coordination: frontiers a peer has reserved are skipped by the
  // selectors (the other-robot penalty of rrg.cpp:5804, made exact), and a
  // peer's body is neither an obstacle to map around nor a target.
  reservation_exclusion_radius_m_ = std::max(
      0.0, declareOrGet<double>(this, "reservation_exclusion_radius_m",
                                reservation_exclusion_radius_m_));
  reservation_exclusion_ttl_s_ = std::max(
      0.0, declareOrGet<double>(this, "reservation_exclusion_ttl_s",
                                reservation_exclusion_ttl_s_));
  fleet_coverage_radius_m_ = std::max(
      0.0, declareOrGet<double>(this, "fleet_coverage_radius_m",
                                fleet_coverage_radius_m_));
  fleet_coverage_max_link_checks_ = static_cast<int>(std::clamp<std::int64_t>(
      declareOrGet<std::int64_t>(this, "fleet_coverage_max_link_checks",
                                 fleet_coverage_max_link_checks_),
      0, std::numeric_limits<int>::max()));
  fleet_coverage_max_links_per_frontier_ =
      static_cast<int>(std::clamp<std::int64_t>(
          declareOrGet<std::int64_t>(this,
                                     "fleet_coverage_max_links_per_frontier",
                                     fleet_coverage_max_links_per_frontier_),
          1, std::numeric_limits<int>::max()));
  // A frontier's links are checked in one pass or not at all: a budget
  // smaller than one frontier's would never start one (review r4).
  if (fleet_coverage_max_link_checks_ < fleet_coverage_max_links_per_frontier_) {
    RCLCPP_ERROR(get_logger(),
                 "fleet_coverage_max_link_checks (%d) is below "
                 "fleet_coverage_max_links_per_frontier (%d): raised to %d",
                 fleet_coverage_max_link_checks_,
                 fleet_coverage_max_links_per_frontier_,
                 fleet_coverage_max_links_per_frontier_);
    fleet_coverage_max_link_checks_ = fleet_coverage_max_links_per_frontier_;
    fleet_coverage_link_budget_raised_ = true;
  }
  coordination_exclusions_sub_ =
      create_subscription<geometry_msgs::msg::PoseArray>(
          "coordination_exclusions", rclcpp::QoS(10),
          [this](geometry_msgs::msg::PoseArray::ConstSharedPtr m) {
            onCoordinationExclusions(m);
          },
          sub_opts);
  scouting_exclusion_ttl_s_ = declareOrGet<double>(
      this, "scouting_exclusion_ttl_s", scouting_exclusion_ttl_s_);
  if (!std::isfinite(scouting_exclusion_ttl_s_) || scouting_exclusion_ttl_s_ <= 0.0) {
    throw std::invalid_argument("scouting_exclusion_ttl_s must be finite and positive");
  }
  // Latched: SwarmDeck republishes the whole set on each change and owns
  // the zones' lifetime; a planner started later still gets the last set.
  // Each message replaces the set, so they are handled one at a time, in
  // the order taken, in a group of their own: in the reentrant group an
  // older message could take the planner mutex after a newer one and put
  // an obsolete set back (review r0, I-4).
  no_go_zones_group_ =
      create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
  rclcpp::SubscriptionOptions no_go_opts;
  no_go_opts.callback_group = no_go_zones_group_;
  no_go_zones_sub_ = create_subscription<geometry_msgs::msg::PoseArray>(
      "no_go_zones", rclcpp::QoS(1).transient_local(),
      [this](geometry_msgs::msg::PoseArray::ConstSharedPtr m) {
        onNoGoZones(m);
      },
      no_go_opts);
  // Latched, as the producer publishes it (transient local, re-published
  // at least every second); in the no-go group, so one set replaces
  // another in the order taken.
  scouting_revision_pub_ = create_publisher<std_msgs::msg::UInt64>(
      "scouting_exclusion_revision", rclcpp::QoS(1).transient_local());
  scouting_exclusions_sub_ = create_subscription<geometry_msgs::msg::PoseArray>(
      "scouting_exclusions", rclcpp::QoS(1).transient_local(),
      [this](geometry_msgs::msg::PoseArray::ConstSharedPtr m) {
        onScoutingExclusions(m);
      },
      no_go_opts);
  no_go_discs_sub_ = create_subscription<geometry_msgs::msg::PoseArray>(
      "no_go_discs", rclcpp::QoS(1).transient_local(),
      [this](geometry_msgs::msg::PoseArray::ConstSharedPtr m) {
        onNoGoDiscs(m);
      },
      no_go_opts);
  // Latched: SwarmDeck's adapter publishes the drone's flight state on each
  // change; a planner started later gets the current one. Each state
  // replaces the last, so, as no_go_zones, they are handled one at a time,
  // in the order taken, in a group of their own: in the reentrant group an
  // older "landed" could take the planner mutex after a newer "flying" and
  // lift the home of a drone in the air (Task 17 review r2, P1).
  flight_state_group_ =
      create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
  rclcpp::SubscriptionOptions flight_state_opts;
  flight_state_opts.callback_group = flight_state_group_;
  flight_state_sub_ = create_subscription<std_msgs::msg::String>(
      "flight_state", rclcpp::QoS(1).transient_local(),
      [this](const std_msgs::msg::String::SharedPtr msg) {
        onFlightState(msg);
      },
      flight_state_opts);
  flight_reach_sub_ = create_subscription<std_msgs::msg::Float64>(
      "flight_reach_m", rclcpp::QoS(10),
      [this](const std_msgs::msg::Float64::SharedPtr msg) {
        onFlightReach(msg);
      },
      sub_opts);

  graph_pub_ = create_publisher<mgg_msgs::msg::Graph>("neighbour_graph_out",
                                                      rclcpp::QoS(10));
  marker_pub_ = create_publisher<visualization_msgs::msg::MarkerArray>(
      "graph_markers", rclcpp::QoS(1));
  // Latched: the best path is a latest-value topic, and a follower or RViz
  // started after the planner would otherwise see nothing until the next
  // cycle.
  path_pub_ = create_publisher<nav_msgs::msg::Path>(
      "best_path", rclcpp::QoS(1).transient_local());
  // The tour (tour-exploration design §2), latched as best_path is.
  tour_planner_ = std::make_unique<mgg::TourPlanner>(tour_params_);
  tour_pub_ = create_publisher<nav_msgs::msg::Path>(
      "tour", rclcpp::QoS(1).transient_local());

  // Fleet frontier assignment (tour-exploration design §3). Each robot
  // publishes on tour_bid_out/tour_award_out and reads its peers' on
  // tour_bid_in/tour_award_in; a deployment remaps each pair to one shared
  // topic, as it does neighbour_graph_out/in.
  if (fleet_params_.enabled) {
    fleet_ = std::make_unique<mgg::FleetCoordinator>(
        static_cast<int>(planning_params_.robot_id), fleet_params_,
        tour_params_.commit_margin);
    tour_bid_pub_ = create_publisher<mgg_msgs::msg::TourBid>(
        "tour_bid_out", rclcpp::QoS(10));
    tour_award_pub_ = create_publisher<mgg_msgs::msg::TourAward>(
        "tour_award_out", rclcpp::QoS(10));
    tour_bid_sub_ = create_subscription<mgg_msgs::msg::TourBid>(
        "tour_bid_in", rclcpp::QoS(10),
        [this](mgg_msgs::msg::TourBid::ConstSharedPtr m) { onTourBid(m); },
        sub_opts);
    tour_award_sub_ = create_subscription<mgg_msgs::msg::TourAward>(
        "tour_award_in", rclcpp::QoS(10),
        [this](mgg_msgs::msg::TourAward::ConstSharedPtr m) {
          onTourAward(m);
        },
        sub_opts);
    fleet_timer_ = create_timer(
        std::chrono::duration<double>(kFleetTickPeriodS),
        [this]() {
          // The time is read under the lock, as every fleet entry point
          // reads it: a call or award handled between an earlier reading
          // and the tick would leave the tick's time behind the one the
          // coordinator last saw, which it takes for a clock reset (it
          // forgets the call waiting for this robot's bid).
          const std::lock_guard<std::recursive_mutex> lock(planner_mutex_);
          fleetTick(now().seconds());
        },
        callback_group_);
  }

  global_vertex_spacing_ =
      declareOrGet<double>(this, "global_vertex_spacing", 1.0);
  odometry_stale_s_ = std::max(
      0.1, declareOrGet<double>(this, "odometry_stale_s", odometry_stale_s_));
  reach_distance_ = std::max(
      0.0, declareOrGet<double>(this, "reach_distance", reach_distance_));
  // Upstream's lattice only admits a cell whose whole body volume is known
  // free (rrg.cpp buildGridGraphExapnd, getBoxStatus with stop_at_unknown),
  // on a map that carves free space from every scan. A map that carves it
  // from keyframes only leaves a parked robot's surroundings largely
  // unobserved, so it would never take the first step. This admits a cell
  // whose body volume is partly unobserved; known occupied volume still
  // rejects it, and mapped ground under it and along the edge stays
  // mandatory. Off by default; simulation with a keyframe map turns it on.
  ground_exploration_lattice_budget_s_ = declareOrGet<double>(
      this, "ground_exploration_lattice_budget_s", mgg::kGroundExplorationLatticeBudgetS);
  if (!std::isfinite(ground_exploration_lattice_budget_s_) ||
      ground_exploration_lattice_budget_s_ <= 0)
    throw std::invalid_argument("ground_exploration_lattice_budget_s must be positive");
  allow_unknown_lattice_body_ = declareOrGet<bool>(
      this, "allow_unknown_lattice_body", allow_unknown_lattice_body_);
  // Old simulation configurations retain their explicitly relaxed control.
  // New hardware policy is opt-in and otherwise defaults to strict.
  unknown_body_policy_ = declareOrGet<std::string>(this, "unknown_body_policy",
      allow_unknown_lattice_body_ ? "legacy_relaxed" : "strict");
  unknown_body_sensor_ = declareOrGet<std::string>(this, "unknown_body_sensor", "VLP16");
  if (unknown_body_policy_ != "strict" && unknown_body_policy_ != "above_sensor_fov" &&
      unknown_body_policy_ != "legacy_relaxed")
    throw std::invalid_argument("unknown_body_policy must be strict, above_sensor_fov or legacy_relaxed");
  allow_unknown_lattice_body_ = unknown_body_policy_ == "legacy_relaxed";
  if (unknown_body_policy_ == "above_sensor_fov" &&
      !makeContext().unknown_body_above_center) {
    RCLCPP_ERROR(get_logger(),
        "unknown_body_policy=above_sensor_fov CANNOT APPLY: sensor '%s' must be an upright "
        "ground-robot lidar with finite full vertical FOV in (0, pi) and mount_height "
        "strictly above the planning body bottom; USING STRICT UNKNOWN POLICY",
        unknown_body_sensor_.c_str());
  }
  // Ground exploration is cyclic; operator objectives are rarer and may
  // traverse the whole roadmap. Aerial planning retains its unbounded policy.
  // Keep lattice_time_budget_s as exploration's existing parameter (0 unbound).
  lattice_time_budget_s_ = std::max(
      0.0, declareOrGet<double>(this, "lattice_time_budget_s",
                                lattice_time_budget_s_));
  navigate_time_budget_s_ = std::max(
      0.0, declareOrGet<double>(this, "navigate_time_budget_s",
                                navigate_time_budget_s_));
  global_route_time_budget_s_ = std::max(
      0.0, declareOrGet<double>(this, "global_route_time_budget_s",
                                global_route_time_budget_s_));
  RCLCPP_INFO(get_logger(),
      "planning budgets: ground exploration (lattice_time_budget_s)=%.3f s, "
      "NAVIGATE local (navigate_time_budget_s)=%.3f s, RETURN_HOME/global NAVIGATE "
      "(global_route_time_budget_s)=%.3f s; 0=unbounded; aerial requests unbounded; "
      "ground exploration lattice soft slice=%.3f s",
      lattice_time_budget_s_, navigate_time_budget_s_, global_route_time_budget_s_,
      ground_exploration_lattice_budget_s_);
  // A lidar does not see the ground under the robot: within its blind radius
  // a keyframe map holds no floor, so the graph root has no support until
  // the robot has driven away from where it stands. The root then sits at
  // the physical driving height (base height above the assumed floor) as a
  // hanging vertex, and one edge from it may reach up to this far to the
  // first supported vertex; every other check on that edge still applies.
  // Until the robot first moves, as its keyframe trajectory shows, the
  // ground within this reach of it counts as observed (standingStart()).
  hanging_root_edge_length_max_ = std::max(
      0.0, declareOrGet<double>(this, "hanging_root_edge_length_max",
                                hanging_root_edge_length_max_));
  // A drone's pad is on the floor, where its box meets the ground and no
  // edge joins it: its home is this far over the pad, at its take-off
  // height, when SwarmDeck reports it landed on flight_state as home is
  // seeded (seedGlobalGraph, rebuildGlobalGraphFromKeyframes).
  aerial_home_height_m_ = std::max(
      0.0, declareOrGet<double>(this, "aerial_home_height_m",
                                aerial_home_height_m_));
  aerial_home_state_wait_s_ = declareOrGet<double>(
      this, "aerial_home_state_wait_s", aerial_home_state_wait_s_);
  if (!std::isfinite(aerial_home_state_wait_s_) ||
      aerial_home_state_wait_s_ < 0.0) {
    throw std::invalid_argument(
        "aerial_home_state_wait_s must be finite and non-negative");
  }
  // The global graph lives only in memory: a restarted planner, or a robot
  // driven far off its graph, is left with a graph that cannot reach where
  // the robot is or home (run 5, 2026-09-25). It is rebuilt from the
  // robot's keyframe trajectory: on start and whenever it holds only its
  // seed, and when neither the robot's pose nor an exploration path links
  // to it. The trajectory is the MOLA backend's graph solution, in the
  // robot's peer root beside the products the map is read from, whose last
  // path component is the robot's id there.
  roadmap_rebuild_min_interval_s_ = std::max(
      0.0, declareOrGet<double>(this, "roadmap_rebuild.min_interval_s",
                                roadmap_rebuild_min_interval_s_));
  roadmap_rebuild_params_.max_offset = std::clamp(
      declareOrGet<double>(this, "roadmap_rebuild.max_offset_m",
                           roadmap_rebuild_params_.max_offset),
      0.0, 2.0);
  roadmap_rebuild_params_.link_radius = std::max(
      0.0, declareOrGet<double>(this, "roadmap_rebuild.link_radius_m",
                                roadmap_rebuild_params_.link_radius));
  const bool rebuild_enabled =
      declareOrGet<bool>(this, "roadmap_rebuild.enable", true);
  std::string rebuild_off;
  if (!rebuild_enabled) {
    rebuild_off = "roadmap_rebuild.enable is false";
  } else if (mola_map_ == nullptr) {
    rebuild_off = "the map backend '" + map_backend_ + "' has no keyframes";
  } else {
    // A trailing separator would make the robot id the empty last
    // component.
    std::filesystem::path peer_root =
        std::filesystem::path(get_parameter("map.mola.peer_root").as_string())
            .lexically_normal();
    if (!peer_root.empty() && !peer_root.has_filename()) {
      peer_root = peer_root.parent_path();
    }
    const std::string robot = declareOrGet<std::string>(
        this, "roadmap_rebuild.robot_id", peer_root.filename().string());
    // Derived from the peer root when not given. A deployment whose peer
    // root is a product directory inside the robot's root (SwarmDeck's
    // <peer>/planning) gives both: derived, they would name the directory,
    // not the robot, and a file the bridge never writes.
    const std::string graph_solution = declareOrGet<std::string>(
        this, "roadmap_rebuild.graph_solution",
        (peer_root / "graph_solution.json").string());
    if (peer_root.empty()) {
      rebuild_off = "map.mola.peer_root is empty";
    } else if (robot.empty()) {
      rebuild_off = "no robot id (roadmap_rebuild.robot_id) for the peer "
                    "root " + peer_root.string();
    } else {
      keyframe_source_ = std::make_unique<GraphSolutionFile>(
          graph_solution, robot, std::size_t{64} * 1024 * 1024);
      RCLCPP_INFO(get_logger(),
                  "global graph rebuilds read %s's keyframes from %s",
                  robot.c_str(), graph_solution.c_str());
    }
  }
  if (keyframe_source_ == nullptr) {
    RCLCPP_INFO(get_logger(),
                "global graph rebuilds from the keyframes are off: %s",
                rebuild_off.c_str());
  }

  const double publish_period =
      declareOrGet<double>(this, "graph_publish_period_sec", 2.0);
  planner_config_state_pub_ = create_publisher<mgg_msgs::msg::PlannerConfigState>(
      "planner_config_state", rclcpp::QoS(1).reliable().transient_local());
  {
    const std::lock_guard<std::recursive_mutex> lock(planner_mutex_);
    publishPlannerConfigState();
  }

  // Advertise planner services only after the initial configuration is latched.
  if (fleet_) {
    release_claims_srv_ = create_service<mgg_msgs::srv::ReleaseClaims>(
        "release_claims",
        [this](const std::shared_ptr<mgg_msgs::srv::ReleaseClaims::Request> req,
               std::shared_ptr<mgg_msgs::srv::ReleaseClaims::Response> res) {
          onReleaseClaims(req, res);
        },
        rclcpp::ServicesQoS(), callback_group_);
  }
  cancel_srv_ = create_service<std_srvs::srv::Trigger>(
      "cancel_planning",
      [this](std::shared_ptr<std_srvs::srv::Trigger::Request>,
             std::shared_ptr<std_srvs::srv::Trigger::Response> response) {
        cancelPlanning();
        response->success = true;
        response->message = "cancellation requested";
      }, rclcpp::ServicesQoS(), input_callback_group_);
  cancel_exploration_srv_ = create_service<std_srvs::srv::Trigger>(
      "cancel_exploration_planning",
      [this](std::shared_ptr<std_srvs::srv::Trigger::Request>,
             std::shared_ptr<std_srvs::srv::Trigger::Response> response) {
        cancelExplorationPlanning();
        response->success = true;
        response->message = "exploration cancellation requested";
      }, rclcpp::ServicesQoS(), input_callback_group_);
  build_srv_ = create_service<std_srvs::srv::Trigger>(
      "build_local_graph",
      [this](const std::shared_ptr<std_srvs::srv::Trigger::Request> req,
             std::shared_ptr<std_srvs::srv::Trigger::Response> res) {
        onBuildRequest(req, res);
      },
      rclcpp::ServicesQoS(), callback_group_);
  plan_srv_ = create_service<mgg_msgs::srv::PlannerSrv>(
      "mggplanner",
      [this](const std::shared_ptr<mgg_msgs::srv::PlannerSrv::Request> req,
             std::shared_ptr<mgg_msgs::srv::PlannerSrv::Response> res) {
        onPlanRequest(req, res);
      },
      rclcpp::ServicesQoS(), callback_group_);
  objective_srv_ = create_service<mgg_msgs::srv::PlanObjective>(
      "plan_objective",
      [this](const std::shared_ptr<mgg_msgs::srv::PlanObjective::Request> req,
             std::shared_ptr<mgg_msgs::srv::PlanObjective::Response> res) {
        onObjectiveRequest(req, res);
      },
      rclcpp::ServicesQoS(), callback_group_);
  exploration_target_srv_ =
      create_service<mgg_msgs::srv::PlannerSetExplorationTarget>(
          "set_exploration_target",
          [this](const std::shared_ptr<
                     mgg_msgs::srv::PlannerSetExplorationTarget::Request>
                     req,
                 std::shared_ptr<
                     mgg_msgs::srv::PlannerSetExplorationTarget::Response>
                     res) { onExplorationTargetRequest(req, res); },
          rclcpp::ServicesQoS(), callback_group_);

  exploration_region_srv_ =
      create_service<mgg_msgs::srv::PlannerSetExplorationRegion>(
          "set_exploration_region",
          [this](const std::shared_ptr<
                     mgg_msgs::srv::PlannerSetExplorationRegion::Request>
                     req,
                 std::shared_ptr<
                     mgg_msgs::srv::PlannerSetExplorationRegion::Response>
                     res) { onExplorationRegionRequest(req, res); },
          rclcpp::ServicesQoS(), callback_group_);

  leave_fleet_srv_ = create_service<std_srvs::srv::SetBool>(
      "leave_fleet",
      [this](const std::shared_ptr<std_srvs::srv::SetBool::Request> req,
             std::shared_ptr<std_srvs::srv::SetBool::Response> res) {
        onLeaveFleet(req, res);
      },
      rclcpp::ServicesQoS(), callback_group_);

  // Node::create_timer drives off get_clock(), the node's RCL_ROS_TIME clock.
  // That is correct in both deployments: on a real robot use_sim_time is false
  // and ROS time follows the system clock, while in simulation it follows
  // /clock. create_wall_timer would be wrong in the second case, running at
  // wall rate while the ARGoS bridge steps simulated time at its own pace.
  graph_timer_ = create_timer(
      std::chrono::duration<double>(publish_period),
      [this]() {
        std::unique_lock<std::recursive_mutex> lock(planner_mutex_, std::try_to_lock);
        if (!lock.owns_lock()) return;
        publishOwnGraph();
        publishMarkers();
      }, callback_group_);
  global_graph_update_timer_ = create_timer(
      std::chrono::duration<double>(mgg::kGlobalGraphUpdateTimerPeriod),
      [this]() { expandGlobalGraphTimerCallback(); }, callback_group_);

  setupCoverageAttempts();
  // A v2 drone flown by MGG's local planner takes its guidance too.
  if (objectiveRouteIsGuidance() || droneExplorationV2()) setupGuidance();
  if (droneExplorationV2()) setupSelectorDriver();

  // The one way that choice bites: use_sim_time true with nothing publishing
  // /clock leaves ROS time pinned at zero, so the timer never fires and the
  // node looks alive but silent. Deliberately a wall timer, since it has to
  // fire while ROS time is frozen. One shot.
  if (get_parameter("use_sim_time").as_bool()) {
    sim_time_check_ = create_wall_timer(std::chrono::seconds(5), [this]() {
      sim_time_check_->cancel();
      if (now().nanoseconds() == 0) {
        RCLCPP_WARN(get_logger(),
                    "use_sim_time is set but /clock has not been seen: ROS "
                    "time is still zero, so timers will never fire. Start the "
                    "simulation's clock publisher, or unset use_sim_time when "
                    "running on a robot.");
      }
    });
  }

  RCLCPP_INFO(get_logger(),
              "mggplanner ready: robot %u, frame '%s', grid %.2f x %.2f x %.2f",
              planning_params_.robot_id, world_frame_.c_str(),
              grid_params_.resolution.x(), grid_params_.resolution.y(),
              grid_params_.resolution.z());
}

void PlannerNode::addSelectorCallbackGroupsTo(rclcpp::Executor& executor) {
  if (selector_driver_) selector_driver_->addCallbackGroupTo(executor);
}

void PlannerNode::addInputCallbackGroupsTo(rclcpp::Executor& executor) {
  executor.add_callback_group(input_callback_group_, get_node_base_interface());
  if (snapshot_callback_group_)
    executor.add_callback_group(snapshot_callback_group_, get_node_base_interface());
}

void PlannerNode::loadParameters() {
  ParamLoader p(this);
  if (!loadRobotParams(p, "RobotParams", robot_params_)) {
    throw std::invalid_argument(
        "RobotParams failed to load: physical_size and physical_center_offset "
        "must be set together, with positive finite dimensions and finite offsets; "
        "type and bound_mode must also be valid");
  }
  nominal_bound_mode_ = robot_params_.bound_mode;
  const bool planning_loaded =
      loadPlanningParams(p, "PlanningParams", planning_params_);
  // Every bid is costed in time at v_max (drone scout Task 17): a planner
  // without a speed would bid what its peers refuse. It does not start.
  if (!std::isfinite(planning_params_.v_max) ||
      !(planning_params_.v_max > 0.0)) {
    throw std::invalid_argument(
        "PlanningParams.v_max must be a positive, finite speed (m/s); got " +
        std::to_string(planning_params_.v_max));
  }
  if (!planning_loaded) {
    RCLCPP_ERROR(get_logger(), "PlanningParams failed to load");
  }
  if (!loadGridGraphParams(p, "BoundedSpaceParams/GridGraphLocal",
                           grid_params_)) {
    RCLCPP_WARN(get_logger(),
                "GridGraphLocal/resolution missing; using the default. If this "
                "config came from ROS 1, run tools/convert_config.py, which "
                "renames min_extension to resolution.");
  }
  if (!loadBoundedSpace(p, "BoundedSpaceParams/Global", global_space_)) {
    RCLCPP_WARN(get_logger(), "BoundedSpaceParams/Global missing");
  }
  if (!loadSensorSet(p, "SensorParams", sensors_)) {
    RCLCPP_WARN(get_logger(), "no sensors loaded from SensorParams");
  }
  loadTourParams(p, "tour", tour_params_);
  loadFleetParams(p, "fleet", fleet_params_);
  world_frame_ = planning_params_.global_frame_id;
  communication_range_ =
      declareOrGet<double>(this, "communication_range", 15.0);

  if (!p.missing().empty()) {
    RCLCPP_INFO(get_logger(),
                "%zu parameter(s) absent, defaults used (first: '%s')",
                p.missing().size(), p.missing().front().c_str());
  }
}

mgg::GainContext PlannerNode::makeGainContext() {
  mgg::GainContext ctx;
  ctx.map = map_.get();
  ctx.planning = &planning_params_;
  ctx.robot = &robot_params_;
  ctx.global_space = &global_space_;
  ctx.sensors = &sensors_;
  return ctx;
}

mgg::ExpandContext PlannerNode::makeContext(bool include_own_body) {
  mgg::ExpandContext ctx;
  ctx.inclinations = &edge_inclinations_;
  ctx.map = map_.get();
  ctx.planning = &planning_params_;
  ctx.robot = &robot_params_;
  ctx.ground = ground_.get();
  ctx.projected_graph = nullptr;  // visualisation only; not built here
  ctx.robot_id = static_cast<int>(planning_params_.robot_id);
  ctx.robot_box_size = robot_params_.getPlanningSize();
  ctx.allow_unknown_lattice_body = allow_unknown_lattice_body_;
  if (robot_params_.type == mgg::RobotType::kGroundRobot &&
      unknown_body_policy_ == "above_sensor_fov") {
    const auto sensor = sensors_.find(unknown_body_sensor_);
    if (sensor != sensors_.end()) {
      const auto& lidar = sensor->second;
      // Upright lidar geometry only. Missing/invalid configuration fails
      // closed to the strict body policy; never invent a sensor height/FOV.
      if (lidar.type == mgg::SensorType::kLidar && std::isfinite(lidar.mount_height) &&
          lidar.mount_height > std::max(0.0, planning_params_.max_ground_height +
              robot_params_.center_offset.z() - ctx.robot_box_size.z()/2) + 1e-9 &&
          std::isfinite(lidar.fov.y()) &&
          lidar.fov.y() > 0 && lidar.fov.y() < M_PI &&
          lidar.rotations.tail<2>().norm() < 1e-9) {
        ctx.unknown_body_above_center = lidar.mount_height -
            planning_params_.max_ground_height - robot_params_.center_offset.z();
      }
    }
  }
  if (include_own_body && robot_params_.physical_size &&
      robot_params_.physical_center_offset &&
      (ctx.unknown_body_above_center || allow_unknown_lattice_body_) &&
      unknown_body_policy_ != "strict" &&
      robot_params_.type == mgg::RobotType::kGroundRobot &&
      have_odometry_ && map_ && ground_ && map_->getStatus()) {
    const auto root = physicalAnchorAtDrivingHeight(current_state_);
    ctx.standing_body = mgg::OrientedBox{
        root.head<3>() + robot_params_.physicalOffsetForHeading(root[3]),
        root[3], robot_params_.physicalSize()};
    ctx.own_body_known_free = ownBodyKnownFree();
  }
  ctx.hanging_root_edge_length_max = hanging_root_edge_length_max_;
  // A hanging root sits at the physical driving height by construction;
  // projecting it again onto absent ground would only fail.
  ctx.preserve_hanging_root_start_height = hanging_root_edge_length_max_ > 0.0;
  ctx.root_footprint_exempt = true;
  ctx.root_is_robot = true;
  ctx.deadline = lattice_deadline_;
  // No-go zones close lattice edges on every backend, the robot's own
  // departure from one it stands in excepted (review r0, I-5).
  if (!no_go_.empty()) {
    ctx.projected_edge_admissible =
        [this](const std::vector<Eigen::Vector3d>& edge) {
          for (std::size_t i = 1; i < edge.size(); ++i) {
            if (noGoBlocksSegment(edge[i - 1], edge[i])) return false;
          }
          return true;
        };
  }
  return ctx;
}

std::shared_ptr<const mgg::KnownFreeBodyVolumes> PlannerNode::ownBodyKnownFree() {
  if (standing_start_scope_depth_ && plan_own_body_known_free_)
    return plan_own_body_known_free_;
  auto known = std::make_shared<mgg::KnownFreeBodyVolumes>();
  const auto root = physicalAnchorAtDrivingHeight(current_state_);
  known->add(*map_, {root.head<3>() + robot_params_.physicalOffsetForHeading(root[3]),
                    root[3], robot_params_.physicalSize()});
  // Each request reads one parser-validated session into a fresh volume.
  // Never concatenate poses with a prior read/session, even at equal epoch.
  KeyframeTrajectory trajectory;
  std::string error;
  if (keyframe_source_ && have_mapping_snapshot_ &&
      readOwnKeyframes(trajectory, error) &&
      trajectory.component_id == mapping_snapshot_.component_id &&
      trajectory.epoch == mapping_snapshot_.epoch) {
    const auto transform = navigationFromComponent();
    std::vector<mgg::StateVec> poses;
    // Only the last 20 metres need projection; addTrajectory bounds the
    // final segment exactly. Never connect the current pose to a stale tail.
    double distance = 0;
    for (std::size_t i = trajectory.poses.size(); i > 0; --i) {
      const auto pose = transform * trajectory.poses[i-1];
      if (i < trajectory.poses.size()) {
        const double segment = (trajectory.poses[i].translation() -
                                trajectory.poses[i-1].translation()).norm();
        if (segment > 1.0 + 1e-9) break;
        distance += segment;
      }
      mgg::StateVec state(pose.translation().x(), pose.translation().y(),
          pose.translation().z(), std::atan2(pose.linear()(1,0), pose.linear()(0,0)));
      poses.push_back(physicalAnchorAtDrivingHeight(state));
      if (distance >= 20) break;
    }
    std::reverse(poses.begin(), poses.end());
    known->addTrajectory(*map_, robot_params_, poses);
  }
  if (standing_start_scope_depth_) plan_own_body_known_free_ = known;
  return known;
}

mgg::ExpandContext PlannerNode::makeGlobalContext() {
  mgg::ExpandContext ctx = makeContext(false);
  ctx.unknown_body_above_center.reset();
  ctx.standing_body.reset();
  // Inclinations are keyed by local lattice ids; the roadmap has its own.
  ctx.inclinations = nullptr;
  // A roadmap edge must have been seen traversable (rrg.cpp:725).
  ctx.stop_at_unknown = true;
  // Vertex zero of the roadmap is home, not the robot.
  ctx.root_footprint_exempt = false;
  ctx.root_is_robot = false;
  // The roadmap keeps edges through a zone, which its searches leave out
  // while the zone stands (setEdgeBlocked): one refused here would be lost
  // for good.
  ctx.projected_edge_admissible = nullptr;
  return ctx;
}

mgg::Vertex* PlannerNode::findGlobalVertex(int id) const {
  const auto it = global_graph_->vertices_map_.find(id);
  return it == global_graph_->vertices_map_.end() ? nullptr : it->second;
}

mgg::Vertex* PlannerNode::linkRobotToGlobalGraph() {
  mgg::StateVec current = current_state_;
  if (!projectToDrivingHeight(current)) {
    current = physicalAnchorAtDrivingHeight(current_state_);
  }
  const int before = global_graph_->getNumVertices();
  const int edges_before = global_graph_->getNumEdges();
  mgg::Vertex* link = mgg::linkDeparture(*global_graph_, current,
                                         makeGlobalContext(), kLinkRadius)
                          .vertex;
  // A pose that reuses a vertex may still gain edges (connectStateToGraph).
  if (global_graph_->getNumVertices() != before ||
      global_graph_->getNumEdges() != edges_before) {
    ++graph_revision_;
  }
  return link;
}

void PlannerNode::setTourClusterAside(const mgg::FrontierCluster& cluster,
                                      double retry_s) {
  tour_set_aside_[cluster.id] = TourSetAside{
      current_state_.head<3>(), cluster.gain, now().seconds(), retry_s};
  discovery_committed_.reset();
  tour_planner_->releaseTarget();
}

void PlannerNode::noteGlobalGraphEdges() {
  const int edges = global_graph_->getNumEdges();
  if (edges == tour_graph_edges_) return;
  ++graph_revision_;
  tour_graph_edges_ = edges;
}

void PlannerNode::demoteFleetCoveredFrontiers() {
  // The walk to a peer's visited vertex may start with a link checked
  // against this robot's map, clear of what it has seen occupied. Only a
  // map in service can say: one without its snapshot knows nothing
  // occupied, and a demotion is for good (review r2, I-1). Without one,
  // the roadmap alone.
  auto map_read = mapReadLease();
  const mgg::ExpandContext ctx = makeGlobalContext();
  const bool map_serves = ctx.map != nullptr && ctx.map->getStatus();
  // A pass makes at most fleet_coverage_max_link_checks swept checks
  // (review r2, M-1), starting where the last one stopped (review r3, P2).
  // Each is swept with the nominal box, whatever this request's bound mode
  // (review r3, P1), and nothing of it is kept.
  mgg::RobotParams nominal = robot_params_;
  nominal.bound_mode = nominal_bound_mode_;
  mgg::FleetCoverageLinks links{&ctx, &fleet_coverage_cursor_,
                                nominal.getPlanningSize(),
                                fleet_coverage_max_link_checks_,
                                fleet_coverage_max_links_per_frontier_};
  const int demoted = mgg::demoteFleetCoveredFrontiers(
      *global_graph_, static_cast<int>(planning_params_.robot_id),
      fleet_coverage_radius_m_, map_serves ? &links : nullptr);
  if (links.deferred > 0) {
    RCLCPP_INFO(get_logger(),
                "fleet coverage: %d link check(s), the pass's budget, made; "
                "%d frontier(s) left for the next pass",
                links.checks, links.deferred);
  }
  if (demoted > 0) {
    RCLCPP_INFO(get_logger(),
                "%d frontier(s) covered by the fleet: a peer's visited vertex "
                "lies within %.1f m, joined by a walk of %.1f m",
                demoted, fleet_coverage_radius_m_,
                mgg::kFleetCoveragePathFactor * fleet_coverage_radius_m_);
  }
}

std::vector<mgg::FrontierCluster> PlannerNode::globalFrontierClusters() {
  demoteFleetCoveredFrontiers();
  // Counts and the frontier flag are the owner's latest map evidence.
  // Never replace them with this robot's unknown view of a peer's space.
  const auto score = globalFrontierGain();
  for (const auto& [id, vertex] : global_graph_->vertices_map_) {
    if (vertex && vertex->robot_id != static_cast<int>(planning_params_.robot_id)) {
      score(*vertex);
    }
  }
  std::vector<mgg::FrontierCluster> clusters = mgg::extractFrontierClusters(
      *global_graph_, fleet_params_.cluster_merge_radius_m,
      tour_params_.min_cluster_gain, tour_params_.cluster_id_cell_m,
      [this](const mgg::Vertex& v) {
        return v.robot_id == static_cast<int>(planning_params_.robot_id) ||
               (v.vol_gain.is_frontier && v.vol_gain.gain > 0.0);
      });
  cluster_ids_.stabilize(clusters, fleet_params_.cluster_merge_radius_m);
  return clusters;
}

int PlannerNode::capTourValues(mgg::TourCostMatrix& costs,
                               const std::vector<mgg::FrontierCluster>& clusters) const {
  if (objectiveRouteIsGuidance()) {
    // Ground guidance has no greedy fallback after the tour. Distance orders
    // known work; it must not erase every remaining positive-gain target.
    // Reachability and ownership/cooldown exclusions remain unchanged.
    int excluded = 0;
    for (std::size_t i = 0; i < clusters.size(); ++i) {
      if (!std::isfinite(clusters[i].gain) || clusters[i].gain <= 0.0) {
        if (std::isfinite(costs.from_robot[i])) ++excluded;
        costs.from_robot[i] = mgg::kUnreachableCost;
      }
    }
    return excluded;
  }
  return mgg::capTourCostsByValue(costs, clusters, tour_params_.min_cluster_gain,
      static_cast<int>(planning_params_.robot_id), mgg::kGlobalOtherRobotPenalty);
}

std::vector<mgg::FrontierCluster> PlannerNode::tourCandidates(
    std::vector<mgg::FrontierCluster> clusters) {
  refreshScoutingExclusions();
  if (!scouting_zones_.empty()) {
    const std::size_t before = clusters.size();
    clusters.erase(std::remove_if(clusters.begin(), clusters.end(),
                                  [this](const mgg::FrontierCluster& cluster) {
                                    return scoutingExcludes(cluster.position);
                                  }),
                   clusters.end());
    scouting_counters_.targets_refused += before - clusters.size();
  }
  const std::vector<Eigen::Vector3d> reserved = selectionExclusions();
  clusters.erase(
      std::remove_if(clusters.begin(), clusters.end(),
                     [&](const mgg::FrontierCluster& cluster) {
                       return std::any_of(
                           reserved.begin(), reserved.end(),
                           [&](const Eigen::Vector3d& point) {
                             return (cluster.position - point).norm() <=
                                    reservation_exclusion_radius_m_;
                           });
                     }),
      clusters.end());
  const int own_id = static_cast<int>(planning_params_.robot_id);
  if (!fleet_) {
    if (robot_params_.type == mgg::RobotType::kAerialRobot && !clusters.empty()) {
      const auto* link = linkRobotToGlobalGraph();
      if (!link) {
        RCLCPP_INFO(get_logger(), "aerial tour: own clusters unreachable: robot off graph");
        return {};
      }
      relinkAerialHome(link->id);
      auto costs = mgg::computeTourCosts(*global_graph_, graph_revision_, tour_distances_,
          link->id, current_state_[3], clusters, tour_params_.heading_weight);
      const auto before_value_cap = costs.from_robot;
      capTourValues(costs, clusters);
      std::vector<mgg::FrontierCluster> reachable;
      for (std::size_t i = 0; i < clusters.size(); ++i) {
        if (std::isfinite(costs.from_robot[i])) reachable.push_back(clusters[i]);
        else if (clusters[i].owner_robot_id == own_id) {
          RCLCPP_INFO(get_logger(), "aerial tour: own cluster %016llx unreachable: %s",
              static_cast<unsigned long long>(clusters[i].id),
              std::isfinite(before_value_cap[i]) ? "below distance-discounted value floor" :
              findGlobalVertex(clusters[i].representative_vertex_id) ?
                  "disconnected or search-time blocked" : "representative off graph");
        }
      }
      clusters = std::move(reachable);
    }
    const auto others = [own_id](const mgg::FrontierCluster& cluster) {
      return cluster.owner_robot_id != own_id;
    };
    if (!std::all_of(clusters.begin(), clusters.end(), others)) {
      clusters.erase(std::remove_if(clusters.begin(), clusters.end(), others),
                     clusters.end());
    }
    return insideExplorationRegion(std::move(clusters));
  }
  // Tour-exploration design §3.5: never a cluster another robot holds or a
  // peer explored; in a group with an award, the awarded bundle and the
  // frontiers this robot found itself that no award has named yet.
  const double now_s = now().seconds();
  const double radius = fleet_params_.cluster_merge_radius_m;
  const auto near = [radius](const mgg::FrontierCluster& cluster,
                             const std::vector<mgg::FleetCluster>& others) {
    return std::any_of(others.begin(), others.end(),
                       [&](const mgg::FleetCluster& other) {
                         return (other.position - cluster.position).norm() <=
                                radius;
                       });
  };
  const std::vector<mgg::FleetCluster> held = fleet_->claimedByOthers(now_s);
  const std::vector<mgg::FleetCluster>& bundle = fleet_->bundle();
  const std::vector<mgg::FleetCluster>& explored = fleet_->exploredElsewhere();
  const std::vector<mgg::FleetCluster>& awarded = fleet_->lastAwardClusters();
  const bool assigned = fleet_->inGroup(now_s) && fleet_->hasAward();
  clusters.erase(
      std::remove_if(clusters.begin(), clusters.end(),
                     [&](const mgg::FrontierCluster& cluster) {
                       if (near(cluster, explored)) return true;
                       // A chain's auctioneer may not hear a claim we do.
                       // Respect that claim even when our award overlaps it.
                       if (near(cluster, held)) return true;
                       if (near(cluster, bundle)) return false;
                       return assigned && (cluster.owner_robot_id != own_id ||
                                           near(cluster, awarded));
                     }),
      clusters.end());
  if (tour_fleet_assignment_version_ != fleet_->assignmentVersion()) {
    tour_fleet_assignment_version_ = fleet_->assignmentVersion();
    ++tour_assignment_version_;
  }
  return insideExplorationRegion(std::move(clusters));
}

std::optional<mgg::FrontierCluster> PlannerNode::refreshTour(
    std::string& note, bool* discovery_target) {
  note.clear();
  if (discovery_target) *discovery_target = false;
  if (!tour_params_.enabled ||
      (global_graph_->getNumVertices() <= 1 && !discovery_target)) {
    tour_clusters_.clear();
    discovery_committed_.reset();
    return std::nullopt;
  }
  noteGlobalGraphEdges();
  // A home cut off is retried before the tour decides whether to solve: a
  // map revision alone does not solve it again.
  if (robot_params_.type == mgg::RobotType::kAerialRobot &&
      home_link_status_ != "connected") {
    if (mgg::Vertex* link = linkRobotToGlobalGraph()) relinkAerialHome(link->id);
  }
  std::vector<mgg::FrontierCluster> clusters = globalFrontierClusters();
  // Select a candidate tier before solving so a failed persistent probe
  // cannot erase a discovery target's residence or hysteresis state.
  const bool allow_discovery = discovery_target && !coverage_ &&
      (!mola_map_ || have_mapping_snapshot_);
  const double discovery_arrival_m = std::max(0.45, reach_distance_);
  std::vector<mgg::FrontierCluster> local_clusters;
  if (allow_discovery) {
    const double min_discovery_dist =
        std::max(planning_params_.edge_length_min, discovery_arrival_m);
    local_clusters = mgg::extractFrontierClusters(
        *local_graph_, fleet_params_.cluster_merge_radius_m,
        tour_params_.min_cluster_gain, tour_params_.cluster_id_cell_m,
        [this, min_discovery_dist](const mgg::Vertex& vertex) {
          return vertex.id != 0 && vertex.state.allFinite() &&
              (vertex.state.head<2>() - current_state_.head<2>()).norm() >
                  min_discovery_dist;
        });
    if (local_clusters.empty()) {
      local_clusters = mgg::extractFrontierClusters(
          *local_graph_, fleet_params_.cluster_merge_radius_m,
          tour_params_.min_cluster_gain, tour_params_.cluster_id_cell_m,
          [this](const mgg::Vertex& vertex) {
            return vertex.id != 0 && vertex.state.allFinite() &&
                (vertex.state.head<2>() - current_state_.head<2>()).norm() >
                    planning_params_.edge_length_min;
          });
    }
    discovery_cluster_ids_.stabilize(local_clusters,
                                     fleet_params_.cluster_merge_radius_m);
  }
  clusters = tourCandidates(std::move(clusters));
  if (allow_discovery) local_clusters = tourCandidates(std::move(local_clusters));
  const double now_s = now().seconds();
  // Clusters set aside stay out until something that could change the
  // outcome has: the robot's position, new evidence at the cluster (its
  // gain rising markedly), or the retry deadline (a clock that went
  // backwards counts as passed). Not any new graph revision: the roadmap
  // grows every cycle, and a cluster released at 103.5 s was offered and
  // released again at 106.2 s (run 10b, robot_1).
  for (auto it = tour_set_aside_.begin(); it != tour_set_aside_.end();) {
    const TourSetAside& aside = it->second;
    const mgg::ClusterId id = it->first;
    const auto find = [id](const auto& candidates) -> const mgg::FrontierCluster* {
      const auto it = std::find_if(candidates.begin(), candidates.end(),
          [id](const mgg::FrontierCluster& c) { return c.id == id; });
      return it == candidates.end() ? nullptr : &*it;
    };
    const auto* cluster = find(clusters);
    if (!cluster) cluster = find(local_clusters);
    // A gain of zero is one never scored (as searchGlobalFrontier reads
    // it): its first score is no rise.
    const bool gain_rose =
        cluster != nullptr && aside.gain > 0.0 &&
        cluster->gain - aside.gain >
            std::max(kTourSetAsideGainRise * aside.gain,
                     tour_params_.min_cluster_gain);
    const bool lapsed =
        (current_state_.head<3>() - aside.position).norm() > kTourSetAsideMoveM ||
        gain_rose || now_s < aside.at_s || now_s - aside.at_s >= aside.retry_s;
    it = lapsed ? tour_set_aside_.erase(it) : std::next(it);
  }
  const auto remove_aside = [this](auto& candidates) {
    candidates.erase(std::remove_if(candidates.begin(), candidates.end(),
        [this](const mgg::FrontierCluster& c) { return tour_set_aside_.count(c.id) > 0; }),
        candidates.end());
  };
  remove_aside(clusters);
  remove_aside(local_clusters);
  bool discovery = false;
  mgg::Vertex* persistent_link = nullptr;
  if (allow_discovery) {
    if (!clusters.empty()) persistent_link = linkRobotToGlobalGraph();
    noteGlobalGraphEdges();
    const auto* distances = persistent_link
        ? tour_distances_.from(*global_graph_, graph_revision_, persistent_link->id)
        : nullptr;
    const bool reachable = distances && std::any_of(clusters.begin(), clusters.end(),
        [&](const auto& c) {
          return std::isfinite(mgg::reachedDistance(*distances, c.representative_vertex_id));
        });
    if (!reachable) {
      discovery = true;
      *discovery_target = true;
      clusters = std::move(local_clusters);
    }
  }
  bool discovery_still_valid = false;
  const bool discovery_mode_changed = discovery != tour_was_discovery_;
  if (!discovery) {
    discovery_committed_.reset();
  } else if (discovery_committed_) {
    const double dist_to_committed =
        (discovery_committed_->position.head<2>() - current_state_.head<2>()).norm();
    const bool arrived = dist_to_committed <= discovery_arrival_m;
    const bool set_aside = tour_set_aside_.count(discovery_committed_->id) > 0;
    const bool target_matches = tour_planner_->target() == discovery_committed_->id;
    mgg::FrontierCluster* live_match = nullptr;
    if (!arrived && !set_aside && target_matches) {
      for (auto& c : clusters) {
        if (c.id == discovery_committed_->id) {
          live_match = &c;
          break;
        }
      }
      if (!live_match) {
        double best_d = fleet_params_.cluster_merge_radius_m;
        for (auto& c : clusters) {
          const double d = (c.position - discovery_committed_->position).norm();
          if (d <= best_d) {
            best_d = d;
            live_match = &c;
          }
        }
        if (live_match) live_match->id = discovery_committed_->id;
      }
    }
    if (live_match) {
      // Keep the committed discovery target's coordinates fixed while the
      // robot drives to it so 1 Hz local-graph rebuilds do not jitter the
      // target and supersede the active local route every second.
      live_match->position = discovery_committed_->position;
      discovery_still_valid = true;
    } else {
      discovery_committed_.reset();
      tour_planner_->releaseTarget();
    }
  }
  // Without fleet assignment a cluster's worth is judged on every refresh,
  // on its current gain at its distance at the last solve: one crossing
  // the value floor either way solves the tour again at once, so a target
  // no longer worth its distance is not kept, nor one now worth it left
  // out, while the graph stays as it is (review r0, I-2).
  const int own_id = static_cast<int>(planning_params_.robot_id);
  const bool worth_changed =
      !objectiveRouteIsGuidance() && !fleet_ &&
      std::any_of(clusters.begin(), clusters.end(),
                  [&](const mgg::FrontierCluster& cluster) {
                    const auto distance =
                        tour_value_distances_.find(cluster.id);
                    if (distance == tour_value_distances_.end()) return false;
                    return mgg::tourClusterWorthItsDistance(
                               cluster, distance->second,
                               tour_params_.min_cluster_gain, own_id,
                               mgg::kGlobalOtherRobotPenalty) !=
                           (tour_value_worth_.count(cluster.id) > 0);
                  });
  if (discovery_mode_changed || (discovery && !discovery_still_valid) ||
      worth_changed ||
      tour_planner_->needsSolve(clusters, graph_revision_,
                                tour_assignment_version_, now_s)) {
    mgg::Vertex* link = discovery ? local_graph_->getVertex(0)
        : persistent_link ? persistent_link : linkRobotToGlobalGraph();
    if (link == nullptr) {
      tour_clusters_.clear();
      discovery_committed_.reset();
      note = "; tour: the robot's pose cannot be linked to the global graph";
      return std::nullopt;
    }
    noteGlobalGraphEdges();
    relinkAerialHome(link->id);
    const auto started = std::chrono::steady_clock::now();
    mgg::GraphDistanceCache discovery_distances;
    mgg::TourCostMatrix costs = mgg::computeTourCosts(
        discovery ? *local_graph_ : *global_graph_, graph_revision_,
        discovery ? discovery_distances : tour_distances_, link->id,
        current_state_[3], clusters, tour_params_.heading_weight);
    const std::vector<double> back = discovery
        ? std::vector<double>(clusters.size(), 0.0) : homeDistances(clusters);
    if (!droneExplorationV2()) mgg::capTourCostsByReach(costs, back, flight_reach_m_);
    if (fleet_ && robot_params_.type == mgg::RobotType::kAerialRobot) {
      for (std::size_t i = 0; i < clusters.size(); ++i) {
        if (clusters[i].owner_robot_id == own_id && !std::isfinite(costs.from_robot[i])) {
          RCLCPP_INFO(get_logger(), "aerial tour: own cluster %016llx unreachable: %s",
              static_cast<unsigned long long>(clusters[i].id),
              findGlobalVertex(clusters[i].representative_vertex_id) ?
                  "disconnected or search-time blocked" : "representative off graph");
        }
      }
    }
    // MGG weighed a global frontier's gain against its distance, and a
    // peer's frontier at a thousandth (rrg.cpp:5798 to 5804); the tour
    // takes only the clusters worth theirs. Run 12, robot_2: when its own
    // last cluster dipped under the floor the tour fell back to 24 peer
    // clusters and drove to one, then back when its own returned. With
    // fleet assignment the auction has costed distance and ownership
    // already, and an award the tour refused would leave the robot idle,
    // so only without.
    tour_value_distances_.clear();
    tour_value_worth_.clear();
    tour_value_left_out_ = 0;
    if (!fleet_) {
      for (std::size_t i = 0; i < clusters.size(); ++i) {
        if (std::isfinite(costs.from_robot[i])) {
          tour_value_distances_[clusters[i].id] =
              costs.distance_from_robot[i];
        }
      }
      tour_value_left_out_ = capTourValues(costs, clusters);
      for (std::size_t i = 0; i < clusters.size(); ++i) {
        if (std::isfinite(costs.from_robot[i])) {
          tour_value_worth_.insert(clusters[i].id);
        }
      }
    }
    tour_planner_->solve(clusters, costs, graph_revision_,
                         tour_assignment_version_, now_s);
    tour_was_discovery_ = discovery;
    tour_solve_ms_ = std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - started)
                         .count();
    publishTour();
  }
  tour_clusters_ = clusters;
  const mgg::TourPlan& plan = tour_planner_->plan();
  for (const mgg::FrontierCluster& cluster : tour_clusters_) {
    if (cluster.id != tour_planner_->target()) continue;
    if (discovery) discovery_committed_ = cluster;
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "; tour: %zu of %zu cluster(s), %.1f m%s, target %016llx "
                  "at (%.2f, %.2f, %.2f), costed and solved in %.1f ms",
                  plan.clusters.size(), tour_clusters_.size(), plan.cost,
                  plan.kept_target ? " (target kept)" : "",
                  static_cast<unsigned long long>(cluster.id),
                  cluster.position.x(), cluster.position.y(),
                  cluster.position.z(), tour_solve_ms_);
    note = buf;
    return cluster;
  }
  if (!tour_clusters_.empty() && tour_value_left_out_ > 0) {
    note = "; tour: no reachable cluster worth its distance (" +
           std::to_string(tour_value_left_out_) + " of " +
           std::to_string(tour_clusters_.size()) +
           " below the value floor)";
    return std::nullopt;
  }
  note = tour_clusters_.empty() ? "; tour: no cluster"
                                : "; tour: no reachable cluster";
  if (robot_params_.type == mgg::RobotType::kAerialRobot &&
      home_link_status_.rfind("unreachable", 0) == 0) {
    note += " (home " + home_link_status_ + ")";
  }
  return std::nullopt;
}

void PlannerNode::publishTour() {
  nav_msgs::msg::Path msg;
  msg.header.stamp = now();
  msg.header.frame_id = world_frame_;
  geometry_msgs::msg::PoseStamped pose;
  pose.header = msg.header;
  pose.pose = toPoseMsg(current_state_);
  msg.poses.push_back(pose);
  for (const mgg::FrontierCluster& cluster : tour_planner_->plan().clusters) {
    pose.pose = toPoseMsg(mgg::StateVec(cluster.position.x(),
                                        cluster.position.y(),
                                        cluster.position.z(), 0.0));
    msg.poses.push_back(pose);
  }
  tour_pub_->publish(msg);
}

bool PlannerNode::peerTransform(int robot_id, const std::string& frame,
                                Eigen::Isometry3d& t_ours_theirs) {
  if (!refreshNeighbourTransform(robot_id, frame)) return false;
  return poses_->getRobotTransform(robot_id, t_ours_theirs);
}

void PlannerNode::onTourBid(mgg_msgs::msg::TourBid::ConstSharedPtr msg) {
  if (!fleet_ || msg->robot_id == static_cast<int>(planning_params_.robot_id)) {
    return;
  }
  const std::lock_guard<std::recursive_mutex> lock(planner_mutex_);
  Eigen::Isometry3d t_ours_theirs = Eigen::Isometry3d::Identity();
  if (!peerTransform(msg->robot_id, msg->header.frame_id, t_ours_theirs)) {
    RCLCPP_DEBUG_THROTTLE(get_logger(), *get_clock(), 5000,
                          "bid from robot %d ignored: no transform to '%s'",
                          msg->robot_id, msg->header.frame_id.c_str());
    return;
  }
  const mgg::TourBidData bid = fromTourBidMsg(*msg, t_ours_theirs);
  // An exit carries a pose for the same simulated radio range as a bid,
  // but no tour or speed. It must not count as a normal bid receipt.
  if (bid.leaving) {
    if (bid.robot_id < 0 || bid.seq == 0 || !bid.pose.allFinite()) return;
    if (communication_range_ > 0.0 &&
        (bid.pose.head<3>() - current_state_.head<3>()).norm() >
            communication_range_) {
      return;
    }
    fleet_->onBid(bid, now().seconds());
    return;
  }
  if (!bid.wellFormed()) {
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
                         "ignoring a malformed bid from robot %d",
                         msg->robot_id);
    return;
  }
  if (communication_range_ > 0.0 &&
      (bid.pose.head<3>() - current_state_.head<3>()).norm() >
          communication_range_) {
    return;
  }
  const double now_s = now().seconds();
  fleet_bid_received_s_[bid.robot_id] = now_s;
  fleet_->onBid(bid, now_s);
}

void PlannerNode::onTourAward(mgg_msgs::msg::TourAward::ConstSharedPtr msg) {
  if (!fleet_ ||
      msg->auctioneer_id == static_cast<int>(planning_params_.robot_id)) {
    return;
  }
  const std::lock_guard<std::recursive_mutex> lock(planner_mutex_);
  Eigen::Isometry3d t_ours_theirs = Eigen::Isometry3d::Identity();
  if (!peerTransform(msg->auctioneer_id, msg->header.frame_id,
                     t_ours_theirs)) {
    return;
  }
  const double now_s = now().seconds();
  const auto heard = fleet_bid_received_s_.find(msg->auctioneer_id);
  if (heard == fleet_bid_received_s_.end()) return;
  // Match the coordinator's clock-reset policy: future receipts age anew.
  if (heard->second > now_s) heard->second = now_s;
  if (now_s - heard->second > fleet_params_.peer_timeout_s) return;
  const std::uint64_t before = fleet_->assignmentVersion();
  fleet_->onAward(fromTourAwardMsg(*msg, t_ours_theirs), now_s);
  if (!msg->call && fleet_->assignmentVersion() != before) {
    RCLCPP_INFO(get_logger(),
                "fleet award %llu from robot %d: %zu cluster(s) for this "
                "robot",
                static_cast<unsigned long long>(msg->auction_id),
                msg->auctioneer_id, fleet_->bundle().size());
  }
}

void PlannerNode::onReleaseClaims(
    const std::shared_ptr<mgg_msgs::srv::ReleaseClaims::Request> request,
    std::shared_ptr<mgg_msgs::srv::ReleaseClaims::Response> response) {
  const std::lock_guard<std::recursive_mutex> lock(planner_mutex_);
  if (!fleet_) {
    response->success = false;
    response->message = "fleet assignment is off (fleet.enabled)";
    return;
  }
  const double now_s = now().seconds();
  if (fleet_->auctioneer(now_s) != static_cast<int>(planning_params_.robot_id)) {
    response->success = false;
    response->message = "not the auctioneer: robot " +
                        std::to_string(fleet_->auctioneer(now_s)) + " is";
    return;
  }
  if (!fleet_->releaseClaims(request->robot_id, now_s)) {
    response->success = false;
    response->message = request->robot_id == static_cast<int>(planning_params_.robot_id)
                            ? "cannot release this robot's own claims"
                            : "unknown robot " + std::to_string(request->robot_id);
    return;
  }
  response->success = true;
  response->message = "robot " + std::to_string(request->robot_id) +
      (fleet_->inGroup(now_s)
           ? "'s claims released; forwarded in the next award"
           : "'s claims released locally; no peers, nothing forwarded");
  RCLCPP_INFO(get_logger(), "%s", response->message.c_str());
}

void PlannerNode::fleetTick(double now_s) {
  if (!fleet_) return;
  const std::lock_guard<std::recursive_mutex> lock(planner_mutex_);
  if (!have_odometry_ || home_state_wait_started_) return;
  auto map_read = mapReadLease();
  const mgg::FleetTickOutput out =
      fleet_->tick(now_s, [this]() { return ownTourBid(); },
                   roadmapCostEstimate(), exploredByRoadmap());
  if (out.bid) tour_bid_pub_->publish(toTourBidMsg(*out.bid, world_frame_));
  if (!out.award) return;
  tour_award_pub_->publish(toTourAwardMsg(*out.award, world_frame_));
  if (out.award->call) return;
  std::size_t assigned = 0;
  for (const mgg::RobotBundle& bundle : out.award->bundles) {
    assigned += bundle.clusters.size();
  }
  RCLCPP_INFO(get_logger(),
              "fleet award %llu: %zu cluster(s) to %zu robot(s), %zu "
              "unassigned, %zu explored, %zu claim(s) released",
              static_cast<unsigned long long>(out.award->auction_id),
              assigned, out.award->bundles.size(), fleet_->lastUnassigned(),
              out.award->explored.size(),
              out.award->released_robot_ids.size());
}

void PlannerNode::relinkAerialHome(int robot_vertex_id) {
  if (robot_params_.type != mgg::RobotType::kAerialRobot) return;
  mgg::Vertex* home = findGlobalVertex(kHomeVertexId);
  if (home == nullptr || !global_graph_->inService(*home)) {
    home_link_status_ = "no home";
    return;
  }
  const auto key = std::make_tuple(
      static_cast<const mgg::GraphManager*>(global_graph_.get()),
      graph_revision_, map_revision_);
  if (key == home_link_key_) return;
  home_link_key_ = key;
  if (robot_vertex_id == kHomeVertexId) {
    home_link_status_ = "connected";
    return;
  }
  const mgg::ShortestPathsReport* report = tour_distances_.from(
      *global_graph_, graph_revision_, robot_vertex_id);
  if (report != nullptr &&
      std::isfinite(mgg::reachedDistance(*report, kHomeVertexId))) {
    home_link_status_ = "connected";
    return;
  }
  auto map_read = mapReadLease();
  const mgg::ExpandContext ctx = makeGlobalContext();
  // The same evidence Return Home asks of its goal (routeOverGlobalGraph).
  if (map_->getStaticStrictBoxStatus(
          home->state.head<3>() + robot_params_.center_offset,
          ctx.robot_box_size) != mgg::VoxelStatus::kFree) {
    home_link_status_ = "unreachable: home body not observed free";
    return;
  }
  mgg::ExpandGraphReport rep;
  mgg::expandGraphEdges(*global_graph_, home, rep, ctx);
  if (rep.num_edges_added == 0) {
    home_link_status_ = "unreachable: no admissible edge from home";
    return;
  }
  ++graph_revision_;
  home_link_key_ = std::make_tuple(
      static_cast<const mgg::GraphManager*>(global_graph_.get()),
      graph_revision_, map_revision_);
  const mgg::ShortestPathsReport* after = tour_distances_.from(
      *global_graph_, graph_revision_, robot_vertex_id);
  const bool reached =
      after != nullptr &&
      std::isfinite(mgg::reachedDistance(*after, kHomeVertexId));
  home_link_status_ = reached ? "relinked" : "unreachable: relinked elsewhere";
  RCLCPP_INFO(get_logger(),
              "aerial home (%.2f, %.2f, %.2f) relinked: +%d edge(s); %s",
              home->state.x(), home->state.y(), home->state.z(),
              rep.num_edges_added,
              reached ? "reached from the robot" : "still not reached");
}

namespace {
/// A JSON number, or null when it is not finite.
std::string jsonNumber(double value) {
  if (!std::isfinite(value)) return "null";
  char buf[48];
  std::snprintf(buf, sizeof(buf), "%.3f", value);
  return buf;
}
/// `text` as a JSON string, its quotes and backslashes escaped.
std::string jsonString(const std::string& text) {
  std::string out = "\"";
  for (const char c : text) {
    if (c == '"' || c == '\\') out += '\\';
    out += c;
  }
  return out + "\"";
}
}  // namespace

std::vector<double> PlannerNode::homeDistances(
    const std::vector<mgg::FrontierCluster>& clusters) {
  // The way back, from each representative to home: a no-go zone
  // may be left but not entered, so the way out from home can be open where
  // the way back is not. computeTourCosts has solved from each
  // representative under this key already.
  std::vector<double> distances(clusters.size(), mgg::kUnreachableCost);
  for (std::size_t i = 0; i < clusters.size(); ++i) {
    const mgg::ShortestPathsReport* report = tour_distances_.from(
        *global_graph_, graph_revision_, clusters[i].representative_vertex_id);
    if (report != nullptr) {
      distances[i] = mgg::reachedDistance(*report, kHomeVertexId);
    }
  }
  return distances;
}

mgg::TourBidData PlannerNode::ownTourBid() {
  mgg::TourBidData bid;
  bid.robot_id = static_cast<int>(planning_params_.robot_id);
  bid.auctioneer_id = fleet_->auctioneer(now().seconds());
  bid.pose = current_state_;
  bid.current_target = tour_planner_->target();
  bid.claim_stamp_s = tour_planner_->targetSince();
  bid.speed_mps = planning_params_.v_max;
  bid.reach_m = flight_reach_m_;
  if (const mgg::Vertex* home = findGlobalVertex(kHomeVertexId)) {
    bid.home = home->state.head<3>();
  }
  // §3.3 pool construction: the awarded clusters this robot's roadmap
  // shows explored.
  for (const mgg::FleetCluster& cluster : fleet_->lastAwardClusters()) {
    if (mgg::exploredInGraph(*global_graph_, cluster.position,
                             fleet_params_.cluster_merge_radius_m)) {
      bid.explored.push_back(cluster.id);
    }
  }
  if (global_graph_->getNumVertices() <= 1) return bid;
  std::vector<mgg::FrontierCluster> clusters = globalFrontierClusters();
  // Best gain first: what a peer would refuse as too large is cut from the
  // low-gain end.
  if (clusters.size() > mgg::kMaxBidClusters) {
    clusters.resize(mgg::kMaxBidClusters);
  }
  if (clusters.empty()) return bid;
  mgg::TourCostMatrix costs;
  if (mgg::Vertex* link = linkRobotToGlobalGraph()) {
    relinkAerialHome(link->id);
    costs = mgg::computeTourCosts(*global_graph_, graph_revision_,
                                  tour_distances_, link->id,
                                  current_state_[3], clusters,
                                  /*heading_weight=*/0.0);
    if (!droneExplorationV2()) {
      mgg::capTourCostsByReach(costs, homeDistances(clusters), flight_reach_m_);
    }
  } else {
    costs.from_robot.assign(clusters.size(), mgg::kUnreachableCost);
    costs.between.assign(clusters.size(),
                         std::vector<double>(clusters.size(),
                                             mgg::kUnreachableCost));
  }
  for (std::size_t i = 0; i < clusters.size(); ++i) {
    const mgg::FrontierCluster& c = clusters[i];
    bid.clusters.push_back({c.id, c.owner_robot_id, c.position, c.gain});
    bid.costs_from_pose.push_back(costs.from_robot[i]);
    for (std::size_t j = 0; j < clusters.size(); ++j) {
      bid.costs_between.push_back(i == j ? 0.0 : costs.between[i][j]);
    }
  }
  return bid;
}

mgg::CostEstimateFn PlannerNode::roadmapCostEstimate() {
  return [this](const Eigen::Vector3d& from, const Eigen::Vector3d& to) {
    const mgg::StateVec from_state(from.x(), from.y(), from.z(), 0.0);
    const mgg::StateVec to_state(to.x(), to.y(), to.z(), 0.0);
    mgg::Vertex* a = nullptr;
    mgg::Vertex* b = nullptr;
    if (!global_graph_->getNearestVertex(&from_state, &a) ||
        !global_graph_->getNearestVertex(&to_state, &b) || a == nullptr ||
        b == nullptr) {
      return mgg::kUnreachableCost;
    }
    const mgg::ShortestPathsReport* report =
        tour_distances_.from(*global_graph_, graph_revision_, a->id);
    if (report == nullptr) return mgg::kUnreachableCost;
    return mgg::reachedDistance(*report, b->id) +
           (from - a->state.head<3>()).norm() +
           (to - b->state.head<3>()).norm();
  };
}

mgg::ExploredFn PlannerNode::exploredByRoadmap() {
  return [this](const Eigen::Vector3d& position) {
    return mgg::exploredInGraph(*global_graph_, position,
                                fleet_params_.cluster_merge_radius_m);
  };
}

std::vector<Eigen::Vector3d> PlannerNode::fleetExclusions() {
  std::vector<Eigen::Vector3d> points;
  if (!fleet_) return points;
  for (const mgg::FleetCluster& c : fleet_->claimedByOthers(now().seconds())) {
    points.push_back(c.position);
  }
  for (const mgg::FleetCluster& c : fleet_->exploredElsewhere()) {
    points.push_back(c.position);
  }
  return points;
}

mgg::MolaMap::ReadLease PlannerNode::mapReadLease() const {
  return mola_map_ != nullptr ? mola_map_->acquireReadLease()
                              : mgg::MolaMap::ReadLease{};
}

void PlannerNode::setAcquiringObservations(bool acquiring) {
  const bool was = acquiring_observations_.exchange(acquiring);
  if (acquiring && (!was || bootstrap_started_ns_.load() == 0)) {
    bootstrap_started_ns_ = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
  }
}

void PlannerNode::publishPlanningStatus() {
  const auto stamp = std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
  std_msgs::msg::String status;
  const bool acquiring = acquiring_observations_.load();
  const auto planned = std::atomic_load(&last_planning_snapshot_);
  status.data = "{\"bootstrap_state\":" +
      jsonString(acquiring ? "acquiring observations" : "ready") +
      ",\"bootstrap_age_s\":" + jsonNumber(acquiring ?
          (stamp - bootstrap_started_ns_.load()) * 1e-9 : 0.0) +
      ",\"heartbeats_received\":" + std::to_string(heartbeats_received_.load()) +
      ",\"heartbeats_during_planning\":" + std::to_string(heartbeats_during_planning_.load()) +
      ",\"heartbeats_validated\":" + std::to_string(mola_map_ ? mola_map_->statRevalidationCount() : 0) +
      ",\"map_identity_changes\":" + std::to_string(map_identity_changes_.load()) +
      ",\"map_corrections\":" + std::to_string(map_corrections_.load()) +
      ",\"last_plan_component_id\":" + jsonString(planned ? planned->component_id : "") +
      ",\"last_plan_epoch\":" + std::to_string(planned ? planned->epoch : 0) +
      ",\"last_plan_geometry_revision\":" + jsonString(planned ? planned->geometry_revision : "") +
      ",\"map_authority_valid\":" + (mola_map_ && mola_map_->authorityValid() ? "true" : "false") +
      ",\"map_expiries\":" + std::to_string(mola_map_ ? mola_map_->expiryCount() : 0) +
      ",\"map_error\":" + jsonString(mola_map_ ? mola_map_->lastError() : "") +
      ",\"odometry_sample_age_s\":" + jsonNumber(odometry_sample_stamp_ns_.load() ?
          (now().nanoseconds() - odometry_sample_stamp_ns_.load()) * 1e-9 : NAN) +
      ",\"odometry_ingest_lag_s\":" + jsonNumber(odometry_ingest_lag_s_.load()) +
      ",\"planning_blocked\":" + (planning_blocked_.load() ? "true" : "false") +
      ",\"cancellations\":" + std::to_string(cancellations_.load()) + "}";
  planning_status_pub_->publish(status);
}

void PlannerNode::refreshMapRevision() {
  if (mola_map_ == nullptr) return;
  {
    std::lock_guard<std::mutex> lock(input_mutex_);
    if (latest_snapshot_) {
      mapping_snapshot_ = *latest_snapshot_;
      have_mapping_snapshot_ = true;
    }
  }
  if (const auto active = mola_map_->activeRequest()) {
    // Another component or epoch is another map: nothing checked against
    // the old one holds on it, and the graphs start again. A new
    // component_from_navigation alone (C-SLAM re-optimising where the
    // component lies in the planning frame) moves the same map rigidly:
    // the graphs move with it (followMapCorrection) and keep their place
    // in the map their edges were checked against. Resetting on it too
    // (mapvalid m8) wiped the drone's roadmap and flown trail seven times
    // in one SubT session (mgg-flown evidence, robot_4).
    const bool other_map =
        served_map_identity_ &&
        (served_map_identity_->component_id != active->component_id ||
         served_map_identity_->epoch != active->epoch);
    if (served_map_identity_ && !other_map &&
        !served_map_identity_->component_from_navigation.matrix().isApprox(
            active->component_from_navigation.matrix(), 1e-9)) {
      // p_component = T_old p_old = T_new p_new.
      followMapCorrection(active->component_from_navigation.inverse() *
                          served_map_identity_->component_from_navigation);
    }
    if (other_map) {
      global_graph_->reset();
      keyframe_chains_.clear();
      flown_trail_ = mgg::FlownTrail{};
      local_graph_->reset();
      global_graph_->setRobotId(static_cast<int>(planning_params_.robot_id));
      local_graph_->setRobotId(static_cast<int>(planning_params_.robot_id));
      ++graph_revision_;
      best_path_.clear();
      standing_start_xy_.reset();
      left_standing_start_ = false;
      bootstrap_started_ns_ = 0;
      setAcquiringObservations(true);
      ++map_identity_changes_;
    }
    served_map_identity_ = *active;
    mapping_snapshot_.component_id = active->component_id;
    mapping_snapshot_.epoch = active->epoch;
    mapping_snapshot_.graph_revision = active->graph_revision;
    mapping_snapshot_.geometry_revision = active->geometry_revision;
    mapping_snapshot_.source_stamp = rclcpp::Time(static_cast<int64_t>(active->source_stamp_ns));
    const Eigen::Quaterniond q(active->component_from_navigation.linear());
    auto& t = mapping_snapshot_.component_from_navigation;
    t.translation.x = active->component_from_navigation.translation().x();
    t.translation.y = active->component_from_navigation.translation().y();
    t.translation.z = active->component_from_navigation.translation().z();
    t.rotation.x = q.x(); t.rotation.y = q.y();
    t.rotation.z = q.z(); t.rotation.w = q.w();
    have_mapping_snapshot_ = true;
  }
  if (have_odometry_ && robot_params_.type == mgg::RobotType::kGroundRobot) {
    Eigen::Vector3d floor = current_state_.head<3>() + robot_params_.center_offset;
    floor.z() -= robot_params_.size.z() / 2.0;
    mola_map_->setFootprintGroundSupport(floor, robot_params_.size.head<2>(), current_state_[3]);
  }
  refreshCoverage();
  const std::uint64_t generation = mola_map_->activeGeneration();
  if (generation == observed_map_generation_) return;
  observed_map_generation_ = generation;
  ++map_revision_;
}

void PlannerNode::followMapCorrection(const Eigen::Isometry3d& delta) {
  const int own = static_cast<int>(planning_params_.robot_id);
  global_graph_->setEdgeRecertifier(
      [this](const mgg::Vertex& a, const mgg::Vertex& b, bool terrain_changed) {
        mgg::ExpandGraphReport report;
        // Own aerial roadmap edges have no height band: keep flown heights.
        // EGO enforces the execution band.
        return mgg::correctedRoadmapEdgeTraversable(
            makeGlobalContext(), a, b, terrain_changed, report);
      });
  const int moved = mgg::transformRoadmap(*global_graph_, own, delta);
  mgg::transformFlownTrail(flown_trail_, delta);
  robot_state_hist_.transform(delta);
  for (auto& chain : keyframe_chains_) {
    for (auto& pt : chain) pt = delta * pt;
  }
  // Neighbours' roadmaps are placed by their own transforms, and their
  // links to this robot's vertices were checked where those stood: cut
  // and merged again, with fresh links, when their transform or roadmap
  // next arrives (readmitQuarantinedNeighbours), as after a rebuild.
  int quarantined = 0;
  for (const auto& entry : neighbour_roadmaps_) {
    const auto merged = global_graph_->merged_graphs_.find(entry.first);
    if (merged != global_graph_->merged_graphs_.end() && merged->second &&
        !global_graph_->isQuarantined(entry.first)) {
      global_graph_->disconnectNeighbourGraph(entry.first);
      ++quarantined;
    }
    if (global_graph_->isQuarantined(entry.first)) {
      roadmaps_to_readmit_.insert(entry.first);
    }
  }
  // What was planned in the old placement is planned again.
  local_graph_->reset();
  local_graph_->setRobotId(own);
  discovery_committed_.reset();
  discovery_cluster_ids_ = {};
  best_path_.clear();
  ++graph_revision_;
  ++map_corrections_;
  const Eigen::Vector3d shift = delta.translation();
  RCLCPP_INFO(get_logger(),
              "map placement corrected: the global graph follows it (%d "
              "vertices moved by (%.2f, %.2f, %.2f), turned %.3f rad; %zu "
              "flown samples pending; %d neighbour roadmap(s) to merge "
              "again); %lu correction(s) so far",
              moved, shift.x(), shift.y(), shift.z(),
              std::atan2(delta.linear()(1, 0), delta.linear()(0, 0)),
              flown_trail_.pending.size(), quarantined,
              static_cast<unsigned long>(map_corrections_.load()));
}

bool PlannerNode::projectToDrivingHeight(mgg::StateVec& state) const {
  if (robot_params_.type != mgg::RobotType::kGroundRobot) return true;
  Eigen::Vector3d pos(state[0], state[1], state[2]);
  mgg::VoxelStatus status;
  const double ground_height = ground_->projectSample(pos, status);
  if (status != mgg::VoxelStatus::kOccupied) return false;
  state[0] = pos[0];
  state[1] = pos[1];
  state[2] = pos[2] - (ground_height - planning_params_.max_ground_height);
  return true;
}

bool PlannerNode::projectGoalToDrivingHeight(mgg::StateVec& state) const {
  if (robot_params_.type != mgg::RobotType::kGroundRobot) return true;
  Eigen::Vector3d pos(state[0], state[1], state[2]);
  mgg::VoxelStatus status;
  const double ground_height = ground_->projectGoal(pos, status);
  if (status != mgg::VoxelStatus::kOccupied) return false;
  state[0] = pos[0];
  state[1] = pos[1];
  state[2] = pos[2] - (ground_height - planning_params_.max_ground_height);
  return true;
}

mgg::StateVec PlannerNode::physicalAnchorAtDrivingHeight(
    const mgg::StateVec& base_pose) const {
  // The base sits half the body height above the floor it stands on; the
  // driving height is max_ground_height above that floor.
  mgg::StateVec anchor = base_pose;
  if (robot_params_.type == mgg::RobotType::kGroundRobot) {
    anchor[2] += planning_params_.max_ground_height - robot_params_.size[2] / 2.0;
  }
  return anchor;
}

bool PlannerNode::readOwnKeyframes(KeyframeTrajectory& trajectory,
                                   std::string& error) {
  if (keyframe_source_->read(trajectory, error)) {
    keyframe_read_error_logged_at_.reset();
    return true;
  }
  const auto now = std::chrono::steady_clock::now();
  if (!keyframe_read_error_logged_at_ ||
      std::chrono::duration<double>(now - *keyframe_read_error_logged_at_)
              .count() >= kKeyframeReadErrorPeriodS) {
    keyframe_read_error_logged_at_ = now;
    ++keyframe_read_errors_logged_;
    RCLCPP_ERROR(get_logger(),
                 "cannot read this robot's keyframes from %s: %s; without "
                 "them it has no standing start and no roadmap rebuild "
                 "(%d such errors logged)",
                 keyframe_source_->location().c_str(), error.c_str(),
                 keyframe_read_errors_logged_);
  }
  return false;
}

PlannerNode::StandingStartScope::StandingStartScope(PlannerNode& node) : node(node) {
  ++node.standing_start_scope_depth_;
}

PlannerNode::StandingStartScope::~StandingStartScope() {
  if (--node.standing_start_scope_depth_ == 0) {
    node.plan_standing_start_.reset();
    node.plan_own_body_known_free_.reset();
  }
}

std::optional<mgg::StandingStart> PlannerNode::standingStart() {
  if (standing_start_scope_depth_ == 0) return readStandingStart();
  if (!plan_standing_start_) plan_standing_start_.emplace(readStandingStart());
  return *plan_standing_start_;
}

std::optional<mgg::StandingStart> PlannerNode::readStandingStart() {
  standing_start_unread_keyframes_.clear();
  if (robot_params_.type != mgg::RobotType::kGroundRobot ||
      !standing_start_xy_ || !(hanging_root_edge_length_max_ > 0.0) ||
      keyframe_source_ == nullptr || !have_mapping_snapshot_) {
    return std::nullopt;
  }
  KeyframeTrajectory trajectory;
  std::string error;
  if (!readOwnKeyframes(trajectory, error)) {
    standing_start_unread_keyframes_ = keyframe_source_->location();
    return std::nullopt;
  }
  if (trajectory.poses.empty() ||
      trajectory.component_id != mapping_snapshot_.component_id ||
      trajectory.epoch != mapping_snapshot_.epoch) {
    return std::nullopt;
  }
  const Eigen::Isometry3d navigation_from_component = navigationFromComponent();
  const Eigen::Vector2d home =
      (navigation_from_component * trajectory.poses.front().translation())
          .head<2>();
  for (const Eigen::Isometry3d& pose : trajectory.poses) {
    if (((navigation_from_component * pose.translation()).head<2>() - home)
            .norm() >= kStandingStartMoveM) {
      // The robot has left its start, whatever odometry says since.
      standing_start_xy_.reset();
      left_standing_start_ = true;
      return std::nullopt;
    }
  }
  if ((current_state_.head<2>() - home).norm() >= kStandingStartMoveM) {
    return std::nullopt;
  }
  // Round where it stood, the blind disk of its first scans: not where it
  // has crept to since, whose ground its lidar could see.
  return mgg::StandingStart{*standing_start_xy_, hanging_root_edge_length_max_};
}

bool PlannerNode::standingStartGoalAdmissible(const mgg::StateVec& goal) {
  auto arrival = goal;
  arrival[3] = mgg::kUnknownTurnHeading;
  const auto standing = standingStart();
  return !standing || standing->admitsGoal(goal.head<2>(), reach_distance_) ||
         mgg::observedArrivalDisk(*map_, robot_params_, planning_params_, arrival,
                                  reach_distance_);
}

Eigen::Isometry3d PlannerNode::navigationFromComponent() const {
  const auto& t = mapping_snapshot_.component_from_navigation.translation;
  const auto& q = mapping_snapshot_.component_from_navigation.rotation;
  Eigen::Isometry3d component_from_navigation = Eigen::Isometry3d::Identity();
  component_from_navigation.linear() =
      Eigen::Quaterniond(q.w, q.x, q.y, q.z).normalized().toRotationMatrix();
  component_from_navigation.translation() = Eigen::Vector3d(t.x, t.y, t.z);
  return component_from_navigation.inverse();
}

std::vector<Eigen::Vector3d> PlannerNode::selectionExclusions() {
  if (have_coordination_exclusions_ &&
      secondsSince(coordination_exclusions_received_) <=
          reservation_exclusion_ttl_s_) {
    return coordination_exclusions_;
  }
  return {};
}

mgg::RecomputeGainFn PlannerNode::globalFrontierGain() {
  return [this](mgg::Vertex& vertex) {
    if (vertex.robot_id != static_cast<int>(planning_params_.robot_id)) {
      auto& gain = vertex.vol_gain;
      const bool aerial_owner = robot_params_.type == mgg::RobotType::kGroundRobot &&
          std::find(aerial_peer_robot_ids_.begin(), aerial_peer_robot_ids_.end(),
                    vertex.robot_id) != aerial_peer_robot_ids_.end();
      gain.is_frontier = gain.is_frontier && !vertex.locally_explored && !aerial_owner;
      // The shared scorer feeds greedy repositioning, tour clusters and
      // fleet offers. Never re-check flight-altitude evidence as a ground
      // pose: its height band would be measured around the ceiling too.
      if (aerial_owner && vertex.type == mgg::VertexType::kFrontier) {
        vertex.type = mgg::VertexType::kUnvisited;
      }
      gain.gain = gain.is_frontier
          ? std::max(0, gain.num_unknown_voxels) * planning_params_.unknown_voxel_gain +
            std::max(0, gain.num_free_voxels) * planning_params_.free_voxel_gain +
            std::max(0, gain.num_occupied_voxels) * planning_params_.occupied_voxel_gain
          : 0.0;
      return;
    }
    // v2 own gains come only from ray-verified selector exports. Preserve
    // their historical evidence outside the rolling window; never rescore
    // them with the legacy volumetric model. Peer owner evidence above is
    // still subject to its existing locally-explored/ownership rules.
    if (droneExplorationV2()) return;
    // Upstream scored global frontiers against the world-fixed global bound
    // (computeVolumetricGainRayModelNoBound, rrg.cpp:3767). This port centres
    // its gain volume on the robot every cycle, so a frontier a street away
    // would count nothing; centre it on the frontier while it is scored.
    const RestoreScope restore_space(global_space_);
    global_space_.setCenter(vertex.state, /*use_extension=*/true);
    mgg::computeVolumetricGain(vertex.state, vertex.vol_gain,
                               makeGainContext());
  };
}

// ---------------------------------------------------------------------------
// Inputs

void PlannerNode::onOdometry(nav_msgs::msg::Odometry::ConstSharedPtr msg) {
  const mgg::StateVec state = fromPoseMsg(msg->pose.pose);
  if (!state.allFinite()) {
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                         "ignoring non-finite odometry");
    return;
  }
  recordCoverageOdometry(msg);
  const auto received = std::chrono::steady_clock::now();
  {
    std::lock_guard<std::mutex> lock(input_mutex_);
    if (latest_odometry_ &&
        rclcpp::Time(msg->header.stamp) < rclcpp::Time(latest_odometry_->header.stamp)) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                           "ignoring odometry older than latest accepted state");
      return;
    }
    latest_odometry_ = msg;
    latest_odometry_received_ = received;
    odometry_sample_stamp_ns_ = rclcpp::Time(msg->header.stamp).nanoseconds();
  }
  odometry_ingest_lag_s_.store(
      std::chrono::duration<double>(std::chrono::steady_clock::now() - received).count());
  // Ingestion only: applying odometry can expand the graph. The planner's
  // maintenance timer and request admission drain this slot on planner threads.
}

void PlannerNode::applyLatestOdometry() {
  if (mgg::planning_cancelled) {
    applyLatestOdometryImpl();
    return;
  }
  const auto generation = request_generation_.load();
  mgg::PlanningCancellationScope cancellation([this, generation] {
    return generation != request_generation_.load();
  });
  try {
    applyLatestOdometryImpl();
  } catch (const mgg::PlanningInterrupted&) {
    ++cancellations_;
    ++graph_revision_;
  }
}

void PlannerNode::applyLatestOdometryImpl() {
  nav_msgs::msg::Odometry::ConstSharedPtr msg;
  std::chrono::steady_clock::time_point received;
  {
    std::lock_guard<std::mutex> lock(input_mutex_);
    msg = latest_odometry_;
    received = latest_odometry_received_;
  }
  if (!msg || msg == applied_odometry_) return;
  applied_odometry_ = msg;
  const auto stamp_ns = rclcpp::Time(msg->header.stamp).nanoseconds();
  const mgg::StateVec state = fromPoseMsg(msg->pose.pose);
  last_odometry_stamp_ns_ = stamp_ns;
  current_state_ = state;
  if (!left_standing_start_) {
    if (!standing_start_xy_) standing_start_xy_ = state.head<2>();
    if ((state.head<2>() - *standing_start_xy_).norm() >= kStandingStartMoveM) {
      standing_start_xy_.reset();
      left_standing_start_ = true;
    }
  }
  have_odometry_ = true;
  last_odometry_received_ = received;

  auto map_read = mapReadLease();
  refreshMapRevision();
  seedGlobalGraph();
  if (home_state_wait_started_) return;
  // On start, or after the graph was lost, it holds only its seed.
  if (ownGlobalVertices() <= 1) {
    rebuildGlobalGraphFromKeyframes(RoadmapRebuildTrigger::kSeedOnly,
                                    "the global graph holds only its seed");
  }
  ingestOdometryIntoGlobalGraph();
}

void PlannerNode::onMappingSnapshot(
    mgg_msgs::msg::MappingSnapshot::ConstSharedPtr msg) {
  static const std::regex kDigest("^[0-9a-fA-F]{64}$");
  const auto& t = msg->component_from_navigation.translation;
  const auto& q = msg->component_from_navigation.rotation;
  const double q_norm = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
  if (msg->component_id.empty() ||
      !std::regex_match(msg->geometry_revision, kDigest) ||
      msg->source_stamp.sec < 0 || msg->source_stamp.nanosec >= 1000000000u ||
      !std::isfinite(t.x) || !std::isfinite(t.y) || !std::isfinite(t.z) ||
      !std::isfinite(q_norm) || std::abs(q_norm - 1.0) > 1e-4) {
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
                         "ignoring invalid mapping snapshot");
    return;
  }
  Eigen::Isometry3d component_from_navigation = Eigen::Isometry3d::Identity();
  component_from_navigation.linear() =
      Eigen::Quaterniond(q.w, q.x, q.y, q.z).normalized().toRotationMatrix();
  component_from_navigation.translation() = Eigen::Vector3d(t.x, t.y, t.z);
  {
    std::lock_guard<std::mutex> lock(input_mutex_);
    const auto active = mola_map_->activeRequest();
    const bool changed = latest_snapshot_
        ? latest_snapshot_->component_id != msg->component_id || latest_snapshot_->epoch != msg->epoch
        : active && (active->component_id != msg->component_id || active->epoch != msg->epoch);
    if (changed) {
      bootstrap_started_ns_ = 0;
      setAcquiringObservations(true);
    }
    latest_snapshot_ = msg;
  }
  ++heartbeats_received_;
  if (request_active_.load()) ++heartbeats_during_planning_;
  const std::string prior_error = mola_map_->lastError();
  if (!prior_error.empty()) {
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
                         "MOLA map unavailable: %s", prior_error.c_str());
  }
  const std::uint64_t source_stamp_ns =
      static_cast<std::uint64_t>(msg->source_stamp.sec) * 1000000000ull +
      msg->source_stamp.nanosec;
  std::lock_guard<std::mutex> fence(cancellation_mutex_);
  mgg::MolaSnapshotRequest snapshot{msg->component_id, msg->epoch,
      msg->graph_revision, msg->geometry_revision, source_stamp_ns,
      component_from_navigation};
  if (msg->deployment_transform_available && msg->solution_available &&
      !msg->deployment_frame.empty() && msg->solution_optimizer >= 0 &&
      msg->solution_origin >= 0 &&
      static_cast<std::uint64_t>(msg->solution_optimizer) <= UINT32_MAX &&
      static_cast<std::uint64_t>(msg->solution_origin) <= UINT32_MAX) {
    const auto& dt = msg->deployment_from_component.translation;
    const auto& dq = msg->deployment_from_component.rotation;
    const Eigen::Quaterniond rotation(dq.w, dq.x, dq.y, dq.z);
    const Eigen::Vector3d translation(dt.x, dt.y, dt.z);
    if (translation.allFinite() && rotation.coeffs().allFinite() &&
        std::abs(rotation.norm() - 1.0) < 1e-5) {
      snapshot.deployment_from_component.linear() = rotation.normalized().toRotationMatrix();
      snapshot.deployment_from_component.translation() = translation;
      snapshot.coverage_revision = mgg::CoverageRevision{
          msg->deployment_frame, msg->epoch, msg->solution_clock,
          msg->graph_revision, static_cast<std::uint32_t>(msg->solution_optimizer),
          static_cast<std::uint32_t>(msg->solution_origin)};
    }
  }
  mola_map_->requestSnapshot(snapshot);
}

void PlannerNode::onCoordinationExclusions(
    geometry_msgs::msg::PoseArray::ConstSharedPtr msg) {
  if (msg->header.frame_id != world_frame_) {
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
                         "ignoring coordination exclusions in frame '%s'",
                         msg->header.frame_id.c_str());
    return;
  }
  std::vector<Eigen::Vector3d> centers;
  centers.reserve(msg->poses.size());
  for (const auto& pose : msg->poses) {
    const auto& p = pose.position;
    if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
                           "ignoring invalid coordination exclusions");
      return;
    }
    centers.emplace_back(p.x, p.y, p.z);
  }
  const std::lock_guard<std::recursive_mutex> lock(planner_mutex_);
  coordination_exclusions_ = std::move(centers);
  coordination_exclusions_received_ = std::chrono::steady_clock::now();
  have_coordination_exclusions_ = true;
}

void PlannerNode::onNoGoZones(
    geometry_msgs::msg::PoseArray::ConstSharedPtr msg) {
  if (msg->header.frame_id != world_frame_) {
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
                         "ignoring no-go zones in frame '%s'",
                         msg->header.frame_id.c_str());
    return;
  }
  std::vector<Eigen::Vector2d> centres;
  centres.reserve(msg->poses.size());
  for (const auto& pose : msg->poses) {
    if (std::isfinite(pose.position.x) && std::isfinite(pose.position.y)) {
      centres.emplace_back(pose.position.x, pose.position.y);
    }
  }
  const std::lock_guard<std::recursive_mutex> lock(planner_mutex_);
  if (mola_map_ != nullptr) {
    mola_map_->setNoGoDiscs(centres, planning_params_.no_go_radius_m);
  }
  if (centres != no_go_zones_) {
    no_go_zones_ = std::move(centres);
    refreshNoGoZones();
    updateSelectorExclusions();
    // Route costs change with the edges the searches leave out.
    ++graph_revision_;
    RCLCPP_INFO(get_logger(), "%zu no-go zone(s) of %.2f m radius",
                no_go_zones_.size(), planning_params_.no_go_radius_m);
  }
}

void PlannerNode::onNoGoDiscs(
    geometry_msgs::msg::PoseArray::ConstSharedPtr msg) {
  if (msg->header.frame_id != world_frame_) {
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
                         "ignoring no-go discs in frame '%s' (expected '%s')",
                         msg->header.frame_id.c_str(), world_frame_.c_str());
    return;
  }
  std::vector<Eigen::Vector2d> centres;
  std::vector<double> reaches;
  for (const auto& pose : msg->poses) {
    const auto& p = pose.position;
    // Reject the whole replacement, never silently drop a malformed margin.
    if (!std::isfinite(p.x) || !std::isfinite(p.y) ||
        !std::isfinite(p.z) || p.z <= 0.0) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
                           "invalid no-go disc: need finite XY and a positive "
                           "finite centre-line reach in position.z; keeping previous set");
      return;
    }
    centres.emplace_back(p.x, p.y);
    reaches.push_back(p.z);
  }
  const std::lock_guard<std::recursive_mutex> lock(planner_mutex_);
  if (mola_map_ != nullptr) mola_map_->setNoGoCentreLineDiscs(centres, reaches);
  if (centres != no_go_disc_centres_ || reaches != no_go_disc_reaches_) {
    no_go_disc_centres_ = std::move(centres);
    no_go_disc_reaches_ = std::move(reaches);
    refreshNoGoZones();
    updateSelectorExclusions();
    ++graph_revision_;
  }
}

void PlannerNode::onScoutingExclusions(
    geometry_msgs::msg::PoseArray::ConstSharedPtr msg) {
  const std::lock_guard<std::recursive_mutex> lock(planner_mutex_);
  if (msg->header.frame_id != world_frame_) {
    ++scouting_counters_.messages_wrong_frame;
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
                         "ignoring scouting exclusions in frame '%s' (expected "
                         "'%s'); keeping the set in force",
                         msg->header.frame_id.c_str(), world_frame_.c_str());
    return;
  }
  std::vector<Eigen::Vector2d> centres;
  std::vector<double> reaches;
  for (const auto& pose : msg->poses) {
    const auto& p = pose.position;
    if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z) ||
        p.z <= 0.0) {
      ++scouting_counters_.messages_invalid;
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
                           "invalid scouting exclusion: need finite XY and a "
                           "positive finite centre-line reach in position.z; "
                           "keeping the set in force");
      return;
    }
    centres.emplace_back(p.x, p.y);
    reaches.push_back(p.z);
  }
  ++scouting_counters_.messages_accepted;
  scouting_exclusions_received_ = std::chrono::steady_clock::now();
  if (centres == scouting_exclusion_centres_ &&
      reaches == scouting_exclusion_reaches_) {
    return;
  }
  scouting_exclusion_centres_ = std::move(centres);
  scouting_exclusion_reaches_ = std::move(reaches);
  scouting_zones_.set(scouting_exclusion_centres_, scouting_exclusion_reaches_);
  updateSelectorExclusions();
  // The tour's candidates change: solve again.
  ++tour_assignment_version_;
  publishScoutingRevision();
  RCLCPP_INFO(get_logger(), "%zu scouting exclusion(s)",
              scouting_exclusion_centres_.size());
}

void PlannerNode::publishScoutingRevision() {
  if (robot_params_.type != mgg::RobotType::kAerialRobot) return;
  std_msgs::msg::UInt64 revision;
  revision.data = ++scouting_revision_;
  scouting_revision_pub_->publish(revision);
}

void PlannerNode::refreshScoutingExclusions() {
  if (scouting_exclusion_centres_.empty() ||
      secondsSince(scouting_exclusions_received_) <= scouting_exclusion_ttl_s_) {
    return;
  }
  scouting_exclusion_centres_.clear();
  scouting_exclusion_reaches_.clear();
  scouting_zones_.set({}, std::vector<double>{});
  updateSelectorExclusions();
  ++scouting_counters_.lapsed;
  ++tour_assignment_version_;
  publishScoutingRevision();
  RCLCPP_WARN(get_logger(),
              "scouting exclusions lapsed: none received for %.1f s",
              scouting_exclusion_ttl_s_);
}

void PlannerNode::setupSelectorDriver() {
  const auto params = loadSelectorParams(*this);
  const auto& selector = params.selector;
  const auto& window = params.window;
  const auto& size = window.window_size_m;
  try {
    selector_driver_ = std::make_unique<DroneSelectorDriver>(
        *this, world_frame_, selector, window);
  } catch (const std::invalid_argument& error) {
    throw std::invalid_argument(
        std::string("viewpoint_selector: ") + error.what() +
        " (handover_distance_m, v_max_mps and yaw_rate_max_rps must be set)");
  }
  selector_export_timer_ = create_timer(std::chrono::seconds(2),
      [this] { exportSelectorFrontiersTick(); }, callback_group_);
  RCLCPP_INFO(get_logger(),
              "viewpoint selector in '%s': window %.1f x %.1f x %.1f m at "
              "%.2f m, handover %.2f m, v_max %.2f m/s, yaw rate %.2f rad/s",
              world_frame_.c_str(), size[0], size[1], size[2],
              window.resolution, selector.handover_distance_m,
              selector.v_max_mps, selector.yaw_rate_max_rps);
}

void PlannerNode::updateSelectorExclusions() {
  if (selector_driver_) selector_driver_->setExclusions(scouting_zones_, no_go_);
}

bool PlannerNode::scoutingPathAdmissible(const std::vector<mgg::StateVec>& path) {
  if (scouting_zones_.empty() || path.empty()) return true;
  std::vector<Eigen::Vector3d> points;
  points.reserve(path.size());
  for (const mgg::StateVec& state : path) points.push_back(state.head<3>());
  if (scouting_zones_.pathAdmissible(points)) return true;
  ++scouting_counters_.paths_refused;
  return false;
}

bool PlannerNode::scoutingExcludes(const Eigen::Vector3d& p) const {
  return !scouting_zones_.empty() && scouting_zones_.inside(p);
}

void PlannerNode::refreshNoGoZones() {
  // A centre line kept out of the reach keeps the body out of the disc.
  const Eigen::Vector3d box = robot_params_.getPlanningSize();
  auto centres = no_go_zones_;
  std::vector<double> reaches(centres.size(), planning_params_.no_go_radius_m +
                               0.5 * std::max(box.x(), box.y()));
  centres.insert(centres.end(), no_go_disc_centres_.begin(), no_go_disc_centres_.end());
  reaches.insert(reaches.end(), no_go_disc_reaches_.begin(), no_go_disc_reaches_.end());
  no_go_.set(std::move(centres), std::move(reaches));
}

bool PlannerNode::noGoAdmissible(const std::vector<mgg::StateVec>& path) {
  refreshNoGoZones();
  if (no_go_.empty() || path.empty()) return true;
  std::vector<Eigen::Vector3d> points;
  points.reserve(path.size());
  for (const mgg::StateVec& state : path) points.push_back(state.head<3>());
  return no_go_.pathAdmissible(points);
}

bool PlannerNode::noGoBlocksEdge(const mgg::Vertex& a,
                                 const mgg::Vertex& b) const {
  return noGoBlocksSegment(a.state.head<3>(), b.state.head<3>());
}

bool PlannerNode::noGoBlocksSegment(const Eigen::Vector3d& from,
                                    const Eigen::Vector3d& to) const {
  return !no_go_.empty() &&
         no_go_.blocksEdge(from, to, current_state_.head<3>());
}

bool PlannerNode::globalEdgeBlocked(const mgg::Vertex& a,
                                    const mgg::Vertex& b) {
  return noGoBlocksEdge(a, b);
}

void PlannerNode::onNeighbourTransforms(
    tf2_msgs::msg::TFMessage::ConstSharedPtr msg) {
  const std::lock_guard<std::recursive_mutex> lock(planner_mutex_);
  const auto now = std::chrono::steady_clock::now();
  for (const auto& t : msg->transforms) {
    if (t.header.frame_id != world_frame_) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
                           "ignoring neighbour transform from '%s', not our "
                           "planning frame '%s'",
                           t.header.frame_id.c_str(), world_frame_.c_str());
      continue;
    }
    const auto& p = t.transform.translation;
    const auto& q = t.transform.rotation;
    const Eigen::Quaterniond rotation(q.w, q.x, q.y, q.z);
    if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z) ||
        !rotation.coeffs().allFinite() ||
        std::abs(rotation.norm() - 1.0) > 1e-3) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
                           "ignoring an invalid neighbour transform to '%s'",
                           t.child_frame_id.c_str());
      continue;
    }
    Eigen::Isometry3d t_ours_theirs = Eigen::Isometry3d::Identity();
    t_ours_theirs.linear() = rotation.normalized().toRotationMatrix();
    t_ours_theirs.translation() = Eigen::Vector3d(p.x, p.y, p.z);
    neighbour_transforms_[t.child_frame_id] = {t_ours_theirs, now};
  }
  readmitQuarantinedNeighbours();
}

void PlannerNode::readmitQuarantinedNeighbours() {
  if (roadmaps_to_readmit_.empty()) return;
  for (auto it = roadmaps_to_readmit_.begin();
       it != roadmaps_to_readmit_.end();) {
    const int robot = *it;
    const auto frame = neighbour_frames_.find(robot);
    const auto roadmap = neighbour_roadmaps_.find(robot);
    if (frame == neighbour_frames_.end() ||
        roadmap == neighbour_roadmaps_.end()) {
      // Nothing cached to merge again: the next roadmap received merges.
      ++it;
      continue;
    }
    if (!refreshNeighbourTransform(robot, frame->second)) {
      ++it;
      continue;
    }
    auto map_read = mapReadLease();
    const mgg::MergeResult r = mergeNeighbourRoadmap(roadmap->second);
    if (!r.merged || global_graph_->isQuarantined(robot)) {
      ++it;
      RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 30000,
                           "robot %d's transform returned, but its roadmap "
                           "joins ours nowhere yet: it stays quarantined",
                           robot);
    } else {
      it = roadmaps_to_readmit_.erase(it);
      RCLCPP_INFO(get_logger(),
                  "robot %d's transform returned: its quarantined roadmap is "
                  "merged again (+%d edges)",
                  robot, r.edges_added);
    }
  }
}

std::string PlannerNode::completionWithheld() const {
  const std::size_t outstanding =
      std::max<std::size_t>(roadmaps_to_readmit_.size(),
                            static_cast<std::size_t>(
                                global_graph_->numQuarantined()));
  if (outstanding > 0) {
    return std::to_string(outstanding) +
           " neighbour roadmap(s) quarantined until their transforms return";
  }
  if (global_search_cut_short_) {
    return "the global search was cut short by its time budget";
  }
  if (global_frontier_not_routed_) {
    return "the global search found a frontier it could not route to";
  }
  return "";
}

bool PlannerNode::refreshNeighbourTransform(int sender,
                                            const std::string& sender_frame) {
  if (neighbour_pose_source_ != "topic") return true;
  const auto found = neighbour_transforms_.find(sender_frame);
  if (found == neighbour_transforms_.end() ||
      std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                    found->second.received)
              .count() > neighbour_transform_ttl_s_) {
    poses_->clearTransform(sender);
    return false;
  }
  poses_->setTransform(sender, found->second.t_ours_theirs);
  return true;
}

void PlannerNode::withdrawUnplacedNeighbours() {
  for (const auto& [robot, frame] : neighbour_frames_) {
    if (refreshNeighbourTransform(robot, frame)) continue;
    if (global_graph_->isQuarantined(robot) ||
        global_graph_->vertex_by_robot_id_.count(robot) == 0) {
      continue;
    }
    // Its roadmap was placed with a transform that is no longer current,
    // whether or not it is joined to ours: quarantined until a current one
    // places it again.
    const int cut = global_graph_->disconnectNeighbourGraph(robot);
    roadmaps_to_readmit_.insert(robot);
    ++graph_revision_;
    RCLCPP_INFO(get_logger(),
                "robot %d's transform was withdrawn: its roadmap is "
                "quarantined (%d edges cut) until it is placed again",
                robot, cut);
  }
}

mgg::ReceiverPlatform PlannerNode::receiverPlatform() const {
  mgg::ReceiverPlatform platform;
  platform.type = robot_params_.type;
  if (robot_params_.type == mgg::RobotType::kGroundRobot) {
    platform.driving_height = planning_params_.max_ground_height;
    platform.max_step_height = planning_params_.max_step_height;
    platform.max_inclination = planning_params_.max_inclination;
    if (map_) platform.map_resolution = map_->getResolution();
  }
  return platform;
}

mgg::MergeResult PlannerNode::mergeNeighbourRoadmap(
    const mgg::GraphExchange& incoming) {
  if (home_state_wait_started_) return {};
  const mgg::ExpandContext ctx = makeContext(false);
  const bool aerial = robot_params_.type == mgg::RobotType::kAerialRobot;
  Eigen::Isometry3d peer_transform = Eigen::Isometry3d::Identity();
  int sender = -1;
  if (aerial && !incoming.vertices.empty()) {
    refreshMapRevision();
    sender = incoming.vertices.front().robot_id;
    if (poses_->getRobotTransform(sender, peer_transform)) {
      const auto cached = aerial_merge_cache_.find(sender);
      if (cached != aerial_merge_cache_.end()) {
        const auto& old = cached->second;
        if (old.graph.lock() == global_graph_ && old.map == map_.get() &&
            old.map_revision == map_revision_ && !global_graph_->isQuarantined(sender) &&
            old.transform.matrix().isApprox(peer_transform.matrix(), 0.0) &&
            old.body_size == ctx.robot_box_size && old.center_offset == robot_params_.center_offset &&
            sameRoadmapSnapshot(old.snapshot, incoming)) {
          mgg::MergeResult unchanged;
          unchanged.merged = old.merged;
          return unchanged;
        }
      }
    }
  }
  // Peers occupy the roadmap only at search time, as for keyframe rebuilds.
  // For v2 ground and non-MOLA aerial roadmaps, topological merging must work
  // even when full 3D maps are NOT shared across robots: reject known occupied
  // walls/obstacles and out-of-band floor jumps, but admit unknown space so
  // peer roadmaps join immediately upon receiving a relative transform.
  const double rendezvous_radius = aerial ? (mola_map_ ? 5.0 : 8.0) : 5.0;
  const auto admissible = [this, &ctx, aerial, rendezvous_radius](
                              const Eigen::Vector3d& from,
                              const Eigen::Vector3d& to) {
    if (aerial) {
      if (mola_map_) {
        return map_->getStaticStrictPathStatus(from + robot_params_.center_offset,
                                                to + robot_params_.center_offset,
                                                ctx.robot_box_size) ==
               mgg::VoxelStatus::kFree;
      }
      if ((to - from).norm() > rendezvous_radius + 1e-6) return false;
      return map_->getPathStatus(from + robot_params_.center_offset,
                                 to + robot_params_.center_offset,
                                 ctx.robot_box_size,
                                 /*stop_at_unknown_voxel=*/false) !=
             mgg::VoxelStatus::kOccupied;
    }
    std::vector<Eigen::Vector3d> projected;
    const auto status = ground_->getProjectedEdgeStatus(
        from, to, ctx.robot_box_size, true, projected, false);
    if (status == mgg::ProjectedEdgeStatus::kAdmissible) return true;
    // Map-independent graph sharing: when the floor between two robots has not
    // been observed by this robot (maps not shared), allow local topological
    // merge (<= 3.5 m planar, same floor level) across unknown space as long as
    // no known occupied obstacle blocks the body.
    const bool unmapped =
        status == mgg::ProjectedEdgeStatus::kUnknown ||
        status == mgg::ProjectedEdgeStatus::kHanging ||
        status == mgg::ProjectedEdgeStatus::kGroundUnobserved;
    if (unmapped &&
        (to.head<2>() - from.head<2>()).norm() <= 3.5 + 1e-6 &&
        std::abs(to.z() - from.z()) <= 1.5 &&
        map_->getPathStatus(from + robot_params_.center_offset,
                            to + robot_params_.center_offset,
                            ctx.robot_box_size,
                            /*stop_at_unknown_voxel=*/false) !=
            mgg::VoxelStatus::kOccupied) {
      return true;
    }
    return false;
  };

  const int edges_before = global_graph_->getNumEdges();
  const mgg::MergeResult r = mgg::mergeNeighbourGraph(
      *global_graph_, incoming, *poses_, admissible, rendezvous_radius,
      receiverPlatform());
  if (r.vertices_added > 0 || global_graph_->getNumEdges() != edges_before ||
      r.vertices_replaced > 0 ||
      r.neighbour_restarted) {
    ++graph_revision_;
  }
  if (aerial && sender >= 0 && !r.transform_unavailable &&
      global_graph_->neighbour_placements_.count(sender) > 0) {
    aerial_merge_cache_[sender] = {incoming, global_graph_, map_.get(), map_revision_,
                                   peer_transform, ctx.robot_box_size,
                                   robot_params_.center_offset, r.merged};
  }
  return r;
}

void PlannerNode::onNeighbourGraph(mgg_msgs::msg::Graph::ConstSharedPtr msg) {
  if (msg->vertices.empty()) return;
  const int sender = msg->vertices.front().robot_id;
  if (sender == static_cast<int>(planning_params_.robot_id)) return;

  // Merging reads the map to decide reachability and writes the global graph.
  const std::lock_guard<std::recursive_mutex> lock(planner_mutex_);
  auto map_read = mapReadLease();
  // The graph is in the sender's planning frame, which names the transform.
  neighbour_frames_[sender] = msg->header.frame_id;
  withdrawUnplacedNeighbours();

  // Communication range filter: robots must be within direct radio range.
  Eigen::Isometry3d t_ours_theirs = Eigen::Isometry3d::Identity();
  if (poses_->getRobotTransform(sender, t_ours_theirs)) {
    const auto& last_v = msg->vertices.back();
    const Eigen::Vector3d their_latest(last_v.pose.position.x,
                                       last_v.pose.position.y,
                                       last_v.pose.position.z);
    const Eigen::Vector3d their_world = t_ours_theirs * their_latest;
    const double dist = (their_world - current_state_.head<3>()).norm();
    if (communication_range_ > 0.0 && dist > communication_range_) {
      return;
    }
  }

  const mgg::GraphExchange incoming = fromGraphMsg(*msg);
  neighbour_roadmaps_[sender] = incoming;
  // Ground coordinates cannot be aerial rendezvous, so an aerial robot ignores
  // ground peers; aerial peers share their 3D roadmaps with other aerial robots.
  const bool sender_is_aerial =
      std::find(aerial_peer_robot_ids_.begin(), aerial_peer_robot_ids_.end(),
                sender) != aerial_peer_robot_ids_.end();
  if (robot_params_.type == mgg::RobotType::kAerialRobot && !sender_is_aerial)
    return;
  const mgg::MergeResult r = mergeNeighbourRoadmap(incoming);
  if (r.merged && !global_graph_->isQuarantined(sender)) {
    roadmaps_to_readmit_.erase(sender);
  }

  if (r.transform_unavailable) {
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
                         "roadmap from robot %d ('%s') dropped: no %s "
                         "transform to it",
                         sender, msg->header.frame_id.c_str(),
                         neighbour_pose_source_ == "topic"
                             ? "current neighbour_transforms"
                             : "neighbour_offsets");
    return;
  }
  if (r.neighbour_restarted) {
    RCLCPP_INFO(get_logger(),
                "robot %d restarted its roadmap; the old one was cut out",
                sender);
  }
  if (r.vertices_replaced > 0) {
    RCLCPP_INFO(get_logger(),
                "robot %d's transform moved: %d merged vertices re-placed",
                sender, r.vertices_replaced);
  }
  if (r.edges_too_steep > 0) {
    RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 30000,
                         "robot %d: %d roadmap edge(s) beyond this robot's "
                         "step and grade limits not taken over",
                         sender, r.edges_too_steep);
  }
  if (r.newly_connected) {
    if (poses_->getRobotTransform(sender, t_ours_theirs) &&
        !incoming.vertices.empty()) {
      const Eigen::Vector3d their_world =
          t_ours_theirs * incoming.vertices.front().state.head<3>();
      recent_merges_.push_back(
          {now(), sender, current_state_.head<3>(), their_world});
    }
    publishMarkers();
    RCLCPP_INFO(get_logger(),
                "*** Swarm Graph Merge: Connected with robot %d (+%d vertices, +%d edges) ***",
                sender, r.vertices_added, r.edges_added);
  } else if (r.vertices_added > 0) {
    publishMarkers();
    RCLCPP_INFO(get_logger(),
                "roadmap update from robot %d: +%d new vertices, +%d edges",
                sender, r.vertices_added, r.edges_added);
  }
}

// ---------------------------------------------------------------------------
// The global graph between cycles

void PlannerNode::seedGlobalGraph() {
  if (!have_odometry_) return;
  if (global_graph_->getNumVertices() == 0) {
    if (robot_params_.type == mgg::RobotType::kAerialRobot &&
        aerial_home_height_m_ > 0.0 && !latest_flight_state_ &&
        !home_seeded_) {
      const auto now_time = now();
      if (!home_state_wait_started_ ||
          home_state_wait_started_->nanoseconds() == 0) {
        home_state_wait_started_ = now_time;
        // Before the first /clock, zero is not a deadline anchor. Either
        // odometry or the timer can first see valid time: re-arm the timer
        // from that non-zero anchor, rather than let its old expiry win.
        if (now_time.nanoseconds() != 0 && home_state_wait_timer_) {
          home_state_wait_timer_->reset();
        }
      }
      if ((now_time - *home_state_wait_started_).seconds() <
          aerial_home_state_wait_s_) {
        if (!home_state_wait_timer_ || home_state_wait_timer_->is_canceled()) {
          home_state_wait_timer_ = create_timer(
              std::chrono::duration<double>(aerial_home_state_wait_s_),
              [this]() {
                const std::lock_guard<std::recursive_mutex> lock(planner_mutex_);
                auto map_read = mapReadLease();
                seedGlobalGraph();
              }, callback_group_);
        }
        return;
      }
      RCLCPP_WARN(get_logger(),
                  "timed out waiting for %s after %.2f s; seeding home at "
                  "the pose, unlifted",
                  flight_state_sub_->get_topic_name(), aerial_home_state_wait_s_);
    }
    home_state_wait_started_.reset();
    if (home_state_wait_timer_) home_state_wait_timer_->cancel();
    // A lone root is a landmark, not a traversability claim: capture it from
    // the current odometry (after the bounded flight_state wait, if needed).
    // Until the map shows ground under it no edge attaches to it.
    // A drone SwarmDeck reports landed stands on its pad, where its box
    // meets the floor and no edge joins it: home is aerial_home_height_m
    // over it, where it takes off to. Without that report (timed out, or a
    // planner restarted in flight) home is where the drone is.
    // That is decided at the first seed only. A later one follows a map
    // reset (another component or epoch), usually in flight: vertex 0 is
    // where the drone is until the keyframe rebuild puts home back,
    // and that rebuild still lifts the pad its keyframes start on. Taking
    // the in-flight state then put home back on the pad, unlifted, its
    // box in the floor (mgg-flown evidence, robot_4).
    const bool first_seed = !home_seeded_;
    if (first_seed) {
      home_seeded_landed_ =
          robot_params_.type == mgg::RobotType::kAerialRobot &&
          aerial_home_height_m_ > 0.0 &&
          latest_flight_state_ == std::string(kFlightStateLanded);
      home_seeded_on_timeout_ =
          robot_params_.type == mgg::RobotType::kAerialRobot &&
          aerial_home_height_m_ > 0.0 && !latest_flight_state_;
      home_seed_pose_ = current_state_;
    } else {
      home_seeded_on_timeout_ = false;
    }
    home_seeded_ = true;
    mgg::StateVec root_state = current_state_;
    if (first_seed && home_seeded_landed_) {
      root_state[2] += aerial_home_height_m_;
    }
    global_root_supported_ = projectToDrivingHeight(root_state);
    if (!global_root_supported_) {
      root_state = physicalAnchorAtDrivingHeight(current_state_);
    }
    auto* root = new mgg::Vertex(0, root_state);
    root->robot_id = static_cast<int>(planning_params_.robot_id);
    root->type = mgg::VertexType::kVisited;
    root->is_hanging = !global_root_supported_;
    global_graph_->addVertex(root);
    last_state_marker_ = current_state_;
    last_state_marker_global_ = current_state_;
    ++graph_revision_;
    RCLCPP_INFO(get_logger(),
                "global graph seeded at (%.2f, %.2f, %.2f)%s%s", root_state[0],
                root_state[1], root_state[2],
                global_root_supported_ ? "" : " (awaiting mapped support)",
                !first_seed ? " (after a map reset)"
                : home_seeded_landed_
                    ? " (landed: aerial_home_height_m over the pad)"
                    : "");
    return;
  }
  if (global_root_supported_ || !map_->getStatus()) return;
  // The home coordinate stays put; only its height follows the ground once
  // the ground is seen.
  auto root_it = global_graph_->vertices_map_.find(0);
  if (root_it == global_graph_->vertices_map_.end() ||
      root_it->second == nullptr) {
    return;
  }
  mgg::StateVec supported_root = root_it->second->state;
  if (!projectToDrivingHeight(supported_root)) return;
  if (!global_graph_->updateVertexState(0, supported_root)) return;
  root_it->second->is_hanging = false;
  global_root_supported_ = true;
  ++graph_revision_;
  RCLCPP_INFO(get_logger(),
              "global graph root support observed at (%.2f, %.2f, %.2f)",
              supported_root[0], supported_root[1], supported_root[2]);
}

std::size_t PlannerNode::ownGlobalVertices() const {
  const auto own = global_graph_->vertex_by_robot_id_.find(
      static_cast<int>(planning_params_.robot_id));
  return own == global_graph_->vertex_by_robot_id_.end() ? 0
                                                          : own->second.size();
}

bool PlannerNode::globalGraphReaches(const mgg::StateVec& state) const {
  std::vector<mgg::Vertex*> near;
  mgg::StateVec query = state;
  if (!global_graph_->getNearestVertices(
          &query, planning_params_.edge_length_max, &near)) {
    return false;
  }
  const int own = static_cast<int>(planning_params_.robot_id);
  return std::any_of(near.begin(), near.end(),
                     [this, own](const mgg::Vertex* vertex) {
                       return vertex != nullptr && vertex->robot_id == own &&
                              global_graph_->inService(*vertex);
                     });
}

bool PlannerNode::rebuildGlobalGraphFromKeyframes(
    RoadmapRebuildTrigger trigger, const char* why,
    const std::function<mgg::Vertex*(mgg::GraphManager&)>& link_what_failed) {
  if (home_state_wait_started_ || keyframe_source_ == nullptr ||
      !have_mapping_snapshot_ ||
      !map_->getStatus()) {
    return false;
  }
  const int slot = static_cast<int>(trigger);
  const auto now = std::chrono::steady_clock::now();
  if (roadmap_rebuild_attempted_[slot] &&
      secondsSince(last_roadmap_rebuild_attempt_[slot]) <
          roadmap_rebuild_min_interval_s_) {
    return false;
  }
  roadmap_rebuild_attempted_[slot] = true;
  last_roadmap_rebuild_attempt_[slot] = now;
  KeyframeTrajectory trajectory;
  std::string error;
  if (!readOwnKeyframes(trajectory, error)) {
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 30000,
                         "global graph not rebuilt (%s): %s", why,
                         error.c_str());
    return false;
  }
  if (trajectory.component_id != mapping_snapshot_.component_id ||
      trajectory.epoch != mapping_snapshot_.epoch) {
    RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 30000,
        "global graph not rebuilt (%s): the keyframes are of %s epoch %lu, "
        "the map in service is %s epoch %lu",
        why, trajectory.component_id.c_str(),
        static_cast<unsigned long>(trajectory.epoch),
        mapping_snapshot_.component_id.c_str(),
        static_cast<unsigned long>(mapping_snapshot_.epoch));
    return false;
  }
  // The same keyframes on the same map rebuild the same graph.
  const std::string inputs = trajectory.component_id + "/" +
                             std::to_string(trajectory.epoch) + "/" +
                             std::to_string(trajectory.revision) + "/" +
                             std::to_string(map_revision_);
  if (inputs == last_roadmap_rebuild_inputs_[slot]) return false;
  last_roadmap_rebuild_inputs_[slot] = inputs;

  // T_navigation_keyframe = T_component_navigation^-1 T_component_keyframe,
  // the same transform that places the map in the planning frame.
  const Eigen::Isometry3d navigation_from_component = navigationFromComponent();
  // Roll and pitch are kept: where the robot tipped, the map may show
  // nothing to tip on.
  std::vector<mgg::TrajectoryKeyframe> keyframes;
  keyframes.reserve(trajectory.poses.size());
  for (const Eigen::Isometry3d& pose : trajectory.poses) {
    const Eigen::Isometry3d keyframe = navigation_from_component * pose;
    const Eigen::Matrix3d r = keyframe.linear();
    mgg::TrajectoryKeyframe entry;
    entry.pose = mgg::StateVec(keyframe.translation().x(),
                               keyframe.translation().y(),
                               keyframe.translation().z(),
                               std::atan2(r(1, 0), r(0, 0)));
    entry.roll = std::atan2(r(2, 1), r(2, 2));
    entry.pitch = std::atan2(-r(2, 0), std::hypot(r(2, 1), r(2, 2)));
    keyframes.push_back(entry);
  }
  // The first keyframe is where the drone started. It is lifted as the
  // seed was, and only when the seed was: home seeded landed was its pad.
  // A planner started in flight cannot tell where its keyframes began.
  if (home_seeded_landed_ && !keyframes.empty()) {
    keyframes.front().pose[2] += aerial_home_height_m_;
  }
  // Keep continuous non-tipped keyframe polylines in navigation frame so fast
  // topological guidance never splits into islands when voxel quantization
  // refuses an edge along a ramp or doorway the robot already drove through.
  {
    keyframe_chains_.clear();
    const bool check_tilt =
        robot_params_.type == mgg::RobotType::kGroundRobot &&
        planning_params_.max_footprint_tilt > 0.0;
    std::vector<Eigen::Vector3d> chain;
    for (std::size_t i = 0; i < keyframes.size(); ++i) {
      const auto& kf = keyframes[i];
      const Eigen::Vector3d pos = kf.pose.head<3>();
      const bool tipped =
          check_tilt &&
          std::hypot(kf.roll, kf.pitch) > planning_params_.max_footprint_tilt;
      if (!pos.allFinite() || tipped) {
        if (!chain.empty()) {
          keyframe_chains_.push_back(std::move(chain));
          chain.clear();
        }
        continue;
      }
      if (chain.empty()) {
        chain.push_back(pos);
        continue;
      }
      const double step = (pos - chain.back()).norm();
      if (step > 4.0) {
        keyframe_chains_.push_back(std::move(chain));
        chain.clear();
        chain.push_back(pos);
      } else if (step >= 0.4 || i + 1 == keyframes.size()) {
        chain.push_back(pos);
      }
    }
    if (!chain.empty()) keyframe_chains_.push_back(std::move(chain));
  }

  auto rebuilt = std::make_shared<mgg::GraphManager>();
  rebuilt->setRobotId(static_cast<int>(planning_params_.robot_id));
  mgg::RoadmapRebuildParams params = roadmap_rebuild_params_;
  params.vertex_spacing = global_vertex_spacing_;
  const mgg::RoadmapRebuildReport report = mgg::rebuildRoadmapFromTrajectory(
      *rebuilt, keyframes, makeGlobalContext(), params);
  if (!report.home_supported) {
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 30000,
                         "global graph not rebuilt (%s): no mapped ground "
                         "under the home keyframe at (%.2f, %.2f, %.2f)",
                         why, keyframes.front().pose.x(),
                         keyframes.front().pose.y(), keyframes.front().pose.z());
    return false;
  }
  mgg::Vertex* linked = nullptr;
  if (link_what_failed) {
    linked = link_what_failed(*rebuilt);
    if (linked == nullptr) {
      RCLCPP_WARN(get_logger(),
                  "global graph kept (%s): the graph rebuilt from %d "
                  "keyframes does not link it either (%d vertices, %d "
                  "components)",
                  why, report.keyframes, rebuilt->getNumVertices(),
                  report.components);
      return false;
    }
  }
  rebuilt->setEdgeBlocked([this](const mgg::Vertex& a, const mgg::Vertex& b) {
    return globalEdgeBlocked(a, b);
  });
  std::string loses_home;
  if (robot_params_.type == mgg::RobotType::kAerialRobot) {
    loses_home = rebuildLosesHome(
        *global_graph_, *rebuilt, linked,
        static_cast<int>(planning_params_.robot_id),
        std::min(roadmap_rebuild_params_.link_radius,
                 planning_params_.edge_length_max));
  }
  if (!loses_home.empty()) {
    ++roadmap_rebuilds_refused_;
    RCLCPP_WARN(get_logger(),
                "global graph kept (%s): the graph rebuilt from %d keyframes "
                "%s (%d vertices, %d components, home's %d vertices); %d "
                "rebuild(s) refused so far",
                why, report.keyframes, loses_home.c_str(),
                rebuilt->getNumVertices(), report.components,
                report.home_component_vertices, roadmap_rebuilds_refused_);
    return false;
  }
  // Neighbours whose roadmap the old graph held, joined or quarantined.
  for (const auto& entry : neighbour_roadmaps_) {
    const auto merged = global_graph_->merged_graphs_.find(entry.first);
    if ((merged != global_graph_->merged_graphs_.end() && merged->second) ||
        global_graph_->isQuarantined(entry.first)) {
      roadmaps_to_readmit_.insert(entry.first);
    }
  }
  global_graph_ = rebuilt;
  // The flown trail's breadcrumbs were the old graph's; its samples still
  // waiting join the rebuilt one.
  flown_trail_.head_vertex_id = -1;
  flown_trail_.vertices_added = 0;
  global_root_supported_ = true;
  last_state_marker_ = current_state_;
  ++graph_revision_;
  ++roadmap_rebuilds_;
  // The rebuilt graph holds no neighbour roadmap: every one the old graph
  // held, joined or quarantined, is merged again from its cached copy, now
  // where its transform is current and when it returns otherwise (review
  // r0, I-7); until then exploration is not complete.
  readmitQuarantinedNeighbours();
  static const char* const kRefusals[8] = {
      "", "steep", "occupied", "unknown", "hanging", "cross slope",
      "footprint plane", "ground unobserved"};
  std::string refusals;
  const auto add_refusals = [&refusals](int count, const char* reason) {
    if (count == 0) return;
    if (!refusals.empty()) refusals += ", ";
    refusals += std::to_string(count) + " " + reason;
  };
  for (int s = 1; s < 8; ++s) {
    add_refusals(report.chain_refusals_by_status[s], kRefusals[s]);
  }
  add_refusals(report.chain_refusals_tilted, "tipped");
  const mgg::Vertex* home = global_graph_->getVertex(0);
  RCLCPP_INFO(get_logger(),
              "global graph rebuilt from %d keyframes (%s): home at (%.2f, "
              "%.2f, %.2f); %d vertices (%d beside their keyframe, %d "
              "keyframes without ground, %d tipped, %d spots without room), "
              "%d edges; "
              "along the track %d kept, %d refused%s%s%s, %d gaps; %d "
              "links; %d components, home's %d vertices; revision %lu; "
              "%.0f ms",
              report.keyframes, why, home->state.x(), home->state.y(),
              home->state.z(), report.vertices, report.offset_vertices,
              report.unsupported_keyframes, report.tilted_keyframes,
              report.boxed_vertices,
              global_graph_->getNumEdges(), report.chain_edges,
              report.chain_edges_refused, refusals.empty() ? "" : " (",
              refusals.c_str(), refusals.empty() ? "" : ")",
              report.chain_gaps, report.link_edges, report.components,
              report.home_component_vertices,
              static_cast<unsigned long>(trajectory.revision),
              1000.0 * report.elapsed_s);
  return true;
}

void PlannerNode::advanceFlownTrail(bool sample_pose) {
  if (robot_params_.type != mgg::RobotType::kAerialRobot || !have_odometry_ ||
      global_graph_->getNumVertices() == 0) {
    return;
  }
  mgg::FlownTrailParams params;
  params.spacing_m = global_vertex_spacing_;
  params.merge_radius_m = 0.5 * global_vertex_spacing_;
  const double now_s = 1e-9 * static_cast<double>(last_odometry_stamp_ns_);
  const bool sampled =
      sample_pose &&
      mgg::sampleFlownPose(flown_trail_, current_state_, now_s, params);
  const int discarded = mgg::trimFlownTrail(flown_trail_, params, now_s);
  if (discarded > 0) {
    RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 5000,
        "flown trail broken: %d pending sample(s) discarded before certification "
        "(limit %d samples / %.0f s), map %s",
        discarded, params.max_pending, params.patience_s,
        map_->getStatus() ? "available" : "unavailable");
  }
  if (flown_trail_.pending.empty() || !map_->getStatus()) return;
  if (sample_pose && !sampled && discarded == 0 &&
      map_revision_ == flown_trail_map_revision_) {
    return;
  }
  flown_trail_map_revision_ = map_revision_;
  const int vertices = global_graph_->getNumVertices();
  const int edges = global_graph_->getNumEdges();
  const mgg::FlownTrailReport report = mgg::addFlownBreadcrumbs(
      *global_graph_, flown_trail_, makeGlobalContext(), params, now_s);
  if (global_graph_->getNumVertices() != vertices ||
      global_graph_->getNumEdges() != edges) {
    ++graph_revision_;
  }
  if (report.expired > 0 || report.capped > 0) {
    RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 5000,
        "flown trail broken: %d sample(s) given up (their sweep not observed "
        "free within %.0f s, or more than %d waiting), %d past the %d-vertex "
        "cap; the next sample joins the global graph where it can",
        report.expired, params.patience_s, params.max_pending, report.capped,
        params.max_vertices);
  }
  if (report.added > 0 || report.joined > 0) {
    RCLCPP_INFO_THROTTLE(
        get_logger(), *get_clock(), 5000,
        "flown trail: +%d breadcrumb(s), %d on existing vertices, %d joined "
        "anew; %zu waiting for the map; %d added in all (%d vertices, %d "
        "edges)",
        report.added, report.merged, report.joined,
        flown_trail_.pending.size(), flown_trail_.vertices_added,
        global_graph_->getNumVertices(), global_graph_->getNumEdges());
  }
}

void PlannerNode::ingestOdometryIntoGlobalGraph() {
  if (!have_odometry_ || global_graph_->getNumVertices() == 0) return;
  // Wherever the drone flies, by whatever it was sent: not only the
  // exploration paths, which teleoperation, an operator's goal or Return
  // Home never add.
  advanceFlownTrail(/*sample_pose=*/true);
  const bool add_state =
      (current_state_.head<3>() - last_state_marker_.head<3>()).norm() >=
      kOdoUpdateMinLength;
  const bool record_state =
      (current_state_.head<3>() - last_state_marker_global_.head<3>())
          .norm() >= kMinLength;
  if (!add_state && !record_state) return;

  // rrg.cpp:5247 to 5268: the robot's state joins the graph wired to every
  // reachable neighbour. Not before the home anchor has mapped support:
  // until then the root is a landmark no edge may attach to.
  if (add_state && global_root_supported_ && map_->getStatus()) {
    mgg::StateVec state = current_state_;
    bool linked = false;
    if (projectToDrivingHeight(state)) {
      mgg::Vertex new_vertex(-1, state);
      mgg::ExpandGraphReport rep;
      mgg::expandGraph(*global_graph_, new_vertex, rep, makeGlobalContext());
      if (rep.status == mgg::ExpandGraphStatus::kSuccess) {
        linked = true;
        ++graph_revision_;
      }
    }
    // In v2 guidance modes (ground and full 3D drone), keep the global
    // topological backbone continuous along the physically traversed odometry
    // trail during active guidance sessions or over observed floor even when
    // sparse observations cause expandGraph() to refuse an edge. Never bridge
    // teleports (> 2.5 m) or known occupied obstacles.
    if (!linked && (objectiveRouteIsGuidance() || droneExplorationV2())) {
      mgg::StateVec topo_state = current_state_;
      const bool ground_robot =
          robot_params_.type == mgg::RobotType::kGroundRobot;
      const bool floor_observed =
          !ground_robot || projectToDrivingHeight(topo_state);
      const bool active_guidance = !guidance_.mode().session_id.empty();
      if (floor_observed || active_guidance) {
        if (ground_robot && !floor_observed) {
          topo_state = physicalAnchorAtDrivingHeight(current_state_);
        }
        const int own = static_cast<int>(planning_params_.robot_id);
        std::vector<std::pair<double, mgg::Vertex*>> nearby_own;
        const auto own_it = global_graph_->vertex_by_robot_id_.find(own);
        if (own_it != global_graph_->vertex_by_robot_id_.end()) {
          for (const auto& [vid, v] : own_it->second) {
            (void)vid;
            if (v == nullptr || !global_graph_->inService(*v)) continue;
            const double d = (v->state.head<3>() - topo_state.head<3>()).norm();
            if (d <= 2.5 && (!ground_robot ||
                             std::abs(v->state[2] - topo_state[2]) <= 1.2)) {
              nearby_own.emplace_back(d, v);
            }
          }
        }
        std::sort(nearby_own.begin(), nearby_own.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        const Eigen::Vector3d probe_box =
            Eigen::Vector3d::Constant(std::max(0.05, map_->getResolution()));
        if (!nearby_own.empty() && nearby_own.front().first >= 0.35 &&
            map_->getPathStatus(nearby_own.front().second->state.head<3>(),
                                topo_state.head<3>(), probe_box,
                                /*stop_at_unknown_voxel=*/false) !=
                mgg::VoxelStatus::kOccupied) {
          mgg::Vertex* parent_v = nearby_own.front().second;
          const double step_d = nearby_own.front().first;
          auto* v = new mgg::Vertex(global_graph_->generateVertexID(), topo_state);
          v->robot_id = own;
          v->type = mgg::VertexType::kVisited;
          v->parent = parent_v;
          v->distance = parent_v->distance + step_d;
          parent_v->children.push_back(v);
          global_graph_->addVertex(v);
          global_graph_->addEdge(parent_v, v, step_d);
          // Close topological loops to up to 3 other nearby own vertices <= 2.0 m.
          int extra = 0;
          for (std::size_t i = 1; i < nearby_own.size() && extra < 3; ++i) {
            if (nearby_own[i].first > 2.0) break;
            mgg::Vertex* other = nearby_own[i].second;
            if (map_->getPathStatus(other->state.head<3>(), topo_state.head<3>(),
                                    probe_box, /*stop_at_unknown_voxel=*/false) !=
                mgg::VoxelStatus::kOccupied) {
              global_graph_->addEdge(other, v, nearby_own[i].first);
              ++extra;
            }
          }
          ++graph_revision_;
        }
      }
    }
  }
  if (add_state) last_state_marker_ = current_state_;

  // rrg.cpp:5270 to 5290: record the state and apply event E1.
  if (record_state) {
    robot_state_hist_.addState(current_state_);
    mgg::StateVec state = current_state_;
    global_graph_->updateVertexTypeInRange(state, kUpdateRadius);
    last_state_marker_global_ = current_state_;
  }
}

void PlannerNode::expandGlobalGraphTimerCallback() {
  const auto generation = request_generation_.load();
  std::unique_lock<std::recursive_mutex> lock(planner_mutex_, std::try_to_lock);
  if (!lock.owns_lock()) return;
  mgg::PlanningCancellationScope cancellation([this, generation] {
    return generation != request_generation_.load();
  });
  try {
    mgg::planningCheckpoint();
    expandGlobalGraphTimerCallbackImpl();
  } catch (const mgg::PlanningInterrupted&) {
    ++cancellations_;
    ++graph_revision_;
  }
}

void PlannerNode::expandGlobalGraphTimerCallbackImpl() {
  const std::lock_guard<std::recursive_mutex> lock(planner_mutex_);
  applyLatestOdometry();
  auto map_read = mapReadLease();
  refreshMapRevision();
  refreshCoverageSkeleton();
  if (droneExplorationV2() && !coverage_drone_session_.empty())
    emitCoverageProgress(coverage_drone_session_, coverage_drone_active_.load());
  if (coverage_) return;
  if (planner_trigger_count_ == 0 || home_state_wait_started_) return;
  if (!have_odometry_ || !map_->getStatus()) return;
  // Skip unchanged graph, map and pose inputs after a completed pass.
  if (graph_revision_ == expansion_graph_revision_ &&
      map_revision_ == expansion_map_revision_ &&
      (current_state_.head<3>() - expansion_state_.head<3>()).norm() <
          kOdometryStillM) {
    return;
  }
  expansion_graph_revision_ = graph_revision_;
  expansion_map_revision_ = map_revision_;
  expansion_state_ = current_state_;

  const mgg::GlobalGraphExpansionReport report = mgg::expandGlobalGraph(
      *global_graph_, makeGlobalContext(), random_sampler_, robot_state_hist_,
      globalFrontierGain(), mgg::kGlobalGraphUpdateTimeBudget);
  global_space_.setCenter(current_state_, /*use_extension=*/true);
  if (report.vertices_added > 0) ++graph_revision_;
  if (report.vertices_added > 0 || report.edges_added > 0) {
    RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 5000,
                         "global graph expansion: +%d vertices, +%d edges "
                         "(%d vertices, %d edges)",
                         report.vertices_added, report.edges_added,
                         global_graph_->getNumVertices(),
                         global_graph_->getNumEdges());
  }
}

void PlannerNode::addFrontiers() {
  if (local_graph_->getNumVertices() < 2 ||
      global_graph_->getNumVertices() == 0) {
    return;
  }
  const int before = global_graph_->getNumVertices();
  // Upstream's kRangeCheck and kUpdateRadius (rrg.cpp:2447) were 1 m and 3 m
  // for an SMB whose trajectory was sampled every metre; scale them with the
  // trajectory spacing so a foot-bot configuration keeps the same proportions.
  const mgg::FrontierAdditionReport report = mgg::addFrontiers(
      *global_graph_, *local_graph_, makeGlobalContext(),
      [this, owner_gain = globalFrontierGain()](mgg::Vertex& vertex) {
        owner_gain(vertex);
        if (vertex.robot_id == static_cast<int>(planning_params_.robot_id) ||
            vertex.locally_explored) return;
        // addFrontiers calls this for peers only near the new local graph,
        // where this robot has fresh observations. Preserve owner counts.
        const RestoreScope restore_space(global_space_);
        global_space_.setCenter(vertex.state, /*use_extension=*/true);
        mgg::VolumetricGain local_gain;
        mgg::computeVolumetricGain(vertex.state, local_gain, makeGainContext());
        if (!local_gain.is_frontier) {
          vertex.locally_explored = true;
          vertex.vol_gain.is_frontier = false;
          vertex.vol_gain.gain = 0.0;
        }
      },
      global_vertex_spacing_, 1.0 * global_vertex_spacing_,
      3.0 * global_vertex_spacing_);
  global_space_.setCenter(current_state_, /*use_extension=*/true);
  if (global_graph_->getNumVertices() != before) ++graph_revision_;
  RCLCPP_INFO(get_logger(),
              "global graph: %d frontier(s) re-checked, %d demoted, %d "
              "peer frontier(s) left to their owners; %d local "
              "frontier(s) in %d cluster(s), %d path(s) added (%d vertices, "
              "%d edges)",
              report.global_frontiers_rechecked,
              report.global_frontiers_demoted,
              report.global_frontiers_left_to_owners, report.local_frontiers,
              report.clusters, report.paths_added,
              global_graph_->getNumVertices(), global_graph_->getNumEdges());
}

// ---------------------------------------------------------------------------
// Paths

bool PlannerNode::groundPathAdmissible(const mgg::PathType& points) const {
  if (robot_params_.type != mgg::RobotType::kGroundRobot) return true;
  // Serialized coordinates must be finite; terrain admission is exclusively
  // the native-length projected-ground window, not adjacent pose grade.
  for (const auto& point : points) {
    if (!point.allFinite()) return false;
  }
  mgg::planningCheckpoint();
  const Eigen::Vector3d* physical_root =
      planning_terrain_root_ && !points.empty() &&
              (points.front() - *planning_terrain_root_).norm() <= 1e-6
          ? &*planning_terrain_root_ : nullptr;
  return ground_ == nullptr || ground_->groundStepsAdmissible(points, physical_root);
}

void PlannerNode::capturePlanningTerrainRoot() {
  planning_terrain_root_.reset();
  if (robot_params_.type != mgg::RobotType::kGroundRobot || ground_ == nullptr) return;
  mgg::StateVec root = current_state_;
  if (!projectToDrivingHeight(root)) {
    planning_terrain_root_ = physicalAnchorAtDrivingHeight(current_state_).head<3>();
  }
}

bool PlannerNode::groundPosePairsAdmissible(
    const std::vector<geometry_msgs::msg::Pose>& poses) const {
  mgg::PathType points;
  points.reserve(poses.size());
  for (const auto& pose : poses) {
    points.emplace_back(pose.position.x, pose.position.y, pose.position.z);
  }
  return groundPathAdmissible(points);
}

void PlannerNode::shortcutAndResample(std::vector<mgg::StateVec>& path,
                                      const mgg::PathOkFn& turns_ok,
                                      bool lattice_route) {
  path_shortcut_from_ = static_cast<int>(path.size());
  path_shortcut_corners_ = path_shortcut_from_;
  path_shortcut_to_ = path_shortcut_from_;
  if (path.size() <= 2) {
    std::vector<geometry_msgs::msg::Pose> poses;
    for (const auto& state : path) poses.push_back(toPoseMsg(state));
    if (!groundPosePairsAdmissible(poses)) path.clear();
    return;
  }
  // What comes out of a graph is a walk along its edges: it steps between
  // vertices and reads as a staircase even across open floor. ROS 1 ran every
  // path it returned through improveFreePath and interpolatePath
  // (rrg.cpp:4160, 4176).
  //
  // Shortcut first, then resample. The other order interpolates points that
  // are about to be discarded, and leaves the corners the shortcut removed
  // still bent.
  // The plan's own projection, sharing ground lookups between the leaps
  // the pass tries; the map is held still by the caller's lease.
  mgg::GroundProjection shortcut_ground(*map_, planning_params_, true);
  shortcut_ground.setStandingStart(standingStart());
  mgg::ExpandContext ctx = makeContext();
  ctx.ground = &shortcut_ground;
  if (!lattice_route) {
    ctx.unknown_body_above_center.reset();
    ctx.standing_body.reset();
    ctx.own_body_known_free.reset();
  }
  const bool stop_at_unknown = !lattice_route || ctx.stop_at_unknown ||
                               !ctx.allow_unknown_lattice_body;
  const auto segment_free = [this, &ctx, stop_at_unknown](
                                const Eigen::Vector3d& from,
                                const Eigen::Vector3d& to) {
    // stop_at_unknown_voxel is true: a shortcut may only cross space already
    // known to be free. Upstream passes false here (rrg.cpp:4610), which
    // treats unknown space as passable; that is survivable there because its
    // shortcut only ever collapses a node when the segment leading to it is
    // under half a metre. Applied to a general shortcut it is not: a partly
    // explored map is mostly unknown, so every candidate line qualifies and
    // the path collapses to a straight run through whatever has not been
    // seen yet. A ground robot's segment also follows the terrain (steps,
    // inclination) as every graph edge does. Nor may it cross a no-go zone
    // the route went round.
    if (noGoBlocksSegment(from, to)) return false;
    // An exploration path's shortcut keeps to the scouting exclusions too.
    if (exploration_route_ && !scouting_zones_.empty() &&
        scouting_zones_.blocksEdge(from, to, current_state_.head<3>())) {
      return false;
    }
    if (robot_params_.type == mgg::RobotType::kGroundRobot) {
      return mgg::groundShortcutSegmentAdmissible(ctx, from, to,
                                                  stop_at_unknown);
    }
    return map_->getStrictPathStatus(from + robot_params_.center_offset,
                                      to + robot_params_.center_offset,
                                      ctx.robot_box_size) ==
           mgg::VoxelStatus::kFree;
  };
  mgg::PathType points;
  points.reserve(path.size());
  for (const mgg::StateVec& s : path) points.push_back(s.head(3));
  const mgg::PathType unshortcut = points;
  const bool unshortcut_ok = turns_ok && turns_ok(unshortcut);
  const mgg::PathOkFn admissible = [&](const mgg::PathType& trial) {
    return !unshortcut_ok || turns_ok(trial);
  };
  // The same bounded clearance measure as lattice selection; per-call
  // caching cannot outlive the map's read lease or retain transient
  // obstacles.
  mgg::SegmentClearanceFn clearance;
  if (robot_params_.type == mgg::RobotType::kGroundRobot &&
      planning_params_.path_clearance_margin > 0.0) {
    clearance = [&](const Eigen::Vector3d& a, const Eigen::Vector3d& b) {
      return shortcut_ground.segmentClearance(a, b, ctx.robot_box_size);
    };
  }
  // The route as it will be sent: resampled at path_interpolation_distance
  // and, for a ground robot, each new pose at driving height over the
  // ground under it, as the leap's check projected it (a straight line
  // between a floor pose and a deck pose cuts under a ramp's crest).
  const auto resample = [&](const mgg::PathType& corners) {
    mgg::PathType resampled;
    if (!(planning_params_.path_interpolation_distance > 0.0) ||
        !mgg::interpolatePath(corners,
                              planning_params_.path_interpolation_distance,
                              resampled) ||
        resampled.size() < 2) {
      return corners;
    }
    // interpolatePath stops short of the last point by up to one step; the
    // route ends where it was planned to, which for an objective is the
    // exact goal.
    if ((resampled.back() - corners.back()).norm() > 1e-6) {
      resampled.push_back(corners.back());
    }
    if (robot_params_.type == mgg::RobotType::kGroundRobot) {
      for (std::size_t i = 1; i + 1 < resampled.size(); ++i) {
        const bool corner = std::any_of(
            corners.begin(), corners.end(), [&](const Eigen::Vector3d& c) {
              return (c - resampled[i]).norm() < 1e-9;
            });
        if (corner) continue;
        Eigen::Vector3d probe = resampled[i];
        mgg::VoxelStatus status = mgg::VoxelStatus::kUnknown;
        const double below = shortcut_ground.projectSample(probe, status);
        if (status == mgg::VoxelStatus::kOccupied) {
          resampled[i].z() -= below - planning_params_.max_ground_height;
        }
      }
    }
    return resampled;
  };
  // Leaps are judged on the route they make as it will be sent: resampling
  // moves where each turn's measuring window ends.
  const mgg::PathOkFn sent_admissible = [&](const mgg::PathType& trial) {
    return admissible(resample(trial));
  };
  points = robot_params_.type == mgg::RobotType::kGroundRobot
      ? mgg::shortcutPathKeepingClearance(points, segment_free, sent_admissible, clearance)
      : mgg::shortcutPath(points, segment_free, admissible);
  path_shortcut_corners_ = static_cast<int>(points.size());
  points = resample(points);
  // Resampling moves where each turn's measuring window ends, so the route
  // is checked again as it will be sent.
  if (!admissible(points)) {
    points = unshortcut;
    path_shortcut_corners_ = static_cast<int>(points.size());
    ++shortcut_turn_reverts_;
    RCLCPP_WARN(get_logger(),
                "shortcut route fails turn checks; sent unshortcut (%d so far)",
                shortcut_turn_reverts_);
  }
  // The route as sent keeps MGG's native step contract over the ground
  // under every segment (groundPathAdmissible). A shortcut leap is checked
  // at the native edge spacing only and may cross a column between its
  // samples: then the route as it came, and if that fails too, no route
  // (ground12 review P1-1).
  if (robot_params_.type == mgg::RobotType::kGroundRobot && !groundPathAdmissible(points)) {
    points = unshortcut;
    path_shortcut_corners_ = static_cast<int>(points.size());
    if (!groundPathAdmissible(points)) {
      RCLCPP_WARN(get_logger(),
                  "route refused: a sent segment crosses ground that breaks the "
                  "step/inclination contract");
      path.clear();
      path_shortcut_to_ = 0;
      return;
    }
  }
  path_shortcut_to_ = static_cast<int>(points.size());

  // Rebuild the states, keeping each point's heading pointing along the path
  // it is now on rather than along the edge it came from.
  std::vector<mgg::StateVec> rebuilt;
  rebuilt.reserve(points.size());
  for (size_t i = 0; i < points.size(); ++i) {
    const Eigen::Vector3d& here = points[i];
    const Eigen::Vector3d& ahead = points[i + 1 < points.size() ? i + 1 : i];
    const Eigen::Vector3d step = ahead - here;
    const double yaw = step.head(2).norm() > 1e-9
                           ? std::atan2(step.y(), step.x())
                           : (rebuilt.empty() ? path.front()[3]
                                              : rebuilt.back()[3]);
    rebuilt.emplace_back(here.x(), here.y(), here.z(), yaw);
  }
  path = rebuilt;
}

std::string PlannerNode::buildLocalGraph() {
  // Held for the whole cycle: the map must not change under a planner that is
  // ray-casting through it.
  const std::lock_guard<std::recursive_mutex> lock(planner_mutex_);
  StandingStartScope standing_scope(*this);
  const DeadlineScope budget(lattice_deadline_,
      robot_params_.type == mgg::RobotType::kGroundRobot ? lattice_time_budget_s_ : 0.0);
  try {
  auto map_read = mapReadLease();
  refreshMapRevision();
  refreshScoutingExclusions();
  const FlagScope exploring(exploration_route_);
  best_path_.clear();
  if (!have_odometry_) return "no odometry received yet";
  if (home_state_wait_started_) return "waiting for flight_state";
  if (!map_->getStatus()) {
    if (mola_map_ != nullptr) {
      const std::string detail = mola_map_->lastError();
      return detail.empty() ? "MOLA map snapshot is missing or stale"
                            : "MOLA map unavailable: " + detail;
    }
    return "map is empty; no point cloud received yet";
  }

  seedGlobalGraph();

  // The last local graph's frontier paths go into the global graph before
  // that graph is thrown away (rrg.cpp:121, Rrg::reset).
  if (add_frontiers_to_global_graph_) {
    add_frontiers_to_global_graph_ = false;
    addFrontiers();
  }

  local_graph_->reset();
  // Inclinations are keyed by vertex id and the ids restart with the graph.
  edge_inclinations_.clear();
  mgg::StateVec root_state = current_state_;
  const bool root_hanging = !projectToDrivingHeight(root_state);
  if (root_hanging) root_state = physicalAnchorAtDrivingHeight(current_state_);
  auto* root = new mgg::Vertex(0, root_state);
  root->robot_id = static_cast<int>(planning_params_.robot_id);
  root->is_hanging = root_hanging;
  local_graph_->addVertex(root);
  ++planner_trigger_count_;
  const std::optional<mgg::StandingStart> standing = standingStart();

  // The lattice checks each vertex's footprint from every edge that meets
  // it. Its ground lookups are shared for this plan only: the map is held
  // still by the lease above and the lock, and the cache goes with the plan.
  mgg::GroundProjection plan_ground(*map_, planning_params_,
                                    /*cache_footprint_ground=*/true);
  plan_ground.setStandingStart(standing);
  mgg::ExpandContext ctx = makeContext();
  ctx.ground = &plan_ground;
  if (robot_params_.type == mgg::RobotType::kGroundRobot && lattice_time_budget_s_ > 0) {
    const auto slice = innerDeadline(lattice_deadline_, ground_exploration_lattice_budget_s_);
    if (!ctx.deadline || slice < *ctx.deadline) ctx.deadline = slice;
  }
  // The lattice is laid out around the root at driving height, where the
  // root vertex is; a ground robot's odometry origin sits lower than that.
  const mgg::GridGraphResult r = buildGridGraph(
      *local_graph_, root_state, grid_params_, ctx, latticeHeading());
  if (r.status == mgg::GridGraphStatus::kInvalidBounds) {
    return "grid bounds invalid: min_val must be <= 0, max_val >= 0 and "
           "resolution non-zero";
  }
  // Global space is defined in world frame and must remain static at world origin.
  mgg::GainContext gain_ctx = makeGainContext();
  // An operator region limits new exploration, not persistent frontier
  // re-checks: a temporary exclusion must never be broadcast as explored.
  gain_ctx.gain_region = exploration_region_ ? &*exploration_region_ : nullptr;
  const int evaluated = mgg::computeExplorationGain(
      *local_graph_, gain_ctx, planning_params_.leafs_only_for_volumetric_gain,
      planning_params_.cluster_vertices_for_gain);
  int frontiers = 0;
  std::int64_t band_unknown = 0, total_unknown = 0;
  bool total_available = true;
  std::int64_t free_voxels = 0, occupied_voxels = 0;
  std::uint64_t gain_rays = 0, gain_visits = 0;
  for (const auto& entry : local_graph_->vertices_map_) {
    if (entry.second == nullptr) continue;
    band_unknown += entry.second->vol_gain.num_unknown_voxels;
    if (entry.second->vol_gain.num_total_unknown_voxels < 0) total_available = false;
    else total_unknown += entry.second->vol_gain.num_total_unknown_voxels;
    free_voxels += entry.second->vol_gain.num_free_voxels;
    occupied_voxels += entry.second->vol_gain.num_occupied_voxels;
    gain_rays += entry.second->vol_gain.gain_rays_cast;
    gain_visits += entry.second->vol_gain.gain_voxel_visits;
  }
  int outstanding_frontiers = 0;
  for (const auto& entry : local_graph_->vertices_map_) {
    if (entry.second != nullptr &&
        entry.second->type == mgg::VertexType::kFrontier) {
      ++frontiers;
      // Gain in the collapsed root column cannot justify waiting forever.
      // Do not confuse the robot's own spot with a large endpoint tolerance.
      const bool at_ground_root = robot_params_.type == mgg::RobotType::kGroundRobot &&
          (entry.second->state.head<2>() - root_state.head<2>()).norm() <= planning_params_.edge_length_min;
      if (!at_ground_root) ++outstanding_frontiers;
    }
  }
  RCLCPP_INFO(get_logger(),
              "gain evidence: %s; band-unknown=%lld total-unknown=%s "
              "free=%lld occupied=%lld frontiers=%d viewpoints=%d "
              "scan-rays=%llu scan-visits=%llu ground-model-step-deg=%.2f "
              "ground-model-range-m=%.2f (0=sensor; summed per viewpoint; work backend-reported)",
              robot_params_.type == mgg::RobotType::kGroundRobot
                  ? "ground reachable-height band" : "aerial full 3D",
              static_cast<long long>(band_unknown),
              (total_available ? std::to_string(total_unknown) : "unavailable (pruned)").c_str(),
              static_cast<long long>(free_voxels), static_cast<long long>(occupied_voxels),
              frontiers, evaluated, static_cast<unsigned long long>(gain_rays),
              static_cast<unsigned long long>(gain_visits),
              planning_params_.ground_gain_angular_resolution_deg,
              planning_params_.ground_gain_max_range);
  // The graph's frontiers are worth keeping whether or not a path is chosen.
  add_frontiers_to_global_graph_ = local_graph_->getNumVertices() > 1;

  // Discovery only: never select an executable lattice path here. The
  // local planner owns a ground robot's motion, the selector a drone's.
  addFrontiers();
  add_frontiers_to_global_graph_ = false;
  // Frontier leaves the clustering drops (principal paths shorter than
  // principle_path_min_length) are still unexplored: never COMPLETE.
  guidance_discovery_complete_ = !r.hit_limit &&
      local_graph_->getNumVertices() > 1 && outstanding_frontiers == 0;
  return "guidance frontier discovery";
  } catch (const mgg::PlanningInterrupted&) {
    if (budget.previous_) throw;  // the outer request owns its refusal
    best_path_.clear();
    return budget.reason();
  }
}

bool PlannerNode::routeOverGlobalGraph(const mgg::StateVec goal,
                                       double goal_tolerance,
                                       std::vector<mgg::StateVec>& path,
                                       mgg::PathOkFn& turns_ok,
                                       std::string& reason,
                                       bool aerial_home_guidance) {
  path.clear();
  turns_ok = nullptr;
  if (global_graph_->getNumVertices() == 0) {
    reason = "the global graph is empty";
    return false;
  }
  // Let's try to add the current state to the global graph (rrg.cpp:5643).
  // Without mapped ground under the robot its state is the physical anchor,
  // which links to a vertex it practically coincides with (the root at a
  // standing start) and otherwise needs a checked edge.
  mgg::StateVec current = current_state_;
  if (!projectToDrivingHeight(current)) {
    current = physicalAnchorAtDrivingHeight(current_state_);
  }
  // The drone departs from its latest breadcrumb: store those the map has
  // observed since.
  advanceFlownTrail(/*sample_pose=*/false);
  const mgg::ExpandContext ctx = makeGlobalContext();
  // An existing home/goal vertex is not free-space evidence. In particular,
  // home over the pad must be observed (or supplied as traversed-column
  // evidence by the map producer), and later occupied evidence wins.
  if (robot_params_.type == mgg::RobotType::kAerialRobot &&
      map_->getStaticStrictBoxStatus(goal.head<3>() + robot_params_.center_offset,
                                     ctx.robot_box_size) != mgg::VoxelStatus::kFree) {
    reason = "aerial goal body is not observed free";
    return false;
  }
  const int before = global_graph_->getNumVertices();
  // A departure clear only along its centre line joins this route and
  // nothing else: the route starts at the robot, then that vertex.
  mgg::DepartureLink departure =
      mgg::linkDeparture(*global_graph_, current, ctx, kLinkRadius);
  if (!departure.vertex && aerial_home_guidance && droneExplorationV2()) {
    // Query-only home guidance after a retreat: EGO owns the transfer, so
    // an obstructed straight connector is not proof that no route exists.
    // This never creates a certified edge or changes legacy/ground linking.
    departure = mgg::aerialDepartureGuidance(*global_graph_, current, ctx, kLinkRadius);
  }

  // Only when no vertex of the graph is within an edge of the robot: a
  // robot wedged beside a healthy graph (its box refused) keeps it. The
  // rebuilt graph replaces it only if the robot's pose links to it. Not
  // for an aerial robot, which relinks as it flies (odometry, exploration
  // paths): its keyframes start on the pad, whose floor its box sits in,
  // and a rebuild cut the drone's home off (drone scout Task 17, C).
  if (departure.vertex == nullptr &&
      robot_params_.type == mgg::RobotType::kGroundRobot &&
      !globalGraphReaches(current) &&
      rebuildGlobalGraphFromKeyframes(
          RoadmapRebuildTrigger::kPoseUnlinkable,
          "the current pose cannot be linked",
          [&current, &ctx](mgg::GraphManager& graph) {
            return mgg::linkDeparture(graph, current, ctx, kLinkRadius)
                .vertex;
          })) {
    departure = mgg::linkDeparture(*global_graph_, current, ctx, kLinkRadius);
  }
  mgg::Vertex* link_vertex = departure.vertex;
  if (global_graph_->getNumVertices() != before) ++graph_revision_;
  if (link_vertex == nullptr) {
    reason = "current pose cannot be linked to the global graph";
    return false;
  }
  // Dijkstra fills a parent for every vertex and leaves an unreached one as
  // its own parent, so reachability is read from that, not from presence.
  mgg::ShortestPathsReport rep;
  const auto search = [this, &rep, link_vertex]() {
    rep.status = false;
    global_graph_->findShortestPaths(link_vertex->id, rep);
  };
  const auto reaches = [&rep, link_vertex](const mgg::Vertex& vertex) {
    if (vertex.id == link_vertex->id) return true;
    if (!rep.status) return false;
    const auto parent = rep.parent_id_map.find(vertex.id);
    return parent != rep.parent_id_map.end() && parent->second != vertex.id;
  };
  // The goal is the graph vertex within `goal_tolerance` (a frontier or the
  // home root), or else the goal itself is linked into the graph with
  // checked edges, exactly where it was asked for: a goal is never replaced
  // by a nearby roadmap vertex.
  mgg::Vertex* goal_vertex = nullptr;
  mgg::StateVec goal_state = goal;
  bool exact_goal = false;
  if (!goal_vertex && (goal_tolerance <= 0.0 ||
      !global_graph_->getNearestVertexInRange(&goal, goal_tolerance,
                                              &goal_vertex) ||
      goal_vertex == nullptr)) {
    exact_goal = true;
    const int before_goal = global_graph_->getNumVertices();
    if (projectGoalToDrivingHeight(goal_state)) {
      goal_vertex = mgg::connectStateToGraph(
          *global_graph_, goal_state, ctx, kGoalLinkRadius,
          /*exact_state=*/true);
    } else {
      // Another robot may have driven there: its roadmap is the evidence of
      // ground this robot's map does not have. Only a part of it the robot
      // can reach will do; the lattice below cannot bridge to unmapped
      // ground.
      search();
      goal_vertex = attachGoalToNeighbourRoadmap(goal, reaches);
      if (goal_vertex == nullptr) {
        reason = "no mapped ground under the goal";
        return false;
      }
      goal_state = goal_vertex->state;
    }
    if (global_graph_->getNumVertices() != before_goal) ++graph_revision_;
  }
  search();
  // A connector is a query edge, not stored-roadmap evidence. The named
  // local sensor policy can join a mapped endpoint through upper unknown
  // air while every stored edge and arbitrary global expansion stay strict.
  // Dijkstra has already established reachability from the current link.
  bool query_goal_connector = false;
  if (exact_goal && (goal_vertex == nullptr || !reaches(*goal_vertex)) &&
      robot_params_.type == mgg::RobotType::kGroundRobot) {
    const auto local = makeContext();
    if (local.unknown_body_above_center) {
      std::vector<mgg::Vertex*> candidates;
      global_graph_->getNearestVertices(&goal_state, planning_params_.edge_length_max, &candidates);
      std::sort(candidates.begin(), candidates.end(), [&](const mgg::Vertex* a, const mgg::Vertex* b) {
        const auto cost = [&](const mgg::Vertex* v) {
          const auto found = rep.distance_map.find(v->id);
          return found == rep.distance_map.end() ? INFINITY :
              found->second + (v->state.head<3>()-goal_state.head<3>()).norm();
        };
        return cost(a) < cost(b);
      });
      const mgg::Vertex target(-1, goal_state);
      for (auto* candidate : candidates) {
        mgg::planningCheckpoint();
        if (!candidate || !reaches(*candidate)) continue;
        mgg::ExpandGraphReport checked;
        if (!mgg::roadmapEdgeTraversable(local, *candidate, target, checked)) continue;
        goal_vertex = candidate;
        query_goal_connector = true;
        break;
      }
    }
  }
  // No single roadmap edge reaches the goal, or the one that does joins a
  // part of the roadmap the robot cannot reach. Known space may still turn
  // or narrow between the two: lay the local planner's lattice out around
  // the goal and bridge from it to the roadmap the robot can use.
  if (exact_goal && (goal_vertex == nullptr || !reaches(*goal_vertex))) {
    const char* single_edge = goal_vertex == nullptr
                                  ? "goal cannot be linked to the global graph"
                                  : "the goal's roadmap link is not reachable";
    mgg::GoalLatticeReport lattice;
    const int before_lattice = global_graph_->getNumVertices();
    goal_vertex = mgg::connectGoalThroughLattice(
        *global_graph_, goal_state, grid_params_, ctx, latticeHeading(),
        reaches, &lattice);
    if (global_graph_->getNumVertices() != before_lattice) ++graph_revision_;
    if (goal_vertex == nullptr) {
      char why[256];
      std::snprintf(why, sizeof(why),
                    "%s; goal lattice: %d vertices in %d sweep(s), %d "
                    "reached from the goal, %d bridge checks%s, none onto "
                    "the robot's roadmap",
                    single_edge, lattice.lattice_vertices, lattice.passes,
                    lattice.reachable_vertices, lattice.bridge_checks,
                    lattice.hit_check_limit ? " (capped)" : "");
      reason = why;
      return false;
    }
    RCLCPP_INFO(get_logger(),
                "goal linked through a lattice around it: %d lattice "
                "vertices in %d sweep(s), %d bridge checks, %d joined the "
                "roadmap",
                lattice.lattice_vertices, lattice.passes,
                lattice.bridge_checks, lattice.chain_vertices);
    search();
  }
  if (goal_vertex == nullptr) {
    reason = "goal cannot be linked to the global graph";
    return false;
  }
  if (goal_vertex->id == link_vertex->id && !departure.query_local && !query_goal_connector) {
    reason = "already at the goal";
    return false;
  }
  if (!reaches(*goal_vertex)) {
    reason = "no route over the global graph reaches the goal";
    return false;
  }
  std::vector<mgg::Vertex*> route;
  if (goal_vertex->id == link_vertex->id) {
    route.push_back(goal_vertex);
  } else {
    global_graph_->getShortestPath(goal_vertex->id, rep, true, route);
  }
  if (departure.query_local) path.push_back(current);
  // The robot departs from where it stands, or from its link vertex.
  const Eigen::Vector3d route_start =
      departure.query_local ? current.head<3>() : link_vertex->state.head<3>();
  refreshNoGoZones();
  // An exploration route keeps to the scouting exclusions as it does to the
  // no-go zones; an objective's never does.
  mgg::NoGoZones exploration_zones;
  const bool scouting = exploration_route_ && !scouting_zones_.empty();
  if (scouting) {
    std::vector<Eigen::Vector2d> centres = no_go_.centres();
    std::vector<double> reaches = no_go_.reaches();
    centres.insert(centres.end(), scouting_zones_.centres().begin(),
                   scouting_zones_.centres().end());
    reaches.insert(reaches.end(), scouting_zones_.reaches().begin(),
                   scouting_zones_.reaches().end());
    exploration_zones.set(std::move(centres), std::move(reaches));
  }
  const mgg::NoGoZones& zones = scouting ? exploration_zones : no_go_;
  const auto zones_admit = [&zones, &path](const std::vector<mgg::Vertex*>& r) {
    std::vector<Eigen::Vector3d> points;
    for (const mgg::StateVec& s : path) points.push_back(s.head<3>());
    for (const mgg::Vertex* v : r) points.push_back(v->state.head<3>());
    return zones.pathAdmissible(points);
  };
  // Dijkstra's edges are open either way, so its route may leave a zone
  // the robot stands in and come back: the route that departs outward only
  // and never re-enters is searched for instead (review r1, R1-1).
  if (!zones.empty() && !route.empty() && !zones_admit(route)) {
    route = mgg::zoneRespectingRoute(*global_graph_, link_vertex->id,
                                     goal_vertex->id, route_start, zones);
    // Only the exclusions stand in the way: say so (an objective would go).
    if (route.empty() && scouting &&
        (no_go_.empty() ||
         !mgg::zoneRespectingRoute(*global_graph_, link_vertex->id,
                                   goal_vertex->id, route_start, no_go_)
              .empty())) {
      ++scouting_counters_.paths_refused;
      path.clear();
      reason = "every exploration route to the goal enters a scouting exclusion";
      return false;
    }
  }
  if (!route.empty()) {
    const std::vector<mgg::Vertex*> before_turns = route;
    turns_ok = applyRouteTurnRule(*global_graph_, path, route,
                                  "global route");
    // A turn-compliant detour must keep out of the zones too; the route it
    // replaced does. That route turns where it may not, as a fallback does,
    // and its first turn is judged below like a fallback's.
    if (!zones.empty() && !zones_admit(route) && zones_admit(before_turns)) {
      route = before_turns;
      ++route_sharp_turn_fallbacks_;
      RCLCPP_WARN(get_logger(),
                  "global route to (%.2f, %.2f, %.2f): the only route turning "
                  "where it may enters a no-go zone; the zone-safe route, "
                  "which does not turn only where it may, is kept (%d such "
                  "routes so far)",
                  route.back()->state.x(), route.back()->state.y(),
                  route.back()->state.z(), route_sharp_turn_fallbacks_);
    }
  }
  for (const mgg::Vertex* v : route) path.push_back(v->state);
  if (query_goal_connector) {
    path.push_back(goal_state);
    reason = "request-only goal connector: above_sensor_fov + physical own-body history";
    RCLCPP_INFO(get_logger(), "%s (vertex %d -> %.2f, %.2f); not stored",
                reason.c_str(), goal_vertex->id, goal_state.x(), goal_state.y());
  }
  if (path.size() < 2) {
    reason = "no route over the global graph reaches the goal";
    return false;
  }
  // A route left open by the searches may still turn back into a zone the
  // robot is leaving, or end in one (review r0, I-3).
  std::vector<Eigen::Vector3d> points;
  points.reserve(path.size());
  for (const mgg::StateVec& state : path) points.push_back(state.head<3>());
  if (!no_go_.pathAdmissible(points)) {
    path.clear();
    turns_ok = nullptr;
    reason = "the route enters a no-go zone";
    return false;
  }
  if (scouting && !scouting_zones_.pathAdmissible(points)) {
    ++scouting_counters_.paths_refused;
    path.clear();
    turns_ok = nullptr;
    reason = "the exploration route enters a scouting exclusion";
    return false;
  }
  return true;
}

mgg::Vertex* PlannerNode::attachGoalToNeighbourRoadmap(
    const mgg::StateVec& goal, const mgg::UsableVertexFn& reachable) {
  const int own_id = static_cast<int>(planning_params_.robot_id);
  std::vector<std::pair<double, mgg::Vertex*>> candidates;
  for (const auto& [robot_id, vertices] : global_graph_->vertex_by_robot_id_) {
    if (robot_id == own_id) continue;
    if (global_graph_->isQuarantined(robot_id)) continue;
    for (const auto& entry : vertices) {
      mgg::Vertex* vertex = entry.second;
      if (vertex == nullptr || vertex->is_hanging ||
          global_graph_->isRetired(vertex->id) || !reachable(*vertex)) {
        continue;
      }
      const Eigen::Vector3d gap = vertex->state.head<3>() - goal.head<3>();
      if (gap.head<2>().norm() > kLinkRadius) continue;
      // Planar reach first; height only separates floors.
      candidates.emplace_back(gap.norm(), vertex);
    }
  }
  std::sort(candidates.begin(), candidates.end(),
            [](const auto& a, const auto& b) { return a.first < b.first; });
  const mgg::ExpandContext ctx = makeGlobalContext();
  for (const auto& [distance, vertex] : candidates) {
    (void)distance;
    // The goal where it was asked for, on the ground that robot drove.
    const mgg::StateVec state(goal[0], goal[1], vertex->state[2], goal[3]);
    // Refused only through space this robot knows to be occupied, as a
    // blind link is (linkStateToGraph): unknown space is what it lacks.
    const Eigen::Vector3d& offset = ctx.robot->center_offset;
    if (map_->getPathStatus(vertex->state.head<3>() + offset,
                            state.head<3>() + offset, ctx.robot_box_size,
                            false) == mgg::VoxelStatus::kOccupied) {
      continue;
    }
    const double length = (state.head<3>() - vertex->state.head<3>()).norm();
    if (length < 1e-9) return vertex;
    auto* goal_vertex =
        new mgg::Vertex(global_graph_->generateVertexID(), state);
    goal_vertex->robot_id = own_id;
    goal_vertex->parent = vertex;
    goal_vertex->distance = vertex->distance + length;
    vertex->children.push_back(goal_vertex);
    global_graph_->addVertex(goal_vertex);
    global_graph_->addEdge(goal_vertex, vertex, length);
    RCLCPP_INFO(get_logger(),
                "goal (%.2f, %.2f) has no mapped ground here; attached to "
                "robot %d's roadmap %.2f m away",
                goal[0], goal[1], vertex->robot_id, length);
    return goal_vertex;
  }
  return nullptr;
}

double PlannerNode::latticeHeading() const {
  // A ground robot's lattice turns with it. An aerial one runs along the
  // map's voxels (lane drone-door): its body is held on that grid, and its
  // edges then cross a grid-aligned opening square-on, not obliquely by the
  // drone's yaw (a 0.9 m door leaves less than a voxel to spare).
  if (robot_params_.type != mgg::RobotType::kAerialRobot) return current_state_[3];
  double heading = 0.0;
  if (mola_map_ != nullptr && mola_map_->gridHeading(heading)) return heading;
  return 0.0;
}

bool PlannerNode::routeOverLocalLattice(const mgg::StateVec& goal,
                                        std::vector<mgg::StateVec>& path,
                                        mgg::PathOkFn& turns_ok,
                                        std::string& reason) {
  path.clear();
  turns_ok = nullptr;
  // The goal has to lie in the box the lattice is laid out in (heading
  // aside: the box is square in the shipped configurations).
  const Eigen::Vector3d offset = goal.head<3>() - current_state_.head<3>();
  if (offset.x() < grid_params_.min_val.x() ||
      offset.x() > grid_params_.max_val.x() ||
      offset.y() < grid_params_.min_val.y() ||
      offset.y() > grid_params_.max_val.y()) {
    reason = "goal is outside the local lattice";
    return false;
  }
  // One plan's shared footprint lookups, as in buildLocalGraph.
  mgg::GroundProjection plan_ground(*map_, planning_params_,
                                    /*cache_footprint_ground=*/true);
  plan_ground.setStandingStart(standingStart());
  mgg::PlanProfile profile;
  plan_ground.setProfile(&profile);
  mgg::ExpandContext ctx = makeContext();
  ctx.ground = &plan_ground;
  mgg::LocalRouteResult local = mgg::routeOverLocalLattice(
      *local_graph_, current_state_, goal, grid_params_, ctx, latticeHeading());
  local_route_profile_ = std::to_string(local.lattice.vertices_added) +
                         " vertices; " + profile.summary();
  if (!local.routed) {
    reason = local.reason;
    if (local.lattice.hit_deadline) {
      reason += " (the lattice stopped at its request deadline)";
    }
    return false;
  }
  std::vector<mgg::Vertex*>& route = local.route;
  turns_ok = applyRouteTurnRule(*local_graph_, {}, route,
                                "local lattice route");
  for (const mgg::Vertex* v : route) path.push_back(v->state);
  if (!noGoAdmissible(path)) {
    path.clear();
    turns_ok = nullptr;
    reason = "the route through the local lattice enters a no-go zone";
    return false;
  }
  return true;
}

mgg::PathOkFn PlannerNode::applyRouteTurnRule(
    mgg::GraphManager& graph, const std::vector<mgg::StateVec>& lead_in,
    std::vector<mgg::Vertex*>& route, const char* route_name) {
  if (robot_params_.type != mgg::RobotType::kGroundRobot || route.empty()) {
    return nullptr;
  }
  const std::optional<mgg::StandingStart> standing = standingStart();
  const auto check = std::make_shared<mgg::PathTurnCheck>(
      graph, robot_params_,
      [this, standing](const mgg::StateVec& pose) {
        return mgg::roomToTurn(*map_, robot_params_, planning_params_, pose,
                               standing ? &*standing : nullptr);
      },
      false, [this](const auto& a, const auto& b) {
        return mgg::turnTransitionClear(*map_, robot_params_, a, b);
      });
  const double start_heading = current_state_[3];
  std::vector<Eigen::Vector3d> lead_in_points;
  for (const mgg::StateVec& s : lead_in) lead_in_points.push_back(s.head<3>());
  const mgg::RouteTurnChoice choice = mgg::chooseTurnCompliantRoute(
      graph, *check, lead_in_points, start_heading, route,
      mgg::kMaxDetourSearchStates);
  const Eigen::Vector3d end = route.back()->state.head<3>();
  if (choice.detour) {
    RCLCPP_INFO(get_logger(),
                "%s to (%.2f, %.2f, %.2f) goes the long way round: the "
                "shortest turns without room (%d search "
                "states)",
                route_name, end.x(), end.y(), end.z(),
                choice.states_expanded);
  } else if (choice.fallback) {
    ++route_sharp_turn_fallbacks_;
    RCLCPP_WARN(get_logger(),
                "%s to (%.2f, %.2f, %.2f) turns sharply "
                "without room to turn: no route turns only where it may; "
                "route search %s in %d states (%d such routes so far)",
                route_name, end.x(), end.y(), end.z(),
                choice.capped ? "stopped at its cap, a compliant route may "
                                "exist,"
                              : "completed",
                choice.states_expanded, route_sharp_turn_fallbacks_);
  }
  return [check, start_heading](const mgg::PathType& points) {
    return check->admissible(points, start_heading);
  };
}

bool PlannerNode::runGlobalPlanner(int target_id, std::string& reason,
                                   double min_gain) {
  StandingStartScope standing_scope(*this);
  best_path_.clear();
  global_search_cut_short_ = false;
  global_frontier_not_routed_ = false;
  refreshScoutingExclusions();
  const FlagScope exploring(exploration_route_);
  if (global_graph_->getNumVertices() <= 1) {
    // rrg.cpp:5582.
    reason = "the global graph holds no frontier to reposition to";
    return false;
  }
  // A frontier the fleet has covered is not chosen.
  demoteFleetCoveredFrontiers();
  const auto inside_region = [this](const mgg::Vertex& vertex) {
    if (scoutingExcludes(vertex.state.head<3>())) {
      ++scouting_counters_.targets_refused;
      return false;
    }
    return explorationEndpointProgress(vertex.state.head<3>()) &&
           (!exploration_region_ || exploration_region_->isInsideSpace(vertex.state.head<3>()));
  };
  mgg::Vertex* target = nullptr;
  if (target_id >= 0) {
    // The tour's target, while it is still a frontier (rrg.cpp:5556).
    target = findGlobalVertex(target_id);
    if (target == nullptr || target->type != mgg::VertexType::kFrontier ||
        !inside_region(*target)) {
      target = nullptr;  // reached, demoted or excluded: choose anew
    }
  }
  if (target == nullptr) {
    mgg::StateVec current = current_state_;
    if (!projectToDrivingHeight(current)) {
      current = physicalAnchorAtDrivingHeight(current_state_);
    }
    const int before = global_graph_->getNumVertices();
    mgg::Vertex* link_vertex =
        mgg::linkDeparture(*global_graph_, current, makeGlobalContext(),
                           kLinkRadius)
            .vertex;
    if (global_graph_->getNumVertices() != before) ++graph_revision_;
    if (link_vertex == nullptr) {
      reason = "current pose cannot be linked to the global graph";
      return false;
    }
    // A peer's reservation, and with fleet assignment the clusters other
    // robots hold or peers explored (tour-exploration design §3.5): the
    // greedy fallback takes none of them either.
    std::vector<Eigen::Vector3d> excluded = selectionExclusions();
    const std::vector<Eigen::Vector3d> fleet_excluded = fleetExclusions();
    excluded.insert(excluded.end(), fleet_excluded.begin(),
                    fleet_excluded.end());
    const double exclusion_radius =
        fleet_ ? std::max(reservation_exclusion_radius_m_,
                          fleet_params_.cluster_merge_radius_m)
               : reservation_exclusion_radius_m_;
    const mgg::GlobalFrontierReport report = mgg::searchGlobalFrontier(
        *global_graph_, link_vertex->id,
        static_cast<int>(planning_params_.robot_id), globalFrontierGain(),
        excluded, exclusion_radius,
        exploration_target_.has_value() ? &*exploration_target_ : nullptr,
        planning_params_.global_search_time_budget_s,
        nullptr,
        reach_distance_, inside_region,
        lattice_deadline_ ? std::optional(innerDeadline(lattice_deadline_,
            planning_params_.global_search_time_budget_s)) : std::nullopt);
    global_space_.setCenter(current_state_, /*use_extension=*/true);
    // Cut short, the search is no answer whether or not it found a
    // frontier: the one it found may yet fail to route (review r0, I-6).
    global_search_cut_short_ = report.cut_short();
    if (report.best_frontier == nullptr) {
      // rrg.cpp:5628 and 5759: no frontier, or none the graph can reach.
      char why[224];
      std::snprintf(why, sizeof(why),
                    "%d global frontier(s), none reachable with gain (%d "
                    "own re-checked, %d demoted%s)",
                    report.frontiers, report.rechecked, report.demoted,
                    report.cut_short()
                        ? (", " + std::to_string(report.unchecked) +
                           " left unchecked by the time budget")
                              .c_str()
                        : "");
      reason = why;
      if (report.within_reach > 0) {
        // Still holding gain, but PCI would consider their goals reached:
        // these frontiers were skipped, not explored. Retry, not complete.
        global_frontier_not_routed_ = true;
        reason += "; " + std::to_string(report.within_reach) +
                  " frontier(s) within the controller goal tolerance";
      }
      return false;
    }
    if (report.best_gain < min_gain) {
      char why[192];
      std::snprintf(why, sizeof(why),
                    "the best of %d global frontier(s) has gain %.1f, under "
                    "the low-gain threshold %.1f",
                    report.frontiers, report.best_gain, min_gain);
      reason = why;
      return false;
    }
    RCLCPP_INFO(get_logger(),
                "global planner: %d frontier(s), %d feasible; repositioning to "
                "(%.2f, %.2f, %.2f), gain %.1f over %.1f m",
                report.frontiers, report.feasible,
                report.best_frontier->state.x(),
                report.best_frontier->state.y(),
                report.best_frontier->state.z(), report.best_gain,
                report.best_distance);
    target = report.best_frontier;
  }
  // Route to it over the global graph (rrg.cpp:5846), whole. Routing may
  // rebuild the graph (the robot's pose not linking), which frees `target`:
  // its state and id are copied first, and a repositioning whose graph was
  // replaced under it is given up rather than kept on an id of the old one.
  const mgg::StateVec target_state = target->state;
  target = nullptr;
  const int rebuilds_before = roadmap_rebuilds_;
  mgg::PathOkFn turns_ok;
  const bool routed = routeOverGlobalGraph(target_state, 1e-3, best_path_,
                                           turns_ok, reason);
  // A frontier found but not routed to is still a frontier: the search's
  // failure is no answer, not "none left".
  if (!routed || roadmap_rebuilds_ != rebuilds_before) {
    global_frontier_not_routed_ = true;
  }
  if (roadmap_rebuilds_ != rebuilds_before) {
    best_path_.clear();
    reason = "the global graph was rebuilt from the keyframes while routing "
             "to the frontier" +
             std::string(routed ? "" : " (" + reason + ")") +
             "; the repositioning is given up";
    return false;
  }
  if (!routed) return false;
  if (!best_path_.empty() && !standingStartGoalAdmissible(best_path_.back())) {
    best_path_.clear();
    global_frontier_not_routed_ = true;
    reason = "the goal intersects the standing-start arrival band";
    return false;
  }
  shortcutAndResample(best_path_, turns_ok);
  if (best_path_.size() >= 2) {
    mgg::pullBackToClearViewpoint(best_path_, [this](const mgg::StateVec& pose) {
      return mgg::viewpointClear(*map_, robot_params_, planning_params_, pose);
    });
  }
  if (!best_path_.empty() && !standingStartGoalAdmissible(best_path_.back())) {
    best_path_.clear();
    global_frontier_not_routed_ = true;
    reason = "the goal intersects the standing-start arrival band";
    return false;
  }
  // Check the final end, after shortcutting and all viewpoint cutbacks:
  // the drone needs 3D endpoint progress beyond its goal tolerance.
  if (best_path_.empty() ||
      !explorationEndpointProgress(best_path_.back().head<3>())) {
    best_path_.clear();
    global_frontier_not_routed_ = true;
    reason = "the global route makes no progress beyond the controller goal "
             "tolerance";
    return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Services

void PlannerNode::onBuildRequest(
    const std::shared_ptr<std_srvs::srv::Trigger::Request>,
    std::shared_ptr<std_srvs::srv::Trigger::Response> response) {
  const auto generation = request_generation_.load();
  const std::lock_guard<std::recursive_mutex> lock(planner_mutex_);
  applyPendingCancel();
  auto map_read = mapReadLease();
  const bool admitted = map_read.hasSnapshot();
  const auto map_generation = mola_map_ ? mola_map_->activeGeneration() : 0;
  mgg::PlanningCancellationScope cancellation([this, generation, admitted, map_generation] {
    return generation != request_generation_.load() ||
        (admitted && (!mola_map_->authorityValid() ||
                      mola_map_->activeGeneration() != map_generation));
  });
  try {
    mgg::planningCheckpoint();
    applyLatestOdometry();
    response->message = buildLocalGraph();
    response->success = local_graph_->getNumVertices() > 1;
    publishPath();
    publishMarkers();
    RCLCPP_INFO(get_logger(), "%s", response->message.c_str());
  } catch (const mgg::PlanningInterrupted&) {
    ++cancellations_;
    ++graph_revision_;
    best_path_.clear();
    response->success = false;
    response->message = "planning cancelled";
  }
}

void PlannerNode::cancelPlanning() {
  coverage_drone_active_ = false;
  // No planner work on the dedicated input thread, even when currently idle.
  std::lock_guard<std::mutex> fence(cancellation_mutex_);
  ++request_generation_;
  pending_cancel_clear_ = true;
}

void PlannerNode::applyPendingCancel() {
  // Caller holds planner_mutex_. Consume before admitting new work, or on the
  // maintenance tick after background work releases the planner lock.
  std::lock_guard<std::mutex> fence(cancellation_mutex_);
  if (!pending_cancel_clear_.exchange(false)) return;
  const bool had_path = !best_path_.empty();
  best_path_.clear();
  if (exploration_target_) {
    exploration_target_.reset();
    publishPlannerConfigState();
  }
  if (had_path) publishPathUnderCancellationFence();
}

void PlannerNode::cancelExplorationPlanning() {
  coverage_drone_active_ = false;
  // Fence only exploration requests (including those waiting for the planner).
  // Do not clear shared path state: it may belong to a newer operator objective.
  std::lock_guard<std::mutex> fence(cancellation_mutex_);
  ++exploration_generation_;
}

void PlannerNode::onPlanRequest(
    const std::shared_ptr<mgg_msgs::srv::PlannerSrv::Request> request,
    std::shared_ptr<mgg_msgs::srv::PlannerSrv::Response> response) {
  const auto generation = request_generation_.load();
  const auto exploration_generation = exploration_generation_.load();
  response->session_id = request->session_id;
  response->request_id = request->request_id;
  const std::lock_guard<std::recursive_mutex> lock(planner_mutex_);
  applyPendingCancel();
  RequestActivity activity(request_active_);
  auto map_read = mapReadLease();
  std::string no_path_identity;
  if (mola_map_) {
    if (const auto snapshot = mola_map_->activeRequest()) {
      no_path_identity = snapshot->component_id + ":" + std::to_string(snapshot->epoch) +
          ":" + snapshot->geometry_revision + ":" + std::to_string(exploration_generation) +
          ":" + std::to_string(generation);
      if (snapshot->geometry_revision.empty()) no_path_identity.clear();
      std::atomic_store(&last_planning_snapshot_,
          std::make_shared<const mgg::MolaSnapshotRequest>(*snapshot));
      RCLCPP_INFO(get_logger(), "plan identity: component=%s epoch=%llu geometry_revision=%s",
          snapshot->component_id.c_str(), static_cast<unsigned long long>(snapshot->epoch),
          snapshot->geometry_revision.c_str());
    }
  }
  const bool admitted = map_read.hasSnapshot();
  const auto map_generation = mola_map_ ? mola_map_->activeGeneration() : 0;
  const auto bound = robot_params_.bound_mode;
  mgg::PlanningCancellationScope cancellation([this, generation, exploration_generation,
                                               admitted, map_generation]() {
    return request_generation_.load() != generation ||
           exploration_generation_.load() != exploration_generation ||
           (admitted && (!mola_map_->authorityValid() ||
                         mola_map_->activeGeneration() != map_generation));
  });
  try {
    mgg::planningCheckpoint();
    const bool computed = onPlanRequestImpl(request, response);
    // Impl certifies the exact serialized route inside its request budget.
    if (!no_path_identity.empty()) {
      no_path_identity += ":" + noPathPlanningInputs(scouting_revision_, no_go_.centres(),
                                                     no_go_.reaches());
    }
    std::lock_guard<std::mutex> fence(cancellation_mutex_);
    mgg::planningCheckpoint();
    // Impl applies the latest queued odometry before planning. The planner
    // lock pins that physical pose until this answer is committed.
    planning_blocked_ = no_path_streak_.note(no_path_identity, current_state_,
        robot_params_.type == mgg::RobotType::kGroundRobot &&
        response->path.empty() && response->status == kStatusNoPath);
    // -6 is a distinct nonterminal same-input stall, consumed by PCI. Keep
    // the existing service wire type (status is already int32).
    if (planning_blocked_) response->status = kStatusPlanningBlocked;
    // This is the commit point. No cancellation checkpoint may run after it:
    // a later cancel belongs after this answer, not to an unsent computation.
    if (droneExplorationV2() && !request->session_id.empty()) {
      if (!coverage_drone_session_.empty() && coverage_drone_session_ != request->session_id)
        emitCoverageProgress(coverage_drone_session_, false);
      const bool starting = !coverage_drone_active_ || coverage_drone_session_ != request->session_id;
      coverage_drone_session_ = request->session_id;
      coverage_drone_active_ = true;
      if (starting || response->status == kStatusComplete)
        emitCoverageProgress(coverage_drone_session_, true, response->status == kStatusComplete);
      if (response->status == kStatusComplete) coverage_drone_active_ = false;
    }
    if (computed) {
      if (!best_path_.empty()) setAcquiringObservations(false);
      publishPathUnderCancellationFence();
      if (planner_config_state_.last_plan_generation != planner_config_state_.generation) {
        planner_config_state_.last_plan_generation = planner_config_state_.generation;
        publishPlannerConfigState();
      }
    }
  } catch (const mgg::PlanningInterrupted&) {
    ++cancellations_;
    ++graph_revision_;
    local_graph_->reset();
    best_path_.clear();
    // A route probe also pre-empts exploration. Keep its target/repositioning;
    // explicit general cancellation clears them through applyPendingCancel().
    response->path.clear();
    response->status = mgg_msgs::srv::PlannerSrv::Response::CANCELLED;
    no_path_streak_.note("", current_state_, false);
    planning_blocked_ = false;
    RCLCPP_INFO(get_logger(), "planning cancelled: superseded or map authority expired/changed");
  }
  robot_params_.bound_mode = bound;
}

void PlannerNode::onObjectiveRequest(
    const std::shared_ptr<mgg_msgs::srv::PlanObjective::Request> request,
    std::shared_ptr<mgg_msgs::srv::PlanObjective::Response> response) {
  std::uint64_t generation;
  {
    std::lock_guard<std::mutex> fence(cancellation_mutex_);
    generation = ++request_generation_;
  }
  const std::lock_guard<std::recursive_mutex> lock(planner_mutex_);
  applyPendingCancel();
  RequestActivity activity(request_active_);
  auto map_read = mapReadLease();
  if (mola_map_) {
    if (const auto snapshot = mola_map_->activeRequest()) {
      std::atomic_store(&last_planning_snapshot_,
          std::make_shared<const mgg::MolaSnapshotRequest>(*snapshot));
      RCLCPP_INFO(get_logger(), "plan identity: component=%s epoch=%llu geometry_revision=%s",
          snapshot->component_id.c_str(), static_cast<unsigned long long>(snapshot->epoch),
          snapshot->geometry_revision.c_str());
    }
  }
  const bool admitted = map_read.hasSnapshot();
  const auto map_generation = mola_map_ ? mola_map_->activeGeneration() : 0;
  const auto* outer_cancel = mgg::planning_cancelled;
  bool outer_cancelled = false;
  mgg::PlanningCancellationScope cancellation([this, generation, admitted, map_generation, outer_cancel, &outer_cancelled]() {
    outer_cancelled = outer_cancelled || (outer_cancel && (*outer_cancel)());
    return outer_cancelled || request_generation_.load() != generation ||
           (admitted && (!mola_map_->authorityValid() ||
                         mola_map_->activeGeneration() != map_generation));
  });
  try {
    mgg::planningCheckpoint();
    // NAVIGATE is also used for route probes. The adapter explicitly clears
    // exploration before operator objectives; probes must preserve its state.
    onObjectiveRequestImpl(request, response);
    if (coverage_ && !response->path.empty() &&
        (objectiveRouteIsGuidance() || (droneExplorationV2() &&
         request->objective == mgg_msgs::srv::PlanObjective::Request::RETURN_HOME)) &&
        !coverageSkeletonReady()) {
      response->path.clear();
      response->status = mgg_msgs::srv::PlanObjective::Response::BLOCKED;
      response->reason = "waiting for current skeleton placement";
    }
    // Impl certifies normal and departure routes before leaving its budget.
    // The unchanged serialized result needs only the authority fence here.
    std::lock_guard<std::mutex> fence(cancellation_mutex_);
    mgg::planningCheckpoint();
  } catch (const mgg::PlanningInterrupted&) {
    ++cancellations_;
    ++graph_revision_;
    local_graph_->reset();
    best_path_.clear();
    response->path.clear();
    const bool superseded = request_generation_.load() != generation ||
                            outer_cancelled;
    response->status = superseded ? mgg_msgs::srv::PlanObjective::Response::BLOCKED
                                : mgg_msgs::srv::PlanObjective::Response::STALE_REVISION;
    response->reason = "planning cancelled: superseded or map authority expired/changed";
    refreshMapRevision();
    if (mola_map_) {
      response->component_id = mapping_snapshot_.component_id;
      response->map_epoch = mapping_snapshot_.epoch;
      response->mapping_graph_revision = mapping_snapshot_.graph_revision;
      response->geometry_revision = mapping_snapshot_.geometry_revision;
      response->map_source_stamp = mapping_snapshot_.source_stamp;
    }
  }
}

bool PlannerNode::onPlanRequestImpl(
    const std::shared_ptr<mgg_msgs::srv::PlannerSrv::Request> request,
    std::shared_ptr<mgg_msgs::srv::PlannerSrv::Response> response) {
  const std::lock_guard<std::recursive_mutex> lock(planner_mutex_);
  response->planning_bound_mode = request->bound_mode;
  response->session_id = request->session_id;
  response->request_id = request->request_id;
  if (!droneExplorationV2()) {
    // Ground exploration is guided (guidanceTick) and its paths come from
    // the local planner node: this service plans a drone's requests only.
    response->status = kStatusNoPath;
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
                         "plan request refused: ground exploration is guided");
    return false;
  }
  applyLatestOdometry();
  refreshMapRevision();
  StandingStartScope standing_scope(*this);
  const DeadlineScope budget(lattice_deadline_, 0.0);
  const auto request_bound_mode = robot_params_.bound_mode;
  try {
  refreshScoutingExclusions();
  withdrawUnplacedNeighbours();
  if (home_state_wait_started_) {
    response->status = kStatusNotReady;
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
                         "plan request refused: waiting for flight_state");
    return false;
  }
  if (!have_odometry_) {
    response->status = kStatusNotReady;
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
                         "plan request refused: no odometry");
    setAcquiringObservations(true);
    return false;
  }
  // The planner's state is its last odometry message; a plan from where the
  // robot was is completed at once by the controller where the robot is.
  if (secondsSince(last_odometry_received_) > odometry_stale_s_) {
    response->status = kStatusNotReady;
    RCLCPP_WARN(get_logger(), "plan request refused: odometry is %.1f s old",
                secondsSince(last_odometry_received_));
    return false;
  }
  return answerDronePlanRequest(request, response);
  } catch (const mgg::PlanningInterrupted&) {
    robot_params_.bound_mode = request_bound_mode;
    refreshNoGoZones();
    if (budget.cancelled_) throw;
    best_path_.clear();
    response->path.clear();
    response->status = kStatusNotReady;
    RCLCPP_WARN(get_logger(), "plan request refused: %s", budget.reason().c_str());
    return false;
  }
}

void PlannerNode::publishPlannerConfigState() {
  mgg_msgs::msg::PlannerConfigState state;
  state.incarnation = planner_config_state_.incarnation;
  state.generation = planner_config_state_.generation;
  state.stamp = planner_config_state_.stamp;
  state.last_plan_generation = planner_config_state_.last_plan_generation;
  state.region_active = exploration_region_.has_value();
  if (exploration_region_) {
    const auto& region = *exploration_region_;
    state.region_low.x = region.min_val.x();
    state.region_low.y = region.min_val.y();
    state.region_low.z = region.min_val.z();
    state.region_high.x = region.max_val.x();
    state.region_high.y = region.max_val.y();
    state.region_high.z = region.max_val.z();
  }
  state.target_active = exploration_target_.has_value();
  if (exploration_target_) {
    state.target.x = exploration_target_->x();
    state.target.y = exploration_target_->y();
    state.target.z = exploration_target_->z();
  }
  state.fleet_enabled = static_cast<bool>(fleet_);
  state.leaving_fleet = fleet_ && fleet_->leaving();
  // Metadata is copied unchanged above, so only applied fields can differ.
  // Generation zero is the unpublished initial state, even with fleet off.
  if (state.generation == 0 || state != planner_config_state_) {
    ++state.generation;
    state.stamp = now();
  }
  planner_config_state_ = state;
  planner_config_state_pub_->publish(state);
}

void PlannerNode::onExplorationTargetRequest(
    const std::shared_ptr<mgg_msgs::srv::PlannerSetExplorationTarget::Request>
        request,
    std::shared_ptr<mgg_msgs::srv::PlannerSetExplorationTarget::Response>
        response) {
  const std::lock_guard<std::recursive_mutex> lock(planner_mutex_);
  applyPendingCancel();
  if (!request->active) {
    if (exploration_target_.has_value()) {
      RCLCPP_INFO(get_logger(), "exploration target cleared");
    }
    exploration_target_.reset();
    publishPlannerConfigState();
    response->success = true;
    return;
  }
  const Eigen::Vector3d target(request->target.x, request->target.y,
                               request->target.z);
  if (!target.allFinite()) {
    response->success = false;
    response->message = "exploration target is not finite";
    return;
  }
  exploration_target_ = target;
  RCLCPP_INFO(get_logger(), "exploring toward (%.2f, %.2f, %.2f)", target.x(),
              target.y(), target.z());
  publishPlannerConfigState();
  response->success = true;
}

void PlannerNode::onLeaveFleet(
    const std::shared_ptr<std_srvs::srv::SetBool::Request> request,
    std::shared_ptr<std_srvs::srv::SetBool::Response> response) {
  const std::lock_guard<std::recursive_mutex> lock(planner_mutex_);
  if (!fleet_) {
    response->success = false;
    response->message = "fleet assignment is off";
    return;
  }
  if (request->data) {
    fleet_->leave(now().seconds());
    response->message = "left the fleet; claims released";
  } else {
    fleet_->rejoin();
    response->message = "rejoined the fleet";
  }
  ++tour_assignment_version_;
  publishPlannerConfigState();
  response->success = true;
}

void PlannerNode::onExplorationRegionRequest(
    const std::shared_ptr<mgg_msgs::srv::PlannerSetExplorationRegion::Request>
        request,
    std::shared_ptr<mgg_msgs::srv::PlannerSetExplorationRegion::Response>
        response) {
  const std::lock_guard<std::recursive_mutex> lock(planner_mutex_);
  if (!request->active) {
    if (exploration_region_) {
      const auto& min = exploration_region_->min_val;
      const auto& max = exploration_region_->max_val;
      RCLCPP_INFO(get_logger(),
                  "exploration region cleared: min (%.2f, %.2f, %.2f), "
                  "max (%.2f, %.2f, %.2f)",
                  min.x(), min.y(), min.z(), max.x(), max.y(), max.z());
    } else {
      RCLCPP_INFO(get_logger(), "exploration region cleared (none was active)");
    }
    exploration_region_.reset();
    ++tour_assignment_version_;
    publishPlannerConfigState();
    response->success = true;
    response->message = "exploration region cleared";
    return;
  }
  const Eigen::Vector3d min(request->min.x, request->min.y, request->min.z);
  const Eigen::Vector3d max(request->max.x, request->max.y, request->max.z);
  if (!min.allFinite() || !max.allFinite() ||
      !(min.array() < max.array()).all()) {
    response->success = false;
    response->message = "exploration region must be finite with min < max";
    return;
  }
  mgg::BoundedSpaceParams region;
  region.type = mgg::BoundedSpaceType::kCuboid;
  region.setBound(min, max);
  region.setCenter(Eigen::Vector3d(0, 0, 0), /*use_extension=*/false);
  exploration_region_ = region;
  RCLCPP_INFO(get_logger(),
              "exploration region set: min (%.2f, %.2f, %.2f), "
              "max (%.2f, %.2f, %.2f)",
              min.x(), min.y(), min.z(), max.x(), max.y(), max.z());
  // The tour's candidates change: solve again.
  ++tour_assignment_version_;
  publishPlannerConfigState();
  response->success = true;
  response->message = "exploring inside the region only";
}

void PlannerNode::onFlightReach(const std_msgs::msg::Float64::SharedPtr msg) {
  if (std::isnan(msg->data) || msg->data < 0.0) return;
  const std::lock_guard<std::recursive_mutex> lock(planner_mutex_);
  if (msg->data != flight_reach_m_) ++tour_assignment_version_;
  flight_reach_m_ = msg->data;
}

void PlannerNode::onFlightState(const std_msgs::msg::String::SharedPtr msg) {
  const std::lock_guard<std::recursive_mutex> lock(planner_mutex_);
  if (home_state_wait_started_) {
    auto map_read = mapReadLease();
    // A late state must not lift home if the deadline passed before the
    // timer callback could acquire the planner mutex.
    seedGlobalGraph();
    latest_flight_state_ = msg->data;
    seedGlobalGraph();
  } else {
    latest_flight_state_ = msg->data;
  }
  rerootHomeOnLateLandedState();
}

void PlannerNode::rerootHomeOnLateLandedState() {
  if (!home_seeded_on_timeout_ || !latest_flight_state_) return;
  // Decided once, on the first state after the timeout seed: a later
  // "landed" may be anywhere the drone flew to.
  home_seeded_on_timeout_ = false;
  if (*latest_flight_state_ != std::string(kFlightStateLanded)) return;
  mgg::Vertex* home = findGlobalVertex(kHomeVertexId);
  if (home == nullptr) return;
  // drone-r3: SwarmDeck's adapter connected 50 s after the planner's wait
  // timed out. Home stayed on the pad, its box in the floor, joined to no
  // edge: every return cost was infinite and the reach cap refused every
  // cluster, while Return Home to the take-off height routed.
  const double moved =
      (current_state_.head<3>() - home_seed_pose_.head<3>()).norm();
  if (left_standing_start_ || moved >= kStandingStartMoveM) {
    RCLCPP_WARN(get_logger(),
                "late flight_state 'landed' after the home was seeded "
                "unlifted, but the drone moved %.2f m since: home stays at "
                "(%.2f, %.2f, %.2f)",
                moved, home->state.x(), home->state.y(), home->state.z());
    return;
  }
  const Eigen::Vector3d was = home->state.head<3>();
  mgg::StateVec lifted = current_state_;
  lifted[2] += aerial_home_height_m_;
  // Its edges were checked where it was.
  const auto neighbours = global_graph_->edge_map_[kHomeVertexId];
  for (const auto& [other, cost] : neighbours) {
    (void)cost;
    if (auto* u = findGlobalVertex(other)) global_graph_->removeEdge(home, u);
    auto& edges = global_graph_->edge_map_[other];
    edges.erase(std::remove_if(edges.begin(), edges.end(),
                               [](const auto& edge) {
                                 return edge.first == kHomeVertexId;
                               }),
                edges.end());
  }
  global_graph_->edge_map_[kHomeVertexId].clear();
  for (auto& [sender, placement] : global_graph_->neighbour_placements_) {
    (void)sender;
    for (auto it = placement.merge_owned_edges.begin();
         it != placement.merge_owned_edges.end();) {
      it = it->first == kHomeVertexId || it->second == kHomeVertexId
               ? placement.merge_owned_edges.erase(it)
               : std::next(it);
    }
  }
  global_graph_->updateVertexState(kHomeVertexId, lifted);
  home->is_hanging = false;
  home_seeded_landed_ = true;
  // Rebuilds from the same keyframes now lift the first one.
  for (std::string& inputs : last_roadmap_rebuild_inputs_) inputs.clear();
  ++graph_revision_;
  ++home_reroots_;
  RCLCPP_INFO(get_logger(),
              "late flight_state 'landed': home re-rooted at take-off height "
              "(%.2f, %.2f, %.2f), was (%.2f, %.2f, %.2f), %zu edge(s) cut",
              lifted.x(), lifted.y(), lifted.z(), was.x(), was.y(), was.z(),
              neighbours.size());
}

std::vector<mgg::FrontierCluster> PlannerNode::insideExplorationRegion(
    std::vector<mgg::FrontierCluster> clusters) const {
  if (!exploration_region_) return clusters;
  clusters.erase(std::remove_if(clusters.begin(), clusters.end(),
                                [this](const mgg::FrontierCluster& cluster) {
                                  return !exploration_region_->isInsideSpace(
                                      cluster.position);
                                }),
                 clusters.end());
  return clusters;
}

void PlannerNode::onObjectiveRequestImpl(
    const std::shared_ptr<mgg_msgs::srv::PlanObjective::Request> request,
    std::shared_ptr<mgg_msgs::srv::PlanObjective::Response> response) {
  using Service = mgg_msgs::srv::PlanObjective;
  const std::lock_guard<std::recursive_mutex> lock(planner_mutex_);
  applyLatestOdometry();
  refreshMapRevision();
  StandingStartScope standing_scope(*this);
  const bool bounded_ground = robot_params_.type == mgg::RobotType::kGroundRobot;
  DeadlineScope budget(lattice_deadline_, bounded_ground
      ? (request->objective == Service::Request::RETURN_HOME
          ? global_route_time_budget_s_ : navigate_time_budget_s_)
      : 0.0);
  // Every answer is logged with the objective, where the robot is and the
  // goal it asked for: a refusal alone does not say which objective it
  // answered or where it was going (run 5, 2026-09-25).
  std::string route_note;
  struct LogAnswer {
    std::function<void()> log;
    ~LogAnswer() { log(); }
  } log_answer{[this, &request, &response, &route_note]() {
    const char* objective =
        request->objective == Service::Request::NAVIGATE      ? "NAVIGATE"
        : request->objective == Service::Request::RETURN_HOME ? "RETURN_HOME"
                                                              : "UNKNOWN";
    const auto& g = request->goal.position;
    if (response->status == Service::Response::SUCCEEDED ||
        response->status == Service::Response::CONTINUE_ROUTE) {
      RCLCPP_INFO(get_logger(),
                  "objective %s route (robot at %.2f, %.2f; goal %.2f, %.2f, "
                  "%.2f): %zu poses %s",
                  objective, current_state_.x(), current_state_.y(), g.x, g.y,
                  g.z, response->path.size(), route_note.c_str());
      return;
    }
    const char* status =
        response->status == Service::Response::UNREACHABLE      ? "unreachable"
        : response->status == Service::Response::STALE_REVISION ? "stale map"
        : response->status == Service::Response::BLOCKED        ? "blocked"
                                                          : "unsupported";
    RCLCPP_WARN(get_logger(),
                "objective %s refused (robot at %.2f, %.2f; goal %.2f, %.2f, "
                "%.2f): %s: %s",
                objective, current_state_.x(), current_state_.y(), g.x, g.y,
                g.z, status, response->reason.c_str());
  }};
  const RestoreScope restore_terrain_root(planning_terrain_root_);
  try {
  capturePlanningTerrainRoot();
  local_route_profile_.clear();
  refreshNoGoZones();
  withdrawUnplacedNeighbours();
  auto map_read = mapReadLease();
  refreshMapRevision();
  // The route is planned on the map the caller names; a request for another
  // map is answered with the one in service so the caller can tell.
  if (mola_map_ != nullptr) {
    response->component_id = mapping_snapshot_.component_id;
    response->map_epoch = mapping_snapshot_.epoch;
    response->mapping_graph_revision = mapping_snapshot_.graph_revision;
    response->geometry_revision = mapping_snapshot_.geometry_revision;
    response->map_source_stamp = mapping_snapshot_.source_stamp;
    if (!have_mapping_snapshot_ ||
        request->component_id != mapping_snapshot_.component_id ||
        request->map_epoch != mapping_snapshot_.epoch) {
      response->status = Service::Response::STALE_REVISION;
      response->reason = "the requested map is not the one in service";
      return;
    }
  }
  if (home_state_wait_started_) {
    response->status = Service::Response::BLOCKED;
    response->reason = "waiting for flight_state";
    return;
  }
  if (!have_odometry_ || !map_->getStatus()) {
    response->status = Service::Response::BLOCKED;
    response->reason = have_odometry_ ? "acquiring observations" : "no odometry";
    setAcquiringObservations(true);
    return;
  }
  if (secondsSince(last_odometry_received_) > odometry_stale_s_) {
    response->status = Service::Response::BLOCKED;
    response->reason = "odometry is stale";
    return;
  }
  if (droneExplorationV2() && coverage_ &&
      request->objective == Service::Request::RETURN_HOME) {
    refreshCoverageSkeleton();
    const auto active = mola_map_ ? mola_map_->activeRequest() : std::nullopt;
    const auto goal = fromPoseMsg(request->goal);
    if (!active || !selector_driver_ || !coverageSkeletonReady() || !goal.allFinite()) {
      response->status = Service::Response::BLOCKED;
      response->reason = "waiting for anchored aerial home and finite hover goal";
      return;
    }
    const Eigen::Isometry3d navigation_from_deployment =
        active->component_from_navigation.inverse() * active->deployment_from_component.inverse();
    const auto leg = mgg::aerialHomeLeg(coverageSkeletonHomeRoute(),
        navigation_from_deployment, current_state_, goal,
        [&](const auto& path) {
          std::vector<mgg::StateVec> admitted;
          if (path.empty()) return admitted;
          admitted.push_back(path.front());
          for (std::size_t i = 1; i < path.size(); ++i) {
            if (!selector_driver_->homeEndpointAdmissible(path[i], now())) break;
            admitted.push_back(path[i]);
          }
          return admitted;
        });
    std::vector<Eigen::Vector3d> points;
    for (const auto& pose : leg.path) points.push_back(pose.head<3>());
    if (leg.status == mgg::AerialHomeLegStatus::kBlocked || leg.path.empty() ||
        !coverageSkeletonReady() || !no_go_.pathAdmissible(points)) {
      response->status = Service::Response::BLOCKED;
      response->reason = leg.status == mgg::AerialHomeLegStatus::kBlocked
          ? leg.reason : "home exclusion or authority unavailable";
      return;
    }
    for (const auto& pose : leg.path) response->path.push_back(toPoseMsg(pose));
    response->status = leg.status == mgg::AerialHomeLegStatus::kComplete
        ? Service::Response::SUCCEEDED : Service::Response::CONTINUE_ROUTE;
    response->home_route_length_available = leg.home_route_length_available;
    response->estimated_home_route_length_m = leg.estimated_home_route_length_m;
    response->reason = leg.reason;
    return;
  }
  // A drone navigates as a ground robot does, over guidance, but along the
  // space it has flown: the fleet's trails are 2-D, at no height it can fly.
  const bool aerial_navigate = droneExplorationV2() &&
      request->objective == Service::Request::NAVIGATE;
  if ((objectiveRouteIsGuidance() || aerial_navigate) && coverage_) {
    if (request->objective != Service::Request::NAVIGATE &&
        request->objective != Service::Request::RETURN_HOME) {
      response->status = Service::Response::UNSUPPORTED_OBJECTIVE;
      response->reason = "objective must be NAVIGATE or RETURN_HOME";
      return;
    }
    const Eigen::Vector3d goal(request->goal.position.x, request->goal.position.y,
                               request->goal.position.z);
    if (request->objective == Service::Request::NAVIGATE && !goal.allFinite()) {
      response->status = Service::Response::UNSUPPORTED_OBJECTIVE;
      response->reason = "goal is not finite";
      return;
    }
    refreshCoverageSkeleton();
    std::vector<geometry_msgs::msg::Point> guidance;
    // A drone: the shortest way along its own flown trail. A ground robot:
    // anywhere any robot has been; home keeps its anchored route.
    if (aerial_navigate ? !droneFlownRoute(goal, guidance) :
        !(request->objective == Service::Request::NAVIGATE &&
          coverageTrailRoute(goal, guidance)) &&
        !coverageObjectiveRoute(goal, guidance,
        request->objective == Service::Request::RETURN_HOME) &&
        // Home without an anchored skeleton route: back along its own trail.
        !(request->objective == Service::Request::RETURN_HOME &&
          coverageTrailRoute(Eigen::Vector3d::Constant(
              std::numeric_limits<double>::quiet_NaN()), guidance))) {
      response->status = Service::Response::BLOCKED;
      response->reason = aerial_navigate ? "no flown way to the goal"
          : "anchored skeleton/home guidance unavailable";
      return;
    }
    // A route that enters a no-go zone is no route: whoever flies the
    // guidance flies it as given, and a ground robot's local planner refuses
    // every path into the zone and stands before it (fleet6-base-r1,
    // 2026-11-14).
    std::vector<Eigen::Vector3d> points{current_state_.head<3>()};
    for (const auto& point : guidance) points.emplace_back(point.x, point.y, point.z);
    if (!no_go_.pathAdmissible(points)) {
      response->status = Service::Response::BLOCKED;
      response->reason = "the route enters a no-go zone";
      return;
    }
    for (const auto& point : guidance) {
      geometry_msgs::msg::Pose pose;
      pose.position = point;
      pose.orientation.w = 1;
      response->path.push_back(pose);
    }
    response->status = Service::Response::SUCCEEDED;
    response->reason = aerial_navigate
        ? "the drone's flown trail; its local planner or EGO owns the motion"
        : "anchored skeleton guidance; rolling local planner certifies motion";
    return;
  }
  mgg::StateVec goal;
  double tolerance = 0.0;
  // Return Home with no finite goal routes to vertex 0, which a rebuild
  // (the robot's pose not linking) moves to the home keyframe.
  bool home_is_vertex_zero = false;
  if (request->objective == Service::Request::RETURN_HOME) {
    // The caller's home is the home keyframe through its current map
    // correction, and it refuses a route that does not end there. Vertex 0
    // is where odometry started, which any correction moves off that home,
    // so it stands in only for a goal that is not finite. Tolerance 0 links
    // the goal itself into the graph.
    goal = fromPoseMsg(request->goal);
    if (!goal.allFinite()) {
      const mgg::Vertex* home = findGlobalVertex(0);
      if (home == nullptr) {
        response->status = Service::Response::UNREACHABLE;
        response->reason = "no home recorded yet";
        return;
      }
      goal = home->state;
      tolerance = 1e-3;
      home_is_vertex_zero = true;
    }
  } else if (request->objective == Service::Request::NAVIGATE) {
    goal = fromPoseMsg(request->goal);
    if (!goal.allFinite()) {
      response->status = Service::Response::UNSUPPORTED_OBJECTIVE;
      response->reason = "goal is not finite";
      return;
    }
  } else {
    response->status = Service::Response::UNSUPPORTED_OBJECTIVE;
    response->reason = "objective must be NAVIGATE or RETURN_HOME";
    return;
  }
  seedGlobalGraph();
  std::vector<mgg::StateVec> route;
  std::string reason;
  // A goal within the local box is a local plan: the grid graph is the
  // paper's local planner and is finer than the roadmap. Anything farther,
  // or a goal the lattice cannot reach, routes over the global graph.
  std::string local_reason;
  mgg::PathOkFn turns_ok;
  const bool local =
      request->objective == Service::Request::NAVIGATE &&
      routeOverLocalLattice(goal, route, turns_ok, local_reason);
  const int rebuilds_before = roadmap_rebuilds_;
  if (!local && bounded_ground) budget.useBudget(global_route_time_budget_s_);
  bool routed =
      local || routeOverGlobalGraph(goal, tolerance, route, turns_ok, reason,
          request->objective == Service::Request::RETURN_HOME && droneExplorationV2());
  if (home_is_vertex_zero && roadmap_rebuilds_ != rebuilds_before) {
    // The goal was the old vertex 0 (the seed where the planner started);
    // the rebuilt graph's vertex 0 is the home keyframe.
    goal = findGlobalVertex(0)->state;
    routed = routeOverGlobalGraph(goal, tolerance, route, turns_ok, reason,
        request->objective == Service::Request::RETURN_HOME && droneExplorationV2());
  }
  if (!routed) {
    if (!local_reason.empty()) reason += "; local lattice: " + local_reason;
    if (!local_route_profile_.empty()) {
      reason += " [" + local_route_profile_ + "]";
    }
    response->status = Service::Response::UNREACHABLE;
    response->reason = reason;
    return;
  }
  const bool anytime = bounded_ground && !local;
  // The final checks of the route as it will be sent. A failure fills
  // *response.
  const auto certify_route = [&] {
    // shortcutAndResample empties a ground route only for the terrain
    // contract (groundPathAdmissible): never a SUCCEEDED empty route.
    if (route.empty()) {
      response->status = Service::Response::BLOCKED;
      response->reason = "sent ground path violates step/inclination contract";
      return false;
    }
    if (!route.empty() && !standingStartGoalAdmissible(route.back())) {
      response->status = Service::Response::UNREACHABLE;
      response->reason = "the goal intersects the standing-start arrival band";
      return false;
    }
    if (!noGoAdmissible(route)) {
      response->status = Service::Response::UNREACHABLE;
      response->reason = "the route enters a no-go zone";
      return false;
    }
    // The final sent-path terrain contract, here too so a polished route
    // that breaks it falls back to the certified raw route.
    mgg::PathType sent_points;
    for (const auto& pose : route) sent_points.push_back(pose.head<3>());
    if (!groundPathAdmissible(sent_points)) {
      response->status = Service::Response::BLOCKED;
      response->reason = "sent ground path violates step/inclination contract";
      return false;
    }
    return true;
  };
  if (!anytime) {
    shortcutAndResample(route, turns_ok, /*lattice_route=*/local);
    if (!certify_route()) return;
  } else {
    // Anytime: certify the raw graph route first, without side effects, so
    // a certified route is in hand before the optional polish. Its failure
    // is not final. Then the base order (shortcut, then the same checks)
    // decides; the raw route stands in when the deadline cuts that short or
    // the polished route fails its checks. Cancellation always aborts.
    const std::vector<mgg::StateVec> graph_route = route;
    const auto request_response = *response;
    const auto raw_started = std::chrono::steady_clock::now();
    // The unpolished graph route must also carry outgoing headings, as the
    // shortcut normally supplies them. Do not interpolate uncertified leaps.
    for (std::size_t i = 0; i + 1 < route.size(); ++i) {
      const Eigen::Vector2d step = (route[i + 1] - route[i]).head<2>();
      if (step.norm() > 1e-9) route[i][3] = std::atan2(step.y(), step.x());
    }
    if (route.size() > 1) route.back()[3] = route[route.size() - 2][3];
    const bool raw_certified = certify_route();
    raw_route_certification_ms_ = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - raw_started).count();
    const std::vector<mgg::StateVec> raw_route = route;
    const auto raw_response = *response;
    *response = request_response;
    bool polished_certified = false;
    bool polish_expired = false;
    try {
      mgg::planningCheckpoint();
      route = graph_route;
      shortcutAndResample(route, turns_ok, /*lattice_route=*/false);
      polished_certified = certify_route();
    } catch (const mgg::PlanningInterrupted&) {
      if (budget.cancelled_ || !budget.exhausted_) throw;
      polish_expired = true;
    }
    if (!polished_certified) {
      if (raw_certified) {
        const std::string polished_refusal = response->reason;
        route = raw_route;
        *response = raw_response;
        path_shortcut_corners_ = static_cast<int>(route.size());
        path_shortcut_to_ = path_shortcut_corners_;
        if (!reason.empty()) reason += "; ";
        reason += polish_expired
            ? "kept certified global route: final shortcut polish stopped at the request deadline"
            : "kept certified global route: the polished route failed its final checks (" +
                  polished_refusal + ")";
      } else if (polish_expired) {
        // Only the raw route was checked to the end: its verdict.
        *response = raw_response;
        response->reason += "; final shortcut polish stopped at the request deadline";
        return;
      } else {
        // Both checked to the end: the polished verdict, as at base.
        return;
      }
    }
  }
  // Both the selected raw fallback and polish have passed certify_route.
  // toPoseMsg preserves their certified XYZ exactly; no geometry changes
  // occur from here through the outer authority fence. Reuse that evidence,
  // especially after an expired polish: never project the route again.
  if (anytime) budget.finishCertifiedResult();
  response->status = Service::Response::SUCCEEDED;
  for (const mgg::StateVec& s : route) response->path.push_back(toPoseMsg(s));
  char note[160];
  std::snprintf(note, sizeof(note),
                "to (%.2f, %.2f) over the %s (%d corners)", goal.x(), goal.y(),
                local ? "local lattice" : "global graph",
                path_shortcut_corners_);
  route_note = note;
  if (!local && !reason.empty()) {
    route_note += "; " + reason;
    response->reason = reason;
  }
  if (local && !local_route_profile_.empty()) {
    route_note += " [" + local_route_profile_ + "]";
  }
  mgg::planningCheckpoint();
  } catch (const mgg::PlanningInterrupted&) {
    if (budget.cancelled_) {
      response->path.clear();
      response->status = Service::Response::BLOCKED;
      response->reason = budget.reason();
      throw;
    }
    response->path.clear();
    response->status = budget.cancelled_
        ? mgg_msgs::srv::PlanObjective::Response::BLOCKED
        : mgg_msgs::srv::PlanObjective::Response::UNREACHABLE;
    response->reason = budget.reason();
    RCLCPP_WARN(get_logger(), "%s", response->reason.c_str());
  }
}

// ---------------------------------------------------------------------------
// Outputs

void PlannerNode::publishPath() {
  std::lock_guard<std::mutex> fence(cancellation_mutex_);
  mgg::planningCheckpoint();
  publishPathUnderCancellationFence();
}

void PlannerNode::publishPathUnderCancellationFence() {
  nav_msgs::msg::Path msg;
  msg.header.stamp = now();
  msg.header.frame_id = world_frame_;
  for (const mgg::StateVec& s : best_path_) {
    geometry_msgs::msg::PoseStamped pose;
    pose.header = msg.header;
    pose.pose = toPoseMsg(s);
    msg.poses.push_back(pose);
  }
  path_pub_->publish(msg);
}

mgg_msgs::msg::Graph PlannerNode::ownGraphMessage() {
  const std::lock_guard<std::recursive_mutex> lock(planner_mutex_);
  if (global_graph_->getNumVertices() == 0) return {};
  // Exchanged at ground height: a neighbour of another platform drives at
  // its own height above the same floor (mergeNeighbourGraph).
  auto msg = toGraphMsg(*global_graph_,
                        static_cast<int>(planning_params_.robot_id),
                        receiverPlatform().driving_height);
  msg.header.stamp = now();
  msg.header.frame_id = world_frame_;
  return msg;
}

void PlannerNode::publishOwnGraph() {
  // Runs on a timer, so it can land in the middle of a planning cycle
  // rewriting the very graph it is serialising; ownGraphMessage locks.
  const auto msg = ownGraphMessage();
  if (msg.vertices.empty()) return;
  graph_pub_->publish(msg);
}

void PlannerNode::publishMarkers() {
  if (marker_pub_->get_subscription_count() == 0) return;
  const std::lock_guard<std::recursive_mutex> lock(planner_mutex_);

  visualization_msgs::msg::MarkerArray array;
  const auto edges_of = [this](mgg::GraphManager& graph, const char* ns,
                               float r, float g, float b, float width) {
    visualization_msgs::msg::Marker edges;
    edges.header.frame_id = world_frame_;
    edges.header.stamp = now();
    edges.ns = ns;
    edges.type = visualization_msgs::msg::Marker::LINE_LIST;
    edges.action = visualization_msgs::msg::Marker::ADD;
    edges.scale.x = width;
    edges.color.r = r;
    edges.color.g = g;
    edges.color.b = b;
    edges.color.a = 0.8;
    edges.pose.orientation.w = 1.0;
    std::pair<mgg::Graph::GraphType::edge_iterator,
              mgg::Graph::GraphType::edge_iterator> range;
    graph.graph_->getEdgeIterator(range);
    for (auto it = range.first; it != range.second; ++it) {
      const auto property = graph.graph_->getEdgeProperty(it);
      const mgg::Vertex* u = graph.getVertex(std::get<0>(property));
      const mgg::Vertex* v = graph.getVertex(std::get<1>(property));
      if (u == nullptr || v == nullptr) continue;
      geometry_msgs::msg::Point a, b;
      a.x = u->state[0]; a.y = u->state[1]; a.z = u->state[2];
      b.x = v->state[0]; b.y = v->state[1]; b.z = v->state[2];
      edges.points.push_back(a);
      edges.points.push_back(b);
    }
    return edges;
  };
  const auto points_of = [this](mgg::GraphManager& graph, const char* ns,
                                mgg::VertexType only, bool filter, float r,
                                float g, float b, float size) {
    visualization_msgs::msg::Marker points;
    points.header.frame_id = world_frame_;
    points.header.stamp = now();
    points.ns = ns;
    points.type = visualization_msgs::msg::Marker::POINTS;
    points.action = visualization_msgs::msg::Marker::ADD;
    points.scale.x = size;
    points.scale.y = size;
    points.color.r = r;
    points.color.g = g;
    points.color.b = b;
    points.color.a = 1.0;
    points.pose.orientation.w = 1.0;
    for (const auto& entry : graph.vertices_map_) {
      if (entry.second == nullptr) continue;
      if (filter && entry.second->type != only) continue;
      geometry_msgs::msg::Point p;
      p.x = entry.second->state[0];
      p.y = entry.second->state[1];
      p.z = entry.second->state[2];
      points.points.push_back(p);
    }
    return points;
  };

  // The local lattice: where the planner considered standing and where it
  // believes it can drive, which is the part that shows a graph split by an
  // obstacle or stranded in a corner.
  array.markers.push_back(points_of(*local_graph_, "local_graph",
                                    mgg::VertexType::kUnvisited, false, 0.0f,
                                    1.0f, 0.0f, 0.15f));
  array.markers.push_back(
      edges_of(*local_graph_, "local_graph_edges", 0.0f, 0.6f, 1.0f, 0.03f));
  auto frontiers = points_of(*local_graph_, "frontiers",
                             mgg::VertexType::kFrontier, true, 1.0f, 0.2f,
                             0.2f, 0.25f);
  if (!frontiers.points.empty()) array.markers.push_back(frontiers);

  // The global graph: the roadmap and its frontiers.
  if (global_graph_->getNumVertices() > 0) {
    array.markers.push_back(edges_of(*global_graph_, "global_graph_edges",
                                     1.0f, 0.8f, 0.2f, 0.05f));
    auto global_frontiers = points_of(*global_graph_, "global_frontiers",
                                      mgg::VertexType::kFrontier, true, 1.0f,
                                      0.0f, 0.6f, 0.3f);
    if (!global_frontiers.points.empty()) {
      array.markers.push_back(global_frontiers);
    }
  }

  // Swarm graph merge beacons.
  const rclcpp::Time current_time = now();
  recent_merges_.erase(
      std::remove_if(recent_merges_.begin(), recent_merges_.end(),
                     [&](const MergeEvent& ev) {
                       return (current_time - ev.stamp).seconds() > 3.0;
                     }),
      recent_merges_.end());
  if (!recent_merges_.empty()) {
    visualization_msgs::msg::Marker merge_marker;
    merge_marker.header.frame_id = world_frame_;
    merge_marker.header.stamp = current_time;
    merge_marker.ns = "graph_merges";
    merge_marker.type = visualization_msgs::msg::Marker::LINE_LIST;
    merge_marker.action = visualization_msgs::msg::Marker::ADD;
    merge_marker.scale.x = 0.08;
    merge_marker.color.g = 1.0;
    merge_marker.color.b = 1.0;
    merge_marker.color.a = 1.0;
    merge_marker.pose.orientation.w = 1.0;
    for (const auto& ev : recent_merges_) {
      const double r = 0.6;
      geometry_msgs::msg::Point a, b, c, d;
      a.x = ev.their_pos.x() - r; a.y = ev.their_pos.y(); a.z = ev.their_pos.z();
      b.x = ev.their_pos.x() + r; b.y = ev.their_pos.y(); b.z = ev.their_pos.z();
      c.x = ev.their_pos.x(); c.y = ev.their_pos.y() - r; c.z = ev.their_pos.z();
      d.x = ev.their_pos.x(); d.y = ev.their_pos.y() + r; d.z = ev.their_pos.z();
      merge_marker.points.push_back(a);
      merge_marker.points.push_back(b);
      merge_marker.points.push_back(c);
      merge_marker.points.push_back(d);
    }
    array.markers.push_back(merge_marker);
  }

  marker_pub_->publish(array);
}

}  // namespace mgg_ros
