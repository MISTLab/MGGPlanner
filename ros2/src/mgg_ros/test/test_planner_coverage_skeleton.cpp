// Reuse the native MOLA fixture without registering the large legacy suite.
#define MGG_DRONE_PLAN_REQUEST_FIXTURE_ONLY
#include "test_planner_node.cpp"

namespace mgg_ros {
struct CoverageSkeletonTestPeer {
  static void moveCurrent(PlannerNode& node, const Eigen::Vector3d& point) {
    node.current_state_.head<3>() = point;
  }
  static auto observed(const PlannerNode& node) { return node.coverage_evidence_; }
  // The cell seen `factor` times as much, its frontiers unchanged.
  static void reobserve(PlannerNode& node, const mgg::CoverageCellId& cell, double factor) {
    auto evidence = std::make_shared<mgg::CoverageEvidence>(*node.coverage_evidence_);
    auto& seen = evidence->cells.at(cell).observed_voxels;
    seen = std::uint64_t(double(seen) * factor);
    node.coverage_evidence_ = evidence;
  }
  static auto cellOf(const PlannerNode& node, const Eigen::Vector3d& deployment) {
    return node.coverage_->id(deployment, mgg::CoverageLayer::kGround);
  }
  static void currentPose(PlannerNode& node, const Eigen::Vector3d& point) {
    node.current_state_.head<3>() = point;
  }
  static void visited(PlannerNode& node, std::vector<Eigen::Vector2d> trail) {
    node.coverage_visited_ = std::move(trail);
    node.coverage_visited_z_.clear();
  }
  static void visitedAtHeights(PlannerNode& node, const std::vector<Eigen::Vector3d>& trail) {
    node.coverage_visited_.clear();
    node.coverage_visited_z_.clear();
    for (const auto& point : trail) {
      node.coverage_visited_.push_back(point.head<2>());
      node.coverage_visited_z_.push_back(point.z());
    }
  }
  static void noGoZone(PlannerNode& node, double x, double y) {
    node.no_go_zones_ = {Eigen::Vector2d(x, y)};
    node.refreshNoGoZones();
  }
  static auto objective(PlannerNode& node, const Eigen::Vector3d& goal) {
    // The map in service is the rig's.
    const auto authority = node.mola_map_->activeRequest();
    node.have_mapping_snapshot_ = node.have_odometry_ = true;
    node.last_odometry_received_ = std::chrono::steady_clock::now();
    node.mapping_snapshot_.component_id = authority->component_id;
    node.mapping_snapshot_.epoch = authority->epoch;
    auto request = std::make_shared<mgg_msgs::srv::PlanObjective::Request>();
    request->objective = request->NAVIGATE;
    request->component_id = node.mapping_snapshot_.component_id;
    request->map_epoch = node.mapping_snapshot_.epoch;
    request->goal.position.x = goal.x();
    request->goal.position.y = goal.y();
    request->goal.position.z = goal.z();
    request->goal.orientation.w = 1;
    auto response = std::make_shared<mgg_msgs::srv::PlanObjective::Response>();
    node.onObjectiveRequest(request, response);
    return response;
  }
  static void robotId(PlannerNode& node, unsigned id) { node.planning_params_.robot_id = id; }
  static auto others(const PlannerNode& node) { return node.coverageVisited(); }
  static auto intents(const PlannerNode& node) { return node.peerIntents(); }
  static auto droneTrail(const PlannerNode& node) { return node.droneTrail(); }
  static auto refused(const PlannerNode& node) { return node.coverage_refused_; }
  static double width(const PlannerNode& node) { return node.bodyWidth(); }
  static auto shared(const PlannerNode& node) { return node.sharedFrontiers(); }
  static bool closed(PlannerNode& node, const Eigen::Vector3d& point) {
    return node.inTroubleSpot(point);
  }
  static void noGo(PlannerNode& node, std::vector<Eigen::Vector2d> centres) {
    node.no_go_zones_ = std::move(centres);
  }
  static void blocked(PlannerNode& node, const geometry_msgs::msg::PoseArray& spots) {
    node.onBlockedSpots(std::make_shared<geometry_msgs::msg::PoseArray>(spots));
  }
  static void pathEnd(PlannerNode& node, const Eigen::Vector3d& point) {
    node.noteCoveragePathEnd(point);
  }
  // A peer's snapshot as it arrives over the mesh, under the map's own
  // evidence whatever a test has installed since.
  static void hear(PlannerNode& node, const nlohmann::json& snapshot) {
    const auto installed = node.coverage_evidence_;
    node.coverage_evidence_ = node.mola_map_->coverageEvidence();
    auto message = std::make_shared<std_msgs::msg::String>();
    message->data = snapshot.dump();
    node.onCoveragePeerState(message);
    node.coverage_evidence_ = installed;
  }
  static nlohmann::json peer(PlannerNode& node, int id, int type,
      const std::vector<Eigen::Vector2d>& trail, const std::optional<Eigen::Vector2d>& position,
      const std::optional<Eigen::Vector2d>& heading = std::nullopt) {
    static std::uint64_t sequence = 0;
    using Json = nlohmann::json;
    Json snapshot{{"version", 1}, {"source_robot", id}, {"robot_type", type}, {"boot", 1},
        {"sequence", ++sequence},
        {"deployment_frame", node.coverage_->revision().deployment_frame},
        {"offers", Json::array()}, {"results", Json::array()}, {"cells", Json::array()},
        {"component_id", "peer"}, {"geometry_revision", "peer"},
        {"evidence", {{"map_epoch", 1}, {"map_revision", 1},
                      {"solution_order", Json::array({1, 1})}, {"solution_origin", 1}}},
        {"trail", Json::array()}};
    for (const auto& point : trail) snapshot["trail"].push_back(Json::array({point.x(), point.y()}));
    if (position) snapshot["position"] = Json::array({position->x(), position->y()});
    if (heading) snapshot["heading"] = Json::array({heading->x(), heading->y()});
    hear(node, snapshot);
    return snapshot;
  }
  // The snapshot this robot sends the others, as published (and latched).
  static nlohmann::json sent(const std::shared_ptr<PlannerNode>& node) {
    using namespace std::chrono_literals;
    const auto installed = node->coverage_evidence_;
    node->coverage_evidence_ = node->mola_map_->coverageEvidence();
    node->publishCoverageAttempts();
    node->coverage_evidence_ = installed;
    auto listener = std::make_shared<rclcpp::Node>("coverage_listener");
    nlohmann::json heard;
    auto subscription = listener->create_subscription<std_msgs::msg::String>(
        "coverage_attempts", rclcpp::QoS(1).reliable().transient_local(),
        [&](std_msgs::msg::String::ConstSharedPtr message) {
          heard = nlohmann::json::parse(message->data);
        });
    rclcpp::executors::SingleThreadedExecutor executor;
    executor.add_node(listener);
    const auto until = std::chrono::steady_clock::now() + 2s;
    while (heard.is_null() && std::chrono::steady_clock::now() < until) {
      executor.spin_some();
      std::this_thread::sleep_for(1ms);
    }
    return heard;
  }
  static bool trailRoute(const PlannerNode& node, const Eigen::Vector3d& goal,
                         std::vector<geometry_msgs::msg::Point>& route) {
    return node.coverageTrailRoute(goal, route);
  }
  static auto dronePlan(PlannerNode& node) {
    auto request = std::make_shared<mgg_msgs::srv::PlannerSrv::Request>();
    request->session_id = "explore";
    auto response = std::make_shared<mgg_msgs::srv::PlannerSrv::Response>();
    node.answerDronePlanRequest(request, response);
    return response;
  }
  static void localExhausted(PlannerNode& node, bool value) {
    node.coverage_local_exhausted_ = value;
  }
  static void localStatus(PlannerNode& node, const std::string& reason) {
    auto msg = std::make_shared<mgg_msgs::msg::LocalPlannerStatus>();
    msg->status = msg->BLOCKED;
    msg->reason = reason;
    node.onLocalPlannerStatus(msg);
  }
  static void ageNoGain(PlannerNode& node, double seconds) {
    if (node.coverage_no_gain_since_) *node.coverage_no_gain_since_ -= seconds;
  }
  static void at(PlannerNode& node, double seconds) {
    auto* clock = node.get_clock()->get_clock_handle();
    ASSERT_EQ(rcl_enable_ros_time_override(clock), RCL_RET_OK);
    ASSERT_EQ(rcl_set_ros_time_override(clock, rcl_time_point_value_t(seconds * 1e9)), RCL_RET_OK);
  }
  static void aerial(PlannerNode& node) { node.robot_params_.type = mgg::RobotType::kAerialRobot; }
  static auto homeStatus(const PlannerNode& node) { return nlohmann::json::parse(node.coverage_home_last_status_); }
  static void groundReferenceOffset(PlannerNode& node, double offset) {
    node.planning_params_.max_ground_height = node.robot_params_.size.z() / 2 + offset;
  }
  static bool certified(PlannerNode& node, const std::vector<mgg::StateVec>& route) {
    const auto authority = node.mola_map_->activeRequest();
    return authority && node.addCoverageCertifiedRoute(route, *authority);
  }

  static void coverage(PlannerNode& node, int type = 0) {
    node.robot_params_.coverage_type = type;
    node.refreshCoverage();
    // As after the local planner reported no exploration gain in its window.
    node.coverage_local_exhausted_ = true;
  }
  // As driven: the local planner has reported a path toward the target.
  static auto target(PlannerNode& node, std::vector<geometry_msgs::msg::Point>& route) {
    auto target = node.selectCoverageTarget(route);
    if (node.coverage_progress_) node.coverage_progress_->commanded = true;
    return target;
  }
  static auto targetUncommanded(PlannerNode& node, std::vector<geometry_msgs::msg::Point>& route) {
    return node.selectCoverageTarget(route);
  }
  static void localPath(PlannerNode& node) {
    auto msg = std::make_shared<mgg_msgs::msg::LocalPlannerStatus>();
    msg->status = msg->MOVING;
    msg->reason = "certified local path";
    node.onLocalPlannerStatus(msg);
  }
  static void equalGainFrontiers(PlannerNode& node, const std::vector<Eigen::Vector3d>& points,
                                 const Eigen::Vector3d& current) {
    auto evidence = std::make_shared<mgg::CoverageEvidence>(*node.coverage_evidence_);
    evidence->cells.clear();
    node.coverage_ = std::make_unique<mgg::CoverageGrid>(evidence->revision);
    for (const auto& point : points) {
      const auto id = node.coverage_->id(point, mgg::CoverageLayer::kGround);
      if (!id) continue;
      auto& cell = evidence->cells[*id];
      cell.observed_voxels = cell.frontier_voxels = 10;
      cell.target = point;
      cell.ground_frontiers.push_back({-1, point, Eigen::Vector3d(point.x(), point.y(), point.z() - .1)});
      node.coverage_->observe(*id, evidence->revision, true, true, 7);
      node.coverage_->setClaim(*id, static_cast<int>(node.planning_params_.robot_id), 1);
    }
    node.coverage_evidence_ = evidence;
    node.current_state_.head<3>() = current;
  }
  static bool complete(const PlannerNode& node) { return node.coverageComplete(); }
  static bool objective(const PlannerNode& node, const Eigen::Vector3d& goal,
      std::vector<geometry_msgs::msg::Point>& route, bool require_home = false) {
    return node.coverageObjectiveRoute(goal, route, require_home);
  }
  static const auto& cells(const PlannerNode& node) { return node.coverage_->cells(); }
  static auto selectedCell(const PlannerNode& node) { return node.coverage_target_cell_; }
  static void blockAll(PlannerNode& node) {
    for (const auto& entry : node.coverage_->cells()) {
      if (entry.second.evidence)
        node.coverage_->reportFailure(entry.first, *entry.second.evidence, 0,
            false, node.now().seconds(), 60);
    }
    node.tour_planner_->releaseTarget();
  }

  static void refresh(PlannerNode& node) {
    node.coverage_skeleton_read_at_.reset();
    node.refreshCoverageSkeleton();
  }
  static void sample(PlannerNode& node, double x, double y, double seconds, double z = 0) {
    auto msg = std::make_shared<nav_msgs::msg::Odometry>();
    msg->header.frame_id = "world";
    msg->header.stamp = rclcpp::Time(static_cast<std::int64_t>(seconds * 1e9));
    msg->pose.pose.position.x = x;
    msg->pose.pose.position.y = y;
    msg->pose.pose.position.z = z;
    msg->pose.pose.orientation.w = 1;
    node.recordCoverageOdometry(msg);
  }
  static bool ready(const PlannerNode& node) { return node.coverageSkeletonReady(); }
  static mgg::CoverageRoute home(const PlannerNode& node) { return node.coverageSkeletonHomeRoute(); }
  static const auto& skeleton(const PlannerNode& node) { return *node.coverage_skeleton_; }
  static const auto& distances(PlannerNode& node, mgg::CoveragePortalId id) {
    return node.coverageSkeletonDistances(id);
  }
};
namespace {
class SkeletonSource : public KeyframeTrajectorySource {
 public:
  KeyframeTrajectory trajectory;
  bool read(KeyframeTrajectory& out, std::string&) override { out = trajectory; return true; }
};
struct SkeletonRig {
  MolaFloorProduct product;
  std::shared_ptr<PlannerNode> node;
  SkeletonSource* source = nullptr;
  mgg::MolaMap* map = nullptr;
  mgg::MolaSnapshotRequest request;
  explicit SkeletonRig(bool enclosed = false,
      const std::function<std::vector<int>(int, int)>& support_layers = {},
      bool aerial = false,
      const std::array<double, 4>& bounds = {-1, 14, -1, 4},
      double reach_distance = .3)
      : product{bounds[0], bounds[1], bounds[2], bounds[3], {}, {}, 1, 0, enclosed, support_layers},
        node(makeNode("skeleton", "world", {
            rclcpp::Parameter("reach_distance", reach_distance),
            rclcpp::Parameter("RobotParams.type", aerial ? "kAerialRobot" : "kGroundRobot"),
            rclcpp::Parameter("viewpoint_selector.handover_distance_m", 4.9),
            rclcpp::Parameter("viewpoint_selector.v_max_mps", 1.0),
            rclcpp::Parameter("viewpoint_selector.yaw_rate_max_rps", 1.0)})) {
    if (aerial) CoverageSkeletonTestPeer::aerial(*node); // Shared makeNode configures ground after construction.
    auto installed = product.serve();
    map = installed.get();
    request = product.request();
    request.coverage_revision = mgg::CoverageRevision{"deployment:test", request.epoch, 7, 0, 3, 1};
    map->requestSnapshot(request);
    for (int i = 0; i < 400 && !map->coverageEvidence(); ++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    EXPECT_TRUE(map->coverageEvidence());
    PlannerNodeTestPeer::useMolaMap(*node, std::move(installed));
    auto input = std::make_unique<SkeletonSource>();
    source = input.get();
    auto& t = source->trajectory;
    t.component_id = request.component_id;
    t.epoch = request.epoch;
    t.revision = request.graph_revision + 1; // Normal immutable-map lag is safe.
    t.solution_identity = std::array<std::uint64_t, 3>{7, 3, 1};
    t.identities = {{"run", 0}, {"run", 7}};
    t.poses = {Eigen::Isometry3d::Identity(), Eigen::Isometry3d::Identity()};
    t.poses.back().translation().x() = 4;
    PlannerNodeTestPeer::setKeyframeSource(*node, std::move(input));
  }
};
}
using PlannerCoverageSkeleton = PlannerNodeTest;
TEST_F(PlannerCoverageSkeleton, ActualTrailKeepsCornersAndDoesNotJoinKeyframePoses) {
  SkeletonRig rig;
  CoverageSkeletonTestPeer::refresh(*rig.node);
  ASSERT_TRUE(CoverageSkeletonTestPeer::ready(*rig.node));
  EXPECT_TRUE(CoverageSkeletonTestPeer::skeleton(*rig.node).portals().empty());
  CoverageSkeletonTestPeer::sample(*rig.node, 0, 0, .1);
  CoverageSkeletonTestPeer::sample(*rig.node, 0, 2, .2);
  CoverageSkeletonTestPeer::sample(*rig.node, 4, 2, .3);
  CoverageSkeletonTestPeer::sample(*rig.node, 4, 0, .4);
  CoverageSkeletonTestPeer::refresh(*rig.node);
  const auto home = CoverageSkeletonTestPeer::home(*rig.node);
  ASSERT_EQ(home.status, mgg::CoverageRouteStatus::kReached);
  ASSERT_EQ(home.points.size(), 4u);
  EXPECT_TRUE(home.points[1].isApprox(Eigen::Vector3d(4, 2, .30 - .15 / 2)));
  EXPECT_TRUE(home.points[2].isApprox(Eigen::Vector3d(0, 2, .30 - .15 / 2)));
  const auto& graph = CoverageSkeletonTestPeer::skeleton(*rig.node);
  const auto from = *graph.portal(graph.trail().front()), to = *graph.portal(graph.trail().back());
  EXPECT_DOUBLE_EQ(CoverageSkeletonTestPeer::distances(*rig.node, from).at(to), 8);
  const auto* cached = &CoverageSkeletonTestPeer::distances(*rig.node, from);
  CoverageSkeletonTestPeer::refresh(*rig.node);
  EXPECT_EQ(&CoverageSkeletonTestPeer::distances(*rig.node, from), cached);
}
TEST_F(PlannerCoverageSkeleton, GroundDrivingHeightConnectsCertifiedPathToActualTrail) {
  SkeletonRig rig;
  CoverageSkeletonTestPeer::sample(*rig.node, 0, 0, .1);
  CoverageSkeletonTestPeer::refresh(*rig.node);
  const auto& graph = CoverageSkeletonTestPeer::skeleton(*rig.node);
  ASSERT_EQ(graph.trail().size(), 1u);
  const auto home = CoverageSkeletonTestPeer::home(*rig.node);
  ASSERT_EQ(home.points.size(), 1u);
  EXPECT_NEAR(home.points.front().z(), .225, 1e-12);
  const double driving_z = .30 - .15 / 2; // Actual fixture configuration.
  const auto source = graph.portal(graph.trail().front());
  ASSERT_TRUE(source);
  ASSERT_TRUE(CoverageSkeletonTestPeer::certified(*rig.node,
      {{0, 0, driving_z, 0}, {4, 0, driving_z, 0}}));
  ASSERT_EQ(graph.portals().size(), 2u); // The root reused the actual trail portal.
  const auto reached = graph.route(*source, graph.portals().rbegin()->first);
  EXPECT_EQ(reached.status, mgg::CoverageRouteStatus::kReached);
  ASSERT_FALSE(reached.points.empty());
  EXPECT_TRUE(reached.points.back().isApprox(Eigen::Vector3d(4, 0, driving_z)));
  EXPECT_EQ(graph.trail().size(), 1u); // Certification does not invent traveled history.
}

TEST_F(PlannerCoverageSkeleton, MissingOrDifferentFullSolutionNeverSuppliesRoutes) {
  SkeletonRig rig;
  rig.source->trajectory.solution_identity.reset();
  CoverageSkeletonTestPeer::refresh(*rig.node);
  EXPECT_FALSE(CoverageSkeletonTestPeer::ready(*rig.node));
  rig.source->trajectory.solution_identity = std::array<std::uint64_t, 3>{7, 9, 1};
  CoverageSkeletonTestPeer::refresh(*rig.node);
  EXPECT_FALSE(CoverageSkeletonTestPeer::ready(*rig.node));
  rig.source->trajectory.solution_identity = std::array<std::uint64_t, 3>{7, 3, 1};
  CoverageSkeletonTestPeer::refresh(*rig.node);
  EXPECT_TRUE(CoverageSkeletonTestPeer::ready(*rig.node));
}
TEST_F(PlannerCoverageSkeleton, OdometryGapWithdrawsHomeWithoutInventingPassage) {
  SkeletonRig rig;
  CoverageSkeletonTestPeer::sample(*rig.node, 0, 0, .1);
  CoverageSkeletonTestPeer::sample(*rig.node, 4, 0, .2);
  CoverageSkeletonTestPeer::refresh(*rig.node);
  ASSERT_EQ(CoverageSkeletonTestPeer::home(*rig.node).status, mgg::CoverageRouteStatus::kReached);
  const auto& graph = CoverageSkeletonTestPeer::skeleton(*rig.node);
  const auto old = *graph.portal(graph.trail().front());
  CoverageSkeletonTestPeer::sample(*rig.node, 8, 0, 2);
  EXPECT_EQ(CoverageSkeletonTestPeer::home(*rig.node).status, mgg::CoverageRouteStatus::kDisconnected);
  CoverageSkeletonTestPeer::refresh(*rig.node);
  ASSERT_TRUE(CoverageSkeletonTestPeer::ready(*rig.node));
  const auto recent = *graph.portal(graph.trail().back());
  EXPECT_EQ(CoverageSkeletonTestPeer::distances(*rig.node, old).count(recent), 0u);
  EXPECT_EQ(CoverageSkeletonTestPeer::home(*rig.node).status, mgg::CoverageRouteStatus::kDisconnected);
}
TEST_F(PlannerCoverageSkeleton, CompatibleGeometryLagRetainsGuidanceButNewSolutionWithdrawsIt) {
  SkeletonRig rig;
  CoverageSkeletonTestPeer::refresh(*rig.node);
  ASSERT_TRUE(CoverageSkeletonTestPeer::ready(*rig.node));
  auto next = rig.request;
  ++next.graph_revision;
  next.geometry_revision.front() = next.geometry_revision.front() == '0' ? '1' : '0';
  rig.map->requestSnapshot(next); // The successor product is not published yet.
  EXPECT_FALSE(rig.map->coverageEvidence());
  EXPECT_TRUE(CoverageSkeletonTestPeer::ready(*rig.node));
  CoverageSkeletonTestPeer::sample(*rig.node, 0, 0, .1);
  CoverageSkeletonTestPeer::sample(*rig.node, 4, 0, .2);
  CoverageSkeletonTestPeer::refresh(*rig.node);
  EXPECT_TRUE(CoverageSkeletonTestPeer::ready(*rig.node));
  EXPECT_FALSE(rig.map->coverageEvidence()); // Completion evidence stays withdrawn.
  ASSERT_EQ(CoverageSkeletonTestPeer::skeleton(*rig.node).trail().size(), 2u);
  EXPECT_EQ(CoverageSkeletonTestPeer::home(*rig.node).status, mgg::CoverageRouteStatus::kReached);
  ++next.coverage_revision->solution_optimizer; // Equal-clock optimizer handover.
  rig.map->requestSnapshot(next);
  EXPECT_FALSE(CoverageSkeletonTestPeer::ready(*rig.node));
  CoverageSkeletonTestPeer::sample(*rig.node, 8, 0, .3);
  CoverageSkeletonTestPeer::refresh(*rig.node);
  EXPECT_FALSE(CoverageSkeletonTestPeer::ready(*rig.node));
  EXPECT_EQ(CoverageSkeletonTestPeer::skeleton(*rig.node).trail().size(), 2u);
}
TEST_F(PlannerCoverageSkeleton, SlowTravelKeepsHomeWhenPortalCapacityIsFull) {
  SkeletonRig rig;
  for (int i = 0; i < 5; ++i) {
    CoverageSkeletonTestPeer::sample(*rig.node, .2 * i, 0, .1 * (i + 1));
    CoverageSkeletonTestPeer::refresh(*rig.node);
  }
  const auto home = CoverageSkeletonTestPeer::home(*rig.node);
  ASSERT_EQ(home.status, mgg::CoverageRouteStatus::kReached);
  EXPECT_EQ(home.points.size(), 5u);
  EXPECT_LE(CoverageSkeletonTestPeer::skeleton(*rig.node).portals().size(), 2u);
}
TEST_F(PlannerCoverageSkeleton, ClockRewindResumesSeparateTrailWithoutRestoringHome) {
  SkeletonRig rig;
  CoverageSkeletonTestPeer::sample(*rig.node, 0, 0, 10);
  CoverageSkeletonTestPeer::refresh(*rig.node);
  ASSERT_EQ(CoverageSkeletonTestPeer::home(*rig.node).status, mgg::CoverageRouteStatus::kReached);
  CoverageSkeletonTestPeer::sample(*rig.node, 4, 0, 1);
  CoverageSkeletonTestPeer::sample(*rig.node, 8, 0, 1.1);
  CoverageSkeletonTestPeer::refresh(*rig.node);
  const auto& graph = CoverageSkeletonTestPeer::skeleton(*rig.node);
  ASSERT_EQ(graph.trail().size(), 1u);
  EXPECT_EQ(CoverageSkeletonTestPeer::home(*rig.node).status, mgg::CoverageRouteStatus::kDisconnected);
}
TEST_F(PlannerCoverageSkeleton, TrailRouteFollowsTheDrivenTrailNotTheStraightLine) {
  SkeletonRig rig;
  CoverageSkeletonTestPeer::sample(*rig.node, 0, 0, .1, .3);
  CoverageSkeletonTestPeer::refresh(*rig.node);
  CoverageSkeletonTestPeer::coverage(*rig.node);
  // An L: 10 m along x, then 10 m along y. The robot is back at its start.
  std::vector<Eigen::Vector2d> trail;
  for (double x = 0; x <= 10; x += 2) trail.emplace_back(x, 0);
  for (double y = 2; y <= 10; y += 2) trail.emplace_back(10, y);
  CoverageSkeletonTestPeer::visited(*rig.node, trail);
  CoverageSkeletonTestPeer::moveCurrent(*rig.node, Eigen::Vector3d(0, 0, .3));
  std::vector<geometry_msgs::msg::Point> route;
  ASSERT_TRUE(CoverageSkeletonTestPeer::trailRoute(*rig.node, Eigen::Vector3d(11, 10, .3), route));
  // From the first point ahead (the robot stands on the trail's first).
  ASSERT_EQ(route.size(), trail.size());
  bool through_corner = false;
  for (const auto& point : route)
    through_corner |= std::abs(point.x - 10) < 1e-6 && std::abs(point.y) < 1e-6;
  EXPECT_TRUE(through_corner);
  EXPECT_NEAR(route.back().x, 11, 1e-9);
  // A goal far off the trail: along the trail to its nearest point, not
  // straight at it (through whatever wall lies between).
  ASSERT_TRUE(CoverageSkeletonTestPeer::trailRoute(*rig.node, Eigen::Vector3d(10, 30, .3), route));
  ASSERT_EQ(route.size(), trail.size());
  EXPECT_NEAR(route[route.size() - 2].x, 10, 1e-6);
  EXPECT_NEAR(route[route.size() - 2].y, 10, 1e-6);
}
// Fleet baseline fleet6-base-r1 (2026-11-14): robot_3 tripped its tilt guard
// on the way home in a rubble lane on its own trail. The route home still led
// through the zone put there, the local planner refused every path into it,
// and the robot stood on it until the 120 s idle timeout.
TEST_F(PlannerCoverageSkeleton, TrailRouteDoesNotLeadThroughANoGoZone) {
  SkeletonRig rig;
  CoverageSkeletonTestPeer::sample(*rig.node, 0, 0, .1, .3);
  CoverageSkeletonTestPeer::refresh(*rig.node);
  CoverageSkeletonTestPeer::coverage(*rig.node);
  std::vector<Eigen::Vector2d> trail;
  for (double x = 0; x <= 12; x += 2) trail.emplace_back(x, 0);
  CoverageSkeletonTestPeer::visited(*rig.node, trail);
  CoverageSkeletonTestPeer::moveCurrent(*rig.node, Eigen::Vector3d(12, 0, .3));
  const Eigen::Vector3d home(0, 0, .3);
  std::vector<geometry_msgs::msg::Point> route;
  ASSERT_TRUE(CoverageSkeletonTestPeer::trailRoute(*rig.node, home, route));
  auto answer = CoverageSkeletonTestPeer::objective(*rig.node, home);
  ASSERT_EQ(answer->status, answer->SUCCEEDED) << answer->reason;
  // A trip half-way along the only trail: no route, and the objective says why.
  CoverageSkeletonTestPeer::noGoZone(*rig.node, 6, .2);
  EXPECT_FALSE(CoverageSkeletonTestPeer::trailRoute(*rig.node, home, route));
  answer = CoverageSkeletonTestPeer::objective(*rig.node, home);
  EXPECT_EQ(answer->status, answer->BLOCKED);
  EXPECT_EQ(answer->reason, "the route enters a no-go zone");
  EXPECT_TRUE(answer->path.empty());
  // A second way round it, driven later, is taken.
  for (double y = 2; y <= 6; y += 2) trail.emplace_back(12, y);
  for (double x = 10; x >= 0; x -= 2) trail.emplace_back(x, 6);
  for (double y = 4; y >= 2; y -= 2) trail.emplace_back(0, y);
  CoverageSkeletonTestPeer::visited(*rig.node, trail);
  ASSERT_TRUE(CoverageSkeletonTestPeer::trailRoute(*rig.node, home, route));
  bool round = false;
  for (const auto& point : route) round |= std::abs(point.y - 6) < 1e-6;
  EXPECT_TRUE(round);
  answer = CoverageSkeletonTestPeer::objective(*rig.node, home);
  EXPECT_EQ(answer->status, answer->SUCCEEDED) << answer->reason;
}
TEST_F(PlannerCoverageSkeleton, TrailRouteStaysOnItsLevelUnderAnotherPartOfTheTrail) {
  SkeletonRig rig;
  CoverageSkeletonTestPeer::sample(*rig.node, 0, 0, .1, .3);
  CoverageSkeletonTestPeer::refresh(*rig.node);
  CoverageSkeletonTestPeer::coverage(*rig.node);
  // Out 12 m at z 0.3, down a ramp to z -4.7, and back under the way out.
  std::vector<Eigen::Vector3d> trail;
  for (double x = 0; x <= 12; x += 2) trail.emplace_back(x, 0, .3);
  for (int k = 1; k <= 5; ++k) trail.emplace_back(12 + 2 * k, 0, .3 - k);
  for (double x = 22; x >= 0; x -= 2) trail.emplace_back(x, 1, -4.7);
  CoverageSkeletonTestPeer::visitedAtHeights(*rig.node, trail);
  CoverageSkeletonTestPeer::moveCurrent(*rig.node, Eigen::Vector3d(0, 1, -4.7));
  std::vector<geometry_msgs::msg::Point> route;
  ASSERT_TRUE(CoverageSkeletonTestPeer::trailRoute(*rig.node, Eigen::Vector3d(0, 0, .3), route));
  // The way it came, not the metre in plan to the point 5 m above it.
  double length = 0;
  for (std::size_t i = 1; i < route.size(); ++i)
    length += std::hypot(route[i].x - route[i - 1].x, route[i].y - route[i - 1].y);
  EXPECT_GT(length, 35);
  // Each route point at its own height: the lower level first, home last.
  EXPECT_NEAR(route.front().z, -4.7, 1e-6);
  EXPECT_NEAR(route.back().z, .3, 1e-6);
}
TEST_F(PlannerCoverageSkeleton, GroundHoldsOneFrontierTargetUntilItArrives) {
  SkeletonRig rig;
  CoverageSkeletonTestPeer::sample(*rig.node, 0, 0, .1, .3);
  CoverageSkeletonTestPeer::sample(*rig.node, 4, 0, .2, .3);
  const Eigen::Vector3d start(11, 1, .3);
  CoverageSkeletonTestPeer::refresh(*rig.node);
  CoverageSkeletonTestPeer::coverage(*rig.node);
  // Frontiers beside the trail (its ground the local planner already counts
  // seen), three past it, and one beyond the lidar's reach over floor.
  const Eigen::Vector3d beside(13, 3, .4), past(12, 9, .4);
  CoverageSkeletonTestPeer::equalGainFrontiers(*rig.node,
      {beside, past, Eigen::Vector3d(2, 9, .4), Eigen::Vector3d(6, -8, .4),
       Eigen::Vector3d(11, 30, .4)}, start);
  std::vector<geometry_msgs::msg::Point> route;
  // While the local planner still finds gain it explores without a target.
  CoverageSkeletonTestPeer::localExhausted(*rig.node, false);
  EXPECT_FALSE(CoverageSkeletonTestPeer::target(*rig.node, route));
  CoverageSkeletonTestPeer::visited(*rig.node,
      {{0, 0}, {2, 0}, {4, 0}, {6, 0}, {8, 0}, {10, 1}, {11, 1}});
  CoverageSkeletonTestPeer::localExhausted(*rig.node, true);
  const auto target = CoverageSkeletonTestPeer::target(*rig.node, route);
  ASSERT_TRUE(target);
  const auto cell = *CoverageSkeletonTestPeer::selectedCell(*rig.node);
  // The nearest frontier at least kTrailSeenM off the trail, not the one
  // beside it (2026-11-05: such holes and shadows drew a robot from one to
  // the next for minutes), at the end of the route.
  EXPECT_NEAR((target->position - past).head<2>().norm(), 0, .5);
  ASSERT_FALSE(route.empty());
  EXPECT_EQ(route.back().x, target->position.x());
  // Kept while the robot moves, even nearer to another cell's frontier.
  CoverageSkeletonTestPeer::moveCurrent(*rig.node, Eigen::Vector3d(9, 1, .3));
  const auto held = CoverageSkeletonTestPeer::target(*rig.node, route);
  ASSERT_TRUE(held);
  EXPECT_EQ(held->position, target->position);
  // On arrival the cell is done for this robot and the next one is offered.
  CoverageSkeletonTestPeer::moveCurrent(*rig.node, target->position);
  EXPECT_FALSE(CoverageSkeletonTestPeer::target(*rig.node, route));  // Back to local exploring.
  CoverageSkeletonTestPeer::moveCurrent(*rig.node, start);
  // Seen more since, as the cells round a pocket of rubble are on every
  // visit: still not offered again where it arrived.
  CoverageSkeletonTestPeer::reobserve(*rig.node, cell, 1.5);
  CoverageSkeletonTestPeer::localExhausted(*rig.node, true);
  const auto next = CoverageSkeletonTestPeer::target(*rig.node, route);
  ASSERT_TRUE(next);
  EXPECT_FALSE(*CoverageSkeletonTestPeer::selectedCell(*rig.node) == cell);
  CoverageSkeletonTestPeer::moveCurrent(*rig.node, Eigen::Vector3d(5, 1, .3));
  // Nor is any frontier within 4 m of where it already arrived: at a pocket
  // of rubble, frontiers just past each spot it reached were offered in turn,
  // and it shuttled between them for minutes (2026-10-22).
  std::vector<Eigen::Vector3d> arrived{target->position};
  for (int i = 0; i < 12; ++i) {
    CoverageSkeletonTestPeer::localExhausted(*rig.node, true);
    const auto offered = CoverageSkeletonTestPeer::target(*rig.node, route);
    if (!offered) break;
    EXPECT_FALSE(*CoverageSkeletonTestPeer::selectedCell(*rig.node) == cell);
    for (const auto& spot : arrived)
      EXPECT_GE((offered->position - spot).head<2>().norm(), 4.0);
    arrived.push_back(offered->position);
    CoverageSkeletonTestPeer::moveCurrent(*rig.node,
        Eigen::Vector3d(route.back().x, route.back().y, .3));
  }
}

TEST_F(PlannerCoverageSkeleton, GroundTargetsStayOnTheRobotsFloor) {
  SkeletonRig rig;
  CoverageSkeletonTestPeer::sample(*rig.node, 0, 0, .1, .3);
  CoverageSkeletonTestPeer::sample(*rig.node, 4, 0, .2, .3);
  CoverageSkeletonTestPeer::refresh(*rig.node);
  CoverageSkeletonTestPeer::coverage(*rig.node);
  // A pit floor past the trail, deeper than any drivable grade from it
  // reaches, is nearer than the open frontier ahead.
  CoverageSkeletonTestPeer::equalGainFrontiers(*rig.node,
      {Eigen::Vector3d(4, 8, -10), Eigen::Vector3d(14, 0, 0)}, Eigen::Vector3d(0, 0, .3));
  ASSERT_EQ(CoverageSkeletonTestPeer::observed(*rig.node)->cells.size(), 2u);
  CoverageSkeletonTestPeer::visited(*rig.node, {{0, 0}, {2, 0}, {4, 0}});
  CoverageSkeletonTestPeer::localExhausted(*rig.node, true);
  std::vector<geometry_msgs::msg::Point> route;
  const auto target = CoverageSkeletonTestPeer::target(*rig.node, route);
  ASSERT_TRUE(target);
  EXPECT_NEAR(target->position.x(), 14, .5);
}

TEST_F(PlannerCoverageSkeleton, GroundTargetsGoDownADrivableRamp) {
  SkeletonRig rig;
  CoverageSkeletonTestPeer::sample(*rig.node, 0, 0, .1, .3);
  CoverageSkeletonTestPeer::sample(*rig.node, 4, 0, .2, .3);
  CoverageSkeletonTestPeer::refresh(*rig.node);
  CoverageSkeletonTestPeer::coverage(*rig.node);
  // The trail ends at a ramp's crest: its frontier 7 m down it lies 1.7 m
  // lower, past the floor's 1.5 m, and is the only way on. A pit floor as
  // deep beside the trail is not (SubT, 2026-10-22).
  CoverageSkeletonTestPeer::equalGainFrontiers(*rig.node,
      {Eigen::Vector3d(11, 0, -1.72), Eigen::Vector3d(2, 1.5, -1.72)}, Eigen::Vector3d(0, 0, .3));
  CoverageSkeletonTestPeer::visited(*rig.node, {{0, 0}, {2, 0}, {4, 0}});
  CoverageSkeletonTestPeer::localExhausted(*rig.node, true);
  std::vector<geometry_msgs::msg::Point> route;
  const auto target = CoverageSkeletonTestPeer::target(*rig.node, route);
  ASSERT_TRUE(target);
  EXPECT_NEAR(target->position.x(), 11, .5);
}

TEST_F(PlannerCoverageSkeleton, GroundTargetWaitsUntilNoGainHasStood) {
  SkeletonRig rig;
  CoverageSkeletonTestPeer::sample(*rig.node, 0, 0, .1, .3);
  CoverageSkeletonTestPeer::refresh(*rig.node);
  CoverageSkeletonTestPeer::coverage(*rig.node);
  CoverageSkeletonTestPeer::equalGainFrontiers(*rig.node, {Eigen::Vector3d(11, 0, 0)},
      Eigen::Vector3d(0, 0, .3));
  CoverageSkeletonTestPeer::visited(*rig.node, {{0, 0}, {4, 0}});
  CoverageSkeletonTestPeer::localExhausted(*rig.node, false);
  std::vector<geometry_msgs::msg::Point> route;
  const std::string no_gain = "no certified local progress toward global target: no_gain";
  // One empty planning cycle, then gain again: no target.
  CoverageSkeletonTestPeer::localStatus(*rig.node, no_gain);
  EXPECT_FALSE(CoverageSkeletonTestPeer::target(*rig.node, route));
  CoverageSkeletonTestPeer::localPath(*rig.node);
  CoverageSkeletonTestPeer::ageNoGain(*rig.node, 2);
  EXPECT_FALSE(CoverageSkeletonTestPeer::target(*rig.node, route));
  // No gain standing kNoGainS: the target.
  CoverageSkeletonTestPeer::localStatus(*rig.node, no_gain);
  CoverageSkeletonTestPeer::ageNoGain(*rig.node, 1.1);
  EXPECT_TRUE(CoverageSkeletonTestPeer::target(*rig.node, route));
}

// disp-r1 and -r2, 2026-11-17: at a tunnel's end a Bunker's local planner
// reported nothing to gain and, every second cycle, a search it had not
// finished; each of those restarted the wait and the robot stood 178 s and
// 56 s with no target, open frontiers in its map.
TEST_F(PlannerCoverageSkeleton, NothingToGainStandsUntilTheLocalPlannerReportsAPath) {
  SkeletonRig rig;
  CoverageSkeletonTestPeer::sample(*rig.node, 0, 0, .1, .3);
  CoverageSkeletonTestPeer::refresh(*rig.node);
  CoverageSkeletonTestPeer::coverage(*rig.node);
  CoverageSkeletonTestPeer::equalGainFrontiers(*rig.node, {Eigen::Vector3d(11, 0, 0)},
      Eigen::Vector3d(0, 0, .3));
  CoverageSkeletonTestPeer::visited(*rig.node, {{0, 0}, {4, 0}});
  CoverageSkeletonTestPeer::localExhausted(*rig.node, false);
  std::vector<geometry_msgs::msg::Point> route;
  // Nothing to gain, then searches that did not finish, and no path for
  // kNoGainS: the target.
  CoverageSkeletonTestPeer::localStatus(*rig.node,
      "no certified local progress toward global target: no_gain");
  for (const char* unfinished : {"bounded search incomplete; not physical unreachability",
                                 "local search budget exhausted; reachability not established",
                                 "all departures depend on pending map"})
    CoverageSkeletonTestPeer::localStatus(*rig.node, unfinished);
  EXPECT_FALSE(CoverageSkeletonTestPeer::target(*rig.node, route));
  CoverageSkeletonTestPeer::ageNoGain(*rig.node, 1.1);
  EXPECT_TRUE(CoverageSkeletonTestPeer::target(*rig.node, route));
}

TEST_F(PlannerCoverageSkeleton, GroundGivesUpATargetItComesNoNearerTo) {
  SkeletonRig rig;
  CoverageSkeletonTestPeer::sample(*rig.node, 0, 0, .1, .3);
  CoverageSkeletonTestPeer::refresh(*rig.node);
  CoverageSkeletonTestPeer::coverage(*rig.node);
  // A frontier 6.5 m past the trail's end, at a dead end's floor the robot
  // drives towards but never within kTargetArrivedM of.
  CoverageSkeletonTestPeer::equalGainFrontiers(*rig.node, {Eigen::Vector3d(14, 0, 0)},
      Eigen::Vector3d(0, 0, .3));
  CoverageSkeletonTestPeer::visited(*rig.node, {{0, 0}, {2, 0}, {4, 0}, {6, 0}, {7.5, 0}});
  std::vector<geometry_msgs::msg::Point> route;
  CoverageSkeletonTestPeer::at(*rig.node, 100);
  const auto target = CoverageSkeletonTestPeer::target(*rig.node, route);
  ASSERT_TRUE(target);
  // Held while the robot comes nearer along its route, however slowly.
  for (int i = 1; i <= 4; ++i) {
    const double x = std::min(2.0 * i, 7.5);
    CoverageSkeletonTestPeer::at(*rig.node, 100 + 9 * i);
    CoverageSkeletonTestPeer::moveCurrent(*rig.node, Eigen::Vector3d(x, 0, .3));
    const auto held = CoverageSkeletonTestPeer::target(*rig.node, route);
    ASSERT_TRUE(held) << "at x = " << x;
    EXPECT_EQ(held->position, target->position);
  }
  // Then back and forth short of it, moving all the time (SubT, 2026-11-06:
  // 517 s over the same 3 m): held kTargetStalledS, then given up for good.
  for (int s = 1; s < 10; ++s) {
    CoverageSkeletonTestPeer::at(*rig.node, 136 + s);
    CoverageSkeletonTestPeer::moveCurrent(*rig.node, Eigen::Vector3d(s % 2 ? 6 : 7.5, 0, .3));
    ASSERT_TRUE(CoverageSkeletonTestPeer::target(*rig.node, route)) << s << " s";
  }
  CoverageSkeletonTestPeer::at(*rig.node, 146);
  EXPECT_FALSE(CoverageSkeletonTestPeer::target(*rig.node, route));
  CoverageSkeletonTestPeer::localExhausted(*rig.node, true);
  EXPECT_FALSE(CoverageSkeletonTestPeer::target(*rig.node, route));
}

TEST_F(PlannerCoverageSkeleton, GroundKeepsATargetItStalledOnTheWayTo) {
  SkeletonRig rig;
  CoverageSkeletonTestPeer::sample(*rig.node, 0, 0, .1, .3);
  CoverageSkeletonTestPeer::refresh(*rig.node);
  CoverageSkeletonTestPeer::coverage(*rig.node);
  CoverageSkeletonTestPeer::equalGainFrontiers(*rig.node, {Eigen::Vector3d(14, 0, 0)},
      Eigen::Vector3d(-8, 0, .3));
  std::vector<Eigen::Vector2d> trail;
  for (double x = -8; x <= 6; x += 2) trail.emplace_back(x, 0);
  trail.emplace_back(7.5, 0);
  CoverageSkeletonTestPeer::visited(*rig.node, trail);
  std::vector<geometry_msgs::msg::Point> route;
  CoverageSkeletonTestPeer::at(*rig.node, 100);
  const auto target = CoverageSkeletonTestPeer::target(*rig.node, route);
  ASSERT_TRUE(target);
  // Wedged on its own trail, 22 m short of it: released, not given up. Kept
  // on a 90 s cooldown even if the robot moves; offered again after 90 s.
  CoverageSkeletonTestPeer::at(*rig.node, 110);
  EXPECT_FALSE(CoverageSkeletonTestPeer::target(*rig.node, route));
  CoverageSkeletonTestPeer::moveCurrent(*rig.node, Eigen::Vector3d(-1.5, 0, .3));
  CoverageSkeletonTestPeer::localExhausted(*rig.node, true);
  EXPECT_FALSE(CoverageSkeletonTestPeer::target(*rig.node, route));
  CoverageSkeletonTestPeer::at(*rig.node, 201);
  const auto again = CoverageSkeletonTestPeer::target(*rig.node, route);
  ASSERT_TRUE(again);
  EXPECT_EQ(again->position, target->position);
}

TEST_F(PlannerCoverageSkeleton, CompletionRequiresSealedObservedRoomAndCurrentAuthority) {
  SkeletonRig rig(true);
  CoverageSkeletonTestPeer::coverage(*rig.node);
  ASSERT_FALSE(CoverageSkeletonTestPeer::cells(*rig.node).empty());
  EXPECT_TRUE(CoverageSkeletonTestPeer::complete(*rig.node));
  auto next = rig.request;
  ++next.graph_revision;
  next.geometry_revision.front() = next.geometry_revision.front() == '0' ? '1' : '0';
  rig.map->requestSnapshot(next);
  EXPECT_FALSE(CoverageSkeletonTestPeer::complete(*rig.node));
}
TEST_F(PlannerCoverageSkeleton, HomeGuidanceRetainsDrivenCornersAndGapWithholdsHome) {
  SkeletonRig rig;
  CoverageSkeletonTestPeer::sample(*rig.node, 0, 0, .1);
  CoverageSkeletonTestPeer::sample(*rig.node, 0, 2, .2);
  CoverageSkeletonTestPeer::sample(*rig.node, 4, 2, .3);
  CoverageSkeletonTestPeer::sample(*rig.node, 4, 0, .4);
  CoverageSkeletonTestPeer::refresh(*rig.node);
  std::vector<geometry_msgs::msg::Point> route;
  ASSERT_TRUE(CoverageSkeletonTestPeer::objective(*rig.node, Eigen::Vector3d::Zero(), route));
  ASSERT_GE(route.size(), 4u);
  EXPECT_DOUBLE_EQ(route[1].x, 4);
  EXPECT_DOUBLE_EQ(route[1].y, 2);
  EXPECT_DOUBLE_EQ(route[2].x, 0);
  EXPECT_DOUBLE_EQ(route[2].y, 2);
  EXPECT_DOUBLE_EQ(route.back().x, 0);
  EXPECT_DOUBLE_EQ(route.back().y, 0);
  CoverageSkeletonTestPeer::sample(*rig.node, 8, 0, 2);
  CoverageSkeletonTestPeer::refresh(*rig.node);
  const auto implicit_home = Eigen::Vector3d::Constant(std::numeric_limits<double>::quiet_NaN());
  EXPECT_FALSE(CoverageSkeletonTestPeer::objective(*rig.node, implicit_home, route));
  EXPECT_TRUE(route.empty());
  EXPECT_FALSE(CoverageSkeletonTestPeer::objective(*rig.node, Eigen::Vector3d::Zero(), route, true));
  EXPECT_TRUE(route.empty());
  EXPECT_TRUE(CoverageSkeletonTestPeer::objective(*rig.node, Eigen::Vector3d(9, 0, 0), route));
}
TEST_F(PlannerCoverageSkeleton, FiniteHomeUsesBaseReferenceAndPreservesRequestedCoordinates) {
  SkeletonRig rig;
  // Larger than the home match tolerance: an unconverted base goal must fail.
  CoverageSkeletonTestPeer::groundReferenceOffset(*rig.node, .9);
  CoverageSkeletonTestPeer::sample(*rig.node, 0, 0, .1);
  CoverageSkeletonTestPeer::sample(*rig.node, 2, 0, .2);
  CoverageSkeletonTestPeer::refresh(*rig.node);
  std::vector<geometry_msgs::msg::Point> route;
  ASSERT_TRUE(CoverageSkeletonTestPeer::objective(
      *rig.node, Eigen::Vector3d::Zero(), route, true));
  ASSERT_GE(route.size(), 3u);
  EXPECT_NEAR(route[route.size() - 2].z, .9, 1e-12);
  EXPECT_DOUBLE_EQ(route.back().x, 0);
  EXPECT_DOUBLE_EQ(route.back().y, 0);
  EXPECT_DOUBLE_EQ(route.back().z, 0);
  EXPECT_FALSE(CoverageSkeletonTestPeer::objective(
      *rig.node, Eigen::Vector3d(0, 0, 1), route, true));
  EXPECT_TRUE(route.empty());
}

TEST_F(PlannerCoverageSkeleton, CorrectionRetiresObsoleteCellsWithoutGhostPendingWork) {
  SkeletonRig rig(true);
  CoverageSkeletonTestPeer::coverage(*rig.node);
  ASSERT_TRUE(CoverageSkeletonTestPeer::complete(*rig.node));
  const auto before = rig.map->coverageEvidence();
  auto moved = rig.request;
  ++moved.coverage_revision->solution_revision;
  moved.deployment_from_component.translation().x() = 40;
  rig.map->requestSnapshot(moved);
  for (int i = 0; i < 400; ++i) {
    const auto next = rig.map->coverageEvidence();
    if (next && next != before) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  ASSERT_TRUE(rig.map->coverageEvidence());
  ASSERT_NE(rig.map->coverageEvidence(), before);
  CoverageSkeletonTestPeer::coverage(*rig.node);
  EXPECT_TRUE(CoverageSkeletonTestPeer::complete(*rig.node));
  bool retired = false, current = false;
  for (const auto& entry : CoverageSkeletonTestPeer::cells(*rig.node)) {
    retired |= entry.second.retired;
    current |= !entry.second.retired;
  }
  EXPECT_TRUE(retired);
  EXPECT_TRUE(current);
}
TEST_F(PlannerCoverageSkeleton, HomeConnectivityPublishesLossPendingAndRecovery) {
  SkeletonRig rig;
  auto probe = std::make_shared<rclcpp::Node>("home_connectivity_probe");
  std::vector<nlohmann::json> messages;
  auto subscription = probe->create_subscription<std_msgs::msg::String>(
      std::string(rig.node->get_namespace()) +
          (std::string(rig.node->get_namespace()) == "/" ? "home_connectivity" : "/home_connectivity"),
      rclcpp::QoS(1).reliable().transient_local(),
      [&](std_msgs::msg::String::ConstSharedPtr message) {
        messages.push_back(nlohmann::json::parse(message->data));
      });
  const auto receive = [&](std::size_t count) {
    for (int i = 0; i < 200 && messages.size() < count; ++i) {
      rclcpp::spin_some(probe);
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return messages.size() == count;
  };
  CoverageSkeletonTestPeer::refresh(*rig.node);
  ASSERT_TRUE(receive(1));
  EXPECT_EQ(messages.back()["status"], "pending");
  CoverageSkeletonTestPeer::sample(*rig.node, 0, 0, .1);
  CoverageSkeletonTestPeer::refresh(*rig.node);
  ASSERT_TRUE(receive(2));
  EXPECT_EQ(messages.back()["status"], "available");
  const auto complete = rig.source->trajectory;
  rig.source->trajectory.identities.pop_back();
  rig.source->trajectory.poses.pop_back();
  CoverageSkeletonTestPeer::refresh(*rig.node);
  ASSERT_TRUE(receive(3));
  EXPECT_EQ(messages.back()["status"], "lost");
  EXPECT_EQ(messages.back()["reason"], "home_anchor_unavailable");
  EXPECT_EQ(messages.back()["solution_order"], nlohmann::json::array({7,3}));
  EXPECT_EQ(messages.back()["solution_origin"], 1);
  EXPECT_TRUE(CoverageSkeletonTestPeer::ready(*rig.node)); // Exploration stays available.
  CoverageSkeletonTestPeer::refresh(*rig.node);
  rclcpp::spin_some(probe);
  EXPECT_EQ(messages.size(), 3u); // No repeated loss notification.
  rig.source->trajectory.solution_identity.reset();
  CoverageSkeletonTestPeer::refresh(*rig.node);
  ASSERT_TRUE(receive(4));
  EXPECT_EQ(messages.back()["status"], "pending");
  rig.source->trajectory = complete;
  CoverageSkeletonTestPeer::refresh(*rig.node);
  ASSERT_TRUE(receive(5));
  EXPECT_EQ(messages.back()["status"], "available");
  // Optional handoff to the real adapter/registry/operator integration test.
  if (const char* path = std::getenv("P2_HOME_ALERT_WIRE")) {
    std::ofstream stream(path);
    stream << nlohmann::json(messages).dump(2);
  }
}

TEST_F(PlannerCoverageSkeleton, HomeConnectivityDistinguishesGapAndRestartAway) {
  SkeletonRig gap;
  CoverageSkeletonTestPeer::sample(*gap.node, 0, 0, .1);
  CoverageSkeletonTestPeer::refresh(*gap.node);
  // A rewind clears the queued sample; report the already-lost trail now,
  // without waiting for another valid pose to populate the new trail.
  CoverageSkeletonTestPeer::sample(*gap.node, 4, 0, .05);
  CoverageSkeletonTestPeer::refresh(*gap.node);
  EXPECT_EQ(CoverageSkeletonTestPeer::homeStatus(*gap.node)["reason"], "odometry_gap");
  EXPECT_TRUE(CoverageSkeletonTestPeer::ready(*gap.node));
  SkeletonRig restart;
  CoverageSkeletonTestPeer::sample(*restart.node, 4, 0, .1);
  CoverageSkeletonTestPeer::refresh(*restart.node);
  EXPECT_EQ(CoverageSkeletonTestPeer::homeStatus(*restart.node)["reason"], "restarted_away_from_home");
  EXPECT_TRUE(CoverageSkeletonTestPeer::ready(*restart.node));
}

}  // namespace mgg_ros

namespace mgg_ros {
}  // namespace mgg_ros


namespace mgg_ros {
struct CoverageAttemptTestPeer {
  static void refreshAttemptTimer(PlannerNode& node) {
    auto data=node.coverage_attempts_timer_->call();
    node.coverage_attempts_timer_->execute_callback(data);
  }
  static void replaceTarget(PlannerNode& node) { node.coverage_target_cell_.reset(); }
  static void retire(PlannerNode& node, const mgg::CoverageCellId& cell) {
    node.coverage_->retire(cell,node.coverage_->revision());
  }

  static auto admitSelected(PlannerNode& node, const std::string& request="wall-request", std::uint64_t goal=101) {
    node.current_state_ << 0, 0, 1.5, 0;
    std::vector<geometry_msgs::msg::Point> route;
    if (!node.selectCoverageTarget(route) || !node.coverage_target_cell_)
      throw std::runtime_error("fixture has no selectable aerial cell ready="+std::to_string(node.coverageSkeletonReady())+" portals="+std::to_string(node.coverage_skeleton_ ? node.coverage_skeleton_->portals().size() : 0)+" cells="+std::to_string(node.coverage_->cells().size())+" type="+std::to_string(int(node.robot_params_.type)));
    const auto cell=*node.coverage_target_cell_;
    mgg_msgs::srv::PlannerSrv::Request req;
    req.session_id="flight"; req.request_id=request;
    mgg_msgs::srv::PlannerSrv::Response res;
    res.session_id=req.session_id; res.request_id=req.request_id;
    res.goal_id=goal; res.status=res.FORWARD;
    res.path.push_back(geometry_msgs::msg::Pose{});
    node.coverage_drone_session_=req.session_id; node.coverage_drone_active_=true;
    node.rememberCoverageDroneGoal(req,res);
    return cell;
  }
  static void cancelAndReactivate(PlannerNode& node, bool exploration) {
    if (exploration) node.cancelExplorationPlanning(); else node.cancelPlanning();
    node.coverage_drone_active_=true; // Same session starts again while old feedback is delayed.
  }
  static void pending(PlannerNode& node,const mgg::CoverageCellId& cell) {
    node.coverage_->observe(cell,node.coverage_->revision(),true,false,8);
  }
  static bool seedEgoEpoch(PlannerNode& node,const mgg::CoverageCellId& cell) {
    return node.recordCoverageAttempt(cell,*node.mola_map_->activeRequest(),
        *node.coverage_->find(cell)->evidence,false,"ego_wait",42,1);
  }
  static bool initialized(const PlannerNode& node) {
    return node.coverage_attempts_ && node.coverage_attempts_pub_ &&
        node.coverage_failures_pub_ && node.coverage_peer_state_sub_ &&
        node.coverage_drone_attempt_sub_ && node.coverage_attempts_timer_;
  }
  static void aerial(PlannerNode& node) { node.robot_params_.type=mgg::RobotType::kAerialRobot; }
  static auto admitDrone(PlannerNode& node) {
    std::vector<mgg::CoverageCellId> cells;
    for(const auto& [id,cell]:node.coverage_->cells())
      if(id.layer==mgg::CoverageLayer::kAerial && cell.has_frontiers) cells.push_back(id);
    if(cells.empty()) throw std::runtime_error("fixture missing aerial frontier");
    node.coverage_target_cell_=cells.front();
    mgg_msgs::srv::PlannerSrv::Request request;
    request.session_id="flight"; request.request_id="flight-request";
    mgg_msgs::srv::PlannerSrv::Response response;
    response.session_id=request.session_id; response.request_id=request.request_id;
    response.goal_id=91; response.status=response.FORWARD;
    response.path.push_back(geometry_msgs::msg::Pose{});
    node.coverage_drone_active_=true; node.coverage_drone_session_=request.session_id;
    node.rememberCoverageDroneGoal(request,response);
    if(cells.size()>1) node.coverage_target_cell_=cells.back(); // Mutable selection changes afterwards.
    return cells.front();
  }
  static void droneResult(PlannerNode& node, const nlohmann::json& result) {
    auto message=std::make_shared<std_msgs::msg::String>(); message->data=result.dump();
    node.onCoverageDroneAttempt(message);
  }
  static void withdraw(PlannerNode& node,const mgg::CoverageCellId& cell) { node.coverage_->withdrawFailure(cell,3); }
  static void cancel(PlannerNode& node) { ++node.cancellations_; node.coverage_drone_active_=false; }
  static void correct(PlannerNode& node,const mgg::CoverageCellId& cell) {
    auto revision=node.coverage_->revision(); ++revision.map_revision;
    node.coverage_->correct(revision,{cell});
  }
  static mgg_msgs::msg::LocalPlannerStatus status(PlannerNode& node) {
    mgg_msgs::srv::SetLocalPlannerMode::Request mode;
    mode.mode=mode.EXPLORE; mode.session_id="attempt-session"; mode.request_id="attempt-request";
    node.guidance_.setMode(mode);
    std::vector<geometry_msgs::msg::Point> route;
    node.guidance_target_=node.selectCoverageTarget(route);
    const auto guidance=node.guidance_.message(route,false,"world","test",node.now());
    node.rememberCoverageGuidance(guidance);
    mgg_msgs::msg::LocalPlannerStatus result;
    result.status=result.BLOCKED; result.session_id=mode.session_id; result.request_id=mode.request_id;
    result.stamp=node.now(); result.guidance_sequence_id=guidance.sequence_id;
    result.planner_epoch=71; result.attempt_sequence=1;
    result.checks_complete=true; result.terminal_failure=true;
    return result;
  }
  static void localStatus(PlannerNode& node, const mgg_msgs::msg::LocalPlannerStatus& status) {
    node.onLocalPlannerStatus(std::make_shared<mgg_msgs::msg::LocalPlannerStatus>(status));
  }
  static void configure(PlannerNode& node, unsigned source, int type) {
    node.planning_params_.robot_id=source;
    node.robot_params_.coverage_type=type;
    node.refreshCoverage();
  }
  static bool record(PlannerNode& node, const mgg::CoverageCellId& id,
                     bool terminal, std::uint64_t seq, const std::string& offer={}) {
    const auto* cell=node.coverage_->find(id);
    return cell && cell->evidence && node.recordCoverageAttempt(id,
        *node.mola_map_->activeRequest(),*cell->evidence,terminal,
        terminal ? "local_grid_no_progress" : "local_attempt_incomplete",123,seq,offer);
  }
  static void receive(PlannerNode& node, const nlohmann::json& snapshot) {
    auto message=std::make_shared<std_msgs::msg::String>(); message->data=snapshot.dump();
    node.onCoveragePeerState(message);
  }
  static auto offered(PlannerNode& node) { return node.offeredCoverageCell(); }
  static auto offerId(PlannerNode& node, const mgg::CoverageCellId& cell) {
    return node.currentCoverageOfferId(cell);
  }
  static auto state(const PlannerNode& node, const mgg::CoverageCellId& cell) {
    return node.coverage_->find(cell)->state;
  }
  static const auto& cell(const PlannerNode& node, const mgg::CoverageCellId& id) {
    return *node.coverage_->find(id);
  }
};

TEST_F(PlannerCoverageSkeleton, ActualConstructorsEnableAttemptsForBothRobotTypes) {
  for (const auto* type : {"kGroundRobot", "kAerialRobot"}) {
    SCOPED_TRACE(type);
    auto node = makeNode("attempt_setup", "world", {
        rclcpp::Parameter("RobotParams.type", type),
        rclcpp::Parameter("viewpoint_selector.handover_distance_m", 4.9),
        rclcpp::Parameter("viewpoint_selector.v_max_mps", 1.0),
        rclcpp::Parameter("viewpoint_selector.yaw_rate_max_rps", 1.0)});
    EXPECT_TRUE(CoverageAttemptTestPeer::initialized(*node));
  }
}

} // namespace mgg_ros

namespace mgg_ros {
} // namespace mgg_ros

namespace mgg_ros {
TEST_F(PlannerCoverageSkeleton, DroneTerminalEvidenceUsesImmutableAdmissionAndRejectsReplay) {
  const nlohmann::json actual{{"session_id","flight"},{"request_id","flight-request"},
      {"goal_id",91},{"planner_epoch",42},{"attempt_sequence",1},{"terminal",true},
      {"reason","ego_initial_geometric_exhaustion"},{"ego_command_sequence",12},{"ego_goal_sequence",12}};
  for(int mode : {0,1,2,3}) {
    SkeletonRig rig(false, {}, true);
    CoverageAttemptTestPeer::aerial(*rig.node);
    CoverageSkeletonTestPeer::sample(*rig.node,0,0,.1,1.5);
    CoverageSkeletonTestPeer::refresh(*rig.node);
    CoverageAttemptTestPeer::configure(*rig.node,4,3);
    const auto cell=CoverageAttemptTestPeer::admitDrone(*rig.node);
    for(const auto& field : {"session_id","request_id","reason"}) {
      auto wrong=actual; wrong[field]="wrong";
      CoverageAttemptTestPeer::droneResult(*rig.node,wrong);
      EXPECT_FALSE(CoverageAttemptTestPeer::cell(*rig.node,cell).failures[3].blocked);
    }
    auto wrong=actual; wrong["goal_id"]=92;
    CoverageAttemptTestPeer::droneResult(*rig.node,wrong);
    wrong=actual; wrong["terminal"]=false;
    CoverageAttemptTestPeer::droneResult(*rig.node,wrong);
    wrong=actual; wrong["ego_command_sequence"]=13;
    CoverageAttemptTestPeer::droneResult(*rig.node,wrong);
    EXPECT_FALSE(CoverageAttemptTestPeer::cell(*rig.node,cell).failures[3].blocked);
    if(mode==1) CoverageAttemptTestPeer::cancel(*rig.node);
    if(mode==2) CoverageAttemptTestPeer::correct(*rig.node,cell);
    std::unique_ptr<MolaFloorProduct> changed_geometry;
    if(mode==3) {
      // Identical observed cells and anchored placement, but a successor
      // geometry identity. Route reuse is valid; an old terminal result is not.
      changed_geometry=std::make_unique<MolaFloorProduct>(-1,14,-1,4,
          std::vector<std::array<double,4>>{},std::vector<std::array<int,3>>{},1,1);
      auto provider=changed_geometry->serve();
      auto request=changed_geometry->request();
      request.coverage_revision=rig.request.coverage_revision;
      provider->requestSnapshot(request);
      for(int i=0;i<400 && !provider->coverageEvidence();++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      ASSERT_TRUE(provider->coverageEvidence());
      PlannerNodeTestPeer::useMolaMap(*rig.node,std::move(provider));
      CoverageAttemptTestPeer::configure(*rig.node,4,3);
      ASSERT_TRUE(CoverageSkeletonTestPeer::ready(*rig.node));
    }
    CoverageAttemptTestPeer::droneResult(*rig.node,actual);
    EXPECT_EQ(CoverageAttemptTestPeer::cell(*rig.node,cell).failures[3].complete,mode==0);
    if(mode==0) {
      EXPECT_EQ(CoverageAttemptTestPeer::state(*rig.node,cell),mgg::CoverageState::kUnreachable);
      EXPECT_EQ(CoverageAttemptTestPeer::cell(*rig.node,cell).failures[3].attempt.reason,
          "ego_initial_geometric_exhaustion");
      CoverageAttemptTestPeer::withdraw(*rig.node,cell);
      CoverageAttemptTestPeer::droneResult(*rig.node,actual);
      EXPECT_FALSE(CoverageAttemptTestPeer::cell(*rig.node,cell).failures[3].blocked);
    }
  }
}
} // namespace mgg_ros

namespace mgg_ros {
TEST_F(PlannerCoverageSkeleton, DroneWallRefusalTemporarilyReleasesCellWithoutRetiringEgoEpoch) {
  SkeletonRig rig(false,{},true);
  CoverageSkeletonTestPeer::sample(*rig.node,0,0,.1,1.5);
  CoverageSkeletonTestPeer::refresh(*rig.node);
  CoverageAttemptTestPeer::configure(*rig.node,1,3);
  const auto cell=CoverageAttemptTestPeer::admitSelected(*rig.node);
  ASSERT_TRUE(CoverageAttemptTestPeer::seedEgoEpoch(*rig.node,cell));
  CoverageAttemptTestPeer::withdraw(*rig.node,cell);
  const nlohmann::json event{{"session_id","flight"},{"request_id","wall-request"},
      {"goal_id",101},{"terminal",false},{"reason","adapter_preflight_wall_refusal"}};
  CoverageAttemptTestPeer::droneResult(*rig.node,event);
  const auto& failed=CoverageAttemptTestPeer::cell(*rig.node,cell).failures[3];
  ASSERT_TRUE(failed.blocked);
  EXPECT_FALSE(failed.complete);
  EXPECT_EQ(CoverageAttemptTestPeer::state(*rig.node,cell),mgg::CoverageState::kBlocked);
  EXPECT_FALSE(CoverageSkeletonTestPeer::complete(*rig.node));
  EXPECT_FALSE(CoverageSkeletonTestPeer::selectedCell(*rig.node));
  std::vector<geometry_msgs::msg::Point> route;
  ASSERT_TRUE(CoverageSkeletonTestPeer::target(*rig.node,route));
  ASSERT_TRUE(CoverageSkeletonTestPeer::selectedCell(*rig.node));
  EXPECT_FALSE(*CoverageSkeletonTestPeer::selectedCell(*rig.node)==cell);
  const auto retry_after=failed.retry_after_s;
  CoverageAttemptTestPeer::droneResult(*rig.node,event);
  EXPECT_EQ(CoverageAttemptTestPeer::cell(*rig.node,cell).failures[3].retry_after_s,retry_after);
  CoverageAttemptTestPeer::withdraw(*rig.node,cell);
  CoverageAttemptTestPeer::droneResult(*rig.node,event);
  EXPECT_FALSE(CoverageAttemptTestPeer::cell(*rig.node,cell).failures[3].blocked);
  const auto next=CoverageAttemptTestPeer::admitSelected(*rig.node,"next-request",102);
  auto terminal=event;
  terminal["request_id"]="next-request"; terminal["goal_id"]=102;
  terminal["terminal"]=true; terminal["reason"]="ego_initial_geometric_exhaustion";
  terminal["planner_epoch"]=42; terminal["attempt_sequence"]=2;
  terminal["ego_command_sequence"]=12; terminal["ego_goal_sequence"]=12;
  CoverageAttemptTestPeer::droneResult(*rig.node,terminal);
  EXPECT_TRUE(CoverageAttemptTestPeer::cell(*rig.node,next).failures[3].complete);
}

TEST_F(PlannerCoverageSkeleton, DroneWallRefusalRejectsUnboundStalePendingAndReplacedAdmissions) {
  for(int mode=0;mode<9;++mode) {
    SCOPED_TRACE(mode);
    SkeletonRig rig(false,{},true);
    CoverageSkeletonTestPeer::sample(*rig.node,0,0,.1,1.5);
    CoverageSkeletonTestPeer::refresh(*rig.node);
    CoverageAttemptTestPeer::configure(*rig.node,1,3);
    const auto cell=CoverageAttemptTestPeer::admitSelected(*rig.node);
    nlohmann::json event{{"session_id","flight"},{"request_id","wall-request"},
        {"goal_id",101},{"terminal",false},{"reason","adapter_preflight_wall_refusal"}};
    if(mode==0) event["request_id"]="unpublished";
    if(mode==1) event["goal_id"]=999;
    if(mode==2) event["session_id"]="old-session";
    if(mode==3 || mode==4) CoverageAttemptTestPeer::cancelAndReactivate(*rig.node,mode==4);
    if(mode==5) CoverageAttemptTestPeer::correct(*rig.node,cell);
    if(mode==6) CoverageAttemptTestPeer::pending(*rig.node,cell);
    if(mode==7) {
      auto next=rig.request; next.geometry_revision=std::string(64,'b');
      rig.map->requestSnapshot(next);
      ASSERT_FALSE(rig.map->coverageEvidence());
    }
    if(mode==8) CoverageAttemptTestPeer::admitSelected(*rig.node,"replacement",102);
    CoverageAttemptTestPeer::droneResult(*rig.node,event);
    EXPECT_FALSE(CoverageAttemptTestPeer::cell(*rig.node,cell).failures[3].blocked);
    EXPECT_FALSE(CoverageSkeletonTestPeer::complete(*rig.node));
  }
}

TEST_F(PlannerCoverageSkeleton, DroneTerminalRejectsCancelThenSameSessionReactivation) {
  for(bool exploration:{false,true}) {
    SkeletonRig rig(false,{},true);
    CoverageSkeletonTestPeer::sample(*rig.node,0,0,.1,1.5);
    CoverageSkeletonTestPeer::refresh(*rig.node);
    CoverageAttemptTestPeer::configure(*rig.node,1,3);
    const auto cell=CoverageAttemptTestPeer::admitSelected(*rig.node);
    CoverageAttemptTestPeer::cancelAndReactivate(*rig.node,exploration);
    const nlohmann::json event{{"session_id","flight"},{"request_id","wall-request"},
        {"goal_id",101},{"terminal",true},{"reason","ego_initial_geometric_exhaustion"},
        {"planner_epoch",42},{"attempt_sequence",1},{"ego_command_sequence",12},{"ego_goal_sequence",12}};
    CoverageAttemptTestPeer::droneResult(*rig.node,event);
    EXPECT_FALSE(CoverageAttemptTestPeer::cell(*rig.node,cell).failures[3].blocked);
  }
}
} // namespace mgg_ros

namespace mgg_ros {
TEST_F(PlannerCoverageSkeleton, TemporaryWallRefusalSurvivesOnlyUnchangedCompatibleSuccessor) {
  // Control, installed successor, and a refusal received while that successor loads.
  for (int mode : {0,1,2}) {
    SCOPED_TRACE(mode);
    SkeletonRig rig(false,{},true);
    CoverageSkeletonTestPeer::sample(*rig.node,0,0,.1,1.5);
    CoverageSkeletonTestPeer::refresh(*rig.node);
    CoverageAttemptTestPeer::configure(*rig.node,1,3);
    const auto cell=CoverageAttemptTestPeer::admitSelected(*rig.node);
    const auto evidence=*CoverageAttemptTestPeer::cell(*rig.node,cell).evidence;
    const auto hash=rig.map->coverageEvidence()->cells.at(cell).evidence_hash;
    ASSERT_TRUE(CoverageAttemptTestPeer::seedEgoEpoch(*rig.node,cell));
    CoverageAttemptTestPeer::withdraw(*rig.node,cell);
    const nlohmann::json event{{"session_id","flight"},{"request_id","wall-request"},
        {"goal_id",101},{"terminal",false},{"reason","adapter_preflight_wall_refusal"}};
    if(mode==2) {
      auto next=rig.request; ++next.graph_revision; next.geometry_revision=std::string(64,'b');
      rig.map->requestSnapshot(next);
      ASSERT_FALSE(rig.map->coverageEvidence());
      CoverageAttemptTestPeer::droneResult(*rig.node,event);
      CoverageAttemptTestPeer::droneResult(*rig.node,event); // One deferred fact, not a queue.
      CoverageAttemptTestPeer::refreshAttemptTimer(*rig.node);
      EXPECT_FALSE(CoverageAttemptTestPeer::cell(*rig.node,cell).failures[3].blocked);
      EXPECT_FALSE(CoverageSkeletonTestPeer::complete(*rig.node));
    }
    std::unique_ptr<MolaFloorProduct> successor;
    if(mode) {
      successor=std::make_unique<MolaFloorProduct>(-1,14,-1,4,
          std::vector<std::array<double,4>>{},std::vector<std::array<int,3>>{},1,1);
      rig.product.publishFrom(*successor);
      auto request=successor->request(); request.coverage_revision=rig.request.coverage_revision;
      rig.map->requestSnapshot(request);
      for(int i=0;i<400 && !rig.map->coverageEvidence();++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      ASSERT_TRUE(rig.map->coverageEvidence());
      EXPECT_GT(rig.map->coverageEvidence()->revision.map_revision,evidence.map_revision);
      EXPECT_EQ(rig.map->coverageEvidence()->cells.at(cell).evidence_hash,hash);
      EXPECT_NE(rig.map->activeRequest()->geometry_revision,rig.request.geometry_revision);
      CoverageAttemptTestPeer::refreshAttemptTimer(*rig.node);
      ASSERT_TRUE(CoverageAttemptTestPeer::cell(*rig.node,cell).evidence);
      EXPECT_EQ(CoverageAttemptTestPeer::cell(*rig.node,cell).evidence->map_revision,evidence.map_revision);
    }
    if(mode!=2) CoverageAttemptTestPeer::droneResult(*rig.node,event);
    const auto failed=CoverageAttemptTestPeer::cell(*rig.node,cell).failures[3];
    EXPECT_TRUE(failed.blocked);
    EXPECT_FALSE(failed.complete);
    EXPECT_FALSE(CoverageSkeletonTestPeer::selectedCell(*rig.node));
    EXPECT_FALSE(CoverageSkeletonTestPeer::complete(*rig.node));
    CoverageAttemptTestPeer::droneResult(*rig.node,event);
    CoverageAttemptTestPeer::refreshAttemptTimer(*rig.node);
    EXPECT_EQ(CoverageAttemptTestPeer::cell(*rig.node,cell).failures[3].retry_after_s,failed.retry_after_s);
    std::vector<geometry_msgs::msg::Point> route;
    ASSERT_TRUE(CoverageSkeletonTestPeer::target(*rig.node,route));
    ASSERT_TRUE(CoverageSkeletonTestPeer::selectedCell(*rig.node));
    EXPECT_FALSE(*CoverageSkeletonTestPeer::selectedCell(*rig.node)==cell);
    const auto next=CoverageAttemptTestPeer::admitSelected(*rig.node,"later",102);
    auto terminal=event; terminal["request_id"]="later"; terminal["goal_id"]=102;
    terminal["terminal"]=true; terminal["reason"]="ego_initial_geometric_exhaustion";
    terminal["planner_epoch"]=42; terminal["attempt_sequence"]=2;
    terminal["ego_command_sequence"]=12; terminal["ego_goal_sequence"]=12;
    CoverageAttemptTestPeer::droneResult(*rig.node,terminal);
    EXPECT_TRUE(CoverageAttemptTestPeer::cell(*rig.node,next).failures[3].complete);
  }
}
} // namespace mgg_ros

namespace mgg_ros {
TEST_F(PlannerCoverageSkeleton, DeferredWallRefusalDropsChangedIdentityTargetAndEvidence) {
  for(int mode=0;mode<15;++mode) {
    SCOPED_TRACE(mode);
    SkeletonRig rig(false,{},true);
    CoverageSkeletonTestPeer::sample(*rig.node,0,0,.1,1.5);
    CoverageSkeletonTestPeer::refresh(*rig.node);
    CoverageAttemptTestPeer::configure(*rig.node,1,3);
    const auto cell=CoverageAttemptTestPeer::admitSelected(*rig.node);
    auto pending=rig.request; ++pending.graph_revision; pending.geometry_revision=std::string(64,'b');
    rig.map->requestSnapshot(pending);
    const nlohmann::json event{{"session_id","flight"},{"request_id","wall-request"},
        {"goal_id",101},{"terminal",false},{"reason","adapter_preflight_wall_refusal"}};
    CoverageAttemptTestPeer::droneResult(*rig.node,event);
    EXPECT_FALSE(CoverageAttemptTestPeer::cell(*rig.node,cell).failures[3].blocked);
    if(mode==0 || mode==1) CoverageAttemptTestPeer::cancelAndReactivate(*rig.node,mode==1);
    if(mode==2) CoverageAttemptTestPeer::replaceTarget(*rig.node);
    if(mode==3) CoverageAttemptTestPeer::correct(*rig.node,cell);
    if(mode==4) CoverageAttemptTestPeer::retire(*rig.node,cell);
    if(mode==5) CoverageAttemptTestPeer::pending(*rig.node,cell);
    if(mode>=6) {
      auto changed=pending;
      if(mode==6) changed.component_id+="-changed";
      if(mode==7) ++changed.epoch;
      if(mode==8) ++changed.coverage_revision->solution_revision;
      if(mode==9) ++changed.coverage_revision->solution_optimizer;
      if(mode==10) changed.deployment_from_component.translation().x()+=.1;
      if(mode==11) changed.component_from_navigation.translation().x()+=.1;
      if(mode==12) changed.coverage_revision->deployment_frame+="-changed";
      if(mode==13) ++changed.coverage_revision->solution_origin;
      if(mode==14) ++changed.coverage_revision->map_epoch;
      rig.map->requestSnapshot(changed);
    }
    // Exercise the actual production maintenance callback, not a replica.
    CoverageAttemptTestPeer::refreshAttemptTimer(*rig.node);
    EXPECT_FALSE(CoverageAttemptTestPeer::cell(*rig.node,cell).failures[3].blocked);
    EXPECT_FALSE(CoverageSkeletonTestPeer::complete(*rig.node));
    // Return to valid current evidence. A discarded old fact must not revive.
    rig.map->requestSnapshot(rig.request);
    for(int i=0;i<400 && !rig.map->coverageEvidence();++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    CoverageAttemptTestPeer::refreshAttemptTimer(*rig.node);
    EXPECT_FALSE(CoverageAttemptTestPeer::cell(*rig.node,cell).failures[3].blocked);
  }
}

TEST_F(PlannerCoverageSkeleton, MissingPublicationAdmissionIsNotRecreatedAfterMapLoad) {
  SkeletonRig rig(false,{},true);
  CoverageSkeletonTestPeer::sample(*rig.node,0,0,.1,1.5);
  CoverageSkeletonTestPeer::refresh(*rig.node);
  CoverageAttemptTestPeer::configure(*rig.node,1,3);
  std::vector<geometry_msgs::msg::Point> route;
  ASSERT_TRUE(CoverageSkeletonTestPeer::target(*rig.node,route));
  auto pending=rig.request; pending.geometry_revision=std::string(64,'b');
  rig.map->requestSnapshot(pending);
  const auto cell=CoverageAttemptTestPeer::admitSelected(*rig.node);
  const nlohmann::json event{{"session_id","flight"},{"request_id","wall-request"},
      {"goal_id",101},{"terminal",false},{"reason","adapter_preflight_wall_refusal"}};
  CoverageAttemptTestPeer::droneResult(*rig.node,event);
  rig.map->requestSnapshot(rig.request);
  for(int i=0;i<400 && !rig.map->coverageEvidence();++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  CoverageAttemptTestPeer::refreshAttemptTimer(*rig.node);
  CoverageAttemptTestPeer::droneResult(*rig.node,event);
  EXPECT_FALSE(CoverageAttemptTestPeer::cell(*rig.node,cell).failures[3].blocked);
}
} // namespace mgg_ros

namespace mgg_ros {
TEST_F(PlannerCoverageSkeleton, UncapturedNewPublicationStillSupersedesOldTemporaryRefusal) {
  SkeletonRig rig(false,{},true);
  CoverageSkeletonTestPeer::sample(*rig.node,0,0,.1,1.5);
  CoverageSkeletonTestPeer::refresh(*rig.node);
  CoverageAttemptTestPeer::configure(*rig.node,1,3);
  const auto cell=CoverageAttemptTestPeer::admitSelected(*rig.node);
  auto pending=rig.request; pending.geometry_revision=std::string(64,'b');
  rig.map->requestSnapshot(pending);
  const nlohmann::json event{{"session_id","flight"},{"request_id","wall-request"},
      {"goal_id",101},{"terminal",false},{"reason","adapter_preflight_wall_refusal"}};
  CoverageAttemptTestPeer::droneResult(*rig.node,event);
  // Its new path is published, but exact coverage is unavailable for admission.
  EXPECT_EQ(CoverageAttemptTestPeer::admitSelected(*rig.node,"new-unrecorded",102),cell);
  rig.map->requestSnapshot(rig.request);
  for(int i=0;i<400 && !rig.map->coverageEvidence();++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  CoverageAttemptTestPeer::refreshAttemptTimer(*rig.node);
  CoverageAttemptTestPeer::droneResult(*rig.node,event);
  EXPECT_FALSE(CoverageAttemptTestPeer::cell(*rig.node,cell).failures[3].blocked);
  EXPECT_EQ(CoverageSkeletonTestPeer::selectedCell(*rig.node),cell);
  // Actual old EGO execution still has its original immutable terminal record.
  auto terminal=event; terminal["terminal"]=true; terminal["reason"]="ego_initial_geometric_exhaustion";
  terminal["planner_epoch"]=42; terminal["attempt_sequence"]=1;
  terminal["ego_command_sequence"]=12; terminal["ego_goal_sequence"]=12;
  CoverageAttemptTestPeer::droneResult(*rig.node,terminal);
  EXPECT_TRUE(CoverageAttemptTestPeer::cell(*rig.node,cell).failures[3].complete);
}
} // namespace mgg_ros

namespace mgg_ros {
TEST_F(PlannerCoverageSkeleton, DeferredWallRefusalRejectsRealChangedCellGeometry) {
  SkeletonRig rig(false,{},true);
  CoverageSkeletonTestPeer::sample(*rig.node,0,0,.1,1.5);
  CoverageSkeletonTestPeer::refresh(*rig.node);
  CoverageAttemptTestPeer::configure(*rig.node,1,3);
  const auto cell=CoverageAttemptTestPeer::admitSelected(*rig.node);
  const auto hash=rig.map->coverageEvidence()->cells.at(cell).evidence_hash;
  auto pending=rig.request; pending.geometry_revision=std::string(64,'b');
  rig.map->requestSnapshot(pending);
  const nlohmann::json event{{"session_id","flight"},{"request_id","wall-request"},
      {"goal_id",101},{"terminal",false},{"reason","adapter_preflight_wall_refusal"}};
  CoverageAttemptTestPeer::droneResult(*rig.node,event);
  const double x=cell.x*4+.5, y=-.5;
  MolaFloorProduct changed(-1,14,-1,4,{{x,x+.4,y,y+.4}}, {},1,1);
  rig.product.publishFrom(changed);
  auto request=changed.request(); request.coverage_revision=rig.request.coverage_revision;
  rig.map->requestSnapshot(request);
  for(int i=0;i<400 && !rig.map->coverageEvidence();++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  ASSERT_TRUE(rig.map->coverageEvidence());
  EXPECT_NE(rig.map->coverageEvidence()->cells.at(cell).evidence_hash,hash);
  CoverageAttemptTestPeer::refreshAttemptTimer(*rig.node);
  CoverageAttemptTestPeer::droneResult(*rig.node,event);
  EXPECT_FALSE(CoverageAttemptTestPeer::cell(*rig.node,cell).failures[3].blocked);
  EXPECT_FALSE(CoverageSkeletonTestPeer::complete(*rig.node));
}

TEST_F(PlannerCoverageSkeleton, DeferredWallRefusalRequiresOriginalOfferStillCurrent) {
  SkeletonRig rig(false,{},true);
  CoverageSkeletonTestPeer::sample(*rig.node,0,0,.1,1.5);
  CoverageSkeletonTestPeer::refresh(*rig.node);
  CoverageAttemptTestPeer::configure(*rig.node,1,3);
  std::vector<geometry_msgs::msg::Point> route;
  ASSERT_TRUE(CoverageSkeletonTestPeer::target(*rig.node,route));
  const auto cell=*CoverageSkeletonTestPeer::selectedCell(*rig.node);
  const auto rev=*CoverageAttemptTestPeer::cell(*rig.node,cell).evidence;
  using Json=nlohmann::json;
  const Json evidence{{"map_epoch",rev.map_epoch},{"map_revision",rev.map_revision},
      {"solution_order",{rev.solution_revision,rev.solution_optimizer}},{"solution_origin",rev.solution_origin}};
  const Json offer{{"offer_id","2:1:1"},{"cell",{{"x",cell.x},{"y",cell.y},{"z",cell.z},{"layer","aerial"}}},
      {"eligible_types",8},{"evidence",evidence},{"component_id",rig.request.component_id},
      {"geometry_revision",rig.request.geometry_revision}};
  Json peer{{"version",1},{"source_robot",2},{"robot_type",0},{"boot",1},{"sequence",1},
      {"deployment_frame",rev.deployment_frame},{"evidence",evidence},
      {"component_id",rig.request.component_id},{"geometry_revision",rig.request.geometry_revision},
      {"offers",Json::array({offer})},{"results",Json::array()}};
  CoverageAttemptTestPeer::replaceTarget(*rig.node);
  CoverageAttemptTestPeer::receive(*rig.node,peer);
  ASSERT_EQ(CoverageAttemptTestPeer::offered(*rig.node),cell);
  ASSERT_EQ(CoverageAttemptTestPeer::admitSelected(*rig.node),cell);
  ASSERT_EQ(CoverageAttemptTestPeer::offerId(*rig.node,cell),"2:1:1");
  auto pending=rig.request; pending.geometry_revision=std::string(64,'b');
  rig.map->requestSnapshot(pending);
  const Json event{{"session_id","flight"},{"request_id","wall-request"},
      {"goal_id",101},{"terminal",false},{"reason","adapter_preflight_wall_refusal"}};
  CoverageAttemptTestPeer::droneResult(*rig.node,event);
  rig.map->requestSnapshot(rig.request);
  for(int i=0;i<400 && !rig.map->coverageEvidence();++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  peer["sequence"]=2; peer["offers"]=Json::array();
  CoverageAttemptTestPeer::receive(*rig.node,peer);
  ASSERT_TRUE(CoverageAttemptTestPeer::offerId(*rig.node,cell).empty());
  CoverageAttemptTestPeer::refreshAttemptTimer(*rig.node);
  CoverageAttemptTestPeer::droneResult(*rig.node,event);
  EXPECT_FALSE(CoverageAttemptTestPeer::cell(*rig.node,cell).failures[3].blocked);
}
} // namespace mgg_ros


namespace mgg_ros {
TEST_F(PlannerCoverageSkeleton, GroundArrivalFilterDoesNotChangeAerialRepresentativeSelection) {
  SkeletonRig rig(false, {}, true);
  CoverageSkeletonTestPeer::sample(*rig.node, 0, 0, .1);
  CoverageSkeletonTestPeer::refresh(*rig.node);
  CoverageSkeletonTestPeer::coverage(*rig.node, 3);
  std::vector<geometry_msgs::msg::Point> route;
  const auto first = CoverageSkeletonTestPeer::target(*rig.node, route);
  ASSERT_TRUE(first);
  CoverageSkeletonTestPeer::currentPose(*rig.node, first->position);
  const auto again = CoverageSkeletonTestPeer::target(*rig.node, route);
  ASSERT_TRUE(again);
  EXPECT_EQ(first->position, again->position);
}
}  // namespace mgg_ros

// What exploring robots tell each other, and what each does with it.
namespace mgg_ros {
namespace {
bool among(const std::vector<geometry_msgs::msg::Point>& points, double x, double y) {
  return std::any_of(points.begin(), points.end(), [&](const auto& point) {
    return std::hypot(point.x - x, point.y - y) < 1e-6;
  });
}
// A ground robot at a junction: its trail along x to (10, 0), a branch's
// frontier 8 m up it and another's 9 m down the other.
const Eigen::Vector3d kUp(10, 8, .4), kDown(10, -9, .4);
void atJunction(SkeletonRig& rig, unsigned id) {
  CoverageSkeletonTestPeer::sample(*rig.node, 0, 0, .1, .3);
  CoverageSkeletonTestPeer::refresh(*rig.node);
  CoverageSkeletonTestPeer::coverage(*rig.node);
  CoverageSkeletonTestPeer::robotId(*rig.node, id);
  CoverageSkeletonTestPeer::equalGainFrontiers(*rig.node, {kUp, kDown}, Eigen::Vector3d(10, 0, .3));
  CoverageSkeletonTestPeer::visited(*rig.node, {{0, 0}, {2, 0}, {4, 0}, {6, 0}, {8, 0}, {10, 0}});
  CoverageSkeletonTestPeer::at(*rig.node, 100);
}
}  // namespace

TEST_F(PlannerCoverageSkeleton, AGroundRobotSendsWhereItIsAndItsHeadingPoint) {
  SkeletonRig rig;
  atJunction(rig, 2);
  std::vector<geometry_msgs::msg::Point> route;
  // Roaming: the end of its latest path, for kPeerIntentS.
  CoverageSkeletonTestPeer::pathEnd(*rig.node, Eigen::Vector3d(10, 4, .3));
  CoverageSkeletonTestPeer::localExhausted(*rig.node, false);
  auto sent = CoverageSkeletonTestPeer::sent(rig.node);
  ASSERT_FALSE(sent.is_null());
  EXPECT_EQ(sent.value("position", nlohmann::json()), nlohmann::json::parse("[10.0,0.0]"));
  EXPECT_EQ(sent.value("heading", nlohmann::json()), nlohmann::json::parse("[10.0,4.0]"));
  // With no path since: where it stands.
  CoverageSkeletonTestPeer::at(*rig.node, 106);
  sent = CoverageSkeletonTestPeer::sent(rig.node);
  EXPECT_EQ(sent.value("heading", nlohmann::json()), nlohmann::json::parse("[10.0,0.0]"));
  // Holding a target: the target.
  CoverageSkeletonTestPeer::localExhausted(*rig.node, true);
  ASSERT_TRUE(CoverageSkeletonTestPeer::target(*rig.node, route));
  sent = CoverageSkeletonTestPeer::sent(rig.node);
  EXPECT_EQ(sent.value("heading", nlohmann::json()), nlohmann::json::parse("[10.0,8.0]"));
}

TEST_F(PlannerCoverageSkeleton, APeersPositionAndHeadingPointLapseAfterItsLastSnapshot) {
  SkeletonRig rig;
  atJunction(rig, 2);
  const auto heard = CoverageSkeletonTestPeer::peer(*rig.node, 1, 0, {{0, 5}, {2, 5}}, {{4, 5}},
                                                    {{12, 5}});
  auto peers = CoverageSkeletonTestPeer::intents(*rig.node);
  ASSERT_EQ(peers.size(), 1u);
  EXPECT_EQ(peers[0].robot, 1);
  EXPECT_EQ(peers[0].at, Eigen::Vector2d(4, 5));
  EXPECT_EQ(peers[0].heading, Eigen::Vector2d(12, 5));
  // Not heard from for kPeerIntentS: they lapse; its trail stays.
  CoverageSkeletonTestPeer::at(*rig.node, 105.5);
  EXPECT_TRUE(CoverageSkeletonTestPeer::intents(*rig.node).empty());
  EXPECT_EQ(CoverageSkeletonTestPeer::others(*rig.node).size(), 2u);
  // The same snapshot again, from a robot standing still, renews them.
  CoverageSkeletonTestPeer::hear(*rig.node, heard);
  EXPECT_EQ(CoverageSkeletonTestPeer::intents(*rig.node).size(), 1u);
  // A peer that names no heading point is heading for where it is.
  CoverageSkeletonTestPeer::peer(*rig.node, 1, 0, {}, {{4, 6}});
  peers = CoverageSkeletonTestPeer::intents(*rig.node);
  ASSERT_EQ(peers.size(), 1u);
  EXPECT_EQ(peers[0].heading, Eigen::Vector2d(4, 6));
  // A malformed position is no position.
  auto bad = heard;
  bad["sequence"] = heard["sequence"].get<std::uint64_t>() + 1000;
  bad["position"] = {4, "5"};
  CoverageSkeletonTestPeer::hear(*rig.node, bad);
  EXPECT_TRUE(CoverageSkeletonTestPeer::intents(*rig.node).empty());
}

TEST_F(PlannerCoverageSkeleton, ADroneSendsItsTrailWhichIsNotGroundToRouteOver) {
  nlohmann::json sent;
  {
    // The drone has flown from (12, 14) to (11, 22) and is heading for (6, -12).
    SkeletonRig drone(false, {}, true);
    CoverageSkeletonTestPeer::sample(*drone.node, 0, 0, .1, 1.5);
    CoverageSkeletonTestPeer::refresh(*drone.node);
    CoverageSkeletonTestPeer::coverage(*drone.node, 3);
    CoverageSkeletonTestPeer::robotId(*drone.node, 6);
    CoverageSkeletonTestPeer::visited(*drone.node, {{12, 14}, {11, 22}});
    CoverageSkeletonTestPeer::moveCurrent(*drone.node, Eigen::Vector3d(20, 12, 1.5));
    CoverageSkeletonTestPeer::pathEnd(*drone.node, Eigen::Vector3d(6, -12, 1.5));
    sent = CoverageSkeletonTestPeer::sent(drone.node);
  }
  ASSERT_FALSE(sent.is_null());
  EXPECT_EQ(sent.value("trail", nlohmann::json()), nlohmann::json::parse("[[12.0,14.0],[11.0,22.0]]"));
  EXPECT_EQ(sent.value("position", nlohmann::json()), nlohmann::json::parse("[20.0,12.0]"));
  EXPECT_EQ(sent.value("heading", nlohmann::json()), nlohmann::json::parse("[6.0,-12.0]"));
  SkeletonRig rig;
  atJunction(rig, 2);
  CoverageSkeletonTestPeer::visited(*rig.node, {{0, 0}, {2, 0}, {4, 0}, {6, 0}, {8, 0}, {10, 1}, {11, 1}});
  CoverageSkeletonTestPeer::hear(*rig.node, sent);
  // To the end of the drone's trail the route ends on the robot's own.
  std::vector<geometry_msgs::msg::Point> route;
  ASSERT_TRUE(CoverageSkeletonTestPeer::trailRoute(*rig.node, Eigen::Vector3d(11, 22, .3), route));
  ASSERT_GE(route.size(), 2u);
  EXPECT_NEAR(route[route.size() - 2].x, 11, 1e-6);
  EXPECT_NEAR(route[route.size() - 2].y, 1, 1e-6);
}

// Ownership: a frontier is the ground robot's that is nearest to it by route
// over the fleet's trails. The other robot's trail: on along this one's to
// the junction, then up the branch to (10, `to`).
static std::vector<Eigen::Vector2d> upTheBranch(double to) {
  std::vector<Eigen::Vector2d> trail{{0, 0}, {2, 0}, {4, 0}, {6, 0}, {8, 0}, {10, 0}};
  for (double y = 2; y <= to + 1e-9; y += 2) trail.emplace_back(10, y);
  return trail;
}

TEST_F(PlannerCoverageSkeleton, TwoRobotsAtAJunctionTakeDifferentBranches) {
  SkeletonRig rig;
  atJunction(rig, 2);
  std::vector<geometry_msgs::msg::Point> route;
  CoverageSkeletonTestPeer::peer(*rig.node, 1, 0, upTheBranch(4), {{10, 4}},
                                 {{kUp.x(), kUp.y()}});
  const auto target = CoverageSkeletonTestPeer::target(*rig.node, route);
  ASSERT_TRUE(target);
  EXPECT_NEAR((target->position - kDown).head<2>().norm(), 0, .5);
}

// fleet6-integ6-r1 (2026-11-19): 56 of the four followers' 96 targets were
// frontiers another ground robot was nearer to by route; the followers drove
// 40-160 m to them and saw 0-80 m2 first at most of them.
TEST_F(PlannerCoverageSkeleton, AFrontierAnotherGroundRobotIsNearerToByRouteIsLeftToIt) {
  SkeletonRig rig;
  atJunction(rig, 2);
  std::vector<geometry_msgs::msg::Point> route;
  // The other robot drove up from the start and along to (3, 8), 7 m short
  // of the frontier up the nearer branch, and is heading away: it makes no
  // claim, but that frontier is nearer to it by route (7 m against 8 m
  // straight and 28 m over the trails from this robot).
  CoverageSkeletonTestPeer::peer(*rig.node, 1, 0,
      {{0, 0}, {0, 2}, {0, 4}, {0, 6}, {0, 8}, {2, 8}, {3, 8}}, {{3, 8}}, {{-20, 8}});
  const auto target = CoverageSkeletonTestPeer::target(*rig.node, route);
  ASSERT_TRUE(target);
  EXPECT_NEAR((target->position - kDown).head<2>().norm(), 0, .5);
}

TEST_F(PlannerCoverageSkeleton, WithNoFrontierOfItsOwnARobotTakesTheOneItIsLeastFartherFrom) {
  SkeletonRig rig;
  atJunction(rig, 2);
  std::vector<geometry_msgs::msg::Point> route;
  // One robot 6 m short of the frontier up the branch, another 7 m short
  // of the one down the other: both are nearer to theirs than this robot
  // (and >= 6 m from trails so neither is dropped as a shadow).
  CoverageSkeletonTestPeer::peer(*rig.node, 1, 0, {{10, 0}, {10, 2}}, {{10, 2}});
  CoverageSkeletonTestPeer::peer(*rig.node, 3, 0, {{10, 0}, {10, -2}}, {{10, -2}});
  // It still takes one, never standing: down, where it is 2 m behind the
  // other robot (or up, 2 m behind): both are 2 m behind, picks nearer/down.
  const auto target = CoverageSkeletonTestPeer::target(*rig.node, route);
  ASSERT_TRUE(target);
}

TEST_F(PlannerCoverageSkeleton, AHeldTargetIsDroppedOnceAnotherGroundRobotIsACellNearerToIt) {
  SkeletonRig rig;
  atJunction(rig, 3);
  std::vector<geometry_msgs::msg::Point> route;
  const auto holdsUp = [&] {
    const auto target = CoverageSkeletonTestPeer::target(*rig.node, route);
    return target && (target->position - kUp).head<2>().norm() < .5;
  };
  ASSERT_TRUE(holdsUp());
  // Another robot comes up the branch heading elsewhere: 1 m nearer to the
  // frontier than this robot, within a cell, this one keeps it.
  CoverageSkeletonTestPeer::peer(*rig.node, 1, 0, upTheBranch(2), {{10, 3}}, {{10, 40}});
  EXPECT_TRUE(holdsUp());
  // 6 m nearer: it is that robot's now, dropped unmarked.
  CoverageSkeletonTestPeer::peer(*rig.node, 1, 0, upTheBranch(6), {{10, 6}}, {{10, 40}});
  EXPECT_FALSE(CoverageSkeletonTestPeer::target(*rig.node, route));
  // Unmarked, but up there it is now 2 m from that robot's trail, out of
  // the band: the way on down the other branch comes first.
  CoverageSkeletonTestPeer::at(*rig.node, 106);
  CoverageSkeletonTestPeer::localExhausted(*rig.node, true);
  const auto next = CoverageSkeletonTestPeer::target(*rig.node, route);
  ASSERT_TRUE(next);
  EXPECT_NEAR((next->position - kDown).head<2>().norm(), 0, .5);
}

// fleet6-integ9-r1 (2026-11-20): the last robot out of the hangar, none of
// its own left, took another robot's frontier, dropped it 3-7 s later as that
// robot came on and took it again in the same cycle, 16 times in 135 s; each
// take restarted its no-progress clock.
TEST_F(PlannerCoverageSkeleton, ATargetTakenWithAnotherRobotNearerIsKeptAsThatRobotComesOn) {
  SkeletonRig rig;
  atJunction(rig, 2);
  std::vector<geometry_msgs::msg::Point> route;
  const auto holdsDown = [&] {
    const auto target = CoverageSkeletonTestPeer::target(*rig.node, route);
    return target && (target->position - kDown).head<2>().norm() < .5;
  };
  // Down is 6.5 m ahead of robot 3 (>= 6 m from trail so not a shadow),
  // while up is 1.5 m from robot 1's trail (dropped as shadow).
  CoverageSkeletonTestPeer::peer(*rig.node, 1, 0, upTheBranch(6), {{10, 6.5}});
  CoverageSkeletonTestPeer::peer(*rig.node, 3, 0, {{10, 0}, {10, -2}, {10, -2.5}}, {{10, -2.5}});
  ASSERT_TRUE(holdsDown());
  // Robot 3 comes on to the end of its trail 1 m short of it at 106 s, 8 m
  // ahead: kept, its clock running from 100 s, while this robot comes no
  // nearer.
  CoverageSkeletonTestPeer::at(*rig.node, 106);
  CoverageSkeletonTestPeer::peer(*rig.node, 3, 0,
      {{10, 0}, {10, -2}, {10, -4}, {10, -6}, {10, -8}}, {{10, -8}});
  ASSERT_TRUE(holdsDown());
  CoverageSkeletonTestPeer::at(*rig.node, 110.5);
  EXPECT_FALSE(holdsDown());
}

TEST_F(PlannerCoverageSkeleton, ATargetStalledBesideARobotIsReleasedAndHeldBackWhileItStays) {
  SkeletonRig rig;
  CoverageSkeletonTestPeer::sample(*rig.node, 0, 0, .1, .3);
  CoverageSkeletonTestPeer::refresh(*rig.node);
  CoverageSkeletonTestPeer::coverage(*rig.node);
  // As GroundGivesUpATargetItComesNoNearerTo, but with a robot in the way.
  CoverageSkeletonTestPeer::equalGainFrontiers(*rig.node, {Eigen::Vector3d(14, 0, 0)},
      Eigen::Vector3d(0, 0, .3));
  CoverageSkeletonTestPeer::visited(*rig.node, {{0, 0}, {2, 0}, {4, 0}, {6, 0}, {7.5, 0}});
  std::vector<geometry_msgs::msg::Point> route;
  CoverageSkeletonTestPeer::at(*rig.node, 100);
  const auto target = CoverageSkeletonTestPeer::target(*rig.node, route);
  ASSERT_TRUE(target);
  CoverageSkeletonTestPeer::moveCurrent(*rig.node, Eigen::Vector3d(6, 0, .3));
  ASSERT_TRUE(CoverageSkeletonTestPeer::target(*rig.node, route));
  for (int s = 1; s < 10; ++s) {
    CoverageSkeletonTestPeer::at(*rig.node, 100 + s);
    // A drone overhead is in nobody's way; a ground robot 2 m off, 8.7 m
    // short of the frontier, for part of the stall, is.
    CoverageSkeletonTestPeer::peer(*rig.node, 6, 3, {}, {{6, 0}});
    if (s >= 4) CoverageSkeletonTestPeer::peer(*rig.node, 2, 0, {}, {{5.5, 2}});
    ASSERT_TRUE(CoverageSkeletonTestPeer::target(*rig.node, route)) << s << " s";
  }
  CoverageSkeletonTestPeer::at(*rig.node, 110);
  EXPECT_FALSE(CoverageSkeletonTestPeer::target(*rig.node, route));
  // Not offered while this robot stands where it stalled, whether or not
  // the other robot is still there.
  CoverageSkeletonTestPeer::localExhausted(*rig.node, true);
  EXPECT_FALSE(CoverageSkeletonTestPeer::target(*rig.node, route));
  CoverageSkeletonTestPeer::peer(*rig.node, 2, 0, {}, {{40, 40}});
  EXPECT_FALSE(CoverageSkeletonTestPeer::target(*rig.node, route));
  // Not spent: stays held back for the 90 s cooldown even after moving 6 m,
  // then offered again once the cooldown expires.
  CoverageSkeletonTestPeer::moveCurrent(*rig.node, Eigen::Vector3d(0, 0, .3));
  EXPECT_FALSE(CoverageSkeletonTestPeer::target(*rig.node, route));
  CoverageSkeletonTestPeer::at(*rig.node, 201);
  const auto again = CoverageSkeletonTestPeer::target(*rig.node, route);
  ASSERT_TRUE(again);
  EXPECT_EQ(again->position, target->position);
}

TEST_F(PlannerCoverageSkeleton, APeersPositionHeadingPointAndTheLineBetweenCountAsItsTrailInTheLocalGain) {
  SkeletonRig rig;
  atJunction(rig, 2);
  const std::vector<Eigen::Vector2d> trail{{0, 5}, {2, 5}};
  CoverageSkeletonTestPeer::peer(*rig.node, 1, 0, trail, {{4, 5}}, {{12, 5}});
  auto others = CoverageSkeletonTestPeer::others(*rig.node);
  // Its trail, where it is, its heading point and the line between.
  for (const double x : {0, 2, 4, 6, 8, 10, 12}) EXPECT_TRUE(among(others, x, 5)) << x;
  EXPECT_EQ(others.size(), 7u);
  // To a heading point beyond the lidar's reach over floor, the two ends only.
  CoverageSkeletonTestPeer::peer(*rig.node, 1, 0, trail, {{4, 5}}, {{24, 5}});
  others = CoverageSkeletonTestPeer::others(*rig.node);
  EXPECT_TRUE(among(others, 4, 5));
  EXPECT_TRUE(among(others, 24, 5));
  EXPECT_EQ(others.size(), 4u);
  // Not heard from for kPeerIntentS: its trail stays, the rest lapses.
  CoverageSkeletonTestPeer::at(*rig.node, 105.5);
  others = CoverageSkeletonTestPeer::others(*rig.node);
  EXPECT_TRUE(among(others, 2, 5));
  EXPECT_EQ(others.size(), 2u);
}

TEST_F(PlannerCoverageSkeleton, OtherRobotsNeverCloseADronesViewpoints) {
  // The drone has flown 10 m along x; viewpoints within kDroneVisitedM of
  // its own trail (droneTrail), bar its last 4 m, are no goals.
  SkeletonRig drone(false, {}, true);
  CoverageSkeletonTestPeer::sample(*drone.node, 0, 0, .1, 1.5);
  CoverageSkeletonTestPeer::refresh(*drone.node);
  CoverageSkeletonTestPeer::coverage(*drone.node, 3);
  CoverageSkeletonTestPeer::robotId(*drone.node, 6);
  CoverageSkeletonTestPeer::visited(*drone.node, {{0, 0}, {2, 0}, {4, 0}, {6, 0}, {8, 0}, {10, 0}});
  CoverageSkeletonTestPeer::moveCurrent(*drone.node, Eigen::Vector3d(10, 0, 1.5));
  CoverageSkeletonTestPeer::at(*drone.node, 100);
  const auto in_trail = [&](double x, double y) {
    const auto trail = CoverageSkeletonTestPeer::droneTrail(*drone.node);
    return std::any_of(trail->begin(), trail->end(), [&](const Eigen::Vector2d& point) {
      return (point - Eigen::Vector2d(x, y)).norm() < 1e-6;
    });
  };
  EXPECT_TRUE(in_trail(6, 0));
  EXPECT_FALSE(in_trail(8, 0));
  // A ground robot has driven beside the drone's way, stands ahead of it and
  // heads on: none of it closes a viewpoint. (With five ground robots' trails
  // through the hangar and the one tunnel out, nothing was left open and the
  // drone hovered beside its pad: SubT, 2026-11-14.)
  CoverageSkeletonTestPeer::peer(*drone.node, 1, 0, {{4, 3}, {6, 3}, {8, 3}}, {{10, 3}}, {{20, 3}});
  EXPECT_FALSE(in_trail(4, 3));
  EXPECT_FALSE(in_trail(10, 3));
  EXPECT_FALSE(in_trail(14, 3));
  EXPECT_FALSE(in_trail(20, 3));
  EXPECT_EQ(CoverageSkeletonTestPeer::droneTrail(*drone.node)->size(), 4u);
  // They still count as seen in a ground robot's local gain.
  const auto others = CoverageSkeletonTestPeer::others(*drone.node);
  EXPECT_TRUE(among(others, 4, 3));
  EXPECT_TRUE(among(others, 20, 3));
}

TEST_F(PlannerCoverageSkeleton, ADronesTrailIsSeenNotDriven) {
  SkeletonRig rig;
  CoverageSkeletonTestPeer::sample(*rig.node, 0, 0, .1, .3);
  CoverageSkeletonTestPeer::sample(*rig.node, 4, 0, .2, .3);
  CoverageSkeletonTestPeer::refresh(*rig.node);
  CoverageSkeletonTestPeer::coverage(*rig.node);
  CoverageSkeletonTestPeer::at(*rig.node, 100);
  const Eigen::Vector3d start(11, 1, .3);
  // A frontier 8 m from the drone's trail and 29 m from the robot's own, and
  // one farther from the robot but within reach of its own trail: the
  // drone's trail is not ground to reach a frontier from.
  const Eigen::Vector3d reached(-23, -5, .4);
  CoverageSkeletonTestPeer::equalGainFrontiers(*rig.node, {Eigen::Vector3d(11, 30, .4), reached},
                                               start);
  CoverageSkeletonTestPeer::visited(*rig.node, {{-10, 0}, {-8, 0}, {-6, 0}, {-4, 0}, {-2, 0},
      {0, 0}, {2, 0}, {4, 0}, {6, 0}, {8, 0}, {10, 1}, {11, 1}});
  CoverageSkeletonTestPeer::peer(*rig.node, 6, 3, {{12, 14}, {11, 22}}, {{20, 12}}, {{6, -20}});
  std::vector<geometry_msgs::msg::Point> route;
  const auto within = CoverageSkeletonTestPeer::target(*rig.node, route);
  ASSERT_TRUE(within);
  EXPECT_NEAR((within->position - reached).head<2>().norm(), 0, .5);
  // The drone's trail and intent do not blind ground local progression through
  // shared trunks (global openFrontiers still prefers unflown branches below).
  const auto others = CoverageSkeletonTestPeer::others(*rig.node);
  EXPECT_FALSE(among(others, 12, 14));
  EXPECT_FALSE(among(others, 20, 12));
  EXPECT_FALSE(among(others, 6, -20));
  // Of two frontiers the nearer lies 5 m from the drone's trail: seen. The
  // other is this robot's.
  const Eigen::Vector3d flown(12, 9, .4), left(2, 9, .4);
  CoverageSkeletonTestPeer::equalGainFrontiers(*rig.node, {flown, left}, start);
  EXPECT_FALSE(CoverageSkeletonTestPeer::target(*rig.node, route));
  CoverageSkeletonTestPeer::localExhausted(*rig.node, true);
  const auto target = CoverageSkeletonTestPeer::target(*rig.node, route);
  ASSERT_TRUE(target);
  EXPECT_NEAR((target->position - left).head<2>().norm(), 0, .5);
}

// The idle robots of fleet6-base-r1 (2026-11-14): in the last search that
// offered robot_1 of intent2-2r nothing, 97 frontiers were within 6 m of a
// trail, 13 looked at and 5 spent.
TEST_F(PlannerCoverageSkeleton, WithEveryFrontierWithinSixMetresOfATrailATargetIsStillOffered) {
  SkeletonRig rig;
  CoverageSkeletonTestPeer::sample(*rig.node, 0, 0, .1, .3);
  CoverageSkeletonTestPeer::refresh(*rig.node);
  CoverageSkeletonTestPeer::coverage(*rig.node);
  CoverageSkeletonTestPeer::robotId(*rig.node, 2);
  CoverageSkeletonTestPeer::at(*rig.node, 100);
  // This robot drove 10 m along x. Another drove on up y to (10, 30) and is
  // heading for (10, 36). Three frontiers lie 3 to 5.4 m from one of the two
  // trails, and one 3 m from where the other robot is.
  const Eigen::Vector3d start(10, 0, .3);
  const Eigen::Vector3d own_side(12, -5, .4), behind(5, 4, .4), their_side(13, 10, .4),
      theirs(10, 33, .4);
  CoverageSkeletonTestPeer::equalGainFrontiers(*rig.node, {own_side, behind, their_side, theirs},
                                               start);
  CoverageSkeletonTestPeer::visited(*rig.node, {{0, 0}, {2, 0}, {4, 0}, {6, 0}, {8, 0}, {10, 0}});
  std::vector<Eigen::Vector2d> trail;
  for (double y = 2; y <= 28; y += 2) trail.emplace_back(10, y);
  CoverageSkeletonTestPeer::peer(*rig.node, 1, 0, trail, {{10, 30}}, {{10, 36}});
  std::vector<geometry_msgs::msg::Point> route;
  // Its own first, the nearest by route, then the next from where the
  // robot then is; each is looked at on arrival and not offered again. The
  // other robot's last: with none of its own a robot never stands.
  for (const auto& expected : {own_side, behind, their_side, theirs}) {
    CoverageSkeletonTestPeer::localExhausted(*rig.node, true);
    const auto target = CoverageSkeletonTestPeer::target(*rig.node, route);
    ASSERT_TRUE(target) << expected.transpose();
    EXPECT_NEAR((target->position - expected).head<2>().norm(), 0, .5);
    CoverageSkeletonTestPeer::moveCurrent(*rig.node, target->position);
    EXPECT_FALSE(CoverageSkeletonTestPeer::target(*rig.node, route));
  }
  // None is left: each was looked at.
  CoverageSkeletonTestPeer::localExhausted(*rig.node, true);
  EXPECT_FALSE(CoverageSkeletonTestPeer::target(*rig.node, route));
  const auto refused = CoverageSkeletonTestPeer::refused(*rig.node);
  ASSERT_TRUE(refused);
  EXPECT_EQ(refused->looked, 4);
}

TEST_F(PlannerCoverageSkeleton, AFrontierInTheBandComesBeforeANearerOneOutsideIt) {
  SkeletonRig rig;
  CoverageSkeletonTestPeer::sample(*rig.node, 0, 0, .1, .3);
  CoverageSkeletonTestPeer::refresh(*rig.node);
  CoverageSkeletonTestPeer::coverage(*rig.node);
  // One frontier 8 m off the far end of the trail; nearer the robot, one 3 m
  // from the trail and one 17 m from it, past kFrontierReachM.
  const Eigen::Vector3d within(20, 8, .4), beside(3, 3, .4), beyond(0, 17, .4), start(0, 0, .3);
  CoverageSkeletonTestPeer::equalGainFrontiers(*rig.node, {within, beside, beyond}, start);
  std::vector<Eigen::Vector2d> trail;
  for (double x = 0; x <= 20; x += 2) trail.emplace_back(x, 0);
  CoverageSkeletonTestPeer::visited(*rig.node, trail);
  CoverageSkeletonTestPeer::at(*rig.node, 100);
  std::vector<geometry_msgs::msg::Point> route;
  // The one in the band first, farthest though it is; then the others,
  // nearest first, each from the start.
  for (const auto& expected : {within, beside, beyond}) {
    CoverageSkeletonTestPeer::moveCurrent(*rig.node, start);
    CoverageSkeletonTestPeer::localExhausted(*rig.node, true);
    const auto target = CoverageSkeletonTestPeer::target(*rig.node, route);
    ASSERT_TRUE(target) << expected.transpose();
    EXPECT_NEAR((target->position - expected).head<2>().norm(), 0, .5);
    if (expected == beyond) break;
    CoverageSkeletonTestPeer::moveCurrent(*rig.node, target->position);
    EXPECT_FALSE(CoverageSkeletonTestPeer::target(*rig.node, route));
  }
  // Stalled on the last leg to the far one, as long as that leg is (15 m
  // short of it, 17 m from the trail): given up for good.
  CoverageSkeletonTestPeer::moveCurrent(*rig.node, Eigen::Vector3d(0, 2, .3));
  CoverageSkeletonTestPeer::at(*rig.node, 112);
  EXPECT_FALSE(CoverageSkeletonTestPeer::target(*rig.node, route));
  CoverageSkeletonTestPeer::localExhausted(*rig.node, true);
  EXPECT_FALSE(CoverageSkeletonTestPeer::target(*rig.node, route));
}

// integ2, 2026-11-15: a robot that could not move took one target 26 times
// in 349 s, released each time for lack of progress and retaken at once.
TEST_F(PlannerCoverageSkeleton, ATargetStalledOnTheWayIsNotRetakenUntilTheRobotHasMoved) {
  SkeletonRig rig;
  CoverageSkeletonTestPeer::sample(*rig.node, 0, 0, .1, .3);
  CoverageSkeletonTestPeer::refresh(*rig.node);
  CoverageSkeletonTestPeer::coverage(*rig.node);
  // A frontier 10 m past the end of a 20 m trail; the robot is 24 m short of it.
  CoverageSkeletonTestPeer::equalGainFrontiers(*rig.node, {Eigen::Vector3d(30, 0, .4)},
      Eigen::Vector3d(6, 0, .3));
  std::vector<Eigen::Vector2d> trail;
  for (double x = 0; x <= 20; x += 2) trail.emplace_back(x, 0);
  CoverageSkeletonTestPeer::visited(*rig.node, trail);
  std::vector<geometry_msgs::msg::Point> route;
  CoverageSkeletonTestPeer::at(*rig.node, 100);
  const auto target = CoverageSkeletonTestPeer::target(*rig.node, route);
  ASSERT_TRUE(target);
  // No nearer for 10 s, on its own trail: released, not spent.
  CoverageSkeletonTestPeer::at(*rig.node, 110.5);
  EXPECT_FALSE(CoverageSkeletonTestPeer::target(*rig.node, route));
  // Not offered again while it stands where it stalled, nor 5 m from there.
  CoverageSkeletonTestPeer::localExhausted(*rig.node, true);
  EXPECT_FALSE(CoverageSkeletonTestPeer::target(*rig.node, route));
  CoverageSkeletonTestPeer::moveCurrent(*rig.node, Eigen::Vector3d(11, 0, .3));
  EXPECT_FALSE(CoverageSkeletonTestPeer::target(*rig.node, route));
  // Moved 6 m: still held back during the 90 s cooldown; offered again after 90 s.
  CoverageSkeletonTestPeer::moveCurrent(*rig.node, Eigen::Vector3d(12.5, 0, .3));
  EXPECT_FALSE(CoverageSkeletonTestPeer::target(*rig.node, route));
  CoverageSkeletonTestPeer::at(*rig.node, 201);
  const auto again = CoverageSkeletonTestPeer::target(*rig.node, route);
  ASSERT_TRUE(again);
  EXPECT_EQ(again->position, target->position);
}

TEST_F(PlannerCoverageSkeleton, WhereARobotNoNarrowerWasBlockedIsNoTarget) {
  SkeletonRig rig;
  atJunction(rig, 2);
  std::vector<geometry_msgs::msg::Point> route;
  const double width = CoverageSkeletonTestPeer::width(*rig.node);
  ASSERT_GT(width, 0.1);
  // Another ground robot was blocked at the nearer branch's frontier and
  // keeps away from it for 200 s more.
  const auto told = [&](double peer_width) {
    auto heard = CoverageSkeletonTestPeer::peer(*rig.node, 1, 0, {}, {{60, 60}});
    heard["sequence"] = heard["sequence"].get<std::uint64_t>() + 1000;
    heard["width"] = peer_width;
    heard["blocked"] = nlohmann::json::array({nlohmann::json::array({kUp.x(), kUp.y(), 200.0})});
    CoverageSkeletonTestPeer::hear(*rig.node, heard);
  };
  const auto taken = [&] {
    CoverageSkeletonTestPeer::localExhausted(*rig.node, true);
    const auto target = CoverageSkeletonTestPeer::target(*rig.node, route);
    EXPECT_TRUE(target);
    const Eigen::Vector3d at = target ? target->position : Eigen::Vector3d::Zero();
    // Let go again, unmarked: the frontiers are installed anew.
    CoverageSkeletonTestPeer::equalGainFrontiers(*rig.node, {}, Eigen::Vector3d(10, 0, .3));
    CoverageSkeletonTestPeer::target(*rig.node, route);
    CoverageSkeletonTestPeer::equalGainFrontiers(*rig.node, {kUp, kDown}, Eigen::Vector3d(10, 0, .3));
    return at;
  };
  // From a wider robot: nothing to this one, which takes the nearer branch.
  told(width + 0.05);
  EXPECT_NEAR((taken() - kUp).head<2>().norm(), 0, .5);
  // From one as wide, or narrower: this robot's own. The other branch.
  told(width);
  EXPECT_TRUE(CoverageSkeletonTestPeer::closed(*rig.node, kUp));
  EXPECT_NEAR((taken() - kDown).head<2>().norm(), 0, .5);
  told(width - 0.05);
  EXPECT_NEAR((taken() - kDown).head<2>().norm(), 0, .5);
  // It is handed to the local planner, with the seconds left.
  // The reporter's time over: the nearer branch again.
  CoverageSkeletonTestPeer::at(*rig.node, 301);
  EXPECT_FALSE(CoverageSkeletonTestPeer::closed(*rig.node, kUp));
  EXPECT_NEAR((taken() - kUp).head<2>().norm(), 0, .5);
  // Where a robot tipped is a no-go zone for every platform: no target.
  CoverageSkeletonTestPeer::noGo(*rig.node, {{kUp.x(), kUp.y() + 1}});
  EXPECT_TRUE(CoverageSkeletonTestPeer::closed(*rig.node, kUp));
  EXPECT_NEAR((taken() - kDown).head<2>().norm(), 0, .5);
}

TEST_F(PlannerCoverageSkeleton, ARobotSendsWhereItWasBlockedWithItsWidth) {
  SkeletonRig rig;
  atJunction(rig, 2);
  // Its local planner reports two spots, 250 s and 40 s left.
  geometry_msgs::msg::PoseArray spots;
  spots.header.frame_id = "world";
  for (const auto& spot : {Eigen::Vector3d(3, 1, 250), Eigen::Vector3d(7, -1, 40)}) {
    geometry_msgs::msg::Pose pose;
    pose.position.x = spot.x(); pose.position.y = spot.y(); pose.position.z = spot.z();
    spots.poses.push_back(pose);
  }
  CoverageSkeletonTestPeer::blocked(*rig.node, spots);
  EXPECT_TRUE(CoverageSkeletonTestPeer::closed(*rig.node, Eigen::Vector3d(3, 1.02, .3)));
  auto sent = CoverageSkeletonTestPeer::sent(rig.node);
  EXPECT_NEAR(sent.value("width", 0.0), CoverageSkeletonTestPeer::width(*rig.node), 0.006);
  EXPECT_EQ(sent.value("blocked", nlohmann::json()),
            nlohmann::json::parse("[[3.0,1.0,250.0],[7.0,-1.0,40.0]]"));
  // Once lapsed they are neither sent nor kept away from.
  CoverageSkeletonTestPeer::at(*rig.node, 141);
  sent = CoverageSkeletonTestPeer::sent(rig.node);
  EXPECT_EQ(sent.value("blocked", nlohmann::json()), nlohmann::json::parse("[[3.0,1.0,210.0]]"));
  CoverageSkeletonTestPeer::at(*rig.node, 351);
  EXPECT_FALSE(CoverageSkeletonTestPeer::sent(rig.node).contains("blocked"));
  EXPECT_FALSE(CoverageSkeletonTestPeer::closed(*rig.node, Eigen::Vector3d(3, 1.02, .3)));
}

// t3h3-r1 and -r2, 2026-11-15: each robot sent the sixteen ways on nearest
// to itself, the ones it was about to take. 30 of the two followers' 55
// targets lay where the leader was, 75 m of route away (median); 2 were
// reached, and the branches the leader had passed were never sent.
TEST_F(PlannerCoverageSkeleton, ARobotSendsTheWaysOnAnotherGroundRobotIsNearerTo) {
  SkeletonRig rig;
  atJunction(rig, 1);
  // The leader drove 50 m along x to (10, 0). Round it, nineteen ways on
  // 12 m off its trail, beyond its view, and a hole beside it; 40 m back, a
  // branch it passed.
  std::vector<Eigen::Vector2d> trail;
  for (double x = -40; x <= 10; x += 2) trail.emplace_back(x, 0);
  CoverageSkeletonTestPeer::visited(*rig.node, trail);
  const Eigen::Vector3d passed(-30, 12, .4);
  std::vector<Eigen::Vector3d> frontiers{passed, Eigen::Vector3d(9, 3, .4)};
  for (double x = -4; x <= 14; x += 1) frontiers.emplace_back(x, 12, .4);
  CoverageSkeletonTestPeer::equalGainFrontiers(*rig.node, frontiers, Eigen::Vector3d(10, 0, .3));
  // Alone, or with only a drone about, it sends none: no ground robot is
  // nearer to any of them.
  EXPECT_TRUE(CoverageSkeletonTestPeer::shared(*rig.node).empty());
  CoverageSkeletonTestPeer::peer(*rig.node, 5, 3, {}, {{-30, 2}});
  EXPECT_TRUE(CoverageSkeletonTestPeer::shared(*rig.node).empty());
  // A follower 48 m behind: the branch the leader passed, and none of the
  // ways on round the leader.
  CoverageSkeletonTestPeer::peer(*rig.node, 2, 0, {}, {{-38, 0}});
  auto shared = CoverageSkeletonTestPeer::shared(*rig.node);
  ASSERT_EQ(shared.size(), 1u);
  EXPECT_NEAR((shared[0] - passed).head<2>().norm(), 0, 1e-6);
  // They go out with the snapshot.
  EXPECT_TRUE(CoverageSkeletonTestPeer::sent(rig.node).contains("frontiers"));
  // The follower has come up to 6 m behind the leader: the ways on behind
  // the leader are sent too, those whose nearest trail point (x <= 6; the
  // one at x = 7 is as near to x = 6 as to 8, and joins at 6) is nearer to
  // the follower by route, the nearest to it first; never the hole beside
  // the trail, which is no way on.
  CoverageSkeletonTestPeer::peer(*rig.node, 2, 0, {}, {{4, 0}});
  shared = CoverageSkeletonTestPeer::shared(*rig.node);
  ASSERT_EQ(shared.size(), 13u);
  EXPECT_NEAR((shared[0].head<2>() - Eigen::Vector2d(4, 12)).norm(), 0, 1e-6);
  EXPECT_NEAR((shared[12] - passed).head<2>().norm(), 0, 1e-6);
  for (const auto& point : shared) {
    EXPECT_NEAR(point.y(), 12, 1e-6);
    EXPECT_LE(point.x(), 7);
  }
  // A third robot beside the ways on ahead makes every one another's: it
  // sends the sixteen nearest to the others, not the branch passed 40 m back.
  CoverageSkeletonTestPeer::peer(*rig.node, 3, 0, {}, {{14, 14}});
  shared = CoverageSkeletonTestPeer::shared(*rig.node);
  ASSERT_EQ(shared.size(), 16u);
  for (const auto& point : shared) EXPECT_GT((point - passed).norm(), 1);
}

// fleet6-integ14-r1 (2026-11-21): the ground robots drove 699 m of the 1220 m
// they drove again on their way to targets in floor already seen to
// frontiers another robot had shared from 6-10 m off a trail, inside that
// robot's view: robot_1 and robot_2 drove 104 m and 109 m to a stub 8.8 m off
// robot_4's trail with nothing unseen within 20 m of it.
TEST_F(PlannerCoverageSkeleton, ARobotSendsNoWayOnWithinTheViewRangeOfATrail) {
  SkeletonRig rig;
  atJunction(rig, 1);
  std::vector<Eigen::Vector2d> trail;
  for (double x = -40; x <= 10; x += 2) trail.emplace_back(x, 0);
  CoverageSkeletonTestPeer::visited(*rig.node, trail);
  // 40 m back it passed a stub 8 m off its trail, within its view, and a
  // branch 12 m off it, beyond.
  const Eigen::Vector3d stub(-30, 8, .4), branch(-30, -12, .4);
  CoverageSkeletonTestPeer::equalGainFrontiers(*rig.node, {stub, branch}, Eigen::Vector3d(10, 0, .3));
  // A follower 48 m behind is nearer to both: it is sent the branch only.
  CoverageSkeletonTestPeer::peer(*rig.node, 2, 0, {}, {{-38, 0}});
  const auto shared = CoverageSkeletonTestPeer::shared(*rig.node);
  ASSERT_EQ(shared.size(), 1u);
  EXPECT_NEAR((shared[0] - branch).head<2>().norm(), 0, 1e-6);
}

TEST_F(PlannerCoverageSkeleton, AFrontierSharedWithinTheViewRangeOfATrailIsSeen) {
  SkeletonRig rig;
  CoverageSkeletonTestPeer::sample(*rig.node, 0, 0, .1, .3);
  CoverageSkeletonTestPeer::refresh(*rig.node);
  CoverageSkeletonTestPeer::coverage(*rig.node);
  CoverageSkeletonTestPeer::robotId(*rig.node, 2);
  CoverageSkeletonTestPeer::at(*rig.node, 100);
  // Its own map holds no frontier. The leader drove on to (60, 0) and shares
  // a stub 8 m off its trail and, farther on, a branch 12 m off it.
  CoverageSkeletonTestPeer::equalGainFrontiers(*rig.node, {}, Eigen::Vector3d(0, 0, .3));
  CoverageSkeletonTestPeer::visited(*rig.node, {{0, 0}});
  std::vector<Eigen::Vector2d> trail;
  for (double x = 0; x <= 60; x += 2) trail.emplace_back(x, 0);
  auto leader = CoverageSkeletonTestPeer::peer(*rig.node, 1, 0, trail, {{60, 0}}, {{66, 0}});
  leader["sequence"] = leader["sequence"].get<std::uint64_t>() + 1000;
  leader["frontiers"] = nlohmann::json::parse("[[20.0,8.0,0.4],[50.0,12.0,0.4]]");
  CoverageSkeletonTestPeer::hear(*rig.node, leader);
  CoverageSkeletonTestPeer::localExhausted(*rig.node, false);
  CoverageSkeletonTestPeer::localStatus(*rig.node, "no certified local progress toward global target: no_gain");
  CoverageSkeletonTestPeer::ageNoGain(*rig.node, 1.1);
  std::vector<geometry_msgs::msg::Point> route;
  // The stub lies within the leader's view: seen. The branch is the way on,
  // though the stub is nearer.
  const auto target = CoverageSkeletonTestPeer::target(*rig.node, route);
  ASSERT_TRUE(target);
  EXPECT_NEAR((target->position - Eigen::Vector3d(50, 12, .4)).head<2>().norm(), 0, .5);
  // Held until a ground robot's trail comes within the view range of it: a
  // third robot's, 9 m from it.
  EXPECT_TRUE(CoverageSkeletonTestPeer::target(*rig.node, route));
  CoverageSkeletonTestPeer::peer(*rig.node, 3, 0, {{50, 1}, {50, 3}}, {{60, 60}});
  EXPECT_FALSE(CoverageSkeletonTestPeer::target(*rig.node, route));
}

TEST_F(PlannerCoverageSkeleton, AFollowerTakesTheWayOnAnotherRobotLeftOpen) {
  SkeletonRig rig;
  CoverageSkeletonTestPeer::sample(*rig.node, 0, 0, .1, .3);
  CoverageSkeletonTestPeer::refresh(*rig.node);
  CoverageSkeletonTestPeer::coverage(*rig.node);
  CoverageSkeletonTestPeer::robotId(*rig.node, 2);
  CoverageSkeletonTestPeer::at(*rig.node, 100);
  // The follower drove 10 m along x; its own map holds one frontier, a hole
  // 4.5 m from its trail. The leader drove on to (40, 0) and heads for (42, 6).
  const Eigen::Vector3d hole(12, -4, .4);
  CoverageSkeletonTestPeer::equalGainFrontiers(*rig.node, {hole}, Eigen::Vector3d(10, 0, .3));
  CoverageSkeletonTestPeer::visited(*rig.node, {{0, 0}, {2, 0}, {4, 0}, {6, 0}, {8, 0}, {10, 0}});
  std::vector<Eigen::Vector2d> trail;
  for (double x = 0; x <= 40; x += 2) trail.emplace_back(x, 0);
  auto leader = CoverageSkeletonTestPeer::peer(*rig.node, 1, 0, trail, {{40, 0}}, {{42, 6}});
  const auto says = [&](const char* frontiers) {
    leader["sequence"] = leader["sequence"].get<std::uint64_t>() + 1000;
    leader["frontiers"] = nlohmann::json::parse(frontiers);
    CoverageSkeletonTestPeer::hear(*rig.node, leader);
  };
  std::vector<geometry_msgs::msg::Point> route;
  CoverageSkeletonTestPeer::localExhausted(*rig.node, false);
  // Following the leader's trail with nothing shared: no target, and the
  // hole beside its own trail is none while it has a trail to follow.
  CoverageSkeletonTestPeer::localStatus(*rig.node, "following another robot's trail: no_gain");
  CoverageSkeletonTestPeer::ageNoGain(*rig.node, 1.1);
  EXPECT_FALSE(CoverageSkeletonTestPeer::target(*rig.node, route));
  // Seventeen frontiers are more than a robot sends: not read.
  std::string many = "[";
  for (int i = 0; i < 17; ++i) many += std::string(i ? "," : "") + "[20.0,9.0,0.4]";
  says((many + "]").c_str());
  EXPECT_FALSE(CoverageSkeletonTestPeer::target(*rig.node, route));
  // The leader left a branch open at (20, 12) and one where it is heading:
  // the follower takes the first, over the trails.
  says("[[20.0,12.0,0.4],[41.0,12.0,0.4]]");
  const auto target = CoverageSkeletonTestPeer::target(*rig.node, route);
  ASSERT_TRUE(target);
  EXPECT_NEAR((target->position - Eigen::Vector3d(20, 12, .4)).head<2>().norm(), 0, .5);
  ASSERT_GE(route.size(), 2u);
  EXPECT_NEAR(route[route.size() - 2].x, 20, 1e-6);
  EXPECT_NEAR(route[route.size() - 2].y, 0, 1e-6);
  // Held though its own map holds no frontier there; ended once a robot's
  // trail has come within the view range (10 m) of it.
  EXPECT_TRUE(CoverageSkeletonTestPeer::target(*rig.node, route));
  CoverageSkeletonTestPeer::peer(*rig.node, 3, 0, {{20, 2}, {20, 4}}, {{60, 60}});
  EXPECT_FALSE(CoverageSkeletonTestPeer::target(*rig.node, route));
  // Seen by a robot: not taken again, though that robot's trail is no
  // longer known here and the leader still shares it.
  CoverageSkeletonTestPeer::peer(*rig.node, 3, 0, {}, {{60, 60}});
  CoverageSkeletonTestPeer::localExhausted(*rig.node, true);
  EXPECT_FALSE(CoverageSkeletonTestPeer::target(*rig.node, route));
  // With nothing at all to gain in its window it takes the hole, as before.
  says("[]");
  CoverageSkeletonTestPeer::localStatus(*rig.node, "no certified local progress toward global target: no_gain");
  CoverageSkeletonTestPeer::ageNoGain(*rig.node, 1.1);
  const auto last = CoverageSkeletonTestPeer::target(*rig.node, route);
  ASSERT_TRUE(last);
  EXPECT_NEAR((last->position - hole).head<2>().norm(), 0, .5);
}

// t2h3-r2, 2026-11-15: a robot waiting its turn in the hangar was given its
// two frontiers, each given up after 10 s without a path, and stood there.
TEST_F(PlannerCoverageSkeleton, TheNoProgressClockStartsWhenTheRobotIsCommandedAPath) {
  SkeletonRig rig;
  CoverageSkeletonTestPeer::sample(*rig.node, 0, 0, .1, .3);
  CoverageSkeletonTestPeer::refresh(*rig.node);
  CoverageSkeletonTestPeer::coverage(*rig.node);
  CoverageSkeletonTestPeer::equalGainFrontiers(*rig.node, {Eigen::Vector3d(14, 0, 0)},
      Eigen::Vector3d(6, 0, .3));
  CoverageSkeletonTestPeer::visited(*rig.node, {{0, 0}, {2, 0}, {4, 0}, {6, 0}, {7.5, 0}});
  std::vector<geometry_msgs::msg::Point> route;
  CoverageSkeletonTestPeer::at(*rig.node, 100);
  ASSERT_TRUE(CoverageSkeletonTestPeer::targetUncommanded(*rig.node, route));
  // Half a minute with no path from the local planner: still held.
  for (const double t : {105, 111, 120, 130}) {
    CoverageSkeletonTestPeer::at(*rig.node, t);
    ASSERT_TRUE(CoverageSkeletonTestPeer::targetUncommanded(*rig.node, route)) << t;
  }
  // A path: from now on 10 s without progress end it.
  CoverageSkeletonTestPeer::localPath(*rig.node);
  CoverageSkeletonTestPeer::at(*rig.node, 139);
  EXPECT_TRUE(CoverageSkeletonTestPeer::targetUncommanded(*rig.node, route));
  CoverageSkeletonTestPeer::at(*rig.node, 141);
  EXPECT_FALSE(CoverageSkeletonTestPeer::targetUncommanded(*rig.node, route));
}

// fleet6-integ8-r1, 2026-11-20: robot_4 at its start slot (peers gone) and
// robot_1 in a SubT tube held a target their local planners never certified a
// path toward (start_uncertified) for 120 s at a time, and took it again at
// every Explore renewal: 1200 s and 370 s standing.
TEST_F(PlannerCoverageSkeleton, BlockedWithNoRobotNearStartsTheNoProgressClock) {
  SkeletonRig rig;
  CoverageSkeletonTestPeer::sample(*rig.node, 0, 0, .1, .3);
  CoverageSkeletonTestPeer::refresh(*rig.node);
  CoverageSkeletonTestPeer::coverage(*rig.node);
  CoverageSkeletonTestPeer::equalGainFrontiers(*rig.node, {Eigen::Vector3d(14, 0, 0)},
      Eigen::Vector3d(6, 0, .3));
  CoverageSkeletonTestPeer::visited(*rig.node, {{0, 0}, {2, 0}, {4, 0}, {6, 0}, {7.5, 0}});
  std::vector<geometry_msgs::msg::Point> route;
  const std::string blocked =
      "no certified local progress toward global target: start_uncertified";
  CoverageSkeletonTestPeer::at(*rig.node, 100);
  ASSERT_TRUE(CoverageSkeletonTestPeer::targetUncommanded(*rig.node, route));
  // A ground robot within 3 m: waiting behind it is not stalling (t2h3-r2).
  // Robot 2 (this one is robot 1), 2.2 m behind it at (4, 1): near, but
  // farther from the target (14, 0) than this robot, so ownership keeps the
  // target here.
  for (const double t : {101, 111, 120}) {
    CoverageSkeletonTestPeer::at(*rig.node, t);
    CoverageSkeletonTestPeer::peer(*rig.node, 2, 0, {{4, 0}}, {{4, 1}});
    CoverageSkeletonTestPeer::localStatus(*rig.node, blocked);
    ASSERT_TRUE(CoverageSkeletonTestPeer::targetUncommanded(*rig.node, route)) << t;
  }
  // It has left: blocked with nobody near, 10 s without progress end it.
  CoverageSkeletonTestPeer::peer(*rig.node, 2, 0, {{4, 0}}, {{40, 0}});
  for (const double t : {121, 129}) {
    CoverageSkeletonTestPeer::at(*rig.node, t);
    CoverageSkeletonTestPeer::localStatus(*rig.node, blocked);
    EXPECT_TRUE(CoverageSkeletonTestPeer::targetUncommanded(*rig.node, route)) << t;
  }
  CoverageSkeletonTestPeer::at(*rig.node, 131);
  CoverageSkeletonTestPeer::localStatus(*rig.node, blocked);
  EXPECT_FALSE(CoverageSkeletonTestPeer::targetUncommanded(*rig.node, route));
}

TEST_F(PlannerCoverageSkeleton, AHeldBackSharedFrontierLeavesTheOthersOnOffer) {
  SkeletonRig rig;
  CoverageSkeletonTestPeer::sample(*rig.node, 0, 0, .1, .3);
  CoverageSkeletonTestPeer::refresh(*rig.node);
  CoverageSkeletonTestPeer::coverage(*rig.node);
  CoverageSkeletonTestPeer::robotId(*rig.node, 2);
  CoverageSkeletonTestPeer::at(*rig.node, 100);
  // Its own map holds no frontier; the leader drove on to (60, 0) and left
  // two branches open, 12 m off its trail.
  CoverageSkeletonTestPeer::equalGainFrontiers(*rig.node, {}, Eigen::Vector3d(0, 0, .3));
  CoverageSkeletonTestPeer::visited(*rig.node, {{0, 0}});
  std::vector<Eigen::Vector2d> trail;
  for (double x = 0; x <= 60; x += 2) trail.emplace_back(x, 0);
  auto leader = CoverageSkeletonTestPeer::peer(*rig.node, 1, 0, trail, {{60, 0}}, {{66, 0}});
  leader["sequence"] = leader["sequence"].get<std::uint64_t>() + 1000;
  leader["frontiers"] = nlohmann::json::parse("[[20.0,12.0,0.4],[50.0,12.0,0.4]]");
  CoverageSkeletonTestPeer::hear(*rig.node, leader);
  CoverageSkeletonTestPeer::localExhausted(*rig.node, false);
  CoverageSkeletonTestPeer::localStatus(*rig.node, "no certified local progress toward global target: no_gain");
  CoverageSkeletonTestPeer::ageNoGain(*rig.node, 1.1);
  std::vector<geometry_msgs::msg::Point> route;
  const auto first = CoverageSkeletonTestPeer::target(*rig.node, route);
  ASSERT_TRUE(first);
  EXPECT_NEAR((first->position - Eigen::Vector3d(20, 12, .4)).head<2>().norm(), 0, .5);
  // No nearer for 10 s, 23 m short of it: released and held back. The
  // other branch is offered at once.
  CoverageSkeletonTestPeer::at(*rig.node, 110.5);
  const auto second = CoverageSkeletonTestPeer::target(*rig.node, route);
  ASSERT_TRUE(second);
  EXPECT_NEAR((second->position - Eigen::Vector3d(50, 12, .4)).head<2>().norm(), 0, .5);
}

// fleet6-integ3-r1 (2026-11-17): a Scout Mini's route home took the shorter
// way over a Bunker's trail through a passage it had never driven itself;
// 40 m in, every way on was refused for the terrain under its footprint.
// Its own trail, ground it had driven, led home the long way round.
TEST_F(PlannerCoverageSkeleton, TheRouteHomeGoesOverTheRobotsOwnTrailNotAShorterOneOfAnothers) {
  SkeletonRig rig;
  atJunction(rig, 2);
  // Its own way out: 12 m along x, 6 m up, 10 m back along y = 6.
  std::vector<Eigen::Vector2d> own;
  for (double x = 0; x <= 12; x += 2) own.emplace_back(x, 0);
  for (double y = 2; y <= 6; y += 2) own.emplace_back(12, y);
  for (double x = 10; x >= 2; x -= 2) own.emplace_back(x, 6);
  CoverageSkeletonTestPeer::visited(*rig.node, own);
  CoverageSkeletonTestPeer::moveCurrent(*rig.node, Eigen::Vector3d(2, 6, .3));
  // Another robot drove straight down from where it stands to its trail.
  CoverageSkeletonTestPeer::peer(*rig.node, 1, 0, {{2, 6}, {2, 4}, {2, 2}, {2, 0}}, {{2, 0}});
  const Eigen::Vector3d home(0, 0, .3);
  const auto shortcut = [](const std::vector<geometry_msgs::msg::Point>& route) {
    for (const auto& point : route)
      if (std::abs(point.x - 2) < 1e-6 && std::abs(point.y - 4) < 1e-6) return true;
    return false;
  };
  std::vector<geometry_msgs::msg::Point> route;
  ASSERT_TRUE(CoverageSkeletonTestPeer::trailRoute(*rig.node, home, route));
  EXPECT_FALSE(shortcut(route));
  bool corner = false;
  for (const auto& point : route) corner |= std::abs(point.x - 12) < 1e-6 && std::abs(point.y) < 1e-6;
  EXPECT_TRUE(corner);
  // A goal off its own trail still goes over every robot's.
  ASSERT_TRUE(CoverageSkeletonTestPeer::trailRoute(*rig.node, Eigen::Vector3d(2, 3, .3), route));
  EXPECT_TRUE(shortcut(route));
  // Its own trail closed by a no-go zone: home over the other robot's.
  CoverageSkeletonTestPeer::noGoZone(*rig.node, 12, 3);
  ASSERT_TRUE(CoverageSkeletonTestPeer::trailRoute(*rig.node, home, route));
  EXPECT_TRUE(shortcut(route));
}

TEST_F(PlannerCoverageSkeleton, SharedSpentFiltersDeadEndsAcrossPeers) {
  SkeletonRig rig;
  atJunction(rig, 2);
  auto peer = CoverageSkeletonTestPeer::peer(*rig.node, 1, 0, {{0, 0}}, {{0, 0}});
  peer["sequence"] = peer["sequence"].get<std::uint64_t>() + 1000;
  peer["spent"] = nlohmann::json::parse("[[10.0, 8.0]]");
  CoverageSkeletonTestPeer::hear(*rig.node, peer);
  std::vector<geometry_msgs::msg::Point> route;
  const auto target = CoverageSkeletonTestPeer::target(*rig.node, route);
  ASSERT_TRUE(target);
  EXPECT_NEAR((target->position - kDown).head<2>().norm(), 0, .5);
}

TEST_F(PlannerCoverageSkeleton, HeadingAwarePartitioningLetsFollowerTakePassedBranch) {
  SkeletonRig rig;
  CoverageSkeletonTestPeer::sample(*rig.node, 0, 0, .1, .3);
  CoverageSkeletonTestPeer::refresh(*rig.node);
  CoverageSkeletonTestPeer::coverage(*rig.node);
  CoverageSkeletonTestPeer::robotId(*rig.node, 2);
  CoverageSkeletonTestPeer::at(*rig.node, 100);
  const Eigen::Vector3d branch_a(20, 12, .4), branch_b(20, -14, .4);
  CoverageSkeletonTestPeer::equalGainFrontiers(*rig.node, {branch_a, branch_b},
                                               Eigen::Vector3d(0, 0, .3));
  CoverageSkeletonTestPeer::visited(*rig.node, {{0, 0}, {4, 0}, {8, 0}});
  // Peer 1 is nearer to branch_a (14 m vs 26 m) but heading away toward (60, 0),
  // so it does not claim branch_a and robot 2 takes the nearer branch_a.
  CoverageSkeletonTestPeer::peer(*rig.node, 1, 0, {{20, 0}}, {{22, 0}}, {{60, 0}});
  std::vector<geometry_msgs::msg::Point> route;
  CoverageSkeletonTestPeer::localExhausted(*rig.node, true);
  const auto target = CoverageSkeletonTestPeer::target(*rig.node, route);
  ASSERT_TRUE(target);
  EXPECT_NEAR((target->position - branch_a).head<2>().norm(), 0, .5);
}

TEST_F(PlannerCoverageSkeleton, DroneFrontiersIgnoredAndDifferentLevelTrailsDoNotSuppress) {
  SkeletonRig rig;
  atJunction(rig, 2);
  // A drone peer (robot_type 3) shares an aerial frontier and has a trail/spent
  // 5 m below (z = -5.0 vs frontier z = 0.0): ground robot must ignore the drone's
  // frontier AND must not suppress its own z = 0.0 frontier kUp = (10, 8, 0).
  auto drone = CoverageSkeletonTestPeer::peer(*rig.node, 6, 3, {{10, 8}}, {{10, 8}});
  drone["sequence"] = drone["sequence"].get<std::uint64_t>() + 1000;
  drone["trail_z"] = nlohmann::json::parse("[-5.0]");
  drone["spent"] = nlohmann::json::parse("[[10.0, 8.0, -5.0]]");
  drone["frontiers"] = nlohmann::json::parse("[[300.0, -50.0, -3.5]]");
  CoverageSkeletonTestPeer::hear(*rig.node, drone);
  std::vector<geometry_msgs::msg::Point> route;
  const auto target = CoverageSkeletonTestPeer::target(*rig.node, route);
  ASSERT_TRUE(target);
  // Should take its own nearer frontier kUp = (10, 8), not the drone's (300, -50)
  // and not suppressed by the z = -5.0 trail/spent spot.
  EXPECT_NEAR((target->position - kUp).head<2>().norm(), 0, .5);
}

TEST_F(PlannerCoverageSkeleton, DroneFlownTrailDemotesButDoesNotDropPeerGroundFrontiers) {
  SkeletonRig rig;
  CoverageSkeletonTestPeer::sample(*rig.node, 0, 0, .1, .3);
  CoverageSkeletonTestPeer::refresh(*rig.node);
  CoverageSkeletonTestPeer::coverage(*rig.node);
  CoverageSkeletonTestPeer::robotId(*rig.node, 2);
  CoverageSkeletonTestPeer::at(*rig.node, 100);
  CoverageSkeletonTestPeer::equalGainFrontiers(*rig.node, {}, Eigen::Vector3d(8, 0, .3));
  CoverageSkeletonTestPeer::visited(*rig.node, {{0, 0}, {4, 0}, {8, 0}});
  // Ground peer 1 shares two frontiers: near_flown at (20, 12, 0.4) and
  // untouched at (40, 12, 0.4). Drone peer 6 flew right over near_flown on the same level.
  auto peer1 = CoverageSkeletonTestPeer::peer(*rig.node, 1, 0,
      {{10, 0}, {20, 0}, {30, 0}, {40, 0}}, {{60, 0}});
  peer1["sequence"] = peer1["sequence"].get<std::uint64_t>() + 1000;
  peer1["frontiers"] = nlohmann::json::parse("[[20.0, 12.0, 0.4], [40.0, 12.0, 0.4]]");
  CoverageSkeletonTestPeer::hear(*rig.node, peer1);
  auto drone = CoverageSkeletonTestPeer::peer(*rig.node, 6, 3, {{20, 12}}, {{20, 12}});
  drone["sequence"] = drone["sequence"].get<std::uint64_t>() + 1000;
  drone["trail_z"] = nlohmann::json::parse("[1.5]");
  CoverageSkeletonTestPeer::hear(*rig.node, drone);
  std::vector<geometry_msgs::msg::Point> route;
  CoverageSkeletonTestPeer::localExhausted(*rig.node, true);
  // Untouched peer frontier is in-band and preferred over the nearer drone-flown one.
  const auto first = CoverageSkeletonTestPeer::target(*rig.node, route);
  ASSERT_TRUE(first);
  EXPECT_NEAR((first->position - Eigen::Vector3d(40, 12, .4)).head<2>().norm(), 0, .5);
  // When only the drone-flown peer frontier remains, it is still offered as fallback.
  peer1["sequence"] = peer1["sequence"].get<std::uint64_t>() + 1;
  peer1["frontiers"] = nlohmann::json::parse("[[20.0, 12.0, 0.4]]");
  CoverageSkeletonTestPeer::hear(*rig.node, peer1);
  CoverageSkeletonTestPeer::moveCurrent(*rig.node, first->position);
  EXPECT_FALSE(CoverageSkeletonTestPeer::target(*rig.node, route));
  CoverageSkeletonTestPeer::moveCurrent(*rig.node, Eigen::Vector3d(8, 0, .3));
  CoverageSkeletonTestPeer::localExhausted(*rig.node, true);
  const auto fallback = CoverageSkeletonTestPeer::target(*rig.node, route);
  ASSERT_TRUE(fallback);
  EXPECT_NEAR((fallback->position - Eigen::Vector3d(20, 12, .4)).head<2>().norm(), 0, .5);
}

TEST_F(PlannerCoverageSkeleton, GroundRobotOnLowerLevelTakesUpperLevelTrailFrontierAndPeerFrontier) {
  // 1. A robot at z = -4.8 with a z = 0.2 peer trail and an upper-level frontier
  //    (20, 8, 0.2) beside that trail takes (20, 8, 0.2) rather than refusing it as level.
  {
    SkeletonRig rig;
    CoverageSkeletonTestPeer::sample(*rig.node, 0, 0, .1, -4.8);
    CoverageSkeletonTestPeer::refresh(*rig.node);
    CoverageSkeletonTestPeer::coverage(*rig.node);
    CoverageSkeletonTestPeer::robotId(*rig.node, 2);
    CoverageSkeletonTestPeer::at(*rig.node, 100);
    const Eigen::Vector3d upper(20, 8, .2);
    CoverageSkeletonTestPeer::equalGainFrontiers(*rig.node, {upper}, Eigen::Vector3d(0, 0, -4.8));
    CoverageSkeletonTestPeer::visited(*rig.node, {{0, 0}});
    auto peer1 = CoverageSkeletonTestPeer::peer(*rig.node, 1, 0, {{10, 0}, {20, 0}}, {{60, 0}});
    peer1["sequence"] = peer1["sequence"].get<std::uint64_t>() + 1000;
    peer1["trail_z"] = nlohmann::json::parse("[0.2, 0.2]");
    CoverageSkeletonTestPeer::hear(*rig.node, peer1);
    std::vector<geometry_msgs::msg::Point> route;
    CoverageSkeletonTestPeer::localExhausted(*rig.node, true);
    const auto target = CoverageSkeletonTestPeer::target(*rig.node, route);
    ASSERT_TRUE(target);
    EXPECT_NEAR((target->position - upper).head<2>().norm(), 0, .5);
  }
  // 2. A robot at z = -4.8 takes a z = 0.2 peer frontier (40, 12, 0.2).
  {
    SkeletonRig rig;
    CoverageSkeletonTestPeer::sample(*rig.node, 0, 0, .1, -4.8);
    CoverageSkeletonTestPeer::refresh(*rig.node);
    CoverageSkeletonTestPeer::coverage(*rig.node);
    CoverageSkeletonTestPeer::robotId(*rig.node, 2);
    CoverageSkeletonTestPeer::at(*rig.node, 100);
    CoverageSkeletonTestPeer::equalGainFrontiers(*rig.node, {}, Eigen::Vector3d(0, 0, -4.8));
    CoverageSkeletonTestPeer::visited(*rig.node, {{0, 0}});
    auto peer1 = CoverageSkeletonTestPeer::peer(*rig.node, 1, 0, {{20, 0}, {40, 0}}, {{60, 0}});
    peer1["sequence"] = peer1["sequence"].get<std::uint64_t>() + 1000;
    peer1["trail_z"] = nlohmann::json::parse("[0.2, 0.2]");
    peer1["frontiers"] = nlohmann::json::parse("[[40.0, 12.0, 0.2]]");
    CoverageSkeletonTestPeer::hear(*rig.node, peer1);
    std::vector<geometry_msgs::msg::Point> route;
    CoverageSkeletonTestPeer::localExhausted(*rig.node, true);
    const auto target = CoverageSkeletonTestPeer::target(*rig.node, route);
    ASSERT_TRUE(target);
    EXPECT_NEAR((target->position - Eigen::Vector3d(40, 12, .2)).head<2>().norm(), 0, .5);
  }
  // 3. A robot at z = 0.3 with a 5 m deep pit frontier (2, 1.5, -4.8) and NO
  //    trail on z = -4.8 still refuses the pit frontier as level.
  {
    SkeletonRig rig;
    CoverageSkeletonTestPeer::sample(*rig.node, 0, 0, .1, .3);
    CoverageSkeletonTestPeer::refresh(*rig.node);
    CoverageSkeletonTestPeer::coverage(*rig.node);
    CoverageSkeletonTestPeer::robotId(*rig.node, 2);
    CoverageSkeletonTestPeer::at(*rig.node, 100);
    CoverageSkeletonTestPeer::equalGainFrontiers(
        *rig.node, {Eigen::Vector3d(2, 1.5, -4.8)}, Eigen::Vector3d(0, 0, .3));
    CoverageSkeletonTestPeer::visited(*rig.node, {{0, 0}, {2, 0}, {4, 0}});
    std::vector<geometry_msgs::msg::Point> route;
    CoverageSkeletonTestPeer::localExhausted(*rig.node, true);
    EXPECT_FALSE(CoverageSkeletonTestPeer::target(*rig.node, route));
    const auto refused = CoverageSkeletonTestPeer::refused(*rig.node);
    ASSERT_TRUE(refused);
    EXPECT_GE(refused->level, 1);
  }
}
}  // namespace mgg_ros
