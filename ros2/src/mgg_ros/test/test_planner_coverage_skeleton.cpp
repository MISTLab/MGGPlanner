// Reuse the native MOLA fixture without registering the large legacy suite.
#define MGG_DRONE_PLAN_REQUEST_FIXTURE_ONLY
#include "test_planner_node.cpp"

namespace mgg_ros {
struct CoverageSkeletonTestPeer {
  static void moveCurrent(PlannerNode& node, const Eigen::Vector3d& point) {
    node.current_state_.head<3>() = point;
  }
  static auto observed(const PlannerNode& node) { return node.coverage_evidence_; }
  static const auto& settled(const PlannerNode& node) { return node.coverage_settled_; }
  static auto cellOf(const PlannerNode& node, const Eigen::Vector3d& deployment) {
    return node.coverage_->id(deployment, mgg::CoverageLayer::kGround);
  }
  static void currentPose(PlannerNode& node, const Eigen::Vector3d& point) {
    node.current_state_.head<3>() = point;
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
  }
  static auto target(PlannerNode& node, std::vector<geometry_msgs::msg::Point>& route) {
    return node.selectCoverageTarget(route);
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
      cell.ground_frontiers.push_back({-1, point, Eigen::Vector3d(point.x(), point.y(), -.1)});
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
            rclcpp::Parameter("exploration_architecture", "v2"),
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
TEST_F(PlannerCoverageSkeleton, CoverageTargetIsCommittedAndBlockedWorkNeverCompletes) {
  SkeletonRig rig;
  CoverageSkeletonTestPeer::sample(*rig.node, 0, 0, .1);
  CoverageSkeletonTestPeer::sample(*rig.node, 4, 0, .2);
  CoverageSkeletonTestPeer::refresh(*rig.node);
  CoverageSkeletonTestPeer::coverage(*rig.node);
  std::vector<geometry_msgs::msg::Point> route;
  const auto first = CoverageSkeletonTestPeer::target(*rig.node, route);
  ASSERT_TRUE(first);
  ASSERT_FALSE(route.empty());
  const auto cell = CoverageSkeletonTestPeer::selectedCell(*rig.node);
  ASSERT_TRUE(cell);
  EXPECT_EQ(route.back().x, first->position.x());
  const auto again = CoverageSkeletonTestPeer::target(*rig.node, route);
  ASSERT_TRUE(again);
  EXPECT_EQ(first->id, again->id);
  EXPECT_EQ(first->position, again->position);
  EXPECT_EQ(*cell, *CoverageSkeletonTestPeer::selectedCell(*rig.node));
  CoverageSkeletonTestPeer::blockAll(*rig.node);
  EXPECT_FALSE(CoverageSkeletonTestPeer::target(*rig.node, route));
  EXPECT_TRUE(route.empty());
  EXPECT_FALSE(CoverageSkeletonTestPeer::complete(*rig.node));
  bool blocked = false;
  for (const auto& entry : CoverageSkeletonTestPeer::cells(*rig.node))
    blocked |= entry.second.state == mgg::CoverageState::kBlocked;
  EXPECT_TRUE(blocked);
}
TEST_F(PlannerCoverageSkeleton, GroundColumnSelectsFrontierOnReachableUpperFloor) {
  SkeletonRig rig(false, [](int, int) { return std::vector<int>{-1, 19}; });
  // Physical base is half the body height above the observed upper floor.
  CoverageSkeletonTestPeer::sample(*rig.node, 0, 0, .1, 4 + .15 / 2);
  CoverageSkeletonTestPeer::refresh(*rig.node);
  CoverageSkeletonTestPeer::coverage(*rig.node);
  std::vector<geometry_msgs::msg::Point> route;
  const auto target = CoverageSkeletonTestPeer::target(*rig.node, route);
  ASSERT_TRUE(target);
  EXPECT_GT(target->position.z(), 4);
  EXPECT_LT(target->position.z(), 4.8);
  ASSERT_FALSE(route.empty());
  // No edge is traversed from a self-portal; only the upper-floor target
  // remains. The recorded driving-height trail is tested independently.
  ASSERT_EQ(route.size(), 1u);
  EXPECT_NEAR(route.front().z, target->position.z(), 1e-12);
  EXPECT_FALSE(CoverageSkeletonTestPeer::complete(*rig.node));
}
TEST_F(PlannerCoverageSkeleton, GroundColumnAllowsObservedUnevenFloorApproach) {
  SkeletonRig rig(false, [](int x, int) { return std::vector<int>{x >= 5 ? 0 : -1}; });
  CoverageSkeletonTestPeer::sample(*rig.node, 1.5, 0, .1, .2 + .15 / 2);
  CoverageSkeletonTestPeer::refresh(*rig.node);
  CoverageSkeletonTestPeer::coverage(*rig.node);
  std::vector<geometry_msgs::msg::Point> route;
  const auto target = CoverageSkeletonTestPeer::target(*rig.node, route);
  ASSERT_TRUE(target);
  // Both observed floor levels are reachable advisory candidates. Ranking
  // may prefer the lower one; it must retain an actual frontier height.
  EXPECT_TRUE(std::abs(target->position.z() - .1) < 1e-12 ||
              std::abs(target->position.z() - .3) < 1e-12);
  EXPECT_FALSE(route.empty());
  EXPECT_FALSE(CoverageSkeletonTestPeer::complete(*rig.node));
}
TEST_F(PlannerCoverageSkeleton, GroundApproachAllowsRampRiseBeyondStepTolerance) {
  SkeletonRig rig(false, [](int, int) { return std::vector<int>{3}; });
  // This is advisory approach selection, not a claim of a traversable ramp:
  // the measured floor is .8m above the portal floor, across a ~1.27m leg.
  CoverageSkeletonTestPeer::sample(*rig.node, 0, 0, .1, .15 / 2);
  CoverageSkeletonTestPeer::refresh(*rig.node);
  CoverageSkeletonTestPeer::coverage(*rig.node);
  std::vector<geometry_msgs::msg::Point> route;
  const auto target = CoverageSkeletonTestPeer::target(*rig.node, route);
  ASSERT_TRUE(target);
  EXPECT_NEAR(target->position.z(), .9, 1e-12);
  EXPECT_FALSE(CoverageSkeletonTestPeer::complete(*rig.node));
}
TEST_F(PlannerCoverageSkeleton, GroundColumnWithNoCompatibleFloorStaysUnfinished) {
  SkeletonRig rig;
  CoverageSkeletonTestPeer::sample(*rig.node, 0, 0, .1, 20 + .15 / 2);
  CoverageSkeletonTestPeer::refresh(*rig.node);
  CoverageSkeletonTestPeer::coverage(*rig.node);
  std::vector<geometry_msgs::msg::Point> route;
  EXPECT_FALSE(CoverageSkeletonTestPeer::target(*rig.node, route));
  EXPECT_TRUE(route.empty());
  EXPECT_FALSE(CoverageSkeletonTestPeer::complete(*rig.node));
  for (const auto& entry : CoverageSkeletonTestPeer::cells(*rig.node)) {
    if (entry.first.layer == mgg::CoverageLayer::kGround && entry.second.has_frontiers) {
      EXPECT_NE(entry.second.state, mgg::CoverageState::kCovered);
      EXPECT_NE(entry.second.state, mgg::CoverageState::kUnreachable);
    }
  }
}

TEST_F(PlannerCoverageSkeleton, CoverageGuidanceSurvivesCompatibleLoadButNotAuthorityHandover) {
  SkeletonRig rig;
  CoverageSkeletonTestPeer::sample(*rig.node, 0, 0, .1);
  CoverageSkeletonTestPeer::refresh(*rig.node);
  CoverageSkeletonTestPeer::coverage(*rig.node);
  std::vector<geometry_msgs::msg::Point> route;
  ASSERT_TRUE(CoverageSkeletonTestPeer::target(*rig.node, route));
  auto next = rig.request;
  ++next.graph_revision;
  next.geometry_revision.front() = next.geometry_revision.front() == '0' ? '1' : '0';
  rig.map->requestSnapshot(next);
  ASSERT_FALSE(rig.map->coverageEvidence());
  EXPECT_TRUE(CoverageSkeletonTestPeer::target(*rig.node, route));
  EXPECT_FALSE(CoverageSkeletonTestPeer::complete(*rig.node));
  ++next.coverage_revision->solution_revision;
  rig.map->requestSnapshot(next);
  EXPECT_FALSE(CoverageSkeletonTestPeer::target(*rig.node, route));
  EXPECT_TRUE(route.empty());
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
TEST_F(PlannerCoverageSkeleton, ChangedFrontierRefreshesPointWithoutChangingCellCommitment) {
  SkeletonRig rig;
  CoverageSkeletonTestPeer::sample(*rig.node, 0, 0, .1);
  CoverageSkeletonTestPeer::refresh(*rig.node);
  CoverageSkeletonTestPeer::coverage(*rig.node);
  std::vector<geometry_msgs::msg::Point> route;
  const auto first = CoverageSkeletonTestPeer::target(*rig.node, route);
  ASSERT_TRUE(first);
  const auto cell = CoverageSkeletonTestPeer::selectedCell(*rig.node);
  ASSERT_TRUE(cell);
  const double x = std::floor(first->position.x() / .2) * .2;
  const double y = std::floor(first->position.y() / .2) * .2;
  MolaFloorProduct changed{-1, 14, -1, 4, {{x, x + .2, y, y + .2}}, {}, 1, 1};
  auto installed = changed.serve();
  auto request = changed.request();
  request.coverage_revision = rig.request.coverage_revision;
  installed->requestSnapshot(request);
  for (int i = 0; i < 400 && !installed->coverageEvidence(); ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  ASSERT_TRUE(installed->coverageEvidence());
  rig.map = installed.get();
  PlannerNodeTestPeer::useMolaMap(*rig.node, std::move(installed));
  rig.source->trajectory.revision = request.graph_revision + 1;
  CoverageSkeletonTestPeer::refresh(*rig.node);
  CoverageSkeletonTestPeer::coverage(*rig.node);
  const auto next = CoverageSkeletonTestPeer::target(*rig.node, route);
  ASSERT_TRUE(next);
  ASSERT_TRUE(CoverageSkeletonTestPeer::selectedCell(*rig.node));
  EXPECT_EQ(*CoverageSkeletonTestPeer::selectedCell(*rig.node), *cell);
  EXPECT_EQ(next->id, first->id);
  EXPECT_GT((next->position - first->position).norm(), .1);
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
TEST_F(PlannerCoverageSkeleton, GroundRanksApproachesFromCurrentPoseAfterPortalCapacityFills) {
  SkeletonRig rig;
  CoverageSkeletonTestPeer::sample(*rig.node, 0, 0, .1);
  CoverageSkeletonTestPeer::sample(*rig.node, .1, 0, .2);
  CoverageSkeletonTestPeer::refresh(*rig.node);
  CoverageSkeletonTestPeer::sample(*rig.node, 3.5, 0, .3);
  CoverageSkeletonTestPeer::refresh(*rig.node);
  CoverageSkeletonTestPeer::coverage(*rig.node);
  ASSERT_EQ(CoverageSkeletonTestPeer::skeleton(*rig.node).portals().size(), 2u);
  // The robot has driven beyond its two retained cell portals. Equal-gain
  // work .6m ahead must not lose to work 3.6m behind near the original portal.
  CoverageSkeletonTestPeer::equalGainFrontiers(*rig.node,
      {Eigen::Vector3d(-.1, 0, .1), Eigen::Vector3d(4.1, 0, .1)}, Eigen::Vector3d(3.5, 0, .1));
  std::vector<geometry_msgs::msg::Point> route;
  const auto target = CoverageSkeletonTestPeer::target(*rig.node, route);
  ASSERT_TRUE(target);
  EXPECT_NEAR(target->position.x(), 4.1, 1e-12);
  // A self-portal has no edge to retrace. Guidance must not first send the
  // local rolling grid back to the old pad when the target is outside it.
  ASSERT_EQ(route.size(), 1u);
  EXPECT_NEAR(route.back().x, 4.1, 1e-12);
}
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

TEST_F(PlannerCoverageSkeleton, ActualConstructorsEnableAttemptsForBothV2RobotTypes) {
  for (const auto* type : {"kGroundRobot", "kAerialRobot"}) {
    for (const auto* architecture : {"v2", "legacy"}) {
      SCOPED_TRACE(std::string(type) + "/" + architecture);
      auto node = makeNode("attempt_setup", "world", {
          rclcpp::Parameter("exploration_architecture", architecture),
          rclcpp::Parameter("RobotParams.type", type),
          rclcpp::Parameter("viewpoint_selector.handover_distance_m", 4.9),
          rclcpp::Parameter("viewpoint_selector.v_max_mps", 1.0),
          rclcpp::Parameter("viewpoint_selector.yaw_rate_max_rps", 1.0)});
      EXPECT_EQ(CoverageAttemptTestPeer::initialized(*node),
                std::string(architecture) == "v2");
    }
  }
}

TEST_F(PlannerCoverageSkeleton, TypedAttemptsOfferActualWorkAndFencePeerCorrection) {
  SkeletonRig bunker, scout, spot;
  for(auto* rig:{&bunker,&scout,&spot}) {
    CoverageSkeletonTestPeer::sample(*rig->node,0,0,.1);
    CoverageSkeletonTestPeer::sample(*rig->node,4,0,.2);
    CoverageSkeletonTestPeer::refresh(*rig->node);
  }
  CoverageAttemptTestPeer::configure(*bunker.node,1,0);
  CoverageAttemptTestPeer::configure(*scout.node,2,1);
  CoverageAttemptTestPeer::configure(*spot.node,3,2);
  using Json=nlohmann::json;
  std::map<int,Json> mesh, reports;
  auto probe=std::make_shared<rclcpp::Node>("coverage_attempt_wire_probe");
  auto sub=probe->create_subscription<std_msgs::msg::String>("coverage_attempts",
      rclcpp::QoS(10).reliable().transient_local(),[&](std_msgs::msg::String::ConstSharedPtr msg){
        auto value=Json::parse(msg->data); mesh[value.at("source_robot").get<int>()]=value;
      });
  auto operator_sub=probe->create_subscription<std_msgs::msg::String>("coverage_failures",
      rclcpp::QoS(10).reliable().transient_local(),[&](std_msgs::msg::String::ConstSharedPtr msg){
        auto value=Json::parse(msg->data); reports[value.at("source_robot").get<int>()]=value;
      });
  const auto receive=[&](const std::function<bool()>& condition){
    for(int i=0;i<200;++i) {
      rclcpp::spin_some(probe);
      if(condition()) return true;
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return false;
  };
  std::vector<geometry_msgs::msg::Point> route;
  ASSERT_TRUE(CoverageSkeletonTestPeer::target(*bunker.node,route));
  const auto cell=*CoverageSkeletonTestPeer::selectedCell(*bunker.node);
  ASSERT_TRUE(CoverageAttemptTestPeer::record(*bunker.node,cell,false,1));
  ASSERT_TRUE(receive([&]{return mesh.count(1); }));
  EXPECT_TRUE(mesh.at(1).at("offers").empty()); // Incomplete work cannot offer a completed failure.
  ASSERT_TRUE(CoverageAttemptTestPeer::record(*bunker.node,cell,true,2));
  ASSERT_TRUE(receive([&]{return mesh.at(1).at("offers").size()==1;}));
  const auto original_offer=mesh.at(1);
  EXPECT_TRUE(original_offer.at("cells").empty()); // Full operator list stays off mesh.
  const auto token=original_offer.at("offers").at(0).at("offer_id").get<std::string>();
  for(auto* rig:{&scout,&spot}) {
    CoverageAttemptTestPeer::receive(*rig->node,original_offer);
    ASSERT_EQ(CoverageAttemptTestPeer::offered(*rig->node),cell);
    ASSERT_TRUE(CoverageSkeletonTestPeer::target(*rig->node,route));
    EXPECT_EQ(CoverageSkeletonTestPeer::selectedCell(*rig->node),cell);
    EXPECT_EQ(CoverageAttemptTestPeer::offerId(*rig->node,cell),token);
    ASSERT_TRUE(CoverageAttemptTestPeer::record(*rig->node,cell,true,1,token));
  }
  ASSERT_TRUE(receive([&]{return mesh.count(2)&&mesh.count(3)&&
      mesh.at(2).at("results").size()==1&&mesh.at(3).at("results").size()==1;}));
  const auto scout_result=mesh.at(2), spot_result=mesh.at(3);
  CoverageAttemptTestPeer::receive(*bunker.node,scout_result);
  EXPECT_EQ(CoverageAttemptTestPeer::state(*bunker.node,cell),mgg::CoverageState::kBlocked);
  CoverageAttemptTestPeer::receive(*bunker.node,spot_result);
  EXPECT_EQ(CoverageAttemptTestPeer::state(*bunker.node,cell),mgg::CoverageState::kUnreachable);
  ASSERT_TRUE(receive([&]{return reports.count(1)&&!reports.at(1).at("cells").empty()&&
      reports.at(1).at("cells").at(0).at("state")=="unreachable";}));
  const auto operator_report=reports.at(1);
  EXPECT_EQ(operator_report.at("cells").at(0).at("failures").size(),3u);
  // Exchange current snapshots to convergence. Already-completed own
  // attempts answer later peer offers with their original provenance.
  const std::array<PlannerNode*,3> fleet{bunker.node.get(),scout.node.get(),spot.node.get()};
  for(int round=0;round<8;++round) {
    for(int source=1;source<=3;++source) {
      const auto snapshot=mesh.at(source);
      for(int receiver=1;receiver<=3;++receiver)
        if(source!=receiver) CoverageAttemptTestPeer::receive(*fleet[receiver-1],snapshot);
      for(int spin=0;spin<5;++spin) {
        rclcpp::spin_some(probe);
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
      }
    }
  }
  for(auto* node:fleet) {
    EXPECT_EQ(CoverageAttemptTestPeer::state(*node,cell),mgg::CoverageState::kUnreachable);
    const auto& own=CoverageAttemptTestPeer::cell(*node,cell);
    EXPECT_EQ(own.failures[0].attempt.attempt_sequence,2u);
    EXPECT_EQ(own.failures[1].attempt.attempt_sequence,1u);
    EXPECT_EQ(own.failures[2].attempt.attempt_sequence,1u);
  }
  for(int source=1;source<=3;++source) EXPECT_TRUE(mesh.at(source).at("offers").empty());
  auto corrected=mesh.at(2);
  corrected["sequence"]=corrected.at("sequence").get<std::uint64_t>()+1;
  corrected["geometry_revision"]="changed-peer-geometry";
  corrected["results"]=Json::array();
  CoverageAttemptTestPeer::receive(*bunker.node,corrected);
  EXPECT_EQ(CoverageAttemptTestPeer::state(*bunker.node,cell),mgg::CoverageState::kBlocked);
  EXPECT_FALSE(CoverageAttemptTestPeer::cell(*bunker.node,cell).failures[1].complete);
  CoverageAttemptTestPeer::receive(*bunker.node,scout_result); // Old sequence cannot restore evidence.
  EXPECT_FALSE(CoverageAttemptTestPeer::cell(*bunker.node,cell).failures[1].complete);
  EXPECT_FALSE(CoverageAttemptTestPeer::record(*bunker.node,cell,true,2)); // Duplicate local attempt.
  // A later offer cannot steal a committed attempt's return token. The
  // lower source number deliberately changes map iteration order.
  SkeletonRig in_flight;
  CoverageSkeletonTestPeer::sample(*in_flight.node,0,0,.1);
  CoverageSkeletonTestPeer::sample(*in_flight.node,4,0,.2);
  CoverageSkeletonTestPeer::refresh(*in_flight.node);
  CoverageAttemptTestPeer::configure(*in_flight.node,5,1);
  auto first=original_offer;
  first["source_robot"]=4;
  const auto first_token="4:"+std::to_string(first.at("boot").get<std::uint64_t>())+":1";
  first["offers"][0]["offer_id"]=first_token;
  for(const auto& field : {"source_robot","robot_type"}) {
    auto malformed=first; malformed[field]=first.at(field).get<double>();
    CoverageAttemptTestPeer::receive(*in_flight.node,malformed);
    EXPECT_FALSE(CoverageAttemptTestPeer::offered(*in_flight.node));
  }
  auto malformed=first;
  malformed["offers"][0]["cell"]["x"]=static_cast<double>(cell.x);
  CoverageAttemptTestPeer::receive(*in_flight.node,malformed);
  EXPECT_FALSE(CoverageAttemptTestPeer::offered(*in_flight.node));
  malformed=first; malformed["offers"][0]["eligible_types"]=6.0;
  CoverageAttemptTestPeer::receive(*in_flight.node,malformed);
  EXPECT_FALSE(CoverageAttemptTestPeer::offered(*in_flight.node));
  CoverageAttemptTestPeer::receive(*in_flight.node,first);
  ASSERT_TRUE(CoverageSkeletonTestPeer::target(*in_flight.node,route));
  EXPECT_EQ(CoverageAttemptTestPeer::offerId(*in_flight.node,cell),first_token);
  CoverageAttemptTestPeer::receive(*in_flight.node,original_offer);
  EXPECT_EQ(CoverageAttemptTestPeer::offered(*in_flight.node),cell);
  EXPECT_EQ(CoverageAttemptTestPeer::offerId(*in_flight.node,cell),first_token);
  auto changed_type=first;
  changed_type["sequence"]=first.at("sequence").get<std::uint64_t>()+1;
  changed_type["robot_type"]=2;
  changed_type["offers"]=Json::array();
  CoverageAttemptTestPeer::receive(*in_flight.node,changed_type);
  EXPECT_EQ(CoverageAttemptTestPeer::offerId(*in_flight.node,cell),first_token);
  // A real replacement boot retires the previous one; delayed old offers
  // cannot restore the in-flight binding after withdrawal.
  auto reboot=first;
  reboot["boot"]=first.at("boot").get<std::uint64_t>()+1;
  reboot["sequence"]=1;
  reboot["offers"]=Json::array();
  CoverageAttemptTestPeer::receive(*in_flight.node,reboot);
  EXPECT_TRUE(CoverageAttemptTestPeer::offerId(*in_flight.node,cell).empty());
  CoverageAttemptTestPeer::receive(*in_flight.node,first);
  EXPECT_TRUE(CoverageAttemptTestPeer::offerId(*in_flight.node,cell).empty());
  if(const char* path=std::getenv("P2_COVERAGE_ATTEMPT_WIRE")) {
    std::ofstream stream(path);
    stream << Json{{"offer",original_offer},{"scout_result",scout_result},
        {"spot_result",spot_result},{"operator",operator_report}}.dump(2);
  }
}
} // namespace mgg_ros

namespace mgg_ros {
TEST_F(PlannerCoverageSkeleton, LocalTerminalFailureRequiresMatchingCompletedGuidance) {
  for (bool completed : {false,true}) {
    SkeletonRig rig;
    CoverageSkeletonTestPeer::sample(*rig.node,0,0,.1);
    CoverageSkeletonTestPeer::sample(*rig.node,4,0,.2);
    CoverageSkeletonTestPeer::refresh(*rig.node);
    CoverageAttemptTestPeer::configure(*rig.node,1,0);
    auto status=CoverageAttemptTestPeer::status(*rig.node);
    ASSERT_TRUE(CoverageSkeletonTestPeer::selectedCell(*rig.node));
    const auto cell=*CoverageSkeletonTestPeer::selectedCell(*rig.node);
    auto stale=status; ++stale.guidance_sequence_id;
    CoverageAttemptTestPeer::localStatus(*rig.node,stale);
    EXPECT_FALSE(CoverageAttemptTestPeer::cell(*rig.node,cell).failures[0].blocked);
    stale=status; stale.session_id="old-session";
    CoverageAttemptTestPeer::localStatus(*rig.node,stale);
    EXPECT_FALSE(CoverageAttemptTestPeer::cell(*rig.node,cell).failures[0].blocked);
    status.checks_complete=completed;
    CoverageAttemptTestPeer::localStatus(*rig.node,status);
    EXPECT_TRUE(CoverageAttemptTestPeer::cell(*rig.node,cell).failures[0].blocked);
    EXPECT_EQ(CoverageAttemptTestPeer::cell(*rig.node,cell).failures[0].complete,completed);
    EXPECT_EQ(CoverageAttemptTestPeer::cell(*rig.node,cell).failures[0].attempt.planner_epoch,71u);
    EXPECT_EQ(CoverageAttemptTestPeer::state(*rig.node,cell),mgg::CoverageState::kBlocked);
  }
}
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
TEST_F(PlannerCoverageSkeleton, ReachedGroundRepresentativeSelectsFarObservedWork) {
  SkeletonRig rig;
  CoverageSkeletonTestPeer::sample(*rig.node, 0, 0, .1);
  CoverageSkeletonTestPeer::refresh(*rig.node);
  CoverageSkeletonTestPeer::coverage(*rig.node);
  std::vector<geometry_msgs::msg::Point> route;
  const auto first = CoverageSkeletonTestPeer::target(*rig.node, route);
  ASSERT_TRUE(first);
  const auto evidence = rig.map->coverageEvidence();
  ASSERT_TRUE(evidence);
  const auto cell = CoverageSkeletonTestPeer::selectedCell(*rig.node);
  ASSERT_TRUE(cell);
  const auto& observed = evidence->cells.at(*cell);
  ASSERT_TRUE(std::any_of(observed.ground_frontiers.begin(), observed.ground_frontiers.end(),
      [&](const auto& frontier) { return frontier.point == first->position; }));
  EXPECT_GT(observed.frontier_voxels, 0u);
  // Same producer evidence remains current. Physical arrival changes only pose;
  // it does not turn a whole frontier-bearing coverage cell into covered work.
  Eigen::Vector3d arrived(first->position.x(), first->position.y(), 0);
  CoverageSkeletonTestPeer::currentPose(*rig.node, arrived);
  const auto next = CoverageSkeletonTestPeer::target(*rig.node, route);
  ASSERT_TRUE(next);
  EXPECT_GT((next->position - arrived).head<2>().norm(), .3);
  EXPECT_EQ(rig.map->coverageEvidence(), evidence);
  EXPECT_FALSE(CoverageSkeletonTestPeer::complete(*rig.node));
}

TEST_F(PlannerCoverageSkeleton, GroundCellTheRobotStandsInThatDoesNotChangeIsNotOfferedAgain) {
  SkeletonRig rig;
  auto* clock = rig.node->get_clock()->get_clock_handle();
  const auto initial_time = rig.node->now().nanoseconds();
  ASSERT_EQ(rcl_enable_ros_time_override(clock), RCL_RET_OK);
  ASSERT_EQ(rcl_set_ros_time_override(clock, initial_time), RCL_RET_OK);
  CoverageSkeletonTestPeer::sample(*rig.node, 0, 0, .1);
  CoverageSkeletonTestPeer::refresh(*rig.node);
  CoverageSkeletonTestPeer::coverage(*rig.node);
  const auto evidence = rig.map->coverageEvidence();
  ASSERT_TRUE(evidence);
  const Eigen::Vector3d robot(0, 0, 0);
  CoverageSkeletonTestPeer::currentPose(*rig.node, robot);
  const auto own = CoverageSkeletonTestPeer::cellOf(*rig.node, robot);
  ASSERT_TRUE(own);
  std::vector<geometry_msgs::msg::Point> route;
  ASSERT_TRUE(CoverageSkeletonTestPeer::target(*rig.node, route));
  // Nineteen seconds in an unchanged cell settle nothing.
  for (int second = 1; second <= 19; ++second) {
    ASSERT_EQ(rcl_set_ros_time_override(clock, initial_time + second * 1000000000LL), RCL_RET_OK);
    CoverageSkeletonTestPeer::target(*rig.node, route);
  }
  EXPECT_TRUE(CoverageSkeletonTestPeer::settled(*rig.node).empty());
  for (int second = 20; second <= 22; ++second) {
    ASSERT_EQ(rcl_set_ros_time_override(clock, initial_time + second * 1000000000LL), RCL_RET_OK);
    CoverageSkeletonTestPeer::target(*rig.node, route);
  }
  const auto& settled = CoverageSkeletonTestPeer::settled(*rig.node);
  ASSERT_FALSE(settled.empty());
  for (const auto& entry : evidence->cells) {
    if (entry.first.layer != mgg::CoverageLayer::kGround || !entry.second.frontier_voxels) continue;
    // The robot's own cell, and no cell it has not entered.
    EXPECT_EQ(settled.count(entry.first) != 0, entry.first == *own);
    if (settled.count(entry.first)) {
      EXPECT_EQ(settled.at(entry.first).observed_voxels, entry.second.observed_voxels);
      EXPECT_FALSE(std::isfinite(settled.at(entry.first).until_s));
    }
  }
  const auto next = CoverageSkeletonTestPeer::target(*rig.node, route);
  if (next) {
    const auto cell = CoverageSkeletonTestPeer::selectedCell(*rig.node);
    ASSERT_TRUE(cell);
    EXPECT_EQ(settled.count(*cell), 0u);
  }
  // Still unfinished work in the ledger: never a completion.
  EXPECT_EQ(rig.map->coverageEvidence(), evidence);
  EXPECT_FALSE(CoverageSkeletonTestPeer::complete(*rig.node));
}

TEST_F(PlannerCoverageSkeleton, AllGroundRepresentativesNearRemainUnfinishedAndCanReenter) {
  SkeletonRig rig(false, {}, false, {0, .2, 0, .2});
  auto* clock = rig.node->get_clock()->get_clock_handle();
  const auto initial_time = rig.node->now().nanoseconds();
  ASSERT_EQ(rcl_enable_ros_time_override(clock), RCL_RET_OK);
  ASSERT_EQ(rcl_set_ros_time_override(clock, initial_time), RCL_RET_OK);
  CoverageSkeletonTestPeer::sample(*rig.node, .1, .1, .1);
  CoverageSkeletonTestPeer::refresh(*rig.node);
  CoverageSkeletonTestPeer::coverage(*rig.node);
  CoverageSkeletonTestPeer::currentPose(*rig.node, Eigen::Vector3d(.1, .1, 0));
  const auto evidence = rig.map->coverageEvidence();
  ASSERT_TRUE(evidence);
  unsigned frontier_cells = 0;
  for (const auto& entry : evidence->cells) {
    if (entry.first.layer != mgg::CoverageLayer::kGround) continue;
    ++frontier_cells;
    ASSERT_GT(entry.second.frontier_voxels, 0u);
    for (const auto& representative : entry.second.ground_frontiers)
      ASSERT_LT((representative.point - Eigen::Vector3d(.1, .1, 0)).head<2>().norm(), .3);
  }
  ASSERT_EQ(frontier_cells, 1u);
  std::vector<geometry_msgs::msg::Point> route;
  EXPECT_FALSE(CoverageSkeletonTestPeer::target(*rig.node, route));
  EXPECT_TRUE(route.empty());
  EXPECT_FALSE(CoverageSkeletonTestPeer::complete(*rig.node));
  for (const auto& entry : CoverageSkeletonTestPeer::cells(*rig.node)) {
    if (entry.first.layer != mgg::CoverageLayer::kGround) continue;
    EXPECT_TRUE(entry.second.work_complete);
    EXPECT_TRUE(entry.second.has_frontiers);
    EXPECT_NE(entry.second.state, mgg::CoverageState::kCovered);
    EXPECT_NE(entry.second.state, mgg::CoverageState::kUnreachable);
  }
  // No visited-point cache or permanent omission: current geometric eligibility
  // changes as the robot leaves, without a new map or coverage revision.
  CoverageSkeletonTestPeer::currentPose(*rig.node, Eigen::Vector3d(1, .1, 0));
  // Empty-to-nonempty tours obey the normal recomputation cadence. Advance
  // ROS time, not map/evidence state, instead of sleeping or resetting the tour.
  ASSERT_EQ(rcl_set_ros_time_override(clock, initial_time + 10000000000LL), RCL_RET_OK);
  const auto next = CoverageSkeletonTestPeer::target(*rig.node, route);
  ASSERT_TRUE(next);
  EXPECT_NEAR(next->position.x(), .1, 1e-12);
  EXPECT_NEAR(next->position.y(), .1, 1e-12);
  EXPECT_EQ(rig.map->coverageEvidence(), evidence);
  EXPECT_FALSE(CoverageSkeletonTestPeer::complete(*rig.node));
}

}  // namespace mgg_ros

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

namespace mgg_ros {
TEST_F(PlannerCoverageSkeleton, EligibleGroundPointSurvivesOtherFrontierChangeAndMotion) {
  const auto layers = [](int x, int) { return std::vector<int>{x < 1 ? -1 : 0}; };
  SkeletonRig rig(false, layers);
  CoverageSkeletonTestPeer::sample(*rig.node, .1, 3.8, .1, .075);
  CoverageSkeletonTestPeer::moveCurrent(*rig.node, Eigen::Vector3d(.1, 3.8, .1));
  CoverageSkeletonTestPeer::refresh(*rig.node);
  CoverageSkeletonTestPeer::coverage(*rig.node);
  std::vector<geometry_msgs::msg::Point> route;
  const auto first = CoverageSkeletonTestPeer::target(*rig.node, route);
  ASSERT_TRUE(first);
  const auto cell = CoverageSkeletonTestPeer::selectedCell(*rig.node);
  ASSERT_TRUE(cell);
  const auto prior = CoverageSkeletonTestPeer::observed(*rig.node);
  const auto& representatives = prior->cells.at(*cell).ground_frontiers;
  ASSERT_GE(representatives.size(), 2u);
  const auto alternative = std::find_if(representatives.begin(), representatives.end(),
      [&](const auto& representative) { return representative.point != first->position; });
  ASSERT_NE(alternative, representatives.end());
  // Retention is only promised while the old point is still progressing.
  // The former fixture stood at a representative only .2m from the old one,
  // already inside the controller's .3m arrival radius.
  ASSERT_LT((alternative->point - first->position).head<2>().norm(), .3);
  const Eigen::Vector3d moved = alternative->point + Eigen::Vector3d(.5, 0, 0);
  ASSERT_GT((moved - first->position).head<2>().norm(), .3);
  ASSERT_LT((moved - alternative->point).norm(), (moved - first->position).norm());
  CoverageSkeletonTestPeer::moveCurrent(*rig.node, moved);

  // A new unknown observation changes current frontier evidence elsewhere;
  // the selected old representative must remain explicitly present.
  MolaFloorProduct changed(-1, 14, -1, 4, {},
      {{int(cell->x) * 20 + 5, int(cell->y) * 20 + 17, 1}}, 1, 1, false, layers);
  auto installed = changed.serve();
  auto request = changed.request();
  request.coverage_revision = rig.request.coverage_revision;
  installed->requestSnapshot(request);
  for (int i = 0; i < 400 && !installed->coverageEvidence(); ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  ASSERT_TRUE(installed->coverageEvidence());
  rig.map = installed.get();
  PlannerNodeTestPeer::useMolaMap(*rig.node, std::move(installed));
  rig.source->trajectory.revision = request.graph_revision + 1;
  CoverageSkeletonTestPeer::refresh(*rig.node);
  CoverageSkeletonTestPeer::coverage(*rig.node);
  const auto next_evidence = CoverageSkeletonTestPeer::observed(*rig.node);
  const auto& next_cell = next_evidence->cells.at(*cell);
  ASSERT_NE(next_cell.evidence_hash, prior->cells.at(*cell).evidence_hash);
  ASSERT_TRUE(std::any_of(next_cell.ground_frontiers.begin(), next_cell.ground_frontiers.end(),
      [&](const auto& representative) { return representative.point == first->position; }));
  CoverageSkeletonTestPeer::moveCurrent(*rig.node, moved);
  const auto next = CoverageSkeletonTestPeer::target(*rig.node, route);
  ASSERT_TRUE(next);
  EXPECT_EQ(*CoverageSkeletonTestPeer::selectedCell(*rig.node), *cell);
  EXPECT_EQ(next->position, first->position);
}
}  // namespace mgg_ros

namespace mgg_ros {
TEST_F(PlannerCoverageSkeleton, GroundArrivalUsesConfiguredInclusivePlanarBoundary) {
  for (const double radius : {.5, 1.0}) {
    for (const double outside : {0.0, .01}) {
      SkeletonRig rig(false, {}, false, {0, .2, 0, .2}, radius);
      CoverageSkeletonTestPeer::sample(*rig.node, .1, .1, .1);
      CoverageSkeletonTestPeer::refresh(*rig.node);
      CoverageSkeletonTestPeer::coverage(*rig.node);
      // The sole producer representative is (.1,.1); radius is binary exact.
      CoverageSkeletonTestPeer::currentPose(*rig.node,
          Eigen::Vector3d(.1 + radius + outside, .1, 0));
      std::vector<geometry_msgs::msg::Point> route;
      const auto target = CoverageSkeletonTestPeer::target(*rig.node, route);
      EXPECT_EQ(bool(target), outside > 0) << "radius=" << radius;
      EXPECT_FALSE(CoverageSkeletonTestPeer::complete(*rig.node));
    }
  }
}
TEST_F(PlannerCoverageSkeleton, GroundArrivalUsesNavigationXYWithRotatedTranslatedDeployment) {
  SkeletonRig rig(false, {}, false, {0, .2, 0, .2});
  rig.request.deployment_from_component.linear() =
      Eigen::AngleAxisd(M_PI / 2, Eigen::Vector3d::UnitZ()).toRotationMatrix();
  rig.request.deployment_from_component.translation() = Eigen::Vector3d(8, 12, 0);
  rig.map->requestSnapshot(rig.request);
  for (int i = 0; i < 400 && !rig.map->coverageEvidence(); ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  ASSERT_TRUE(rig.map->coverageEvidence());
  CoverageSkeletonTestPeer::sample(*rig.node, .1, .1, .1);
  CoverageSkeletonTestPeer::refresh(*rig.node);
  CoverageSkeletonTestPeer::coverage(*rig.node);
  CoverageSkeletonTestPeer::currentPose(*rig.node, Eigen::Vector3d(.1, .1, 0));
  const auto evidence = rig.map->coverageEvidence();
  bool saw_frontier = false;
  for (const auto& entry : evidence->cells) {
    if (entry.first.layer != mgg::CoverageLayer::kGround) continue;
    for (const auto& frontier : entry.second.ground_frontiers) {
      saw_frontier = true;
      EXPECT_GT((frontier.point - Eigen::Vector3d(.1, .1, 0)).head<2>().norm(), 5);
      const auto navigation = rig.request.deployment_from_component.inverse() * frontier.point;
      EXPECT_NEAR(navigation.x(), .1, 1e-12);
      EXPECT_NEAR(navigation.y(), .1, 1e-12);
    }
  }
  ASSERT_TRUE(saw_frontier);
  std::vector<geometry_msgs::msg::Point> route;
  EXPECT_FALSE(CoverageSkeletonTestPeer::target(*rig.node, route));
  EXPECT_TRUE(route.empty());
  EXPECT_FALSE(CoverageSkeletonTestPeer::complete(*rig.node));
}
}  // namespace mgg_ros
