#define MGG_DRONE_PLAN_REQUEST_FIXTURE_ONLY
#include "test_planner_node.cpp"
#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <nlohmann/json.hpp>
#include <sstream>

namespace mgg_ros {
class AerialHomeTrajectorySource : public KeyframeTrajectorySource {
 public:
  KeyframeTrajectory value;
  bool read(KeyframeTrajectory& out, std::string&) override { out=value; return true; }
};
struct DroneCoverageTestPeer {
  static void cancelBeforeAdmission(PlannerNode& node) { node.cancelPlanning(); node.cancelExplorationPlanning(); }
  static auto selectedCell(const PlannerNode& node) { return node.coverage_target_cell_; }
  static bool planUsedConfiguration(const PlannerNode& node) {
    return node.planner_config_state_.last_plan_generation == node.planner_config_state_.generation;
  }
  static void attempt(PlannerNode& node, const nlohmann::json& event) {
    auto message=std::make_shared<std_msgs::msg::String>(); message->data=event.dump();
    node.onCoverageDroneAttempt(message);
  }
  static void peerState(PlannerNode& node, const nlohmann::json& snapshot) {
    auto message=std::make_shared<std_msgs::msg::String>(); message->data=snapshot.dump();
    node.onCoveragePeerState(message);
  }
  static auto service(PlannerNode& node) {
    auto request=std::make_shared<mgg_msgs::srv::PlannerSrv::Request>();
    request->session_id="reactivated"; request->request_id="actual-service";
    auto response=std::make_shared<mgg_msgs::srv::PlannerSrv::Response>();
    node.onPlanRequest(request,response);
    return response;
  }

  static void claimExceptX(PlannerNode& node, int x) {
    for (const auto& [id, cell] : node.coverage_->cells())
      if (id.layer == mgg::CoverageLayer::kAerial && id.x != x)
        node.coverage_->setClaim(id, 2, cell.claim_version + 1);
  }

  static void claimAerialLayer(PlannerNode& node, int z, int owner) {
    for (const auto& [id, cell] : node.coverage_->cells())
      if (id.layer == mgg::CoverageLayer::kAerial && id.z == z)
        node.coverage_->setClaim(id, owner, cell.claim_version + 1);
  }
  static auto viewpoints(PlannerNode& node) { return node.selector_driver_->validatedViewpoints(); }
  static void exploreGuidance(PlannerNode& node, const std::string& session) {
    mgg_msgs::srv::SetLocalPlannerMode::Request mode;
    mode.session_id = session;
    mode.request_id = "explore";
    mode.mode = mode.EXPLORE;
    ASSERT_TRUE(node.guidance_.setMode(mode));
    node.guidanceTick();
  }
  static void objectiveGuidance(PlannerNode& node, const std::string& session,
                                const Eigen::Vector3d& goal) {
    mgg_msgs::srv::SetLocalPlannerMode::Request mode;
    mode.session_id = session;
    mode.request_id = "home";
    mode.mode = mode.FOLLOW_ROUTE;
    mode.frame_id = node.world_frame_;
    mode.goal.x = goal.x(); mode.goal.y = goal.y(); mode.goal.z = goal.z();
    ASSERT_TRUE(node.guidance_.setMode(mode));
    node.guidanceTick();
  }
  /// The keyframe solution moves on while the map product stays as it was
  /// (the mapping service stopped building it): no skeleton placement.
  static bool solutionMovesPastTheMapProduct(PlannerNode& node) {
    auto& source = static_cast<AerialHomeTrajectorySource&>(*node.keyframe_source_);
    ++(*source.value.solution_identity)[0];
    node.coverage_skeleton_read_at_.reset();
    node.refreshCoverageSkeleton();
    return !node.coverageSkeletonReady();
  }
  static bool admitted(PlannerNode& node, const mgg::StateVec& endpoint) {
    return node.selector_driver_->explorationEndpointAdmissible(endpoint, node.now());
  }

  static auto selectedRoute(PlannerNode& node, std::vector<geometry_msgs::msg::Point>& route) {
    return node.selectCoverageTarget(route);
  }
  static const auto& skeleton(const PlannerNode& node) { return *node.coverage_skeleton_; }
  static auto home(const PlannerNode& node) { return node.coverageSkeletonHomeRoute(); }
  static auto certify(PlannerNode& node, const std::vector<mgg::StateVec>& route) {
    return node.selector_driver_->certifiedGuidance(route, node.robot_params_, node.now());
  }

  static std::optional<mgg::CoverageCellId> choose(PlannerNode& node) {
    std::vector<geometry_msgs::msg::Point> route;
    if (!node.selectCoverageTarget(route)) return std::nullopt;
    return node.coverage_target_cell_;
  }
  static const mgg::CoverageCell* cell(const PlannerNode& node, const mgg::CoverageCellId& id) {
    return node.coverage_->find(id);
  }
  static bool committed(const PlannerNode& node) { return node.coverage_target_cell_.has_value(); }
  /// Open viewpoints the drone left behind (deployment frame).
  static void passed(PlannerNode& node, const std::vector<Eigen::Vector3d>& views) {
    const auto never = [](const Eigen::Vector3d&) { return false; };
    node.drone_passed_.update(views, never, never);
  }
  /// Trail points of the drone's own, older than its last 4 m.
  static void visited(PlannerNode& node, const std::vector<Eigen::Vector2d>& points) {
    node.coverage_visited_.insert(node.coverage_visited_.begin(), points.begin(), points.end());
    for (int i = 0; i < 2; ++i) node.coverage_visited_.push_back(node.current_state_.head<2>());
  }
  static void visited3D(PlannerNode& node, const std::vector<Eigen::Vector3d>& points) {
    node.coverage_visited_.clear();
    node.coverage_visited_z_.clear();
    for (const auto& p : points) {
      node.coverage_visited_.push_back(p.head<2>());
      node.coverage_visited_z_.push_back(p.z());
    }
  }
  static auto droneTrail3D(const PlannerNode& node) { return node.droneTrail3D(); }
  static bool homeTrail(PlannerNode& node, const mgg::MolaSnapshotRequest& request,
                        const std::vector<Eigen::Vector3d>& points, bool incremental = false) {
    node.robot_params_.coverage_type=3;
    node.refreshCoverage();
    auto source=std::make_unique<AerialHomeTrajectorySource>();
    source->value.component_id=request.component_id;
    source->value.epoch=request.epoch;
    source->value.revision=request.graph_revision;
    const auto& revision=*request.coverage_revision;
    source->value.solution_identity=std::array<std::uint64_t,3>{
        revision.solution_revision,revision.solution_optimizer,revision.solution_origin};
    source->value.identities={{"aerial-home",0}};
    source->value.poses={Eigen::Isometry3d::Identity()};
    source->value.poses.front().translation()=points.front();
    node.keyframe_source_=std::move(source);
    {
      std::lock_guard<std::mutex> lock(node.coverage_odometry_mutex_);
      node.coverage_odometry_.clear();
      node.coverage_odometry_stamp_=-1;
      node.coverage_odometry_gap_=false;
    }
    const auto first_stamp=node.now().nanoseconds()-static_cast<std::int64_t>(points.size()*100000000);
    for(std::size_t i=0;i<points.size();++i){
      auto sample=std::make_shared<nav_msgs::msg::Odometry>();
      sample->header.frame_id=node.world_frame_;
      sample->header.stamp=rclcpp::Time(first_stamp+static_cast<std::int64_t>((i+1)*100000000));
      sample->pose.pose.position.x=points[i].x();
      sample->pose.pose.position.y=points[i].y();
      sample->pose.pose.position.z=points[i].z();
      sample->pose.pose.orientation.w=1;
      node.recordCoverageOdometry(sample);
      if (incremental) {
        node.coverage_skeleton_read_at_.reset();
        node.refreshCoverageSkeleton();
      }
    }
    node.coverage_skeleton_read_at_.reset();
    node.refreshCoverageSkeleton();
    return node.coverageSkeletonReady() &&
        node.coverageSkeletonHomeRoute().status==mgg::CoverageRouteStatus::kReached;
  }

  static bool coverageComplete(PlannerNode& node) {
    node.robot_params_.coverage_type = 3;
    node.refreshCoverage();
    return node.coverageComplete();
  }
  static void unavailableCoverage(PlannerNode& node) {
    node.coverage_ = std::make_unique<mgg::CoverageGrid>(mgg::CoverageRevision{"deployment:test"});
  }
};
namespace {
const std::string kFrame = "world";
const mgg::StateVec kPose(0.1, 0.1, 1.7, 0.0);
sensor_msgs::msg::PointCloud2::ConstSharedPtr cloud(
    const std::vector<Eigen::Vector3d>& points, const std::string& frame,
    const rclcpp::Time& stamp) {
  auto msg = std::make_shared<sensor_msgs::msg::PointCloud2>();
  msg->header.frame_id = frame;
  msg->header.stamp = stamp;
  sensor_msgs::PointCloud2Modifier modifier(*msg);
  modifier.setPointCloud2FieldsByString(1, "xyz");
  modifier.resize(points.size());
  sensor_msgs::PointCloud2Iterator<float> x(*msg, "x"), y(*msg, "y"),
      z(*msg, "z");
  for (const Eigen::Vector3d& p : points) {
    *x = static_cast<float>(p.x());
    *y = static_cast<float>(p.y());
    *z = static_cast<float>(p.z());
    ++x;
    ++y;
    ++z;
  }
  return msg;
}

geometry_msgs::msg::PointStamped::ConstSharedPtr origin(
    const Eigen::Vector3d& p, const std::string& frame,
    const rclcpp::Time& stamp) {
  auto msg = std::make_shared<geometry_msgs::msg::PointStamped>();
  msg->header.frame_id = frame;
  msg->header.stamp = stamp;
  msg->point.x = p.x();
  msg->point.y = p.y();
  msg->point.z = p.z();
  return msg;
}

nav_msgs::msg::Odometry::ConstSharedPtr odometry(
    const mgg::StateVec& pose, const rclcpp::Time& stamp,
    const std::string& frame = kFrame) {
  auto msg = std::make_shared<nav_msgs::msg::Odometry>();
  msg->header.frame_id = frame;
  msg->header.stamp = stamp;
  msg->pose.pose.position.x = pose.x();
  msg->pose.pose.position.y = pose.y();
  msg->pose.pose.position.z = pose.z();
  msg->pose.pose.orientation.z = std::sin(pose[3] / 2);
  msg->pose.pose.orientation.w = std::cos(pose[3] / 2);
  return msg;
}

struct Scan {
  Eigen::Vector3d origin;
  std::vector<Eigen::Vector3d> points;
};

constexpr int kHalfLengthCells = 30;
constexpr int kHalfWidthCells = 15;
constexpr int kHeightCells = 15;

double cell(int i) { return 0.2 * i + 0.1; }

/// The room's scans: floor and ceiling from every cell, then one
/// axis-parallel ray per wall cell from 1 m inside, so no ray crosses the
/// door.
std::vector<Scan> roomScans() {
  std::vector<Scan> scans;
  for (int ix = -kHalfLengthCells; ix < kHalfLengthCells; ++ix)
    for (int iy = -kHalfWidthCells; iy < kHalfWidthCells; ++iy) {
      const Eigen::Vector3d o(cell(ix), cell(iy), 1.5);
      scans.push_back(
          {o, {{o.x(), o.y(), -0.1}, {o.x(), o.y(), 3.1}}});
    }
  const auto wall = [&](const Eigen::Vector3d& p, const Eigen::Vector3d& in) {
    scans.push_back({p + in, {p}});
  };
  for (int iz = 0; iz < kHeightCells; ++iz) {
    for (int iy = -kHalfWidthCells; iy < kHalfWidthCells; ++iy) {
      if (!(iy >= -4 && iy < 4))
        wall({cell(kHalfLengthCells), cell(iy), cell(iz)}, {-1, 0, 0});
      wall({cell(-kHalfLengthCells - 1), cell(iy), cell(iz)}, {1, 0, 0});
    }
    for (int ix = -kHalfLengthCells; ix < kHalfLengthCells; ++ix) {
      wall({cell(ix), cell(kHalfWidthCells), cell(iz)}, {0, -1, 0});
      wall({cell(ix), cell(-kHalfWidthCells - 1), cell(iz)}, {0, 1, 0});
    }
  }
  return scans;
}


std::shared_ptr<PlannerNode> droneNode(bool mola = false) {
  auto node = makeNode("drone_request", kFrame, {
      rclcpp::Parameter("map.backend", "mola_snapshot"),
      rclcpp::Parameter("map.mola.peer_root", "/nonexistent/drone_plan_request"),
      rclcpp::Parameter("RobotParams.type", "kAerialRobot"),
      rclcpp::Parameter("viewpoint_selector.handover_distance_m", 4.9),
      rclcpp::Parameter("viewpoint_selector.v_max_mps", 1.0),
      rclcpp::Parameter("viewpoint_selector.yaw_rate_max_rps", 1.0)},
      /*install_scene=*/!mola);
  PlannerNodeTestPeer::setAerialRobot(*node);
  PlannerNodeTestPeer::setFlightState(*node, "airborne");
  return node;
}
void pose(PlannerNode& node) {
  auto msg = std::make_shared<nav_msgs::msg::Odometry>(*odometry(kPose, node.now()));
  PlannerNodeTestPeer::acceptOdometry(node, msg);
  PlannerNodeTestPeer::selector(node).onOdometry(msg);
}
void observeRoom(PlannerNode& node, bool closed = false) {
  auto scans = roomScans();
  if (closed) {
    for (int z = 0; z < kHeightCells; ++z)
      for (int y = -4; y < 4; ++y) {
        Eigen::Vector3d p(cell(kHalfLengthCells), cell(y), cell(z));
        scans.push_back({p - Eigen::Vector3d(1, 0, 0), {p}});
      }
  }
  auto& driver = PlannerNodeTestPeer::selector(node);
  for (std::size_t i = 0; i < scans.size(); i += kSelectorScanQueueDepth) {
    pose(node);
    const auto now = node.now();
    for (std::size_t j = i; j < std::min(scans.size(), i + kSelectorScanQueueDepth); ++j) {
      const auto stamp = now + rclcpp::Duration(0, j - i);
      driver.onScanOrigin(origin(scans[j].origin, kFrame, stamp));
      driver.onScanPoints(cloud(scans[j].points, kFrame, stamp));
    }
    driver.tick(node.now());
  }
  for (int i = 0; i < 300; ++i) {
    pose(node);
    driver.tick(node.now());
    if (driver.status().status != "waiting_for_map") break;
  }
}
std::shared_ptr<mgg_msgs::srv::PlannerSrv::Response> request(
    PlannerNode& node, const std::string& session = "s1", const std::string& id = "r1") {
  pose(node);
  auto req = std::make_shared<mgg_msgs::srv::PlannerSrv::Request>();
  req->session_id = session;
  req->request_id = id;
  auto res = std::make_shared<mgg_msgs::srv::PlannerSrv::Response>();
  PlannerNodeTestPeer::dronePlan(node, req, res);
  EXPECT_EQ(res->session_id, session);
  EXPECT_EQ(res->request_id, id);
  return res;
}
}  // namespace

using DronePlanRequest = PlannerNodeTest;
TEST_F(DronePlanRequest, LocalWithoutGlobalMap) {
  auto node = droneNode(true);
  observeRoom(*node);
  auto res = request(*node);
  EXPECT_EQ(res->status, res->FORWARD);
  EXPECT_EQ(res->path.size(), 2u);
  EXPECT_GT(res->goal_id, 0u);
}
TEST_F(DronePlanRequest, FarChain) {
  auto node = droneNode();
  PlannerNodeTestPeer::observeFreeBox(*node, {23, 0, 2}, {50, 5, 5});
  pose(*node);
  PlannerNodeTestPeer::droneFarGraph(*node);
  auto res = request(*node);
  EXPECT_EQ(res->status, res->FORWARD);
  EXPECT_NEAR(pathLength(res->path), 20.0, 0.25);
  EXPECT_GT(res->path.size(), 2u);
  EXPECT_GT(res->goal_id, 0u);
}
TEST_F(DronePlanRequest, CoverageAuthorityLossDoesNotFallBackToLegacyGlobalRoute) {
  auto node = droneNode();
  PlannerNodeTestPeer::observeFreeBox(*node, {23, 0, 2}, {50, 5, 5});
  pose(*node);
  PlannerNodeTestPeer::droneFarGraph(*node);
  DroneCoverageTestPeer::unavailableCoverage(*node);
  const auto response = request(*node);
  EXPECT_TRUE(response->path.empty());
  EXPECT_NE(response->status, -3);
}

TEST_F(DronePlanRequest, UnavailableCoverage) {
  auto node = droneNode(true);
  observeRoom(*node, true);
  auto res = request(*node);
  EXPECT_NE(res->status, PlannerNode::kStatusComplete);
  EXPECT_EQ(res->status, PlannerNode::kStatusNoPath);
  EXPECT_EQ(PlannerNodeTestPeer::selector(*node).status().status, "no_local_target");
}
TEST_F(DronePlanRequest, FailedCurrentCellRetriesAnotherWithoutClaimingUnreachable) {
  for (const int missing : {0, 1, 2}) {
    SCOPED_TRACE(missing); // complete, missing local observations, pending global authority
    auto node = droneNode(true);
    MolaFloorProduct product(-1, 6, -1, 4);
    auto installed = product.serve();
    auto* map = installed.get();
    auto authority = product.request();
    authority.coverage_revision = mgg::CoverageRevision{"deployment:test", authority.epoch, 7, 0, 3, 1};
    map->requestSnapshot(authority);
    for (int i = 0; i < 400 && !map->coverageEvidence(); ++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    ASSERT_TRUE(map->coverageEvidence());
    PlannerNodeTestPeer::useMolaMap(*node, std::move(installed));
    // Apply the policy before scan work, so a complete report includes it.
    PlannerNodeTestPeer::receiveNoGoDiscs(*node, kFrame, {{0, 0, 100}});
    if (missing != 1) observeRoom(*node, true);
    pose(*node);
    ASSERT_TRUE(DroneCoverageTestPeer::homeTrail(*node, authority, {kPose.head<3>()}));
    const auto first = DroneCoverageTestPeer::choose(*node);
    ASSERT_TRUE(first);
    if (missing == 2) {
      ++authority.graph_revision;
      authority.geometry_revision.front() = authority.geometry_revision.front() == '0' ? '1' : '0';
      map->requestSnapshot(authority);
      ASSERT_FALSE(map->coverageEvidence());
    }
    const auto result = request(*node, "coverage_retry", "first");
    EXPECT_TRUE(result->path.empty());
    EXPECT_NE(result->status, PlannerNode::kStatusComplete);
    const auto* failed = DroneCoverageTestPeer::cell(*node, *first);
    ASSERT_TRUE(failed);
    EXPECT_NE(failed->state, mgg::CoverageState::kCovered);
    EXPECT_NE(failed->state, mgg::CoverageState::kUnreachable);
    if (missing) {
      EXPECT_FALSE(failed->failures[3].blocked);
      EXPECT_TRUE(DroneCoverageTestPeer::committed(*node));
    } else {
      EXPECT_TRUE(failed->failures[3].blocked);
      EXPECT_FALSE(failed->failures[3].complete);
      EXPECT_FALSE(DroneCoverageTestPeer::committed(*node));
      const auto next = DroneCoverageTestPeer::choose(*node);
      ASSERT_TRUE(next);
      EXPECT_FALSE(*next == *first);
    }
  }
}

TEST_F(DronePlanRequest, CompleteRequiresThreeEmptyCyclesAndCurrentGlobalAuthority) {
  auto node = droneNode(true);
  MolaFloorProduct product(-1, 6, -1, 4, {}, {}, 1, 0, true);
  auto installed = product.serve();
  auto* map = installed.get();
  auto authority = product.request();
  authority.coverage_revision = mgg::CoverageRevision{"deployment:test", authority.epoch, 7, 0, 3, 1};
  map->requestSnapshot(authority);
  for (int i = 0; i < 400 && !map->coverageEvidence(); ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  ASSERT_TRUE(map->coverageEvidence());
  PlannerNodeTestPeer::useMolaMap(*node, std::move(installed));
  ASSERT_TRUE(DroneCoverageTestPeer::coverageComplete(*node));

  // Globally settled coverage cannot hide a worthwhile local viewpoint.
  observeRoom(*node);
  auto useful = request(*node, "local_work", "first");
  EXPECT_EQ(useful->status, useful->FORWARD);
  EXPECT_FALSE(useful->path.empty());

  observeRoom(*node, true);
  auto initial = request(*node, "empty_window", "initial");
  ASSERT_TRUE(initial->path.empty());
  EXPECT_NE(initial->status, PlannerNode::kStatusComplete);
  for (int i = 1; i <= mgg::kDroneDoneEmptyCycles; ++i) {
    pose(*node);
    PlannerNodeTestPeer::selector(*node).tick(node->now());
    const auto result = request(*node, "empty_window", std::to_string(i));
    EXPECT_TRUE(result->path.empty());
    if (i < mgg::kDroneDoneEmptyCycles)
      EXPECT_NE(result->status, PlannerNode::kStatusComplete);
    else EXPECT_EQ(result->status, PlannerNode::kStatusComplete);
  }
  // A compatible geometry load preserves navigation, but revokes completion.
  ++authority.graph_revision;
  authority.geometry_revision.front() = authority.geometry_revision.front() == '0' ? '1' : '0';
  map->requestSnapshot(authority);
  ASSERT_FALSE(map->coverageEvidence());
  const auto pending = request(*node, "empty_window", "pending_map");
  EXPECT_TRUE(pending->path.empty());
  EXPECT_NE(pending->status, PlannerNode::kStatusComplete);
}

TEST_F(DronePlanRequest, V2Bypass) {
  auto node = droneNode();
  // No local scan/goal: exercise the tour with a 45 m frontier and the
  // legacy 1 m reach cap. A greedy fallback must not mask a capped tour.
  PlannerNodeTestPeer::observeFreeBox(*node, {23, 0, 2}, {50, 5, 5});
  pose(*node);
  PlannerNodeTestPeer::droneFarGraph(*node);
  EXPECT_FALSE(DroneCoverageTestPeer::planUsedConfiguration(*node));
  auto res = request(*node);
  EXPECT_EQ(res->status, res->FORWARD);
  EXPECT_TRUE(DroneCoverageTestPeer::planUsedConfiguration(*node));
  EXPECT_GT(res->path.size(), 2u);
  EXPECT_NE(PlannerNodeTestPeer::tourTarget(*node), mgg::kNoCluster);
  EXPECT_NEAR(PlannerNodeTestPeer::tourTargetClusterPosition(*node).x(), 45.0, 0.1);
  PlannerNodeTestPeer::droneBypassChecks(*node);
}
TEST_F(DronePlanRequest, VerticalProgress) {
  auto node = droneNode();
  EXPECT_TRUE(PlannerNodeTestPeer::droneProgress(*node, 2.0));
  EXPECT_FALSE(PlannerNodeTestPeer::droneProgress(*node, 0.1));
  PlannerNodeTestPeer::observeFreeBox(*node, {0, 0, 3}, {5, 5, 8});
  pose(*node);
  PlannerNodeTestPeer::droneVerticalGraph(*node, 2.0);
  auto far = request(*node);
  ASSERT_GT(far->path.size(), 1u);
  EXPECT_NEAR(far->path.back().position.z - far->path.front().position.z, 2.0, 1e-6);
  auto near = droneNode();
  PlannerNodeTestPeer::observeFreeBox(*near, {0, 0, 3}, {5, 5, 8});
  pose(*near);
  PlannerNodeTestPeer::droneVerticalGraph(*near, 0.1);
  EXPECT_TRUE(request(*near)->path.empty());
}
TEST_F(DronePlanRequest, LocalAndFarGoalIds) {
  auto node = droneNode();
  PlannerNodeTestPeer::observeFreeBox(*node, {23, 0, 2}, {50, 5, 5});
  pose(*node);
  PlannerNodeTestPeer::droneFarGraph(*node);
  auto far = request(*node);
  ASSERT_FALSE(far->path.empty());
  observeRoom(*node);
  auto local = request(*node, "s1", "r2");
  ASSERT_EQ(local->path.size(), 2u);
  EXPECT_GT(local->goal_id, far->goal_id);
  auto next = request(*node, "s2", "r3");
  EXPECT_GT(next->goal_id, local->goal_id);
}

TEST_F(DronePlanRequest, ExploreGuidanceIsTheSelectorsGoal) {
  using namespace std::chrono_literals;
  auto node = droneNode();
  PlannerNodeTestPeer::observeFreeBox(*node, {0, 0, 2}, {5, 5, 5});  // the planner's map
  observeRoom(*node);
  auto listener = std::make_shared<rclcpp::Node>("drone_guidance_listener");
  std::optional<mgg_msgs::msg::GlobalGuidance> got;
  auto sub = listener->create_subscription<mgg_msgs::msg::GlobalGuidance>(
      "global_guidance", rclcpp::QoS(1).reliable().transient_local(),
      [&](mgg_msgs::msg::GlobalGuidance::ConstSharedPtr msg) { got = *msg; });
  pose(*node);
  DroneCoverageTestPeer::exploreGuidance(*node, "s1");
  const auto until = std::chrono::steady_clock::now() + 500ms;
  while (std::chrono::steady_clock::now() < until && !got) {
    rclcpp::spin_some(listener);
    std::this_thread::sleep_for(1ms);
  }
  ASSERT_TRUE(got);
  EXPECT_EQ(got->kind, got->TARGET) << got->reason;
  ASSERT_EQ(got->route.size(), 2u);
  // The same goal an EGO-flown drone's request is handed (the commitment).
  const auto res = request(*node, "s1", "r2");
  ASSERT_EQ(res->path.size(), 2u);
  EXPECT_NEAR(got->route.back().x, res->path.back().position.x, 1e-6);
  EXPECT_NEAR(got->route.back().y, res->path.back().position.y, 1e-6);
  EXPECT_NEAR(got->route.back().z, res->path.back().position.z, 1e-6);
}

TEST_F(DronePlanRequest, PendingWithoutFarChain) {
  auto node = droneNode(true);
  auto res = request(*node);
  EXPECT_EQ(res->status, PlannerNode::kStatusNotReady);
  EXPECT_TRUE(res->path.empty());
  EXPECT_EQ(res->goal_id, 0u);
}
TEST_F(DronePlanRequest, StaleOdometryIdentity) {
  auto node = droneNode(true);
  pose(*node);
  PlannerNodeTestPeer::ageDroneOdometry(*node);
  auto req = std::make_shared<mgg_msgs::srv::PlannerSrv::Request>();
  req->session_id = "old_pose";
  req->request_id = "rejected";
  auto res = std::make_shared<mgg_msgs::srv::PlannerSrv::Response>();
  PlannerNodeTestPeer::dronePlan(*node, req, res);
  EXPECT_EQ(res->status, PlannerNode::kStatusNotReady);
  EXPECT_EQ(res->session_id, req->session_id);
  EXPECT_EQ(res->request_id, req->request_id);
}
TEST_F(DronePlanRequest, FrontierExportRetriesAndMerges) {
  auto node = droneNode();
  observeRoom(*node);
  auto views = PlannerNodeTestPeer::selector(*node).validatedViewpoints();
  ASSERT_FALSE(views.empty());
  PlannerNodeTestPeer::selectorExport(*node);
  EXPECT_TRUE(PlannerNodeTestPeer::selectorFrontiers(*node).empty());
  // The missing global map becomes available without another selector
  // scan. Unlinkable viewpoints were not discarded by the earlier tick.
  PlannerNodeTestPeer::observeFreeBox(*node, {0, 0, 2}, {18, 8, 5});
  pose(*node);
  PlannerNodeTestPeer::selectorExport(*node);
  const auto frontiers = PlannerNodeTestPeer::selectorFrontiers(*node);
  ASSERT_FALSE(frontiers.empty());
  EXPECT_LT(frontiers.size(), views.size());
  for (const auto& vertex : frontiers) {
    EXPECT_GT(vertex.vol_gain.num_unknown_voxels, 0);
    EXPECT_GT(vertex.vol_gain.gain, 0);
    EXPECT_TRUE(std::any_of(views.begin(), views.end(), [&](const auto& v) {
      return (v.state - vertex.state).norm() < 1e-6 &&
             v.gain == vertex.vol_gain.num_unknown_voxels;
    }));
  }
  pose(*node);
  PlannerNodeTestPeer::selectorExport(*node);
  EXPECT_EQ(PlannerNodeTestPeer::selectorFrontiers(*node).size(), frontiers.size());
}

TEST_F(DronePlanRequest, ExportPendingAndOutsideWindow) {
  auto node = droneNode();
  observeRoom(*node);
  PlannerNodeTestPeer::observeFreeBox(*node, {0, 0, 2}, {18, 8, 5});
  pose(*node);
  PlannerNodeTestPeer::selectorExport(*node);
  const auto frontiers = PlannerNodeTestPeer::selectorFrontiers(*node);
  ASSERT_FALSE(frontiers.empty());
  auto snapshot = PlannerNodeTestPeer::selector(*node).frontierSnapshot();
  snapshot.pending_regions = {snapshot.window};
  PlannerNodeTestPeer::refreshSelectorExports(*node, snapshot);
  EXPECT_TRUE(PlannerNodeTestPeer::selectorFrontiers(*node).empty());
  snapshot.pending_regions.clear();
  PlannerNodeTestPeer::refreshSelectorExports(*node, snapshot);
  EXPECT_EQ(PlannerNodeTestPeer::selectorFrontiers(*node).size(), frontiers.size());
  // A rolling window has moved away. Historical evidence is retained,
  // not confused with newly observed local retirement/invalidation.
  snapshot.viewpoints.clear();
  snapshot.window.translate(Eigen::Vector3d(100, 0, 0));
  PlannerNodeTestPeer::refreshSelectorExports(*node, snapshot);
  EXPECT_EQ(PlannerNodeTestPeer::selectorFrontiers(*node).size(), frontiers.size());
}
TEST_F(DronePlanRequest, RetiredExportCannotBecomeFarGoal) {
  auto node = droneNode();
  observeRoom(*node);
  PlannerNodeTestPeer::observeFreeBox(*node, {0, 0, 2}, {18, 8, 5});
  auto local = request(*node);
  ASSERT_EQ(local->path.size(), 2u);
  pose(*node);
  PlannerNodeTestPeer::selectorExport(*node);
  ASSERT_FALSE(PlannerNodeTestPeer::selectorFrontiers(*node).empty());
  auto& driver = PlannerNodeTestPeer::selector(*node);
  auto outgoing = fromPoseMsg(local->path.back());
  // The real continuation retires the outgoing cluster. Allow enough
  // simulated travel time for its endpoint not to count as a teleop jump.
  auto later = node->now() + rclcpp::Duration::from_seconds(20);
  driver.onOdometry(odometry(outgoing, later));
  driver.answer(outgoing, {"s1", "continue", true}, later);
  for (int i = 0; i < 300; ++i) {
    driver.tick(later);
    if (driver.status().status != "waiting_for_map") break;
  }
  auto snapshot = driver.frontierSnapshot();
  EXPECT_TRUE(snapshot.viewpoints.empty());
  // No timer or explicit reconciliation: the request must demote the
  // still-exported frontier before attempting any far route.
  ASSERT_FALSE(PlannerNodeTestPeer::selectorFrontiers(*node).empty());
  auto next = request(*node, "s1", "after_retirement");
  EXPECT_TRUE(PlannerNodeTestPeer::selectorFrontiers(*node).empty());
  EXPECT_TRUE(next->path.empty());
  EXPECT_NE(next->status, PlannerNode::kStatusComplete);
}

namespace {
// Controlled snapshots isolate export lifetime/revision rules from gain work;
// connections still use the observed native scene graph.
SelectorFrontierSnapshot exportSnapshot() {
  SelectorFrontierSnapshot snapshot;
  snapshot.window = Eigen::AlignedBox3d(Eigen::Vector3d(-10, -10, -2), Eigen::Vector3d(10, 10, 6));
  mgg::DroneViewpoint view;
  view.state = mgg::StateVec(3.1, 0.1, 1.7, 0);
  view.gain = 30;
  view.dependency = Eigen::AlignedBox3d(Eigen::Vector3d(2.1, -0.9, 0.7), Eigen::Vector3d(4.1, 1.1, 2.7));
  snapshot.viewpoints.push_back(view);
  return snapshot;
}
std::shared_ptr<PlannerNode> exportNode() {
  auto node = droneNode();
  PlannerNodeTestPeer::observeFreeBox(*node, {23, 0, 2}, {50, 5, 5});
  pose(*node);
  PlannerNodeTestPeer::droneFarGraph(*node);
  return node;
}
int exportedId(PlannerNode& node, const SelectorFrontierSnapshot& snapshot) {
  const auto frontiers = PlannerNodeTestPeer::selectorFrontiers(node);
  for (const auto& vertex : frontiers)
    if ((vertex.state - snapshot.viewpoints.front().state).norm() < 1e-6)
      return vertex.id;
  ADD_FAILURE() << "Expected selector export missing";
  return -1;
}
}  // namespace

TEST_F(DronePlanRequest, ExportPreservesExternalDemotions) {
  for (bool visited : {false, true}) {
    auto node = exportNode();
    auto snapshot = exportSnapshot();
    PlannerNodeTestPeer::exportSelectorSnapshot(*node, snapshot);
    const int id = exportedId(*node, snapshot);
    ASSERT_GE(id, 0);
    auto& vertex = PlannerNodeTestPeer::selectorVertex(*node, id);
    vertex.type = visited ? mgg::VertexType::kVisited : mgg::VertexType::kUnvisited;
    vertex.fleet_covered = !visited;
    vertex.vol_gain.reset();
    const auto revision = PlannerNodeTestPeer::graphRevision(*node);
    // Pending refresh must not erase kVisited before the keep branch runs.
    auto pending = snapshot;
    pending.pending_regions = {snapshot.window};
    PlannerNodeTestPeer::refreshSelectorExports(*node, pending);
    PlannerNodeTestPeer::exportSelectorSnapshot(*node, snapshot);
    EXPECT_EQ(vertex.type, visited ? mgg::VertexType::kVisited : mgg::VertexType::kUnvisited);
    EXPECT_FALSE(vertex.vol_gain.is_frontier);
    EXPECT_DOUBLE_EQ(vertex.vol_gain.gain, 0.0);
    EXPECT_EQ(PlannerNodeTestPeer::graphRevision(*node), revision);
    snapshot.viewpoints.clear();
    snapshot.window.translate(Eigen::Vector3d(100, 0, 0));
    PlannerNodeTestPeer::refreshSelectorExports(*node, snapshot);
    EXPECT_EQ(vertex.type, visited ? mgg::VertexType::kVisited : mgg::VertexType::kUnvisited);
    EXPECT_FALSE(vertex.vol_gain.is_frontier);
  }
}

TEST_F(DronePlanRequest, ExportRevisionChangesOnlyWithEvidence) {
  auto node = exportNode();
  auto snapshot = exportSnapshot();
  PlannerNodeTestPeer::exportSelectorSnapshot(*node, snapshot);
  auto revision = PlannerNodeTestPeer::graphRevision(*node);
  PlannerNodeTestPeer::refreshSelectorExports(*node, snapshot);
  EXPECT_EQ(PlannerNodeTestPeer::graphRevision(*node), revision);
  snapshot.viewpoints.front().gain += 10;
  PlannerNodeTestPeer::refreshSelectorExports(*node, snapshot);
  EXPECT_GT(PlannerNodeTestPeer::graphRevision(*node), revision);
  revision = PlannerNodeTestPeer::graphRevision(*node);
  PlannerNodeTestPeer::refreshSelectorExports(*node, snapshot);
  EXPECT_EQ(PlannerNodeTestPeer::graphRevision(*node), revision);
  snapshot.pending_regions = {snapshot.window};
  PlannerNodeTestPeer::refreshSelectorExports(*node, snapshot);
  EXPECT_GT(PlannerNodeTestPeer::graphRevision(*node), revision);
  revision = PlannerNodeTestPeer::graphRevision(*node);
  PlannerNodeTestPeer::refreshSelectorExports(*node, snapshot);
  EXPECT_EQ(PlannerNodeTestPeer::graphRevision(*node), revision);
  snapshot.pending_regions.clear();
  PlannerNodeTestPeer::refreshSelectorExports(*node, snapshot);
  EXPECT_GT(PlannerNodeTestPeer::graphRevision(*node), revision);
  revision = PlannerNodeTestPeer::graphRevision(*node);
  PlannerNodeTestPeer::refreshSelectorExports(*node, snapshot);
  EXPECT_EQ(PlannerNodeTestPeer::graphRevision(*node), revision);
}

TEST_F(DronePlanRequest, PendingExportKeepsMergeRadius) {
  auto node = exportNode();
  auto snapshot = exportSnapshot();
  PlannerNodeTestPeer::exportSelectorSnapshot(*node, snapshot);
  const auto before = PlannerNodeTestPeer::selectorFrontiers(*node).size();
  ASSERT_GE(exportedId(*node, snapshot), 0);
  // A dirty sliver belongs to A's dependency but not nearby B's.
  auto nearby = snapshot.viewpoints.front();
  nearby.state.x() += 0.5;
  nearby.dependency.translate(Eigen::Vector3d(0.5, 0, 0));
  snapshot.viewpoints.push_back(nearby);
  snapshot.pending_regions = {Eigen::AlignedBox3d(Eigen::Vector3d(2.15, 0, 1), Eigen::Vector3d(2.25, 0.2, 2))};
  PlannerNodeTestPeer::exportSelectorSnapshot(*node, snapshot);
  snapshot.pending_regions.clear();
  PlannerNodeTestPeer::exportSelectorSnapshot(*node, snapshot);
  EXPECT_EQ(PlannerNodeTestPeer::selectorFrontiers(*node).size(), before);
}
}  // namespace mgg_ros

namespace mgg_ros {
TEST_F(DronePlanRequest, SelectorRequestEvent) {
  auto node = droneNode(true);
  pose(*node);
  auto req = std::make_shared<mgg_msgs::srv::PlannerSrv::Request>();
  req->session_id = "s1";
  req->request_id = "7";
  req->continuation = true;
  auto res = std::make_shared<mgg_msgs::srv::PlannerSrv::Response>();
  testing::internal::CaptureStderr();
  PlannerNodeTestPeer::dronePlan(*node, req, res);
  std::istringstream lines(testing::internal::GetCapturedStderr());
  std::vector<nlohmann::json> events;
  for (std::string line; std::getline(lines, line);) {
    const auto prefix = line.find("SDEVT1 ");
    if (prefix != std::string::npos)
      events.push_back(nlohmann::json::parse(line.substr(prefix + 7)));
  }
  ASSERT_GE(events.size(), 2u);
  ASSERT_EQ(events.front()["kind"], "selector_request");
  EXPECT_EQ(events[1]["kind"], "selector_status");
  const auto& event = events.front().at("payload");
  EXPECT_EQ(event["request_id"], req->request_id);
  EXPECT_EQ(event["session_id"], req->session_id);
  EXPECT_EQ(event["continuation"], req->continuation);
  EXPECT_DOUBLE_EQ(event["pose"]["x"], kPose.x());
  EXPECT_DOUBLE_EQ(event["pose"]["y"], kPose.y());
  EXPECT_DOUBLE_EQ(event["pose"]["z"], kPose.z());
  EXPECT_DOUBLE_EQ(event["pose"]["yaw"], kPose[3]);
  EXPECT_EQ(event["stamp"], events.front()["stamp"]);
}
}  // namespace mgg_ros

namespace mgg_ros {
TEST_F(DronePlanRequest, AerialAnchoredHomeReturnsAdmittedContinuationDespiteStaleGlobalOccupancy) {
  using Service=mgg_msgs::srv::PlanObjective;
  for (const double home_x : {-8.0,-2.0}) {
    SCOPED_TRACE(home_x);
    auto node=droneNode(true);
    MolaFloorProduct product(-10,2,-2,2,{{home_x-.2,home_x+.2,-.2,.4}}, {},1,0,false,
        [](int,int){return std::vector<int>{6};});
    auto provider=product.serve();
    auto authority=product.request();
    authority.coverage_revision=mgg::CoverageRevision{"deployment:test",authority.epoch,7,0,3,1};
    provider->requestSnapshot(authority);
    for(int i=0;i<400&&!provider->coverageEvidence();++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    ASSERT_TRUE(provider->coverageEvidence());
    // The global product is stale here; current own rolling observations
    // admit the home goal. Global occupancy must not certify local motion.
    ASSERT_EQ(provider->getVoxelStatus({home_x,kPose.y(),kPose.z()}),
              mgg::VoxelStatus::kOccupied);
    PlannerNodeTestPeer::useMolaMap(*node,std::move(provider));
    PlannerNodeTestPeer::serveMap(*node,authority.component_id,authority.epoch);
    observeRoom(*node);
    std::vector<Eigen::Vector3d> actual_trail;
    for(double x=home_x;x<kPose.x();x+=.5) actual_trail.emplace_back(x,kPose.y(),kPose.z());
    actual_trail.push_back(kPose.head<3>());
    ASSERT_TRUE(DroneCoverageTestPeer::homeTrail(*node,authority,actual_trail));
    pose(*node);
    auto request=std::make_shared<Service::Request>();
    request->objective=Service::Request::RETURN_HOME;
    request->component_id=authority.component_id;
    request->map_epoch=authority.epoch;
    request->goal.position.x=home_x;
    request->goal.position.y=kPose.y();
    request->goal.position.z=kPose.z();
    request->goal.orientation.w=1;
    auto response=std::make_shared<Service::Response>();
    PlannerNodeTestPeer::objective(*node,request,response);
    ASSERT_GE(response->path.size(),2u)<<response->reason;
    EXPECT_TRUE(response->home_route_length_available);
    EXPECT_NEAR(response->estimated_home_route_length_m,kPose.x()-home_x,1e-8);
    const auto& endpoint=response->path.back().position;
    EXPECT_NEAR(endpoint.z,kPose.z(),1e-9);
    if(home_x < -6) {
      EXPECT_EQ(response->status,Service::Response::CONTINUE_ROUTE)<<response->reason;
      EXPECT_GT(endpoint.x,home_x+1);
      EXPECT_LT(endpoint.x,kPose.x()-.05);
    } else {
      EXPECT_EQ(response->status,Service::Response::SUCCEEDED)<<response->reason;
      EXPECT_NEAR(endpoint.x,home_x,1e-9);
      EXPECT_NEAR(endpoint.y,kPose.y(),1e-9);
    }
  }
}

TEST_F(DronePlanRequest, AerialNavigateFollowsItsFlownSkeletonToTheGoalAndAvoidsNoGoZones) {
  using Service=mgg_msgs::srv::PlanObjective;
  for (const bool no_go : {false, true}) {
    SCOPED_TRACE(no_go);
    auto node=droneNode(true);
    MolaFloorProduct product(-10,2,-2,2,{}, {},1,0,false,
        [](int,int){return std::vector<int>{6};});
    auto provider=product.serve();
    auto authority=product.request();
    authority.coverage_revision=mgg::CoverageRevision{"deployment:test",authority.epoch,7,0,3,1};
    provider->requestSnapshot(authority);
    for(int i=0;i<400&&!provider->coverageEvidence();++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    ASSERT_TRUE(provider->coverageEvidence());
    PlannerNodeTestPeer::useMolaMap(*node,std::move(provider));
    PlannerNodeTestPeer::serveMap(*node,authority.component_id,authority.epoch);
    if (no_go) PlannerNodeTestPeer::receiveNoGoDiscs(*node, kFrame, {{-4, kPose.y(), .5}});
    observeRoom(*node);
    std::vector<Eigen::Vector3d> flown;
    for(double x=-8;x<kPose.x();x+=.5) flown.emplace_back(x,kPose.y(),kPose.z());
    flown.push_back(kPose.head<3>());
    ASSERT_TRUE(DroneCoverageTestPeer::homeTrail(*node,authority,flown));
    pose(*node);
    auto request=std::make_shared<Service::Request>();
    request->objective=Service::Request::NAVIGATE;
    request->component_id=authority.component_id;
    request->map_epoch=authority.epoch;
    request->goal.position.x=-8;
    request->goal.position.y=kPose.y()+1;
    request->goal.position.z=kPose.z();
    request->goal.orientation.w=1;
    auto response=std::make_shared<Service::Response>();
    PlannerNodeTestPeer::objective(*node,request,response);
    if (no_go) {
      EXPECT_EQ(response->status,Service::Response::BLOCKED);
      EXPECT_EQ(response->reason,"the route enters a no-go zone");
      continue;
    }
    ASSERT_EQ(response->status,Service::Response::SUCCEEDED)<<response->reason;
    EXPECT_EQ(response->reason,
        "the drone's flown trail; its local planner or EGO owns the motion");
    ASSERT_GE(response->path.size(),2u);
    // Along the flown trail at its height, not straight across, then the goal.
    for (std::size_t i=0;i+1<response->path.size();++i)
      EXPECT_NEAR(response->path[i].position.z,kPose.z(),1e-6);
    EXPECT_NEAR(response->path.front().position.y,kPose.y(),1e-6);
    const auto& end=response->path.back().position;
    EXPECT_NEAR(end.x,-8,1e-9);
    EXPECT_NEAR(end.y,kPose.y()+1,1e-9);
  }
}

TEST_F(DronePlanRequest, AerialNavigateAfterTakeoffDoesNotFlyBackDownToThePad) {
  using Service=mgg_msgs::srv::PlanObjective;
  auto node=droneNode(true);
  MolaFloorProduct product(-10,2,-2,2,{}, {},1,0,false,
      [](int,int){return std::vector<int>{6};});
  auto provider=product.serve();
  auto authority=product.request();
  authority.coverage_revision=mgg::CoverageRevision{"deployment:test",authority.epoch,7,0,3,1};
  provider->requestSnapshot(authority);
  for(int i=0;i<400&&!provider->coverageEvidence();++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  ASSERT_TRUE(provider->coverageEvidence());
  PlannerNodeTestPeer::useMolaMap(*node,std::move(provider));
  PlannerNodeTestPeer::serveMap(*node,authority.component_id,authority.epoch);
  observeRoom(*node);
  const std::vector<Eigen::Vector3d> takeoff{
      {kPose.x(),kPose.y(),0}, {kPose.x(),kPose.y(),1.2}, kPose.head<3>()};
  ASSERT_TRUE(DroneCoverageTestPeer::homeTrail(*node,authority,takeoff,true));
  pose(*node);
  auto request=std::make_shared<Service::Request>();
  request->objective=Service::Request::NAVIGATE;
  request->component_id=authority.component_id;
  request->map_epoch=authority.epoch;
  request->goal.position.x=-8;
  request->goal.position.y=kPose.y();
  request->goal.position.z=kPose.z();
  request->goal.orientation.w=1;
  auto response=std::make_shared<Service::Response>();
  PlannerNodeTestPeer::objective(*node,request,response);
  ASSERT_EQ(response->status,Service::Response::SUCCEEDED)<<response->reason;
  // Not back to the pad or the climb under the drone: on towards the goal.
  for (const auto& pose : response->path) EXPECT_GT(pose.position.z,1.0);
  EXPECT_LT(response->path.front().position.x,kPose.x()-1);
  EXPECT_NEAR(response->path.back().position.x,-8,1e-9);
}

TEST_F(DronePlanRequest, AerialNavigateHomeRetracesTheFlownTrail) {
  // Home is recorded landed, on the pad; the way back is to a hover over it.
  using Service=mgg_msgs::srv::PlanObjective;
  auto node=droneNode(true);
  MolaFloorProduct product(-10,2,-2,2,{}, {},1,0,false,
      [](int,int){return std::vector<int>{6};});
  auto provider=product.serve();
  auto authority=product.request();
  authority.coverage_revision=mgg::CoverageRevision{"deployment:test",authority.epoch,7,0,3,1};
  provider->requestSnapshot(authority);
  for(int i=0;i<400&&!provider->coverageEvidence();++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  ASSERT_TRUE(provider->coverageEvidence());
  PlannerNodeTestPeer::useMolaMap(*node,std::move(provider));
  PlannerNodeTestPeer::serveMap(*node,authority.component_id,authority.epoch);
  observeRoom(*node);
  // Up from the pad at (-8, -1), over to y 1.5, then along x to the drone.
  std::vector<Eigen::Vector3d> flown{{-8,-1,0},{-8,-1,1.2}};
  for(double y=-.5;y<=1.5;y+=.5) flown.emplace_back(-8,y,kPose.z());
  for(double x=-7.5;x<kPose.x();x+=.5) flown.emplace_back(x,1.5,kPose.z());
  flown.emplace_back(kPose.x(),1.5,kPose.z());
  flown.push_back(kPose.head<3>());
  ASSERT_TRUE(DroneCoverageTestPeer::homeTrail(*node,authority,flown,true));
  pose(*node);
  auto request=std::make_shared<Service::Request>();
  request->objective=Service::Request::NAVIGATE;
  request->component_id=authority.component_id;
  request->map_epoch=authority.epoch;
  request->goal.position.x=-8;
  request->goal.position.y=-1;
  request->goal.position.z=1.2;
  request->goal.orientation.w=1;
  auto response=std::make_shared<Service::Response>();
  PlannerNodeTestPeer::objective(*node,request,response);
  ASSERT_EQ(response->status,Service::Response::SUCCEEDED)<<response->reason;
  // Back round the corner it flew (within a node's spacing), not straight across.
  bool corner=false;
  for (const auto& pose : response->path)
    corner |= std::hypot(pose.position.x+8,pose.position.y-1.5)<1.0;
  EXPECT_TRUE(corner);
  // To the hover over the pad, at the height it flew: not down onto the
  // pad and up again.
  ASSERT_GE(response->path.size(),2u);
  for (const auto& pose : response->path) EXPECT_GT(pose.position.z,1.0);
  const auto& over=response->path[response->path.size()-2].position;
  EXPECT_NEAR(over.x,-8,.1);
  EXPECT_NEAR(over.y,-1,.1);
  EXPECT_NEAR(response->path.back().position.z,1.2,1e-9);
}

TEST_F(DronePlanRequest, TheWayHomeOverTheFlownTrailIsGuidanceWithoutASkeletonPlacement) {
  // The drone's map product stopped at its voxel budget 20 s before Return
  // Home; 58 s into the flight the keyframe solution moved on, the skeleton
  // had no placement any more, and the guidance route was withheld: the
  // local planner aimed straight at the pad, 235 m off through rock, and
  // the drone stood against a wall for 540 s (SubT fleet, 2026-11-17).
  using namespace std::chrono_literals;
  auto node=droneNode(true);
  MolaFloorProduct product(-10,2,-2,2,{}, {},1,0,false,
      [](int,int){return std::vector<int>{6};});
  auto provider=product.serve();
  auto authority=product.request();
  authority.coverage_revision=mgg::CoverageRevision{"deployment:test",authority.epoch,7,0,3,1};
  provider->requestSnapshot(authority);
  for(int i=0;i<400&&!provider->coverageEvidence();++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  ASSERT_TRUE(provider->coverageEvidence());
  PlannerNodeTestPeer::useMolaMap(*node,std::move(provider));
  PlannerNodeTestPeer::serveMap(*node,authority.component_id,authority.epoch);
  observeRoom(*node);
  std::vector<Eigen::Vector3d> flown{{-8,-1,0},{-8,-1,1.2}};
  for(double y=-.5;y<=1.5;y+=.5) flown.emplace_back(-8,y,kPose.z());
  for(double x=-7.5;x<kPose.x();x+=.5) flown.emplace_back(x,1.5,kPose.z());
  flown.emplace_back(kPose.x(),1.5,kPose.z());
  flown.push_back(kPose.head<3>());
  ASSERT_TRUE(DroneCoverageTestPeer::homeTrail(*node,authority,flown,true));
  pose(*node);
  ASSERT_TRUE(DroneCoverageTestPeer::solutionMovesPastTheMapProduct(*node));
  auto listener = std::make_shared<rclcpp::Node>("drone_home_guidance_listener");
  std::optional<mgg_msgs::msg::GlobalGuidance> got;
  auto sub = listener->create_subscription<mgg_msgs::msg::GlobalGuidance>(
      "global_guidance", rclcpp::QoS(1).reliable().transient_local(),
      [&](mgg_msgs::msg::GlobalGuidance::ConstSharedPtr msg) { got = *msg; });
  DroneCoverageTestPeer::objectiveGuidance(*node, "home", {-8, -1, 1.2});
  const auto until = std::chrono::steady_clock::now() + 500ms;
  while (std::chrono::steady_clock::now() < until && !got) {
    rclcpp::spin_some(listener);
    std::this_thread::sleep_for(1ms);
  }
  ASSERT_TRUE(got);
  ASSERT_EQ(got->kind, got->TARGET) << got->reason;
  // Round the corner it flew, to the hover over the pad.
  bool corner=false;
  for (const auto& point : got->route) corner |= std::hypot(point.x+8,point.y-1.5)<1.0;
  EXPECT_TRUE(corner);
  EXPECT_NEAR(got->route.back().x,-8,1e-6);
  EXPECT_NEAR(got->route.back().y,-1,1e-6);
  EXPECT_NEAR(got->route.back().z,1.2,1e-6);
}

TEST_F(DronePlanRequest, AerialNavigateHomeCutsTheLoopsOfItsTrail) {
  // Out east past where the drone is now, then back: the way home does not
  // retrace the way back so far, out to the turn and back again.
  using Service=mgg_msgs::srv::PlanObjective;
  auto node=droneNode(true);
  MolaFloorProduct product(-10,2,-2,2,{}, {},1,0,false,
      [](int,int){return std::vector<int>{6};});
  auto provider=product.serve();
  auto authority=product.request();
  authority.coverage_revision=mgg::CoverageRevision{"deployment:test",authority.epoch,7,0,3,1};
  provider->requestSnapshot(authority);
  for(int i=0;i<400&&!provider->coverageEvidence();++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  ASSERT_TRUE(provider->coverageEvidence());
  PlannerNodeTestPeer::useMolaMap(*node,std::move(provider));
  PlannerNodeTestPeer::serveMap(*node,authority.component_id,authority.epoch);
  observeRoom(*node);
  const double out=kPose.y()-.3;  // the way out, 0.3 m beside the way back
  std::vector<Eigen::Vector3d> flown{{-8,out,0},{-8,out,1.2}};
  for(double x=-7.5;x<=1.8;x+=.5) flown.emplace_back(x,out,kPose.z());
  for(double x=1.6;x>kPose.x();x-=.5) flown.emplace_back(x,kPose.y(),kPose.z());
  flown.push_back(kPose.head<3>());
  ASSERT_TRUE(DroneCoverageTestPeer::homeTrail(*node,authority,flown,true));
  pose(*node);
  auto request=std::make_shared<Service::Request>();
  request->objective=Service::Request::NAVIGATE;
  request->component_id=authority.component_id;
  request->map_epoch=authority.epoch;
  request->goal.position.x=-8;
  request->goal.position.y=out;
  request->goal.position.z=1.2;
  request->goal.orientation.w=1;
  auto response=std::make_shared<Service::Response>();
  PlannerNodeTestPeer::objective(*node,request,response);
  ASSERT_EQ(response->status,Service::Response::SUCCEEDED)<<response->reason;
  for (const auto& pose : response->path) EXPECT_LT(pose.position.x,kPose.x()+.5);
  EXPECT_NEAR(response->path.back().position.x,-8,1e-9);
}

TEST_F(DronePlanRequest, AerialZeroEdgeApproachDoesNotReturnToTakeoffPortal) {
  auto node = droneNode(true);
  // Outward observed patch in the same 4 m cell as the takeoff pad.
  MolaFloorProduct product(2, 3.2, 0, .8);
  auto installed = product.serve();
  auto* map = installed.get();
  auto authority = product.request();
  authority.coverage_revision = mgg::CoverageRevision{"deployment:test", authority.epoch, 7, 0, 3, 1};
  map->requestSnapshot(authority);
  for (int i = 0; i < 400 && !map->coverageEvidence(); ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  ASSERT_TRUE(map->coverageEvidence());
  PlannerNodeTestPeer::useMolaMap(*node, std::move(installed));
  observeRoom(*node);
  const mgg::StateVec current(.1, .1, 2.0, 0);
  auto odom = std::make_shared<nav_msgs::msg::Odometry>(*odometry(current, node->now()));
  PlannerNodeTestPeer::acceptOdometry(*node, odom);
  PlannerNodeTestPeer::selector(*node).onOdometry(odom);
  const std::vector<Eigen::Vector3d> actual{
      {.1, .1, 0}, {.1, .1, .000001}, {.1, .1, 1.2}, current.head<3>()};
  // Live maintenance drains pad and takeoff samples in separate batches.
  ASSERT_TRUE(DroneCoverageTestPeer::homeTrail(*node, authority, actual, true));
  const auto& graph = DroneCoverageTestPeer::skeleton(*node);
  ASSERT_EQ(graph.portals().size(), 2u);
  ASSERT_EQ(graph.trail().size(), actual.size());
  ASSERT_FALSE(graph.portal(graph.trail().back()));
  const auto home_before = DroneCoverageTestPeer::home(*node);
  std::vector<geometry_msgs::msg::Point> route;
  ASSERT_TRUE(DroneCoverageTestPeer::selectedRoute(*node, route));
  ASSERT_EQ(route.size(), 1u); // No passage edge: only the optimistic outward approach.
  EXPECT_GT(std::hypot(route.back().x-current.x(), route.back().y-current.y()), 1);
  std::vector<mgg::StateVec> sampled{current};
  const Eigen::Vector3d end(route.back().x, route.back().y, route.back().z);
  const Eigen::Vector3d delta = end - current.head<3>();
  const int steps = static_cast<int>(std::ceil(delta.norm() / .5));
  for (int i = 1; i <= steps; ++i) {
    auto point = current;
    point.head<3>() += delta * (double(i) / steps);
    point[3] = std::atan2(delta.y(), delta.x());
    sampled.push_back(point);
  }
  const auto certified = DroneCoverageTestPeer::certify(*node, sampled);
  ASSERT_GE(certified.size(), 2u);
  EXPECT_GT((certified.back().head<2>()-current.head<2>()).norm(), .1);
  EXPECT_EQ(graph.portals().size(), 2u);
  EXPECT_EQ(graph.trail().size(), actual.size());
  const auto home_after = DroneCoverageTestPeer::home(*node);
  ASSERT_EQ(home_before.points.size(), home_after.points.size());
  for (std::size_t i = 0; i < home_before.points.size(); ++i)
    EXPECT_TRUE(home_before.points[i].isApprox(home_after.points[i]));
}

TEST_F(DronePlanRequest, ExplorationBandDoesNotAlterGenericHomeCertificate) {
  auto node = droneNode(true);
  observeRoom(*node);
  auto& driver = PlannerNodeTestPeer::selector(*node);
  const auto stamp = node->now();
  mgg::StateVec valid = kPose;
  valid[0] += 1;
  EXPECT_TRUE(driver.explorationEndpointAdmissible(valid, stamp));
  mgg::StateVec low = kPose;
  low[2] = .45;
  const std::vector<mgg::StateVec> home_leg{kPose, low};
  // A collision-free approach can be valid for a requested home altitude
  // without qualifying as an exploration dwell endpoint.
  ASSERT_EQ(DroneCoverageTestPeer::certify(*node, home_leg).size(), 2u);
  EXPECT_FALSE(driver.explorationEndpointAdmissible(low, stamp));
}


TEST_F(DronePlanRequest, ServiceableLocalCellsPreemptUnusableHeightAndKeepFarFallback) {
  auto node = droneNode(true);
  MolaFloorProduct product(-1, 6, -1, 4, {}, {}, 1, 0, false,
      [](int, int) { return std::vector<int>{-1, 19}; });
  auto installed = product.serve();
  auto* map = installed.get();
  auto authority = product.request();
  authority.coverage_revision = mgg::CoverageRevision{"deployment:test", authority.epoch, 7, 0, 3, 1};
  map->requestSnapshot(authority);
  for (int i=0;i<400&&!map->coverageEvidence();++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  ASSERT_TRUE(map->coverageEvidence());
  PlannerNodeTestPeer::useMolaMap(*node, std::move(installed));
  pose(*node);
  ASSERT_TRUE(DroneCoverageTestPeer::homeTrail(*node, authority, {kPose.head<3>()}));
  // A prior claim leaves only the upper cell available, so the tour commits
  // there before this drone receives useful local observations.
  DroneCoverageTestPeer::claimAerialLayer(*node, 0, 2);
  const auto upper = DroneCoverageTestPeer::choose(*node);
  ASSERT_TRUE(upper);
  ASSERT_EQ(upper->z, 1);
  DroneCoverageTestPeer::claimAerialLayer(*node, 0, 1);
  observeRoom(*node);
  ASSERT_FALSE(DroneCoverageTestPeer::viewpoints(*node).empty());
  const auto usable = DroneCoverageTestPeer::choose(*node);
  ASSERT_TRUE(usable);
  EXPECT_EQ(usable->z, 0);
  EXPECT_FALSE(*usable == *upper);
  const auto response = request(*node, "serviceable", "1");
  ASSERT_EQ(response->status, response->FORWARD);
  ASSERT_EQ(response->path.size(), 2u);
  const auto& endpoint = response->path.back().position;
  EXPECT_TRUE(DroneCoverageTestPeer::admitted(*node,
      {endpoint.x, endpoint.y, endpoint.z, 0}));
  EXPECT_NE(DroneCoverageTestPeer::cell(*node, *upper)->state, mgg::CoverageState::kCovered);
  EXPECT_NE(DroneCoverageTestPeer::cell(*node, *upper)->state, mgg::CoverageState::kUnreachable);
  // Exhausting this closed local room must restore global guidance, not done.
  observeRoom(*node, true);
  ASSERT_TRUE(DroneCoverageTestPeer::viewpoints(*node).empty());
  DroneCoverageTestPeer::claimAerialLayer(*node, 0, 2);
  const auto far = DroneCoverageTestPeer::choose(*node);
  ASSERT_TRUE(far);
  EXPECT_EQ(far->z, 1);
  EXPECT_FALSE(DroneCoverageTestPeer::coverageComplete(*node));
}

TEST_F(DronePlanRequest, WithNothingOpenInItsWindowTheDroneFliesBackAlongItsTrailToAViewpointItPassed) {
  auto node = droneNode(true);
  MolaFloorProduct product(-1, 6, -1, 4);
  auto installed = product.serve();
  auto* map = installed.get();
  auto authority = product.request();
  authority.coverage_revision = mgg::CoverageRevision{"deployment:test", authority.epoch, 7, 0, 3, 1};
  map->requestSnapshot(authority);
  for (int i=0;i<400&&!map->coverageEvidence();++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  ASSERT_TRUE(map->coverageEvidence());
  PlannerNodeTestPeer::useMolaMap(*node, std::move(installed));
  // A closed room round the drone: its window holds no viewpoint. It flew
  // here along y from 30 m east, past an opening it left behind there.
  observeRoom(*node, true);
  pose(*node);
  std::vector<Eigen::Vector3d> flown;
  for (double x=30.1;x>kPose.x();x-=.5) flown.emplace_back(x,kPose.y(),kPose.z());
  flown.push_back(kPose.head<3>());
  ASSERT_TRUE(DroneCoverageTestPeer::homeTrail(*node,authority,flown));
  // Nothing in the window, nothing left behind: no goal.
  EXPECT_TRUE(request(*node,"back","0")->path.empty());
  const Eigen::Vector3d passed(30.1,kPose.y()+5,kPose.z());
  DroneCoverageTestPeer::passed(*node,{passed});
  ASSERT_TRUE(DroneCoverageTestPeer::viewpoints(*node).empty());
  const auto response=request(*node,"back","1");
  ASSERT_EQ(response->status,response->FORWARD);
  EXPECT_GT(response->goal_id,0u);
  // Along the trail, not straight at the viewpoint, 20 m of it at a time.
  ASSERT_GT(response->path.size(),3u);
  double length=0;
  for(std::size_t i=1;i<response->path.size();++i) {
    const auto& a=response->path[i-1].position;
    const auto& b=response->path[i].position;
    length+=Eigen::Vector3d(b.x-a.x,b.y-a.y,b.z-a.z).norm();
    EXPECT_NEAR(b.y,kPose.y(),1e-6);
    EXPECT_GT(b.x,a.x);
  }
  EXPECT_GT(length,19.);
  EXPECT_LT(length,22.);
  // Guidance for the drone's own local planner (no request id): the whole
  // way, the viewpoint its end, so its target does not move as it flies.
  auto guide=std::make_shared<mgg_msgs::srv::PlannerSrv::Request>();
  guide->session_id="back";
  auto whole=std::make_shared<mgg_msgs::srv::PlannerSrv::Response>();
  PlannerNodeTestPeer::dronePlan(*node,guide,whole);
  ASSERT_FALSE(whole->path.empty());
  EXPECT_NEAR(whole->path.back().position.x,passed.x(),1e-6);
  EXPECT_NEAR(whole->path.back().position.y,passed.y(),1e-6);
  // A robot covers the viewpoint (its trail runs through it): forgotten,
  // and with nothing else left there is no goal.
  DroneCoverageTestPeer::visited(*node,{{passed.x(),passed.y()}});
  const auto none=request(*node,"back","2");
  EXPECT_TRUE(none->path.empty());
}
} // namespace mgg_ros

namespace mgg_ros {
TEST_F(DronePlanRequest, WallFeedbackUsesActualServiceAdmissionAfterCancellation) {
  auto node=droneNode(true);
  MolaFloorProduct product(-1,14,-1,4);
  auto installed=product.serve(); auto* map=installed.get();
  auto authority=product.request();
  authority.coverage_revision=mgg::CoverageRevision{"deployment:test",authority.epoch,7,0,3,1};
  map->requestSnapshot(authority);
  for(int i=0;i<400 && !map->coverageEvidence();++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  ASSERT_TRUE(map->coverageEvidence());
  PlannerNodeTestPeer::useMolaMap(*node,std::move(installed));
  ASSERT_TRUE(DroneCoverageTestPeer::homeTrail(*node,authority,{kPose.head<3>()}));
  observeRoom(*node);
  DroneCoverageTestPeer::cancelBeforeAdmission(*node);
  pose(*node);
  const auto response=DroneCoverageTestPeer::service(*node);
  ASSERT_EQ(response->status,response->FORWARD);
  ASSERT_FALSE(response->path.empty());
  const auto cell=DroneCoverageTestPeer::selectedCell(*node);
  ASSERT_TRUE(cell);
  DroneCoverageTestPeer::attempt(*node,{{"session_id",response->session_id},
      {"request_id",response->request_id},{"goal_id",response->goal_id},
      {"terminal",false},{"reason","adapter_preflight_wall_refusal"}});
  const auto* blocked=DroneCoverageTestPeer::cell(*node,*cell);
  ASSERT_TRUE(blocked);
  EXPECT_TRUE(blocked->failures[3].blocked);
  EXPECT_FALSE(blocked->failures[3].complete);
  EXPECT_FALSE(DroneCoverageTestPeer::committed(*node));
  EXPECT_FALSE(DroneCoverageTestPeer::coverageComplete(*node));
}
TEST(GroundExplored, ExploredOnlyWithoutFrontierInTheObservedCellsAround) {
  mgg::CoverageEvidence evidence;
  const auto cell = [&](std::int64_t x, std::int64_t y, std::uint64_t frontier) {
    auto& c = evidence.cells[{x, y, 0, mgg::CoverageLayer::kGround}];
    c.observed_voxels = 10;
    c.frontier_voxels = frontier;
  };
  const Eigen::Vector3d at(1, 1, 0);  // ground cell (0, 0)
  EXPECT_FALSE(mgg::groundExplored(evidence, at));  // nothing observed
  cell(0, 0, 0);
  cell(5, 5, 3);  // far away: not a neighbour
  EXPECT_TRUE(mgg::groundExplored(evidence, at));
  cell(-1, 1, 2);
  EXPECT_FALSE(mgg::groundExplored(evidence, at));
  EXPECT_FALSE(mgg::groundExplored(evidence, Eigen::Vector3d(-6, -6, 0)));
}

TEST_F(DronePlanRequest, VisitedFilterIs3DAwareForDropsAndChimneys) {
  auto node = droneNode(true);
  MolaFloorProduct product(-1, 6, -1, 4);
  auto installed = product.serve();
  auto* map = installed.get();
  auto authority = product.request();
  authority.coverage_revision = mgg::CoverageRevision{"deployment:test", authority.epoch, 7, 0, 3, 1};
  map->requestSnapshot(authority);
  for (int i = 0; i < 400 && !map->coverageEvidence(); ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  ASSERT_TRUE(map->coverageEvidence());
  PlannerNodeTestPeer::useMolaMap(*node, std::move(installed));
  // Record a 3D trail at z = 1.5 m covering (2, 0), followed by 2 recent points.
  DroneCoverageTestPeer::visited3D(
      *node, {{0.0, 0.0, 1.5}, {2.0, 0.0, 1.5}, {4.0, 0.0, 1.5}, {6.0, 0.0, 1.5}});
  const auto trail3d = DroneCoverageTestPeer::droneTrail3D(*node);
  ASSERT_EQ(trail3d->size(), 2u);
  EXPECT_NEAR((*trail3d)[1].x(), 2.0, 1e-6);
  EXPECT_NEAR((*trail3d)[1].z(), 1.5, 1e-6);
}

TEST_F(DronePlanRequest, FollowRouteUsesLiftedGroundPeerTrailsInsteadOfWallShortcut) {
  auto node = droneNode(true);
  MolaFloorProduct product(-10, 10, -4, 4, {}, {}, 1, 0, false,
                           [](int, int) { return std::vector<int>{6}; });
  auto provider = product.serve();
  auto authority = product.request();
  authority.coverage_revision =
      mgg::CoverageRevision{"deployment:test", authority.epoch, 7, 0, 3, 1};
  provider->requestSnapshot(authority);
  for (int i = 0; i < 400 && !provider->coverageEvidence(); ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  ASSERT_TRUE(provider->coverageEvidence());
  PlannerNodeTestPeer::useMolaMap(*node, std::move(provider));
  PlannerNodeTestPeer::serveMap(*node, authority.component_id, authority.epoch);
  observeRoom(*node);

  // Drone flew an upper corridor along x in [-2, 4] at y = 0, z = kPose.z().
  std::vector<Eigen::Vector3d> flown;
  for (double x = 4.0; x >= kPose.x(); x -= 0.5)
    flown.emplace_back(x, kPose.y(), kPose.z());
  ASSERT_TRUE(DroneCoverageTestPeer::homeTrail(*node, authority, flown, true));
  pose(*node);

  // Ground peer drove from near (4, 0) around a corridor to y = 10.4 and down a
  // ramp to z = ground_z0 - 6.0 with sparse 3.4 m steps (matching live trails).
  nlohmann::json peer_trail = nlohmann::json::array();
  nlohmann::json peer_z = nlohmann::json::array();
  const double ground_z0 = kPose.z() - 1.0;
  const std::vector<Eigen::Vector3d> ground_pts{
      {4.0, 0.2, ground_z0},    {7.4, 0.2, ground_z0},
      {10.8, 0.2, ground_z0},   {10.8, 3.6, ground_z0},
      {10.8, 7.0, ground_z0 - 1.5}, {10.8, 10.4, ground_z0 - 3.0},
      {7.4, 10.4, ground_z0 - 4.5}, {4.0, 10.4, ground_z0 - 6.0},
      {0.6, 10.4, ground_z0 - 6.0}, {-2.8, 10.4, ground_z0 - 6.0}};
  for (const auto& pt : ground_pts) {
    peer_trail.push_back({pt.x(), pt.y()});
    peer_z.push_back(pt.z());
  }
  nlohmann::json snap = {
      {"version", 1},
      {"source_robot", 2},
      {"robot_type", 0},
      {"boot", 12345},
      {"sequence", 1},
      {"deployment_frame", "deployment:test"},
      {"component_id", authority.component_id},
      {"geometry_revision", authority.geometry_revision},
      {"evidence", {{"map_epoch", authority.epoch},
                    {"map_revision", 2},
                    {"solution_order", {7, 3}},
                    {"solution_origin", 1}}},
      {"offers", nlohmann::json::array()},
      {"results", nlohmann::json::array()},
      {"trail", peer_trail},
      {"trail_z", peer_z}};
  DroneCoverageTestPeer::peerState(*node, snap);

  // Operator clicks a waypoint on the lower-level ground-explored corridor.
  const Eigen::Vector3d clicked(-3.0, 10.4, ground_z0 - 6.0 + 1.0);
  mgg_msgs::msg::GlobalGuidance received;
  auto sub = node->create_subscription<mgg_msgs::msg::GlobalGuidance>(
      "global_guidance", rclcpp::QoS(1).reliable().transient_local(),
      [&](mgg_msgs::msg::GlobalGuidance::ConstSharedPtr m) { received = *m; });
  DroneCoverageTestPeer::objectiveGuidance(*node, "follow-ground-peer", clicked);
  for (int i = 0; i < 40 && received.route.empty(); ++i) {
    rclcpp::spin_some(node);
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  ASSERT_GE(received.route.size(), 8u);
  // Route must travel east to x ~= 10.8 around the corridor rather than
  // cutting straight north through the wall at x ~= 0.
  bool went_around = false;
  for (const auto& pt : received.route)
    if (pt.x > 9.5) went_around = true;
  EXPECT_TRUE(went_around);
  EXPECT_NEAR(received.route.back().x, clicked.x(), 1e-6);
  EXPECT_NEAR(received.route.back().y, clicked.y(), 1e-6);
  EXPECT_NEAR(received.route.back().z, clicked.z(), 1e-6);
}
}
