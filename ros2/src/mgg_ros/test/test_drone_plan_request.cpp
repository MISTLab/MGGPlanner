#define MGG_DRONE_PLAN_REQUEST_FIXTURE_ONLY
#include "test_planner_node.cpp"
#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <nlohmann/json.hpp>
#include <sstream>

namespace mgg_ros {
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
      rclcpp::Parameter("exploration_architecture", "v2"),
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
TEST_F(DronePlanRequest, UnavailableCoverage) {
  auto node = droneNode(true);
  observeRoom(*node, true);
  auto res = request(*node);
  EXPECT_NE(res->status, PlannerNode::kStatusComplete);
  EXPECT_EQ(res->status, PlannerNode::kStatusNoPath);
  EXPECT_EQ(PlannerNodeTestPeer::selector(*node).status().status, "no_local_target");
}
TEST_F(DronePlanRequest, V2Bypass) {
  auto node = droneNode();
  // No local scan/goal: exercise the tour with a 45 m frontier and the
  // legacy 1 m reach cap. A greedy fallback must not mask a capped tour.
  PlannerNodeTestPeer::observeFreeBox(*node, {23, 0, 2}, {50, 5, 5});
  pose(*node);
  PlannerNodeTestPeer::droneFarGraph(*node);
  auto res = request(*node);
  EXPECT_EQ(res->status, res->FORWARD);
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
