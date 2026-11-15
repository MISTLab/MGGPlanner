#define MGG_DRONE_PLAN_REQUEST_FIXTURE_ONLY
#include "test_planner_node.cpp"

namespace mgg_ros {
struct CoverageRoutesTestPeer {
  static std::uint64_t setup(PlannerNode& node, const mgg::MolaSnapshotRequest& authority) {
    const auto evidence = node.mola_map_->coverageEvidence();
    node.coverage_skeleton_ = std::make_unique<mgg::CoverageSkeleton>(
        evidence->revision, mgg::CoverageLayer::kGround);
    node.coverage_skeleton_poses_ = {{1, Eigen::Isometry3d::Identity()}};
    node.coverage_skeleton_->applySolution(evidence->revision, node.coverage_skeleton_poses_);
    node.coverage_skeleton_->appendTrail({{1, {.5, .5, .5}}}, evidence->revision);
    node.coverage_skeleton_request_ = authority;
    node.coverage_skeleton_evidence_ = evidence;
    node.coverage_skeleton_ready_ = true;
    mgg_msgs::srv::SetLocalPlannerMode::Request mode;
    mode.mode = mode.EXPLORE;
    mode.session_id = "session";
    mode.request_id = "request";
    node.guidance_.setMode(mode);
    geometry_msgs::msg::Point goal;
    goal.x = 8.5; goal.y = goal.z = .5;
    const auto message = node.guidance_.message({goal}, false, "world", "test", node.now());
    node.rememberCoverageGuidance(message);
    return message.sequence_id;
  }
  static void receive(PlannerNode& node, const mgg_msgs::msg::LocalPath& path) {
    node.onCoverageLocalPath(std::make_shared<mgg_msgs::msg::LocalPath>(path));
  }
  static const auto& skeleton(const PlannerNode& node) { return *node.coverage_skeleton_; }
  static void transform(PlannerNode& node, const geometry_msgs::msg::TransformStamped& transform) {
    node.tf_buffer_->setTransform(transform, "test", true);
  }
  static auto heading(const PlannerNode& node) { return node.coverageHeading(); }
};
namespace {
struct RouteRig {
  MolaFloorProduct product{-1, 14, -1, 4};
  std::shared_ptr<PlannerNode> node = makeNode("coverage_routes");
  mgg::MolaMap* map = nullptr;
  mgg::MolaSnapshotRequest authority;
  mgg_msgs::msg::LocalPath path;
  RouteRig() {
    auto installed = product.serve();
    map = installed.get();
    authority = product.request();
    authority.coverage_revision = mgg::CoverageRevision{"deployment:test", authority.epoch, 7, 0, 3, 1};
    map->requestSnapshot(authority);
    for (int i = 0; i < 400 && !map->coverageEvidence(); ++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    EXPECT_TRUE(map->coverageEvidence());
    PlannerNodeTestPeer::useMolaMap(*node, std::move(installed));
    path.guidance_sequence_id = CoverageRoutesTestPeer::setup(*node, authority);
    path.header.frame_id = "world";
    path.header.stamp = node->now();
    path.session_id = "session"; path.request_id = "request";
    path.epoch = 1; path.sequence_id = 1; path.map_revision = 1;
    path.kind = path.START;
    for (double x : {.5, 4.5, 8.5}) {
      geometry_msgs::msg::Pose pose;
      pose.position.x = x; pose.position.y = pose.position.z = .5;
      pose.orientation.w = 1;
      path.poses.push_back(pose);
      path.reverse.push_back(false);
    }
  }
};
}  // namespace
using PlannerCoverageRoutes = PlannerNodeTest;
TEST_F(PlannerCoverageRoutes, CertifiedLocalPathAddsPassageOnceWithoutCreatingHomeHistory) {
  RouteRig rig;
  CoverageRoutesTestPeer::receive(*rig.node, rig.path);
  const auto& skeleton = CoverageRoutesTestPeer::skeleton(*rig.node);
  ASSERT_EQ(skeleton.portals().size(), 3u);
  const auto source = skeleton.portal({1, {.5, .5, .5}});
  const auto target = skeleton.portal({1, {8.5, .5, .5}});
  ASSERT_TRUE(source); ASSERT_TRUE(target);
  EXPECT_EQ(skeleton.route(*source, *target).status, mgg::CoverageRouteStatus::kReached);
  EXPECT_EQ(skeleton.trail().size(), 1u); // A certificate is not actual flight/driving history.
  auto replay = rig.path;
  replay.poses.push_back(replay.poses.back());
  replay.poses.back().position.x = 12.5;
  replay.reverse.push_back(false);
  CoverageRoutesTestPeer::receive(*rig.node, replay);
  EXPECT_EQ(skeleton.portals().size(), 3u); // Duplicate sequence cannot add new geometry.
}
TEST_F(PlannerCoverageRoutes, WrongIdentityStaleStampAndMissingFrameCannotAddPassages) {
  RouteRig rig;
  auto reject = [&](const auto& path) {
    CoverageRoutesTestPeer::receive(*rig.node, path);
    EXPECT_EQ(CoverageRoutesTestPeer::skeleton(*rig.node).portals().size(), 1u);
  };
  auto wrong = rig.path; wrong.session_id = "old-session"; reject(wrong);
  wrong = rig.path; wrong.request_id = "old-request"; reject(wrong);
  wrong = rig.path; ++wrong.guidance_sequence_id; reject(wrong);
  wrong = rig.path; wrong.header.frame_id = "unavailable-frame"; reject(wrong);
  wrong = rig.path; wrong.header.stamp = rig.node->now() - rclcpp::Duration::from_seconds(3); reject(wrong);
  wrong = rig.path; wrong.poses.back().position.x = std::numeric_limits<double>::quiet_NaN(); reject(wrong);
  wrong = rig.path; wrong.reverse.clear(); reject(wrong);
}
TEST_F(PlannerCoverageRoutes, FullSolutionHandoverRejectsPriorGuidanceCertificate) {
  RouteRig rig;
  auto changed = rig.authority;
  ++changed.coverage_revision->solution_optimizer;
  rig.map->requestSnapshot(changed);
  CoverageRoutesTestPeer::receive(*rig.node, rig.path);
  EXPECT_EQ(CoverageRoutesTestPeer::skeleton(*rig.node).portals().size(), 1u);
}
TEST_F(PlannerCoverageRoutes, CaptureFrameTransformPlacesCertifiedRoute) {
  RouteRig rig;
  geometry_msgs::msg::TransformStamped transform;
  transform.header.frame_id = "world";
  transform.child_frame_id = "local_odom";
  transform.header.stamp = rig.path.header.stamp;
  transform.transform.translation.x = 4;
  transform.transform.rotation.w = 1;
  CoverageRoutesTestPeer::transform(*rig.node, transform);
  rig.path.header.frame_id = "local_odom";
  for (auto& pose : rig.path.poses) pose.position.x -= 4;
  CoverageRoutesTestPeer::receive(*rig.node, rig.path);
  EXPECT_TRUE(CoverageRoutesTestPeer::skeleton(*rig.node).portal({1, {8.5, .5, .5}}));
}
TEST_F(PlannerCoverageRoutes, APathAnsweringNoTargetStillTellsWhereTheRobotIsHeading) {
  RouteRig rig;
  const Eigen::Vector2d end(8.5, .5);
  // Another session's path says nothing of this one.
  auto wrong = rig.path;
  wrong.session_id = "old-session";
  CoverageRoutesTestPeer::receive(*rig.node, wrong);
  auto heading = CoverageRoutesTestPeer::heading(*rig.node);
  EXPECT_TRUE(!heading || (*heading - end).norm() > 1);
  // Roaming, the path answers guidance that set no target: no passage is
  // added for it, but its end is where the robot is heading.
  ++rig.path.guidance_sequence_id;
  CoverageRoutesTestPeer::receive(*rig.node, rig.path);
  EXPECT_EQ(CoverageRoutesTestPeer::skeleton(*rig.node).portals().size(), 1u);
  heading = CoverageRoutesTestPeer::heading(*rig.node);
  ASSERT_TRUE(heading);
  EXPECT_NEAR((*heading - end).norm(), 0, 1e-6);
}
}  // namespace mgg_ros
