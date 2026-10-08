#include <gtest/gtest.h>
#include "mgg_ros/global_guidance.h"
#include "mgg_ros/local_planning_core.h"
#include "local_planner_scene.h"

TEST(GlobalGuidance, TargetAndComplete) {
  mgg::GlobalGuidance guidance;
  mgg_msgs::srv::SetLocalPlannerMode::Request mode;
  mode.mode = mode.EXPLORE;
  mode.session_id = "mode-session";
  mode.request_id = "request";
  ASSERT_TRUE(guidance.setMode(mode));
  std::vector<geometry_msgs::msg::Point> global_route(2);
  global_route.back().x = 12;
  builtin_interfaces::msg::Time stamp;
  stamp.sec = 12;
  stamp.nanosec = 500;
  const auto target = guidance.message(global_route, false, "world", "target", stamp);
  EXPECT_EQ(target.header.stamp, stamp);
  EXPECT_EQ(target.route, global_route);
  EXPECT_EQ(target.target, global_route.back());
  EXPECT_EQ(target.kind, target.TARGET);
  EXPECT_EQ(target.session_id, mode.session_id);
  const auto done = guidance.message({}, true, "world", "exhausted", stamp);
  EXPECT_EQ(done.kind, done.COMPLETE);
  EXPECT_GT(done.sequence_id, target.sequence_id);
  EXPECT_TRUE(done.route.empty());
}

TEST(GlobalGuidance, StatusIdentityAndMode) {
  mgg::GlobalGuidance guidance;
  mgg_msgs::srv::SetLocalPlannerMode::Request mode;
  mode.mode = mode.EXPLORE;
  mode.session_id = "new";
  mode.request_id = "latest";
  ASSERT_TRUE(guidance.setMode(mode));
  builtin_interfaces::msg::Time stamp;
  stamp.sec = 12;
  stamp.nanosec = 500;
  const auto target = guidance.message(std::vector<geometry_msgs::msg::Point>(2),
                                       false, "world", "target", stamp);
  mgg_msgs::msg::LocalPlannerStatus status;
  status.stamp = stamp;
  status.status = status.BLOCKED;
  status.session_id = "old";
  status.request_id = mode.request_id;
  EXPECT_FALSE(guidance.setsTargetAside(status));
  status.session_id = mode.session_id;
  status.request_id = "old-request";
  EXPECT_FALSE(guidance.setsTargetAside(status));
  status.request_id = mode.request_id;
  EXPECT_FALSE(guidance.setsTargetAside(status));  // no attempted target identity
  status.guidance_sequence_id = target.sequence_id;
  // Even an identified status from before this TARGET cannot reject it.
  status.stamp.nanosec = stamp.nanosec - 1;
  EXPECT_FALSE(guidance.setsTargetAside(status));
  status.stamp.sec = stamp.sec - 1;
  status.stamp.nanosec = 999999999;
  EXPECT_FALSE(guidance.setsTargetAside(status));
  status.stamp = stamp;
  EXPECT_TRUE(guidance.setsTargetAside(status));
  ++status.stamp.sec;
  EXPECT_TRUE(guidance.setsTargetAside(status));
  status.guidance_sequence_id = target.sequence_id + 1;
  EXPECT_FALSE(guidance.setsTargetAside(status));
  status.guidance_sequence_id = target.sequence_id;
  EXPECT_TRUE(guidance.setsTargetAside(status));
  status.status = status.NO_LOCAL_TARGET;
  EXPECT_FALSE(guidance.setsTargetAside(status));
  status.status = status.WAITING_FOR_MAP;
  EXPECT_FALSE(guidance.setsTargetAside(status));
  mode.mode = mode.IDLE;
  ASSERT_TRUE(guidance.setMode(mode));
  status.status = status.BLOCKED;
  EXPECT_FALSE(guidance.setsTargetAside(status));
  mode.mode = 99;
  EXPECT_FALSE(guidance.setMode(mode));
}

TEST(GlobalGuidance, WaitingStatusCannotRejectANewTargetAtTheSameClockTick) {
  mgg::GlobalGuidance guidance;
  mgg_msgs::srv::SetLocalPlannerMode::Request mode;
  mode.mode = mode.EXPLORE;
  mode.session_id = "runtime23-session";
  mode.request_id = "runtime23-request";
  ASSERT_TRUE(guidance.setMode(mode));
  builtin_interfaces::msg::Time stamp;
  stamp.sec = 65;
  stamp.nanosec = 200000000;
  geometry_msgs::msg::Point point;
  point.x = 2.5; point.y = -0.9; point.z = 0.1;
  const auto first = guidance.message({point}, false, "robot_0/odom", "target", stamp);
  ASSERT_NE(first.sequence_id, 0u);
  mgg_msgs::msg::LocalPlannerStatus waiting;
  waiting.session_id = mode.session_id;
  waiting.request_id = mode.request_id;
  waiting.status = waiting.BLOCKED;
  waiting.reason = "waiting for global target";
  waiting.stamp = stamp;
  waiting.guidance_sequence_id = 0;
  EXPECT_FALSE(guidance.setsTargetAside(waiting));
  ++waiting.stamp.sec; // Delayed arrival/newer timestamp cannot invent attribution.
  EXPECT_FALSE(guidance.setsTargetAside(waiting));
  waiting.guidance_sequence_id = first.sequence_id;
  waiting.reason = "no complete local route";
  EXPECT_TRUE(guidance.setsTargetAside(waiting));
  point.x = -2.3; point.y = -1.7; point.z = 0.5;
  const auto second = guidance.message({point}, false, "robot_0/odom", "target", stamp);
  EXPECT_NE(first.sequence_id, second.sequence_id);
  EXPECT_FALSE(guidance.setsTargetAside(waiting)); // Previous target, same session.
  waiting.guidance_sequence_id = second.sequence_id;
  EXPECT_TRUE(guidance.setsTargetAside(waiting));
  waiting.request_id = "previous-request";
  EXPECT_FALSE(guidance.setsTargetAside(waiting));
  waiting.request_id = mode.request_id;
  waiting.session_id = "previous-session";
  EXPECT_FALSE(guidance.setsTargetAside(waiting));
}

TEST(GlobalGuidance, LocalProducerEchoesAcceptedTargetAndClearsOnNewSession) {
  mgg::LocalPlanningCore core(mgg_test::sceneParams());
  mgg::LocalModeRequest mode;
  mode.mode = mgg::LocalMode::kExplore;
  mode.session_id = "session";
  mode.request_id = "request";
  ASSERT_TRUE(core.setMode(mode).accepted);
  EXPECT_EQ(core.guidanceSequenceId(), 0u);
  mgg::LocalGuidance target;
  target.session_id = mode.session_id;
  target.sequence_id = 23;
  target.kind = mgg::GuidanceKind::kTarget;
  target.target = Eigen::Vector3d(2.5, -.9, .1);
  core.setGuidance(target);
  // This accessor is unconditionally copied into every runPlan status.
  EXPECT_EQ(core.guidanceSequenceId(), target.sequence_id);
  auto foreign = target;
  foreign.session_id = "future-session";
  foreign.sequence_id = 99;
  core.setGuidance(foreign);
  EXPECT_EQ(core.guidanceSequenceId(), target.sequence_id);
  mode.session_id = "unrelated-new-session";
  ASSERT_TRUE(core.setMode(mode).accepted);
  EXPECT_EQ(core.guidanceSequenceId(), 0u);
}
