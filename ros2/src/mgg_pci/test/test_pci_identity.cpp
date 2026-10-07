#include <chrono>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#include <gtest/gtest.h>
#include <mgg_msgs/msg/identified_path.hpp>
#include <mgg_msgs/srv/pci_identified_trigger.hpp>
#include <nlohmann/json.hpp>

#include "mgg_pci/pci_node.h"

namespace mgg_pci {
struct PciIdentityTestPeer {
  static bool planningIdle(PciNode& node) {
    std::lock_guard<std::mutex> lock(node.mutex_);
    return !node.planning_in_progress_;
  }
};
}  // namespace mgg_pci

namespace {
using namespace std::chrono_literals;
using Planner = mgg_msgs::srv::PlannerSrv;
using Trigger = mgg_msgs::srv::PciIdentifiedTrigger;

class PciIdentity : public testing::Test {
 protected:
  void SetUp() override {
    auto options = rclcpp::NodeOptions().arguments(
        {"--ros-args", "-r", "__ns:=/" + std::string(
            testing::UnitTest::GetInstance()->current_test_info()->name())});
    peer = std::make_shared<rclcpp::Node>("peer", options);
    pci = std::make_shared<mgg_pci::PciNode>(options.parameter_overrides({
        rclcpp::Parameter("external_path_execution", true),
        rclcpp::Parameter("auto_period_sec", 0.05),
        rclcpp::Parameter("empty_plan_retry_initial_sec", 0.1),
        rclcpp::Parameter("empty_plan_retry_max_sec", 0.1)}));
    group = peer->create_callback_group(rclcpp::CallbackGroupType::Reentrant);
    planner = peer->create_service<Planner>("mggplanner",
        [this](Planner::Request::SharedPtr req, Planner::Response::SharedPtr res) {
          std::unique_lock<std::mutex> lock(mutex);
          requests.push_back(*req);
          changed.notify_all();
          changed.wait(lock, [&] { return !delay_first || requests.size() != 1 || release; });
          res->session_id = wrong_session ? "foreign" : req->session_id;
          res->request_id = req->request_id;
          res->goal_id = 42;
          res->status = Planner::Response::FORWARD;
          if (!empty_first || requests.size() != 1) {
            geometry_msgs::msg::Pose pose;
            pose.position.x = vertical_goal ? 0.0 : 3.0;
            pose.position.z = vertical_goal ? goal_height : 0.0;
            pose.orientation.w = 1.0;
            res->path.push_back(pose);
          }
        }, rclcpp::ServicesQoS(), group);
    identified_sub = peer->create_subscription<mgg_msgs::msg::IdentifiedPath>(
        "command_path_identified", rclcpp::QoS(1).transient_local(),
        [this](mgg_msgs::msg::IdentifiedPath::ConstSharedPtr msg) {
          std::lock_guard<std::mutex> lock(mutex);
          identified.push_back(*msg);
          changed.notify_all();
        });
    path_sub = peer->create_subscription<nav_msgs::msg::Path>(
        "command_path", rclcpp::QoS(1).transient_local(),
        [this](nav_msgs::msg::Path::ConstSharedPtr msg) {
          std::lock_guard<std::mutex> lock(mutex);
          paths.push_back(*msg);
          changed.notify_all();
        });
    status_sub = peer->create_subscription<std_msgs::msg::String>(
        "status", rclcpp::QoS(1).transient_local(),
        [this](std_msgs::msg::String::ConstSharedPtr msg) {
          std::lock_guard<std::mutex> lock(mutex);
          statuses.push_back(nlohmann::json::parse(msg->data));
          changed.notify_all();
        });
    trigger = peer->create_client<Trigger>("pci_trigger_identified");
    replan = peer->create_client<Trigger>("pci_replan_identified");
    legacy = peer->create_client<std_srvs::srv::Trigger>("pci_trigger");
    executor = std::make_unique<rclcpp::executors::MultiThreadedExecutor>(
        rclcpp::ExecutorOptions(), 6);
    executor->add_node(peer);
    executor->add_node(pci);
    spinner = std::thread([this] { executor->spin(); });
    ASSERT_TRUE(trigger->wait_for_service(3s));
    ASSERT_TRUE(replan->wait_for_service(3s));
    ASSERT_TRUE(legacy->wait_for_service(3s));
  }

  void stopAndDrain() {
    // Stop retry scheduling before canceling the executor. A request recorded
    // by the fake planner has not necessarily reached PCI's response callback.
    auto stop = peer->create_client<std_srvs::srv::Trigger>("pci_stop");
    EXPECT_TRUE(stop->wait_for_service(3s));
    auto stopped = stop->async_send_request(
        std::make_shared<std_srvs::srv::Trigger::Request>());
    EXPECT_EQ(stopped.wait_for(4s), std::future_status::ready);
    {
      std::lock_guard<std::mutex> lock(mutex);
      release = true;
      changed.notify_all();
    }
    const auto deadline = std::chrono::steady_clock::now() + 4s;
    while (!mgg_pci::PciIdentityTestPeer::planningIdle(*pci) &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(1ms);
    }
    EXPECT_TRUE(mgg_pci::PciIdentityTestPeer::planningIdle(*pci));
  }

  void TearDown() override {
    stopAndDrain();
    executor->cancel();
    spinner.join();
  }

  Trigger::Request::SharedPtr request(std::string session = "s1",
                                    std::string id = "7", bool continuation = true) {
    auto req = std::make_shared<Trigger::Request>();
    req->session_id = session;
    req->request_id = id;
    req->continuation = continuation;
    return req;
  }

  void publishOdometry() {
    auto publisher = peer->create_publisher<nav_msgs::msg::Odometry>("odometry", 10);
    nav_msgs::msg::Odometry odom;
    odom.pose.pose.orientation.w = 1.0;
    for (int n = 0; n < 10; ++n) {
      publisher->publish(odom);
      std::this_thread::sleep_for(20ms);
    }
  }

  bool wait(const std::function<bool()>& predicate) {
    std::unique_lock<std::mutex> lock(mutex);
    return changed.wait_for(lock, 4s, predicate);
  }

  std::shared_ptr<rclcpp::Node> peer;
  std::shared_ptr<mgg_pci::PciNode> pci;
  rclcpp::CallbackGroup::SharedPtr group;
  rclcpp::Service<Planner>::SharedPtr planner;
  rclcpp::Client<Trigger>::SharedPtr trigger, replan;
  rclcpp::Client<std_srvs::srv::Trigger>::SharedPtr legacy;
  rclcpp::Subscription<mgg_msgs::msg::IdentifiedPath>::SharedPtr identified_sub;
  rclcpp::Subscription<nav_msgs::msg::Path>::SharedPtr path_sub;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr status_sub;
  std::unique_ptr<rclcpp::executors::MultiThreadedExecutor> executor;
  std::thread spinner;
  std::mutex mutex;
  std::condition_variable changed;
  bool vertical_goal = false;
  double goal_height = 2.0;
  bool delay_first = false, release = false, empty_first = false, wrong_session = false;
  std::vector<Planner::Request> requests;
  std::vector<mgg_msgs::msg::IdentifiedPath> identified;
  std::vector<nav_msgs::msg::Path> paths;
  std::vector<nlohmann::json> statuses;
};

TEST_F(PciIdentity, StopDrainsOutstandingResponseWithoutPublishingIt) {
  {
    std::lock_guard<std::mutex> lock(mutex);
    delay_first = true;
  }
  auto reply = trigger->async_send_request(request());
  ASSERT_TRUE(wait([&] { return requests.size() == 1; }));
  stopAndDrain();
  ASSERT_EQ(reply.wait_for(4s), std::future_status::ready);
  EXPECT_FALSE(reply.get()->success);
  std::lock_guard<std::mutex> lock(mutex);
  for (const auto& path : paths) EXPECT_TRUE(path.poses.empty());
  for (const auto& path : identified) EXPECT_TRUE(path.poses.empty());
}

TEST_F(PciIdentity, VerticalProgress) {
  publishOdometry();
  {
    std::lock_guard<std::mutex> lock(mutex);
    vertical_goal = true;
  }
  auto reply = trigger->async_send_request(request());
  ASSERT_EQ(reply.wait_for(4s), std::future_status::ready);
  ASSERT_TRUE(wait([&] { return !identified.empty() && !paths.empty(); }));
  std::lock_guard<std::mutex> lock(mutex);
  EXPECT_DOUBLE_EQ(identified.back().poses.back().pose.position.z, 2.0);
}

TEST_F(PciIdentity, SmallVerticalGoalDoesNotMakeProgress) {
  publishOdometry();
  {
    std::lock_guard<std::mutex> lock(mutex);
    vertical_goal = true;
    goal_height = 0.1;
  }
  auto reply = trigger->async_send_request(request());
  ASSERT_EQ(reply.wait_for(4s), std::future_status::ready);
  ASSERT_TRUE(wait([&] { return requests.size() >= 2; }));
  std::lock_guard<std::mutex> lock(mutex);
  EXPECT_TRUE(identified.empty());
  EXPECT_TRUE(paths.empty());
}

TEST_F(PciIdentity, LegacyVerticalGoalDoesNotMakeProgress) {
  publishOdometry();
  {
    std::lock_guard<std::mutex> lock(mutex);
    vertical_goal = true;
  }
  auto reply = legacy->async_send_request(std::make_shared<std_srvs::srv::Trigger::Request>());
  ASSERT_EQ(reply.wait_for(4s), std::future_status::ready);
  ASSERT_TRUE(wait([&] { return requests.size() >= 2; }));
  std::lock_guard<std::mutex> lock(mutex);
  EXPECT_TRUE(identified.empty());
  EXPECT_TRUE(paths.empty());
}

TEST_F(PciIdentity, ForwardsIdentityToPlanner) {
  auto reply = trigger->async_send_request(request());
  ASSERT_EQ(reply.wait_for(4s), std::future_status::ready);
  EXPECT_TRUE(reply.get()->success);
  std::lock_guard<std::mutex> lock(mutex);
  ASSERT_EQ(requests.size(), 1u);
  EXPECT_EQ(requests[0].session_id, "s1");
  EXPECT_EQ(requests[0].request_id, "7");
  EXPECT_TRUE(requests[0].continuation);
}

TEST_F(PciIdentity, PublishesIdentifiedPath) {
  auto reply = trigger->async_send_request(request());
  ASSERT_EQ(reply.wait_for(4s), std::future_status::ready);
  EXPECT_EQ(reply.get()->request_id, "7");
  ASSERT_TRUE(wait([&] { return !identified.empty() && !paths.empty() &&
      !statuses.empty() && statuses.back()["state"] == "exploring"; }));
  std::lock_guard<std::mutex> lock(mutex);
  EXPECT_EQ(identified.back().session_id, "s1");
  EXPECT_EQ(identified.back().request_id, "7");
  EXPECT_EQ(identified.back().goal_id, 42u);
  EXPECT_TRUE(identified.back().continuation);
  EXPECT_EQ(identified.back().header, paths.back().header);
  EXPECT_EQ(identified.back().poses, paths.back().poses);
  EXPECT_EQ(statuses.back()["session_id"], "s1");
  EXPECT_EQ(statuses.back()["request_id"], "7");
}

TEST_F(PciIdentity, DropsSupersededResponse) {
  {
    std::lock_guard<std::mutex> lock(mutex);
    delay_first = true;
  }
  auto old = trigger->async_send_request(request());
  ASSERT_TRUE(wait([&] { return requests.size() == 1; }));
  auto latest = trigger->async_send_request(request("s2", "1", false));
  ASSERT_EQ(latest.wait_for(4s), std::future_status::ready);
  {
    std::lock_guard<std::mutex> lock(mutex);
    release = true;
    changed.notify_all();
  }
  ASSERT_EQ(old.wait_for(4s), std::future_status::ready);
  ASSERT_TRUE(wait([&] { return !identified.empty() && !paths.empty(); }));
  std::lock_guard<std::mutex> lock(mutex);
  EXPECT_EQ(paths.size(), 1u);
  for (const auto& path : identified) EXPECT_EQ(path.session_id, "s2");
}

TEST_F(PciIdentity, RetryKeepsLatestIdentity) {
  {
    std::lock_guard<std::mutex> lock(mutex);
    empty_first = true;
  }
  auto reply = trigger->async_send_request(request());
  ASSERT_EQ(reply.wait_for(4s), std::future_status::ready);
  ASSERT_TRUE(wait([&] { return requests.size() >= 2 && !identified.empty(); }));
  std::lock_guard<std::mutex> lock(mutex);
  EXPECT_TRUE(requests[0].continuation);
  EXPECT_EQ(requests[1].session_id, "s1");
  EXPECT_EQ(requests[1].request_id, "7");
  EXPECT_FALSE(requests[1].continuation);
  EXPECT_FALSE(identified.back().continuation);
}

TEST_F(PciIdentity, LegacyTriggerUnchanged) {
  auto first = trigger->async_send_request(request());
  ASSERT_EQ(first.wait_for(4s), std::future_status::ready);
  ASSERT_TRUE(wait([&] { return paths.size() == 1 && identified.size() == 1; }));
  auto reply = legacy->async_send_request(std::make_shared<std_srvs::srv::Trigger::Request>());
  ASSERT_EQ(reply.wait_for(4s), std::future_status::ready);
  EXPECT_TRUE(reply.get()->success);
  ASSERT_TRUE(wait([&] { return paths.size() == 2; }));
  std::lock_guard<std::mutex> lock(mutex);
  ASSERT_EQ(requests.size(), 2u);
  EXPECT_TRUE(requests.back().session_id.empty());
  EXPECT_TRUE(requests.back().request_id.empty());
  EXPECT_FALSE(requests.back().continuation);
  EXPECT_EQ(identified.size(), 1u);
}

TEST_F(PciIdentity, ReplanForwardsIdentity) {
  auto first = trigger->async_send_request(request("s1", "6", false));
  ASSERT_EQ(first.wait_for(4s), std::future_status::ready);
  ASSERT_TRUE(wait([&] { return identified.size() == 1; }));
  auto reply = replan->async_send_request(request());
  ASSERT_EQ(reply.wait_for(4s), std::future_status::ready);
  const auto response = reply.get();
  EXPECT_TRUE(response->success);
  EXPECT_EQ(response->request_id, "7");
  ASSERT_TRUE(wait([&] { return identified.size() == 2; }));
  std::lock_guard<std::mutex> lock(mutex);
  ASSERT_EQ(requests.size(), 2u);
  EXPECT_EQ(requests.back().request_id, "7");
  EXPECT_TRUE(requests.back().continuation);
  EXPECT_EQ(identified.back().request_id, "7");
}

TEST_F(PciIdentity, RejectsForeignResponseSession) {
  {
    std::lock_guard<std::mutex> lock(mutex);
    wrong_session = true;
  }
  auto reply = trigger->async_send_request(request());
  ASSERT_EQ(reply.wait_for(4s), std::future_status::ready);
  // Stop before the watchdog can retry; neither path topic may carry this answer.
  auto stop = peer->create_client<std_srvs::srv::Trigger>("pci_stop");
  ASSERT_TRUE(stop->wait_for_service(3s));
  auto stopped = stop->async_send_request(std::make_shared<std_srvs::srv::Trigger::Request>());
  ASSERT_EQ(stopped.wait_for(4s), std::future_status::ready);
  ASSERT_TRUE(wait([&] { return !paths.empty(); }));
  std::lock_guard<std::mutex> lock(mutex);
  for (const auto& path : paths) EXPECT_TRUE(path.poses.empty());
  for (const auto& path : identified) EXPECT_TRUE(path.poses.empty());
}
}  // namespace

int main(int argc, char** argv) {
  testing::InitGoogleTest(&argc, argv);
  rclcpp::init(argc, argv);
  const int result = RUN_ALL_TESTS();
  rclcpp::shutdown();
  return result;
}
