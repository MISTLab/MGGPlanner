// The drone viewpoint selector's ROS driver: scan pairing into its rolling
// map, odometry freshness, live exclusions through the planner's real
// callbacks, and session-scoped status.
//
// The room is the selector tests' 12 x 6 x 3 m room with only door A (the
// east wall's, y in [-0.8, 0.8]) left unknown, observed densely through the
// driver's own scan callbacks: one paired cloud and origin per ray bundle.

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <sstream>
#include <cstdarg>
#include <cstdio>
#include <rcutils/logging.h>

#include <chrono>
#include <condition_variable>
#include <cmath>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <geometry_msgs/msg/pose_array.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>

#include "mgg_ros/drone_selector_driver.h"
#include "mgg_ros/planner_node.h"

namespace mgg_ros {
struct DroneSelectorDriverTestPeer {
  static void pending(DroneSelectorDriver& driver, const Eigen::AlignedBox3d& region) {
    driver.pending_regions_ = {region};
  }
};

class PlannerNodeTestPeer {
 public:
  static rclcpp::CallbackGroup::SharedPtr plannerGroup(PlannerNode& node) {
    return node.callback_group_;
  }
  static DroneSelectorDriver* driver(PlannerNode& node) {
    return node.selector_driver_.get();
  }
  static void scoutingExclusions(PlannerNode& node,
                                 const geometry_msgs::msg::PoseArray& msg) {
    node.onScoutingExclusions(
        std::make_shared<geometry_msgs::msg::PoseArray>(msg));
  }
  static void noGoDiscs(PlannerNode& node,
                        const geometry_msgs::msg::PoseArray& msg) {
    node.onNoGoDiscs(std::make_shared<geometry_msgs::msg::PoseArray>(msg));
  }
  static void refreshScoutingExclusions(PlannerNode& node) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    node.refreshScoutingExclusions();
  }
};

namespace {

using Status = mgg_msgs::msg::LocalPlannerStatus;
using namespace std::chrono_literals;

const std::string kFrame = "world";
/// The window's centre and the drone's pose throughout: mid-room, facing
/// east.
const mgg::StateVec kPose(0.1, 0.1, 1.7, 0.0);

rclcpp::Time at(double s) {
  return rclcpp::Time(static_cast<std::int64_t>(std::llround(s * 1e9)),
                      RCL_ROS_TIME);
}

mgg::DroneSelectorParams selectorParams() {
  mgg::DroneSelectorParams p;
  p.viewpoint.band_low_m = 1.075;
  p.viewpoint.band_high_m = 2.475;
  p.viewpoint.vertical_fov_rad = M_PI / 2;
  p.handover_distance_m = 4.9;
  p.v_max_mps = 1.0;
  p.yaw_rate_max_rps = 1.0;
  return p;
}

mgg::RollingWindowParams windowParams() {
  mgg::RollingWindowParams p;
  p.window_size_m = {20, 20, 12};
  p.follow_vertical = true;
  p.resolution = 0.2;
  return p;
}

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

/// The driver's inputs on a test clock: every tick comes with fresh
/// odometry at kPose.
struct Drive {
  DroneSelectorDriver& driver;
  double t = 100.0;

  void tick() {
    t += kSelectorPeriodS;
    driver.onOdometry(odometry(kPose, at(t)));
    driver.tick(at(t + 0.01));
  }

  /// Every room scan through the callbacks, a full queue per tick.
  void observeRoom() {
    const std::vector<Scan> scans = roomScans();
    for (std::size_t i = 0; i < scans.size(); i += kSelectorScanQueueDepth) {
      t += kSelectorPeriodS;
      driver.onOdometry(odometry(kPose, at(t)));
      for (std::size_t j = i;
           j < std::min(scans.size(), i + kSelectorScanQueueDepth); ++j) {
        // Unique stamps, nanoseconds apart; clouds and origins interleave
        // out of order.
        const rclcpp::Time stamp = at(t) + rclcpp::Duration(0, j - i);
        driver.onScanOrigin(origin(scans[j].origin, kFrame, stamp));
        driver.onScanPoints(cloud(scans[j].points, kFrame, stamp));
      }
      driver.tick(at(t + 0.01));
    }
  }

  /// Ticks until the selector reports a candidate.
  bool settle() {
    for (int i = 0; i < 300; ++i) {
      tick();
      if (driver.status().status == Status::MOVING) return true;
    }
    return false;
  }

  mgg::SelectorAnswer answer(const std::string& session,
                             const std::string& request,
                             bool continuation = false) {
    t += kSelectorPeriodS;
    return driver.answer(kPose, SelectorRequest{session, request, continuation},
                         at(t));
  }
};

/// Statuses received on a topic, from a node of its own.
struct StatusProbe {
  explicit StatusProbe(const std::string& topic)
      : node(std::make_shared<rclcpp::Node>(
            "status_probe_" + std::to_string(++count))) {
    subscription = node->create_subscription<Status>(
        topic, rclcpp::QoS(10).reliable().transient_local(),
        [this](Status::ConstSharedPtr msg) { seen.push_back(*msg); });
    executor.add_node(node);
  }

  std::optional<Status> waitFor(const std::function<bool(const Status&)>& ok,
                                std::chrono::milliseconds timeout = 3s) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    do {
      executor.spin_some();
      for (const Status& s : seen)
        if (ok(s)) return s;
      std::this_thread::sleep_for(1ms);
    } while (std::chrono::steady_clock::now() < deadline);
    return std::nullopt;
  }

  static inline int count = 0;
  rclcpp::Node::SharedPtr node;
  rclcpp::Subscription<Status>::SharedPtr subscription;
  rclcpp::executors::SingleThreadedExecutor executor;
  std::vector<Status> seen;
};

std::shared_ptr<PlannerNode> makePlanner(const std::string& name,
                                         const std::string& architecture,
                                         const std::string& robot_type) {
  rclcpp::NodeOptions options;
  options.arguments({"--ros-args", "-r", "__node:=" + name, "-r",
                     "__ns:=/" + name + "/mgg"});
  options.parameter_overrides({
      rclcpp::Parameter("map.backend", "mola_snapshot"),
      rclcpp::Parameter("map.mola.peer_root", "/nonexistent/selector_driver"),
      rclcpp::Parameter("PlanningParams.global_frame_id", kFrame),
      rclcpp::Parameter("RobotParams.type", robot_type),
      rclcpp::Parameter("exploration_architecture", architecture),
      rclcpp::Parameter("fleet.enabled", false),
      rclcpp::Parameter("scouting_exclusion_ttl_s", 0.5),
      rclcpp::Parameter("viewpoint_selector.window_size_m",
                        std::vector<double>{20, 20, 12}),
      rclcpp::Parameter("viewpoint_selector.band_low_m", 1.075),
      rclcpp::Parameter("viewpoint_selector.band_high_m", 2.475),
      rclcpp::Parameter("viewpoint_selector.vertical_fov_rad", M_PI / 2),
      rclcpp::Parameter("viewpoint_selector.handover_distance_m", 4.9),
      rclcpp::Parameter("viewpoint_selector.v_max_mps", 1.0),
      rclcpp::Parameter("viewpoint_selector.yaw_rate_max_rps", 1.0),
  });
  options.automatically_declare_parameters_from_overrides(true);
  return std::make_shared<PlannerNode>(options);
}

geometry_msgs::msg::PoseArray discs(double x, double y, double reach) {
  geometry_msgs::msg::PoseArray msg;
  msg.header.frame_id = kFrame;
  geometry_msgs::msg::Pose pose;
  pose.position.x = x;
  pose.position.y = y;
  pose.position.z = reach;
  pose.orientation.w = 1;
  msg.poses.push_back(pose);
  return msg;
}

double distanceTo(const mgg::DroneViewpoint& view) {
  return (view.state.head<3>() - kPose.head<3>()).norm();
}

/// ROS for the whole binary; the suite is named after the driver, so it
/// takes no fixture class of that name.
class RosEnvironment : public ::testing::Environment {
 public:
  void SetUp() override { rclcpp::init(0, nullptr); }
  void TearDown() override { rclcpp::shutdown(); }
};
::testing::Environment* const kRos =
    ::testing::AddGlobalTestEnvironment(new RosEnvironment);

std::vector<nlohmann::json> nativeEvents(const std::string& log) {
  std::vector<nlohmann::json> events;
  std::istringstream lines(log);
  for (std::string line; std::getline(lines, line);) {
    const auto prefix = line.find("SDEVT1 ");
    if (prefix != std::string::npos)
      events.push_back(nlohmann::json::parse(line.substr(prefix + 7)));
  }
  return events;
}

TEST(DroneSelectorDriver, CallbacksSurviveSaturatedPlannerPool) {
  auto planner = makePlanner("saturated_pool", "v2", "kAerialRobot");
  auto* driver = PlannerNodeTestPeer::driver(*planner);
  ASSERT_NE(driver, nullptr);
  rclcpp::executors::MultiThreadedExecutor pool(rclcpp::ExecutorOptions(), 2);
  rclcpp::executors::SingleThreadedExecutor selector;
  pool.add_node(planner);
  planner->addSelectorCallbackGroupsTo(selector);
  std::mutex mutex;
  std::condition_variable changed;
  int busy = 0;
  bool release = false;
  const auto block = [&] {
    std::unique_lock<std::mutex> lock(mutex);
    ++busy;
    changed.notify_all();
    changed.wait(lock, [&] { return release; });
  };
  auto a = planner->create_wall_timer(1ms, block, PlannerNodeTestPeer::plannerGroup(*planner));
  auto b = planner->create_wall_timer(1ms, block, PlannerNodeTestPeer::plannerGroup(*planner));
  std::thread pool_thread([&] { pool.spin(); });
  std::thread selector_thread([&] { selector.spin(); });
  bool saturated;
  {
    std::unique_lock<std::mutex> lock(mutex);
    saturated = changed.wait_for(lock, 3s, [&] { return busy >= 2; });
  }
  auto peer = std::make_shared<rclcpp::Node>("selector_inputs", "/saturated_pool/mgg");
  auto odom = peer->create_publisher<nav_msgs::msg::Odometry>("odometry", 10);
  auto points = peer->create_publisher<sensor_msgs::msg::PointCloud2>("scan_points", rclcpp::SensorDataQoS());
  auto origins = peer->create_publisher<geometry_msgs::msg::PointStamped>("scan_origin", 10);
  // Longer than the 0.5 s freshness limit: both subscriptions and timer must run.
  std::uint64_t previous = 0;
  int advances = 0;
  int scan = 0;
  const auto deadline = std::chrono::steady_clock::now() + 2s;
  while (std::chrono::steady_clock::now() < deadline) {
    auto now = peer->now();
    odom->publish(*odometry(kPose, now));
    points->publish(*cloud({{0.1 + 0.2 * ++scan, 0.1, -0.1}}, kFrame, now));
    origins->publish(*origin(kPose.head<3>(), kFrame, now));
    std::this_thread::sleep_for(100ms);
    auto revision = driver->status().map_revision;
    if (revision > previous) ++advances;
    previous = revision;
  }
  {
    std::lock_guard<std::mutex> lock(mutex);
    release = true;
    changed.notify_all();
  }
  pool.cancel();
  selector.cancel();
  pool_thread.join();
  selector_thread.join();
  EXPECT_TRUE(saturated);
  EXPECT_GT(advances, 5);
}

TEST(DroneSelectorDriver, NativeEvents) {
  auto node = std::make_shared<rclcpp::Node>("native_events", "/robot_4/mgg");
  DroneSelectorDriver driver(*node, kFrame, selectorParams(), windowParams());
  Drive drive{driver};
  testing::internal::CaptureStderr();
  drive.tick();
  EXPECT_TRUE(nativeEvents(testing::internal::GetCapturedStderr()).empty());
  drive.answer("s1", "7");
  testing::internal::CaptureStderr();
  drive.tick();
  const auto waiting = nativeEvents(testing::internal::GetCapturedStderr());
  ASSERT_FALSE(waiting.empty());
  const auto& empty_cycle = waiting.back().at("payload");
  EXPECT_EQ(empty_cycle["outcome"], "waiting_for_map");
  EXPECT_TRUE(empty_cycle["goal_id"].is_null());
  EXPECT_FALSE(empty_cycle.contains("frontier_count"));
  drive.observeRoom();
  ASSERT_TRUE(drive.settle());
  const auto answer = drive.answer("s1", "8");
  ASSERT_TRUE(answer.goal);
  const auto measured_revision = driver.status().map_revision;
  testing::internal::CaptureStderr();
  const auto start = std::chrono::steady_clock::now();
  drive.tick();
  const double elapsed_ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - start).count();
  const auto events = nativeEvents(testing::internal::GetCapturedStderr());
  ASSERT_FALSE(events.empty());
  const auto& cycle = events.back().at("payload");
  EXPECT_EQ(events.back()["kind"], "selector_cycle");
  EXPECT_EQ(events.back()["robot_id"], "robot_4");
  EXPECT_EQ(cycle["outcome"], "goal");
  EXPECT_EQ(cycle["goal_id"], answer.goal_id);
  EXPECT_EQ(cycle["map_revision"], measured_revision);
  EXPECT_GT(cycle["duration_ms"].get<double>(), 0.0);
  EXPECT_LE(cycle["duration_ms"].get<double>(), elapsed_ms);
  EXPECT_EQ(cycle["session_id"], "s1");
  EXPECT_EQ(cycle["request_id"], "8");
  EXPECT_EQ(cycle["measured_scope"], "scan_integration+frontiers+candidates+selection");
  EXPECT_TRUE(cycle.contains("complete"));
  EXPECT_TRUE(cycle.contains("pending_regions"));

  testing::internal::CaptureStderr();
  driver.setExclusions(mgg::NoGoZones(), mgg::NoGoZones());
  drive.answer("s1", "9");  // Identity change publishes status immediately.
  const auto statuses = nativeEvents(testing::internal::GetCapturedStderr());
  ASSERT_EQ(statuses.size(), 1u);
  EXPECT_EQ(statuses[0]["kind"], "selector_status");
  const auto& status = statuses[0].at("payload");
  EXPECT_EQ(status["status"], driver.status().status);
  EXPECT_EQ(status["reason"], driver.status().reason);
  EXPECT_EQ(status["map_revision"], measured_revision);
  EXPECT_EQ(status["request_id"], "9");
  EXPECT_EQ(status["session_id"], "s1");
  EXPECT_DOUBLE_EQ(status["stamp"], rclcpp::Time(driver.status().stamp).seconds());
  for (const auto* field : {"coverage_available", "scouting_available", "reachability_available"})
    EXPECT_EQ(status[field], false);
  EXPECT_FALSE(status.contains("reachable_frontiers"));
}

// Inject latency at the real status log boundary, without changing the
// production clock or driver. Restore the process-global handler on exit.
struct DelayedStatusLog {
  static inline rcutils_logging_output_handler_t previous = nullptr;
  static inline double delayed_ms = 0.0;
  static inline int statuses = 0;

  DelayedStatusLog() {
    previous = rcutils_logging_get_output_handler();
    delayed_ms = 0.0;
    statuses = 0;
    rcutils_logging_set_output_handler(handle);
  }
  ~DelayedStatusLog() { rcutils_logging_set_output_handler(previous); }

  static void handle(const rcutils_log_location_t* location, int severity,
                     const char* name, rcutils_time_point_value_t stamp,
                     const char* format, va_list* args) {
    char line[16384];
    va_list copy;
    va_copy(copy, *args);
    std::vsnprintf(line, sizeof(line), format, copy);
    va_end(copy);
    if (std::string(line).find("\"kind\":\"selector_status\"") != std::string::npos) {
      const auto start = std::chrono::steady_clock::now();
      std::this_thread::sleep_for(40ms);
      delayed_ms += std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - start).count();
      ++statuses;
    }
    previous(location, severity, name, stamp, format, args);
  }
};

TEST(DroneSelectorDriver, NativeCycleExcludesStatusLogging) {
  auto node = std::make_shared<rclcpp::Node>("native_cycle_scope", "/robot_4/mgg");
  DroneSelectorDriver driver(*node, kFrame, selectorParams(), windowParams());
  const auto check = [&](const std::function<void()>& tick) {
    testing::internal::CaptureStderr();
    double elapsed_ms;
    double delayed_ms;
    int statuses;
    {
      DelayedStatusLog delay;
      const auto start = std::chrono::steady_clock::now();
      tick();
      elapsed_ms = std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - start).count();
      delayed_ms = delay.delayed_ms;
      statuses = delay.statuses;
    }
    const auto events = nativeEvents(testing::internal::GetCapturedStderr());
    ASSERT_EQ(statuses, 1);
    ASSERT_EQ(events.size(), 2u);
    ASSERT_EQ(events.back()["kind"], "selector_cycle");
    const double measured_ms = events.back()["payload"]["duration_ms"];
    EXPECT_GT(measured_ms, 0.0);
    EXPECT_LE(measured_ms, elapsed_ms - delayed_ms);
  };
  driver.answer(kPose, {"s1", "7", false}, at(100));
  check([&] { driver.tick(at(102)); });  // No odometry, status heartbeat.
  Drive drive{driver, 104};
  check([&] { drive.tick(); });  // Fresh odometry but no scan.
  drive.observeRoom();
  ASSERT_TRUE(drive.settle());
  ASSERT_TRUE(drive.answer("s1", "8").goal);
  drive.t += 1.0;
  check([&] { drive.tick(); });  // Selector work plus status heartbeat.
}

TEST(DroneSelectorDriver, ScanPairing) {
  auto node = std::make_shared<rclcpp::Node>("scan_pairing");
  const std::vector<Eigen::Vector3d> points{{3.1, 0.1, 1.7}, {0.1, 0.1, -0.1}};
  const Eigen::Vector3d sensor(0.1, 0.1, 1.7);
  // Each case starts from an empty map: odometry at 10 s, the scan's
  // inputs, then ticks at 10.05 s and, past the 0.5 s pairing window, 10.6 s.
  const auto run = [&](const std::function<void(DroneSelectorDriver&)>& feed,
                       bool with_odometry = true) {
    DroneSelectorDriver driver(*node, kFrame, selectorParams(),
                               windowParams());
    if (with_odometry) driver.onOdometry(odometry(kPose, at(10.0)));
    feed(driver);
    driver.tick(at(10.05));
    if (with_odometry) driver.onOdometry(odometry(kPose, at(10.55)));
    driver.tick(at(10.6));
    return driver.status();
  };

  // A cloud whose origin has another stamp never pairs.
  const Status unpaired = run([&](DroneSelectorDriver& d) {
    d.onScanPoints(cloud(points, kFrame, at(10.0)));
    d.onScanOrigin(origin(sensor, kFrame, at(10.0) + rclcpp::Duration(0, 1)));
  });
  EXPECT_EQ(unpaired.map_revision, 0u);
  EXPECT_EQ(unpaired.status, "waiting_for_map");
  EXPECT_EQ(unpaired.reason, "unpaired_scan");

  // A cloud alone: no hits-only map either.
  const Status cloud_only = run([&](DroneSelectorDriver& d) {
    d.onScanPoints(cloud(points, kFrame, at(10.0)));
  });
  EXPECT_EQ(cloud_only.map_revision, 0u);
  EXPECT_EQ(cloud_only.status, "waiting_for_map");

  // Same stamp, wrong frame: the cloud's or the origin's.
  const Status wrong_frame = run([&](DroneSelectorDriver& d) {
    d.onScanPoints(cloud(points, "robot_4/base_link", at(10.0)));
    d.onScanOrigin(origin(sensor, kFrame, at(10.0)));
  });
  EXPECT_EQ(wrong_frame.map_revision, 0u);
  EXPECT_EQ(wrong_frame.status, "waiting_for_map");
  EXPECT_NE(wrong_frame.reason.find("frame"), std::string::npos);
  const Status wrong_origin_frame = run([&](DroneSelectorDriver& d) {
    d.onScanPoints(cloud(points, kFrame, at(10.0)));
    d.onScanOrigin(origin(sensor, "robot_4/base_link", at(10.0)));
  });
  EXPECT_EQ(wrong_origin_frame.map_revision, 0u);
  EXPECT_NE(wrong_origin_frame.reason.find("frame"), std::string::npos);

  // Paired by exact stamp, origin first: integrated in the tick.
  const Status paired = run([&](DroneSelectorDriver& d) {
    d.onScanOrigin(origin(sensor, kFrame, at(10.0)));
    d.onScanPoints(cloud(points, kFrame, at(10.0)));
  });
  EXPECT_GT(paired.map_revision, 0u);

  // Missing odometry: waiting, and the paired scan is not integrated.
  const Status no_odometry = run(
      [&](DroneSelectorDriver& d) {
        d.onScanOrigin(origin(sensor, kFrame, at(10.0)));
        d.onScanPoints(cloud(points, kFrame, at(10.0)));
      },
      false);
  EXPECT_EQ(no_odometry.map_revision, 0u);
  EXPECT_EQ(no_odometry.status, "waiting_for_map");
  EXPECT_EQ(no_odometry.reason, "no_odometry");

  // Stale odometry: waiting, even with a map.
  DroneSelectorDriver stale(*node, kFrame, selectorParams(), windowParams());
  stale.onOdometry(odometry(kPose, at(10.0)));
  stale.onScanOrigin(origin(sensor, kFrame, at(10.0)));
  stale.onScanPoints(cloud(points, kFrame, at(10.0)));
  stale.tick(at(10.05));
  ASSERT_GT(stale.status().map_revision, 0u);
  stale.tick(at(10.6));
  EXPECT_EQ(stale.status().status, "waiting_for_map");
  EXPECT_EQ(stale.status().reason, "stale_odometry");
  // A request on stale odometry is waiting too, never answered from the map.
  const mgg::SelectorAnswer stale_answer =
      stale.answer(kPose, SelectorRequest{"s1", "1", false}, at(10.65));
  EXPECT_FALSE(stale_answer.goal);
  EXPECT_EQ(stale_answer.report.status, mgg::LocalStatus::kWaitingForMap);
  EXPECT_EQ(stale.status().reason, "stale_odometry");

  // Valid, then wrong-frame odometry: the rejection holds over the earlier
  // valid pose until a valid message arrives.
  DroneSelectorDriver rejected(*node, kFrame, selectorParams(),
                               windowParams());
  rejected.onOdometry(odometry(kPose, at(10.0)));
  rejected.onScanOrigin(origin(sensor, kFrame, at(10.0)));
  rejected.onScanPoints(cloud(points, kFrame, at(10.0)));
  rejected.tick(at(10.05));
  ASSERT_GT(rejected.status().map_revision, 0u);
  rejected.onOdometry(odometry(kPose, at(10.1), "robot_4/base_link"));
  rejected.tick(at(10.15));
  EXPECT_EQ(rejected.status().status, "waiting_for_map");
  EXPECT_EQ(rejected.status().reason, "odometry_frame:robot_4/base_link");
  const mgg::SelectorAnswer rejected_answer =
      rejected.answer(kPose, SelectorRequest{"s1", "1", false}, at(10.2));
  EXPECT_FALSE(rejected_answer.goal);
  EXPECT_EQ(rejected_answer.report.reason, "odometry_frame:robot_4/base_link");
  rejected.onOdometry(odometry(kPose, at(10.25)));
  rejected.tick(at(10.3));
  EXPECT_EQ(rejected.status().reason.find("odometry"), std::string::npos);
}

TEST(DroneSelectorDriver, UnusableOdometryHoldsRequests) {
  auto node = std::make_shared<rclcpp::Node>("unusable_odometry");
  DroneSelectorDriver driver(*node, kFrame, selectorParams(), windowParams());
  Drive drive{driver};
  drive.observeRoom();
  ASSERT_TRUE(drive.settle());
  const mgg::SelectorAnswer first = drive.answer("s1", "1");
  ASSERT_TRUE(first.goal);

  // No odometry for 1 s: the tick waits, and so does the request, with the
  // same pose that was just answered.
  drive.t += 1.0;
  driver.tick(at(drive.t));
  EXPECT_EQ(driver.status().status, "waiting_for_map");
  EXPECT_EQ(driver.status().reason, "stale_odometry");
  const mgg::SelectorAnswer stale = drive.answer("s1", "2");
  EXPECT_FALSE(stale.goal);
  EXPECT_EQ(stale.report.status, mgg::LocalStatus::kWaitingForMap);
  EXPECT_EQ(driver.status().status, "waiting_for_map");
  EXPECT_EQ(driver.status().reason, "stale_odometry");

  // Fresh but in the wrong frame: still waiting.
  drive.t += kSelectorPeriodS;
  driver.onOdometry(odometry(kPose, at(drive.t), "robot_4/base_link"));
  driver.tick(at(drive.t + 0.01));
  const mgg::SelectorAnswer wrong_frame = drive.answer("s1", "3");
  EXPECT_FALSE(wrong_frame.goal);
  EXPECT_EQ(driver.status().reason, "odometry_frame:robot_4/base_link");

  // Valid again: the commitment was kept, not dropped.
  drive.tick();
  const mgg::SelectorAnswer recovered = drive.answer("s1", "4");
  ASSERT_TRUE(recovered.goal);
  EXPECT_EQ(recovered.goal_id, first.goal_id);
  EXPECT_EQ(driver.status().status, "moving");
}

TEST(DroneSelectorDriver, WindowFollowsOdometry) {
  auto node = std::make_shared<rclcpp::Node>("window_follows");
  DroneSelectorDriver driver(*node, kFrame, selectorParams(), windowParams());
  Drive drive{driver};
  drive.observeRoom();
  ASSERT_TRUE(drive.settle());
  const mgg::SelectorAnswer first = drive.answer("s1", "1");
  ASSERT_TRUE(first.goal);

  // 40 m east with fresh odometry and no scans: the window follows, nothing
  // observed is left in it, and the handed goal is invalidated.
  const mgg::StateVec far(kPose.x() + 40.0, kPose.y(), kPose.z(), 0.0);
  for (int i = 0; i < 3; ++i) {
    drive.t += kSelectorPeriodS;
    driver.onOdometry(odometry(far, at(drive.t)));
    driver.tick(at(drive.t + 0.01));
  }
  EXPECT_EQ(driver.status().status, "waiting_for_map");
  EXPECT_EQ(driver.status().reason, "commitment_invalidated");
  drive.t += kSelectorPeriodS;
  const mgg::SelectorAnswer away =
      driver.answer(far, SelectorRequest{"s1", "2", false}, at(drive.t));
  EXPECT_FALSE(away.goal);
  EXPECT_EQ(driver.status().reason, "no_scan");

  // Back without scans: the room is not resurrected.
  for (int i = 0; i < 3; ++i) drive.tick();
  const mgg::SelectorAnswer back = drive.answer("s1", "3");
  EXPECT_FALSE(back.goal);
  EXPECT_EQ(driver.status().status, "waiting_for_map");
  EXPECT_EQ(driver.status().reason, "no_scan");

  // One new scan: the selector runs on it alone, and the old room's
  // candidates are gone.
  drive.t += kSelectorPeriodS;
  driver.onOdometry(odometry(kPose, at(drive.t)));
  driver.onScanOrigin(origin({0.1, 0.1, 1.5}, kFrame, at(drive.t)));
  driver.onScanPoints(
      cloud({{0.1, 0.1, -0.1}, {0.1, 0.1, 3.1}}, kFrame, at(drive.t)));
  driver.tick(at(drive.t + 0.01));
  for (int i = 0; i < 5; ++i) drive.tick();
  const mgg::SelectorAnswer rescanned = drive.answer("s1", "4");
  EXPECT_FALSE(rescanned.goal);
  EXPECT_NE(driver.status().status, "moving");
}

TEST(DroneSelectorDriver, LiveExclusions) {
  auto planner = makePlanner("live_exclusions", "v2", "kAerialRobot");
  DroneSelectorDriver* driver = PlannerNodeTestPeer::driver(*planner);
  ASSERT_NE(driver, nullptr);
  StatusProbe probe("/live_exclusions/mgg/viewpoint_selector/status");
  Drive drive{*driver};
  drive.observeRoom();
  ASSERT_TRUE(drive.settle());

  const mgg::SelectorAnswer committed = drive.answer("s1", "3");
  ASSERT_TRUE(committed.goal);

  // A scouting exclusion over every viewpoint of door A, through the
  // planner's callback: the commitment is invalidated and reported at once.
  PlannerNodeTestPeer::scoutingExclusions(*planner, discs(6.1, 0.0, 6.0));
  const auto invalidated = probe.waitFor(
      [](const Status& s) { return s.reason == "commitment_invalidated"; });
  ASSERT_TRUE(invalidated);
  const Status status = *invalidated;
  EXPECT_EQ(status.reason, "commitment_invalidated");
  EXPECT_EQ(status.session_id, "s1");
  EXPECT_EQ(status.request_id, "3");
  // The reason persists with its original stamp.
  drive.tick();
  EXPECT_EQ(driver->status().reason, "commitment_invalidated");
  EXPECT_EQ(driver->status().stamp, status.stamp);

  const mgg::SelectorAnswer after_callback = drive.answer("s1", "4");
  EXPECT_FALSE(after_callback.goal);
  EXPECT_NE(driver->status().reason, "commitment_invalidated");

  // The set lapses after its TTL, through the planner's refresh: door A's
  // viewpoints are selectable again.
  std::this_thread::sleep_for(600ms);
  PlannerNodeTestPeer::refreshScoutingExclusions(*planner);
  ASSERT_TRUE(drive.settle());
  const mgg::SelectorAnswer after_lapse = drive.answer("s1", "5");
  ASSERT_TRUE(after_lapse.goal);
  EXPECT_GT(after_lapse.goal_id, committed.goal_id);

  // A no-go disc invalidates too, with a later stamp.
  PlannerNodeTestPeer::noGoDiscs(*planner, discs(6.1, 0.0, 6.0));
  const auto disc_invalidated = probe.waitFor([&](const Status& s) {
    return s.reason == "commitment_invalidated" && s.request_id == "5";
  });
  ASSERT_TRUE(disc_invalidated);
  EXPECT_EQ(disc_invalidated->session_id, "s1");
  EXPECT_GT(rclcpp::Time(disc_invalidated->stamp, RCL_ROS_TIME),
            rclcpp::Time(status.stamp, RCL_ROS_TIME));
}

TEST(DroneSelectorDriver, WallRefusalExclusionSelectsDifferentGoal) {
  auto planner = makePlanner("wall_refusal", "v2", "kAerialRobot");
  auto* driver = PlannerNodeTestPeer::driver(*planner);
  ASSERT_NE(driver, nullptr);
  Drive drive{*driver};
  drive.observeRoom();
  ASSERT_TRUE(drive.settle());
  const auto refused = drive.answer("s1", "1");
  ASSERT_TRUE(refused.goal);
  const auto endpoint = refused.goal->state.head<3>().eval();
  // Adapter UNFLOWN_WALL_REASON publishes the ORIGINAL MGG endpoint as
  // a scouting disc, with FAILED_SITE_REACH_M (0.75), not the cut point.
  PlannerNodeTestPeer::scoutingExclusions(*planner,
      discs(endpoint.x(), endpoint.y(), 0.75));
  EXPECT_EQ(driver->status().reason, "commitment_invalidated");
  EXPECT_EQ(driver->status().session_id, "s1");
  EXPECT_EQ(driver->status().request_id, "1");
  ASSERT_TRUE(drive.settle());
  const auto next = drive.answer("s1", "2");
  ASSERT_TRUE(next.goal);
  EXPECT_GT(next.goal_id, refused.goal_id);
  EXPECT_GT((next.goal->state.head<2>() - endpoint.head<2>()).norm(), 0.75);
  EXPECT_EQ(driver->status().status, "moving");
}

TEST(DroneSelectorDriver, SessionReset) {
  auto node = std::make_shared<rclcpp::Node>("session_reset");
  DroneSelectorDriver driver(*node, kFrame, selectorParams(), windowParams());
  Drive drive{driver};
  drive.observeRoom();
  ASSERT_TRUE(drive.settle());

  const mgg::SelectorAnswer first = drive.answer("s1", "1");
  ASSERT_TRUE(first.goal);
  ASSERT_LT(distanceTo(*first.goal), selectorParams().handover_distance_m);
  // The continuation retires door A; nothing else is left in s1.
  const mgg::SelectorAnswer continuation = drive.answer("s1", "2", true);
  EXPECT_FALSE(continuation.goal);
  EXPECT_EQ(driver.status().session_id, "s1");
  EXPECT_EQ(driver.status().request_id, "2");

  // A new session drops s1's commitment and retirements.
  const mgg::SelectorAnswer after_s2 = drive.answer("s2", "1");
  EXPECT_FALSE(after_s2.report.commitment);
  const Status status = driver.status();
  EXPECT_EQ(status.session_id, "s2");
  EXPECT_EQ(status.request_id, "1");

  ASSERT_TRUE(drive.settle());
  const mgg::SelectorAnswer second = drive.answer("s2", "2");
  ASSERT_TRUE(second.goal);
  EXPECT_GT(second.goal_id, first.goal_id);
}

TEST(DroneSelectorDriver, ConstructedOnlyForAerialV2) {
  auto aerial_v2 = makePlanner("driver_aerial_v2", "v2", "kAerialRobot");
  EXPECT_EQ(aerial_v2->get_parameter("exploration_architecture").as_string(),
            "v2");
  EXPECT_NE(PlannerNodeTestPeer::driver(*aerial_v2), nullptr);
  auto aerial_legacy =
      makePlanner("driver_aerial_legacy", "legacy", "kAerialRobot");
  EXPECT_EQ(PlannerNodeTestPeer::driver(*aerial_legacy), nullptr);
  auto ground_v2 = makePlanner("driver_ground_v2", "v2", "kGroundRobot");
  EXPECT_EQ(PlannerNodeTestPeer::driver(*ground_v2), nullptr);
}

TEST(DroneSelectorDriver, CoverageTargetUsesDeploymentPlacementAndRetainsSameCommitment) {
  auto planner = makePlanner("coverage_filter", "v2", "kAerialRobot");
  auto* driver = PlannerNodeTestPeer::driver(*planner);
  Drive drive{*driver};
  drive.observeRoom();
  ASSERT_TRUE(drive.settle());
  const auto first = drive.answer("s1", "first");
  ASSERT_TRUE(first.goal);
  Eigen::Isometry3d placement = Eigen::Isometry3d::Identity();
  placement.translation() = Eigen::Vector3d(-12, 8, 4);
  mgg::CoverageGrid grid(mgg::CoverageRevision{"deployment:test"});
  const auto target = grid.id(placement * first.goal->state.head<3>(), mgg::CoverageLayer::kAerial);
  ASSERT_TRUE(target);
  driver->setCoverageTarget(target, placement);
  const auto same = drive.answer("s1", "same");
  ASSERT_TRUE(same.goal);
  EXPECT_EQ(same.goal_id, first.goal_id);
  driver->setCoverageTarget(target, placement);
  EXPECT_EQ(drive.answer("s1", "repeat").goal_id, first.goal_id);
  driver->setCoverageTarget(std::nullopt, placement);
  EXPECT_FALSE(drive.answer("s1", "unavailable").goal);
  driver->clearCoverageTarget();
  drive.tick();
  EXPECT_TRUE(drive.answer("s1", "restored").goal);
}

TEST(DroneSelectorDriver, SkeletonGuidanceKeepsCertifiedTurnsAndStopsBeforeUnknown) {
  auto planner = makePlanner("coverage_route", "v2", "kAerialRobot");
  auto* driver = PlannerNodeTestPeer::driver(*planner);
  Drive drive{*driver};
  drive.observeRoom();
  ASSERT_TRUE(drive.settle());
  mgg::RobotParams robot;
  robot.type = mgg::RobotType::kAerialRobot;
  robot.size = Eigen::Vector3d(.2, .2, .2);
  std::vector<mgg::StateVec> route{kPose, {1, .1, 1.7, 0}, {1, 1, 1.7, 0}, {8, 1, 1.7, 0}};
  const auto safe = driver->certifiedGuidance(route, robot, at(drive.t + .02));
  ASSERT_EQ(safe.size(), 3u);
  EXPECT_EQ(safe[1], route[1]);
  EXPECT_EQ(safe[2], route[2]);
  EXPECT_TRUE(driver->certifiedGuidance({kPose, route.back()}, robot,
      at(drive.t + .02)).empty());
  EXPECT_TRUE(driver->certifiedGuidance(route, robot, at(drive.t + 1)).empty());
}

TEST(DroneSelectorDriver, HomeEndpointRequiresCurrentDwellAndRejectsPendingWork) {
  auto planner = makePlanner("home_endpoint", "v2", "kAerialRobot");
  auto* driver = PlannerNodeTestPeer::driver(*planner);
  Drive drive{*driver};
  drive.observeRoom();
  ASSERT_TRUE(drive.settle());
  EXPECT_TRUE(driver->homeEndpointAdmissible(kPose, at(drive.t + .02)));
  EXPECT_FALSE(driver->homeEndpointAdmissible({8, 1, 1.7, 0}, at(drive.t + .02)));
  EXPECT_FALSE(driver->homeEndpointAdmissible({.1, .1, .45, 0}, at(drive.t + .02)));
  EXPECT_FALSE(driver->homeEndpointAdmissible(kPose, at(drive.t + 1)));
  // Outstanding repair of the endpoint's observed-overhead region must
  // withdraw admission even though its previously observed voxel is free.
  DroneSelectorDriverTestPeer::pending(*driver, Eigen::AlignedBox3d(
      Eigen::Vector3d(-.1, -.1, 2.3), Eigen::Vector3d(.3, .3, 2.5)));
  EXPECT_FALSE(driver->homeEndpointAdmissible(kPose, at(drive.t + .04)));
}

}  // namespace
}  // namespace mgg_ros
