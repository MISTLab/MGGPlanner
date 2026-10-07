// The selector replay runner (selector_replay.cpp, C5 component `selector`):
// recorded bag inputs and selector_request events through the production
// DroneSelectorDriver, one C5 record per recorded selector_cycle.
//
// The scene is the selector tests' 12 x 6 x 3 m room with doors A (east)
// and B (west) left unknown, observed through recorded scans, ten paired
// clouds and origins per 0.1 s of bag time, with the drone's odometry at
// mid-room throughout.

#define MGG_SELECTOR_REPLAY_NO_MAIN
#include "selector_replay.cpp"

#include <unistd.h>

#include <atomic>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <rosbag2_cpp/writer.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>

#include "mgg_ros/conversions.h"

namespace {

namespace fs = std::filesystem;
namespace replay = mgg_ros::selector_replay;
using nlohmann::json;

const std::string kRobot = "robot_4";
const std::string kFrame = "world";
const std::string kSession = "s1";
const std::string kBoot = std::string(12, 'a') + "4aaa" + "a" + std::string(15, 'a');
/// The drone's pose throughout: mid-room, facing east.
const mgg::StateVec kPose(0.1, 0.1, 1.7, 0.0);
constexpr double kStart = 100.0;
constexpr double kPeriod = 0.1;
constexpr int kSettlePeriods = 30;
constexpr int kTailPeriods = 5;

std::atomic<int> serial{0};

/// The drone planner's parameter YAML, as `ros2 param dump` writes it.
std::string paramsYaml(const std::string& deadline_ms) {
  std::ostringstream yaml;
  yaml << "/" << kRobot << R"(/mgg/mggplanner_node:
  ros__parameters:
    exploration_architecture: v2
    scouting_exclusion_ttl_s: 3.0
    RobotParams:
      type: kAerialRobot
      size: [0.6, 0.6, 0.3]
    PlanningParams:
      global_frame_id: world
      no_go_radius_m: 1.5
    viewpoint_selector:
      window_size_m: [20.0, 20.0, 12.0]
      resolution: 0.2
      follow_vertical: true
      band_low_m: 1.075
      band_high_m: 2.475
      vertical_fov_rad: 1.5707963267948966
      handover_distance_m: 6.0
      v_max_mps: 1.0
      yaw_rate_max_rps: 1.0
      deadline_ms: )"
       << deadline_ms << "\n";
  return yaml.str();
}

struct Scan {
  Eigen::Vector3d origin;
  std::vector<Eigen::Vector3d> points;
};

double cell(int i) { return 0.2 * i + 0.1; }

/// The room's scans: floor and ceiling from every cell, then one
/// axis-parallel ray per wall cell from 1 m inside, so no ray crosses a
/// door. Door A: east wall, y in [-0.8, 0.8]; door B: west wall,
/// y in [-0.4, 0.4].
std::vector<Scan> roomScans() {
  constexpr int kHalfLength = 30, kHalfWidth = 15, kHeight = 15;
  std::vector<Scan> scans;
  for (int ix = -kHalfLength; ix < kHalfLength; ++ix)
    for (int iy = -kHalfWidth; iy < kHalfWidth; ++iy) {
      const Eigen::Vector3d o(cell(ix), cell(iy), 1.5);
      scans.push_back({o, {{o.x(), o.y(), -0.1}, {o.x(), o.y(), 3.1}}});
    }
  const auto wall = [&](const Eigen::Vector3d& p, const Eigen::Vector3d& in) {
    scans.push_back({p + in, {p}});
  };
  for (int iz = 0; iz < kHeight; ++iz) {
    for (int iy = -kHalfWidth; iy < kHalfWidth; ++iy) {
      if (!(iy >= -4 && iy < 4))
        wall({cell(kHalfLength), cell(iy), cell(iz)}, {-1, 0, 0});
      if (!(iy >= -2 && iy < 2))
        wall({cell(-kHalfLength - 1), cell(iy), cell(iz)}, {1, 0, 0});
    }
    for (int ix = -kHalfLength; ix < kHalfLength; ++ix) {
      wall({cell(ix), cell(kHalfWidth), cell(iz)}, {0, -1, 0});
      wall({cell(ix), cell(-kHalfWidth - 1), cell(iz)}, {0, 1, 0});
    }
  }
  return scans;
}

rclcpp::Time at(double s) {
  return rclcpp::Time(static_cast<std::int64_t>(std::llround(s * 1e9)),
                      RCL_ROS_TIME);
}

sensor_msgs::msg::PointCloud2 cloud(const std::vector<Eigen::Vector3d>& points,
                                    const rclcpp::Time& stamp) {
  sensor_msgs::msg::PointCloud2 msg;
  msg.header.frame_id = kFrame;
  msg.header.stamp = stamp;
  sensor_msgs::PointCloud2Modifier modifier(msg);
  modifier.setPointCloud2FieldsByString(1, "xyz");
  modifier.resize(points.size());
  sensor_msgs::PointCloud2Iterator<float> x(msg, "x"), y(msg, "y"), z(msg, "z");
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

geometry_msgs::msg::PoseArray poses(double x, double y, double z) {
  geometry_msgs::msg::PoseArray msg;
  msg.header.frame_id = kFrame;
  geometry_msgs::msg::Pose pose;
  pose.position.x = x;
  pose.position.y = y;
  pose.position.z = z;
  pose.orientation.w = 1;
  msg.poses.push_back(pose);
  return msg;
}

std::vector<json> readLines(const fs::path& file) {
  std::vector<json> rows;
  std::ifstream in(file);
  for (std::string line; std::getline(in, line);) rows.push_back(json::parse(line));
  return rows;
}

/// A recorded run of the drone's planner, exported as a replay bundle.
struct Recording {
  fs::path root;
  json events = json::array();
  std::map<std::string, std::size_t> topic_counts;
  std::size_t seq = 0;

  Recording() {
    root = fs::temp_directory_path() /
           ("mgg-selector-replay-" + std::to_string(::getpid()) + "-" +
            std::to_string(serial++));
    fs::create_directories(root);
  }
  ~Recording() { fs::remove_all(root); }

  template <class T>
  void write(rosbag2_cpp::Writer& writer, const T& msg, const std::string& topic,
             double t) {
    writer.write(msg, "/" + kRobot + "/" + topic, at(t));
    ++topic_counts["/" + kRobot + "/" + topic];
  }

  void event(const std::string& kind, double t, const json& payload) {
    events.push_back({{"v", 1}, {"kind", kind}, {"robot_id", kRobot},
                      {"stamp", t}, {"wall", 1000.0 + t}, {"boot", kBoot},
                      {"seq", seq++}, {"payload", payload}, {"sim_s", t}});
  }
  void request(const std::string& id, bool continuation, double t) {
    event("selector_request", t,
          {{"request_id", id}, {"session_id", kSession},
           {"continuation", continuation},
           {"pose", {{"x", kPose.x()}, {"y", kPose.y()}, {"z", kPose.z()},
                     {"yaw", kPose[3]}}},
           {"stamp", t}});
  }
  void cycle(const std::string& request_id, double t) {
    event("selector_cycle", t,
          {{"duration_ms", 1.0}, {"outcome", "no_goal"}, {"goal_id", nullptr},
           {"map_revision", 0}, {"session_id", kSession},
           {"request_id", request_id}});
  }

  /// The room observed period by period; a first request mid-observation,
  /// a fresh request once settled, then a continuation.
  void record() {
    rosbag2_cpp::Writer writer;
    rosbag2_storage::StorageOptions storage;
    storage.uri = (root / "bag").string();
    storage.storage_id = "mcap";
    writer.open(storage);
    // Exclusions far from the room. The scouting set is never refreshed:
    // it lapses after its 3 s TTL of bag time.
    write(writer, poses(50, 50, 1.0), "mgg/scouting_exclusions", kStart);
    write(writer, poses(-50, 50, 0.0), "mgg/no_go_zones", kStart);
    write(writer, poses(50, -50, 1.0), "mgg/no_go_discs", kStart);

    const std::vector<Scan> scans = roomScans();
    const int observe = static_cast<int>((scans.size() + 9) / 10);
    const int first_request = observe / 2;
    const int fresh_request = observe + kSettlePeriods;
    const int continuation = fresh_request + kTailPeriods;
    const int end = continuation + kTailPeriods;
    std::string current;
    for (int k = 0; k < end; ++k) {
      const double t = kStart + k * kPeriod;
      nav_msgs::msg::Odometry odometry;
      odometry.header.frame_id = kFrame;
      odometry.header.stamp = at(t);
      odometry.pose.pose = mgg_ros::toPoseMsg(kPose);
      write(writer, odometry, "odom", t);
      for (int j = 0; j < 10 && k * 10 + j < static_cast<int>(scans.size()); ++j) {
        const Scan& scan = scans[k * 10 + j];
        const rclcpp::Time stamp = at(t) + rclcpp::Duration(0, j + 1);
        geometry_msgs::msg::PointStamped origin;
        origin.header.frame_id = kFrame;
        origin.header.stamp = stamp;
        origin.point.x = scan.origin.x();
        origin.point.y = scan.origin.y();
        origin.point.z = scan.origin.z();
        write(writer, origin, "scan/origin_odom", t);
        write(writer, cloud(scan.points, stamp), "scan/points_odom", t);
      }
      if (k == first_request || k == fresh_request || k == continuation) {
        current = std::to_string(current.empty() ? 1 : std::stoi(current) + 1);
        request(current, k == continuation, t + 0.02);
      }
      if (!current.empty()) cycle(current, t + 0.05);
    }
    writer.close();
  }

  /// Writes `chosen` (default: the recorded events) to events.jsonl, less
  /// the `drop` kinds, and the manifest over the bag; returns the manifest
  /// path.
  fs::path bundle(const fs::path& dir, const std::set<std::string>& drop = {},
                  const std::optional<json>& chosen = std::nullopt) {
    if (dir != root) {
      fs::create_directories(dir / "bag");
      for (const auto& file : fs::directory_iterator(root / "bag"))
        fs::copy_file(file.path(), dir / "bag" / file.path().filename());
    }
    {
      std::ofstream out(dir / "events.jsonl", std::ios::trunc);
      for (const json& e : chosen ? *chosen : events)
        if (!drop.count(e.at("kind").get<std::string>())) out << e.dump() << "\n";
    }
    json inputs = json::array();
    std::vector<fs::path> files;
    for (const auto& file : fs::directory_iterator(dir / "bag")) files.push_back(file.path());
    std::sort(files.begin(), files.end());
    for (const fs::path& file : files)
      inputs.push_back({{"path", "bag/" + file.filename().string()},
                        {"sha256", replay::fileSha256(file)}, {"kind", "bag"}});
    inputs.push_back({{"path", "events.jsonl"},
                      {"sha256", replay::fileSha256(dir / "events.jsonl")},
                      {"kind", "events"}});
    const json manifest = {
        {"version", 1}, {"run", "selector-replay-test"}, {"robot", kRobot},
        {"robot_type", "aerial"}, {"architecture", "v2"}, {"session_id", kSession},
        {"sessions", {kSession}}, {"inputs", inputs},
        {"config", {{"platform", "drone"}}},
        {"scenarios", json::array({{{"tag", "cold"}, {"start_s", kStart},
                                    {"end_s", kStart + 100}, {"session_id", kSession}}})},
        {"git", {{"swarmdeck", nullptr}, {"mgg", nullptr}}}};
    std::ofstream(dir / "manifest.json") << manifest.dump(2);
    return dir / "manifest.json";
  }

  fs::path params(const std::string& name, const std::string& deadline_ms) const {
    std::ofstream(root / name) << paramsYaml(deadline_ms);
    return root / name;
  }
};

struct ReplayRun {
  int exit_code = -1;
  std::string stderr_text;
  std::vector<json> records;
  json summary;
};

ReplayRun runReplay(const fs::path& manifest, const fs::path& output,
              const std::optional<fs::path>& params) {
  std::vector<std::string> args{"mgg_selector_replay", "--manifest", manifest.string(),
                                "--component", "selector", "--output", output.string()};
  if (params) {
    args.push_back("--selector-params");
    args.push_back(params->string());
  }
  std::ostringstream err;
  ReplayRun run;
  run.exit_code = replay::runMain(args, err);
  run.stderr_text = err.str();
  if (run.exit_code == 0) {
    run.records = readLines(output);
    run.summary = run.records.back();
    run.records.pop_back();
  }
  return run;
}

bool count(const json& v) { return v.is_number_unsigned() || (v.is_number_integer() && v.get<long>() >= 0); }
bool number(const json& v) { return v.is_number() && std::isfinite(v.get<double>()); }

/// The C5 cycle and summary schema of tools/orin_replay.py
/// (read_runner_output).
bool schemaValid(const ReplayRun& run) {
  const json& s = run.summary;
  bool ok = s.value("summary", false) == true && s.value("component", "") == "selector" &&
            s.contains("load_ms") && number(s["load_ms"]) && s["load_ms"].get<double>() >= 0 &&
            s.contains("runner_version") && s["runner_version"].is_string() &&
            !s["runner_version"].get<std::string>().empty() && s.contains("failures") &&
            count(s["failures"]) && s.contains("cycles") && count(s["cycles"]) &&
            s["cycles"].get<std::size_t>() == run.records.size();
  std::set<std::string> scopes;
  for (const json& r : run.records) {
    for (const char* field : {"component", "measured_scope", "session_id", "input_seq",
                              "sim_s", "map_revision", "duration_ms", "complete",
                              "status", "output_digest"})
      ok = ok && r.contains(field);
    if (!ok) return false;
    ok = ok && r["component"] == "selector" && r["measured_scope"].is_string() &&
         r["session_id"].is_string() && !r["session_id"].get<std::string>().empty() &&
         count(r["input_seq"]) && number(r["sim_s"]) &&
         (r["map_revision"].is_null() || count(r["map_revision"])) &&
         number(r["duration_ms"]) && r["duration_ms"].get<double>() >= 0 &&
         r["complete"].is_boolean() && r["status"].is_string() &&
         !r["status"].get<std::string>().empty() &&
         (r["output_digest"].is_null() ||
          (r["output_digest"].is_string() && !r["output_digest"].get<std::string>().empty()));
    scopes.insert(r["measured_scope"].get<std::string>());
  }
  return ok && scopes.size() == 1;
}

/// One recorded bundle, replayed twice with the planner's parameters and
/// once with a starved cycle budget.
class SelectorReplay : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    recording = new Recording();
    recording->record();
    manifest = recording->bundle(recording->root);
    const fs::path params = recording->params("params.yaml", "1000.0");
    run1 = new ReplayRun(runReplay(manifest, recording->root / "run1.jsonl", params));
    run2 = new ReplayRun(runReplay(manifest, recording->root / "run2.jsonl", params));
    // Every cycle's budget expires at its first check: work stays pending.
    starved = new ReplayRun(runReplay(manifest, recording->root / "starved.jsonl",
                                recording->params("starved.yaml", "0.000001")));
  }
  static void TearDownTestSuite() {
    delete run1;
    delete run2;
    delete starved;
    delete recording;
  }

  /// events.jsonl lines of `kind`, 0-based.
  static std::vector<std::size_t> recordedLines(const std::set<std::string>& kinds) {
    std::vector<std::size_t> lines;
    for (std::size_t i = 0; i < recording->events.size(); ++i)
      if (kinds.count(recording->events[i].at("kind").get<std::string>()))
        lines.push_back(i);
    return lines;
  }

  /// The records of recorded selector_cycle events.
  static std::vector<json> recordedCycles(const ReplayRun& run) {
    std::vector<json> cycles;
    for (const json& r : run.records)
      if (r.at("input_source") == "events" && !r.value("unfinished", false))
        cycles.push_back(r);
    return cycles;
  }

  static std::vector<json> preSession(const ReplayRun& run) {
    std::vector<json> records;
    for (const json& r : run.records)
      if (r.value("pre_session", false)) records.push_back(r);
    return records;
  }

  /// Every delivered bag message, trailing ones included, is billed to
  /// exactly one record.
  static void expectCallbacksAccounted(const ReplayRun& run) {
    std::size_t billed = 0;
    for (const json& r : run.records) billed += r.at("callback_count").get<std::size_t>();
    std::size_t delivered = 0;
    for (const auto& [topic, n] : run.summary.at("consumed_topic_counts").items())
      delivered += n.get<std::size_t>();
    EXPECT_EQ(billed, delivered);
  }

  /// The answers of all records, in order.
  static std::vector<json> answers(const ReplayRun& run) {
    std::vector<json> all;
    for (const json& r : run.records)
      for (const json& a : r.at("answers")) all.push_back(a);
    return all;
  }

  static inline Recording* recording = nullptr;
  static inline fs::path manifest;
  static inline ReplayRun* run1 = nullptr;
  static inline ReplayRun* run2 = nullptr;
  static inline ReplayRun* starved = nullptr;
};

TEST_F(SelectorReplay, RequestDrivenSelection) {
  ASSERT_EQ(run1->exit_code, 0) << "runner error: " << run1->stderr_text;
  ASSERT_EQ(run2->exit_code, 0) << "runner error: " << run2->stderr_text;
  const std::size_t recorded_selector_requests =
      recordedLines({"selector_request"}).size();
  ASSERT_EQ(recorded_selector_requests, 3u);
  const std::size_t answer_calls = run1->summary.at("answer_calls");
  EXPECT_EQ(answer_calls, recorded_selector_requests);
  const auto replied = answers(*run1);
  ASSERT_EQ(replied.size(), 3u);
  // Each answer is billed to the period it fell in, in recorded order.
  EXPECT_EQ(replied[0].at("request_id"), "1");
  EXPECT_EQ(replied[1].at("request_id"), "2");
  EXPECT_EQ(replied[2].at("request_id"), "3");
  EXPECT_EQ(replied[2].at("continuation"), true);
  ASSERT_FALSE(replied[1].at("goal").is_null()) << replied[1].dump();
  ASSERT_FALSE(replied[2].at("goal").is_null()) << replied[2].dump();
  const std::uint64_t first_goal_id = replied[1].at("goal_id");
  const std::uint64_t continuation_goal_id = replied[2].at("goal_id");
  EXPECT_NE(first_goal_id, 0u);
  EXPECT_NE(continuation_goal_id, 0u);
  EXPECT_NE(first_goal_id, continuation_goal_id);
  EXPECT_NE(replied[1].at("goal"), replied[2].at("goal"));
  // The cycles after each answer replay the driver's commitment.
  for (const json& r : run1->records) {
    if (r.value("request_id", "") == "2" && r.value("outcome", "") == "goal") {
      EXPECT_EQ(r.at("goal_id"), first_goal_id);
    }
  }

  std::vector<std::string> digests_run1, digests_run2;
  for (const json& r : run1->records) digests_run1.push_back(r.at("output_digest"));
  for (const json& r : run2->records) digests_run2.push_back(r.at("output_digest"));
  EXPECT_EQ(digests_run1, digests_run2);
}

TEST_F(SelectorReplay, ProtocolAndScope) {
  ASSERT_EQ(run1->exit_code, 0) << "runner error: " << run1->stderr_text;
  const bool schema_valid = schemaValid(*run1);
  EXPECT_TRUE(schema_valid);
  const json& summary = run1->summary;
  EXPECT_TRUE(summary.contains("load_ms"));
  EXPECT_EQ(summary.at("failures"), 0);
  EXPECT_EQ(summary.at("runner_version"), "mgg_selector_replay/1");
  for (const json& r : run1->records) {
    EXPECT_EQ(r.at("measured_scope"),
              "scan_integration+frontiers+candidates+selection+answer");
    EXPECT_EQ(r.at("scouting_ttl_clock"), "bag_time");
  }
  // One record per recorded cycle, at its line and time, after the
  // pre-session records.
  const auto cycle_lines = recordedLines({"selector_cycle"});
  const auto cycles = recordedCycles(*run1);
  const auto before = preSession(*run1);
  ASSERT_EQ(cycles.size(), cycle_lines.size());
  ASSERT_EQ(run1->records.size(), before.size() + cycles.size());
  for (std::size_t i = 0; i < cycle_lines.size(); ++i) {
    EXPECT_EQ(cycles[i].at("input_seq"), cycle_lines[i]);
    EXPECT_EQ(cycles[i].at("sim_s"), recording->events[cycle_lines[i]].at("sim_s"));
    EXPECT_EQ(cycles[i].at("session_id"), kSession);
  }
  const std::vector<std::size_t> consumed_input_ids =
      summary.at("consumed_input_ids").get<std::vector<std::size_t>>();
  const std::vector<std::size_t> recorded_input_ids =
      recordedLines({"selector_request", "selector_cycle"});
  EXPECT_EQ(consumed_input_ids, recorded_input_ids);
  // Every recorded bag message went through the driver or the exclusions.
  json written = json::object();
  for (const auto& [topic, n] : recording->topic_counts) written[topic] = n;
  EXPECT_EQ(written.size(), 6u);
  EXPECT_EQ(summary.at("consumed_topic_counts"), written);
  EXPECT_EQ(summary.at("recorded_topic_counts"), written);
  EXPECT_EQ(summary.at("pre_session_ticks").get<std::size_t>(), before.size());
  EXPECT_EQ(summary.at("unfinished_periods"), 0);
  EXPECT_EQ(summary.at("trailing_inputs"), 0);
  expectCallbacksAccounted(*run1);
  // The scouting set lapsed in bag time, once.
  EXPECT_EQ(summary.at("exclusions").at("scouting_lapsed"), 1);
  EXPECT_EQ(summary.at("exclusions").at("rejected_messages"), 0);
}

TEST_F(SelectorReplay, MissingRequestsFail) {
  const fs::path dir = recording->root / "no-requests";
  const fs::path stripped = recording->bundle(dir, {"selector_request"});
  const ReplayRun run = runReplay(stripped, dir / "out.jsonl",
                            recording->params("params.yaml", "1000.0"));
  const int exit_code = run.exit_code;
  const std::string& stderr_text = run.stderr_text;
  EXPECT_NE(exit_code, 0);
  EXPECT_NE(stderr_text.find("selector_request"), std::string::npos) << "runner error: " << stderr_text;
  EXPECT_FALSE(fs::exists(dir / "out.jsonl"));

  // The planner's parameters are a required input as well.
  const ReplayRun no_params = runReplay(manifest, dir / "no-params.jsonl", std::nullopt);
  EXPECT_NE(no_params.exit_code, 0);
  EXPECT_NE(no_params.stderr_text.find("--selector-params"), std::string::npos)
      << "runner error: " << no_params.stderr_text;
  EXPECT_FALSE(fs::exists(dir / "no-params.jsonl"));
}

TEST_F(SelectorReplay, PendingIsIncomplete) {
  ASSERT_EQ(starved->exit_code, 0) << "runner error: " << starved->stderr_text;
  std::vector<json> pending;
  for (const json& r : starved->records)
    if (r.value("pending_regions", 0u) > 0) pending.push_back(r);
  ASSERT_FALSE(pending.empty());
  for (const json& pending_record : pending)
    EXPECT_FALSE(pending_record.at("complete").get<bool>()) << pending_record.dump();
  // With the planner's budget the same inputs settle complete.
  ASSERT_EQ(run1->exit_code, 0) << "runner error: " << run1->stderr_text;
  EXPECT_TRUE(run1->records.back().at("complete").get<bool>());
}


// Review r0 P1: the periods before the planner's first request are measured
// records, never discarded: their work counts toward the component's timing
// and completeness, so incomplete cold work cannot qualify.
TEST_F(SelectorReplay, PreSessionWorkIsMeasured) {
  ASSERT_EQ(run1->exit_code, 0) << "runner error: " << run1->stderr_text;
  const auto before = preSession(*run1);
  ASSERT_FALSE(before.empty());
  const double first_cycle = recordedCycles(*run1).front().at("sim_s");
  // C5 provenance: input_seq is the events.jsonl line the ticks precede,
  // the first request's; the bag position is bag_seq.
  const std::size_t first_request = recordedLines({"selector_request"}).front();
  std::size_t previous_bag_seq = 0;
  std::size_t billed = 0;
  for (const json& r : before) {
    EXPECT_EQ(r.at("session_id"), "pre_session");
    EXPECT_EQ(r.at("input_source"), "bag");
    EXPECT_EQ(r.at("input_seq"), first_request);
    EXPECT_LT(r.at("sim_s").get<double>(), first_cycle);
    EXPECT_GT(r.at("duration_ms").get<double>(), 0.0);
    EXPECT_GT(r.at("bag_seq").get<std::size_t>(), previous_bag_seq);
    previous_bag_seq = r.at("bag_seq");
    billed += r.at("callback_count").get<std::size_t>();
  }
  // Ten scans and an odometry message per period of map building.
  EXPECT_GE(billed, 21 * before.size());
  // The map's first scans completed within the planner's budget.
  EXPECT_TRUE(before.back().at("complete").get<bool>());

  ASSERT_EQ(starved->exit_code, 0) << "runner error: " << starved->stderr_text;
  const auto starved_before = preSession(*starved);
  ASSERT_EQ(starved_before.size(), before.size());
  for (const json& r : starved_before) {
    EXPECT_FALSE(r.at("complete").get<bool>()) << r.dump();
    EXPECT_GT(r.at("pending_regions").get<std::size_t>(), 0u);
  }
  expectCallbacksAccounted(*starved);
}

// Review r0/r1 P1: a request answered or a bag message delivered after the
// last recorded cycle is billed to an incomplete record, never lost timing.
TEST_F(SelectorReplay, UnfinishedPeriodIsReported) {
  ASSERT_EQ(run1->exit_code, 0) << "runner error: " << run1->stderr_text;
  const fs::path params = recording->params("params.yaml", "1000.0");
  json events = recording->events;
  const double last = events.back().at("sim_s");
  json late = events.back();
  late["kind"] = "selector_request";
  late["seq"] = late.at("seq").get<std::size_t>() + 1;
  late["stamp"] = late["sim_s"] = last + 0.02;
  late["payload"] = {{"request_id", "4"}, {"session_id", kSession}, {"continuation", true},
                     {"pose", {{"x", kPose.x()}, {"y", kPose.y()}, {"z", kPose.z()},
                               {"yaw", kPose[3]}}},
                     {"stamp", last + 0.02}};
  events.push_back(late);
  const fs::path dir = recording->root / "late-request";
  const ReplayRun run = runReplay(recording->bundle(dir, {}, events), dir / "out.jsonl", params);
  ASSERT_EQ(run.exit_code, 0) << "runner error: " << run.stderr_text;
  ASSERT_FALSE(run.records.empty());
  const json& open = run.records.back();
  EXPECT_TRUE(open.value("unfinished", false));
  EXPECT_FALSE(open.at("complete").get<bool>());
  EXPECT_EQ(open.at("input_seq"), events.size() - 1);
  ASSERT_EQ(open.at("answers").size(), 1u);
  EXPECT_EQ(open.at("answers")[0].at("request_id"), "4");
  EXPECT_GT(open.at("duration_ms").get<double>(), 0.0);
  EXPECT_EQ(run.summary.at("answer_calls"), 4);
  EXPECT_EQ(run.summary.at("unfinished_periods"), 1);
  EXPECT_TRUE(schemaValid(run));
  // Everything before it replays as without the late request.
  ASSERT_EQ(run.records.size(), run1->records.size() + 1);
  for (std::size_t i = 0; i < run1->records.size(); ++i)
    EXPECT_EQ(run.records[i].at("output_digest"), run1->records[i].at("output_digest"));

  // Without the last cycle, the last period's odometry follows the last
  // event: delivered and billed to an incomplete unfinished record.
  json shorter = recording->events;
  shorter.erase(shorter.size() - 1);
  const double odometry_s = run1->records.back().at("sim_s").get<double>() - 0.05;
  const fs::path cut = recording->root / "no-last-cycle";
  const ReplayRun trailing = runReplay(recording->bundle(cut, {}, shorter),
                                       cut / "out.jsonl", params);
  ASSERT_EQ(trailing.exit_code, 0) << "runner error: " << trailing.stderr_text;
  EXPECT_EQ(trailing.summary.at("trailing_inputs"), 1);
  EXPECT_EQ(trailing.summary.at("unfinished_periods"), 1);
  ASSERT_EQ(trailing.records.size(), run1->records.size());
  const json& tail = trailing.records.back();
  EXPECT_TRUE(tail.value("unfinished", false));
  EXPECT_FALSE(tail.at("complete").get<bool>());
  EXPECT_EQ(tail.at("callback_count"), 1);
  EXPECT_TRUE(tail.at("answers").empty());
  EXPECT_GT(tail.at("duration_ms").get<double>(), 0.0);
  EXPECT_EQ(tail.at("input_seq"), shorter.size() - 1);
  EXPECT_NEAR(tail.at("sim_s").get<double>(), odometry_s, 1e-6);
  EXPECT_TRUE(schemaValid(trailing));
  EXPECT_EQ(trailing.summary.at("consumed_topic_counts"),
            run1->summary.at("consumed_topic_counts"));
  expectCallbacksAccounted(trailing);
}

}  // namespace
