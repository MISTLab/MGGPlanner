// mgg_selector_replay: the drone viewpoint selector over a replay bundle,
// the selector runner of the C5 replay protocol (SwarmDeck
// docs/operations/orin-exploration-replay.md, component `selector`).
//
// Usage:
//   mgg_selector_replay --manifest FILE --component selector --output FILE
//                       --selector-params FILE
//
// --selector-params is the drone planner node's ROS parameter YAML, as
// `ros2 param dump` writes it from the running mggplanner_node; it is
// required until the manifest has a hash-listed parameter input. The
// manifest (v1, robot_type aerial, architecture v2) must verify: every input
// relative to its directory, inside it with no symlink on the way, a regular
// file with its recorded SHA-256, again after loading.
//
// Production path: the bag's /<robot>/scan/points_odom, scan/origin_odom and
// odom messages go through DroneSelectorDriver's own callbacks, its
// selector_request events through answer() at their recorded pose and stamp,
// and each recorded selector_cycle event through tick() at its time. Inputs
// are taken in the exported order, never re-sorted: bag messages (stable by
// receipt time) up to and including an event's time, then the event. A
// request that lands between a scan's ingestion and the tick that
// revalidates the selector is answered then, waiting if the driver says so.
//
// Before the planner's first request the driver's ticks emit no
// selector_cycle (it has no session): the runner ticks it every
// kSelectorPeriodS of bag time, aligned on the first recorded cycle, so the
// map is built as it was. Each of those periods is measured like any other
// and written as a C5 record with `pre_session: true`, session_id
// "pre_session" and `input_source` "bag". Its `input_seq` keeps C5's
// events.jsonl-line provenance: the line of the selector event the tick
// precedes (the first request, or what comes before it); `bag_seq` is the
// count of bag messages delivered before the tick. Its completeness comes from the
// driver's frontierSnapshot(): complete when no region is pending
// (DroneSelector::report sets complete exactly when its pending_regions is
// empty, and a driver that is not ready reports its whole window pending).
// Every recorded cycle checks that equivalence against its native event and
// fails the run if it does not hold. The replay node's ROS time is
// overridden to bag time, so the snapshot judges odometry freshness as the
// tick did.
//
// The end: requests answered or bag messages delivered after the last
// recorded cycle leave its period unfinished: no recorded tick closes it.
// Bag messages after the last event are delivered too (counted as
// `trailing_inputs`), then the open period is written as an incomplete
// record (`unfinished: true`, complete false, its measured duration) with
// `input_seq` the last event's line, never dropped.
//
// Exclusions: /<robot>/mgg/scouting_exclusions, no_go_zones and no_go_discs
// (PoseArray, latched) are rebuilt with the planner's rules (PlannerNode::
// onScoutingExclusions, onNoGoZones, onNoGoDiscs, refreshNoGoZones): a zone's
// reach is PlanningParams.no_go_radius_m plus half the larger planning body
// dimension, a disc's and a scouting exclusion's reach is its position.z.
// The scouting TTL lapses in bag time, where the planner uses its steady
// clock; every cycle record discloses that as `scouting_ttl_clock`.
//
// Timing: a cycle's duration_ms is its whole period since the previous tick:
// every callback, answer and exclusion update in it plus the tick, cold
// allocations included. Manifest checks, bag reading and deserialization,
// event parsing and the parameter load are load_ms only.
//
// Output: the pre-session records, one C5 cycle record per recorded
// selector_cycle (`input_source` "events", `input_seq` its events.jsonl
// line), any unfinished final period, and the summary line, written only
// when the whole replay succeeded. Any missing or invalid
// input exits 1 naming it; usage errors exit 2.

#include <openssl/evp.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <ostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <geometry_msgs/msg/point_stamped.hpp>
#include <geometry_msgs/msg/pose_array.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <nlohmann/json.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rcl/time.h>
#include <rclcpp/serialization.hpp>
#include <rcutils/logging.h>
#include <rosbag2_cpp/reader.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>

#include "mgg_core/no_go_zones.h"
#include "mgg_ros/drone_selector_driver.h"
#include "mgg_ros/local_path_conversions.h"
#include "mgg_ros/param_loader.h"

namespace mgg_ros {
namespace selector_replay {

namespace fs = std::filesystem;
using nlohmann::json;
using Clock = std::chrono::steady_clock;
using Cloud = sensor_msgs::msg::PointCloud2;
using Origin = geometry_msgs::msg::PointStamped;
using Odometry = nav_msgs::msg::Odometry;
using Poses = geometry_msgs::msg::PoseArray;

inline constexpr char kComponent[] = "selector";
inline constexpr char kMeasuredScope[] =
    "scan_integration+frontiers+candidates+selection+answer";
inline constexpr char kRunnerVersion[] = "mgg_selector_replay/1";
inline constexpr char kScoutingTtlClock[] = "bag_time";
inline constexpr char kEventPrefix[] = "SDEVT1 ";
/// The session_id of the periods before the planner's first request.
inline constexpr char kPreSession[] = "pre_session";
/// The planner's default scouting_exclusion_ttl_s (planner_node.h).
inline constexpr double kDefaultScoutingTtlS = 3.0;

inline void require(bool ok, const std::string& why) {
  if (!ok) throw std::runtime_error(why);
}

inline std::string hex(const unsigned char* bytes, unsigned int size) {
  std::ostringstream out;
  out << std::hex << std::setfill('0');
  for (unsigned int i = 0; i < size; ++i)
    out << std::setw(2) << static_cast<unsigned int>(bytes[i]);
  return out.str();
}

inline std::string sha256Hex(const std::string& bytes) {
  std::array<unsigned char, EVP_MAX_MD_SIZE> digest{};
  unsigned int size = 0;
  require(EVP_Digest(bytes.data(), bytes.size(), digest.data(), &size,
                     EVP_sha256(), nullptr) == 1,
          "SHA-256 failed");
  return hex(digest.data(), size);
}

inline std::string fileSha256(const fs::path& file) {
  std::ifstream in(file, std::ios::binary);
  require(static_cast<bool>(in), "cannot read " + file.string());
  std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> context(
      EVP_MD_CTX_new(), EVP_MD_CTX_free);
  require(context &&
              EVP_DigestInit_ex(context.get(), EVP_sha256(), nullptr) == 1,
          "SHA-256 initialization failed");
  std::array<char, 65536> buffer{};
  while (in) {
    in.read(buffer.data(), buffer.size());
    require(EVP_DigestUpdate(context.get(), buffer.data(),
                             static_cast<std::size_t>(in.gcount())) == 1,
            "SHA-256 update failed");
  }
  require(in.eof(), "cannot read " + file.string());
  std::array<unsigned char, EVP_MAX_MD_SIZE> digest{};
  unsigned int size = 0;
  require(EVP_DigestFinal_ex(context.get(), digest.data(), &size) == 1,
          "SHA-256 finalization failed");
  return hex(digest.data(), size);
}

/// `name` under `root`, refused when it escapes the bundle or is not a
/// regular file.
inline fs::path inputPath(const fs::path& root, const std::string& name) {
  const fs::path relative(name);
  require(!name.empty() && !relative.is_absolute() &&
              name.find('\\') == std::string::npos,
          "invalid input path: " + name);
  fs::path prefix = root;
  for (const auto& part : relative) {
    require(part != "..", "input path escapes the bundle: " + name);
    prefix /= part;
    require(!fs::is_symlink(fs::symlink_status(prefix)),
            "input path escapes the bundle through a symlink: " + name);
  }
  require(fs::is_regular_file(fs::symlink_status(prefix)),
          "input is not a regular file: " + name);
  return prefix;
}

inline double milliseconds(Clock::duration time) {
  return std::chrono::duration<double, std::milli>(time).count();
}

inline rclcpp::Time simTime(double s) {
  return rclcpp::Time(static_cast<std::int64_t>(std::llround(s * 1e9)),
                      RCL_ROS_TIME);
}

inline bool finiteNumber(const json& value) {
  return value.is_number() && std::isfinite(value.get<double>());
}

/// The selector's inputs from the planner's parameter YAML.
struct Params {
  mgg::DroneSelectorParams selector;
  mgg::RollingWindowParams window;
  std::string frame;
  /// A no_go_zones centre's reach: no_go_radius_m plus half the body.
  double no_go_reach = 0.0;
  double scouting_ttl_s = kDefaultScoutingTtlS;
  std::string sha256;
};

/// The planner's parameters as PlannerNode::loadParameters and
/// setupSelectorDriver read them, with the same defaults, from `node`, whose
/// overrides are the parameter file.
inline Params loadParams(rclcpp::Node& node) {
  ParamLoader loader(&node);
  require(node.has_parameter("RobotParams.type"),
          "--selector-params lacks RobotParams.type for mggplanner_node");
  mgg::RobotParams robot;
  require(loadRobotParams(loader, "RobotParams", robot),
          "--selector-params: invalid RobotParams");
  require(robot.type == mgg::RobotType::kAerialRobot,
          "--selector-params: RobotParams.type is not kAerialRobot");
  mgg::PlanningParams planning;
  require(loadPlanningParams(loader, "PlanningParams", planning),
          "--selector-params: invalid PlanningParams");
  Params p;
  p.frame = planning.global_frame_id;
  require(!p.frame.empty(),
          "--selector-params: empty PlanningParams.global_frame_id");
  const Eigen::Vector3d box = robot.getPlanningSize();
  p.no_go_reach = planning.no_go_radius_m + 0.5 * std::max(box.x(), box.y());
  require(std::isfinite(p.no_go_reach),
          "--selector-params: no-go reach is not finite");
  p.scouting_ttl_s = declareOrGet<double>(&node, "scouting_exclusion_ttl_s",
                                          kDefaultScoutingTtlS);
  require(std::isfinite(p.scouting_ttl_s) && p.scouting_ttl_s > 0.0,
          "--selector-params: scouting_exclusion_ttl_s must be finite and "
          "positive");

  const std::string v = "viewpoint_selector.";
  mgg::DroneSelectorParams& s = p.selector;
  mgg::DroneViewpointParams& view = s.viewpoint;
  view.band_low_m = declareOrGet<double>(&node, v + "band_low_m", view.band_low_m);
  view.band_high_m =
      declareOrGet<double>(&node, v + "band_high_m", view.band_high_m);
  view.dwell_clearance_m = declareOrGet<double>(
      &node, v + "dwell_clearance_m", view.dwell_clearance_m);
  view.vertical_fov_rad = declareOrGet<double>(
      &node, v + "vertical_fov_rad", view.vertical_fov_rad);
  view.horizontal_fov_rad = declareOrGet<double>(
      &node, v + "horizontal_fov_rad", view.horizontal_fov_rad);
  view.gain_range_m =
      declareOrGet<double>(&node, v + "gain_range_m", view.gain_range_m);
  const double unset = std::numeric_limits<double>::quiet_NaN();
  s.handover_distance_m =
      declareOrGet<double>(&node, v + "handover_distance_m", unset);
  s.v_max_mps = declareOrGet<double>(&node, v + "v_max_mps", unset);
  s.yaw_rate_max_rps =
      declareOrGet<double>(&node, v + "yaw_rate_max_rps", unset);
  s.retire_radius_m =
      declareOrGet<double>(&node, v + "retire_radius_m", s.retire_radius_m);
  s.deadline_ms = declareOrGet<double>(&node, v + "deadline_ms", s.deadline_ms);
  const auto size = declareOrGet<std::vector<double>>(
      &node, v + "window_size_m", std::vector<double>{20.0, 20.0, 8.0});
  require(size.size() == 3,
          "--selector-params: viewpoint_selector.window_size_m must have "
          "three values");
  p.window.window_size_m = Eigen::Vector3d(size[0], size[1], size[2]);
  p.window.resolution = declareOrGet<double>(&node, v + "resolution", 0.2);
  p.window.follow_vertical =
      declareOrGet<bool>(&node, v + "follow_vertical", true);
  return p;
}

enum class Topic { kPoints, kOrigin, kOdometry, kScouting, kNoGoZones, kNoGoDiscs };

/// One bag message, deserialized at load.
struct BagInput {
  double time = 0.0;
  std::string topic;
  Topic kind = Topic::kPoints;
  Cloud::ConstSharedPtr points;
  Origin::ConstSharedPtr origin;
  Odometry::ConstSharedPtr odometry;
  Poses::ConstSharedPtr poses;
};

/// One selector_request or selector_cycle event.
struct Event {
  std::size_t line = 0;  ///< 0-based line of events.jsonl
  double time = 0.0;     ///< its sim_s
  std::string kind;
  json payload;
};

/// A verified bundle, loaded.
struct Bundle {
  json manifest;
  std::string robot;
  std::vector<BagInput> bag;
  std::vector<Event> events;
  std::size_t recorded_requests = 0;
  std::size_t recorded_cycles = 0;
  json consumed_inputs = json::array();
  json hash_only_inputs = json::array();
  std::map<std::string, std::size_t> recorded_topic_counts;
};

template <typename T>
std::shared_ptr<const T> decode(const rosbag2_storage::SerializedBagMessage& message) {
  rclcpp::SerializedMessage serialized(*message.serialized_data);
  auto value = std::make_shared<T>();
  rclcpp::Serialization<T>().deserialize_message(&serialized, value.get());
  return value;
}

/// The manifest's checks and its robot.
inline json readManifest(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  require(static_cast<bool>(in), "cannot read manifest " + path.string());
  std::stringstream text;
  text << in.rdbuf();
  json manifest;
  try {
    manifest = json::parse(text.str());
  } catch (const std::exception& e) {
    throw std::runtime_error(std::string("malformed manifest: ") + e.what());
  }
  for (const char* field : {"version", "run", "robot", "robot_type",
                            "architecture", "session_id", "inputs", "config",
                            "scenarios", "git"})
    require(manifest.contains(field), std::string("manifest lacks ") + field);
  require(manifest.at("version") == 1, "unsupported manifest version");
  require(manifest.at("robot_type") == "aerial",
          "the selector replays aerial robots, not " +
              manifest.at("robot_type").dump());
  require(manifest.at("architecture") == "v2",
          "the selector replays architecture v2, not " +
              manifest.at("architecture").dump());
  require(manifest.at("robot").is_string() &&
              !manifest.at("robot").get<std::string>().empty(),
          "manifest robot must be a name");
  require(manifest.at("inputs").is_array() && !manifest.at("inputs").empty(),
          "manifest has no inputs");
  require(manifest.at("scenarios").is_array(), "scenarios must be a list");
  return manifest;
}

/// Reads and verifies the bundle; the parameter node's file is hashed with
/// it.
inline Bundle loadBundle(const fs::path& manifest_path) {
  Bundle b;
  b.manifest = readManifest(manifest_path);
  b.robot = b.manifest.at("robot").get<std::string>();
  const fs::path root = fs::absolute(manifest_path).parent_path();
  std::set<std::string> names;
  std::vector<fs::path> bags;
  std::optional<fs::path> events;
  for (const json& entry : b.manifest.at("inputs")) {
    require(entry.is_object() && entry.contains("path") &&
                entry.contains("sha256") && entry.contains("kind"),
            "malformed manifest input");
    const std::string name = entry.at("path").get<std::string>();
    const std::string kind = entry.at("kind").get<std::string>();
    require(names.insert(name).second, "duplicate input " + name);
    require(kind == "bag" || kind == "events" || kind == "map_product",
            "unknown input kind " + kind);
    const fs::path file = inputPath(root, name);
    require(fileSha256(file) == entry.at("sha256").get<std::string>(),
            "sha256 mismatch for " + name);
    if (kind == "bag" && file.extension() == ".mcap") bags.push_back(file);
    if (kind == "events") {
      require(!events, "the manifest has more than one events input");
      events = file;
    }
  }
  require(events.has_value(), "missing input: the manifest has no events input");
  require(!bags.empty(), "missing input: the manifest has no MCAP bag input");

  // Only hash-verified MCAP files are opened, never through bag metadata.
  std::sort(bags.begin(), bags.end());
  const std::string prefix = "/" + b.robot + "/";
  const std::map<std::string, std::pair<Topic, std::string>> topics{
      {prefix + "scan/points_odom", {Topic::kPoints, "sensor_msgs/msg/PointCloud2"}},
      {prefix + "scan/origin_odom", {Topic::kOrigin, "geometry_msgs/msg/PointStamped"}},
      {prefix + "odom", {Topic::kOdometry, "nav_msgs/msg/Odometry"}},
      {prefix + "mgg/scouting_exclusions", {Topic::kScouting, "geometry_msgs/msg/PoseArray"}},
      {prefix + "mgg/no_go_zones", {Topic::kNoGoZones, "geometry_msgs/msg/PoseArray"}},
      {prefix + "mgg/no_go_discs", {Topic::kNoGoDiscs, "geometry_msgs/msg/PoseArray"}}};
  std::set<fs::path> opened;
  for (const fs::path& file : bags) {
    rosbag2_cpp::Reader reader;
    rosbag2_storage::StorageOptions storage;
    storage.uri = file.string();
    storage.storage_id = "mcap";
    reader.open(storage);
    opened.insert(file);
    for (const auto& topic : reader.get_all_topics_and_types()) {
      const auto it = topics.find(topic.name);
      if (it != topics.end())
        require(topic.type == it->second.second,
                "wrong message type for " + topic.name + ": " + topic.type);
    }
    while (reader.has_next()) {
      const auto message = reader.read_next();
      const auto it = topics.find(message->topic_name);
      if (it == topics.end()) continue;  // Not a selector input.
      BagInput input;
      input.time = static_cast<double>(message->recv_timestamp) * 1e-9;
      input.topic = message->topic_name;
      input.kind = it->second.first;
      switch (input.kind) {
        case Topic::kPoints: input.points = decode<Cloud>(*message); break;
        case Topic::kOrigin: input.origin = decode<Origin>(*message); break;
        case Topic::kOdometry: input.odometry = decode<Odometry>(*message); break;
        default: input.poses = decode<Poses>(*message); break;
      }
      ++b.recorded_topic_counts[input.topic];
      b.bag.push_back(std::move(input));
    }
  }
  std::stable_sort(b.bag.begin(), b.bag.end(),
                   [](const BagInput& a, const BagInput& c) { return a.time < c.time; });

  std::ifstream lines(*events);
  require(static_cast<bool>(lines), "cannot read " + events->string());
  opened.insert(*events);
  std::set<std::string> boots;
  double previous = -std::numeric_limits<double>::infinity();
  std::string text;
  for (std::size_t number = 0; std::getline(lines, text); ++number) {
    const std::string where = "events.jsonl:" + std::to_string(number + 1);
    json event;
    try {
      event = json::parse(text);
    } catch (const std::exception& e) {
      throw std::runtime_error(where + ": " + e.what());
    }
    require(event.is_object() && event.contains("kind") &&
                event.contains("sim_s") && event.contains("payload"),
            where + ": not an exported event");
    require(event.value("robot_id", "") == b.robot,
            where + ": an event of another robot");
    require(finiteNumber(event.at("sim_s")), where + ": sim_s");
    const double time = event.at("sim_s").get<double>();
    require(time >= previous, where + ": events are not in the exported order");
    previous = time;
    const std::string kind = event.at("kind").get<std::string>();
    if (kind != "selector_request" && kind != "selector_cycle") continue;
    const json& payload = event.at("payload");
    require(payload.is_object() && payload.contains("session_id") &&
                payload.at("session_id").is_string() &&
                payload.contains("request_id") &&
                payload.at("request_id").is_string(),
            where + ": " + kind + " lacks session_id or request_id");
    boots.insert(event.value("boot", ""));
    if (kind == "selector_request") {
      require(payload.contains("continuation") &&
                  payload.at("continuation").is_boolean(),
              where + ": selector_request lacks continuation");
      require(payload.contains("stamp") && finiteNumber(payload.at("stamp")),
              where + ": selector_request lacks a finite stamp");
      const json& pose = payload.contains("pose") ? payload.at("pose") : json();
      for (const char* key : {"x", "y", "z", "yaw"})
        require(pose.is_object() && pose.contains(key) &&
                    finiteNumber(pose.at(key)),
                where + ": selector_request pose lacks a finite " + key);
      ++b.recorded_requests;
    } else {
      ++b.recorded_cycles;
    }
    b.events.push_back({number, time, kind, payload});
  }
  require(b.recorded_cycles > 0,
          "missing input: no selector_cycle events of " + b.robot);
  require(b.recorded_requests > 0,
          "missing input: no selector_request events of " + b.robot +
              " (requests are service calls; replay needs their events)");
  require(boots.size() == 1,
          "selector events come from more than one planner process; a "
          "restarted selector is not replayed");

  for (const json& entry : b.manifest.at("inputs")) {
    const std::string name = entry.at("path").get<std::string>();
    const fs::path file = inputPath(root, name);
    require(fileSha256(file) == entry.at("sha256").get<std::string>(),
            "input changed during loading: " + name);
    (opened.count(file) ? b.consumed_inputs : b.hash_only_inputs).push_back(entry);
  }
  return b;
}

/// The driver's native selector_cycle events, taken from the process's log
/// output while installed; every other line goes on to the previous handler.
class EventCapture {
 public:
  EventCapture() {
    previous_ = rcutils_logging_get_output_handler();
    lines_.clear();
    rcutils_logging_set_output_handler(&EventCapture::handle);
  }
  ~EventCapture() { rcutils_logging_set_output_handler(previous_); }
  EventCapture(const EventCapture&) = delete;
  EventCapture& operator=(const EventCapture&) = delete;

  /// The selector_cycle events since the last call.
  std::vector<json> takeCycles() {
    std::vector<json> cycles;
    for (const std::string& line : lines_) {
      json event = json::parse(line);
      if (event.value("kind", "") == "selector_cycle") cycles.push_back(std::move(event));
    }
    lines_.clear();
    return cycles;
  }

 private:
  static void handle(const rcutils_log_location_t* location, int severity,
                     const char* name, rcutils_time_point_value_t stamp,
                     const char* format, va_list* args) {
    va_list copy;
    va_copy(copy, *args);
    const int size = std::vsnprintf(nullptr, 0, format, copy);
    va_end(copy);
    if (size > 0) {
      std::string line(static_cast<std::size_t>(size), '\0');
      va_copy(copy, *args);
      std::vsnprintf(line.data(), line.size() + 1, format, copy);
      va_end(copy);
      const auto at = line.find(kEventPrefix);
      if (at != std::string::npos) {
        lines_.push_back(line.substr(at + sizeof(kEventPrefix) - 1));
        return;
      }
    }
    if (previous_) previous_(location, severity, name, stamp, format, args);
  }

  static inline rcutils_logging_output_handler_t previous_ = nullptr;
  static inline std::vector<std::string> lines_;
};

/// The planner's live exclusions, rebuilt from its latched inputs.
class Exclusions {
 public:
  explicit Exclusions(const Params& params) : params_(params) {}

  /// Applies one exclusion message at bag time `time`; true when the sets
  /// changed, as the planner would then hand them to the driver.
  bool apply(const BagInput& input) {
    const Poses& msg = *input.poses;
    if (msg.header.frame_id != params_.frame) {
      ++rejected_messages_;
      return false;
    }
    if (input.kind == Topic::kNoGoZones) {
      // onNoGoZones: non-finite centres are skipped, the rest kept.
      std::vector<Eigen::Vector2d> centres;
      for (const auto& pose : msg.poses) {
        if (std::isfinite(pose.position.x) && std::isfinite(pose.position.y))
          centres.emplace_back(pose.position.x, pose.position.y);
        else
          ++ignored_zone_centres_;
      }
      if (centres == zone_centres_) return false;
      zone_centres_ = std::move(centres);
      rebuildNoGo();
      return true;
    }
    // onNoGoDiscs, onScoutingExclusions: one invalid entry keeps the set in
    // force.
    std::vector<Eigen::Vector2d> centres;
    std::vector<double> reaches;
    for (const auto& pose : msg.poses) {
      const auto& p = pose.position;
      if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z) ||
          p.z <= 0.0) {
        ++rejected_messages_;
        return false;
      }
      centres.emplace_back(p.x, p.y);
      reaches.push_back(p.z);
    }
    if (input.kind == Topic::kNoGoDiscs) {
      if (centres == disc_centres_ && reaches == disc_reaches_) return false;
      disc_centres_ = std::move(centres);
      disc_reaches_ = std::move(reaches);
      rebuildNoGo();
      return true;
    }
    scouting_received_ = input.time;
    if (centres == scouting_centres_ && reaches == scouting_reaches_) return false;
    scouting_centres_ = std::move(centres);
    scouting_reaches_ = std::move(reaches);
    scouting_.set(scouting_centres_, scouting_reaches_);
    return true;
  }

  /// refreshScoutingExclusions in bag time: true when the set lapsed.
  bool lapse(double time) {
    if (scouting_centres_.empty() || !scouting_received_ ||
        time - *scouting_received_ <= params_.scouting_ttl_s)
      return false;
    scouting_centres_.clear();
    scouting_reaches_.clear();
    scouting_.set({}, std::vector<double>{});
    ++lapsed_;
    return true;
  }

  const mgg::NoGoZones& scouting() const { return scouting_; }
  const mgg::NoGoZones& noGo() const { return no_go_; }
  json counters() const {
    return {{"rejected_messages", rejected_messages_},
            {"ignored_no_go_zone_centres", ignored_zone_centres_},
            {"scouting_lapsed", lapsed_}};
  }

 private:
  /// refreshNoGoZones: zones at the common reach, then the discs.
  void rebuildNoGo() {
    std::vector<Eigen::Vector2d> centres = zone_centres_;
    std::vector<double> reaches(centres.size(), params_.no_go_reach);
    centres.insert(centres.end(), disc_centres_.begin(), disc_centres_.end());
    reaches.insert(reaches.end(), disc_reaches_.begin(), disc_reaches_.end());
    no_go_.set(std::move(centres), std::move(reaches));
  }

  const Params& params_;
  std::vector<Eigen::Vector2d> zone_centres_, disc_centres_, scouting_centres_;
  std::vector<double> disc_reaches_, scouting_reaches_;
  std::optional<double> scouting_received_;
  mgg::NoGoZones scouting_, no_go_;
  std::size_t rejected_messages_ = 0, ignored_zone_centres_ = 0, lapsed_ = 0;
};

/// The replay through one DroneSelectorDriver.
class Replay {
 public:
  Replay(rclcpp::Node& node, const Params& params)
      : node_(node),
        driver_(node, params.frame, params.selector, params.window),
        exclusions_(params) {
    // The node's ROS time follows bag time (setNodeTime), never the host's.
    require(rcl_enable_ros_time_override(node_.get_clock()->get_clock_handle()) ==
                RCL_RET_OK,
            "cannot override the replay node's ROS time");
  }

  /// Delivers one bag message through the driver's callbacks (or the
  /// planner's exclusion rules), billed to the current period.
  void apply(const BagInput& input) {
    const auto start = Clock::now();
    lapse(input.time);
    switch (input.kind) {
      case Topic::kPoints: driver_.onScanPoints(input.points); break;
      case Topic::kOrigin: driver_.onScanOrigin(input.origin); break;
      case Topic::kOdometry: driver_.onOdometry(input.odometry); break;
      default:
        if (exclusions_.apply(input)) setExclusions();
        break;
    }
    period_ms_ += milliseconds(Clock::now() - start);
    ++callbacks_;
    ++consumed_bag_;
    ++consumed_topic_counts_[input.topic];
  }

  /// Bag messages after the last event: delivered, billed to the
  /// unfinished period.
  void applyTrailing(const BagInput& input) {
    apply(input);
    ++trailing_inputs_;
  }

  /// Answers one recorded selector_request at its pose and stamp.
  void answer(const Event& event) {
    const json& p = event.payload;
    const json& pose = p.at("pose");
    const mgg::StateVec state(pose.at("x").get<double>(), pose.at("y").get<double>(),
                              pose.at("z").get<double>(), pose.at("yaw").get<double>());
    const SelectorRequest request{p.at("session_id").get<std::string>(),
                                  p.at("request_id").get<std::string>(),
                                  p.at("continuation").get<bool>()};
    const double stamp = p.at("stamp").get<double>();
    setNodeTime(event.time);
    const auto start = Clock::now();
    lapse(event.time);
    const mgg::SelectorAnswer result = driver_.answer(state, request, simTime(stamp));
    period_ms_ += milliseconds(Clock::now() - start);
    ++answer_calls_;
    session_started_ = true;
    consumed_ids_.push_back(event.line);
    json goal = nullptr;
    if (result.goal) {
      const mgg::StateVec& g = result.goal->state;
      goal = json::array({g[0], g[1], g[2], g[3]});
    }
    answers_.push_back({{"input_seq", event.line},
                        {"request_id", request.request_id},
                        {"continuation", request.continuation},
                        {"goal_id", result.goal_id},
                        {"goal", goal},
                        {"status", mgg::statusName(result.report.status)},
                        {"reason", result.report.reason},
                        {"map_revision", result.report.map_revision}});
  }

  /// A tick before the planner's first request, which emits no native
  /// event: its period's C5 record, completeness from the snapshot.
  json preSessionTick(double time, std::size_t next_line) {
    setNodeTime(time);
    const auto start = Clock::now();
    lapse(time);
    driver_.tick(simTime(time));
    const double duration_ms = period_ms_ + milliseconds(Clock::now() - start);
    require(capture_.takeCycles().empty(),
            "a tick before the first request emitted a selector_cycle event");
    const std::size_t pending = snapshotPending();
    const auto status = driver_.status();
    const json output = {{"map_revision", status.map_revision},
                         {"status", status.status},
                         {"reason", status.reason},
                         {"pending_regions", pending}};
    json record = {{"component", kComponent},
                   {"measured_scope", kMeasuredScope},
                   {"session_id", kPreSession},
                   {"input_seq", next_line},
                   {"sim_s", time},
                   {"map_revision", status.map_revision},
                   {"duration_ms", duration_ms},
                   {"complete", pending == 0},
                   {"status", status.status},
                   {"output_digest", sha256Hex(output.dump())},
                   {"input_source", "bag"},
                   {"bag_seq", consumed_bag_},
                   {"pre_session", true},
                   {"reason", status.reason},
                   {"pending_regions", pending},
                   {"answers", json::array()},
                   {"callback_count", callbacks_},
                   {"scouting_ttl_clock", kScoutingTtlClock}};
    ++pre_session_ticks_;
    period_ms_ = 0.0;
    callbacks_ = 0;
    return record;
  }

  bool sessionStarted() const { return session_started_; }

  /// Replays one recorded selector_cycle: its C5 record.
  json cycle(const Event& event) {
    const std::string where = "events.jsonl:" + std::to_string(event.line + 1);
    const auto before = driver_.status();
    const std::string session = event.payload.at("session_id").get<std::string>();
    const std::string request = event.payload.at("request_id").get<std::string>();
    require(session_started_ && before.session_id == session &&
                before.request_id == request,
            where + ": selector_cycle of session " + session + " request " +
                request + " has no matching selector_request before it");
    setNodeTime(event.time);
    const auto start = Clock::now();
    lapse(event.time);
    driver_.tick(simTime(event.time));
    const double duration_ms = period_ms_ + milliseconds(Clock::now() - start);
    const auto cycles = capture_.takeCycles();
    require(cycles.size() == 1,
            where + ": the replayed tick emitted " + std::to_string(cycles.size()) +
                " selector_cycle events");
    const json& replayed = cycles.front().at("payload");
    // The pre-session records' completeness rests on this equivalence.
    const bool complete = replayed.value("complete", false);
    require(complete == (snapshotPending() == 0),
            where + ": the native cycle's completeness disagrees with the "
                    "driver's pending regions");
    const auto status = driver_.status();
    const json output = {{"outcome", replayed.at("outcome")},
                         {"goal_id", replayed.at("goal_id")},
                         {"map_revision", replayed.at("map_revision")},
                         {"status", status.status},
                         {"reason", status.reason},
                         {"answers", answers_}};
    json record = {{"component", kComponent},
                   {"measured_scope", kMeasuredScope},
                   {"session_id", session},
                   {"input_seq", event.line},
                   {"sim_s", event.time},
                   {"map_revision", replayed.at("map_revision")},
                   {"duration_ms", duration_ms},
                   {"complete", complete},
                   {"status", status.status},
                   {"output_digest", sha256Hex(output.dump())},
                   {"input_source", "events"},
                   {"request_id", request},
                   {"outcome", replayed.at("outcome")},
                   {"goal_id", replayed.at("goal_id")},
                   {"reason", status.reason},
                   {"pending_regions", replayed.value("pending_regions", 0)},
                   {"answers", answers_},
                   {"callback_count", callbacks_},
                   {"scouting_ttl_clock", kScoutingTtlClock}};
    if (replayed.contains("frontier_count"))
      record["frontier_count"] = replayed.at("frontier_count");
    consumed_ids_.push_back(event.line);
    period_ms_ = 0.0;
    callbacks_ = 0;
    answers_ = json::array();
    return record;
  }

  /// The period left open after the last recorded cycle (answers or
  /// callbacks no tick closed), ending at `end_s`, as an incomplete record;
  /// nullopt when the last cycle closed its period.
  std::optional<json> unfinishedPeriod(const Event& last, double end_s) {
    if (answers_.empty() && callbacks_ == 0) return std::nullopt;
    const auto status = driver_.status();
    const json output = {{"map_revision", status.map_revision},
                         {"status", status.status},
                         {"reason", status.reason},
                         {"answers", answers_}};
    json record = {{"component", kComponent},
                   {"measured_scope", kMeasuredScope},
                   {"session_id", status.session_id},
                   {"input_seq", last.line},
                   {"sim_s", end_s},
                   {"map_revision", status.map_revision},
                   {"duration_ms", period_ms_},
                   {"complete", false},
                   {"status", status.status},
                   {"output_digest", sha256Hex(output.dump())},
                   {"input_source", "events"},
                   {"unfinished", true},
                   {"bag_seq", consumed_bag_},
                   {"trailing_inputs", trailing_inputs_},
                   {"request_id", status.request_id},
                   {"reason", status.reason},
                   {"answers", answers_},
                   {"callback_count", callbacks_},
                   {"scouting_ttl_clock", kScoutingTtlClock}};
    ++unfinished_periods_;
    period_ms_ = 0.0;
    callbacks_ = 0;
    answers_ = json::array();
    return record;
  }

  json summaryFields() const {
    json counts = json::object();
    for (const auto& [topic, count] : consumed_topic_counts_) counts[topic] = count;
    return {{"answer_calls", answer_calls_},
            {"consumed_input_ids", consumed_ids_},
            {"consumed_topic_counts", counts},
            {"pre_session_ticks", pre_session_ticks_},
            {"unfinished_periods", unfinished_periods_},
            {"trailing_inputs", trailing_inputs_},
            {"exclusions", exclusions_.counters()},
            {"scouting_ttl_clock", kScoutingTtlClock}};
  }

 private:
  void setNodeTime(double time) {
    require(rcl_set_ros_time_override(node_.get_clock()->get_clock_handle(),
                                      simTime(time).nanoseconds()) == RCL_RET_OK,
            "cannot set the replay node's ROS time");
  }
  /// The driver's pending regions now, outside any timed period.
  std::size_t snapshotPending() const {
    return driver_.frontierSnapshot().pending_regions.size();
  }
  void lapse(double time) {
    if (exclusions_.lapse(time)) setExclusions();
  }
  void setExclusions() {
    driver_.setExclusions(exclusions_.scouting(), exclusions_.noGo());
  }

  rclcpp::Node& node_;
  EventCapture capture_;
  DroneSelectorDriver driver_;
  Exclusions exclusions_;
  double period_ms_ = 0.0;
  std::size_t callbacks_ = 0;
  json answers_ = json::array();
  bool session_started_ = false;
  std::size_t answer_calls_ = 0;
  std::size_t pre_session_ticks_ = 0;
  std::size_t unfinished_periods_ = 0;
  std::size_t consumed_bag_ = 0;
  std::size_t trailing_inputs_ = 0;
  std::vector<std::size_t> consumed_ids_;
  std::map<std::string, std::size_t> consumed_topic_counts_;
};

/// The runner; `args[0]` is the program name. Returns the exit code: 2 for
/// usage, 1 when an input is missing or invalid (naming it), else 0.
inline int runMain(const std::vector<std::string>& args, std::ostream& err) {
  std::map<std::string, std::string> options;
  for (std::size_t i = 1; i < args.size(); i += 2) {
    const std::string& key = args[i];
    if (i + 1 >= args.size() ||
        (key != "--manifest" && key != "--component" && key != "--output" &&
         key != "--selector-params") ||
        options.count(key)) {
      err << "usage: mgg_selector_replay --manifest FILE --component selector "
             "--output FILE --selector-params FILE\n";
      return 2;
    }
    options[key] = args[i + 1];
  }
  if (!options.count("--manifest") || !options.count("--output") ||
      options["--component"] != kComponent) {
    err << "mgg_selector_replay: needs --manifest, --output and --component "
        << kComponent << "\n";
    return 2;
  }
  std::shared_ptr<rclcpp::Context> context;
  try {
    const auto started = Clock::now();
    require(options.count("--selector-params") &&
                !options["--selector-params"].empty(),
            "missing input --selector-params FILE: the drone planner's "
            "parameter YAML (ros2 param dump of mggplanner_node)");
    const fs::path params_file = options["--selector-params"];
    require(fs::is_regular_file(params_file),
            "missing input --selector-params: " + params_file.string());
    const std::string params_sha256 = fileSha256(params_file);
    const Bundle bundle = loadBundle(options["--manifest"]);

    context = std::make_shared<rclcpp::Context>();
    context->init(0, nullptr);
    rclcpp::NodeOptions node_options;
    node_options.context(context)
        .use_global_arguments(false)
        .automatically_declare_parameters_from_overrides(true)
        .start_parameter_services(false)
        .start_parameter_event_publisher(false)
        .arguments({"--ros-args", "--params-file", params_file.string()});
    auto node = std::make_shared<rclcpp::Node>(
        "mggplanner_node", "/" + bundle.robot + "/mgg", node_options);
    Params params = loadParams(*node);
    require(fileSha256(params_file) == params_sha256,
            "--selector-params changed during loading");
    std::optional<Replay> replay;
    try {
      replay.emplace(*node, params);
    } catch (const std::invalid_argument& e) {
      throw std::runtime_error(
          std::string("--selector-params: viewpoint_selector: ") + e.what() +
          " (handover_distance_m, v_max_mps and yaw_rate_max_rps must be set)");
    }
    const double load_ms = milliseconds(Clock::now() - started);

    // Ticks before the first request, every kSelectorPeriodS back from the
    // first recorded cycle; each is a pre_session record.
    const auto first_cycle = std::find_if(
        bundle.events.begin(), bundle.events.end(),
        [](const Event& e) { return e.kind == "selector_cycle"; });
    const double anchor = first_cycle->time;
    const double first_input = std::min(
        bundle.bag.empty() ? anchor : bundle.bag.front().time,
        bundle.events.front().time);
    long synthetic_k = static_cast<long>(
        std::floor((anchor - first_input) / kSelectorPeriodS));
    std::vector<json> rows;
    // `next_line`: the events.jsonl line the ticks precede.
    const auto synthetic = [&](double before, std::size_t next_line) {
      while (!replay->sessionStarted() && synthetic_k >= 1) {
        const double t = anchor - static_cast<double>(synthetic_k) * kSelectorPeriodS;
        if (!(t < before)) break;
        rows.push_back(replay->preSessionTick(t, next_line));
        --synthetic_k;
      }
    };

    std::size_t bag_index = 0;
    for (const Event& event : bundle.events) {
      while (bag_index < bundle.bag.size() &&
             bundle.bag[bag_index].time <= event.time) {
        synthetic(bundle.bag[bag_index].time, event.line);
        replay->apply(bundle.bag[bag_index++]);
      }
      synthetic(event.time, event.line);
      if (event.kind == "selector_request")
        replay->answer(event);
      else
        rows.push_back(replay->cycle(event));
    }
    // Trailing messages are consumed too, in the period no tick closed.
    double end_s = bundle.events.back().time;
    while (bag_index < bundle.bag.size()) {
      end_s = std::max(end_s, bundle.bag[bag_index].time);
      replay->applyTrailing(bundle.bag[bag_index++]);
    }
    if (auto open = replay->unfinishedPeriod(bundle.events.back(), end_s))
      rows.push_back(std::move(*open));

    json counts = json::object();
    for (const auto& [topic, count] : bundle.recorded_topic_counts) counts[topic] = count;
    json summary = {{"summary", true},
                    {"component", kComponent},
                    {"load_ms", load_ms},
                    {"cycles", rows.size()},
                    {"failures", 0},
                    {"runner_version", kRunnerVersion},
                    {"recorded_selector_requests", bundle.recorded_requests},
                    {"recorded_topic_counts", counts},
                    {"consumed_inputs", bundle.consumed_inputs},
                    {"hash_only_inputs", bundle.hash_only_inputs},
                    {"selector_params", fs::absolute(params_file).string()},
                    {"selector_params_sha256", params_sha256}};
    summary.update(replay->summaryFields());
    replay.reset();
    node.reset();
    context->shutdown("selector replay done");

    // Never leave a partial output under the requested name.
    const fs::path output = options["--output"];
    const fs::path temporary = output.string() + ".tmp";
    {
      std::ofstream sink(temporary, std::ios::trunc);
      require(static_cast<bool>(sink), "cannot write " + temporary.string());
      for (const json& row : rows) sink << row.dump() << '\n';
      sink << summary.dump() << '\n';
      sink.flush();
      require(static_cast<bool>(sink), "writing " + temporary.string() + " failed");
    }
    fs::rename(temporary, output);
    return 0;
  } catch (const std::exception& e) {
    if (context && context->is_valid()) context->shutdown("selector replay failed");
    err << "mgg_selector_replay: " << e.what() << "\n";
    return 1;
  }
}

}  // namespace selector_replay
}  // namespace mgg_ros

#ifndef MGG_SELECTOR_REPLAY_NO_MAIN
int main(int argc, char** argv) {
  return mgg_ros::selector_replay::runMain(
      std::vector<std::string>(argv, argv + argc), std::cerr);
}
#endif
