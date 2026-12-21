#include "../../mgg_core/test/terrain_fixture.h"
// The planner node's contract with its callers: an exploration cycle returns
// the whole lattice path, and an explicit objective returns the whole route
// over the global graph. Both are what PCI and a full-path controller
// execute; nothing here is windowed or truncated.

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <cstdint>
#include <future>
#include <functional>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include <geometry_msgs/msg/transform_stamped.hpp>
#include <nlohmann/json.hpp>
#include <openssl/evp.h>
#include <rclcpp/rclcpp.hpp>
#include <std_srvs/srv/set_bool.hpp>
#include <tf2_msgs/msg/tf_message.hpp>

#include "mgg_map_octomap/mola_map.h"
#include "native_scene_map.h"
#include "mgg_ros/planner_node.h"
#include "../../mgg_core/test/gain_model_benchmark.h"
#include "mgg_msgs/srv/planner_set_exploration_region.hpp"
#include "mgg_ros/fleet_conversions.h"
#include "mgg_ros/conversions.h"
#include "mgg_core/planning_cancellation.h"

namespace mgg_ros {

// Attempt snapshot retraction from another thread during a real gain scan.
class PublicationProbeMap : public mgg::MolaMap {
 public:
  PublicationProbeMap()
      : mgg::MolaMap(mgg::MolaMapConfig{"/tmp/frontier_lease_probe"}) {}
  std::future<void> writer;
  bool publication_blocked = false;
  void getScanStatusInBounds(
      const Eigen::Vector3d& pos,
      const std::vector<Eigen::Vector3d>& endpoints, mgg::GainCounts& gain,
      std::vector<std::pair<Eigen::Vector3d, mgg::VoxelStatus>>& log,
      const mgg::SensorModel& sensor, const mgg::ScanBounds& bounds) override {
    std::promise<void> entered;
    auto ready = entered.get_future();
    writer = std::async(std::launch::async, [this, &entered]() {
      entered.set_value();
      requestSnapshot(mgg::MolaSnapshotRequest{});
    });
    ready.wait();
    publication_blocked =
        writer.wait_for(std::chrono::milliseconds(50)) == std::future_status::timeout;
    mgg::MolaMap::getScanStatusInBounds(pos, endpoints, gain, log, sensor, bounds);
  }
};

// Each lattice cell costs 25 ms: 200 cells represent a five-second request.
class SlowMolaPlanningMap : public mgg::MolaMap {
 public:
  explicit SlowMolaPlanningMap(const mgg::MolaMapConfig& config) : mgg::MolaMap(config) {}
  mutable std::atomic<bool> entered{false};
  std::atomic<bool> slow{false};
  std::atomic<bool> hold_until_cancel{false};
  void delayQuery() const {
    if (!slow) return;
    entered = true;
    while (hold_until_cancel && slow) {
      mgg::planningCheckpoint();
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
  }
  mgg::VoxelStatus getBoxStatus(const Eigen::Vector3d& c,
                               const Eigen::Vector3d& size, bool unknown) const override {
    delayQuery();
    return mgg::MolaMap::getBoxStatus(c, size, unknown);
  }
  // NAVIGATE's conservative pre-filter uses the static strict query;
  // delaying only ordinary boxes no longer guarantees an in-flight request.
  mgg::VoxelStatus getStaticStrictBoxStatus(const Eigen::Vector3d& c,
                                           const Eigen::Vector3d& size) const override {
    delayQuery();
    return mgg::MolaMap::getStaticStrictBoxStatus(c, size);
  }

};

class SlowPlanningMap : public mgg_test::NativeSceneMap {
 public:
  SlowPlanningMap() : mgg_test::NativeSceneMap(mgg_test::NativeSceneConfig{0.1}) {}
  mutable std::atomic<bool> entered{false};
  std::atomic<bool> slow{false};
  mgg::VoxelStatus getBoxStatus(const Eigen::Vector3d& c,
                               const Eigen::Vector3d& size, bool unknown) const override {
    if (slow) {
      entered = true;
      std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
    return mgg_test::NativeSceneMap::getBoxStatus(c, size, unknown);
  }
  // NAVIGATE's conservative pre-filter uses the static strict query;
  // delaying only ordinary boxes no longer guarantees an in-flight request.
  mgg::VoxelStatus getStaticStrictBoxStatus(const Eigen::Vector3d& c,
                                           const Eigen::Vector3d& size) const override {
    if (slow) {
      entered = true;
      std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
    return mgg_test::NativeSceneMap::getStaticStrictBoxStatus(c, size);
  }

};

class SlowScanMap : public mgg_test::NativeSceneMap {
 public:
  std::vector<double> scanned_x;
  void getScanStatusIterative(
      const Eigen::Vector3d& pos,
      const std::vector<Eigen::Vector3d>& endpoints, mgg::GainCounts& gain,
      std::vector<std::pair<Eigen::Vector3d, mgg::VoxelStatus>>& log,
      const mgg::SensorModel& sensor) override {
    scanned_x.push_back(pos.x());
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
    mgg_test::NativeSceneMap::getScanStatusIterative(pos, endpoints, gain, log, sensor);
  }
};

class MergeCountingMolaMap : public mgg::MolaMap {
 public:
  explicit MergeCountingMolaMap(mgg::MolaMapConfig config) : mgg::MolaMap(config) {}
  mutable int merge_sweeps = 0;
  mgg::VoxelStatus sweep_status = mgg::VoxelStatus::kFree;
  mgg::VoxelStatus getStaticStrictPathStatus(const Eigen::Vector3d& a,
                                            const Eigen::Vector3d& b,
                                            const Eigen::Vector3d& size) const override {
    ++merge_sweeps;
    if (sweep_status != mgg::VoxelStatus::kFree) return sweep_status;
    return mgg::MolaMap::getStaticStrictPathStatus(a, b, size);
  }
};

class CountingBoxMap : public mgg_test::NativeSceneMap {
 public:
  CountingBoxMap() : mgg_test::NativeSceneMap([] {
    mgg_test::NativeSceneConfig config;
    config.resolution = 0.1;
    return config;
  }()) {}
  mutable int box_queries = 0;
  mgg::VoxelStatus getBoxStatus(const Eigen::Vector3d& center,
                                const Eigen::Vector3d& size, bool stop) const override {
    ++box_queries;
    return mgg_test::NativeSceneMap::getBoxStatus(center, size, stop);
  }
};

/// A MOLA planner product, as the mapping worker publishes it, of a level
/// floor: an occupied 0.2 m voxel layer at z index -1 over [x0, x1) x [y0,
/// y1) and free voxels above it, and 0.6 m round it, up to 0.8 m. The same layout as
/// test_mola_map.cpp's Publication, reduced to one revision. Each of
/// `walls`, {x0, x1, y0, y1}, is occupied instead of free up to 0.8 m.
class MolaFloorProduct {
 public:
  MolaFloorProduct(double x0, double x1, double y0, double y1,
                   const std::vector<std::array<double, 4>>& walls = {},
                   const std::vector<std::array<int, 3>>& unknown = {},
                   std::uint64_t epoch = 1, std::uint64_t revision = 0,
                   bool enclosed = false,
                   const std::function<std::vector<int>(int, int)>& support_layers = {}) {
    static int sequence = 0;
    root_ = std::filesystem::temp_directory_path() /
            ("mgg-planner-mola-" + std::to_string(::getpid()) + "-" +
             std::to_string(sequence++));
    std::filesystem::create_directories(root_ / "mola" / "components");
    using json = nlohmann::json;
    struct Voxel { std::int64_t x, y, z; };
    std::vector<Voxel> occupied, free;
    const auto index = [](double v) {
      return static_cast<std::int64_t>(std::floor(v / 0.2 + 1e-9));
    };
    // Free space reaches 0.6 m beyond the floor on every side, so a body
    // at the floor's edge is not in unknown space.
    for (std::int64_t x = index(x0) - 3; x < index(x1) + 3; ++x) {
      for (std::int64_t y = index(y0) - 3; y < index(y1) + 3; ++y) {
        const bool floor = x >= index(x0) && x < index(x1) &&
                           y >= index(y0) && y < index(y1);
        const auto layers = support_layers ? support_layers(x, y) : std::vector<int>{-1};
        for (const int support : layers) {
          if (floor && !std::any_of(unknown.begin(), unknown.end(), [&](const auto& v) {
            return v[0] == x && v[1] == y && v[2] == support;
          })) occupied.push_back({x, y, support});
          const bool wall = std::any_of(
              walls.begin(), walls.end(), [&](const std::array<double, 4>& w) {
                return x >= index(w[0]) && x < index(w[1]) &&
                       y >= index(w[2]) && y < index(w[3]);
              });
          for (std::int64_t z = support + 1; z <= support + 4; ++z) {
            if (!wall && std::any_of(unknown.begin(), unknown.end(), [&](const auto& v) {
                  return v[0] == x && v[1] == y && v[2] == z;
                })) continue;
            (wall ? occupied : free).push_back({x, y, z});
          }
        }
      }
    }
    if (enclosed) {
      // A sealed observed room has no unknown neighbor at its free boundary.
      // This supplies real completed frontier evidence for completion tests.
      std::set<std::array<std::int64_t, 3>> free_keys, occupied_keys;
      for (const auto& v : free) free_keys.insert({v.x, v.y, v.z});
      for (const auto& v : occupied) occupied_keys.insert({v.x, v.y, v.z});
      for (const auto& v : free) for (int axis = 0; axis < 3; ++axis)
        for (int sign : {-1, 1}) {
          std::array<std::int64_t, 3> neighbor{v.x, v.y, v.z};
          neighbor[axis] += sign;
          if (!free_keys.count(neighbor) && occupied_keys.insert(neighbor).second)
            occupied.push_back({neighbor[0], neighbor[1], neighbor[2]});
        }
    }
    std::sort(occupied.begin(), occupied.end(), [](const auto& a, const auto& b) {
      return std::tie(a.x, a.y, a.z) < std::tie(b.x, b.y, b.z);
    });
    const std::string geometry(64, 'a' + revision % 6);
    const std::string snapshot_id(64, '1');
    const std::uint64_t stamp = 1000;
    const std::size_t points = occupied.size();
    const json chunk{{"sha256", std::string(64, 'c')},
                     {"size_bytes", 16 + 12 * points},
                     {"point_count", points},
                     {"encoding", "application/vnd.swarmdeck.xyz-f32.v1"}};
    json submap{{"observed_at_ns", stamp}, {"chunks", json::array({chunk})}};
    submap["sensor_origins"] = json::array({json::array({0.0, 0.0, 0.0})});
    submap["ray_evidence"] = {{"return_semantics", "first_return"},
                              {"deskew", "not_required"},
                              {"origin_association", "single_capture"}};
    json manifest{{"map_id", "onboard"},
                  {"layer_id", "persistent_geometry"},
                  {"frame_id", "component_test"},
                  {"graph_revision", {{"component_id", "component:test"},
                                      {"epoch", epoch}, {"revision", revision}}},
                  {"geometry_revision", geometry},
                  {"submaps", json::array({submap})},
                  {"chunks", json::array({chunk})},
                  {"tombstones", json::array()}};
    json canonical = manifest;
    canonical["schema"] = "swarmdeck.autonomy.v1";
    const json source{{"schema", "swarmdeck.autonomy.v1"},
                      {"snapshot_id", snapshot_id},
                      {"generated_at_ns", stamp},
                      {"manifests", json::array({manifest})}};
    const std::string source_bytes = source.dump();
    const std::string source_digest = sha256(source_bytes);
    const json metadata{
        {"schema", "swarmdeck.mola_planner_grid.v2"},
        {"graph_version", {{"component_id", "component:test"}, {"epoch", epoch},
                           {"revision", revision}, {"digest", std::string(64, 'd')}}},
        {"identity", {{"geometry_revision", geometry},
                      {"native_geometry_digest", std::string(64, 'e')},
                      {"canonical_manifest_digest", sha256(canonical.dump())},
                      {"source_snapshot_id", snapshot_id},
                      {"source_sha256", source_digest},
                      {"reference_frame", "component_test"}}},
        {"source_stamp_ns", stamp},
        {"resolution_m", 0.2},
        {"ray_angular_resolution_rad", 0.08726646259971647},
        {"ray_step_fraction", 0.75},
        {"point_count", points},
        {"source_point_count", points},
        {"occupied_count", occupied.size()},
        {"free_count", free.size()},
        {"surface_count", occupied.size()},
        {"retired_count", 0},
        {"ray_steps", free.size()},
        {"qualified_ray_keyframes", 1}};
    const std::string metadata_bytes = metadata.dump();
    std::string grid("SDMGRID1", 8);
    append(grid, static_cast<std::uint32_t>(metadata_bytes.size()), 4);
    grid += metadata_bytes;
    for (const Voxel& v : occupied) {
      append(grid, v.x, 8); append(grid, v.y, 8); append(grid, v.z, 8);
    }
    for (const Voxel& v : free) {
      append(grid, v.x, 8); append(grid, v.y, 8); append(grid, v.z, 8);
    }
    for (const Voxel& v : occupied) {
      append(grid, v.x, 8); append(grid, v.y, 8);
      const double top = (v.z + 0.5) * 0.2;
      std::uint64_t raw = 0;
      std::memcpy(&raw, &top, sizeof(raw));
      append(grid, raw, 8);
    }
    const json index_json{
        {"version", 1},
        {"source_snapshot_id", snapshot_id},
        {"source_sha256", source_digest},
        {"generated_at_ns", stamp},
        {"artifacts",
         json::array({{{"component_id", "component:test"}, {"epoch", epoch},
                       {"revision", revision}, {"geometry_revision", geometry},
                       {"manifest_sha256", std::string(64, '9')},
                       {"path", "components/native.mola"}, {"size_bytes", 1},
                       {"sha256", std::string(64, 'f')},
                       {"planner", {{"path", "components/native.sdpg"},
                                    {"size_bytes", grid.size()},
                                    {"sha256", sha256(grid)},
                                    {"source_sha256", source_digest},
                                    {"source_snapshot_id", snapshot_id}}}}})}};
    write(root_ / "mola" / "components" / "native.sdpg", grid);
    write(root_ / "mola" / "source.json", source_bytes);
    write(root_ / "mola" / "index.json", index_json.dump());
    request_ = {"component:test", epoch, revision, geometry, stamp,
                Eigen::Isometry3d::Identity()};
  }
  ~MolaFloorProduct() { std::filesystem::remove_all(root_); }

  void publishFrom(const MolaFloorProduct& source) const {
    for (const auto& name : {"components/native.sdpg", "source.json", "index.json"}) {
      const auto target = root_ / "mola" / name;
      std::filesystem::copy_file(source.root_ / "mola" / name,
                                target.string() + ".next",
                                std::filesystem::copy_options::overwrite_existing);
      std::filesystem::rename(target.string() + ".next", target);
    }
  }

  /// The heartbeat request naming this product.
  const mgg::MolaSnapshotRequest& request() const { return request_; }

  /// A MolaMap serving the product, once it has loaded it.
  /// A `Map`, a MolaMap or one derived from it, serving the product once
  /// it has loaded it.
  template <class Map = mgg::MolaMap>
  std::unique_ptr<Map> serve(double ttl = 60.0) const {
    mgg::MolaMapConfig config;
    config.peer_root = root_.string();
    config.snapshot_ttl_sec = ttl;
    config.coverage_min_frontier_columns = 1;  // Fixture floors are a few columns wide.
    auto map = std::make_unique<Map>(config);
    map->requestSnapshot(request_);
    for (int i = 0; i < 400 && !map->getStatus(); ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    EXPECT_TRUE(map->getStatus()) << map->lastError();
    return map;
  }

 private:
  static std::string sha256(const std::string& bytes) {
    std::array<unsigned char, EVP_MAX_MD_SIZE> output{};
    unsigned int size = 0;
    EVP_Digest(bytes.data(), bytes.size(), output.data(), &size, EVP_sha256(),
               nullptr);
    std::ostringstream text;
    text << std::hex << std::setfill('0');
    for (unsigned int i = 0; i < size; ++i) {
      text << std::setw(2) << static_cast<unsigned int>(output[i]);
    }
    return text.str();
  }
  template <typename T>
  static void append(std::string& bytes, T value, int size) {
    std::uint64_t raw = 0;
    std::memcpy(&raw, &value, sizeof(T));
    for (int i = 0; i < size; ++i) {
      bytes.push_back(static_cast<char>((raw >> (8 * i)) & 0xff));
    }
  }
  static void write(const std::filesystem::path& path,
                    const std::string& bytes) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    output.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  }

  std::filesystem::path root_;
  mgg::MolaSnapshotRequest request_;
};

class PlannerNodeTestPeer {
 public:
  static bool hasSnapshotSubscription(const PlannerNode& node) {
    return node.mapping_snapshot_sub_ != nullptr;
  }
  static mgg_test::NativeSceneMap& sceneMap(PlannerNode& node) {
    return dynamic_cast<mgg_test::NativeSceneMap&>(*node.map_);
  }
  static void installSceneMap(PlannerNode& node) {
    // Disconnect callbacks before replacing their MOLA target.
    node.mapping_snapshot_sub_.reset();
    node.mola_map_ = nullptr;
    node.keyframe_source_.reset();
    node.map_ = std::make_unique<mgg_test::NativeSceneMap>(
        mgg_test::NativeSceneConfig{0.1});
    node.ground_ = std::make_unique<mgg::GroundProjection>(
        *node.map_, node.planning_params_);
  }
  static void withdrawUnplacedNeighbours(PlannerNode& node) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    node.withdrawUnplacedNeighbours();
  }
  static void staleGuidanceOdometry(PlannerNode& node) {
    node.last_odometry_received_ = std::chrono::steady_clock::now() -
        std::chrono::hours(1);
  }
  static DroneSelectorDriver& selector(PlannerNode& node) {
    return *node.selector_driver_;
  }
  static void dronePlan(PlannerNode& node,
      const std::shared_ptr<mgg_msgs::srv::PlannerSrv::Request>& request,
      std::shared_ptr<mgg_msgs::srv::PlannerSrv::Response>& response) {
    node.onPlanRequest(request, response);
  }
  static bool droneProgress(PlannerNode& node, double dz) {
    return node.explorationEndpointProgress(node.current_state_.head<3>() +
                                            Eigen::Vector3d(0, 0, dz));
  }
  static void selectorExport(PlannerNode& node) { node.exportSelectorFrontiersTick(); }
  static void droneFarGraph(PlannerNode& node) {
    node.global_graph_->reset();
    mgg::Vertex* previous = nullptr;
    for (int i = 0; i <= 15; ++i) {
      auto* v = new mgg::Vertex(node.global_graph_->generateVertexID(),
                                mgg::StateVec(i * 3.0, 0.1, 1.7, 0));
      v->robot_id = node.planning_params_.robot_id;
      node.global_graph_->addVertex(v);
      if (previous) node.global_graph_->addEdge(previous, v, 3.0);
      previous = v;
    }
    previous->type = mgg::VertexType::kFrontier;
    previous->vol_gain.is_frontier = true;
    previous->vol_gain.gain = 100000;
    previous->vol_gain.num_unknown_voxels = 100000;
    ++node.graph_revision_;
    node.flight_reach_m_ = 1.0;  // v2 must not cap by legacy battery reach.
  }
  static void droneVerticalGraph(PlannerNode& node, double dz) {
    node.global_graph_->reset();
    auto* start = new mgg::Vertex(node.global_graph_->generateVertexID(), node.current_state_);
    node.global_graph_->addVertex(start);
    auto state = node.current_state_;
    state.z() += dz;
    auto* goal = new mgg::Vertex(node.global_graph_->generateVertexID(), state);
    goal->robot_id = node.planning_params_.robot_id;
    goal->type = mgg::VertexType::kFrontier;
    goal->vol_gain.is_frontier = true;
    goal->vol_gain.gain = 100000;
    node.global_graph_->addVertex(goal);
    node.global_graph_->addEdge(start, goal, dz);
    ++node.graph_revision_;
  }
  static void droneBypassChecks(PlannerNode& node) {
    EXPECT_EQ(node.local_graph_->getNumVertices(), 0);
  }
  static std::vector<mgg::Vertex> selectorFrontiers(PlannerNode& node) {
    std::vector<mgg::Vertex> vertices;
    for (const auto& [id, v] : node.global_graph_->vertices_map_)
      if (v && v->type == mgg::VertexType::kFrontier) vertices.push_back(*v);
    return vertices;
  }
  static void refreshSelectorExports(PlannerNode& node, const SelectorFrontierSnapshot& snapshot) {
    node.refreshSelectorFrontiers(snapshot);
  }
  static void exportSelectorSnapshot(PlannerNode& node, const SelectorFrontierSnapshot& snapshot) {
    node.exportSelectorFrontiers(snapshot);
  }
  static mgg::Vertex& selectorVertex(PlannerNode& node, int id) {
    return *node.findGlobalVertex(id);
  }
  static void ageDroneOdometry(PlannerNode& node) {
    node.last_odometry_received_ -= std::chrono::seconds(60);
  }
  static void guidanceExploreCycle(PlannerNode& node) {
    if (node.guidance_.mode().session_id.empty()) {
      mgg_msgs::srv::SetLocalPlannerMode::Request request;
      request.session_id = "explore-session";
      request.request_id = "explore-request";
      request.mode = request.EXPLORE;
      ASSERT_TRUE(node.guidance_.setMode(request));
    }
    node.guidanceTick();
    EXPECT_TRUE(node.best_path_.empty());
  }
  static bool fastTopologicalGuidance(
      PlannerNode& node, const Eigen::Vector3d& goal,
      std::vector<geometry_msgs::msg::Point>& route, std::string& reason) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    return node.fastTopologicalGuidanceRoute(goal, route, reason);
  }
  static void setKeyframeChains(
      PlannerNode& node,
      std::vector<std::vector<Eigen::Vector3d>> chains) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    node.keyframe_chains_ = std::move(chains);
  }
  static void guidanceMode(PlannerNode& node, const std::string& session,
                           mgg_msgs::msg::GlobalGuidance& published) {
    mgg_msgs::srv::SetLocalPlannerMode::Request request;
    request.session_id = session;
    request.request_id = "request";
    request.mode = request.EXPLORE;
    ASSERT_TRUE(node.guidance_.setMode(request));
    mgg::FrontierCluster cluster;
    cluster.id = 42;
    cluster.gain = 10000;
    node.guidance_target_ = cluster;
    published = node.guidance_.message(std::vector<geometry_msgs::msg::Point>(2), false,
                           "world", "target", node.now());
  }
  static void localGuidanceStatus(PlannerNode& node,
      const mgg_msgs::msg::GlobalGuidance& guidance, const std::string& value) {
    auto status = std::make_shared<mgg_msgs::msg::LocalPlannerStatus>();
    status->session_id = guidance.session_id;
    status->request_id = node.guidance_.mode().request_id;
    status->guidance_sequence_id = guidance.sequence_id;
    status->stamp = node.now();
    status->status = value;
    node.onLocalPlannerStatus(status);
  }
  static bool guidanceStatus(PlannerNode& node, const std::string& session,
                             std::uint64_t guidance_sequence) {
    auto status = std::make_shared<mgg_msgs::msg::LocalPlannerStatus>();
    status->session_id = session;
    status->request_id = "request";
    status->status = status->BLOCKED;
    status->stamp = node.now();
    status->guidance_sequence_id = guidance_sequence;
    node.onLocalPlannerStatus(status);
    return node.tour_set_aside_.count(42) != 0;
  }
  static void addCriticalGroups(PlannerNode& node, rclcpp::Executor& executor) {
    EXPECT_FALSE(node.input_callback_group_->automatically_add_to_executor_with_node());
    if (node.snapshot_callback_group_)
      EXPECT_FALSE(node.snapshot_callback_group_->automatically_add_to_executor_with_node());
    node.addInputCallbackGroupsTo(executor);
  }
  static void wireSnapshot(PlannerNode& node) {
    if (!node.snapshot_callback_group_)
      node.snapshot_callback_group_ = node.create_callback_group(
          rclcpp::CallbackGroupType::MutuallyExclusive,
          node.input_callback_group_->automatically_add_to_executor_with_node());
    rclcpp::SubscriptionOptions opts;
    opts.callback_group = node.snapshot_callback_group_;
    node.mapping_snapshot_sub_ = node.create_subscription<mgg_msgs::msg::MappingSnapshot>(
        "mapping_snapshot", rclcpp::QoS(1).transient_local(),
        [&node](mgg_msgs::msg::MappingSnapshot::ConstSharedPtr m) { node.onMappingSnapshot(m); }, opts);
  }
  static auto blockingService(PlannerNode& node, std::atomic<int>& entered,
                             std::atomic<bool>& release) {
    return node.create_service<std_srvs::srv::Trigger>("busy_planner",
        [&node, &entered, &release](std::shared_ptr<std_srvs::srv::Trigger::Request>,
                                  std::shared_ptr<std_srvs::srv::Trigger::Response>) {
          ++entered;
          std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
          while (!release) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }, rclcpp::ServicesQoS(), node.callback_group_);
  }
  static bool explorationCleared(PlannerNode& node) {
    std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    return node.best_path_.empty() && !node.exploration_target_;
  }
  static void retainExploration(PlannerNode& node) {
    node.best_path_ = {mgg::StateVec::Zero()};
    toward(node);
  }
  static void refresh(PlannerNode& node) { node.refreshMapRevision(); }
  static void offset(PlannerNode& node, const Eigen::Vector3d& offset) { node.robot_params_.center_offset = offset; }
  static void cancel(PlannerNode& node) { node.cancelPlanning(); }
  static void heartbeat(PlannerNode& node, const mgg::MolaSnapshotRequest& request) {
    auto msg = std::make_shared<mgg_msgs::msg::MappingSnapshot>();
    msg->component_id = request.component_id;
    msg->epoch = request.epoch;
    msg->graph_revision = request.graph_revision;
    msg->geometry_revision = request.geometry_revision;
    msg->source_stamp = rclcpp::Time(static_cast<int64_t>(request.source_stamp_ns));
    const auto& transform = request.component_from_navigation;
    auto& out = msg->component_from_navigation;
    out.translation.x = transform.translation().x();
    out.translation.y = transform.translation().y();
    out.translation.z = transform.translation().z();
    const Eigen::Quaterniond q(transform.linear());
    out.rotation.x = q.x(); out.rotation.y = q.y();
    out.rotation.z = q.z(); out.rotation.w = q.w();
    node.onMappingSnapshot(msg);
  }
  static double latestX(PlannerNode& node) {
    std::lock_guard<std::mutex> lock(node.input_mutex_);
    return node.latest_odometry_ ? node.latest_odometry_->pose.pose.position.x : -999;
  }
  static void holdPlanner(PlannerNode& node, std::atomic<bool>& entered) {
    std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    entered = true;
    std::this_thread::sleep_for(std::chrono::seconds(5));
  }
  static double drainLatestX(PlannerNode& node) {
    std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    node.applyLatestOdometry();
    return node.current_state_.x();
  }
  static void toward(PlannerNode& node) { node.exploration_target_ = Eigen::Vector3d(2, 0, 0); }

  static void replaceGlobalRoute(PlannerNode& node, const mgg::StateVec& from,
                                 const mgg::StateVec& to) {
    node.global_graph_->reset();
    auto* a = new mgg::Vertex(node.global_graph_->generateVertexID(), from);
    a->robot_id = node.planning_params_.robot_id;
    node.global_graph_->addVertex(a);
    // Adding the root resets the graph ID counter: allocate the next ID after it.
    auto* b = new mgg::Vertex(node.global_graph_->generateVertexID(), to);
    b->robot_id = node.planning_params_.robot_id;
    node.global_graph_->addVertex(b);
    node.global_graph_->addEdge(a, b, (to - from).head<3>().norm());
    ++node.graph_revision_;
  }
  static CountingBoxMap* countBoxQueries(PlannerNode& node) {
    auto map = std::make_unique<CountingBoxMap>();
    auto* result = map.get();
    // Disconnect callbacks before replacing their MOLA target.
    node.mapping_snapshot_sub_.reset();
    node.mola_map_ = nullptr;
    node.map_ = std::move(map);
    node.ground_ = std::make_unique<mgg::GroundProjection>(*node.map_, node.planning_params_);
    return result;
  }
  static std::vector<mgg::FrontierCluster> frontierClusters(PlannerNode& node) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    return node.globalFrontierClusters();  // deliberately no caller-side lease
  }
  static void useMolaMap(PlannerNode& node, std::unique_ptr<mgg::MolaMap> map) {
    node.mola_map_ = map.get();
    node.map_ = std::move(map);
    node.ground_ = std::make_unique<mgg::GroundProjection>(
        *node.map_, node.planning_params_);
  }
  /// Hands the MOLA map in service `request`; a valid one is awaited until
  /// its snapshot serves. An invalid one withdraws the snapshot at once.
  static bool requestMapSnapshot(PlannerNode& node,
                                 const mgg::MolaSnapshotRequest& request) {
    node.mola_map_->requestSnapshot(request);
    for (int i = 0; i < 400 && !request.component_id.empty() &&
                    !node.mola_map_->getStatus();
         ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return node.mola_map_->getStatus();
  }
  static void useResamplingTestTerrain(PlannerNode& node, double rise = 0.215, bool ramp = false) {
    useTerrainTopsAlongX(node, [rise, ramp](std::int64_t x) {
      return ramp ? std::max<std::int64_t>(0, x) * rise : x == 1 ? rise : 0.0;
    });
  }
  /// 0.2 m terrain columns whose top depends on the x cell only.
  static void useTerrainTopsAlongX(PlannerNode& node,
                                   const std::function<double(std::int64_t)>& top) {
    std::map<std::pair<std::int64_t, std::int64_t>, double> tops;
    for (int x = -10; x < 20; ++x)  // a NaN top leaves the column unmapped
      for (int y = -10; y < 10; ++y)
        if (!std::isnan(top(x))) tops[{x, y}] = top(x);
    node.mola_map_ = nullptr;
    node.map_ = std::make_unique<mgg_test::TerrainFixture>(0.2, tops);
    node.robot_params_.type = mgg::RobotType::kGroundRobot;
    node.robot_params_.size = Eigen::Vector3d::Constant(0.02);
    node.planning_params_.max_ground_height = 0.5;
    node.planning_params_.max_step_height = 0.15;
    node.planning_params_.max_inclination = 27 * M_PI / 180;
    node.planning_params_.path_interpolation_distance = 0.25;
    node.planning_params_.path_clearance_margin = 0;
    node.ground_ = std::make_unique<mgg::GroundProjection>(
        *node.map_, node.planning_params_);
  }
  static void captureTerrainRootAtDrivingPose(PlannerNode& node,
                                               const mgg::StateVec& root) {
    node.current_state_ = root;
    node.current_state_.z() -= node.planning_params_.max_ground_height -
                               node.robot_params_.size.z() / 2.0;
    node.capturePlanningTerrainRoot();
  }
  /// The final sent-path certifier (groundPosePairsAdmissible) on `path`.
  static bool sentGroundPathAdmissible(PlannerNode& node,
                                       const std::vector<mgg::StateVec>& path) {
    std::vector<geometry_msgs::msg::Pose> poses;
    for (const auto& state : path) poses.push_back(toPoseMsg(state));
    return node.groundPosePairsAdmissible(poses);
  }
  static void useSceneMap(PlannerNode& node, std::unique_ptr<mgg_test::NativeSceneMap> map) {
    // Disconnect callbacks before replacing their MOLA target.
    node.mapping_snapshot_sub_.reset();
    node.mola_map_ = nullptr;
    node.map_ = std::move(map);
    node.ground_ = std::make_unique<mgg::GroundProjection>(
        *node.map_, node.planning_params_);
  }
  static mgg::VolumetricGain tallRoomGainAt(PlannerNode& node, double x) {
    auto& sensor = node.sensors_["test_lidar"];
    sensor.max_range = 3.0;
    sensor.fov.y() = M_PI / 2.0;
    sensor.resolution.y() = M_PI / 12.0;
    sensor.update();
    const mgg::StateVec state(x, 0, 0.35, 0);
    node.global_space_.setCenter(state, true);
    mgg::VolumetricGain gain;
    const bool previous = node.planning_params_.ground_gain_full_scan;
    node.planning_params_.ground_gain_full_scan = true;
    mgg::computeVolumetricGain(state, gain, node.makeGainContext());
    node.planning_params_.ground_gain_full_scan = previous;
    return gain;
  }
  static void recheckFrontiersNear(PlannerNode& node, double x) {
    node.local_graph_->reset();
    auto* a = new mgg::Vertex(0, mgg::StateVec(x - 0.5, 0, 0.35, 0));
    auto* b = new mgg::Vertex(1, mgg::StateVec(x, 0, 0.35, 0));
    node.local_graph_->addVertex(a);
    node.local_graph_->addVertex(b);
    node.local_graph_->addEdge(a, b, 0.5);
    node.addFrontiers();
  }
  static void setReportedUnknown(PlannerNode& node, int id, int count) {
    auto& gain = node.global_graph_->getVertex(id)->vol_gain;
    gain.num_unknown_voxels = count;
    gain.is_frontier = true;
  }
  /// Sets the tour's cluster `id`, as the last refreshTour offered it,
  /// aside.
  static void setTourAside(PlannerNode& node, mgg::ClusterId id) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    for (const mgg::FrontierCluster& cluster : node.tour_clusters_) {
      if (cluster.id == id) {
        node.setTourClusterAside(cluster, node.tour_params_.route_retry_s);
        return;
      }
    }
    ADD_FAILURE() << "no tour cluster " << id;
  }

  /// Advance an aside past its retry deadline without sleeping.
  static void expireTourAside(PlannerNode& node, mgg::ClusterId id) {
    auto& aside = node.tour_set_aside_.at(id);
    aside.at_s = node.now().seconds() - aside.retry_s - 1.0;
  }
  static void setTourRetry(PlannerNode& node, double seconds) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    node.tour_params_.route_retry_s = seconds;
  }
  static void seedExpansionSampler(PlannerNode& node, unsigned seed) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    node.random_sampler_.reset(seed);
  }
  static void setGlobalVertexType(PlannerNode& node, int id,
                                  mgg::VertexType type) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    node.findGlobalVertex(id)->type = type;
  }
  /// How long the tour's cluster `id` is set aside for; -1 when it is not.
  static double tourAsideRetry(PlannerNode& node, mgg::ClusterId id) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    const auto found = node.tour_set_aside_.find(id);
    return found == node.tour_set_aside_.end() ? -1.0 : found->second.retry_s;
  }
  /// Odometry at (x, y) facing `yaw`.
  static void acceptOdometryFacing(PlannerNode& node, double x, double y,
                                   double yaw, double stamp_s, double z = 0.075) {
    auto msg = std::make_shared<nav_msgs::msg::Odometry>();
    msg->header.stamp.sec = static_cast<std::int32_t>(stamp_s);
    msg->pose.pose.position.x = x;
    msg->pose.pose.position.y = y;
    msg->pose.pose.position.z = z;
    msg->pose.pose.orientation.z = std::sin(yaw / 2.0);
    msg->pose.pose.orientation.w = std::cos(yaw / 2.0);
    node.onOdometry(msg);
    // Deterministic substitute for the planner-thread maintenance tick.
    std::unique_lock<std::recursive_mutex> lock(node.planner_mutex_, std::try_to_lock);
    if (lock.owns_lock()) node.applyLatestOdometry();
  }
  static void setFrontierOwner(PlannerNode& node, int id, int owner) {
    node.global_graph_->getVertex(id)->robot_id = owner;
  }
  /// The robot's size extension, and the bound mode a request has set.
  static void setBoundMode(PlannerNode& node, double extension,
                           mgg::BoundModeType mode) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    node.robot_params_.size_extension = Eigen::Vector3d(extension, extension, 0.0);
    node.robot_params_.bound_mode = mode;
  }
  /// The coverage link budget in force, the per-frontier candidate
  /// limit, and whether the budget was raised to it (an error logged).
  static int fleetCoverageLinkBudget(PlannerNode& node) {
    return node.fleet_coverage_max_link_checks_;
  }
  static int fleetCoverageLinksPerFrontier(PlannerNode& node) {
    return node.fleet_coverage_max_links_per_frontier_;
  }
  static bool fleetCoverageLinkBudgetRaised(PlannerNode& node) {
    return node.fleet_coverage_link_budget_raised_;
  }
  /// The owner of vertex `id`, a peer's, marked it visited (event E1).
  static void markOwnerVisited(PlannerNode& node, int id) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    node.global_graph_->getVertex(id)->owner_visited = true;
  }
  static void configureGroundRobot(PlannerNode& node) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    node.robot_params_.type = mgg::RobotType::kGroundRobot;
    node.robot_params_.size = Eigen::Vector3d(0.20, 0.20, 0.15);
    node.robot_params_.size_extension.setZero();
    node.robot_params_.size_extension_min.setZero();
    node.robot_params_.bound_mode = mgg::BoundModeType::kExactBound;
    node.planning_params_.max_ground_height = 0.30;
    node.planning_params_.max_step_height = 0.10;
    node.planning_params_.max_inclination = 0.52;
    node.planning_params_.edge_length_min = 0.05;
    node.planning_params_.edge_length_max = 0.55;
    node.planning_params_.edge_overshoot = 0.0;
    node.planning_params_.num_vertices_max = 200;
    node.planning_params_.num_edges_max = 800;
    node.planning_params_.num_loops_max = 200;
    node.planning_params_.path_interpolation_distance = 0.10;
    node.global_vertex_spacing_ = 0.50;
    node.grid_params_.min_val = Eigen::Vector3d(-1.0, -1.0, 0.0);
    node.grid_params_.max_val = Eigen::Vector3d(3.0, 1.0, 0.0);
    node.grid_params_.resolution = Eigen::Vector3d(0.50, 0.50, 0.20);
    node.global_space_.setBound(Eigen::Vector3d(-4.0, -4.0, -1.0),
                                Eigen::Vector3d(8.0, 4.0, 2.0));
    node.global_space_.min_extension.setZero();
    node.global_space_.max_extension.setZero();
    mgg::SensorParams sensor;
    sensor.type = mgg::SensorType::kLidar;
    sensor.max_range = 2.0;
    sensor.fov = Eigen::Vector2d(M_PI / 2.0, 0.20);
    sensor.resolution = Eigen::Vector2d(M_PI / 8.0, 0.20);
    sensor.frontier_percentage_threshold = 0.01;
    sensor.update();
    node.sensors_["test_lidar"] = sensor;
    node.planning_params_.exp_sensor_list = {"test_lidar"};
    node.odometry_stale_s_ = 3600.0;
  }

  /// Mapped floor at z = 0 over [xmin, xmax] x [ymin, ymax], observed by
  /// vertical rays, and a free body volume above it. Space outside the
  /// rectangle stays unknown, which is what the lattice's frontiers look at.
  /// The floor is observed at the centre of every 0.1 m voxel from the one
  /// holding xmin (ymin) up: stepping 0.1 m from a bound drifts across voxel
  /// boundaries and leaves rows of floor unobserved, which the planner does
  /// not drive onto (min_observed_ground_fraction).
  static void observeFloor(PlannerNode& node, double xmin, double xmax,
                           double ymin, double ymax,
                           bool at_voxel_centres = true) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    std::vector<Eigen::Vector3d> floor;
    const auto first = [at_voxel_centres](double v) {
      return at_voxel_centres ? (std::floor(v / 0.10 + 1e-6) + 0.5) * 0.10
                              : v;
    };
    const double past = at_voxel_centres ? 0.05 : 0.0;
    for (double x = first(xmin); x <= xmax + past + 1e-9; x += 0.10) {
      for (double y = first(ymin); y <= ymax + past + 1e-9; y += 0.10) {
        floor.emplace_back(x, y, 0.0);
      }
    }
    for (int repeat = 0; repeat < 6; ++repeat) {
      for (const Eigen::Vector3d& p : floor) {
        sceneMap(node).insertPointCloud({p}, Eigen::Vector3d(p.x(), p.y(), 1.5));
      }
    }
    sceneMap(node).augmentFreeBox(
        Eigen::Vector3d(0.5 * (xmin + xmax), 0.5 * (ymin + ymax), 0.40),
        Eigen::Vector3d(xmax - xmin, ymax - ymin, 0.60));
    ++node.map_revision_;
  }

  static void acceptOdometry(PlannerNode& node, double x, double y,
                             double stamp_s) {
    auto msg = std::make_shared<nav_msgs::msg::Odometry>();
    msg->header.stamp.sec = static_cast<std::int32_t>(stamp_s);
    msg->pose.pose.position.x = x;
    msg->pose.pose.position.y = y;
    msg->pose.pose.position.z = 0.075;
    msg->pose.pose.orientation.w = 1.0;
    node.onOdometry(msg);
    // Deterministic substitute for the planner-thread maintenance tick.
    std::unique_lock<std::recursive_mutex> lock(node.planner_mutex_, std::try_to_lock);
    if (lock.owns_lock()) node.applyLatestOdometry();
  }

  static void acceptOdometry(
      PlannerNode& node, const nav_msgs::msg::Odometry::SharedPtr& msg) {
    node.onOdometry(msg);
    // Deterministic substitute for the planner-thread maintenance tick.
    std::unique_lock<std::recursive_mutex> lock(node.planner_mutex_, std::try_to_lock);
    if (lock.owns_lock()) node.applyLatestOdometry();
  }

  static int globalVertices(PlannerNode& node) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    return node.global_graph_->getNumVertices();
  }
  static std::uint64_t graphRevision(PlannerNode& node) {
    return node.graph_revision_;
  }
  static int globalEdges(PlannerNode& node) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    return node.global_graph_->getNumEdges();
  }
  static void observeRaisedRing(PlannerNode& node, double inner, double outer,
                                double z) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    for (double x = -outer; x <= outer + 1e-9; x += 0.1) {
      for (double y = -outer; y <= outer + 1e-9; y += 0.1) {
        if (std::max(std::abs(x), std::abs(y)) < inner) continue;
        for (int repeat = 0; repeat < 8; ++repeat) {
          sceneMap(node).insertPointCloud({Eigen::Vector3d(x, y, z)},
                                            Eigen::Vector3d(x, y, 1.5));
        }
      }
    }
    ++node.map_revision_;
  }
  /// A wall this robot has seen, across y = `y` from x0 to x1.
  static void observeWall(PlannerNode& node, double x0, double x1, double y) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    for (double x = x0; x <= x1 + 1e-9; x += 0.1) {
      for (double z = 0.1; z <= 0.6 + 1e-9; z += 0.1) {
        for (int repeat = 0; repeat < 6; ++repeat) {
          sceneMap(node).insertPointCloud({Eigen::Vector3d(x, y, z)},
                                            Eigen::Vector3d(x, y - 1.0, z));
        }
      }
    }
    ++node.map_revision_;
  }
  /// A wall this robot has seen, across x = `x` from y0 to y1.
  static void observeWallAlongY(PlannerNode& node, double y0, double y1,
                                double x) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    for (double y = y0; y <= y1 + 1e-9; y += 0.1) {
      for (double z = 0.1; z <= 0.6 + 1e-9; z += 0.1) {
        for (int repeat = 0; repeat < 6; ++repeat) {
          sceneMap(node).insertPointCloud({Eigen::Vector3d(x, y, z)},
                                            Eigen::Vector3d(x - 1.0, y, z));
        }
      }
    }
    ++node.map_revision_;
  }
  /// A vertex of `robot_id`'s merged roadmap joined to nothing, as a part of
  /// it cut off by the merge's step and grade filter would be.
  static void addDisconnectedNeighbourVertex(PlannerNode& node, int robot_id,
                                             double x, double y, double z) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    auto* vertex = new mgg::Vertex(node.global_graph_->generateVertexID(),
                                   mgg::StateVec(x, y, z, 0.0));
    vertex->robot_id = robot_id;
    node.global_graph_->addNeighbourVertex(vertex, 1000000);
  }
  /// The no-go zones in force, planning frame.
  static std::vector<Eigen::Vector2d> noGoZones(PlannerNode& node) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    return node.no_go_zones_;
  }
  static rclcpp::CallbackGroupType noGoZonesCallbackGroupType(
      PlannerNode& node) {
    return node.no_go_zones_group_->type();
  }

  /// The planner mutex, held as a plan request holds it.
  static std::unique_lock<std::recursive_mutex> holdPlannerMutex(
      PlannerNode& node) {
    return std::unique_lock<std::recursive_mutex>(node.planner_mutex_);
  }

  /// No-go zones at `points`, as SwarmDeck publishes them.
  static void receiveNoGoZones(PlannerNode& node, const std::string& frame,
                               const std::vector<Eigen::Vector2d>& points) {
    auto msg = std::make_shared<geometry_msgs::msg::PoseArray>();
    msg->header.frame_id = frame;
    for (const Eigen::Vector2d& p : points) {
      geometry_msgs::msg::Pose pose;
      pose.position.x = p.x();
      pose.position.y = p.y();
      pose.orientation.w = 1.0;
      msg->poses.push_back(pose);
    }
    node.onNoGoZones(msg);
  }
  static void receiveNoGoDiscs(PlannerNode& node, const std::string& frame,
                               const std::vector<Eigen::Vector3d>& discs) {
    auto msg = std::make_shared<geometry_msgs::msg::PoseArray>();
    msg->header.frame_id = frame;
    for (const auto& disc : discs) {
      geometry_msgs::msg::Pose pose;
      pose.position.x = disc.x();
      pose.position.y = disc.y();
      pose.position.z = disc.z();  // centre-line reach, not altitude
      msg->poses.push_back(pose);
    }
    node.onNoGoDiscs(msg);
  }
  /// scouting_exclusions as the drone's adapter publishes them: x/y the
  /// centre, z the centre-line reach.
  static void receiveScoutingExclusions(PlannerNode& node, const std::string& frame,
                                        const std::vector<Eigen::Vector3d>& discs) {
    auto msg = std::make_shared<geometry_msgs::msg::PoseArray>();
    msg->header.frame_id = frame;
    for (const auto& disc : discs) {
      geometry_msgs::msg::Pose pose;
      pose.position.x = disc.x();
      pose.position.y = disc.y();
      pose.position.z = disc.z();
      msg->poses.push_back(pose);
    }
    node.onScoutingExclusions(msg);
  }
  /// Whether an exploration path through these XY points keeps to them.
  static bool scoutingAdmits(PlannerNode& node,
                             const std::vector<Eigen::Vector2d>& points) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    node.refreshScoutingExclusions();
    std::vector<mgg::StateVec> path;
    for (const auto& p : points) path.emplace_back(p.x(), p.y(), 0.075, 0.0);
    return node.scoutingPathAdmissible(path);
  }
  /// The exclusions were last received `seconds` earlier than they were.
  static void ageScoutingExclusions(PlannerNode& node, double seconds) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    node.scouting_exclusions_received_ -=
        std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            std::chrono::duration<double>(seconds));
  }
  static PlannerNode::ScoutingExclusionCounters scoutingCounters(PlannerNode& node) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    return node.scouting_counters_;
  }
  static bool noGoAdmits(PlannerNode& node, const std::vector<mgg::StateVec>& path) {
    return node.noGoAdmissible(path);
  }
  static void setCommunicationRange(PlannerNode& node, double range) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    node.communication_range_ = range;
  }
  static bool isQuarantined(PlannerNode& node, int robot_id) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    return node.global_graph_->isQuarantined(robot_id);
  }
  /// Quarantines `robot_id`'s roadmap, as an expired transform does.
  static void quarantine(PlannerNode& node, int robot_id) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    node.global_graph_->disconnectNeighbourGraph(robot_id);
  }
  static void release(PlannerNode& node, int robot_id) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    node.global_graph_->releaseNeighbourGraph(robot_id);
  }
  /// runGlobalPlanner outside a plan request, optionally resuming a target.
  static bool runGlobalPlanner(PlannerNode& node, std::string& reason,
                               int target_id = -1) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    return node.runGlobalPlanner(target_id, reason);
  }
  static bool isGlobalFrontier(PlannerNode& node, int id) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    return node.global_graph_->getVertex(id)->type == mgg::VertexType::kFrontier;
  }
  static int buildLocalUnknownGain(PlannerNode& node) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    node.buildLocalGraph();
    int unknown = 0;
    for (const auto& [id, vertex] : node.local_graph_->vertices_map_) {
      if (vertex) unknown += vertex->vol_gain.num_unknown_voxels;
    }
    return unknown;
  }
  static std::vector<mgg::StateVec> bestPath(PlannerNode& node) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    return node.best_path_;
  }
  static std::string completionWithheld(PlannerNode& node) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    return node.completionWithheld();
  }
  static void setGlobalSearchBudget(PlannerNode& node, double seconds) {
    node.planning_params_.global_search_time_budget_s = seconds;
  }
  /// Edges touching `robot_id`'s merged vertices.
  static std::size_t neighbourEdges(PlannerNode& node, int robot_id) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    std::size_t edges = 0;
    const auto found = node.global_graph_->vertex_by_robot_id_.find(robot_id);
    if (found == node.global_graph_->vertex_by_robot_id_.end()) return 0;
    for (const auto& entry : found->second) {
      const auto adjacent = node.global_graph_->edge_map_.find(entry.second->id);
      if (adjacent != node.global_graph_->edge_map_.end()) {
        edges += adjacent->second.size();
      }
    }
    return edges;
  }
  /// Space this robot has seen empty: a box of `size` centred on `center`.
  static void observeFreeBox(PlannerNode& node, const Eigen::Vector3d& center,
                             const Eigen::Vector3d& size) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    sceneMap(node).augmentFreeBox(center, size);
    ++node.map_revision_;
  }
  /// One occupied return at `p`, observed from 1 m below it.
  static void observeOccupied(PlannerNode& node, const Eigen::Vector3d& p) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    for (int repeat = 0; repeat < 8; ++repeat) {
      sceneMap(node).insertPointCloud({p}, p - Eigen::Vector3d(0, 0, 1.0));
    }
    ++node.map_revision_;
  }
  static bool observedArrivalDisk(PlannerNode& node, const mgg::StateVec& goal) {
    return mgg::observedArrivalDisk(*node.map_, node.robot_params_, node.planning_params_,
                                   goal, node.reach_distance_);
  }
  static std::optional<mgg::StandingStart> standingStart(PlannerNode& node) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    return node.standingStart();
  }
  /// An edge's status as the node's lattice checks it, with its standing
  /// start.
  static mgg::ProjectedEdgeStatus edgeStatus(PlannerNode& node,
                                             const Eigen::Vector3d& from,
                                             const Eigen::Vector3d& to) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    mgg::GroundProjection ground(*node.map_, node.planning_params_);
    ground.setStandingStart(node.standingStart());
    std::vector<Eigen::Vector3d> path;
    return ground.getProjectedEdgeStatus(
        from, to, node.robot_params_.getPlanningSize(), false, path, false);
  }
  static void setHangingRootReach(PlannerNode& node, double reach) {
    node.hanging_root_edge_length_max_ = reach;
  }
  static void benchmarkLocalGain(PlannerNode& node, const std::string& scene) {
    EXPECT_GT(node.local_graph_->getNumVertices(), 1);
    for (auto& [name, sensor] : node.sensors_) {
      sensor.fov.y() = M_PI / 3;
      sensor.update();
    }
    // Selection has now rewritten is_leaf_vertex. The original local request
    // evaluated all admitted vertices before that rewrite; hold that set fixed.
    mgg::test::benchmarkGainModels(scene, *node.local_graph_, node.makeGainContext(),
                                  false, node.current_state_[3]);
  }
  // Gain-only comparison on the captured botman map and this branch's fixed
  // admitted lattice. Nominal planning body/legacy unknown-air admission match
  // the benchmark's legacy_relaxed policy, not a deployment recommendation.
  static bool configureBotmanGainFixture(PlannerNode& node, const std::string& root) {
    node.robot_params_.type = mgg::RobotType::kGroundRobot;
    node.robot_params_.size = Eigen::Vector3d(1.344, .778, 1.22);
    node.robot_params_.size_extension = Eigen::Vector3d::Constant(.05);
    node.robot_params_.size_extension_min.setZero();
    node.robot_params_.center_offset.setZero();
    node.robot_params_.bound_mode = mgg::BoundModeType::kExtendedBound;
    auto& p = node.planning_params_;
    p.edge_length_min = .05; p.edge_length_max = 1; p.edge_overshoot = 0;
    p.num_vertices_max = 500; p.num_edges_max = 10000;
    p.num_loops_cutoff = 2000; p.num_loops_max = 200000;
    p.nearest_range = .6; p.nearest_range_z = .15;
    p.nearest_range_min = .05; p.nearest_range_max = 1;
    p.path_interpolation_distance = .25;
    p.max_ground_height = .935; p.max_step_height = .15;
    p.max_inclination = 27 * M_PI / 180; p.max_footprint_tilt = 20 * M_PI / 180;
    p.max_footprint_step = .1; p.path_clearance_margin = .6;
    p.unknown_voxel_gain = 60; p.free_voxel_gain = 0; p.occupied_voxel_gain = 0;
    p.leafs_only_for_volumetric_gain = true;
    node.allow_unknown_lattice_body_ = true;
    node.hanging_root_edge_length_max_ = 1;
    // Gain models are compared on one lattice per start. mgg-astar's request
    // budget time-slices lattice growth, which varies with host load; the
    // production-budget botman measurement is BotmanFixtureFullServicesBenchmark.
    node.lattice_time_budget_s_ = 0;
    node.grid_params_.min_val = Eigen::Vector3d(-6, -6, -.2);
    node.grid_params_.max_val = Eigen::Vector3d(6, 6, .3);
    node.grid_params_.resolution = Eigen::Vector3d(.4, .4, .1);
    node.global_space_.setBound(Eigen::Vector3d(-20, -20, -3),
                                Eigen::Vector3d(20, 20, 5));
    nlohmann::json source;
    std::ifstream(root + "/mola/source.json") >> source;
    const auto& manifest = source.at("manifests").at(0);
    mgg::MolaSnapshotRequest request;
    request.component_id = manifest.at("graph_revision").at("component_id");
    request.epoch = manifest.at("graph_revision").at("epoch");
    request.graph_revision = manifest.at("graph_revision").at("revision");
    request.geometry_revision = manifest.at("geometry_revision");
    for (const auto& submap : manifest.at("submaps"))
      request.source_stamp_ns = std::max<std::uint64_t>(request.source_stamp_ns,
          submap.value("observed_at_ns", std::uint64_t{0}));
    node.mola_map_->requestSnapshot(request);
    for (int i = 0; i < 400 && !node.mola_map_->getStatus(); ++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    node.mapping_snapshot_.component_id = request.component_id;
    node.mapping_snapshot_.epoch = request.epoch;
    node.mapping_snapshot_.component_from_navigation.rotation.w = 1;
    node.have_mapping_snapshot_ = true;
    mgg::SensorParams sensor;
    sensor.max_range = 20; sensor.mount_height = .61;
    sensor.fov = Eigen::Vector2d(2 * M_PI, M_PI / 3);
    sensor.resolution = Eigen::Vector2d::Constant(M_PI / 36);
    sensor.update();
    node.sensors_["VLP16"] = sensor;
    p.exp_sensor_list = {"VLP16"};
    return node.mola_map_->getStatus();
  }
  static void setGroundGainFullScan(PlannerNode& node, bool enabled) {
    node.planning_params_.ground_gain_full_scan = enabled;
  }
  static auto localGainEvidence(PlannerNode& node) {
    std::vector<std::tuple<int, int, int, int, bool, double>> evidence;
    for (const auto& [id, vertex] : node.local_graph_->vertices_map_) {
      const auto& gain = vertex->vol_gain;
      evidence.emplace_back(id, gain.num_unknown_voxels, gain.num_free_voxels,
                            gain.num_occupied_voxels, gain.is_frontier, gain.gain);
    }
    std::sort(evidence.begin(), evidence.end());
    return evidence;
  }
  static void useBistroScoutGain(PlannerNode& node) {
    auto& sensor = node.sensors_.at("test_lidar");
    sensor.max_range = 20;
    sensor.fov = Eigen::Vector2d(2 * M_PI, M_PI / 4);
    sensor.resolution = Eigen::Vector2d::Constant(M_PI / 36);
    sensor.mount_height = 0.45;
    sensor.update();
    node.robot_params_.size = Eigen::Vector3d(0.8, 0.5, 0.245);
    node.planning_params_.unknown_voxel_gain = 60;
    node.planning_params_.free_voxel_gain = 0;
    node.planning_params_.occupied_voxel_gain = 0;
    node.planning_params_.leafs_only_for_volumetric_gain = true;
    node.planning_params_.cluster_vertices_for_gain = true;
    node.planning_params_.clustering_radius = 1.0;
    node.global_space_.setBound(Eigen::Vector3d(-5, -5, -1),
                                Eigen::Vector3d(25, 5, 5));
  }
  /// One local plan, as a plan request runs it: its log summary.
  static std::string buildLocalGraph(PlannerNode& node) {
    return node.buildLocalGraph();
  }
  static int keyframeReadErrorsLogged(PlannerNode& node) {
    return node.keyframe_read_errors_logged_;
  }
  static void plan(PlannerNode& node,
                   std::shared_ptr<mgg_msgs::srv::PlannerSrv::Response> response) {
    node.onPlanRequest(std::make_shared<mgg_msgs::srv::PlannerSrv::Request>(),
                       response);
  }
  /// The robot's configured bound mode and its size extension.
  static void setBound(PlannerNode& node, mgg::BoundModeType mode,
                       double extension) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    node.robot_params_.bound_mode = mode;
    node.robot_params_.size_extension = Eigen::Vector3d(extension, extension, 0.0);
  }
  /// Whether the robot has room to turn in place at `state`: roomToTurn,
  /// its turn space observed.
  static bool roomToTurnObserved(PlannerNode& node,
                                 const mgg::StateVec& state) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    return mgg::roomToTurn(*node.map_, node.robot_params_,
                           node.planning_params_, state);
  }
  static void setDrivingHeight(PlannerNode& node, double height) {
    node.planning_params_.max_ground_height = height;
  }
  /// T_ours_theirs as a planar translation, as robot_poses.py sends it.
  static void receiveTransform(PlannerNode& node, const std::string& ours,
                               const std::string& theirs, double x, double y) {
    auto msg = std::make_shared<tf2_msgs::msg::TFMessage>();
    geometry_msgs::msg::TransformStamped t;
    t.header.frame_id = ours;
    t.child_frame_id = theirs;
    t.transform.translation.x = x;
    t.transform.translation.y = y;
    t.transform.rotation.w = 1.0;
    msg->transforms.push_back(t);
    node.onNeighbourTransforms(msg);
  }
  static mgg_msgs::msg::Graph ownGraph(PlannerNode& node) {
    return node.ownGraphMessage();
  }
  static void receiveGraph(PlannerNode& node, const mgg_msgs::msg::Graph& g) {
    node.onNeighbourGraph(std::make_shared<mgg_msgs::msg::Graph>(g));
  }
  /// The heights of the merged vertices of `robot_id`.
  static std::vector<double> neighbourHeights(PlannerNode& node,
                                              int robot_id) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    std::vector<double> heights;
    const auto found = node.global_graph_->vertex_by_robot_id_.find(robot_id);
    if (found == node.global_graph_->vertex_by_robot_id_.end()) return heights;
    for (const auto& entry : found->second) {
      if (entry.second != nullptr) heights.push_back(entry.second->state.z());
    }
    return heights;
  }
  /// shortcutAndResample on `path`; returns the routes sent unshortcut so
  /// far.
  static int shortcutAndResample(PlannerNode& node,
                                 std::vector<mgg::StateVec>& path,
                                 const mgg::PathOkFn& turns_ok) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    node.shortcutAndResample(path, turns_ok);
    return node.shortcut_turn_reverts_;
  }
  /// A robot `length` along x and `width` across, box and all.
  static void setRobotFootprint(PlannerNode& node, double length,
                                double width) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    node.robot_params_.size.x() = length;
    node.robot_params_.size.y() = width;
  }
  /// Gain counts unknown voxels only, as the deployed configurations
  /// (mgg_argos/config/*.yaml) have it.
  static void gainFromUnknownVoxelsOnly(PlannerNode& node) {
    node.planning_params_.free_voxel_gain = 0.0;
    node.planning_params_.occupied_voxel_gain = 0.0;
  }
  /// The lattice spans `lo` to `hi` in x and y around the robot.
  static void setLattice(PlannerNode& node, const Eigen::Vector2d& lo,
                         const Eigen::Vector2d& hi) {
    node.grid_params_.min_val.head<2>() = lo;
    node.grid_params_.max_val.head<2>() = hi;
  }
  /// The test lidar sees all round, so no direction has more gain for the
  /// way a viewpoint faces.
  static void seeAllRound(PlannerNode& node) {
    mgg::SensorParams& sensor = node.sensors_["test_lidar"];
    sensor.fov.x() = 2.0 * M_PI;
    sensor.update();
  }
  static std::shared_ptr<mgg_msgs::srv::PlannerSetExplorationRegion::Response>
  setExplorationRegion(PlannerNode& node, bool active,
                       const Eigen::Vector3d& min, const Eigen::Vector3d& max) {
    auto request =
        std::make_shared<mgg_msgs::srv::PlannerSetExplorationRegion::Request>();
    request->active = active;
    request->min.x = min.x();
    request->min.y = min.y();
    request->min.z = min.z();
    request->max.x = max.x();
    request->max.y = max.y();
    request->max.z = max.z();
    auto response =
        std::make_shared<mgg_msgs::srv::PlannerSetExplorationRegion::Response>();
    node.onExplorationRegionRequest(request, response);
    return response;
  }
  static std::vector<mgg::FrontierCluster> insideExplorationRegion(
      PlannerNode& node, std::vector<mgg::FrontierCluster> clusters) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    return node.insideExplorationRegion(std::move(clusters));
  }
  static std::vector<mgg::FrontierCluster> tourCandidates(
      PlannerNode& node, std::vector<mgg::FrontierCluster> clusters) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    return node.tourCandidates(std::move(clusters));
  }
  static std::uint64_t scoutingRevision(PlannerNode& node) {
    node.refreshScoutingExclusions();
    return node.scouting_revision_;
  }
  // Cache an empty tour: candidate IDs and graph revision stay unchanged,
  // so only an assignment/region change can require another solve.
  static void solveEmptyTour(PlannerNode& node) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    const auto clusters = node.tourCandidates({});
    node.tour_planner_->solve(clusters, mgg::TourCostMatrix{},
                              node.graph_revision_,
                              node.tour_assignment_version_, 0.0);
  }
  static bool emptyTourNeedsSolve(PlannerNode& node) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    const auto clusters = node.tourCandidates({});
    return node.tour_planner_->needsSolve(clusters, node.graph_revision_,
                                         node.tour_assignment_version_, 100.0);
  }
  static std::optional<Eigen::Vector3d> explorationTarget(PlannerNode& node) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    return node.exploration_target_;
  }
  static void applyPendingCancel(PlannerNode& node) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    node.applyPendingCancel();
  }
  static void setMinObservedGround(PlannerNode& node, double fraction) {
    node.planning_params_.min_observed_ground_fraction = fraction;
  }
  /// The exploration target service, as SwarmDeck calls it.
  static void requestExplorationTarget(PlannerNode& node, bool active,
                                       const Eigen::Vector3d& target) {
    auto request = std::make_shared<
        mgg_msgs::srv::PlannerSetExplorationTarget::Request>();
    request->active = active;
    request->target.x = target.x();
    request->target.y = target.y();
    request->target.z = target.z();
    auto response = std::make_shared<
        mgg_msgs::srv::PlannerSetExplorationTarget::Response>();
    node.onExplorationTargetRequest(request, response);
  }
  /// The robot at (x, y) facing `yaw`, at driving height over the map.
  static mgg::StateVec drivingState(PlannerNode& node, double x, double y,
                                    double yaw) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    mgg::StateVec state(x, y, 0.075, yaw);
    EXPECT_TRUE(node.projectToDrivingHeight(state));
    state[3] = yaw;
    return state;
  }
  static bool roomToTurn(PlannerNode& node, const mgg::StateVec& state) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    return mgg::turnClear(*node.map_, node.robot_params_, state);
  }
  /// A chain of this robot's roadmap from the global graph's root through
  /// `points`, at driving height and facing `yaw`; its last vertex a
  /// frontier. Returns that vertex's id.
  static int addGlobalChainToFrontier(
      PlannerNode& node, const std::vector<Eigen::Vector2d>& points,
      double yaw = 0.0) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    node.seedGlobalGraph();
    mgg::Vertex* previous = node.global_graph_->getVertex(0);
    for (const Eigen::Vector2d& p : points) {
      auto* v = new mgg::Vertex(node.global_graph_->generateVertexID(),
                                mgg::StateVec(p.x(), p.y(),
                                              previous->state.z(), yaw));
      v->robot_id = static_cast<int>(node.planning_params_.robot_id);
      node.global_graph_->addVertex(v);
      node.global_graph_->addEdge(
          v, previous, (v->state - previous->state).head<3>().norm());
      previous = v;
    }
    previous->type = mgg::VertexType::kFrontier;
    ++node.graph_revision_;
    return previous->id;
  }
  /// The tour on or off, and the least cluster gain it takes: a frontier
  /// added by a test has no gain until the first re-check scores it.
  static void setTour(PlannerNode& node, bool enabled,
                      double min_cluster_gain) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    node.tour_params_.enabled = enabled;
    node.tour_params_.min_cluster_gain = min_cluster_gain;
    node.tour_planner_ = std::make_unique<mgg::TourPlanner>(node.tour_params_);
  }
  static int capTourValues(PlannerNode& node, mgg::TourCostMatrix& costs,
                           const std::vector<mgg::FrontierCluster>& clusters) {
    return node.capTourValues(costs, clusters);
  }
  /// A tour that solves on any change at once.
  static void solveTourOnEveryChange(PlannerNode& node) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    node.tour_params_.recompute_interval_s = 0.0;
    node.tour_planner_ = std::make_unique<mgg::TourPlanner>(node.tour_params_);
  }
  /// Where the clusters of the last tour solve are, in tour order.
  static std::vector<Eigen::Vector3d> tourPlanPositions(PlannerNode& node) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    std::vector<Eigen::Vector3d> positions;
    for (const mgg::FrontierCluster& cluster :
         node.tour_planner_->plan().clusters) {
      positions.push_back(cluster.position);
    }
    return positions;
  }
  /// refreshTour alone, outside a plan request; its target or kNoCluster.
  static mgg::ClusterId refreshTour(PlannerNode& node) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    std::string note;
    const std::optional<mgg::FrontierCluster> target = node.refreshTour(note);
    return target.has_value() ? target->id : mgg::kNoCluster;
  }
  /// The id of the global vertex at (x, y), or -1.
  static int globalVertexAt(PlannerNode& node, double x, double y) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    for (const auto& entry : node.global_graph_->vertices_map_) {
      if (entry.second != nullptr &&
          (entry.second->state.head<2>() - Eigen::Vector2d(x, y)).norm() <
              1e-6) {
        return entry.first;
      }
    }
    return -1;
  }
  /// Whether a search of the global graph, as routes search it (no-go and
  /// peer-blocked edges closed), reaches the vertex nearest `to` from the
  /// vertex nearest `from`.
  static bool globalGraphRoutes(PlannerNode& node, const Eigen::Vector2d& from,
                                const Eigen::Vector2d& to) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    const auto nearest = [&node](const Eigen::Vector2d& p) {
      int best = -1;
      double best_d = std::numeric_limits<double>::infinity();
      for (const auto& [id, vertex] : node.global_graph_->vertices_map_) {
        if (vertex == nullptr) continue;
        const double d = (vertex->state.head<2>() - p).norm();
        if (d < best_d) {
          best_d = d;
          best = id;
        }
      }
      return best;
    };
    const int a = nearest(from);
    const int b = nearest(to);
    mgg::ShortestPathsReport rep;
    if (a < 0 || b < 0 || !node.global_graph_->findShortestPaths(a, rep) ||
        !rep.status) {
      return false;
    }
    return std::isfinite(mgg::reachedDistance(rep, b));
  }
  /// Removes the global edge between `a` and `b`, a new revision.
  static void removeGlobalEdge(PlannerNode& node, int a, int b) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    node.global_graph_->removeEdge(node.findGlobalVertex(a),
                                   node.findGlobalVertex(b));
    ++node.graph_revision_;
  }
  /// Adds a global edge between `a` and `b` and nothing else, as a link
  /// that reuses a vertex does: no new vertex, and no revision.
  static void addGlobalEdgeOnly(PlannerNode& node, int a, int b) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    mgg::Vertex* u = node.findGlobalVertex(a);
    mgg::Vertex* v = node.findGlobalVertex(b);
    node.global_graph_->addEdge(u, v,
                                (u->state - v->state).head<3>().norm());
  }
  /// A vertex of no edge at (x, y) at the root's height, as a merged or
  /// quarantined remnant may be.
  static int addIsolatedGlobalVertex(PlannerNode& node, double x, double y) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    node.seedGlobalGraph();
    auto* v = new mgg::Vertex(
        node.global_graph_->generateVertexID(),
        mgg::StateVec(x, y, node.global_graph_->getVertex(0)->state.z(), 0.0));
    v->robot_id = static_cast<int>(node.planning_params_.robot_id);
    node.global_graph_->addVertex(v);
    ++node.graph_revision_;
    return v->id;
  }
  static void setVertexGain(PlannerNode& node, int id, double gain) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    node.findGlobalVertex(id)->vol_gain.gain = gain;
  }
  static void markGlobalFrontier(PlannerNode& node, int id) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    node.findGlobalVertex(id)->type = mgg::VertexType::kFrontier;
    ++node.graph_revision_;
  }
  /// Where the tour's target is; NaN when it has none.
  static Eigen::Vector3d tourTargetPosition(PlannerNode& node) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    const mgg::TourPlan& plan = node.tour_planner_->plan();
    if (node.tour_planner_->target() == mgg::kNoCluster ||
        plan.clusters.empty()) {
      return Eigen::Vector3d::Constant(std::nan(""));
    }
    return plan.clusters.front().position;
  }
  /// Where the tour's target cluster is as the last refreshTour offered it
  /// (its representative may have changed since the solve); NaN when it
  /// has none.
  static Eigen::Vector3d tourTargetClusterPosition(PlannerNode& node) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    for (const mgg::FrontierCluster& cluster : node.tour_clusters_) {
      if (cluster.id == node.tour_planner_->target()) return cluster.position;
    }
    return Eigen::Vector3d::Constant(std::nan(""));
  }
  static mgg::ClusterId tourTarget(PlannerNode& node) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    return node.tour_planner_->target();
  }
  /// This robot's bid as it would broadcast it.
  static mgg_msgs::msg::TourBid ownTourBidMsg(PlannerNode& node) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    auto map_read = node.mapReadLease();
    mgg::TourBidData bid = node.ownTourBid();
    bid.robot_id = static_cast<int>(node.planning_params_.robot_id);
    bid.stamp_s = node.now().seconds();
    return toTourBidMsg(bid, node.world_frame_);
  }
  static void setFlightReach(PlannerNode& node, double reach_m) {
    auto msg = std::make_shared<std_msgs::msg::Float64>();
    msg->data = reach_m;
    node.onFlightReach(msg);
  }
  static double flightReach(PlannerNode& node) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    return node.flight_reach_m_;
  }
  static void receiveTourBid(PlannerNode& node,
                             const mgg_msgs::msg::TourBid& msg) {
    node.onTourBid(std::make_shared<mgg_msgs::msg::TourBid>(msg));
  }
  static void receiveTourAward(PlannerNode& node,
                               const mgg_msgs::msg::TourAward& msg) {
    node.onTourAward(std::make_shared<mgg_msgs::msg::TourAward>(msg));
  }
  static std::shared_ptr<std_srvs::srv::SetBool::Response> leaveFleet(
      PlannerNode& node, bool leave) {
    auto request = std::make_shared<std_srvs::srv::SetBool::Request>();
    request->data = leave;
    auto response = std::make_shared<std_srvs::srv::SetBool::Response>();
    node.onLeaveFleet(request, response);
    return response;
  }
  static bool fleetLeaving(PlannerNode& node) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    return node.fleet_ && node.fleet_->leaving();
  }
  static std::vector<int> fleetGroup(PlannerNode& node) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    return node.fleet_->group(node.now().seconds());
  }
  static bool greedyRoute(PlannerNode& node) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    std::string reason;
    return node.runGlobalPlanner(-1, reason);
  }
  static void claim(PlannerNode& node, int robot_id, const mgg::FleetCluster& cluster,
                    double heard_s) {
    mgg::TourBidData bid;
    bid.speed_mps = 1.0;
    bid.robot_id = robot_id;
    bid.auctioneer_id = robot_id;
    bid.stamp_s = heard_s;
    bid.clusters = {cluster};
    bid.costs_from_pose = {1.0};
    bid.costs_between = {0.0};
    bid.bundle = {cluster.id};
    node.fleet_->onBid(bid, heard_s);
  }
  static void applyAward(PlannerNode& node, const mgg::TourAwardData& award) {
    node.fleet_->onAward(award, node.now().seconds());
  }
  static std::vector<Eigen::Vector3d> fleetExclusions(PlannerNode& node) {
    return node.fleetExclusions();
  }
  static mgg::FleetTickOutput fleetStep(PlannerNode& node, double now_s) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    return node.fleet_->tick(now_s, [&node]() { return node.ownTourBid(); },
                             nullptr, nullptr);
  }
  static void fleetTick(PlannerNode& node, double now_s) {
    node.fleetTick(now_s);
  }
  static std::uint64_t expansionMapRevision(PlannerNode& node) {
    return node.expansion_map_revision_;
  }
  static void expandForHomeWaitTest(PlannerNode& node) {
    // Isolate the wait guard from the separate "no planning cycle yet" guard.
    node.planner_trigger_count_ = 1;
    node.expandGlobalGraphTimerCallback();
  }
  static int mergeIntoTwoVertexRoadmap(PlannerNode& node,
                                      const mgg_msgs::msg::Graph& incoming) {
    // The core also refuses an empty receiver graph. Supply a connectable
    // fixture so removing the node's wait guard cannot hide behind that rule.
    const auto saved_graph = node.global_graph_;
    const auto saved_revision = node.graph_revision_;
    node.global_graph_ = std::make_shared<mgg::GraphManager>();
    node.global_graph_->setRobotId(1);
    const int root = addGlobalVertex(node, 1, 0.0, 0.0, 0.4, {});
    addGlobalVertex(node, 1, 0.5, 0.0, 0.4, {root});
    const auto result = node.mergeNeighbourRoadmap(fromGraphMsg(incoming));
    node.global_graph_ = saved_graph;
    node.graph_revision_ = saved_revision;
    return result.vertices_added;
  }
  static bool fleetHasAward(PlannerNode& node) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    return node.fleet_->hasAward();
  }
  /// Robot `robot_id` heard now, bidding nothing: this robot is in a group,
  /// whose auctioneer is the lower ID of the two.
  static void hearPeer(PlannerNode& node, int robot_id) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    mgg::TourBidData bid;
    bid.speed_mps = 1.0;
    bid.robot_id = robot_id;
    bid.auctioneer_id = robot_id;
    node.fleet_->onBid(bid, node.now().seconds());
  }
  static std::shared_ptr<mgg_msgs::srv::ReleaseClaims::Response>
  releaseClaims(PlannerNode& node, int robot_id) {
    auto request = std::make_shared<mgg_msgs::srv::ReleaseClaims::Request>();
    request->robot_id = robot_id;
    auto response = std::make_shared<mgg_msgs::srv::ReleaseClaims::Response>();
    node.onReleaseClaims(request, response);
    return response;
  }
  /// Routes to a goal sent although no route complied with the turn rule.
  static int routeSharpTurnFallbacks(PlannerNode& node) {
    return node.route_sharp_turn_fallbacks_;
  }
  /// Corners the last shortcut left, before resampling.
  static int shortcutCorners(PlannerNode& node) {
    return node.path_shortcut_corners_;
  }
  static void objective(
      PlannerNode& node,
      std::shared_ptr<mgg_msgs::srv::PlanObjective::Request> request,
      std::shared_ptr<mgg_msgs::srv::PlanObjective::Response> response) {
    node.onObjectiveRequest(request, response);
  }
  /// The robot's keyframe trajectory comes from `source` from now on.
  static void setKeyframeSource(
      PlannerNode& node, std::unique_ptr<KeyframeTrajectorySource> source) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    node.keyframe_source_ = std::move(source);
  }
  /// The map in service is `component` at `epoch`, its component frame the
  /// planning frame.
  static void serveMap(PlannerNode& node, const std::string& component,
                       std::uint64_t epoch) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    node.mapping_snapshot_.component_id = component;
    node.mapping_snapshot_.epoch = epoch;
    node.mapping_snapshot_.component_from_navigation.rotation.w = 1.0;
    node.have_mapping_snapshot_ = true;
  }
  static void setRoadmapRebuildInterval(PlannerNode& node, double seconds) {
    node.roadmap_rebuild_min_interval_s_ = seconds;
  }
  static int roadmapRebuilds(PlannerNode& node) {
    return node.roadmap_rebuilds_;
  }
  /// Whether `trigger` has tried a rebuild, whatever came of it.
  static bool rebuildAttempted(PlannerNode& node,
                               PlannerNode::RoadmapRebuildTrigger trigger) {
    return node.roadmap_rebuild_attempted_[static_cast<int>(trigger)];
  }
  /// A global vertex of `robot_id` at (x, y, z), joined to `neighbours`;
  /// its id. Another robot's vertex enters as a merged one.
  static int addGlobalVertex(PlannerNode& node, int robot_id, double x,
                             double y, double z,
                             const std::vector<int>& neighbours) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    auto* vertex = new mgg::Vertex(node.global_graph_->generateVertexID(),
                                   mgg::StateVec(x, y, z, 0.0));
    vertex->robot_id = robot_id;
    if (robot_id == static_cast<int>(node.planning_params_.robot_id)) {
      node.global_graph_->addVertex(vertex);
    } else {
      node.global_graph_->addNeighbourVertex(vertex, vertex->id);
    }
    for (const int id : neighbours) {
      mgg::Vertex* other = node.findGlobalVertex(id);
      node.global_graph_->addEdge(
          vertex, other, (vertex->state - other->state).head<3>().norm());
    }
    ++node.graph_revision_;
    return vertex->id;
  }
  static int roadmapRebuildsRefused(PlannerNode& node) {
    return node.roadmap_rebuilds_refused_;
  }
  /// The callback group the flight_state subscription is in, found among
  /// the node's groups, or null.
  static rclcpp::CallbackGroup::SharedPtr flightStateGroup(PlannerNode& node) {
    rclcpp::CallbackGroup::SharedPtr found;
    node.get_node_base_interface()->for_each_callback_group(
        [&node, &found](const rclcpp::CallbackGroup::SharedPtr& group) {
          if (group->find_subscription_ptrs_if(
                  [&node](const rclcpp::SubscriptionBase::SharedPtr& sub) {
                    return sub == node.flight_state_sub_;
                  })) {
            found = group;
          }
        });
    return found;
  }
  static rclcpp::CallbackGroup::SharedPtr reentrantGroup(PlannerNode& node) {
    return node.callback_group_;
  }
  static std::optional<std::string> latestFlightState(PlannerNode& node) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    return node.latest_flight_state_;
  }
  static int homeReroots(PlannerNode& node) { return node.home_reroots_; }
  static std::string homeLinkStatus(PlannerNode& node) {
    return node.home_link_status_;
  }
  /// The flight state SwarmDeck's adapter publishes on flight_state.
  static void setFlightState(PlannerNode& node, const std::string& state) {
    auto msg = std::make_shared<std_msgs::msg::String>();
    msg->data = state;
    node.onFlightState(msg);
  }
  static void setAerialRobot(
      PlannerNode& node, const Eigen::Vector3d& center_offset = Eigen::Vector3d::Zero()) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    node.robot_params_.type = mgg::RobotType::kAerialRobot;
    node.robot_params_.center_offset = center_offset;
  }

  static void setAerialBodySize(PlannerNode& node, const Eigen::Vector3d& size) {
    node.robot_params_.size = size;
  }
  static mgg::MergeResult mergeRoadmap(PlannerNode& node,
                                      const mgg::GraphExchange& incoming) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    node.poses_->setOffset(2, 0, 0);
    return node.mergeNeighbourRoadmap(incoming);
  }
  static void advanceMapRevision(PlannerNode& node) { ++node.map_revision_; }
  static void addCheckedOwnPeerEdge(PlannerNode& node, int own, int peer) {
    auto* a = node.global_graph_->getVertex(own);
    auto* b = node.global_graph_->vertex_by_robot_id_.at(2).at(peer);
    mgg::ExpandGraphReport report;
    ASSERT_TRUE(mgg::roadmapEdgeTraversable(node.makeGlobalContext(), *a, *b, report));
    node.global_graph_->addEdge(a, b, (a->state - b->state).head<3>().norm());
    ++node.graph_revision_;
  }
  static bool ownPeerEdgeExists(PlannerNode& node, int own, int peer) {
    return node.global_graph_->graph_->edgeExists(
        own, node.global_graph_->vertex_by_robot_id_.at(2).at(peer)->id);
  }
  static bool peerEdgeExists(PlannerNode& node, int from, int to) {
    const auto& vertices = node.global_graph_->vertex_by_robot_id_.at(2);
    return node.global_graph_->graph_->edgeExists(vertices.at(from)->id,
                                                  vertices.at(to)->id);
  }
  static bool rebuildRoadmap(
      PlannerNode& node,
      PlannerNode::RoadmapRebuildTrigger trigger =
          PlannerNode::RoadmapRebuildTrigger::kSeedOnly) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    return node.rebuildGlobalGraphFromKeyframes(trigger, "test");
  }
  static mgg::StateVec globalVertexState(PlannerNode& node, int id) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    const mgg::Vertex* vertex = node.findGlobalVertex(id);
    return vertex == nullptr ? mgg::StateVec::Constant(std::nan(""))
                             : vertex->state;
  }
  /// Whether this robot's global graph has a vertex within `within` of
  /// (x, y).
  static bool hasGlobalVertexNear(PlannerNode& node, double x, double y,
                                  double within) {
    const std::lock_guard<std::recursive_mutex> lock(node.planner_mutex_);
    for (const auto& entry : node.global_graph_->vertices_map_) {
      if (entry.second != nullptr &&
          std::hypot(entry.second->state.x() - x,
                     entry.second->state.y() - y) <= within) {
        return true;
      }
    }
    return false;
  }
  static void withdrawSceneMap(PlannerNode& node) { sceneMap(node).resetMap(); }
  static const mgg::FlownTrail& flownTrail(PlannerNode& node) {
    return node.flown_trail_;
  }
};

namespace {

std::shared_ptr<PlannerNode> makeNode(
    const std::string& name, const std::string& frame = "world",
    std::vector<rclcpp::Parameter> extra = {}, bool install_scene = true) {
  rclcpp::NodeOptions options;
  options.arguments({"--ros-args", "-r", "__node:=" + name});
  std::vector<rclcpp::Parameter> parameters{
      rclcpp::Parameter("map.backend", "mola_snapshot"),
      rclcpp::Parameter("map.mola.peer_root", "/nonexistent/test_scene"),
      rclcpp::Parameter("map.resolution", 0.10),
      rclcpp::Parameter("PlanningParams.global_frame_id", frame),
  };
  parameters.insert(parameters.end(), extra.begin(), extra.end());
  options.parameter_overrides(parameters);
  // As mggplanner_node does: the nested PlanningParams are read undeclared.
  options.automatically_declare_parameters_from_overrides(true);
  auto node = std::make_shared<PlannerNode>(options);
  if (install_scene) PlannerNodeTestPeer::installSceneMap(*node);
  PlannerNodeTestPeer::configureGroundRobot(*node);
  return node;
}

double pathLength(const std::vector<geometry_msgs::msg::Pose>& path) {
  double length = 0.0;
  for (std::size_t i = 1; i < path.size(); ++i) {
    length += std::hypot(path[i].position.x - path[i - 1].position.x,
                         path[i].position.y - path[i - 1].position.y);
  }
  return length;
}

double maxStep(const std::vector<geometry_msgs::msg::Pose>& path) {
  double step = 0.0;
  for (std::size_t i = 1; i < path.size(); ++i) {
    step = std::max(step, std::hypot(path[i].position.x - path[i - 1].position.x,
                                     path[i].position.y - path[i - 1].position.y));
  }
  return step;
}

}  // namespace

class PlannerNodeTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() { rclcpp::init(0, nullptr); }
  static void TearDownTestSuite() { rclcpp::shutdown(); }
};

// The selector request binary reuses this native scene fixture without
// registering the planner suite twice.
#ifndef MGG_DRONE_PLAN_REQUEST_FIXTURE_ONLY
TEST_F(PlannerNodeTest, SceneMapReplacementsDisconnectSnapshotSubscription) {
  const auto verify = [](const auto& replace) {
    rclcpp::NodeOptions options;
    options.parameter_overrides({rclcpp::Parameter(
        "map.mola.peer_root", "/nonexistent/test_scene")});
    options.automatically_declare_parameters_from_overrides(true);
    auto node = std::make_shared<PlannerNode>(options);
    ASSERT_TRUE(PlannerNodeTestPeer::hasSnapshotSubscription(*node));
    replace(*node);
    EXPECT_FALSE(PlannerNodeTestPeer::hasSnapshotSubscription(*node));
  };
  {
    SCOPED_TRACE("installSceneMap");
    verify(PlannerNodeTestPeer::installSceneMap);
  }
  {
    SCOPED_TRACE("useSceneMap");
    verify([](PlannerNode& node) {
      PlannerNodeTestPeer::useSceneMap(
          node, std::make_unique<mgg_test::NativeSceneMap>());
    });
  }
  {
    SCOPED_TRACE("countBoxQueries");
    verify([](PlannerNode& node) { PlannerNodeTestPeer::countBoxQueries(node); });
  }
}

std::shared_ptr<mgg_msgs::srv::PlanObjective::Response> narrowGuidanceObjective(
    bool no_go = false, bool wall = false) {
  auto node = makeNode("v2_narrow");
  std::vector<std::array<double, 4>> walls{
      {-2, 7, .6, .8}, {-2, 7, -.8, -.6}};
  if (wall) walls.push_back({1.8, 2.2, -.6, .6});
  MolaFloorProduct floor(-3, 8, -2, 2, walls);
  PlannerNodeTestPeer::useMolaMap(*node, floor.serve());
  PlannerNodeTestPeer::serveMap(*node, "component:test", 1);
  PlannerNodeTestPeer::setRobotFootprint(*node, 1.023, .778);
  PlannerNodeTestPeer::offset(*node, {-.2, 0, 0});
  PlannerNodeTestPeer::acceptOdometryFacing(*node, 3, 0, 0, 1);
  EXPECT_FALSE(PlannerNodeTestPeer::roomToTurnObserved(*node,
      PlannerNodeTestPeer::drivingState(*node, 3, 0, 0)));
  if (no_go) PlannerNodeTestPeer::receiveNoGoZones(*node, "world", {{2, 0}});
  auto request = std::make_shared<mgg_msgs::srv::PlanObjective::Request>();
  request->objective = request->NAVIGATE;
  request->component_id = "component:test";
  request->map_epoch = 1;
  request->goal.position.x = 1;
  request->goal.orientation.w = 1;
  auto response = std::make_shared<mgg_msgs::srv::PlanObjective::Response>();
  PlannerNodeTestPeer::objective(*node, request, response);
  return response;
}

TEST_F(PlannerNodeTest, V2OffsetNarrowStartIsGuidance) {
  const auto response = narrowGuidanceObjective();
  EXPECT_EQ(response->status, response->SUCCEEDED) << response->reason;
  EXPECT_FALSE(response->path.empty());
}

TEST_F(PlannerNodeTest, V2OffsetGuidanceKeepsBodyAndNoGoChecks) {
  for (bool wall : {false, true}) {
    const auto response = narrowGuidanceObjective(!wall, wall);
    EXPECT_NE(response->status, response->SUCCEEDED);
    EXPECT_TRUE(response->path.empty());
  }
}

TEST_F(PlannerNodeTest, V2OffsetGuidanceWire) {
  using namespace std::chrono_literals;
  auto node = makeNode("guidance_wire");
  PlannerNodeTestPeer::observeFloor(*node, -2, 7, -2, 2);
  for (int x = 0; x <= 4; ++x)
    PlannerNodeTestPeer::acceptOdometry(*node, x, 0, x + 1);
  auto caller = std::make_shared<rclcpp::Node>("guidance_caller");
  auto client = caller->create_client<mgg_msgs::srv::SetLocalPlannerMode>("guidance/set_mode");
  ASSERT_TRUE(client->wait_for_service(2s));
  std::vector<mgg_msgs::msg::GlobalGuidance> messages;
  auto subscription = caller->create_subscription<mgg_msgs::msg::GlobalGuidance>(
      "global_guidance", rclcpp::QoS(1).reliable().transient_local(),
      [&](mgg_msgs::msg::GlobalGuidance::ConstSharedPtr msg) { messages.push_back(*msg); });
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(node);
  executor.add_node(caller);
  auto mode = std::make_shared<mgg_msgs::srv::SetLocalPlannerMode::Request>();
  mode->mode = mode->FOLLOW_ROUTE;
  mode->session_id = "wire-session";
  mode->request_id = "wire-request";
  mode->frame_id = "world";
  mode->goal.x = 1;
  auto future = client->async_send_request(mode);
  ASSERT_EQ(executor.spin_until_future_complete(future, 2s), rclcpp::FutureReturnCode::SUCCESS);
  ASSERT_TRUE(future.get()->accepted);
  const auto drain = [&] {
    const auto until = std::chrono::steady_clock::now() + 500ms;
    while (messages.empty() && std::chrono::steady_clock::now() < until) {
      executor.spin_some();
      std::this_thread::sleep_for(1ms);
    }
  };
  drain();
  ASSERT_FALSE(messages.empty());
  EXPECT_EQ(messages.back().kind, messages.back().TARGET);
  EXPECT_EQ(messages.back().session_id, mode->session_id);
  EXPECT_EQ(messages.back().header.frame_id, "world");
  ASSERT_FALSE(messages.back().route.empty());
  EXPECT_NEAR(messages.back().target.x, 1, .001);
  messages.clear();
  mode->mode = mode->IDLE;
  mode->request_id = "stop-request";
  future = client->async_send_request(mode);
  ASSERT_EQ(executor.spin_until_future_complete(future, 2s), rclcpp::FutureReturnCode::SUCCESS);
  EXPECT_TRUE(future.get()->accepted);
  drain();
  ASSERT_FALSE(messages.empty());
  EXPECT_EQ(messages.back().kind, messages.back().NONE);
  EXPECT_TRUE(messages.back().route.empty());
}

TEST_F(PlannerNodeTest, V2OffsetGuidanceDiscoversFromVisitedStart) {
  using namespace std::chrono_literals;
  auto node = makeNode("guidance_bootstrap", "world",
      {rclcpp::Parameter("fleet.enabled", false)});
  PlannerNodeTestPeer::setTour(*node, true, 1);
  PlannerNodeTestPeer::observeFloor(*node, -1, 4, -1.5, 1.5);
  PlannerNodeTestPeer::acceptOdometry(*node, 0, 0, 1);
  ASSERT_EQ(PlannerNodeTestPeer::globalVertices(*node), 1);
  auto listener = std::make_shared<rclcpp::Node>("guidance_bootstrap_listener");
  bool target = false;
  int execution_messages = 0;
  auto guidance = listener->create_subscription<mgg_msgs::msg::GlobalGuidance>(
      "global_guidance", rclcpp::QoS(1).reliable().transient_local(),
      [&](mgg_msgs::msg::GlobalGuidance::ConstSharedPtr msg) {
        if (msg->kind == msg->TARGET) {
          target = true;
          EXPECT_EQ(msg->session_id, "explore-session");
          EXPECT_FALSE(msg->route.empty());
        }
      });
  auto command = listener->create_subscription<nav_msgs::msg::Path>(
      "command_path", 10, [&](nav_msgs::msg::Path::ConstSharedPtr) { ++execution_messages; });
  auto best = listener->create_subscription<nav_msgs::msg::Path>(
      "best_path", rclcpp::QoS(1).transient_local(),
      [&](nav_msgs::msg::Path::ConstSharedPtr) { ++execution_messages; });
  for (int cycle = 0; cycle < 3 && !target; ++cycle) {
    PlannerNodeTestPeer::guidanceExploreCycle(*node);
    const auto until = std::chrono::steady_clock::now() + 100ms;
    while (std::chrono::steady_clock::now() < until) {
      rclcpp::spin_some(listener);
      std::this_thread::sleep_for(1ms);
    }
  }
  EXPECT_TRUE(target) << "visited-only start must discover a guidance target within 3 cycles";
  EXPECT_NE(PlannerNodeTestPeer::tourTarget(*node), mgg::kNoCluster);
  EXPECT_EQ(execution_messages, 0);
}

TEST_F(PlannerNodeTest, GuidanceRouteFailureOffersTargetUntilLocalGridBlocks) {
  using namespace std::chrono_literals;
  auto node = makeNode("guidance_failed_route", "world",
      {rclcpp::Parameter("fleet.enabled", false)});
  PlannerNodeTestPeer::observeFloor(*node, -6, 5, -2, 2);
  PlannerNodeTestPeer::acceptOdometry(*node, 0, 0, 1);
  // Isolate the stored global tour from new lattice frontiers.
  PlannerNodeTestPeer::setLattice(*node, {0, 0}, {0, 0});
  PlannerNodeTestPeer::setTour(*node, true, 1);
  const int blocked = PlannerNodeTestPeer::addGlobalChainToFrontier(
      *node, {{1, 0}, {2, 0}, {3, 0}});
  const int reachable = PlannerNodeTestPeer::addGlobalChainToFrontier(
      *node, {{-1, 0}, {-2, 0}, {-3, 0}, {-4, 0}}, M_PI);
  PlannerNodeTestPeer::setVertexGain(*node, blocked, 1e6);
  PlannerNodeTestPeer::setVertexGain(*node, reachable, 1e6);
  const auto blocked_cluster = PlannerNodeTestPeer::refreshTour(*node);
  ASSERT_NE(blocked_cluster, mgg::kNoCluster);
  ASSERT_NEAR(PlannerNodeTestPeer::tourTargetPosition(*node).x(), 3, .001);
  PlannerNodeTestPeer::receiveNoGoZones(*node, "world", {{3, 0}});

  auto listener = std::make_shared<rclcpp::Node>("guidance_failed_route_listener");
  std::vector<mgg_msgs::msg::GlobalGuidance> messages;
  auto subscription = listener->create_subscription<mgg_msgs::msg::GlobalGuidance>(
      "global_guidance", rclcpp::QoS(1).reliable().transient_local(),
      [&](mgg_msgs::msg::GlobalGuidance::ConstSharedPtr msg) { messages.push_back(*msg); });
  const auto cycle = [&] {
    messages.clear();
    PlannerNodeTestPeer::guidanceExploreCycle(*node);
    const auto until = std::chrono::steady_clock::now() + 500ms;
    while (messages.empty() && std::chrono::steady_clock::now() < until) {
      rclcpp::spin_some(listener);
      std::this_thread::sleep_for(1ms);
    }
  };
  cycle();
  EXPECT_EQ(PlannerNodeTestPeer::tourAsideRetry(*node, blocked_cluster), -1);
  ASSERT_FALSE(messages.empty());
  EXPECT_EQ(messages.back().kind, messages.back().TARGET);
  ASSERT_EQ(messages.back().route.size(), 1u);
  EXPECT_NEAR(messages.back().target.x, 3, .001);
  EXPECT_NE(messages.back().reason.find("target-only guidance"), std::string::npos);
  const auto target = messages.back();
  PlannerNodeTestPeer::localGuidanceStatus(*node, target, "waiting_for_map");
  EXPECT_EQ(PlannerNodeTestPeer::tourAsideRetry(*node, blocked_cluster), -1);
  PlannerNodeTestPeer::localGuidanceStatus(*node, target, "blocked");
  EXPECT_GT(PlannerNodeTestPeer::tourAsideRetry(*node, blocked_cluster), 0);
  cycle();
  ASSERT_FALSE(messages.empty());
  EXPECT_EQ(messages.back().kind, messages.back().TARGET) << messages.back().reason;
  EXPECT_NEAR(messages.back().target.x, -4, .001);
  ASSERT_GT(PlannerNodeTestPeer::tourAsideRetry(*node, blocked_cluster), 0);
  // The blocked cluster remains frontier evidence; expiry makes it eligible
  // again, rather than recording a physical-unreachability verdict.
  PlannerNodeTestPeer::expireTourAside(*node, blocked_cluster);
  PlannerNodeTestPeer::receiveNoGoZones(*node, "world", {});
  PlannerNodeTestPeer::refreshTour(*node);
  EXPECT_EQ(PlannerNodeTestPeer::tourAsideRetry(*node, blocked_cluster), -1);
  EXPECT_TRUE(PlannerNodeTestPeer::isGlobalFrontier(*node, blocked));
}

TEST_F(PlannerNodeTest, GuidancePreservesDiscoveryBudgetReason) {
  using namespace std::chrono_literals;
  auto node = makeNode("guidance_budget_reason", "world",
      {rclcpp::Parameter("lattice_time_budget_s", 1e-9),
       rclcpp::Parameter("fleet.enabled", false)});
  PlannerNodeTestPeer::observeFloor(*node, -1, 4, -1.5, 1.5);
  PlannerNodeTestPeer::acceptOdometry(*node, 0, 0, 1);
  auto listener = std::make_shared<rclcpp::Node>("guidance_budget_listener");
  std::optional<mgg_msgs::msg::GlobalGuidance> message;
  auto subscription = listener->create_subscription<mgg_msgs::msg::GlobalGuidance>(
      "global_guidance", rclcpp::QoS(1).reliable().transient_local(),
      [&](mgg_msgs::msg::GlobalGuidance::ConstSharedPtr msg) { message = *msg; });
  PlannerNodeTestPeer::guidanceExploreCycle(*node);
  const auto until = std::chrono::steady_clock::now() + 500ms;
  while (!message && std::chrono::steady_clock::now() < until) {
    rclcpp::spin_some(listener);
    std::this_thread::sleep_for(1ms);
  }
  ASSERT_TRUE(message);
  EXPECT_EQ(message->kind, message->NONE);
  EXPECT_NE(message->reason.find("planning budget exceeded"), std::string::npos)
      << message->reason;
}

TEST_F(PlannerNodeTest, StaleStatusCannotBlockTarget) {
  auto node = makeNode("guidance_status");
  mgg_msgs::msg::GlobalGuidance published;
  PlannerNodeTestPeer::guidanceMode(*node, "new-session", published);
  ASSERT_NE(published.sequence_id, 0u);
  EXPECT_FALSE(PlannerNodeTestPeer::guidanceStatus(*node, "old-session", published.sequence_id));
  EXPECT_FALSE(PlannerNodeTestPeer::guidanceStatus(*node, "new-session", 0));
  EXPECT_FALSE(PlannerNodeTestPeer::guidanceStatus(*node, "new-session", published.sequence_id + 1));
  EXPECT_TRUE(PlannerNodeTestPeer::guidanceStatus(*node, "new-session", published.sequence_id));
  EXPECT_GT(PlannerNodeTestPeer::tourAsideRetry(*node, 42), 0);
}

TEST_F(PlannerNodeTest, CriticalInputsSurviveAllPlannerExecutorThreadsBlocked) {
  using namespace std::chrono_literals;
  // This is an intentionally >750ms authority/cancel stress test, not a
  // performance request. Keep the planner running until cancellation.
  auto node = makeNode("saturated_inputs", "world",
      {rclcpp::Parameter("lattice_time_budget_s", 0.0)});
  MolaFloorProduct product(-1, 4, -1, 1);
  auto provider = product.serve<SlowMolaPlanningMap>(0.35);
  auto* map = provider.get();
  PlannerNodeTestPeer::useMolaMap(*node, std::move(provider));
  PlannerNodeTestPeer::wireSnapshot(*node);
  PlannerNodeTestPeer::acceptOdometry(*node, 0, 0, 1);
  std::atomic<int> entered{0};
  std::atomic<bool> release{false};
  auto blocker = PlannerNodeTestPeer::blockingService(*node, entered, release);
  auto caller = std::make_shared<rclcpp::Node>("critical_input_caller");
  auto busy = caller->create_client<std_srvs::srv::Trigger>("busy_planner");
  auto plan = caller->create_client<mgg_msgs::srv::PlanObjective>("plan_objective");
  auto cancel = caller->create_client<std_srvs::srv::Trigger>("cancel_planning");
  auto odom = caller->create_publisher<nav_msgs::msg::Odometry>("odometry", 10);
  auto heartbeat = caller->create_publisher<mgg_msgs::msg::MappingSnapshot>(
      "mapping_snapshot", rclcpp::QoS(1).transient_local());
  ASSERT_TRUE(busy->wait_for_service(2s));
  ASSERT_TRUE(cancel->wait_for_service(2s));
  ASSERT_TRUE(plan->wait_for_service(2s));
  rclcpp::executors::SingleThreadedExecutor critical;
  PlannerNodeTestPeer::addCriticalGroups(*node, critical);
  rclcpp::executors::MultiThreadedExecutor planner(rclcpp::ExecutorOptions(), 2);
  planner.add_node(node);
  std::thread critical_thread([&] { critical.spin(); });
  std::thread planner_thread([&] { planner.spin(); });
  // Faster connected-frontier planning can finish before the 750ms heartbeat
  // exercise. Keep this stress request in flight, not dependent on query count.
  struct QueryHold {
    SlowMolaPlanningMap& map;
    explicit QueryHold(SlowMolaPlanningMap& value) : map(value) { map.hold_until_cancel = true; }
    ~QueryHold() { map.hold_until_cancel = false; }
  } query_hold(*map);  // releases on every exit, including an assertion failure
  map->slow = true;
  auto goal = std::make_shared<mgg_msgs::srv::PlanObjective::Request>();
  goal->objective = goal->NAVIGATE;
  goal->component_id = product.request().component_id;
  goal->map_epoch = product.request().epoch;
  goal->goal.position.x = 2;
  goal->goal.orientation.w = 1;
  auto first = plan->async_send_request(goal);
  const auto planning_by = std::chrono::steady_clock::now() + 2s;
  while (!map->entered && std::chrono::steady_clock::now() < planning_by) std::this_thread::sleep_for(1ms);
  EXPECT_TRUE(map->entered);
  auto second = busy->async_send_request(std::make_shared<std_srvs::srv::Trigger::Request>());
  const auto deadline = std::chrono::steady_clock::now() + 2s;
  while (entered < 1 && std::chrono::steady_clock::now() < deadline) std::this_thread::sleep_for(1ms);
  EXPECT_EQ(entered.load(), 1);
  mgg_msgs::msg::MappingSnapshot snapshot;
  snapshot.component_id = product.request().component_id;
  snapshot.epoch = product.request().epoch;
  snapshot.graph_revision = product.request().graph_revision;
  snapshot.geometry_revision = product.request().geometry_revision;
  snapshot.source_stamp = rclcpp::Time(static_cast<int64_t>(product.request().source_stamp_ns));
  snapshot.component_from_navigation.rotation.w = 1;
  const auto before = map->statRevalidationCount();
  for (int n = 0; n < 15; ++n) {
    heartbeat->publish(snapshot);
    std::this_thread::sleep_for(50ms);
  }
  EXPECT_GT(map->statRevalidationCount(), before + 5);
  EXPECT_TRUE(map->authorityValid());
  nav_msgs::msg::Odometry sample;
  sample.header.stamp = rclcpp::Time(3000000000LL);
  sample.pose.pose.position.x = 2;
  sample.pose.pose.orientation.w = 1;
  const auto input_start = std::chrono::steady_clock::now();
  odom->publish(sample);
  while (PlannerNodeTestPeer::latestX(*node) != 2 &&
         std::chrono::steady_clock::now() - input_start < 200ms) std::this_thread::sleep_for(1ms);
  EXPECT_EQ(PlannerNodeTestPeer::latestX(*node), 2);
  const auto cancel_start = std::chrono::steady_clock::now();
  auto answer = cancel->async_send_request(std::make_shared<std_srvs::srv::Trigger::Request>());
  EXPECT_EQ(rclcpp::spin_until_future_complete(caller, answer, 200ms), rclcpp::FutureReturnCode::SUCCESS);
  EXPECT_LT(std::chrono::steady_clock::now() - input_start, 200ms);
  EXPECT_EQ(rclcpp::spin_until_future_complete(caller, first, 200ms), rclcpp::FutureReturnCode::SUCCESS);
  if (first.wait_for(0ms) == std::future_status::ready) {
    const auto response = first.get();
    EXPECT_TRUE(response->path.empty());
    EXPECT_EQ(response->status, mgg_msgs::srv::PlanObjective::Response::BLOCKED);
  }
  const double cancel_ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - cancel_start).count();
  EXPECT_LT(cancel_ms, 200.0);
  RecordProperty("saturated_executor_cancel_ms", cancel_ms);
  map->hold_until_cancel = false;
  map->slow = false;
  // Heartbeat isolation must not weaken TTL enforcement.
  std::this_thread::sleep_for(400ms);
  EXPECT_FALSE(map->authorityValid());
  release = true;
  planner.cancel();
  critical.cancel();
  planner_thread.join();
  critical_thread.join();
}

TEST_F(PlannerNodeTest, GeneralCancelEventuallyClearsStateAfterBackgroundLock) {
  using namespace std::chrono_literals;
  auto node = makeNode("pending_cancel");
  PlannerNodeTestPeer::retainExploration(*node);
  std::atomic<bool> entered{false}, release{false};
  auto background = std::async(std::launch::async, [&] {
    auto lock = PlannerNodeTestPeer::holdPlannerMutex(*node);
    entered = true;
    while (!release) std::this_thread::sleep_for(1ms);
  });
  while (!entered) std::this_thread::yield();
  PlannerNodeTestPeer::cancel(*node);
  release = true;
  background.get();
  const auto deadline = std::chrono::steady_clock::now() + 300ms;
  while (std::chrono::steady_clock::now() < deadline) {
    rclcpp::spin_some(node);
    std::this_thread::sleep_for(5ms);
  }
  EXPECT_TRUE(PlannerNodeTestPeer::explorationCleared(*node));
}

TEST_F(PlannerNodeTest, NavigateProbePreservesExplorationTarget) {
  auto node = makeNode("probe_preserves_target");
  PlannerNodeTestPeer::observeFloor(*node, -1.5, 4, -1.5, 1.5);
  PlannerNodeTestPeer::acceptOdometry(*node, 0, 0, 1);
  PlannerNodeTestPeer::retainExploration(*node);
  const auto target = PlannerNodeTestPeer::explorationTarget(*node);
  ASSERT_TRUE(target);
  auto request = std::make_shared<mgg_msgs::srv::PlanObjective::Request>();
  request->objective = mgg_msgs::srv::PlanObjective::Request::NAVIGATE;
  request->goal.position.x = 1;
  request->goal.position.z = 0.075;
  request->goal.orientation.w = 1;
  auto response = std::make_shared<mgg_msgs::srv::PlanObjective::Response>();
  PlannerNodeTestPeer::objective(*node, request, response);
  EXPECT_EQ(response->status, mgg_msgs::srv::PlanObjective::Response::SUCCEEDED);
  const auto after = PlannerNodeTestPeer::explorationTarget(*node);
  ASSERT_TRUE(after);
  EXPECT_TRUE(after->isApprox(*target));
  PlannerNodeTestPeer::cancel(*node);
  PlannerNodeTestPeer::applyPendingCancel(*node);
  EXPECT_TRUE(PlannerNodeTestPeer::explorationCleared(*node));
}

TEST_F(PlannerNodeTest, TargetSetImmediatelyAfterCancelSurvivesDeferredClear) {
  auto node = makeNode("target_after_cancel");
  PlannerNodeTestPeer::retainExploration(*node);
  PlannerNodeTestPeer::cancel(*node);
  PlannerNodeTestPeer::requestExplorationTarget(*node, true, {-10, 0, 0});
  PlannerNodeTestPeer::applyPendingCancel(*node);
  const auto target = PlannerNodeTestPeer::explorationTarget(*node);
  ASSERT_TRUE(target);
  EXPECT_TRUE(target->isApprox(Eigen::Vector3d(-10, 0, 0)));
}

TEST_F(PlannerNodeTest, TransformOnlyChangeMovesTheGraph) {
  // mapvalid m8 reset both graphs on a transform-only change, so that
  // nothing placed with the old component_from_navigation was used with
  // the new one. The same map placed anew is not another map: the graph
  // moves with it (mgg-flown), keeping its place in the map its edges were
  // checked against.
  auto node = makeNode("transform_follow");
  MolaFloorProduct product(-1, 4, -1, 1);
  auto provider = product.serve();
  auto* map = provider.get();
  PlannerNodeTestPeer::useMolaMap(*node, std::move(provider));
  PlannerNodeTestPeer::acceptOdometry(*node, 0, 0, 1);
  PlannerNodeTestPeer::refresh(*node);
  const int vertices = PlannerNodeTestPeer::globalVertices(*node);
  ASSERT_GT(vertices, 0);
  const mgg::StateVec home = PlannerNodeTestPeer::globalVertexState(*node, 0);
  auto moved = product.request();
  moved.component_from_navigation.translation().x() = 1;
  map->requestSnapshot(moved);
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while ((!map->activeRequest() || map->activeRequest()->component_from_navigation.translation().x() != 1) &&
         std::chrono::steady_clock::now() < deadline) std::this_thread::sleep_for(std::chrono::milliseconds(5));
  ASSERT_TRUE(map->activeRequest());
  PlannerNodeTestPeer::refresh(*node);
  EXPECT_EQ(PlannerNodeTestPeer::globalVertices(*node), vertices);
  // p_component = T_old p_old = T_new p_new: one metre back in x.
  const mgg::StateVec followed = PlannerNodeTestPeer::globalVertexState(*node, 0);
  EXPECT_NEAR(followed.x(), home.x() - 1.0, 1e-9);
  EXPECT_NEAR(followed.y(), home.y(), 1e-9);
  EXPECT_NEAR(followed.z(), home.z(), 1e-9);
}

TEST_F(PlannerNodeTest, FootprintGroundSupportUsesBodyCenterOffset) {
  auto node = makeNode("offset_footprint");
  MolaFloorProduct empty(2, -2, -1, 1);
  auto provider = empty.serve();
  auto* map = provider.get();
  PlannerNodeTestPeer::useMolaMap(*node, std::move(provider));
  PlannerNodeTestPeer::setRobotFootprint(*node, 0.6, 0.2);
  PlannerNodeTestPeer::offset(*node, {1, 0, 0.2});
  PlannerNodeTestPeer::acceptOdometry(*node, 0, 0, 1);
  PlannerNodeTestPeer::refresh(*node);
  Eigen::Vector3d hit;
  EXPECT_EQ(map->getGroundRayStatus({1, 0, 0.4}, {1, 0, -0.4}, false, hit), mgg::VoxelStatus::kOccupied);
  EXPECT_NEAR(hit.z(), 0.2, 1e-9);
  EXPECT_NE(map->getGroundRayStatus({0, 0, 0.4}, {0, 0, -0.4}, false, hit), mgg::VoxelStatus::kOccupied);
  PlannerNodeTestPeer::acceptOdometryFacing(*node, 0, 0, M_PI / 2, 2);
  EXPECT_EQ(map->getGroundRayStatus({1, 0.25, 0.4}, {1, 0.25, -0.4}, false, hit), mgg::VoxelStatus::kOccupied);
  EXPECT_NE(map->getGroundRayStatus({1.25, 0, 0.4}, {1.25, 0, -0.4}, false, hit), mgg::VoxelStatus::kOccupied);
}

TEST_F(PlannerNodeTest, LatestOdometryIngestedDuringFiveSecondPlannerCall) {
  auto node = makeNode("latest_odom");
  MolaFloorProduct product(-1, 4, -1, 1);
  auto provider = product.serve();
  auto* map = provider.get();
  PlannerNodeTestPeer::useMolaMap(*node, std::move(provider));
  PlannerNodeTestPeer::acceptOdometry(*node, 0, 0, 1);
  std::atomic<bool> entered{false};
  auto work = std::async(std::launch::async, [&] { PlannerNodeTestPeer::holdPlanner(*node, entered); });
  while (!entered) std::this_thread::yield();
  const auto start = std::chrono::steady_clock::now();
  const auto heartbeats = map->statRevalidationCount();
  PlannerNodeTestPeer::heartbeat(*node, product.request());
  EXPECT_GT(map->statRevalidationCount(), heartbeats);
  PlannerNodeTestPeer::acceptOdometry(*node, 2, 0, 3);
  testing::internal::CaptureStderr();
  PlannerNodeTestPeer::acceptOdometry(*node, 1, 0, 2); // an older queued sample
  const auto warning = testing::internal::GetCapturedStderr();
  EXPECT_NE(warning.find("ignoring odometry older than latest accepted state"),
            std::string::npos) << warning;
  EXPECT_LT(std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(), 0.2);
  RecordProperty("ingestion_ms", std::to_string(
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count()));
  EXPECT_EQ(PlannerNodeTestPeer::latestX(*node), 2);
  work.get();
  EXPECT_EQ(PlannerNodeTestPeer::drainLatestX(*node), 2);
}

TEST_F(PlannerNodeTest, NewObjectiveSupersedesSlowObjectiveAndUsesNewestPose) {
  using Service = mgg_msgs::srv::PlanObjective;
  for (auto kind : {Service::Request::NAVIGATE, Service::Request::RETURN_HOME}) {
  SCOPED_TRACE(std::to_string(kind));
  auto node = makeNode("preempt_slow_plan");
  auto provider = std::make_unique<SlowPlanningMap>();
  auto* slow = provider.get();
  PlannerNodeTestPeer::useSceneMap(*node, std::move(provider));
  PlannerNodeTestPeer::observeFloor(*node, -1.5, 4, -1.5, 1.5);
  PlannerNodeTestPeer::acceptOdometry(*node, 0, 0, 1);
  slow->slow = true;
  auto old_goal = std::make_shared<Service::Request>();
  old_goal->objective = Service::Request::NAVIGATE;
  old_goal->goal.position.x = 2.5;
  old_goal->goal.position.z = 0.075;
  old_goal->goal.orientation.w = 1;
  auto old_goal_response = std::make_shared<Service::Response>();
  auto old_work = std::async(std::launch::async, [&] {
    PlannerNodeTestPeer::objective(*node, old_goal, old_goal_response);
  });
  const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (!slow->entered && std::chrono::steady_clock::now() < limit)
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  EXPECT_TRUE(slow->entered);
  PlannerNodeTestPeer::acceptOdometry(*node, 0.5, 0, 2);
  slow->slow = false;
  auto request = std::make_shared<Service::Request>();
  request->objective = kind;
  request->goal.position.x = 1.5;
  request->goal.position.z = 0.075;
  request->goal.orientation.w = 1;
  auto response = std::make_shared<Service::Response>();
  auto objective = std::async(std::launch::async, [&] { PlannerNodeTestPeer::objective(*node, request, response); });
  EXPECT_EQ(old_work.wait_for(std::chrono::milliseconds(200)), std::future_status::ready);
  old_work.get();
  objective.get();
  EXPECT_TRUE(old_goal_response->path.empty());
  ASSERT_EQ(response->status, Service::Response::SUCCEEDED) << response->reason;
  ASSERT_FALSE(response->path.empty());
  EXPECT_NEAR(response->path.front().position.x, 0.5, 0.1);
  }
}

TEST_F(PlannerNodeTest, IncompatibleAuthorityInterruptsPlanButRefinementKeepsPredecessor) {
  using Service = mgg_msgs::srv::PlanObjective;
  for (int change : {0, 1, 2, 3}) { // refinement, epoch, transform, component
    SCOPED_TRACE(change);
    auto node = makeNode("authority_during_plan");
    int published = 0;
    auto subscriber = node->create_subscription<nav_msgs::msg::Path>(
        "best_path", rclcpp::QoS(1).transient_local(),
        [&](nav_msgs::msg::Path::ConstSharedPtr) { ++published; });
    MolaFloorProduct initial(-1, 4, -1, 1);
    auto provider = initial.serve<SlowMolaPlanningMap>();
    auto* map = provider.get();
    PlannerNodeTestPeer::useMolaMap(*node, std::move(provider));
    PlannerNodeTestPeer::setMinObservedGround(*node, 0.0);
    PlannerNodeTestPeer::acceptOdometry(*node, 0, 0, 1);
    auto request = std::make_shared<Service::Request>();
    request->component_id = initial.request().component_id;
    request->map_epoch = initial.request().epoch;
    request->objective = Service::Request::NAVIGATE;
    request->goal.position.x = 1.5;
    request->goal.position.z = 0.075;
    request->goal.orientation.w = 1;
    map->slow = true;
    auto response = std::make_shared<Service::Response>();
    auto work = std::async(std::launch::async, [&] { PlannerNodeTestPeer::objective(*node, request, response); });
    const auto wait = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!map->entered && std::chrono::steady_clock::now() < wait)
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    EXPECT_TRUE(map->entered);
    const auto generation = map->activeGeneration();
    MolaFloorProduct successor(-1, 4, -1, 1, {}, {}, 1, 1);
    auto heartbeat = successor.request();
    if (change == 0) initial.publishFrom(successor);
    if (change == 1) ++heartbeat.epoch;
    if (change == 2) heartbeat.component_from_navigation.translation().x() = 1;
    if (change == 3) heartbeat.component_id += "-successor";
    const auto start = std::chrono::steady_clock::now();
    PlannerNodeTestPeer::heartbeat(*node, heartbeat);
    if (change == 0) {
      EXPECT_EQ(map->activeGeneration(), generation) << "install is excluded by the request lease";
    }
    map->slow = false;
    EXPECT_EQ(work.wait_for(std::chrono::milliseconds(200)), std::future_status::ready);
    work.get();
    EXPECT_LT(std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(), 0.2);
    if (change != 0) {
      EXPECT_TRUE(response->path.empty());
      EXPECT_EQ(response->status, Service::Response::STALE_REVISION);
      const auto receive_until = std::chrono::steady_clock::now() + std::chrono::milliseconds(200);
      while (std::chrono::steady_clock::now() < receive_until) {
        rclcpp::spin_some(node);
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      }
      EXPECT_EQ(published, 0) << "revoked work must not publish a latched path";
      continue;
    }
    ASSERT_EQ(response->status, Service::Response::SUCCEEDED) << response->reason;
    EXPECT_EQ(response->geometry_revision, initial.request().geometry_revision);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (map->activeGeneration() == generation && std::chrono::steady_clock::now() < deadline)
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    ASSERT_GT(map->activeGeneration(), generation);
    response = std::make_shared<Service::Response>();
    PlannerNodeTestPeer::objective(*node, request, response);
    ASSERT_EQ(response->status, Service::Response::SUCCEEDED) << response->reason;
    EXPECT_EQ(response->geometry_revision, successor.request().geometry_revision);
  }
}

TEST_F(PlannerNodeTest, GroundRoomAndCorridorPlanTiming) {
  for (bool corridor : {false, true}) {
    std::vector<std::array<double, 4>> walls = corridor
        ? std::vector<std::array<double, 4>>{{-6, 20, -1, -0.6}, {-6, 20, 0.8, 1.2}}
        : std::vector<std::array<double, 4>>{{6, 6.2, -6, -1}, {6, 6.2, 1, 6}};
    std::vector<std::array<int, 3>> unknown;
    if (corridor) {
      for (int x = 10; x < 100; ++x)
        for (int y = -3; y < 4; ++y)
          for (int z = 0; z < 4; ++z) unknown.push_back({x, y, z});
    }
    MolaFloorProduct product(-6, corridor ? 20 : 7, -6, 6, walls, unknown);
    for (int iteration = 0; iteration < 5; ++iteration) {
      std::vector<std::tuple<int, int, int, int, bool, double>> pruned_evidence;
      for (bool full_scan : {false, true}) {
        // The unpruned reference is a diagnostic mode, ~4x the room's gain
        // work: keep mgg-astar's 0.5 s request budget for the production
        // (pruned) request only, so a loaded host cannot cut the reference.
        auto node = makeNode(std::string("timing_") + (corridor ? "corridor" : "room") +
                             std::to_string(iteration) + (full_scan ? "_full" : "_pruned"),
                             "world", full_scan
                                 ? std::vector<rclcpp::Parameter>{rclcpp::Parameter("lattice_time_budget_s", 5.0)}
                                 : std::vector<rclcpp::Parameter>{});
        PlannerNodeTestPeer::useMolaMap(*node, product.serve());
        PlannerNodeTestPeer::useBistroScoutGain(*node);
        PlannerNodeTestPeer::setGroundGainFullScan(*node, full_scan);
        PlannerNodeTestPeer::setLattice(*node, {-1, -2}, {corridor ? 1.5 : 6.5, 2});
        PlannerNodeTestPeer::acceptOdometry(*node, 0, 0, 1);
        const auto start = std::chrono::steady_clock::now();
        PlannerNodeTestPeer::buildLocalGraph(*node);
        const double elapsed = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
        std::cout << "PLAN_TIMING " << (corridor ? "corridor" : "room")
                  << " mode=" << (full_scan ? "full" : "pruned")
                  << " iteration=" << iteration << " total_ms=" << elapsed << '\n';
        if (!full_scan) {
          pruned_evidence = PlannerNodeTestPeer::localGainEvidence(*node);
          EXPECT_FALSE(pruned_evidence.empty());
          if (iteration == 0 && std::getenv("MGG_GAIN_MODEL_BENCH"))
            PlannerNodeTestPeer::benchmarkLocalGain(*node,
                corridor ? "corridor_grid" : "room_door_grid");
        } else {
          EXPECT_EQ(pruned_evidence, PlannerNodeTestPeer::localGainEvidence(*node));
        }
      }
    }
  }
}

TEST_F(PlannerNodeTest, BotmanFixtureGainModelBenchmark) {
  const char* root = std::getenv("MGG_NAV_BENCH_PRODUCT");
  if (!root || !*root) GTEST_SKIP() << "captured botman fixture not supplied";
  for (const auto pose : {std::array<double, 3>{0, 0, M_PI},
                         {1.13, .07, -.08}, {-3.17, -.01, 3.10}}) {
    auto node = makeNode("botman_gain_fixture", "world", {
        rclcpp::Parameter("map.backend", "mola_snapshot"),
        rclcpp::Parameter("map.resolution", .1),
        rclcpp::Parameter("map.mola.peer_root", std::string(root)),
        rclcpp::Parameter("roadmap_rebuild.robot_id", "botman_0"),
        rclcpp::Parameter("map.mola.snapshot_ttl_sec", 3600.0)});
    ASSERT_TRUE(PlannerNodeTestPeer::configureBotmanGainFixture(*node, root));
    PlannerNodeTestPeer::acceptOdometryFacing(*node, pose[0], pose[1], pose[2], 1, 0);
    const auto lattice = PlannerNodeTestPeer::buildLocalGraph(*node);
    std::cout << "BOTMAN_LATTICE " << pose[0] << " " << lattice << std::endl;
    PlannerNodeTestPeer::benchmarkLocalGain(*node, "botman_x" + std::to_string(pose[0]));
  }
}

TEST_F(PlannerNodeTest, GroundReceiverOffersOnlyTheDoorNotAnAerialCeilingFrontier) {
  MolaFloorProduct mapped(-5, 8, -5, 5);
  auto node = makeNode("ground_not_ceiling", "world", {
      rclcpp::Parameter("aerial_peer_robot_ids", std::vector<int64_t>{4}),
      rclcpp::Parameter("neighbour_offsets", std::vector<double>{4, 0, 0, 0})});
  PlannerNodeTestPeer::useMolaMap(*node, mapped.serve());
  PlannerNodeTestPeer::acceptOdometry(*node, 0, 0, 1);
  // A ground peer knows the continuation through the door; its roadmap
  // is traversable here. A drone broadcasts a much larger score in the room,
  // both at ground level and high enough to miss the 3D local re-check.
  const int door = PlannerNodeTestPeer::addGlobalChainToFrontier(
      *node, {{2, 0}, {4, 0}, {6, 0}});
  PlannerNodeTestPeer::setFrontierOwner(*node, door, 2);
  PlannerNodeTestPeer::setReportedUnknown(*node, door, 1000);
  PlannerNodeTestPeer::setTour(*node, true, 1.0);
  for (double altitude : {0.0, 4.0}) {
    mgg_msgs::msg::Graph drone;
    drone.header.frame_id = "world";
    mgg_msgs::msg::Vertex v;
    v.id = 0;
    v.robot_id = 4;
    v.pose.position.x = 1;
    v.pose.position.z = -0.1;  // MOLA floor voxel centre; receiver adds 0.3
    v.pose.orientation.w = 1;
    v.is_frontier = false;  // low rendezvous anchors the flight roadmap
    drone.vertices.push_back(v);
    v.id = 1;
    v.pose.position.x = 1.5;
    v.pose.position.z += altitude;
    v.is_frontier = true;
    v.num_unknown_voxels = 1000000;
    drone.vertices.push_back(v);
    mgg_msgs::msg::Edge edge;
    edge.source_id = 0;
    edge.target_id = 1;
    edge.weight = 0.5;
    drone.edges.push_back(edge);
    for (int broadcast = 0; broadcast < 2; ++broadcast) {
      PlannerNodeTestPeer::receiveGraph(*node, drone);
      ASSERT_FALSE(PlannerNodeTestPeer::neighbourHeights(*node, 4).empty());
      // Greedy repositioning must filter the rebroadcast even before a
      // tour/cluster refresh has had an opportunity to demote it.
      std::string reason;
      ASSERT_TRUE(PlannerNodeTestPeer::runGlobalPlanner(*node, reason)) << reason;
      ASSERT_FALSE(PlannerNodeTestPeer::bestPath(*node).empty());
      EXPECT_GT(PlannerNodeTestPeer::bestPath(*node).back().x(), 5.0);
      const auto clusters = PlannerNodeTestPeer::frontierClusters(*node);
      ASSERT_EQ(clusters.size(), 1u);
      EXPECT_EQ(clusters.front().representative_vertex_id, door);
      const auto bid = PlannerNodeTestPeer::ownTourBidMsg(*node);
      ASSERT_EQ(bid.clusters.size(), 1u);
      EXPECT_EQ(bid.clusters.front().owner_robot_id, 2);
      EXPECT_NE(PlannerNodeTestPeer::refreshTour(*node), mgg::kNoCluster);
    }
  }
}

TEST_F(PlannerNodeTest, ReturnHomeIsTheWholeRouteOverTheGlobalGraph) {
  auto node = makeNode("return_home_whole");
  PlannerNodeTestPeer::observeFloor(*node, -1.5, 6.0, -1.5, 1.5);
  PlannerNodeTestPeer::acceptOdometry(*node, 0.0, 0.0, 1.0);
  const int seeded = PlannerNodeTestPeer::globalVertices(*node);
  ASSERT_EQ(seeded, 1);

  // Drive 4 m east in half-metre steps: odometry wires the track into the
  // global graph (rrg.cpp:5247).
  double stamp = 2.0;
  for (double x = 0.5; x <= 4.0 + 1e-9; x += 0.5) {
    PlannerNodeTestPeer::acceptOdometry(*node, x, 0.0, stamp);
    stamp += 1.0;
  }
  ASSERT_GT(PlannerNodeTestPeer::globalVertices(*node), 4);
  ASSERT_GT(PlannerNodeTestPeer::globalEdges(*node), 3);

  auto request = std::make_shared<mgg_msgs::srv::PlanObjective::Request>();
  request->objective = mgg_msgs::srv::PlanObjective::Request::RETURN_HOME;
  auto response = std::make_shared<mgg_msgs::srv::PlanObjective::Response>();
  PlannerNodeTestPeer::objective(*node, request, response);

  ASSERT_EQ(response->status,
            mgg_msgs::srv::PlanObjective::Response::SUCCEEDED)
      << response->reason;
  ASSERT_GE(response->path.size(), 2u);
  EXPECT_NEAR(response->path.front().position.x, 4.0, 0.30);
  EXPECT_NEAR(response->path.back().position.x, 0.0, 0.30);
  EXPECT_NEAR(response->path.back().position.y, 0.0, 0.30);
  // The whole way home, straightened where the map vouches for it.
  EXPECT_NEAR(pathLength(response->path), 4.0, 0.60);
  EXPECT_LE(maxStep(response->path), 0.25);
  // The robot faces away from home: the route starts with a turn about, on
  // mapped level floor with room, which the turn rule allows. The slope is
  // measured from the map; the global graph's vertices along the track are
  // in a line and would say nothing about it.
  EXPECT_EQ(PlannerNodeTestPeer::routeSharpTurnFallbacks(*node), 0);
}

TEST_F(PlannerNodeTest, ReturnHomeRoutesToTheHomeTheCallerSends) {
  // The caller's home is the home keyframe through its current map
  // correction; vertex 0 is where odometry started. They differ by the
  // correction (0.13 m on robot_0, SubT 2026-09-23), and the caller refuses
  // a route that does not end within 1 mm of the home it sent.
  auto node = makeNode("return_home_goal");
  PlannerNodeTestPeer::observeFloor(*node, -1.5, 6.0, -1.5, 1.5);
  PlannerNodeTestPeer::acceptOdometry(*node, 0.0, 0.0, 1.0);
  double stamp = 2.0;
  for (double x = 0.5; x <= 4.0 + 1e-9; x += 0.5) {
    PlannerNodeTestPeer::acceptOdometry(*node, x, 0.0, stamp);
    stamp += 1.0;
  }

  auto request = std::make_shared<mgg_msgs::srv::PlanObjective::Request>();
  request->objective = mgg_msgs::srv::PlanObjective::Request::RETURN_HOME;
  request->goal.position.x = 0.003;
  request->goal.position.y = 0.132;
  request->goal.position.z = 0.075;
  request->goal.orientation.w = 1.0;
  auto response = std::make_shared<mgg_msgs::srv::PlanObjective::Response>();
  PlannerNodeTestPeer::objective(*node, request, response);
  ASSERT_EQ(response->status,
            mgg_msgs::srv::PlanObjective::Response::SUCCEEDED)
      << response->reason;
  ASSERT_GE(response->path.size(), 2u);
  EXPECT_NEAR(response->path.back().position.x, 0.003, 1e-3);
  EXPECT_NEAR(response->path.back().position.y, 0.132, 1e-3);

  // A goal that is not finite leaves vertex 0 as the only home there is.
  request->goal.position.x = std::nan("");
  response = std::make_shared<mgg_msgs::srv::PlanObjective::Response>();
  PlannerNodeTestPeer::objective(*node, request, response);
  ASSERT_EQ(response->status,
            mgg_msgs::srv::PlanObjective::Response::SUCCEEDED)
      << response->reason;
  ASSERT_GE(response->path.size(), 2u);
  EXPECT_NEAR(response->path.back().position.x, 0.0, 1e-3);
  EXPECT_NEAR(response->path.back().position.y, 0.0, 1e-3);
}

TEST_F(PlannerNodeTest, NavigateRoutesToAGoalOnTheRoadmap) {
  auto node = makeNode("navigate_whole");
  PlannerNodeTestPeer::observeFloor(*node, -1.5, 6.0, -1.5, 1.5);
  PlannerNodeTestPeer::acceptOdometry(*node, 0.0, 0.0, 1.0);
  double stamp = 2.0;
  for (double x = 0.5; x <= 4.0 + 1e-9; x += 0.5) {
    PlannerNodeTestPeer::acceptOdometry(*node, x, 0.0, stamp);
    stamp += 1.0;
  }
  // Back at the start: the goal is the far end of the track.
  PlannerNodeTestPeer::acceptOdometry(*node, 0.0, 0.0, stamp);

  auto request = std::make_shared<mgg_msgs::srv::PlanObjective::Request>();
  request->objective = mgg_msgs::srv::PlanObjective::Request::NAVIGATE;
  request->goal.position.x = 4.0;
  request->goal.orientation.w = 1.0;
  auto response = std::make_shared<mgg_msgs::srv::PlanObjective::Response>();
  PlannerNodeTestPeer::objective(*node, request, response);

  ASSERT_EQ(response->status,
            mgg_msgs::srv::PlanObjective::Response::SUCCEEDED)
      << response->reason;
  ASSERT_GE(response->path.size(), 2u);
  EXPECT_NEAR(response->path.back().position.x, 4.0, 0.30);
  EXPECT_NEAR(pathLength(response->path), 4.0, 0.60);

  // A goal off the roadmap and off the map is refused, not truncated to a
  // prefix towards it.
  request->goal.position.x = 30.0;
  response = std::make_shared<mgg_msgs::srv::PlanObjective::Response>();
  PlannerNodeTestPeer::objective(*node, request, response);
  EXPECT_EQ(response->status,
            mgg_msgs::srv::PlanObjective::Response::UNREACHABLE);
  EXPECT_TRUE(response->path.empty());
}

TEST_F(PlannerNodeTest, ANoGoZoneTurnsTheGlobalRouteAwayOrLeavesNone) {
  // SwarmDeck marks where a robot tripped its tilt guard (run 8: a Scout
  // was sent back over the same debris three times in 4 s). The robot
  // drove a loop: out along y = 0, back along y = 1. A zone on the outward
  // track sends the route to its far end round the loop; zones on both
  // leave no route; an empty set restores the direct one. A set in another
  // frame is ignored.
  auto node = makeNode("no_go_route", "world",
                       {rclcpp::Parameter("PlanningParams.no_go_radius_m", 0.3)});
  PlannerNodeTestPeer::observeFloor(*node, -1.5, 6.0, -1.5, 2.5);
  double stamp = 1.0;
  const auto drive = [&](double x, double y) {
    PlannerNodeTestPeer::acceptOdometry(*node, x, y, stamp);
    stamp += 1.0;
  };
  for (double x = 0.0; x <= 4.0 + 1e-9; x += 0.5) drive(x, 0.0);
  drive(4.0, 0.5);
  for (double x = 4.0; x >= -1e-9; x -= 0.5) drive(x, 1.0);
  drive(0.0, 0.5);
  drive(0.0, 0.0);

  auto request = std::make_shared<mgg_msgs::srv::PlanObjective::Request>();
  request->objective = mgg_msgs::srv::PlanObjective::Request::NAVIGATE;
  request->goal.position.x = 4.0;
  request->goal.orientation.w = 1.0;
  const auto navigate = [&]() {
    auto response = std::make_shared<mgg_msgs::srv::PlanObjective::Response>();
    PlannerNodeTestPeer::objective(*node, request, response);
    return response;
  };
  const auto nearest = [](const auto& path, const Eigen::Vector2d& zone) {
    double d = 1e9;
    for (const auto& pose : path) {
      d = std::min(d, std::hypot(pose.position.x - zone.x(),
                                 pose.position.y - zone.y()));
    }
    return d;
  };
  auto response = navigate();
  ASSERT_EQ(response->status, mgg_msgs::srv::PlanObjective::Response::SUCCEEDED)
      << response->reason;
  EXPECT_NEAR(pathLength(response->path), 4.0, 0.60);

  const Eigen::Vector2d outward(2.5, 0.0);
  PlannerNodeTestPeer::receiveNoGoZones(*node, "world", {outward});
  response = navigate();
  ASSERT_EQ(response->status, mgg_msgs::srv::PlanObjective::Response::SUCCEEDED)
      << response->reason;
  EXPECT_GT(pathLength(response->path), 4.4);
  EXPECT_GT(nearest(response->path, outward), 0.4);

  PlannerNodeTestPeer::receiveNoGoZones(*node, "world",
                                        {outward, Eigen::Vector2d(2.5, 1.0)});
  response = navigate();
  EXPECT_EQ(response->status,
            mgg_msgs::srv::PlanObjective::Response::UNREACHABLE);
  EXPECT_TRUE(response->path.empty());

  // Another frame's set changes nothing.
  PlannerNodeTestPeer::receiveNoGoZones(*node, "elsewhere", {});
  EXPECT_EQ(navigate()->status,
            mgg_msgs::srv::PlanObjective::Response::UNREACHABLE);

  PlannerNodeTestPeer::receiveNoGoZones(*node, "world", {});
  response = navigate();
  ASSERT_EQ(response->status, mgg_msgs::srv::PlanObjective::Response::SUCCEEDED)
      << response->reason;
  EXPECT_NEAR(pathLength(response->path), 4.0, 0.60);
}

TEST_F(PlannerNodeTest, FromInsideANoGoZoneOnlyAnOutwardDepartureIsRouted) {
  // Review r0, I-3: standing in a zone disabled it for the whole route. The
  // robot stands in a zone near its east edge, on a straight track. A goal
  // to the west, through the zone's centre, is refused; one to the east,
  // straight out, is routed; and with the robot outside, a goal inside the
  // zone is refused.
  auto node = makeNode("no_go_inside", "world",
                       {rclcpp::Parameter("PlanningParams.no_go_radius_m", 0.5)});
  PlannerNodeTestPeer::observeFloor(*node, -1.5, 8.0, -1.5, 1.5);
  double stamp = 1.0;
  for (double x = 0.0; x <= 7.0 + 1e-9; x += 0.5) {
    PlannerNodeTestPeer::acceptOdometry(*node, x, 0.0, stamp);
    stamp += 1.0;
  }
  // Zone at (4, 0), reach 0.6; the robot at 4.4.
  PlannerNodeTestPeer::acceptOdometry(*node, 4.4, 0.0, stamp++);
  PlannerNodeTestPeer::receiveNoGoZones(*node, "world", {{4.0, 0.0}});
  const auto navigate = [&node](double x) {
    auto request = std::make_shared<mgg_msgs::srv::PlanObjective::Request>();
    request->objective = mgg_msgs::srv::PlanObjective::Request::NAVIGATE;
    request->goal.position.x = x;
    request->goal.orientation.w = 1.0;
    auto response = std::make_shared<mgg_msgs::srv::PlanObjective::Response>();
    PlannerNodeTestPeer::objective(*node, request, response);
    return response;
  };
  auto west = navigate(0.0);
  EXPECT_EQ(west->status, mgg_msgs::srv::PlanObjective::Response::UNREACHABLE)
      << "path of " << west->path.size() << " poses";
  auto east = navigate(7.0 + 1e-3);
  EXPECT_EQ(east->status, mgg_msgs::srv::PlanObjective::Response::SUCCEEDED)
      << east->reason;
  // Outside, at the far west: the zone's centre is no goal.
  PlannerNodeTestPeer::acceptOdometry(*node, 0.0, 0.0, stamp++);
  auto inside = navigate(4.0);
  EXPECT_EQ(inside->status, mgg_msgs::srv::PlanObjective::Response::UNREACHABLE)
      << "path of " << inside->path.size() << " poses";
}

/// A robot in a 1.2 m corridor from x = -1 to 5 on the cloud backend, or
/// on the mola_snapshot backend serving the same floor, with no-go zones
/// of 1.0 m radius (1.1 m reach), wider than the lattice (y in [-1, 1]).
std::shared_ptr<PlannerNode> corridorNode(const std::string& name, bool mola,
                                          std::unique_ptr<MolaFloorProduct>& product) {
  auto node = makeNode(name, "world",
                       {rclcpp::Parameter("PlanningParams.no_go_radius_m", 1.0)});
  if (mola) {
    product = std::make_unique<MolaFloorProduct>(-1.0, 5.0, -0.6, 0.6);
    PlannerNodeTestPeer::useMolaMap(*node, product->serve());
    PlannerNodeTestPeer::serveMap(*node, "component:test", 1);
    // The synthetic product's ground does not pass the observed-ground rule
    // (min_observed_ground_fraction, tested on its own); the zones are what
    // this scene is about.
    PlannerNodeTestPeer::setMinObservedGround(*node, 0.0);
  } else {
    PlannerNodeTestPeer::observeFloor(*node, -1.0, 5.0, -0.6, 0.6);
  }
  return node;
}

double furthestX(const std::vector<geometry_msgs::msg::Pose>& path) {
  double x = -1e9;
  for (const auto& pose : path) x = std::max(x, pose.position.x);
  return x;
}

/// A robot on the mola_snapshot backend serving a level floor over
/// [x0, x1] x [y0, y1].
std::shared_ptr<PlannerNode> peerFloorNode(
    const std::string& name, double x0, double x1, double y0, double y1,
    std::unique_ptr<MolaFloorProduct>& product) {
  auto node = makeNode(name);
  product = std::make_unique<MolaFloorProduct>(x0, x1, y0, y1);
  PlannerNodeTestPeer::useMolaMap(*node, product->serve());
  PlannerNodeTestPeer::serveMap(*node, "component:test", 1);
  // As corridorNode: the synthetic product's ground does not pass the
  // observed-ground rule, tested on its own.
  PlannerNodeTestPeer::setMinObservedGround(*node, 0.0);
  return node;
}

namespace {

/// A Navigate or Return Home objective for peerFloorNode's map, to (x, y);
/// Return Home with no finite goal when `x` is NaN.
std::shared_ptr<mgg_msgs::srv::PlanObjective::Response> peerObjective(
    PlannerNode& node, std::uint8_t objective, double x, double y) {
  auto request = std::make_shared<mgg_msgs::srv::PlanObjective::Request>();
  request->objective = objective;
  request->goal.position.x = x;
  request->goal.position.y = y;
  request->goal.orientation.w = 1.0;
  request->component_id = "component:test";
  request->map_epoch = 1;
  auto response = std::make_shared<mgg_msgs::srv::PlanObjective::Response>();
  PlannerNodeTestPeer::objective(node, request, response);
  return response;
}

}  // namespace

TEST_F(PlannerNodeTest, AHomeInANoGoZoneIsUnreachableNotBlocked) {
  // A no-go goal is an ordinary unreachable objective, not retry-only BLOCKED.
  using Service = mgg_msgs::srv::PlanObjective;
  auto node = makeNode("peer_and_no_go_home", "world",
                       {rclcpp::Parameter("PlanningParams.no_go_radius_m", 1.9)});
  MolaFloorProduct product(-3.0, 4.0, -1.5, 1.5);
  PlannerNodeTestPeer::useMolaMap(*node, product.serve());
  PlannerNodeTestPeer::serveMap(*node, "component:test", 1);
  PlannerNodeTestPeer::setMinObservedGround(*node, 0.0);
  double stamp = 1.0;
  for (const double x : {1.5, 1.0, 0.4}) {
    PlannerNodeTestPeer::acceptOdometryFacing(*node, x, 0.0, M_PI, stamp++);
  }
  PlannerNodeTestPeer::receiveNoGoZones(*node, "world", {{0.0, 0.0}});
  const auto response = peerObjective(*node, Service::Request::RETURN_HOME,
                                      std::nan(""), std::nan(""));
  EXPECT_EQ(response->status, Service::Response::UNREACHABLE)
      << response->reason;
  EXPECT_TRUE(response->path.empty());
}

TEST_F(PlannerNodeTest, NavigateInTheLatticeKeepsOutOfANoGoZoneOnEitherBackend) {
  // Review r0, I-5: a goal inside the lattice, beyond a zone closing the
  // corridor, is refused on either backend; cleared, it is routed.
  for (const bool mola : {false, true}) {
    SCOPED_TRACE(mola ? "mola_snapshot" : "native_scene");
    std::unique_ptr<MolaFloorProduct> product;
    auto node = corridorNode(mola ? "no_go_navigate_mola" : "no_go_navigate_cloud",
                             mola, product);
    PlannerNodeTestPeer::acceptOdometry(*node, 0.0, 0.0, 1.0);
    auto request = std::make_shared<mgg_msgs::srv::PlanObjective::Request>();
    request->objective = mgg_msgs::srv::PlanObjective::Request::NAVIGATE;
    request->goal.position.x = 2.8;
    request->goal.orientation.w = 1.0;
    request->component_id = "component:test";
    request->map_epoch = 1;
    PlannerNodeTestPeer::receiveNoGoZones(*node, "world", {{1.5, 0.0}});
    auto response = std::make_shared<mgg_msgs::srv::PlanObjective::Response>();
    PlannerNodeTestPeer::objective(*node, request, response);
    EXPECT_EQ(response->status,
              mgg_msgs::srv::PlanObjective::Response::UNREACHABLE)
        << "path to x " << furthestX(response->path);
    PlannerNodeTestPeer::receiveNoGoZones(*node, "world", {});
    response = std::make_shared<mgg_msgs::srv::PlanObjective::Response>();
    PlannerNodeTestPeer::objective(*node, request, response);
    EXPECT_EQ(response->status,
              mgg_msgs::srv::PlanObjective::Response::SUCCEEDED)
        << response->reason;
  }
}

TEST_F(PlannerNodeTest, OverlappingNoGoZoneMessagesEndWithTheLastSet) {
  // Review r0, I-4: the subscription was in the node's reentrant group, and
  // under the multithreaded executor an older replacement could take the
  // planner mutex after a newer one and put an obsolete set back, or clear
  // a new hazard. It has a mutually exclusive group of its own, so the
  // messages are handled one at a time, in the order taken. Published
  // back to back, alternating sets and clears end with the last message.
  auto node = makeNode("no_go_order", "world");
  EXPECT_EQ(PlannerNodeTestPeer::noGoZonesCallbackGroupType(*node),
            rclcpp::CallbackGroupType::MutuallyExclusive);
  auto publisher_node = std::make_shared<rclcpp::Node>("no_go_publisher");
  rclcpp::executors::MultiThreadedExecutor executor(
      rclcpp::ExecutorOptions(), 4);
  executor.add_node(node);
  std::thread spinner([&executor]() { executor.spin(); });
  auto zones_publisher =
      publisher_node->create_publisher<geometry_msgs::msg::PoseArray>(
          "no_go_zones", rclcpp::QoS(1).transient_local().reliable());
  for (int round = 0; round < 20; ++round) {
    for (int i = 0; i < 50; ++i) {
      geometry_msgs::msg::PoseArray msg;
      msg.header.frame_id = "world";
      if (i % 2 == 0) {
        geometry_msgs::msg::Pose pose;
        pose.position.x = round * 100 + i;
        pose.orientation.w = 1.0;
        msg.poses.push_back(pose);
      }
      zones_publisher->publish(msg);
    }
    // The last message of the round sets one zone.
    geometry_msgs::msg::PoseArray last;
    last.header.frame_id = "world";
    geometry_msgs::msg::Pose pose;
    pose.position.x = -1.0 - round;
    pose.orientation.w = 1.0;
    last.poses.push_back(pose);
    zones_publisher->publish(last);
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(5);
    bool settled = false;
    while (std::chrono::steady_clock::now() < deadline) {
      const auto zones = PlannerNodeTestPeer::noGoZones(*node);
      if (zones.size() == 1 && zones.front().x() == -1.0 - round) {
        settled = true;
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    EXPECT_TRUE(settled) << "round " << round;
    // Nothing older arrives after it.
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    const auto zones = PlannerNodeTestPeer::noGoZones(*node);
    ASSERT_EQ(zones.size(), 1u) << "round " << round;
    EXPECT_EQ(zones.front().x(), -1.0 - round);
  }
  executor.cancel();
  spinner.join();
}

TEST_F(PlannerNodeTest, ARobotStandingInANoGoZoneIsRoutedOutOfIt) {
  // The zone is where the robot tripped, so it stands in it when the zone
  // arrives: its global routes may leave it.
  auto node = makeNode("no_go_leave", "world",
                       {rclcpp::Parameter("PlanningParams.no_go_radius_m", 0.3)});
  PlannerNodeTestPeer::observeFloor(*node, -1.5, 6.0, -1.5, 1.5);
  double stamp = 1.0;
  for (double x = 0.0; x <= 4.0 + 1e-9; x += 0.5) {
    PlannerNodeTestPeer::acceptOdometry(*node, x, 0.0, stamp);
    stamp += 1.0;
  }
  PlannerNodeTestPeer::receiveNoGoZones(*node, "world", {{4.0, 0.0}});
  auto request = std::make_shared<mgg_msgs::srv::PlanObjective::Request>();
  request->objective = mgg_msgs::srv::PlanObjective::Request::NAVIGATE;
  request->goal.position.x = 0.0;
  request->goal.orientation.w = 1.0;
  auto response = std::make_shared<mgg_msgs::srv::PlanObjective::Response>();
  PlannerNodeTestPeer::objective(*node, request, response);
  ASSERT_EQ(response->status, mgg_msgs::srv::PlanObjective::Response::SUCCEEDED)
      << response->reason;
  EXPECT_NEAR(response->path.back().position.x, 0.0, 0.30);
}

TEST_F(PlannerNodeTest, NavigateInsideTheLatticeNeedsNoRoadmap) {
  auto node = makeNode("navigate_local");
  PlannerNodeTestPeer::observeFloor(*node, -1.5, 4.0, -1.5, 1.5);
  PlannerNodeTestPeer::acceptOdometry(*node, 0.0, 0.0, 1.0);
  ASSERT_EQ(PlannerNodeTestPeer::globalVertices(*node), 1);

  auto request = std::make_shared<mgg_msgs::srv::PlanObjective::Request>();
  request->objective = mgg_msgs::srv::PlanObjective::Request::NAVIGATE;
  request->goal.position.x = 2.3;
  request->goal.position.y = 0.7;
  request->goal.orientation.w = 1.0;
  auto response = std::make_shared<mgg_msgs::srv::PlanObjective::Response>();
  PlannerNodeTestPeer::objective(*node, request, response);

  ASSERT_EQ(response->status,
            mgg_msgs::srv::PlanObjective::Response::SUCCEEDED)
      << response->reason;
  ASSERT_GE(response->path.size(), 2u);
  // The route ends at the exact goal, not at the nearest lattice cell.
  EXPECT_NEAR(response->path.back().position.x, 2.3, 1e-3);
  EXPECT_NEAR(response->path.back().position.y, 0.7, 1e-3);
  EXPECT_NEAR(pathLength(response->path), std::hypot(2.3, 0.7), 0.8);
}

TEST_F(PlannerNodeTest, AGoalSeededOnALowerLevelFindsTheFloorAboveIt) {
  // A 2-D goal is seeded at the robot's altitude. From a lower level that is
  // metres below the floor the goal is on (robot_0 at z -5.5 asking for a
  // goal near home, SubT 2026-09-23), and nothing is mapped below it.
  auto node = makeNode("goal_above");
  PlannerNodeTestPeer::observeFloor(*node, -1.5, 6.0, -1.5, 1.5);
  PlannerNodeTestPeer::acceptOdometry(*node, 0.0, 0.0, 1.0);
  double stamp = 2.0;
  for (double x = 0.5; x <= 4.0 + 1e-9; x += 0.5) {
    PlannerNodeTestPeer::acceptOdometry(*node, x, 0.0, stamp);
    stamp += 1.0;
  }

  for (const double x : {0.7, 5.5}) {
    // One goal routed over the roadmap, one inside the local lattice.
    auto request = std::make_shared<mgg_msgs::srv::PlanObjective::Request>();
    request->objective = mgg_msgs::srv::PlanObjective::Request::NAVIGATE;
    request->goal.position.x = x;
    request->goal.position.y = 0.3;
    request->goal.position.z = 0.075 - 5.5;
    request->goal.orientation.w = 1.0;
    auto response = std::make_shared<mgg_msgs::srv::PlanObjective::Response>();
    PlannerNodeTestPeer::objective(*node, request, response);
    ASSERT_EQ(response->status,
              mgg_msgs::srv::PlanObjective::Response::SUCCEEDED)
        << "goal x " << x << ": " << response->reason;
    ASSERT_GE(response->path.size(), 2u);
    EXPECT_NEAR(response->path.back().position.x, x, 1e-3);
    EXPECT_NEAR(response->path.back().position.y, 0.3, 1e-3);
    // At driving height over the floor at z = 0, not down where it was asked.
    EXPECT_NEAR(response->path.back().position.z, 0.30, 0.15);
  }
}

namespace {

/// Two planners in separate odometry frames: robot 1 at the origin of
/// robot_0/odom, robot 2 five metres east, at the origin of robot_1/odom.
/// Each has mapped and driven its own four metres of one floor; robot 2 is a
/// taller platform. Shared over neighbour_transforms, as robot_poses.py
/// publishes them.
struct TwoPlanners {
  std::shared_ptr<PlannerNode> a;
  std::shared_ptr<PlannerNode> b;

  explicit TwoPlanners(const std::string& name, double transform_ttl_s = 5.0) {
    const std::vector<rclcpp::Parameter> topic{
        rclcpp::Parameter("neighbour_pose_source", "topic"),
        rclcpp::Parameter("neighbour_transform_ttl_sec", transform_ttl_s)};
    auto with_id = [&topic](int id) {
      auto parameters = topic;
      parameters.emplace_back("PlanningParams.robot_id", id);
      return parameters;
    };
    a = makeNode(name + "_a", "robot_0/odom", with_id(1));
    b = makeNode(name + "_b", "robot_1/odom", with_id(2));
    PlannerNodeTestPeer::setDrivingHeight(*b, 0.45);
    PlannerNodeTestPeer::observeFloor(*a, -1.5, 6.0, -1.5, 1.5);
    PlannerNodeTestPeer::observeFloor(*b, -1.5, 6.0, -1.5, 1.5);
    double stamp = 1.0;
    for (double x = 0.0; x <= 4.0 + 1e-9; x += 0.5) {
      PlannerNodeTestPeer::acceptOdometry(*a, x, 0.0, stamp);
      PlannerNodeTestPeer::acceptOdometry(*b, x, 0.0, stamp);
      stamp += 1.0;
    }
    PlannerNodeTestPeer::acceptOdometry(*a, 0.0, 0.0, stamp);
  }

  void share() {
    PlannerNodeTestPeer::receiveTransform(*a, "robot_0/odom", "robot_1/odom",
                                          5.0, 0.0);
    PlannerNodeTestPeer::receiveGraph(*a, PlannerNodeTestPeer::ownGraph(*b));
  }
};

}  // namespace

TEST_F(PlannerNodeTest, NeighbourRoadmapMergesAtTheReceiversDrivingHeight) {
  TwoPlanners fleet("share");
  // Without a transform the roadmap is dropped, not merged at identity.
  PlannerNodeTestPeer::receiveGraph(*fleet.a,
                                    PlannerNodeTestPeer::ownGraph(*fleet.b));
  EXPECT_TRUE(PlannerNodeTestPeer::neighbourHeights(*fleet.a, 2).empty());

  // Sent at ground height by the taller robot, placed at this one's 0.30 m.
  const auto sent = PlannerNodeTestPeer::ownGraph(*fleet.b);
  ASSERT_GT(sent.vertices.size(), 4u);
  EXPECT_EQ(sent.header.frame_id, "robot_1/odom");
  for (const auto& v : sent.vertices) EXPECT_NEAR(v.pose.position.z, 0.0, 0.11);
  fleet.share();
  const auto heights = PlannerNodeTestPeer::neighbourHeights(*fleet.a, 2);
  ASSERT_EQ(heights.size(), sent.vertices.size());
  for (double z : heights) EXPECT_NEAR(z, 0.30, 0.11);
}

TEST_F(PlannerNodeTest, GoalInANeighboursMapRoutesOverItsRoadmap) {
  TwoPlanners fleet("goal_attach");
  auto request = std::make_shared<mgg_msgs::srv::PlanObjective::Request>();
  request->objective = mgg_msgs::srv::PlanObjective::Request::NAVIGATE;
  // Beyond this robot's map, 0.3 m beside the ground robot 2 drove.
  request->goal.position.x = 8.7;
  request->goal.position.y = 0.3;
  request->goal.orientation.w = 1.0;

  // Alone, the goal has no mapped ground under it.
  auto response = std::make_shared<mgg_msgs::srv::PlanObjective::Response>();
  PlannerNodeTestPeer::objective(*fleet.a, request, response);
  ASSERT_EQ(response->status,
            mgg_msgs::srv::PlanObjective::Response::UNREACHABLE);
  EXPECT_NE(response->reason.find("no mapped ground under the goal"),
            std::string::npos);

  // With robot 2's roadmap the route runs over it and ends on the goal.
  fleet.share();
  response = std::make_shared<mgg_msgs::srv::PlanObjective::Response>();
  PlannerNodeTestPeer::objective(*fleet.a, request, response);
  ASSERT_EQ(response->status,
            mgg_msgs::srv::PlanObjective::Response::SUCCEEDED)
      << response->reason;
  ASSERT_GE(response->path.size(), 2u);
  EXPECT_NEAR(response->path.front().position.x, 0.0, 0.30);
  EXPECT_NEAR(response->path.back().position.x, 8.7, 1e-3);
  EXPECT_NEAR(response->path.back().position.y, 0.3, 1e-3);
  EXPECT_NEAR(pathLength(response->path), 8.7, 1.0);
  // Over robot 2's edges the path stays at this robot's driving height:
  // the step and grade gate a controller applies passes it.
  for (const auto& pose : response->path) {
    EXPECT_NEAR(pose.position.z, 0.30, 0.11);
  }
}

TEST_F(PlannerNodeTest, ADisconnectedNearerVertexDoesNotHideAReachableOne) {
  TwoPlanners fleet("attach_reachable");
  fleet.share();
  // A stranded vertex of robot 2's roadmap right beside the goal; its track,
  // reachable, passes 0.3 m away.
  PlannerNodeTestPeer::addDisconnectedNeighbourVertex(*fleet.a, 2, 8.7, 0.35,
                                                      0.30);
  auto request = std::make_shared<mgg_msgs::srv::PlanObjective::Request>();
  request->objective = mgg_msgs::srv::PlanObjective::Request::NAVIGATE;
  request->goal.position.x = 8.7;
  request->goal.position.y = 0.3;
  request->goal.orientation.w = 1.0;
  auto response = std::make_shared<mgg_msgs::srv::PlanObjective::Response>();
  PlannerNodeTestPeer::objective(*fleet.a, request, response);
  ASSERT_EQ(response->status,
            mgg_msgs::srv::PlanObjective::Response::SUCCEEDED)
      << response->reason;
  EXPECT_NEAR(response->path.back().position.x, 8.7, 1e-3);
  EXPECT_NEAR(response->path.back().position.y, 0.3, 1e-3);
}

TEST_F(PlannerNodeTest, AWithdrawnTransformMakesTheOldRoadmapUnusable) {
  // Long enough for the first plan to finish inside it on a slow host.
  TwoPlanners fleet("withdrawn", /*transform_ttl_s=*/1.0);
  fleet.share();
  auto request = std::make_shared<mgg_msgs::srv::PlanObjective::Request>();
  request->objective = mgg_msgs::srv::PlanObjective::Request::NAVIGATE;
  request->goal.position.x = 8.7;
  request->goal.position.y = 0.3;
  request->goal.orientation.w = 1.0;
  auto response = std::make_shared<mgg_msgs::srv::PlanObjective::Response>();
  PlannerNodeTestPeer::objective(*fleet.a, request, response);
  ASSERT_EQ(response->status,
            mgg_msgs::srv::PlanObjective::Response::SUCCEEDED)
      << response->reason;

  // robot_poses stopped publishing (C-SLAM separated the robots, or the
  // source went quiet): no graph arrives, but the next plan must not use the
  // roadmap placed with the expired transform.
  std::this_thread::sleep_for(std::chrono::milliseconds(1200));
  response = std::make_shared<mgg_msgs::srv::PlanObjective::Response>();
  PlannerNodeTestPeer::objective(*fleet.a, request, response);
  EXPECT_EQ(response->status,
            mgg_msgs::srv::PlanObjective::Response::UNREACHABLE);
  EXPECT_TRUE(response->path.empty());

  // Placed again, it is joined again.
  fleet.share();
  response = std::make_shared<mgg_msgs::srv::PlanObjective::Response>();
  PlannerNodeTestPeer::objective(*fleet.a, request, response);
  EXPECT_EQ(response->status,
            mgg_msgs::srv::PlanObjective::Response::SUCCEEDED)
      << response->reason;
  EXPECT_NEAR(response->path.back().position.x, 8.7, 1e-3);
}

TEST_F(PlannerNodeTest, AWithdrawnRoadmapIsQuarantinedFromOrdinaryAttachment) {
  TwoPlanners fleet("quarantine", /*transform_ttl_s=*/1.0);
  fleet.share();
  ASSERT_GT(PlannerNodeTestPeer::neighbourEdges(*fleet.a, 2), 0u);
  std::this_thread::sleep_for(std::chrono::milliseconds(1200));

  // A goal on robot 2's track, where this robot has no ground: refused once
  // the transform has expired, and the refusal withdraws the roadmap.
  auto request = std::make_shared<mgg_msgs::srv::PlanObjective::Request>();
  request->objective = mgg_msgs::srv::PlanObjective::Request::NAVIGATE;
  request->goal.position.x = 8.5;
  request->goal.orientation.w = 1.0;
  auto response = std::make_shared<mgg_msgs::srv::PlanObjective::Response>();
  PlannerNodeTestPeer::objective(*fleet.a, request, response);
  ASSERT_EQ(response->status,
            mgg_msgs::srv::PlanObjective::Response::UNREACHABLE);
  EXPECT_EQ(PlannerNodeTestPeer::neighbourEdges(*fleet.a, 2), 0u);

  // This robot now drives onto the stale roadmap's vertices: odometry joins
  // its states to the global graph (expandGraph), and the next objective
  // links the current state to it (connectStateToGraph). Neither may join a
  // quarantined vertex, and nothing routes over one.
  double stamp = 100.0;
  for (double x = 4.5; x <= 5.5 + 1e-9; x += 0.5) {
    PlannerNodeTestPeer::acceptOdometry(*fleet.a, x, 0.0, stamp);
    stamp += 1.0;
  }
  response = std::make_shared<mgg_msgs::srv::PlanObjective::Response>();
  PlannerNodeTestPeer::objective(*fleet.a, request, response);
  EXPECT_EQ(response->status,
            mgg_msgs::srv::PlanObjective::Response::UNREACHABLE);
  EXPECT_EQ(PlannerNodeTestPeer::neighbourEdges(*fleet.a, 2), 0u);

  // The transform returns: the next merge joins the roadmap again.
  fleet.share();
  EXPECT_GT(PlannerNodeTestPeer::neighbourEdges(*fleet.a, 2), 0u);
  response = std::make_shared<mgg_msgs::srv::PlanObjective::Response>();
  PlannerNodeTestPeer::objective(*fleet.a, request, response);
  EXPECT_EQ(response->status,
            mgg_msgs::srv::PlanObjective::Response::SUCCEEDED)
      << response->reason;
  EXPECT_NEAR(response->path.back().position.x, 8.5, 1e-3);
}

TEST_F(PlannerNodeTest, AQuarantinedRoadmapIsMergedAgainWhenItsTransformReturns) {
  // Run 8, robot_1: a global search outlasted the transform TTL and every
  // peer roadmap was quarantined. The transforms came back, but the peers
  // were beyond communication_range, so no roadmap of theirs was merged
  // again. The returning transform alone now merges the last roadmap
  // received back in.
  TwoPlanners fleet("readmit", /*transform_ttl_s=*/1.0);
  fleet.share();
  const std::size_t merged = PlannerNodeTestPeer::neighbourEdges(*fleet.a, 2);
  ASSERT_GT(merged, 0u);
  // Robot 2 drives out of range: its roadmaps are no longer taken.
  PlannerNodeTestPeer::setCommunicationRange(*fleet.a, 1.0);
  std::this_thread::sleep_for(std::chrono::milliseconds(1200));
  PlannerNodeTestPeer::withdrawUnplacedNeighbours(*fleet.a);
  ASSERT_TRUE(PlannerNodeTestPeer::isQuarantined(*fleet.a, 2));
  EXPECT_EQ(PlannerNodeTestPeer::neighbourEdges(*fleet.a, 2), 0u);

  // Its next roadmap, out of range, changes nothing; its transform does.
  fleet.share();
  EXPECT_FALSE(PlannerNodeTestPeer::isQuarantined(*fleet.a, 2));
  EXPECT_GT(PlannerNodeTestPeer::neighbourEdges(*fleet.a, 2), 0u);
}

TEST_F(PlannerNodeTest, AFrontierFoundButNotRoutedToLeavesTheSearchInconclusive) {
  // Review r0, I-6: the best frontier cannot be routed to, and another
  // frontier is left unchecked by a zero time budget, or checked with time
  // to spare. Either way its failure is no answer, not exploration complete.
  // A root frontier is now skipped before ranking. Instead, put an isolated
  // vertex at the preferred frontier's position first: the search reaches
  // the frontier, but routing to its position finds that isolated vertex.
  for (const double budget : {0.0, 10.0}) {
    SCOPED_TRACE(budget);
    auto node = makeNode("found_not_routed_" + std::to_string(int(budget)));
    PlannerNodeTestPeer::observeFloor(*node, -1.5, 0.5, -0.5, 0.5);
    PlannerNodeTestPeer::acceptOdometry(*node, 0.0, 0.0, 1.0);
    PlannerNodeTestPeer::addIsolatedGlobalVertex(*node, -1.25, 0.0);
    const int preferred = PlannerNodeTestPeer::addGlobalChainToFrontier(
        *node, {{-0.5, 0.0}, {-1.0, 0.0}, {-1.25, 0.0}}, M_PI);
    // Facing into the mapped floor, the other frontier sees less unknown.
    const int other =
        PlannerNodeTestPeer::addGlobalChainToFrontier(*node, {{-1.0, 0.0}});
    PlannerNodeTestPeer::setVertexGain(*node, preferred, 1e6);
    PlannerNodeTestPeer::setVertexGain(*node, other, 1.0);
    PlannerNodeTestPeer::setGlobalSearchBudget(*node, budget);
    std::string reason;
    EXPECT_FALSE(PlannerNodeTestPeer::runGlobalPlanner(*node, reason));
    EXPECT_NE(reason.find("no route over the global graph"), std::string::npos)
        << reason;
    EXPECT_FALSE(PlannerNodeTestPeer::completionWithheld(*node).empty());
  }
}

TEST_F(PlannerNodeTest, NeighbourRoadmapDoesNotReachThroughAKnownWall) {
  TwoPlanners fleet("goal_wall");
  fleet.share();
  auto request = std::make_shared<mgg_msgs::srv::PlanObjective::Request>();
  request->objective = mgg_msgs::srv::PlanObjective::Request::NAVIGATE;
  request->goal.position.x = 8.5;
  request->goal.position.y = 1.2;
  request->goal.orientation.w = 1.0;
  auto response = std::make_shared<mgg_msgs::srv::PlanObjective::Response>();
  PlannerNodeTestPeer::objective(*fleet.a, request, response);
  ASSERT_EQ(response->status,
            mgg_msgs::srv::PlanObjective::Response::SUCCEEDED)
      << response->reason;

  // Robot 1 has since seen a wall between robot 2's track and the goal.
  PlannerNodeTestPeer::observeWall(*fleet.a, 7.0, 10.0, 0.6);
  response = std::make_shared<mgg_msgs::srv::PlanObjective::Response>();
  PlannerNodeTestPeer::objective(*fleet.a, request, response);
  EXPECT_EQ(response->status,
            mgg_msgs::srv::PlanObjective::Response::UNREACHABLE);
  EXPECT_TRUE(response->path.empty());
}

TEST_F(PlannerNodeTest, AerialReturnHomeUsesTakeoffColumnEvidenceAndOccupiedWins) {
  using Service = mgg_msgs::srv::PlanObjective;
  for (int evidence = 0; evidence < 3; ++evidence) {
    SCOPED_TRACE(evidence);
    auto node = makeNode("aerial_column_home");
    PlannerNodeTestPeer::setAerialRobot(*node);
    PlannerNodeTestPeer::setAerialBodySize(*node, {0.5, 0.5, 0.3});
    // Only cell [0,.2]x[0,.2]x[.2,.4] is missing. It is wholly inside the
    // .5x.5x.3 body swept from pad (.1,.1,0) to hover (.1,.1,.3).
    // The authoritative producer supplies this one free cell after takeoff;
    // an occupied return at the same cell must override that evidence.
    const std::vector<std::array<int, 3>> unknown = evidence == 0
        ? std::vector<std::array<int, 3>>{{0, 0, 1}} : std::vector<std::array<int, 3>>{};
    const std::vector<std::array<double, 4>> walls = evidence == 2
        ? std::vector<std::array<double, 4>>{{0, .2, 0, .2}}
        : std::vector<std::array<double, 4>>{};
    MolaFloorProduct product(-1, 3, -1, 1, walls, unknown);
    PlannerNodeTestPeer::useMolaMap(*node, product.serve());
    PlannerNodeTestPeer::serveMap(*node, "component:test", 1);
    PlannerNodeTestPeer::acceptOdometryFacing(*node, .1, .1, 0, 1, .3);
    PlannerNodeTestPeer::addGlobalChainToFrontier(*node, {{1.1, .1}, {2.1, .1}});
    PlannerNodeTestPeer::acceptOdometryFacing(*node, 1.1, .1, M_PI, 2, .3);
    auto request = std::make_shared<Service::Request>();
    request->objective = Service::Request::RETURN_HOME;
    request->component_id = "component:test";
    request->map_epoch = 1;
    request->goal.position.x = std::nan("");
    auto response = std::make_shared<Service::Response>();
    PlannerNodeTestPeer::objective(*node, request, response);
    EXPECT_EQ(response->status == Service::Response::SUCCEEDED, evidence == 1)
        << response->reason;
    if (evidence == 1) {
      ASSERT_FALSE(response->path.empty());
      EXPECT_NEAR(response->path.back().position.x, .1, 1e-6);
    }
  }
}

TEST_F(PlannerNodeTest, FiniteAerialReturnHomeUsesTakeoffColumnEvidenceAndOccupiedWins) {
  using Service = mgg_msgs::srv::PlanObjective;
  for (int evidence = 0; evidence < 3; ++evidence) {
    SCOPED_TRACE(evidence);
    auto node = makeNode("finite_aerial_column_home");
    PlannerNodeTestPeer::setAerialRobot(*node);
    PlannerNodeTestPeer::setAerialBodySize(*node, {0.5, 0.5, 0.3});
    // Only cell [0,.2]x[0,.2]x[.2,.4] is missing. It is wholly inside the
    // .5x.5x.3 body swept from pad (.1,.1,0) to hover (.1,.1,.3).
    // The authoritative producer supplies this one free cell after takeoff;
    // an occupied return at the same cell must override that evidence.
    const std::vector<std::array<int, 3>> unknown = evidence == 0
        ? std::vector<std::array<int, 3>>{{0, 0, 1}} : std::vector<std::array<int, 3>>{};
    const std::vector<std::array<double, 4>> walls = evidence == 2
        ? std::vector<std::array<double, 4>>{{0, .2, 0, .2}}
        : std::vector<std::array<double, 4>>{};
    MolaFloorProduct product(-1, 3, -1, 1, walls, unknown);
    PlannerNodeTestPeer::useMolaMap(*node, product.serve());
    PlannerNodeTestPeer::serveMap(*node, "component:test", 1);
    PlannerNodeTestPeer::acceptOdometryFacing(*node, .1, .1, 0, 1, .3);
    PlannerNodeTestPeer::addGlobalChainToFrontier(*node, {{1.1, .1}, {2.1, .1}});
    PlannerNodeTestPeer::acceptOdometryFacing(*node, 1.1, .1, M_PI, 2, .3);
    auto request = std::make_shared<Service::Request>();
    request->objective = Service::Request::RETURN_HOME;
    request->component_id = "component:test";
    request->map_epoch = 1;
    // Production RETURN_HOME: finite goal, tolerance zero. The 0.5 mm
    // correction is within the vertex-0 fallback's 1 mm tolerance, so the
    // final endpoint assertion also detects accidentally taking that branch.
    request->goal.position.x = .1005;
    request->goal.position.y = .1;
    request->goal.position.z = .3;
    request->goal.orientation.w = 1;
    auto response = std::make_shared<Service::Response>();
    PlannerNodeTestPeer::objective(*node, request, response);
    EXPECT_EQ(response->status == Service::Response::SUCCEEDED, evidence == 1)
        << response->reason;
    if (evidence == 1) {
      ASSERT_FALSE(response->path.empty());
      EXPECT_NEAR(response->path.back().position.x, .1005, 1e-6);
      EXPECT_NEAR(response->path.back().position.y, .1, 1e-6);
      EXPECT_NEAR(response->path.back().position.z, .3, 1e-6);
    }
  }
}

TEST_F(PlannerNodeTest, AerialReachabilityPrecedesOwnPreferenceGroundUnchanged) {
  for (const bool aerial : {false, true}) {
    auto node = makeNode(aerial ? "aerial_reachable_peer" : "ground_own_preference", "world",
        {rclcpp::Parameter("fleet.enabled", false),
         rclcpp::Parameter("neighbour_offsets", std::vector<double>{2,0,0,0}),
         rclcpp::Parameter("aerial_frontier_height_m", .4),
         rclcpp::Parameter("aerial_min_height_m", .3)});
    if (aerial) PlannerNodeTestPeer::setAerialRobot(*node);
    MolaFloorProduct product(-1, 4, -1, 1);
    PlannerNodeTestPeer::useMolaMap(*node, product.serve());
    PlannerNodeTestPeer::acceptOdometryFacing(*node, .1, .1, 0, 1, .4);
    const int reachable = PlannerNodeTestPeer::addGlobalVertex(*node, 1, 1.1, .1, .4, {0});
    if (aerial) {
      mgg_msgs::msg::Graph graph;
      graph.header.frame_id = "world";
      mgg_msgs::msg::Vertex pose;
      pose.id = 100; pose.robot_id = 2; pose.visited = true;
      pose.pose.position.x = .1; pose.pose.position.y = .1;
      pose.pose.orientation.w = 1;
      graph.vertices.push_back(pose);
      PlannerNodeTestPeer::receiveGraph(*node, graph);
    }
    mgg::FrontierCluster own, peer;
    own.id = 1; own.owner_robot_id = 1; own.representative_vertex_id = 999;
    peer.id = 2; peer.owner_robot_id = 2; peer.representative_vertex_id = reachable;
    peer.gain = 1e9;
    const auto candidates = PlannerNodeTestPeer::tourCandidates(*node, {own, peer});
    ASSERT_EQ(candidates.size(), 1u);
    EXPECT_EQ(candidates.front().id, aerial ? 2u : 1u);
  }
}

TEST_F(PlannerNodeTest, AerialFreshHoverCanDepartForTourAndGlobalRoute) {
  auto node = makeNode("aerial_hover_global");
  PlannerNodeTestPeer::setAerialRobot(*node);
  PlannerNodeTestPeer::setAerialBodySize(*node, {0.5, 0.5, 0.3});
  MolaFloorProduct product(-1, 4, -1, 1, {}, {{0, 0, 1}});
  PlannerNodeTestPeer::useMolaMap(*node, product.serve());
  // Observed roadmap anchor; the hover itself remains unobserved in its body.
  PlannerNodeTestPeer::acceptOdometryFacing(*node, 1.1, .1, 0, 1, .3);
  const int frontier = PlannerNodeTestPeer::addGlobalChainToFrontier(*node, {{2.1, .1}, {3.1, .1}});
  PlannerNodeTestPeer::acceptOdometryFacing(*node, .1, .1, 0, 2, .3);
  PlannerNodeTestPeer::markGlobalFrontier(*node, frontier);
  PlannerNodeTestPeer::setTour(*node, true, 0);
  PlannerNodeTestPeer::solveTourOnEveryChange(*node);
  EXPECT_NE(PlannerNodeTestPeer::refreshTour(*node), mgg::kNoCluster);
  std::string reason;
  EXPECT_TRUE(PlannerNodeTestPeer::runGlobalPlanner(*node, reason, frontier)) << reason;
}

TEST_F(PlannerNodeTest, IdenticalAerialPeerSnapshotsPreserveOwnEdgesAndSkipSweeps) {
  auto node = makeNode("aerial_merge_cache");
  PlannerNodeTestPeer::setAerialRobot(*node);
  MolaFloorProduct product(-1, 3, -1, 1);
  auto map = product.serve<MergeCountingMolaMap>();
  auto* counter = map.get();
  PlannerNodeTestPeer::useMolaMap(*node, std::move(map));
  const int root = PlannerNodeTestPeer::addGlobalVertex(*node, 1, 0, .1, .4, {});
  PlannerNodeTestPeer::addGlobalVertex(*node, 1, .5, .1, .4, {root});
  mgg::GraphExchange incoming;
  for (int i = 0; i < 2; ++i) {
    mgg::GraphExchangeVertex v;
    v.id = i; v.robot_id = 2; v.state = mgg::StateVec(.7 + .5*i, .1, .4, 0);
    incoming.vertices.push_back(v);
  }
  incoming.edges = {{0, 1, .5}};
  ASSERT_TRUE(PlannerNodeTestPeer::mergeRoadmap(*node, incoming).merged);
  PlannerNodeTestPeer::addCheckedOwnPeerEdge(*node, root, 1);
  const auto revision = PlannerNodeTestPeer::graphRevision(*node);
  const int sweeps = counter->merge_sweeps;
  for (int repeat = 0; repeat < 3; ++repeat) {
    EXPECT_TRUE(PlannerNodeTestPeer::mergeRoadmap(*node, incoming).merged);
    EXPECT_TRUE(PlannerNodeTestPeer::ownPeerEdgeExists(*node, root, 1));
    EXPECT_EQ(PlannerNodeTestPeer::graphRevision(*node), revision);
    EXPECT_EQ(counter->merge_sweeps, sweeps);
  }
  // A genuine snapshot change is processed, but still cannot cut own edges.
  incoming.vertices[1].visited = true;
  EXPECT_TRUE(PlannerNodeTestPeer::mergeRoadmap(*node, incoming).merged);
  EXPECT_GT(counter->merge_sweeps, sweeps);
  EXPECT_TRUE(PlannerNodeTestPeer::ownPeerEdgeExists(*node, root, 1));
  const auto refreshed_revision = PlannerNodeTestPeer::graphRevision(*node);
  const int refreshed_sweeps = counter->merge_sweeps;
  EXPECT_TRUE(PlannerNodeTestPeer::mergeRoadmap(*node, incoming).merged);
  EXPECT_EQ(PlannerNodeTestPeer::graphRevision(*node), refreshed_revision);
  EXPECT_EQ(counter->merge_sweeps, refreshed_sweeps);
  PlannerNodeTestPeer::advanceMapRevision(*node);
  EXPECT_TRUE(PlannerNodeTestPeer::mergeRoadmap(*node, incoming).merged);
  EXPECT_GT(counter->merge_sweeps, refreshed_sweeps);
  EXPECT_TRUE(PlannerNodeTestPeer::ownPeerEdgeExists(*node, root, 1));
}

TEST_F(PlannerNodeTest, AerialMergeKeepsSenderEdgesUnderNoGoMargins) {
  auto node = makeNode("aerial_static_merge");
  PlannerNodeTestPeer::setAerialRobot(*node);
  MolaFloorProduct product(-1, 3, -1, 1);
  auto map = product.serve();
  auto* provider = map.get();
  provider->setNoGoDiscs({{1.2, .1}}, .6);
  PlannerNodeTestPeer::useMolaMap(*node, std::move(map));
  const int root = PlannerNodeTestPeer::addGlobalVertex(*node, 1, 0, .1, .4, {});
  PlannerNodeTestPeer::addGlobalVertex(*node, 1, .5, .1, .4, {root});
  mgg::GraphExchange incoming;
  for (int i = 0; i < 2; ++i) {
    mgg::GraphExchangeVertex v;
    v.id = i; v.robot_id = 2; v.state = mgg::StateVec(.7 + .5*i, .1, .4, 0);
    incoming.vertices.push_back(v);
  }
  incoming.edges = {{0, 1, .5}};
  const bool merged = PlannerNodeTestPeer::mergeRoadmap(*node, incoming).merged;
  EXPECT_TRUE(merged);
  if (merged) EXPECT_TRUE(PlannerNodeTestPeer::peerEdgeExists(*node, 0, 1));
  // The margin still exists for the search/controller after static adoption.
  EXPECT_EQ(provider->getStrictPathStatus({.7, .1, .4}, {1.2, .1, .4}, {.2, .2, .15}),
            mgg::VoxelStatus::kOccupied);
}

TEST_F(PlannerNodeTest, MolaAerialMergeChecksBodyOffsetAndIncomingEdges) {
  for (bool offset : {false, true}) {
    SCOPED_TRACE(offset);
    auto node = makeNode("mola_aerial_merge");
    PlannerNodeTestPeer::setAerialRobot(*node, {0, offset ? 0.6 : 0, 0});
    MolaFloorProduct product(-1, 2, -1, 1, {{-1, 2, 0.6, 0.8}});
    PlannerNodeTestPeer::useMolaMap(*node, product.serve());
    const int root = PlannerNodeTestPeer::addGlobalVertex(*node, 1, 0, 0.1, 0.4, {});
    PlannerNodeTestPeer::addGlobalVertex(*node, 1, 0.5, 0.1, 0.4, {root});
    mgg::GraphExchange incoming;
    for (int i = 0; i < 3; ++i) {
      mgg::GraphExchangeVertex v;
      v.id = i; v.robot_id = 2;
      v.state = mgg::StateVec(i == 0 ? 0.7 : i == 1 ? 1.2 : 4.0, 0.1, 0.4, 0);
      incoming.vertices.push_back(v);
    }
    incoming.edges = {{0, 1, 0.5}, {1, 2, 2.8}};
    const auto result = PlannerNodeTestPeer::mergeRoadmap(*node, incoming);
    if (offset) {
      // Reference states miss the wall, but the actual offset body hits it.
      EXPECT_FALSE(result.merged);
    } else {
      ASSERT_TRUE(result.merged);
      EXPECT_TRUE(PlannerNodeTestPeer::peerEdgeExists(*node, 0, 1));
      EXPECT_FALSE(PlannerNodeTestPeer::peerEdgeExists(*node, 1, 2));
      // Re-read already adopted edges against a newly observed wall, too.
      MolaFloorProduct blocked(-1, 2, -1, 1, {{0.8, 1.0, -1, 1}});
      PlannerNodeTestPeer::useMolaMap(*node, blocked.serve());
      PlannerNodeTestPeer::mergeRoadmap(*node, incoming);
      EXPECT_FALSE(PlannerNodeTestPeer::peerEdgeExists(*node, 0, 1));
    }
  }
}

TEST_F(PlannerNodeTest, AerialShortcutCannotCrossToleratedUnknownVoxel) {
  auto node = makeNode("aerial_strict_shortcut");
  PlannerNodeTestPeer::setAerialRobot(*node);
  mgg_test::NativeSceneConfig config;
  config.resolution = 0.1;
  auto map = std::make_unique<mgg_test::PermissiveSceneMap>(config);
  // One unknown voxel in an otherwise observed room. The deliberately
  // permissive ordinary query must never substitute for strict certification.
  for (int x = -3; x <= 23; ++x)
    for (int y = -3; y <= 10; ++y)
      for (int z = 0; z <= 7; ++z) {
        if (x == 10 && y == 0 && z == 3) continue;
        map->augmentFreeBox({0.1 * x + 0.05, 0.1 * y + 0.05, 0.1 * z + 0.05},
                             {0.01, 0.01, 0.01});
      }
  auto* observed = map.get();
  const Eigen::Vector3d size(0.2, 0.2, 0.15);
  ASSERT_EQ(map->getPathStatus({0.05, 0.05, 0.35}, {2.05, 0.05, 0.35},
                                size, true), mgg::VoxelStatus::kFree);
  ASSERT_EQ(map->getStrictPathStatus({0.05, 0.05, 0.35}, {2.05, 0.05, 0.35},
                                      size), mgg::VoxelStatus::kUnknown);
  PlannerNodeTestPeer::useSceneMap(*node, std::move(map));
  std::vector<mgg::StateVec> path{{0.05, 0.05, 0.35, 0},
                                  {0.05, 0.65, 0.35, 0},
                                  {2.05, 0.65, 0.35, 0},
                                  {2.05, 0.05, 0.35, 0}};
  PlannerNodeTestPeer::shortcutAndResample(*node, path, {});
  ASSERT_GE(path.size(), 2u);
  for (std::size_t i = 1; i < path.size(); ++i) {
    EXPECT_EQ(observed->getStrictPathStatus(path[i - 1].head<3>(),
                                            path[i].head<3>(), size),
              mgg::VoxelStatus::kFree);
  }
}

TEST_F(PlannerNodeTest, AResampledRouteThatFailsTheTurnCheckIsSentUnshortcut) {
  auto node = makeNode("shortcut_revert");
  PlannerNodeTestPeer::observeFloor(*node, -1.5, 4.0, -1.5, 1.5);
  // A lattice staircase over open floor at driving height, which the
  // shortcut straightens.
  const std::vector<mgg::StateVec> lattice = {
      {0.0, 0.0, 0.30, 0.0}, {0.5, 0.0, 0.30, 0.0}, {1.0, 0.5, 0.30, 0.0},
      {1.5, 0.5, 0.30, 0.0}, {2.0, 1.0, 0.30, 0.0}};

  // With a check the route passes as it is resampled, it goes out
  // shortcut and resampled.
  std::vector<mgg::StateVec> kept = lattice;
  const mgg::PathOkFn anything = [](const mgg::PathType&) { return true; };
  EXPECT_EQ(PlannerNodeTestPeer::shortcutAndResample(*node, kept, anything),
            0);
  EXPECT_LT(PlannerNodeTestPeer::shortcutCorners(*node),
            static_cast<int>(lattice.size()));
  EXPECT_GT(kept.size(), lattice.size());

  // A check the lattice path and the shortcut pass but the resampled
  // route fails, as a turn check can once resampling moves where a turn's
  // measuring window ends (review r1): the lattice path goes out as it is.
  std::vector<mgg::StateVec> reverted = lattice;
  const std::size_t lattice_size = lattice.size();
  const mgg::PathOkFn coarse_only = [lattice_size](const mgg::PathType& p) {
    return p.size() <= lattice_size;
  };
  EXPECT_EQ(
      PlannerNodeTestPeer::shortcutAndResample(*node, reverted, coarse_only),
      1);
  EXPECT_EQ(PlannerNodeTestPeer::shortcutCorners(*node),
            static_cast<int>(lattice.size()));
  ASSERT_EQ(reverted.size(), lattice.size());
  for (std::size_t i = 0; i < lattice.size(); ++i) {
    EXPECT_TRUE(reverted[i].head<3>().isApprox(lattice[i].head<3>()))
        << "pose " << i;
  }
}

namespace {

/// The robot, 0.6 m long and 0.2 m wide, at the origin facing +x, at the
/// end of a dead-end corridor 0.5 m wide: walls at y = +-0.25 from x = -0.4
/// to 1.0, and a wall across the whole floor at x = 1.0. It is open behind.
/// The floor is mapped wide enough that no lattice viewpoint, facing +x as
/// the robot does, sees unknown space, and gain counts only unknown space:
/// the corridor is explored and no exploration path has gain. A global
/// frontier 2.5 m behind, facing away into the unmapped floor beyond
/// x = -3.5, is reached along the corridor's line. Returns its id.
std::shared_ptr<PlannerNode> exploredDeadEnd(const std::string& name,
                                             int& frontier) {
  auto node = makeNode(name);
  PlannerNodeTestPeer::setRobotFootprint(*node, 0.6, 0.2);
  PlannerNodeTestPeer::gainFromUnknownVoxelsOnly(*node);
  // At voxel centres, as boxedIn along y: a row of floor left unseen is
  // unknown ground, and a viewpoint that sees it has gain.
  // Keep the lattice inside the explored corridor. Oriented edges can
  // otherwise reach off-axis viewpoints outside this fixture's mapped view.
  PlannerNodeTestPeer::setLattice(*node, {-1.0, 0.0}, {0.5, 0.0});
  PlannerNodeTestPeer::observeFloor(*node, -3.55, 1.05, -2.55, 2.55);
  PlannerNodeTestPeer::observeWall(*node, -0.4, 1.0, 0.25);
  PlannerNodeTestPeer::observeWall(*node, -0.4, 1.0, -0.25);
  PlannerNodeTestPeer::observeWallAlongY(*node, -2.5, 2.5, 1.0);
  PlannerNodeTestPeer::acceptOdometry(*node, 0.0, 0.0, 1.0);
  frontier = PlannerNodeTestPeer::addGlobalChainToFrontier(
      *node, {{-0.5, 0.0}, {-1.0, 0.0}, {-1.5, 0.0}, {-2.0, 0.0}, {-2.5, 0.0}},
      M_PI);
  return node;
}

}  // namespace

/// A keyframe trajectory held in memory; `trajectory` may change between
/// reads.
struct TrajectoryInMemory : public KeyframeTrajectorySource {
  bool read(KeyframeTrajectory& out, std::string&) override {
    ++reads;
    out = trajectory;
    return true;
  }
  KeyframeTrajectory trajectory;
  int reads = 0;
};

/// Keyframes about every 0.25 m along `corners`, home first, on map
/// "component:test" epoch 0.
KeyframeTrajectory keyframesAlong(const std::vector<Eigen::Vector2d>& corners,
                                  std::uint64_t revision = 1) {
  KeyframeTrajectory trajectory;
  trajectory.component_id = "component:test";
  trajectory.revision = revision;
  const auto add = [&trajectory](const Eigen::Vector2d& p) {
    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
    pose.translation() = Eigen::Vector3d(p.x(), p.y(), 0.075);
    trajectory.poses.push_back(pose);
  };
  add(corners.front());
  for (std::size_t i = 1; i < corners.size(); ++i) {
    const Eigen::Vector2d leg = corners[i] - corners[i - 1];
    const int steps = std::max(1, static_cast<int>(std::round(leg.norm() / 0.25)));
    for (int k = 1; k <= steps; ++k) add(corners[i - 1] + leg * k / steps);
  }
  return trajectory;
}

KeyframeTrajectory keyframesAlongX(double x0, double x1,
                                   std::uint64_t revision = 1) {
  return keyframesAlong({{x0, 0.0}, {x1, 0.0}}, revision);
}

std::shared_ptr<mgg_msgs::srv::PlanObjective::Response> returnHome(
    PlannerNode& node, double x, double y) {
  auto request = std::make_shared<mgg_msgs::srv::PlanObjective::Request>();
  request->objective = mgg_msgs::srv::PlanObjective::Request::RETURN_HOME;
  request->goal.position.x = x;
  request->goal.position.y = y;
  request->goal.position.z = 0.075;
  request->goal.orientation.w = 1.0;
  auto response = std::make_shared<mgg_msgs::srv::PlanObjective::Response>();
  PlannerNodeTestPeer::objective(node, request, response);
  return response;
}

TEST_F(PlannerNodeTest, KeyframesItCannotReadAreAnErrorAndLeaveNoStandingStart) {
  // Runs 9 and 10: the planner looked for its keyframes where the bridge
  // never writes them. Every robot stood blind at its start without a
  // standing start and was boxed in, and the only trace was a warning every
  // 30 s that the global graph was not rebuilt. An unreadable keyframe
  // source is an ERROR, logged at once and then at most once a minute.
  const std::filesystem::path peer =
      std::filesystem::temp_directory_path() / "mgg_keyframes_unreadable";
  std::filesystem::remove_all(peer);
  std::filesystem::create_directories(peer);
  const std::string file = (peer / "graph_solution.json").string();
  auto node = makeNode("keyframes_unreadable");
  PlannerNodeTestPeer::observeRaisedRing(*node, 0.6, 3.5, 0.0);
  PlannerNodeTestPeer::setHangingRootReach(*node, 1.2);
  PlannerNodeTestPeer::serveMap(*node, "component:test", 0);
  PlannerNodeTestPeer::setKeyframeSource(
      *node, std::make_unique<GraphSolutionFile>(file, "robot_1", 1 << 20));
  PlannerNodeTestPeer::acceptOdometry(*node, 0.0, 0.0, 1.0);

  PlannerNodeTestPeer::buildLocalGraph(*node);
  EXPECT_FALSE(PlannerNodeTestPeer::standingStart(*node).has_value());
  EXPECT_EQ(PlannerNodeTestPeer::keyframeReadErrorsLogged(*node), 1);
  PlannerNodeTestPeer::buildLocalGraph(*node);
  EXPECT_EQ(PlannerNodeTestPeer::keyframeReadErrorsLogged(*node), 1);

  // Once the bridge writes it, the robot stands at its start.
  std::ofstream(file)
      << R"({"schema": "swarmdeck.pose-snapshot.v1", "solution": {
        "revision": {"component_id": "component:test", "epoch": 0,
                     "revision": 1},
        "poses": [{"keyframe_id": {"robot_id": "robot_1",
                                   "session_id": "s", "seq": 0},
                   "T_component_keyframe": [[1, 0, 0, 0], [0, 1, 0, 0],
                                            [0, 0, 1, 0.075],
                                            [0, 0, 0, 1]]}]}})";
  PlannerNodeTestPeer::buildLocalGraph(*node);
  EXPECT_TRUE(PlannerNodeTestPeer::standingStart(*node).has_value());
  EXPECT_EQ(PlannerNodeTestPeer::keyframeReadErrorsLogged(*node), 1);
  std::filesystem::remove_all(peer);
}

TEST_F(PlannerNodeTest, APlannerRestartedBesideAnUnobservedDropIsNotAtItsStart) {
  // Review r0, I-1: a planner restarted mid-run takes its first odometry
  // wherever the robot then is, here 0.3 m from a drop whose bottom it
  // never saw (robot_0's run-5 ledge). The edge 0.2 m on to the ledge ends
  // on the floor, with the drop under the leading half of the 0.6 m body.
  // Without keyframes that show the robot never left its start (the
  // rebuild turned off, so no trajectory source; or a trajectory that left
  // home), no disk counts as observed ground, and the edge stays
  // unobserved. Only keyframes all at the robot's start exempt it.
  const auto scene = [](const std::string& name,
                        std::vector<rclcpp::Parameter> extra = {}) {
    auto node = makeNode(name, "world", std::move(extra));
    PlannerNodeTestPeer::setRobotFootprint(*node, 0.6, 0.2);
    PlannerNodeTestPeer::observeFloor(*node, -2.0, 0.3, -1.0, 1.0);
    // The drop: open space down to 0.5 m below the floor, nothing seen
    // under it.
    PlannerNodeTestPeer::observeFreeBox(*node, Eigen::Vector3d(1.0, 0.0, 0.1),
                                        Eigen::Vector3d(1.4, 2.0, 1.2));
    PlannerNodeTestPeer::setHangingRootReach(*node, 2.0);
    return node;
  };
  const auto onto_the_drop = [](PlannerNode& node) {
    return PlannerNodeTestPeer::edgeStatus(
        node, PlannerNodeTestPeer::drivingState(node, 0.0, 0.0, 0.0).head<3>(),
        PlannerNodeTestPeer::drivingState(node, 0.2, 0.0, 0.0).head<3>());
  };
  const auto with_keyframes = [](PlannerNode& node,
                                 const KeyframeTrajectory& keyframes) {
    PlannerNodeTestPeer::serveMap(node, "component:test", 0);
    auto source = std::make_unique<TrajectoryInMemory>();
    source->trajectory = keyframes;
    PlannerNodeTestPeer::setKeyframeSource(node, std::move(source));
  };

  auto no_rebuild = scene("restart_no_rebuild",
                          {rclcpp::Parameter("roadmap_rebuild.enable", false)});
  PlannerNodeTestPeer::acceptOdometry(*no_rebuild, 0.0, 0.0, 1.0);
  EXPECT_FALSE(PlannerNodeTestPeer::standingStart(*no_rebuild).has_value());
  EXPECT_EQ(onto_the_drop(*no_rebuild),
            mgg::ProjectedEdgeStatus::kGroundUnobserved);

  // Keyframes from home 1.5 m back to here: the robot left its start.
  auto left_home = scene("restart_left_home");
  with_keyframes(*left_home, keyframesAlong({{-1.5, 0.0}, {0.0, 0.0}}));
  PlannerNodeTestPeer::acceptOdometry(*left_home, 0.0, 0.0, 1.0);
  EXPECT_FALSE(PlannerNodeTestPeer::standingStart(*left_home).has_value());
  EXPECT_EQ(onto_the_drop(*left_home),
            mgg::ProjectedEdgeStatus::kGroundUnobserved);

  // Every keyframe here: the robot never left its start, and its disk
  // counts as observed ground.
  auto at_start = scene("restart_at_start");
  with_keyframes(*at_start, keyframesAlong({{0.0, 0.0}}));
  PlannerNodeTestPeer::acceptOdometry(*at_start, 0.0, 0.0, 1.0);
  ASSERT_TRUE(PlannerNodeTestPeer::standingStart(*at_start).has_value());
  EXPECT_NE(onto_the_drop(*at_start),
            mgg::ProjectedEdgeStatus::kGroundUnobserved);
  // Crept 0.3 m on, it still stands at its start; the disk stays where it
  // stood (review r0, M-3).
  PlannerNodeTestPeer::acceptOdometry(*at_start, -0.3, 0.0, 2.0);
  const auto crept = PlannerNodeTestPeer::standingStart(*at_start);
  ASSERT_TRUE(crept.has_value());
  EXPECT_LT(crept->center.norm(), 1e-9) << crept->center.transpose();
}

TEST_F(PlannerNodeTest, AGraphHoldingOnlyItsSeedIsRebuiltFromTheKeyframes) {
  // Run 5: the planner restarted 4 m from home and seeded its graph where
  // the robot stood, and Return Home had nothing to route over. With the
  // robot's keyframes the graph is rebuilt at once: vertex 0 is the home
  // keyframe, and the track leads back to it.
  auto node = makeNode("rebuild_seed_only");
  PlannerNodeTestPeer::observeFloor(*node, -1.5, 6.0, -1.5, 1.5);
  PlannerNodeTestPeer::serveMap(*node, "component:test", 0);
  auto source = std::make_unique<TrajectoryInMemory>();
  source->trajectory = keyframesAlongX(0.0, 4.0);
  PlannerNodeTestPeer::setKeyframeSource(*node, std::move(source));

  PlannerNodeTestPeer::acceptOdometry(*node, 4.0, 0.0, 1.0);
  EXPECT_EQ(PlannerNodeTestPeer::roadmapRebuilds(*node), 1);
  const mgg::StateVec home = PlannerNodeTestPeer::globalVertexState(*node, 0);
  EXPECT_NEAR(home.x(), 0.0, 1e-9);
  EXPECT_NEAR(home.y(), 0.0, 1e-9);
  EXPECT_GT(PlannerNodeTestPeer::globalVertices(*node), 4);

  const auto response = returnHome(*node, 0.0, 0.0);
  ASSERT_EQ(response->status,
            mgg_msgs::srv::PlanObjective::Response::SUCCEEDED)
      << response->reason;
  EXPECT_NEAR(response->path.front().position.x, 4.0, 0.30);
  EXPECT_NEAR(response->path.back().position.x, 0.0, 1e-3);
  EXPECT_NEAR(response->path.back().position.y, 0.0, 1e-3);
}

TEST_F(PlannerNodeTest, KeyframesOfAnotherMapDoNotReplaceTheGraph) {
  auto node = makeNode("rebuild_other_map");
  PlannerNodeTestPeer::observeFloor(*node, -1.5, 6.0, -1.5, 1.5);
  PlannerNodeTestPeer::serveMap(*node, "component:other", 0);
  auto source = std::make_unique<TrajectoryInMemory>();
  source->trajectory = keyframesAlongX(0.0, 4.0);
  PlannerNodeTestPeer::setKeyframeSource(*node, std::move(source));
  PlannerNodeTestPeer::acceptOdometry(*node, 4.0, 0.0, 1.0);
  EXPECT_EQ(PlannerNodeTestPeer::roadmapRebuilds(*node), 0);
  EXPECT_EQ(PlannerNodeTestPeer::globalVertices(*node), 1);
  EXPECT_NEAR(PlannerNodeTestPeer::globalVertexState(*node, 0).x(), 4.0,
              1e-9);
}

TEST_F(PlannerNodeTest, APoseTheGraphCannotReachRebuildsItAndRoutesHome) {
  // The robot was driven round a wall, 3.5 m off its graph, with no
  // exploration path to grow it (run 5, robot_1 and robot_3 after the
  // restart): its pose links nowhere. The Return Home request rebuilds the
  // graph from its keyframes and routes back round the wall.
  auto node = makeNode("rebuild_unlinkable");
  PlannerNodeTestPeer::observeFloor(*node, -1.5, 6.0, -1.5, 1.5);
  PlannerNodeTestPeer::observeWallAlongY(*node, -1.5, 0.6, 1.35);
  PlannerNodeTestPeer::acceptOdometry(*node, 0.0, 0.0, 1.0);
  PlannerNodeTestPeer::addGlobalChainToFrontier(*node, {{0.5, 0.0}, {1.0, 0.0}});
  PlannerNodeTestPeer::acceptOdometry(*node, 4.5, 0.0, 2.0);
  PlannerNodeTestPeer::serveMap(*node, "component:test", 0);
  auto source = std::make_unique<TrajectoryInMemory>();
  source->trajectory = keyframesAlong(
      {{0.0, 0.0}, {0.8, 0.0}, {0.8, 1.1}, {2.0, 1.1}, {4.5, 0.0}});
  PlannerNodeTestPeer::setKeyframeSource(*node, std::move(source));
  // More than a seed: no rebuild on odometry.
  PlannerNodeTestPeer::acceptOdometry(*node, 4.5, 0.0, 3.0);
  ASSERT_EQ(PlannerNodeTestPeer::roadmapRebuilds(*node), 0);

  const auto response = returnHome(*node, 0.0, 0.0);
  ASSERT_EQ(response->status,
            mgg_msgs::srv::PlanObjective::Response::SUCCEEDED)
      << response->reason;
  EXPECT_EQ(PlannerNodeTestPeer::roadmapRebuilds(*node), 1);
  EXPECT_NEAR(response->path.back().position.x, 0.0, 1e-3);
}

/// The robot 3.5 m off its graph behind a wall (as in
/// APoseTheGraphCannotReachRebuildsItAndRoutesHome), its keyframes
/// running from home along `corners`.
std::shared_ptr<PlannerNode> robotBehindAWall(
    const std::string& name, const std::vector<Eigen::Vector2d>& corners,
    const std::vector<Eigen::Vector2d>& chain = {{0.5, 0.0}, {1.0, 0.0}}) {
  auto node = makeNode(name);
  PlannerNodeTestPeer::observeFloor(*node, -1.5, 6.0, -1.5, 1.5);
  PlannerNodeTestPeer::observeWallAlongY(*node, -1.5, 0.6, 1.35);
  PlannerNodeTestPeer::acceptOdometry(*node, 0.0, 0.0, 1.0);
  PlannerNodeTestPeer::addGlobalChainToFrontier(*node, chain);
  PlannerNodeTestPeer::acceptOdometry(*node, 4.5, 0.0, 2.0);
  PlannerNodeTestPeer::serveMap(*node, "component:test", 0);
  auto source = std::make_unique<TrajectoryInMemory>();
  source->trajectory = keyframesAlong(corners);
  PlannerNodeTestPeer::setKeyframeSource(*node, std::move(source));
  return node;
}

const std::vector<Eigen::Vector2d> kRoundTheWall{
    {0.0, 0.0}, {0.8, 0.0}, {0.8, 1.1}, {2.0, 1.1}, {4.5, 0.0}};

TEST_F(PlannerNodeTest, ARobotBesideAGraphThatReachesItKeepsTheGraph) {
  // Review r0, I-1a: the robot stands 0.5 m from its graph with a wall
  // between (as a robot wedged against a wall beside its roadmap). Its
  // pose does not link, but the graph reaches there: no rebuild, and the
  // graph stays as it is.
  auto node = makeNode("rebuild_not_beside_graph");
  PlannerNodeTestPeer::observeFloor(*node, -1.5, 6.0, -1.5, 1.5);
  PlannerNodeTestPeer::observeWall(*node, -1.5, 6.0, 0.25);
  PlannerNodeTestPeer::acceptOdometry(*node, 0.0, 0.0, 1.0);
  PlannerNodeTestPeer::addGlobalChainToFrontier(
      *node, {{0.5, 0.0}, {1.0, 0.0}, {1.5, 0.0}});
  PlannerNodeTestPeer::acceptOdometry(*node, 1.0, 0.5, 2.0);
  const int vertices = PlannerNodeTestPeer::globalVertices(*node);
  PlannerNodeTestPeer::serveMap(*node, "component:test", 0);
  auto source = std::make_unique<TrajectoryInMemory>();
  source->trajectory = keyframesAlong({{0.0, 0.5}, {1.0, 0.5}});
  PlannerNodeTestPeer::setKeyframeSource(*node, std::move(source));

  const auto response = returnHome(*node, 0.0, 0.0);
  EXPECT_NE(response->status,
            mgg_msgs::srv::PlanObjective::Response::SUCCEEDED);
  EXPECT_EQ(PlannerNodeTestPeer::roadmapRebuilds(*node), 0);
  EXPECT_EQ(PlannerNodeTestPeer::globalVertices(*node), vertices);
}

TEST_F(PlannerNodeTest, ARebuiltGraphThatDoesNotLinkThePoseIsNotSwappedIn) {
  // Review r0, I-1c: the keyframes stop short of where the robot is: the
  // rebuilt graph would not link it either, so the old graph is kept.
  auto node = robotBehindAWall("rebuild_not_linking",
                               {{0.0, 0.0}, {0.8, 0.0}});
  const int vertices = PlannerNodeTestPeer::globalVertices(*node);
  const auto response = returnHome(*node, 0.0, 0.0);
  EXPECT_NE(response->status,
            mgg_msgs::srv::PlanObjective::Response::SUCCEEDED);
  EXPECT_EQ(PlannerNodeTestPeer::roadmapRebuilds(*node), 0);
  EXPECT_EQ(PlannerNodeTestPeer::globalVertices(*node), vertices);
}

TEST_F(PlannerNodeTest, ReturnHomeWithNoGoalRoutesToTheRebuiltHome) {
  // Review r0, M-3: the planner restarted away from home and seeded its
  // graph at (0.5, -1); Return Home with no finite goal routes to vertex 0.
  // The request rebuilds the graph, whose vertex 0 is the home keyframe
  // at (0, 0): the route goes there, not to the old seed.
  auto node = makeNode("rebuild_home_fallback");
  PlannerNodeTestPeer::observeFloor(*node, -1.5, 6.0, -1.5, 1.5);
  PlannerNodeTestPeer::observeWallAlongY(*node, -1.5, 0.6, 1.35);
  PlannerNodeTestPeer::acceptOdometry(*node, 0.5, -1.0, 1.0);
  PlannerNodeTestPeer::addGlobalChainToFrontier(*node, {{0.5, -0.5}});
  PlannerNodeTestPeer::acceptOdometry(*node, 4.5, 0.0, 2.0);
  PlannerNodeTestPeer::serveMap(*node, "component:test", 0);
  auto source = std::make_unique<TrajectoryInMemory>();
  source->trajectory = keyframesAlong(kRoundTheWall);
  PlannerNodeTestPeer::setKeyframeSource(*node, std::move(source));

  const auto response = returnHome(*node, std::nan(""), std::nan(""));
  ASSERT_EQ(response->status,
            mgg_msgs::srv::PlanObjective::Response::SUCCEEDED)
      << response->reason;
  EXPECT_EQ(PlannerNodeTestPeer::roadmapRebuilds(*node), 1);
  EXPECT_NEAR(response->path.back().position.x, 0.0, 1e-3);
  EXPECT_NEAR(response->path.back().position.y, 0.0, 1e-3);
}

TEST_F(PlannerNodeTest, RebuildsAreRateLimitedAndSkipUnchangedKeyframes) {
  auto node = makeNode("rebuild_rate_limit");
  PlannerNodeTestPeer::observeFloor(*node, -1.5, 6.0, -1.5, 1.5);
  PlannerNodeTestPeer::acceptOdometry(*node, 0.0, 0.0, 1.0);
  PlannerNodeTestPeer::serveMap(*node, "component:test", 0);
  auto source = std::make_unique<TrajectoryInMemory>();
  source->trajectory = keyframesAlongX(0.0, 4.0);
  TrajectoryInMemory* keyframes = source.get();
  PlannerNodeTestPeer::setKeyframeSource(*node, std::move(source));

  EXPECT_TRUE(PlannerNodeTestPeer::rebuildRoadmap(*node));
  // Within the interval: not even read.
  EXPECT_FALSE(PlannerNodeTestPeer::rebuildRoadmap(*node));
  EXPECT_EQ(keyframes->reads, 1);
  PlannerNodeTestPeer::setRoadmapRebuildInterval(*node, 0.0);
  // The same keyframes on the same map: the same graph.
  EXPECT_FALSE(PlannerNodeTestPeer::rebuildRoadmap(*node));
  keyframes->trajectory = keyframesAlongX(0.0, 5.0, 2);
  EXPECT_TRUE(PlannerNodeTestPeer::rebuildRoadmap(*node));
  EXPECT_EQ(PlannerNodeTestPeer::roadmapRebuilds(*node), 2);
}

TEST_F(PlannerNodeTest, EachRebuildTriggerHasItsOwnRateLimit) {
  // Review r0, M-7: a seed-only attempt does not hold back a rebuild for a
  // pose that cannot be linked within its interval.
  auto node = makeNode("rebuild_trigger_slots");
  PlannerNodeTestPeer::observeFloor(*node, -1.5, 6.0, -1.5, 1.5);
  PlannerNodeTestPeer::acceptOdometry(*node, 0.0, 0.0, 1.0);
  PlannerNodeTestPeer::serveMap(*node, "component:test", 0);
  auto source = std::make_unique<TrajectoryInMemory>();
  source->trajectory = keyframesAlongX(0.0, 4.0);
  PlannerNodeTestPeer::setKeyframeSource(*node, std::move(source));
  EXPECT_TRUE(PlannerNodeTestPeer::rebuildRoadmap(*node));
  EXPECT_FALSE(PlannerNodeTestPeer::rebuildRoadmap(*node));
  EXPECT_TRUE(PlannerNodeTestPeer::rebuildRoadmap(
      *node, PlannerNode::RoadmapRebuildTrigger::kPoseUnlinkable));
  EXPECT_FALSE(PlannerNodeTestPeer::rebuildRoadmap(
      *node, PlannerNode::RoadmapRebuildTrigger::kPoseUnlinkable));
  EXPECT_EQ(PlannerNodeTestPeer::roadmapRebuilds(*node), 2);
}

TEST_F(PlannerNodeTest, AQuarantinedRoadmapSurvivesARebuildAndReturnsWithItsTransform) {
  // Review r0, I-7: a roadmap rebuild replaced the global graph and with it
  // the quarantine, so neither the completion guard nor the re-admission on
  // the transform's return knew of the neighbour any more. Robot 2's
  // transform expires while it is out of range; the graph is rebuilt from
  // the keyframes; exploration may not be complete until the transform
  // returns, which merges the cached roadmap into the rebuilt graph.
  TwoPlanners fleet("rebuild_quarantine", /*transform_ttl_s=*/1.0);
  fleet.share();
  ASSERT_GT(PlannerNodeTestPeer::neighbourEdges(*fleet.a, 2), 0u);
  PlannerNodeTestPeer::setCommunicationRange(*fleet.a, 1.0);
  std::this_thread::sleep_for(std::chrono::milliseconds(1200));
  PlannerNodeTestPeer::withdrawUnplacedNeighbours(*fleet.a);
  ASSERT_TRUE(PlannerNodeTestPeer::isQuarantined(*fleet.a, 2));

  PlannerNodeTestPeer::serveMap(*fleet.a, "component:test", 0);
  auto source = std::make_unique<TrajectoryInMemory>();
  source->trajectory = keyframesAlongX(0.0, 4.0);
  PlannerNodeTestPeer::setKeyframeSource(*fleet.a, std::move(source));
  ASSERT_TRUE(PlannerNodeTestPeer::rebuildRoadmap(
      *fleet.a, PlannerNode::RoadmapRebuildTrigger::kPoseUnlinkable));
  EXPECT_EQ(PlannerNodeTestPeer::neighbourEdges(*fleet.a, 2), 0u);
  EXPECT_FALSE(PlannerNodeTestPeer::completionWithheld(*fleet.a).empty());

  // Its next roadmap is out of range; its transform returns.
  PlannerNodeTestPeer::receiveGraph(*fleet.a,
                                    PlannerNodeTestPeer::ownGraph(*fleet.b));
  EXPECT_FALSE(PlannerNodeTestPeer::completionWithheld(*fleet.a).empty());
  PlannerNodeTestPeer::receiveTransform(*fleet.a, "robot_0/odom",
                                        "robot_1/odom", 5.0, 0.0);
  EXPECT_GT(PlannerNodeTestPeer::neighbourEdges(*fleet.a, 2), 0u);
  EXPECT_TRUE(PlannerNodeTestPeer::completionWithheld(*fleet.a).empty())
      << PlannerNodeTestPeer::completionWithheld(*fleet.a);
}

TEST_F(PlannerNodeTest, AnEdgeAloneThatConnectsAClusterReachesTheTour) {
  // Review r0, I-4: the frontier at (6, 0) is cut off from the robot by a
  // missing edge between (4, 0) and (5, 0), so the tour has no reachable
  // cluster. Adding that edge, with no new vertex, makes the cluster
  // reachable; the tour's cached distances must not hide it.
  auto node = makeNode("tour_edge_only");
  PlannerNodeTestPeer::observeFloor(*node, -1.5, 7.0, -1.5, 1.5);
  PlannerNodeTestPeer::acceptOdometry(*node, 0.0, 0.0, 1.0);
  PlannerNodeTestPeer::addGlobalChainToFrontier(
      *node, {{1.0, 0.0}, {2.0, 0.0}, {3.0, 0.0}, {4.0, 0.0}, {5.0, 0.0},
              {6.0, 0.0}});
  const int a = PlannerNodeTestPeer::globalVertexAt(*node, 4.0, 0.0);
  const int b = PlannerNodeTestPeer::globalVertexAt(*node, 5.0, 0.0);
  ASSERT_GE(a, 0);
  ASSERT_GE(b, 0);
  PlannerNodeTestPeer::removeGlobalEdge(*node, a, b);
  PlannerNodeTestPeer::setTour(*node, true, 0.0);
  PlannerNodeTestPeer::solveTourOnEveryChange(*node);

  EXPECT_EQ(PlannerNodeTestPeer::refreshTour(*node), mgg::kNoCluster);
  PlannerNodeTestPeer::addGlobalEdgeOnly(*node, a, b);
  EXPECT_NE(PlannerNodeTestPeer::refreshTour(*node), mgg::kNoCluster);
}

TEST_F(PlannerNodeTest, APeersBidJoinsTheGroupOnlyWithATransformToIt) {
  TwoPlanners fleet("fleet_transform");
  const mgg_msgs::msg::TourBid bid = PlannerNodeTestPeer::ownTourBidMsg(*fleet.b);
  // No shared frame yet: robot 1 tours alone (tour-exploration design §4).
  PlannerNodeTestPeer::receiveTourBid(*fleet.a, bid);
  EXPECT_EQ(PlannerNodeTestPeer::fleetGroup(*fleet.a), std::vector<int>{1});
  // A transform appears: robot 2 joins robot 1's group.
  PlannerNodeTestPeer::receiveTransform(*fleet.a, "robot_0/odom",
                                        "robot_1/odom", 5.0, 0.0);
  PlannerNodeTestPeer::receiveTourBid(*fleet.a, bid);
  EXPECT_EQ(PlannerNodeTestPeer::fleetGroup(*fleet.a),
            (std::vector<int>{1, 2}));
}

TEST_F(PlannerNodeTest, TheDroneLeavesAndRejoinsTheFleetOnRequest) {
  auto node = makeNode("leave_fleet");
  auto response = PlannerNodeTestPeer::leaveFleet(*node, true);
  ASSERT_TRUE(response->success) << response->message;
  EXPECT_TRUE(PlannerNodeTestPeer::fleetLeaving(*node));
  const auto leaving = PlannerNodeTestPeer::fleetStep(*node, 1.0);
  ASSERT_TRUE(leaving.bid);
  EXPECT_TRUE(leaving.bid->leaving);
  response = PlannerNodeTestPeer::leaveFleet(*node, false);
  ASSERT_TRUE(response->success) << response->message;
  EXPECT_FALSE(PlannerNodeTestPeer::fleetLeaving(*node));
  const auto rejoined = PlannerNodeTestPeer::fleetStep(*node, 1.1);
  ASSERT_TRUE(rejoined.bid);
  EXPECT_FALSE(rejoined.bid->leaving);
}

TEST_F(PlannerNodeTest, ALeavingBidReleasesClaimsOnlyWithinRadioRange) {
  for (const bool initially_in_range : {true, false}) {
    SCOPED_TRACE(initially_in_range);
    TwoPlanners fleet("fleet_leave_range");
    PlannerNodeTestPeer::receiveTransform(*fleet.a, "robot_0/odom",
                                          "robot_1/odom", 5.0, 0.0);
    PlannerNodeTestPeer::setCommunicationRange(*fleet.a, 10.0);
    mgg::TourBidData bid;
    bid.robot_id = 2;
    bid.seq = 1;
    bid.stamp_s = fleet.a->now().seconds();
    bid.speed_mps = 1.0;
    bid.pose = mgg::StateVec(4, 0, 0, 0);  // transformed x = 9, within range
    bid.clusters = {{77, 2, Eigen::Vector3d(5, 0, 0), 1000.0}};
    bid.costs_from_pose = {1.0};
    bid.costs_between = {0.0};
    bid.bundle = {77};
    PlannerNodeTestPeer::receiveTourBid(*fleet.a,
                                        toTourBidMsg(bid, "robot_1/odom"));
    ASSERT_EQ(PlannerNodeTestPeer::fleetExclusions(*fleet.a).size(), 1u);
    ASSERT_EQ(PlannerNodeTestPeer::fleetGroup(*fleet.a),
              (std::vector<int>{1, 2}));

    mgg::TourBidData leaving;
    leaving.robot_id = 2;
    leaving.seq = 2;
    leaving.stamp_s = bid.stamp_s;
    leaving.leaving = true;
    leaving.pose = mgg::StateVec(initially_in_range ? 4 : 6, 0, 0, 0);
    PlannerNodeTestPeer::receiveTourBid(*fleet.a,
        toTourBidMsg(leaving, "robot_1/odom"));
    if (!initially_in_range) {
      EXPECT_EQ(PlannerNodeTestPeer::fleetExclusions(*fleet.a).size(), 1u);
      EXPECT_EQ(PlannerNodeTestPeer::fleetGroup(*fleet.a),
                (std::vector<int>{1, 2}));
      // A periodic exit is heard after returning into range.
      leaving.seq = 3;
      leaving.pose[0] = 4;
      PlannerNodeTestPeer::receiveTourBid(*fleet.a,
          toTourBidMsg(leaving, "robot_1/odom"));
    }
    EXPECT_TRUE(PlannerNodeTestPeer::fleetExclusions(*fleet.a).empty());
    EXPECT_EQ(PlannerNodeTestPeer::fleetGroup(*fleet.a), std::vector<int>{1});
  }
}

TEST_F(PlannerNodeTest, AMalformedBidIsIgnored) {
  // Review Focus 1: one cost more than the bid has clusters.
  TwoPlanners fleet("fleet_malformed");
  PlannerNodeTestPeer::receiveTransform(*fleet.a, "robot_0/odom",
                                        "robot_1/odom", 5.0, 0.0);
  mgg_msgs::msg::TourBid bid = PlannerNodeTestPeer::ownTourBidMsg(*fleet.b);
  bid.costs_from_pose.push_back(1.0);
  PlannerNodeTestPeer::receiveTourBid(*fleet.a, bid);
  EXPECT_EQ(PlannerNodeTestPeer::fleetGroup(*fleet.a), std::vector<int>{1});
}

TEST_F(PlannerNodeTest, OnlyTheAuctioneerReleasesClaims) {
  TwoPlanners fleet("fleet_release");
  PlannerNodeTestPeer::receiveTransform(*fleet.a, "robot_0/odom",
                                        "robot_1/odom", 5.0, 0.0);
  PlannerNodeTestPeer::receiveTourBid(
      *fleet.a, PlannerNodeTestPeer::ownTourBidMsg(*fleet.b));
  PlannerNodeTestPeer::receiveTransform(*fleet.b, "robot_1/odom",
                                        "robot_0/odom", -5.0, 0.0);
  PlannerNodeTestPeer::receiveTourBid(
      *fleet.b, PlannerNodeTestPeer::ownTourBidMsg(*fleet.a));
  PlannerNodeTestPeer::hearPeer(*fleet.a, 3);
  EXPECT_TRUE(PlannerNodeTestPeer::releaseClaims(*fleet.a, 3)->success);
  const auto refused = PlannerNodeTestPeer::releaseClaims(*fleet.b, 3);
  EXPECT_FALSE(refused->success);
  EXPECT_NE(refused->message.find("robot 1"), std::string::npos)
      << refused->message;
}

TEST_F(PlannerNodeTest, TheAuctioneerCallsAndAwardsOnItsFleetTimer) {
  TwoPlanners fleet("fleet_award");
  PlannerNodeTestPeer::receiveTransform(*fleet.a, "robot_0/odom",
                                        "robot_1/odom", 5.0, 0.0);
  PlannerNodeTestPeer::receiveTourBid(
      *fleet.a, PlannerNodeTestPeer::ownTourBidMsg(*fleet.b));
  const double t0 = fleet.a->now().seconds();
  PlannerNodeTestPeer::fleetTick(*fleet.a, t0);
  EXPECT_FALSE(PlannerNodeTestPeer::fleetHasAward(*fleet.a));  // call out
  PlannerNodeTestPeer::fleetTick(*fleet.a, t0 + 1.1);  // past the deadline
  EXPECT_TRUE(PlannerNodeTestPeer::fleetHasAward(*fleet.a));
}

TEST_F(PlannerNodeTest, InAPersistentChainOthersClaimsOverrideOurAwardedTour) {
  // 1 <-> 2 <-> 3: robot 1 cannot hear robot 3's overlapping claim.
  // Robot 2 can, and must respect it even when robot 1 awards it that area.
  const auto robot = [](int id) {
    auto node = makeNode("chain_" + std::to_string(id),
                         "chain_" + std::to_string(id) + "/odom",
                         {rclcpp::Parameter("PlanningParams.robot_id", id),
                          rclcpp::Parameter("neighbour_pose_source", "topic")});
    PlannerNodeTestPeer::observeFloor(*node, -1.5, 6.0, -1.5, 1.5);
    PlannerNodeTestPeer::acceptOdometry(*node, 0.0, 0.0, 1.0);
    PlannerNodeTestPeer::setTour(*node, true, 0.0);
    PlannerNodeTestPeer::solveTourOnEveryChange(*node);
    return node;
  };
  auto a = robot(1), b = robot(2), c = robot(3);
  for (const auto& edge : std::vector<std::pair<int, int>>{
           {1, 2}, {2, 1}, {2, 3}, {3, 2}}) {
    auto& receiver = edge.first == 1 ? a : edge.first == 2 ? b : c;
    PlannerNodeTestPeer::receiveTransform(
        *receiver, "chain_" + std::to_string(edge.first) + "/odom",
        "chain_" + std::to_string(edge.second) + "/odom", 0.0, 0.0);
  }
  PlannerNodeTestPeer::addGlobalChainToFrontier(*b, {{3.0, 0.0}});
  PlannerNodeTestPeer::addGlobalChainToFrontier(*c, {{3.5, 0.0}});
  ASSERT_NE(PlannerNodeTestPeer::refreshTour(*c), mgg::kNoCluster);
  const auto b_content = PlannerNodeTestPeer::ownTourBidMsg(*b);
  ASSERT_EQ(b_content.clusters.size(), 1u);
  mgg_msgs::msg::TourAward award;
  award.header.frame_id = "chain_1/odom";
  award.auctioneer_id = 1;
  award.clusters = b_content.clusters;
  mgg_msgs::msg::TourBundle bundle;
  bundle.robot_id = 2;
  bundle.clusters = {b_content.clusters.front().id};
  award.bundles = {bundle};
  for (int round = 1; round <= 4; ++round) {
    PlannerNodeTestPeer::receiveTourBid(
        *b, PlannerNodeTestPeer::ownTourBidMsg(*a));
    const auto middle_bid = PlannerNodeTestPeer::ownTourBidMsg(*b);
    ASSERT_EQ(middle_bid.auctioneer_id, 1);
    PlannerNodeTestPeer::receiveTourBid(*a, middle_bid);
    PlannerNodeTestPeer::receiveTourBid(*c, middle_bid);
    const auto end_bid = PlannerNodeTestPeer::ownTourBidMsg(*c);
    ASSERT_EQ(end_bid.auctioneer_id, 3);
    PlannerNodeTestPeer::receiveTourBid(*b, end_bid);
    award.auction_id = round;
    award.header.stamp = a->now();
    PlannerNodeTestPeer::receiveTourAward(*b, award);
    ASSERT_TRUE(PlannerNodeTestPeer::fleetHasAward(*b));
    EXPECT_EQ(PlannerNodeTestPeer::fleetGroup(*a), (std::vector<int>{1, 2}));
    EXPECT_EQ(PlannerNodeTestPeer::fleetGroup(*c), (std::vector<int>{2, 3}));
    EXPECT_EQ(PlannerNodeTestPeer::refreshTour(*b), mgg::kNoCluster)
        << "round " << round << ": robot 3's claim precedes our bundle";
  }
}

TEST_F(PlannerNodeTest, APeerImportedFrontierWithUnknownVolumeFormsATourCluster) {
  TwoPlanners fleet("peer_frontier_gain");
  PlannerNodeTestPeer::gainFromUnknownVoxelsOnly(*fleet.a);
  // The frontier is at x=9 in a's frame, far from a's local lattice.
  // Graph/Vertex messages carry counts and the mark, but no scalar gain.
  auto graph = PlannerNodeTestPeer::ownGraph(*fleet.b);
  auto frontier = std::max_element(
      graph.vertices.begin(), graph.vertices.end(),
      [](const auto& a, const auto& b) {
        return a.pose.position.x < b.pose.position.x;
      });
  ASSERT_NE(frontier, graph.vertices.end());
  ASSERT_NEAR(frontier->pose.position.x, 4.0, 1e-6);
  frontier->is_frontier = true;
  frontier->num_unknown_voxels = 1000;
  PlannerNodeTestPeer::receiveTransform(*fleet.a, "robot_0/odom",
                                        "robot_1/odom", 5.0, 0.0);
  PlannerNodeTestPeer::setTour(*fleet.a, true, 1.0);
  for (int broadcast = 0; broadcast < 2; ++broadcast) {
    PlannerNodeTestPeer::receiveGraph(*fleet.a, graph);
    const auto bid = PlannerNodeTestPeer::ownTourBidMsg(*fleet.a);
    ASSERT_EQ(bid.clusters.size(), 1u);
    EXPECT_EQ(bid.clusters.front().owner_robot_id, 2);
    EXPECT_NEAR(bid.clusters.front().position.x, 9.0, 1e-6);
    EXPECT_GT(bid.clusters.front().gain, 1.0);
    EXPECT_NE(PlannerNodeTestPeer::refreshTour(*fleet.a), mgg::kNoCluster);
  }
}

TEST_F(PlannerNodeTest, APeerClusterUsesItsOwnersUpdatedVoxelCountsAndFlag) {
  TwoPlanners fleet("owner_gain");
  PlannerNodeTestPeer::gainFromUnknownVoxelsOnly(*fleet.a);
  PlannerNodeTestPeer::setTour(*fleet.a, true, 1.0);
  auto graph = PlannerNodeTestPeer::ownGraph(*fleet.b);
  auto frontier = std::max_element(graph.vertices.begin(), graph.vertices.end(),
      [](const auto& a, const auto& b) { return a.pose.position.x < b.pose.position.x; });
  ASSERT_NE(frontier, graph.vertices.end());
  frontier->is_frontier = true;
  frontier->num_unknown_voxels = 1000;
  PlannerNodeTestPeer::receiveTransform(*fleet.a, "robot_0/odom", "robot_1/odom", 5, 0);
  PlannerNodeTestPeer::receiveGraph(*fleet.a, graph);
  ASSERT_EQ(PlannerNodeTestPeer::frontierClusters(*fleet.a).size(), 1u);
  // The owner explored it, while the receiver still sees unknown space.
  frontier->num_unknown_voxels = 0;
  frontier->num_free_voxels = 1000;
  PlannerNodeTestPeer::receiveGraph(*fleet.a, graph);
  EXPECT_TRUE(PlannerNodeTestPeer::frontierClusters(*fleet.a).empty());
  EXPECT_EQ(PlannerNodeTestPeer::refreshTour(*fleet.a), mgg::kNoCluster);
  frontier->num_unknown_voxels = 1000;
  frontier->is_frontier = false;
  PlannerNodeTestPeer::receiveGraph(*fleet.a, graph);
  EXPECT_TRUE(PlannerNodeTestPeer::frontierClusters(*fleet.a).empty());
  frontier->is_frontier = true;
  PlannerNodeTestPeer::receiveGraph(*fleet.a, graph);
  const auto clusters = PlannerNodeTestPeer::frontierClusters(*fleet.a);
  ASSERT_EQ(clusters.size(), 1u);
  EXPECT_DOUBLE_EQ(clusters.front().gain, 10000.0);
}

TEST_F(PlannerNodeTest, AwardsRequireARecentInRangeBidFromTheirAuctioneer) {
  TwoPlanners fleet("award_range");
  PlannerNodeTestPeer::receiveTransform(*fleet.b, "robot_1/odom",
                                        "robot_0/odom", -5.0, 0.0);
  auto bid = PlannerNodeTestPeer::ownTourBidMsg(*fleet.a);
  bid.pose.position.x = 100.0;
  PlannerNodeTestPeer::receiveTourBid(*fleet.b, bid);
  mgg_msgs::msg::TourAward award;
  award.header.frame_id = "robot_0/odom";
  award.header.stamp = fleet.a->now();
  award.auctioneer_id = 1;
  award.auction_id = 1;
  for (bool call : {true, false}) {
    award.call = call;
    PlannerNodeTestPeer::receiveTourAward(*fleet.b, award);
    EXPECT_EQ(PlannerNodeTestPeer::fleetGroup(*fleet.b), std::vector<int>{2});
    EXPECT_EQ(PlannerNodeTestPeer::ownTourBidMsg(*fleet.b).auctioneer_id, 2);
    EXPECT_FALSE(PlannerNodeTestPeer::fleetHasAward(*fleet.b));
  }
  bid.pose.position.x = 0.0;
  PlannerNodeTestPeer::receiveTourBid(*fleet.b, bid);
  PlannerNodeTestPeer::receiveTourAward(*fleet.b, award);
  EXPECT_EQ(PlannerNodeTestPeer::fleetGroup(*fleet.b), (std::vector<int>{1, 2}));
  EXPECT_EQ(PlannerNodeTestPeer::ownTourBidMsg(*fleet.b).auctioneer_id, 1);
  EXPECT_TRUE(PlannerNodeTestPeer::fleetHasAward(*fleet.b));
}

TEST_F(PlannerNodeTest, ImportedFrontierScoringNeedsNoLocalMapScan) {
  auto node = makeNode("frontier_map_lease");
  PlannerNodeTestPeer::observeFloor(*node, -1.0, 4.0, -1.0, 1.0);
  PlannerNodeTestPeer::acceptOdometry(*node, 0.0, 0.0, 1.0);
  const int id = PlannerNodeTestPeer::addGlobalChainToFrontier(*node, {{3.0, 0.0}});
  PlannerNodeTestPeer::setFrontierOwner(*node, id, 2);
  auto map = std::make_unique<PublicationProbeMap>();
  auto* probe = map.get();
  PlannerNodeTestPeer::useMolaMap(*node, std::move(map));
  PlannerNodeTestPeer::frontierClusters(*node);
  EXPECT_FALSE(probe->writer.valid());
}

TEST_F(PlannerNodeTest, PeerFrontierRescoringDoesNotLapseATourSetAside) {
  TwoPlanners fleet("rescore_set_aside");
  PlannerNodeTestPeer::gainFromUnknownVoxelsOnly(*fleet.a);
  PlannerNodeTestPeer::observeFloor(*fleet.a, -3.55, 10.55, -3.55, 3.55);
  PlannerNodeTestPeer::setTour(*fleet.a, true, 0.0);
  PlannerNodeTestPeer::solveTourOnEveryChange(*fleet.a);
  // Beyond fleet_coverage_radius_m (3 m) of b's home at (0, 0), which b
  // marks visited: a frontier nearer is covered by the fleet.
  PlannerNodeTestPeer::addGlobalChainToFrontier(
      *fleet.a, {{-2.0, 0.0}, {-3.2, 0.0}}, M_PI);
  auto graph = PlannerNodeTestPeer::ownGraph(*fleet.b);
  auto frontier = std::max_element(graph.vertices.begin(), graph.vertices.end(),
      [](const auto& a, const auto& b) { return a.pose.position.x < b.pose.position.x; });
  ASSERT_NE(frontier, graph.vertices.end());
  frontier->is_frontier = true;
  frontier->num_unknown_voxels = 1000;
  PlannerNodeTestPeer::receiveTransform(*fleet.a, "robot_0/odom", "robot_1/odom", 0.0, 0.0);
  PlannerNodeTestPeer::receiveGraph(*fleet.a, graph);
  PlannerNodeTestPeer::recheckFrontiersNear(*fleet.a, 4.0);
  const auto target = PlannerNodeTestPeer::refreshTour(*fleet.a);
  ASSERT_NE(target, mgg::kNoCluster);
  ASSERT_LT(PlannerNodeTestPeer::tourTargetPosition(*fleet.a).x(), 0.0);
  PlannerNodeTestPeer::setTourAside(*fleet.a, target);
  const auto revision = PlannerNodeTestPeer::graphRevision(*fleet.a);
  for (int broadcast = 0; broadcast < 3; ++broadcast) {
    PlannerNodeTestPeer::receiveGraph(*fleet.a, graph);
    const auto clusters = PlannerNodeTestPeer::frontierClusters(*fleet.a);
    ASSERT_EQ(clusters.size(), 1u);  // peer frontier was explored here
    EXPECT_EQ(PlannerNodeTestPeer::refreshTour(*fleet.a), mgg::kNoCluster);
    EXPECT_EQ(PlannerNodeTestPeer::graphRevision(*fleet.a), revision);
  }
  // A genuinely new edge changes topology, a new graph revision, and is
  // still no reason to offer the cluster again: an aside lapses with time,
  // the robot's movement or new gain at the cluster (run 10b, robot_1).
  const auto ends = std::minmax_element(graph.vertices.begin(), graph.vertices.end(),
      [](const auto& a, const auto& b) { return a.pose.position.x < b.pose.position.x; });
  mgg_msgs::msg::Edge edge;
  edge.source_id = ends.first->id;
  edge.target_id = ends.second->id;
  edge.weight = 4.0;
  graph.edges.push_back(edge);
  const int edges = PlannerNodeTestPeer::globalEdges(*fleet.a);
  PlannerNodeTestPeer::receiveGraph(*fleet.a, graph);
  EXPECT_EQ(PlannerNodeTestPeer::globalEdges(*fleet.a), edges + 1);
  EXPECT_GT(PlannerNodeTestPeer::graphRevision(*fleet.a), revision);
  EXPECT_EQ(PlannerNodeTestPeer::refreshTour(*fleet.a), mgg::kNoCluster);
}

TEST_F(PlannerNodeTest, ReceiverExplorationDemotesAPeerDespiteRepeatedUnknownReports) {
  TwoPlanners fleet("receiver_explored");
  PlannerNodeTestPeer::gainFromUnknownVoxelsOnly(*fleet.a);
  PlannerNodeTestPeer::setTour(*fleet.a, true, 1.0);
  auto graph = PlannerNodeTestPeer::ownGraph(*fleet.b);
  auto frontier = std::max_element(graph.vertices.begin(), graph.vertices.end(),
      [](const auto& a, const auto& b) { return a.pose.position.x < b.pose.position.x; });
  ASSERT_NE(frontier, graph.vertices.end());
  frontier->is_frontier = true;
  frontier->num_unknown_voxels = 1000;
  PlannerNodeTestPeer::receiveTransform(*fleet.a, "robot_0/odom", "robot_1/odom", 5, 0);
  PlannerNodeTestPeer::receiveGraph(*fleet.a, graph);
  ASSERT_EQ(PlannerNodeTestPeer::frontierClusters(*fleet.a).size(), 1u);
  PlannerNodeTestPeer::observeFloor(*fleet.a, 5.55, 12.55, -3.55, 3.55);
  // Upper hangar air stays unknown, but the receiver explored driving level.
  const auto gain = PlannerNodeTestPeer::tallRoomGainAt(*fleet.a, 9.0);
  ASSERT_GT(gain.num_total_unknown_voxels, 0);
  ASSERT_EQ(gain.num_unknown_voxels, 0);
  ASSERT_FALSE(gain.is_frontier);
  PlannerNodeTestPeer::recheckFrontiersNear(*fleet.a, 9.0);
  EXPECT_TRUE(PlannerNodeTestPeer::frontierClusters(*fleet.a).empty());
  for (int broadcast = 0; broadcast < 3; ++broadcast) {
    PlannerNodeTestPeer::receiveGraph(*fleet.a, graph);
    EXPECT_TRUE(PlannerNodeTestPeer::frontierClusters(*fleet.a).empty());
    EXPECT_EQ(PlannerNodeTestPeer::refreshTour(*fleet.a), mgg::kNoCluster);
  }
}

TEST_F(PlannerNodeTest, ImportedFrontierCountsNeedNoScanningBudget) {
  auto node = makeNode("owner_counts_no_budget");
  PlannerNodeTestPeer::observeFloor(*node, -1, 4, -1, 1);
  PlannerNodeTestPeer::acceptOdometry(*node, 0, 0, 1);
  PlannerNodeTestPeer::setTour(*node, true, 0.0);
  for (double x : {3.0, 8.0, 13.0}) {
    const int id = PlannerNodeTestPeer::addGlobalChainToFrontier(*node, {{x, 0}});
    PlannerNodeTestPeer::setFrontierOwner(*node, id, 2);
    PlannerNodeTestPeer::setReportedUnknown(*node, id, 1000);
  }
  auto map = std::make_unique<SlowScanMap>();
  auto* slow = map.get();
  PlannerNodeTestPeer::useSceneMap(*node, std::move(map));
  EXPECT_EQ(PlannerNodeTestPeer::frontierClusters(*node).size(), 3u);
  EXPECT_TRUE(slow->scanned_x.empty());
}

TEST_F(PlannerNodeTest, AnOutOfRangeBidDoesNotJoinTheFleet) {
  TwoPlanners fleet("bid_range");
  PlannerNodeTestPeer::receiveTransform(*fleet.a, "robot_0/odom", "robot_1/odom", 100.0, 0.0);
  PlannerNodeTestPeer::receiveTourBid(*fleet.a, PlannerNodeTestPeer::ownTourBidMsg(*fleet.b));
  EXPECT_EQ(PlannerNodeTestPeer::fleetGroup(*fleet.a), std::vector<int>{1});
}

TEST_F(PlannerNodeTest, AnAwardWithoutATransformIsNotApplied) {
  TwoPlanners fleet("award_transform");
  PlannerNodeTestPeer::receiveTransform(*fleet.b, "robot_1/odom", "robot_0/odom", -5.0, 0.0);
  PlannerNodeTestPeer::receiveTourBid(*fleet.b, PlannerNodeTestPeer::ownTourBidMsg(*fleet.a));
  mgg_msgs::msg::TourAward award;
  award.auctioneer_id = 1;
  award.auction_id = 1;
  award.header.stamp = fleet.a->now();
  award.header.frame_id = "unconnected/odom";
  PlannerNodeTestPeer::receiveTourAward(*fleet.b, award);
  EXPECT_FALSE(PlannerNodeTestPeer::fleetHasAward(*fleet.b));
  award.header.frame_id = "robot_0/odom";
  PlannerNodeTestPeer::receiveTourAward(*fleet.b, award);
  EXPECT_TRUE(PlannerNodeTestPeer::fleetHasAward(*fleet.b));
}

TEST_F(PlannerNodeTest, GreedyFallbackExcludesHeldAndPeerExploredClusters) {
  for (bool explored : {false, true}) {
    int frontier;
    auto node = exploredDeadEnd(explored ? "greedy_explored" : "greedy_held", frontier);
    PlannerNodeTestPeer::setTour(*node, false, 0.0);
    ASSERT_TRUE(PlannerNodeTestPeer::greedyRoute(*node));
    const auto clusters = PlannerNodeTestPeer::frontierClusters(*node);
    ASSERT_EQ(clusters.size(), 1u);
    const auto& c = clusters.front();
    mgg::FleetCluster held{c.id, c.owner_robot_id, c.position, c.gain};
    if (explored) {
      mgg::TourAwardData award;
      award.auctioneer_id = 0;
      award.stamp_s = node->now().seconds();
      award.explored = {held};
      PlannerNodeTestPeer::applyAward(*node, award);
    } else {
      PlannerNodeTestPeer::claim(*node, 2, held, node->now().seconds());
    }
    EXPECT_FALSE(PlannerNodeTestPeer::greedyRoute(*node));
  }
}

TEST_F(PlannerNodeTest, ReleaseClaimsRejectsUnknownAndOwnRobotIds) {
  auto node = makeNode("invalid_release");
  const double now = node->now().seconds();
  PlannerNodeTestPeer::claim(*node, 2, {21, 2, {3.0, 0.0, 0.0}, 1000.0}, now - 30.0);
  EXPECT_FALSE(PlannerNodeTestPeer::releaseClaims(*node, 99)->success);
  EXPECT_FALSE(PlannerNodeTestPeer::releaseClaims(*node, 1)->success);
  EXPECT_EQ(PlannerNodeTestPeer::fleetExclusions(*node).size(), 1u);
}

TEST_F(PlannerNodeTest, ASoloReleaseReportsThatItAppliedLocally) {
  auto node = makeNode("local_release");
  const double now = node->now().seconds();
  PlannerNodeTestPeer::claim(*node, 2, {21, 2, {3.0, 0.0, 0.0}, 1000.0}, now - 30.0);
  ASSERT_EQ(PlannerNodeTestPeer::fleetGroup(*node), std::vector<int>{1});
  auto response = PlannerNodeTestPeer::releaseClaims(*node, 2);
  EXPECT_TRUE(response->success);
  EXPECT_TRUE(PlannerNodeTestPeer::fleetExclusions(*node).empty());
  EXPECT_NE(response->message.find("locally"), std::string::npos);
  EXPECT_NE(response->message.find("nothing forwarded"), std::string::npos);
}

TEST_F(PlannerNodeTest, ASetAsideTourTargetReturnsOnTheRetryMovementOrNewGain) {
  // The frontier 3.5 m ahead, with gain 1000, is set aside. A new edge
  // alone does not bring it back. Its gain rising by less than a quarter,
  // or by less than tour.min_cluster_gain (500), does not either; rising
  // by both does. Set aside again, the robot moving more than 2 m brings
  // it back; set aside again, the retry period passing does.
  auto node = makeNode("set_aside_lapses");
  PlannerNodeTestPeer::observeFloor(*node, -3.0, 6.0, -1.5, 1.5);
  PlannerNodeTestPeer::acceptOdometry(*node, 0.0, 0.0, 1.0);
  const int frontier = PlannerNodeTestPeer::addGlobalChainToFrontier(
      *node, {{1.0, 0.0}, {2.0, 0.0}, {3.5, 0.0}});
  PlannerNodeTestPeer::setVertexGain(*node, frontier, 1000.0);
  PlannerNodeTestPeer::setTour(*node, true, 500.0);
  PlannerNodeTestPeer::solveTourOnEveryChange(*node);
  const mgg::ClusterId target = PlannerNodeTestPeer::refreshTour(*node);
  ASSERT_NE(target, mgg::kNoCluster);

  PlannerNodeTestPeer::setTourAside(*node, target);
  const int side = PlannerNodeTestPeer::addIsolatedGlobalVertex(*node, 0.0, 1.0);
  PlannerNodeTestPeer::addGlobalEdgeOnly(*node, 0, side);
  EXPECT_EQ(PlannerNodeTestPeer::refreshTour(*node), mgg::kNoCluster);
  PlannerNodeTestPeer::setVertexGain(*node, frontier, 1200.0);  // +20 %
  EXPECT_EQ(PlannerNodeTestPeer::refreshTour(*node), mgg::kNoCluster);
  PlannerNodeTestPeer::setVertexGain(*node, frontier, 1450.0);  // +45 %, +450
  EXPECT_EQ(PlannerNodeTestPeer::refreshTour(*node), mgg::kNoCluster);
  PlannerNodeTestPeer::setVertexGain(*node, frontier, 1600.0);  // +60 %, +600
  EXPECT_EQ(PlannerNodeTestPeer::refreshTour(*node), target);

  // Back, away from the frontier: driving toward it would mark the
  // roadmap round it visited (kUpdateRadius).
  PlannerNodeTestPeer::setTourAside(*node, target);
  PlannerNodeTestPeer::acceptOdometry(*node, -1.5, 0.0, 2.0);
  EXPECT_EQ(PlannerNodeTestPeer::refreshTour(*node), mgg::kNoCluster);
  // 2.1 m from where it was set aside.
  PlannerNodeTestPeer::acceptOdometry(*node, -2.1, 0.0, 3.0);
  EXPECT_EQ(PlannerNodeTestPeer::refreshTour(*node), target);

  PlannerNodeTestPeer::setTourRetry(*node, 0.2);
  PlannerNodeTestPeer::setTourAside(*node, target);
  EXPECT_EQ(PlannerNodeTestPeer::refreshTour(*node), mgg::kNoCluster);
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  EXPECT_EQ(PlannerNodeTestPeer::refreshTour(*node), target);
}

TEST_F(PlannerNodeTest, AnExplorationRegionKeepsTheTourInsideIt) {
  for (bool fleet_enabled : {false, true}) {
    SCOPED_TRACE(fleet_enabled);
    auto node = makeNode("exploration_region", "world",
                         {rclcpp::Parameter("fleet.enabled", fleet_enabled)});
    mgg::FrontierCluster pit;
    pit.id = 11;
    pit.position = Eigen::Vector3d(2.0, 0.0, -6.0);
    mgg::FrontierCluster corridor;
    corridor.id = 12;
    corridor.position = Eigen::Vector3d(20.0, 0.0, 1.0);
    const std::vector<mgg::FrontierCluster> both{pit, corridor};

    EXPECT_EQ(PlannerNodeTestPeer::insideExplorationRegion(*node, both).size(), 2u);
    auto response = PlannerNodeTestPeer::setExplorationRegion(
        *node, true, Eigen::Vector3d(-1, -3, -10), Eigen::Vector3d(5, 3, 0));
    ASSERT_TRUE(response->success) << response->message;
    const auto inside = PlannerNodeTestPeer::insideExplorationRegion(*node, both);
    ASSERT_EQ(inside.size(), 1u);
    EXPECT_EQ(inside[0].id, 11u);
    const auto candidates = PlannerNodeTestPeer::tourCandidates(*node, both);
    ASSERT_EQ(candidates.size(), 1u);
    EXPECT_EQ(candidates[0].id, 11u);

    response = PlannerNodeTestPeer::setExplorationRegion(
        *node, false, Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero());
    ASSERT_TRUE(response->success);
    EXPECT_EQ(PlannerNodeTestPeer::insideExplorationRegion(*node, both).size(), 2u);
    EXPECT_EQ(PlannerNodeTestPeer::tourCandidates(*node, both).size(), 2u);
  }
}

TEST_F(PlannerNodeTest, AnEmptyOrNonFiniteRegionIsRefused) {
  auto node = makeNode("exploration_region_bad");
  EXPECT_FALSE(PlannerNodeTestPeer::setExplorationRegion(
                   *node, true, Eigen::Vector3d(1, 1, 1), Eigen::Vector3d(0, 2, 2))
                   ->success);
  EXPECT_FALSE(PlannerNodeTestPeer::setExplorationRegion(
                   *node, true, Eigen::Vector3d(0, 0, 0),
                   Eigen::Vector3d(std::nan(""), 1, 1))
                   ->success);
  EXPECT_FALSE(PlannerNodeTestPeer::setExplorationRegion(
                   *node, true, Eigen::Vector3d(0, 0, 0), Eigen::Vector3d(0, 1, 1))
                   ->success);
}

TEST_F(PlannerNodeTest, RegionChangesInvalidateToursWithAndWithoutFleet) {
  for (bool fleet_enabled : {false, true}) {
    SCOPED_TRACE(fleet_enabled);
    auto node = makeNode("region_tour_invalidation", "world",
                         {rclcpp::Parameter("fleet.enabled", fleet_enabled)});
    PlannerNodeTestPeer::solveEmptyTour(*node);
    ASSERT_FALSE(PlannerNodeTestPeer::emptyTourNeedsSolve(*node));
    ASSERT_TRUE(PlannerNodeTestPeer::setExplorationRegion(
                    *node, true, Eigen::Vector3d(-1, -3, -10),
                    Eigen::Vector3d(5, 3, 0))->success);
    EXPECT_TRUE(PlannerNodeTestPeer::emptyTourNeedsSolve(*node));
    PlannerNodeTestPeer::solveEmptyTour(*node);
    ASSERT_FALSE(PlannerNodeTestPeer::emptyTourNeedsSolve(*node));
    EXPECT_FALSE(PlannerNodeTestPeer::setExplorationRegion(
                     *node, true, Eigen::Vector3d::Zero(),
                     Eigen::Vector3d::Zero())->success);
    EXPECT_FALSE(PlannerNodeTestPeer::emptyTourNeedsSolve(*node));
    ASSERT_TRUE(PlannerNodeTestPeer::setExplorationRegion(
                    *node, false, Eigen::Vector3d::Zero(),
                    Eigen::Vector3d::Zero())->success);
    EXPECT_TRUE(PlannerNodeTestPeer::emptyTourNeedsSolve(*node));
  }
}

TEST_F(PlannerNodeTest, RegionPlansPreserveOutsideFrontiersAndTheirBroadcast) {
  auto node = makeNode("region_preserves_frontiers", "world",
                       {rclcpp::Parameter("tour.min_cluster_gain", 0.0)});
  PlannerNodeTestPeer::observeFloor(*node, -3.55, 4.55, -1.55, 1.55);
  PlannerNodeTestPeer::acceptOdometry(*node, 0.0, 0.0, 1.0);
  PlannerNodeTestPeer::gainFromUnknownVoxelsOnly(*node);
  const int outside = PlannerNodeTestPeer::addGlobalChainToFrontier(
      *node, {{-0.5, 0.0}, {-1.0, 0.0}, {-2.0, 0.0}}, M_PI);
  const auto plan = [&]() { PlannerNodeTestPeer::buildLocalGraph(*node); };
  // The second cycle re-checks persistent frontiers before replacing the
  // previous local graph, as each subsequent exploration cycle does.
  plan();
  plan();
  ASSERT_TRUE(PlannerNodeTestPeer::isGlobalFrontier(*node, outside));
  const auto broadcastFrontier = [&]() {
    const auto graph = PlannerNodeTestPeer::ownGraph(*node);
    for (const auto& vertex : graph.vertices) {
      if (vertex.id == outside) return vertex.is_frontier;
    }
    return false;
  };
  ASSERT_TRUE(broadcastFrontier());
  const auto hasOutsideCandidate = [&]() {
    const auto candidates = PlannerNodeTestPeer::tourCandidates(
        *node, PlannerNodeTestPeer::frontierClusters(*node));
    for (const auto& cluster : candidates) {
      for (int id : cluster.member_vertex_ids) {
        if (id == outside) return true;
      }
    }
    return false;
  };
  ASSERT_TRUE(hasOutsideCandidate());
  ASSERT_TRUE(PlannerNodeTestPeer::setExplorationRegion(
                  *node, true, {100, 100, 100}, {110, 110, 110})->success);
  plan();
  EXPECT_TRUE(PlannerNodeTestPeer::isGlobalFrontier(*node, outside));
  EXPECT_TRUE(broadcastFrontier()) << "must not broadcast an operator exclusion as explored";
  EXPECT_TRUE(PlannerNodeTestPeer::tourCandidates(
                  *node, PlannerNodeTestPeer::frontierClusters(*node)).empty());

  ASSERT_TRUE(PlannerNodeTestPeer::setExplorationRegion(
                  *node, false, Eigen::Vector3d::Zero(),
                  Eigen::Vector3d::Zero())->success);
  EXPECT_TRUE(hasOutsideCandidate());
}

TEST_F(PlannerNodeTest, RegionLimitsLocalGainAndARefusedRequestPreservesIt) {
  auto node = makeNode("region_local_gain");
  PlannerNodeTestPeer::observeFloor(*node, -1.55, 4.55, -1.55, 1.55);
  PlannerNodeTestPeer::acceptOdometry(*node, 0.0, 0.0, 1.0);
  ASSERT_GT(PlannerNodeTestPeer::buildLocalUnknownGain(*node), 0);
  ASSERT_TRUE(PlannerNodeTestPeer::setExplorationRegion(
                  *node, true, {100, 100, 100}, {110, 110, 110})->success);
  EXPECT_EQ(PlannerNodeTestPeer::buildLocalUnknownGain(*node), 0);
  EXPECT_FALSE(PlannerNodeTestPeer::setExplorationRegion(
                   *node, true, {0, 0, 0}, {0, 1, 1})->success);
  EXPECT_EQ(PlannerNodeTestPeer::buildLocalUnknownGain(*node), 0);
  mgg::FrontierCluster inside, outside;
  inside.id = 1;
  inside.position = {105, 105, 105};
  outside.id = 2;
  outside.position = {2, 0, 0};
  const auto kept = PlannerNodeTestPeer::insideExplorationRegion(
      *node, {inside, outside});
  ASSERT_EQ(kept.size(), 1u);
  EXPECT_EQ(kept.front().id, inside.id);
  ASSERT_TRUE(PlannerNodeTestPeer::setExplorationRegion(
                  *node, false, Eigen::Vector3d::Zero(),
                  Eigen::Vector3d::Zero())->success);
  EXPECT_GT(PlannerNodeTestPeer::buildLocalUnknownGain(*node), 0);
}

TEST_F(PlannerNodeTest, RegionRejectsGreedyAndResumedOutsideFrontiersWithoutDemotion) {
  auto node = makeNode("region_greedy_filter");
  PlannerNodeTestPeer::observeFloor(*node, -3.55, 4.55, -1.55, 1.55);
  PlannerNodeTestPeer::acceptOdometry(*node, 0.0, 0.0, 1.0);
  const int outside = PlannerNodeTestPeer::addGlobalChainToFrontier(
      *node, {{-0.5, 0.0}, {-1.0, 0.0}, {-2.0, 0.0}}, M_PI);
  std::string reason;
  ASSERT_TRUE(PlannerNodeTestPeer::runGlobalPlanner(*node, reason)) << reason;
  ASSERT_TRUE(PlannerNodeTestPeer::setExplorationRegion(
                  *node, true, {100, 100, 100}, {110, 110, 110})->success);
  // The resumed path must not bypass the candidate predicate.
  EXPECT_FALSE(PlannerNodeTestPeer::runGlobalPlanner(*node, reason, outside));
  EXPECT_FALSE(PlannerNodeTestPeer::runGlobalPlanner(*node, reason));
  EXPECT_TRUE(PlannerNodeTestPeer::isGlobalFrontier(*node, outside));
  ASSERT_TRUE(PlannerNodeTestPeer::setExplorationRegion(
                  *node, false, Eigen::Vector3d::Zero(),
                  Eigen::Vector3d::Zero())->success);
  EXPECT_TRUE(PlannerNodeTestPeer::runGlobalPlanner(*node, reason)) << reason;
}

TEST_F(PlannerNodeTest, ABidCarriesTheRobotsSpeedReachAndHome) {
  auto node = makeNode("drone_bid");
  PlannerNodeTestPeer::observeFloor(*node, -1.5, 4.0, -1.5, 1.5);
  PlannerNodeTestPeer::acceptOdometry(*node, 0.0, 0.0, 1.0);
  EXPECT_TRUE(std::isinf(PlannerNodeTestPeer::flightReach(*node)));
  PlannerNodeTestPeer::setFlightReach(*node, 180.0);
  PlannerNodeTestPeer::setFlightReach(*node, std::nan(""));  // ignored
  EXPECT_EQ(PlannerNodeTestPeer::flightReach(*node), 180.0);
  const mgg_msgs::msg::TourBid bid = PlannerNodeTestPeer::ownTourBidMsg(*node);
  EXPECT_EQ(bid.reach_m, 180.0);
  EXPECT_GT(bid.speed_mps, 0.0);
}

TEST_F(PlannerNodeTest, AFlightReachLeavesOutClustersItCouldNotReturnFrom) {
  // The frontier at (6, 0) is 6 m out and 6 m back home (vertex 0, where
  // the robot stands): within a reach of 20 m, beyond one of 10 m.
  auto node = makeNode("drone_reach_tour");
  PlannerNodeTestPeer::observeFloor(*node, -1.5, 7.0, -1.5, 1.5);
  PlannerNodeTestPeer::acceptOdometry(*node, 0.0, 0.0, 1.0);
  PlannerNodeTestPeer::addGlobalChainToFrontier(
      *node, {{1.0, 0.0}, {2.0, 0.0}, {3.0, 0.0}, {4.0, 0.0}, {5.0, 0.0},
              {6.0, 0.0}});
  PlannerNodeTestPeer::setTour(*node, true, 0.0);
  PlannerNodeTestPeer::solveTourOnEveryChange(*node);
  const auto finite_costs = [&node]() {
    const mgg_msgs::msg::TourBid bid =
        PlannerNodeTestPeer::ownTourBidMsg(*node);
    return std::count_if(bid.costs_from_pose.begin(),
                         bid.costs_from_pose.end(),
                         [](double cost) { return std::isfinite(cost); });
  };

  EXPECT_NE(PlannerNodeTestPeer::refreshTour(*node), mgg::kNoCluster);
  EXPECT_GT(finite_costs(), 0);
  PlannerNodeTestPeer::setFlightReach(*node, 10.0);
  EXPECT_EQ(PlannerNodeTestPeer::refreshTour(*node), mgg::kNoCluster);
  EXPECT_EQ(finite_costs(), 0);
  PlannerNodeTestPeer::setFlightReach(*node, 20.0);
  EXPECT_NE(PlannerNodeTestPeer::refreshTour(*node), mgg::kNoCluster);
  EXPECT_GT(finite_costs(), 0);
}

/// Odometry at (x, y, z), facing +x, moving along x at `speed`.
nav_msgs::msg::Odometry::SharedPtr odometryAt(double x, double y, double z,
                                              int stamp, double speed = 0.0) {
  auto msg = std::make_shared<nav_msgs::msg::Odometry>();
  msg->header.stamp.sec = stamp;
  msg->pose.pose.position.x = x;
  msg->pose.pose.position.y = y;
  msg->pose.pose.position.z = z;
  msg->pose.pose.orientation.w = 1.0;
  msg->twist.twist.linear.x = speed;
  return msg;
}

/// A robot at home whose graph runs from home to (4, 0), with keyframes
/// along the same track, and a wall across the track at x = `wall_x` seen
/// after the graph was built (none when NaN). An aerial robot flies it at
/// 0.4 m, in the observed air under the wall's top. The graph ends at
/// `graph_end` along x.
std::shared_ptr<PlannerNode> connectedGraphAndAWallAcrossTheTrack(
    const std::string& name, double wall_x, bool aerial,
    double graph_end = 4.0) {
  auto node = makeNode(name);
  const double z = aerial ? 0.4 : 0.075;
  if (aerial) PlannerNodeTestPeer::setAerialRobot(*node);
  PlannerNodeTestPeer::observeFloor(*node, -1.5, 6.0, -1.5, 1.5);
  PlannerNodeTestPeer::acceptOdometry(*node, odometryAt(0.0, 0.0, z, 1));
  std::vector<Eigen::Vector2d> chain;
  for (double x = 0.5; x <= graph_end + 1e-9; x += 0.5) chain.emplace_back(x, 0.0);
  PlannerNodeTestPeer::addGlobalChainToFrontier(*node, chain);
  if (!std::isnan(wall_x)) {
    PlannerNodeTestPeer::observeWallAlongY(*node, -1.5, 1.5, wall_x);
  }
  PlannerNodeTestPeer::serveMap(*node, "component:test", 0);
  auto source = std::make_unique<TrajectoryInMemory>();
  source->trajectory = keyframesAlongX(0.0, 4.0);
  for (Eigen::Isometry3d& pose : source->trajectory.poses) {
    pose.translation().z() = z;
  }
  PlannerNodeTestPeer::setKeyframeSource(*node, std::move(source));
  return node;
}

TEST_F(PlannerNodeTest, ADronesRebuildThatWouldCutOffHomeOrSplitItsGraphIsRefused) {
  // Drone smoke test (drone scout Task 17, C): a keyframe rebuild replaced
  // a graph in which home was reachable with one of three components, home
  // alone in one, and Return Home failed for good. Rebuilt here, a wall
  // across the track refuses the edges there: at x = 0.25 home is cut off,
  // at x = 2.25 the track is split. The old graph, connected, is kept. A
  // ground robot's rebuild is the correction of a graph the map no longer
  // supports (review r0, P1) and replaces it as before.
  for (const bool aerial : {true, false}) {
    for (const double wall_x : {0.25, 2.25}) {
      SCOPED_TRACE(std::string(aerial ? "aerial" : "ground") + " wall " +
                   std::to_string(wall_x));
      auto node = connectedGraphAndAWallAcrossTheTrack(
          std::string(aerial ? "drone" : "ground") + "_rebuild_wall_" +
              std::to_string(int(wall_x * 100)),
          wall_x, aerial);
      EXPECT_EQ(PlannerNodeTestPeer::rebuildRoadmap(
                    *node, PlannerNode::RoadmapRebuildTrigger::kPathUnlinkable),
                !aerial);
      EXPECT_EQ(PlannerNodeTestPeer::roadmapRebuilds(*node), aerial ? 0 : 1);
      EXPECT_EQ(PlannerNodeTestPeer::roadmapRebuildsRefused(*node),
                aerial ? 1 : 0);
    }
  }
  // With the track clear, the drone's rebuild replaces the graph as before.
  auto clear = connectedGraphAndAWallAcrossTheTrack("drone_rebuild_clear",
                                                    std::nan(""), true);
  EXPECT_TRUE(PlannerNodeTestPeer::rebuildRoadmap(
      *clear, PlannerNode::RoadmapRebuildTrigger::kPathUnlinkable));
  EXPECT_EQ(PlannerNodeTestPeer::roadmapRebuildsRefused(*clear), 0);
}

TEST_F(PlannerNodeTest, AnAerialPoseTheGraphCannotReachDoesNotRebuildIt) {
  // A drone relinks as it flies (odometry and its exploration paths); its
  // keyframes, from a pad on the floor, rebuild a graph with home cut off
  // (drone scout Task 17, C). A ground robot's pose off its graph still
  // rebuilds it (APoseTheGraphCannotReachRebuildsItAndRoutesHome).
  for (const bool aerial : {false, true}) {
    SCOPED_TRACE(aerial ? "aerial" : "ground");
    auto node = robotBehindAWall(
        aerial ? "aerial_unlinkable" : "ground_unlinkable", kRoundTheWall);
    if (aerial) PlannerNodeTestPeer::setAerialRobot(*node);
    returnHome(*node, 0.0, 0.0);
    EXPECT_EQ(PlannerNodeTestPeer::rebuildAttempted(
                  *node, PlannerNode::RoadmapRebuildTrigger::kPoseUnlinkable),
              !aerial);
    EXPECT_EQ(PlannerNodeTestPeer::roadmapRebuilds(*node), aerial ? 0 : 1);
  }
}

/// A drone's planner with aerial_home_height_m `anchor`, over an observed
/// floor with observed air up to 2 m (or over a map that has seen nothing).
std::shared_ptr<PlannerNode> droneOverAFloor(const std::string& name,
                                             double anchor,
                                             bool observed = true,
                                             double wait_s = 5.0) {
  auto node = makeNode(name, "world",
                       {rclcpp::Parameter("aerial_home_height_m", anchor),
                        rclcpp::Parameter("aerial_home_state_wait_s", wait_s)});
  PlannerNodeTestPeer::setAerialRobot(*node);
  if (observed) {
    PlannerNodeTestPeer::observeFloor(*node, -1.5, 6.0, -1.5, 1.5);
    PlannerNodeTestPeer::observeFreeBox(*node, {2.25, 0.0, 1.2},
                                        {7.5, 3.0, 1.6});
  }
  return node;
}

// Drive node time without sleeping through the home-state deadline. The timer
// still runs through the executor, so odometry-only startup exercises its wakeup.
void setHomeWaitNodeTime(PlannerNode& node, double seconds) {
  auto* clock = node.get_clock()->get_clock_handle();
  ASSERT_EQ(rcl_enable_ros_time_override(clock), RCL_RET_OK);
  ASSERT_EQ(rcl_set_ros_time_override(
                clock, static_cast<rcl_time_point_value_t>(seconds * 1e9)),
            RCL_RET_OK);
}

TEST_F(PlannerNodeTest, V2AerialHomeOffersObservedGuidanceAfterRootLinkRefusal) {
  using Service = mgg_msgs::srv::PlanObjective;
  {
    auto node = makeNode("v2_home_retreat");
    PlannerNodeTestPeer::setAerialRobot(*node);
    PlannerNodeTestPeer::setAerialBodySize(*node, {.2, .2, .2});
    PlannerNodeTestPeer::observeFreeBox(*node, {0, 0, 1}, {3, 4, 2});
    PlannerNodeTestPeer::setFlightState(*node, "flying");
    PlannerNodeTestPeer::acceptOdometry(*node, odometryAt(0, .9, 1, 1));
    PlannerNodeTestPeer::replaceGlobalRoute(*node,
        mgg::StateVec(0, 0, 1, 0), mgg::StateVec(0, -.5, 1, 0));
    for (double y : {.3, .5, .9})
      PlannerNodeTestPeer::observeOccupied(*node, {0, y, 1});
    const int before = PlannerNodeTestPeer::globalVertices(*node);
    auto request = std::make_shared<Service::Request>();
    request->objective = Service::Request::RETURN_HOME;
    request->goal.position.z = 1;
    request->goal.orientation.w = 1;
    auto response = std::make_shared<Service::Response>();
    PlannerNodeTestPeer::objective(*node, request, response);
    ASSERT_EQ(response->status, Service::Response::SUCCEEDED) << response->reason;
    ASSERT_GE(response->path.size(), 2u);
    EXPECT_NEAR(response->path.front().position.y, .9, 1e-6);
    EXPECT_NEAR(response->path.back().position.y, 0, 1e-6);
    EXPECT_NEAR(response->path.back().position.z, 1, 1e-6);
    EXPECT_EQ(PlannerNodeTestPeer::globalVertices(*node), before);
  }
}

TEST_F(PlannerNodeTest, ADroneWaitsForFlightStateAfterOdometryBeforeSeedingHome) {
  // Seeding on odometry alone loses the anchor; treating every received state
  // as landed instead would incorrectly lift an airborne restart.
  for (const auto& [state, home_z] :
       std::vector<std::pair<std::string, double>>{{"landed", 1.4},
                                                   {"flying", 0.4},
                                                   {"", 0.4}}) {
    SCOPED_TRACE(state);
    auto node = droneOverAFloor("drone_wait_for_state", 1.0);
    setHomeWaitNodeTime(*node, 10.0);
    PlannerNodeTestPeer::acceptOdometry(*node, odometryAt(0, 0, 0.075, 1));
    EXPECT_EQ(PlannerNodeTestPeer::globalVertices(*node), 0);
    setHomeWaitNodeTime(*node, 14.0);
    PlannerNodeTestPeer::acceptOdometry(*node, odometryAt(0, 0, 0.4, 2));
    EXPECT_EQ(PlannerNodeTestPeer::globalVertices(*node), 0);
    PlannerNodeTestPeer::setFlightState(*node, state);
    EXPECT_NEAR(PlannerNodeTestPeer::globalVertexState(*node, 0).z(), home_z,
                1e-9);
  }
}

TEST_F(PlannerNodeTest, ADroneSeedsUnliftedAndWarnsOnceWhenFlightStateTimesOut) {
  // The default is five node-time seconds from first odometry, not startup,
  // last odometry, or wall time. Also exercise a configured shorter wait.
  for (const double wait_s : {5.0, 1.25}) {
    SCOPED_TRACE(wait_s);
    std::vector<rclcpp::Parameter> params{
        rclcpp::Parameter("aerial_home_height_m", 1.0)};
    if (wait_s != 5.0) {
      params.emplace_back("aerial_home_state_wait_s", wait_s);
    }
    auto node = makeNode("drone_state_timeout", "world", params);
    PlannerNodeTestPeer::setAerialRobot(*node);
    setHomeWaitNodeTime(*node, 100.0);
    rclcpp::executors::SingleThreadedExecutor executor;
    executor.add_node(node);
    testing::internal::CaptureStderr();
    PlannerNodeTestPeer::acceptOdometry(*node, odometryAt(0, 0, 0.075, 1));
    EXPECT_EQ(PlannerNodeTestPeer::globalVertices(*node), 0);
    setHomeWaitNodeTime(*node, 100.0 + wait_s - 0.01);
    executor.spin_some();
    EXPECT_EQ(PlannerNodeTestPeer::globalVertices(*node), 0);
    setHomeWaitNodeTime(*node, 100.0 + wait_s);
    executor.spin_some();
    EXPECT_NEAR(PlannerNodeTestPeer::globalVertexState(*node, 0).z(), 0.075,
                1e-9);
    setHomeWaitNodeTime(*node, 110.0);
    executor.spin_some();
    // drone-r3: the adapter's latched "landed" arrives after the timeout,
    // the drone still on its pad. Home is re-rooted at take-off height over
    // the pose then, as a timely state would have seeded it.
    PlannerNodeTestPeer::setFlightState(*node, "landed");
    PlannerNodeTestPeer::acceptOdometry(*node, odometryAt(0, 0, 0.4, 2));
    EXPECT_NEAR(PlannerNodeTestPeer::globalVertexState(*node, 0).z(), 1.075,
                1e-9);
    EXPECT_EQ(PlannerNodeTestPeer::homeReroots(*node), 1);
    const std::string log = testing::internal::GetCapturedStderr();
    const auto warning = log.find("timed out waiting for");
    EXPECT_NE(warning, std::string::npos) << log;
    if (warning != std::string::npos) {
      EXPECT_NE(log.substr(warning).find("/flight_state"), std::string::npos);
      EXPECT_NE(log.rfind("WARN", warning), std::string::npos);
      EXPECT_EQ(log.find("timed out waiting for", warning + 1), std::string::npos);
    }
  }
}

TEST_F(PlannerNodeTest, TheHomeStateWaitStartsWhenRosTimeFirstBecomesNonZero) {
  // Before /clock, zero means no time reference yet. Exercise both odometry
  // and the already-due timer as the first callback to see the non-zero time.
  // T is not a multiple of the timer period: re-anchoring without re-arming
  // would otherwise leave an early timer expiry before T + wait.
  for (const bool odometry_first : {false, true}) {
    for (const bool landed : {false, true}) {
      SCOPED_TRACE(odometry_first ? "odometry first" : "timer first");
      SCOPED_TRACE(landed ? "landed before deadline" : "timeout");
      auto node = droneOverAFloor("drone_home_clock_start", 1.0);
      setHomeWaitNodeTime(*node, 0.0);
      rclcpp::executors::SingleThreadedExecutor executor;
      executor.add_node(node);
      testing::internal::CaptureStderr();
      PlannerNodeTestPeer::acceptOdometry(*node, odometryAt(0, 0, 0.075, 1));
      executor.spin_some();
      EXPECT_EQ(PlannerNodeTestPeer::globalVertices(*node), 0);
      setHomeWaitNodeTime(*node, 101.0);
      if (odometry_first) {
        PlannerNodeTestPeer::acceptOdometry(*node, odometryAt(0, 0, 0.075, 2));
      }
      executor.spin_some();
      EXPECT_EQ(PlannerNodeTestPeer::globalVertices(*node), 0);
      setHomeWaitNodeTime(*node, 105.99);
      executor.spin_some();
      EXPECT_EQ(PlannerNodeTestPeer::globalVertices(*node), 0);
      if (landed) PlannerNodeTestPeer::setFlightState(*node, "landed");
      setHomeWaitNodeTime(*node, 106.0);
      executor.spin_some();
      EXPECT_NEAR(PlannerNodeTestPeer::globalVertexState(*node, 0).z(),
                  landed ? 1.075 : 0.075, 1e-9);
      const std::string log = testing::internal::GetCapturedStderr();
      const auto warning = log.find("timed out waiting for");
      if (landed) {
        EXPECT_EQ(warning, std::string::npos) << log;
      } else {
        EXPECT_NE(warning, std::string::npos) << log;
        if (warning != std::string::npos) {
          EXPECT_NE(log.rfind("WARN", warning), std::string::npos);
          EXPECT_NE(log.substr(warning).find("/flight_state"), std::string::npos);
          EXPECT_EQ(log.find("timed out waiting for", warning + 1),
                    std::string::npos);
        }
      }
    }
  }
}

TEST_F(PlannerNodeTest, BackgroundWorkWaitsForFlightStateAndResumesAfterRelease) {
  auto node = makeNode("drone_wait_background", "world",
                      {rclcpp::Parameter("aerial_home_height_m", 1.0),
                       rclcpp::Parameter("neighbour_offsets",
                                         std::vector<double>{2, 0, 0, 0})});
  PlannerNodeTestPeer::setAerialRobot(*node);
  PlannerNodeTestPeer::observeFloor(*node, -1.5, 6.0, -1.5, 1.5);
  PlannerNodeTestPeer::observeFreeBox(*node, {2.25, 0, 1.2}, {7.5, 3, 1.6});
  auto peer = makeNode("home_wait_peer", "world",
                      {rclcpp::Parameter("PlanningParams.robot_id", 2)});
  PlannerNodeTestPeer::setAerialRobot(*peer);
  const int root = PlannerNodeTestPeer::addGlobalVertex(*peer, 2, 1, 0, 0.4, {});
  PlannerNodeTestPeer::addGlobalVertex(*peer, 2, 1.5, 0, 0.4, {root});
  const auto incoming = PlannerNodeTestPeer::ownGraph(*peer);
  setHomeWaitNodeTime(*node, 10.0);
  PlannerNodeTestPeer::acceptOdometry(*node, odometryAt(0, 0, 0.4, 1));
  PlannerNodeTestPeer::hearPeer(*node, 2);

  PlannerNodeTestPeer::fleetTick(*node, 10.0);
  PlannerNodeTestPeer::fleetTick(*node, 11.1);
  EXPECT_FALSE(PlannerNodeTestPeer::fleetHasAward(*node));
  PlannerNodeTestPeer::expandForHomeWaitTest(*node);
  EXPECT_EQ(PlannerNodeTestPeer::expansionMapRevision(*node), 0u);
  EXPECT_EQ(PlannerNodeTestPeer::mergeIntoTwoVertexRoadmap(*node, incoming), 0);
  EXPECT_EQ(PlannerNodeTestPeer::globalVertices(*node), 0);

  setHomeWaitNodeTime(*node, 12.0);
  PlannerNodeTestPeer::setFlightState(*node, "flying");
  PlannerNodeTestPeer::hearPeer(*node, 2);
  PlannerNodeTestPeer::fleetTick(*node, 12.0);
  PlannerNodeTestPeer::fleetTick(*node, 13.1);
  EXPECT_TRUE(PlannerNodeTestPeer::fleetHasAward(*node));
  PlannerNodeTestPeer::expandForHomeWaitTest(*node);
  EXPECT_GT(PlannerNodeTestPeer::expansionMapRevision(*node), 0u);
  EXPECT_GT(PlannerNodeTestPeer::mergeIntoTwoVertexRoadmap(*node, incoming), 0);
}

TEST_F(PlannerNodeTest, ALandedStateAfterTheDeadlineSeedsOnTheTimeoutThenReRoots) {
  auto node = droneOverAFloor("drone_late_state_before_timer", 1.0);
  setHomeWaitNodeTime(*node, 10.0);
  PlannerNodeTestPeer::acceptOdometry(*node, odometryAt(0, 0, 0.4, 1));
  setHomeWaitNodeTime(*node, 15.0);
  // Deliberately do not spin the executor: the state handler wins the mutex
  // after the deadline. Home is seeded on the timeout first, unlifted, and
  // then re-rooted by the late "landed" over the unmoved drone.
  PlannerNodeTestPeer::setFlightState(*node, "landed");
  EXPECT_NEAR(PlannerNodeTestPeer::globalVertexState(*node, 0).z(), 1.4, 1e-9);
  EXPECT_EQ(PlannerNodeTestPeer::homeReroots(*node), 1);
}

TEST_F(PlannerNodeTest, TheHomeFlightStateWaitMustBeFiniteAndNonNegative) {
  for (const double wait_s : {-1.0, std::nan(""),
                              std::numeric_limits<double>::infinity()}) {
    EXPECT_THROW(makeNode("invalid_home_state_wait", "world",
                          {rclcpp::Parameter("aerial_home_state_wait_s", wait_s)}),
                 std::invalid_argument);
  }
}

TEST_F(PlannerNodeTest, RobotsWithoutAnAerialAnchorSeedWithoutFlightState) {
  for (const bool aerial : {false, true}) {
    SCOPED_TRACE(aerial);
    auto node = makeNode("no_anchor_wait", "world",
                        {rclcpp::Parameter("aerial_home_height_m",
                                            aerial ? 0.0 : 1.0)});
    if (aerial) PlannerNodeTestPeer::setAerialRobot(*node);
    PlannerNodeTestPeer::acceptOdometry(*node, odometryAt(0, 0, 0.075, 1));
    EXPECT_EQ(PlannerNodeTestPeer::globalVertices(*node), 1);
    EXPECT_TRUE(PlannerNodeTestPeer::globalVertexState(*node, 0).allFinite());
    if (aerial) {
      EXPECT_NEAR(PlannerNodeTestPeer::globalVertexState(*node, 0).z(), 0.075,
                  1e-9);
    }
  }
}

TEST_F(PlannerNodeTest, PlanRequestsDoNotPlanWhileWaitingForFlightState) {
  auto node = droneOverAFloor("drone_wait_plan", 1.0);
  PlannerNodeTestPeer::serveMap(*node, "component:test", 0);
  auto source = std::make_unique<TrajectoryInMemory>();
  source->trajectory = keyframesAlongX(0.0, 4.0);
  PlannerNodeTestPeer::setKeyframeSource(*node, std::move(source));
  setHomeWaitNodeTime(*node, 10.0);
  PlannerNodeTestPeer::acceptOdometry(*node, odometryAt(0, 0, 0.4, 1));
  auto plan = std::make_shared<mgg_msgs::srv::PlannerSrv::Response>();
  testing::internal::CaptureStderr();
  PlannerNodeTestPeer::plan(*node, plan);
  const std::string log = testing::internal::GetCapturedStderr();
  EXPECT_EQ(plan->status, PlannerNode::kStatusNotReady);
  EXPECT_TRUE(plan->path.empty());
  EXPECT_NE(log.find("waiting for flight_state"), std::string::npos) << log;
  for (const auto objective : {mgg_msgs::srv::PlanObjective::Request::NAVIGATE,
                               mgg_msgs::srv::PlanObjective::Request::RETURN_HOME}) {
    auto request = std::make_shared<mgg_msgs::srv::PlanObjective::Request>();
    request->objective = objective;
    request->goal.position.x = 1.0;
    request->goal.position.z = 0.4;
    request->goal.orientation.w = 1.0;
    auto route = std::make_shared<mgg_msgs::srv::PlanObjective::Response>();
    PlannerNodeTestPeer::objective(*node, request, route);
    EXPECT_EQ(route->status, mgg_msgs::srv::PlanObjective::Response::BLOCKED);
    EXPECT_TRUE(route->path.empty());
    EXPECT_EQ(route->reason, "waiting for flight_state");
  }
  EXPECT_EQ(PlannerNodeTestPeer::globalVertices(*node), 0);
  EXPECT_EQ(PlannerNodeTestPeer::roadmapRebuilds(*node), 0);
}

TEST_F(PlannerNodeTest, ADronesPadStartAnchorsHomeWhereItFliesSoReachIsUsable) {
  // Review r0, P1: a drone's home, seeded on the pad, has its box in the
  // floor; no edge joins it, every cluster is unreachable from home, and a
  // finite reach leaves the drone no candidate. With aerial_home_height_m,
  // a drone SwarmDeck reports landed when home is seeded has its home that
  // high over it, where it takes off to, and its flight links there.
  for (const double anchor : {0.0, 1.0}) {
    SCOPED_TRACE(anchor);
    auto node = droneOverAFloor(
        "drone_pad_home_" + std::to_string(int(anchor * 10)), anchor);
    PlannerNodeTestPeer::setFlightState(*node, "landed");
    PlannerNodeTestPeer::acceptOdometry(*node, odometryAt(0.0, 0.0, 0.075, 1));
    const mgg::StateVec home = PlannerNodeTestPeer::globalVertexState(*node, 0);
    EXPECT_NEAR(home.x(), 0.0, 1e-9);
    EXPECT_NEAR(home.z(), 0.075 + anchor, 1e-9);
    PlannerNodeTestPeer::setFlightState(*node, "flying");
    int stamp = 2;
    PlannerNodeTestPeer::acceptOdometry(*node,
                                        odometryAt(0.0, 0.0, 1.075, stamp++));
    for (double x = 0.5; x <= 4.0 + 1e-9; x += 0.5) {
      PlannerNodeTestPeer::acceptOdometry(*node,
                                          odometryAt(x, 0.0, 1.075, stamp++));
    }
    const int far = PlannerNodeTestPeer::globalVertexAt(*node, 4.0, 0.0);
    if (anchor == 0.0) {
      EXPECT_EQ(PlannerNodeTestPeer::globalVertices(*node), 1);
      continue;
    }
    ASSERT_GE(far, 0);
    PlannerNodeTestPeer::markGlobalFrontier(*node, far);
    PlannerNodeTestPeer::setTour(*node, true, 0.0);
    PlannerNodeTestPeer::solveTourOnEveryChange(*node);
    PlannerNodeTestPeer::setFlightReach(*node, 20.0);
    EXPECT_NE(PlannerNodeTestPeer::refreshTour(*node), mgg::kNoCluster);
  }
}

TEST_F(PlannerNodeTest, ADronesHomeIsLiftedOnlyWhenSwarmDeckSaysItIsLanded) {
  // Review r1, P1: at rest and low is not landed. A drone hovering 0.4 m
  // over the floor, or standing where the map has seen nothing, gave no
  // evidence of the pad and had its home lifted into the air. Only the
  // flight state SwarmDeck publishes, landed when home is seeded, lifts
  // it; after a zero-length wait without one, or with any other state,
  // home is where the drone is.
  struct Case {
    const char* name;
    std::optional<std::string> state;
    double z;
    bool observed;
    bool lifted;
  };
  const std::vector<Case> cases{
      {"landed", std::string("landed"), 0.075, true, true},
      {"no_state_on_the_pad", std::nullopt, 0.075, true, false},
      {"low_hover", std::string("flying"), 0.4, true, false},
      {"low_hover_no_state", std::nullopt, 0.4, true, false},
      {"unknown_map", std::nullopt, 0.075, false, false},
      {"restart_while_flying", std::string("flying"), 1.3, true, false},
  };
  for (const Case& c : cases) {
    SCOPED_TRACE(c.name);
    auto node = droneOverAFloor(std::string("drone_home_") + c.name, 1.0,
                                c.observed, 0.0);
    if (c.state) PlannerNodeTestPeer::setFlightState(*node, *c.state);
    PlannerNodeTestPeer::acceptOdometry(*node, odometryAt(0.0, 0.0, c.z, 1));
    EXPECT_NEAR(PlannerNodeTestPeer::globalVertexState(*node, 0).z(),
                c.z + (c.lifted ? 1.0 : 0.0), 1e-9);
  }
  // Landed reported after home was seeded on the timeout, the drone not
  // moved since: re-rooted once, as a timely state would have seeded it.
  auto late = droneOverAFloor("drone_home_landed_late", 1.0, true, 0.0);
  PlannerNodeTestPeer::acceptOdometry(*late, odometryAt(0.0, 0.0, 0.075, 1));
  PlannerNodeTestPeer::setFlightState(*late, "landed");
  PlannerNodeTestPeer::acceptOdometry(*late, odometryAt(0.0, 0.0, 0.075, 2));
  EXPECT_NEAR(PlannerNodeTestPeer::globalVertexState(*late, 0).z(), 1.075,
              1e-9);
  PlannerNodeTestPeer::setFlightState(*late, "flying");
  PlannerNodeTestPeer::setFlightState(*late, "landed");
  EXPECT_NEAR(PlannerNodeTestPeer::globalVertexState(*late, 0).z(), 1.075,
              1e-9);
  EXPECT_EQ(PlannerNodeTestPeer::homeReroots(*late), 1);
  // Not when the first state is not "landed", nor when the drone moved
  // since home was seeded (it may have landed anywhere), nor for a home
  // seeded with a state (a restart in flight), nor without an anchor.
  struct Late {
    const char* name;
    std::vector<std::string> states;
    Eigen::Vector3d at_state;
    bool state_before_seed;
    double anchor;
  };
  for (const Late& c : std::vector<Late>{
           {"first_flying", {"flying", "landed"}, {0.0, 0.0, 0.075}, false, 1.0},
           {"moved_across", {"landed"}, {0.6, 0.0, 0.075}, false, 1.0},
           {"moved_down", {"landed"}, {0.0, 0.0, 0.075}, false, 1.0},
           {"seeded_flying", {"landed"}, {0.0, 0.0, 1.3}, true, 1.0},
           {"no_anchor", {"landed"}, {0.0, 0.0, 0.075}, false, 0.0}}) {
    SCOPED_TRACE(c.name);
    auto node = droneOverAFloor(std::string("drone_home_not_rerooted_") +
                                    c.name, c.anchor, true, 0.0);
    if (c.state_before_seed) PlannerNodeTestPeer::setFlightState(*node, "flying");
    const double seed_z = std::string(c.name) == "moved_down" ? 1.3 : c.at_state.z();
    PlannerNodeTestPeer::acceptOdometry(*node, odometryAt(0.0, 0.0, seed_z, 1));
    PlannerNodeTestPeer::acceptOdometry(
        *node, odometryAt(c.at_state.x(), c.at_state.y(), c.at_state.z(), 2));
    for (const std::string& state : c.states) {
      PlannerNodeTestPeer::setFlightState(*node, state);
    }
    EXPECT_NEAR(PlannerNodeTestPeer::globalVertexState(*node, 0).z(), seed_z,
                1e-9);
    EXPECT_EQ(PlannerNodeTestPeer::homeReroots(*node), 0);
  }
}

TEST_F(PlannerNodeTest, ALateLandedStateReRootsTheTimedOutHomeSoTheTourSelects) {
  // drone-r3 (mgg.log M:120, 129, 135, 500 to 503): flight_state arrived
  // after the wait timed out; home stayed on the pad, alone in its
  // component, and 387 own clusters failed the battery reach cap with the
  // battery full: 149 of 152 plans had "tour: no cluster". The late
  // "landed" re-roots home at take-off height, where the flight links.
  auto node = droneOverAFloor("drone_late_landed_tour", 1.0, true, 0.0);
  PlannerNodeTestPeer::acceptOdometry(*node, odometryAt(0.0, 0.0, 0.075, 1));
  EXPECT_NEAR(PlannerNodeTestPeer::globalVertexState(*node, 0).z(), 0.075,
              1e-9);
  PlannerNodeTestPeer::setFlightState(*node, "landed");
  const mgg::StateVec home = PlannerNodeTestPeer::globalVertexState(*node, 0);
  EXPECT_NEAR(home.x(), 0.0, 1e-9);
  EXPECT_NEAR(home.z(), 1.075, 1e-9);
  PlannerNodeTestPeer::setFlightState(*node, "flying");
  int stamp = 2;
  PlannerNodeTestPeer::acceptOdometry(*node, odometryAt(0.0, 0.0, 1.075, stamp++));
  for (double x = 0.5; x <= 4.0 + 1e-9; x += 0.5) {
    PlannerNodeTestPeer::acceptOdometry(*node, odometryAt(x, 0.0, 1.075, stamp++));
  }
  const int far = PlannerNodeTestPeer::globalVertexAt(*node, 4.0, 0.0);
  ASSERT_GE(far, 0);
  PlannerNodeTestPeer::markGlobalFrontier(*node, far);
  PlannerNodeTestPeer::setTour(*node, true, 0.0);
  PlannerNodeTestPeer::solveTourOnEveryChange(*node);
  PlannerNodeTestPeer::setFlightReach(*node, 20.0);
  EXPECT_NE(PlannerNodeTestPeer::refreshTour(*node), mgg::kNoCluster);
  EXPECT_EQ(PlannerNodeTestPeer::homeLinkStatus(*node), "connected");
}

TEST_F(PlannerNodeTest, ADronesRebuiltHomeIsLiftedAsItsSeedWas) {
  // The keyframe rebuild makes the first keyframe home. It is lifted when
  // home was seeded landed, and only then: a first keyframe recorded low
  // and moving, or a planner restarted in flight (whose keyframes may start
  // on the pad, recorded before it started), keeps it where it is.
  struct Case {
    const char* name;
    const char* state;
    double first_z;  // the first keyframe's and first odometry's height
    Eigen::Vector3d first_odometry;
    double speed;
    double home_z;
  };
  const std::vector<Case> cases{
      {"landed", "landed", 0.075, {0.0, 0.0, 0.075}, 0.0, 1.075},
      {"moving_first_keyframe", "flying", 0.3, {0.0, 0.0, 0.3}, 1.0, 0.3},
      {"restarted_in_flight", "flying", 0.075, {4.0, 0.0, 1.3}, 0.0, 0.075},
  };
  for (const Case& c : cases) {
    SCOPED_TRACE(c.name);
    auto node = droneOverAFloor(std::string("drone_rebuilt_home_") + c.name,
                                1.0);
    PlannerNodeTestPeer::serveMap(*node, "component:test", 0);
    auto source = std::make_unique<TrajectoryInMemory>();
    source->trajectory = keyframesAlongX(0.0, 4.0);
    for (Eigen::Isometry3d& pose : source->trajectory.poses) {
      pose.translation().z() = c.first_z;
    }
    PlannerNodeTestPeer::setKeyframeSource(*node, std::move(source));
    PlannerNodeTestPeer::setFlightState(*node, c.state);
    PlannerNodeTestPeer::acceptOdometry(
        *node, odometryAt(c.first_odometry.x(), c.first_odometry.y(),
                          c.first_odometry.z(), 1, c.speed));
    ASSERT_EQ(PlannerNodeTestPeer::roadmapRebuilds(*node), 1);
    const mgg::StateVec home = PlannerNodeTestPeer::globalVertexState(*node, 0);
    EXPECT_NEAR(home.x(), 0.0, 1e-9);
    EXPECT_NEAR(home.z(), c.home_z, 1e-9);
  }
}

TEST_F(PlannerNodeTest, ADronesRebuildReadsTheGraphSolutionItIsGivenAndLiftsItsPad) {
  // Run 10's explicit keyframe source with the drone's home anchor. As
  // SwarmDeck deploys it, map.mola.peer_root is the robot's planning
  // product, <peer>/planning, and roadmap_rebuild.graph_solution and
  // roadmap_rebuild.robot_id name the file the bridge writes and the robot.
  // A drone reported landed seeds home aerial_home_height_m over its pad;
  // the rebuild its seed starts reads the given file, and lifts the first
  // keyframe, on the pad, to the same home.
  const std::filesystem::path peer =
      std::filesystem::temp_directory_path() /
      ("mgg_drone_graph_solution_" + std::to_string(::getpid())) / "robot_1";
  std::filesystem::remove_all(peer.parent_path());
  std::filesystem::create_directories(peer / "planning");
  const std::string file = (peer / "graph_solution.json").string();
  {
    std::ostringstream poses;
    for (int i = 0; i <= 8; ++i) {
      if (i > 0) poses << ", ";
      poses << R"({"keyframe_id": {"robot_id": "robot_1", "session_id": "s", )"
            << R"("seq": )" << i << R"(}, "T_component_keyframe": )"
            << "[[1, 0, 0, " << 0.5 * i << "], [0, 1, 0, 0], [0, 0, 1, "
            << (i == 0 ? 0.075 : 0.4) << "], [0, 0, 0, 1]]}";
    }
    std::ofstream(file)
        << R"({"schema": "swarmdeck.pose-snapshot.v1", "solution": {)"
        << R"("revision": {"component_id": "component:test", "epoch": 1, )"
        << R"("revision": 1}, "poses": [)" << poses.str() << "]}}";
  }
  rclcpp::NodeOptions options;
  options.arguments({"--ros-args", "-r", "__node:=drone_given_graph_solution"});
  options.parameter_overrides(
      {rclcpp::Parameter("map.backend", "mola_snapshot"),
       rclcpp::Parameter("map.mola.peer_root", (peer / "planning").string()),
       rclcpp::Parameter("PlanningParams.global_frame_id", "world"),
       rclcpp::Parameter("roadmap_rebuild.graph_solution", file),
       rclcpp::Parameter("roadmap_rebuild.robot_id", "robot_1"),
       rclcpp::Parameter("aerial_home_height_m", 1.0)});
  options.automatically_declare_parameters_from_overrides(true);
  auto node = std::make_shared<PlannerNode>(options);
  PlannerNodeTestPeer::configureGroundRobot(*node);
  PlannerNodeTestPeer::setAerialRobot(*node);
  MolaFloorProduct product(-1.5, 6.0, -1.5, 1.5);
  PlannerNodeTestPeer::useMolaMap(*node, product.serve());
  PlannerNodeTestPeer::serveMap(*node, "component:test", 1);

  PlannerNodeTestPeer::setFlightState(*node, "landed");
  PlannerNodeTestPeer::acceptOdometry(*node, odometryAt(0.0, 0.0, 0.075, 1));
  EXPECT_EQ(PlannerNodeTestPeer::keyframeReadErrorsLogged(*node), 0);
  ASSERT_EQ(PlannerNodeTestPeer::roadmapRebuilds(*node), 1);
  const mgg::StateVec home = PlannerNodeTestPeer::globalVertexState(*node, 0);
  EXPECT_NEAR(home.x(), 0.0, 1e-9);
  EXPECT_NEAR(home.z(), 1.075, 1e-9);
  EXPECT_TRUE(PlannerNodeTestPeer::hasGlobalVertexNear(*node, 4.0, 0.0, 0.3));
  std::filesystem::remove_all(peer.parent_path());
}

TEST_F(PlannerNodeTest, ADronesRebuildJudgesHomeByTheRoutesItsGraphHas) {
  // Review r0, P1: whether home reaches a place is what a route over the
  // graph finds. Through a peer's vertex it does, though no edge of this
  // robot's joins them: a rebuild cutting home off is refused. Across an
  // edge a no-go zone blocks it does not: a rebuild dropping that place
  // takes nothing a route had.
  auto bridged = makeNode("drone_rebuild_peer_bridge");
  PlannerNodeTestPeer::setAerialRobot(*bridged);
  PlannerNodeTestPeer::observeFloor(*bridged, -1.5, 6.0, -1.5, 1.5);
  PlannerNodeTestPeer::acceptOdometry(*bridged, odometryAt(0.0, 0.0, 0.4, 1));
  const int peer =
      PlannerNodeTestPeer::addGlobalVertex(*bridged, 7, 0.5, 0.0, 0.4, {0});
  int previous = PlannerNodeTestPeer::addGlobalVertex(*bridged, 1, 1.0, 0.0,
                                                      0.4, {peer});
  for (double x = 1.5; x <= 4.0 + 1e-9; x += 0.5) {
    previous = PlannerNodeTestPeer::addGlobalVertex(*bridged, 1, x, 0.0, 0.4,
                                                    {previous});
  }
  PlannerNodeTestPeer::observeWallAlongY(*bridged, -1.5, 1.5, 0.25);
  PlannerNodeTestPeer::serveMap(*bridged, "component:test", 0);
  auto source = std::make_unique<TrajectoryInMemory>();
  source->trajectory = keyframesAlongX(0.0, 4.0);
  for (Eigen::Isometry3d& pose : source->trajectory.poses) {
    pose.translation().z() = 0.4;
  }
  PlannerNodeTestPeer::setKeyframeSource(*bridged, std::move(source));
  EXPECT_FALSE(PlannerNodeTestPeer::rebuildRoadmap(
      *bridged, PlannerNode::RoadmapRebuildTrigger::kPathUnlinkable));
  EXPECT_EQ(PlannerNodeTestPeer::roadmapRebuildsRefused(*bridged), 1);

  // The track at 2.25 is split by a wall now, but a no-go zone there
  // already cut the graph's routes beyond 1.5 off from home.
  auto blocked = connectedGraphAndAWallAcrossTheTrack(
      "drone_rebuild_blocked_edge", 2.25, true);
  PlannerNodeTestPeer::receiveNoGoZones(*blocked, "world", {{2.25, 0.0}});
  EXPECT_TRUE(PlannerNodeTestPeer::rebuildRoadmap(
      *blocked, PlannerNode::RoadmapRebuildTrigger::kPathUnlinkable));
  EXPECT_EQ(PlannerNodeTestPeer::roadmapRebuildsRefused(*blocked), 0);
}

/// Odometry at (x, y, z) facing `yaw`, stamped `stamp_s` to the nanosecond.
nav_msgs::msg::Odometry::SharedPtr flownOdometry(double x, double y, double z,
                                                 double yaw, double stamp_s) {
  auto msg = std::make_shared<nav_msgs::msg::Odometry>();
  const std::int64_t ns = std::llround(stamp_s * 1e9);
  msg->header.stamp.sec = static_cast<std::int32_t>(ns / 1000000000);
  msg->header.stamp.nanosec = static_cast<std::uint32_t>(ns % 1000000000);
  msg->pose.pose.position.x = x;
  msg->pose.pose.position.y = y;
  msg->pose.pose.position.z = z;
  msg->pose.pose.orientation.z = std::sin(yaw / 2.0);
  msg->pose.pose.orientation.w = std::cos(yaw / 2.0);
  return msg;
}

/// Flies the drone from `from` to `to` at 1 m/s, an odometry message every
/// `step` metres, facing the way it flies; returns the last stamp.
double flyStraight(PlannerNode& node, const Eigen::Vector3d& from,
                   const Eigen::Vector3d& to, double stamp_s,
                   double step = 0.25) {
  const Eigen::Vector3d leg = to - from;
  const double yaw = std::atan2(leg.y(), leg.x());
  const int steps = std::max(1, static_cast<int>(std::round(leg.norm() / step)));
  for (int k = 1; k <= steps; ++k) {
    const Eigen::Vector3d p = from + leg * k / steps;
    stamp_s += leg.norm() / steps;
    PlannerNodeTestPeer::acceptOdometry(
        node, flownOdometry(p.x(), p.y(), p.z(), yaw, stamp_s));
  }
  return stamp_s;
}

/// Return Home to `home`, on the map `component` at `epoch` (none named:
/// a cloud map).
std::shared_ptr<mgg_msgs::srv::PlanObjective::Response> returnHomeTo(
    PlannerNode& node, const mgg::StateVec& home,
    const std::string& component = "", std::uint64_t epoch = 0) {
  auto request = std::make_shared<mgg_msgs::srv::PlanObjective::Request>();
  request->objective = mgg_msgs::srv::PlanObjective::Request::RETURN_HOME;
  request->component_id = component;
  request->map_epoch = epoch;
  request->goal.position.x = home.x();
  request->goal.position.y = home.y();
  request->goal.position.z = home.z();
  request->goal.orientation.w = 1.0;
  auto response = std::make_shared<mgg_msgs::srv::PlanObjective::Response>();
  PlannerNodeTestPeer::objective(node, request, response);
  return response;
}

/// Serves `request` from `map` and waits until it is the request in force.
void serveRequest(mgg::MolaMap& map, const mgg::MolaSnapshotRequest& request) {
  map.requestSnapshot(request);
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(2);
  const auto served = [&map, &request]() {
    const auto active = map.activeRequest();
    return active && active->epoch == request.epoch &&
           active->component_from_navigation.matrix().isApprox(
               request.component_from_navigation.matrix(), 1e-12);
  };
  while (!served() && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  ASSERT_TRUE(served()) << map.lastError();
}

TEST_F(PlannerNodeTest, FlownPendingStaysBoundedWhileTheMapIsUnavailable) {
  auto node = makeNode("flown_map_outage");
  PlannerNodeTestPeer::setAerialRobot(*node);
  PlannerNodeTestPeer::observeFreeBox(*node, {0, 0, 1}, {4, 4, 2});
  PlannerNodeTestPeer::acceptOdometry(*node, flownOdometry(0, 0, 1, 0, 1));
  ASSERT_EQ(PlannerNodeTestPeer::globalVertices(*node), 1);
  PlannerNodeTestPeer::withdrawSceneMap(*node);
  // Fast sampling exercises the count limit before the age limit.
  for (int i = 1; i <= 50; ++i) {
    PlannerNodeTestPeer::acceptOdometry(
        *node, flownOdometry(i, 0, 1, 0, 1 + i * 0.1));
  }
  EXPECT_LE(PlannerNodeTestPeer::flownTrail(*node).pending.size(), 20u);
  EXPECT_EQ(PlannerNodeTestPeer::flownTrail(*node).head_vertex_id, -1);
  // Hovering takes no new sample, but must still expire the queue.
  PlannerNodeTestPeer::acceptOdometry(*node, flownOdometry(50, 0, 1, 0, 20));
  EXPECT_TRUE(PlannerNodeTestPeer::flownTrail(*node).pending.empty());
  PlannerNodeTestPeer::observeFreeBox(*node, {25, 0, 1}, {54, 4, 2});
  PlannerNodeTestPeer::acceptOdometry(*node, flownOdometry(50, 0, 1, 0, 21));
  EXPECT_TRUE(PlannerNodeTestPeer::flownTrail(*node).pending.empty());
  EXPECT_EQ(PlannerNodeTestPeer::globalVertices(*node), 1);
}

TEST_F(PlannerNodeTest, ADroneTeleoperatedAwayReturnsHomeOverWhereItFlew) {
  // mgg-flown (SubT 2026-10-03, robot_4): teleoperated away from where it
  // had explored, out of its local lattice, the drone was refused Return
  // Home 304 times ("none onto the robot's roadmap"): its global graph grew
  // from exploration paths only. The map lags the flight (the snapshot is
  // 0.6 to 3.6 s behind odometry), so here each corridor is observed only
  // once the drone is past it; round the corner, the line from the old
  // graph to the drone runs through rock never observed.
  auto node = makeNode("flown_return_home");
  PlannerNodeTestPeer::setAerialRobot(*node);
  const double z = 1.0;
  PlannerNodeTestPeer::observeFreeBox(*node, {2.0, 0.0, z}, {6.0, 2.0, 1.0});
  double stamp = 1.0;
  PlannerNodeTestPeer::acceptOdometry(*node,
                                      flownOdometry(0.0, 0.0, z, 0.0, stamp));
  ASSERT_EQ(PlannerNodeTestPeer::globalVertices(*node), 1);
  // Its exploration graph, home to (3, 0).
  PlannerNodeTestPeer::addGlobalChainToFrontier(
      *node, {{0.5, 0.0}, {1.0, 0.0}, {1.5, 0.0}, {2.0, 0.0}, {2.5, 0.0},
              {3.0, 0.0}});
  // Teleoperated 12 m along x, then 8 m round a corner along y.
  stamp = flyStraight(*node, {0.0, 0.0, z}, {12.0, 0.0, z}, stamp);
  PlannerNodeTestPeer::observeFreeBox(*node, {9.0, 0.0, z}, {8.0, 2.0, 1.0});
  stamp = flyStraight(*node, {12.0, 0.0, z}, {12.0, 8.0, z}, stamp);
  PlannerNodeTestPeer::observeFreeBox(*node, {12.0, 4.5, z}, {2.0, 9.0, 1.0});
  stamp += 0.25;
  PlannerNodeTestPeer::acceptOdometry(
      *node, flownOdometry(12.0, 8.0, z, M_PI / 2.0, stamp));
  // Breadcrumbs along both corridors, joined to home.
  EXPECT_TRUE(PlannerNodeTestPeer::hasGlobalVertexNear(*node, 12.0, 4.0, 0.3));
  EXPECT_TRUE(PlannerNodeTestPeer::globalGraphRoutes(*node, {0.0, 0.0},
                                                     {12.0, 8.0}));

  const auto response = returnHomeTo(*node, mgg::StateVec(0.0, 0.0, z, 0.0));
  ASSERT_EQ(response->status,
            mgg_msgs::srv::PlanObjective::Response::SUCCEEDED)
      << response->reason;
  ASSERT_GE(response->path.size(), 2u);
  EXPECT_NEAR(response->path.front().position.x, 12.0, 0.6);
  EXPECT_NEAR(response->path.front().position.y, 8.0, 0.6);
  EXPECT_NEAR(response->path.back().position.x, 0.0, 1e-3);
  EXPECT_NEAR(response->path.back().position.y, 0.0, 1e-3);
  // Back the way it flew: never through the rock inside the corner.
  for (const auto& pose : response->path) {
    EXPECT_TRUE(pose.position.x >= 10.9 || std::abs(pose.position.y) <= 1.1)
        << pose.position.x << ", " << pose.position.y;
  }
  // Navigate departs from where the drone is too, to a goal on its way.
  auto navigate = std::make_shared<mgg_msgs::srv::PlanObjective::Request>();
  navigate->objective = mgg_msgs::srv::PlanObjective::Request::NAVIGATE;
  navigate->goal.position.x = 7.0;
  navigate->goal.position.z = z;
  navigate->goal.orientation.w = 1.0;
  auto navigated = std::make_shared<mgg_msgs::srv::PlanObjective::Response>();
  PlannerNodeTestPeer::objective(*node, navigate, navigated);
  ASSERT_EQ(navigated->status,
            mgg_msgs::srv::PlanObjective::Response::SUCCEEDED)
      << navigated->reason;
  EXPECT_NEAR(navigated->path.front().position.y, 8.0, 0.6);
  EXPECT_NEAR(navigated->path.back().position.x, 7.0, 1e-3);
  for (const auto& pose : navigated->path) {
    EXPECT_TRUE(pose.position.x >= 10.9 || std::abs(pose.position.y) <= 1.1)
        << pose.position.x << ", " << pose.position.y;
  }
}

TEST_F(PlannerNodeTest, MapCorrectionsMoveTheDronesGraphWithTheMapInsteadOfWipingIt) {
  // mgg-flown evidence: robot_4's global graph was wiped and reseeded where
  // the drone hovered seven times in one session, each time C-SLAM
  // corrected component_from_navigation (same component, same epoch;
  // mapvalid m8 reset on it). The map is the same map, placed anew: the
  // graph and the flown trail move with it, and Return Home still routes
  // to the home the caller sends through the current correction. Another
  // epoch is another map, and still starts the graph again.
  auto node = makeNode("flown_map_corrections");
  PlannerNodeTestPeer::setAerialRobot(*node);
  MolaFloorProduct product(-1, 10, -1, 1);
  auto provider = product.serve();
  auto* map = provider.get();
  PlannerNodeTestPeer::useMolaMap(*node, std::move(provider));
  const double z = 0.4;
  double stamp = 1.0;
  PlannerNodeTestPeer::acceptOdometry(*node,
                                      flownOdometry(0.0, 0.0, z, 0.0, stamp));
  ASSERT_EQ(PlannerNodeTestPeer::globalVertices(*node), 1);
  stamp = flyStraight(*node, {0.0, 0.0, z}, {2.0, 0.0, z}, stamp);
  ASSERT_GT(PlannerNodeTestPeer::globalVertices(*node), 2);
  double x = 2.0;
  double served_x = 0.0;
  for (int k = 1; k <= 7; ++k) {
    SCOPED_TRACE(k);
    // Corrected by a voxel and back, in turn.
    const double corrected_x = k % 2 == 1 ? 0.2 : 0.0;
    auto corrected = product.request();
    corrected.component_from_navigation.translation().x() = corrected_x;
    const int vertices = PlannerNodeTestPeer::globalVertices(*node);
    const mgg::StateVec home = PlannerNodeTestPeer::globalVertexState(*node, 0);
    serveRequest(*map, corrected);
    stamp += 0.25;
    PlannerNodeTestPeer::acceptOdometry(*node,
                                        flownOdometry(x, 0.0, z, 0.0, stamp));
    // p_component = T_old p_old = T_new p_new.
    EXPECT_GE(PlannerNodeTestPeer::globalVertices(*node), vertices);
    EXPECT_NEAR(PlannerNodeTestPeer::globalVertexState(*node, 0).x(),
                home.x() + served_x - corrected_x, 1e-9);
    EXPECT_NEAR(PlannerNodeTestPeer::globalVertexState(*node, 0).z(),
                home.z(), 1e-9);
    served_x = corrected_x;
    stamp = flyStraight(*node, {x, 0.0, z}, {x + 0.75, 0.0, z}, stamp);
    x += 0.75;
  }
  // Home, as the caller sends it: through the correction in force.
  const mgg::StateVec home = PlannerNodeTestPeer::globalVertexState(*node, 0);
  EXPECT_NEAR(home.x(), -served_x, 1e-9);
  EXPECT_TRUE(PlannerNodeTestPeer::globalGraphRoutes(*node, {home.x(), 0.0},
                                                     {x - served_x, 0.0}));
  const auto response = returnHomeTo(*node, home, "component:test", 1);
  ASSERT_EQ(response->status,
            mgg_msgs::srv::PlanObjective::Response::SUCCEEDED)
      << response->reason;
  EXPECT_NEAR(response->path.front().position.x, x, 0.3);
  EXPECT_NEAR(response->path.back().position.x, home.x(), 1e-3);

  // Another epoch: the graph starts again where the drone is.
  MolaFloorProduct next(-1, 10, -1, 1, {}, {}, 2);
  product.publishFrom(next);
  serveRequest(*map, next.request());
  stamp += 0.25;
  PlannerNodeTestPeer::acceptOdometry(*node,
                                      flownOdometry(x, 0.0, z, 0.0, stamp));
  EXPECT_EQ(PlannerNodeTestPeer::globalVertices(*node), 1);
  EXPECT_NEAR(PlannerNodeTestPeer::globalVertexState(*node, 0).x(), x, 1e-9);
}

TEST_F(PlannerNodeTest, ADronesHomeStaysLiftedWhenAnEpochChangeResetsItsGraphInFlight) {
  // mgg-flown evidence (00:57:18): the map's epoch changed in flight; the
  // graph was reseeded where the drone hovered, the seed taking the
  // in-flight state, and the keyframe rebuild then put home back on the
  // pad unlifted, its box in the floor: "home body not observed free",
  // home's component one vertex. Whether home was a pad is decided once.
  auto node = makeNode("flown_home_lift_epoch", "world",
                       {rclcpp::Parameter("aerial_home_height_m", 0.4),
                        rclcpp::Parameter("aerial_home_state_wait_s", 5.0)});
  PlannerNodeTestPeer::setAerialRobot(*node);
  MolaFloorProduct product(-1, 6, -1, 1);
  auto provider = product.serve();
  auto* map = provider.get();
  PlannerNodeTestPeer::useMolaMap(*node, std::move(provider));
  PlannerNodeTestPeer::setRoadmapRebuildInterval(*node, 0.0);
  auto source = std::make_unique<TrajectoryInMemory>();
  source->trajectory = keyframesAlongX(0.0, 4.0);
  source->trajectory.epoch = 2;
  for (std::size_t i = 1; i < source->trajectory.poses.size(); ++i) {
    source->trajectory.poses[i].translation().z() = 0.4;
  }
  PlannerNodeTestPeer::setKeyframeSource(*node, std::move(source));
  PlannerNodeTestPeer::setFlightState(*node, "landed");
  PlannerNodeTestPeer::acceptOdometry(*node, odometryAt(0.0, 0.0, 0.075, 1));
  ASSERT_NEAR(PlannerNodeTestPeer::globalVertexState(*node, 0).z(), 0.475,
              1e-9);
  PlannerNodeTestPeer::setFlightState(*node, "flying");
  double stamp = flyStraight(*node, {0.0, 0.0, 0.4}, {4.0, 0.0, 0.4}, 1.0);
  ASSERT_EQ(PlannerNodeTestPeer::roadmapRebuilds(*node), 0);

  MolaFloorProduct next(-1, 6, -1, 1, {}, {}, 2);
  product.publishFrom(next);
  serveRequest(*map, next.request());
  stamp += 0.25;
  PlannerNodeTestPeer::acceptOdometry(*node,
                                      flownOdometry(4.0, 0.0, 0.4, 0.0, stamp));
  ASSERT_EQ(PlannerNodeTestPeer::roadmapRebuilds(*node), 1);
  const mgg::StateVec home = PlannerNodeTestPeer::globalVertexState(*node, 0);
  EXPECT_NEAR(home.x(), 0.0, 1e-9);
  EXPECT_NEAR(home.z(), 0.475, 1e-9);
}

TEST_F(PlannerNodeTest, AGroundRobotsGraphKeepsTheTrackItWasDrivenAlong) {
  // mgg-flown item 4: a ground robot driven by hand round a corner, out of
  // its local lattice, with no exploration path. Its graph already keeps
  // where it drove: odometry joins it every 0.5 m (rrg.cpp:5247) where the
  // map has the floor; where the map saw the floor only after the robot
  // had passed, Return Home rebuilds the graph from its keyframes, the
  // driven chain (APoseTheGraphCannotReachRebuildsItAndRoutesHome).
  for (const bool lag : {false, true}) {
    SCOPED_TRACE(lag ? "floor seen after the drive" : "floor seen before");
    auto node = makeNode(lag ? "driven_track_lag" : "driven_track");
    PlannerNodeTestPeer::observeFloor(*node, -1.5, 2.5, -1.5, 1.5);
    const auto observe_track = [&node]() {
      PlannerNodeTestPeer::observeFloor(*node, 2.0, 8.5, -0.7, 0.7);
      PlannerNodeTestPeer::observeFloor(*node, 7.3, 8.7, -0.7, 5.5);
    };
    if (!lag) observe_track();
    PlannerNodeTestPeer::acceptOdometry(*node, 0.0, 0.0, 1.0);
    PlannerNodeTestPeer::addGlobalChainToFrontier(*node,
                                                  {{0.5, 0.0}, {1.0, 0.0}});
    double stamp = 2.0;
    for (double x = 0.25; x <= 8.0 + 1e-9; x += 0.25) {
      PlannerNodeTestPeer::acceptOdometryFacing(*node, x, 0.0, 0.0, stamp++);
    }
    for (double y = 0.25; y <= 5.0 + 1e-9; y += 0.25) {
      PlannerNodeTestPeer::acceptOdometryFacing(*node, 8.0, y, M_PI / 2.0,
                                                stamp++);
    }
    if (lag) {
      observe_track();
      PlannerNodeTestPeer::serveMap(*node, "component:test", 0);
      auto source = std::make_unique<TrajectoryInMemory>();
      source->trajectory =
          keyframesAlong({{0.0, 0.0}, {8.0, 0.0}, {8.0, 5.0}});
      PlannerNodeTestPeer::setKeyframeSource(*node, std::move(source));
      PlannerNodeTestPeer::acceptOdometryFacing(*node, 8.0, 5.0, M_PI / 2.0,
                                                stamp++);
    }
    const auto response = returnHome(*node, 0.0, 0.0);
    ASSERT_EQ(response->status,
              mgg_msgs::srv::PlanObjective::Response::SUCCEEDED)
        << response->reason;
    EXPECT_NEAR(response->path.front().position.x, 8.0, 0.3);
    EXPECT_NEAR(response->path.front().position.y, 5.0, 0.3);
    EXPECT_NEAR(response->path.back().position.x, 0.0, 1e-3);
    EXPECT_NEAR(response->path.back().position.y, 0.0, 1e-3);
    EXPECT_EQ(PlannerNodeTestPeer::roadmapRebuilds(*node), lag ? 1 : 0);
    for (const auto& pose : response->path) {
      EXPECT_TRUE(pose.position.x >= 7.2 || std::abs(pose.position.y) <= 0.8)
          << pose.position.x << ", " << pose.position.y;
    }
  }
}

TEST_F(PlannerNodeTest, AClusterBehindTheRobotWithinReachStaysInTheTour) {
  // Review r0, P2: the robot at home faces +x; the frontier is 5 m behind
  // it, so 5 m out and 5 m back. With the tour's heading weight (2) its
  // cost is about 5 + 2 pi, but a reach of 12 m covers the 10 m flown.
  auto node = makeNode("reach_behind_the_robot");
  PlannerNodeTestPeer::observeFloor(*node, -6.0, 1.5, -1.5, 1.5);
  PlannerNodeTestPeer::acceptOdometry(*node, 0.0, 0.0, 1.0);
  PlannerNodeTestPeer::addGlobalChainToFrontier(
      *node, {{-1.0, 0.0}, {-2.0, 0.0}, {-3.0, 0.0}, {-4.0, 0.0}, {-5.0, 0.0}},
      M_PI);
  PlannerNodeTestPeer::setTour(*node, true, 0.0);
  PlannerNodeTestPeer::solveTourOnEveryChange(*node);
  PlannerNodeTestPeer::setFlightReach(*node, 12.0);
  EXPECT_NE(PlannerNodeTestPeer::refreshTour(*node), mgg::kNoCluster);
  PlannerNodeTestPeer::setFlightReach(*node, 9.0);
  EXPECT_EQ(PlannerNodeTestPeer::refreshTour(*node), mgg::kNoCluster);
}

/// Run 12's scene in small: the robot at home facing +x, a frontier 3.5 m
/// ahead and one about 14.4 m off along y = 1, each the frontier end of
/// its own chain of the roadmap from home. `fleet` sets fleet assignment.
std::shared_ptr<PlannerNode> nearAndFarFrontiers(const std::string& name,
                                                 bool fleet, int& near,
                                                 int& far) {
  auto node = makeNode(name, "world",
                       {rclcpp::Parameter("fleet.enabled", fleet)});
  PlannerNodeTestPeer::observeFloor(*node, -1.5, 12.0, -1.5, 2.0);
  PlannerNodeTestPeer::acceptOdometry(*node, 0.0, 0.0, 1.0);
  near = PlannerNodeTestPeer::addGlobalChainToFrontier(
      *node, {{1.0, 0.0}, {2.0, 0.0}, {3.5, 0.0}});
  std::vector<Eigen::Vector2d> chain;
  for (int x = 1; x <= 14; ++x) chain.emplace_back(x, 1.0);
  far = PlannerNodeTestPeer::addGlobalChainToFrontier(*node, chain);
  PlannerNodeTestPeer::setTour(*node, true, 9000.0);
  PlannerNodeTestPeer::solveTourOnEveryChange(*node);
  return node;
}

TEST_F(PlannerNodeTest, V2GroundTourKeepsReachableWorkBelowLegacyValueFloor) {
  int near = -1, far = -1;
  auto node = nearAndFarFrontiers("v2_tour_floor", false, near, far);
  PlannerNodeTestPeer::setGlobalVertexType(*node, near, mgg::VertexType::kUnvisited);
  PlannerNodeTestPeer::setVertexGain(*node, far, 15000.0);
  const auto target = PlannerNodeTestPeer::refreshTour(*node);
  ASSERT_NE(target, mgg::kNoCluster);
  ASSERT_EQ(PlannerNodeTestPeer::tourPlanPositions(*node).size(), 1u);
  EXPECT_NEAR(PlannerNodeTestPeer::tourPlanPositions(*node).front().x(), 14.0, 1e-6);
  // A retry cooldown still excludes the target; positive gain isn't a
  // certificate that the local planner can reach it right now.
  PlannerNodeTestPeer::setTourAside(*node, target);
  EXPECT_EQ(PlannerNodeTestPeer::refreshTour(*node), mgg::kNoCluster);
}

TEST_F(PlannerNodeTest, V2GroundTourAdmissionPreservesMissingGainAndReachability) {
  auto node = makeNode("v2_tour_admission");
  const double inf = std::numeric_limits<double>::infinity();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  std::vector<mgg::FrontierCluster> clusters(6);
  const std::vector<double> gains{1, 0, -1, nan, inf, 100000};
  for (std::size_t i = 0; i < clusters.size(); ++i) clusters[i].gain = gains[i];
  mgg::TourCostMatrix costs;
  costs.from_robot = {1000, 1, 1, 1, 1, inf};
  costs.distance_from_robot = costs.from_robot;
  PlannerNodeTestPeer::capTourValues(*node, costs, clusters);
  EXPECT_DOUBLE_EQ(costs.from_robot.front(), 1000);
  for (std::size_t i = 1; i < costs.from_robot.size(); ++i)
    EXPECT_FALSE(std::isfinite(costs.from_robot[i])) << i;
}

TEST_F(PlannerNodeTest, WithFleetAssignmentTheTourTakesAFarSmallCluster) {
  // The auction costs distance in every bid, and an award the tour refused
  // would leave the robot idle: with fleet assignment the value floor does
  // not apply, and the far small cluster stays in the tour.
  int near = -1;
  int far = -1;
  auto node = nearAndFarFrontiers("tour_far_small_fleet", true, near, far);
  PlannerNodeTestPeer::setVertexGain(*node, near, 15000.0);
  PlannerNodeTestPeer::setVertexGain(*node, far, 15000.0);
  ASSERT_NE(PlannerNodeTestPeer::refreshTour(*node), mgg::kNoCluster);
  EXPECT_EQ(PlannerNodeTestPeer::tourPlanPositions(*node).size(), 2u);
}

TEST_F(PlannerNodeTest, AnOwnFrontierWhereAPeerDroveIsCoveredByTheFleet) {
  // Operator, run 12: an area four robots went round is explored, and MGG
  // shared its global graph for that. Each robot's map holds only its own
  // observations, so its frontier where a peer drove never demoted on it.
  // robot_1 (b) drove x = 0 to 4 in its frame, 5 to 9 in a's, and its
  // roadmap marks those vertices visited (event E1). a's frontier at
  // (6.5, 0.5) lies within 3 m of them and is covered; its frontier at
  // (1, -1), 4 m from them, is not. b's own frontier, scored from b's
  // counts, is untouched. A peer that does not mark visited vertices (a
  // sender without the field) covers nothing.
  for (const bool marked : {false, true}) {
    SCOPED_TRACE(marked ? "visited marked" : "no visited mark");
    TwoPlanners fleet(marked ? "fleet_cover" : "fleet_cover_unmarked");
    PlannerNodeTestPeer::gainFromUnknownVoxelsOnly(*fleet.a);
    PlannerNodeTestPeer::setTour(*fleet.a, true, 1.0);
    PlannerNodeTestPeer::solveTourOnEveryChange(*fleet.a);
    const int covered = PlannerNodeTestPeer::addGlobalChainToFrontier(
        *fleet.a, {{5.0, 0.5}, {6.0, 0.5}, {6.5, 0.5}});
    const int kept = PlannerNodeTestPeer::addGlobalChainToFrontier(
        *fleet.a, {{0.5, -1.0}, {1.0, -1.0}});
    PlannerNodeTestPeer::setVertexGain(*fleet.a, covered, 20000.0);
    PlannerNodeTestPeer::setVertexGain(*fleet.a, kept, 20000.0);

    auto graph = PlannerNodeTestPeer::ownGraph(*fleet.b);
    ASSERT_GT(std::count_if(graph.vertices.begin(), graph.vertices.end(),
                            [](const auto& v) { return v.visited; }),
              0);
    if (!marked) {
      for (auto& v : graph.vertices) v.visited = false;
    }
    auto peer_frontier = std::max_element(
        graph.vertices.begin(), graph.vertices.end(),
        [](const auto& a, const auto& b) {
          return a.pose.position.x < b.pose.position.x;
        });
    ASSERT_NE(peer_frontier, graph.vertices.end());
    peer_frontier->is_frontier = true;
    peer_frontier->num_unknown_voxels = 1000;
    PlannerNodeTestPeer::receiveTransform(*fleet.a, "robot_0/odom",
                                          "robot_1/odom", 5.0, 0.0);
    PlannerNodeTestPeer::receiveGraph(*fleet.a, graph);

    const auto clusters = PlannerNodeTestPeer::frontierClusters(*fleet.a);
    const auto near = [&clusters](double x, double y) {
      return std::find_if(clusters.begin(), clusters.end(),
                          [x, y](const mgg::FrontierCluster& c) {
                            return (c.position.head<2>() -
                                    Eigen::Vector2d(x, y)).norm() < 0.3;
                          });
    };
    EXPECT_EQ(near(6.5, 0.5) != clusters.end(), !marked);
    EXPECT_EQ(PlannerNodeTestPeer::isGlobalFrontier(*fleet.a, covered),
              !marked);
    EXPECT_NE(near(1.0, -1.0), clusters.end());
    const auto theirs = near(9.0, 0.0);
    ASSERT_NE(theirs, clusters.end());
    EXPECT_EQ(theirs->owner_robot_id, 2);
    EXPECT_DOUBLE_EQ(theirs->gain, 10000.0);
  }
}

TEST_F(PlannerNodeTest, APeerExtensionBesideARemoteFrontierCoversItAfterTheMerge) {
  // Review r1: the roadmaps merge near home. a's frontier at (12, 3) is
  // far from anything b has then. b drives on to beside it, (7, 3) in its
  // frame, and a imports that extension into the merged graph, which adds
  // no edge between them there. a has not moved; b's visited vertices,
  // 0.5 m from the frontier over space a's map has not seen occupied,
  // cover it.
  TwoPlanners fleet("fleet_cover_later");
  const int remote = PlannerNodeTestPeer::addGlobalChainToFrontier(
      *fleet.a, {{2.0, 3.0}, {6.0, 3.0}, {10.0, 3.0}, {12.0, 3.0}});
  PlannerNodeTestPeer::setVertexGain(*fleet.a, remote, 20000.0);
  fleet.share();
  PlannerNodeTestPeer::frontierClusters(*fleet.a);
  ASSERT_TRUE(PlannerNodeTestPeer::isGlobalFrontier(*fleet.a, remote));

  PlannerNodeTestPeer::observeFloor(*fleet.b, -1.5, 9.0, -1.5, 4.5);
  double stamp = 20.0;
  for (double x = 4.5; x <= 7.0 + 1e-9; x += 0.5) {
    PlannerNodeTestPeer::acceptOdometry(*fleet.b, x, 0.0, stamp++);
  }
  for (double y = 0.5; y <= 3.5 + 1e-9; y += 0.5) {
    PlannerNodeTestPeer::acceptOdometry(*fleet.b, 7.0, y, stamp++);
  }
  fleet.share();
  PlannerNodeTestPeer::frontierClusters(*fleet.a);
  EXPECT_FALSE(PlannerNodeTestPeer::isGlobalFrontier(*fleet.a, remote));
}

TEST_F(PlannerNodeTest, AWallSeenBetweenAFrontierAndANearPeerVertexKeepsIt) {
  // Review r1: the link from a frontier to a peer vertex within 1.5 m
  // must cross nothing this robot's map has seen occupied. The peer's
  // visited vertex at (3, 1) is 1 m from the frontier at (3, 0) and 6.2 m
  // from it by the roadmap, round by home. With the space between not
  // seen, the peer covers the frontier; with a wall seen at y = 0.5, it
  // does not.
  for (const bool wall : {false, true}) {
    SCOPED_TRACE(wall ? "wall seen" : "nothing seen");
    auto node = makeNode(wall ? "fleet_cover_seen_wall" : "fleet_cover_open");
    PlannerNodeTestPeer::observeFloor(*node, -1.5, 1.5, -1.5, 1.5);
    PlannerNodeTestPeer::acceptOdometry(*node, 0.0, 0.0, 1.0);
    const int frontier = PlannerNodeTestPeer::addGlobalChainToFrontier(
        *node, {{1.5, 0.0}, {3.0, 0.0}});
    PlannerNodeTestPeer::setVertexGain(*node, frontier, 20000.0);
    const double z = PlannerNodeTestPeer::globalVertexState(*node, 0).z();
    const int peer =
        PlannerNodeTestPeer::addGlobalVertex(*node, 2, 3.0, 1.0, z, {0});
    PlannerNodeTestPeer::markOwnerVisited(*node, peer);
    if (wall) PlannerNodeTestPeer::observeWall(*node, 2.0, 4.0, 0.5);
    PlannerNodeTestPeer::frontierClusters(*node);
    EXPECT_EQ(PlannerNodeTestPeer::isGlobalFrontier(*node, frontier), wall);
  }
}

TEST_F(PlannerNodeTest, AMapOutageLinksNothingSoAWallSeenBeforeStillKeepsTheFrontier) {
  // Review r2, I-1: the MOLA map shows a wall at y = 0.4 to 0.6 between
  // the frontier at (3, 0) and the peer's visited vertex at (3, 1), 6.2 m
  // apart by the roadmap. While the map serves, the wall refuses the link.
  // Its snapshot then lapses; a map with no snapshot knows nothing
  // occupied, and a link checked against it would cover the frontier for
  // good. No link is made without a map in service, and once the snapshot
  // returns, with the same wall, the frontier is still one.
  auto node = makeNode("fleet_cover_map_outage");
  MolaFloorProduct product(-1.5, 4.0, -1.5, 1.5, {{{2.0, 4.0, 0.4, 0.6}}});
  PlannerNodeTestPeer::useMolaMap(*node, product.serve());
  PlannerNodeTestPeer::serveMap(*node, "component:test", 1);
  PlannerNodeTestPeer::setMinObservedGround(*node, 0.0);
  PlannerNodeTestPeer::acceptOdometry(*node, 0.0, 0.0, 1.0);
  const int frontier = PlannerNodeTestPeer::addGlobalChainToFrontier(
      *node, {{1.5, 0.0}, {3.0, 0.0}});
  PlannerNodeTestPeer::setVertexGain(*node, frontier, 20000.0);
  const double z = PlannerNodeTestPeer::globalVertexState(*node, 0).z();
  const int peer =
      PlannerNodeTestPeer::addGlobalVertex(*node, 2, 3.0, 1.0, z, {0});
  PlannerNodeTestPeer::markOwnerVisited(*node, peer);
  PlannerNodeTestPeer::frontierClusters(*node);
  ASSERT_TRUE(PlannerNodeTestPeer::isGlobalFrontier(*node, frontier));

  ASSERT_FALSE(PlannerNodeTestPeer::requestMapSnapshot(
      *node, mgg::MolaSnapshotRequest{}));
  PlannerNodeTestPeer::frontierClusters(*node);  // as a fleet bid would
  EXPECT_TRUE(PlannerNodeTestPeer::isGlobalFrontier(*node, frontier));

  ASSERT_TRUE(PlannerNodeTestPeer::requestMapSnapshot(*node, product.request()));
  PlannerNodeTestPeer::frontierClusters(*node);
  EXPECT_TRUE(PlannerNodeTestPeer::isGlobalFrontier(*node, frontier));
}

/// A robot on the mola_snapshot backend over a floor from (-1.5, -1.5) to
/// (4, 1.5) with `walls`, its last frontier at (3, 0) and a peer's visited
/// vertex at (3, 1), 1 m off but 6.2 m by the roadmap, round by home.
std::shared_ptr<PlannerNode> frontierBesideAPeerVertex(
    const std::string& name, const std::vector<std::array<double, 4>>& walls,
    std::unique_ptr<MolaFloorProduct>& product, int& frontier) {
  auto node = makeNode(name);
  product = std::make_unique<MolaFloorProduct>(-1.5, 4.0, -1.5, 1.5, walls);
  PlannerNodeTestPeer::useMolaMap(*node, product->serve());
  PlannerNodeTestPeer::serveMap(*node, "component:test", 1);
  PlannerNodeTestPeer::setMinObservedGround(*node, 0.0);
  PlannerNodeTestPeer::acceptOdometry(*node, 0.0, 0.0, 1.0);
  frontier = PlannerNodeTestPeer::addGlobalChainToFrontier(
      *node, {{1.5, 0.0}, {3.0, 0.0}});
  PlannerNodeTestPeer::setVertexGain(*node, frontier, 20000.0);
  const double z = PlannerNodeTestPeer::globalVertexState(*node, 0).z();
  const int peer =
      PlannerNodeTestPeer::addGlobalVertex(*node, 2, 3.0, 1.0, z, {0});
  PlannerNodeTestPeer::markOwnerVisited(*node, peer);
  return node;
}

TEST_F(PlannerNodeTest, ANoGoDiscIsNoWallForACoverageLink) {
  // Coordination coverage links ignore no-go discs, but not mapped walls.
  for (const std::string scene : {"no_go", "wall"}) {
    SCOPED_TRACE(scene);
    std::unique_ptr<MolaFloorProduct> product;
    int frontier = -1;
    auto node = frontierBesideAPeerVertex(
        "fleet_cover_static_" + scene,
        scene == "wall" ? std::vector<std::array<double, 4>>{{2.0, 4.0, 0.4, 0.6}}
                        : std::vector<std::array<double, 4>>{},
        product, frontier);
    if (scene == "no_go") {
      PlannerNodeTestPeer::receiveNoGoZones(*node, "world", {{3.0, 0.5}});
    }
    PlannerNodeTestPeer::frontierClusters(*node);
    EXPECT_EQ(PlannerNodeTestPeer::isGlobalFrontier(*node, frontier),
              scene == "wall");
  }
}

TEST_F(PlannerNodeTest, ACoverageLinkIsSweptWithTheNominalBoxWhateverTheRequestsBoundMode) {
  // Review r3, P1: a column at x = 3.2 to 3.4 beside the link along x = 3.
  // The robot's nominal box, as loaded (extended: 0.2 m and 0.6 m of
  // extension), meets it; the exact 0.2 m box a request may set does not.
  // Either way the column keeps the frontier; without it, it is covered.
  for (const mgg::BoundModeType mode :
       {mgg::BoundModeType::kExactBound, mgg::BoundModeType::kExtendedBound}) {
    for (const bool column : {true, false}) {
      SCOPED_TRACE(static_cast<int>(mode));
      SCOPED_TRACE(column ? "column" : "open");
      std::unique_ptr<MolaFloorProduct> product;
      int frontier = -1;
      auto node = frontierBesideAPeerVertex(
          "fleet_cover_box_" + std::to_string(static_cast<int>(mode)) +
              (column ? "_column" : "_open"),
          column ? std::vector<std::array<double, 4>>{{3.2, 3.4, 0.4, 0.6}}
                 : std::vector<std::array<double, 4>>{},
          product, frontier);
      PlannerNodeTestPeer::setBoundMode(*node, 0.6, mode);
      PlannerNodeTestPeer::frontierClusters(*node);
      EXPECT_EQ(PlannerNodeTestPeer::isGlobalFrontier(*node, frontier), column);
    }
  }
}

TEST_F(PlannerNodeTest, ALinkBudgetBelowOneFrontiersCandidatesIsRaisedToIt) {
  // Review r4: a frontier's links are checked in one pass or not at all,
  // so a budget below one frontier's candidates (K) would never start
  // one. It is an error, logged, and the budget is raised to K.
  struct Case {
    std::int64_t budget;
    std::int64_t per_frontier;
    int budget_in_force;
    bool raised;
  };
  for (const Case& c : {Case{200, 8, 200, false}, Case{3, 8, 8, true},
                        Case{10, 12, 12, true}, Case{0, 8, 8, true}}) {
    SCOPED_TRACE(c.budget);
    SCOPED_TRACE(c.per_frontier);
    auto node = makeNode(
        "fleet_cover_budget_" + std::to_string(c.budget) + "_" +
            std::to_string(c.per_frontier),
        "world",
        {rclcpp::Parameter("fleet_coverage_max_link_checks", c.budget),
         rclcpp::Parameter("fleet_coverage_max_links_per_frontier",
                           c.per_frontier)});
    EXPECT_EQ(PlannerNodeTestPeer::fleetCoverageLinksPerFrontier(*node),
              c.per_frontier);
    EXPECT_EQ(PlannerNodeTestPeer::fleetCoverageLinkBudget(*node),
              c.budget_in_force);
    EXPECT_EQ(PlannerNodeTestPeer::fleetCoverageLinkBudgetRaised(*node),
              c.raised);
  }
}

TEST_F(PlannerNodeTest, APlannerWithoutAPositiveSpeedDoesNotStart) {
  // Review r1, P1: every bid is costed at v_max. A node that started with
  // none would bid what its peers refuse, and the loader's early return
  // left the planning parameters after it unloaded.
  for (const double v_max : {0.0, -1.0, std::nan(""),
                             std::numeric_limits<double>::infinity()}) {
    SCOPED_TRACE(v_max);
    EXPECT_THROW(makeNode("bad_speed", "world",
                          {rclcpp::Parameter("PlanningParams.v_max", v_max)}),
                 std::invalid_argument);
  }
  auto node = makeNode("good_speed", "world",
                       {rclcpp::Parameter("PlanningParams.v_max", 1.5)});
  PlannerNodeTestPeer::observeFloor(*node, -1.5, 4.0, -1.5, 1.5);
  PlannerNodeTestPeer::acceptOdometry(*node, 0.0, 0.0, 1.0);
  EXPECT_EQ(PlannerNodeTestPeer::ownTourBidMsg(*node).speed_mps, 1.5);
}

TEST_F(PlannerNodeTest, FlightStatesAreHandledInTheOrderTakenSoTheLatestSeedsHome) {
  // Review r2, P1: in the node's reentrant group an older "landed" could
  // take the planner mutex after a newer "flying" and put "landed" back,
  // and home was lifted for a drone in the air. The subscription has a
  // mutually exclusive group of its own, as no_go_zones has.
  auto node = droneOverAFloor("drone_flight_state_order", 1.0);
  const rclcpp::CallbackGroup::SharedPtr group =
      PlannerNodeTestPeer::flightStateGroup(*node);
  ASSERT_NE(group, nullptr);
  EXPECT_EQ(group->type(), rclcpp::CallbackGroupType::MutuallyExclusive);
  EXPECT_NE(group, PlannerNodeTestPeer::reentrantGroup(*node));

  // "landed" then "flying", delivered through the subscription, before
  // home is seeded: home stays where the drone is.
  auto publisher_node =
      std::make_shared<rclcpp::Node>("flight_state_publisher");
  rclcpp::executors::MultiThreadedExecutor executor(
      rclcpp::ExecutorOptions(), 4);
  executor.add_node(node);
  std::thread spinner([&executor]() { executor.spin(); });
  auto publisher = publisher_node->create_publisher<std_msgs::msg::String>(
      "flight_state", rclcpp::QoS(1).transient_local().reliable());
  std_msgs::msg::String state;
  state.data = "landed";
  publisher->publish(state);
  state.data = "flying";
  publisher->publish(state);
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (std::chrono::steady_clock::now() < deadline &&
         PlannerNodeTestPeer::latestFlightState(*node) !=
             std::optional<std::string>("flying")) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  // Nothing older arrives after it.
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  executor.cancel();
  spinner.join();
  ASSERT_EQ(PlannerNodeTestPeer::latestFlightState(*node),
            std::optional<std::string>("flying"));
  PlannerNodeTestPeer::acceptOdometry(*node, odometryAt(0.0, 0.0, 1.3, 1));
  EXPECT_NEAR(PlannerNodeTestPeer::globalVertexState(*node, 0).z(), 1.3,
              1e-9);
}

}  // namespace mgg_ros

namespace mgg_ros {
TEST_F(PlannerNodeTest, ScoutingExclusionsLetAPathLeaveButNotEnterOrEndInside) {
  // The drone often stands inside one: after a retreat (1.5 m reach) or at
  // a failed target (0.75 m). They are soft scouting preferences, XY only.
  auto node = makeNode("scouting_egress");
  PlannerNodeTestPeer::receiveScoutingExclusions(
      *node, "world", {{0.0, 0.0, 1.5}, {5.0, 0.0, 0.75}});
  const auto admits = [&](const std::vector<Eigen::Vector2d>& path) {
    return PlannerNodeTestPeer::scoutingAdmits(*node, path);
  };
  // From inside, outward until out, then clear of every disc.
  EXPECT_TRUE(admits({{0.5, 0.0}, {1.0, 0.0}, {2.0, 0.0}, {3.0, 1.0}}));
  EXPECT_TRUE(admits({{0.5, 0.0}, {0.5, 2.0}}));  // sideways, never nearer
  // Inward, or out and back in, or into another: refused.
  EXPECT_FALSE(admits({{0.5, 0.0}, {0.2, 0.0}, {2.0, 0.0}}));
  EXPECT_FALSE(admits({{0.5, 0.0}, {2.0, 0.0}, {1.0, 0.5}, {3.0, 1.0}}));
  EXPECT_FALSE(admits({{0.5, 0.0}, {2.0, 0.0}, {4.5, 0.0}, {4.0, 2.0}}));
  EXPECT_FALSE(admits({{3.0, 0.0}, {1.0, 0.0}, {3.0, -1.0}}));
  // A target inside is refused even from a start inside, outward or not.
  EXPECT_FALSE(admits({{0.5, 0.0}, {1.2, 0.0}}));
  EXPECT_FALSE(admits({{3.0, 0.0}, {5.2, 0.0}}));
  EXPECT_GE(PlannerNodeTestPeer::scoutingCounters(*node).paths_refused, 6u);
  // Without exclusions every path is admitted.
  PlannerNodeTestPeer::receiveScoutingExclusions(*node, "world", {});
  EXPECT_TRUE(admits({{3.0, 0.0}, {0.0, 0.0}}));
}

TEST_F(PlannerNodeTest, ScoutingExclusionsRefuseWrongFramesAndMalformedSetsAndLapse) {
  auto node = makeNode("scouting_input", "world",
                       {rclcpp::Parameter("scouting_exclusion_ttl_s", 3.0)});
  const auto refuses_origin = [&]() {
    return !PlannerNodeTestPeer::scoutingAdmits(*node, {{3.0, 0.0}, {0.0, 0.0}});
  };
  EXPECT_FALSE(refuses_origin());
  PlannerNodeTestPeer::receiveScoutingExclusions(*node, "world", {{0.0, 0.0, 1.0}});
  EXPECT_TRUE(refuses_origin());
  // A wrong frame, a non-finite entry or a non-positive reach refuses the
  // whole message and keeps the set in force.
  PlannerNodeTestPeer::receiveScoutingExclusions(*node, "map", {});
  EXPECT_TRUE(refuses_origin());
  PlannerNodeTestPeer::receiveScoutingExclusions(
      *node, "world", {{9.0, 0.0, 1.0}, {std::nan(""), 0.0, 1.0}});
  EXPECT_TRUE(refuses_origin());
  PlannerNodeTestPeer::receiveScoutingExclusions(*node, "world", {{9.0, 0.0, 0.0}});
  EXPECT_TRUE(refuses_origin());
  PlannerNodeTestPeer::receiveScoutingExclusions(
      *node, "world", {{9.0, 0.0, std::numeric_limits<double>::infinity()}});
  EXPECT_TRUE(refuses_origin());
  auto counts = PlannerNodeTestPeer::scoutingCounters(*node);
  EXPECT_EQ(counts.messages_accepted, 1u);
  EXPECT_EQ(counts.messages_wrong_frame, 1u);
  EXPECT_EQ(counts.messages_invalid, 3u);
  // The producer re-publishes at least every second; the set lapses
  // scouting_exclusion_ttl_s after MGG received it, stamp or none.
  PlannerNodeTestPeer::ageScoutingExclusions(*node, 2.5);
  EXPECT_TRUE(refuses_origin());
  PlannerNodeTestPeer::ageScoutingExclusions(*node, 1.0);
  EXPECT_FALSE(refuses_origin());
  EXPECT_EQ(PlannerNodeTestPeer::scoutingCounters(*node).lapsed, 1u);
  // A fresh message brings it back; an empty one clears it.
  PlannerNodeTestPeer::receiveScoutingExclusions(*node, "world", {{0.0, 0.0, 1.0}});
  EXPECT_TRUE(refuses_origin());
  PlannerNodeTestPeer::receiveScoutingExclusions(*node, "world", {});
  EXPECT_FALSE(refuses_origin());
  EXPECT_THROW(makeNode("scouting_bad_ttl", "world",
                        {rclcpp::Parameter("scouting_exclusion_ttl_s", 0.0)}),
               std::invalid_argument);
}

TEST_F(PlannerNodeTest, ScoutingExclusionsKeepExplorationOffTargetsButNotObjectives) {
  auto node = makeNode("scouting_exploration_only");
  PlannerNodeTestPeer::observeFloor(*node, -1.5, 6.0, -1.5, 1.5);
  PlannerNodeTestPeer::acceptOdometry(*node, 0.0, 0.0, 1.0);
  double stamp = 2.0;
  for (double x = 0.5; x <= 4.0 + 1e-9; x += 0.5) {
    PlannerNodeTestPeer::acceptOdometry(*node, x, 0.0, stamp);
    stamp += 1.0;
  }
  const int target = PlannerNodeTestPeer::globalVertexAt(*node, 0.5, 0.0);
  ASSERT_GE(target, 0);
  PlannerNodeTestPeer::markGlobalFrontier(*node, target);
  PlannerNodeTestPeer::setVertexGain(*node, target, 1e6);
  std::string reason;
  ASSERT_TRUE(PlannerNodeTestPeer::runGlobalPlanner(*node, reason, target)) << reason;

  // An exclusion across the only way there: exploration does not route
  // through it, Return Home and Navigate do.
  PlannerNodeTestPeer::receiveScoutingExclusions(*node, "world", {{2.0, 0.0, 0.6}});
  EXPECT_FALSE(PlannerNodeTestPeer::runGlobalPlanner(*node, reason, target));
  EXPECT_NE(reason.find("scouting exclusion"), std::string::npos) << reason;
  EXPECT_GE(PlannerNodeTestPeer::scoutingCounters(*node).paths_refused, 1u);
  for (const auto objective : {mgg_msgs::srv::PlanObjective::Request::RETURN_HOME,
                               mgg_msgs::srv::PlanObjective::Request::NAVIGATE}) {
    auto request = std::make_shared<mgg_msgs::srv::PlanObjective::Request>();
    request->objective = objective;
    request->goal.position.x = objective == mgg_msgs::srv::PlanObjective::Request::RETURN_HOME
                                   ? std::nan("") : 0.5;
    request->goal.position.z = 0.075;
    request->goal.orientation.w = 1.0;
    auto response = std::make_shared<mgg_msgs::srv::PlanObjective::Response>();
    PlannerNodeTestPeer::objective(*node, request, response);
    ASSERT_EQ(response->status, mgg_msgs::srv::PlanObjective::Response::SUCCEEDED)
        << response->reason;
    bool crosses = false;
    for (const auto& pose : response->path) {
      crosses = crosses || std::hypot(pose.position.x - 2.0, pose.position.y) < 0.6;
    }
    EXPECT_TRUE(crosses);
  }

  // An excluded target is not chosen: not by the tour, not by the greedy
  // search, not when resumed.
  PlannerNodeTestPeer::receiveScoutingExclusions(*node, "world", {{0.5, 0.0, 0.3}});
  EXPECT_FALSE(PlannerNodeTestPeer::runGlobalPlanner(*node, reason, target));
  EXPECT_FALSE(PlannerNodeTestPeer::runGlobalPlanner(*node, reason));
  mgg::FrontierCluster excluded, open;
  excluded.id = 1; excluded.owner_robot_id = 1;
  excluded.representative_vertex_id = target;
  excluded.position = Eigen::Vector3d(0.5, 0.0, 0.075);
  open.id = 2; open.owner_robot_id = 1;
  open.representative_vertex_id = PlannerNodeTestPeer::globalVertexAt(*node, 3.0, 0.0);
  open.position = Eigen::Vector3d(3.0, 0.0, 0.075);
  const auto candidates = PlannerNodeTestPeer::tourCandidates(*node, {excluded, open});
  ASSERT_EQ(candidates.size(), 1u);
  EXPECT_EQ(candidates.front().id, 2u);
  EXPECT_GE(PlannerNodeTestPeer::scoutingCounters(*node).targets_refused, 2u);
  // Lapsed or cleared, the target is open again.
  PlannerNodeTestPeer::ageScoutingExclusions(*node, 60.0);
  EXPECT_TRUE(PlannerNodeTestPeer::runGlobalPlanner(*node, reason, target)) << reason;
  EXPECT_EQ(PlannerNodeTestPeer::tourCandidates(*node, {excluded, open}).size(), 2u);
}

TEST_F(PlannerNodeTest, PadDiscsHaveIndependentRadiiAndDoNotReplaceTerrain) {
  auto node = makeNode("pad_discs", "world",
      {rclcpp::Parameter("PlanningParams.no_go_radius_m", 0.5)});
  PlannerNodeTestPeer::receiveNoGoZones(*node, "world", {{10, 0}});
  PlannerNodeTestPeer::receiveNoGoDiscs(*node, "world", {{0, 0, 2.4}});
  auto admits = [&](double a, double b) {
    return PlannerNodeTestPeer::noGoAdmits(*node, {{a, 0, 0, 0}, {b, 0, 0, 0}});
  };
  EXPECT_TRUE(admits(0, 3));
  EXPECT_TRUE(admits(1.1, 3));
  EXPECT_FALSE(admits(3, 2.3));
  EXPECT_FALSE(admits(9, 10));
  // Replace the radius without changing the centre; no extra body inflation.
  PlannerNodeTestPeer::receiveNoGoDiscs(*node, "world", {{0, 0, 1.0}});
  EXPECT_TRUE(admits(3, 1.05));
  PlannerNodeTestPeer::receiveNoGoDiscs(*node, "wrong", {});
  EXPECT_FALSE(admits(3, 0));
  PlannerNodeTestPeer::receiveNoGoDiscs(*node, "world", {});
  EXPECT_TRUE(admits(3, 0));
  EXPECT_FALSE(admits(9, 10));
}

TEST_F(PlannerNodeTest, PadDiscsRejectWithThrottledDiagnostics) {
  auto node = makeNode("pad_diagnostics");
  // Throttle state is shared at the log call site across test nodes. Advance
  // this node's clock past earlier tests, then hold it still for both calls.
  const auto after_previous_tests = node->now().nanoseconds() + 10000000000LL;
  auto* clock = node->get_clock()->get_clock_handle();
  ASSERT_EQ(rcl_enable_ros_time_override(clock), RCL_RET_OK);
  ASSERT_EQ(rcl_set_ros_time_override(clock, after_previous_tests), RCL_RET_OK);
  PlannerNodeTestPeer::receiveNoGoDiscs(*node, "world", {{0, 0, 2.43}});
  testing::internal::CaptureStderr();
  for (int i = 0; i < 2; ++i) {
    PlannerNodeTestPeer::receiveNoGoDiscs(*node, "wrong", {});
    PlannerNodeTestPeer::receiveNoGoDiscs(*node, "world", {{0, 0, -1}});
  }
  const std::string log = testing::internal::GetCapturedStderr();
  for (const std::string text : {"ignoring no-go discs in frame", "invalid no-go disc"}) {
    const auto first = log.find(text);
    EXPECT_NE(first, std::string::npos) << log;
    if (first != std::string::npos) EXPECT_EQ(log.find(text, first + 1), std::string::npos);
  }
  EXPECT_FALSE(PlannerNodeTestPeer::noGoAdmits(*node, {{3, 0, 0, 0}, {0, 0, 0, 0}}));
}

}  // namespace mgg_ros

namespace mgg_ros {
namespace {
}  // namespace
}  // namespace mgg_ros

namespace mgg_ros {
}  // namespace mgg_ros

namespace mgg_ros {
}  // namespace mgg_ros

namespace mgg_ros {
TEST_F(PlannerNodeTest, AerialOverlappingExclusionsPublishChangeAndFinalExpiry) {
  auto node = makeNode("aerial_exclusion_revision");
  PlannerNodeTestPeer::setAerialRobot(*node);
  PlannerNodeTestPeer::receiveScoutingExclusions(*node, "world", {{0,0,1.5}, {1,0,1.5}});
  EXPECT_EQ(PlannerNodeTestPeer::scoutingRevision(*node), 1u);
  PlannerNodeTestPeer::receiveScoutingExclusions(*node, "world", {{0,0,1.5}, {1,0,1.5}});
  EXPECT_EQ(PlannerNodeTestPeer::scoutingRevision(*node), 1u);
  PlannerNodeTestPeer::receiveScoutingExclusions(*node, "world", {{1,0,1.5}});
  EXPECT_EQ(PlannerNodeTestPeer::scoutingRevision(*node), 2u);
  PlannerNodeTestPeer::ageScoutingExclusions(*node, 60);
  EXPECT_EQ(PlannerNodeTestPeer::scoutingRevision(*node), 3u);
  EXPECT_EQ(PlannerNodeTestPeer::scoutingRevision(*node), 3u);
  PlannerNodeTestPeer::receiveScoutingExclusions(*node, "wrong", {{0,0,1.5}});
  EXPECT_EQ(PlannerNodeTestPeer::scoutingRevision(*node), 3u);
}
}  // namespace mgg_ros

namespace mgg_ros {
}  // namespace mgg_ros

namespace mgg_ros {
}  // namespace mgg_ros

namespace mgg_ros {
TEST_F(PlannerNodeTest, AerialLastExclusionExpiryPublishesWithoutWaitingForAPlan) {
  auto node = makeNode("aerial_expiry_timer");
  PlannerNodeTestPeer::setAerialRobot(*node);
  auto observer = std::make_shared<rclcpp::Node>("aerial_expiry_observer");
  std::uint64_t revision = 0;
  auto subscription = observer->create_subscription<std_msgs::msg::UInt64>(
      "scouting_exclusion_revision", rclcpp::QoS(1).transient_local(),
      [&](std_msgs::msg::UInt64::ConstSharedPtr msg) { revision = msg->data; });
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(node);
  executor.add_node(observer);
  PlannerNodeTestPeer::receiveScoutingExclusions(*node, "world", {{0,0,1.5}, {1,0,1.5}});
  PlannerNodeTestPeer::receiveScoutingExclusions(*node, "world", {{1,0,1.5}});
  PlannerNodeTestPeer::ageScoutingExclusions(*node, 60);
  const auto started = std::chrono::steady_clock::now();
  while (revision != 3 && std::chrono::steady_clock::now() - started < std::chrono::milliseconds(900)) {
    executor.spin_some();
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  EXPECT_EQ(revision, 3u);
  EXPECT_EQ(PlannerNodeTestPeer::scoutingCounters(*node).lapsed, 1u);
}

}  // namespace mgg_ros

namespace mgg_ros {
// ground12 review P1-1: the final sent-path certifier applies MGG's native
// step-AND-grade rule along every sent segment, two map cells apart, corner
// segments included. Intended change from ground12's corner fallback: a
// corner segment crossing a refused discontinuity is no path, not sent.
TEST_F(PlannerNodeTest, ResampledGroundDiscontinuityInsideACornerSegmentIsRefused) {
  auto node = makeNode("resample_step_contract");
  PlannerNodeTestPeer::useResamplingTestTerrain(*node);
  // Synthetic sampling repro, NOT the missing robot_0 map. The corners are
  // 0.5 m apart, so the native short-edge check saw only their ends; the
  // 0.215 m column in cell 1 lies between them.
  const std::vector<mgg::StateVec> corners{{0.05, 0.05, 0.5, 0},
                                         {0.55, 0.05, 0.5, 0},
                                         {1.05, 0.05, 0.5, 0}};
  EXPECT_FALSE(PlannerNodeTestPeer::sentGroundPathAdmissible(*node, corners));
  auto sent = corners;
  PlannerNodeTestPeer::shortcutAndResample(*node, sent, {});
  EXPECT_TRUE(sent.empty());
}

TEST_F(PlannerNodeTest, ResamplingKeepsGroundStepsWithinTheExistingLimit) {
  auto node = makeNode("resample_admissible_step");
  PlannerNodeTestPeer::useResamplingTestTerrain(*node, 0.10);
  std::vector<mgg::StateVec> sent{{0.05, 0.05, 0.5, 0},
                                {0.55, 0.05, 0.5, 0},
                                {1.05, 0.05, 0.5, 0}};
  PlannerNodeTestPeer::shortcutAndResample(*node, sent, {});
  EXPECT_GT(sent.size(), 3u);
  for (std::size_t i = 1; i < sent.size(); ++i) {
    const Eigen::Vector3d delta = sent[i].head<3>() - sent[i - 1].head<3>();
    EXPECT_TRUE(std::abs(delta.z()) <= 0.15 + 1e-6 ||
                std::atan2(std::abs(delta.z()), delta.head<2>().norm()) <= 27 * M_PI / 180);
  }
  EXPECT_TRUE(PlannerNodeTestPeer::sentGroundPathAdmissible(*node, sent));
}

TEST_F(PlannerNodeTest, TwoPoseGroundPathRefusesInteriorColumnsAtNativeSpacing) {
  auto node = makeNode("two_pose_interior_columns");
  for (double rise : {0.215, 0.4}) {
    SCOPED_TRACE(rise);
    PlannerNodeTestPeer::useResamplingTestTerrain(*node, rise);
    std::vector<mgg::StateVec> path{{.05, .05, .5, 0}, {.55, .05, .5, 0}};
    EXPECT_FALSE(PlannerNodeTestPeer::sentGroundPathAdmissible(*node, path));
    PlannerNodeTestPeer::shortcutAndResample(*node, path, {});
    EXPECT_TRUE(path.empty());
  }
}

TEST_F(PlannerNodeTest, SentPathFromAHangingRootOnAnUnmappedDockIsRefused) {
  // review-r1 P1, sent-path backstop: the robot stands on an unmapped 0.5 m
  // dock top (cells x < 3, beyond the 0.4 m projection probes, so no ground
  // is found under its start), the path's first pose at its physical driving
  // height; its second is on the mapped lower floor 0.6 m away.
  auto node = makeNode("hanging_root_dock_sent_path");
  PlannerNodeTestPeer::useTerrainTopsAlongX(*node, [](std::int64_t x) {
    return x >= 3 ? 0.0 : std::numeric_limits<double>::quiet_NaN();
  });
  std::vector<mgg::StateVec> dock{{.05, .05, 1.0, 0}, {.65, .05, .5, 0}};
  PlannerNodeTestPeer::captureTerrainRootAtDrivingPose(*node, dock.front());
  EXPECT_FALSE(PlannerNodeTestPeer::sentGroundPathAdmissible(*node, dock));
  PlannerNodeTestPeer::shortcutAndResample(*node, dock, {});
  EXPECT_TRUE(dock.empty());
  // A blind start level with the floor is sent.
  std::vector<mgg::StateVec> level{{.05, .05, .5, 0}, {.65, .05, .5, 0}};
  PlannerNodeTestPeer::captureTerrainRootAtDrivingPose(*node, level.front());
  EXPECT_TRUE(PlannerNodeTestPeer::sentGroundPathAdmissible(*node, level));
  PlannerNodeTestPeer::shortcutAndResample(*node, level, {});
  EXPECT_GE(level.size(), 2u);
}

TEST_F(PlannerNodeTest, SentPathUsesOnlyItsCapturedPhysicalHangingRoot) {
  auto node = makeNode("captured_hanging_root");
  PlannerNodeTestPeer::useTerrainTopsAlongX(*node, [](std::int64_t x) {
    return x >= 3 ? 0.0 : std::numeric_limits<double>::quiet_NaN();
  });
  const std::vector<mgg::StateVec> dock{{.05, .05, 1.0, 0}, {.65, .05, .5, 0}};
  PlannerNodeTestPeer::captureTerrainRootAtDrivingPose(*node, dock.front());
  // New odometry must not replace the root used to plan this path.
  PlannerNodeTestPeer::acceptOdometry(*node, 2.0, .05, 2.0);
  EXPECT_FALSE(PlannerNodeTestPeer::sentGroundPathAdmissible(*node, dock));
  // A different unknown start is not the captured robot pose, so it cannot
  // manufacture physical ground evidence from an arbitrary path height.
  const std::vector<mgg::StateVec> elsewhere{{.05, .25, 1.0, 0}, {.65, .25, .5, 0}};
  EXPECT_TRUE(PlannerNodeTestPeer::sentGroundPathAdmissible(*node, elsewhere));
  // A supported root never contributes synthetic height, even when given
  // a path with the unprojected body height rather than driving height.
  PlannerNodeTestPeer::useTerrainTopsAlongX(*node, [](std::int64_t) { return 0.0; });
  PlannerNodeTestPeer::captureTerrainRootAtDrivingPose(*node, dock.front());
  EXPECT_TRUE(PlannerNodeTestPeer::sentGroundPathAdmissible(*node, dock));
}

TEST_F(PlannerNodeTest, QuantisedSixteenDegreeRampWithAboveStepRisersIsSent) {
  auto node = makeNode("eighteen_centimetre_risers");
  const auto top = [](std::int64_t x) {
    return .18 * std::round(std::max<std::int64_t>(0, x) * .2 *
                            std::tan(16 * M_PI / 180) / .18);
  };
  PlannerNodeTestPeer::useTerrainTopsAlongX(*node, top);
  std::vector<mgg::StateVec> path;
  for (int i = 0; i <= 12; ++i) path.emplace_back(.05 + .2*i, .05, .5 + top(i), 0);
  // The rise exceeds the step threshold but is only 24.2 degrees over two cells.
  EXPECT_TRUE(PlannerNodeTestPeer::sentGroundPathAdmissible(*node, path));
  PlannerNodeTestPeer::shortcutAndResample(*node, path, {});
  ASSERT_GE(path.size(), 2u);
  EXPECT_TRUE(PlannerNodeTestPeer::sentGroundPathAdmissible(*node, path));
}

TEST_F(PlannerNodeTest, UncertifiedTwoPoseGroundPathIsRefused) {
  auto node = makeNode("uncertified_two_pose");
  PlannerNodeTestPeer::useResamplingTestTerrain(*node);
  std::vector<mgg::StateVec> path{{0, 0, .5, 0}, {.24, 0, .715, 0}};
  PlannerNodeTestPeer::shortcutAndResample(*node, path, {});
  EXPECT_TRUE(path.empty());
}

// Intended change from ground12: 0.15 m per 0.2 m cell is a 36.9 degree
// staircase. Two cells apart it rises 0.30 m over 0.4 m, which MGG's native
// edge check refuses on any edge long enough to be walked; a path of 0.2 m
// segments no longer slips it through pair by pair.
TEST_F(PlannerNodeTest, ThirtySevenDegreeCellStaircaseIsRefusedAtNativeSpacing) {
  auto node = makeNode("fifteen_centimeter_ramp");
  PlannerNodeTestPeer::useResamplingTestTerrain(*node, .15, true);
  std::vector<mgg::StateVec> path;
  for (int i = 0; i <= 5; ++i) path.emplace_back(.05 + .2*i, .05, .5 + .15*i, 0);
  EXPECT_FALSE(PlannerNodeTestPeer::sentGroundPathAdmissible(*node, path));
  PlannerNodeTestPeer::shortcutAndResample(*node, path, {});
  EXPECT_TRUE(path.empty());
}

TEST_F(PlannerNodeTest, QuantisedSixteenDegreeRampIsSentAtNativeSpacing) {
  // A 16 degree ramp quantised to 0.15 m risers on 0.2 m cells (2 or 3
  // cells apart). Raw consecutive-pair checks at 0.25 m would see a riser
  // as steep; two cells apart it never rises more than one 0.15 m step.
  auto node = makeNode("quantised_sixteen_degree_ramp");
  const auto top = [](std::int64_t x) {
    return 0.15 * std::round(std::max<std::int64_t>(0, x) * 0.2 *
                             std::tan(16 * M_PI / 180) / 0.15);
  };
  PlannerNodeTestPeer::useTerrainTopsAlongX(*node, top);
  std::vector<mgg::StateVec> path;
  for (int i = 0; i <= 12; ++i) path.emplace_back(.05 + .2 * i, .05, .5 + top(i), 0);
  EXPECT_TRUE(PlannerNodeTestPeer::sentGroundPathAdmissible(*node, path));
  PlannerNodeTestPeer::shortcutAndResample(*node, path, {});
  ASSERT_GE(path.size(), 2u);
  EXPECT_NEAR(path.back().x(), .05 + .2 * 12, 1e-9);
  EXPECT_TRUE(PlannerNodeTestPeer::sentGroundPathAdmissible(*node, path));
}

TEST_F(PlannerNodeTest, ARealFortyCentimetreStepIsRefused) {
  auto node = makeNode("forty_centimetre_step");
  // A 0.4 m block in cell 1 between two floor corners 0.5 m apart.
  PlannerNodeTestPeer::useResamplingTestTerrain(*node, 0.4);
  const std::vector<mgg::StateVec> across{{0.05, 0.05, 0.5, 0},
                                        {0.55, 0.05, 0.5, 0},
                                        {1.05, 0.05, 0.5, 0}};
  EXPECT_FALSE(PlannerNodeTestPeer::sentGroundPathAdmissible(*node, across));
  auto sent = across;
  PlannerNodeTestPeer::shortcutAndResample(*node, sent, {});
  EXPECT_TRUE(sent.empty());
  // A 0.4 m step up onto a deck from cell 2 on, each pose at its floor.
  PlannerNodeTestPeer::useTerrainTopsAlongX(
      *node, [](std::int64_t x) { return x >= 2 ? 0.4 : 0.0; });
  std::vector<mgg::StateVec> up{{0.05, 0.05, 0.5, 0}, {0.35, 0.05, 0.5, 0},
                                {0.45, 0.05, 0.9, 0}, {0.85, 0.05, 0.9, 0}};
  EXPECT_FALSE(PlannerNodeTestPeer::sentGroundPathAdmissible(*node, up));
  PlannerNodeTestPeer::shortcutAndResample(*node, up, {});
  EXPECT_TRUE(up.empty());
}

/// The latest GlobalGuidance after each guidance cycle of `node`'s EXPLORE
/// session.
class GuidanceListener {
 public:
  explicit GuidanceListener(const std::string& name)
      : node_(std::make_shared<rclcpp::Node>(name)),
        subscription_(node_->create_subscription<mgg_msgs::msg::GlobalGuidance>(
            "global_guidance", rclcpp::QoS(1).reliable().transient_local(),
            [this](mgg_msgs::msg::GlobalGuidance::ConstSharedPtr msg) {
              latest_ = *msg;
            })) {}
  mgg_msgs::msg::GlobalGuidance cycle(PlannerNode& planner) {
    using namespace std::chrono_literals;
    latest_.reset();
    PlannerNodeTestPeer::guidanceExploreCycle(planner);
    const auto until = std::chrono::steady_clock::now() + 500ms;
    while (!latest_ && std::chrono::steady_clock::now() < until) {
      rclcpp::spin_some(node_);
      std::this_thread::sleep_for(1ms);
    }
    EXPECT_TRUE(latest_);
    return latest_.value_or(mgg_msgs::msg::GlobalGuidance());
  }

 private:
  rclcpp::Node::SharedPtr node_;
  rclcpp::Subscription<mgg_msgs::msg::GlobalGuidance>::SharedPtr subscription_;
  std::optional<mgg_msgs::msg::GlobalGuidance> latest_;
};

TEST_F(PlannerNodeTest, GuidanceUnavailableInputsNeverFallbackOrComplete) {
  for (const std::string failure : {"no_map", "no_odometry", "stale_odometry",
                                    "interrupted", "expired_authority"}) {
    auto node = makeNode("guidance_" + failure, "world",
        {rclcpp::Parameter("fleet.enabled", false)});
    PlannerNodeTestPeer::observeFloor(*node, -1, 5, -2, 2);
    if (failure != "no_odometry") {
      PlannerNodeTestPeer::acceptOdometry(*node, 0, 0, 1);
      PlannerNodeTestPeer::setLattice(*node, {0, 0}, {0, 0});
      PlannerNodeTestPeer::setTour(*node, true, 1);
      const int target = PlannerNodeTestPeer::addGlobalChainToFrontier(
          *node, {{1, 0}, {2, 0}, {3, 0}});
      PlannerNodeTestPeer::setVertexGain(*node, target, 1e6);
    }
    std::unique_ptr<MolaFloorProduct> product;
    if (failure == "no_map") PlannerNodeTestPeer::withdrawSceneMap(*node);
    if (failure == "stale_odometry") PlannerNodeTestPeer::staleGuidanceOdometry(*node);
    if (failure == "expired_authority") {
      product = std::make_unique<MolaFloorProduct>(-1, 5, -2, 2);
      PlannerNodeTestPeer::useMolaMap(*node, product->serve(.02));
      std::this_thread::sleep_for(std::chrono::milliseconds(30));
    }
    GuidanceListener listener("listener_" + failure);
    mgg::PlanningCancellationScope cancellation([&] { return failure == "interrupted"; });
    const auto message = listener.cycle(*node);
    EXPECT_EQ(message.kind, message.NONE) << failure << ": " << message.reason;
    EXPECT_TRUE(message.route.empty()) << failure;
    if (failure == "expired_authority")
      EXPECT_NE(message.reason.find("waiting for current"),
                std::string::npos) << message.reason;
  }
}

TEST_F(PlannerNodeTest, V2ShortFrontierLeavesProvideGuidanceWithoutClaimingComplete) {
  // p1a-acc-1 robot_1 and robot_3: every frontier leaf of the discovery
  // lattice lay on a principal path under principle_path_min_length, the
  // clustering dropped them all, and COMPLETE went out at the first tick.
  // These leaves now supply a destination without requiring a persistent
  // global path. Once nothing remains unknown, COMPLETE still comes.
  for (const bool explored : {false, true}) {
    auto node = makeNode(explored ? "v2_explored" : "v2_short_leaves", "world",
        {rclcpp::Parameter("fleet.enabled", false)});
    PlannerNodeTestPeer::seeAllRound(*node);
    // The sparse test sensor has far fewer rays than the deployed model;
    // use the same low gain floor as the other guidance fixtures.
    PlannerNodeTestPeer::setTour(*node, true, 1);
    if (explored) {
      PlannerNodeTestPeer::observeFloor(*node, -3.5, 7.5, -3.5, 3.5);
    } else {
      PlannerNodeTestPeer::observeFloor(*node, -1, 1, -1, 1);
    }
    PlannerNodeTestPeer::acceptOdometry(*node, 0, 0, 1);
    // Paths of at most 0.71 m: shorter than principle_path_min_length.
    PlannerNodeTestPeer::setLattice(*node, {-0.5, -0.5}, {0.5, 0.5});
    GuidanceListener listener(explored ? "explored_listener" : "short_listener");
    const auto message = listener.cycle(*node);
    EXPECT_TRUE(PlannerNodeTestPeer::frontierClusters(*node).empty());
    if (explored) {
      // Local discovery exhaustion has no deployment/global coverage proof.
      EXPECT_EQ(message.kind, message.NONE) << message.reason;
    } else {
      EXPECT_EQ(message.kind, message.TARGET) << message.reason;
      ASSERT_EQ(message.route.size(), 1u);
      EXPECT_NE(message.reason.find("unclustered frontier target"), std::string::npos);
      EXPECT_GT(std::hypot(message.target.x, message.target.y), .2);
      // A discovery target is a committed tour target, not a gain-ranked
      // bypass. Its retry below must remove it from that same tour.
      const auto committed = PlannerNodeTestPeer::tourPlanPositions(*node);
      ASSERT_FALSE(committed.empty());
      EXPECT_NEAR(committed.front().x(), message.target.x, 1e-6);
      EXPECT_NEAR(committed.front().y(), message.target.y, 1e-6);
      // One merged local candidate: a matching refusal puts it on the same
      // expiring retry as a global tour target, never on a completion path.
      PlannerNodeTestPeer::localGuidanceStatus(*node, message, "blocked");
      const auto retry = listener.cycle(*node);
      EXPECT_EQ(retry.kind, retry.NONE) << retry.reason;
    }
  }
}
TEST_F(PlannerNodeTest, V2DisconnectedGlobalFrontierDoesNotHideFreshLocalDiscovery) {
  auto node = makeNode("v2_disconnected_global", "world",
      {rclcpp::Parameter("fleet.enabled", false)});
  PlannerNodeTestPeer::seeAllRound(*node);
  PlannerNodeTestPeer::setTour(*node, true, 1);
  PlannerNodeTestPeer::observeFloor(*node, -1, 1, -1, 1);
  PlannerNodeTestPeer::observeFloor(*node, 9, 11, -1, 1);
  PlannerNodeTestPeer::acceptOdometry(*node, 0, 0, 1);
  PlannerNodeTestPeer::setLattice(*node, {-0.5, -0.5}, {0.5, 0.5});
  // An observed but disconnected old frontier must remain unfinished work;
  // it cannot suppress current short discovery leaves near the robot.
  const int disconnected = PlannerNodeTestPeer::addGlobalVertex(
      *node, 1, 10, 0, .4, {});
  PlannerNodeTestPeer::markGlobalFrontier(*node, disconnected);
  PlannerNodeTestPeer::setVertexGain(*node, disconnected, 1e6);
  ASSERT_FALSE(PlannerNodeTestPeer::frontierClusters(*node).empty());
  ASSERT_EQ(PlannerNodeTestPeer::refreshTour(*node), mgg::kNoCluster);
  GuidanceListener listener("disconnected_global_listener");
  const auto message = listener.cycle(*node);
  ASSERT_FALSE(PlannerNodeTestPeer::frontierClusters(*node).empty());
  EXPECT_EQ(message.kind, message.TARGET) << message.reason;
  ASSERT_EQ(message.route.size(), 1u);
  EXPECT_NE(message.reason.find("unclustered frontier target"), std::string::npos);
  EXPECT_GT(std::hypot(message.target.x, message.target.y), .2);
  EXPECT_LT(std::hypot(message.target.x, message.target.y), 1.5);
  const auto committed = PlannerNodeTestPeer::tourPlanPositions(*node);
  ASSERT_FALSE(committed.empty());
  EXPECT_NEAR(committed.front().x(), message.target.x, 1e-6);
  EXPECT_NEAR(committed.front().y(), message.target.y, 1e-6);
  const auto repeated = listener.cycle(*node);
  EXPECT_EQ(repeated.kind, repeated.TARGET);
  EXPECT_DOUBLE_EQ(repeated.target.x, message.target.x);
  EXPECT_DOUBLE_EQ(repeated.target.y, message.target.y);
  // Actual matching local refusal still applies the normal retry cooldown;
  // neither disconnected global work nor refused local work is COMPLETE.
  PlannerNodeTestPeer::localGuidanceStatus(*node, repeated, "blocked");
  const auto retry = listener.cycle(*node);
  EXPECT_EQ(retry.kind, retry.NONE) << retry.reason;
}

TEST_F(PlannerNodeTest, FastTopologicalGuidanceGroundAnd3DDrone) {
  // 1. Ground robot: routes around an L-shaped graph in < 5 ms and handles
  // clicking outside the known graph by routing to the closest vertex + goal.
  {
    auto node = makeNode("fast_topo_ground");
    PlannerNodeTestPeer::observeFloor(*node, -1, 1, -1, 1);
    PlannerNodeTestPeer::acceptOdometry(*node, 0, 0, 1);
    const int v0 = 0;
    const int v1 = PlannerNodeTestPeer::addGlobalVertex(*node, 1, 0, 5, 0.35, {v0});
    const int v2 = PlannerNodeTestPeer::addGlobalVertex(*node, 1, 5, 5, 0.35, {v1});
    PlannerNodeTestPeer::addGlobalVertex(*node, 1, 5, 0, 0.35, {v2});

    std::vector<geometry_msgs::msg::Point> route;
    std::string reason;
    const auto t0 = std::chrono::steady_clock::now();
    // Goal at (12, 0) outside known map: closest graph vertex is (5, 0).
    ASSERT_TRUE(PlannerNodeTestPeer::fastTopologicalGuidance(
        *node, Eigen::Vector3d(12.0, 0.0, 0.35), route, reason))
        << reason;
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
    EXPECT_LT(ms, 10.0);
    ASSERT_GE(route.size(), 4u);
    bool via_corner = false;
    for (const auto& p : route)
      if (std::hypot(p.x - 5.0, p.y - 5.0) < 0.2) via_corner = true;
    EXPECT_TRUE(via_corner);
    EXPECT_NEAR(route.back().x, 12.0, 1e-6);
    EXPECT_NEAR(route.back().y, 0.0, 1e-6);
  }

  // 2. Full 3D drone: routes up a vertical shaft in full 3D (x, y, z) and
  // appends an out-of-map 3D goal at elevated altitude.
  {
    auto node = makeNode("fast_topo_drone");
    PlannerNodeTestPeer::setAerialRobot(*node);
    PlannerNodeTestPeer::observeFreeBox(*node, {0, 0, 1.5}, {2, 2, 2});
    PlannerNodeTestPeer::setFlightState(*node, "flying");
    PlannerNodeTestPeer::acceptOdometry(*node, odometryAt(0, 0, 1.5, 1));
    const int v0 = 0;
    const int v1 = PlannerNodeTestPeer::addGlobalVertex(*node, 1, 0, 0, 5.0, {v0});
    PlannerNodeTestPeer::addGlobalVertex(*node, 1, 8, 0, 5.0, {v1});

    std::vector<geometry_msgs::msg::Point> route;
    std::string reason;
    ASSERT_TRUE(PlannerNodeTestPeer::fastTopologicalGuidance(
        *node, Eigen::Vector3d(15.0, 0.0, 7.0), route, reason))
        << reason;
    ASSERT_GE(route.size(), 3u);
    bool climbed_shaft = false;
    for (const auto& p : route)
      if (std::hypot(p.x - 8.0, p.y) < 0.2 && std::abs(p.z - 5.0) < 0.2)
        climbed_shaft = true;
    EXPECT_TRUE(climbed_shaft);
    EXPECT_NEAR(route.back().x, 15.0, 1e-6);
    EXPECT_NEAR(route.back().z, 7.0, 1e-6);
  }
}

TEST_F(PlannerNodeTest, MapIndependentPeerGraphSharingGroundAnd3DDrone) {
  // 1. Ground robot merges peer roadmap across completely UNOBSERVED space
  // (map not shared), then routes into the peer's explored corridor.
  {
    auto node = makeNode("map_free_ground");
    // Only observe floor right around robot 1 at (0, 0); x > 1.5 is unknown!
    PlannerNodeTestPeer::observeFloor(*node, -1, 1.5, -1, 1);
    PlannerNodeTestPeer::acceptOdometry(*node, 0, 0, 1);
    PlannerNodeTestPeer::addGlobalVertex(*node, 1, 1.0, 0.0, 0.35, {0});

    mgg::GraphExchange peer;
    for (int i = 0; i < 4; ++i) {
      mgg::GraphExchangeVertex v;
      v.id = i;
      v.robot_id = 2;
      v.state = mgg::StateVec(4.0 + 3.0 * i, 0.0, 0.0, 0.0);
      peer.vertices.push_back(v);
    }
    peer.edges = {{0, 1, 3.0}, {1, 2, 3.0}, {2, 3, 3.0}};
    const auto res = PlannerNodeTestPeer::mergeRoadmap(*node, peer);
    ASSERT_TRUE(res.merged);

    std::vector<geometry_msgs::msg::Point> route;
    std::string reason;
    ASSERT_TRUE(PlannerNodeTestPeer::fastTopologicalGuidance(
        *node, Eigen::Vector3d(14.0, 0.0, 0.35), route, reason))
        << reason;
    bool used_peer = false;
    for (const auto& p : route)
      if (p.x > 9.0 && p.x < 13.5) used_peer = true;
    EXPECT_TRUE(used_peer);
  }

  // 2. Drone shares 3D roadmaps with another aerial peer listed in
  // aerial_peer_robot_ids without shared maps, while ignoring ground peers.
  {
    auto node = makeNode(
        "map_free_drone", "world",
        {rclcpp::Parameter("aerial_peer_robot_ids", std::vector<int64_t>{2}),
         rclcpp::Parameter("neighbour_pose_source", "topic")});
    PlannerNodeTestPeer::setAerialRobot(*node);
    PlannerNodeTestPeer::observeFreeBox(*node, {0, 0, 2.0}, {2, 2, 2});
    PlannerNodeTestPeer::setFlightState(*node, "flying");
    PlannerNodeTestPeer::acceptOdometry(*node, odometryAt(0, 0, 2.0, 1));
    PlannerNodeTestPeer::addGlobalVertex(*node, 1, 1.0, 0.0, 2.0, {0});
    PlannerNodeTestPeer::receiveTransform(*node, "world", "peer2", 0.0, 0.0);
    PlannerNodeTestPeer::receiveTransform(*node, "world", "peer3", 0.0, 0.0);

    // Ground peer (id=3, not in aerial_peer_robot_ids) must be ignored.
    mgg_msgs::msg::Graph ground_msg;
    ground_msg.header.frame_id = "peer3";
    for (int i = 0; i < 2; ++i) {
      mgg_msgs::msg::Vertex v;
      v.id = i;
      v.robot_id = 3;
      v.pose.position.x = 2.0 + i;
      v.pose.position.z = 0.0;
      ground_msg.vertices.push_back(v);
    }
    mgg_msgs::msg::Edge ge;
    ge.source_id = 0;
    ge.target_id = 1;
    ge.weight = 1.0;
    ground_msg.edges.push_back(ge);
    PlannerNodeTestPeer::receiveGraph(*node, ground_msg);
    EXPECT_EQ(PlannerNodeTestPeer::neighbourEdges(*node, 3), 0u);

    // Aerial peer (id=2, in aerial_peer_robot_ids) merges across unknown 3D air.
    mgg_msgs::msg::Graph aerial_msg;
    aerial_msg.header.frame_id = "peer2";
    for (int i = 0; i < 3; ++i) {
      mgg_msgs::msg::Vertex v;
      v.id = i;
      v.robot_id = 2;
      v.pose.position.x = 4.0 + 3.0 * i;
      v.pose.position.z = 4.0 + 1.0 * i;
      aerial_msg.vertices.push_back(v);
    }
    for (int i = 0; i < 2; ++i) {
      mgg_msgs::msg::Edge ae;
      ae.source_id = i;
      ae.target_id = i + 1;
      ae.weight = 3.2;
      aerial_msg.edges.push_back(ae);
    }
    PlannerNodeTestPeer::receiveGraph(*node, aerial_msg);
    EXPECT_GT(PlannerNodeTestPeer::neighbourEdges(*node, 2), 0u);
  }
}

TEST_F(PlannerNodeTest, AerialFastTopologicalGuidanceUsesGroundPeerRoadmap) {
  auto node = makeNode(
      "aerial_uses_ground_roadmap", "world",
      {rclcpp::Parameter("neighbour_pose_source", "topic"),
       rclcpp::Parameter("aerial_home_height_m", 1.2)});
  PlannerNodeTestPeer::setAerialRobot(*node);
  PlannerNodeTestPeer::observeFreeBox(*node, {0, 0, 1.2}, {4, 4, 2});
  PlannerNodeTestPeer::setFlightState(*node, "flying");
  PlannerNodeTestPeer::acceptOdometry(*node, odometryAt(0, 0, 1.2, 1));
  PlannerNodeTestPeer::addGlobalVertex(*node, 1, 2.0, 0.0, 1.2, {0});
  PlannerNodeTestPeer::receiveTransform(*node, "world", "peer3", 0.0, 0.0);

  // Ground peer (id=3) drove east to x=12, then north to y=10 descending to
  // z=-4.0, then west back to x=0, y=10 (around a wall between y=0 and y=10).
  mgg_msgs::msg::Graph ground_msg;
  ground_msg.header.frame_id = "peer3";
  const std::vector<Eigen::Vector3d> gpts{
      {3.0, 0.0, 0.35},  {6.0, 0.0, 0.35},  {9.0, 0.0, 0.35},
      {12.0, 0.0, 0.35}, {12.0, 5.0, -1.5}, {12.0, 10.0, -4.0},
      {6.0, 10.0, -4.0}, {0.0, 10.0, -4.0}};
  for (int i = 0; i < static_cast<int>(gpts.size()); ++i) {
    mgg_msgs::msg::Vertex v;
    v.id = i;
    v.robot_id = 3;
    v.pose.position.x = gpts[i].x();
    v.pose.position.y = gpts[i].y();
    v.pose.position.z = gpts[i].z();
    ground_msg.vertices.push_back(v);
    if (i > 0) {
      mgg_msgs::msg::Edge e;
      e.source_id = i - 1;
      e.target_id = i;
      e.weight = (gpts[i] - gpts[i - 1]).norm();
      ground_msg.edges.push_back(e);
    }
  }
  PlannerNodeTestPeer::receiveGraph(*node, ground_msg);

  // Drone's global_graph_ still keeps ground peer out of MOLA merges,
  // while fastTopologicalGuidanceRoute routes around the wall via the lifted
  // ground peer roadmap in < 5 ms!
  EXPECT_EQ(PlannerNodeTestPeer::neighbourEdges(*node, 3), 0u);
  std::vector<geometry_msgs::msg::Point> route;
  std::string reason;
  ASSERT_TRUE(PlannerNodeTestPeer::fastTopologicalGuidance(
      *node, {0.0, 10.0, -3.15}, route, reason)) << reason;
  ASSERT_GE(route.size(), 6u);
  bool went_around = false;
  for (const auto& pt : route)
    if (pt.x > 10.0) went_around = true;
  EXPECT_TRUE(went_around);
  EXPECT_NEAR(route.back().x, 0.0, 1e-6);
  EXPECT_NEAR(route.back().y, 10.0, 1e-6);
  EXPECT_NEAR(route.back().z, -3.15, 1e-6);
}

TEST_F(PlannerNodeTest, GroundFastTopologicalGuidanceBridgesFragmentedRebuildViaKeyframeChains) {
  auto node = makeNode("ground_kf_chain_bridge");
  PlannerNodeTestPeer::acceptOdometry(*node, odometryAt(0.0, 10.0, -6.4, 1));
  // Home island at (0, 0, 0.35) and robot island at (0..2, 10, -6.05),
  // completely disconnected in global_graph_ (simulating refused ramp/doorway
  // voxel edges during rebuildRoadmapFromTrajectory).
  const int h0 = PlannerNodeTestPeer::addGlobalVertex(*node, 1, 0.0, 0.0, 0.35, {});
  PlannerNodeTestPeer::addGlobalVertex(*node, 1, 1.0, 0.0, 0.35, {h0});
  const int r0 = PlannerNodeTestPeer::addGlobalVertex(*node, 1, 0.0, 10.0, -6.05, {});
  PlannerNodeTestPeer::addGlobalVertex(*node, 1, 1.0, 10.0, -6.05, {r0});

  // Continuous non-tipped driven keyframe chain goes around the corridor
  // (0,0,0) -> (14,0,0) -> (14,10,-6.4) -> (0,10,-6.4).
  PlannerNodeTestPeer::setKeyframeChains(
      *node, {{{0.0, 0.0, 0.05}, {4.0, 0.0, 0.05}, {8.0, 0.0, 0.05},
               {14.0, 0.0, 0.05}, {14.0, 5.0, -3.2}, {14.0, 10.0, -6.4},
               {8.0, 10.0, -6.4}, {4.0, 10.0, -6.4}, {0.0, 10.0, -6.4}}});

  std::vector<geometry_msgs::msg::Point> route;
  std::string reason;
  ASSERT_TRUE(PlannerNodeTestPeer::fastTopologicalGuidance(
      *node, {0.0, 0.0, 0.05}, route, reason)) << reason;
  ASSERT_GE(route.size(), 6u);
  bool went_around = false;
  for (const auto& pt : route)
    if (pt.x > 12.0) went_around = true;
  EXPECT_TRUE(went_around);
  EXPECT_NEAR(route.back().x, 0.0, 1e-6);
  EXPECT_NEAR(route.back().y, 0.0, 1e-6);
}

TEST_F(PlannerNodeTest, GroundFastTopologicalGuidanceReusesDroneExploredCorridorAroundWall) {
  // Reproduces SubT urban scenario: ground robot at (15, 8) with a staging-room
  // ground vertex at (-6, 12) separated from goal (-6, 20) by a solid wall at
  // y in [14, 15], while an aerial peer (id=6) explored the upper corridor
  // (15, 8) -> (15, 17) -> (-6, 17). Ground fast guidance must project and reuse
  // the drone corridor north rather than routing 30 m back to (-6, 12) into the wall.
  auto node = makeNode("ground_drone_corridor", "world",
                       {rclcpp::Parameter("neighbour_pose_source", "topic"),
                        rclcpp::Parameter("communication_range", 50.0),
                        rclcpp::Parameter("aerial_peer_robot_ids", std::vector<int64_t>{6})});
  PlannerNodeTestPeer::acceptOdometry(*node, odometryAt(15.0, 8.0, 0.05, 1));
  PlannerNodeTestPeer::receiveTransform(*node, "world", "peer6", 0.0, 0.0);

  // Own ground vertices from staging room (-6, 12) -> (0, 2) -> (15, 2) -> (15, 8).
  const int g0 = PlannerNodeTestPeer::addGlobalVertex(*node, 1, -6.0, 12.0, 0.35, {});
  const int g1 = PlannerNodeTestPeer::addGlobalVertex(*node, 1, 0.0, 2.0, 0.35, {g0});
  const int g2 = PlannerNodeTestPeer::addGlobalVertex(*node, 1, 15.0, 2.0, 0.35, {g1});
  PlannerNodeTestPeer::addGlobalVertex(*node, 1, 15.0, 8.0, 0.35, {g2});

  // Drone (id=6) flew north up east corridor (15, 9..17) and west along upper corridor (15..-6, 17).
  mgg_msgs::msg::Graph drone_msg;
  drone_msg.header.frame_id = "peer6";
  const std::vector<Eigen::Vector3d> dpts{
      {15.0, 9.5, 1.2}, {15.0, 13.0, 1.2}, {15.0, 17.0, 1.2},
      {8.0, 17.0, 1.2}, {1.0, 17.0, 1.2}, {-6.0, 17.0, 1.2}};
  for (int i = 0; i < static_cast<int>(dpts.size()); ++i) {
    mgg_msgs::msg::Vertex v;
    v.id = i;
    v.robot_id = 6;
    v.pose.position.x = dpts[i].x();
    v.pose.position.y = dpts[i].y();
    v.pose.position.z = dpts[i].z();
    drone_msg.vertices.push_back(v);
    if (i > 0) {
      mgg_msgs::msg::Edge e;
      e.source_id = i - 1;
      e.target_id = i;
      e.weight = (dpts[i] - dpts[i - 1]).norm();
      drone_msg.edges.push_back(e);
    }
  }
  PlannerNodeTestPeer::receiveGraph(*node, drone_msg);

  std::vector<geometry_msgs::msg::Point> route;
  std::string reason;
  ASSERT_TRUE(PlannerNodeTestPeer::fastTopologicalGuidance(
      *node, {-6.0, 20.0, -7.66}, route, reason)) << reason;
  ASSERT_GE(route.size(), 4u);
  bool used_upper_corridor = false;
  bool went_south_backtrack = false;
  for (const auto& pt : route) {
    if (pt.y > 15.5 && pt.x > 0.0) used_upper_corridor = true;
    if (pt.y < 5.0) went_south_backtrack = true;
  }
  EXPECT_TRUE(used_upper_corridor);
  EXPECT_FALSE(went_south_backtrack);
  // Unknown 2D click z=-7.66 should be normalized to floor elevation rather than underground.
  EXPECT_GT(route.back().z, -1.0);
}

TEST_F(PlannerNodeTest, GroundFastTopologicalGuidanceUsesUnseveredAerialRoadmapOverClimb) {
  // Reproduces SubT urban scenario where the drone (id=6) is ALREADY merged
  // into global_graph_ — with its steep 3D climb edge (z=1.2 -> 3.0 -> 1.2)
  // over an obstacle pruned by graph_merge's ground climbability check — while
  // neighbour_roadmaps_ retains the full un-severed aerial graph. Ground fast
  // guidance must prefer the raw neighbour_roadmaps_ copy, project it onto the
  // flat floor first (making |dz_ground| = 0), bridge up to 4 m, and route
  // around the wall into the upper corridor.
  auto node = makeNode("ground_drone_climb", "world",
                       {rclcpp::Parameter("neighbour_pose_source", "topic"),
                        rclcpp::Parameter("communication_range", 50.0),
                        rclcpp::Parameter("aerial_peer_robot_ids", std::vector<int64_t>{6})});
  PlannerNodeTestPeer::acceptOdometry(*node, odometryAt(0.0, 0.0, 0.05, 1));
  PlannerNodeTestPeer::receiveTransform(*node, "world", "peer6", 0.0, 0.0);

  // Ground robot has own vertex at (0, 0) and a dead-end staging vertex at (2, 10).
  const int g0 = PlannerNodeTestPeer::addGlobalVertex(*node, 1, 0.0, 0.0, 0.40, {});
  PlannerNodeTestPeer::addGlobalVertex(*node, 1, 2.0, 10.0, 0.40, {g0});

  // Drone's merged copy in global_graph_ is severed at the climb: (3.2, -0.5) has
  // NO edge to (7.0, 0.0) .. (14.0, 16.0) .. (2.0, 16.0) because of the altitude jump!
  PlannerNodeTestPeer::addGlobalVertex(*node, 6, 3.2, -0.5, 1.4, {});
  const int d_east = PlannerNodeTestPeer::addGlobalVertex(*node, 6, 14.0, 0.0, 1.4, {});
  const int d_ne = PlannerNodeTestPeer::addGlobalVertex(*node, 6, 14.0, 16.0, 1.4, {d_east});
  PlannerNodeTestPeer::addGlobalVertex(*node, 6, 2.0, 16.0, 1.4, {d_ne});

  // Full un-severed drone roadmap in neighbour_roadmaps_ includes a steep 3D climb
  // from z=1.2 up to z=3.4 over flat ground at x=6.0, then back to z=1.2.
  mgg_msgs::msg::Graph drone_msg;
  drone_msg.header.frame_id = "peer6";
  const std::vector<Eigen::Vector3d> dpts{
      {3.2, -0.5, 1.2}, {6.0, 0.0, 3.4}, {9.0, 0.0, 1.2},
      {14.0, 0.0, 1.2}, {14.0, 8.0, 1.2}, {14.0, 16.0, 1.2},
      {8.0, 16.0, 1.2}, {2.0, 16.0, 1.2}};
  for (int i = 0; i < static_cast<int>(dpts.size()); ++i) {
    mgg_msgs::msg::Vertex v;
    v.id = i;
    v.robot_id = 6;
    v.pose.position.x = dpts[i].x();
    v.pose.position.y = dpts[i].y();
    v.pose.position.z = dpts[i].z();
    drone_msg.vertices.push_back(v);
    if (i > 0) {
      mgg_msgs::msg::Edge e;
      e.source_id = i - 1;
      e.target_id = i;
      e.weight = (dpts[i] - dpts[i - 1]).norm();
      drone_msg.edges.push_back(e);
    }
  }
  PlannerNodeTestPeer::receiveGraph(*node, drone_msg);

  std::vector<geometry_msgs::msg::Point> route;
  std::string reason;
  ASSERT_TRUE(PlannerNodeTestPeer::fastTopologicalGuidance(
      *node, {2.0, 17.0, -7.66}, route, reason)) << reason;
  ASSERT_GE(route.size(), 5u);
  bool went_east_around = false;
  for (const auto& pt : route) {
    if (pt.x > 12.0 && pt.y > 10.0) went_east_around = true;
  }
  EXPECT_TRUE(went_east_around) << "Route must bridge 3.2m to un-severed drone roadmap and go east around wall";
}

TEST_F(PlannerNodeTest, GroundFastTopologicalGuidanceDoesNotBacktrackUpRampToUpperFloor) {
  // Reproduces SubT urban R1 backtrack bug: R1 is at the bottom of a ramp
  // (-27, 16, z=1.8), 9 m from a 2D unknown-z click (-21, 9, z=-7.66) just
  // around a corner wall (x=-24, y=12..35). Upper-floor vertices at (2, 43, z=7.6)
  // are 41 m away on another floor where casting a ray at z=7.6 passes over
  // unknown space above the lower chamber. Guidance must stay near the bottom
  // of the ramp instead of backtracking 45 m up two ramps to z=7.6!
  auto node = makeNode("ground_no_ramp_backtrack", "world");
  PlannerNodeTestPeer::acceptOdometry(*node, odometryAt(-27.0, 16.0, 1.8, 1));

  // Upper floor -> ramp 1 -> mid landing -> ramp 2 -> bottom (-27, 16, 1.8).
  const int u0 = PlannerNodeTestPeer::addGlobalVertex(*node, 1, 2.0, 43.0, 7.6, {});
  const int u1 = PlannerNodeTestPeer::addGlobalVertex(*node, 1, -12.0, 41.0, 4.5, {u0});
  const int u2 = PlannerNodeTestPeer::addGlobalVertex(*node, 1, -25.5, 36.0, 4.5, {u1});
  const int u3 = PlannerNodeTestPeer::addGlobalVertex(*node, 1, -26.0, 26.0, 3.2, {u2});
  PlannerNodeTestPeer::addGlobalVertex(*node, 1, -27.0, 16.0, 1.8, {u3});

  // Install scene map with a corner wall at x in [-24.4, -23.6], y in [12, 20],
  // z in [1.0, 3.0] so (-27, 16, 1.8) -> (-21, 9, 1.8) is blocked by the corner
  // wall while (2, 43, 7.6) -> (-21, 9, 7.6) passes clear above the lower floor.
  auto scene = std::make_unique<mgg_test::NativeSceneMap>();
  std::vector<Eigen::Vector3d> wall_pts;
  for (double y = 12.0; y <= 20.0; y += 0.2) {
    for (double z = 1.0; z <= 3.0; z += 0.2) {
      wall_pts.emplace_back(-24.0, y, z);
    }
  }
  scene->insertPointCloud(wall_pts, Eigen::Vector3d(-27.0, 16.0, 2.2));
  PlannerNodeTestPeer::useSceneMap(*node, std::move(scene));

  std::vector<geometry_msgs::msg::Point> route;
  std::string reason;
  ASSERT_TRUE(PlannerNodeTestPeer::fastTopologicalGuidance(
      *node, {-21.0, 9.0, -7.66}, route, reason)) << reason;
  for (const auto& pt : route) {
    EXPECT_LT(pt.y, 20.0) << "Must not backtrack up the ramp toward upper floor";
    EXPECT_LT(pt.z, 3.0) << "Must stay on lower floor instead of climbing to z=7.6";
  }
}

TEST_F(PlannerNodeTest, GroundMidLandingDoesNotClimbBackToUpperFloorDeadEnd) {
  // Reproduces robot_0 at mid-landing (-18.4, 39.65, z=4.48) wanting lower-floor
  // 2D click (-21.24, 8.83, z=-7.66) while an upper-floor staging corner
  // (-6.6, 17.2, z=7.73) is closer in 2D XY (16.9 m vs 31.0 m) but walled in
  // on a higher floor. Must stay on mid-landing (z <= 5.0), NOT climb back to z=7.73!
  auto node = makeNode("ground_mid_landing_no_climb", "world");
  PlannerNodeTestPeer::acceptOdometry(*node, odometryAt(-18.4, 39.65, 4.48, 1));

  const int sw = PlannerNodeTestPeer::addGlobalVertex(*node, 1, -6.6, 17.2, 7.73, {});
  const int st = PlannerNodeTestPeer::addGlobalVertex(*node, 1, 17.5, 27.0, 7.73, {sw});
  const int ne = PlannerNodeTestPeer::addGlobalVertex(*node, 1, 24.5, 43.0, 7.73, {st});
  const int r1 = PlannerNodeTestPeer::addGlobalVertex(*node, 1, -4.0, 43.5, 6.2, {ne});
  PlannerNodeTestPeer::addGlobalVertex(*node, 1, -18.4, 39.65, 4.48, {r1});

  auto scene = std::make_unique<mgg_test::NativeSceneMap>();
  // Solid wall along x=-7.0 and y=16.5 enclosing the upper-floor staging corner.
  std::vector<Eigen::Vector3d> wall_pts;
  for (double y = 15.0; y <= 22.0; y += 0.2) {
    for (double z = 7.0; z <= 9.0; z += 0.2) wall_pts.emplace_back(-7.0, y, z);
  }
  for (double x = -7.0; x <= -2.0; x += 0.2) {
    for (double z = 7.0; z <= 9.0; z += 0.2) wall_pts.emplace_back(x, 16.5, z);
  }
  scene->insertPointCloud(wall_pts, Eigen::Vector3d(-5.0, 19.0, 8.2));
  PlannerNodeTestPeer::useSceneMap(*node, std::move(scene));

  std::vector<geometry_msgs::msg::Point> route;
  std::string reason;
  ASSERT_TRUE(PlannerNodeTestPeer::fastTopologicalGuidance(
      *node, {-21.24, 8.83, -7.66}, route, reason)) << reason;
  for (const auto& pt : route) {
    EXPECT_LT(pt.z, 5.5) << "Must not climb back up Ramp 1 to upper-floor staging corner";
  }
}

TEST_F(PlannerNodeTest, GroundFastTopologicalGuidanceBridgesOverlappingPeerCorridorWithoutDetour) {
  // Reproduces Botman choosing a long detour back to an old rendezvous point:
  // Robot 1 (own) is at (-3.4, 4.4) with its own chain heading south-east to
  // (-1.6, -1.4), where it originally merged with Peer 2 (Aslan). Peer 2 also
  // has vertices right nearby at (-5.0, 3.0) leading directly to (-11.8, -6.2).
  // Fast topological guidance must bridge directly across the 2.1 m gap to
  // (-5.0, 3.0) instead of detouring south-east through (-1.6, -1.4).
  auto node = makeNode("ground_peer_bridge_shortcut", "world");
  PlannerNodeTestPeer::acceptOdometry(*node, odometryAt(-3.4, 4.4, 0.05, 1));

  // Own chain (robot 1): (-3.4, 4.4) -> (-2.5, 1.5) -> (-1.6, -1.4)
  const int r0 = PlannerNodeTestPeer::addGlobalVertex(*node, 1, -1.6, -1.4, 0.35, {});
  const int r1 = PlannerNodeTestPeer::addGlobalVertex(*node, 1, -2.5, 1.5, 0.35, {r0});
  PlannerNodeTestPeer::addGlobalVertex(*node, 1, -3.4, 4.4, 0.35, {r1});

  // Peer 2 (merged ONLY at the old rendezvous r0 = (-1.6, -1.4)!):
  // (-1.6, -1.4) -> (-3.5, -1.0) -> (-5.0, 3.0) -> (-8.5, -1.5) -> (-11.8, -6.2)
  const int p0 = PlannerNodeTestPeer::addGlobalVertex(*node, 2, -1.8, -1.4, 0.35, {r0});
  const int p1 = PlannerNodeTestPeer::addGlobalVertex(*node, 2, -3.5, -1.0, 0.35, {p0});
  const int p2 = PlannerNodeTestPeer::addGlobalVertex(*node, 2, -5.0, 3.0, 0.35, {p1});
  const int p3 = PlannerNodeTestPeer::addGlobalVertex(*node, 2, -8.5, -1.5, 0.35, {p2});
  PlannerNodeTestPeer::addGlobalVertex(*node, 2, -11.8, -6.2, 0.35, {p3});

  std::vector<geometry_msgs::msg::Point> route;
  std::string reason;
  ASSERT_TRUE(PlannerNodeTestPeer::fastTopologicalGuidance(
      *node, {-11.8, -6.2, 0.35}, route, reason)) << reason;
  ASSERT_GE(route.size(), 3u);
  bool detoured_east = false;
  for (const auto& pt : route) {
    if (pt.x > -2.8 && pt.y < 2.0) detoured_east = true;
  }
  EXPECT_FALSE(detoured_east) << "Route detoured south-east to old rendezvous instead of bridging nearby peer vertex";
  EXPECT_NEAR(route.back().x, -11.8, 1e-6);
  EXPECT_NEAR(route.back().y, -6.2, 1e-6);
}

TEST_F(PlannerNodeTest, DiscoveryTargetStaysFixedAcrossSmallPoseJitterUntilArrival) {
  // Without coverage_ (hardware frontier tour), 1 Hz local-graph rebuilds shift
  // leaf coordinates with small pose/scan jitter. refreshTour() must pin the
  // committed discovery target's coordinates until the robot arrives (or the
  // cluster disappears / is set aside) instead of superseding the route every 1 s.
  auto node = makeNode("v2_discovery_stable", "world",
      {rclcpp::Parameter("fleet.enabled", false)});
  PlannerNodeTestPeer::seeAllRound(*node);
  PlannerNodeTestPeer::setTour(*node, true, 1);
  PlannerNodeTestPeer::observeFloor(*node, -1.0, 1.0, -1.0, 1.0);
  PlannerNodeTestPeer::acceptOdometry(*node, 0.0, 0.0, 1);
  // Paths of at most 0.71 m: shorter than principle_path_min_length so
  // refreshTour() takes the unclustered local discovery path.
  PlannerNodeTestPeer::setLattice(*node, {-0.5, -0.5}, {0.5, 0.5});
  GuidanceListener listener("discovery_stable_listener");
  const auto first = listener.cycle(*node);
  ASSERT_EQ(first.kind, first.TARGET) << first.reason;
  EXPECT_NE(first.reason.find("unclustered frontier target"), std::string::npos);
  // Small 8 cm pose jitter shifts every local_graph_ vertex by 8 cm:
  // committed discovery target coordinates must stay bit-identical.
  PlannerNodeTestPeer::acceptOdometry(*node, 0.08, 0.03, 2);
  const auto second = listener.cycle(*node);
  ASSERT_EQ(second.kind, second.TARGET) << second.reason;
  EXPECT_DOUBLE_EQ(second.target.x, first.target.x);
  EXPECT_DOUBLE_EQ(second.target.y, first.target.y);
  // Once the robot reaches within arrival radius of the discovery target,
  // refreshTour() releases it and advances to a new target (or NONE).
  PlannerNodeTestPeer::acceptOdometry(*node, first.target.x, first.target.y, 3);
  const auto arrived = listener.cycle(*node);
  if (arrived.kind == arrived.TARGET) {
    EXPECT_GT(std::hypot(arrived.target.x - first.target.x,
                         arrived.target.y - first.target.y), 0.3);
  }
}

#endif  // MGG_DRONE_PLAN_REQUEST_FIXTURE_ONLY
}  // namespace mgg_ros
