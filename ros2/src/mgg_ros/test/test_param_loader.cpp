// Tests for the ROS 2 parameter boundary.

#include <memory>
#include <limits>

#include <gtest/gtest.h>
#include <rclcpp/rclcpp.hpp>

#include "mgg_ros/param_loader.h"
#include "mgg_ros/planner_node.h"

namespace {

using mgg_ros::ParamLoader;

class ParamFixture : public ::testing::Test {
 protected:
  void SetUp() override {
    rclcpp::NodeOptions opts;
    // Mirrors how the planner node is constructed: anything present in the
    // YAML is declared for us, so the loader can read nested names without
    // declaring 200 parameters by hand.
    opts.automatically_declare_parameters_from_overrides(true);
    opts.parameter_overrides({
        {"PlanningParams.edge_length_max", 3.0},
        {"PlanningParams.edge_length_min", 0.75},
        {"PlanningParams.build_grid_local_graph", true},
        {"PlanningParams.global_frame_id", std::string("R1/world")},
        {"PlanningParams.type", std::string("kAdaptiveExploration")},
        {"PlanningParams.viewpoint_clearance_margin", 0.15},
        {"PlanningParams.aerial_viewpoint_clearance_margin", 0.8},
        {"PlanningParams.max_step_height", 0.15},
        {"PlanningParams.max_cross_slope", 0.1745},
        {"PlanningParams.max_footprint_tilt", 0.3491},
        {"PlanningParams.max_footprint_step", 0.12},
        {"PlanningParams.departure_reverse_allowed", false},
        {"PlanningParams.reverse_exit_max_length", 7.0},
        {"PlanningParams.min_observed_ground_fraction", 0.6},
        {"PlanningParams.max_footprint_cell_rise", 0.13},
        {"PlanningParams.path_clearance_margin", 0.6},
        {"PlanningParams.max_goal_ground_rise", 3.5},
        {"PlanningParams.path_direction_min_factor", 0.5},
        {"PlanningParams.ground_frontier_height_margin", 0.75},
        {"PlanningParams.ground_gain_full_scan", true},
        {"PlanningParams.ground_gain_angular_resolution_deg", 10.0},
        {"PlanningParams.ground_gain_max_range", 10.0},
        {"PlanningParams.low_gain_voxels", 25.0},
        {"PlanningParams.low_gain_handoff_min_voxels", 12.0},
        {"PlanningParams.global_search_time_budget_s", 0.5},
        {"PlanningParams.no_go_radius_m", 2.0},
        {"RobotParams.type", std::string("kGroundRobot")},
        {"RobotParams.size", std::vector<double>{0.8, 0.8, 0.2}},
        {"RobotParams.bound_mode", std::string("kExtendedBound")},
        {"BoundedSpaceParams.GridGraphLocal.min_val",
         std::vector<double>{-10.0, -10.0, -1.0}},
        {"BoundedSpaceParams.GridGraphLocal.max_val",
         std::vector<double>{10.0, 10.0, 0.2}},
        {"BoundedSpaceParams.GridGraphLocal.resolution",
         std::vector<double>{0.5, 0.5, 0.2}},
        {"SensorParams.sensor_list", std::vector<std::string>{"VLP16"}},
        {"SensorParams.VLP16.type", std::string("kLidar")},
        {"SensorParams.VLP16.max_range", 20.0},
        {"SensorParams.VLP16.mount_height", 0.72},
        {"SensorParams.VLP16.fov", std::vector<double>{6.283185307179586,
                                                       0.5235987755982988}},
        {"SensorParams.VLP16.resolution",
         std::vector<double>{0.08726646259971647, 0.08726646259971647}},
        // Tour and fleet parameters under their design names. claim_ttl_s
        // is a YAML integer, as SwarmDeck's SubT override (600) is written;
        // the merge radius is out of range and is clamped.
        {"tour.enabled", false},
        {"tour.min_cluster_gain", 250.0},
        {"tour.commit_margin", 0.3},
        {"tour.minimum_residence_s", 4.0},
        {"tour.route_retry_s", 12.0},
        {"fleet.claim_ttl_s", 600},
        {"fleet.balance_weight", 0.5},
        {"fleet.cluster_merge_radius_m", 0.0},
        // A rad() expression that was never evaluated: what an unconverted
        // ROS 1 config looks like from ROS 2's side.
        {"Broken.angle", std::string("rad(2.0*pi)")},
    });
    node_ = std::make_shared<rclcpp::Node>("param_test", opts);
  }
  std::shared_ptr<rclcpp::Node> node_;
};

TEST_F(ParamFixture, SelectorParamsDefaultsAndOverrides) {
  auto params = mgg_ros::loadSelectorParams(*node_);
  EXPECT_EQ(params.window.window_size_m, Eigen::Vector3d(20, 20, 8));
  EXPECT_DOUBLE_EQ(params.window.resolution, 0.2);
  EXPECT_TRUE(params.window.follow_vertical);
  EXPECT_TRUE(std::isnan(params.selector.handover_distance_m));
  EXPECT_TRUE(std::isnan(params.selector.v_max_mps));
  EXPECT_TRUE(std::isnan(params.selector.yaw_rate_max_rps));
  node_->set_parameters({
      rclcpp::Parameter("viewpoint_selector.band_low_m", 1.2),
      rclcpp::Parameter("viewpoint_selector.handover_distance_m", 4.9),
      rclcpp::Parameter("viewpoint_selector.v_max_mps", 1.5),
      rclcpp::Parameter("viewpoint_selector.yaw_rate_max_rps", 0.7),
      rclcpp::Parameter("viewpoint_selector.window_size_m", std::vector<double>{18, 18, 10}),
      rclcpp::Parameter("viewpoint_selector.deadline_ms", 70.0)});
  params = mgg_ros::loadSelectorParams(*node_);
  EXPECT_DOUBLE_EQ(params.selector.viewpoint.band_low_m, 1.2);
  EXPECT_DOUBLE_EQ(params.selector.handover_distance_m, 4.9);
  EXPECT_DOUBLE_EQ(params.selector.v_max_mps, 1.5);
  EXPECT_DOUBLE_EQ(params.selector.yaw_rate_max_rps, 0.7);
  EXPECT_DOUBLE_EQ(params.selector.deadline_ms, 70.0);
  EXPECT_EQ(params.window.window_size_m, Eigen::Vector3d(18, 18, 10));
  node_->set_parameter(rclcpp::Parameter("viewpoint_selector.window_size_m", std::vector<double>{18, 18}));
  EXPECT_THROW(mgg_ros::loadSelectorParams(*node_), std::invalid_argument);
}

TEST_F(ParamFixture, RejectsHalfConfiguredPhysicalBody) {
  for (const auto& key : {"physical_size", "physical_center_offset"}) {
    rclcpp::NodeOptions opts;
    opts.automatically_declare_parameters_from_overrides(true);
    opts.parameter_overrides({
        {std::string("RobotParams.") + key, std::vector<double>{1.0, .8, .6}},
        {"RobotParams.relax_ratio", .25},
        {"RobotParams.safety_extension", std::vector<double>{.1, .2, .3}},
        {"RobotParams.bound_mode", std::string("kExactBound")}});
    auto node = std::make_shared<rclcpp::Node>("half_physical", opts);
    mgg::RobotParams robot;
    EXPECT_FALSE(mgg_ros::loadRobotParams(ParamLoader(node.get()), "RobotParams", robot));
    EXPECT_FALSE(robot.physical_size.has_value());
    EXPECT_FALSE(robot.physical_center_offset.has_value());
    EXPECT_DOUBLE_EQ(robot.relax_ratio, .25);
    EXPECT_TRUE(robot.safety_extension.isApprox(Eigen::Vector3d(.1, .2, .3)));
    EXPECT_EQ(robot.bound_mode, mgg::BoundModeType::kExactBound);
  }
}

TEST_F(ParamFixture, HalfConfiguredPhysicalBodyRefusesNodeStartup) {
  for (const auto& key : {"physical_size", "physical_center_offset"}) {
    SCOPED_TRACE(key);
    rclcpp::NodeOptions opts;
    opts.automatically_declare_parameters_from_overrides(true);
    opts.parameter_overrides({
        {"map.backend", std::string("mola_snapshot")},
        {"map.mola.peer_root", std::string("/tmp/mgg-r7-startup-no-product")},
        {std::string("RobotParams.") + key, std::vector<double>{1.0, .8, .6}}});
    try {
      auto node = std::make_shared<mgg_ros::PlannerNode>(opts);
      FAIL() << "half-set physical geometry must refuse startup";
    } catch (const std::invalid_argument& error) {
      const std::string message = error.what();
      EXPECT_NE(message.find("RobotParams"), std::string::npos);
      EXPECT_NE(message.find("physical_size"), std::string::npos);
      EXPECT_NE(message.find("physical_center_offset"), std::string::npos);
    }
  }
}

TEST_F(ParamFixture, FullPhysicalBodyPairLoadsAllRobotFields) {
  node_->declare_parameter("RobotParams.physical_size", std::vector<double>{1.024, .778, .660});
  node_->declare_parameter("RobotParams.physical_center_offset", std::vector<double>{-.16, 0, -.605});
  node_->declare_parameter("RobotParams.relax_ratio", .25);
  node_->declare_parameter("RobotParams.safety_extension", std::vector<double>{.1, .2, .3});
  node_->set_parameter(rclcpp::Parameter("RobotParams.bound_mode", "kExactBound"));
  mgg::RobotParams robot;
  ASSERT_TRUE(mgg_ros::loadRobotParams(ParamLoader(node_.get()), "RobotParams", robot));
  ASSERT_TRUE(robot.physical_size.has_value());
  ASSERT_TRUE(robot.physical_center_offset.has_value());
  EXPECT_TRUE(robot.physical_size->isApprox(Eigen::Vector3d(1.024, .778, .660)));
  EXPECT_TRUE(robot.physical_center_offset->isApprox(Eigen::Vector3d(-.16, 0, -.605)));
  EXPECT_DOUBLE_EQ(robot.relax_ratio, .25);
  EXPECT_TRUE(robot.safety_extension.isApprox(Eigen::Vector3d(.1, .2, .3)));
  EXPECT_EQ(robot.bound_mode, mgg::BoundModeType::kExactBound);
  EXPECT_TRUE(robot.size.isApprox(Eigen::Vector3d(.8, .8, .2)));
}

TEST_F(ParamFixture, ReadsNestedNamesUsingTheRos1Spelling) {
  ParamLoader p(node_.get());
  double v = 0.0;
  // Written with '/', as every ported call site does.
  EXPECT_TRUE(p.get("PlanningParams/edge_length_max", v));
  EXPECT_DOUBLE_EQ(v, 3.0);
}

TEST_F(ParamFixture, MissingParameterLeavesTheDefaultAlone) {
  ParamLoader p(node_.get());
  double v = 42.0;
  EXPECT_FALSE(p.get("PlanningParams/not_a_real_parameter", v));
  EXPECT_DOUBLE_EQ(v, 42.0);
  EXPECT_FALSE(p.missing().empty());
}

TEST_F(ParamFixture, LoadsPlanningParams) {
  ParamLoader p(node_.get());
  mgg::PlanningParams params;
  ASSERT_TRUE(mgg_ros::loadPlanningParams(p, "PlanningParams", params));
  EXPECT_DOUBLE_EQ(params.edge_length_max, 3.0);
  EXPECT_DOUBLE_EQ(params.edge_length_min, 0.75);
  EXPECT_TRUE(params.build_grid_local_graph);
  EXPECT_EQ(params.global_frame_id, "R1/world");
  EXPECT_EQ(params.type, mgg::PlanningModeType::kAdaptiveExploration);
  EXPECT_DOUBLE_EQ(params.viewpoint_clearance_margin, 0.15);
  EXPECT_DOUBLE_EQ(params.aerial_viewpoint_clearance_margin, 0.8);
  EXPECT_DOUBLE_EQ(params.max_step_height, 0.15);
  EXPECT_DOUBLE_EQ(params.max_cross_slope, 0.1745);
  EXPECT_DOUBLE_EQ(params.max_footprint_tilt, 0.3491);
  EXPECT_DOUBLE_EQ(params.max_footprint_step, 0.12);
  EXPECT_FALSE(params.departure_reverse_allowed);
  EXPECT_DOUBLE_EQ(params.reverse_exit_max_length, 7.0);
  EXPECT_DOUBLE_EQ(params.min_observed_ground_fraction, 0.6);
  EXPECT_DOUBLE_EQ(params.max_footprint_cell_rise, 0.13);
  EXPECT_DOUBLE_EQ(params.path_clearance_margin, 0.6);
  EXPECT_DOUBLE_EQ(params.max_goal_ground_rise, 3.5);
  EXPECT_DOUBLE_EQ(params.path_direction_min_factor, 0.5);
  EXPECT_DOUBLE_EQ(params.ground_frontier_height_margin, 0.75);
  EXPECT_TRUE(params.ground_gain_full_scan);
  EXPECT_DOUBLE_EQ(params.ground_gain_angular_resolution_deg, 10.0);
  EXPECT_DOUBLE_EQ(params.ground_gain_max_range, 10.0);
  EXPECT_DOUBLE_EQ(params.low_gain_voxels, 25.0);
  EXPECT_DOUBLE_EQ(params.low_gain_handoff_min_voxels, 12.0);
  EXPECT_DOUBLE_EQ(params.global_search_time_budget_s, 0.5);
  EXPECT_DOUBLE_EQ(params.no_go_radius_m, 2.0);
  // Absent from the overrides, so the struct default survives.
  EXPECT_DOUBLE_EQ(params.v_max, 0.2);
}

TEST_F(ParamFixture, RejectsInvalidStepHeight) {
  for (double value : {-0.1, std::numeric_limits<double>::infinity(),
                       std::numeric_limits<double>::quiet_NaN()}) {
    rclcpp::NodeOptions options;
    options.parameter_overrides({{"PlanningParams.max_step_height", value}});
    options.automatically_declare_parameters_from_overrides(true);
    auto node = std::make_shared<rclcpp::Node>("invalid_step_height", options);
    ParamLoader loader(node.get());
    mgg::PlanningParams params;
    EXPECT_FALSE(mgg_ros::loadPlanningParams(loader, "PlanningParams", params));
  }
}

TEST_F(ParamFixture, AbsentStepHeightPreservesDefault) {
  auto node = std::make_shared<rclcpp::Node>("step_height_default");
  ParamLoader loader(node.get());
  mgg::PlanningParams params;
  const double expected = params.max_step_height;
  ASSERT_TRUE(mgg_ros::loadPlanningParams(loader, "PlanningParams", params));
  EXPECT_DOUBLE_EQ(params.max_step_height, expected);
}

TEST_F(ParamFixture, LoadsRobotParams) {
  ParamLoader p(node_.get());
  mgg::RobotParams robot;
  ASSERT_TRUE(mgg_ros::loadRobotParams(p, "RobotParams", robot));
  EXPECT_EQ(robot.type, mgg::RobotType::kGroundRobot);
  EXPECT_TRUE(robot.size.isApprox(Eigen::Vector3d(0.8, 0.8, 0.2)));
  EXPECT_EQ(robot.bound_mode, mgg::BoundModeType::kExtendedBound);
}

TEST_F(ParamFixture, CoverageTypeIsExplicitAndKeepsGroundPlatformsDistinct) {
  mgg::RobotParams absent;
  ASSERT_TRUE(mgg_ros::loadRobotParams(ParamLoader(node_.get()), "RobotParams", absent));
  EXPECT_EQ(absent.coverage_type, -1);
  node_->declare_parameter("RobotParams.coverage_type", 0);
  for (int index = 0; index < 4; ++index) {
    node_->set_parameter(rclcpp::Parameter("RobotParams.coverage_type", index));
    node_->set_parameter(rclcpp::Parameter("RobotParams.type",
        index == 3 ? "kAerialRobot" : "kGroundRobot"));
    mgg::RobotParams robot;
    ASSERT_TRUE(mgg_ros::loadRobotParams(ParamLoader(node_.get()), "RobotParams", robot));
    EXPECT_EQ(robot.coverage_type, index);
  }
}

TEST_F(ParamFixture, CoverageTypeRejectsInvalidValuesAndLayerMismatch) {
  for (const auto& value : std::vector<rclcpp::Parameter>{
      {"RobotParams.coverage_type", -1}, {"RobotParams.coverage_type", 4},
      {"RobotParams.coverage_type", std::int64_t(1) << 32},
      {"RobotParams.coverage_type", 1.0}, {"RobotParams.coverage_type", true},
      {"RobotParams.coverage_type", "spot"}, {"RobotParams.coverage_type", 3}}) {
    rclcpp::NodeOptions options;
    options.automatically_declare_parameters_from_overrides(true);
    options.parameter_overrides({value});  // Default ground type.
    auto node = std::make_shared<rclcpp::Node>("bad_coverage_type", options);
    mgg::RobotParams robot;
    EXPECT_FALSE(mgg_ros::loadRobotParams(ParamLoader(node.get()), "RobotParams", robot));
    EXPECT_EQ(robot.coverage_type, -1);
  }
  node_->declare_parameter("RobotParams.coverage_type", 0);
  node_->set_parameter(rclcpp::Parameter("RobotParams.type", "kAerialRobot"));
  mgg::RobotParams robot;
  EXPECT_FALSE(mgg_ros::loadRobotParams(ParamLoader(node_.get()), "RobotParams", robot));
}

TEST_F(ParamFixture, LoadsGridGraphParamsFromTheNamedResolutionField) {
  ParamLoader p(node_.get());
  mgg::GridGraphParams grid;
  ASSERT_TRUE(mgg_ros::loadGridGraphParams(
      p, "BoundedSpaceParams/GridGraphLocal", grid));
  EXPECT_TRUE(grid.resolution.isApprox(Eigen::Vector3d(0.5, 0.5, 0.2)));
  EXPECT_TRUE(grid.min_val.isApprox(Eigen::Vector3d(-10.0, -10.0, -1.0)));
}

TEST_F(ParamFixture, LoadsSensorsAndBuildsTheRayTable) {
  ParamLoader p(node_.get());
  std::unordered_map<std::string, mgg::SensorParams> sensors;
  ASSERT_TRUE(mgg_ros::loadSensorSet(p, "SensorParams", sensors));
  ASSERT_EQ(sensors.count("VLP16"), 1u);
  const mgg::SensorParams& s = sensors.at("VLP16");
  // loadSensorParams must call update(): skipping it is what left the ROS 1
  // struct with an uninitialised rotation.
  EXPECT_TRUE(s.isReady());
  EXPECT_DOUBLE_EQ(s.max_range, 20.0);
  EXPECT_DOUBLE_EQ(s.mount_height, 0.72);
}

TEST_F(ParamFixture, LoadsTourAndFleetParams) {
  ParamLoader p(node_.get());
  mgg::TourParams tour;
  ASSERT_TRUE(mgg_ros::loadTourParams(p, "tour", tour));
  EXPECT_FALSE(tour.enabled);
  EXPECT_DOUBLE_EQ(tour.min_cluster_gain, 250.0);
  EXPECT_DOUBLE_EQ(tour.commit_margin, 0.3);
  EXPECT_DOUBLE_EQ(tour.minimum_residence_s, 4.0);
  EXPECT_DOUBLE_EQ(tour.route_retry_s, 12.0);
  // Absent from the overrides: the design default survives.
  EXPECT_DOUBLE_EQ(tour.cluster_id_cell_m, 1.0);

  mgg::FleetParams fleet;
  ASSERT_TRUE(mgg_ros::loadFleetParams(p, "fleet", fleet));
  EXPECT_TRUE(fleet.enabled);
  EXPECT_DOUBLE_EQ(fleet.claim_ttl_s, 600.0);
  EXPECT_DOUBLE_EQ(fleet.balance_weight, 0.5);
  EXPECT_DOUBLE_EQ(fleet.cluster_merge_radius_m, mgg::kMinClusterCellM);
}

// An unconverted ROS 1 config reaches ROS 2 with rad()/deg() still as strings.
// That must be reported, not silently read as zero.
TEST(ParamLoader, APlanningSpeedThatIsNotPositiveIsRefused) {
  // Bids are costed at v_max (review r0, P1): a robot without a speed
  // would bid no time at all.
  for (const double v_max : {0.0, -1.0}) {
    rclcpp::NodeOptions opts;
    opts.automatically_declare_parameters_from_overrides(true);
    opts.parameter_overrides({{"PlanningParams.v_max", v_max}});
    auto node = std::make_shared<rclcpp::Node>("param_speed_test", opts);
    ParamLoader p(node.get());
    mgg::PlanningParams params;
    EXPECT_FALSE(mgg_ros::loadPlanningParams(p, "PlanningParams", params))
        << v_max;
  }
}

TEST(ParamLoader, ReverseExitLengthMustBeFiniteAndNonnegative) {
  for (const double length : {-1.0, std::numeric_limits<double>::infinity(),
                               std::numeric_limits<double>::quiet_NaN()}) {
    rclcpp::NodeOptions opts;
    opts.automatically_declare_parameters_from_overrides(true);
    opts.parameter_overrides({{"PlanningParams.reverse_exit_max_length", length}});
    auto node = std::make_shared<rclcpp::Node>("reverse_exit_length", opts);
    ParamLoader loader(node.get());
    mgg::PlanningParams params;
    EXPECT_FALSE(mgg_ros::loadPlanningParams(loader, "PlanningParams", params));
  }
}

TEST(ParamLoader, GroundGainOverridesRejectInvalidValues) {
  for (const std::string name : {"ground_gain_angular_resolution_deg", "ground_gain_max_range"}) {
    for (double value : {-1.0, std::numeric_limits<double>::infinity(),
                         std::numeric_limits<double>::quiet_NaN()}) {
      rclcpp::NodeOptions options;
      options.automatically_declare_parameters_from_overrides(true);
      options.parameter_overrides({{"PlanningParams." + name, value}});
      auto node = std::make_shared<rclcpp::Node>("invalid_gain_model", options);
      ParamLoader loader(node.get());
      mgg::PlanningParams params;
      EXPECT_FALSE(mgg_ros::loadPlanningParams(loader, "PlanningParams", params));
    }
  }
  rclcpp::NodeOptions options;
  options.automatically_declare_parameters_from_overrides(true);
  options.parameter_overrides({{"PlanningParams.ground_gain_angular_resolution_deg", 181.0}});
  auto node = std::make_shared<rclcpp::Node>("invalid_gain_angle", options);
  ParamLoader loader(node.get());
  mgg::PlanningParams params;
  EXPECT_FALSE(mgg_ros::loadPlanningParams(loader, "PlanningParams", params));
}

TEST_F(ParamFixture, UnevaluatedAngleExpressionIsRejected) {
  ParamLoader p(node_.get());
  double v = -1.0;
  EXPECT_FALSE(p.get("Broken/angle", v));
  EXPECT_DOUBLE_EQ(v, -1.0);
}

}  // namespace

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  ::testing::InitGoogleTest(&argc, argv);
  const int rc = RUN_ALL_TESTS();
  rclcpp::shutdown();
  return rc;
}
