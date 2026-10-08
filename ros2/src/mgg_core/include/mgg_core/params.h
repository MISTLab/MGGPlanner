// Robot geometry and bounded sampling/gain volumes.
//
// Ported from planner_common/params.h. Parameter *loading* is deliberately
// absent; it belongs at the ROS boundary. These are plain structs the host
// fills in.

#ifndef MGG_CORE_PARAMS_H_
#define MGG_CORE_PARAMS_H_

#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include "mgg_core/types.h"

namespace mgg {

enum class RobotType { kAerialRobot = 0, kGroundRobot };

/// How much clearance the planner demands around the robot's actual size.
enum class BoundModeType {
  kExtendedBound = 0,  ///< size + full extension
  kRelaxedBound,       ///< size + a blend of min and full extension
  kMinBound,           ///< size + minimum extension
  kExactBound,         ///< the robot's actual size
  kNoBound,            ///< no bound at all
};

struct RobotParams {
  RobotType type = RobotType::kGroundRobot;
  /// Actual size, length(x) by width(y) by height(z), metres.
  Eigen::Vector3d size = Eigen::Vector3d::Zero();
  /// Least extension the planner will accept.
  Eigen::Vector3d size_extension_min = Eigen::Vector3d::Zero();
  /// Recommended extension; must be at least size_extension_min.
  Eigen::Vector3d size_extension = Eigen::Vector3d::Zero();
  /// Ground body-frame offset; aerial offsets retain their map-frame convention.
  Eigen::Vector3d center_offset = Eigen::Vector3d::Zero();
  /// Measured chassis, distinct from legacy lidar-centred planning bounds.
  /// Unset uses size/center_offset. Never use the inflated planning box for
  /// own-body unknown-space evidence or the skid-steer spin envelope.
  std::optional<Eigen::Vector3d> physical_size;
  std::optional<Eigen::Vector3d> physical_center_offset;
  Eigen::Vector3d physicalSize() const { return physical_size.value_or(size); }
  Eigen::Vector3d physicalOffsetForHeading(double heading) const;
  /// Blend factor in [0,1] for kRelaxedBound.
  double relax_ratio = 0.5;
  BoundModeType bound_mode = BoundModeType::kExtendedBound;
  Eigen::Vector3d safety_extension = Eigen::Vector3d::Zero();
  /// P2 eligibility identity: 0 Bunker, 1 Scout, 2 Spot, 3 Drone.
  /// Unspecified legacy callers remain ineligible; never infer from ground/air.
  int coverage_type = -1;

  /// Offset in map coordinates for a body facing heading (radians).
  Eigen::Vector3d offsetForHeading(double heading) const;

  /// Planning footprint implied by bound_mode.
  Eigen::Vector3d getPlanningSize() const;
  /// Radius of the circle the robot's corners sweep turning in place: half
  /// the diagonal of size x and y.
  double turningRadius() const { return 0.5 * (type == RobotType::kGroundRobot ? physicalSize() : size).head<2>().norm(); }
};

enum class BoundedSpaceType { kCuboid = 0, kSphere };

/// A volume the planner samples in, optionally enlarged for gain evaluation.
class BoundedSpaceParams {
 public:
  BoundedSpaceType type = BoundedSpaceType::kCuboid;
  /// Vertex sampling space, metres.
  Eigen::Vector3d min_val = Eigen::Vector3d::Zero();
  Eigen::Vector3d max_val = Eigen::Vector3d::Zero();
  /// Enlargement applied for exploration gain, active when setCenter is
  /// called with use_extension.
  Eigen::Vector3d min_extension = Eigen::Vector3d::Zero();
  Eigen::Vector3d max_extension = Eigen::Vector3d::Zero();
  /// [yaw, pitch, roll] of the volume relative to world.
  Eigen::Vector3d rotations = Eigen::Vector3d::Zero();
  /// Sphere only.
  double radius = 0.0;
  double radius_extension = 0.0;

  void setCenter(const StateVec& state, bool use_extension);
  void setCenter(const Eigen::Vector3d& root, bool use_extension);
  void setBound(const Eigen::Vector3d& min_in, const Eigen::Vector3d& max_in);
  void setRotation(const Eigen::Vector3d& rotations_in);

  Eigen::Vector3d getCenter() const { return root_pos_; }
  Eigen::Matrix3d getRotationMatrix() const { return rot_b2w_; }

  /// Is `pos` (world frame) inside the volume?
  ///
  /// Honours min_extension/max_extension (via setCenter's use_extension flag)
  /// for both kCuboid and kSphere. The ROS 1 version did so only for
  /// kSphere: for kCuboid it compared against min_val/max_val, and
  /// min_val_total/max_val_total were assigned in three places and read in
  /// none. Since every shipped space is kCuboid, the extensions were dead
  /// configuration.
  ///
  /// The shipped configs set the Local extensions to zero, so enabling this
  /// changes nothing until someone deliberately widens them. Note that
  /// GridGraphLocal's min_extension is NOT a bound extension: it carries the
  /// grid resolution (rrg.cpp assigns it to grid_graph_res_val_), which is
  /// why it is left non-zero.
  bool isInsideSpace(const Eigen::Vector3d& pos) const;

  /// The extended bounds, exposed so the fix above can be evaluated without
  /// resurrecting dead members.
  Eigen::Vector3d minValTotal() const { return min_val_total_; }
  Eigen::Vector3d maxValTotal() const { return max_val_total_; }
  double radiusTotal() const { return radius_total_; }

 private:
  void updateRotation();

  Eigen::Vector3d root_pos_ = Eigen::Vector3d::Zero();
  Eigen::Matrix3d rot_b2w_ = Eigen::Matrix3d::Identity();
  Eigen::Vector3d min_val_total_ = Eigen::Vector3d::Zero();
  Eigen::Vector3d max_val_total_ = Eigen::Vector3d::Zero();
  double radius_total_ = 0.0;
};


enum class PlanningModeType {
  kBasicExploration = 0,      ///< bare-bones
  kNarrowEnvExploration = 1,  ///< tuned for narrow environments
  kAdaptiveExploration = 2,   ///< adapts the sampling volume to the geometry
};

enum class RRModeType {
  kGraph = 0,  ///< graph based search (default)
  kTree,       ///< tree based search
};

/// Everything the planner reads from configuration.
///
/// The ROS 1 struct had no constructor, so every field was indeterminate until
/// loadParams ran. The defaults below are the fallbacks loadParams itself
/// used, recovered from planner_common/src/params.cpp, so a default-constructed
/// PlanningParams behaves like a config file that specified nothing.
struct PlanningParams {
  uint32_t robot_id = 1;
  uint32_t sim = 0;

  std::string global_frame_id = "world";
  bool freespace_cloud_enable = false;

  // Robot dynamics.
  double v_max = 0.2;
  double v_homing_max = 0.2;
  double yaw_rate_max = 0.4;
  bool yaw_tangent_correction = false;

  // Graph building.
  PlanningModeType type = PlanningModeType::kBasicExploration;
  RRModeType rr_mode = RRModeType::kGraph;
  double edge_length_min = 0.2;
  double edge_length_max = 0.2;
  double edge_overshoot = 0.2;
  double num_vertices_max = 500;
  double num_edges_max = 5000;
  double num_loops_cutoff = 1000;
  double num_loops_max = 10000;
  double nearest_range = 1.0;
  double nearest_range_z = 1.0;
  double nearest_range_min = 0.5;
  double nearest_range_max = 2.0;
  bool build_grid_local_graph = false;
  bool use_current_state = true;
  bool geofence_checking_enable = false;

  // Ground robots.
  double max_ground_height = 1.2;
  /// Legacy upstream parameter; not the gain-band height. Ground gain uses
  /// RobotParams::size.z() + ground_frontier_height_margin above local floor
  /// (computeVolumetricGain).
  double robot_height = 1.0;
  double max_inclination = 0.52;
  /// Steepest sideways slope of the ground under an edge, relative to the
  /// edge's heading, radians. Where max_inclination bounds the climb along
  /// an edge, this bounds the roll a robot driving it takes: an edge across a
  /// 16 degree ramp rolled a tall robot over (SubT, 2026-09-23). Refused like
  /// max_inclination; pi/2 or more disables it. Not an upstream parameter.
  double max_cross_slope = 0.3141592653589793;  // 18 degrees
  /// Steepest plane the ground under the robot's footprint may form at any
  /// point of an edge, radians: the combined roll and pitch the chassis
  /// would take there. max_inclination and max_cross_slope measure the
  /// ground along a centre line and between two side lines; a rock pile a
  /// Scout Mini climbed to 33 degrees passed both (SubT, run 4,
  /// 2026-09-24). Zero disables it. Not an upstream parameter.
  double max_footprint_tilt = 0.0;
  /// Largest distance of any ground cell under the footprint from that
  /// plane, metres: a rock or step the plane does not explain. Zero
  /// disables it. Not an upstream parameter.
  double max_footprint_step = 0.0;
  /// Largest height difference between the observed ground of two
  /// neighbouring map cells under the footprint, metres, meant for a rock's
  /// edge. Zero disables it. Not an upstream parameter.
  ///
  /// It does not separate rocks from ramps on MGG's 0.2 m grid. The run-5
  /// Scout rock and the robot_0 rock rise 0.13 to 0.145 m at their crests.
  /// The SubT ramp's surface noise steps 0.14 to 0.16 m between neighbouring
  /// cells (p99 0.156 m under a Scout), although the ramp is smooth. The
  /// 0.057 m a clean 16 degree ramp rises per cell holds only for synthetic
  /// ground. No value keeps 99 % of the ramp and refuses both rocks (run-5
  /// lane sweep); telling them apart needs a finer ground model, such as the
  /// 0.05 m metric map.
  double max_footprint_cell_rise = 0.0;
  /// Soft extra clearance beyond the planning body, including tracking error.
  /// Zero disables the preference; never used as an admissibility limit.
  double path_clearance_margin = 0.0;
  double max_step_height = 0.0;
  /// How far above a goal's requested height its ground may lie, metres.
  /// A 2-D goal is seeded at the robot's altitude, which on another level
  /// is metres from the floor the goal is on; GroundProjection::projectGoal
  /// looks this far up as well as down. Bounded to kMaxGoalGroundRise; zero
  /// looks down only. Not an upstream parameter.
  double max_goal_ground_rise = 6.0;

  // Free-space augmentation (deprecated upstream).
  double augment_free_voxels_time = 5.0;
  bool augment_free_frustum_en = false;
  bool free_frustum_before_planning = false;

  // Exploration gain.
  std::vector<std::string> exp_sensor_list;
  std::vector<std::string> no_gain_zones_list;
  double exp_gain_voxel_size = 0.4;
  bool use_ray_model_for_volumetric_gain = false;
  double free_voxel_gain = 1.0;
  double occupied_voxel_gain = 1.0;
  /// Ground frontier/gain ceiling above the vertex's floor: robot size.z()
  /// plus this margin (metres). Upper air cannot keep ground exploration local.
  double ground_frontier_height_margin = 0.5;
  /// Diagnostic/reference scan including upper volume; disables band pruning.
  bool ground_gain_full_scan = false;
  /// Gain-only overrides for ground robots. Zero preserves the real sensor.
  /// Angular step (degrees) can coarsen both axes; range (metres) can shorten.
  double ground_gain_angular_resolution_deg = 0.0;
  double ground_gain_max_range = 0.0;
  double unknown_voxel_gain = 10.0;
  double path_length_penalty = 0.0;
  /// How strongly selectBestPath prefers paths along the robot's heading:
  /// a path's score is multiplied by exp(-this * its deviation from the
  /// heading, a length-normalised DTW distance). Upstream's default was 0,
  /// and 0.3 let a 5 times richer path back the way the robot came win;
  /// robots in run 6 turned back into an explored hangar. At 1.0 corridor
  /// runs go on forward on the run-6 probe cases; 1.5 chose the same ends.
  double path_direction_penalty = 1.0;
  /// The least that factor may be, 0 to 1: at 1.0 an unbounded exp(-dev)
  /// multiplied a path back the way the robot faced by 0.007, and in run 8
  /// robot_3, restarted facing west, left an unexplored east for the
  /// explored west. At 0.42 a path behind needs 2.4 times the gain. The
  /// margins are thin both ways: on the replayed restart the east scored
  /// 2.5 times the west (it wins from 0.41), and on the open symmetric floor
  /// of PlannerNodeTest.ExplorationGoesTheWayTheRobotFaces (run 6) a
  /// diagonal corner behind scores 2.2 times the path ahead (the robot
  /// turns to it from 0.45). A backstop: the tour's target and the low-gain
  /// handoff are what move a robot off an explored side. 0 is upstream's
  /// unbounded penalty. Not an upstream parameter.
  double path_direction_min_factor = 0.42;
  double hanging_vertex_penalty = 0.0;
  /// A local plan whose best path scores less than this many unknown
  /// voxels (times unknown_voxel_gain) is a low-gain round, frontiers or
  /// not: it counts towards auto_global_planner_low_gain_rounds, and once
  /// those are due the global planner is consulted before the path is
  /// sent. In run 8 every lattice vertex was a frontier, so robot_3 lapped
  /// an explored hangar on 2 to 150 voxels' gain and never repositioned;
  /// on its logged hangar laps 150 hands over twice, 50 never. 0 counts
  /// only rounds without a frontier, as upstream. Not an upstream
  /// parameter.
  double low_gain_voxels = 150.0;
  /// The least a global frontier must be worth, in unknown voxels (times
  /// unknown_voxel_gain, after the global planner's distance discount), to
  /// take over a low-gain local path. Separate from low_gain_voxels, so
  /// that raising the local threshold does not reject more global
  /// alternatives. Not an upstream parameter.
  double low_gain_handoff_min_voxels = 50.0;
  bool leafs_only_for_volumetric_gain = false;
  bool cluster_vertices_for_gain = false;
  double clustering_radius = 2.0;
  double ray_cast_step_size_multiplier = 1.0;
  bool nonuniform_ray_cast = true;

  // Path generation and safety.
  double traverse_length_max = 0.2;
  double traverse_time_max = 1.0;
  bool planning_backward = false;
  bool path_safety_enhance_enable = false;
  double path_interpolation_distance = 0.5;
  /// Clearance that a ground robot's exploration path's final pose keeps
  /// from known obstacles (viewpointClear), metres, beyond room to turn
  /// there and kViewpointArrivalSlack. Not an upstream parameter.
  double viewpoint_clearance_margin = 0.1;
  /// The same for an aerial robot, beyond its circumscribed radius (half
  /// the diagonal of RobotParams::size x and y). The default ends a 0.5 m
  /// square drone's paths at least 1.0 m from an occupied cell; ends 0.7 m
  /// from a wall brought it into contact in the drone smoke test (drone
  /// scout Task 15).
  /// Not an upstream parameter.
  double aerial_viewpoint_clearance_margin = 0.65;
  /// Whether a ground robot boxed in where it stands, with no room to turn
  /// in place, may be sent straight back out along its heading when there is
  /// no room ahead (mgg::findDeparture). SwarmDeck's Nav2
  /// controllers drive backwards (DWB min_vel_x below zero). Not an
  /// upstream parameter.
  bool departure_reverse_allowed = true;
  /// Maximum metres backed along a candidate's own route to observed, level
  /// turn room. Every reverse edge is validated at plan time, including the
  /// root edge. Six metres covers a short tunnel without promising a long
  /// blind retreat. Zero disables the longer exit (legacy 2 m still checked).
  double reverse_exit_max_length = 6.0;
  /// A ground robot never drives or turns onto space it has not observed
  /// (operator decision after run 5, 2026-09-25). At every pose of an edge
  /// (GroundProjection::getProjectedEdgeStatus), at least this fraction of
  /// the map cells under the leading half of its footprint, the half ahead
  /// in the direction of travel, must have observed ground: an occupied
  /// voxel a downward ray meets within 2 max_ground_height of the pose's
  /// driving height, so that unknown cells, and a drop deeper than that,
  /// count as none. Where it turns in place (roomToTurn), the same fraction
  /// of the cells of its turning circle must have observed ground, and no
  /// column of that circle may be unobserved over the height of its
  /// collision box. On the run-5 grids 0.4 to 3.4 % of the poses the robots
  /// drove had less than 0.75 ahead, and robot_0's ledge, where it tipped
  /// into a 4 m pit, 1/9. A robot standing at its start has not observed
  /// the ground it stands on: within its initial ground reach
  /// (mgg::StandingStart) that ground counts as observed. 0 turns it off.
  /// Not an upstream parameter.
  double min_observed_ground_fraction = 0.75;

  // Global planner.
  double relaxed_corridor_multiplier = 1.0;
  bool auto_global_planner_enable = true;
  bool go_home_if_fully_explored = false;
  bool auto_homing_enable = false;
  bool homing_backward = false;
  double time_budget_limit = std::numeric_limits<double>::max();
  /// Radius of each no-go zone the planner node receives on no_go_zones,
  /// metres: a disc about each position, blocking the local lattice, path
  /// ends and global routes. Not an upstream parameter.
  double no_go_radius_m = 1.5;
  /// How long the global planner may spend re-checking frontiers for one
  /// repositioning, seconds (searchGlobalFrontier). In run 8 robot_1's
  /// search held its node for 6 to 16 s, past its 5 s neighbour transform
  /// TTL, and every peer roadmap was quarantined. A search cut short with
  /// nothing found is no path, retried, never exploration complete. Not an
  /// upstream parameter.
  double global_search_time_budget_s = 1.0;
  bool auto_landing_enable = false;
  double time_budget_before_landing = std::numeric_limits<double>::max();
  double max_negative_inclination = 0.37;
};

}  // namespace mgg

#endif  // MGG_CORE_PARAMS_H_
