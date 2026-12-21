#include "mgg_core/local_planner.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <tuple>

#include "mgg_core/departure.h"
#include "mgg_core/path_smoother.h"
#include "mgg_core/rolling_ground_search.h"
#include "mgg_core/local_route.h"
#include "mgg_core/trajectory.h"
#include "mgg_core/planning_budget.h"
#include "mgg_core/planning_cancellation.h"
namespace mgg {
namespace {
using Clock = std::chrono::steady_clock;
// Match the measured stopped-speed definition used by exploration scoring.
constexpr double kStoppedSpeedMps = 0.05;
// Records partial work too when deadline cancellation unwinds the search.
struct PhaseTimer {
  double& elapsed;
  Clock::time_point start = Clock::now();
  ~PhaseTimer() {
    elapsed += std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  }
};
// Restore the previous observer on both normal return and cancellation.
struct GridProfileScope {
  GroundProjection& ground;
  PlanProfile* previous;
  GridProfileScope(GroundProjection& ground, PlanProfile* profile)
      : ground(ground), previous(ground.profile()) { ground.setProfile(profile); }
  ~GridProfileScope() { ground.setProfile(previous); }
};
std::vector<Eigen::Vector3d> points(const LocalPathPlan& path) {
  std::vector<Eigen::Vector3d> out;
  for (const auto& p : path.poses) out.push_back(p.head<3>());
  return out;
}
bool interior(const Eigen::AlignedBox3d& window, const Eigen::Vector3d& p,
              double margin = 0.6) {
  return p.x() >= window.min().x() + margin &&
         p.x() <= window.max().x() - margin &&
         p.y() >= window.min().y() + margin &&
         p.y() <= window.max().y() - margin && p.z() >= window.min().z() &&
         p.z() <= window.max().z();
}
// Use identical controller samples for search connectors and published paths.
void appendDrivingSegment(LocalPathPlan& path, const StateVec& end) {
  const StateVec start = path.poses.back();
  const double distance = (end - start).head<3>().norm();
  const int steps = std::max(1, static_cast<int>(std::ceil(distance / 0.25)));
  for (int k = 1; k <= steps; ++k) {
    StateVec pose = start + (end - start) * (double(k) / steps);
    pose[3] = std::atan2(end.y() - start.y(), end.x() - start.x());
    path.poses.push_back(pose);
    path.reverse.push_back(false);
  }
}
/// Whether ground is observed under `p`, at driving height.
bool groundObserved(const GroundProjection& ground, const Eigen::Vector3d& p) {
  Eigen::Vector3d sample = p;
  VoxelStatus status = VoxelStatus::kUnknown;
  ground.projectSample(sample, status);
  return status == VoxelStatus::kOccupied;
}
// Until a path exits the root radius, its whole prefix may hang. After
// that first exit, appending a suffix cannot change this boundary.
std::size_t hangingDepartureEnd(const std::vector<Eigen::Vector3d>& pts,
                                const GroundProjection& ground, double radius) {
  std::size_t reach = 1;
  while (reach < pts.size() &&
         (pts[reach] - pts.front()).norm() <= radius + 1e-9)
    ++reach;
  if (reach == pts.size()) return reach - 1;
  for (std::size_t k = reach - 1; k > 0; --k)
    if (groundObserved(ground, pts[k])) return k;
  return 0;
}
// A turn on the spot: two poses at one position, the second the new heading.
bool turnOnSpot(const LocalPathPlan& path) {
  return path.poses.size() == 2 &&
         path.poses[0].head<3>() == path.poses[1].head<3>();
}
}  // namespace
std::optional<double> crestStart(const LocalPathPlan& path, const Eigen::Vector3d& robot,
                                 const GroundProjection& ground, const Eigen::Vector3d& box) {
  if (path.poses.size() < 2) return std::nullopt;
  // Arc length at each pose (as pathLength), and the robot's along the path.
  std::vector<double> arc{0};
  double at = 0, nearest = std::numeric_limits<double>::infinity();
  for (std::size_t i = 1; i < path.poses.size(); ++i) {
    const Eigen::Vector3d a = path.poses[i - 1].head<3>();
    const Eigen::Vector3d d = path.poses[i].head<3>() - a;
    const double planar = d.head<2>().squaredNorm();
    const double f = planar > 1e-12
        ? std::clamp((robot - a).head<2>().dot(d.head<2>()) / planar, 0.0, 1.0)
        : 0.0;
    const double off = (a + f * d - robot).head<2>().norm();
    if (off < nearest - 1e-9) {
      nearest = off;
      at = arc.back() + f * d.norm();
    }
    arc.push_back(arc.back() + d.norm());
  }
  // Past its commitment the executor's fence stops it anyway.
  const double end = std::min(arc.back(), path.commit_length_m);
  if (!(end > at)) return std::nullopt;
  // A crest up to a body length behind the robot still holds it: its body is
  // over the face until then.
  const double first = at - 2 * kCrestReachM;
  // The footprint plane every 0.1 m of the path at the heading of travel,
  // from a body reach behind the first crest that counts to one past the
  // commitment; before the path's start along its first segment extended
  // back.
  constexpr double kStepM = 0.1;
  struct Sample {
    double s;
    Eigen::Vector2d travel;
  };
  std::vector<Sample> samples;
  std::vector<double> measured_s;
  std::vector<Eigen::Vector2d> gradients;
  const double to = std::min(arc.back(), end + kCrestReachM);
  std::size_t i = 1;
  for (auto k = static_cast<long>(std::floor((first - kCrestReachM) / kStepM));
       k * kStepM <= to + 1e-9; ++k) {
    const double s = k * kStepM;
    while (i + 1 < arc.size() && arc[i] < s) ++i;
    const StateVec& a = path.poses[i - 1];
    const StateVec& b = path.poses[i];
    const double len = arc[i] - arc[i - 1];
    const double f = len > 1e-9 ? std::min((s - arc[i - 1]) / len, 1.0) : 0.0;
    const Eigen::Vector2d d = (b - a).head<2>();
    Eigen::Vector2d travel(std::cos(a[3]), std::sin(a[3]));
    if (d.norm() > 1e-6)
      travel = d.normalized();
    else if (i - 1 < path.reverse.size() && path.reverse[i - 1])
      travel = -travel;
    const Eigen::Vector3d p = (a + f * (b - a)).head<3>();
    samples.push_back({s, travel});
    const FootprintPlane plane = ground.footprintPlane(p, travel, box);
    if (!plane.measured) continue;
    measured_s.push_back(s);
    gradients.push_back(plane.gradient);
  }
  if (measured_s.empty()) return std::nullopt;
  // The plane's gradient at s, interpolated between measured samples and
  // held beyond the first and last.
  const auto gradientAt = [&](double s) -> Eigen::Vector2d {
    const auto hi = std::upper_bound(measured_s.begin(), measured_s.end(), s);
    if (hi == measured_s.begin()) return gradients.front();
    if (hi == measured_s.end()) return gradients.back();
    const std::size_t k = hi - measured_s.begin();
    const double f = (s - measured_s[k - 1]) / (measured_s[k] - measured_s[k - 1]);
    return gradients[k - 1] + f * (gradients[k] - gradients[k - 1]);
  };
  for (const Sample& sample : samples) {
    if (sample.s < first - 1e-9 || sample.s > end + 1e-9) continue;
    const double behind = std::atan(gradientAt(sample.s - kCrestReachM).dot(sample.travel));
    const double ahead = std::atan(gradientAt(sample.s + kCrestReachM).dot(sample.travel));
    if (behind - ahead > kCrestFallRad) return std::max(0.0, sample.s);
  }
  return std::nullopt;
}
LocalPlanner::LocalPlanner(const MapInterface& map, const GroundLayer& layer,
                           CertificationCache& cache,
                           const PlanningParams& planning,
                           const RobotParams& robot)
    : map_(map),
      layer_(layer),
      cache_(cache),
      planning_(planning),
      robot_(robot),
      halos_(dependencyHalos(
          robot, planning, map.getResolution(),
          GroundProjection(map, planning).max_projection_length)) {
  planning_.edge_length_min = 0.1;
  planning_.edge_length_max = 0.6;
  planning_.nearest_range = 0.61;
  planning_.nearest_range_min = 0.1;
  planning_.nearest_range_max = 0.61;
  planning_.edge_overshoot = 0;
  planning_.num_vertices_max = 3000;
  planning_.num_edges_max = 30000;
  planning_.num_loops_cutoff = 10000;
  planning_.num_loops_max = 20000;
}
Eigen::AlignedBox3d LocalPlanner::dependency(const StateVec& a,
                                             const StateVec& b) const {
  auto box = edgeDependency(a.head<3>(), b.head<3>(), halos_);
  box.extend(turnRoomDependency(a.head<3>(), halos_));
  box.extend(turnRoomDependency(b.head<3>(), halos_));
  return box;
}
bool LocalPlanner::certify(LocalPathPlan& path, const NoGoZones& zones) {
  // Attribution only: the first check that refused the last path.
  const auto refuse = [this](const char* step) { certify_refusal_ = step; return false; };
  certify_refusal_ = "";
  if (path.poses.empty() || path.reverse.size() != path.poses.size())
    return refuse("malformed");
  for (const auto& p : path.poses)
    if (!p.allFinite()) return refuse("malformed");
  const auto window = map_.windowBounds();
  if (window)
    for (const auto& p : path.poses)
      if (!window->contains(p.head<3>())) return refuse("outside_window");
  // A path marked reverse is the way back along the robot's own track, the
  // way it came. Held to leaving straight away from the centre, the way
  // back out of a zone was refused whenever the robot stood a hair past
  // the centre, or its first refuge lay within the zone's reach: for the
  // zone's whole life (SubT 2026-11-14: a keep-away spot's 300 s, three
  // robots; a tilt zone's 600 s).
  if (!(path.reverse.front() ? zones.wayBackAdmissible(points(path))
                             : zones.pathAdmissible(points(path))))
    return refuse("no_go_zone");
  GroundProjection ground(map_, planning_, true);
  ground.setSupportedGroundOnly(true);  // as the ground layer measures it
  ground.setStandingStart(standing_);
  ExpandContext ctx;
  ctx.map = &map_;
  ctx.ground = &ground;
  ctx.planning = &planning_;
  ctx.robot = &robot_;
  ctx.robot_box_size = robot_.getPlanningSize();
  ctx.stop_at_unknown = true;
  GraphManager graph;
  auto cached_room = cache_.turnRoom([&](const StateVec& p) {
    return roomToTurn(map_, robot_, planning_, p,
                      standing_ ? &*standing_ : nullptr,
                      StandingTurnBody::kWholeCellInDisk);
  });
  auto room = [&](const StateVec& p) {
    if (!standing_ && current_robot_pose_ &&
        (p.head<2>() - current_robot_pose_->head<2>()).norm() <=
            map_.getResolution() + 1e-6) {
      return roomToTurnAt(p);
    }
    return cached_room(p);
  };
  const bool reversing = path.reverse.front();
  for (bool r : path.reverse)
    if (r != reversing) return refuse("mixed_direction");
  if (turnOnSpot(path)) {
    // Room to turn there (full 360 degree circle or true chassis-centered
    // swept arc from start to end heading), clear across the full chassis
    // height and off refused terrain.
    if (sweptTurnClear(path.poses.front(), path.poses.back()[3])) {
      path.edge_dependencies.clear();
      return true;
    }
    const char* room_refusal = nullptr;
    if (room(path.poses.front())) {
      bool ok = true;
      const StateVec& from = path.poses.front();
      const Eigen::Vector3d pivot_center =
          from.head<3>() + robot_.offsetForHeading(from[3]);
      const double floor_z = layer_.observedGroundHeight(from.head<2>())
                                 .value_or(from.z() - planning_.max_ground_height);
      const double low_z =
          floor_z + std::max(planning_.max_step_height, 0.5 * map_.getResolution()) + 1e-3;
      const double high_z = pivot_center.z() + 0.5 * robot_.getPlanningSize().z();
      OrientedBox sweep_box;
      sweep_box.size = robot_.getPlanningSize();
      sweep_box.size.z() = std::max(sweep_box.size.z(), high_z - low_z);
      const Eigen::Vector3d sweep_center(
          pivot_center.x(), pivot_center.y(),
          0.5 * (std::min(pivot_center.z() - 0.5 * robot_.getPlanningSize().z(), low_z) + high_z));
      const double delta = std::remainder(path.poses.back()[3] - from[3], 2.0 * M_PI);
      const int steps = std::max(2, static_cast<int>(std::ceil(std::abs(delta) / 0.18)));
      for (int k = 0; k <= steps; ++k) {
        sweep_box.heading = from[3] + delta * (static_cast<double>(k) / steps);
        if (orientedBoxPathStatus(map_, sweep_center, sweep_center, sweep_box,
                                  false, nullptr) == VoxelStatus::kOccupied) {
          room_refusal = "turn";
          ok = false;
          break;
        }
      }
      for (const auto& p : path.poses) {
        if (!ok) break;
        if (!footprintOffRefusedTerrain(p.head<3>(), p[3], 0, &path.poses.front())) {
          room_refusal = "footprint_on_refused_terrain";
          ok = false;
          break;
        }
        auto at = path;
        at.poses = {p};
        at.reverse = {false};
        if (!certify(at, zones)) {
          room_refusal = "turn";
          ok = false;
          break;
        }
      }
      if (ok) {
        path.edge_dependencies.clear();
        return true;
      }
    }
    return refuse(room_refusal ? room_refusal : "turn");
  }
  PathTurnCheck turns(graph, robot_, room, reversing,
                      [&](const StateVec& a, const StateVec& b) {
                        return turnTransitionClear(map_, robot_, a, b);
                      });
  // A path wholly over poses the robot's body has been in needs no terrain
  // proof, and backing along it needs no turning room either: it is the way
  // it came.
  bool all_driven = path.poses.size() > 1;
  for (size_t i = 1; all_driven && i < path.poses.size(); ++i)
    all_driven = drivenEdgeClear(path.poses[i - 1], path.poses[i], reversing);
  // A path marked reverse may be driven either way round (the controller
  // reverses toward whichever end it faces), so its first turn is measured
  // from whichever end of the body already points along it. A forward path
  // that sets off behind the robot is certified for the turn on the spot it
  // will make, not for backing out: the controller never reverses on it.
  if (!(reversing && all_driven) &&
      !turns.admissible(points(path), path.poses.front()[3]) &&
      (!reversing || !planning_.departure_reverse_allowed ||
       !turns.admissible(points(path), path.poses.front()[3] + M_PI)))
    return refuse("turn");
  path.edge_dependencies.clear();
  if (path.poses.size() == 1) {
    if (layer_.pending(dependency(path.poses.front(), path.poses.front())))
      return refuse("pending_map");
    OrientedBox body;
    body.heading = path.poses.front()[3];
    body.size = robot_.getPlanningSize();
    const Eigen::Vector3d center =
        path.poses.front().head<3>() + robot_.offsetForHeading(body.heading);
    if (layer_.verdict(path.poses.front().head<2>()) != GroundVerdict::kAdmitted)
      return refuse("pose_ground");
    const VoxelStatus status = orientedBoxPathStatus(map_, center, center, body, true, nullptr);
    if (status == VoxelStatus::kUnknown) return refuse("pose_body_unknown");
    return status == VoxelStatus::kFree || refuse("pose_body_occupied");
  }
  // MGG is the single terrain authority: Nav2's costmap carries the layer's
  // refusals and checks the footprint against them (MPPI's CostCritic), so
  // no certified pose may stand on one, turning on the spot included.
  if (!footprintsOffRefusedTerrain(path)) return refuse("footprint_on_refused_terrain");
  if (all_driven) {
    for (size_t i = 1; i < path.poses.size(); ++i) {
      const auto dep = dependency(path.poses[i - 1], path.poses[i]);
      if (layer_.pending(dep)) return refuse("pending_map");
      path.edge_dependencies.push_back(dep);
    }
    return true;
  }
  // A departure from a hanging root is the lattice's hanging-root edge:
  // to the last pose over observed ground within the disk's radius of the
  // root (hanging_root_edge_length_max), or the whole path when it stays
  // within that (a committed prefix; publication keeps ends out of the
  // disk). Every resampled segment of it is certified as that edge is
  // (unobserved ground in the disk; unknown body volume only in the map
  // cells wholly in the fixed disk, occupied blocking everywhere), and the
  // whole path's terrain with the root's floor as evidence. Beyond it, the
  // strict checks.
  const auto pts = points(path);
  std::size_t hanging_end = 0;
  if (!reversing && hangingRoot(path.poses.front())) {
    hanging_end = hangingDepartureEnd(pts, ground, standing_->radius);
    if (hanging_end == 0) return refuse("hanging_departure");
    for (std::size_t k = 1; k < hanging_end; ++k)
      if (!standing_->covers(pts[k].head<2>()) &&
          !groundObserved(ground, pts[k]))
        return refuse("hanging_departure");
  }
  std::optional<OrientedBox> standing_dep;
  if (current_robot_pose_ &&
      (path.poses.front().head<2>() - current_robot_pose_->head<2>()).norm() <= 0.15) {
    standing_dep.emplace();
    standing_dep->heading = (*current_robot_pose_)[3];
    standing_dep->size = robot_.getPlanningSize();
    standing_dep->center = current_robot_pose_->head<3>() +
        robot_.offsetForHeading(standing_dep->heading);
  }
  for (size_t i = 1; i < path.poses.size(); ++i) {
    planningCheckpoint();
    const auto& a = path.poses[i - 1];
    const auto& b = path.poses[i];
    auto dep = dependency(a, b);
    if (layer_.pending(dep)) return refuse("pending_map");
    if (reversing) {
      if (!planning_.departure_reverse_allowed ||
          !reverseExitEdgeAdmissible(map_, ground, robot_, planning_, a, b))
        return refuse("reverse_edge");
    } else if (!drivenEdgeClear(a, b) &&
               // Driven ground is certified as the lattice admits it. Checked
               // as new ground, a SubT tube's own track refused every path on
               // through it (2026-10-26).
               !groundShortcutSegmentAdmissible(
                   ctx, pts[i - 1], pts[i], true, i <= hanging_end,
                   i == 1 && hanging_end > 0 ? &pts.front() : nullptr,
                   i <= hanging_end ? &*standing_ : nullptr,
                   standing_dep &&
                           (a.head<2>() - current_robot_pose_->head<2>()).norm() <= 0.15
                       ? &*standing_dep
                       : nullptr))
      return refuse("edge");
    path.edge_dependencies.push_back(dep);
  }
  return ground.groundStepsAdmissible(pts, hanging_end > 0 ? &pts.front() : nullptr) ||
         refuse("ground_steps");
}
bool LocalPlanner::drivenEdgeClear(const StateVec& from, const StateVec& to,
                                   bool own_track) const {
  // Every pose of the body along it is one the body has been in. Driven
  // ground taken by the map cell round the centre excused a body 0.2-0.4 m
  // beside its track, over a 0.21 m stone no body had rested on; Bunkers
  // came back over it to 39 degrees and high-centred (SubT (195.2, -39.3),
  // fleet6-integ16; KNOWN_GAPS 44).
  // On its own track the body is at the poses' headings, their axis
  // interpolated mod pi: a way back sets off from the robot's heading
  // toward a track driven facing the other way, and the same footprint
  // either way round is no turn (turned mod 2 pi, its middle lay crosswise
  // in SubT's x = 62 tube and every way back read as off the track; fs62d).
  const Eigen::Vector2d d = (to - from).head<2>();
  const double travel = std::atan2(d.y(), d.x());
  const int samples = std::max(1, int(std::ceil(d.norm() / (map_.getResolution() / 2))));
  for (int k = 0; k <= samples; ++k) {
    const double f = double(k) / samples;
    const double heading =
        own_track ? from[3] + std::remainder(to[3] - from[3], M_PI) * f : travel;
    if (!bodyHasBeenAt(from.head<2>() + d * f, heading)) return false;
  }
  const Eigen::Vector3d step = to.head<3>() - from.head<3>();
  // Only what now stands where the body was: a map cell straddling the
  // outline of a body that drove through is not that. Rubble cells 0.2 m
  // wide beside the track held a robot where it stood, every way back
  // refused (2026-10-21 trials). The body turned along the segment, as
  // every other sweep has it: a map-aligned box laid a Bunker driving along
  // its map's y axis crosswise, and 0.3 m off the middle of a 1.7 m SubT
  // passage its own track read as walled up; it stood 17.7 minutes, and two
  // robots behind it (2026-11-14).
  // Inside the robot's own body where it stands, while it stands, nothing
  // else can be: what the map holds there is its own returns or the ground
  // it rests on (orientedBoxPathStatus `standing`: a cell reaching past the
  // body is still checked where the moving body enters it beyond). Tilted 15
  // degrees in SubT's crosswise passage, a Bunker's every way back met such
  // cells, turned occupied after it had stopped (fleet6-integ9-r1,
  // 2026-11-20).
  std::optional<OrientedBox> standing;
  if (standing_pose_) {
    standing.emplace();
    standing->heading = (*standing_pose_)[3];
    standing->size = robot_.physicalSize();
    standing->center = standing_pose_->head<3>() +
        robot_.physicalOffsetForHeading(standing->heading);
  }
  const OrientedBox* stands = standing ? &*standing : nullptr;
  OrientedBox body;
  body.heading = std::atan2(step.y(), step.x());
  body.size = bareBody();
  const Eigen::Vector3d offset = robot_.physicalOffsetForHeading(body.heading);
  const Eigen::Vector3d a = from.head<3>() + offset, b = to.head<3>() + offset;
  if (orientedBoxPathStatus(map_, a, b, body, false, stands) == VoxelStatus::kOccupied)
    return false;
  // And the whole body against everything occupied, bar where its body met
  // what the map then held there: the map's error, the body stood there. A
  // robot parked on the track since, or one it gives way to, is checked for
  // the whole body. The body two cells short certified a nose 0.175 m into a
  // robot it gave way to (2026-11-20).
  // On its own track, at the heading it drove there: turned along the 6 cm
  // first segment of its way back, where it had slid sideways, a Bunker's
  // body lay across SubT's crosswise passage, met its walls, and the way
  // back was refused for 995 s (fleet6-integ9-r1, 2026-11-20).
  body.size = robot_.physicalSize();
  if (own_track) body.heading = from[3];
  const Eigen::Vector3d driven = robot_.physicalOffsetForHeading(body.heading);
  const OccupiedCellExcuse under_the_body = [this](const Eigen::Vector2d& cell) {
    return layer_.occupiedUnderBody(cell);
  };
  return orientedBoxPathStatus(map_, from.head<3>() + driven, to.head<3>() + driven, body,
                               false, stands, false, std::nullopt, nullptr, false, nullptr,
                               &under_the_body) != VoxelStatus::kOccupied;
}
Eigen::Vector3d LocalPlanner::bareBody() const {
  Eigen::Vector3d body = robot_.physicalSize();
  body.head<2>() -= Eigen::Vector2d::Constant(2 * map_.getResolution());
  body.head<2>() = body.head<2>().cwiseMax(map_.getResolution());
  return body;
}
bool LocalPlanner::footprintOffRefusedTerrain(const Eigen::Vector3d& position,
                                              double heading, double drop_margin,
                                              const StateVec* standing,
                                              const DrivenPoses::Pose* there) const {
  std::optional<StateVec> under = standing ? std::optional<StateVec>(*standing) : std::nullopt;
  if (under) under->head<3>() += robot_.offsetForHeading((*under)[3]);
  if (there) {
    // The ground under the body where it has been, not the planning
    // margin beside it: it was there.
    const GroundLayer::BodyThere body{there->pose.z() - planning_.max_ground_height, there->tilt,
                                      footprintCentre(there->pose)};
    return !layer_.refusedUnder(body.centre, there->pose[3], robot_.physicalSize().head<2>(),
                                drop_margin, under ? &*under : nullptr,
                                &footprint_refusal_.column, &body);
  }
  const Eigen::Vector3d body = position + robot_.offsetForHeading(heading);
  return !layer_.refusedUnder(body.head<2>(), heading,
                              robot_.getPlanningSize().head<2>(), drop_margin,
                              under ? &*under : nullptr, &footprint_refusal_.column);
}
bool LocalPlanner::roomToTurnAt(const StateVec& p) const {
  if (standing_) {
    return roomToTurn(map_, robot_, planning_, p, &*standing_,
                      StandingTurnBody::kWholeCellInDisk);
  }
  if (current_robot_pose_ &&
      (p.head<2>() - current_robot_pose_->head<2>()).norm() <=
          map_.getResolution() + 1e-6) {
    const StandingStart self_disk{
        current_robot_pose_->head<2>(),
        robot_.turningRadius() + map_.getResolution()};
    return roomToTurn(map_, robot_, planning_, p, &self_disk,
                      StandingTurnBody::kCellCentreInDisk);
  }
  return roomToTurn(map_, robot_, planning_, p, nullptr,
                    StandingTurnBody::kWholeCellInDisk);
}
std::optional<DrivenPoses::Pose> LocalPlanner::bodyHasBeenAt(const Eigen::Vector2d& position,
                                                             double heading) const {
  const double max_tilt = planning_.max_footprint_tilt > 0.0
      ? planning_.max_footprint_tilt
      : (planning_.max_inclination > 0.0 ? planning_.max_inclination : M_PI);
  return driven_poses_.near(footprintCentre(StateVec(position.x(), position.y(), 0, heading)),
                            heading, max_tilt);
}
bool LocalPlanner::sweptTurnClear(const StateVec& from, double target_yaw) const {
  if (layer_.verdict(from.head<2>()) != GroundVerdict::kAdmitted) return false;
  if (layer_.pending(dependency(from, from))) return false;
  // Skid-steer tracks pivot about the chassis geometric center (turnCenter),
  // not the offset LiDAR origin. Keep pivot_center fixed while heading rotates.
  const Eigen::Vector3d pivot_center =
      from.head<3>() + robot_.offsetForHeading(from[3]);
  const double delta = std::remainder(target_yaw - from[3], 2.0 * M_PI);
  const int steps = std::max(2, static_cast<int>(std::ceil(std::abs(delta) / 0.18)));
  const double floor_z = layer_.observedGroundHeight(from.head<2>())
                             .value_or(from.z() - planning_.max_ground_height);
  const double low_z =
      floor_z + std::max(planning_.max_step_height, 0.5 * map_.getResolution()) + 1e-3;
  const double high_z = pivot_center.z() + 0.5 * robot_.getPlanningSize().z();
  const double box_low = std::min(pivot_center.z() - 0.5 * robot_.getPlanningSize().z(), low_z);
  const Eigen::Vector3d sweep_center(
      pivot_center.x(), pivot_center.y(), 0.5 * (box_low + high_z));
  OrientedBox body;
  body.size = robot_.getPlanningSize();
  body.size.z() = std::max(body.size.z(), high_z - box_low);
  for (int k = 0; k <= steps; ++k) {
    planningCheckpoint();
    const double h = from[3] + delta * (static_cast<double>(k) / steps);
    const Eigen::Vector3d pose_h = pivot_center - robot_.offsetForHeading(h);
    body.heading = h;
    if (orientedBoxPathStatus(map_, sweep_center, sweep_center, body, true, nullptr) !=
        VoxelStatus::kFree)
      return false;
    // orientedBoxPathStatus above certifies the exact oriented 3D chassis from
    // max_step_height to body top against walls and low overhangs; still refuse
    // drops and step/grade cliffs.
    if (!footprintOffRefusedTerrain(pose_h, h, 0.0, &from) &&
        footprint_refusal_.column.verdict != GroundVerdict::kRefusedOverhang)
      return false;
  }
  return true;
}

bool LocalPlanner::footprintsOffRefusedTerrain(
    const LocalPathPlan& path) const {
  if (path.poses.empty()) return true;
  // The body's heading: the first pose's, then each segment's travel
  // (reversed when reversing). Turning on the spot sweeps those between.
  const StateVec& start = path.poses.front();
  double heading = start[3];
  // What lies under the body where it stands refuses no way off it, only a
  // way further onto it (refusedUnder): every path among SubT rocks, its way
  // back included, was refused on footprint terrain from where the robot
  // stood, and it stood 254 s (2026-11-05).
  // A robot already nearer a drop than the margin keeps the clearance it has:
  // the margin is room for the follower, not a trap.
  // Known gap: the lattice search still routes with no margin, so a route
  // along a lip is refused here, not avoided; add it there if that stalls.
  double margin = kDropMarginM;
  while (margin > 0 &&
         !footprintOffRefusedTerrain(start.head<3>(), heading, margin, &start))
    margin -= map_.getResolution() / 2;
  margin = std::max(0.0, margin);
  // Backing along its own track the body is at the heading it drove each
  // pose with (a pose it has been in, bodyHasBeenAt); anywhere else backing
  // it faces away from its travel. Either way round, whichever end already
  // points along it (certify measures the turn so). Turned along the 0.13 m
  // first segment of its way back, off the heading it stood at, the
  // footprint met a step column of the raised side of SubT's V-floored tube
  // 0.76 m off its track, and every way back out was refused
  // (fleet6-integ11-r2 robot_1, 821 s; spot sp-i11-tube3, 460 cycles);
  // facing back down a tube, the half turn on the spot swept for a path on
  // up it caught the tube's wall foot (2026-10-26). A forward path sweeps
  // the turn on the spot it will make.
  double flip = 0.0, along = 0.0;
  bool first = true;
  // Attribution only: where along the path a footprint was refused.
  const auto refused_at = [&](double at_m, bool turning) {
    footprint_refusal_.along_m = at_m;
    footprint_refusal_.turning = turning;
    return false;
  };
  // A footprint the robot's body has been in is checked as that pose, for
  // ground changed since; any other in full.
  const auto off = [&](const Eigen::Vector3d& at, double towards) {
    if (const auto there = bodyHasBeenAt(at.head<2>(), towards))
      return footprintOffRefusedTerrain(there->pose.head<3>(), there->pose[3], margin, &start,
                                        &*there);
    return footprintOffRefusedTerrain(at, towards, margin, &start);
  };
  for (size_t i = 1; i < path.poses.size(); ++i) {
    const Eigen::Vector3d a = path.poses[i - 1].head<3>();
    const Eigen::Vector3d step = path.poses[i].head<3>() - a;
    const double length = step.head<2>().norm();
    if (length < 1e-9) continue;
    const bool reversed = i - 1 < path.reverse.size() && path.reverse[i - 1];
    double travel = std::atan2(step.y(), step.x());
    if (reversed) {
      const StateVec& to = path.poses[i];
      travel = bodyHasBeenAt(to.head<2>(), to[3]) ? to[3] : travel + M_PI;
      if (first && planning_.departure_reverse_allowed &&
          std::abs(std::remainder(travel + M_PI - heading, 2 * M_PI)) <
              std::abs(std::remainder(travel - heading, 2 * M_PI)))
        flip = M_PI;
      travel += flip;
    }
    first = false;
    const double turn = std::remainder(travel - heading, 2 * M_PI);
    const int turns =
        static_cast<int>(std::ceil(std::abs(turn) / (M_PI / 12)));
    for (int k = 1; k <= turns; ++k)
      if (!off(a, heading + turn * k / turns))
        return refused_at(along, true);
    heading = travel;
    // At most a map cell apart along the segment.
    const int samples = std::max(
        1, static_cast<int>(std::ceil(length / map_.getResolution())));
    for (int k = 1; k <= samples; ++k)
      if (!off(a + step * (double(k) / samples), heading))
        return refused_at(along + length * k / samples, false);
    along += length;
  }
  return true;
}
bool LocalPlanner::hangingRoot(const StateVec& pose) const {
  return standing_ && standing_->covers(pose.head<2>());
}
bool LocalPlanner::standingArrivalAdmissible(const StateVec& end,
                                             double tolerance) const {
  if (!standing_ || standing_->admitsGoal(end.head<2>(), tolerance)) return true;
  StateVec arrival = end;
  arrival[3] = kUnknownTurnHeading;
  return observedArrivalDisk(map_, robot_, planning_, arrival, tolerance);
}
bool LocalPlanner::pathStillCertified(const LocalPathPlan& path,
                                      double progress) {
  if (path.reverse.size() != path.poses.size()) return false;
  if (turnOnSpot(path)) {
    auto copy = path;
    return certify(copy, zones_);
  }
  auto remaining = committedPrefix(path, progress, pathLength(path));
  return certify(remaining, zones_);
}
bool LocalPlanner::commitmentStillCertified(const LocalPathPlan& path,
                                            double progress) {
  if (path.reverse.size() != path.poses.size()) return false;
  if (turnOnSpot(path)) {
    auto copy = path;
    return certify(copy, zones_);
  }
  auto remaining = remainingCommitment(path, progress);
  return certify(remaining, zones_);
}
void LocalPlanner::noteBlocked(const StateVec& pose, const LocalPathPlan* path) {
  // A block is that straight drive's (the way back along its track then,
  // not the same drive) only if it is the first since the drive and the
  // robot is still in its body's circle where the drive set off. Taken for
  // it anywhere within a body length, for good, a robot that drove out and
  // jammed again 0.72 m on stood 170 s (rc-after2-railnorth-r2); remembered
  // to the next block alone, a block 17 s and 7 m on was taken for it (its
  // replay).
  const bool after_straight =
      straight_from_ && (pose.head<2>() - *straight_from_).norm() <= robot_.turningRadius();
  straight_from_.reset();
  const bool was_back_out =
      path && back_out_sequence_ != 0 && path->sequence_id == back_out_sequence_;
  back_out_sequence_ = 0;
  if ((path && !path->reverse.empty() && path->reverse.front()) || was_back_out) {
    blocked_.reset();
    return;
  }
  straight_next_ = path && !after_straight;
  blocked_ = pose.head<2>();
}
LocalPlanResult LocalPlanner::plan(const LocalPlanInputs& in,
                                   const MapChange& change) {
  const auto start = Clock::now();
  const auto deadline = std::min(
      in.deadline,
      budgetDeadline(std::chrono::duration<double>(kLocalPlanningBudgetS)));
  cache_.withdraw(change);
  if (change.everything) track_.clear();
  // No-go policy is not part of cache keys. Flushing avoids stale admissions
  // even when setMode/setNoGoZones changes policy without a map revision.
  if (zones_.centres() != in.no_go_zones.centres() ||
      zones_.reaches() != in.no_go_zones.reaches())
    cache_.flushAll();
  zones_ = in.no_go_zones;
  track_.add(in.pose);
  standing_pose_.reset();
  current_robot_pose_.reset();
  if (in.pose.allFinite()) current_robot_pose_ = in.pose;
  if (in.pose.allFinite() && std::abs(in.speed_mps) < kStoppedSpeedMps) standing_pose_ = in.pose;
  LocalPlanResult result;
  LocalPlanProfile profile;
  profile.grid_profile_enabled = in.profile_grid;
  const auto* parent = planning_cancelled;
  PlanningCancellationScope scope(
      [&] { return Clock::now() >= deadline || (parent && (*parent)()); });
  try {
    result = search(in, deadline, profile);
    if (result.path)
      result.path->map_revision = std::max(in.map_revision, change.revision);
  } catch (const std::invalid_argument& error) {
    result.reason = error.what();
  } catch (const PlanningInterrupted&) {
    result.reason =
        "local search budget exhausted; reachability not established";
    result.status = LocalStatus::kBlocked;
    result.checks_complete = false;
  }
  result.cycle_ms =
      std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  profile.finish(result.cycle_ms);
  result.profile = profile;
  return result;
}
LocalPlanResult LocalPlanner::search(const LocalPlanInputs& in,
                                     Clock::time_point deadline,
                                     LocalPlanProfile& profile) {
  LocalPlanResult result;
  result.reason = "no certified local route";
  const auto timed_certify = [&](LocalPathPlan& path, const NoGoZones& zones) {
    PhaseTimer timer{profile.certification_ms};
    ++profile.certification_calls;
    profile.certification_poses += path.poses.size();
    return certify(path, zones);
  };
  if (!in.pose.allFinite() || !std::isfinite(in.speed_mps) ||
      !std::isfinite(in.progress_m) || !std::isfinite(in.goal_tolerance_m) ||
      in.goal_tolerance_m < 0 || (in.target && !in.target->allFinite())) {
    result.reason = "invalid local inputs";
    return result;
  }
  if (!map_.getStatus()) {
    result.status = LocalStatus::kWaitingForMap;
    result.reason = "map is unavailable";
    return result;
  }
  // At rest, reserve a driving horizon too: a margin-only commitment would
  // leave the executor's braking fence permanently at zero speed. Only a
  // creeping one, though: v_max's (5 m at 1.5 m/s) refused every path through
  // a gate or into a bend with less ground seen beyond it, and a robot that
  // never moves never sees more. The fence caps speed to the commitment.
  constexpr double kRestHorizonSpeedMps = 0.6;
  const double commit = commitmentLength(
      std::max(std::abs(in.speed_mps), std::min(planning_.v_max, kRestHorizonSpeedMps)),
      in.braking);
  auto window = map_.windowBounds().value_or(
      Eigen::AlignedBox3d(in.pose.head<3>() - Eigen::Vector3d(8, 8, 3),
                          in.pose.head<3>() + Eigen::Vector3d(8, 8, 3)));
  GroundProjection ground(map_, planning_, true);
  ground.setSupportedGroundOnly(true);  // as the ground layer measures it
  ground.setStandingStart(standing_);
  // A goal's height is a hint (a 2-D objective is seeded at the robot's
  // altitude; guidance carries the global map's ground). Driving height over
  // the local ground at the same XY, or nothing: never a guessed height.
  const auto onLocalGround =
      [&](const Eigen::Vector3d& p) -> std::optional<Eigen::Vector3d> {
    const auto floor = layer_.observedGroundHeight(p.head<2>());
    if (!floor) return std::nullopt;
    return Eigen::Vector3d(p.x(), p.y(), *floor + planning_.max_ground_height);
  };
  // in.target placed on the local ground, for linking and terminal checks;
  // unset where the local map has no ground for it.
  std::optional<Eigen::Vector3d> target =
      in.target ? onLocalGround(*in.target) : std::nullopt;
  const bool explore_target_already_within_tolerance =
      in.explore && target &&
      (in.pose.head<3>() - *target).norm() <= in.goal_tolerance_m + 1e-9;
  if (explore_target_already_within_tolerance) {
    target.reset();
  }
  LocalPathPlan identity;
  identity.session_id = in.session_id;
  identity.request_id = in.request_id;
  identity.epoch = in.epoch;
  identity.map_revision = in.map_revision;
  identity.guidance_sequence_id = in.guidance_sequence_id;
  identity.sequence_id = in.sequence_id ? in.sequence_id : ++sequence_;
  const bool same = in.executing_path &&
                    in.executing_path->session_id == in.session_id &&
                    in.executing_path->epoch == in.epoch;
  identity.kind = same ? LocalPathKind::kBreak : LocalPathKind::kStart;
  if (same) identity.extends_sequence_id = in.executing_path->sequence_id;
  LocalPathPlan prefix;
  if (same && !in.executing_invalid &&
      in.executing_path->reverse.size() == in.executing_path->poses.size()) {
    // Never shrink prefix short of the executing path's existing commitment
    // (e.g. when a curvature/clearance speed cap slows the robot down): the
    // executor rejects any EXTEND splice that stops before commit_length_m.
    // Size the prefix from actual speed rather than kRestHorizonSpeedMps so a
    // slowing robot approaching a corner does not keep pinning its splice root
    // 1.2 m ahead into a wall and stalling on bc=prefix until a full stop.
    const double remain_commit =
        std::max(0.0, in.executing_path->commit_length_m - in.progress_m);
    const double speed_commit =
        commitmentLength(std::abs(in.speed_mps), in.braking);
    prefix = committedPrefix(*in.executing_path, in.progress_m,
                             std::max(speed_commit, remain_commit));
    if (!timed_certify(prefix, in.no_go_zones)) {
      // The executor is held to the path's own commitment, not to this
      // cycle's horizon. When only what lies beyond it lost certification,
      // extend from the rest of that commitment: no BREAK, no stop.
      prefix = remainingCommitment(*in.executing_path, in.progress_m);
      if (!timed_certify(prefix, in.no_go_zones)) prefix = LocalPathPlan{};
    }
  }
  // A stopped executor can be trapped before an obsolete forward hairpin:
  // its retained horizon goes out and comes back, while the target is now
  // behind it. Keeping that loop prevents the controller from reaching the
  // turn. Re-root only this stopped, doubled-back commitment. The ordinary
  // fresh-root search still certifies every sweep and publishes BREAK, so
  // the executor cancels/brakes before accepting the replacement.
  if (in.target && std::abs(in.speed_mps) < kStoppedSpeedMps &&
      prefix.poses.size() > 2 && !prefix.reverse.front()) {
    const Eigen::Vector2d first =
        (prefix.poses[1] - prefix.poses.front()).head<2>();
    const Eigen::Vector2d remaining =
        (prefix.poses.back() - prefix.poses.front()).head<2>();
    const Eigen::Vector2d toward =
        in.target->head<2>() - in.pose.head<2>();
    if (first.squaredNorm() > 1e-12 && first.dot(remaining) < -1e-12 &&
        first.dot(toward) < -1e-12)
      prefix = LocalPathPlan{};
  }
  bool search_complete = true;
  const double speed = std::abs(in.speed_mps);
  const double stopping =
      speed * speed / (2 * in.braking.deceleration_mps2) +
      speed * (in.braking.latency_s + in.braking.planning_latency_s) +
      in.braking.margin_m;
  // Every check a published path passes; certify() fills its dependencies.
  auto admissible = [&](LocalPathPlan& path) -> bool {
    // Legacy's first-goal arrival protection: never stop in the disk.
    certify_refusal_ = "arrival_in_standing_disk";
    // Ground the robot has driven is a place it may stop.
    if (path.poses.size() > 1 && !turnOnSpot(path) &&
        !layer_.driven(path.poses.back().head<2>()) &&
        !standingArrivalAdmissible(path.poses.back(),
                                   in.explore ? 0.15 : in.goal_tolerance_m))
      return false;
    if (!timed_certify(path, in.no_go_zones)) return false;
    certify_refusal_ = "stopping_distance";
    // A stationary terminal is a stop request, not a new motion segment.
    // Accept it even while slowing down; the executor fences velocity and
    // rechecks goal tolerance. Moving terminals still need stopping space.
    const bool stationary_terminal =
        path.reaches_goal && path.poses.size() == 1;
    return stationary_terminal || turnOnSpot(path) || speed <= 0 ||
           pathLength(path) + 1e-9 >= stopping;
  };
  // Publishes an admissible path.
  auto emit = [&](LocalPathPlan path) {
    const double length = pathLength(path);
    const bool stationary_terminal =
        path.reaches_goal && path.poses.size() == 1;
    path.commit_length_m = std::min(length, commit);
    if (!stationary_terminal && !prefix.poses.empty())
      path.commit_length_m = std::max(path.commit_length_m, pathLength(prefix));
    // A turn on the spot and a stop drive nothing over a crest or curved bend.
    if (!stationary_terminal && !turnOnSpot(path)) {
      ProfileScope timed(&profile.crest_cap);
      if (const auto start = crestStart(path, in.pose.head<3>(),
                                        GroundProjection(map_, planning_, true),
                                        robot_.getPlanningSize())) {
        path.speed_cap_mps = kCrestSpeedMps;
        path.speed_cap_from_m = *start;
      }
      if (!path.reverse.front() && path.poses.size() >= 3) {
        const auto pts = points(path);
        SpeedProfileOptions sp;
        sp.v_max_mps = std::max(0.4, planning_.v_max);
        sp.max_lateral_accel_mps2 = 0.75;
        sp.max_yaw_rate_radps = kTurnRateRadps;
        sp.min_curve_speed_mps = 0.35;
        sp.clearance_min_dist_m = 0.5 * robot_.getPlanningSize().y();
        sp.clearance_slowdown_dist_m = sp.clearance_min_dist_m + 0.20;
        sp.min_clearance_speed_mps = 0.75;
        sp.braking_decel_mps2 = in.braking.deceleration_mps2;
        sp.curvature_window_m = 0.5;
        sp.planar = true;
        sp.deadband_mps = 0.12;
        const EsdfQueryFn ground_esdf = [this](const Eigen::Vector3d& p) {
          return layer_.distanceAndGradient(p.head<2>());
        };
        if (const auto cap = computeSpeedProfileCap(
                pts, path.commit_length_m, sp, ground_esdf)) {
          if (path.speed_cap_mps <= 0.0) {
            path.speed_cap_mps = cap->speed_cap_mps;
            path.speed_cap_from_m = cap->speed_cap_from_m;
          } else {
            const double a = std::max(0.1, in.braking.deceleration_mps2);
            const double cur_entry = std::sqrt(
                path.speed_cap_mps * path.speed_cap_mps +
                2.0 * a * std::max(0.0, path.speed_cap_from_m));
            const double new_entry = std::sqrt(
                cap->speed_cap_mps * cap->speed_cap_mps +
                2.0 * a * std::max(0.0, cap->speed_cap_from_m));
            if (new_entry + 1e-6 < cur_entry) {
              path.speed_cap_mps = cap->speed_cap_mps;
              path.speed_cap_from_m = cap->speed_cap_from_m;
            }
          }
        }
      }
    }
    if (path.prefix_length == 0) {
      path.prefix_length =
          committedPrefix(path, 0, path.commit_length_m).poses.size();
    }
    result.path = std::move(path);
    result.status = LocalStatus::kMoving;
    result.reason = result.path->reaches_goal ? "final goal certified"
                                              : "certified local path";
    result.checks_complete = search_complete;
  };
  auto publish = [&](LocalPathPlan path) -> bool {
    if (!admissible(path)) return false;
    emit(std::move(path));
    return true;
  };
  if (target &&
      (in.pose.head<3>() - *target).norm() <= in.goal_tolerance_m + 1e-9) {
    auto path = identity;
    path.poses = {in.pose};
    path.reverse = {false};
    path.reaches_goal = true;
    if (publish(path)) return result;
  }
  if (!prefix.poses.empty() && prefix.reverse.front()) {
    // Re-certify the original escape to its original end and keep backing
    // to it, whether or not the robot now has room to turn: dropping it as
    // soon as there is room cancels every back-out a cycle after it starts.
    // The newly recorded reverse odometry must not become a fresh backwards
    // escape, nor may a forward suffix be appended to a reverse commitment.
    auto remaining = committedPrefix(*in.executing_path, in.progress_m,
                                     pathLength(*in.executing_path));
    auto continuation = identity;
    continuation.kind = LocalPathKind::kExtend;
    continuation.poses = std::move(remaining.poses);
    continuation.reverse = std::move(remaining.reverse);
    continuation.prefix_length = prefix.poses.size();
    continuation.reaches_goal =
        target && (continuation.poses.back().head<3>() - *target).norm() <=
                      in.goal_tolerance_m;
    if (continuation.poses.size() > 1 && publish(continuation)) return result;
    // At its end (or after failed revalidation), start forward from the
    // current pose with BREAK instead of attempting a mixed-direction splice.
    prefix = LocalPathPlan{};
  }
  auto cached_room = cache_.turnRoom([&](const StateVec& p) {
    return roomToTurn(map_, robot_, planning_, p,
                      standing_ ? &*standing_ : nullptr,
                      StandingTurnBody::kWholeCellInDisk);
  });
  auto room = [&](const StateVec& p) {
    if (!standing_ && current_robot_pose_ &&
        (p.head<2>() - current_robot_pose_->head<2>()).norm() <=
            map_.getResolution() + 1e-6) {
      return roomToTurnAt(p);
    }
    return cached_room(p);
  };
  // Where it has room to turn round, its track reaches back at least to
  // here (RecentTrack::markRefuge): the way out of a dead end it drove into.
  if (planning_.departure_reverse_allowed && room(in.pose)) track_.markRefuge();
  // Escape to the first turn refuge along the robot's own track, never a new
  // reverse plan through unexplored space. Validate all of it against today's
  // map. Set the reverse flag from actual travel relative to the pose heading
  // (a robot that backed into its current pose leaves along its track driving
  // forward, not in reverse; tagging a forward escape as reverse causes RPP to
  // command +v while the motion fence clamps +v to 0).
  const auto back_out = [&]() -> bool {
    auto back = track_.backFrom(in.pose, 3 * robot_.size.x());
    result.reverse_attempt = back.size() < 2 ? "no_track" : "refused";
    if (back.size() < 2) return false;
    const auto step_reverse = [](const StateVec& from,
                                 const StateVec& to) -> std::optional<bool> {
      const Eigen::Vector2d delta = (to - from).head<2>();
      if (delta.norm() < 1e-6) return std::nullopt;
      const Eigen::Vector2d heading(std::cos(from[3]), std::sin(from[3]));
      return delta.dot(heading) < 0.0;
    };
    std::optional<bool> going_reverse;
    for (size_t i = 1; i < back.size(); ++i) {
      going_reverse = step_reverse(back[i - 1], back[i]);
      if (going_reverse) break;
    }
    if (!going_reverse) return false;
    // Keep only the initial monotonic direction leg (certify() rejects mixed
    // forward/reverse directions).
    std::vector<StateVec> leg;
    leg.reserve(back.size());
    leg.push_back(back.front());
    for (size_t i = 1; i < back.size(); ++i) {
      const auto rev = step_reverse(leg.back(), back[i]);
      if (rev && *rev != *going_reverse) break;
      leg.push_back(back[i]);
    }
    if (leg.size() < 2) return false;
    auto path = identity;
    for (const auto& p : leg) {
      path.poses.push_back(p);
      path.reverse.push_back(*going_reverse);
      // A refuge counts once it is clear of where the robot stands now, the
      // track's end too: a robot that had shuffled in place backed along a
      // track that never left it, and arrived at once, over and over.
      if (path.poses.size() > 1 &&
          (p - in.pose).head<2>().norm() > robot_.size.x() &&
          (room(p) || &p == &leg.back())) {
        path.reaches_goal =
            target && (p.head<3>() - *target).norm() <= in.goal_tolerance_m;
        if (publish(path)) {
          back_out_sequence_ = path.sequence_id;
          return true;
        }
        result.reverse_attempt = std::string("refused:") + certify_refusal_;
        break;
      }
    }
    return false;
  };
  // What held the robot where it did not move as commanded (noteBlocked) is
  // under the map's resolution: no way on from there can be certified
  // against it, so it first backs out the way it came, clear of its own
  // body's circle there. At the foot of SubT's ramp 5 to 14 cm planks
  // stopped a Bunker, and every new path led into them again, for 16
  // minutes (2026-11-14).
  if (blocked_ &&
      (in.pose.head<2>() - *blocked_).norm() > robot_.turningRadius())
    blocked_.reset();
  const bool blocked_here = blocked_ && prefix.poses.empty();
  // A robot whose path did not move it first drives straight along its
  // heading, ahead else back, a body length within certified space, before
  // the next path. Astride a rail head a Bunker turns only about 30 degrees
  // off the rail (the real track ends' geometry), and the way on, planned
  // again from there, turned or arced it into the same jam for up to 15
  // minutes (integ12, 2026-11-21); driven straight it crosses the rail.
  const auto straight_step = [&](bool back, double max_len,
                                 const char* reason_text) -> bool {
    if (back && !planning_.departure_reverse_allowed) return false;
    const double heading = in.pose[3] + (back ? M_PI : 0.0);
    const auto end = onLocalGround(
        in.pose.head<3>() +
        max_len * Eigen::Vector3d(std::cos(heading), std::sin(heading), 0));
    result.straight_attempt += back ? " back:" : " ahead:";
    if (!end) {
      result.straight_attempt += "no_ground";
      return false;
    }
    auto path = identity;
    path.poses = {in.pose};
    const int steps = std::max(1, static_cast<int>(std::ceil(max_len / 0.25)));
    for (int k = 1; k <= steps; ++k) {
      StateVec p = in.pose;
      p.head<3>() += (*end - in.pose.head<3>()) * (double(k) / steps);
      path.poses.push_back(p);
    }
    // Never reverse blindly into undriven space behind the robot when stuck:
    // require every straight-back pose to stay close to the robot's recent
    // driven track (otherwise fall through to back_out() along the track).
    if (back) {
      const auto track_back = track_.backFrom(
          in.pose, std::max(2.0 * max_len, 3.0 * robot_.size.x()));
      const double max_off_track = std::max(0.20, map_.getResolution());
      const auto near_track = [&](const Eigen::Vector2d& q) -> bool {
        if (track_back.size() < 2) return false;
        for (size_t j = 1; j < track_back.size(); ++j) {
          const Eigen::Vector2d a = track_back[j - 1].head<2>();
          const Eigen::Vector2d b = track_back[j].head<2>();
          const Eigen::Vector2d ab = b - a;
          const double len2 = ab.squaredNorm();
          const double t =
              len2 > 1e-12 ? std::clamp((q - a).dot(ab) / len2, 0.0, 1.0) : 0.0;
          if ((q - (a + t * ab)).norm() <= max_off_track) return true;
        }
        return false;
      };
      for (size_t i = 1; i < path.poses.size(); ++i) {
        if (!near_track(path.poses[i].head<2>())) {
          result.straight_attempt += "undriven";
          return false;
        }
      }
    }
    path.reverse.assign(path.poses.size(), back);
    path.reaches_goal = target && (*end - *target).norm() <= in.goal_tolerance_m;
    if (publish(path)) {
      result.reason = reason_text;
      result.straight_attempt = back ? "back" : "ahead";
      straight_from_ = in.pose.head<2>();
      return true;
    }
    result.straight_attempt += certify_refusal_;
    return false;
  };
  const auto straight_out = [&]() -> bool {
    result.straight_attempt = "refused";
    for (const bool back : {false, true}) {
      if (straight_step(back, robot_.size.x(), "straight out of where it did not move"))
        return true;
    }
    return false;
  };
  if (blocked_here && !straight_next_) result.straight_attempt = "not_tried";
  if (blocked_here && straight_next_ && straight_out()) return result;
  if (blocked_here && planning_.departure_reverse_allowed && back_out()) return result;
  if (in.allow_path_reuse && same && !in.executing_invalid &&
      !prefix.poses.empty() && !prefix.reverse.front() && !blocked_here &&
      last_full_search_time_ != Clock::time_point{}) {
    const auto remaining = committedPrefix(
        *in.executing_path, in.progress_m, pathLength(*in.executing_path));
    const double rem_len = pathLength(remaining);
    const bool same_guidance =
        in.guidance_sequence_id == in.executing_path->guidance_sequence_id;
    const bool same_target =
        (!target && !last_search_target_) ||
        (target && last_search_target_ &&
         (*target - *last_search_target_).head<2>().norm() <= 0.5);
    const double refresh_s = target ? 2.5 : 1.5;
    const double elapsed_s = std::chrono::duration<double>(
        Clock::now() - last_full_search_time_).count();
    const bool reaches =
        target && !remaining.poses.empty() &&
        (remaining.poses.back().head<3>() - *target).norm() <=
            in.goal_tolerance_m + 1e-9;
    if (remaining.poses.size() > 1 && same_guidance && same_target &&
        elapsed_s < refresh_s &&
        (reaches || rem_len >= std::max(commit + 2.5, 4.0))) {
      auto continuation = identity;
      continuation.kind = LocalPathKind::kExtend;
      continuation.poses = remaining.poses;
      continuation.reverse = remaining.reverse;
      continuation.prefix_length = prefix.poses.size();
      continuation.reaches_goal = reaches;
      if (publish(continuation)) return result;
    }
  }
  const StateVec root = prefix.poses.empty() ? in.pose : prefix.poses.back();
  if (layer_.pending(dependency(root, root))) {
    result.status = LocalStatus::kWaitingForMap;
    result.reason = "all departures depend on pending map";
    return result;
  }
  // Global guidance owns destination selection. A route waypoint can lead
  // away from the final goal to get around an obstacle beyond this window.
  // Otherwise even an out-of-window target directly guides the local grid.
  std::optional<Eigen::Vector3d> aim =
      explore_target_already_within_tolerance ? std::nullopt : in.target;
  if (!explore_target_already_within_tolerance && !in.coarse_route.empty()) {
    // Only the route ahead: the waypoints before the one nearest the robot,
    // and that one too once the robot is past it, are behind; aiming at
    // them walks the robot back along its own trail.
    const auto& way = in.coarse_route;
    size_t ahead = 0;
    for (size_t i = 0; i < way.size(); ++i)
      if ((way[i].head<2>() - root.head<2>()).norm() <=
          (way[ahead].head<2>() - root.head<2>()).norm()) ahead = i;
    if (ahead + 1 < way.size() &&
        (root.head<2>() - way[ahead].head<2>()).dot(
            (way[ahead + 1] - way[ahead]).head<2>()) > 0) ++ahead;
    const double step = map_.getResolution();
    const auto los_clear = [&](const Eigen::Vector3d& a, const Eigen::Vector3d& b) {
      const double dist = (b.head<2>() - a.head<2>()).norm();
      if (dist <= step) return true;
      const double start_r = std::max(step, 0.5 * robot_.size.x());
      const Eigen::Vector3d probe(step, step, robot_.size.z());
      for (double r = start_r; r <= dist; r += step) {
        const Eigen::Vector3d pt = a + (b - a) * (r / dist);
        if (map_.getBoxStatus(pt, probe, false) == VoxelStatus::kOccupied)
          return false;
      }
      return true;
    };
    const auto spot_open = [&](const Eigen::Vector3d& pt) {
      const auto v = layer_.verdict(pt.head<2>());
      if (v == GroundVerdict::kRefusedStepGrade ||
          v == GroundVerdict::kRefusedOverhang ||
          v == GroundVerdict::kRefusedDrop) {
        return false;
      }
      const Eigen::Vector3d probe(std::max(step, 0.5 * robot_.size.x()),
                                  std::max(step, 0.5 * robot_.size.y()),
                                  robot_.size.z());
      return map_.getBoxStatus(pt, probe, false) != VoxelStatus::kOccupied;
    };
    std::optional<Eigen::Vector3d> first_in_window;
    std::optional<Eigen::Vector3d> first_open_in_window;
    std::optional<Eigen::Vector3d> first_open_after_block;
    std::optional<Eigen::Vector3d> farthest_los;
    std::optional<size_t> farthest_los_idx;
    std::optional<size_t> last_in_idx;
    bool los_blocked = false;
    bool saw_in_window = false;
    for (size_t i = ahead; i < way.size(); ++i) {
      const auto& pt = way[i];
      if (!pt.allFinite()) continue;
      if (!interior(window, pt)) {
        if (saw_in_window) break;
        continue;
      }
      saw_in_window = true;
      last_in_idx = i;
      if ((pt.head<2>() - root.head<2>()).norm() <= in.goal_tolerance_m &&
          i + 1 < way.size()) {
        continue;
      }
      if (!first_in_window) first_in_window = pt;
      const bool open = spot_open(pt);
      if (open && !first_open_in_window) first_open_in_window = pt;
      if (!los_blocked) {
        if (los_clear(root.head<3>(), pt)) {
          farthest_los = pt;
          farthest_los_idx = i;
        } else {
          los_blocked = true;
          if (open && !first_open_after_block) first_open_after_block = pt;
        }
      } else if (open && !first_open_after_block) {
        first_open_after_block = pt;
      }
    }
    // Only project the exiting global leg onto the rolling window boundary when
    // no unblocked intermediate in-window waypoint still needs to be visited
    // (preventing route_exit from skipping an earlier corridor turn or obstacle
    // detour and oscillating back and forth).
    const bool allow_route_exit =
        !saw_in_window ||
        (last_in_idx && !los_blocked &&
         (!farthest_los_idx || *farthest_los_idx == *last_in_idx)) ||
        (!first_open_in_window && last_in_idx && *last_in_idx + 1 < way.size());
    std::optional<Eigen::Vector3d> route_exit;
    if (allow_route_exit) {
      const double margin =
          std::max(0.5 * robot_.getPlanningSize().head<2>().maxCoeff(),
                   2.0 * map_.getResolution());
      const Eigen::Vector2d lo = window.min().head<2>().array() + margin;
      const Eigen::Vector2d hi = window.max().head<2>().array() - margin;
      const auto inside_xy = [&](const Eigen::Vector3d& p) {
        return lo.x() < hi.x() && lo.y() < hi.y() &&
               p.x() >= lo.x() && p.x() <= hi.x() &&
               p.y() >= lo.y() && p.y() <= hi.y();
      };
      std::vector<Eigen::Vector3d> legs{root.head<3>()};
      const size_t start_i = last_in_idx ? (*last_in_idx + 1) : ahead;
      if (last_in_idx &&
          (way[*last_in_idx].head<2>() - root.head<2>()).norm() >
              in.goal_tolerance_m) {
        legs.push_back(way[*last_in_idx]);
      }
      for (size_t i = start_i; i < way.size(); ++i) {
        if (way[i].allFinite()) legs.push_back(way[i]);
      }
      for (size_t k = 1; k < legs.size(); ++k) {
        const Eigen::Vector3d& a = legs[k - 1];
        const Eigen::Vector3d& b = legs[k];
        if (!inside_xy(a)) break;
        if (inside_xy(b)) continue;
        const Eigen::Vector2d d = (b - a).head<2>();
        double t = 1.0;
        for (int axis = 0; axis < 2; ++axis) {
          if (d[axis] > 1e-9)
            t = std::min(t, (hi[axis] - a[axis]) / d[axis]);
          else if (d[axis] < -1e-9)
            t = std::min(t, (lo[axis] - a[axis]) / d[axis]);
        }
        t = std::clamp(t, 0.0, 1.0);
        const Eigen::Vector3d exit_pt = a + t * (b - a);
        if ((exit_pt.head<2>() - root.head<2>()).norm() > in.goal_tolerance_m)
          route_exit = exit_pt;
        break;
      }
    }
    if (farthest_los) {
      const double los_dist = (farthest_los->head<2>() - root.head<2>()).norm();
      if (route_exit && los_dist < 3.0 &&
          los_clear(root.head<3>(), *route_exit)) {
        aim = *route_exit;
      } else if (los_blocked && los_dist < 1.5 && first_open_after_block) {
        // Don't pull back to a nearby pre-obstacle waypoint when a free
        // waypoint lies ahead on the route beyond a local obstacle/peer.
        aim = *first_open_after_block;
      } else {
        aim = *farthest_los;
      }
    } else if (first_open_in_window) {
      aim = *first_open_in_window;
    } else if (route_exit) {
      aim = *route_exit;
    } else if (first_in_window) {
      aim = *first_in_window;
    } else if (!in.target || !interior(window, *in.target)) {
      for (auto p = way.rbegin(); p != way.rend() - ahead; ++p) {
        if (p->allFinite() && interior(window, *p) &&
            (p->head<2>() - root.head<2>()).norm() > in.goal_tolerance_m) {
          aim = *p;
          break;
        }
      }
    }
  }
  // Exploring on its own: no aim, candidates are ranked by gain below.
  const bool roam = !aim && in.explore;
  if (!aim && !roam) {
    result.reason = "waiting for global target";
    // Completion describes this cycle's work, never exploration exhaustion.
    // Without an aim no route search is requested, but pending ground still
    // makes the measured map/ground cycle incomplete.
    result.checks_complete = layer_.pendingCount() == 0;
    return result;
  }
  const auto forward_probe_clear = [&](const StateVec& from, double heading,
                                       double len) -> bool {
    const Eigen::Vector3d pivot_center =
        from.head<3>() + robot_.offsetForHeading(from[3]);
    const Eigen::Vector3d pose_h = pivot_center - robot_.offsetForHeading(heading);
    const Eigen::Vector3d step(len * std::cos(heading), len * std::sin(heading), 0.0);
    const auto end_g = onLocalGround(pose_h + step);
    if (!end_g) return false;
    const Eigen::Vector3d mid_pose = pose_h + 0.5 * (*end_g - pose_h);
    if (!footprintOffRefusedTerrain(mid_pose, heading, 0.0, &from)) return false;
    if (!footprintOffRefusedTerrain(*end_g, heading, 0.0, &from)) return false;
    OrientedBox body;
    body.heading = heading;
    body.size = robot_.getPlanningSize();
    const Eigen::Vector3d end_center = *end_g + robot_.offsetForHeading(heading);
    return orientedBoxPathStatus(map_, pivot_center, end_center, body, true,
                                 nullptr) == VoxelStatus::kFree;
  };
  // Unified chassis-centered turn-on-the-spot primitive for non-Ackermann
  // ground robots. Tries a small heading fan around `desired_yaw`, preferring
  // headings with certified forward clearance into the departing corridor.
  const auto try_turn_on_spot = [&](double desired_yaw, double min_yaw_diff,
                                    bool require_probe, bool allow_fallback,
                                    const char* probe_tag,
                                    bool* swept_blocked_out = nullptr) -> bool {
    if (swept_blocked_out) *swept_blocked_out = false;
    if (std::abs(std::remainder(desired_yaw - in.pose[3], 2 * M_PI)) <=
        min_yaw_diff) {
      result.pivot_attempt = "skipped:aligned";
      return false;
    }
    const double fan[5] = {desired_yaw, desired_yaw + 0.18, desired_yaw - 0.18,
                           desired_yaw + 0.35, desired_yaw - 0.35};
    std::optional<double> fallback_yaw;
    bool any_swept = false;
    for (const double cand_yaw : fan) {
      if (std::abs(std::remainder(cand_yaw - in.pose[3], 2 * M_PI)) <= 0.18)
        continue;
      if (!(room(in.pose) || sweptTurnClear(in.pose, cand_yaw))) continue;
      any_swept = true;
      if (!fallback_yaw) fallback_yaw = cand_yaw;
      if (forward_probe_clear(in.pose, cand_yaw, 0.40)) {
        auto turn_path = identity;
        StateVec turned = in.pose;
        turned[3] = cand_yaw;
        turn_path.poses = {in.pose, turned};
        turn_path.reverse = {false, false};
        if (publish(turn_path)) {
          result.reason = "turn on spot toward target";
          result.pivot_attempt = probe_tag;
          return true;
        }
      }
    }
    if (!require_probe && allow_fallback && fallback_yaw) {
      auto turn_path = identity;
      StateVec turned = in.pose;
      turned[3] = *fallback_yaw;
      turn_path.poses = {in.pose, turned};
      turn_path.reverse = {false, false};
      if (publish(turn_path)) {
        result.reason = "turn on spot toward target";
        result.pivot_attempt = "published:fallback";
        return true;
      }
      result.pivot_attempt = "refused:certify";
      return false;
    }
    if (!any_swept) {
      result.pivot_attempt = "refused:swept_turn_blocked";
      if (swept_blocked_out) *swept_blocked_out = true;
    }
    return false;
  };
  // First-class turn-on-the-spot before running a full lattice search when a
  // stopped robot lacks full 360-degree turning room (e.g. corridor corner or
  // beside a wall) and its aim departs sharply off-heading into clear space.
  if (!roam && aim && !blocked_here && prefix.poses.empty() &&
      std::abs(in.speed_mps) < kStoppedSpeedMps && !room(in.pose) &&
      footprintOffRefusedTerrain(in.pose.head<3>(), in.pose[3], 0.0, nullptr) &&
      Clock::now() < deadline) {
    const Eigen::Vector2d to_aim = aim->head<2>() - in.pose.head<2>();
    if (to_aim.norm() > std::max(in.goal_tolerance_m, 0.25)) {
      const double aim_yaw = std::atan2(to_aim.y(), to_aim.x());
      if (try_turn_on_spot(aim_yaw, M_PI / 3.0, /*require_probe=*/true,
                           /*allow_fallback=*/false, "published:first_class")) {
        return result;
      }
    }
  }
  ExpandContext ctx;
  ctx.map = &map_;
  ctx.planning = &planning_;
  ctx.robot = &robot_;
  ctx.ground = &ground;
  ctx.robot_box_size = robot_.getPlanningSize();
  ctx.edge_verdicts = &cache_.edges();
  ctx.stop_at_unknown = true;
  ctx.strict_projected_endpoint = true;
  // A lattice edge is part of a route, not a whole one: from inside a zone
  // it may lead outward and end still inside (blocksEdge); the route is held
  // to leaving it by certification (pathAdmissible). Every 0.6 m root edge
  // of a robot that a tilt retreat left 0.5 m from the zone's centre, 2.2 m
  // reach, ended inside it, and the robot never moved again (2026-11-05).
  const auto zones_open = [&](const std::vector<Eigen::Vector3d>& edge) {
    for (size_t i = 1; i < edge.size(); ++i)
      if (in.no_go_zones.blocksEdge(edge[i - 1], edge[i], in.pose.head<3>())) return false;
    return true;
  };
  const StateVec& terrain_start = prefix.poses.empty() ? root : prefix.poses.front();
  double search_drop_margin = kDropMarginM;
  while (search_drop_margin > 0 &&
         !footprintOffRefusedTerrain(terrain_start.head<3>(), terrain_start[3],
                                     search_drop_margin, &terrain_start)) {
    search_drop_margin -= map_.getResolution() / 2;
  }
  search_drop_margin = std::max(0.0, search_drop_margin);
  bool checking_root_edge = false;
  ctx.projected_edge_admissible =
      [&](const std::vector<Eigen::Vector3d>& edge) {
        ProfileScope timed(in.profile_grid ? &profile.edge_admissibility : nullptr);
        for (size_t i = 1; i < edge.size(); ++i) {
          const Eigen::Vector3d step = edge[i] - edge[i - 1];
          const double heading = step.head<2>().squaredNorm() < 1e-18
              ? in.pose[3] : std::atan2(step.y(), step.x());
          // edge is the ground-projected body-center polyline (already shifted
          // by robot_.offsetForHeading(heading) in localGridEdgeTraversable).
          // Subtract offset before calling base-pose checks so center_offset
          // is not applied twice.
          const Eigen::Vector3d offset = robot_.offsetForHeading(heading);
          const Eigen::Vector3d a_pose = edge[i - 1] - offset;
          const Eigen::Vector3d b_pose = edge[i] - offset;
          if (in.no_go_zones.blocksEdge(a_pose, b_pose, in.pose.head<3>()))
            return false;
          StateVec a, b;
          a << a_pose, 0;
          b << b_pose, 0;
          {
            ProfileScope timed_pending(in.profile_grid ? &profile.edge_pending_queries : nullptr);
            if (layer_.pending(dependency(a, b))) return false;
          }
          // Routes keep the body off refused terrain, as certification
          // does, so the search goes round a refused ring; what lies under
          // the robot where it stands refuses no way off it.
          const int samples = std::max(
              1, static_cast<int>(std::ceil(step.head<2>().norm() / 0.2)));
          for (int k = i == 1 ? 0 : 1; k <= samples; ++k) {
            ProfileScope timed_footprint(in.profile_grid ? &profile.edge_refused_footprints : nullptr);
            const Eigen::Vector3d pose_pt = a_pose + step * (double(k) / samples);
            const bool is_endpoint =
                !checking_root_edge && i + 1 == edge.size() && k == samples;
            const double margin = is_endpoint ? search_drop_margin : 0.0;
            const StateVec& standing = is_endpoint ? terrain_start : in.pose;
            if (!footprintOffRefusedTerrain(pose_pt, heading, margin, &standing)) {
              if (!is_endpoint) return false;
              const auto there = bodyHasBeenAt(pose_pt.head<2>(), heading);
              if (!there ||
                  !footprintOffRefusedTerrain(there->pose.head<3>(), there->pose[3],
                                              margin, &standing, &*there))
                return false;
            }
          }
        }
        return true;
      };
  // The standing start's hanging root, as PlannerNode::makeContext and
  // buildLocalGraph make it: one edge out of the root may cross the blind
  // disk to observed ground, through the body band its lidar cannot see.
  const bool hanging_root = hangingRoot(root);
  ctx.root_is_robot = prefix.poses.empty();
  if (ctx.root_is_robot && current_robot_pose_) {
    ctx.standing_body = OrientedBox{
        current_robot_pose_->head<3>() +
            robot_.offsetForHeading((*current_robot_pose_)[3]),
        (*current_robot_pose_)[3],
        robot_.getPlanningSize()};
  }
  if (hanging_root) {
    ctx.hanging_root_edge_length_max = standing_->radius;
    ctx.hanging_root_unknown_body_disk = standing_;
    ctx.preserve_hanging_root_start_height = true;
    ctx.root_is_robot = true;
  }
  const bool is_fine_grid = in.grid_resolution_m <= 0.25 + 1e-9;
  Eigen::AlignedBox3d search_window = window;
  search_window.min().head<2>().array() += 0.6;
  search_window.max().head<2>().array() -= 0.6;
  if (is_fine_grid) {
    const Eigen::Vector3d reach(4.0, 4.0, std::numeric_limits<double>::infinity());
    search_window = search_window.intersection(
        Eigen::AlignedBox3d(root.head<3>() - reach, root.head<3>() + reach));
  }
  if (!search_window.contains(root.head<3>())) {
    result.reason = "splice root outside planning interior";
    return result;
  }
  std::optional<StateVec> goal;
  if (aim && interior(window, *aim)) {
    if (const auto local = onLocalGround(*aim)) {
      StateVec state;
      state << *local, root[3];
      if (!layer_.pending(dependency(state, state))) goal = state;
    }
  }
  GroundGridSearch::Options options;
  options.resolution_m = in.grid_resolution_m;
  // Reserve 16-connected knight steps for the fine-grid retry so primary
  // 0.35-0.40 m lattice cycles stay fast on embedded CPUs (e.g. Jetson Orin)
  // and reach well beyond the commit horizon without hitting the time cap.
  options.sixteen_connected = !roam && is_fine_grid;
  const double knight_reach = std::hypot(2.0, 1.0) * options.resolution_m + 0.05;
  options.connection_radius_m =
      options.sixteen_connected ? std::max(0.6, knight_reach) : 0.6;
  if (!roam && aim) {
    options.heuristic_target = aim->head<2>();
    options.stop_after_goal_settled = 24;
    options.deadline = std::min(
        deadline - std::chrono::milliseconds(40),
        budgetDeadline(std::chrono::milliseconds(
            prefix.poses.empty()
                ? (is_fine_grid ? 90 : 120)
                : (std::abs(in.speed_mps) < kStoppedSpeedMps ? 80 : 100))));
  } else {
    options.deadline = std::min(
        deadline - std::chrono::milliseconds(40),
        budgetDeadline(std::chrono::milliseconds(120)));
  }
  const double base_root_radius =
      (!roam && !prefix.poses.empty())
          ? 0.85
          : ((!roam && is_fine_grid)
                 ? std::min(0.65, std::max(0.50, knight_reach))
                 : 0.6);
  options.root_connection_radius_m = hanging_root
      ? std::max(base_root_radius, standing_->radius) : base_root_radius;
  // Off the grid, the robot's first step went to its nearest grid point and
  // turned there, 96 degrees by the turn check, in a SubT tube (2026-10-26).
  // From a prefix's end, a nudged cell a few cm nearer an aim behind it
  // passed for progress and the robot went on past its way back.
  options.nudge_root_edges = !hanging_root && prefix.poses.empty();
  // Near the robot, where it drives next: it replans as it goes, and
  // nudging the whole window cost most of the cycle (2026-10-26). Fine
  // retries only need cell nudging immediately around the doorway/bend.
  options.nudge_radius_m = is_fine_grid ? 2.0 : 4.0;
  // A route costs every turn it asks of the robot as travel, its first from
  // the robot's heading: the angle at the controller's turn cap, driven at
  // cruise speed. Routes of equal length to the lattice cells round the
  // root left up to 56 degrees off the heading toward a goal straight ahead,
  // and a SubT fleet spent 16 % of its time turning on the spot, half of it
  // to a new path's start (fleet6-integ7-r2, 2026-11-20). Costing the first
  // turn alone sent routes to a goal behind forward round a loop instead.
  options.turn_cost_m_per_rad = roam ? (planning_.v_max / 0.6) : (0.5 * planning_.v_max / kTurnRateRadps);
  bool prefix_rejected_edge = false;
  // When stopped without full 360-degree turning room (e.g. parked beside a
  // wall), PathTurnCheck refuses routes whose initial departure turns >
  // kSharpTurnRad. Skip wall-clearance repulsion on gentle root departures
  // (<= kSharpTurnRad) so clearanceCost never diverts forward candidates
  // sideways into an illegal sharp root turn.
  const bool root_lacks_turn_room = prefix.poses.empty() && !room(root);
  const auto root_gentle_departure = [&](const StateVec& from,
                                         const StateVec& to,
                                         bool root_edge) -> bool {
    if (!root_edge || !root_lacks_turn_room) return false;
    const Eigen::Vector2d step_xy = (to - from).head<2>();
    if (step_xy.squaredNorm() <= 1e-12) return true;
    const double dep_turn = std::abs(
        std::remainder(std::atan2(step_xy.y(), step_xy.x()) - root[3], 2.0 * M_PI));
    return dep_turn <= kSharpTurnRad - 0.05;
  };
  const auto checked_edge = [&](const StateVec& from, const StateVec& to,
                                bool root_edge) -> std::optional<double> {
    PhaseTimer timer{profile.lattice_ms};
    const bool goal_edge = goal && to.head<3>() == goal->head<3>();
    ProfileScope timed(in.profile_grid ? (goal_edge ? &profile.grid_goal_link_total
                                                   : &profile.grid_build_total) : nullptr);
    GridProfileScope observer(ground, in.profile_grid ? &profile.grid_work : nullptr);
    ProfileScope lattice_time(in.profile_grid ? &profile.grid_work.lattice : nullptr);
    // Pending ground is never reusable merely because its old edge certificate
    // survived. The ground layer can withdraw descendants beyond changed voxels.
    auto& root_edges = profile.root_edges;
    if (root_edge) ++root_edges.tried;
    if (extensionCrossesPrefix(prefix, from, to)) {
      prefix_rejected_edge = true;
      if (root_edge) ++root_edges.prefix;
      return std::nullopt;
    }
    if (layer_.pending(dependency(from, to))) {
      if (root_edge) ++root_edges.pending;
      return std::nullopt;
    }
    // What the robot has driven over stays traversable: only something now
    // standing in the way, or a keep-out zone, refuses such an edge.
    if (drivenEdgeClear(from, to) && zones_open({from.head<3>(), to.head<3>()})) {
      if (root_edge) ++root_edges.admitted;
      return (to.head<3>() - from.head<3>()).norm();
    }
    ExpandGraphReport edge_report;
    checking_root_edge = root_edge;
    if (!localGridEdgeTraversable(ctx, from, to, root_edge, &edge_report)) {
      bool named = false;
      for (int i = 1; i < 8; ++i) {
        profile.refused_edges[i] += edge_report.edge_status[i];
        named |= edge_report.edge_status[i] != 0;
      }
      if (!named) ++profile.refused_edges[0];
      if (root_edge) {
        bool attributed = false;
        for (int i = 1; i < 8; ++i) {
          root_edges.status[i] += edge_report.edge_status[i];
          attributed |= edge_report.edge_status[i] != 0;
        }
        if (!attributed) ++root_edges.other;
      }
      return std::nullopt;
    }
    if (root_edge) {
      // Every descendant shares this connector. Check its actual controller
      // samples, including the retained prefix, before choosing a predecessor.
      // Whole-path turns, arrival and terrain checks remain at publication:
      // their lookahead can change when a suffix is appended.
      auto departure = identity;
      departure.poses = {from};
      departure.reverse = {false};
      appendDrivingSegment(departure, to);
      if (!prefix.poses.empty()) departure = splicePath(prefix, departure);
      if (!footprintsOffRefusedTerrain(departure)) {
        ++root_edges.refused_terrain;
        return std::nullopt;
      }
      const auto pts = points(departure);
      std::size_t hanging_end = 0;
      if (hangingRoot(departure.poses.front())) {
        hanging_end = hangingDepartureEnd(pts, ground, standing_->radius);
        if (hanging_end == 0) {
          ++root_edges.hanging_departure;
          return std::nullopt;
        }
      }
      // Match final certification, which checks the sampled path directly
      // and has no additional projected-curve admission callback.
      ExpandContext segment_ctx = ctx;
      segment_ctx.projected_edge_admissible = {};
      for (std::size_t i = 1; i < departure.poses.size(); ++i) {
        planningCheckpoint();
        if (layer_.pending(dependency(departure.poses[i - 1], departure.poses[i]))) {
          ++root_edges.pending;
          return std::nullopt;
        }
        if (!groundShortcutSegmentAdmissible(
                segment_ctx, pts[i - 1], pts[i], true, i <= hanging_end,
                i == 1 && hanging_end > 0 ? &pts.front() : nullptr,
                i <= hanging_end ? &*standing_ : nullptr,
                ctx.root_is_robot && ctx.standing_body &&
                        (departure.poses[i - 1].head<2>() -
                         current_robot_pose_->head<2>()).norm() <= 0.15
                    ? &*ctx.standing_body
                    : nullptr)) {
          ++root_edges.departure_segment;
          return std::nullopt;
        }
      }
      ++root_edges.admitted;
    }
    if (planning_.path_clearance_margin > 0 &&
        !root_gentle_departure(from, to, root_edge)) {
      return ground.clearanceCost(from.head<3>(), to.head<3>(), ctx.robot_box_size, 1);
    }
    return (to.head<3>() - from.head<3>()).norm();
  };
  const auto search_started = Clock::now();
  last_full_search_time_ = search_started;
  last_search_target_ = target;
  const double geometry_before = profile.lattice_ms;
  const auto lattice = GroundGridSearch(layer_, planning_.max_ground_height)
      .search(search_window, root, goal, checked_edge, options);
  profile.dijkstra_ms += std::max(0.0,
      std::chrono::duration<double, std::milli>(Clock::now() - search_started).count()
      - (profile.lattice_ms - geometry_before));
  search_complete = !lattice.hit_limit;
  profile.lattice_vertices += lattice.settled_count;
  profile.lattice_edges += lattice.admitted_edges;
  if (in.profile_grid) profile.grid_work.budget_exhausted = lattice.hit_limit;
  GraphManager turn_context;
  PathTurnCheck turns(turn_context, robot_, room);
  struct Candidate {
    int id;
    double gap, cost;
    // Roaming: nothing fresh there, only another robot's trail to follow.
    bool following = false;
  };
  std::vector<Candidate> candidates;
  // Exploration gain of standing at `p`: of 16 rays over the ground grid, the
  // ones that run off observed ground into unknown (or out of the window)
  // before a refused column. Unknown within kTrailSeenM of a trail is not new: a
  // ray passes through it, so holes and shadows where robots have been do
  // not hide what lies beyond. A ray that only ever met unknown along
  // another robot's trail counts kOthersGain: worth following, less than a
  // way nobody has taken.
  // Known gap: a 2D count on the ground grid, not OmniPlanner's 3D voxel
  // rays; upgrade if overhead structure hides or fakes gain.
  // kTrailSeenM: a robot's lidar has covered the ground this near its trail; a
  // room is then done once robots have crossed it, corners included.
  // kMinGain: a few rays are niches, shadows, or leaks through a wall's
  // unmapped gaps beside ground already driven; chasing two or three kept a
  // robot shuttling along a done corridor for 13 minutes, never handing over
  // to a global target. A way on, seen from near it, spans more.
  constexpr double kGainRangeM = 8.0, kOthersGain = 0.3, kMinGain = 4.0;
  // Compact rolling windows (e.g. 9 x 9 m on hardware, half-width 4.5 m) lie
  // wholly inside kTrailSeenM (6.0 m) around the robot's own pose, blinding
  // roam gain to nearby doorways and unknown floor edges. Scale trail
  // suppression and the ray floor to the window when half-width < kTrailSeenM + 1;
  // full 16 x 16 m windows keep kTrailSeenM and kMinGain unchanged.
  const double half_window = 0.5 * window.sizes().head<2>().minCoeff();
  const bool compact_window = half_window < kTrailSeenM + 1.0;
  const double trail_seen_m =
      compact_window ? std::clamp(0.5 * half_window, 1.5, kTrailSeenM)
                     : kTrailSeenM;
  const double min_gain = compact_window ? 2.0 : kMinGain;
  // `fresh`, if given, counts the rays to ground nobody has been near.
  const auto gain = [&](const Eigen::Vector3d& p, double* fresh = nullptr) {
    double rays = 0;
    const double step = map_.getResolution();
    for (int k = 0; k < 16; ++k) {
      const Eigen::Vector2d direction(std::cos(k * M_PI / 8), std::sin(k * M_PI / 8));
      bool followed = false, open = true;
      std::optional<Eigen::Vector2d> edge = p.head<2>();  // admitted ground just behind
      for (double r = step; r <= kGainRangeM; r += step) {
        const Eigen::Vector2d at = p.head<2>() + r * direction;
        const GroundVerdict verdict = layer_.verdict(at);
        if (verdict == GroundVerdict::kAdmitted) {
          edge = at;
          continue;
        }
        const auto last_ground = edge;
        edge.reset();
        open = false;
        if (verdict != GroundVerdict::kUnknown && verdict != GroundVerdict::kPending) break;
        // A wall has no ground verdict either, but the lidar saw it: unknown
        // ground with something occupied at body height ends the ray.
        if (map_.getBoxStatus(Eigen::Vector3d(at.x(), at.y(), p.z()),
                              Eigen::Vector3d(step, step, robot_.size.z()), false) ==
            VoxelStatus::kOccupied) break;
        // Nor is a drop unexplored ground: where the ground ends, seen through
        // with no floor within a step of it. A pit's lip drew robots to it,
        // and over it (2026-10-21 trials).
        const auto floor = last_ground ? layer_.observedGroundHeight(*last_ground) : std::nullopt;
        if (floor && map_.getBoxStatus(Eigen::Vector3d(at.x(), at.y(), *floor - 0.1),
                                       Eigen::Vector3d(step, step, 0.4), true) ==
                         VoxelStatus::kFree) break;
        const auto near = [&](const Eigen::Vector3d& seen) {
          return (seen.head<2>() - at).norm() < trail_seen_m;
        };
        open = true;
        if (std::any_of(in.visited.begin(), in.visited.end(), near)) continue;
        if (std::any_of(in.visited_by_others.begin(), in.visited_by_others.end(), near)) {
          followed = true;
          continue;
        }
        rays += 1.0;
        if (fresh) *fresh += 1.0;
        followed = false;
        break;
      }
      if (open && followed) rays += kOthersGain;
    }
    return rays;
  };
  const double root_gap = roam ? 0 : (root.head<2>() - aim->head<2>()).norm();
  // The blind standing root is a virtual graph attachment, not an observed
  // grid destination. Reach certified support even if that first departure
  // must move away from a target in that same blind disk. Observed or distant
  // targets, and supported roots, still require progress.
  const bool blind_target_departure = !roam &&
      hanging_root && !groundObserved(ground, root.head<3>()) &&
      standing_->covers(aim->head<2>()) && !groundObserved(ground, *aim);
  for (int id = 1; id < static_cast<int>(lattice.nodes.size()); ++id) {
    planningCheckpoint();
    const auto& node = lattice.nodes[id];
    if (!node.settled || node.parent < 0 || !std::isfinite(node.distance) ||
        !interior(window, node.state.head<3>())) continue;
    if (roam) {
      // Best first: gain, discounted by the drive there and by turning away
      // from the direction of travel (OmniPlanner's path length and
      // direction penalties). A point more than 120 degrees off that
      // direction is taken only when nothing onward has gain (its veto on
      // sudden reversals), so the robot does not shuttle up and down a
      // tunnel between two equal gains.
      // A peer's trail lowers the gain but does not remove it.
      double fresh = 0;
      const double seen = gain(node.state.head<3>(), &fresh);
      if (!(fresh >= min_gain || (fresh == 0 && seen > 0))) continue;
      const Eigen::Vector2d to = node.state.head<2>() - root.head<2>();
      // A goal within a body length gains nothing over standing still; one
      // at the root itself was reached by an out-and-back path that MPPI
      // would not drive (2026-10-21 trials).
      if (to.norm() < robot_.size.x()) continue;
      const double along = travel_.norm() < 1e-6
          ? 1.0 : to.normalized().dot(travel_.normalized());
      const double reversal = along < -0.5 ? 1e6 : 0.0;
      candidates.push_back({id, reversal - seen * std::exp(-0.05 * node.distance -
                                                             0.5 * (1 - along)),
                            node.distance, fresh == 0});
      continue;
    }
    const double gap = (node.state.head<2>() - aim->head<2>()).norm();
    // Once the nearest reachable point is reached, wait for new guidance.
    if (gap + 1e-6 >= root_gap && !blind_target_departure) continue;
    if (blind_target_departure && !groundObserved(ground, node.state.head<3>())) continue;
    candidates.push_back({id, gap, node.distance});
  }
  std::sort(candidates.begin(), candidates.end(), [](const auto& a, const auto& b) {
    return std::tie(a.gap, a.cost, a.id) < std::tie(b.gap, b.cost, b.id);
  });
  result.candidate_count = candidates.size();
  CandidateRefusals refusals;
  // Whether a candidate refused for its turn is somewhere to go behind the
  // robot, which backing out is for (below): its route sets off behind the
  // robot, to a point more than a body length off (nearer gains nothing
  // over standing still: a cell a few cm nearer the goal, reached by a step
  // back and one forward, is no reason to back out).
  bool turn_round_refused = false;
  std::optional<double> first_turn_refused_yaw;
  // Candidates refused at their certificate for refused terrain under
  // their footprint, and for anything else but their turn.
  std::size_t refused_for_terrain = 0, refused_otherwise = 0;
  const Eigen::Vector2d facing(std::cos(root[3]), std::sin(root[3]));
  const auto sets_off_behind = [&](const std::vector<StateVec>& route) {
    return route.size() >= 2 &&
           (route[1].head<2>() - route[0].head<2>()).dot(facing) < 0 &&
           (route.back().head<2>() - route[0].head<2>()).norm() >= robot_.size.x();
  };
  // The published path through `states` (the root first), resampled for the
  // controller and spliced to the retained prefix; nothing when clipping it
  // to kMaxPathM would cut into the prefix. A leap's samples (`leaps[i]`:
  // the segment into states[i]) stand at driving height over the ground
  // under them, as its check projected it: a straight line between a floor
  // pose and a deck pose cuts under a ramp's crest.
  const auto build = [&](const std::vector<StateVec>& states,
                         const std::vector<bool>& leaps) -> std::optional<LocalPathPlan> {
    auto path = identity;
    path.poses = {root};
    path.reverse = {false};
    for (size_t i = 1; i < states.size(); ++i) {
      const size_t from = path.poses.size();
      appendDrivingSegment(path, states[i]);
      if (!leaps[i]) continue;
      for (size_t k = from; k + 1 < path.poses.size(); ++k) {
        Eigen::Vector3d probe = path.poses[k].head<3>();
        VoxelStatus status = VoxelStatus::kUnknown;
        const double below = ground.projectSample(probe, status);
        if (status == VoxelStatus::kOccupied)
          path.poses[k].z() -= below - planning_.max_ground_height;
      }
    }
    if (!prefix.poses.empty()) path = splicePath(prefix, path);
    if (pathLength(path) > kMaxPathM) {
      // Clip only the newly generated tail, never the exact retained prefix.
      double along = 0;
      size_t keep = 1;
      for (; keep < path.poses.size(); ++keep) {
        along += (path.poses[keep] - path.poses[keep - 1]).head<3>().norm();
        if (along > kMaxPathM) break;
      }
      if (keep < path.prefix_length) return std::nullopt;
      path.poses.resize(keep);
      path.reverse.resize(keep);
    }
    path.reaches_goal =
        target && (path.poses.back().head<3>() - *target).norm() <=
                      in.goal_tolerance_m + 1e-9;
    return path;
  };
  // The lattice route straightened: from each vertex, the farthest later one
  // a straight leap reaches, the leap passing the lattice's own edge check
  // (as checked_edge: the retained prefix, pending map, driven ground, the
  // body swept along it over the ground, steps, refused terrain and zones)
  // and keeping the clearance of the edges it replaces, the route as sent
  // passing the turn check. Eight neighbours on 0.4 m cells step in 45
  // degree headings, and the clearance cost weaves them: the published
  // paths turned 0.53-0.84 rad/m where their routes bend 0.10-0.33 (SubT
  // replays, 2026-11-20). A hanging root's departure stays the lattice's
  // edge. Straightening stops 30 ms after the first candidate, and 50 ms
  // before the cycle's deadline: a search whose candidates are refused one
  // after another (70 of them on a ramp) still gets to them all, and
  // certification gets its time. Returns the indices of the route's
  // vertices kept.
  // Compute a per-admitted-candidate straightening budget (25 ms, capped 50 ms
  // before the cycle deadline) so refused candidates on a ramp do not starve
  // straightening of the first admitted candidate and leave raw 45-deg lattice
  // elbows.
  Clock::time_point leap_deadline =
      std::min(deadline - std::chrono::milliseconds(50),
               budgetDeadline(std::chrono::milliseconds(30)));
  const auto straighten = [&](const std::vector<Eigen::Vector3d>& points) {
    std::vector<std::size_t> kept;
    const std::size_t head = hanging_root ? 1 : 0;
    if (points.size() < head + 3) {
      for (std::size_t i = 0; i < points.size(); ++i) kept.push_back(i);
      return kept;
    }
    // As appendDrivingSegment samples it.
    const auto sent = [&](const PathType& corners) {
      std::vector<Eigen::Vector3d> out(points.begin(), points.begin() + head);
      for (const auto& c : corners) {
        if (!out.empty()) {
          const Eigen::Vector3d a = out.back();
          const int steps = std::max(1, static_cast<int>(std::ceil((c - a).norm() / 0.25)));
          for (int k = 1; k < steps; ++k) out.push_back(a + (c - a) * (double(k) / steps));
        }
        out.push_back(c);
      }
      return out;
    };
    const SegmentFreeFn leap_free = [&](const Eigen::Vector3d& a, const Eigen::Vector3d& b) {
      if (Clock::now() >= leap_deadline) return false;
      ++profile.certification_leaps;
      StateVec from, to;
      from << a, root[3];
      to << b, root[3];
      if (extensionCrossesPrefix(prefix, from, to)) return false;
      if (layer_.pending(dependency(from, to))) return false;
      if (drivenEdgeClear(from, to) && zones_open({a, b})) return true;
      checking_root_edge = (a == root.head<3>());
      return localGridEdgeTraversable(ctx, from, to, checking_root_edge);
    };
    const PathOkFn path_ok = [&](const PathType& trial) {
      return turns.admissible(sent(trial), root[3]);
    };
    SegmentClearanceFn clearance;
    if (planning_.path_clearance_margin > 0)
      clearance = [&](const Eigen::Vector3d& a, const Eigen::Vector3d& b) {
        return ground.segmentClearance(a, b, ctx.robot_box_size);
      };
    const auto corners = shortcutPathKeepingClearance(
        PathType(points.begin() + head, points.end()), leap_free, path_ok, clearance);
    if (head) kept.push_back(0);
    std::size_t j = head;
    for (const auto& c : corners) {
      while (j < points.size() && points[j] != c) ++j;
      kept.push_back(j);
    }
    return kept;
  };
  // Track certified-length-exempt short forward candidates when stopped so a
  // robot in a tight doorway or incomplete fine search does not discard valid
  // 0.45-1.15 m progress and stall for 10 s when no >= commit path exists.
  const double min_stopped_step = std::max(0.45, in.braking.margin_m + 0.15);
  struct ShortCandidate {
    int id;
    double gap;
    double length;
  };
  std::vector<ShortCandidate> short_candidates;
  for (const auto& candidate : candidates) {
    planningCheckpoint();
    const auto route = lattice.route(candidate.id);
    std::vector<Eigen::Vector3d> route_points;
    for (const auto& state : route) route_points.push_back(state.head<3>());
    // Geometric Dijkstra does not decide whether heading-dependent turns
    // are safe. Retain the same map-based turn and final path certificates.
    // A route is driven forwards: its first turn is the turn on the spot
    // from the robot's heading (see certify).
    if (route.size() < 2 || !turns.admissible(route_points, root[3])) {
      ++refusals.unrouted;
      turn_round_refused |= sets_off_behind(route);
      if (!first_turn_refused_yaw && route.size() >= 2 && prefix.poses.empty()) {
        const auto rt = pathTurns(route_points, root[3], turns.window());
        if (!rt.empty() && rt[0] > kSharpTurnRad + 1e-9) {
          const Eigen::Vector2d dep = (route[1] - route[0]).head<2>();
          if (dep.norm() > 1e-6)
            first_turn_refused_yaw = std::atan2(dep.y(), dep.x());
        }
      }
      continue;
    }
    auto lattice_path = build(route, std::vector<bool>(route.size(), false));
    if (!lattice_path) continue;
    const double lp_len = pathLength(*lattice_path);
    if (!lattice_path->reaches_goal && lp_len + 1e-9 < commit) {
      ++refusals.too_short;
      if (!roam && prefix.poses.empty() &&
          std::abs(in.speed_mps) < kStoppedSpeedMps &&
          lp_len + 1e-9 >= min_stopped_step &&
          candidate.gap <= root_gap - 0.15) {
        short_candidates.push_back({candidate.id, candidate.gap, lp_len});
      }
      continue;
    }
    // A route is straightened once its lattice path is certified: refused
    // candidates cost no leaps. Refresh leap_deadline on the first admitted
    // candidate so earlier ramp refusals don't force raw lattice elbows.
    const bool lattice_admitted = admissible(*lattice_path);
    std::optional<LocalPathPlan> straight;
    if (lattice_admitted) {
      leap_deadline = std::min(
          deadline - std::chrono::milliseconds(50),
          Clock::now() + std::chrono::milliseconds(25));
    }
    if (lattice_admitted && Clock::now() < leap_deadline) {
      PhaseTimer timer{profile.certification_ms};
      const auto kept = straighten(route_points);
      if (kept.size() < route.size()) {
        std::vector<StateVec> states;
        std::vector<bool> leaps;
        for (std::size_t i = 0; i < kept.size(); ++i) {
          states.push_back(route[kept[i]]);
          leaps.push_back(i > 0 && kept[i] > kept[i - 1] + 1);
        }
        straight = build(states, leaps);
        if (straight && !straight->reaches_goal && pathLength(*straight) + 1e-9 < commit)
          straight.reset();
      }
    }
    // The straightened path, else the lattice's as it came; then ESDF-guided
    // 2.5D curvature smoothing verified by full certification.
    const bool straight_admitted = straight && admissible(*straight);
    if (straight_admitted || lattice_admitted) {
      LocalPathPlan chosen =
          straight_admitted ? std::move(*straight) : std::move(*lattice_path);
      const std::size_t tail_start =
          prefix.poses.empty() ? 0 : prefix.poses.size() - 1;
      if (chosen.poses.size() > tail_start + 2 &&
          Clock::now() + std::chrono::milliseconds(15) < deadline) {
        std::vector<Eigen::Vector3d> tail_pts;
        tail_pts.reserve(chosen.poses.size() - tail_start);
        for (std::size_t i = tail_start; i < chosen.poses.size(); ++i)
          tail_pts.push_back(chosen.poses[i].head<3>());
        const double desired_clearance =
            0.5 * robot_.getPlanningSize().y() + 0.45;
        const double wall_hug_thresh =
            0.5 * robot_.getPlanningSize().y() + 0.25;
        double tail_len = 0.0;
        for (std::size_t i = 1; i < tail_pts.size(); ++i)
          tail_len += (tail_pts[i] - tail_pts[i - 1]).head<2>().norm();
        bool near_obstacle = false;
        for (std::size_t i = 1; i + 1 < tail_pts.size(); ++i) {
          if (const auto dg = layer_.distanceAndGradient(tail_pts[i].head<2>())) {
            if (std::isfinite(dg->distance) && dg->distance < wall_hug_thresh) {
              near_obstacle = true;
              break;
            }
          }
        }
        // Extract stable incoming tangent from the immutable prefix so splice
        // elbows (where tail itself is straight but turns sharply off prefix)
        // are always detected and C^2-smoothed across the junction.
        std::optional<Eigen::Vector2d> prefix_tin;
        if (prefix.poses.size() >= 2) {
          Eigen::Vector2d tin = Eigen::Vector2d::Zero();
          for (std::size_t k = prefix.poses.size() - 1; k > 0; --k) {
            const Eigen::Vector2d d =
                (prefix.poses.back() - prefix.poses[k - 1]).head<2>();
            if (d.norm() >= 0.20) {
              tin = d.normalized();
              break;
            }
          }
          if (tin.norm() < 0.5) {
            const Eigen::Vector2d d =
                (prefix.poses.back() - prefix.poses[prefix.poses.size() - 2]).head<2>();
            if (d.norm() > 1e-6) tin = d.normalized();
          }
          if (tin.norm() > 0.5) prefix_tin = tin;
        }
        const auto junctionTurn = [&](const std::vector<Eigen::Vector3d>& pts) {
          if (!prefix_tin || pts.size() < 2) return 0.0;
          const Eigen::Vector2d tout = (pts[1] - pts[0]).head<2>();
          const double d = tout.norm();
          if (!(d > 1e-9)) return 0.0;
          return std::acos(std::clamp(prefix_tin->dot(tout / d), -1.0, 1.0));
        };
        const double base_junction_turn = junctionTurn(tail_pts);
        const double spacing_m = 0.25;
        const bool couple_prefix =
            prefix_tin.has_value() && !(hanging_root && standing_);
        const auto withPrefixCtx = [&](const std::vector<Eigen::Vector3d>& pts) {
          std::vector<Eigen::Vector3d> out;
          if (couple_prefix && !pts.empty()) {
            out.reserve(pts.size() + 1);
            out.emplace_back(pts[0].x() - spacing_m * prefix_tin->x(),
                             pts[0].y() - spacing_m * prefix_tin->y(),
                             pts[0].z());
          } else {
            out.reserve(pts.size());
          }
          out.insert(out.end(), pts.begin(), pts.end());
          return out;
        };
        const auto base_combined = withPrefixCtx(tail_pts);
        const std::size_t ctx_offset = couple_prefix ? 1 : 0;
        const std::size_t base_lock_count = 1 + ctx_offset;
        const auto resampled =
            resamplePolyline(base_combined, spacing_m, base_lock_count);
        const double base_curv = maxPathCurvature(resampled, 0.5, true);
        const bool curved = base_curv > 0.08 || base_junction_turn > 0.14;
        if (tail_len >= 1.5 && (curved || near_obstacle)) {
          SmoothPathOptions sopt;
          sopt.sample_spacing_m = spacing_m;
          sopt.desired_clearance_m = desired_clearance;
          sopt.w_smooth = 0.65;
          sopt.w_obstacle = 0.25;
          sopt.w_anchor = 0.05;
          sopt.max_displacement_m = couple_prefix ? 0.65 : 0.45;
          sopt.splice_blend_m = 2.2;
          sopt.step_size = 0.12;
          sopt.max_step_m = 0.06;
          sopt.iterations = 45;
          sopt.lock_end = true;
          sopt.planar = true;
          sopt.lock_start_count = base_lock_count;
          if (!couple_prefix && hanging_root && standing_) {
            while (sopt.lock_start_count < tail_pts.size() &&
                   (tail_pts[sopt.lock_start_count] - chosen.poses.front().head<3>())
                           .norm() <= standing_->radius + 1e-6) {
              ++sopt.lock_start_count;
            }
          }
          const EsdfQueryFn ground_esdf = [this](const Eigen::Vector3d& p) {
            return layer_.distanceAndGradient(p.head<2>());
          };
          const TerrainProjectFn ground_z =
              [&](const Eigen::Vector2d& xy) -> std::optional<double> {
            const auto floor = layer_.observedGroundHeight(xy);
            if (!floor) return std::nullopt;
            return *floor + planning_.max_ground_height;
          };
          const auto buildSmoothed =
              [&](const std::vector<Eigen::Vector3d>& smoothed_full)
                  -> std::optional<LocalPathPlan> {
            if (smoothed_full.size() <= ctx_offset + 1) return std::nullopt;
            std::vector<Eigen::Vector3d> smoothed_tail(
                smoothed_full.begin() + ctx_offset, smoothed_full.end());
            // Reject smoothing that introduces a sharper splice kink or
            // worsens combined curvature (measured on identically resampled
            // polylines WITH prefix context).
            if (junctionTurn(smoothed_tail) > base_junction_turn + 0.08)
              return std::nullopt;
            if (!near_obstacle &&
                maxPathCurvature(smoothed_full, 0.5, true) > base_curv + 0.05)
              return std::nullopt;
            auto tail = identity;
            tail.poses.reserve(smoothed_tail.size());
            tail.poses.push_back(root);
            for (std::size_t i = 1; i < smoothed_tail.size(); ++i) {
              StateVec pose;
              const Eigen::Vector2d step =
                  (smoothed_tail[i] - smoothed_tail[i - 1]).head<2>();
              const double yaw = step.norm() > 1e-6
                                     ? std::atan2(step.y(), step.x())
                                     : tail.poses.back()[3];
              pose << smoothed_tail[i], yaw;
              if (!prefix.poses.empty() &&
                  extensionCrossesPrefix(prefix, tail.poses.back(), pose))
                return std::nullopt;
              tail.poses.push_back(pose);
            }
            tail.reverse.assign(tail.poses.size(), false);
            if (!prefix.poses.empty()) tail = splicePath(prefix, tail);
            if (pathLength(tail) > kMaxPathM) return std::nullopt;
            tail.reaches_goal =
                target && (tail.poses.back().head<3>() - *target).norm() <=
                              in.goal_tolerance_m + 1e-9;
            if (!tail.reaches_goal && pathLength(tail) + 1e-9 < commit)
              return std::nullopt;
            return tail;
          };
          const auto resampled_blend =
              (sopt.lock_start_count == base_lock_count)
                  ? resampled
                  : resamplePolyline(base_combined, sopt.sample_spacing_m,
                                     sopt.lock_start_count);
          const auto smoothed_pts =
              smoothPath(base_combined, sopt, ground_esdf, ground_z);
          bool adopted = false;
          static constexpr double kBlends[4] = {1.0, 0.70, 0.40, 0.20};
          for (const double alpha : kBlends) {
            if (adopted) break;
            if (alpha < 0.99 && smoothed_pts.size() != resampled_blend.size()) break;
            std::vector<Eigen::Vector3d> cand_pts;
            if (alpha >= 0.99) {
              cand_pts = smoothed_pts;
            } else {
              cand_pts.resize(smoothed_pts.size());
              bool blend_ok = true;
              for (std::size_t i = 0; i < smoothed_pts.size(); ++i) {
                if (i < sopt.lock_start_count || i + 1 == smoothed_pts.size()) {
                  cand_pts[i] = resampled_blend[i];
                  continue;
                }
                cand_pts[i] = alpha * smoothed_pts[i] + (1.0 - alpha) * resampled_blend[i];
                if (const auto z = ground_z(cand_pts[i].head<2>()))
                  cand_pts[i].z() = *z;
                else {
                  blend_ok = false;
                  break;
                }
              }
              if (!blend_ok) continue;
            }
            if (auto candidate_smooth = buildSmoothed(cand_pts)) {
              if (admissible(*candidate_smooth)) {
                chosen = std::move(*candidate_smooth);
                adopted = true;
              }
            }
          }
        }
      }
      emit(std::move(chosen));
      result.refusals = refusals;
      if (roam) {
        const auto& node = lattice.nodes[candidate.id];
        result.explore_choice = {gain(node.state.head<3>()),
                                 node.state.x() - root.x(), node.state.y() - root.y(),
                                 double(candidates.size())};
        // Still driven, but told to the global planner as nothing fresh: a
        // frontier a robot left open comes before another robot's trail.
        if (candidate.following)
          result.reason = "following another robot's trail: no_gain";
      }
      return result;
    }
    ++refusals.uncertified;
    const std::string refusal = *certify_refusal_ ? certify_refusal_ : "admission";
    ++refusals.uncertified_by[refusal];
    turn_round_refused |= refusal == "turn" && sets_off_behind(route);
    if (refusal == "footprint_on_refused_terrain") {
      const auto& met = footprint_refusal_;
      ++refused_for_terrain;
      // Attribution only: within a body length of where the robot stands,
      // the turn it would start with included.
      if (met.along_m <= robot_.size.x()) ++refusals.terrain_here;
      const auto same = std::find_if(refusals.terrain.begin(), refusals.terrain.end(),
          [&](const CandidateRefusals::Terrain& t) {
            return t.column.centre == met.column.centre && t.turning == met.turning;
          });
      if (same != refusals.terrain.end()) {
        ++same->count;
      } else if (refusals.terrain.size() < CandidateRefusals::kTerrainColumns) {
        refusals.terrain.push_back(met);
        auto& added = refusals.terrain.back();
        added.count = 1;
        const Eigen::Vector2d d = met.column.centre - in.pose.head<2>();
        const Eigen::Vector2d ahead(std::cos(in.pose[3]), std::sin(in.pose[3]));
        added.offset = Eigen::Vector2d(d.dot(ahead), ahead.x() * d.y() - ahead.y() * d.x());
        if (met.column.ground_z)
          added.rise = *met.column.ground_z - (in.pose.z() - planning_.max_ground_height);
      }
    } else if (refusal != "turn") {
      ++refused_otherwise;
    }
  }
  result.refusals = refusals;
  // Somewhere to go, and refused terrain under its footprint on every way
  // there: standing where it is finds the same every cycle, as at SubT's
  // ramp (173 s, 16 degrees down, about 70 candidates a cycle) and among
  // its rocks (182 s, about 95), 2026-11-14. The driver has it backed out
  // the way it came, as where it did not move as commanded.
  result.stands_on_refused_terrain =
      prefix.poses.empty() && std::abs(in.speed_mps) < kStoppedSpeedMps &&
      !lattice.hit_limit && layer_.pendingCount() == 0 &&
      refused_for_terrain > 0 && refused_otherwise == 0;
  // Not one edge out of where the robot stands was admitted.
  bool boxed_in = prefix.poses.empty() && lattice.admitted_edges == 0;
  // When stopped without full 360-degree room to turn, try a certified
  // chassis-centered swept turn toward the refused route departure (or aim)
  // before spending remaining cycle budget on a fine-grid retry.
  if (!roam && aim && !blocked_here && !result.stands_on_refused_terrain &&
      prefix.poses.empty() && std::abs(in.speed_mps) < kStoppedSpeedMps &&
      !room(in.pose) && Clock::now() < deadline) {
    const double target_yaw =
        std::atan2(aim->y() - in.pose.y(), aim->x() - in.pose.x());
    if (first_turn_refused_yaw &&
        try_turn_on_spot(*first_turn_refused_yaw, 0.30, /*require_probe=*/true,
                         /*allow_fallback=*/false, "published:swept_route")) {
      return result;
    }
    if (try_turn_on_spot(target_yaw, 0.30, /*require_probe=*/true,
                         /*allow_fallback=*/false, "published:swept_corner")) {
      return result;
    }
  }
  // Stopped with no way on, once more at a finer lattice near the robot:
  // 0.4 m cells missed a SubT tube bend's lane, 0.1 to 0.2 m wide, that 0.2 m
  // cells follow (2026-10-26). Floor at 0.20 m even on 0.10 m voxel maps so
  // the fine retry does not spend its entire 90 ms budget on 500+ root cells.
  const double fine_res = std::max(0.20, map_.getResolution());
  if (!roam && !prefix_rejected_edge && in.grid_resolution_m > fine_res + 1e-9 &&
      std::abs(in.speed_mps) < kStoppedSpeedMps && !lattice.hit_limit &&
      layer_.pendingCount() == 0 &&
      Clock::now() + std::chrono::milliseconds(60) < deadline) {
    auto fine = in;
    fine.grid_resolution_m = fine_res;
    auto retry = search(fine, deadline, profile);
    if (retry.path) return retry;
    boxed_in = boxed_in && retry.blocked_cause == "boxed_in";
    if (!retry.checks_complete) search_complete = false;
  }
  // When stopped without full turning room (tight doorway/corner) or when the
  // bounded lattice hit its time cap before reaching `commit`, accept the best
  // certified shorter forward lattice route (>= min_stopped_step) instead of
  // discarding it as too_short and stalling. Preserves open-space look-around
  // behavior when search_complete && room(in.pose). Note: do not gate on
  // refusals.terrain_here or stands_on_refused_terrain, because long U-turn
  // candidates that swept a side wall while turning set those flags even when
  // a straight short step ahead is completely clear; admissible() certifies
  // every short candidate's terrain and swept footprint directly.
  const bool allow_short_stopped_step = !search_complete || !room(in.pose);
  if (allow_short_stopped_step && !short_candidates.empty() && !blocked_here &&
      !roam && prefix.poses.empty() &&
      std::abs(in.speed_mps) < kStoppedSpeedMps && Clock::now() < deadline) {
    std::sort(short_candidates.begin(), short_candidates.end(),
              [](const ShortCandidate& a, const ShortCandidate& b) {
                return std::tie(a.gap, b.length, a.id) <
                       std::tie(b.gap, a.length, b.id);
              });
    const std::size_t max_short_tries =
        std::min<std::size_t>(short_candidates.size(), 6);
    for (std::size_t si = 0; si < max_short_tries && Clock::now() < deadline;
         ++si) {
      planningCheckpoint();
      const auto route = lattice.route(short_candidates[si].id);
      if (route.size() < 2) continue;
      auto short_path = build(route, std::vector<bool>(route.size(), false));
      if (!short_path || pathLength(*short_path) + 1e-9 < min_stopped_step)
        continue;
      if (admissible(*short_path)) {
        result.stands_on_refused_terrain = false;
        emit(std::move(*short_path));
        result.refusals = refusals;
        result.reason = "certified short forward step";
        return result;
      }
    }
  }
  // Only where the robot cannot turn, and only to reach somewhere behind
  // it: a candidate that sets off behind it, refused for the turn it has no
  // room to make. Backing out wherever no forward path was certified
  // shuttled in and out of a SubT pocket for the rest of every run
  // (2026-11-14); backing out with no such candidate, the robot saw its
  // goal or the same gain again from the refuge and drove back in, 35 laps
  // in 172 s short of a point it could not reach (2026-11-14). With nowhere
  // to go it stands and reports why.
  // A robot with room to turn but no certified turn (its nose over a drop)
  // stands on refused terrain (above): the driver has it backed out.
  if (!blocked_here && !result.stands_on_refused_terrain && refusals.terrain_here == 0 && !roam &&
      prefix.poses.empty() && aim &&
      std::abs(in.speed_mps) < kStoppedSpeedMps) {
    const double cur_dist = (in.pose.head<2>() - aim->head<2>()).norm();
    const double goal_yaw =
        std::atan2(aim->y() - in.pose.y(), aim->x() - in.pose.x());
    const double min_step =
        allow_short_stopped_step ? min_stopped_step : std::max(0.40, commit);
    if (cur_dist > in.goal_tolerance_m + 0.35 &&
        std::abs(std::remainder(goal_yaw - in.pose[3], 2 * M_PI)) <= 1.31) {
      const double headings[8] = {
          goal_yaw, in.pose[3],
          in.pose[3] + 0.12, in.pose[3] - 0.12,
          in.pose[3] + 0.28, in.pose[3] - 0.28,
          in.pose[3] + 0.45, in.pose[3] - 0.45};
      const double max_step = hanging_root
                                  ? std::max(1.5, standing_->radius + 0.50)
                                  : std::max(1.5, commit);
      const double long_len = std::min(max_step, std::max(min_step, cur_dist));
      const double lengths[3] = {
          long_len, std::min(0.80, long_len), std::min(min_step, long_len)};
      int angled_tried = 0;
      std::string last_angled_refusal;
      double prev_len = -1.0;
      for (const double step_len : lengths) {
        if (step_len + 1e-9 < min_step) continue;
        if (prev_len > 0.0 && std::abs(step_len - prev_len) < 1e-3) continue;
        prev_len = step_len;
        for (const double h : headings) {
          const auto end = onLocalGround(
              in.pose.head<3>() +
              step_len * Eigen::Vector3d(std::cos(h), std::sin(h), 0.0));
          if (!end) continue;
          const double next_dist = (end->head<2>() - aim->head<2>()).norm();
          if (next_dist >= cur_dist - 0.15) continue;
          auto path = identity;
          path.poses = {in.pose};
          const int steps = std::max(1, static_cast<int>(std::ceil(step_len / 0.20)));
          for (int k = 1; k <= steps; ++k) {
            StateVec p = in.pose;
            p.head<3>() += (*end - in.pose.head<3>()) * (double(k) / steps);
            p[3] = h;
            path.poses.push_back(p);
          }
          path.reverse.assign(path.poses.size(), false);
          path.reaches_goal =
              target && (*end - *target).norm() <= in.goal_tolerance_m;
          ++angled_tried;
          if (publish(path)) {
            result.reason = "certified angled forward step";
            return result;
          }
          last_angled_refusal = *certify_refusal_ ? certify_refusal_ : "admission";
          if (last_angled_refusal == "footprint_on_refused_terrain") {
            const auto& met = footprint_refusal_;
            const char* v = met.column.verdict == GroundVerdict::kRefusedDrop ? "drop"
                : met.column.verdict == GroundVerdict::kRefusedOverhang ? "overhang"
                : "step_grade";
            char buf[160];
            std::snprintf(buf, sizeof(buf),
                          "footprint_on_refused_terrain(%s,along=%.2f,margin=%d,xy=%.2f,%.2f)",
                          v, met.along_m, met.column.margin ? 1 : 0,
                          met.column.centre.x(), met.column.centre.y());
            last_angled_refusal = buf;
          }
        }
      }
      if (angled_tried > 0) {
        result.angled_attempt =
            "tried=" + std::to_string(angled_tried) + " last=" + last_angled_refusal;
      }
    }
  }
  // When navigating toward a genuinely unobserved target (clicked outside the
  // known map) and no strict-descent path or dead-end escape exists, detour to
  // the closest local frontier biased toward the target instead of stalling.
  const bool target_unobserved =
      !roam && aim && in.target && !blocked_here && prefix.poses.empty() &&
      (!standing_ || !standing_->covers(in.target->head<2>())) &&
      (!window.contains(*in.target) ||
       (!groundObserved(ground, *in.target) &&
        (in.target->head<2>() - root.head<2>()).norm() > 3.0)) &&
      map_.getVoxelStatus(*in.target) != VoxelStatus::kOccupied;
  const bool turning_in_progress =
      !prefix.poses.empty() && turnOnSpot(prefix);
  bool pivot_blocked_for_reposition = false;
  if (!roam && aim) {
    if (blocked_here) {
      result.pivot_attempt = "skipped:blocked_here";
    } else if (result.stands_on_refused_terrain) {
      result.pivot_attempt = "skipped:refused_terrain";
    } else if (Clock::now() >= deadline) {
      result.pivot_attempt = "skipped:budget";
    } else if (turning_in_progress) {
      result.pivot_attempt = "skipped:turning";
    } else if (!(boxed_in || turn_round_refused ||
                 (prefix.poses.empty() && std::abs(in.speed_mps) < kStoppedSpeedMps))) {
      result.pivot_attempt = "skipped:moving";
    } else {
      const double target_yaw =
          std::atan2(aim->y() - in.pose.y(), aim->x() - in.pose.x());
      const double desired_yaw =
          first_turn_refused_yaw ? *first_turn_refused_yaw : target_yaw;
      const double min_yaw_diff = boxed_in ? 0.22 : 0.30;
      // Only allow a blind fallback turn (without forward clearance) when no
      // unobserved-target frontier detour is available, preventing spin loops
      // facing a wall that blocks an out-of-window target.
      const bool allow_fallback = !target_unobserved;
      if (try_turn_on_spot(desired_yaw, min_yaw_diff,
                           /*require_probe=*/!allow_fallback, allow_fallback,
                           "published:probe_clear", &pivot_blocked_for_reposition)) {
        return result;
      }
    }
  }
  const Eigen::Vector2d ahead_vec(std::cos(in.pose[3]), std::sin(in.pose[3]));
  const bool goal_ahead =
      aim && ahead_vec.dot(aim->head<2>() - in.pose.head<2>()) > 0.0;
  if (!blocked_here && !roam && boxed_in) {
    const bool can_reposition_reverse =
        pivot_blocked_for_reposition && planning_.departure_reverse_allowed &&
        aim && !straight_from_ &&
        std::abs(in.speed_mps) < kStoppedSpeedMps;
    result.straight_attempt = "refused";
    if (goal_ahead) {
      const double step_len = std::min(
          robot_.size.x(), std::max(0.35, (aim->head<2>() - in.pose.head<2>()).norm()));
      if (straight_step(false, step_len, "straight ahead out of tight spot"))
        return result;
      if (can_reposition_reverse &&
          straight_step(true, 0.35, "short reverse reposition for alignment"))
        return result;
    } else {
      if (can_reposition_reverse &&
          straight_step(true, 0.45, "short reverse reposition for alignment"))
        return result;
      if (planning_.departure_reverse_allowed && back_out()) return result;
      if (straight_step(true, robot_.size.x(), "straight back out of tight spot"))
        return result;
      if (straight_step(false, robot_.size.x(), "straight ahead out of tight spot"))
        return result;
    }
  } else if (!roam && planning_.departure_reverse_allowed &&
             !blocked_here && turn_round_refused && !room(in.pose) && back_out()) {
    return result;
  }
  if (target_unobserved) {
    std::vector<Candidate> frontier_candidates;
    for (int id = 1; id < static_cast<int>(lattice.nodes.size()); ++id) {
      planningCheckpoint();
      const auto& node = lattice.nodes[id];
      if (!node.settled || node.parent < 0 || !std::isfinite(node.distance) ||
          !interior(window, node.state.head<3>())) continue;
      if ((node.state.head<2>() - root.head<2>()).norm() < robot_.size.x()) continue;
      double fresh = 0.0;
      const double seen = gain(node.state.head<3>(), &fresh);
      if (!(fresh >= min_gain || (fresh == 0.0 && seen > 0.0))) continue;
      const double frontier_score =
          (node.state.head<2>() - in.target->head<2>()).norm() +
          0.5 * node.distance - 0.15 * seen;
      frontier_candidates.push_back({id, frontier_score, node.distance, fresh == 0.0});
    }
    std::sort(frontier_candidates.begin(), frontier_candidates.end(),
              [](const auto& a, const auto& b) {
                return std::tie(a.gap, a.cost, a.id) < std::tie(b.gap, b.cost, b.id);
              });
    for (const auto& candidate : frontier_candidates) {
      planningCheckpoint();
      const auto route = lattice.route(candidate.id);
      std::vector<Eigen::Vector3d> route_points;
      for (const auto& state : route) route_points.push_back(state.head<3>());
      if (route.size() < 2 || !turns.admissible(route_points, root[3])) continue;
      auto lattice_path = build(route, std::vector<bool>(route.size(), false));
      if (!lattice_path) continue;
      if (!lattice_path->reaches_goal && pathLength(*lattice_path) + 1e-9 < commit)
        continue;
      if (admissible(*lattice_path)) {
        emit(std::move(*lattice_path));
        result.refusals = refusals;
        result.reason = "goal-biased frontier detour toward unknown target";
        return result;
      }
    }
  }
  if (same && !in.executing_invalid && !prefix.poses.empty() &&
      !prefix.reverse.front() && !blocked_here) {
    const auto remaining = committedPrefix(
        *in.executing_path, in.progress_m, pathLength(*in.executing_path));
    const double rem_len = pathLength(remaining);
    const double pre_len = pathLength(prefix);
    const bool reaches =
        target && !remaining.poses.empty() &&
        (remaining.poses.back().head<3>() - *target).norm() <=
            in.goal_tolerance_m + 1e-9;
    const bool moving = std::abs(in.speed_mps) >= kStoppedSpeedMps;
    const bool progresses_to_aim =
        !aim || remaining.poses.empty() ||
        (moving
             ? (remaining.poses.back().head<2>() - aim->head<2>()).norm() <
                   (prefix.poses.back().head<2>() - aim->head<2>()).norm() + 0.10
             : (reaches ||
                (remaining.poses.back().head<2>() - aim->head<2>()).norm() + 0.10 <
                    (in.pose.head<2>() - aim->head<2>()).norm()));
    if (remaining.poses.size() > 1 && progresses_to_aim &&
        (reaches || rem_len > pre_len + 0.05)) {
      auto continuation = identity;
      continuation.kind = LocalPathKind::kExtend;
      continuation.poses = remaining.poses;
      continuation.reverse = remaining.reverse;
      continuation.prefix_length = prefix.poses.size();
      continuation.reaches_goal = reaches;
      if (publish(continuation)) {
        result.reason = "continued certified executing path";
        return result;
      }
    }
  }
  // The moving executor still owns its commitment. Once measured stopped,
  // one fresh-root BREAK may replace a prefix that prevented extension.
  // Reuse this cycle's absolute deadline and identity; no prefix on the
  // second search means this branch cannot retry again.
  if (prefix_rejected_edge && std::abs(in.speed_mps) < kStoppedSpeedMps &&
      !lattice.hit_limit && layer_.pendingCount() == 0 && Clock::now() < deadline) {
    auto stopped = in;
    stopped.executing_invalid = true;
    stopped.sequence_id = identity.sequence_id;
    return search(stopped, deadline, profile);
  }
  result.checks_complete = search_complete && !lattice.hit_limit && layer_.pendingCount() == 0;
  // Unknown support, synthetic standing starts and excluded aims are not
  // completed operational reach failures. Do not add any extra search.
  if (!result.checks_complete) {
  } else if (prefix_rejected_edge) {
    result.blocked_cause = "prefix";
  } else if (goal && (goal->head<2>() - root.head<2>()).norm() <= in.goal_tolerance_m) {
    result.blocked_cause = "at_goal";
  } else if (boxed_in) {
    // The robot's trouble, whatever it was looking for: called nothing left
    // to gain, a Bunker boxed in beside a wall passed for finished ground
    // and nothing else was tried (2026-11-14).
    result.blocked_cause = "boxed_in";
  } else if (roam) {
    result.blocked_cause = "no_gain";
  } else if (!goal) {
    result.blocked_cause = "no_goal";
  } else if (!layer_.observedGroundHeight(root.head<2>()).has_value()) {
    result.blocked_cause = "root_ground_unobserved";
  } else if (!in.no_go_zones.pathAdmissible({goal->head<3>()})) {
    result.blocked_cause = "goal_excluded";
  } else {
    // Failure to certify the current body is a temporary invalid start, not
    // evidence that this robot type failed to reach the cell's admitted aim.
    auto valid_start = identity;
    valid_start.poses = {root};
    valid_start.reverse = {false};
    result.terminal_failure = timed_certify(valid_start, in.no_go_zones);
    result.blocked_cause = result.terminal_failure ? "terminal" : "start_uncertified";
    // Stopped short of ground it has not seen, the robot turns to look at
    // the nearest such ground on the goal's side, in sight over admitted
    // ground: the lidar sees no floor within ~1.6 m, the camera from ~1 m
    // but only ahead (SubT start gate, 2026-10-23). Facing it already, it
    // has looked and stays blocked.
    if (result.terminal_failure && std::abs(in.speed_mps) < kStoppedSpeedMps) {
      const Eigen::Vector2d toward = goal->head<2>() - root.head<2>();
      const double step = map_.getResolution();
      double nearest = kLookRangeM;
      std::optional<double> facing;
      for (int k = 0; k < 64; ++k) {
        const Eigen::Vector2d direction(std::cos(k * M_PI / 32), std::sin(k * M_PI / 32));
        if (direction.dot(toward) <= 0) continue;
        for (double r = step; r < nearest; r += step) {
          const Eigen::Vector2d at = root.head<2>() + r * direction;
          const auto verdict = layer_.verdict(at);
          if (verdict == GroundVerdict::kAdmitted) continue;
          // A wall, as gain() reads one: unknown ground, occupied at body height.
          const bool wall =
              map_.getBoxStatus(Eigen::Vector3d(at.x(), at.y(), root.z()),
                                Eigen::Vector3d(step, step, robot_.size.z()),
                                false) == VoxelStatus::kOccupied;
          if (!wall && (verdict == GroundVerdict::kUnknown ||
                        verdict == GroundVerdict::kRefusedDrop)) {
            nearest = r;
            facing = k * M_PI / 32;
          }
          break;
        }
      }
      if (facing && std::abs(std::remainder(*facing - root[3], 2 * M_PI)) >
                        kLookToleranceRad) {
        auto look = identity;
        look.poses = {root, root};
        look.poses[1][3] = *facing;
        look.reverse = {false, false};
        if (publish(look)) return result;
      }
    }
  }
  result.status = LocalStatus::kBlocked;
  result.reason = result.checks_complete
                      ? "no certified local progress toward global target"
                      : "bounded search incomplete; not physical unreachability";
  return result;
}
}  // namespace mgg
