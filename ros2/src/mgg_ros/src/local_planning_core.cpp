#include "mgg_ros/local_planning_core.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "mgg_core/planning_budget.h"
#include "mgg_core/planning_cancellation.h"

namespace mgg {
namespace {

using Clock = std::chrono::steady_clock;

// A bounded repair retry is still one planning cycle. Count work from both
// searches, including the optional inclusive geometry diagnostics. finish()
// recomputes the disjoint residual from the complete cycle wall time.
void accumulateProfile(LocalPlanProfile& total, const LocalPlanProfile& first) {
  for (const auto member : {&LocalPlanProfile::ground_ms,
       &LocalPlanProfile::lattice_ms, &LocalPlanProfile::dijkstra_ms,
       &LocalPlanProfile::certification_ms, &LocalPlanProfile::other_ms})
    total.*member += first.*member;
  for (const auto member : {&LocalPlanProfile::lattice_vertices,
       &LocalPlanProfile::lattice_edges, &LocalPlanProfile::certification_calls,
       &LocalPlanProfile::certification_poses})
    total.*member += first.*member;
  total.grid_profile_enabled |= first.grid_profile_enabled;
  const auto add = [](ProfileCounter& into, const ProfileCounter& from) {
    into.calls += from.calls;
    into.ns += from.ns;
  };
  for (const auto member : {&LocalPlanProfile::grid_build_total,
       &LocalPlanProfile::grid_goal_link_total, &LocalPlanProfile::edge_admissibility,
       &LocalPlanProfile::edge_pending_queries, &LocalPlanProfile::edge_refused_footprints})
    add(total.*member, first.*member);
  for (const auto member : {&PlanProfile::projection, &PlanProfile::ground_rays,
       &PlanProfile::edge_checks, &PlanProfile::body_sweeps, &PlanProfile::cross_slope,
       &PlanProfile::footprint, &PlanProfile::ground_ahead, &PlanProfile::clearance,
       &PlanProfile::cell_prechecks, &PlanProfile::lattice, &PlanProfile::goal_link,
       &PlanProfile::search, &PlanProfile::shortcut})
    add(total.grid_work.*member, first.grid_work.*member);
  for (const auto member : {&PlanProfile::projection_cache_hits,
       &PlanProfile::footprint_cache_hits, &PlanProfile::ground_ahead_cache_hits,
       &PlanProfile::precheck_cache_hits, &PlanProfile::prefilter_rejects,
       &PlanProfile::edge_cache_hits, &PlanProfile::retries, &PlanProfile::nudges,
       &PlanProfile::alternate_parents})
    total.grid_work.*member += first.grid_work.*member;
  total.grid_work.budget_exhausted |= first.grid_work.budget_exhausted;
}

const LocalPlanningParams& validated(const LocalPlanningParams& params) {
  if (!std::isfinite(params.ground_recheck_s) || params.ground_recheck_s < 0 ||
      !std::isfinite(params.reset_jump_m) || params.reset_jump_m <= 0 ||
      !std::isfinite(params.hanging_root_edge_length_max) ||
      params.hanging_root_edge_length_max < 0)
    throw std::invalid_argument(
        "LocalPlanningCore: ground_recheck_s and hanging_root_edge_length_max "
        "must be finite and non-negative, reset_jump_m finite and positive");
  return params;
}

void merge(MapChange& into, const MapChange& change) {
  into.revision = change.revision;
  into.everything |= change.everything;
  into.boxes.insert(into.boxes.end(), change.boxes.begin(), change.boxes.end());
}

bool finite(const std::vector<Eigen::Vector3d>& points) {
  return std::all_of(points.begin(), points.end(),
                     [](const Eigen::Vector3d& p) { return p.allFinite(); });
}

std::vector<Eigen::Vector3d> transformed(
    const Eigen::Isometry3d& T, const std::vector<Eigen::Vector3d>& points) {
  std::vector<Eigen::Vector3d> out;
  out.reserve(points.size());
  for (const auto& p : points) out.push_back(T * p);
  return out;
}

/// The vertical prism over a standing disk's XY bounds: every cached verdict
/// that may read the disk depends on it.
Eigen::AlignedBox3d standingBox(const StandingStart& disk) {
  const double inf = std::numeric_limits<double>::infinity();
  return Eigen::AlignedBox3d(
      Eigen::Vector3d(disk.center.x() - disk.radius,
                      disk.center.y() - disk.radius, -inf),
      Eigen::Vector3d(disk.center.x() + disk.radius,
                      disk.center.y() + disk.radius, inf));
}

/// Where cached verdicts may differ between two standing disks.
MapChange standingChange(const std::optional<StandingStart>& a,
                         const std::optional<StandingStart>& b,
                         std::uint64_t revision) {
  MapChange change{revision, {}, false};
  if (a) change.boxes.push_back(standingBox(*a));
  if (b) change.boxes.push_back(standingBox(*b));
  return change;
}

bool sameDisk(const std::optional<StandingStart>& a,
              const std::optional<StandingStart>& b) {
  return a.has_value() == b.has_value() &&
         (!a || (a->center == b->center && a->radius == b->radius));
}

}  // namespace

LocalPlanningCore::LocalPlanningCore(const LocalPlanningParams& params)
    : params_(validated(params)),
      map_(params_.window),
      layer_(map_, params_.planning, params_.robot),
      cache_(dependencyHalos(
          params_.robot, params_.planning, map_.getResolution(),
          GroundProjection(map_, params_.planning).max_projection_length)),
      planner_(map_, layer_, cache_, params_.planning, params_.robot),
      ground_recheck_s_(params_.ground_recheck_s) {
  // A drone plans in free space: the ground layer stays empty and unused.
  if (params_.robot.type == RobotType::kAerialRobot)
    aerial_.emplace(map_, params_.planning, params_.robot);
}

LocalPlanResult LocalPlanningCore::planOnce(const LocalPlanInputs& in) {
  return aerial_ ? aerial_->plan(in)
                 : planner_.plan(in, MapChange{map_.revision(), {}, false});
}

StateVec LocalPlanningCore::anchorOf(const StateVec& base) const {
  if (aerial_) return base;  // a drone plans where it flies
  // The base sits half the body height over its floor; MGG drives at
  // max_ground_height over that floor (PlannerNode does the same).
  StateVec anchor = base;
  anchor[2] += params_.planning.max_ground_height - params_.robot.size.z() / 2;
  return anchor;
}

double LocalPlanningCore::floorUnder(const StateVec& anchor) const {
  return anchor.z() - params_.planning.max_ground_height;
}

void LocalPlanningCore::resetAll(const StateVec& anchor, MapChange& change) {
  merge(change, map_.reset(anchor.head<3>()));
  if (!aerial_) layer_.reset(anchor.head<3>(), floorUnder(anchor));
  cache_.flushAll();
  planner_.reset();
  blocked_.clear();
  start_.reset();  // blind again: a new standing start
  departed_ = false;
  // After the reset: the invalidations carry the revision that withdrew them.
  for (auto& entry : retained_)
    invalidate(entry.first, "odometry jump reset the local map");
}

MapChange LocalPlanningCore::place(const StateVec& anchor, bool* reset) {
  MapChange change;
  change.revision = map_.revision();
  const bool jump =
      !have_pose_ ||
      (anchor.head<3>() - anchor_.head<3>()).norm() > params_.reset_jump_m;
  if (jump) resetAll(anchor, change);
  if (reset) *reset = jump;
  anchor_ = anchor;
  have_pose_ = true;
  return change;
}

MapChange LocalPlanningCore::onOdometry(const StateVec& robot, double tilt) {
  ProfileScope callback_time(profile_grid_ ? &callback_profile_.total : nullptr);
  if (!robot.allFinite()) return MapChange{map_.revision(), {}, false};
  const StateVec anchor = anchorOf(robot);
  bool reset = false;
  MapChange change = place(anchor, &reset);
  if (!reset) merge(change, map_.recenter(anchor.head<3>()));
  if (!aerial_) {
    if (!reset) layer_.recenter(anchor.head<3>(), floorUnder(anchor));
    planner_.recordPose(anchor, tilt);
    layer_.markDriven(anchor.head<3>(), anchor[3],
                      params_.robot.getPlanningSize().head<2>());
  }
  afterChange(change);
  return change;
}

MapChange LocalPlanningCore::onScan(const OdomScan& scan,
                                    const StateVec& robot) {
  ProfileScope callback_time(profile_grid_ ? &callback_profile_.total : nullptr);
  if (!robot.allFinite() || !scan.origin.allFinite()) {
    ++dropped_scans_;
    return MapChange{map_.revision(), {}, false};
  }
  const StateVec anchor = anchorOf(robot);
  bool reset = false;
  MapChange change = place(anchor, &reset);
  // The other robots where they are reported, in this map's frame; left out
  // where their frame does not resolve.
  std::vector<RollingVoxelMap::PeerBody> peers;
  std::string unplaced;
  const auto T = peer_bodies_.empty() ? std::nullopt : resolve(peer_bodies_frame_, unplaced);
  if (T)
    for (const auto& at : peer_bodies_) {
      const Eigen::Vector3d placed = *T * at;
      peers.push_back({placed.head<2>(), kPeerBodyRadiusM, placed.z() - kPeerBodyBelowM});
    }
  {
    ProfileScope timed(profile_grid_ ? &callback_profile_.scan_insertion : nullptr);
    // insertScan skips non-finite returns itself.
    merge(change, map_.insertScan(scan.points, scan.origin, anchor.head<3>(), peers));
  }
  if (!aerial_) layer_.recenter(anchor.head<3>(), floorUnder(anchor));
  afterChange(change);
  return change;
}

void LocalPlanningCore::afterChange(const MapChange& change) {
  const bool changed = change.everything || !change.boxes.empty();
  if (changed) {
    ProfileScope timed(profile_grid_ ? &callback_profile_.withdrawal : nullptr);
    if (!aerial_) layer_.withdraw(change);
    cache_.withdraw(change);
  }
  // Recheck now, so retained paths are judged on completed certification
  // where the budget allows, under the executing commitment first; whatever
  // stays pending fails them below.
  {
    ProfileScope timed(profile_grid_ ? &callback_profile_.ground_repair : nullptr);
    recheckGround(Clock::time_point::max());
  }
  ProfileScope validation_time(profile_grid_ ? &callback_profile_.retained_validation : nullptr);
  // Ground withdrawals reach beyond the change: a withdrawn flood parent
  // withdraws its descendants, and so does a scroll or a re-seed. Whatever
  // is still pending counts as changed for the paths depending on it.
  const bool pending = layer_.pendingCount() > 0;
  if (!changed && !pending) return;
  for (auto& [sequence, retained] : retained_) {
    if (retained.invalid) continue;
    const auto& deps = retained.path.edge_dependencies;
    const auto reaches = [&](const Eigen::AlignedBox3d& box) {
      return changed && changeReaches(change, box);
    };
    bool reached = change.everything || deps.empty() ||
                   std::any_of(deps.begin(), deps.end(), reaches);
    if (!reached && pending) {
      Eigen::AlignedBox3d all;
      for (const auto& box : deps) all.extend(box);
      reached = layer_.pending(all) &&
                std::any_of(deps.begin(), deps.end(),
                            [&](const Eigen::AlignedBox3d& box) {
                              return layer_.pending(box);
                            });
    }
    if (!reached) continue;
    ++retained_rechecks_;
    const double progress = progressOn(sequence);
    // Judged with the disk it was certified with (applyStandingDisk). The
    // cache holds verdicts read with the current disk: none crosses over.
    const bool other_disk = !sameDisk(retained.standing, standing_);
    const MapChange disks =
        standingChange(retained.standing, standing_, map_.revision());
    if (other_disk) {
      cache_.withdraw(disks);
      planner_.setStandingStart(retained.standing);
    }
    const bool path_certified =
        !retained.suffix_withdrawn &&
        (aerial_ ? aerial_->pathStillCertified(retained.path, progress)
                 : planner_.pathStillCertified(retained.path, progress));
    const bool commitment_certified =
        path_certified ||
        (aerial_ ? aerial_->commitmentStillCertified(retained.path, progress)
                 : planner_.commitmentStillCertified(retained.path, progress));
    if (other_disk) {
      planner_.setStandingStart(standing_);
      cache_.withdraw(disks);
    }
    if (path_certified) continue;
    if (commitment_certified) {
      // Spec §4.4: only an unsafe commitment breaks it. Beyond it the path
      // is withdrawn by replanning from the commitment, while the executor
      // keeps driving within it.
      if (!retained.suffix_withdrawn) {
        ++suffix_withdrawals_;
        if (sequence == executing_sequence_ ||
            sequence == acknowledged_sequence_)
          replan_requested_ = true;
      }
      retained.suffix_withdrawn = true;
      continue;
    }
    // Attribution: the check that no longer passes (LocalPlanner::certify).
    invalidate(sequence, std::string("map change withdrew the path's certification: ") +
                             (aerial_ ? aerial_->lastRefusal() : planner_.lastRefusal()));
  }
}

void LocalPlanningCore::updateExecutingSequence() {
  executing_sequence_ = acknowledged_sequence_;
  for (auto it = retained_.rbegin();
       it != retained_.rend() && it->first > acknowledged_high_; ++it) {
    if (!it->second.refused) {
      executing_sequence_ = it->first;
      return;
    }
  }
}

double LocalPlanningCore::progressOn(std::uint64_t sequence) const {
  return sequence == acknowledged_sequence_ ? progress_ : 0.0;
}

std::vector<Eigen::AlignedBox3d> LocalPlanningCore::commitmentDependencies()
    const {
  // The path the executor drives and, while it is in flight, the one it
  // is about to.
  std::vector<std::uint64_t> sequences{acknowledged_sequence_};
  if (executing_sequence_ != acknowledged_sequence_)
    sequences.push_back(executing_sequence_);
  std::vector<Eigen::AlignedBox3d> boxes;
  for (const auto sequence : sequences) {
    const auto found = retained_.find(sequence);
    if (found == retained_.end() || found->second.invalid) continue;
    const auto rest =
        remainingCommitment(found->second.path, progressOn(sequence));
    boxes.insert(boxes.end(), rest.edge_dependencies.begin(),
                 rest.edge_dependencies.end());
  }
  return boxes;
}

void LocalPlanningCore::recheckGround(Clock::time_point deadline) {
  if (layer_.pendingCount() == 0) return;
  const auto commitment = commitmentDependencies();
  const std::chrono::duration<double> slice(ground_recheck_s_);
  layer_.recheck(std::min(deadline, budgetDeadline(slice)), commitment);
  // Some of the commitment's columns are reached only late in the flood,
  // round an obstacle or a peer, or are cleared only when it completes
  // (unreachable). Pending work alone must not break the commitment before
  // it had a second slice (p1a-acc-2 robot_3: every commitment broken by a
  // recheck was still pending, a few columns of it).
  if (std::any_of(commitment.begin(), commitment.end(),
                  [&](const Eigen::AlignedBox3d& box) {
                    return layer_.pending(box);
                  }))
    layer_.recheck(std::min(deadline, budgetDeadline(slice)), commitment);
}

bool LocalPlanningCore::takeReplanRequest() {
  const bool requested = replan_requested_;
  replan_requested_ = false;
  return requested;
}

void LocalPlanningCore::applyStandingDisk() {
  const double radius = params_.hanging_root_edge_length_max;
  if (!have_pose_ || !(radius > 0) || aerial_) return;
  // A standing start only: the disk follows the robot across its departure
  // and lapses once it has left the disk it started in, for it saw what lies
  // ahead on the way. Carried along, it made the unseen ground past a pit's
  // lip floor, for the ground layer and for the planner's ground-ahead
  // check alike, and robots drove over it (2026-10-21/22 trials).
  if (!start_) start_ = anchor_.head<2>();
  departed_ = departed_ || (anchor_.head<2>() - *start_).norm() > radius;
  const std::optional<StandingStart> disk = departed_
      ? std::nullopt : std::optional<StandingStart>(StandingStart{anchor_.head<2>(), radius});
  if (sameDisk(disk, standing_)) return;
  const MapChange moved = standingChange(standing_, disk, map_.revision());
  standing_ = disk;
  layer_.setStandingStart(standing_);
  planner_.setStandingStart(standing_);
  // Cached verdicts read the disk only where it was or is. Retained paths
  // are not rechecked: the disk moving is no map change under them.
  cache_.withdraw(moved);
}

void LocalPlanningCore::setGroundRecheckBudget(double seconds) {
  if (!std::isfinite(seconds) || seconds < 0)
    throw std::invalid_argument("ground recheck budget must be finite, >= 0");
  ground_recheck_s_ = seconds;
}

void LocalPlanningCore::invalidate(std::uint64_t sequence,
                                   const std::string& reason) {
  auto found = retained_.find(sequence);
  if (found == retained_.end() || found->second.invalid) return;
  found->second.invalid = true;
  invalidations_.push_back(LocalInvalidation{
      session_id_, params_.epoch, sequence, map_.revision(), reason});
}

void LocalPlanningCore::clearSession() {
  retained_.clear();
  executing_sequence_ = 0;
  acknowledged_sequence_ = 0;
  acknowledged_high_ = 0;
  replan_requested_ = false;
  progress_ = 0;
  speed_mps_ = 0;
  guidance_.reset();
  last_route_guidance_.reset();
}

LocalModeResponse LocalPlanningCore::setMode(const LocalModeRequest& request) {
  ProfileScope callback_time(profile_grid_ ? &callback_profile_.total : nullptr);
  LocalModeResponse response;
  response.epoch = params_.epoch;
  if (request.session_id.empty() || request.request_id.empty()) {
    response.reason = "session_id and request_id are required";
    return response;
  }
  if (request.mode != LocalMode::kIdle && request.mode != LocalMode::kExplore &&
      request.mode != LocalMode::kFollowRoute) {
    response.reason = "unknown mode";
    return response;
  }
  if (request.mode == LocalMode::kFollowRoute &&
      (!request.goal.allFinite() || !std::isfinite(request.tolerance_m) ||
       request.tolerance_m < 0 || !finite(request.route))) {
    response.reason = "FOLLOW_ROUTE needs a finite goal, route and tolerance";
    return response;
  }
  const bool continuation = request.session_id == session_id_;
  // A new session never extends, nor hears feedback for, the old one's paths.
  if (!continuation || request.mode == LocalMode::kIdle) clearSession();
  session_id_ = request.session_id;
  request_id_ = request.request_id;
  mode_ = request.mode;
  request_ = request;
  if (!continuation && early_guidance_ &&
      early_guidance_->session_id == session_id_) {
    guidance_ = early_guidance_;
    if (early_guidance_->kind == GuidanceKind::kTarget &&
        !early_guidance_->route.empty())
      last_route_guidance_ = early_guidance_;
  }
  early_guidance_.reset();
  response.accepted = true;
  response.reason = continuation ? "session continued" : "session started";
  return response;
}

void LocalPlanningCore::setGuidance(const LocalGuidance& guidance) {
  ProfileScope callback_time(profile_grid_ ? &callback_profile_.total : nullptr);
  if (guidance.session_id.empty()) return;
  if (guidance.session_id != session_id_) {
    early_guidance_ = guidance;
    return;
  }
  guidance_ = guidance;
  if (guidance.kind == GuidanceKind::kTarget && !guidance.route.empty())
    last_route_guidance_ = guidance;
}

void LocalPlanningCore::setNoGoZones(const NoGoZones& zones,
                                     const std::string& frame_id) {
  ProfileScope callback_time(profile_grid_ ? &callback_profile_.total : nullptr);
  zones_ = zones;
  zones_frame_ = frame_id;
  std::string failed;
  ProfileScope validation_time(profile_grid_ ? &callback_profile_.retained_validation : nullptr);
  withdrawAgainstZones(zonesInOdom(failed), failed);
}

std::optional<NoGoZones> LocalPlanningCore::zonesInOdom(
    std::string& failed) const {
  std::vector<Eigen::Vector2d> centres;
  std::vector<double> reaches;
  if (!zones_.empty()) {
    const auto T = resolve(zones_frame_, failed);
    if (!T) return std::nullopt;
    for (const auto& c : zones_.centres())
      centres.push_back((*T * Eigen::Vector3d(c.x(), c.y(), 0)).head<2>());
    reaches = zones_.reaches();
  }
  if (mode_ == LocalMode::kExplore) {
    const auto now = clock_();
    for (const auto& spot : blocked_) {
      if (std::chrono::duration<double>(now - spot.when).count() >=
          blocked_forget_s_)
        continue;
      centres.push_back(spot.at);
      reaches.push_back(params_.robot.turningRadius());
    }
    // Other robots' spots: placed if their frame resolves, else left out
    // (they are advice; this robot's own zones still stand).
    std::string unplaced;
    const auto T = shared_blocked_.empty() ? std::nullopt
                                           : resolve(shared_blocked_frame_, unplaced);
    if (T)
      for (const auto& spot : shared_blocked_) {
        if (spot.until <= now) continue;
        centres.push_back((*T * Eigen::Vector3d(spot.at.x(), spot.at.y(), 0)).head<2>());
        reaches.push_back(params_.robot.turningRadius());
      }
  }
  NoGoZones zones;
  zones.set(std::move(centres), std::move(reaches));
  return zones;
}

void LocalPlanningCore::setSharedBlocked(const std::vector<Eigen::Vector3d>& spots,
                                         const std::string& frame_id) {
  const auto now = clock_();
  bool moved = frame_id != shared_blocked_frame_ || spots.size() != shared_blocked_.size();
  std::vector<SharedBlocked> next;
  for (std::size_t i = 0; i < spots.size(); ++i) {
    next.push_back({spots[i].head<2>(),
                    now + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                              std::chrono::duration<double>(std::max(0.0, spots[i].z())))});
    moved = moved || (shared_blocked_[i].at - next.back().at).norm() > 1e-3;
  }
  shared_blocked_ = std::move(next);
  shared_blocked_frame_ = frame_id;
  // Only a changed set withdraws retained paths: the same one arrives every second.
  if (!moved) return;
  std::string failed;
  withdrawAgainstZones(zonesInOdom(failed), failed);
}

void LocalPlanningCore::setPeerBodies(const std::vector<Eigen::Vector3d>& positions,
                                      const std::string& frame_id) {
  peer_bodies_ = positions;
  peer_bodies_frame_ = frame_id;
}

std::vector<Eigen::Vector3d> LocalPlanningCore::blockedSpots() const {
  std::vector<Eigen::Vector3d> spots;
  const auto now = clock_();
  for (const auto& spot : blocked_) {
    const double left = blocked_forget_s_ -
        std::chrono::duration<double>(now - spot.when).count();
    if (left > 0) spots.emplace_back(spot.at.x(), spot.at.y(), left);
  }
  return spots;
}

void LocalPlanningCore::withdrawAgainstZones(
    const std::optional<NoGoZones>& zones, const std::string& failed) {
  for (auto& [sequence, retained] : retained_) {
    if (retained.invalid) continue;
    if (!zones) {
      // Zones that cannot be placed cannot vouch for any path.
      invalidate(sequence, "no_transform:" + failed);
      continue;
    }
    if (zones->empty()) continue;
    const double progress = progressOn(sequence);
    const auto remaining =
        committedPrefix(retained.path, progress, pathLength(retained.path));
    std::vector<Eigen::Vector3d> points;
    for (const auto& p : remaining.poses) points.push_back(p.head<3>());
    // The way back along its track, as the planner certifies it.
    const bool way_back = !remaining.reverse.empty() && remaining.reverse.front();
    if (!(way_back ? zones->wayBackAdmissible(points) : zones->pathAdmissible(points)))
      invalidate(sequence, "path enters a no-go zone");
  }
}

void LocalPlanningCore::noteBlocked(const LocalPathPlan* path) {
  planner_.noteBlocked(anchor_, path);
  if (path && !path->reverse.empty() && path->reverse.front()) return;
  const Eigen::Vector2d here = anchor_.head<2>();
  // One spot per place it jams (the newest report): it replaces every spot
  // its straight drive out (a body length) could not leave a turning radius
  // from. Kept one per map cell, the spots a Bunker left every 0.5 to 1 m
  // astride a rail fenced that drive both ways (fleet6-integ13, 2026-11-22).
  // And the newest kMaxBlocked: a bounded memory.
  const double site = params_.robot.size.x() + params_.robot.turningRadius();
  blocked_.erase(
      std::remove_if(blocked_.begin(), blocked_.end(),
                     [&](const BlockedSpot& spot) {
                       return (spot.at - here).norm() < site;
                     }),
      blocked_.end());
  if (blocked_.size() >= kMaxBlocked) blocked_.erase(blocked_.begin());
  blocked_.push_back({here, clock_()});
}

bool LocalPlanningCore::blockedHereBefore() const {
  // Within the reach of the planner's back-out (LocalPlanner::search): the
  // refuge a spot's back-out ends at is no new spot, or a robot whose every
  // way on stays refused from there too would be backed up its whole track,
  // a spot each body length.
  const double reach = 3 * params_.robot.size.x();
  const auto now = clock_();
  return std::any_of(blocked_.begin(), blocked_.end(), [&](const BlockedSpot& spot) {
    return std::chrono::duration<double>(now - spot.when).count() < blocked_forget_s_ &&
           (spot.at - anchor_.head<2>()).norm() <= reach;
  });
}

void LocalPlanningCore::onFeedback(const LocalFeedback& feedback) {
  ProfileScope callback_time(profile_grid_ ? &callback_profile_.total : nullptr);
  if (session_id_.empty() || feedback.session_id != session_id_ ||
      feedback.epoch != params_.epoch || !std::isfinite(feedback.progress_m) ||
      feedback.progress_m < 0)
    return;
  if (feedback.blocked && have_pose_ && !aerial_) {
    // Before the report retires anything: the path it did not move on.
    const auto found = retained_.find(feedback.sequence_id);
    noteBlocked(found != retained_.end() ? &found->second.path : nullptr);
  }
  if (feedback.refused) {
    if (feedback.sequence_id != 0) {
      // Every publication up to it the executor has not acknowledged is
      // decided against, and so is whatever extends a refused path.
      for (auto& [sequence, retained] : retained_) {
        const auto parent = retained_.find(retained.path.extends_sequence_id);
        const bool parent_refused =
            retained.path.kind != LocalPathKind::kStart &&
            parent != retained_.end() && parent->second.refused;
        if ((sequence > acknowledged_high_ &&
             sequence <= feedback.sequence_id) ||
            parent_refused)
          retained.refused = true;
      }
      updateExecutingSequence();
    }
  } else {
    const std::uint64_t named =
        feedback.executing ? feedback.sequence_id : std::uint64_t{0};
    // The executor never goes back to an older path: a stale report.
    if (named == 0 || named >= acknowledged_high_) {
      acknowledged_sequence_ = named;
      acknowledged_high_ = std::max(acknowledged_high_, named);
      progress_ = named != 0 ? feedback.progress_m : 0.0;
      // The executor has moved on from every older path.
      if (named != 0)
        retained_.erase(retained_.begin(), retained_.lower_bound(named));
      updateExecutingSequence();
    }
  }
  if (std::isfinite(feedback.speed_mps))
    speed_mps_ = std::abs(feedback.speed_mps);
  if (std::isfinite(feedback.deceleration_mps2) &&
      feedback.deceleration_mps2 > 0)
    braking_.deceleration_mps2 = feedback.deceleration_mps2;
  if (std::isfinite(feedback.latency_s) && feedback.latency_s > 0)
    braking_.latency_s = feedback.latency_s;
}

std::optional<Eigen::Isometry3d> LocalPlanningCore::resolve(
    const std::string& frame, std::string& failed) const {
  if (frame.empty()) return Eigen::Isometry3d::Identity();
  std::optional<Eigen::Isometry3d> T;
  if (lookup_) T = lookup_(frame);
  if (!T || !T->matrix().allFinite()) {
    failed = frame;
    return std::nullopt;
  }
  return T;
}

LocalPlanResult LocalPlanningCore::plan(Clock::time_point deadline) {
  const auto start = Clock::now();
  double ground_ms = 0;
  LocalPlanResult result;
  const auto finish = [&]() -> LocalPlanResult {
    result.cycle_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    result.profile.grid_profile_enabled = profile_grid_;
    result.profile.ground_ms += ground_ms;
    result.profile.finish(result.cycle_ms);
    return result;
  };
  if (!have_pose_) {
    result.status = LocalStatus::kWaitingForMap;
    result.reason = "no odometry";
    return finish();
  }
  if (mode_ == LocalMode::kIdle) {
    result.status = LocalStatus::kNoLocalTarget;
    result.reason = "idle";
    return finish();
  }
  // This cycle replans whatever asked for it.
  const bool replan_was_requested = replan_requested_;
  replan_requested_ = false;
  applyStandingDisk();
  const auto ground_start = Clock::now();
  recheckGround(deadline);
  ground_ms = std::chrono::duration<double, std::milli>(Clock::now() - ground_start).count();

  LocalPlanInputs in;
  std::string failed;
  const auto blocked = [&]() -> LocalPlanResult {
    result.status = LocalStatus::kBlocked;
    result.reason = "no_transform:" + failed;
    return finish();
  };
  bool zones_changed = false;
  {
    // Never plan, nor keep a path, without the zones. Their placement can
    // move with every map-to-odometry correction: recheck retained paths.
    const auto zones = zonesInOdom(failed);
    withdrawAgainstZones(zones, failed);
    if (!zones) return blocked();
    zones_changed = zones->centres() != last_plan_zone_centres_ ||
                    zones->reaches() != last_plan_zone_reaches_;
    last_plan_zone_centres_ = zones->centres();
    last_plan_zone_reaches_ = zones->reaches();
    in.no_go_zones = *zones;
  }
  const bool guided = guidance_ && guidance_->kind == GuidanceKind::kTarget;
  std::optional<Eigen::Isometry3d> guidance_T;
  if (guided || (guidance_ && !guidance_->visited.empty())) {
    guidance_T = resolve(guidance_->frame_id, failed);
    if (!guidance_T) return blocked();
  }
  if (mode_ == LocalMode::kFollowRoute) {
    const auto T = resolve(request_.frame_id, failed);
    if (!T) return blocked();
    in.target = *T * request_.goal;
    in.goal_tolerance_m = request_.tolerance_m;
    // The guidance planner's current route to the objective, else its last
    // valid route for this session (surviving transient NONE / restarts),
    // else the route the request carried.
    if (guided && !guidance_->route.empty()) {
      in.coarse_route = transformed(*guidance_T, guidance_->route);
    } else if (last_route_guidance_ && !last_route_guidance_->route.empty()) {
      const auto route_T = resolve(last_route_guidance_->frame_id, failed);
      if (!route_T) return blocked();
      in.coarse_route = transformed(*route_T, last_route_guidance_->route);
    } else {
      in.coarse_route = transformed(*T, request_.route);
    }
  } else if (guided) {
    in.target = *guidance_T * guidance_->target;
    in.coarse_route = transformed(*guidance_T, guidance_->route);
    // An exploration target is a frontier, seen from as near as the planner
    // counts it visited (PlannerNode::kTargetArrivedM). Driven onto, a pit's
    // lip took the robot over it (2026-10-21 trials). A drone's is a
    // viewpoint its selector retires only within retire_radius_m (1 m).
    // Hardware frontier-tour targets (without a coverage grid) are verified
    // traversable graph vertices that can lie inside 2 m: use a tighter
    // arrival tolerance so the local planner drives toward them instead of
    // dropping aim into roam -> no_gain.
    const bool discovery_guidance =
        !aerial_ &&
        guidance_->reason.find("unclustered frontier target") != std::string::npos;
    const bool frontier_tour_guidance =
        !aerial_ &&
        guidance_->reason.find("guidance frontier discovery") != std::string::npos;
    in.goal_tolerance_m = aerial_
                              ? 0.5
                              : (discovery_guidance ? 0.35
                                                    : (frontier_tour_guidance ? 0.8 : 2.0));
  }

  // This robot's own trail is kept here, so exploring does not wait on the
  // global planner; the guidance carries the other robots' trails.
  if (visited_.empty() || (visited_.back() - anchor_.head<3>()).norm() > 1.0)
    visited_.push_back(anchor_.head<3>());
  in.explore = mode_ == LocalMode::kExplore;
  in.visited = visited_;
  in.visited.push_back(anchor_.head<3>());
  if (guidance_T && guidance_)
    in.visited_by_others = transformed(*guidance_T, guidance_->visited);
  in.profile_grid = profile_grid_;
  in.pose = anchor_;
  in.speed_mps = speed_mps_;
  in.session_id = session_id_;
  in.request_id = request_id_;
  in.map_revision = map_.revision();
  in.epoch = params_.epoch;
  in.sequence_id = next_sequence_;
  in.guidance_sequence_id = guidance_ ? guidance_->sequence_id : 0;
  const auto executing = retained_.find(executing_sequence_);
  if (executing != retained_.end()) {
    in.executing_path = executing->second.path;
    in.executing_invalid = executing->second.invalid;
    in.allow_path_reuse = !executing->second.invalid &&
                          !executing->second.suffix_withdrawn &&
                          !replan_was_requested && !zones_changed;
    in.progress_m = progressOn(executing_sequence_);
  }
  in.braking = braking_;
  // Both searches share the first search's absolute cap. A retry must not
  // restart the planner's budget or alter the publication identity.
  in.deadline = std::min(
      deadline, budgetDeadline(std::chrono::duration<double>(kLocalPlanningBudgetS)));
  if (!in.target && in.coarse_route.empty() && ground_recheck_s_ > 0 &&
      layer_.pendingCount() > 0 && Clock::now() < in.deadline &&
      (!planning_cancelled || !(*planning_cancelled)())) {
    // No route search is requested yet. Use its remaining budget to finish
    // actual ground work, rather than leaving a cold map pending while idle.
    const auto repair_start = Clock::now();
    try {
      layer_.recheck(in.deadline, commitmentDependencies());
    } catch (const PlanningInterrupted&) {
      ground_ms += std::chrono::duration<double, std::milli>(
          Clock::now() - repair_start).count();
      result.reason = "ground repair interrupted while waiting for global target";
      return finish();
    }
    ground_ms += std::chrono::duration<double, std::milli>(
        Clock::now() - repair_start).count();
  }
  result = planOnce(in);
  if (!result.path && in.target && layer_.pendingCount() > 0 &&
      Clock::now() < in.deadline &&
      (!planning_cancelled || !(*planning_cancelled)())) {
    const int pending_before = layer_.pendingCount();
    const auto repair_start = Clock::now();
    layer_.recheck(std::min(in.deadline,
                            budgetDeadline(std::chrono::duration<double>(ground_recheck_s_))),
                   commitmentDependencies());
    ground_ms += std::chrono::duration<double, std::milli>(
        Clock::now() - repair_start).count();
    if (layer_.pendingCount() < pending_before && Clock::now() < in.deadline) {
      const LocalPlanProfile first_profile = result.profile;
      result = planOnce(in);
      accumulateProfile(result.profile, first_profile);
    }
  }
  // Standing on refused terrain is the executor's report that the robot
  // did not move: the next path is the way back along its track, and
  // exploration keeps away from the spot. Once for a spot while it is
  // remembered: a robot sent on into it again (an operator's route is not
  // kept away) stands there, and its route ends as one with no way on.
  if (!result.path && result.stands_on_refused_terrain && !aerial_ &&
      !blockedHereBefore())
    noteBlocked(nullptr);
  if (result.path) {
    const std::uint64_t sequence = next_sequence_++;
    retained_[sequence] = Retained{*result.path, false, false, false, standing_};
    // The next plan extends it unless the executor refuses it (onFeedback).
    executing_sequence_ = sequence;
    while (retained_.size() > kMaxRetained) {
      // Publication changes the planning assumption, not the last executor
      // acknowledgement. Fence its path even if feedback skips a cycle;
      // retiring other ancestors silently avoids stopping newer paths.
      if (retained_.begin()->first == acknowledged_sequence_)
        invalidate(retained_.begin()->first, "retention limit");
      retained_.erase(retained_.begin());
    }
  }
  return finish();
}

std::vector<LocalInvalidation> LocalPlanningCore::takeInvalidations() {
  std::vector<LocalInvalidation> out;
  out.swap(invalidations_);
  return out;
}

}  // namespace mgg
