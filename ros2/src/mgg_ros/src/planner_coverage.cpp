#include "mgg_ros/planner_node.h"
#include "mgg_ros/coverage_events.h"
#include "mgg_ros/exploration_event.h"
#include "mgg_core/local_planner.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>

namespace mgg_ros {
namespace {
// A ground target lies on the robot's floor, within this of its height, or
// off it no steeper than a drivable grade from the trail.
constexpr double kTargetLevelM = 1.5;
}

void PlannerNode::refreshCoverage() {
  coverage_ready_ = false;
  if (!mola_map_) return;
  const auto evidence = mola_map_->coverageEvidence();
  if (!evidence) return;
  if (evidence == coverage_evidence_) {
    coverage_ready_ = true;
    return;
  }
  const auto& revision = evidence->revision;
  if (!coverage_ || coverage_->revision().deployment_frame != revision.deployment_frame) {
    coverage_ = std::make_unique<mgg::CoverageGrid>(revision);
    coverage_evidence_.reset();
    coverage_cluster_ids_.clear();
    next_coverage_cluster_id_ = 1;
    coverage_target_cell_.reset();
    coverage_target_position_.reset();
    tour_set_aside_.clear();
    tour_planner_->releaseTarget();
  }
  const bool solution_changed = !coverage_evidence_ ||
      coverage_evidence_->revision.map_epoch != revision.map_epoch ||
      !mgg::sameCoverageSolution(coverage_evidence_->revision, revision);
  if (solution_changed) {
    coverage_target_cell_.reset();
    coverage_target_position_.reset();
    tour_planner_->releaseTarget();
  }
  // The trail and the cells set aside are in the deployment frame, which a
  // new solution only corrects; a new map epoch is a new map. Cleared on
  // every solution, the trail left no frontier within reach of it, and the
  // robot stood without a target to the end (2026-10-22 trials).
  if (!coverage_evidence_ || coverage_evidence_->revision.map_epoch != revision.map_epoch) {
    coverage_looked_.clear();
    coverage_spent_.clear();
    coverage_held_back_.clear();
    coverage_visited_.clear();
  }
  std::set<mgg::CoverageCellId> affected;
  for (const auto& entry : coverage_->cells()) {
    const auto next = evidence->cells.find(entry.first);
    if (solution_changed || next == evidence->cells.end()) {
      affected.insert(entry.first);
      continue;
    }
    const auto previous = coverage_evidence_->cells.find(entry.first);
    if (previous == coverage_evidence_->cells.end() ||
        previous->second.evidence_hash != next->second.evidence_hash)
      affected.insert(entry.first);
  }
  // Selection rechecks current representatives and eligibility before retaining a point.
  if (!coverage_->correct(revision, std::vector<mgg::CoverageCellId>(affected.begin(), affected.end()))) return;
  // This summary is exhaustive, not a partial rolling-window update.
  // Removed observations retire old work while retaining delayed-update fences.
  for (const auto& entry : coverage_->cells())
    if (!evidence->cells.count(entry.first)) coverage_->retire(entry.first, revision);
  const int own = static_cast<int>(planning_params_.robot_id);
  for (const auto& entry : evidence->cells) {
    const auto& id = entry.first;
    const auto& observed = entry.second;
    if (observed.observed_voxels == 0) continue;
    const auto* prior = coverage_->find(id);
    // A fingerprint only preserves retry state. Exhaustive current frontier
    // counts always determine whether a cell can be covered.
    const bool unchanged = prior && prior->work_complete &&
        prior->has_frontiers == (observed.frontier_voxels != 0) &&
        affected.count(id) == 0;
    if (!unchanged) {
      // These are capability categories, not evidence that a route is safe.
      // The rolling local planner/selector still certifies every motion.
      const std::uint32_t eligible = id.layer == mgg::CoverageLayer::kGround ? 7u : 8u;
      if (!coverage_->observe(id, revision, observed.frontier_voxels != 0,
                              true, eligible)) return;
    }
    prior = coverage_->find(id);
    if (prior && prior->owner == -1)
      coverage_->setClaim(id, own, prior->claim_version + 1);
  }
  coverage_evidence_ = evidence;
  coverage_ready_ = true;
}

bool PlannerNode::coverageComplete() const {
  // Recheck authority at the decision, including compatible successor loads
  // that keep old geometry usable but cannot supply current completion proof.
  if (robot_params_.coverage_type < 0 || robot_params_.coverage_type > 3) return false;
  if (!coverage_ready_ || !coverage_ || !coverage_evidence_ || !mola_map_ ||
      mola_map_->coverageEvidence() != coverage_evidence_) return false;
  const auto layer = robot_params_.type == mgg::RobotType::kGroundRobot
      ? mgg::CoverageLayer::kGround : mgg::CoverageLayer::kAerial;
  // Aerial exhaustion also needs a finished scouting front. A ground cell
  // can be omitted only when its entire square lies inside one current
  // ground-front exclusion disc, not merely its representative point.
  if (layer == mgg::CoverageLayer::kAerial) {
    const auto active = mola_map_->activeRequest();
    if (!active) return false;
    const Eigen::Isometry3d navigation_from_deployment =
        active->component_from_navigation.inverse() * active->deployment_from_component.inverse();
    const bool scouting_fresh = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - scouting_exclusions_received_).count() <=
        scouting_exclusion_ttl_s_;
    for (const auto& entry : coverage_->cells()) {
      if (entry.first.layer != mgg::CoverageLayer::kGround || entry.second.retired) continue;
      const auto& cell = entry.second;
      if (cell.work_complete && cell.state == mgg::CoverageState::kCovered) continue;
      const auto observed = coverage_evidence_->cells.find(entry.first);
      if (!scouting_fresh || observed == coverage_evidence_->cells.end()) return false;
      bool behind_front = false;
      for (std::size_t i = 0; i < scouting_zones_.centres().size(); ++i) {
        bool contained = true;
        for (int dx : {0, 1}) for (int dy : {0, 1}) {
          const Eigen::Vector3d corner = navigation_from_deployment * Eigen::Vector3d(
              (double(entry.first.x) + dx) * mgg::CoverageGrid::kCellSizeM,
              (double(entry.first.y) + dy) * mgg::CoverageGrid::kCellSizeM,
              observed->second.target.z());
          contained &= (corner.head<2>() - scouting_zones_.centres()[i]).norm() <=
              scouting_zones_.reaches()[i];
        }
        behind_front |= contained;
      }
      if (!behind_front) return false;
    }
  }
  bool observed_any = false;
  for (const auto& entry : coverage_->cells()) {
    const auto& cell = entry.second;
    if (entry.first.layer != layer || cell.retired) continue;
    observed_any = true;
    if (!cell.work_complete ||
        (cell.state != mgg::CoverageState::kCovered &&
         cell.state != mgg::CoverageState::kUnreachable)) return false;
  }
  return observed_any;
}

std::vector<PlannerNode::OpenFrontier> PlannerNode::openFrontiers(
    const Eigen::Vector3d& current_deployment, TargetRefusals* refused) const {
  std::vector<OpenFrontier> open;
  if (!coverage_evidence_) return open;
  const auto driven = peerPoints3D(true), flown = peerPoints3D(false);
  const auto shared_spent = peerSpent();
  const bool own_heights = coverage_visited_z_.size() == coverage_visited_.size();
  const auto sameLevel = [](double z_a, double z_b) {
    return !std::isfinite(z_a) || !std::isfinite(z_b) || std::abs(z_a - z_b) < 3.0;
  };
  // The steepest grade it drives, up to 45 degrees (configs written for
  // drones say 95).
  const double grade = std::tan(std::clamp(planning_params_.max_inclination, 0.0, M_PI / 4));
  for (const auto& entry : coverage_evidence_->cells) {
    if (entry.first.layer != mgg::CoverageLayer::kGround || !entry.second.frontier_voxels) continue;
    const auto looked = coverage_looked_.find(entry.first);
    if (looked != coverage_looked_.end() &&
        double(entry.second.observed_voxels) < 1.2 * double(looked->second)) {
      if (refused) refused->looked += int(entry.second.ground_frontiers.size());
      continue;
    }
    for (const auto& frontier : entry.second.ground_frontiers) {
      const Eigen::Vector2d at = frontier.surface.head<2>();
      const double fz = frontier.surface.z();
      constexpr double kNoZ = std::numeric_limits<double>::quiet_NaN();
      double own_gap = std::numeric_limits<double>::infinity();
      double own_same_z = kNoZ;
      double any_ground_gap = std::numeric_limits<double>::infinity();
      double any_ground_z = kNoZ;
      for (std::size_t i = 0; i < coverage_visited_.size(); ++i) {
        const double d = (coverage_visited_[i] - at).norm();
        const double tz = own_heights ? coverage_visited_z_[i] : kNoZ;
        if (d < any_ground_gap) { any_ground_gap = d; any_ground_z = tz; }
        if (own_heights && !sameLevel(tz, fz)) continue;
        if (d < own_gap) { own_gap = d; own_same_z = tz; }
      }
      double driven_gap = std::numeric_limits<double>::infinity();
      double driven_same_z = kNoZ;
      for (const auto& other : driven) {
        const double d = (other.head<2>() - at).norm();
        if (d < any_ground_gap) { any_ground_gap = d; any_ground_z = other.z(); }
        if (sameLevel(other.z(), fz) && d < driven_gap) {
          driven_gap = d;
          driven_same_z = other.z();
        }
      }
      double flown_gap = std::numeric_limits<double>::infinity();
      for (const auto& over : flown)
        if (sameLevel(over.z(), fz))
          flown_gap = std::min(flown_gap, (over.head<2>() - at).norm());
      const double ground_gap = std::min(own_gap, driven_gap);
      // In-band: 6..15 m from ground trails and >= 6 m from same-level drone
      // trails. Out-of-band frontiers are kept as fallback so ground robots
      // never stand idle with no target.
      const bool band = ground_gap >= mgg::kTrailSeenM &&
          ground_gap <= kFrontierReachM &&
          flown_gap >= mgg::kTrailSeenM;
      double ref_z = current_deployment.z();
      double level_gap = ground_gap;
      if (std::isfinite(ground_gap)) {
        const double tz = own_gap <= driven_gap ? own_same_z : driven_same_z;
        if (std::isfinite(tz)) ref_z = tz;
      } else if (std::isfinite(any_ground_gap)) {
        level_gap = any_ground_gap;
        if (std::isfinite(any_ground_z)) ref_z = any_ground_z;
      }
      const double rise = std::abs(fz - ref_z);
      const auto spent = [&](const Eigen::Vector3d& spot) {
        return sameLevel(spot.z(), fz) && (spot - frontier.surface).head<2>().norm() < kSpentM;
      };
      const auto spent_peer = [&](const Eigen::Vector3d& spot) {
        return sameLevel(spot.z(), fz) && (spot.head<2>() - at).norm() < kSpentM;
      };
      if (rise > kTargetLevelM && rise > level_gap * grade) { if (refused) ++refused->level; }
      else if (std::any_of(coverage_spent_.begin(), coverage_spent_.end(), spent) ||
               std::any_of(shared_spent.begin(), shared_spent.end(), spent_peer)) {
        if (refused) ++refused->spent;
      } else open.push_back({entry.first, frontier.surface, ground_gap, band});
    }
  }
  return open;
}

std::optional<mgg::FrontierCluster> PlannerNode::selectCoverageTarget(
    std::vector<geometry_msgs::msg::Point>& route) {
  route.clear();
  if (robot_params_.coverage_type < 0 || robot_params_.coverage_type > 3) return std::nullopt;
  if (!coverage_ || !coverage_evidence_ || !coverageSkeletonReady() ||
      !mola_map_ || !mola_map_->authorityValid()) return std::nullopt;
  const auto active = mola_map_->activeRequest();
  if (!active || !active->coverage_revision ||
      !mgg::sameCoverageSolution(*active->coverage_revision, coverage_->revision()) ||
      active->coverage_revision->deployment_frame != coverage_->revision().deployment_frame)
    return std::nullopt;
  const auto& trail = coverage_skeleton_->trail();
  std::optional<mgg::CoveragePortalId> source;
  // Attach through the actual recorded trail, never by cell proximity.
  for (auto i = trail.rbegin(); i != trail.rend() && !source; ++i)
    source = coverage_skeleton_->portal(*i);
  if (!source) return std::nullopt;
  const auto& distances = coverageSkeletonDistances(*source);
  const auto offered = offeredCoverageCell();
  const Eigen::Isometry3d navigation_from_deployment =
      active->component_from_navigation.inverse() * active->deployment_from_component.inverse();
  const auto layer = robot_params_.type == mgg::RobotType::kGroundRobot
      ? mgg::CoverageLayer::kGround : mgg::CoverageLayer::kAerial;
  const Eigen::Vector3d current_deployment =
      navigation_from_deployment.inverse() * current_state_.head<3>();
  // Ground: the local planner explores on its own. Only when it reports
  // nothing left in its window is it given a target (OmniPlanner's global
  // re-positioning): the nearest open frontier of its own by route over the
  // fleet's trails (Ownership), routed along them. Held until the robot is
  // there or has stalled: come no nearer to
  // it along its route for kTargetStalledS, whatever the local planner
  // reports. A cell it reached is not offered again until it holds a fifth
  // more observed voxels; one it stalled on the last leg to, which the local
  // planner finds alone (within kFrontierReachM of it, or as far as it lay
  // from the trails), never: a robot stuck beside it keeps observing it.
  // Stalled farther, on its own trail, the robot is in trouble, not the
  // target: kept for later, it was the last frontier a robot wedged for
  // 30 s had left (SubT, 2026-11-06).
  if (layer == mgg::CoverageLayer::kGround) {
    const double now_s = now().seconds();
    const Eigen::Vector3d up(0, 0, planning_params_.max_ground_height);
    const auto peers = peerIntents();
    // Route lengths over the fleet's trails, from this robot and the others:
    // once a call, when a target is held or chosen.
    std::optional<FleetRoutes> fleet;
    const auto routes = [&](const Eigen::Vector3d& at) {
      if (!fleet) fleet = fleetRoutes(current_deployment);
      return routesTo(*fleet, at);
    };
    const auto peerClaims = [&](const Eigen::Vector3d& target_at, double mine_dist,
                                double margin_m) {
      const Eigen::Vector2d txy = target_at.head<2>();
      for (const auto& peer : peers) {
        if (!peer.ground) continue;
        const double head_dist = (peer.heading - txy).norm();
        if (head_dist < kViewRangeM) return true;
        const double at_dist = (peer.at - txy).norm();
        if (at_dist + margin_m >= mine_dist) continue;
        const Eigen::Vector2d move = peer.heading - peer.at;
        if (move.norm() < 0.5) return true;
        const Eigen::Vector2d to_target = txy - peer.at;
        if (to_target.norm() > 1e-6 &&
            move.normalized().dot(to_target.normalized()) > 0.5) return true;
      }
      return false;
    };
    if (coverage_target_cell_ && coverage_target_position_) {
      const auto held = coverage_evidence_->cells.find(*coverage_target_cell_);
      const double gap = (navigation_from_deployment * *coverage_target_position_ -
          current_state_.head<3>()).head<2>().norm();
      const bool arrived = gap <= kTargetArrivedM;
      // The no-progress clock starts when the robot is first commanded a
      // path toward the target: one held in the departure queue, or waiting
      // behind a robot with no path yet, is not stalled on the way (a robot
      // waiting its turn in the hangar had both its frontiers spent in 28 s
      // and stood there for the run, 2026-11-15). Blocked with no ground
      // robot near, nothing but the way to it holds the robot: held for good
      // and taken again at every Explore renewal, a target robot_4 at its
      // emptied start slot and robot_1 in a SubT tube had no path toward kept
      // them standing 1200 s and 370 s (fleet6-integ8-r1, 2026-11-20).
      if (coverage_progress_ && coverage_local_blocked_ &&
          std::none_of(peers.begin(), peers.end(), [&](const PeerIntent& peer) {
            return peer.ground &&
                (peer.at - current_deployment.head<2>()).norm() <= kPeerNearM;
          }))
        coverage_progress_->commanded = true;
      if (coverage_progress_ && !coverage_progress_->commanded) coverage_progress_->since_s = now_s;
      const bool stalled = coverage_progress_ &&
          now_s - coverage_progress_->since_s >= kTargetStalledS;
      // Whether a ground robot was within kPeerNearM during the stall: that
      // robot was in the way, not the frontier.
      if (coverage_progress_)
        for (const auto& peer : peers)
          coverage_progress_->peer_near |= peer.ground &&
              (peer.at - current_deployment.head<2>()).norm() <= kPeerNearM;
      const bool beside = stalled && !arrived && coverage_progress_->peer_near;
      const bool done = arrived || (stalled && gap <= coverage_target_reach_m_ && !beside);
      if (held != coverage_evidence_->cells.end() && done)
        coverage_looked_[*coverage_target_cell_] = arrived
            ? held->second.observed_voxels : std::numeric_limits<std::uint64_t>::max();
      if (done) coverage_spent_.push_back(*coverage_target_position_);
      // Its own frontier is gone once its map holds none there; one another
      // robot shared, once a ground robot's trail has come within
      // kViewRangeM of it: seen.
      bool gone = held == coverage_evidence_->cells.end() || !held->second.frontier_voxels;
      if (coverage_target_shared_) {
        const auto driven = peerPoints(true);
        gone = std::any_of(driven.begin(), driven.end(), [&](const Eigen::Vector2d& point) {
          return (point - coverage_target_position_->head<2>()).norm() < kViewRangeM;
        });
        // Seen by a robot: not offered to this one again. Left unmarked, one
        // exactly the seen distance from a trail was taken and ended nine
        // times running (t3h3-r1, 2026-11-15).
        if (gone && !arrived) coverage_spent_.push_back(*coverage_target_position_);
      }
      // Another ground robot has come a cell nearer to it than this robot
      // is: it is that robot's now. Followers drove 40-160 m to targets that
      // robots nearer to them had or took (56 of 96 targets,
      // fleet6-integ6-r1, 2026-11-19). Only a target taken as this robot's
      // own: one taken with another robot already nearer, none of its own
      // left, is the least farther whoever comes on, and dropped it was
      // taken again at once: the last robot out of the hangar took and
      // dropped two such targets 16 times in 135 s (fleet6-integ9-r1,
      // 2026-11-20).
      bool theirs = false;
      if (coverage_target_margin_ <= 0) {
        const auto [mine, nearest_other] = routes(*coverage_target_position_);
        theirs = peerClaims(*coverage_target_position_, mine, mgg::CoverageGrid::kCellSizeM) &&
                 mine - nearest_other > mgg::CoverageGrid::kCellSizeM;
      }
      // Nor is a target held where a robot tipped or was blocked.
      const bool closed = inTroubleSpot(*coverage_target_position_);
      // Released for lack of progress: held back on a 90 s cooldown so the
      // robot moves on to another branch instead of boomeranging back after 6 m.
      if (stalled && !done) {
        if (coverage_held_back_.size() >= 32) coverage_held_back_.erase(coverage_held_back_.begin());
        coverage_held_back_.push_back({*coverage_target_position_, current_deployment.head<2>(),
                                       now_s + kHeldBackS});
      }
      if (gone || arrived || stalled || theirs || closed) {
        RCLCPP_INFO(get_logger(), "coverage target (%.1f, %.1f) ended: %s",
            coverage_target_position_->x(), coverage_target_position_->y(),
            arrived ? "arrived" : done ? "stalled near it, given up"
            : beside ? "stalled beside a robot, released"
            : stalled ? "stalled on the way, released"
            : theirs ? "another robot's, released"
            : closed ? "where a robot tipped or was blocked, released" : "no longer a frontier");
        coverage_target_cell_.reset();
        coverage_target_position_.reset();
        coverage_local_exhausted_ = false;
      }
    }
    // Expire held-back targets after their cooldown.
    coverage_held_back_.erase(std::remove_if(coverage_held_back_.begin(), coverage_held_back_.end(),
        [&](const HeldBack& back) { return now_s >= back.until_s; }),
        coverage_held_back_.end());
    if (coverage_no_gain_since_ && now_s - *coverage_no_gain_since_ >= kNoGainS)
      coverage_local_exhausted_ = true;
    if (!coverage_target_cell_ && !coverage_local_exhausted_) return std::nullopt;
    if (!coverage_target_cell_) {
      coverage_progress_.reset();
      // The nearest of its own frontiers by route over the fleet's trails,
      // whoever saw the cell first, between kTrailSeenM and kFrontierReachM
      // of a ground robot's trail. Nearer, the local planner already counts
      // its ground as seen:
      // every target there was a hole or shadow beside the trail that gained
      // nothing, and robots drove from one to the next for minutes while the
      // ways on, left 7-15 m off at junctions, were never offered
      // (2026-11-05 trials). Farther, it was seen across a wall or a drop
      // more often than not (2026-10-21 trials). A drone's trail is seen,
      // not driven: a frontier within kTrailSeenM of it is not in the band,
      // and it puts no frontier within reach.
      // With none in that band, the nearest open frontier whatever its
      // distance from the trails: a robot never stands while its map holds a
      // frontier that is not looked at or spent (2026-11-14: two robots
      // stood 14-16 minutes behind a third, nearly every open frontier
      // within kTrailSeenM of one of five trails).
      // The ways on that the other ground robots share count with this
      // robot's own: followers drove along the leaders' trails to find the
      // branches they had left, a third of all metres driven (2026-11-14).
      // Another robot's only with none of its own in the band: the one this
      // robot is least farther from than that robot. 72 of the followers'
      // 96 targets were dead ends, 56 another robot's by route, and neither
      // the frontier's size nor its place told a dead end from a branch
      // (fleet6-integ6-r1, 2026-11-19): the nearest is the cheapest to try.
      constexpr double kOutOfBand = 1e6, kOthers = 1e5;
      // Held back after a stall, until this robot has moved from there.
      const auto heldBack = [&](const Eigen::Vector3d& spot) {
        return std::any_of(coverage_held_back_.begin(), coverage_held_back_.end(),
            [&](const HeldBack& back) {
              return (back.target - spot).head<2>().norm() < kSpentM;
            });
      };
      double best = std::numeric_limits<double>::infinity();
      TargetRefusals refused;
      const auto take = [&](const mgg::CoverageCellId& cell, const Eigen::Vector3d& surface,
                            bool band, double trail_gap, bool shared) {
        if (heldBack(surface)) { ++refused.held_back; return; }
        if (inTroubleSpot(surface)) { ++refused.closed; return; }
        const auto [mine, nearest_other] = routes(surface);
        const bool claimed = peerClaims(surface, mine, 0.0);
        if (coverage_following_ && (!band || claimed)) return;
        const double cost = (band ? 0 : kOutOfBand) +
            (claimed ? kOthers + std::max(0.0, mine - nearest_other) : mine);
        if (cost >= best) return;
        best = cost;
        coverage_target_cell_ = cell;
        coverage_target_position_ = navigation_from_deployment.inverse() *
            (navigation_from_deployment * surface + up);
        coverage_target_reach_m_ = std::max(kFrontierReachM, trail_gap);
        coverage_target_shared_ = shared;
        coverage_target_margin_ = claimed ? std::max(1.0, mine - nearest_other) : -1.0;
      };
      for (const auto& frontier : openFrontiers(current_deployment, &refused))
        take(frontier.cell, frontier.surface, frontier.band, frontier.trail_gap, false);
      const auto driven = peerPoints3D(true), flown = peerPoints3D(false);
      const auto shared_spent = peerSpent();
      const bool own_heights = coverage_visited_z_.size() == coverage_visited_.size();
      const auto sameLevel = [](double z_a, double z_b) {
        return !std::isfinite(z_a) || !std::isfinite(z_b) || std::abs(z_a - z_b) < 3.0;
      };
      for (const auto& surface : peerFrontiers()) {
        const auto cell = coverage_->id(surface, layer);
        if (!cell) continue;
        const double sz = surface.z();
        double own_gap = std::numeric_limits<double>::infinity();
        for (std::size_t i = 0; i < coverage_visited_.size(); ++i)
          if (!own_heights || sameLevel(coverage_visited_z_[i], sz))
            own_gap = std::min(own_gap, (coverage_visited_[i] - surface.head<2>()).norm());
        for (const auto& other : driven)
          if (sameLevel(other.z(), sz))
            own_gap = std::min(own_gap, (other.head<2>() - surface.head<2>()).norm());
        if (own_gap < kViewRangeM) continue;
        double flown_gap = std::numeric_limits<double>::infinity();
        for (const auto& over : flown)
          if (sameLevel(over.z(), sz))
            flown_gap = std::min(flown_gap, (over.head<2>() - surface.head<2>()).norm());
        if (std::any_of(coverage_spent_.begin(), coverage_spent_.end(),
                [&](const Eigen::Vector3d& spot) {
                  return sameLevel(spot.z(), sz) && (spot - surface).head<2>().norm() < kSpentM;
                }) ||
            std::any_of(shared_spent.begin(), shared_spent.end(),
                [&](const Eigen::Vector3d& spot) {
                  return sameLevel(spot.z(), sz) && (spot.head<2>() - surface.head<2>()).norm() < kSpentM;
                })) { ++refused.spent; continue; }
        take(*cell, surface, flown_gap >= mgg::kTrailSeenM, own_gap, true);
      }
      coverage_refused_.reset();
      if (coverage_target_cell_)
        RCLCPP_INFO(get_logger(), "coverage target (%.1f, %.1f): %s%s",
            coverage_target_position_->x(), coverage_target_position_->y(),
            coverage_target_shared_ ? "another robot's frontier"
            : best < kOutOfBand ? "frontier" : "frontier outside the band",
            coverage_target_margin_ > 0 ? ", another robot nearer" : "");
      else coverage_refused_ = refused;
    }
    if (!coverage_target_cell_) return std::nullopt;
    mgg::FrontierCluster cluster;
    cluster.id = coverage_cluster_ids_.emplace(*coverage_target_cell_,
        next_coverage_cluster_id_).first->second;
    if (cluster.id == next_coverage_cluster_id_) ++next_coverage_cluster_id_;
    cluster.owner_robot_id = static_cast<int>(planning_params_.robot_id);
    cluster.position = navigation_from_deployment * *coverage_target_position_;
    const auto observed = coverage_evidence_->cells.find(*coverage_target_cell_);
    cluster.gain = observed == coverage_evidence_->cells.end()
        ? 1 : observed->second.frontier_voxels;
    // Over the robots' trails to the point nearest the target, then the target.
    if (!coverageTrailRoute(cluster.position, route)) {
      geometry_msgs::msg::Point target;
      target.x = cluster.position.x(); target.y = cluster.position.y(); target.z = cluster.position.z();
      route.assign(1, target);
    }
    double route_m = 0;
    Eigen::Vector2d along = current_state_.head<2>();
    for (const auto& point : route) {
      const Eigen::Vector2d next(point.x, point.y);
      route_m += (next - along).norm();
      along = next;
    }
    if (!coverage_progress_ || route_m < coverage_progress_->route_m - kTargetProgressM) {
      const bool commanded = coverage_progress_ && coverage_progress_->commanded;
      coverage_progress_ = TargetProgress{route_m, now_s};
      coverage_progress_->commanded = commanded;
    }
    return cluster;
  }
  const auto source_position = coverageSkeletonPortalPosition(*source);
  if (!source_position) return std::nullopt;
  const double source_attachment = (current_deployment - *source_position).norm();
  struct Candidate {
    mgg::CoverageCellId cell;
    mgg::FrontierCluster cluster;
    mgg::CoveragePortalId portal;
    Eigen::Vector3d point;
    double approach = 0;
    double distance = 0;
    double value_scale = 1;
    bool local = false;
    // Over open floor (the drone's selector rule).
    bool open = true;
  };
  // Read the already-certified viewpoint inventory without changing the
  // selector's cell filter or commitment. Local serviceable cells take
  // precedence over speculative distant representatives.
  std::map<mgg::CoverageCellId, Eigen::Vector3d> local_points;
  if (layer == mgg::CoverageLayer::kAerial && selector_driver_) {
    for (const auto& view : selector_driver_->validatedViewpoints()) {
      const Eigen::Vector3d point = navigation_from_deployment.inverse() * view.state.head<3>();
      const auto cell = coverage_->id(point, layer);
      if (!cell) continue;
      const auto prior = local_points.find(*cell);
      if (prior == local_points.end() ||
          (point - current_deployment).squaredNorm() <
              (prior->second - current_deployment).squaredNorm()) local_points[*cell] = point;
    }
  }
  std::vector<Candidate> candidates;
  const double now_s = now().seconds();
  const auto visited = droneTrail();
  for (const auto& entry : coverage_->cells()) {
    const auto& cell = entry.second;
    if (entry.first.layer != layer ||
        cell.owner != static_cast<int>(planning_params_.robot_id) ||
        !coverage_->retryAvailable(entry.first, robot_params_.coverage_type, now_s) ||
        !cell.work_complete || !cell.has_frontiers ||
        cell.state == mgg::CoverageState::kCovered || cell.state == mgg::CoverageState::kUnreachable)
      continue;
    const auto observed = coverage_evidence_->cells.find(entry.first);
    if (observed == coverage_evidence_->cells.end() || !observed->second.frontier_voxels) continue;
    auto id = coverage_cluster_ids_.find(entry.first);
    if (id == coverage_cluster_ids_.end())
      id = coverage_cluster_ids_.emplace(entry.first, next_coverage_cluster_id_++).first;
    const auto aside = tour_set_aside_.find(id->second);
    if (aside != tour_set_aside_.end()) {
      const double elapsed = now_s - aside->second.at_s;
      if (elapsed >= 0 && elapsed < aside->second.retry_s) continue;
      tour_set_aside_.erase(aside);
    }
    Candidate candidate;
    candidate.cell = entry.first;
    if (layer == mgg::CoverageLayer::kAerial) {
      const Eigen::Vector3d at = navigation_from_deployment * observed->second.target;
      candidate.open = !mgg::groundExplored(*coverage_evidence_, observed->second.target) &&
          std::none_of(visited->begin(), visited->end(), [&](const Eigen::Vector2d& point) {
            return (point - at.head<2>()).norm() < kDroneFrontierSeenM;
          });
    }
    candidate.distance = std::numeric_limits<double>::infinity();
    bool retained = false;
    const auto local = local_points.find(entry.first);
    if (local != local_points.end()) {
      candidate.local = true;
      candidate.point = local->second;
      candidate.portal = *source;
      candidate.distance = (candidate.point - current_deployment).norm();
      candidate.approach = (candidate.point - *source_position).norm();
    }
    // The final approach is optimistic guidance, never a certified edge.
    // Ground columns contain multiple floors; compare measured support rather
    // than free-voxel Z (which may lie anywhere above the surface).
    for (const auto& portal_entry : coverage_skeleton_->portals()) {
      if (candidate.local) break;
      const auto& portal = portal_entry.second;
      if (!portal.active || portal.cell.layer != layer ||
          std::abs(portal.cell.x - entry.first.x) > 1 ||
          std::abs(portal.cell.y - entry.first.y) > 1 ||
          std::abs(portal.cell.z - entry.first.z) > 1) continue;
      const auto reached = distances.find(portal.id);
      const auto position = coverageSkeletonPortalPosition(portal.id);
      if (reached == distances.end() || !position) continue;
      const auto consider = [&](const Eigen::Vector3d& point) {
        const bool committed = coverage_target_cell_ && *coverage_target_cell_ == entry.first &&
            coverage_target_position_ && point == *coverage_target_position_;
        // A self-portal has no passage to retrace. Its retained position
        // can lag the robot when the cell's two portal slots are full.
        const Eigen::Vector3d approach_start = portal.id == *source
            ? current_deployment : *position;
        const double approach = (point - approach_start).norm();
        const double cost = reached->second + approach +
            (portal.id == *source ? 0.0 : source_attachment);
        if ((committed && !retained) || (committed == retained && cost < candidate.distance)) {
          retained = committed;
          candidate.point = point;
          candidate.portal = portal.id;
          candidate.approach = (point - *position).norm();
          candidate.distance = cost;
        }
      };
      consider(observed->second.target);
    }
    if (!std::isfinite(candidate.distance)) continue;
    candidate.cluster.id = id->second;
    candidate.cluster.owner_robot_id = static_cast<int>(planning_params_.robot_id);
    candidate.cluster.position = navigation_from_deployment * candidate.point;
    candidate.cluster.gain = observed->second.frontier_voxels;
    candidate.value_scale = std::max(1.0, std::log1p(candidate.cluster.gain));
    candidates.push_back(candidate);
  }
  // Open floor first; without any, still a target: a drone without one
  // gets no goal at all (the authority recheck in answerDronePlanRequest).
  if (std::any_of(candidates.begin(), candidates.end(),
                  [](const auto& candidate) { return candidate.open; }))
    candidates.erase(std::remove_if(candidates.begin(), candidates.end(),
        [](const auto& candidate) { return !candidate.open; }), candidates.end());
  if (std::any_of(candidates.begin(), candidates.end(),
                  [](const auto& candidate) { return candidate.local; }))
    candidates.erase(std::remove_if(candidates.begin(), candidates.end(),
        [](const auto& candidate) { return !candidate.local; }), candidates.end());
  // Take an explicit peer offer at the next target boundary. Do not
  // interrupt an existing commitment or invent a route to unobserved work.
  if (offered && !coverage_target_cell_ && std::any_of(candidates.begin(), candidates.end(),
      [&](const auto& candidate) { return candidate.cell == *offered; }))
    candidates.erase(std::remove_if(candidates.begin(), candidates.end(),
        [&](const auto& candidate) { return !(candidate.cell == *offered); }), candidates.end());
  // Bound global ordering work; omitted cells remain exploring in the ledger.
  // Always retain the committed cell when it is still eligible.
  std::stable_sort(candidates.begin(), candidates.end(), [&](const auto& a, const auto& b) {
    const bool a_current = a.cluster.id == tour_planner_->target();
    const bool b_current = b.cluster.id == tour_planner_->target();
    if (a_current != b_current) return a_current;
    return a.distance / a.value_scale < b.distance / b.value_scale;
  });
  if (candidates.size() > 64) candidates.resize(64);
  std::vector<mgg::FrontierCluster> clusters;
  for (const auto& candidate : candidates) clusters.push_back(candidate.cluster);
  if (tour_planner_->needsSolve(clusters, ++coverage_tour_revision_,
                                tour_assignment_version_, now_s)) {
    mgg::TourCostMatrix costs;
    costs.between.assign(candidates.size(), std::vector<double>(candidates.size(),
        std::numeric_limits<double>::infinity()));
    for (std::size_t i = 0; i < candidates.size(); ++i) {
      const auto& a = candidates[i];
      costs.from_robot.push_back(a.distance / a.value_scale);
      costs.distance_from_robot.push_back(a.distance);
      costs.between[i][i] = 0;
      const auto& between = coverageSkeletonDistances(a.portal);
      for (std::size_t j = 0; j < i; ++j) {
        const auto& b = candidates[j];
        const auto found = between.find(b.portal);
        if (found != between.end()) {
          const double cost = (found->second + a.approach + b.approach) /
              std::sqrt(a.value_scale * b.value_scale);
          costs.between[i][j] = costs.between[j][i] = cost;
        }
      }
    }
    tour_planner_->solve(clusters, costs, coverage_tour_revision_,
                         tour_assignment_version_, now_s);
  }
  tour_clusters_ = clusters;
  for (const auto& candidate : candidates) {
    if (candidate.cluster.id != tour_planner_->target()) continue;
    coverage_target_cell_ = candidate.cell;
    coverage_target_position_ = candidate.point;
    const auto guidance = coverageSkeletonRoute(*source, candidate.portal);
    if (guidance.status != mgg::CoverageRouteStatus::kReached) return std::nullopt;
    const bool zero_edge = *source == candidate.portal;
    for (const auto& point : guidance.points) {
      if (zero_edge) break;
      const Eigen::Vector3d placed = navigation_from_deployment * point;
      geometry_msgs::msg::Point output;
      output.x = placed.x(); output.y = placed.y(); output.z = placed.z();
      route.push_back(output);
    }
    geometry_msgs::msg::Point target;
    target.x = candidate.cluster.position.x();
    target.y = candidate.cluster.position.y();
    target.z = candidate.cluster.position.z();
    route.push_back(target);
    return candidate.cluster;
  }
  coverage_target_cell_.reset();
  coverage_target_position_.reset();
  return std::nullopt;
}


void PlannerNode::emitCoverageProgress(const std::string& session, bool active, bool complete) {
  if (session.empty()) return;
  const bool fresh_pose = have_odometry_ && std::chrono::duration<double>(
      std::chrono::steady_clock::now() - last_odometry_received_).count() <= odometry_stale_s_;
  bool authoritative = fresh_pose && coverage_ready_ && coverage_evidence_ && mola_map_ &&
      mola_map_->coverageEvidence() == coverage_evidence_;
  std::optional<Eigen::Vector3d> pose;
  if (authoritative) {
    const auto request = mola_map_->activeRequest();
    if (request) pose = request->deployment_from_component *
        request->component_from_navigation * current_state_.head<3>();
    else authoritative = false;
  }
  bool pending = !authoritative;
  const auto layer = robot_params_.type == mgg::RobotType::kGroundRobot
      ? mgg::CoverageLayer::kGround : mgg::CoverageLayer::kAerial;
  if (coverage_) for (const auto& entry : coverage_->cells())
    if (entry.first.layer == layer && !entry.second.retired) pending |= !entry.second.work_complete;
  if (selector_driver_) pending |= !selector_driver_->frontierSnapshot().pending_regions.empty();
  auto payload = mgg::coverageProgressPayload(coverage_.get(), pose,
      robot_params_.coverage_type, authoritative, pending, complete, session, active);
  // Attribution only: what keeps each observed cell of this layer open, as
  // [x, y, z, observed voxels, frontier voxels, ground representatives].
  if (authoritative) {
    auto cells = nlohmann::json::array();
    for (const auto& entry : coverage_evidence_->cells) {
      if (entry.first.layer != layer || cells.size() >= 64) continue;
      cells.push_back({entry.first.x, entry.first.y, entry.first.z,
                       entry.second.observed_voxels, entry.second.frontier_voxels,
                       entry.second.ground_frontiers.size()});
    }
    payload["frontier_cells"] = std::move(cells);
    payload["looked_cells"] = coverage_looked_.size();
    // Trail points known: [this robot's, the other robots' as sent to the local planner].
    payload["visited"] = {coverage_visited_.size(), coverageVisited().size()};
    // Why the last search for a ground target offered none, and what the
    // last selection cost.
    if (coverage_refused_)
      payload["refused"] = {{"held_back", coverage_refused_->held_back},
                            {"closed", coverage_refused_->closed},
                            {"looked", coverage_refused_->looked},
                            {"spent", coverage_refused_->spent}, {"level", coverage_refused_->level}};
    payload["select_ms"] = coverage_select_ms_;
    if (coverage_target_position_)
      payload["target"] = {coverage_target_position_->x(), coverage_target_position_->y()};
  }
  const auto robot = robotIdFromNamespace(get_namespace(), get_name());
  RCLCPP_INFO(get_logger(), "%s", explorationEventLine(
      "coverage_progress", robot, payload, now().seconds()).c_str());
}
}  // namespace mgg_ros
