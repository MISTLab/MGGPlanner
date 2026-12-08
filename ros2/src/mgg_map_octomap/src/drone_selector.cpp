#include "mgg_map_octomap/drone_selector.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <stdexcept>
#include <utility>

namespace mgg {
namespace {

constexpr double kPi = 3.14159265358979323846;
/// A pose that moved farther than this factor times v_max times the elapsed
/// time, plus the slack, jumped (teleop, odometry reset).
constexpr double kPoseJumpSpeedFactor = 2.0;
constexpr double kPoseJumpSlackM = 1.0;
/// Rays one cluster's gain work may take per turn before the next cluster
/// needing work gets its turn.
constexpr int kEntrySliceRays = 64;

VoxelKey toKey(const Eigen::Vector3i& v) { return {v.x(), v.y(), v.z()}; }

/// droneViewpoints is deterministic: the same cluster and map inputs give
/// bit-identical states.
bool sameState(const StateVec& a, const StateVec& b) {
  return (a - b).cwiseAbs().maxCoeff() <= 1e-9;
}

bool finitePositive(double v) { return std::isfinite(v) && v > 0; }
bool finiteNonNegative(double v) { return std::isfinite(v) && v >= 0; }

bool sameZones(const NoGoZones& a, const NoGoZones& b) {
  return a.centres() == b.centres() && a.reaches() == b.reaches();
}

}  // namespace

DroneSelector::DroneSelector(const DroneSelectorParams& params,
                             std::function<uint64_t()> allocate_goal_id)
    : params_(params), allocate_goal_id_(std::move(allocate_goal_id)) {
  if (!finiteNonNegative(params.handover_distance_m) ||
      !finiteNonNegative(params.retire_radius_m) ||
      !finitePositive(params.v_max_mps) ||
      !finitePositive(params.yaw_rate_max_rps) ||
      !finitePositive(params.deadline_ms))
    throw std::invalid_argument("DroneSelector: invalid parameters");
}

SelectorReport DroneSelector::cycle(const MapInterface& map,
                                    const MapChange& change,
                                    const StateVec& pose, double now_s,
                                    const std::function<bool()>& expired) {
  // One budget for the whole cycle: once expired, it stays expired.
  bool out = false;
  const std::function<bool()> stop = [&out, &expired] {
    if (!out && expired && expired()) out = true;
    return out;
  };
  const bool valid_pose = pose.allFinite() && std::isfinite(now_s);
  if (!valid_pose || poseJumped(pose, now_s)) commitment_.reset();
  pose_hold_ = valid_pose ? "" : "invalid_pose";
  const StateVec at = valid_pose ? pose : StateVec::Zero();
  resolution_ = map.getResolution();

  applyChange(change);
  checkCommitment(map, at);
  const bool frontiers_first = frontiers_first_;
  frontiers_first_ = !frontiers_first_;
  if (!frontiers_first) work(map, stop);
  const FrontierUpdate update = frontiers_.update(map, change, now_s, stop);
  frontier_pending_ = update.pending_regions;
  frontier_complete_ = update.complete;
  map_revision_ = update.map_revision;
  syncClusters(update);
  // Leftover budget goes to the clusters this update reported.
  work(map, stop);
  pruneRetired();
  checkCommitment(map, at);

  SelectorReport report_out = report(map, at);
  empty_cycles_ = report_out.complete && report_out.status == LocalStatus::kNoLocalTarget
      ? empty_cycles_ + 1 : 0;
  report_out.empty_cycles = empty_cycles_;
  return report_out;
}

SelectorAnswer DroneSelector::answer(const MapInterface& map,
                                     const StateVec& pose, bool continuation,
                                     double now_s) {
  if (!pose.allFinite() || !std::isfinite(now_s)) {
    commitment_.reset();
    pose_hold_ = "invalid_pose";
  } else if (poseJumped(pose, now_s)) {
    commitment_.reset();
    pose_hold_ = "pose_jump";
  }
  const StateVec at = pose.allFinite() ? pose : StateVec::Zero();
  if (pose_hold_.empty()) {
    if (commitment_) {
      const double dist = (commitment_->view.state.head<3>() - pose.head<3>()).norm();
      if (!std::isfinite(commit_best_dist_) || dist < commit_best_dist_ - kCommitProgressM) {
        commit_best_dist_ = dist;
        commit_progress_s_ = now_s;
      } else if (now_s - commit_progress_s_ >= kCommitStalledS) {
        unreached_.push_back(commitment_->view.state.head<3>());
        commitment_.reset();
        commit_best_dist_ = std::numeric_limits<double>::infinity();
      }
    }
    checkCommitment(map, pose);
    if (commitment_ && continuation &&
        (pose.head<3>() - commitment_->view.state.head<3>()).norm() <=
            params_.handover_distance_m) {
      const DroneViewpoint outgoing = commitment_->view;
      retire(entries_.at(outgoing.cluster_id));
      commitment_.reset();
      const Eigen::Vector3d endpoint = outgoing.state.head<3>();
      if (const Candidate* next = best(map, outgoing.state, &endpoint))
        commit(next->view);
    } else if (!commitment_ || !certified(map)) {
      // An unverified commitment is withheld, and never blocks a verified
      // goal elsewhere (C10): that goal replaces it.
      if (const Candidate* next = best(map, pose, nullptr)) commit(next->view);
    }
  }
  SelectorAnswer result;
  if (commitment_ && certified(map)) {
    result.goal = commitment_->view;
    result.goal_id = commitment_->goal_id;
  }
  result.report = report(map, at);
  return result;
}

void DroneSelector::setExclusions(const NoGoZones& scouting,
                                  const NoGoZones& no_go) {
  if (sameZones(scouting, scouting_) && sameZones(no_go, no_go_)) return;
  scouting_ = scouting;
  no_go_ = no_go;
  if (commitment_ && excluded(commitment_->view.state.head<3>()))
    commitment_.reset();
  // Viewpoints now excluded go at once; regeneration finds the ones a
  // removed or smaller zone admits again.
  for (auto& [id, entry] : entries_) {
    auto& candidates = entry.candidates;
    candidates.erase(std::remove_if(candidates.begin(), candidates.end(),
                                    [&](const Candidate& c) {
                                      return excluded(c.view.state.head<3>());
                                    }),
                     candidates.end());
    entry.regenerate = true;
  }
}

void DroneSelector::resetSession() {
  empty_cycles_ = 0;
  // A new session follows a stop or a blocked exploration: a commitment it
  // drops was not reached, and no viewpoint near it is offered again (run
  // fleet10: 37 blocked retries, all to one spot EGO could not reach; a
  // retired cluster's neighbours kept proposing the same viewpoint).
  if (commitment_) unreached_.push_back(commitment_->view.state.head<3>());
  commitment_.reset();
  commit_best_dist_ = std::numeric_limits<double>::infinity();
  travel_.setZero();
  if (retired_.empty()) return;
  retired_.clear();
  for (auto& [id, entry] : entries_) recount(entry);
}

bool DroneSelector::poseJumped(const StateVec& pose, double now_s) {
  bool jumped = false;
  if (last_pose_) {
    const double dt = now_s - last_time_s_;
    const Eigen::Vector3d delta = pose.head<3>() - last_pose_->head<3>();
    const double moved = delta.norm();
    jumped = dt < 0 ||
             moved > kPoseJumpSpeedFactor * params_.v_max_mps * dt +
                         kPoseJumpSlackM;
    if (jumped) {
      travel_.setZero();
    } else if (delta.head<2>().norm() > 0.2 && moved < 4.0) {
      const Eigen::Vector2d dir = delta.head<2>().normalized();
      travel_ = travel_.norm() < 1e-6 ? dir : (0.6 * travel_ + 0.4 * dir).normalized();
    }
  }
  last_pose_ = pose;
  last_time_s_ = now_s;
  return jumped;
}

void DroneSelector::applyChange(const MapChange& change) {
  if (!change.everything && change.boxes.empty()) return;
  for (auto& [id, entry] : entries_) {
    // A viewpoint's dependency holds every query its admission and gain
    // made: a change reaching it withdraws the viewpoint. A change reaching
    // the cluster's admission region may admit new viewpoints.
    bool reached = changeReaches(change, entry.admission);
    auto& candidates = entry.candidates;
    const auto kept = std::remove_if(
        candidates.begin(), candidates.end(), [&](const Candidate& c) {
          return changeReaches(change, c.view.dependency);
        });
    if (kept != candidates.end()) {
      candidates.erase(kept, candidates.end());
      reached = true;
    }
    if (reached) entry.regenerate = true;
  }
}

void DroneSelector::syncClusters(const FrontierUpdate& update) {
  // Cluster IDs describe voxel sets, not the lifetime of a flying goal.
  // Keep only a temporary overlap witness while replacing those sets.
  std::vector<Eigen::Vector3i> committed_voxels;
  if (commitment_) {
    const auto entry = entries_.find(commitment_->view.cluster_id);
    if (entry != entries_.end()) committed_voxels = entry->second.cluster.voxels;
  }
  std::unordered_set<uint64_t> live;
  live.reserve(update.clusters.size());
  for (const DroneCluster& cluster : update.clusters) {
    live.insert(cluster.id);
    const auto it = entries_.find(cluster.id);
    if (it != entries_.end()) {
      const DroneCluster& known = it->second.cluster;
      if (known.voxels.size() == cluster.voxels.size() &&
          known.bounds.min() == cluster.bounds.min() &&
          known.bounds.max() == cluster.bounds.max())
        continue;
      removeEntry(it);
    }
    addEntry(cluster);
  }
  for (auto it = entries_.begin(); it != entries_.end();) {
    if (live.count(it->first)) {
      ++it;
      continue;
    }
    const auto next = std::next(it);
    removeEntry(it);
    it = next;
  }
  if (commitment_ && !entries_.count(commitment_->view.cluster_id)) {
    std::map<uint64_t, std::size_t> overlap;
    for (const auto& voxel : committed_voxels) {
      const auto owner = owner_.find(toKey(voxel));
      if (owner != owner_.end()) ++overlap[owner->second];
    }
    uint64_t successor = 0;
    std::size_t most = 0;
    for (const auto& [id, count] : overlap)
      if (count > most) { successor = id; most = count; }
    if (most) commitment_->view.cluster_id = successor;
  }
}

void DroneSelector::addEntry(const DroneCluster& cluster) {
  Entry entry;
  entry.cluster = cluster;
  for (const Eigen::Vector3i& v : cluster.voxels)
    owner_[toKey(v)] = cluster.id;
  // Viewpoints start within kViewpointRadiusM of the bounds' centre at its
  // height, search for ground down from there, and end at most band_low_m
  // higher; their dwell clearance and overhead reach clearance further.
  const double inf = std::numeric_limits<double>::infinity();
  const double side =
      kViewpointRadiusM + params_.viewpoint.dwell_clearance_m + resolution_;
  const Eigen::Vector3d lo = cluster.bounds.min();
  const Eigen::Vector3d hi = cluster.bounds.max();
  entry.admission = Eigen::AlignedBox3d(
      Eigen::Vector3d(lo.x() - side, lo.y() - side, -inf),
      Eigen::Vector3d(hi.x() + side, hi.y() + side,
                      cluster.bounds.center().z() +
                          params_.viewpoint.band_low_m +
                          params_.viewpoint.dwell_clearance_m + resolution_));
  recount(entry);
  entries_.emplace(cluster.id, std::move(entry));
}

void DroneSelector::removeEntry(std::map<uint64_t, Entry>::iterator it) {
  for (const Eigen::Vector3i& v : it->second.cluster.voxels) {
    const auto owner = owner_.find(toKey(v));
    if (owner != owner_.end() && owner->second == it->first)
      owner_.erase(owner);
  }
  entries_.erase(it);
}

void DroneSelector::work(const MapInterface& map,
                         const std::function<bool()>& stop) {
  // Rounds over the clusters needing work, from a rotating cursor, one
  // bounded slice each: a cluster whose work a change keeps restarting
  // cannot starve the others. A turn that did no work, its budget already
  // spent, leaves the cursor on its cluster.
  for (bool any = true; any;) {
    any = false;
    auto it = entries_.lower_bound(work_cursor_);
    for (std::size_t n = 0; n < entries_.size(); ++n, ++it) {
      if (it == entries_.end()) it = entries_.begin();
      if (!needsWork(it->second)) continue;
      any = true;
      const Turn turn = slice(map, it->second, stop);
      if (turn.worked) work_cursor_ = it->first + 1;
      // A turn always works unless the budget is spent; the second test
      // only guards the loop.
      if (turn.out || !turn.worked) return;
    }
  }
}

DroneSelector::Turn DroneSelector::slice(const MapInterface& map,
                                         Entry& entry,
                                         const std::function<bool()>& stop) {
  Turn turn;
  if (entry.regenerate) {
    if (stop()) {
      turn.out = true;
      return turn;
    }
    generate(map, entry);
    turn.worked = true;
  }
  int rays = 0;
  const std::function<bool()> slice_stop = [&] {
    if (stop()) turn.out = true;
    if (turn.out || rays >= kEntrySliceRays) return true;
    ++rays;
    return false;
  };
  // The committed viewpoint first: its first verified visible voxel
  // certifies the commitment.
  std::vector<Candidate*> order;
  order.reserve(entry.candidates.size());
  for (Candidate& c : entry.candidates)
    if (commitment_ && sameState(c.view.state, commitment_->view.state))
      order.insert(order.begin(), &c);
    else
      order.push_back(&c);
  for (Candidate* c : order) {
    if (c->gain.complete()) continue;
    const bool complete = c->gain.advance(map, params_.viewpoint, slice_stop);
    if (!complete) break;
    c->view.gain = c->gain.visible();
  }
  turn.worked = turn.worked || rays > 0;
  return turn;
}

bool DroneSelector::needsWork(const Entry& entry) {
  if (entry.regenerate) return true;
  for (const Candidate& c : entry.candidates)
    if (!c.gain.complete()) return true;
  return false;
}

void DroneSelector::generate(const MapInterface& map, Entry& entry) {
  std::vector<DroneViewpoint> views = droneViewpoints(
      map, entry.cluster, params_.viewpoint, scouting_, no_go_);
  if (commitment_ && commitment_->view.cluster_id == entry.cluster.id &&
      !excluded(commitment_->view.state.head<3>()) &&
      std::none_of(views.begin(), views.end(), [&](const DroneViewpoint& view) {
        return sameState(view.state, commitment_->view.state);
      }) && droneViewpointAdmissible(map, commitment_->view.state, params_.viewpoint)) {
    // The centroid moved, but the exact flying endpoint can still serve the
    // successor. Recheck its admission and ray gain, never its old score.
    DroneViewpoint view = commitment_->view;
    view.gain = -1;
    view.dependency = entry.cluster.bounds;
    Eigen::Vector3d reach = Eigen::Vector3d::Constant(
        std::max(params_.viewpoint.dwell_clearance_m, params_.viewpoint.gain_range_m));
    reach.z() = std::max(reach.z(), params_.viewpoint.band_high_m + resolution_);
    view.dependency.extend(view.state.head<3>() - reach);
    view.dependency.extend(view.state.head<3>() + reach);
    views.push_back(std::move(view));
  }
  std::vector<Candidate> next;
  next.reserve(views.size());
  for (DroneViewpoint& view : views) {
    // A surviving viewpoint's dependency was not reached: its evaluation,
    // finished or not, still holds.
    const auto kept = std::find_if(
        entry.candidates.begin(), entry.candidates.end(),
        [&](const Candidate& c) {
          return sameState(c.view.state, view.state);
        });
    if (kept != entry.candidates.end()) {
      view.gain = kept->view.gain;
      next.push_back(Candidate{view, std::move(kept->gain)});
    } else {
      next.push_back(Candidate{view, GainEvaluation(view, entry.counted)});
    }
  }
  entry.candidates = std::move(next);
  entry.regenerate = false;
}

void DroneSelector::recount(Entry& entry) {
  DroneCluster counted = entry.cluster;
  if (!retired_.empty()) {
    counted.voxels.clear();
    for (const Eigen::Vector3i& v : entry.cluster.voxels)
      if (!retired_.count(toKey(v))) counted.voxels.push_back(v);
  }
  // The retired set changes in one direction per call, so the count tells
  // whether the targets changed.
  const bool changed = counted.voxels.size() != entry.counted.voxels.size();
  entry.counted = std::move(counted);
  if (!changed) return;
  for (Candidate& c : entry.candidates) {
    c.view.gain = -1;
    c.gain = GainEvaluation(c.view, entry.counted);
  }
}

void DroneSelector::retire(Entry& entry) {
  for (const Eigen::Vector3i& v : entry.cluster.voxels)
    retired_.insert(toKey(v));
  recount(entry);
}

void DroneSelector::pruneRetired() {
  // A retired voxel that is no longer a frontier voxel of any cluster, and
  // not where frontier work is pending, has vanished.
  for (auto it = retired_.begin(); it != retired_.end();) {
    bool keep = owner_.count(*it) > 0;
    if (!keep) {
      const Eigen::Vector3d centre = centerOf(*it, resolution_);
      for (const Eigen::AlignedBox3d& box : frontier_pending_)
        if (box.contains(centre)) {
          keep = true;
          break;
        }
    }
    it = keep ? std::next(it) : retired_.erase(it);
  }
}

void DroneSelector::checkCommitment(const MapInterface& map,
                                    const StateVec& pose) {
  if (!commitment_) return;
  const DroneViewpoint& view = commitment_->view;
  const Eigen::Vector3d position = view.state.head<3>();
  const auto it = entries_.find(view.cluster_id);
  bool valid = it != entries_.end() && !excluded(position) &&
               (!open_ || open_(position)) &&
               map.getVoxelStatus(position) == VoxelStatus::kFree;
  if (valid) {
    const Entry& entry = it->second;
    const auto c = std::find_if(
        entry.candidates.begin(), entry.candidates.end(),
        [&](const Candidate& c) {
          return sameState(c.view.state, view.state);
        });
    // Withdrawn by a change: held until regeneration decides.
    if (c == entry.candidates.end())
      valid = entry.regenerate;
    else if (c->gain.complete() && c->gain.visible() <= 0)
      valid = false;
    else {
      commitment_->view = c->view;
      commitment_->view.gain = c->gain.visible();
    }
  }
  if (!valid) {
    commitment_.reset();
    return;
  }
  if ((pose.head<3>() - position).norm() <= params_.retire_radius_m) {
    retire(it->second);
    commitment_.reset();
  }
}

const DroneSelector::Candidate* DroneSelector::committedCandidate() const {
  if (!commitment_) return nullptr;
  const auto it = entries_.find(commitment_->view.cluster_id);
  if (it == entries_.end()) return nullptr;
  for (const Candidate& c : it->second.candidates)
    if (sameState(c.view.state, commitment_->view.state)) return &c;
  return nullptr;
}

void DroneSelector::setEligibility(std::function<bool(const Eigen::Vector3d&)> eligible) {
  eligible_ = std::move(eligible);
  empty_cycles_ = 0;
  if (commitment_ && eligible_ && !eligible_(commitment_->view.state.head<3>()))
    commitment_.reset();
}

bool DroneSelector::certified(const MapInterface& map) const {
  const Candidate* c = committedCandidate();
  return c && (!eligible_ || eligible_(c->view.state.head<3>())) && c->gain.visible() > 0 && !dependsOnPending(c->view.dependency) &&
         !excluded(c->view.state.head<3>()) &&
         map.getVoxelStatus(c->view.state.head<3>()) == VoxelStatus::kFree;
}

std::vector<DroneViewpoint> DroneSelector::validatedViewpoints(const MapInterface& map) const {
  std::vector<DroneViewpoint> views;
  for (const auto& [id, entry] : entries_) {
    if (entry.regenerate) continue;
    for (const auto& candidate : entry.candidates) {
      if (!candidate.gain.complete() || candidate.gain.visible() <= 0 ||
          dependsOnPending(candidate.view.dependency) ||
          excluded(candidate.view.state.head<3>()) ||
          map.getVoxelStatus(candidate.view.state.head<3>()) != VoxelStatus::kFree)
        continue;
      auto view = candidate.view;
      view.gain = candidate.gain.visible();
      views.push_back(std::move(view));
    }
  }
  return views;
}

void DroneSelector::commit(const DroneViewpoint& view) {
  commitment_ = Commitment{view, allocate_goal_id_ ? allocate_goal_id_() : ++last_goal_id_};
  commit_best_dist_ = std::numeric_limits<double>::infinity();
}

const DroneSelector::Candidate* DroneSelector::best(
    const MapInterface& map, const StateVec& from,
    const Eigen::Vector3d* outgoing) const {
  // Gain per travel time favours the nearest viewpoint, and a chain of 1-3 m
  // goals keeps the drone braking and accelerating. Prefer a goal at least
  // min_goal_distance_m away; nearer ones only when there is none.
  // Never one where a robot has been or is heading (open_): flying back
  // along a trail to the holes and shadows beside it gains nothing.
  for (const double nearest : {params_.min_goal_distance_m, 0.0}) {
    const Candidate* top = nullptr;
    double top_score = 0.0;
    for (const auto& [id, entry] : entries_) {
      for (const Candidate& c : entry.candidates) {
        if (!c.gain.complete() || c.gain.visible() <= 0) continue;
        const Eigen::Vector3d position = c.view.state.head<3>();
        if (eligible_ && !eligible_(position)) continue;
        if (excluded(position)) continue;
        if (open_ && !open_(position)) continue;
        if (outgoing && (position - *outgoing).norm() <= params_.retire_radius_m)
          continue;
        if (dependsOnPending(c.view.dependency)) continue;
        if (map.getVoxelStatus(position) != VoxelStatus::kFree) continue;
        const double distance = (position - from.head<3>()).norm();
        if (distance < nearest) continue;
        const double yaw =
            std::abs(std::remainder(c.view.state[3] - from[3], 2 * kPi));
        double score =
            c.gain.visible() / std::max(0.1, distance / params_.v_max_mps +
                                                 yaw / params_.yaw_rate_max_rps);
        // Forward-momentum bias: prefer continuing along the current travel
        // direction instead of darting back/sideways into small niches.
        const Eigen::Vector2d to_xy = (position - from.head<3>()).head<2>();
        if (travel_.norm() > 1e-6 && to_xy.norm() > 1.0) {
          const double along = to_xy.normalized().dot(travel_.normalized());
          score *= std::exp(-0.6 * (1.0 - along));
          if (along < -0.5) score *= 0.25;
        }
        // Strongly penalize viewpoints over ground already covered by ground peers.
        if (peer_seen_ && peer_seen_(position)) score *= 0.02;
        if (!top || score > top_score) {
          top = &c;
          top_score = score;
        }
      }
    }
    if (top) return top;
  }
  return nullptr;
}

bool DroneSelector::dependsOnPending(
    const Eigen::AlignedBox3d& dependency) const {
  for (const Eigen::AlignedBox3d& box : frontier_pending_)
    if (box.intersects(dependency)) return true;
  return false;
}

bool DroneSelector::excluded(const Eigen::Vector3d& position) const {
  for (const Eigen::Vector3d& at : unreached_)
    if ((position - at).norm() < kUnreachedRadiusM) return true;
  return scouting_.inside(position) || no_go_.inside(position);
}

bool DroneSelector::workPending() const {
  for (const auto& [id, entry] : entries_) {
    if (entry.regenerate) return true;
    for (const Candidate& c : entry.candidates)
      if (!c.gain.complete()) return true;
  }
  return false;
}

SelectorReport DroneSelector::report(const MapInterface& map,
                                     const StateVec& pose) const {
  SelectorReport r;
  r.map_revision = map_revision_;
  r.pending_regions = frontier_pending_;
  bool work_left = false;
  bool frontier_left = false;
  for (const auto& [id, entry] : entries_) {
    r.candidate_count += entry.candidates.size();
    if (!entry.counted.voxels.empty()) frontier_left = true;
    if (entry.regenerate) {
      r.pending_regions.push_back(entry.cluster.bounds);
      work_left = true;
    }
    for (const Candidate& c : entry.candidates)
      if (!c.gain.complete()) {
        r.pending_regions.push_back(c.view.dependency);
        work_left = true;
      }
  }
  r.complete = frontier_complete_ && !work_left;
  r.empty_cycles = empty_cycles_;
  const bool committed = commitment_ && certified(map);
  if (committed) {
    r.goal_id = commitment_->goal_id;
    r.commitment = commitment_->view;
  }
  if (!pose_hold_.empty()) {
    r.status = LocalStatus::kWaitingForMap;
    r.reason = pose_hold_;
  } else if (committed) {
    r.status = LocalStatus::kMoving;
    r.reason = "committed";
  } else if (best(map, pose, nullptr)) {
    r.status = LocalStatus::kMoving;
    r.reason = "candidate";
  } else if (commitment_) {
    r.status = LocalStatus::kWaitingForMap;
    r.reason = "commitment_unverified";
  } else if (!r.complete) {
    r.status = LocalStatus::kWaitingForMap;
    r.reason = "pending";
  } else if (frontier_left) {
    r.status = LocalStatus::kBlocked;
    r.reason = "no_admissible_viewpoint";
  } else {
    // D5: exhaustion is no_local_target, never done by itself.
    r.status = LocalStatus::kNoLocalTarget;
    r.reason = "no_frontier";
  }
  return r;
}

}  // namespace mgg
