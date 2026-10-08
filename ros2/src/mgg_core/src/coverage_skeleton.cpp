#include "mgg_core/coverage_skeleton.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <stdexcept>

namespace mgg {
namespace {
bool adjacent(const CoverageCellId& a, const CoverageCellId& b) {
  // Coordinates produced by CoverageGrid are bounded by 2^61.
  return a.layer == b.layer && std::abs(a.x - b.x) <= 1 &&
         std::abs(a.y - b.y) <= 1 && std::abs(a.z - b.z) <= 1;
}
bool rigid(const Eigen::Isometry3d& t) {
  return t.matrix().allFinite() &&
      t.matrix().row(3).isApprox(Eigen::RowVector4d(0, 0, 0, 1), 1e-9) &&
      (t.linear().transpose() * t.linear()).isApprox(Eigen::Matrix3d::Identity(), 1e-9) &&
      std::abs(t.linear().determinant() - 1) <= 1e-9;
}
}  // namespace

CoverageSkeleton::CoverageSkeleton(CoverageRevision initial, CoverageLayer layer)
    : revision_(initial), layer_(layer), cells_(std::move(initial)) {
  if (layer != CoverageLayer::kGround && layer != CoverageLayer::kAerial)
    throw std::invalid_argument("invalid coverage skeleton layer");
}
bool CoverageSkeleton::current(const CoverageRevision& stamp) const {
  return stamp.deployment_frame == revision_.deployment_frame &&
      stamp.map_epoch == revision_.map_epoch &&
      sameCoverageSolution(stamp, revision_) &&
      stamp.map_revision == revision_.map_revision;
}
std::optional<Eigen::Vector3d> CoverageSkeleton::position(const CoverageAnchor& a) const {
  const auto frame = keyframes_.find(a.keyframe);
  if (frame == keyframes_.end() || !a.local.allFinite()) return std::nullopt;
  const Eigen::Vector3d p = frame->second * a.local;
  if (!p.allFinite()) return std::nullopt;
  return p;
}
bool CoverageSkeleton::chainValid(const std::vector<CoverageAnchor>& samples) const {
  if (samples.empty()) return false;
  std::optional<CoverageCellId> previous;
  for (const auto& sample : samples) {
    const auto p = position(sample);
    const auto cell = p ? cells_.id(*p, layer_) : std::nullopt;
    if (!cell || (previous && !adjacent(*previous, *cell))) return false;
    previous = cell;
  }
  return true;
}

bool CoverageSkeleton::applySolution(const CoverageRevision& stamp, const Keyframes& frames) {
  if (stamp.deployment_frame != revision_.deployment_frame ||
      stamp.map_epoch < revision_.map_epoch ||
      (stamp.map_epoch == revision_.map_epoch &&
       (coverageSolutionRank(stamp) < coverageSolutionRank(revision_) ||
        stamp.map_revision < revision_.map_revision))) return false;
  for (const auto& entry : frames) if (!rigid(entry.second)) return false;
  const bool new_epoch = stamp.map_epoch != revision_.map_epoch;
  if (!new_epoch && sameCoverageSolution(stamp, revision_)) {
    for (const auto& entry : frames) {
      const auto old = keyframes_.find(entry.first);
      if (old != keyframes_.end() && old->second.matrix() != entry.second.matrix())
        return false;
    }
  }
  if (new_epoch) {
    portals_.clear(); edges_.clear(); trail_.clear(); next_portal_ = 1;
  } else {
    for (auto& edge : edges_) {
      for (std::size_t i = 1; edge.valid && i < edge.samples.size(); ++i) {
        const auto a = edge.samples[i - 1].keyframe, b = edge.samples[i].keyframe;
        const auto old_a = keyframes_.find(a), old_b = keyframes_.find(b);
        const auto new_a = frames.find(a), new_b = frames.find(b);
        if (old_a == keyframes_.end() || old_b == keyframes_.end() ||
            new_a == frames.end() || new_b == frames.end()) {
          edge.valid = false;
        } else if (a != b) {
          const Eigen::Isometry3d before = old_a->second.inverse() * old_b->second;
          const Eigen::Isometry3d after = new_a->second.inverse() * new_b->second;
          // Tolerance covers rigid-transform arithmetic roundoff only.
          if (!before.matrix().isApprox(after.matrix(), 1e-9)) edge.valid = false;
        }
      }
    }
  }
  keyframes_ = frames;
  revision_ = stamp;
  std::map<CoverageCellId, unsigned> counts;
  for (auto& entry : portals_) {
    auto& portal = entry.second;
    const auto p = position(portal.anchor);
    const auto cell = p ? cells_.id(*p, layer_) : std::nullopt;
    portal.active = cell && counts[*cell] < 2;
    if (cell) portal.cell = *cell;
    if (portal.active) ++counts[*cell];
  }
  for (auto& edge : edges_)
    if (!portals_.at(edge.from).active || !portals_.at(edge.to).active ||
        !chainValid(edge.samples)) edge.valid = false;
  return true;
}

std::optional<CoveragePortalId> CoverageSkeleton::portal(const CoverageAnchor& anchor) const {
  for (const auto& entry : portals_)
    if (entry.second.active && entry.second.anchor == anchor) return entry.first;
  return std::nullopt;
}

bool CoverageSkeleton::insert(const std::vector<CoverageAnchor>& samples,
                              bool exact_placed_attachment) {
  if (!chainValid(samples)) return false;
  const auto attachment = [&](const CoverageAnchor& anchor) {
    auto known = portal(anchor);
    if (!known && exact_placed_attachment) {
      const auto placed = position(anchor);
      for (const auto& entry : portals_) {
        const auto prior = position(entry.second.anchor);
        if (entry.second.active && prior && placed && *prior == *placed) {
          known = entry.first;
          break;
        }
      }
    }
    return known;
  };
  // One portal at each cell entry, plus the supplied endpoint. Runs within
  // a cell stay as edge geometry. Existing portals visited by the input also
  // split edges, permitting joins only where the supplied route actually goes.
  std::vector<std::size_t> selected{0};
  auto previous_cell = cells_.id(*position(samples.front()), layer_);
  for (std::size_t i = 1; i < samples.size(); ++i) {
    const auto cell = cells_.id(*position(samples[i]), layer_);
    if (!(*cell == *previous_cell) || attachment(samples[i])) selected.push_back(i);
    previous_cell = cell;
  }
  if (selected.back() != samples.size() - 1) selected.push_back(samples.size() - 1);
  std::map<CoverageCellId, unsigned> counts;
  for (const auto& entry : portals_) if (entry.second.active) ++counts[entry.second.cell];
  std::map<CoveragePortalId, CoveragePortal> additions;
  auto next = next_portal_;
  std::vector<CoveragePortalId> ids;
  for (const auto index : selected) {
    const auto& anchor = samples[index];
    auto known = attachment(anchor);
    if (!known) for (const auto& entry : additions)
      if (entry.second.anchor == anchor) { known = entry.first; break; }
    if (known) { ids.push_back(*known); continue; }
    const auto cell = *cells_.id(*position(anchor), layer_);
    if (counts[cell] >= 2 || next == std::numeric_limits<CoveragePortalId>::max()) return false;
    ++counts[cell];
    const auto id = next++;
    additions.emplace(id, CoveragePortal{id, anchor, cell, true});
    ids.push_back(id);
  }
  // No mutation before every attachment fits; a rejected route cannot leave
  // a partial new connection. Repeated certified submissions revalidate edges.
  portals_.insert(additions.begin(), additions.end());
  next_portal_ = next;
  for (std::size_t i = 1; i < selected.size(); ++i) {
    if (ids[i - 1] == ids[i]) continue;
    std::vector<CoverageAnchor> geometry(samples.begin() + selected[i - 1],
                                         samples.begin() + selected[i] + 1);
    // Coincident samples may be expressed under a different keyframe. Keep
    // both anchors at that exact point so relative corrections revoke this
    // attachment instead of silently moving a route endpoint off its portal.
    const auto& from_anchor = portals_.at(ids[i - 1]).anchor;
    const auto& to_anchor = portals_.at(ids[i]).anchor;
    if (!(geometry.front() == from_anchor)) geometry.insert(geometry.begin(), from_anchor);
    if (!(geometry.back() == to_anchor)) geometry.push_back(to_anchor);
    auto old = std::find_if(edges_.begin(), edges_.end(), [&](const Edge& edge) {
      return edge.from == ids[i - 1] && edge.to == ids[i] && edge.samples == geometry;
    });
    if (old == edges_.end()) edges_.push_back({ids[i - 1], ids[i], std::move(geometry), true});
    else old->valid = true;
  }
  return true;
}

bool CoverageSkeleton::addCertifiedRoute(const std::vector<CoverageAnchor>& samples,
                                         const CoverageRevision& stamp) {
  return current(stamp) && insert(samples, true);
}
CoverageTrailInsert CoverageSkeleton::appendTrail(const std::vector<CoverageAnchor>& samples,
                                                  const CoverageRevision& stamp) {
  if (!current(stamp) || !chainValid(samples) ||
      (!trail_.empty() && !(trail_.back() == samples.front()))) return {};
  // If dense breadcrumbs exceeded the cell's portal cap, reconnect at the
  // last actual portal along that same recorded trail, retaining all samples
  // in between. This never invents a shortcut inside the cell.
  std::vector<CoverageAnchor> attachment = samples;
  if (!trail_.empty() && !portal(samples.front())) {
    auto first = trail_.size();
    while (first > 0 && !portal(trail_[first - 1])) --first;
    if (first > 0) {
      attachment.assign(trail_.begin() + first - 1, trail_.end());
      attachment.insert(attachment.end(), samples.begin() + 1, samples.end());
    }
  }
  const bool skeleton_added = insert(attachment);
  const auto skip = trail_.empty() ? 0 : 1;
  trail_.insert(trail_.end(), samples.begin() + skip, samples.end());
  return {true, skeleton_added};
}

CoverageRoute CoverageSkeleton::placed(std::vector<CoverageAnchor> anchors) const {
  CoverageRoute out;
  if (anchors.empty()) return out;
  for (const auto& anchor : anchors) {
    const auto p = position(anchor);
    if (!p) { out.status = CoverageRouteStatus::kMissingAnchor; out.points.clear(); return out; }
    out.points.push_back(*p);
  }
  out.anchors = std::move(anchors);
  out.status = CoverageRouteStatus::kReached;
  return out;
}
CoverageRoute CoverageSkeleton::routeHome() const {
  return placed(std::vector<CoverageAnchor>(trail_.rbegin(), trail_.rend()));
}
CoverageSkeleton::SearchResult CoverageSkeleton::search(CoveragePortalId from) const {
  SearchResult result;
  const auto start = portals_.find(from);
  if (start == portals_.end() || !start->second.active) return result;
  using Link = std::tuple<CoveragePortalId, double, std::size_t>;
  std::map<CoveragePortalId, std::vector<Link>> adjacency;
  for (std::size_t i = 0; i < edges_.size(); ++i) {
    const auto& edge = edges_[i];
    if (!edge.valid) continue;
    double length = 0;
    for (std::size_t j = 1; j < edge.samples.size(); ++j)
      length += (*position(edge.samples[j]) - *position(edge.samples[j - 1])).norm();
    if (!std::isfinite(length)) continue;
    adjacency[edge.from].emplace_back(edge.to, length, i);
    adjacency[edge.to].emplace_back(edge.from, length, i);
  }
  using Item = std::pair<double, CoveragePortalId>;
  std::priority_queue<Item, std::vector<Item>, std::greater<Item>> queue;
  result.distance[from] = 0;
  queue.emplace(0, from);
  while (!queue.empty()) {
    const auto [cost, id] = queue.top(); queue.pop();
    if (cost != result.distance.at(id)) continue;
    const auto links = adjacency.find(id);
    if (links == adjacency.end()) continue;
    for (const auto& [next, length, edge] : links->second) {
      const double candidate = cost + length;
      if (!std::isfinite(candidate)) continue;
      const auto old = result.distance.find(next);
      if (old == result.distance.end() || candidate < old->second) {
        result.distance[next] = candidate;
        result.parent[next] = {id, edge};
        queue.emplace(candidate, next);
      }
    }
  }
  return result;
}
std::map<CoveragePortalId, double> CoverageSkeleton::distances(CoveragePortalId from) const {
  return search(from).distance;
}
CoverageRoute CoverageSkeleton::route(CoveragePortalId from, CoveragePortalId to) const {
  const auto goal = portals_.find(to);
  if (goal == portals_.end() || !goal->second.active) return {};
  const auto found = search(from);
  if (!found.distance.count(to)) return {};
  std::vector<CoverageAnchor> reversed{goal->second.anchor};
  for (auto id = to; id != from;) {
    const auto step = found.parent.at(id);
    const auto& edge = edges_[step.second];
    if (edge.to == id)
      reversed.insert(reversed.end(), edge.samples.rbegin() + 1, edge.samples.rend());
    else
      reversed.insert(reversed.end(), edge.samples.begin() + 1, edge.samples.end());
    id = step.first;
  }
  std::reverse(reversed.begin(), reversed.end());
  return placed(std::move(reversed));
}
}  // namespace mgg
