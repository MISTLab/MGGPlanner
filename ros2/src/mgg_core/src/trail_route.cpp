#include "mgg_core/trail_route.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <utility>

namespace mgg {
namespace {

double planar(const Eigen::Vector3d& a, const Eigen::Vector3d& b) {
  return (a.head<2>() - b.head<2>()).norm();
}

// NaN heights compare false: an unknown height is on every level.
bool sameLevel(const Eigen::Vector3d& a, const Eigen::Vector3d& b) {
  return !(std::abs(a.z() - b.z()) > kTrailLevelM);
}

// A grid bucket's key from its column and row.
std::int64_t gridKey(std::int64_t x, std::int64_t y) {
  return static_cast<std::int64_t>((static_cast<std::uint64_t>(x) << 32) ^
                                   (static_cast<std::uint64_t>(y) & 0xffffffffu));
}

}  // namespace

std::vector<Eigen::Vector3d> trailRoute(const std::vector<Trail>& trails,
                                        const Eigen::Vector3d& robot,
                                        const Eigen::Vector3d& goal,
                                        const NoGoZones& zones, double step,
                                        double reach) {
  constexpr double kInf = std::numeric_limits<double>::infinity();
  std::vector<Eigen::Vector3d> nodes;
  std::vector<bool> follows;  // The point after its predecessor on one trail.
  for (const auto& trail : trails)
    for (std::size_t i = 0; i < trail.size(); ++i) {
      nodes.push_back(trail[i]);
      follows.push_back(i > 0);
    }
  if (nodes.empty()) return {};
  const double along = 2.5 * step, across = 1.25 * step;
  // The point nearest `to`, on its level when any point is.
  const auto nearest = [&](const Eigen::Vector3d& to) {
    int best = -1;
    bool best_level = false;
    for (std::size_t i = 0; i < nodes.size(); ++i) {
      const bool level = sameLevel(nodes[i], to);
      if (best < 0 || (level && !best_level) ||
          (level == best_level && planar(nodes[i], to) < planar(nodes[best], to))) {
        best = int(i);
        best_level = level;
      }
    }
    return std::size_t(best);
  };
  const std::size_t to = nearest(goal);
  // Dijkstra without a queue: a few thousand points at most, once a second.
  // Each point keeps the zones its cheapest way from the robot still leaves.
  std::vector<double> cost(nodes.size(), kInf);
  std::vector<int> parent(nodes.size(), -1);
  std::vector<bool> done(nodes.size(), false);
  std::vector<NoGoZones::Departing> leaving(nodes.size());
  const auto relax = [&](const Eigen::Vector3d& from, NoGoZones::Departing zones_left,
                         double so_far, int via, std::size_t next) {
    const double through = so_far + planar(from, nodes[next]);
    if (through >= cost[next] || !zones.step(from, nodes[next], zones_left)) return;
    cost[next] = through;
    parent[next] = via;
    leaving[next] = std::move(zones_left);
  };
  const std::size_t join = nearest(robot);
  if (!sameLevel(nodes[join], robot) || planar(nodes[join], robot) > reach) return {};
  const auto standing = zones.departing(robot);
  relax(robot, standing, 0, -1, join);
  for (std::size_t i = 0; i < nodes.size(); ++i)
    if (i != join && sameLevel(nodes[i], robot) && planar(nodes[i], robot) <= across)
      relax(robot, standing, 0, -1, i);
  for (;;) {
    int at = -1;
    for (std::size_t i = 0; i < nodes.size(); ++i)
      if (!done[i] && std::isfinite(cost[i]) && (at < 0 || cost[i] < cost[at])) at = int(i);
    if (at < 0 || std::size_t(at) == to) break;
    done[at] = true;
    for (std::size_t next = 0; next < nodes.size(); ++next) {
      if (done[next]) continue;
      const bool consecutive = (next == std::size_t(at) + 1 && follows[next]) ||
                               (std::size_t(at) == next + 1 && follows[at]);
      const double gap = planar(nodes[at], nodes[next]);
      if (consecutive ? gap > along : gap > across || !sameLevel(nodes[at], nodes[next]))
        continue;
      relax(nodes[at], leaving[at], cost[at], at, next);
    }
  }
  if (!std::isfinite(cost[to])) return {};
  std::vector<Eigen::Vector3d> route;
  for (int at = int(to); at >= 0; at = parent[at]) route.push_back(nodes[at]);
  std::reverse(route.begin(), route.end());
  return route;
}

TrailGraph::TrailGraph(const std::vector<Trail>& trails, double step) : cell_(1.25 * step) {
  const double along = 2.5 * step, across = 1.25 * step;
  for (const auto& trail : trails) {
    for (std::size_t i = 0; i < trail.size(); ++i) {
      const std::size_t at = nodes_.size();
      nodes_.push_back(trail[i]);
      links_.emplace_back();
      grid_[gridKey(std::int64_t(std::floor(trail[i].x() / cell_)),
                    std::int64_t(std::floor(trail[i].y() / cell_)))].push_back(at);
      if (i == 0) continue;
      const double gap = planar(trail[i - 1], trail[i]);
      if (gap > along) continue;
      links_[at - 1].push_back({at, gap});
      links_[at].push_back({at - 1, gap});
    }
  }
  for (std::size_t a = 0; a < nodes_.size(); ++a)
    for (const std::size_t b : within(nodes_[a], across))
      if (b > a && sameLevel(nodes_[a], nodes_[b])) {
        const double gap = planar(nodes_[a], nodes_[b]);
        links_[a].push_back({b, gap});
        links_[b].push_back({a, gap});
      }
}

std::vector<std::size_t> TrailGraph::within(const Eigen::Vector3d& at, double radius) const {
  std::vector<std::size_t> found;
  const auto x0 = std::int64_t(std::floor((at.x() - radius) / cell_)),
             x1 = std::int64_t(std::floor((at.x() + radius) / cell_)),
             y0 = std::int64_t(std::floor((at.y() - radius) / cell_)),
             y1 = std::int64_t(std::floor((at.y() + radius) / cell_));
  for (auto x = x0; x <= x1; ++x)
    for (auto y = y0; y <= y1; ++y) {
      const auto bucket = grid_.find(gridKey(x, y));
      if (bucket == grid_.end()) continue;
      for (const std::size_t i : bucket->second)
        if (planar(nodes_[i], at) <= radius) found.push_back(i);
    }
  return found;
}

std::vector<double> TrailGraph::lengthsFrom(const Eigen::Vector3d& from, double reach) const {
  constexpr double kInf = std::numeric_limits<double>::infinity();
  std::vector<double> length(nodes_.size(), kInf);
  using Item = std::pair<double, std::size_t>;
  std::priority_queue<Item, std::vector<Item>, std::greater<Item>> open;
  std::size_t nearest = nodes_.size();
  for (const std::size_t i : within(from, reach)) {
    if (!sameLevel(nodes_[i], from)) continue;
    const double gap = planar(nodes_[i], from);
    if (nearest == nodes_.size() || gap < planar(nodes_[nearest], from)) nearest = i;
    if (gap <= cell_ && gap < length[i]) open.push({length[i] = gap, i});
  }
  if (open.empty() && nearest < nodes_.size())
    open.push({length[nearest] = planar(nodes_[nearest], from), nearest});
  while (!open.empty()) {
    const auto [so_far, at] = open.top();
    open.pop();
    if (so_far > length[at]) continue;
    for (const auto& [next, gap] : links_[at])
      if (so_far + gap < length[next]) open.push({length[next] = so_far + gap, next});
  }
  return length;
}

double TrailGraph::lengthTo(const std::vector<double>& lengths, const Eigen::Vector3d& goal,
                            double reach) const {
  std::size_t nearest = nodes_.size();
  for (const std::size_t i : within(goal, reach))
    if (sameLevel(nodes_[i], goal) &&
        (nearest == nodes_.size() || planar(nodes_[i], goal) < planar(nodes_[nearest], goal)))
      nearest = i;
  return nearest == nodes_.size() ? std::numeric_limits<double>::infinity()
                                  : lengths[nearest] + planar(nodes_[nearest], goal);
}

}  // namespace mgg
