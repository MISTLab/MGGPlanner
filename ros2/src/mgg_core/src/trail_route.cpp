#include "mgg_core/trail_route.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace mgg {
namespace {

double planar(const Eigen::Vector3d& a, const Eigen::Vector3d& b) {
  return (a.head<2>() - b.head<2>()).norm();
}

// NaN heights compare false: an unknown height is on every level.
bool sameLevel(const Eigen::Vector3d& a, const Eigen::Vector3d& b) {
  return !(std::abs(a.z() - b.z()) > kTrailLevelM);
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

}  // namespace mgg
