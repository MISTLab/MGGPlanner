#include "mgg_core/flown_graph.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <queue>
#include <utility>

namespace mgg {

void FlownGraph::clear() {
  nodes_.clear();
  links_.clear();
  at_ = 0;
}

std::size_t FlownGraph::nearest(const Eigen::Vector3d& position) const {
  std::size_t best = 0;
  double best_gap = std::numeric_limits<double>::infinity();
  for (std::size_t i = 0; i < nodes_.size(); ++i) {
    const double gap = (nodes_[i] - position).squaredNorm();
    if (gap < best_gap) best = i, best_gap = gap;
  }
  return best;
}

void FlownGraph::add(const Eigen::Vector3d& position) {
  if (!position.allFinite()) return;
  if (nodes_.empty()) {
    nodes_.push_back(position);
    links_.emplace_back();
    at_ = 0;
    return;
  }
  const bool flown = (nodes_[at_] - position).norm() <= kGapM;
  std::size_t next = nearest(position);
  if ((nodes_[next] - position).norm() >= kStepM) {
    next = nodes_.size();
    nodes_.push_back(position);
    links_.emplace_back();
  }
  if (flown && next != at_ &&
      std::find(links_[at_].begin(), links_[at_].end(), next) == links_[at_].end()) {
    links_[at_].push_back(next);
    links_[next].push_back(at_);
  }
  at_ = next;
}

void FlownGraph::addTrail(const std::vector<Eigen::Vector3d>& trail,
                          double bridge_m, double max_step_m) {
  const std::size_t existing = nodes_.size();
  const auto link = [&](std::size_t a, std::size_t b) {
    if (a == b) return;
    if (std::find(links_[a].begin(), links_[a].end(), b) == links_[a].end()) {
      links_[a].push_back(b);
      links_[b].push_back(a);
    }
  };
  std::optional<std::size_t> prev;
  for (const auto& position : trail) {
    if (!position.allFinite()) {
      prev.reset();
      continue;
    }
    std::size_t next = 0;
    if (nodes_.empty()) {
      nodes_.push_back(position);
      links_.emplace_back();
      next = 0;
    } else {
      next = nearest(position);
      if ((nodes_[next] - position).norm() >= kStepM) {
        next = nodes_.size();
        nodes_.push_back(position);
        links_.emplace_back();
      }
    }
    if (prev && (nodes_[*prev] - nodes_[next]).norm() <= max_step_m) link(*prev, next);
    if (existing > 0 && bridge_m > 0.0) {
      const double bridge_sq = bridge_m * bridge_m;
      for (std::size_t i = 0; i < existing; ++i) {
        if ((nodes_[i] - nodes_[next]).squaredNorm() <= bridge_sq) link(i, next);
      }
    }
    prev = next;
  }
}

std::vector<int> FlownGraph::search(std::size_t from, std::vector<double>& cost) const {
  cost.assign(nodes_.size(), std::numeric_limits<double>::infinity());
  std::vector<int> parent(nodes_.size(), -1);
  using Entry = std::pair<double, std::size_t>;
  std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> open;
  cost[from] = 0;
  open.push({0.0, from});
  while (!open.empty()) {
    const auto [reached, i] = open.top();
    open.pop();
    if (reached > cost[i]) continue;
    for (const std::size_t j : links_[i]) {
      const double through = reached + (nodes_[i] - nodes_[j]).norm();
      if (through >= cost[j]) continue;
      cost[j] = through;
      parent[j] = static_cast<int>(i);
      open.push({through, j});
    }
  }
  return parent;
}

std::vector<double> FlownGraph::distances(const Eigen::Vector3d& from) const {
  std::vector<double> cost;
  if (!nodes_.empty()) search(nearest(from), cost);
  return cost;
}

std::vector<Eigen::Vector3d> FlownGraph::route(const Eigen::Vector3d& from,
                                               const Eigen::Vector3d& to) const {
  std::vector<Eigen::Vector3d> way;
  if (nodes_.empty()) return way;
  std::vector<double> cost;
  const std::size_t start = nearest(from), end = nearest(to);
  const auto parent = search(start, cost);
  if (!std::isfinite(cost[end])) return way;
  for (int i = static_cast<int>(end); i >= 0; i = parent[i]) way.push_back(nodes_[i]);
  std::reverse(way.begin(), way.end());
  return way;
}

std::vector<Eigen::Vector3d> FlownGraph::routeClosestReachable(
    const Eigen::Vector3d& from, const Eigen::Vector3d& to) const {
  std::vector<Eigen::Vector3d> way;
  if (nodes_.empty()) return way;
  std::vector<double> cost;
  const std::size_t start = nearest(from);
  const auto parent = search(start, cost);
  std::size_t best = start;
  double best_sq = (nodes_[start] - to).squaredNorm();
  double best_cost = 0.0;
  for (std::size_t i = 0; i < nodes_.size(); ++i) {
    if (!std::isfinite(cost[i])) continue;
    const double sq = (nodes_[i] - to).squaredNorm();
    if (sq + 1e-9 < best_sq ||
        (std::abs(sq - best_sq) <= 1e-9 && cost[i] < best_cost)) {
      best = i;
      best_sq = sq;
      best_cost = cost[i];
    }
  }
  for (int i = static_cast<int>(best); i >= 0; i = parent[i]) way.push_back(nodes_[i]);
  std::reverse(way.begin(), way.end());
  return way;
}

}  // namespace mgg
