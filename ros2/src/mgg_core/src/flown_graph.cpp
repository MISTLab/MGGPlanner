#include "mgg_core/flown_graph.h"

#include <algorithm>
#include <cmath>
#include <limits>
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

}  // namespace mgg
