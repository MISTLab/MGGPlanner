#include "mgg_core/rolling_ground_search.h"

#include <algorithm>
#include <cmath>
#include <queue>
#include <stdexcept>
#include <utility>

#include "mgg_core/planning_cancellation.h"

namespace mgg {
std::vector<StateVec> GroundGridSearchResult::route(int id) const {
  std::vector<StateVec> out;
  if (id < 0 || static_cast<std::size_t>(id) >= nodes.size() || !nodes[id].settled)
    return out;
  for (std::size_t count = 0; count < nodes.size(); ++count) {
    const auto& node = nodes[id];
    if (!node.settled) return {};
    out.push_back(node.state);
    if (id == 0) {
      std::reverse(out.begin(), out.end());
      return out;
    }
    if (node.parent < 0 || static_cast<std::size_t>(node.parent) >= nodes.size())
      return {};
    id = node.parent;
  }
  return {};  // Never expose a malformed/cyclic predecessor chain.
}

GroundGridSearchResult GroundGridSearch::search(
    const Eigen::AlignedBox3d& window, const StateVec& root,
    const std::optional<StateVec>& goal, const CheckedEdge& checked_edge,
    const GroundGridSearchOptions& options) const {
  const double resolution = options.resolution_m;
  if (window.isEmpty() || !window.min().allFinite() || !window.max().allFinite() ||
      !root.allFinite() || !window.contains(root.head<3>()) ||
      (goal && !goal->allFinite()) || !std::isfinite(max_ground_height_) ||
      !std::isfinite(resolution) || resolution <= 0 ||
      !std::isfinite(options.connection_radius_m) || options.connection_radius_m < 0 ||
      !std::isfinite(options.root_connection_radius_m) || options.root_connection_radius_m < 0 ||
      !checked_edge)
    throw std::invalid_argument("invalid ground grid search inputs");
  const Eigen::Vector2d low = (window.min().head<2>() / resolution).array().ceil();
  const Eigen::Vector2d high = (window.max().head<2>() / resolution).array().floor();
  const Eigen::Vector2d count = (high - low + Eigen::Vector2d::Ones()).cwiseMax(0);
  if (!low.allFinite() || !high.allFinite() || !count.allFinite() ||
      low.cwiseAbs().maxCoeff() > 0x1p52 || high.cwiseAbs().maxCoeff() > 0x1p52 ||
      count.x() > 1000000 || count.y() > 1000000 || count.x() * count.y() > 1000000)
    throw std::invalid_argument("ground grid exceeds bounded window");
  const int width = static_cast<int>(count.x());
  const int height = static_cast<int>(count.y());
  const int cells = width * height;
  GroundGridSearchResult result;
  result.nodes.resize(1 + cells);
  result.nodes[0].state = root;
  result.nodes[0].distance = 0;
  if (goal && window.contains(goal->head<3>())) {
    result.exact_goal_id = static_cast<int>(result.nodes.size());
    result.nodes.emplace_back();
    result.nodes.back().state = *goal;
  }
  using QueueItem = std::pair<double, int>;
  std::priority_queue<QueueItem, std::vector<QueueItem>, std::greater<QueueItem>> queue;
  queue.emplace(0, 0);
  const auto stopped = [&] {
    planningCheckpoint();
    if (std::chrono::steady_clock::now() < options.deadline) return false;
    result.hit_limit = true;
    return true;
  };
  const auto cell = [&](int x, int y) -> int {
    if (x < 0 || y < 0 || x >= width || y >= height) return -1;
    const int id = 1 + y * width + x;
    if (result.nodes[id].settled) return -1;
    const Eigen::Vector2d xy = (low + Eigen::Vector2d(x, y)) * resolution;
    const auto ground = layer_.observedGroundHeight(xy);
    if (!ground) return -1;
    StateVec state;
    state << xy.x(), xy.y(), *ground + max_ground_height_, 0;
    if (!state.allFinite() || !window.contains(state.head<3>())) return -1;
    result.nodes[id].state = state;
    return id;
  };
  const auto relax = [&](int from, int to, bool root_edge) {
    if (to < 0 || result.nodes[to].settled) return;
    const double radius = root_edge ? options.root_connection_radius_m
                                    : options.connection_radius_m;
    if ((result.nodes[to].state - result.nodes[from].state).head<3>().norm() > radius + 1e-9)
      return;
    ++result.checked_edges;
    const auto cost = checked_edge(result.nodes[from].state, result.nodes[to].state, root_edge);
    if (!cost || !std::isfinite(*cost) || *cost < 0) return;
    ++result.admitted_edges;
    const double distance = result.nodes[from].distance + *cost;
    if (distance < result.nodes[to].distance) {
      result.nodes[to].distance = distance;
      result.nodes[to].parent = from;
      queue.emplace(distance, to);
    }
  };
  constexpr int neighbours[8][2] = {
      {-1, -1}, {0, -1}, {1, -1}, {-1, 0}, {1, 0}, {-1, 1}, {0, 1}, {1, 1}};
  while (!queue.empty()) {
    if (stopped()) break;
    const auto [distance, id] = queue.top();
    queue.pop();
    auto& current = result.nodes[id];
    if (current.settled || distance != current.distance) continue;
    if (result.settled_count >= options.max_settled) {
      result.hit_limit = true;
      break;
    }
    current.settled = true;
    ++result.settled_count;
    // Goals are terminal destinations; settling one must not stop alternatives.
    if (result.exact_goal_id && id == *result.exact_goal_id) continue;
    if (id == 0) {
      const double radius = options.root_connection_radius_m;
      // Clamp before integer conversion, including enormous finite radii.
      const auto bound = [&](double value, int count) {
        return static_cast<int>(std::clamp(value, 0.0, double(count)));
      };
      const int x0 = bound(std::ceil((root.x() - radius) / resolution - low.x()), width);
      const int x1 = bound(std::floor((root.x() + radius) / resolution - low.x()) + 1, width);
      const int y0 = bound(std::ceil((root.y() - radius) / resolution - low.y()), height);
      const int y1 = bound(std::floor((root.y() + radius) / resolution - low.y()) + 1, height);
      for (int y = y0; y < y1 && !result.hit_limit; ++y)
        for (int x = x0; x < x1; ++x) {
          if (stopped()) break;
          const int to = cell(x, y);
          if (to >= 0 && (result.nodes[to].state - root).head<3>().norm() <= radius + 1e-9)
            relax(0, to, true);
        }
    } else {
      const int x = (id - 1) % width, y = (id - 1) / width;
      for (const auto& direction : neighbours) {
        if (stopped()) break;
        relax(id, cell(x + direction[0], y + direction[1]), false);
      }
    }
    if (result.hit_limit) break;
    if (result.exact_goal_id) {
      const int goal_id = *result.exact_goal_id;
      const double radius = id == 0 ? options.root_connection_radius_m
                                    : options.connection_radius_m;
      if ((result.nodes[goal_id].state - current.state).head<3>().norm() <= radius + 1e-9)
        relax(id, goal_id, id == 0);
    }
  }
  return result;
}
}  // namespace mgg
