#include "mgg_core/rolling_ground_search.h"

#include <algorithm>
#include <cmath>
#include <queue>
#include <stdexcept>
#include <tuple>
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
  result.nodes[0].heading = root[3];
  if (goal && window.contains(goal->head<3>())) {
    result.exact_goal_id = static_cast<int>(result.nodes.size());
    result.nodes.emplace_back();
    result.nodes.back().state = *goal;
  }
  const auto heuristic = [&](const StateVec& s) -> double {
    return options.heuristic_target
        ? (s.head<2>() - *options.heuristic_target).norm()
        : 0.0;
  };
  using QueueItem = std::tuple<double, double, int>;
  std::priority_queue<QueueItem, std::vector<QueueItem>, std::greater<QueueItem>> queue;
  queue.emplace(heuristic(root), 0.0, 0);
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
    // A reached cell keeps where it was reached, beside its grid point or not.
    if (result.nodes[id].parent < 0) result.nodes[id].state = state;
    return id;
  };
  const auto check = [&](int from, const StateVec& to,
                         bool root_edge) -> std::optional<double> {
    const double radius = root_edge ? options.root_connection_radius_m
                                    : options.connection_radius_m;
    if ((to - result.nodes[from].state).head<3>().norm() > radius + 1e-9)
      return std::nullopt;
    ++result.checked_edges;
    const auto cost = checked_edge(result.nodes[from].state, to, root_edge);
    if (!cost || !std::isfinite(*cost) || *cost < 0) return std::nullopt;
    ++result.admitted_edges;
    return cost;
  };
  const auto relax = [&](int from, int to, bool root_edge, bool allow_nudge) {
    if (to < 0 || result.nodes[to].settled) return;
    auto& node = result.nodes[to];
    auto cost = check(from, node.state, root_edge);
    // A cell nothing has reached yet may stand beside its grid point, across
    // the edge: in a tube the lane where the body fits is narrower than the
    // grid, and the robot stopped at a SubT tube's mouth (2026-10-25).
    // Steps of an eighth: a bend's lane missed by 1 cm at a quarter
    // (2026-10-26).
    if (!cost && allow_nudge && node.parent < 0 &&
        (!root_edge || options.nudge_root_edges) &&
        !(result.exact_goal_id && to == *result.exact_goal_id) &&
        (node.state - root).head<2>().norm() <= options.nudge_radius_m) {
      const Eigen::Vector2d along =
          (node.state - result.nodes[from].state).head<2>().normalized();
      const Eigen::Vector2d across(-along.y(), along.x());
      const auto at = [&](double offset) -> std::optional<StateVec> {
        const Eigen::Vector2d xy = node.state.head<2>() + offset * resolution * across;
        const auto ground = layer_.observedGroundHeight(xy);
        if (!ground) return std::nullopt;
        StateVec state;
        state << xy.x(), xy.y(), *ground + max_ground_height_, 0;
        if (!state.allFinite() || !window.contains(state.head<3>())) return std::nullopt;
        return state;
      };
      // On fine grids (<= 0.25 m), quarter-cell steps already provide ~5 cm
      // lateral resolution (matching eighth-cell steps on 0.40 m grids), while
      // quartering worst-case wall-adjacent edge checks during fine retries.
      static constexpr double kCoarseOffsets[8] = {
          .125, -.125, .25, -.25, .375, -.375, .5, -.5};
      static constexpr double kFineOffsets[2] = {.25, -.25};
      const bool fine_nudge = resolution <= 0.25 + 1e-9;
      const double* offsets = fine_nudge ? kFineOffsets : kCoarseOffsets;
      const std::size_t offset_count = fine_nudge ? 2 : 8;
      const double nudge_step = fine_nudge ? 0.25 : 0.125;
      for (std::size_t oi = 0; oi < offset_count; ++oi) {
        const double offset = offsets[oi];
        const auto state = at(offset);
        if (!state || !(cost = check(from, *state, root_edge))) continue;
        // The first place admitted is the one nearest what refused the grid
        // point; the cell stands mid-way along the run admitted beyond it,
        // where a lane's next cell can follow (2026-10-26).
        std::vector<std::pair<StateVec, double>> run{{*state, *cost}};
        for (double next = offset + std::copysign(nudge_step, offset);
             std::abs(next) <= .5 + 1e-9;
             next += std::copysign(nudge_step, offset)) {
          const auto beyond = at(next);
          const auto beyond_cost = beyond ? check(from, *beyond, root_edge) : std::nullopt;
          if (!beyond_cost) break;
          run.emplace_back(*beyond, *beyond_cost);
        }
        node.state = run[run.size() / 2].first;
        cost = run[run.size() / 2].second;
        break;
      }
    }
    if (!cost) return;
    // A step of no length (to the cell under the root) keeps its direction.
    const auto& parent = result.nodes[from];
    const Eigen::Vector2d step = (node.state - parent.state).head<2>();
    double heading = parent.heading, turn = 0;
    if (step.squaredNorm() > 1e-12) {
      heading = std::atan2(step.y(), step.x());
      turn = std::abs(std::remainder(heading - parent.heading, 2 * M_PI));
    }
    const double distance = parent.distance + *cost + options.turn_cost_m_per_rad * turn;
    if (distance < node.distance) {
      node.distance = distance;
      node.parent = from;
      node.heading = heading;
      queue.emplace(distance + heuristic(node.state), distance, to);
    }
  };
  constexpr int neighbours[8][2] = {
      {-1, -1}, {0, -1}, {1, -1}, {-1, 0}, {1, 0}, {-1, 1}, {0, 1}, {1, 1}};
  constexpr int knight_neighbours[8][2] = {
      {-2, -1}, {-2, 1}, {2, -1}, {2, 1}, {-1, -2}, {1, -2}, {-1, 2}, {1, 2}};
  const bool use_knights =
      options.sixteen_connected &&
      std::hypot(2.0, 1.0) * resolution <= options.connection_radius_m + 1e-9;
  const bool nudge_cells = resolution > 0.15 + 1e-9;
  const double root_nudge_radius =
      resolution <= 0.25 + 1e-9 ? std::max(0.35, 1.5 * resolution)
                                : std::max(0.65, 1.5 * resolution);
  bool goal_settled = false;
  std::size_t settled_after_goal = 0;
  while (!queue.empty()) {
    if (stopped()) break;
    const auto [priority, distance, id] = queue.top();
    (void)priority;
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
    if (result.exact_goal_id && id == *result.exact_goal_id) {
      goal_settled = true;
      continue;
    }
    if (goal_settled && options.stop_after_goal_settled > 0 &&
        ++settled_after_goal >= options.stop_after_goal_settled) {
      break;
    }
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
          if (to < 0) continue;
          const double d = (result.nodes[to].state - root).head<3>().norm();
          if (d <= radius + 1e-9)
            relax(0, to, true, nudge_cells && d <= root_nudge_radius + 1e-9);
        }
    } else {
      const int x = (id - 1) % width, y = (id - 1) / width;
      for (const auto& direction : neighbours) {
        if (stopped()) break;
        relax(id, cell(x + direction[0], y + direction[1]), false, nudge_cells);
      }
      if (use_knights && !result.hit_limit) {
        for (const auto& direction : knight_neighbours) {
          if (stopped()) break;
          relax(id, cell(x + direction[0], y + direction[1]), false, false);
        }
      }
    }
    if (result.hit_limit) break;
    if (result.exact_goal_id) {
      const int goal_id = *result.exact_goal_id;
      const double radius = id == 0 ? options.root_connection_radius_m
                                    : options.connection_radius_m;
      if ((result.nodes[goal_id].state - current.state).head<3>().norm() <= radius + 1e-9)
        relax(id, goal_id, id == 0, false);
    }
  }
  return result;
}
}  // namespace mgg
