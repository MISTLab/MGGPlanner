#include "mgg_core/passed_views.h"

#include <cmath>
#include <limits>

namespace mgg {

PassedViews::Key PassedViews::key(const Eigen::Vector3d& position) {
  return {std::lround(std::floor(position.x() / kCellM)),
          std::lround(std::floor(position.y() / kCellM)),
          std::lround(std::floor(position.z() / kCellM))};
}

void PassedViews::clear() {
  views_.clear();
  shared_.clear();
  stalled_shared_.clear();
  target_.reset();
}

void PassedViews::update(
    const std::vector<Eigen::Vector3d>& open,
    const std::function<bool(const Eigen::Vector3d&)>& settled,
    const std::function<bool(const Eigen::Vector3d&)>& covered) {
  for (auto view = views_.begin(); view != views_.end();) {
    if (!settled(view->second) && !covered(view->second)) {
      ++view;
      continue;
    }
    shared_.erase(view->first);
    view = views_.erase(view);
  }
  for (const auto& view : open)
    if (view.allFinite()) {
      // The drone's own selector offers it: a view it passed, not a place shared.
      const Key at = key(view);
      views_.emplace(at, view);
      shared_.erase(at);
    }
  if (target_ && !views_.count(*target_)) target_.reset();
}

void PassedViews::offerShared(const std::vector<Eigen::Vector3d>& shared) {
  for (const auto& place : shared) {
    if (!place.allFinite()) continue;
    const Key at = key(place);
    if (stalled_shared_.count(at) || !views_.emplace(at, place).second) continue;
    shared_.insert(at);
  }
}

bool PassedViews::hasPreferred(
    const std::function<bool(const Eigen::Vector3d&)>& in_window,
    const std::function<bool(const Eigen::Vector3d&)>& prefer) const {
  for (const auto& [id, view] : views_) {
    if (in_window(view)) continue;
    if (!prefer || prefer(view)) return true;
  }
  return false;
}

std::vector<Eigen::Vector3d> PassedViews::wayBack(
    const FlownGraph& flown, const Eigen::Vector3d& here, double now_s,
    const std::function<bool(const Eigen::Vector3d&)>& in_window,
    const std::function<bool(const Eigen::Vector3d&)>& prefer,
    bool only_preferred) {
  if (flown.empty()) return {};
  const auto reach = flown.distances(here);
  const auto wayTo = [&](const Eigen::Vector3d& view) {
    const std::size_t node = flown.nearest(view);
    return reach[node] + (flown.nodes()[node] - view).norm();
  };
  constexpr double kCoveredPenaltyM = 140.0;
  constexpr double kDepthBias = 0.35;
  constexpr double kSwitchMarginM = 35.0;
  constexpr double kHangarDepthM = 12.0;
  constexpr double kHangarPenaltyM = 250.0;
  const Eigen::Vector3d start = flown.nodes().front();
  const auto scoreOf = [&](const Eigen::Vector3d& view, double way) {
    const double depth = (view - start).norm();
    return way - kDepthBias * depth +
        (prefer && !prefer(view) ? kCoveredPenaltyM : 0.0) +
        (depth < kHangarDepthM ? kHangarPenaltyM : 0.0);
  };
  // Time spent on the selector's goals is not time stalled on this one, and
  // where they took the drone is where its progress is judged from again.
  const bool resumed = now_s - asked_s_ > kAskedS;
  asked_s_ = now_s;
  if (only_preferred && target_ && prefer && !prefer(views_.at(*target_)))
    target_.reset();
  if (target_) {
    const double way = wayTo(views_.at(*target_));
    if (std::isfinite(way) && (resumed || way < target_way_m_ - kProgressM)) {
      target_way_m_ = way;
      target_since_s_ = now_s;
    } else if (!std::isfinite(way) || now_s - target_since_s_ >= kStalledS) {
      if (shared_.erase(*target_)) stalled_shared_.insert(*target_);
      views_.erase(*target_);
      target_.reset();
    }
  }
  std::optional<Key> best_id;
  double best_score = std::numeric_limits<double>::infinity();
  double best_way = std::numeric_limits<double>::infinity();
  for (const auto& [id, view] : views_) {
    if (in_window(view)) continue;
    if (only_preferred && prefer && !prefer(view)) continue;
    const double way = wayTo(view);
    if (!std::isfinite(way)) continue;
    const double score = scoreOf(view, way);
    if (score < best_score) {
      best_score = score;
      best_way = way;
      best_id = id;
    }
  }
  if (!target_) {
    if (!best_id) return {};
    target_ = best_id;
    target_way_m_ = best_way;
    target_since_s_ = now_s;
  } else if (best_id && *best_id != *target_) {
    const Eigen::Vector3d& cur_view = views_.at(*target_);
    const double cur_score = scoreOf(cur_view, wayTo(cur_view));
    if (best_score + kSwitchMarginM < cur_score) {
      target_ = best_id;
      target_way_m_ = best_way;
      target_since_s_ = now_s;
    }
  }
  const Eigen::Vector3d& view = views_.at(*target_);
  auto way = flown.route(here, view);
  way.push_back(view);
  return way;
}

}  // namespace mgg
