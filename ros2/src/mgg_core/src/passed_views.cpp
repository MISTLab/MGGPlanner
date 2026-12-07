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

std::vector<Eigen::Vector3d> PassedViews::wayBack(
    const FlownGraph& flown, const Eigen::Vector3d& here, double now_s,
    const std::function<bool(const Eigen::Vector3d&)>& in_window,
    const std::function<bool(const Eigen::Vector3d&)>& prefer) {
  if (flown.empty()) return {};
  const auto reach = flown.distances(here);
  const auto wayTo = [&](const Eigen::Vector3d& view) {
    const std::size_t node = flown.nearest(view);
    return reach[node] + (flown.nodes()[node] - view).norm();
  };
  // Time spent on the selector's goals is not time stalled on this one, and
  // where they took the drone is where its progress is judged from again.
  const bool resumed = now_s - asked_s_ > kAskedS;
  asked_s_ = now_s;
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
  if (!target_) {
    double nearest_pref = std::numeric_limits<double>::infinity();
    std::optional<Key> best_pref;
    double nearest_any = std::numeric_limits<double>::infinity();
    std::optional<Key> best_any;
    for (const auto& [id, view] : views_) {
      if (in_window(view)) continue;
      const double way = wayTo(view);
      if (!std::isfinite(way)) continue;
      if (prefer && prefer(view)) {
        if (way < nearest_pref) nearest_pref = way, best_pref = id;
      }
      if (way < nearest_any) nearest_any = way, best_any = id;
    }
    if (best_pref) {
      target_ = best_pref;
      target_way_m_ = nearest_pref;
    } else if (best_any) {
      target_ = best_any;
      target_way_m_ = nearest_any;
    } else {
      return {};
    }
    target_since_s_ = now_s;
  }
  const Eigen::Vector3d& view = views_.at(*target_);
  auto way = flown.route(here, view);
  way.push_back(view);
  return way;
}

}  // namespace mgg
