// Every wall-clock budget of a planning cycle ends at budgetDeadline(): the
// local planners' search, certification and leap budgets, the ground recheck
// slices and the drivers' cycle deadlines. One switch lifts them all.
#ifndef MGG_CORE_PLANNING_BUDGET_H_
#define MGG_CORE_PLANNING_BUDGET_H_

#include <chrono>

namespace mgg {
namespace detail {
/// Set only by liftPlanningBudgets() (mgg_local_replay --no-budgets), before
/// the replay starts; never by a node, so no parameter reaches it.
inline bool planning_budgets_lifted = false;
}  // namespace detail

/// The time a budget of `budget` from now runs out; never once a replay
/// lifted planning budgets, so that a cycle's decisions depend on its inputs
/// only and two builds can be compared cycle by cycle.
inline std::chrono::steady_clock::time_point budgetDeadline(
    std::chrono::duration<double> budget) {
  using Clock = std::chrono::steady_clock;
  if (detail::planning_budgets_lifted) return Clock::time_point::max();
  return Clock::now() + std::chrono::duration_cast<Clock::duration>(budget);
}
}  // namespace mgg
#endif
