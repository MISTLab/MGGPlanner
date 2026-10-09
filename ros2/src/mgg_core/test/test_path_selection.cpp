// Tests for cutting a route back to its last clear pose.

#include <vector>

#include <gtest/gtest.h>

#include "mgg_core/path_selection.h"

namespace {

using mgg::StateVec;

TEST(PullBackToClearViewpoint, RouteEndsAtItsLastClearPose) {
  std::vector<StateVec> route;
  for (int i = 0; i <= 4; ++i) route.emplace_back(0.5 * i, 0.0, 0.0, 0.0);
  // The last metre runs beside a wall.
  const auto clear = [](const StateVec& pose) { return pose.x() < 1.2; };
  ASSERT_TRUE(mgg::pullBackToClearViewpoint(route, clear));
  ASSERT_EQ(route.size(), 3u);
  EXPECT_DOUBLE_EQ(route.back().x(), 1.0);

  // Nothing past the start has room: refused, and the route is kept whole
  // for the caller to report.
  std::vector<StateVec> walled = {StateVec(0.0, 0.0, 0.0, 0.0),
                                  StateVec(0.5, 0.0, 0.0, 0.0)};
  EXPECT_FALSE(mgg::pullBackToClearViewpoint(
      walled, [](const StateVec& pose) { return pose.x() < 0.2; }));
  EXPECT_EQ(walled.size(), 2u);
  std::vector<StateVec> empty;
  EXPECT_FALSE(mgg::pullBackToClearViewpoint(empty, clear));
}

}  // namespace
