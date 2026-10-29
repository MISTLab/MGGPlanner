#include <gtest/gtest.h>

#include "local_planner_fixture.h"
using namespace mgg;
TEST(RecentTrack, ReverseBoundAndPermission) {
  RecentTrack track;
  for (int i = 0; i <= 60; ++i) track.add(StateVec(i * .25, 0, .5, 0));
  auto back = track.backFrom(StateVec(15, 0, .5, 0), 3);
  ASSERT_GT(back.size(), 1u);
  double length = 0;
  for (size_t i = 1; i < back.size(); ++i) {
    length += (back[i] - back[i - 1]).head<3>().norm();
    EXPECT_LE(std::abs(back[i].y()), .05);
  }
  EXPECT_LE(length, 3);
  EXPECT_TRUE(track.backFrom(StateVec(15, 1, .5, 0), 3).empty());
  EXPECT_TRUE(track.backFrom(StateVec(0, 0, .5, 0), 3).empty());
}
TEST(RecentTrack, ShufflingInPlaceLeavesNoLoopToBackAlong) {
  RecentTrack track;
  for (int i = 0; i <= 12; ++i) track.add(StateVec(i * .25, 0, .5, 0));  // 3 m east
  for (int i = 0; i < 20; ++i)  // then to and fro where it stands
    track.add(StateVec(3 + .15 * (i % 2), .1 * (i % 3), .5, 0));
  track.add(StateVec(3, 0, .5, 0));
  const auto back = track.backFrom(StateVec(3, 0, .5, 0), 3);
  ASSERT_GT(back.size(), 1u);
  // Straight back the way it came, none of the shuffles.
  for (const auto& p : back) EXPECT_LE(p.x(), 3 + 1e-9);
  EXPECT_LT(back.back().x(), .5);
}
