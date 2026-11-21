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
TEST(RecentTrack, WhereTheBodyRestedAndHowTiltedItWasThere) {
  RecentTrack track;
  // 3 m east at odometry spacing, turning from 0 to 0.3 rad, tilted 0.1 rad
  // but 0.5 rad round x = 2.
  for (int i = 0; i <= 300; ++i) {
    const double x = i * 0.01;
    track.add(StateVec(x, 0, .5, 0.1 * x), std::abs(x - 2) < 0.05 ? 0.5 : 0.1);
  }
  const auto at = track.restedAt({1.0, 0.05}, 0.35);
  ASSERT_TRUE(at);
  EXPECT_NEAR(at->x(), 1.0, 0.01);
  EXPECT_NEAR(at->y(), 0.0, 1e-9);
  EXPECT_NEAR((*at)[3], 0.1, 0.01);  // the heading it drove there
  EXPECT_FALSE(track.restedAt({1.0, 0.15}, 0.35)) << "off the track";
  EXPECT_FALSE(track.restedAt({2.0, 0.0}, 0.35)) << "tilted past the limit there";
  EXPECT_TRUE(track.restedAt({2.0, 0.0}, 0.6));
  RecentTrack unmeasured;
  for (int i = 0; i <= 300; ++i) unmeasured.add(StateVec(i * 0.01, 0, .5, 0));
  EXPECT_FALSE(unmeasured.restedAt({1.0, 0.0}, 0.35));
}
