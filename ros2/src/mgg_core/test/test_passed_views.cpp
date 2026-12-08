#include <gtest/gtest.h>

#include <cmath>

#include "mgg_core/passed_views.h"

namespace {
using mgg::FlownGraph;
using mgg::PassedViews;
using Eigen::Vector3d;

void fly(FlownGraph& trail, const Vector3d& from, const Vector3d& to) {
  const int steps = static_cast<int>(std::ceil((to - from).norm() / 0.1));
  for (int i = 0; i <= steps; ++i) trail.add(from + (to - from) * (double(i) / steps));
}

const auto kNowhere = [](const Vector3d&) { return false; };

// The drone's window: 10 m round it in x and y.
auto windowAt(const Vector3d& drone) {
  return [drone](const Vector3d& p) {
    return std::abs(p.x() - drone.x()) <= 10 && std::abs(p.y() - drone.y()) <= 10;
  };
}

TEST(PassedViews, TheWayBackLeadsAlongTheTrailToTheNearestViewpointLeftBehind) {
  // East along a tunnel past two side openings, to a dead end at x = 60.
  FlownGraph flown;
  fly(flown, {0, 0, 1.5}, {60, 0, 1.5});
  PassedViews passed;
  const Vector3d near_branch(40, 6, 1.5), far_branch(10, 6, 1.5), here(60, 0, 1.5);
  passed.update({far_branch}, kNowhere, kNowhere);
  passed.update({near_branch}, kNowhere, kNowhere);
  const auto way = passed.wayBack(flown, here, 0.0, windowAt(here));
  ASSERT_GE(way.size(), 3u);
  EXPECT_EQ(way.back(), near_branch);
  for (std::size_t i = 0; i + 1 < way.size(); ++i) EXPECT_NEAR(way[i].y(), 0, 1e-9);
  EXPECT_NEAR(way[way.size() - 2].x(), 40, FlownGraph::kStepM);
}

TEST(PassedViews, WhatTheWindowSettlesIsReplacedByWhatTheSelectorOffersThere) {
  PassedViews passed;
  const Vector3d resolved(5, 6, 1.5), kept(30, 6, 1.5);
  passed.update({resolved, kept}, kNowhere, kNowhere);
  EXPECT_EQ(passed.size(), 2u);
  // Back at x = 5 the selector offers nothing: that frontier is seen.
  passed.update({}, windowAt({5, 0, 1.5}), kNowhere);
  EXPECT_EQ(passed.size(), 1u);
  FlownGraph flown;
  fly(flown, {0, 0, 1.5}, {60, 0, 1.5});
  EXPECT_EQ(passed.wayBack(flown, {60, 0, 1.5}, 0.0, windowAt({60, 0, 1.5})).back(), kept);
}

TEST(PassedViews, AViewpointARobotCoversIsForgotten) {
  PassedViews passed;
  passed.update({{30, 6, 1.5}}, kNowhere, kNowhere);
  passed.update({}, kNowhere, [](const Vector3d& p) { return p.x() > 20; });
  EXPECT_EQ(passed.size(), 0u);
  FlownGraph flown;
  fly(flown, {0, 0, 1.5}, {60, 0, 1.5});
  EXPECT_TRUE(passed.wayBack(flown, {60, 0, 1.5}, 0.0, kNowhere).empty());
}

TEST(PassedViews, KeepsItsTargetAndForgetsItOnceTheDroneComesNoNearer) {
  FlownGraph flown;
  fly(flown, {0, 0, 1.5}, {60, 0, 1.5});
  PassedViews passed;
  const Vector3d a(20, 14, 1.5), b(42, 14, 1.5);
  passed.update({a, b}, kNowhere, kNowhere);
  // From x = 34, b is the nearer; it stays the target though a becomes nearer.
  EXPECT_EQ(passed.wayBack(flown, {34, 0, 1.5}, 0.0, kNowhere).back(), b);
  EXPECT_EQ(passed.wayBack(flown, {28, 0, 1.5}, 1.0, kNowhere).back(), b);
  // At the trail's nearest point to b, blocked: 10 s without coming nearer.
  double t = 2.0;
  for (; t < 11.5; t += 1.0)
    EXPECT_EQ(passed.wayBack(flown, {42, 0, 1.5}, t, kNowhere).back(), b) << t;
  for (; t < 13.0; t += 1.0) passed.wayBack(flown, {42, 0, 1.5}, t, kNowhere);
  EXPECT_EQ(passed.wayBack(flown, {42, 0, 1.5}, t, kNowhere).back(), a);
  EXPECT_EQ(passed.size(), 1u);
}

TEST(PassedViews, TimeOnOtherGoalsIsNotTimeStalled) {
  FlownGraph flown;
  fly(flown, {0, 0, 1.5}, {60, 0, 1.5});
  PassedViews passed;
  const Vector3d b(42, 14, 1.5);
  passed.update({b}, kNowhere, kNowhere);
  EXPECT_EQ(passed.wayBack(flown, {50, 0, 1.5}, 0.0, kNowhere).back(), b);
  // 30 s on a goal of the selector's, no nearer to b; then asked again.
  EXPECT_EQ(passed.wayBack(flown, {50, 0, 1.5}, 30.0, kNowhere).back(), b);
  EXPECT_EQ(passed.size(), 1u);
}

TEST(PassedViews, AResumedTargetIsJudgedFromWhereTheDroneIsThen) {
  // fleet6-integ11-r1 robot_5: target taken 18 m off, then 35 s on the
  // selector's goals took the drone 50 m off; flying back toward it, it was
  // forgotten 10 s after it was asked again, as never nearer than 18 m.
  FlownGraph flown;
  fly(flown, {0, 0, 1.5}, {60, 0, 1.5});
  PassedViews passed;
  const Vector3d b(42, 14, 1.5);
  passed.update({b}, kNowhere, kNowhere);
  EXPECT_EQ(passed.wayBack(flown, {46, 0, 1.5}, 0.0, kNowhere).back(), b);
  // 30 s on the selector's goals to the dead end at x = 60, then back
  // toward b at 1 m/s, asked every second.
  for (double t = 30.0; t <= 41.0; t += 1.0) {
    const Vector3d here(60 - (t - 30.0), 0, 1.5);
    const auto way = passed.wayBack(flown, here, t, kNowhere);
    ASSERT_FALSE(way.empty()) << t;
    EXPECT_EQ(way.back(), b) << t;
  }
  EXPECT_EQ(passed.size(), 1u);
}

TEST(PassedViews, WithNothingRememberedItFliesToAPlaceTheGroundRobotsShared) {
  // fleet6-integ11-r1 robot_5: nothing open in its window, nothing
  // remembered, and no goal for 830 s.
  FlownGraph flown;
  fly(flown, {0, 0, 1.5}, {60, 0, 1.5});
  PassedViews passed;
  EXPECT_TRUE(passed.wayBack(flown, {10, 0, 1.5}, 0.0, kNowhere).empty());
  const Vector3d frontier(40, 14, 1.5);  // a ground frontier, at flight height
  passed.offerShared({frontier});
  const auto way = passed.wayBack(flown, {10, 0, 1.5}, 1.0, kNowhere);
  ASSERT_GE(way.size(), 3u);
  EXPECT_EQ(way.back(), frontier);
  EXPECT_NEAR(way[way.size() - 2].x(), 40, FlownGraph::kStepM);
  EXPECT_TRUE(passed.targetShared());
  // What its own selector offers there is a view it passed, not a place shared.
  passed.update({frontier}, kNowhere, kNowhere);
  EXPECT_FALSE(passed.targetShared());
}

TEST(PassedViews, ASharedPlaceItStalledOnTheWayToIsNotOfferedAgain) {
  FlownGraph flown;
  fly(flown, {0, 0, 1.5}, {60, 0, 1.5});
  PassedViews passed;
  const Vector3d frontier(40, 14, 1.5);
  passed.offerShared({frontier});
  // Blocked at the trail's point nearest it: no nearer for 10 s.
  double t = 0;
  for (; t <= PassedViews::kStalledS + 1; t += 1.0)
    passed.wayBack(flown, {40, 0, 1.5}, t, kNowhere);
  EXPECT_EQ(passed.size(), 0u);
  passed.offerShared({frontier});
  EXPECT_EQ(passed.size(), 0u);
  EXPECT_TRUE(passed.wayBack(flown, {40, 0, 1.5}, t, kNowhere).empty());
  // Another place is still taken.
  passed.offerShared({frontier, Vector3d(20, 14, 1.5)});
  EXPECT_EQ(passed.size(), 1u);
}

TEST(PassedViews, WayBackPrefersUncoveredViewsAndFallsBackToCoveredOnes) {
  FlownGraph flown;
  fly(flown, {0, 0, 1.5}, {60, 0, 1.5});
  PassedViews passed;
  const Vector3d near_covered(52, 10, 1.5), far_uncovered(10, 10, 1.5);
  passed.update({near_covered, far_uncovered}, kNowhere, kNowhere);
  const auto prefer = [&](const Vector3d& p) { return p.x() < 30.0; };
  // Prefers the uncovered view even though near_covered is closer.
  const auto first = passed.wayBack(flown, {55, 0, 1.5}, 0.0, kNowhere, prefer);
  ASSERT_FALSE(first.empty());
  EXPECT_EQ(first.back(), far_uncovered);
  // When only covered views remain, falls back to near_covered rather than empty.
  passed.update({}, kNowhere, [&](const Vector3d& p) { return p.x() < 30.0; });
  const auto fallback = passed.wayBack(flown, {55, 0, 1.5}, 1.0, kNowhere, prefer);
  ASSERT_FALSE(fallback.empty());
  EXPECT_EQ(fallback.back(), near_covered);
}

TEST(PassedViews, WayBackDoesNotFlyAcrossTheMapForFarPreferredView) {
  FlownGraph flown;
  fly(flown, {0, 0, 1.5}, {250, 0, 1.5});
  PassedViews passed;
  const Vector3d near_covered(235, 10, 1.5), far_uncovered(5, 10, 1.5);
  passed.update({near_covered, far_uncovered}, kNowhere, kNowhere);
  const auto prefer = [&](const Vector3d& p) { return p.x() < 30.0; };
  // Near view (25 m + 50 m penalty = 75 m) beats far preferred view (255 m).
  const auto way = passed.wayBack(flown, {245, 0, 1.5}, 0.0, kNowhere, prefer);
  ASSERT_FALSE(way.empty());
  EXPECT_EQ(way.back(), near_covered);
}

TEST(PassedViews, WayBackPrefersDeeperFrontierOverStartShadow) {
  FlownGraph flown;
  fly(flown, {0, 0, 1.5}, {120, 0, 1.5});
  PassedViews passed;
  const Vector3d start_shadow(15, 10, 1.5), deep_branch(110, 10, 1.5);
  passed.update({start_shadow, deep_branch}, kNowhere, kNowhere);
  // From x = 60, start_shadow is 45 m away (depth 18 m) while deep_branch is
  // 50 m away (depth 110 m): depth bias sends the drone deeper, not back to start.
  const auto way = passed.wayBack(flown, {60, 0, 1.5}, 0.0, kNowhere);
  ASSERT_FALSE(way.empty());
  EXPECT_EQ(way.back(), deep_branch);
}

TEST(PassedViews, WayBackSwitchesToMuchCloserUncoveredBranch) {
  FlownGraph flown;
  fly(flown, {0, 0, 1.5}, {130, 0, 1.5});
  PassedViews passed;
  const Vector3d far_covered(20, 10, 1.5), near_uncovered(135, 5, 1.5);
  const auto prefer = [&](const Vector3d& p) { return p.x() > 100.0; };
  passed.update({far_covered}, kNowhere, kNowhere);
  const auto first = passed.wayBack(flown, {125, 0, 1.5}, 0.0, kNowhere, prefer);
  ASSERT_FALSE(first.empty());
  EXPECT_EQ(first.back(), far_covered);
  // A much closer uncovered branch appears: switch instead of flying 105 m back.
  passed.update({near_uncovered}, kNowhere, kNowhere);
  const auto switched = passed.wayBack(flown, {128, 0, 1.5}, 2.0, kNowhere, prefer);
  ASSERT_FALSE(switched.empty());
  EXPECT_EQ(switched.back(), near_uncovered);
}

TEST(PassedViews, HasPreferredIgnoresViewsInsideWindow) {
  PassedViews passed;
  const Vector3d in_win(5, 2, 1.5), covered_out(40, 2, 1.5), uncovered_out(60, 2, 1.5);
  const auto prefer = [&](const Vector3d& p) { return p.x() != 40.0; };
  passed.update({in_win, covered_out}, kNowhere, kNowhere);
  EXPECT_FALSE(passed.hasPreferred(windowAt({5, 0, 1.5}), prefer));
  passed.update({uncovered_out}, kNowhere, kNowhere);
  EXPECT_TRUE(passed.hasPreferred(windowAt({5, 0, 1.5}), prefer));
}

TEST(PassedViews, WayBackPrefersDeepViewOverStartHangarShadow) {
  FlownGraph flown;
  fly(flown, {0, 0, 1.5}, {100, 0, 1.5});
  PassedViews passed;
  const Vector3d hangar_shadow(8, 2, 1.5), deep_view(90, 5, 1.5);
  passed.update({hangar_shadow, deep_view}, kNowhere, kNowhere);
  // Even from x = 15 (only 7 m from hangar_shadow vs 75 m from deep_view),
  // hangar_shadow (< 12 m from start) carries a 250 m penalty so deep_view wins.
  const auto way = passed.wayBack(flown, {15, 0, 1.5}, 0.0, kNowhere);
  ASSERT_FALSE(way.empty());
  EXPECT_EQ(way.back(), deep_view);
  // When deep_view is removed, hangar_shadow is still returned as fallback.
  passed.update({}, [&](const Vector3d& p) { return p.x() > 50.0; }, kNowhere);
  const auto fallback = passed.wayBack(flown, {15, 0, 1.5}, 2.0, kNowhere);
  ASSERT_FALSE(fallback.empty());
  EXPECT_EQ(fallback.back(), hangar_shadow);
}

TEST(PassedViews, WayBackOnlyPreferredSkipsCloserCoveredView) {
  FlownGraph flown;
  fly(flown, {0, 0, 1.5}, {250, 0, 1.5});
  PassedViews passed;
  const Vector3d near_covered(235, 10, 1.5), far_uncovered(50, 10, 1.5);
  passed.update({near_covered, far_uncovered}, kNowhere, kNowhere);
  const auto prefer = [&](const Vector3d& p) { return p.x() < 100.0; };
  // Normal mode locks onto near_covered (closer).
  const auto normal = passed.wayBack(flown, {245, 0, 1.5}, 0.0, kNowhere, prefer);
  ASSERT_FALSE(normal.empty());
  EXPECT_EQ(normal.back(), near_covered);
  // Strict only_preferred mode immediately replaces the covered target with far_uncovered.
  const auto strict = passed.wayBack(flown, {245, 0, 1.5}, 1.0, kNowhere, prefer, true);
  ASSERT_FALSE(strict.empty());
  EXPECT_EQ(strict.back(), far_uncovered);
}
}  // namespace
