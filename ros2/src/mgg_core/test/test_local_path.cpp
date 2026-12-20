#include <gtest/gtest.h>

#include "mgg_core/local_path.h"
using namespace mgg;
TEST(LocalPath, BrakingCouplesCommitment) {
  BrakingBounds b;
  b.deceleration_mps2 = 0.2;
  b.latency_s = 0.4;
  const double v = 2;
  double commit_m = commitmentLength(v, b);
  EXPECT_GE(commit_m, v * v / (2 * b.deceleration_mps2) +
                          v * (b.latency_s + b.planning_latency_s) +
                          b.margin_m);
  EXPECT_GE(commit_m, 1.5 * v);
}
TEST(LocalPath, ExactPrefixAndSplice) {
  LocalPathPlan path;
  path.sequence_id = 7;
  for (int i = 0; i <= 40; ++i) {
    path.poses.emplace_back(i * .25, 0, 0, 0);
    path.reverse.push_back(false);
  }
  auto prefix = committedPrefix(path, .6, 1.2);
  EXPECT_EQ(prefix.poses.front(), path.poses[2]);
  EXPECT_EQ(prefix.poses.back(), path.poses[8]);
  LocalPathPlan extension;
  extension.poses = {prefix.poses.back(), StateVec(3, 0, 0, 0)};
  extension.reverse = {false, false};
  auto joined = splicePath(prefix, extension);
  EXPECT_EQ(extension.poses.front(), prefix.poses.back());
  EXPECT_EQ(joined.poses.size(), prefix.poses.size() + 1);
  extension.poses.front()[0] += .01;
  EXPECT_THROW(splicePath(prefix, extension), std::invalid_argument);
}
TEST(LocalPath, RemainingCommitmentEndsAtTheCommitment) {
  LocalPathPlan path;
  for (int i = 0; i <= 40; ++i) {
    path.poses.emplace_back(i * .25, 0, 0, 0);
    path.reverse.push_back(false);
  }
  path.commit_length_m = 1.5;
  // From progress 0.6 to the commitment's end at 1.5 m, original vertices.
  auto rest = remainingCommitment(path, .6);
  EXPECT_EQ(rest.poses.front(), path.poses[2]);
  EXPECT_EQ(rest.poses.back(), path.poses[6]);
  // Past the commitment: the segment the robot is on, nothing more.
  rest = remainingCommitment(path, 2.1);
  EXPECT_EQ(rest.poses.front(), path.poses[8]);
  EXPECT_EQ(rest.poses.back(), path.poses[9]);
}

TEST(LocalPath, PrefixIntersectionIncludesVerticesAndOverlap) {
  LocalPathPlan prefix;
  prefix.poses = {StateVec(0, 0, .5, 0), StateVec(1, 0, .5, 0),
                  StateVec(1, 1, .5, 0)};
  const auto edge = [&](double x1, double y1, double x2, double y2) {
    return extensionCrossesPrefix(prefix, StateVec(x1, y1, .5, 0),
                                 StateVec(x2, y2, .5, 0));
  };
  EXPECT_TRUE(edge(.5, 1, .5, -1));
  EXPECT_TRUE(edge(.5, 1, .5, 0));
  EXPECT_TRUE(edge(.5, 0, .5, -1));
  EXPECT_TRUE(edge(.25, 0, .75, 0));
  EXPECT_TRUE(edge(1, 1, 1, .5));
  EXPECT_TRUE(edge(2, 1, 1, 1));
  EXPECT_FALSE(edge(1, 1, 1, 2));
  EXPECT_FALSE(edge(1, 1, 2, 1));
  EXPECT_FALSE(edge(-.1, 1, -.1, -1));
  EXPECT_TRUE(edge(1.1, 1, 1.1, -1));  // Back beside it from its end: a cusp.
  EXPECT_FALSE(edge(1.7, 1, 1.7, -1));
  EXPECT_FALSE(edge(-1, -.1, 2, -.1));
}

TEST(LocalPath, RecordedCommon19Extension53CrossesItsRetainedPrefix) {
  LocalPathPlan prefix;
  prefix.poses = {StateVec(1.9459999996245163, -0.46000002199908613, 0.8278409514910192, 0),
                  StateVec(2.0527499996714518, -0.6525000192492003, 0.8301567637826786, 0),
                  StateVec(2.11062499972621, -0.8770833493743335, 0.8334403423337784, 0),
                  StateVec(2.0983333330899643, -0.6462963105549631, 0.8267441623670182, 0),
                  StateVec(2.2557142855056838, -0.839682551904254, 0.8306253706052624, 0),
                  StateVec(2.4130952379214032, -1.033068793253545, 0.8345065788435067, 0),
                  StateVec(2.171785714129263, -1.0897619139281904, 0.8366208823486964, 0)};
  EXPECT_TRUE(extensionCrossesPrefix(prefix,
      StateVec(2.154607142716337, -0.8607857225353714, 0.8302762663771204, 0),
      StateVec(2.1374285713034107, -0.6318095311425523, 0.8239316504055445, 0)));
}

TEST(LocalPath, TrailingDuplicatePrefixPoseStillAllowsDeparture) {
  LocalPathPlan prefix;
  prefix.poses = {StateVec(0, 0, .5, 0), StateVec(1, 0, .5, 0),
                  StateVec(1, 0, .5, 0)};
  EXPECT_FALSE(extensionCrossesPrefix(prefix, prefix.poses.back(), StateVec(2, 0, .5, 0)));
  EXPECT_FALSE(extensionCrossesPrefix(prefix, prefix.poses.back(), StateVec(1, 1, .5, 0)));
  EXPECT_TRUE(extensionCrossesPrefix(prefix, prefix.poses.back(), StateVec(.5, 0, .5, 0)));
  EXPECT_TRUE(extensionCrossesPrefix(prefix, StateVec(.5, 1, .5, 0), StateVec(.5, -1, .5, 0)));
  // Turning back at the end is a cusp, though it crosses nothing.
  EXPECT_TRUE(extensionCrossesPrefix(prefix, prefix.poses.back(), StateVec(.5, 1, .5, 0)));
}

TEST(LocalPath, AmbiguousLoopDetectorCatchesLassoAndAllowsSmoothCorners) {
  // Smooth 90-deg corner: monotone XY distance, not ambiguous.
  std::vector<StateVec> corner = {
      StateVec(0.0, 0.0, 2.0, 0), StateVec(0.8, 0.0, 2.0, 0),
      StateVec(1.6, 0.2, 2.0, 0), StateVec(2.2, 0.8, 2.0, 0),
      StateVec(2.4, 1.6, 2.0, 0), StateVec(2.4, 2.4, 2.0, 0)};
  EXPECT_FALSE(pathHasAmbiguousLoop(corner));

  // Recorded live SubT urban 360-deg drone lasso returning 0.16 m from earlier pose.
  std::vector<StateVec> lasso = {
      StateVec(-24.52, 39.87, 8.98, 0), StateVec(-24.78, 39.84, 9.02, 0),
      StateVec(-25.05, 39.71, 8.83, 0), StateVec(-25.32, 39.56, 8.65, 0),
      StateVec(-25.57, 39.40, 8.60, 0), StateVec(-25.74, 39.18, 8.71, 0),
      StateVec(-25.89, 38.95, 8.98, 0), StateVec(-25.62, 38.67, 8.96, 0),
      StateVec(-25.32, 38.43, 8.91, 0), StateVec(-25.20, 38.73, 8.87, 0),
      StateVec(-25.09, 39.06, 8.86, 0), StateVec(-24.99, 39.39, 8.90, 0),
      StateVec(-24.90, 39.74, 8.98, 0)};
  EXPECT_TRUE(pathHasAmbiguousLoop(lasso));
}
