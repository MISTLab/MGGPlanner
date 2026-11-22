#include <gtest/gtest.h>

#include "mgg_core/driven_poses.h"
using namespace mgg;
namespace {
void driveEast(DrivenPoses& poses, double tilt_near_2) {
  // 3 m east at odometry spacing, turning from 0 to 0.3 rad, tilted 0.1 rad
  // but `tilt_near_2` within 0.15 m of x = 2.
  for (int i = 0; i <= 300; ++i) {
    const double x = i * 0.01;
    const StateVec pose(x, 0, .5, 0.1 * x);
    poses.add(pose, pose.head<2>(), std::abs(x - 2) < 0.15 ? tilt_near_2 : 0.1);
  }
}
}  // namespace
TEST(DrivenPoses, WhereTheBodyHasBeenAndHowTiltedItWasThere) {
  DrivenPoses poses;
  driveEast(poses, 0.5);
  const auto at = poses.near({1.0, 0.05}, 0.1, 0.35);
  ASSERT_TRUE(at);
  EXPECT_NEAR(at->pose.x(), 1.0, 0.02);
  EXPECT_NEAR(at->pose.y(), 0.0, 1e-9);
  EXPECT_NEAR(at->pose[3], 0.1, 0.01);  // the heading it drove there
  EXPECT_NEAR(at->tilt, 0.1, 1e-9);
  EXPECT_FALSE(poses.near({1.0, 0.15}, 0.1, 0.35)) << "off the track";
  EXPECT_FALSE(poses.near({2.0, 0.0}, 0.2, 0.35)) << "tilted past the limit there";
  EXPECT_TRUE(poses.near({2.0, 0.0}, 0.2, 0.6));
  DrivenPoses unmeasured;
  for (int i = 0; i <= 300; ++i)
    unmeasured.add(StateVec(i * 0.01, 0, .5, 0), {i * 0.01, 0}, std::nan(""));
  EXPECT_FALSE(unmeasured.near({1.0, 0.0}, 0, 0.35)) << "no tilt measured";
}
TEST(DrivenPoses, AHeadingItNeverFacedThereIsNoPoseItHasBeenIn) {
  DrivenPoses poses;
  driveEast(poses, 0.1);
  EXPECT_TRUE(poses.near({1.0, 0.0}, 0.1 + 0.15, 0.35));
  EXPECT_FALSE(poses.near({1.0, 0.0}, 0.1 + 0.2, 0.35)) << "turned 11 degrees off";
  // The footprint is the same either way round.
  EXPECT_TRUE(poses.near({1.0, 0.0}, 0.1 + M_PI, 0.35));
  EXPECT_FALSE(poses.near({1.0, 0.0}, 0.1 + M_PI / 2, 0.35));
  // Turning on the spot where it stands: every heading it turned through.
  for (int k = 0; k <= 90; ++k) {
    const StateVec pose(3, 0, .5, 0.3 + k * M_PI / 180);
    poses.add(pose, pose.head<2>(), 0.1);
  }
  EXPECT_TRUE(poses.near({3.0, 0.0}, 0.3 + M_PI / 4, 0.35));
  poses.clear();
  EXPECT_FALSE(poses.near({1.0, 0.0}, 0.1, 0.35));
}
