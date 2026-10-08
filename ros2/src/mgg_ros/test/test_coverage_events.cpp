#include <gtest/gtest.h>
#include "mgg_ros/coverage_events.h"
using namespace mgg;
TEST(CoverageEvents, EmitsRealCellStateAndFullAuthorityWithoutAreaProxy) {
  CoverageRevision revision{"deployment", 1, 2, 3, 4, 5};
  CoverageGrid grid(revision);
  auto id = *grid.id({-.1, .1, 2}, CoverageLayer::kGround);
  ASSERT_TRUE(grid.observe(id, revision, false, true, 7));
  auto payload = coverageProgressPayload(&grid, Eigen::Vector3d(-.1,.1,2), 1, true, false, false, "s");
  EXPECT_EQ(payload["cell"]["x"], -1);
  EXPECT_EQ(payload["cell"]["state"], "covered");
  EXPECT_EQ(payload["revision"]["solution_optimizer"], 4);
  EXPECT_EQ(payload["revision"]["solution_origin"], 5);
  EXPECT_EQ(payload["counts"]["covered"], 1);
  EXPECT_FALSE(payload.contains("area_m2"));
}
TEST(CoverageEvents, PendingAndUnavailableNeverBecomeCoveredSamples) {
  auto absent = coverageProgressPayload(nullptr, {}, -1, true, true, false, "s");
  EXPECT_EQ(absent["authoritative"], false);
  EXPECT_TRUE(absent["cell"].is_null());
  CoverageRevision revision{"deployment", 1, 2, 3};
  CoverageGrid grid(revision);
  auto id = *grid.id({0,0,0}, CoverageLayer::kGround);
  ASSERT_TRUE(grid.observe(id, revision, false, false, 7));
  auto p = coverageProgressPayload(&grid, Eigen::Vector3d(0,0,0), 0, true, true, true, "s");
  EXPECT_EQ(p["cell"]["work_complete"], false);
  EXPECT_NE(p["cell"]["state"], "covered");
  EXPECT_EQ(p["counts"]["pending"], 1);
  EXPECT_EQ(p["counts"]["eligible_work"], 1);
  EXPECT_EQ(p["completion_declared"], true);  // Preserve a bad decision for scoring.
}
