#include <gtest/gtest.h>
#include "mgg_core/coverage_skeleton.h"

namespace {
using namespace mgg;
CoverageRevision stamp(std::uint64_t solution = 1, std::uint64_t epoch = 1) {
  return {"deployment", epoch, solution, solution};
}
CoverageAnchor point(double x, double y = .5, std::uint64_t frame = 1) {
  return {frame, {x, y, .5}};
}
CoverageSkeleton::Keyframes frames() { return {{1, Eigen::Isometry3d::Identity()}}; }

TEST(CoverageSkeleton, SingleSourceDistancesRetainCornersAndExcludeDisconnectedPassages) {
  CoverageSkeleton skeleton(stamp(), CoverageLayer::kGround);
  ASSERT_TRUE(skeleton.applySolution(stamp(), frames()));
  const std::vector<CoverageAnchor> path{point(.5), point(.5, 2.5), point(4.5, 2.5)};
  ASSERT_TRUE(skeleton.appendTrail(path, stamp()).accepted);
  const auto from = *skeleton.portal(path.front()), to = *skeleton.portal(path.back());
  EXPECT_DOUBLE_EQ(skeleton.distances(from).at(to), 6);
  EXPECT_EQ(skeleton.route(from, to).anchors, path);
  skeleton.breakTrail();
  ASSERT_TRUE(skeleton.appendTrail({point(8.5), point(12.5)}, stamp()).accepted);
  const auto other = *skeleton.portal(point(8.5));
  EXPECT_EQ(skeleton.distances(from).count(other), 0u);
  EXPECT_EQ(skeleton.route(from, other).status, CoverageRouteStatus::kDisconnected);
  EXPECT_DOUBLE_EQ(skeleton.distances(from).at(to), 6); // Previous passage remains.
}

TEST(CoverageSkeleton, RoutesRetainCertifiedCornersRatherThanInventStraightEdges) {
  CoverageSkeleton skeleton(stamp(), CoverageLayer::kGround);
  ASSERT_TRUE(skeleton.applySolution(stamp(), frames()));
  std::vector<CoverageAnchor> path{point(.5), point(1.5, 2.5), point(4.5, 2.5), point(8.5, 2.5)};
  ASSERT_TRUE(skeleton.addCertifiedRoute(path, stamp()));
  const auto route = skeleton.route(*skeleton.portal(path.front()), *skeleton.portal(path.back()));
  ASSERT_EQ(route.status, CoverageRouteStatus::kReached);
  ASSERT_EQ(route.anchors, path);
  EXPECT_EQ(route.points[1], path[1].local);
  std::reverse(path.begin(), path.end());
  EXPECT_EQ(skeleton.route(*skeleton.portal(path.front()), *skeleton.portal(path.back())).anchors, path);
}

TEST(CoverageSkeleton, SharedCellsDoNotJoinUnrelatedPassagesAndCapIsAtomic) {
  CoverageSkeleton skeleton(stamp(), CoverageLayer::kGround);
  ASSERT_TRUE(skeleton.applySolution(stamp(), frames()));
  ASSERT_TRUE(skeleton.addCertifiedRoute({point(.5), point(4.5)}, stamp()));
  ASSERT_TRUE(skeleton.addCertifiedRoute({point(.5, 2.5), point(4.5, 2.5)}, stamp()));
  EXPECT_EQ(skeleton.route(*skeleton.portal(point(.5)), *skeleton.portal(point(4.5, 2.5))).status,
            CoverageRouteStatus::kDisconnected);
  const auto count = skeleton.portals().size();
  EXPECT_FALSE(skeleton.addCertifiedRoute({point(.5, 3.5), point(4.5, 3.5), point(8.5, 3.5)}, stamp()));
  EXPECT_EQ(skeleton.portals().size(), count);
  EXPECT_FALSE(skeleton.portal(point(8.5, 3.5)));
}

TEST(CoverageSkeleton, DijkstraChoosesRecordedShorterGeometry) {
  CoverageSkeleton skeleton(stamp(), CoverageLayer::kGround);
  ASSERT_TRUE(skeleton.applySolution(stamp(), frames()));
  ASSERT_TRUE(skeleton.addCertifiedRoute({point(.5), point(2, 3), point(3.5)}, stamp()));
  const std::vector<CoverageAnchor> shorter{point(.5), point(2, 1), point(3.5)};
  ASSERT_TRUE(skeleton.addCertifiedRoute(shorter, stamp()));
  EXPECT_EQ(skeleton.route(*skeleton.portal(shorter.front()), *skeleton.portal(shorter.back())).anchors, shorter);
}

TEST(CoverageSkeleton, DenseOwnTrailSurvivesPortalCapAndReconnectsAtNextCell) {
  CoverageSkeleton skeleton(stamp(), CoverageLayer::kGround);
  ASSERT_TRUE(skeleton.applySolution(stamp(), frames()));
  EXPECT_EQ(skeleton.routeHome().status, CoverageRouteStatus::kDisconnected);
  EXPECT_TRUE(skeleton.appendTrail({point(.5), point(1.5)}, stamp()).skeleton_added);
  const auto dense = skeleton.appendTrail({point(1.5), point(2.5)}, stamp());
  EXPECT_TRUE(dense.accepted);
  EXPECT_FALSE(dense.skeleton_added);
  EXPECT_TRUE(skeleton.appendTrail({point(2.5), point(4.5)}, stamp()).skeleton_added);
  EXPECT_EQ(skeleton.routeHome().anchors,
            (std::vector<CoverageAnchor>{point(4.5), point(2.5), point(1.5), point(.5)}));
  EXPECT_EQ(skeleton.route(*skeleton.portal(point(.5)), *skeleton.portal(point(4.5))).anchors,
            (std::vector<CoverageAnchor>{point(.5), point(1.5), point(2.5), point(4.5)}));
  EXPECT_FALSE(skeleton.appendTrail({point(6.5), point(7.5)}, stamp()).accepted);
}

TEST(CoverageSkeleton, SingleAnchorCorrectionMovesPortalsAndGuidanceRigidly) {
  CoverageSkeleton skeleton(stamp(), CoverageLayer::kGround);
  auto poses = frames();
  ASSERT_TRUE(skeleton.applySolution(stamp(), poses));
  ASSERT_TRUE(skeleton.appendTrail({point(.5), point(4.5)}, stamp()).accepted);
  const auto start = *skeleton.portal(point(.5)), end = *skeleton.portal(point(4.5));
  poses.at(1).translation().x() = 8;
  EXPECT_FALSE(skeleton.applySolution(stamp(), poses)); // Cannot change same solution.
  ASSERT_TRUE(skeleton.applySolution(stamp(2), poses));
  const auto route = skeleton.route(start, end);
  ASSERT_EQ(route.status, CoverageRouteStatus::kReached);
  EXPECT_DOUBLE_EQ(route.points.front().x(), 8.5);
  EXPECT_EQ(skeleton.portals().at(start).cell.x, 2);
  EXPECT_DOUBLE_EQ(skeleton.routeHome().points.back().x(), 8.5);
}

TEST(CoverageSkeleton, RelativeAnchorCorrectionWithdrawsEdgeUntilRecertified) {
  CoverageSkeleton skeleton(stamp(), CoverageLayer::kGround);
  auto poses = frames(); poses[2] = Eigen::Isometry3d::Identity();
  ASSERT_TRUE(skeleton.applySolution(stamp(), poses));
  const std::vector<CoverageAnchor> trail{point(.5), point(4.5, .5, 2)};
  ASSERT_TRUE(skeleton.appendTrail(trail, stamp()).skeleton_added);
  const auto start = *skeleton.portal(trail.front()), end = *skeleton.portal(trail.back());
  poses.at(2).translation().x() = .5;
  ASSERT_TRUE(skeleton.applySolution(stamp(2), poses));
  EXPECT_EQ(skeleton.route(start, end).status, CoverageRouteStatus::kDisconnected);
  // History remains corrected guidance, explicitly not a motion certificate.
  EXPECT_EQ(skeleton.routeHome().status, CoverageRouteStatus::kReached);
  EXPECT_DOUBLE_EQ(skeleton.routeHome().points.front().x(), 5);
  EXPECT_FALSE(skeleton.addCertifiedRoute(trail, stamp()));
  ASSERT_TRUE(skeleton.addCertifiedRoute(trail, stamp(2)));
  EXPECT_EQ(skeleton.route(start, end).status, CoverageRouteStatus::kReached);
}

TEST(CoverageSkeleton, CommonRigidCorrectionPreservesCrossAnchorPassage) {
  CoverageSkeleton skeleton(stamp(), CoverageLayer::kGround);
  auto poses = frames(); poses[2] = Eigen::Isometry3d::Identity();
  ASSERT_TRUE(skeleton.applySolution(stamp(), poses));
  const std::vector<CoverageAnchor> route{point(.5), point(4.5, .5, 2)};
  ASSERT_TRUE(skeleton.addCertifiedRoute(route, stamp()));
  for (auto& entry : poses) entry.second.translation().y() = 4;
  ASSERT_TRUE(skeleton.applySolution(stamp(2), poses));
  EXPECT_EQ(skeleton.route(*skeleton.portal(route.front()), *skeleton.portal(route.back())).status,
            CoverageRouteStatus::kReached);
}

TEST(CoverageSkeleton, MissingAnchorDisconnectsHomeAndEpochClearsHistory) {
  CoverageSkeleton skeleton(stamp(), CoverageLayer::kGround);
  ASSERT_TRUE(skeleton.applySolution(stamp(), frames()));
  ASSERT_TRUE(skeleton.appendTrail({point(.5), point(4.5)}, stamp()).accepted);
  ASSERT_TRUE(skeleton.applySolution(stamp(2), {}));
  EXPECT_EQ(skeleton.routeHome().status, CoverageRouteStatus::kMissingAnchor);
  ASSERT_TRUE(skeleton.applySolution(stamp(0, 2), frames()));
  EXPECT_TRUE(skeleton.trail().empty());
  EXPECT_TRUE(skeleton.portals().empty());
  EXPECT_EQ(skeleton.routeHome().status, CoverageRouteStatus::kDisconnected);
  EXPECT_FALSE(skeleton.applySolution(stamp(3), frames()));
}

TEST(CoverageSkeleton, InvalidAuthorityTransformAndUnobservedGapRejectWithoutMutation) {
  CoverageSkeleton skeleton(stamp(), CoverageLayer::kGround);
  auto poses = frames();
  auto wrong = stamp(); wrong.deployment_frame = "other";
  EXPECT_FALSE(skeleton.applySolution(wrong, poses));
  poses.at(1).linear()(0, 0) = 2;
  EXPECT_FALSE(skeleton.applySolution(stamp(), poses));
  ASSERT_TRUE(skeleton.applySolution(stamp(), frames()));
  EXPECT_FALSE(skeleton.addCertifiedRoute({point(.5), point(12.5)}, stamp()));
  EXPECT_FALSE(skeleton.addCertifiedRoute({point(.5, .5, 9), point(4.5)}, stamp()));
  EXPECT_FALSE(skeleton.addCertifiedRoute({point(.5), point(4.5)}, wrong));
  EXPECT_TRUE(skeleton.portals().empty());
}
TEST(CoverageSkeleton, EqualClockWinnerMovesAnchorsButIdenticalAuthorityCannot) {
  auto older = stamp(); older.solution_origin = 5; older.solution_optimizer = 7;
  CoverageSkeleton skeleton(older, CoverageLayer::kGround);
  auto poses = frames(); poses[2] = Eigen::Isometry3d::Identity();
  ASSERT_TRUE(skeleton.applySolution(older, poses));
  const std::vector<CoverageAnchor> path{point(.5), point(4.5, .5, 2)};
  ASSERT_TRUE(skeleton.addCertifiedRoute(path, older));
  const auto from = *skeleton.portal(path.front()), to = *skeleton.portal(path.back());
  auto newer = older; newer.solution_origin = 2; newer.solution_optimizer = 9;
  poses.at(2).translation().x() = .5;
  ASSERT_TRUE(skeleton.applySolution(newer, poses));
  EXPECT_EQ(skeleton.route(from, to).status, CoverageRouteStatus::kDisconnected);
  EXPECT_FALSE(skeleton.addCertifiedRoute(path, older));
  EXPECT_FALSE(skeleton.applySolution(older, frames()));
  ASSERT_TRUE(skeleton.addCertifiedRoute(path, newer));
  poses.at(2).translation().x() = 1;
  EXPECT_FALSE(skeleton.applySolution(newer, poses)); // Exact identity cannot silently warp.
  auto elected = newer; elected.solution_optimizer = 3;
  EXPECT_TRUE(skeleton.applySolution(elected, poses));
  EXPECT_FALSE(skeleton.applySolution(newer, poses));
}

TEST(CoverageSkeleton, WinningEqualClockSnapshotRejectsLateLosingSnapshot) {
  auto winner = stamp(); winner.solution_origin = 2; winner.solution_optimizer = 3;
  CoverageSkeleton skeleton(winner, CoverageLayer::kGround);
  ASSERT_TRUE(skeleton.applySolution(winner, frames()));
  auto loser = winner; loser.solution_optimizer = 4;
  EXPECT_FALSE(skeleton.applySolution(loser, frames()));
  loser.solution_origin = 3; loser.solution_optimizer = 0;
  EXPECT_FALSE(skeleton.applySolution(loser, frames()));
  EXPECT_TRUE(sameCoverageSolution(skeleton.revision(), winner));
}

}  // namespace

namespace {
TEST(CoverageSkeleton, CertifiedCoincidentAttachmentRetainsCorrectionSeam) {
  CoverageSkeleton skeleton(stamp(), CoverageLayer::kGround);
  auto poses = frames();
  poses[2] = Eigen::Isometry3d::Identity();
  poses[2].translation().x() = 4;
  ASSERT_TRUE(skeleton.applySolution(stamp(), poses));
  ASSERT_TRUE(skeleton.appendTrail({point(.5), point(4.5)}, stamp()).accepted);
  const auto source = *skeleton.portal(point(.5));
  const auto join = *skeleton.portal(point(4.5));
  ASSERT_TRUE(skeleton.addCertifiedRoute({point(.5, .5, 2), point(4.5, .5, 2)}, stamp()));
  ASSERT_EQ(skeleton.portals().size(), 3u); // Reuse exactly coincident x=4.5.
  const auto target = *skeleton.portal(point(4.5, .5, 2));
  EXPECT_EQ(skeleton.route(source, target).status, CoverageRouteStatus::kReached);
  poses[2].translation().y() += .1;
  ASSERT_TRUE(skeleton.applySolution(stamp(2), poses));
  EXPECT_EQ(skeleton.route(source, join).status, CoverageRouteStatus::kReached);
  EXPECT_EQ(skeleton.route(source, target).status, CoverageRouteStatus::kDisconnected);
}
TEST(CoverageSkeleton, NearbyDifferentAnchorDoesNotJoinCertifiedRoute) {
  CoverageSkeleton skeleton(stamp(), CoverageLayer::kGround);
  auto poses = frames();
  poses[2] = Eigen::Isometry3d::Identity();
  ASSERT_TRUE(skeleton.applySolution(stamp(), poses));
  ASSERT_TRUE(skeleton.appendTrail({point(.5), point(4.5)}, stamp()).accepted);
  ASSERT_TRUE(skeleton.addCertifiedRoute({point(4.5, .500001, 2), point(8.5, .500001, 2)}, stamp()));
  const auto source = *skeleton.portal(point(.5));
  const auto target = *skeleton.portal(point(8.5, .500001, 2));
  EXPECT_EQ(skeleton.route(source, target).status, CoverageRouteStatus::kDisconnected);
}
}  // namespace
