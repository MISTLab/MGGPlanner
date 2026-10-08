#include <gtest/gtest.h>
#include <limits>

#include "mgg_core/coverage_grid.h"

namespace {
using namespace mgg;
constexpr std::uint32_t bunker = 1u << 0;
constexpr std::uint32_t scout = 1u << 1;
constexpr std::uint32_t spot = 1u << 2;
constexpr std::uint32_t drone = 1u << 31;
const CoverageCellId here{0, 0, 0, CoverageLayer::kGround};
const CoverageCellId other{1, 0, 0, CoverageLayer::kGround};
CoverageRevision stamp(std::uint64_t map = 10, std::uint64_t solution = 2,
                       std::uint64_t epoch = 1) {
  return {"deployment", epoch, solution, map};
}

TEST(CoverageGrid, StableFourMetreCellsUseFloorAndDistinctGroundAirLayers) {
  CoverageGrid grid(stamp());
  const auto ground = grid.id({-0.001, -4.0, 20}, CoverageLayer::kGround);
  ASSERT_TRUE(ground);
  EXPECT_EQ(*ground, (CoverageCellId{-1, -1, 0, CoverageLayer::kGround}));
  EXPECT_EQ(*ground, *grid.id({-0.001, -4.0, -100}, CoverageLayer::kGround));
  EXPECT_EQ(*grid.id({4, 7.99, -0.01}, CoverageLayer::kAerial),
            (CoverageCellId{1, 1, -1, CoverageLayer::kAerial}));
  EXPECT_FALSE(*grid.id({0, 0, 0}, CoverageLayer::kAerial) == here);
  EXPECT_FALSE(grid.id({std::numeric_limits<double>::infinity(), 0, 0}, CoverageLayer::kGround));
  EXPECT_FALSE(grid.id({1e300, 0, 0}, CoverageLayer::kGround));
  EXPECT_THROW(CoverageGrid(CoverageRevision{}), std::invalid_argument);
}

TEST(CoverageGrid, ClaimsDoNotSupplyCoverageEvidenceAndVersionsNeverRegress) {
  CoverageGrid grid(stamp());
  EXPECT_FALSE(grid.setClaim(here, 2, 0));
  ASSERT_TRUE(grid.setClaim(here, 2, 1));
  EXPECT_EQ(grid.find(here)->state, CoverageState::kUnseen);
  EXPECT_FALSE(grid.setClaim(here, 3, 1));
  EXPECT_FALSE(grid.setClaim(here, 3, 0));
  EXPECT_EQ(grid.find(here)->owner, 2);
  EXPECT_TRUE(grid.setClaim(here, -1, 2));
  EXPECT_EQ(grid.find(here)->owner, -1);
  EXPECT_EQ(grid.find(here)->claim_version, 2u);
}

TEST(CoverageGrid, PendingAbsenceOfFrontiersNeverMeansCovered) {
  CoverageGrid grid(stamp());
  ASSERT_TRUE(grid.observe(here, stamp(), false, false, bunker));
  EXPECT_EQ(grid.find(here)->state, CoverageState::kExploring);
  ASSERT_TRUE(grid.observe(here, stamp(), false, true, bunker));
  EXPECT_EQ(grid.find(here)->state, CoverageState::kCovered);
  ASSERT_TRUE(grid.observe(here, stamp(11), true, false, bunker));
  EXPECT_EQ(grid.find(here)->state, CoverageState::kExploring);
}

TEST(CoverageGrid, CompleteFailureIsPerRobotTypeNotPerGroundOrAirLayer) {
  CoverageGrid grid(stamp());
  const auto eligible = bunker | scout | spot | drone;
  ASSERT_TRUE(grid.observe(here, stamp(), true, true, eligible));
  EXPECT_TRUE(grid.reportFailure(here, stamp(), 0, true, 5, 10));
  EXPECT_EQ(grid.find(here)->state, CoverageState::kBlocked);
  EXPECT_TRUE(grid.retryAvailable(here, 1, 5));
  EXPECT_TRUE(grid.reportFailure(here, stamp(), 1, true, 5, 10));
  EXPECT_TRUE(grid.reportFailure(here, stamp(), 2, true, 5, 10));
  EXPECT_EQ(grid.find(here)->state, CoverageState::kBlocked);
  EXPECT_TRUE(grid.reportFailure(here, stamp(), 31, false, 5, 10));
  EXPECT_EQ(grid.find(here)->state, CoverageState::kBlocked);
  EXPECT_TRUE(grid.reportFailure(here, stamp(), 31, true, 6, 10));
  EXPECT_EQ(grid.find(here)->state, CoverageState::kUnreachable);
  EXPECT_FALSE(grid.retryAvailable(here, 0, 100));
}

TEST(CoverageGrid, PendingFailuresAndEmptyEligibilityNeverBecomeUnreachable) {
  CoverageGrid grid(stamp());
  ASSERT_TRUE(grid.observe(here, stamp(), true, false, bunker));
  ASSERT_TRUE(grid.reportFailure(here, stamp(), 0, true, 0, 2));
  EXPECT_EQ(grid.find(here)->state, CoverageState::kBlocked);
  EXPECT_FALSE(grid.find(here)->failures[0].complete);
  ASSERT_TRUE(grid.observe(here, stamp(), true, true, bunker));
  EXPECT_EQ(grid.find(here)->state, CoverageState::kExploring);
  ASSERT_TRUE(grid.observe(here, stamp(), true, true, 0));
  EXPECT_EQ(grid.find(here)->state, CoverageState::kExploring);
  EXPECT_FALSE(grid.reportFailure(here, stamp(), 0, true, 0, 2));
  EXPECT_FALSE(grid.reportFailure(here, stamp(), 32, true, 0, 2));
}

TEST(CoverageGrid, CooldownIsIndependentAndIdenticalObservationsAreIdempotent) {
  CoverageGrid grid(stamp());
  ASSERT_TRUE(grid.observe(here, stamp(), true, true, bunker | scout));
  ASSERT_TRUE(grid.reportFailure(here, stamp(), 0, false, 10, 5));
  ASSERT_TRUE(grid.observe(here, stamp(), true, true, bunker | scout));
  EXPECT_FALSE(grid.retryAvailable(here, 0, 14.999));
  EXPECT_TRUE(grid.retryAvailable(here, 0, 15));
  EXPECT_TRUE(grid.retryAvailable(here, 1, 10));
  EXPECT_EQ(grid.find(here)->state, CoverageState::kBlocked);
  EXPECT_FALSE(grid.reportFailure(here, stamp(), 0, true, 0, -1));
  EXPECT_FALSE(grid.reportFailure(here, stamp(), 0, true,
      std::numeric_limits<double>::infinity(), 1));
  ASSERT_TRUE(grid.observe(here, stamp(11), true, true, bunker | scout));
  EXPECT_EQ(grid.find(here)->state, CoverageState::kExploring);
  EXPECT_TRUE(grid.retryAvailable(here, 0, 10));
}

TEST(CoverageGrid, CorrectionReopensOnlyAffectedCellsAndRetainsProvenanceAndClaims) {
  CoverageGrid grid(stamp());
  ASSERT_TRUE(grid.observe(here, stamp(), false, true, bunker));
  ASSERT_TRUE(grid.observe(other, stamp(), false, true, bunker));
  ASSERT_TRUE(grid.setClaim(here, 4, 8));
  ASSERT_TRUE(grid.correct(stamp(11, 3), {here}));
  EXPECT_EQ(grid.find(here)->state, CoverageState::kExploring);
  EXPECT_FALSE(grid.find(here)->work_complete);
  EXPECT_EQ(grid.find(here)->evidence->solution_revision, 2u);
  EXPECT_EQ(grid.find(here)->owner, 4);
  EXPECT_EQ(grid.find(other)->state, CoverageState::kCovered);
  EXPECT_EQ(grid.find(other)->evidence->solution_revision, 2u);
  EXPECT_FALSE(grid.observe(here, stamp(11, 2), false, true, bunker));
  EXPECT_FALSE(grid.observe(here, stamp(10, 3), false, true, bunker));
  ASSERT_TRUE(grid.observe(here, stamp(11, 3), false, true, bunker));
  EXPECT_EQ(grid.find(here)->state, CoverageState::kCovered);
}

TEST(CoverageGrid, CorrectionRevokesUnreachableAndRequiresFreshFailures) {
  CoverageGrid grid(stamp());
  ASSERT_TRUE(grid.observe(here, stamp(), true, true, bunker));
  ASSERT_TRUE(grid.reportFailure(here, stamp(), 0, true, 1, 1));
  ASSERT_EQ(grid.find(here)->state, CoverageState::kUnreachable);
  ASSERT_TRUE(grid.correct(stamp(11, 3), {here}));
  EXPECT_EQ(grid.find(here)->state, CoverageState::kExploring);
  EXPECT_FALSE(grid.reportFailure(here, stamp(), 0, true, 2, 1));
  EXPECT_FALSE(grid.reportFailure(here, stamp(11, 3), 0, true, 2, 1));
  ASSERT_TRUE(grid.observe(here, stamp(11, 3), true, true, bunker));
  EXPECT_EQ(grid.find(here)->state, CoverageState::kExploring);
}

TEST(CoverageGrid, FrameEpochSolutionAndPerCellRevisionFenceUpdates) {
  CoverageGrid grid(stamp());
  ASSERT_TRUE(grid.observe(here, stamp(), true, true, bunker));
  auto foreign = stamp(11); foreign.deployment_frame = "other";
  EXPECT_FALSE(grid.observe(here, foreign, false, true, bunker));
  EXPECT_FALSE(grid.reportFailure(here, foreign, 0, true, 0, 0));
  EXPECT_FALSE(grid.correct(foreign, {here}));
  EXPECT_FALSE(grid.observe(here, stamp(9), false, true, bunker));
  EXPECT_FALSE(grid.observe(here, stamp(11, 1), false, true, bunker));
  EXPECT_FALSE(grid.observe(here, stamp(11, 3), false, true, bunker));
  EXPECT_FALSE(grid.observe(here, stamp(11, 2, 2), false, true, bunker));
  EXPECT_FALSE(grid.reportFailure(here, stamp(11), 0, true, 0, 0));
  EXPECT_EQ(grid.find(here)->state, CoverageState::kExploring);
}

TEST(CoverageGrid, EpochChangeReopensAllAndAllowsNewRevisionNumbering) {
  CoverageGrid grid(stamp());
  ASSERT_TRUE(grid.observe(here, stamp(), false, true, bunker));
  ASSERT_TRUE(grid.observe(other, stamp(), false, true, bunker));
  ASSERT_TRUE(grid.correct(stamp(0, 0, 2), {}));
  EXPECT_EQ(grid.find(here)->state, CoverageState::kExploring);
  EXPECT_EQ(grid.find(other)->state, CoverageState::kExploring);
  EXPECT_FALSE(grid.observe(here, stamp(100), false, true, bunker));
  EXPECT_TRUE(grid.observe(here, stamp(0, 0, 2), false, true, bunker));
  EXPECT_FALSE(grid.correct(stamp(100, 100, 1), {}));
}

TEST(CoverageGrid, CorrectionFencesDelayedEvidenceForPreviouslyUnseenCell) {
  CoverageGrid grid(stamp());
  ASSERT_TRUE(grid.correct(stamp(11), {here}));
  ASSERT_NE(grid.find(here), nullptr);
  EXPECT_EQ(grid.find(here)->state, CoverageState::kUnseen);
  EXPECT_FALSE(grid.observe(here, stamp(10), false, true, bunker));
  EXPECT_TRUE(grid.observe(here, stamp(11), false, true, bunker));
}

TEST(CoverageGrid, InvalidIdsAndStaleCorrectionsAreAtomic) {
  CoverageGrid grid(stamp());
  ASSERT_TRUE(grid.observe(here, stamp(), false, true, bunker));
  const CoverageCellId invalid{0, 0, 1, CoverageLayer::kGround};
  EXPECT_FALSE(grid.observe(invalid, stamp(), true, true, bunker));
  EXPECT_FALSE(grid.setClaim(invalid, 1, 1));
  EXPECT_FALSE(grid.correct(stamp(11, 3), {here, invalid}));
  EXPECT_EQ(grid.revision().solution_revision, 2u);
  EXPECT_EQ(grid.find(here)->state, CoverageState::kCovered);
  EXPECT_FALSE(grid.correct(stamp(9, 3), {here}));
  EXPECT_FALSE(grid.correct(stamp(11, 1), {here}));
}
TEST(CoverageGrid, EqualClockAuthorityHandoverFencesOldEvidenceAndFailure) {
  auto older = stamp(); older.solution_optimizer = 7; older.solution_origin = 5;
  CoverageGrid grid(older);
  ASSERT_TRUE(grid.observe(here, older, false, true, bunker));
  ASSERT_TRUE(grid.observe(other, older, false, true, bunker));
  auto newer = older; newer.solution_optimizer = 9; newer.solution_origin = 2;
  ASSERT_TRUE(grid.correct(newer, {here})); // Lower origin outranks lower optimizer.
  EXPECT_EQ(grid.find(here)->state, CoverageState::kExploring);
  EXPECT_EQ(grid.find(other)->state, CoverageState::kCovered);
  EXPECT_FALSE(grid.observe(here, older, false, true, bunker));
  EXPECT_FALSE(grid.correct(older, {here}));
  ASSERT_TRUE(grid.observe(here, newer, true, true, bunker));
  EXPECT_FALSE(grid.reportFailure(here, older, 0, true, 0, 1));
  ASSERT_TRUE(grid.reportFailure(here, newer, 0, true, 0, 1));
  EXPECT_EQ(grid.find(here)->state, CoverageState::kUnreachable);
  auto elected = newer; elected.solution_optimizer = 3;
  ASSERT_TRUE(grid.correct(elected, {here}));
  EXPECT_EQ(grid.find(here)->state, CoverageState::kExploring);
  EXPECT_FALSE(grid.correct(newer, {}));
  EXPECT_FALSE(grid.reportFailure(here, newer, 0, true, 0, 1));
}

TEST(CoverageGrid, SolutionRankMatchesClockOriginOptimizerPriorityInEitherDeliveryOrder) {
  auto loser = stamp(); loser.solution_origin = 6; loser.solution_optimizer = 1;
  auto winner = loser; winner.solution_origin = 2; winner.solution_optimizer = 9;
  EXPECT_GT(coverageSolutionRank(winner), coverageSolutionRank(loser));
  auto newer_clock = loser; ++newer_clock.solution_revision;
  newer_clock.solution_origin = std::numeric_limits<std::uint32_t>::max();
  newer_clock.solution_optimizer = std::numeric_limits<std::uint32_t>::max();
  EXPECT_GT(coverageSolutionRank(newer_clock), coverageSolutionRank(winner));
  CoverageGrid grid(winner);
  EXPECT_FALSE(grid.correct(loser, {}));
  EXPECT_TRUE(sameCoverageSolution(grid.revision(), winner));
}

TEST(CoverageGrid, RetiredGeometryDoesNotBecomeCoveredOrAcceptDelayedEvidence) {
  CoverageGrid grid(stamp());
  ASSERT_TRUE(grid.observe(here, stamp(), true, true, bunker));
  ASSERT_TRUE(grid.correct(stamp(11), {here}));
  ASSERT_TRUE(grid.retire(here, stamp(11)));
  EXPECT_TRUE(grid.find(here)->retired);
  EXPECT_EQ(grid.find(here)->state, CoverageState::kUnseen);
  EXPECT_EQ(grid.find(here)->eligible_types, 0u);
  EXPECT_FALSE(grid.observe(here, stamp(), true, true, bunker));
  ASSERT_TRUE(grid.observe(here, stamp(11), true, true, bunker));
  EXPECT_FALSE(grid.find(here)->retired);
  EXPECT_EQ(grid.find(here)->state, CoverageState::kExploring);
}

}  // namespace

TEST(CoverageGrid, OperationalFailureKeepsProvenanceAndWithdrawsOneTypeOnly) {
  CoverageGrid grid(stamp());
  ASSERT_TRUE(grid.observe(here,stamp(),true,true,bunker|spot));
  CoverageAttempt a{1,"local_grid_no_progress",11,4,"offer",stamp()};
  ASSERT_TRUE(grid.reportFailure(here,stamp(),0,true,0,30,a));
  ASSERT_TRUE(grid.reportFailure(here,stamp(),2,true,0,30,
      CoverageAttempt{3,"local_grid_no_progress",13,5,"offer",stamp()}));
  ASSERT_EQ(grid.find(here)->state,CoverageState::kUnreachable);
  EXPECT_EQ(grid.find(here)->failures[0].attempt.reason,"local_grid_no_progress");
  EXPECT_EQ(grid.find(here)->failures[0].attempt.attempt_sequence,4u);
  ASSERT_TRUE(grid.withdrawFailure(here,2));
  EXPECT_EQ(grid.find(here)->state,CoverageState::kBlocked);
  EXPECT_TRUE(grid.find(here)->failures[0].complete);
  EXPECT_FALSE(grid.find(here)->failures[2].blocked);
}
