#include <gtest/gtest.h>
#include "mgg_ros/aerial_home_leg.h"
namespace {
using namespace mgg;
CoverageRoute trail(std::initializer_list<Eigen::Vector3d> points) {
  CoverageRoute route; route.status=CoverageRouteStatus::kReached; route.points=points; return route;
}
const auto identity=Eigen::Isometry3d::Identity();
const auto admit=[](const std::vector<StateVec>& p){return p;};
TEST(AerialHomeLeg, PreservesCornersAndStopsAtRecordedHoverBeforeStartupDescent) {
  auto route=trail({{2,2,2},{0,2,2},{0,0,2},{0,0,1},{0,0,0}});
  auto leg=aerialHomeLeg(route,identity,{2,2,2,0},{0,0,2,0},admit);
  ASSERT_EQ(leg.status,AerialHomeLegStatus::kComplete);
  bool corner=false;
  for(const auto& p:leg.path){EXPECT_DOUBLE_EQ(p.z(),2);corner|=(p.head<3>()-Eigen::Vector3d(0,2,2)).norm()<1e-9;}
  EXPECT_TRUE(leg.home_route_length_available);
  EXPECT_DOUBLE_EQ(leg.estimated_home_route_length_m,4);
  EXPECT_TRUE(corner);EXPECT_TRUE(leg.path.back().head<3>().isApprox(Eigen::Vector3d(0,0,2)));
}
TEST(AerialHomeLeg, RollingAdmissionPrefixIsContinuationNeverArrival) {
  auto route=trail({{3,0,2},{2,0,2},{1,0,2},{0,0,2}});
  auto leg=aerialHomeLeg(route,identity,{3,0,2,0},{0,0,2,0},[](const auto& p){return std::vector<StateVec>(p.begin(),p.begin()+std::min<std::size_t>(3,p.size()));});
  EXPECT_EQ(leg.status,AerialHomeLegStatus::kContinue);ASSERT_EQ(leg.path.size(),3u);EXPECT_DOUBLE_EQ(leg.path.back().x(),2);
  EXPECT_TRUE(leg.home_route_length_available);
  EXPECT_DOUBLE_EQ(leg.estimated_home_route_length_m,3);
}
TEST(AerialHomeLeg, GrowingReturnTrailDoesNotUndoAlreadyFlownLeg) {
  auto route=trail({{1,0,2},{2,0,2},{3,0,2},{2,0,2},{1,0,2},{0,0,2}});
  auto leg=aerialHomeLeg(route,identity,{1,0,2,0},{0,0,2,0},admit);
  ASSERT_EQ(leg.status,AerialHomeLegStatus::kComplete);
  for(const auto& p:leg.path)EXPECT_LE(p.x(),1);
}
TEST(AerialHomeLeg, RejectsDisconnectedGroundOnlyAndUnadmittedGoals) {
  auto route=trail({{2,0,2},{0,0,2}});
  route.status=CoverageRouteStatus::kDisconnected;
  EXPECT_EQ(aerialHomeLeg(route,identity,{2,0,2,0},{0,0,2,0},admit).status,AerialHomeLegStatus::kBlocked);
  EXPECT_EQ(aerialHomeLeg(trail({{2,0,2},{0,0,0}}),identity,{2,0,2,0},{0,0,2,0},admit).status,AerialHomeLegStatus::kBlocked);
  EXPECT_EQ(aerialHomeLeg(trail({{2,0,2},{0,0,2}}),identity,{2,0,2,0},{0,0,2,0},[](const auto&){return std::vector<StateVec>{};}).status,AerialHomeLegStatus::kBlocked);
}
TEST(AerialHomeLeg, FinalHoverConnectorRequiresAdmissionAndExactAltitude) {
  auto route=trail({{2,0,2},{.2,0,2},{0,0,0}});
  auto leg=aerialHomeLeg(route,identity,{2,0,2,0},{0,0,2,0},[](const auto& p){auto out=p;if(out.size()>2)out.pop_back();return out;});
  EXPECT_EQ(leg.status,AerialHomeLegStatus::kContinue);
  EXPECT_GT(leg.path.back().x(),0);
}
TEST(AerialHomeLeg, RejectsModifiedOrStationaryAdmittedPrefix) {
  auto route=trail({{2,0,2},{0,0,2}});
  auto modified=[](const auto& p){auto out=p;out.back().x()+=.01;return out;};
  EXPECT_EQ(aerialHomeLeg(route,identity,{2,0,2,0},{0,0,2,0},modified).status,AerialHomeLegStatus::kBlocked);
  auto stationary=[](const auto& p){return std::vector<StateVec>(p.begin(),p.begin()+std::min<std::size_t>(2,p.size()));};
  EXPECT_EQ(aerialHomeLeg(trail({{2,0,2},{2.01,0,2},{0,0,2}}),identity,{2,0,2,0},{0,0,2,0},stationary).status,AerialHomeLegStatus::kBlocked);
}
TEST(AerialHomeLeg, PhysicalStartNeedsNoDwellButEveryFutureGoalDoes) {
  auto route=trail({{2,0,2},{0,0,2}});
  // A current occupied/inflated start is EGO's departure responsibility.
  // This admission rejects that point if asked to treat it as a new goal.
  auto future=[](const std::vector<StateVec>& input) {
    std::vector<StateVec> result{input.front()};
    for(std::size_t i=1;i<input.size();++i) {
      if(input[i].x() >= 2) break;
      result.push_back(input[i]);
    }
    return result;
  };
  auto leg=aerialHomeLeg(route,identity,{2,0,2,0},{0,0,2,0},future);
  ASSERT_EQ(leg.status,AerialHomeLegStatus::kComplete);
  EXPECT_DOUBLE_EQ(leg.path.back().x(),0);
  auto unknown=[](const std::vector<StateVec>& input) {
    return std::vector<StateVec>{input.front()};
  };
  EXPECT_EQ(aerialHomeLeg(route,identity,{2,0,2,0},{0,0,2,0},unknown).status,
            AerialHomeLegStatus::kBlocked);
}
}
