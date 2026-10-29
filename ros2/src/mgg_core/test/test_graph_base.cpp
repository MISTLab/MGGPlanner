// Tests for the graph value types, focused on the initialisation the ROS 1
// versions left undone.

#include <gtest/gtest.h>

#include "mgg_core/graph_base.h"

namespace {

using mgg::StateVec;
using mgg::Vertex;

// REGRESSION: the ROS 1 Vertex constructor assigned twelve fields but not
// robot_id, even though it keys vertex_by_robot_id_ in the multi-robot graph
// merge. A vertex whose robot_id was never set explicitly carried whatever
// was on the heap.
TEST(Vertex, RobotIdIsInitialised) {
  const Vertex v(7, StateVec(1.0, 2.0, 3.0, 0.5));
  EXPECT_EQ(v.robot_id, 0);
  EXPECT_EQ(v.id, 7);
  EXPECT_DOUBLE_EQ(v.state[0], 1.0);
  EXPECT_DOUBLE_EQ(v.state[3], 0.5);
}

}  // namespace
