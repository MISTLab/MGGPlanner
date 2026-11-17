# Known gaps

Open behaviour items in `ros2/src`, recorded at the tidy-up of 2026-11-14
(no behaviour changed then). Each needs a trial before it is merged. Paths are
relative to `ros2/src`; the source carries a `Known gap:` comment where the
item lives in one place.

## Ground: refusals and stalls

| # | Gap | Where | Simplest remedy |
|---|---|---|---|
| 1 | Ground is judged from rock tops, giving false step refusals among rocks, and drops at a rock's foot where no return has landed: from the rock's top the column is a ledge, and it keeps a drop's 0.6 m margin against a robot on the floor below as well. Closed for uneven floor: where floor is observed beside a column within a step under the one it was reached from, the column is a drop only if it is seen through to under that floor, and a drop that is not is released (the SubT rubble column that held a robot 180 s, 2026-11-09). Open: the false steps; the drops behind rocks a step or more high (the SubT west ramp at world (-4.1, -60.8), the rock at (163.8, -49.2)); drops first seen 3 to 6 m off between lidar rings before floor beside them is observed. | `mgg_core/src/ground_layer.cpp`; tests `ADropNotSeenUnderTheFloorObservedBesideItSinceIsReleased`, `ALedgeWithItsLowerFloorSeenBesideItKeepsItsDropAndMargin`, `ThePitsFirstRowSeenAVoxelUnderItsLipStaysADrop` | For the steps, merge branch `refusal-fix` (a90a365): judge from ground the flood stepped onto. For the drops behind rocks, apply a drop's margin only to a footprint standing on the floor the column was reached from (or on floor the column is seen 0.3 m under): a robot on the lower floor then only has to keep off the column itself. |
| 2 | The lattice routes with no drop margin, but certification refuses within 0.6 m of a drop, so a route along a lip is refused instead of avoided. | `mgg_core/src/local_planner.cpp:290`, `kDropMarginM` in `mgg_core/include/mgg_core/local_planner.h:223` | Give the lattice search the same margin. |
| 3 | Roaming reports `no_gain` even when candidates existed and were all refused; the global planner reads that as explored ground. (With not one edge out of its pose admitted it now reports `boxed_in`.) | `mgg_core/src/local_planner.cpp` (`blocked_cause`), read in `mgg_ros/src/planner_guidance.cpp:65` | Report a separate cause (`candidates_refused`) and decide whether it hands over to a global target. |
| 4 | Closed: a stopped robot with somewhere to go, every way to it refused at its certificate for refused terrain under the footprint (a robot with room to turn but no certified turn, its nose over a drop, among them), is backed out along its track as where it did not move as commanded, once within a back-out's reach of a remembered spot (`stands_on_refused_terrain`). Open: from the refuge the same ways may be refused again (items 1 and 2 make the refusals); it then stands there and reports `no_gain` or `terminal`. | `mgg_core/src/local_planner.cpp` (`stands_on_refused_terrain`), `mgg_ros/src/local_planning_core.cpp` (`noteBlocked`); tests `OverADropOnlyBackingOffIsCertified`, `StandingOnRefusedTerrainIsABlockedReport` | Items 1 and 2. |
| 5 | With no target held and no `no_gain` report (`boxed_in` included), the robot waits on "waiting for reachable coverage work" with `complete=false` for ever. | `mgg_ros/src/planner_guidance.cpp:153-158` | Every blocked cause either hands over or completes after a bounded wait. |
| 6 | One cell clear of rock (`clearrule`, fd70125) or backing off tipped ground (`tiprule-wip`, 03b5d2f): neither is merged. | branches | Trial both on SubT, keep one. |
| 7 | Speed limits are not planned: a path carries none, and `speed_cap_mps` is only the stopping-distance cap. | `mgg_core/src/local_planner.cpp:524` | Add a per-pose limit to `LocalPath` if narrow passages need it. |

## Ground: targets

| # | Gap | Where | Simplest remedy |
|---|---|---|---|
| 8 | The trail route joins the goal at the trail point nearest in a straight line, so the last leg can be across a wall. | `mgg_ros/src/planner_coverage_attempts.cpp` (`mgg::trailRoute`) | Join over seen floor instead. |
| 9 | A target's level is taken from the robot's own height, not from the trail. At a ramp's foot under other robots' trails this refused every frontier left (152 as off the floor) and the robot stood 177 s with no target (`abcd3-r1`, 2026-11-14). | `mgg_ros/src/planner_coverage.cpp` | Use the trail points' heights, stored since the route home needed them (`coverage_visited_z_`; peers' in the snapshot's `trail_z`), and measure a frontier's rise from the nearest trail point. |
| 10 | A frontier part's target is its middle column in storage order, which can lie off the frontier. | `mgg_map_octomap/src/native_coverage.cpp:228` | Use the member nearest the centroid. |
| 11 | Roaming gain is a 2D count of rays on the ground grid; overhead structure can hide or fake it. | `mgg_core/src/local_planner.cpp:827` | 3D voxel rays, only if a trial shows the fault. |
| 12 | Until coverage evidence arrives, ground guidance falls back to the frontier tour over the lattice graph (`buildLocalGraph`, `refreshTour`); the `build` service and the tests `GroundRoomAndCorridorPlanTiming`, `V2OffsetGuidance*` and `test_exploration_replay` keep it alive. | `mgg_ros/src/planner_guidance.cpp:162-188`, `mgg_ros/src/planner_node.cpp:4283` | Wait for coverage evidence instead; then delete the tour with the parameters and tests only it uses. |

## Fleet: what robots tell each other

| # | Gap | Where | Simplest remedy |
|---|---|---|---|
| 22 | A target that stalls more than its last leg away is released unmarked and, being the nearest, is taken again at once; a robot in trouble on its trail repeats this every 10 s for as long as it stays there. | `mgg_ros/src/planner_coverage.cpp` (`selectCoverageTarget`, `done`) | Count releases of one target and give it up after a few, or offer the next nearest in between. |
| 23 | Maps are not shared: ground another robot's lidar saw more than 6 m from its trail still counts as fresh, and a branch is found only by driving along the trail it leaves. | `coverageVisited` | Share a coarse seen-floor grid, only if trials show the cost. |
| 24 | Robots' deployment frames drift apart (no inter-robot loop closures) and peer points are 2-D: a claim, a spent mark or a trail of a robot on another level, or a few metres off, acts as if it were here. | `peerIntents`, `peerPoints` | Carry z with the points (as `trail_z` on `fleet-home`) and compare levels. |
| 25 | A robot standing for good (boxed in, tipped) keeps the frontiers within 6 m of it as its own: its heading point is where it stands. | `coverageHeading` | Let a robot that reports no path for a bounded time stop claiming. |
| 26 | The whole snapshot, trail included (up to 600 points, about 8 kB), is re-sent whenever the position changes by 0.1 m, about once a second per moving robot. | `publishCoverageAttempts` | Send the trail's new points only, or position and heading point in a small message of their own, before running on a capped mesh. |
| 27 | Looked-at and spent marks are per robot: with the never-idle rule each robot can visit the same empty frontier in turn. In the 3-robot trials of 2026-11-14 it happened twice in one run of two (`abcd3-r2`: a Scout Mini took targets 3.7 and 3.8 m from spots where a Bunker's had ended, about 10 s in all). | `coverage_looked_`, `coverage_spent_` | Branch `fleet-intent-spent` (7fd03c0) sends the last 64 spent spots in the snapshot; untrialled, and a spot one platform gave up is not always closed to another. Merge only if a fleet run shows repeat visits that cost time. |
| 28 | A robot whose roaming gain it cannot resolve keeps roaming locally on it: a Bunker before the passage at (61.7, -36.3) drove 209 m over its own track, from 270 s on inside a 10 m box (over the run 728 planning cycles on fresh gain against 31 `no_gain`), and was given 3 targets in those 330 s (`abcd3-r1` robot_1). | `mgg_core/src/local_planner.cpp:837` (`gain`), item 3 | Let gain that stays after the robot has stood within reach of it lapse, or count candidates refused there (item 3). |
| 29 | Followers find new ground only by driving along the trails of the robots before them (maps are not shared, item 23): with every robot moving, about a third of all metres driven are within 3 m of another robot's earlier track, as before (`abcd3-r1`/`-r2`: 34 % each; `base3-r1`/`-r2`: 33 % and 29 %), and two of three robots still took the branch to x = 61 in both runs. | `coverageVisited`, `selectCoverageTarget` | Send followers to the frontiers the leaders left (their open frontiers on the wire), not along their trails. |

## Drone

| # | Gap | Where | Simplest remedy |
|---|---|---|---|
| 13 | An unseen obstacle within the 0.8 m blind ball round a drone's first pose is not refused. | `mgg_core/include/mgg_core/aerial_local_planner.h:20` | An up/down depth view. |
| 14 | A drone with no coverage evidence also falls back to the frontier tour. | `mgg_ros/src/drone_plan_request.cpp:178-183` | Remove with item 12. |
| 15 | The battery reach cap on tour costs is skipped for aerial robots, so the flight reach a drone is given (`flight_reach_m_`) bounds only its fleet bid. | `mgg_ros/src/planner_node.cpp:1399,1749` | Decide where reach is enforced (selector goal or the adapter) and delete the other. |

## Configuration and packaging

| # | Gap | Where | Simplest remedy |
|---|---|---|---|
| 16 | The local planner node loads and validates `SensorParams`, and warns "local gain is unavailable" without it, though nothing reads the sensor. | `mgg_ros/src/local_planner_node.cpp:114-123`, `LocalPlanningParams::sensor` in `mgg_ros/include/mgg_ros/local_planning_core.h` | Delete the member and the load (a config without sensors then starts silently). |
| 17 | `PlanningParams.num_loops_cutoff` is set and never read; the exploration replay accepts it as a recorded key. | `mgg_core/include/mgg_core/params.h`, `mgg_map_octomap/test/exploration_replay.cpp:316` | Drop it with the replay's legacy keys (item 12). |
| 18 | `mgg_argos` (bridge, plugins, launches, three configs) does not run with the persistent MOLA map and SwarmDeck does not use it; colcon still builds it and `tools/run_argos_demo.sh` loads it. | `mgg_argos/`, `tools/`, `ROS2_PORT_PLAN.md` | Delete the package and its tools, or connect a MOLA producer. |
| 19 | SwarmDeck still sets parameters this planner no longer has (harmless: undeclared overrides are ignored). | SwarmDeck `deploy/mgg/config/hardware.yaml`, `fleet.launch.py` (`v_homing_max`, `yaw_rate_max`), `robot.launch.py` and `hardware.launch.py` (`robot_height`) | Delete them there with their test expectations. |
| 20 | `PlanObjective.DEPARTURE_FIRST` is reserved and never answered. | `mgg_msgs/srv/PlanObjective.srv` | Remove the value and SwarmDeck's handling when the wire next changes. |
| 21 | Two upstream TODOs remain. | `mgg_core/src/graph_manager.cpp:83`, `mgg_core/src/global_graph.cpp:131` | Resolve or delete with the tour (item 12). |
