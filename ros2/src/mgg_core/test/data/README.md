# Terrain fixtures for test_footprint_plane and test_ground_layer

Ground surfaces from the SwarmDeck SubT run of 2026-09-24 (diag-run4). They
were extracted read-only from the robots' MOLA submaps in their C-SLAM
component frames.

| file | map | driven path |
|---|---|---|
| `rock_field_preplan.txt` | robot_2 (Scout Mini), only the submaps up to keyframe 622, which is what MGG had when it planned the drive onto the rocks | keyframes 612–629, 4.6 m from level floor onto the rock pile's face |
| `rock_field_now.txt` | robot_2, every submap, after the robot stuck on the face at 33 degrees | the same |
| `subt_ramp.txt` | robot_0 (Bunker), the 16 degree SubT ramp it climbed at a steady 15.8 degrees of pitch | keyframes 1285–1328, 21 m |

Each file lists `resolution` (0.2 m, MGG's MOLA grid), the keyframe base
positions as `pose x y z`, and the ground as `cell ix iy top_z`. The ground is
the highest map point in each 0.2 m column within 1.5 m of the path and
between 1.0 m below and 0.3 m above the nearest keyframe's base. That is the
surface a downward ground ray from driving height meets. Free space is not
recorded.

`make_terrain_fixtures.py <diag-run4 data dir> <output dir>` regenerates the
files from the extracted point clouds (`r2_rocks_preplan.npy`,
`r2_rocks.npy`, `r0_ramp.npy`) and the peers' `graph_solution.json`.

`subt_ceiling_ramp.txt` (test_ground_layer) is different: robot_0's live local
voxel map (MGG's rolling map, 0.2 m) on 2026-10-22, standing 4.6 m before the
crest of the SubT east ramp, which descends at 16 degrees under a ceiling 3 m
over it. Known voxels only, as runs per column: `o|f x y z_first z_last`
(occupied or free, voxel centres, odom frame); every other voxel is unknown.
It was dumped from the local planner and cropped to x 140..150, y -63.2..-56.8.

`subt_pit_lip.txt` (test_local_planner, test_ground_layer) is the same kind of
file: a Bunker's local map on the lip of the SubT deployment-area pit on
2026-10-22 (its header says where).

Four more are columns no return had landed in, read as drops (test_ground_layer), from the
replays of recorded SubT spot runs (2026-11-15, `mgg_local_replay
--ground-dump`). In these an occupied voxel's line ends with the highest
return measured in it, the floor height the rolling map reports.

| file | run, simulated time | the column (odom) | what it is |
|---|---|---|---|
| `subt_ramp_shadow.txt` | `before-ramp-r1` (2026-11-14), 129.5 s | (17.1, 0.3) | the west ramp's floor at world (-4.1, -60.8), in the lidar shadow of a rock 0.3 m high lying on the ramp, 1.75 m ahead of the robot |
| `subt_rock_wall_foot.txt` | `replay-rubble-r1` (2026-11-09), 212.3 s | (-27.7, -9.7) | level floor at world (163.8, -49.2), at the foot of a rock 0.9 m high against the wall, 1.75 m from the robot |
| `subt_rubble_far.txt` | `replay-rubble-r4` (2026-11-09), 62.1 s | (4.3, -2.7) | level floor at world (195.8, -42.2), 4.3 m ahead of the robot, between two lidar rings |
| `subt_rubble_near.txt` | the same run, 68.2 s | (4.3, -2.7) | the same floor, the robot standing 1.4 m from it for the next 180 s: no return lands in it inside the lidar's blind cone |

`make_voxel_excerpt.py <ground dump> <simulated s> <column kx> <column ky>
<output> <title>` writes such a file from a ground dump: the map within 3 m of
the robot and of the column.
