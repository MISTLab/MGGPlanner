string component_id
uint64 epoch
uint64 graph_revision
string geometry_revision
builtin_interfaces/Time source_stamp
# Validated authority transform; QueryMapBatch samples are in component frame.
geometry_msgs/Transform component_from_navigation
# Surveyed deployment placement is independent of the selected planning frame.
# Unavailable means coverage must not assume an identity placement.
bool deployment_transform_available
string deployment_frame
geometry_msgs/Transform deployment_from_component
# Full C-SLAM identity; equal-clock priority is lowest origin, then optimizer.
# Unknown/bootstrap identity is unavailable, with optimizer/origin set to -1.
bool solution_available
uint64 solution_clock
int64 solution_optimizer
int64 solution_origin
