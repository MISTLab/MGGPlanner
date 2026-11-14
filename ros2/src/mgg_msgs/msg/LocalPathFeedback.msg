# The executor's report on the local path it drives, sent to the local
# planner. A feedback from another session or epoch is ignored.
string EXECUTING=executing
string IDLE=idle
# The executor's refusal of path sequence_id, sent at once with its reason
# logged executor-side: the planner's explicit evidence that a publication
# will not be driven (an acceptance is the first EXECUTING report naming it).
string REFUSED=refused
# The robot did not move as commanded on path sequence_id (what it was sent
# against what its odometry shows), and the executor has stopped driving it:
# the planner's evidence of something in the way that its map does not show.
string BLOCKED=blocked
std_msgs/Header header
string session_id
uint64 epoch
# The executed path; 0 when none. REFUSED, BLOCKED: the path meant.
uint64 sequence_id
# EXECUTING, IDLE, REFUSED or BLOCKED.
string state
# Distance travelled along path sequence_id, metres.
float64 progress_m
float64 speed_mps
# Braking bounds of the executor's motion fence.
float64 deceleration_mps2
float64 latency_s
float64 speed_cap_mps
