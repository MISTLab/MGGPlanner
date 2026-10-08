# The ground local planner's status (cross-plan contract C2a), published on
# <robot>/mgg/local_planner/status. The drone's viewpoint selector reuses
# this type. status is one of the four constants, matching mgg::LocalStatus.
string MOVING=moving
string WAITING_FOR_MAP=waiting_for_map
string NO_LOCAL_TARGET=no_local_target
string BLOCKED=blocked
string status
string reason
uint64 map_revision
# Echo the session and the latest accepted request (SetLocalPlannerMode).
string session_id
string request_id
builtin_interfaces/Time stamp
# Latest guidance applied; zero means unattributed (including startup/legacy).
# Zero remains valid diagnostic status but cannot reject a specific global target.
uint64 guidance_sequence_id

# Explicit cycle provenance: legacy/default false cannot finalize a type failure.
bool checks_complete
bool terminal_failure
uint64 planner_epoch
uint64 attempt_sequence
