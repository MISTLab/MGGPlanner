#ifndef MGG_ROS_LOCAL_REPLAY_H_
#define MGG_ROS_LOCAL_REPLAY_H_

#include <filesystem>

namespace mgg {
// C5 production replay. The explicit ROS parameter YAML is required until
// the manifest supports hash-listed parameter inputs. Failure returns nonzero
// without publishing a partial output; diagnostics name the missing input.
int runLocalReplay(const std::filesystem::path& manifest,
                   const std::filesystem::path& output);
// `ground_dump`, if given, receives one JSON line per `ground_dump_period_s`
// of simulated time, at a planning cycle: the ground layer's columns and the
// local voxel map they were judged on (the false-drop harness reads it).
int runLocalReplay(const std::filesystem::path& manifest,
                   const std::filesystem::path& output,
                   const std::filesystem::path& local_params,
                   bool profile_grid = false,
                   const std::filesystem::path& ground_dump = {},
                   double ground_dump_period_s = 1.0);
}  // namespace mgg
#endif
