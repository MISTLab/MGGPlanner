#include "mgg_ros/local_replay.h"

#include <iostream>
#include <map>
#include <set>
#include <string>

namespace {
constexpr const char* kUsage =
    "usage: mgg_local_replay --manifest FILE --component local --output FILE "
    "--local-params FILE [--profile-grid] [--no-budgets] "
    "[--ground-dump FILE [--ground-dump-period SIM_SECONDS]]\n";
constexpr const char* kHelp =
    "Replays a recorded ground robot's local planner inputs (manifest bundle) through\n"
    "LocalPlanningCore, open loop, and writes one JSON line per planning cycle.\n"
    "\n"
    "  --manifest FILE        bundle manifest (inputs are checked against its sha256)\n"
    "  --component local      the only component\n"
    "  --output FILE          per-cycle JSONL, then a summary line\n"
    "  --local-params FILE    the local planner's ROS parameter YAML\n"
    "  --profile-grid         per-callback and nested geometry timers (slows the cycle)\n"
    "  --no-budgets           lift every wall-clock budget of the planning cycle: the\n"
    "                         planner's search (kLocalPlanningBudgetS), candidate\n"
    "                         certification and leap budgets, the ground recheck\n"
    "                         slices and this replay's cycle deadline. A cycle then\n"
    "                         decides on the recording alone, however fast this\n"
    "                         machine or build is: two replays of one recording\n"
    "                         decide alike cycle by cycle unless the code decides\n"
    "                         differently. The decision-equality gate: replay the\n"
    "                         old and the new build with --no-budgets and compare\n"
    "                         every cycle's decisions; a change counts only if each\n"
    "                         changed cycle is explained. Timings of such a run are\n"
    "                         not the node's (its budgets cut work short).\n"
    "  --ground-dump FILE     the ground layer and voxel map, one line per period\n"
    "  --ground-dump-period S sim seconds between ground dumps (default 1)\n"
    "\n"
    "Blocked spots are forgotten, and other robots' shared ones expire, on the\n"
    "recording's sim time, with or without --no-budgets.\n";
}  // namespace

int main(int argc, char** argv) {
  std::map<std::string, std::string> options;
  const std::set<std::string> names{
      "--manifest", "--component", "--output", "--local-params",
      "--ground-dump", "--ground-dump-period"};
  bool profile_grid = false, no_budgets = false;
  for (int i = 1; i < argc;) {
    const std::string arg = argv[i];
    if (arg == "--help" || arg == "-h") {
      std::cout << kUsage << '\n' << kHelp;
      return 0;
    }
    if (arg == "--profile-grid" && !profile_grid) {
      profile_grid = true;
      ++i;
      continue;
    }
    if (arg == "--no-budgets" && !no_budgets) {
      no_budgets = true;
      ++i;
      continue;
    }
    if (!names.count(arg) || i + 1 == argc ||
        !options.emplace(arg, argv[i + 1]).second) {
      std::cerr << kUsage;
      return 2;
    }
    i += 2;
  }
  if (options["--component"] != "local" || options["--manifest"].empty() ||
      options["--output"].empty()) {
    std::cerr << "mgg_local_replay requires --manifest FILE --component local --output FILE\n";
    return 2;
  }
  double period = 1.0;
  if (!options["--ground-dump-period"].empty()) {
    try {
      period = std::stod(options["--ground-dump-period"]);
    } catch (const std::exception&) {
      std::cerr << "mgg_local_replay: --ground-dump-period is not a number\n";
      return 2;
    }
  }
  if (no_budgets) mgg::liftPlanningBudgets();
  return mgg::runLocalReplay(options["--manifest"], options["--output"],
                             options["--local-params"], profile_grid,
                             options["--ground-dump"], period);
}
