#include "mgg_ros/local_replay.h"

#include <iostream>
#include <map>
#include <set>
#include <string>

int main(int argc, char** argv) {
  std::map<std::string, std::string> options;
  const std::set<std::string> names{
      "--manifest", "--component", "--output", "--local-params",
      "--ground-dump", "--ground-dump-period"};
  bool profile_grid = false;
  for (int i = 1; i < argc;) {
    if (std::string(argv[i]) == "--profile-grid" && !profile_grid) {
      profile_grid = true;
      ++i;
      continue;
    }
    if (!names.count(argv[i]) || i + 1 == argc ||
        !options.emplace(argv[i], argv[i + 1]).second) {
      std::cerr << "usage: mgg_local_replay --manifest FILE --component local "
                   "--output FILE --local-params FILE [--profile-grid] "
                   "[--ground-dump FILE [--ground-dump-period SIM_SECONDS]]\n";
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
  return mgg::runLocalReplay(options["--manifest"], options["--output"],
                             options["--local-params"], profile_grid,
                             options["--ground-dump"], period);
}
