#include "mgg_core/dirty_region.h"

#include <cmath>
#include <limits>

namespace mgg {
namespace {
std::int32_t floorToKey(double scaled) {
  constexpr double lo = std::numeric_limits<std::int32_t>::min();
  constexpr double hi = std::numeric_limits<std::int32_t>::max();
  if (!std::isfinite(scaled)) return std::numeric_limits<std::int32_t>::min();
  const double f = std::floor(scaled);
  if (f <= lo) return std::numeric_limits<std::int32_t>::min();
  if (f >= hi) return std::numeric_limits<std::int32_t>::max();
  return static_cast<std::int32_t>(f);
}
}  // namespace

VoxelKey keyOf(const Eigen::Vector3d& p, double resolution) {
  return {floorToKey(p.x() / resolution), floorToKey(p.y() / resolution),
          floorToKey(p.z() / resolution)};
}

Eigen::Vector3d centerOf(const VoxelKey& key, double resolution) {
  return resolution * (Eigen::Vector3d(double(key.x), double(key.y),
                                       double(key.z)) +
                       Eigen::Vector3d::Constant(0.5));
}

bool changeReaches(const MapChange& change,
                   const Eigen::AlignedBox3d& dependency) {
  if (change.everything) return true;
  for (const auto& box : change.boxes)
    if (boxReaches(box, dependency)) return true;
  return false;
}

}  // namespace mgg
