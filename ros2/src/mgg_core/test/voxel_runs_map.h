// A robot's live voxel map read from test/data: known voxels as runs per
// 0.2 m column ("o"|"f" x y z_first z_last, voxel centres), every other
// voxel unknown (test/data/README.md). A sixth field on an "o" line of one
// voxel is the highest return measured in it, which ground rays then report
// as the rolling map does; without it they report the voxel's centre.

#ifndef MGG_CORE_TEST_VOXEL_RUNS_MAP_H_
#define MGG_CORE_TEST_VOXEL_RUNS_MAP_H_

#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <tuple>

#include "terrain_fixture.h"

namespace mgg_test {

class VoxelRunsMap : public TerrainFixture {
 public:
  explicit VoxelRunsMap(const std::string& path) : TerrainFixture(0.2, {}) { read(path); }
  /// Replaces the map with another file's: the same place, later.
  void read(const std::string& path) {
    cells_.clear();
    surfaces_.clear();
    box_.setEmpty();
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line)) {
      std::istringstream fields(line);
      std::string kind;
      double x, y, z0, z1;
      if (!(fields >> kind >> x >> y >> z0 >> z1) || (kind != "o" && kind != "f")) continue;
      double surface;
      if (kind == "o" && key(z0) == key(z1) && fields >> surface)
        surfaces_[{key(x), key(y), key(z0)}] = surface;
      for (long z = key(z0); z <= key(z1); ++z)
        cells_[{key(x), key(y), z}] =
            kind == "o" ? mgg::VoxelStatus::kOccupied : mgg::VoxelStatus::kFree;
      box_.extend(Eigen::Vector3d(x, y, z0)).extend(Eigen::Vector3d(x, y, z1));
    }
    box_ = Eigen::AlignedBox3d(box_.min() - Eigen::Vector3d::Constant(0.1),
                               box_.max() + Eigen::Vector3d::Constant(0.1));
  }
  std::optional<Eigen::AlignedBox3d> windowBounds() const override { return box_; }
  mgg::VoxelStatus getVoxelStatus(const Eigen::Vector3d& p) const override {
    return at(key(p.x()), key(p.y()), key(p.z()));
  }
  mgg::VoxelStatus getGroundRayStatus(const Eigen::Vector3d& a, const Eigen::Vector3d& b,
                                      bool stop, Eigen::Vector3d& end) const override {
    const auto status = getRayStatus(a, b, stop, end);
    if (status == mgg::VoxelStatus::kOccupied) {
      const auto found = surfaces_.find({key(end.x()), key(end.y()), key(end.z())});
      if (found != surfaces_.end()) end.z() = found->second;
    }
    return status;
  }
  // Vertical ground rays step voxel by voxel; any other is sampled.
  mgg::VoxelStatus getRayStatus(const Eigen::Vector3d& a, const Eigen::Vector3d& b,
                                bool stop, Eigen::Vector3d& end) const override {
    const Eigen::Vector3d d = b - a;
    const int n = std::max(1, static_cast<int>(std::ceil(d.norm() / 0.05)));
    bool unknown = false;
    for (int i = 0; i <= n; ++i) {
      const Eigen::Vector3d p = a + d * (double(i) / n);
      const auto status = getVoxelStatus(p);
      if (status == mgg::VoxelStatus::kOccupied) {
        end = {(key(p.x()) + 0.5) * 0.2, (key(p.y()) + 0.5) * 0.2, (key(p.z()) + 0.5) * 0.2};
        return status;
      }
      if (status == mgg::VoxelStatus::kUnknown) {
        unknown = true;
        if (stop) { end = p; return status; }
      }
    }
    end = b;
    return unknown ? mgg::VoxelStatus::kUnknown : mgg::VoxelStatus::kFree;
  }
  mgg::VoxelStatus getBoxStatus(const Eigen::Vector3d& p, const Eigen::Vector3d& size,
                                bool stop) const override {
    const Eigen::Vector3d lo = p - size / 2, hi = p + size / 2;
    bool unknown = false;
    for (long x = key(lo.x()); x <= key(hi.x()); ++x)
      for (long y = key(lo.y()); y <= key(hi.y()); ++y)
        for (long z = key(lo.z()); z <= key(hi.z()); ++z) {
          const auto status = at(x, y, z);
          if (status == mgg::VoxelStatus::kOccupied) return status;
          unknown |= status == mgg::VoxelStatus::kUnknown;
        }
    return stop && unknown ? mgg::VoxelStatus::kUnknown : mgg::VoxelStatus::kFree;
  }
  mgg::VoxelStatus getPathStatus(const Eigen::Vector3d& a, const Eigen::Vector3d& b,
                                 const Eigen::Vector3d& size, bool stop) const override {
    const int n = std::max(1, static_cast<int>(std::ceil((b - a).norm() / 0.1)));
    bool unknown = false;
    for (int i = 0; i <= n; ++i) {
      const auto status = getBoxStatus(a + (b - a) * (double(i) / n), size, stop);
      if (status == mgg::VoxelStatus::kOccupied) return status;
      unknown |= status == mgg::VoxelStatus::kUnknown;
    }
    return unknown ? mgg::VoxelStatus::kUnknown : mgg::VoxelStatus::kFree;
  }

 private:
  static long key(double v) { return std::lround(std::floor(v / 0.2 + 1e-6)); }
  mgg::VoxelStatus at(long x, long y, long z) const {
    const auto it = cells_.find({x, y, z});
    return it == cells_.end() ? mgg::VoxelStatus::kUnknown : it->second;
  }
  std::map<std::tuple<long, long, long>, mgg::VoxelStatus> cells_;
  std::map<std::tuple<long, long, long>, double> surfaces_;
  Eigen::AlignedBox3d box_;
};

}  // namespace mgg_test
#endif
