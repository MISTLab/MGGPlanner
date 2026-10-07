// Incremental drone frontiers: free voxels next to unknown ones, kept up to
// date from MapChange boxes plus a one-voxel halo, grouped into 26-connected
// clusters split down to 4 m. The full recompute below is the reference the
// incremental units must match after every scan and scroll.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <random>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <vector>

#include "drone_world.h"
#include "mgg_core/dirty_region.h"
#include "mgg_map_octomap/drone_frontiers.h"
#include "mgg_map_octomap/rolling_voxel_map.h"

namespace mgg {
/// Reads DroneFrontiers' work state, so tests can show an expired budget
/// does no work.
struct DroneFrontiersTestAccess {
  /// Regrowth progress only: retirement, dissolution, seeds, building, ids.
  static std::vector<std::size_t> regrowth(const DroneFrontiers& f) {
    std::vector<std::size_t> p{f.retire_pos_,
                               f.dissolve_pos_,
                               f.seed_pos_,
                               f.retired_.size(),
                               std::size_t(f.next_cluster_id_),
                               std::size_t(f.next_component_),
                               std::size_t(f.building_.has_value())};
    if (f.building_)
      p.insert(p.end(), {std::size_t(f.building_->id),
                         f.building_->voxels.size(), f.building_->flooded,
                         std::size_t(f.building_->split_started),
                         f.building_->split_stack.size(),
                         f.building_->clusters.size(), f.building_->named});
    return p;
  }
  /// All work state: classification and regrowth.
  static std::vector<std::size_t> progress(const DroneFrontiers& f) {
    std::vector<std::size_t> p = regrowth(f);
    p.insert(p.end(), {f.frontier_.size(), f.components_.size(),
                       f.intake_.size(), f.intake_pos_, f.queue_.size(),
                       f.order_.size(), f.dissolve_.size(), f.seeds_.size(),
                       f.unassigned_chunks_.size()});
    return p;
  }
  /// No change box or chunk is left to classify.
  static bool classificationDone(const DroneFrontiers& f) {
    return f.intake_.empty() && f.order_.empty();
  }
  /// A build has named some, not all, of its clusters.
  static bool midNaming(const DroneFrontiers& f) {
    return f.building_ && f.building_->named > 0 &&
           f.building_->named < f.building_->clusters.size();
  }
  static bool building(const DroneFrontiers& f) {
    return f.building_.has_value();
  }
  static std::size_t named(const DroneFrontiers& f) {
    return f.building_ ? f.building_->named : 0;
  }
  static std::size_t retired(const DroneFrontiers& f) {
    return f.retired_.size();
  }
  static std::size_t dissolving(const DroneFrontiers& f) {
    return f.dissolve_.size();
  }
};
}  // namespace mgg

namespace {

using mgg::DroneCluster;
using mgg::DroneFrontiers;
using mgg::FrontierUpdate;
using mgg::MapChange;
using mgg::RollingVoxelMap;
using mgg::VoxelKey;
using mgg::VoxelStatus;
using mgg::test::droneScan;
using mgg::test::droneWindowParams;

using Key = std::array<int, 3>;
using ClusterSets = std::vector<std::vector<Key>>;

Eigen::Vector3i toVector3i(const VoxelKey& key) {
  return Eigen::Vector3i(key.x, key.y, key.z);
}

Key toKey(const Eigen::Vector3i& v) { return {v.x(), v.y(), v.z()}; }

Eigen::Vector3d centre(const Key& k, double resolution) {
  return resolution * (Eigen::Vector3d(k[0], k[1], k[2]) +
                       Eigen::Vector3d::Constant(0.5));
}

std::function<bool()> never() {
  return [] { return false; };
}

/// The reference: every window voxel reclassified, 26-connected components
/// flooded, split at the median of the longest axis down to `max_extent_m`,
/// clusters under `min_voxels` dropped. Sorted for comparison.
ClusterSets referenceClusters(const RollingVoxelMap& map, int min_voxels = 10,
                              double max_extent_m = 4.0) {
  const double res = map.getResolution();
  const Eigen::AlignedBox3d window = map.window();
  if (window.isEmpty()) return {};
  Key lo, hi;
  for (int a = 0; a < 3; ++a) {
    lo[a] = int(std::floor(window.min()[a] / res + 1e-6));
    hi[a] = int(std::floor(window.max()[a] / res - 1e-6));
  }
  const auto status = [&](const Key& k) {
    return map.getVoxelStatus(centre(k, res));
  };
  std::set<Key> frontier;
  for (int x = lo[0]; x <= hi[0]; ++x)
    for (int y = lo[1]; y <= hi[1]; ++y)
      for (int z = lo[2]; z <= hi[2]; ++z) {
        const Key k{x, y, z};
        if (status(k) != VoxelStatus::kFree) continue;
        static const int kFaces[6][3] = {{1, 0, 0},  {-1, 0, 0}, {0, 1, 0},
                                         {0, -1, 0}, {0, 0, 1},  {0, 0, -1}};
        for (const auto& f : kFaces)
          if (status({x + f[0], y + f[1], z + f[2]}) == VoxelStatus::kUnknown) {
            frontier.insert(k);
            break;
          }
      }

  ClusterSets out;
  std::function<void(std::vector<Key>)> split = [&](std::vector<Key> voxels) {
    Key mn = voxels.front(), mx = voxels.front();
    for (const Key& k : voxels)
      for (int a = 0; a < 3; ++a) {
        mn[a] = std::min(mn[a], k[a]);
        mx[a] = std::max(mx[a], k[a]);
      }
    int axis = 0;
    for (int a = 1; a < 3; ++a)
      if (mx[a] - mn[a] > mx[axis] - mn[axis]) axis = a;
    if ((mx[axis] - mn[axis] + 1) * res <= max_extent_m + 1e-9) {
      if (int(voxels.size()) >= min_voxels) {
        std::sort(voxels.begin(), voxels.end());
        out.push_back(voxels);
      }
      return;
    }
    std::vector<int> coords;
    for (const Key& k : voxels) coords.push_back(k[axis]);
    std::sort(coords.begin(), coords.end());
    int median = coords[coords.size() / 2];
    if (median == coords.front()) ++median;
    std::vector<Key> left, right;
    for (const Key& k : voxels) (k[axis] < median ? left : right).push_back(k);
    split(left);
    split(right);
  };

  std::set<Key> seen;
  for (const Key& seed : frontier) {
    if (seen.count(seed)) continue;
    std::vector<Key> component{seed}, stack{seed};
    seen.insert(seed);
    while (!stack.empty()) {
      const Key k = stack.back();
      stack.pop_back();
      for (int dx = -1; dx <= 1; ++dx)
        for (int dy = -1; dy <= 1; ++dy)
          for (int dz = -1; dz <= 1; ++dz) {
            const Key n{k[0] + dx, k[1] + dy, k[2] + dz};
            if (!frontier.count(n) || seen.count(n)) continue;
            seen.insert(n);
            component.push_back(n);
            stack.push_back(n);
          }
    }
    split(component);
  }
  std::sort(out.begin(), out.end());
  return out;
}

ClusterSets clusterSets(const FrontierUpdate& update) {
  ClusterSets out;
  for (const DroneCluster& c : update.clusters) {
    std::vector<Key> voxels;
    for (const auto& v : c.voxels) voxels.push_back(toKey(v));
    std::sort(voxels.begin(), voxels.end());
    out.push_back(voxels);
  }
  std::sort(out.begin(), out.end());
  return out;
}

bool contains(const std::vector<DroneCluster>& clusters,
              const Eigen::Vector3i& voxel) {
  for (const DroneCluster& c : clusters)
    if (std::find(c.voxels.begin(), c.voxels.end(), voxel) != c.voxels.end())
      return true;
  return false;
}

TEST(DroneFrontiers, KeysMatchRollingMap) {
  RollingVoxelMap map(droneWindowParams());
  map.recenter({3.3, -7.7, 41.9});
  const Eigen::AlignedBox3d window = map.window();
  std::mt19937 rng(20261003);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  for (int i = 0; i < 1000; ++i) {
    const Eigen::Vector3d p =
        window.min() + (window.sizes().array() *
                        Eigen::Array3d(u(rng), u(rng), u(rng)))
                           .matrix();
    EXPECT_EQ(mgg::droneVoxelKey(map, p), toVector3i(map.keyOf(p)));
  }
}

TEST(DroneFrontiers, Halo) {
  RollingVoxelMap map(droneWindowParams());
  const double res = map.getResolution();
  const Eigen::Vector3d robot(0.1, 0.1, 1.1);
  DroneFrontiers frontiers;
  FrontierUpdate update;
  // A free block x in [0, 9], y in [0, 4], z in [5, 9], closed at x = 10.
  for (int y = 0; y <= 4; ++y)
    for (int z = 5; z <= 9; ++z) {
      const MapChange change = map.insertScan(
          {centre({10, y, z}, res)}, centre({0, y, z}, res), robot);
      update = frontiers.update(map, change, 0.0, never());
    }
  const Key f{5, 0, 7};
  const Key u{5, -1, 7};
  ASSERT_EQ(map.getVoxelStatus(centre(f, res)), VoxelStatus::kFree);
  ASSERT_EQ(map.getVoxelStatus(centre(u, res)), VoxelStatus::kUnknown);
  const Eigen::Vector3i previous_frontier(f[0], f[1], f[2]);
  ASSERT_TRUE(contains(update.clusters, previous_frontier));

  // Observe U, f's only unknown neighbour, across the face y = 0: a ray
  // through already-free voxels ending on U.
  const MapChange change =
      map.insertScan({centre(u, res)}, centre({5, 3, 7}, res), robot);
  ASSERT_EQ(map.getVoxelStatus(centre(u, res)), VoxelStatus::kOccupied);
  const Eigen::Vector3d half = Eigen::Vector3d::Constant(0.05);
  const Eigen::AlignedBox3d f_probe(centre(f, res) - half,
                                    centre(f, res) + half);
  ASSERT_FALSE(mgg::changeReaches(change, f_probe));
  update = frontiers.update(map, change, 0.1, never());
  EXPECT_FALSE(contains(update.clusters, previous_frontier));
  EXPECT_EQ(clusterSets(update), referenceClusters(map));
}

TEST(DroneFrontiers, ReferenceFlight) {
  RollingVoxelMap map(droneWindowParams());
  const auto tunnel = mgg::test::droneTunnel();
  DroneFrontiers frontiers;
  for (int step = 0; step < 60; ++step) {
    const Eigen::Vector3d robot(0.1 + 0.6 * step, 0.1,
                                1.1 + 0.2 * (step % 6));
    const MapChange change = step % 4 == 3 ? map.recenter(robot)
                                           : droneScan(map, tunnel, robot);
    const FrontierUpdate update =
        frontiers.update(map, change, 0.1 * step, never());
    ASSERT_TRUE(update.complete) << "step " << step;
    EXPECT_EQ(update.map_revision, map.revision()) << "step " << step;
    const ClusterSets incremental_voxels = clusterSets(update);
    const ClusterSets full_recompute_voxels = referenceClusters(map);
    ASSERT_FALSE(full_recompute_voxels.empty()) << "step " << step;
    ASSERT_EQ(incremental_voxels, full_recompute_voxels) << "step " << step;
  }
}

TEST(DroneFrontiers, BudgetLeavesPending) {
  RollingVoxelMap map(droneWindowParams());
  const Eigen::Vector3d robot(0.1, 0.1, 1.1);
  const MapChange change = droneScan(map, mgg::test::droneRoom(), robot);
  DroneFrontiers frontiers;
  int checks = 0;
  const FrontierUpdate first =
      frontiers.update(map, change, 0.0, [&] { return ++checks > 3; });
  EXPECT_FALSE(first.complete);
  EXPECT_FALSE(first.pending_regions.empty());
  EXPECT_EQ(checks, 4);

  const FrontierUpdate second =
      frontiers.update(map, MapChange{}, 0.1, never());
  EXPECT_TRUE(second.complete);
  EXPECT_TRUE(second.pending_regions.empty());
  const ClusterSets second_voxels = clusterSets(second);
  const ClusterSets full_recompute_voxels = referenceClusters(map);
  EXPECT_FALSE(full_recompute_voxels.empty());
  EXPECT_EQ(second_voxels, full_recompute_voxels);
}

TEST(DroneFrontiers, ScrollNeedsObservation) {
  RollingVoxelMap map(droneWindowParams());
  const auto tunnel = mgg::test::droneTunnel();
  const Eigen::Vector3d home(20.1, 0.1, 1.1);
  DroneFrontiers frontiers;
  FrontierUpdate update =
      frontiers.update(map, droneScan(map, tunnel, home), 0.0, never());
  // The window spans x in [10, 30]; the slab x in [10, 16] scrolls out.
  const Eigen::AlignedBox3d slab(Eigen::Vector3d(10, -10, -3),
                                 Eigen::Vector3d(16, 10, 5));
  const auto inside_slab = [&](const FrontierUpdate& u) {
    std::vector<uint64_t> ids;
    for (const DroneCluster& c : u.clusters)
      for (const auto& v : c.voxels)
        if (slab.contains(centre(toKey(v), map.getResolution()))) {
          ids.push_back(c.id);
          break;
        }
    return ids;
  };
  ASSERT_FALSE(inside_slab(update).empty());

  update = frontiers.update(map, map.recenter(home + Eigen::Vector3d(6, 0, 0)),
                            0.1, never());
  update = frontiers.update(map, map.recenter(home), 0.2, never());
  const Eigen::Vector3d slab_centre(13.1, 0.1, 1.1);
  for (int i = 0; i <= 20; ++i)
    update = frontiers.update(map, MapChange{}, 0.2 + 0.1 * i, never());
  EXPECT_EQ(map.getVoxelStatus(slab_centre), VoxelStatus::kUnknown);
  const auto clusters_inside_slab = inside_slab(update);
  EXPECT_TRUE(clusters_inside_slab.empty());
  EXPECT_FALSE(update.clusters.empty());
  EXPECT_TRUE(update.complete);
  EXPECT_EQ(clusterSets(update), referenceClusters(map));
}

TEST(DroneFrontiers, VerticalWindow) {
  RollingVoxelMap map(droneWindowParams());
  const auto chamber = mgg::test::droneChamberWithPit();
  DroneFrontiers frontiers;
  FrontierUpdate update;
  for (int step = 0; step <= 16; ++step) {
    const Eigen::Vector3d robot(0.1, 0.1, 1.1 + 0.5 * step);
    update = frontiers.update(map, droneScan(map, chamber, robot), 0.1 * step,
                              never());
  }
  const mgg::MapInterface& interface = map;
  ASSERT_TRUE(interface.windowBounds());
  const Eigen::AlignedBox3d window = *interface.windowBounds();
  EXPECT_FALSE(window.contains(Eigen::Vector3d(0, 0, 0.5)));
  EXPECT_TRUE(window.contains(Eigen::Vector3d(0, 0, 12.9)));
  ASSERT_FALSE(update.clusters.empty());
  for (const DroneCluster& c : update.clusters) {
    EXPECT_TRUE(window.contains(c.bounds)) << "cluster " << c.id;
    EXPECT_LE(c.bounds.sizes().maxCoeff(), 4.0 + 1e-9);
    EXPECT_GE(c.voxels.size(), 10u);
  }
  EXPECT_EQ(clusterSets(update), referenceClusters(map));
}

TEST(DroneFrontiers, ParameterValidation) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  EXPECT_THROW(DroneFrontiers(10, 0.0), std::invalid_argument);
  EXPECT_THROW(DroneFrontiers(10, -1.0), std::invalid_argument);
  EXPECT_THROW(DroneFrontiers(10, nan), std::invalid_argument);
  EXPECT_THROW(DroneFrontiers(10, inf), std::invalid_argument);
  EXPECT_THROW(DroneFrontiers(0, 4.0), std::invalid_argument);
  EXPECT_NO_THROW(DroneFrontiers(1, 0.1));
}

// An extent below one voxel (0.1 m at 0.2 m) cannot be met by splitting:
// splitting stops at single voxels.
TEST(DroneFrontiers, SubVoxelExtentTerminates) {
  RollingVoxelMap map(droneWindowParams());
  const MapChange change =
      droneScan(map, mgg::test::droneRoom(), Eigen::Vector3d(0.1, 0.1, 1.1));
  DroneFrontiers frontiers(1, 0.1);
  const FrontierUpdate update = frontiers.update(map, change, 0.0, never());
  EXPECT_TRUE(update.complete);
  ASSERT_FALSE(update.clusters.empty());
  for (const DroneCluster& c : update.clusters) ASSERT_EQ(c.voxels.size(), 1u);
  EXPECT_EQ(clusterSets(update), referenceClusters(map, 1, 0.2));
}

// One observed voxel dissolves a large component; its regrowth runs out of
// budget and resumes over later updates, while another observation lands
// mid-regrowth. A reported stale frontier is always inside a pending region.
TEST(DroneFrontiers, RegrowthResumes) {
  RollingVoxelMap map(droneWindowParams());
  const double res = map.getResolution();
  const Eigen::Vector3d robot(0.1, 0.1, 1.1);
  DroneFrontiers frontiers;
  FrontierUpdate update;
  // A free block x in [0, 44], y in [0, 14], z in [5, 19], closed at
  // x = 45: its shell is one component of about 3000 frontier voxels.
  for (int y = 0; y <= 14; ++y)
    for (int z = 5; z <= 19; ++z)
      update = frontiers.update(
          map,
          map.insertScan({centre({45, y, z}, res)}, centre({0, y, z}, res),
                         robot),
          0.0, never());
  const Eigen::Vector3i f1(22, 0, 12), f2(10, 14, 12);
  ASSERT_TRUE(contains(update.clusters, f1));
  ASSERT_TRUE(contains(update.clusters, f2));

  int calls = 0;
  const std::function<bool()> one_check = [&] { return calls++ >= 1; };
  const auto covered = [&](const FrontierUpdate& u, const Eigen::Vector3i& v) {
    const Eigen::Vector3d p = centre(toKey(v), res);
    for (const auto& region : u.pending_regions)
      if (region.contains(p)) return true;
    return false;
  };

  // Observe f1's only unknown neighbour, with a budget that lasts exactly
  // through classification: regrowth, from retiring the dissolved
  // component's clusters on, does nothing.
  MapChange change = map.insertScan({centre({22, -1, 12}, res)},
                                    centre({22, 5, 12}, res), robot);
  {
    const auto before = mgg::DroneFrontiersTestAccess::regrowth(frontiers);
    std::size_t budget_calls = 0;
    const FrontierUpdate classified =
        frontiers.update(map, change, 0.0, [&] {
          ++budget_calls;
          return mgg::DroneFrontiersTestAccess::classificationDone(frontiers);
        });
    EXPECT_GE(budget_calls, 2u);
    EXPECT_TRUE(mgg::DroneFrontiersTestAccess::classificationDone(frontiers));
    EXPECT_EQ(mgg::DroneFrontiersTestAccess::regrowth(frontiers), before);
    EXPECT_FALSE(classified.complete);
    EXPECT_FALSE(contains(classified.clusters, f1));
  }
  change = MapChange{};
  int incomplete_updates = 0;
  bool second_observed = false;
  for (int i = 0; i < 1000; ++i) {
    if (change.boxes.empty()) {
      // An already expired budget does no work in any phase, retirement and
      // id assignment included, and is consulted at most once.
      const auto before = mgg::DroneFrontiersTestAccess::progress(frontiers);
      int probe_calls = 0;
      frontiers.update(map, MapChange{}, 0.1 * i, [&] {
        ++probe_calls;
        return true;
      });
      EXPECT_LE(probe_calls, 1);
      EXPECT_EQ(mgg::DroneFrontiersTestAccess::progress(frontiers), before)
          << "update " << i;
    }
    calls = 0;
    update = frontiers.update(map, change, 0.1 * i, one_check);
    change = MapChange{};
    if (update.complete) break;
    ++incomplete_updates;
    EXPECT_FALSE(update.pending_regions.empty());
    if (contains(update.clusters, f1)) {
      EXPECT_TRUE(covered(update, f1));
    }
    if (second_observed && contains(update.clusters, f2)) {
      EXPECT_TRUE(covered(update, f2));
    }
    if (incomplete_updates == 4) {
      // Observe f2's only unknown neighbour while regrowth is in progress.
      change = map.insertScan({centre({10, 15, 12}, res)},
                              centre({10, 8, 12}, res), robot);
      second_observed = true;
    }
  }
  ASSERT_TRUE(update.complete);
  // Each observation's grown box is 3 x 3 x 3 voxels, at most 8 chunks to
  // classify: the other slices are regrowth.
  EXPECT_GT(incomplete_updates, 16);
  EXPECT_FALSE(contains(update.clusters, f1));
  EXPECT_FALSE(contains(update.clusters, f2));
  EXPECT_EQ(clusterSets(update), referenceClusters(map));
}

// C10: while one component is still being regrown, another that finished
// reports its clusters outside every pending region.
TEST(DroneFrontiers, FinishedComponentNotPending) {
  RollingVoxelMap map(droneWindowParams());
  const double res = map.getResolution();
  const Eigen::Vector3d robot(0.1, 0.1, 1.1);
  DroneFrontiers frontiers;
  FrontierUpdate update;
  // A: x in [0, 9], y in [0, 4], z in [5, 9]. B, 3 m away and nearly 20
  // times larger: x in [0, 44], y in [20, 34], z in [5, 19].
  for (int y = 0; y <= 4; ++y)
    for (int z = 5; z <= 9; ++z)
      update = frontiers.update(
          map,
          map.insertScan({centre({10, y, z}, res)}, centre({0, y, z}, res),
                         robot),
          0.0, never());
  for (int y = 20; y <= 34; ++y)
    for (int z = 5; z <= 19; ++z)
      update = frontiers.update(
          map,
          map.insertScan({centre({45, y, z}, res)}, centre({0, y, z}, res),
                         robot),
          0.0, never());
  const Eigen::AlignedBox3d a_box(Eigen::Vector3d(0, 0, 1),
                                  Eigen::Vector3d(2, 1, 2));
  const Eigen::AlignedBox3d b_box(Eigen::Vector3d(0, 4, 1),
                                  Eigen::Vector3d(9, 7, 4));
  const auto voxels_in = [&](const FrontierUpdate& u,
                             const Eigen::AlignedBox3d& box) {
    std::vector<Eigen::Vector3d> out;
    for (const DroneCluster& c : u.clusters)
      for (const auto& v : c.voxels)
        if (box.contains(centre(toKey(v), res)))
          out.push_back(centre(toKey(v), res));
    return out;
  };
  ASSERT_FALSE(voxels_in(update, a_box).empty());
  ASSERT_FALSE(voxels_in(update, b_box).empty());

  // Observe one face voxel's only unknown neighbour in each block.
  MapChange change = map.insertScan({centre({5, -1, 7}, res)},
                                    centre({5, 3, 7}, res), robot);
  const MapChange change_b = map.insertScan({centre({22, 19, 12}, res)},
                                            centre({22, 25, 12}, res), robot);
  change.boxes.insert(change.boxes.end(), change_b.boxes.begin(),
                      change_b.boxes.end());
  change.revision = change_b.revision;

  int calls = 0;
  const std::function<bool()> one_check = [&] { return calls++ >= 1; };
  bool a_done_while_b_pending = false;
  for (int i = 0; i < 1000; ++i) {
    calls = 0;
    update = frontiers.update(map, change, 0.1 * i, one_check);
    change = MapChange{};
    if (update.complete) break;
    // A is classified first (nearer the vehicle), so once B is withdrawn for
    // regrowth, a reported A has been rebuilt.
    const auto a_voxels = voxels_in(update, a_box);
    if (a_voxels.empty() || !voxels_in(update, b_box).empty()) continue;
    a_done_while_b_pending = true;
    for (const Eigen::Vector3d& p : a_voxels)
      for (const auto& region : update.pending_regions)
        ASSERT_FALSE(region.contains(p)) << "update " << i;
  }
  EXPECT_TRUE(a_done_while_b_pending);
  ASSERT_TRUE(update.complete);
  EXPECT_EQ(clusterSets(update), referenceClusters(map));
}

// A scan that changes the component being built while it is naming its
// clusters cancels the build in O(1): the clusters it already named return
// their ids to the pool later, through the budgeted retirement steps, and
// the rebuilt clusters keep their ids.
TEST(DroneFrontiers, CancelledBuildRetiresUnderBudget) {
  using Access = mgg::DroneFrontiersTestAccess;
  RollingVoxelMap map(droneWindowParams());
  const double res = map.getResolution();
  const Eigen::Vector3d robot(0.1, 0.1, 1.1);
  DroneFrontiers frontiers;
  FrontierUpdate update;
  for (int y = 0; y <= 14; ++y)
    for (int z = 5; z <= 19; ++z)
      update = frontiers.update(
          map,
          map.insertScan({centre({45, y, z}, res)}, centre({0, y, z}, res),
                         robot),
          0.0, never());
  ASSERT_TRUE(update.complete);
  std::map<std::vector<Key>, uint64_t> original_ids;
  for (const DroneCluster& c : update.clusters) {
    std::vector<Key> voxels;
    for (const auto& v : c.voxels) voxels.push_back(toKey(v));
    original_ids.emplace(voxels, c.id);
  }
  ASSERT_GE(original_ids.size(), 2u);

  // Observe f1's only unknown neighbour, and pause the rebuild of the
  // block's component once it has named some, not all, of its clusters.
  update = frontiers.update(
      map,
      map.insertScan({centre({22, -1, 12}, res)}, centre({22, 5, 12}, res),
                     robot),
      0.1, [&] { return Access::midNaming(frontiers); });
  ASSERT_TRUE(Access::midNaming(frontiers));
  const std::size_t retired_before = Access::retired(frontiers);
  ASSERT_GT(Access::named(frontiers), 0u);

  // Observe f2's only unknown neighbour: classification changes the
  // component being built, and the budget expires before regrowth.
  const MapChange change = map.insertScan(
      {centre({10, 15, 12}, res)}, centre({10, 8, 12}, res), robot);
  update = frontiers.update(map, change, 0.2, [&] {
    return Access::classificationDone(frontiers);
  });
  EXPECT_TRUE(Access::classificationDone(frontiers));
  EXPECT_FALSE(Access::building(frontiers));
  EXPECT_GE(Access::dissolving(frontiers), 1u);
  // Deferred: the named clusters are not back in the pool yet.
  EXPECT_EQ(Access::retired(frontiers), retired_before);
  EXPECT_FALSE(update.complete);

  update = frontiers.update(map, MapChange{}, 0.3, never());
  ASSERT_TRUE(update.complete);
  EXPECT_EQ(clusterSets(update), referenceClusters(map));
  std::size_t unchanged = 0;
  for (const DroneCluster& c : update.clusters) {
    std::vector<Key> voxels;
    for (const auto& v : c.voxels) voxels.push_back(toKey(v));
    const auto found = original_ids.find(voxels);
    if (found == original_ids.end()) continue;
    ++unchanged;
    EXPECT_EQ(c.id, found->second);
  }
  EXPECT_GT(unchanged, 0u);
}

}  // namespace
