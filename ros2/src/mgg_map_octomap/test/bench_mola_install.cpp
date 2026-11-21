// bench_mola_install GRID.sdpg [NEXT.sdpg]
//
// The per-generation install work MolaMap::loadOnce does on a planner grid,
// stage by stage: read the file, SHA-256 it, decode the records, build the
// NativeMolaGrid (its tiles and indexes) and the coverage summary, then time
// point and box queries. The provenance and source/index checks are left out.
//
// With NEXT: GRID is installed first and NEXT is installed from its tiles, as
// the next generation is. With DROP_TILE=1 and one grid: the grid less the
// tile of its last occupied cell is installed first, then the whole grid
// (a generation that changed one tile). Either way the incremental summary is
// compared with a cold build of the same grid (CHECK lines).
// ROTATE=1: a deployment frame turned 30 degrees and offset, so 4 m coverage
// cells straddle the grid's tiles. DUMP_DIR: the final summary as text.
#include <openssl/evp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "mgg_map_octomap/native_mola_grid.h"

using Clock = std::chrono::steady_clock;
using mgg::NativeMolaGrid;
static double since(Clock::time_point t) {
  return std::chrono::duration<double>(Clock::now() - t).count();
}

struct Decoded {
  std::string name;
  std::vector<NativeMolaGrid::Cell> occupied, free;
  std::vector<NativeMolaGrid::Surface> surfaces;
  double read_s = 0, sha_s = 0, decode_s = 0;
  std::size_t bytes = 0;
};

static Decoded decode(const char* path) {
  Decoded d;
  d.name = path;
  d.name = d.name.substr(d.name.find_last_of('/') + 1);
  auto t = Clock::now();
  std::ifstream in(path, std::ios::binary);
  std::stringstream buffer;
  buffer << in.rdbuf();
  const std::string bytes = buffer.str();
  d.bytes = bytes.size();
  d.read_s = since(t);
  t = Clock::now();
  unsigned char digest[32];
  unsigned int length = 0;
  EVP_Digest(bytes.data(), bytes.size(), digest, &length, EVP_sha256(), nullptr);
  d.sha_s = since(t);
  t = Clock::now();
  std::uint32_t m = 0;
  std::memcpy(&m, bytes.data() + 8, 4);
  const std::string meta = bytes.substr(12, m);
  const auto count = [&](const char* key) {
    const auto at = meta.find(std::string("\"") + key + "\":");
    return std::stoull(meta.substr(at + std::strlen(key) + 3));
  };
  const std::size_t o = count("occupied_count"), f = count("free_count"), s = count("surface_count");
  const char* p = bytes.data() + 12 + m;
  d.occupied.resize(o);
  d.free.resize(f);
  d.surfaces.resize(s);
  std::memcpy(d.occupied.data(), p, 24 * o);
  std::memcpy(d.free.data(), p + 24 * o, 24 * f);
  for (std::size_t i = 0; i < s; ++i) {
    const char* r = p + 24 * (o + f + i);
    std::memcpy(&d.surfaces[i].cell.x, r, 8);
    std::memcpy(&d.surfaces[i].cell.y, r + 8, 8);
    std::memcpy(&d.surfaces[i].max_z, r + 16, 8);
    d.surfaces[i].cell.z = static_cast<std::int64_t>(std::floor(d.surfaces[i].max_z / 0.2));
  }
  d.decode_s = since(t);
  return d;
}

static Eigen::Isometry3d deployment() {
  Eigen::Isometry3d transform = Eigen::Isometry3d::Identity();
  if (std::getenv("ROTATE")) {
    transform.linear() =
        Eigen::AngleAxisd(0.5235987755982988, Eigen::Vector3d::UnitZ()).toRotationMatrix();
    transform.translation() = Eigen::Vector3d(1.3, -2.7, 0.4);
  }
  return transform;
}

static std::optional<mgg::CoverageEvidence> summary(const NativeMolaGrid& grid) {
  return grid.coverageEvidence({"deployment", 1, 2, 3, 4, 5}, deployment(), 2.0, {}, 1);
}

static bool same(const mgg::CoverageEvidence& a, const mgg::CoverageEvidence& b) {
  if (a.cells.size() != b.cells.size()) return false;
  for (auto i = a.cells.begin(), j = b.cells.begin(); i != a.cells.end(); ++i, ++j) {
    const auto &x = i->second, &y = j->second;
    if (!(i->first == j->first) || x.observed_voxels != y.observed_voxels ||
        x.frontier_voxels != y.frontier_voxels || x.target != y.target ||
        x.evidence_hash != y.evidence_hash || x.ground_frontiers.size() != y.ground_frontiers.size())
      return false;
    for (std::size_t k = 0; k < x.ground_frontiers.size(); ++k)
      if (x.ground_frontiers[k].support_bucket != y.ground_frontiers[k].support_bucket ||
          x.ground_frontiers[k].point != y.ground_frontiers[k].point ||
          x.ground_frontiers[k].surface != y.ground_frontiers[k].surface)
        return false;
  }
  return true;
}

static void dump(const std::string& name, const mgg::CoverageEvidence& evidence) {
  const char* dir = std::getenv("DUMP_DIR");
  if (!dir) return;
  FILE* out = std::fopen((std::string(dir) + "/" + name + ".evidence").c_str(), "w");
  for (const auto& [id, cell] : evidence.cells) {
    std::fprintf(out, "%lld %lld %lld %d obs %llu fr %llu target %.17g %.17g %.17g\n",
                 (long long)id.x, (long long)id.y, (long long)id.z, int(id.layer),
                 (unsigned long long)cell.observed_voxels,
                 (unsigned long long)cell.frontier_voxels, cell.target.x(), cell.target.y(),
                 cell.target.z());
    for (const auto& g : cell.ground_frontiers)
      std::fprintf(out, "  gf %lld %.17g %.17g %.17g %.17g %.17g %.17g\n",
                   (long long)g.support_bucket, g.point.x(), g.point.y(), g.point.z(),
                   g.surface.x(), g.surface.y(), g.surface.z());
  }
  std::fclose(out);
}

static void queries(const NativeMolaGrid& grid, const Decoded& d) {
  // Point status and a 0.8 x 0.8 x 0.6 m box at 200k free voxel centres.
  std::vector<Eigen::Vector3d> probes;
  for (std::size_t i = 0; i < 200000 && !d.free.empty(); ++i) {
    const auto& c = d.free[(i * 7919) % d.free.size()];
    probes.emplace_back((c.x + .5) * .2, (c.y + .5) * .2, (c.z + .5) * .2);
  }
  auto t = Clock::now();
  std::size_t free_hits = 0;
  for (const auto& q : probes) free_hits += grid.getVoxelStatus(q) == mgg::VoxelStatus::kFree;
  const double point_ns = since(t) * 1e9 / std::max<std::size_t>(1, probes.size());
  t = Clock::now();
  std::size_t box_free = 0;
  for (const auto& q : probes)
    box_free += grid.getBoxStatus(q, Eigen::Vector3d(.8, .8, .6), false) == mgg::VoxelStatus::kFree;
  const double box_ns = since(t) * 1e9 / std::max<std::size_t>(1, probes.size());
  std::printf("queries point %.0f ns (free %zu) box %.0f ns (free %zu)\n", point_ns, free_hits,
              box_ns, box_free);
}

int main(int argc, char** argv) {
  if (argc < 2) return 2;
  Decoded next = decode(argv[argc > 2 ? 2 : 1]);
  std::printf("%s voxels_k %zu MB %.0f read %.3f sha %.3f decode %.3f\n", next.name.c_str(),
              (next.occupied.size() + next.free.size()) / 1000, next.bytes / 1e6, next.read_s,
              next.sha_s, next.decode_s);
  NativeMolaGrid::Tiles store;
  std::optional<Decoded> first;
  if (argc > 2) {
    first = decode(argv[1]);
  } else if (std::getenv("DROP_TILE") && !next.occupied.empty()) {
    first = next;
    const auto& last = next.occupied.back();
    const auto tileOf = [](std::int64_t v) {
      return v / NativeMolaGrid::kTileColumns - (v % NativeMolaGrid::kTileColumns < 0);
    };
    const auto in_tile = [&](const NativeMolaGrid::Cell& c) {
      return tileOf(c.x) == tileOf(last.x) && tileOf(c.y) == tileOf(last.y);
    };
    first->occupied.erase(std::remove_if(first->occupied.begin(), first->occupied.end(), in_tile),
                          first->occupied.end());
    first->free.erase(std::remove_if(first->free.begin(), first->free.end(), in_tile),
                      first->free.end());
    first->surfaces.erase(std::remove_if(first->surfaces.begin(), first->surfaces.end(),
                                         [&](const auto& s) { return in_tile(s.cell); }),
                          first->surfaces.end());
  }
  if (first) {
    auto t = Clock::now();
    NativeMolaGrid before(0.2, first->occupied, first->free, first->surfaces, &store);
    const double grid_s = since(t);
    t = Clock::now();
    const auto evidence = summary(before);
    std::printf("previous generation: cold grid %.3f coverage %.3f (tiles %zu)\n", grid_s,
                since(t), before.tiles().size());
  }
  // The generation itself: from the previous tiles when there are any.
  auto t = Clock::now();
  NativeMolaGrid grid(0.2, next.occupied, next.free, next.surfaces, first ? &store : nullptr);
  const double grid_s = since(t);
  t = Clock::now();
  const auto evidence = summary(grid);
  const double coverage_s = since(t);
  std::size_t frontiers = 0;
  if (evidence)
    for (const auto& cell : evidence->cells) frontiers += cell.second.ground_frontiers.size();
  std::printf("%s grid %.3f coverage %.3f install %.3f tiles %zu shared %zu cells %zu "
              "ground_frontiers %zu\n",
              first ? "incremental" : "cold", grid_s, coverage_s,
              next.read_s + next.sha_s + next.decode_s + grid_s + coverage_s,
              grid.tiles().size(), grid.sharedTiles(), evidence ? evidence->cells.size() : 0,
              frontiers);
  if (first && evidence) {
    NativeMolaGrid cold(0.2, next.occupied, next.free, next.surfaces);
    const auto reference = summary(cold);
    std::printf("CHECK incremental summary equals cold build: %s\n",
                reference && same(*evidence, *reference) ? "yes" : "NO");
  }
  if (evidence) dump(next.name, *evidence);
  queries(grid, next);
  return 0;
}
