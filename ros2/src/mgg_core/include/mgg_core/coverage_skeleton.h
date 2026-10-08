#ifndef MGG_CORE_COVERAGE_SKELETON_H_
#define MGG_CORE_COVERAGE_SKELETON_H_

#include <map>
#include <vector>
#include <Eigen/Geometry>
#include "mgg_core/coverage_grid.h"

namespace mgg {
struct CoverageAnchor {
  std::uint64_t keyframe = 0;
  Eigen::Vector3d local = Eigen::Vector3d::Zero();
  bool operator==(const CoverageAnchor& other) const {
    return keyframe == other.keyframe && local == other.local;
  }
};
using CoveragePortalId = std::uint64_t;
struct CoveragePortal {
  CoveragePortalId id = 0;
  CoverageAnchor anchor;
  CoverageCellId cell;
  // A correction can merge cells or remove an anchor. At most two portals
  // in a corrected cell stay active; inactive portals provide no edges.
  bool active = false;
};
enum class CoverageRouteStatus { kReached, kDisconnected, kMissingAnchor };
struct CoverageRoute {
  CoverageRouteStatus status = CoverageRouteStatus::kDisconnected;
  std::vector<CoverageAnchor> anchors;
  std::vector<Eigen::Vector3d> points;
};
struct CoverageTrailInsert {
  bool accepted = false;
  bool skeleton_added = false;
};

// Sparse passage guidance, NEVER an execution certificate. Only contiguous
// actual trail samples or caller-certified routes may create edges. Every
// intermediate sample remains in edge geometry; cell proximity never joins
// unrelated paths. Local planning must certify any motion along a result.
class CoverageSkeleton {
 public:
  using Keyframes = std::map<std::uint64_t, Eigen::Isometry3d>;
  CoverageSkeleton(CoverageRevision initial, CoverageLayer layer);
  // Full keyframe snapshot. Same-solution transforms cannot change. A new
  // epoch clears history; missing frames disconnect their geometry. Changes
  // in relative anchor transforms withdraw edges until explicitly resubmitted.
  bool applySolution(const CoverageRevision&, const Keyframes&);
  bool addCertifiedRoute(const std::vector<CoverageAnchor>&, const CoverageRevision&);
  // The first sample must equal the previous trail endpoint. Portal capacity
  // may reject skeleton insertion without losing actual trail/home history.
  CoverageTrailInsert appendTrail(const std::vector<CoverageAnchor>&, const CoverageRevision&);
  std::map<CoveragePortalId, double> distances(CoveragePortalId from) const;
  CoverageRoute route(CoveragePortalId from, CoveragePortalId to) const;
  // A missing odometry interval starts a new observed segment, never an edge.
  // Existing passage edges remain; callers must not call the new segment home.
  void breakTrail() { trail_.clear(); }
  CoverageRoute routeHome() const;
  std::optional<CoveragePortalId> portal(const CoverageAnchor&) const;
  const std::map<CoveragePortalId, CoveragePortal>& portals() const { return portals_; }
  const std::vector<CoverageAnchor>& trail() const { return trail_; }
  const CoverageRevision& revision() const { return revision_; }

 private:
  struct SearchResult {
    std::map<CoveragePortalId, double> distance;
    std::map<CoveragePortalId, std::pair<CoveragePortalId, std::size_t>> parent;
  };
  SearchResult search(CoveragePortalId from) const;
  struct Edge {
    CoveragePortalId from, to;
    std::vector<CoverageAnchor> samples;
    bool valid = true;
  };
  bool current(const CoverageRevision&) const;
  std::optional<Eigen::Vector3d> position(const CoverageAnchor&) const;
  bool chainValid(const std::vector<CoverageAnchor>&) const;
  bool insert(const std::vector<CoverageAnchor>&, bool exact_placed_attachment = false);
  CoverageRoute placed(std::vector<CoverageAnchor>) const;
  CoverageRevision revision_;
  CoverageLayer layer_;
  CoverageGrid cells_;
  Keyframes keyframes_;
  std::map<CoveragePortalId, CoveragePortal> portals_;
  std::vector<Edge> edges_;
  std::vector<CoverageAnchor> trail_;
  CoveragePortalId next_portal_ = 1;
};
}  // namespace mgg
#endif
