#include "mgg_core/path_smoother.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include <Eigen/Geometry>

namespace mgg {
namespace {

Eigen::Vector3d pointAtArc(const std::vector<Eigen::Vector3d>& pts,
                           const std::vector<double>& arc, double s) {
  if (pts.empty()) return Eigen::Vector3d::Zero();
  if (pts.size() == 1 || s <= 0.0) return pts.front();
  if (s >= arc.back()) return pts.back();
  const auto it = std::upper_bound(arc.begin(), arc.end(), s);
  if (it == arc.begin()) return pts.front();
  if (it == arc.end()) return pts.back();
  const std::size_t hi = static_cast<std::size_t>(it - arc.begin());
  const std::size_t lo = hi - 1;
  const double seg = arc[hi] - arc[lo];
  const double t = seg > 1e-12 ? std::clamp((s - arc[lo]) / seg, 0.0, 1.0) : 0.0;
  return pts[lo] + t * (pts[hi] - pts[lo]);
}

double mengerCurvature(const Eigen::Vector3d& a, const Eigen::Vector3d& b,
                       const Eigen::Vector3d& c, bool planar) {
  Eigen::Vector3d ab = b - a;
  Eigen::Vector3d bc = c - b;
  Eigen::Vector3d ca = c - a;
  if (planar) {
    ab.z() = 0.0;
    bc.z() = 0.0;
    ca.z() = 0.0;
  }
  const double lab = ab.norm();
  const double lbc = bc.norm();
  const double lca = ca.norm();
  const double denom = lab * lbc * lca;
  if (!(denom > 1e-9)) return 0.0;
  const double twice_area = ab.cross(bc).norm();
  return 2.0 * twice_area / denom;
}

}  // namespace

std::vector<Eigen::Vector3d> resamplePolyline(
    const std::vector<Eigen::Vector3d>& points, double spacing_m,
    std::size_t lock_prefix_count) {
  if (points.size() < 2 || !std::isfinite(spacing_m) || spacing_m <= 0.0)
    return points;
  const std::size_t locked =
      std::min(std::max<std::size_t>(1, lock_prefix_count), points.size());
  std::vector<Eigen::Vector3d> out(points.begin(), points.begin() + locked);
  for (std::size_t i = locked; i < points.size(); ++i) {
    const Eigen::Vector3d a = out.back();
    const Eigen::Vector3d b = points[i];
    const double len = (b - a).norm();
    if (!(len > 1e-9)) {
      if (i + 1 == points.size() && out.size() == 1) out.push_back(b);
      continue;
    }
    const int steps = std::max(1, static_cast<int>(std::ceil(len / spacing_m)));
    for (int k = 1; k <= steps; ++k) {
      out.push_back(k == steps ? b : (a + (b - a) * (double(k) / steps)).eval());
    }
  }
  return out;
}

std::vector<Eigen::Vector3d> smoothPath(
    const std::vector<Eigen::Vector3d>& points,
    const SmoothPathOptions& options,
    const EsdfQueryFn& esdf,
    const TerrainProjectFn& project_z,
    const PointValidFn& valid_point) {
  if (points.size() < 3) return points;
  const std::size_t lock_start = std::max<std::size_t>(1, options.lock_start_count);
  std::vector<Eigen::Vector3d> orig =
      resamplePolyline(points, options.sample_spacing_m, lock_start);
  const std::size_t n = orig.size();
  const std::size_t first_free = lock_start;
  const std::size_t last_free = options.lock_end ? (n > 0 ? n - 1 : 0) : n;
  if (first_free >= last_free || options.iterations <= 0) return orig;

  // Extra C^1 tangent-alignment target for the first free vertex after the
  // locked splice prefix (whether supplied via start_tangent with lock_start==1
  // or directly via two locked prefix vertices with lock_start>=2).
  std::optional<Eigen::Vector3d> phantom_prev;
  if (lock_start == 1 && options.start_tangent && n >= 2) {
    Eigen::Vector3d tin = *options.start_tangent;
    if (options.planar) tin.z() = 0.0;
    const double tin_norm = tin.norm();
    Eigen::Vector3d depart = orig[std::min<std::size_t>(n - 1, 2)] - orig[0];
    if (options.planar) depart.z() = 0.0;
    const double dep_norm = depart.norm();
    if (tin_norm > 1e-6 && dep_norm > 1e-6) {
      tin /= tin_norm;
      if (tin.dot(depart / dep_norm) > -0.25) {
        const double ds = (orig[1] - orig[0]).norm();
        phantom_prev = orig[0] - std::max(0.1, ds) * tin;
      }
    }
  }
  const bool coupled_prefix =
      (lock_start >= 2) || phantom_prev.has_value();

  // Arc-length from the last locked vertex (orig[lock_start - 1]) so obstacle
  // push ramps smoothly from 0 at a pinned splice root (preventing sideways
  // kinks right after prefix.back()).
  std::vector<double> orig_arc(n, 0.0);
  for (std::size_t i = 1; i < n; ++i) {
    orig_arc[i] = orig_arc[i - 1] + (orig[i] - orig[i - 1]).norm();
  }
  const double root_arc = orig_arc[lock_start - 1];

  std::vector<Eigen::Vector3d> cur = orig;
  std::vector<Eigen::Vector3d> next = cur;
  // Pre-project baseline onto terrain if requested so orig matches valid z.
  if (options.planar && project_z) {
    for (std::size_t i = first_free; i < last_free; ++i) {
      if (const auto z = project_z(cur[i].head<2>())) {
        cur[i].z() = *z;
        orig[i].z() = *z;
      }
    }
  }

  const auto getPt = [&](std::ptrdiff_t idx) -> Eigen::Vector3d {
    if (idx < 0) {
      return phantom_prev ? *phantom_prev : (2.0 * cur[0] - cur[1]).eval();
    }
    if (idx >= static_cast<std::ptrdiff_t>(n)) {
      return (2.0 * cur[n - 1] - cur[n - 2]).eval();
    }
    return cur[static_cast<std::size_t>(idx)];
  };

  const double d_safe = std::max(0.0, options.desired_clearance_m);
  const double max_disp = std::max(0.0, options.max_displacement_m);
  const double max_step = std::max(1e-4, options.max_step_m);

  // Analytical C^1 clamped cubic Hermite splice initialization: when splicing
  // onto a locked moving prefix (lock_start >= 2) with a visible junction bend,
  // initialize the transition region with a smooth Hermite arc departing along
  // the exact prefix tangent before biharmonic + ESDF refinement.
  if (lock_start >= 2 && options.splice_blend_m > 0.0 && n > lock_start + 1) {
    const Eigen::Vector3d root = cur[lock_start - 1];
    Eigen::Vector3d tin = root - cur[lock_start - 2];
    Eigen::Vector3d dep = cur[lock_start] - root;
    if (options.planar) {
      tin.z() = 0.0;
      dep.z() = 0.0;
    }
    const double tin_norm = tin.norm();
    const double dep_norm = dep.norm();
    if (tin_norm > 1e-6 && dep_norm > 1e-6) {
      tin /= tin_norm;
      const double jturn = std::acos(std::clamp(tin.dot(dep / dep_norm), -1.0, 1.0));
      const double total_tail = std::max(0.0, orig_arc.back() - root_arc);
      // Cap Hermite seeding at ~95 deg (1.65 rad): sharper reversals would
      // loop forward and sweep back parallel to prefix, triggering
      // AmbiguousRouteProgress on the executor.
      if (jturn > 0.12 && jturn <= 1.65 && total_tail >= 0.8) {
        const double target_L = std::min(
            options.splice_blend_m * (0.65 + 0.65 * (jturn / (0.5 * M_PI))),
            0.75 * total_tail);
        std::size_t join_idx = lock_start;
        while (join_idx + 1 < last_free &&
               (orig_arc[join_idx] - root_arc) < target_L) {
          ++join_idx;
        }
        if (join_idx > lock_start) {
          const Eigen::Vector3d P0 = root;
          const Eigen::Vector3d P1 = cur[join_idx];
          Eigen::Vector3d tout =
              (join_idx + 1 < n) ? (cur[join_idx + 1] - cur[join_idx - 1])
                                 : (cur[join_idx] - cur[join_idx - 1]);
          if (options.planar) tout.z() = 0.0;
          const double tout_norm = tout.norm();
          if (tout_norm > 1e-6) {
            tout /= tout_norm;
            Eigen::Vector3d chord_vec = P1 - P0;
            if (options.planar) chord_vec.z() = 0.0;
            const double seg_arc = std::max(1e-9, orig_arc[join_idx] - root_arc);
            const double s_tan = std::max(0.55 * seg_arc, 0.90 * chord_vec.norm());
            static constexpr double kSeedScales[2] = {1.0, 0.5};
            for (const double scale : kSeedScales) {
              std::vector<Eigen::Vector3d> seeded = cur;
              bool seed_ok = true;
              for (std::size_t i = lock_start; i < join_idx; ++i) {
                const double u = std::clamp((orig_arc[i] - root_arc) / seg_arc, 0.0, 1.0);
                const double u2 = u * u;
                const double u3 = u2 * u;
                const double h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
                const double h10 = u3 - 2.0 * u2 + u;
                const double h01 = -2.0 * u3 + 3.0 * u2;
                const double h11 = u3 - u2;
                Eigen::Vector3d herm =
                    h00 * P0 + h10 * (s_tan * tin) + h01 * P1 + h11 * (s_tan * tout);
                Eigen::Vector3d cand = orig[i] + scale * (herm - orig[i]);
                if (options.planar) cand.z() = orig[i].z();
                if (max_disp > 0.0) {
                  Eigen::Vector3d disp = cand - orig[i];
                  if (options.planar) disp.z() = 0.0;
                  const double dn = disp.norm();
                  if (dn > max_disp) {
                    disp *= max_disp / dn;
                    cand = orig[i] + disp;
                    if (options.planar) cand.z() = orig[i].z();
                  }
                }
                if (options.planar && project_z) {
                  const auto z = project_z(cand.head<2>());
                  if (!z || !std::isfinite(*z)) {
                    seed_ok = false;
                    break;
                  }
                  cand.z() = *z;
                }
                if (valid_point && !valid_point(cand)) {
                  seed_ok = false;
                  break;
                }
                seeded[i] = cand;
              }
              if (seed_ok) {
                cur.swap(seeded);
                break;
              }
            }
          }
        }
      }
    }
  }
  const std::vector<Eigen::Vector3d> anchor_ref = cur;

  for (int iter = 0; iter < options.iterations; ++iter) {
    next = cur;
    for (std::size_t i = first_free; i < last_free; ++i) {
      const std::ptrdiff_t ii = static_cast<std::ptrdiff_t>(i);
      const Eigen::Vector3d pm2 = getPt(ii - 2);
      const Eigen::Vector3d pm1 = getPt(ii - 1);
      const Eigen::Vector3d p0 = cur[i];
      const Eigen::Vector3d pp1 = getPt(ii + 1);
      const Eigen::Vector3d pp2 = getPt(ii + 2);

      // Elastic (second-difference) + biharmonic (fourth-difference) gradient.
      // When splicing onto a locked prefix, use biharmonic-dominant smoothing
      // (cubic elastic beam) instead of membrane tension so the smooth C^1/C^2
      // Hermite splice arc is preserved rather than pulled back into a kink.
      const Eigen::Vector3d lap = 2.0 * p0 - pm1 - pp1;
      const Eigen::Vector3d d_prev = p0 - 2.0 * pm1 + pm2;
      const Eigen::Vector3d d_curr = pp1 - 2.0 * p0 + pm1;
      const Eigen::Vector3d d_next = pp2 - 2.0 * pp1 + p0;
      const Eigen::Vector3d bih = d_prev - 2.0 * d_curr + d_next;
      Eigen::Vector3d g_smooth =
          coupled_prefix ? (0.25 * lap + 0.45 * bih) : (0.65 * lap + 0.15 * bih);

      // Extra C^1 tangent-alignment pull on the first free vertex after root.
      if (i == first_free) {
        if (phantom_prev) {
          g_smooth += 0.60 * (p0 - 2.0 * cur[0] + *phantom_prev);
        } else if (lock_start >= 2) {
          g_smooth += 0.60 * (p0 - 2.0 * cur[lock_start - 1] + cur[lock_start - 2]);
        }
      }

      // ESDF obstacle repulsion gradient: E = 0.5 * (d_safe - d)^2 -> grad = -(d_safe - d) * grad_d.
      // When splicing onto an executing prefix, ramp obstacle push smoothly from
      // 0 to 1 over the first 1.0 m past root so tail[1] is never shoved
      // sideways into a sharp kink against the immutable prefix endpoint.
      const double arc_from_root = std::max(0.0, orig_arc[i] - root_arc);
      const double obs_ramp =
          (options.start_tangent || coupled_prefix)
              ? std::clamp((arc_from_root - 0.20) / 0.80, 0.0, 1.0)
              : 1.0;
      Eigen::Vector3d g_obs = Eigen::Vector3d::Zero();
      if (esdf && d_safe > 0.0 && options.w_obstacle > 0.0 && obs_ramp > 0.0) {
        if (const auto sample = esdf(p0)) {
          if (std::isfinite(sample->distance) && sample->distance < d_safe) {
            Eigen::Vector3d grad = sample->gradient;
            if (options.planar) grad.z() = 0.0;
            const double gn = grad.norm();
            if (gn > 1e-6) {
              // Cap magnitude for numerical stability deep inside obstacles.
              const double pen = std::min(2.0 * d_safe, d_safe - sample->distance);
              if (gn > 1.0) grad /= gn;
              g_obs = -obs_ramp * pen * grad;
            }
          }
        }
      }

      const Eigen::Vector3d g_anchor = p0 - anchor_ref[i];
      const double step_eff =
          coupled_prefix ? std::min(options.step_size, 0.12) : options.step_size;
      Eigen::Vector3d delta =
          -step_eff * (options.w_smooth * g_smooth +
                       options.w_obstacle * g_obs +
                       options.w_anchor * g_anchor);
      if (options.planar) delta.z() = 0.0;
      const double step_norm = delta.norm();
      if (!std::isfinite(step_norm)) continue;
      if (step_norm > max_step) delta *= max_step / step_norm;

      Eigen::Vector3d cand = p0 + delta;
      if (max_disp > 0.0) {
        Eigen::Vector3d disp = cand - orig[i];
        if (options.planar) disp.z() = 0.0;
        const double dn = disp.norm();
        if (dn > max_disp) {
          disp *= max_disp / dn;
          cand = orig[i] + disp;
          if (options.planar) cand.z() = p0.z();
        }
      }
      if (options.planar && project_z) {
        const auto z = project_z(cand.head<2>());
        if (!z || !std::isfinite(*z)) continue;
        cand.z() = *z;
      }
      if (valid_point && !valid_point(cand)) {
        Eigen::Vector3d half = 0.5 * (p0 + cand);
        if (options.planar && project_z) {
          const auto z = project_z(half.head<2>());
          if (!z || !std::isfinite(*z)) continue;
          half.z() = *z;
        }
        if (!valid_point(half)) continue;
        cand = half;
      }
      next[i] = cand;
    }
    cur.swap(next);
  }
  return cur;
}

double maxPathCurvature(const std::vector<Eigen::Vector3d>& points,
                        double window_m, bool planar) {
  if (points.size() < 3) return 0.0;
  std::vector<double> arc(points.size(), 0.0);
  for (std::size_t i = 1; i < points.size(); ++i) {
    Eigen::Vector3d d = points[i] - points[i - 1];
    if (planar) d.z() = 0.0;
    arc[i] = arc[i - 1] + d.norm();
  }
  if (!(arc.back() > 1e-6)) return 0.0;
  const double h = std::max(0.15, window_m);
  double max_k = 0.0;
  for (std::size_t i = 1; i + 1 < points.size(); ++i) {
    const double s = arc[i];
    const double s_lo = std::max(0.0, s - h);
    const double s_hi = std::min(arc.back(), s + h);
    if (s - s_lo < 0.05 || s_hi - s < 0.05) continue;
    const Eigen::Vector3d a = pointAtArc(points, arc, s_lo);
    const Eigen::Vector3d c = pointAtArc(points, arc, s_hi);
    max_k = std::max(max_k, mengerCurvature(a, points[i], c, planar));
  }
  return max_k;
}

std::optional<SpeedCap> computeSpeedProfileCap(
    const std::vector<Eigen::Vector3d>& points, double commit_length_m,
    const SpeedProfileOptions& options, const EsdfQueryFn& esdf) {
  if (points.size() < 2 || !std::isfinite(options.v_max_mps) ||
      options.v_max_mps <= 0.0)
    return std::nullopt;
  std::vector<double> arc(points.size(), 0.0);
  for (std::size_t i = 1; i < points.size(); ++i) {
    arc[i] = arc[i - 1] + (points[i] - points[i - 1]).norm();
  }
  const double total_len = arc.back();
  if (!(total_len > 1e-6)) return std::nullopt;
  const double horizon =
      std::min(total_len, std::max(0.0, commit_length_m));
  if (!(horizon > 1e-6)) return std::nullopt;

  const double v_max = options.v_max_mps;
  const double a_lat = std::max(0.05, options.max_lateral_accel_mps2);
  const double a_brake = std::max(0.1, options.braking_decel_mps2);
  const double h = std::max(0.15, options.curvature_window_m);

  std::optional<SpeedCap> best;
  double best_entry_speed = std::numeric_limits<double>::infinity();

  for (std::size_t i = 0; i < points.size(); ++i) {
    const double s = arc[i];
    if (s > horizon + 1e-9) break;
    double v_limit = v_max;

    // Curvature speed cap (interior samples with sufficient arc-length window).
    if (i > 0 && i + 1 < points.size()) {
      const double s_lo = std::max(0.0, s - h);
      const double s_hi = std::min(total_len, s + h);
      if (s - s_lo >= 0.10 && s_hi - s >= 0.10) {
        const Eigen::Vector3d a = pointAtArc(points, arc, s_lo);
        const Eigen::Vector3d c = pointAtArc(points, arc, s_hi);
        const double kappa = mengerCurvature(a, points[i], c, options.planar);
        if (kappa > 1e-4) {
          double v_curv = std::sqrt(a_lat / kappa);
          if (options.max_yaw_rate_radps > 0.0) {
            v_curv = std::min(v_curv, options.max_yaw_rate_radps / kappa);
          }
          v_curv = std::max(options.min_curve_speed_mps, v_curv);
          v_limit = std::min(v_limit, v_curv);
        }
      }
    }

    // ESDF clearance speed cap in narrow squeezes.
    if (esdf && options.clearance_slowdown_dist_m > options.clearance_min_dist_m) {
      if (const auto sample = esdf(points[i])) {
        if (std::isfinite(sample->distance) &&
            sample->distance < options.clearance_slowdown_dist_m) {
          const double span =
              options.clearance_slowdown_dist_m - options.clearance_min_dist_m;
          const double frac =
              std::clamp((sample->distance - options.clearance_min_dist_m) / span,
                         0.0, 1.0);
          const double v_clear =
              options.min_clearance_speed_mps +
              frac * (v_max - options.min_clearance_speed_mps);
          v_limit = std::min(v_limit, v_clear);
        }
      }
    }

    if (v_limit >= v_max - options.deadband_mps) continue;
    // Choose the sample whose braking envelope from s=0 is most constraining:
    // respecting (s_best, v_best) mathematically satisfies every other sample.
    const double entry_speed = std::sqrt(v_limit * v_limit + 2.0 * a_brake * s);
    if (entry_speed < best_entry_speed - 1e-6) {
      best_entry_speed = entry_speed;
      best = SpeedCap{v_limit, s};
    }
  }
  return best;
}

}  // namespace mgg
