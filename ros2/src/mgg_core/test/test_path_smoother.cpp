#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <vector>

#include "mgg_core/distance_transform.h"
#include "mgg_core/path_smoother.h"

namespace {

using namespace mgg;

TEST(DistanceTransform, SignedEdt2DMatchesExactEuclideanDistanceAndGradient) {
  constexpr int kW = 20, kH = 20;
  constexpr double kRes = 0.2;
  const Eigen::Vector2d origin(0.0, 0.0);

  // Empty grid -> +inf everywhere.
  std::vector<std::uint8_t> occ(kW * kH, 0);
  std::vector<float> esdf;
  computeSignedEdt2D(occ, kW, kH, kRes, esdf);
  ASSERT_EQ(esdf.size(), static_cast<std::size_t>(kW * kH));
  const auto empty_sample = sampleEsdf2D(esdf, kW, kH, origin, kRes, {2.0, 2.0});
  ASSERT_TRUE(empty_sample);
  EXPECT_TRUE(std::isinf(empty_sample->distance) && empty_sample->distance > 0);

  // Vertical wall at x = 10 (cell center x = 2.1 m, left face at x = 2.0 m).
  for (int y = 0; y < kH; ++y) occ[y * kW + 10] = 1;
  computeSignedEdt2D(occ, kW, kH, kRes, esdf);

  // At cell (5, 10), center is (1.1, 2.1): 5 cells = 1.0 m center-to-center ->
  // surface distance = 1.0 - 0.1 = 0.9 m, gradient points -x.
  const auto left = sampleEsdf2D(esdf, kW, kH, origin, kRes, {1.1, 2.1});
  ASSERT_TRUE(left);
  EXPECT_NEAR(left->distance, 0.9, 1e-4);
  EXPECT_NEAR(left->gradient.x(), -1.0, 1e-3);
  EXPECT_NEAR(left->gradient.y(), 0.0, 1e-3);

  // On the exact wall left face x = 2.0: zero level set!
  const auto face = sampleEsdf2D(esdf, kW, kH, origin, kRes, {2.0, 2.1});
  ASSERT_TRUE(face);
  EXPECT_NEAR(face->distance, 0.0, 1e-4);

  // Inside the wall at center x = 2.1: negative signed distance (-0.1 m).
  const auto inside = sampleEsdf2D(esdf, kW, kH, origin, kRes, {2.1, 2.1});
  ASSERT_TRUE(inside);
  EXPECT_NEAR(inside->distance, -0.1, 1e-4);

  // Outside grid -> std::nullopt.
  EXPECT_FALSE(sampleEsdf2D(esdf, kW, kH, origin, kRes, {-0.1, 1.0}));
  EXPECT_FALSE(sampleEsdf2D(esdf, kW, kH, origin, kRes, {4.5, 1.0}));
}

TEST(DistanceTransform, SignedEdt3DMatchesExactEuclideanDistanceAndGradient) {
  constexpr int kX = 24, kY = 24, kZ = 16;
  constexpr double kRes = 0.2;
  const Eigen::Vector3d origin(-2.4, -2.4, 0.0);
  std::vector<std::uint8_t> occ(static_cast<std::size_t>(kX * kY * kZ), 0);

  // Single occupied voxel at (12, 12, 8) -> center (0.1, 0.1, 1.7).
  occ[(12 * kY + 12) * kZ + 8] = 1;
  std::vector<float> esdf;
  computeSignedEdt3D(occ, kX, kY, kZ, kRes, esdf);

  // Query at (15, 16, 8): dx=3, dy=4, dz=0 -> dist = 5 * 0.2 - 0.1 = 0.9 m.
  const Eigen::Vector3d q =
      origin + kRes * Eigen::Vector3d(15.5, 16.5, 8.5);
  const auto dg = sampleEsdf3D(esdf, kX, kY, kZ, origin, kRes, q);
  ASSERT_TRUE(dg);
  EXPECT_NEAR(dg->distance, 0.9, 1e-4);
  const Eigen::Vector3d dir = dg->gradient.normalized();
  EXPECT_NEAR(dir.x(), 0.6, 0.06);
  EXPECT_NEAR(dir.y(), 0.8, 0.06);
  EXPECT_NEAR(dir.z(), 0.0, 0.02);

  // Query directly above at (12, 12, 12): dz=4 -> dist = 0.7 m, +z gradient.
  const Eigen::Vector3d above =
      origin + kRes * Eigen::Vector3d(12.5, 12.5, 12.5);
  const auto dg_up = sampleEsdf3D(esdf, kX, kY, kZ, origin, kRes, above);
  ASSERT_TRUE(dg_up);
  EXPECT_NEAR(dg_up->distance, 0.7, 1e-4);
  EXPECT_GT(dg_up->gradient.z(), 0.9);
}

TEST(PathSmoother, SmoothPath25DReducesCurvatureAndPushesAwayFromWall) {
  // 2D ESDF with an obstacle corner at x <= 0.0, y >= 0.0.
  constexpr int kW = 50, kH = 50;
  constexpr double kRes = 0.2;
  const Eigen::Vector2d origin(-5.0, -5.0);
  std::vector<std::uint8_t> occ(kW * kH, 0);
  for (int y = 0; y < kH; ++y) {
    for (int x = 0; x < kW; ++x) {
      const double cx = origin.x() + (x + 0.5) * kRes;
      const double cy = origin.y() + (y + 0.5) * kRes;
      if (cx <= 0.0 && cy >= 0.0) occ[y * kW + x] = 1;
    }
  }
  std::vector<float> esdf;
  computeSignedEdt2D(occ, kW, kH, kRes, esdf);
  const EsdfQueryFn query = [&](const Eigen::Vector3d& p) {
    return sampleEsdf2D(esdf, kW, kH, origin, kRes, p.head<2>());
  };

  // Sharp 90-degree L-bend hugging the corner at (0.35, -0.35).
  const std::vector<Eigen::Vector3d> sharp{
      {-3.0, -0.35, 0.5}, {0.35, -0.35, 0.5}, {0.35, 3.0, 0.5}};
  const auto resampled = resamplePolyline(sharp, 0.25, 1);

  SmoothPathOptions opt;
  opt.sample_spacing_m = 0.25;
  opt.desired_clearance_m = 0.90;
  opt.w_smooth = 0.35;
  opt.w_obstacle = 0.50;
  opt.w_anchor = 0.06;
  opt.max_displacement_m = 0.70;
  opt.iterations = 35;
  opt.planar = true;
  opt.start_tangent = Eigen::Vector3d(1.0, 0.0, 0.0);

  const auto smoothed = smoothPath(sharp, opt, query);
  ASSERT_EQ(smoothed.size(), resampled.size());
  EXPECT_EQ(smoothed.front(), sharp.front());
  EXPECT_EQ(smoothed.back(), sharp.back());

  const double k_before = maxPathCurvature(resampled, 0.5, true);
  const double k_after = maxPathCurvature(smoothed, 0.5, true);
  EXPECT_LT(k_after, 0.75 * k_before);

  auto minDist = [&](const std::vector<Eigen::Vector3d>& pts) {
    double best = 1e9;
    for (std::size_t i = 2; i + 2 < pts.size(); ++i) {
      const auto dg = query(pts[i]);
      if (dg) best = std::min(best, dg->distance);
    }
    return best;
  };
  EXPECT_GT(minDist(smoothed), minDist(resampled) + 0.10);
}

TEST(PathSmoother, SmoothPath3DOptimizesFull3DCurveAroundObstacle) {
  // 3D obstacle block centered at (0, 0, 2.0), half-size (0.6, 0.6, 0.6).
  const EsdfQueryFn analytic_box = [](const Eigen::Vector3d& p) {
    const Eigen::Vector3d c(0.0, 0.0, 2.0);
    const Eigen::Vector3d h(0.6, 0.6, 0.6);
    const Eigen::Vector3d q = (p - c).cwiseAbs() - h;
    const Eigen::Vector3d out = q.cwiseMax(0.0);
    const double d = out.norm() + std::min(q.maxCoeff(), 0.0);
    Eigen::Vector3d grad = Eigen::Vector3d::Zero();
    if (out.norm() > 1e-9) {
      grad = out.cwiseProduct((p - c).cwiseSign()).normalized();
    } else {
      grad = (p - c).normalized();
    }
    return DistanceGradient{d, grad};
  };

  // Sharp 3D path climbing and turning around the block.
  const std::vector<Eigen::Vector3d> sharp{
      {-2.5, 0.85, 1.2}, {0.85, 0.85, 2.0}, {0.85, -2.5, 3.2}};
  const auto resampled = resamplePolyline(sharp, 0.35, 1);

  SmoothPathOptions opt;
  opt.sample_spacing_m = 0.35;
  opt.desired_clearance_m = 0.90;
  opt.w_smooth = 0.35;
  opt.w_obstacle = 0.45;
  opt.w_anchor = 0.08;
  opt.max_displacement_m = 0.75;
  opt.iterations = 35;
  opt.planar = false;

  const auto smoothed = smoothPath(sharp, opt, analytic_box);
  ASSERT_EQ(smoothed.size(), resampled.size());
  EXPECT_EQ(smoothed.front(), sharp.front());
  EXPECT_EQ(smoothed.back(), sharp.back());
  EXPECT_LT(maxPathCurvature(smoothed, 0.7, false),
            0.75 * maxPathCurvature(resampled, 0.7, false));
  // Verify 3D smoothness in Z as well as XY.
  double min_d_before = 1e9, min_d_after = 1e9;
  for (std::size_t i = 2; i + 2 < resampled.size(); ++i) {
    min_d_before = std::min(min_d_before, analytic_box(resampled[i])->distance);
    min_d_after = std::min(min_d_after, analytic_box(smoothed[i])->distance);
  }
  EXPECT_GT(min_d_after, min_d_before + 0.08);
}

TEST(PathSmoother, ComputeSpeedProfileCapBoundsCurvatureAndClearance) {
  SpeedProfileOptions opt;
  opt.v_max_mps = 1.5;
  opt.max_lateral_accel_mps2 = 0.75;
  opt.max_yaw_rate_radps = 0.85;
  opt.min_curve_speed_mps = 0.35;
  opt.clearance_min_dist_m = 0.4;
  opt.clearance_slowdown_dist_m = 0.75;
  opt.min_clearance_speed_mps = 0.65;
  opt.braking_decel_mps2 = 0.8;
  opt.curvature_window_m = 0.5;
  opt.planar = true;

  // Straight open path -> uncapped.
  std::vector<Eigen::Vector3d> straight;
  for (int i = 0; i <= 20; ++i) straight.emplace_back(0.25 * i, 0.0, 0.5);
  EXPECT_FALSE(computeSpeedProfileCap(straight, 5.0, opt));

  // Circular arc of radius R = 1.0 m (kappa = 1.0 -> v = min(sqrt(0.75), 0.85) ~ 0.866 -> 0.85).
  std::vector<Eigen::Vector3d> arc;
  for (int i = 0; i <= 20; ++i) {
    const double th = i * 0.15;
    arc.emplace_back(std::sin(th), 1.0 - std::cos(th), 0.5);
  }
  const auto curve_cap = computeSpeedProfileCap(arc, 3.0, opt);
  ASSERT_TRUE(curve_cap);
  EXPECT_NEAR(curve_cap->speed_cap_mps, 0.85, 0.08);

  // Straight path through a narrow squeeze (d = 0.50 m -> between 0.4 and 0.75).
  const EsdfQueryFn tight_esdf = [](const Eigen::Vector3d& p) {
    const double d = (p.x() >= 1.5 && p.x() <= 2.5) ? 0.50 : 2.0;
    return DistanceGradient{d, Eigen::Vector3d(0.0, 1.0, 0.0)};
  };
  const auto squeeze_cap = computeSpeedProfileCap(straight, 4.0, opt, tight_esdf);
  ASSERT_TRUE(squeeze_cap);
  EXPECT_GT(squeeze_cap->speed_cap_mps, 0.65);
  EXPECT_LT(squeeze_cap->speed_cap_mps, 1.10);
  EXPECT_NEAR(squeeze_cap->speed_cap_from_m, 1.5, 0.30);
}

}  // namespace
