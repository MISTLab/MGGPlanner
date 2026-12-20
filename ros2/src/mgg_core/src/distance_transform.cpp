#include "mgg_core/distance_transform.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace mgg {
namespace {

constexpr float kEdtInfThreshold = 0.5f * kEdtInf;

void edt2dSquared(std::vector<float>& grid, int width, int height) {
  const std::size_t max_dim = static_cast<std::size_t>(std::max(width, height));
  std::vector<float> line(max_dim);
  std::vector<float> transformed(max_dim);
  std::vector<int> v(max_dim);
  std::vector<double> z(max_dim + 1);

  // Pass 1: along X (contiguous rows).
  for (int y = 0; y < height; ++y) {
    float* row = grid.data() + static_cast<std::size_t>(y) * width;
    edt1d(row, static_cast<std::size_t>(width), transformed.data(), v, z);
    std::copy_n(transformed.data(), width, row);
  }
  // Pass 2: along Y (columns).
  for (int x = 0; x < width; ++x) {
    for (int y = 0; y < height; ++y)
      line[y] = grid[static_cast<std::size_t>(y) * width + x];
    edt1d(line.data(), static_cast<std::size_t>(height), transformed.data(), v, z);
    for (int y = 0; y < height; ++y)
      grid[static_cast<std::size_t>(y) * width + x] = transformed[y];
  }
}

void edt3dSquared(std::vector<float>& grid, int nx, int ny, int nz) {
  const std::size_t max_dim =
      static_cast<std::size_t>(std::max({nx, ny, nz}));
  std::vector<float> line(max_dim);
  std::vector<float> transformed(max_dim);
  std::vector<int> v(max_dim);
  std::vector<double> z(max_dim + 1);
  const std::size_t yz_stride = static_cast<std::size_t>(ny) * nz;

  // Pass 1: along Z (contiguous).
  for (int x = 0; x < nx; ++x) {
    for (int y = 0; y < ny; ++y) {
      float* col = grid.data() + static_cast<std::size_t>(x) * yz_stride +
                   static_cast<std::size_t>(y) * nz;
      edt1d(col, static_cast<std::size_t>(nz), transformed.data(), v, z);
      std::copy_n(transformed.data(), nz, col);
    }
  }
  // Pass 2: along Y.
  for (int x = 0; x < nx; ++x) {
    const std::size_t x_off = static_cast<std::size_t>(x) * yz_stride;
    for (int z_i = 0; z_i < nz; ++z_i) {
      for (int y = 0; y < ny; ++y)
        line[y] = grid[x_off + static_cast<std::size_t>(y) * nz + z_i];
      edt1d(line.data(), static_cast<std::size_t>(ny), transformed.data(), v, z);
      for (int y = 0; y < ny; ++y)
        grid[x_off + static_cast<std::size_t>(y) * nz + z_i] = transformed[y];
    }
  }
  // Pass 3: along X.
  for (int y = 0; y < ny; ++y) {
    const std::size_t y_off = static_cast<std::size_t>(y) * nz;
    for (int z_i = 0; z_i < nz; ++z_i) {
      for (int x = 0; x < nx; ++x)
        line[x] = grid[static_cast<std::size_t>(x) * yz_stride + y_off + z_i];
      edt1d(line.data(), static_cast<std::size_t>(nx), transformed.data(), v, z);
      for (int x = 0; x < nx; ++x)
        grid[static_cast<std::size_t>(x) * yz_stride + y_off + z_i] = transformed[x];
    }
  }
}

void combineSigned(const std::vector<std::uint8_t>& occupied,
                   const std::vector<float>& d2_occ,
                   const std::vector<float>& d2_free,
                   double resolution,
                   std::vector<float>& esdf_out) {
  const std::size_t n = occupied.size();
  esdf_out.resize(n);
  const double half_res = 0.5 * resolution;
  for (std::size_t i = 0; i < n; ++i) {
    if (!occupied[i]) {
      const float d2 = d2_occ[i];
      esdf_out[i] = d2 >= kEdtInfThreshold
                        ? std::numeric_limits<float>::infinity()
                        : static_cast<float>(std::sqrt(double(d2)) * resolution - half_res);
    } else {
      const float d2 = d2_free[i];
      esdf_out[i] = d2 >= kEdtInfThreshold
                        ? static_cast<float>(-half_res)
                        : static_cast<float>(-(std::sqrt(double(d2)) * resolution - half_res));
    }
  }
}

}  // namespace

void edt1d(const float* f, std::size_t n, float* out,
           std::vector<int>& v, std::vector<double>& z) {
  if (n == 0) return;
  if (n == 1) {
    out[0] = f[0];
    return;
  }
  int first = -1;
  for (std::size_t q = 0; q < n; ++q) {
    if (f[q] < kEdtInfThreshold) {
      first = static_cast<int>(q);
      break;
    }
  }
  if (first < 0) {
    std::fill_n(out, n, kEdtInf);
    return;
  }
  if (v.size() < n) v.resize(n);
  if (z.size() < n + 1) z.resize(n + 1);
  constexpr double kNegInf = -std::numeric_limits<double>::infinity();
  constexpr double kPosInf = std::numeric_limits<double>::infinity();
  int k = 0;
  v[0] = first;
  z[0] = kNegInf;
  z[1] = kPosInf;
  for (int q = first + 1; q < static_cast<int>(n); ++q) {
    const float fq = f[q];
    if (fq >= kEdtInfThreshold) continue;
    const double q_term = double(fq) + double(q) * double(q);
    double s = 0.0;
    while (true) {
      const int vk = v[k];
      const double vk_term = double(f[vk]) + double(vk) * double(vk);
      s = (q_term - vk_term) / (2.0 * double(q - vk));
      if (s > z[k] || k == 0) break;
      --k;
    }
    if (k == 0 && s <= z[0]) {
      v[0] = q;
      z[1] = kPosInf;
    } else {
      ++k;
      v[k] = q;
      z[k] = s;
      z[k + 1] = kPosInf;
    }
  }
  int env = 0;
  for (int p = 0; p < static_cast<int>(n); ++p) {
    while (z[env + 1] < double(p)) ++env;
    const double d = double(p - v[env]);
    out[p] = static_cast<float>(d * d + double(f[v[env]]));
  }
}

void computeSignedEdt2D(const std::vector<std::uint8_t>& occupied,
                        int width, int height, double resolution,
                        std::vector<float>& esdf_out) {
  const std::size_t n = static_cast<std::size_t>(width) * height;
  if (width <= 0 || height <= 0 || occupied.size() != n ||
      !std::isfinite(resolution) || resolution <= 0.0) {
    esdf_out.clear();
    return;
  }
  bool any_occ = false;
  bool any_free = false;
  for (std::uint8_t o : occupied) {
    any_occ |= (o != 0);
    any_free |= (o == 0);
  }
  if (!any_occ) {
    esdf_out.assign(n, std::numeric_limits<float>::infinity());
    return;
  }
  if (!any_free) {
    esdf_out.assign(n, static_cast<float>(-0.5 * resolution));
    return;
  }
  std::vector<float> d2_occ(n);
  std::vector<float> d2_free(n);
  for (std::size_t i = 0; i < n; ++i) {
    d2_occ[i] = occupied[i] ? 0.0f : kEdtInf;
    d2_free[i] = occupied[i] ? kEdtInf : 0.0f;
  }
  edt2dSquared(d2_occ, width, height);
  edt2dSquared(d2_free, width, height);
  combineSigned(occupied, d2_occ, d2_free, resolution, esdf_out);
}

void computeSignedEdt3D(const std::vector<std::uint8_t>& occupied,
                        int nx, int ny, int nz, double resolution,
                        std::vector<float>& esdf_out) {
  const std::size_t n =
      static_cast<std::size_t>(nx) * ny * nz;
  if (nx <= 0 || ny <= 0 || nz <= 0 || occupied.size() != n ||
      !std::isfinite(resolution) || resolution <= 0.0) {
    esdf_out.clear();
    return;
  }
  bool any_occ = false;
  bool any_free = false;
  for (std::uint8_t o : occupied) {
    any_occ |= (o != 0);
    any_free |= (o == 0);
  }
  if (!any_occ) {
    esdf_out.assign(n, std::numeric_limits<float>::infinity());
    return;
  }
  if (!any_free) {
    esdf_out.assign(n, static_cast<float>(-0.5 * resolution));
    return;
  }
  std::vector<float> d2_occ(n);
  std::vector<float> d2_free(n);
  for (std::size_t i = 0; i < n; ++i) {
    d2_occ[i] = occupied[i] ? 0.0f : kEdtInf;
    d2_free[i] = occupied[i] ? kEdtInf : 0.0f;
  }
  edt3dSquared(d2_occ, nx, ny, nz);
  edt3dSquared(d2_free, nx, ny, nz);
  combineSigned(occupied, d2_occ, d2_free, resolution, esdf_out);
}

std::optional<DistanceGradient> sampleEsdf2D(const std::vector<float>& esdf,
                                             int width, int height,
                                             const Eigen::Vector2d& origin,
                                             double resolution,
                                             const Eigen::Vector2d& position) {
  if (width <= 0 || height <= 0 ||
      esdf.size() != static_cast<std::size_t>(width) * height ||
      !origin.allFinite() || !position.allFinite() ||
      !std::isfinite(resolution) || resolution <= 0.0)
    return std::nullopt;
  const double ux = (position.x() - origin.x()) / resolution;
  const double uy = (position.y() - origin.y()) / resolution;
  if (ux < 0.0 || ux > double(width) || uy < 0.0 || uy > double(height))
    return std::nullopt;
  const auto eval = [&](double cx, double cy) -> double {
    cx = std::clamp(cx, 0.0, double(width - 1));
    cy = std::clamp(cy, 0.0, double(height - 1));
    const int x0 = std::min(width - 1, static_cast<int>(std::floor(cx)));
    const int y0 = std::min(height - 1, static_cast<int>(std::floor(cy)));
    const int x1 = std::min(width - 1, x0 + 1);
    const int y1 = std::min(height - 1, y0 + 1);
    const double fx = cx - double(x0);
    const double fy = cy - double(y0);
    const auto at = [&](int x, int y) {
      return double(esdf[static_cast<std::size_t>(y) * width + x]);
    };
    const double d00 = at(x0, y0), d10 = at(x1, y0);
    const double d01 = at(x0, y1), d11 = at(x1, y1);
    if (!std::isfinite(d00) || !std::isfinite(d10) ||
        !std::isfinite(d01) || !std::isfinite(d11))
      return std::numeric_limits<double>::infinity();
    const double d0 = d00 + fx * (d10 - d00);
    const double d1 = d01 + fx * (d11 - d01);
    return d0 + fy * (d1 - d0);
  };
  const double cx = std::clamp(ux - 0.5, 0.0, double(width - 1));
  const double cy = std::clamp(uy - 0.5, 0.0, double(height - 1));
  const double dist = eval(cx, cy);
  if (!std::isfinite(dist)) {
    return DistanceGradient{std::numeric_limits<double>::infinity(),
                            Eigen::Vector3d::Zero()};
  }
  const double x_lo = std::max(0.0, cx - 0.5);
  const double x_hi = std::min(double(width - 1), cx + 0.5);
  const double y_lo = std::max(0.0, cy - 0.5);
  const double y_hi = std::min(double(height - 1), cy + 0.5);
  const double gx = x_hi > x_lo + 1e-9
                        ? (eval(x_hi, cy) - eval(x_lo, cy)) / ((x_hi - x_lo) * resolution)
                        : 0.0;
  const double gy = y_hi > y_lo + 1e-9
                        ? (eval(cx, y_hi) - eval(cx, y_lo)) / ((y_hi - y_lo) * resolution)
                        : 0.0;
  return DistanceGradient{dist, Eigen::Vector3d(gx, gy, 0.0)};
}

std::optional<DistanceGradient> sampleEsdf3D(const std::vector<float>& esdf,
                                             int nx, int ny, int nz,
                                             const Eigen::Vector3d& origin,
                                             double resolution,
                                             const Eigen::Vector3d& position) {
  const std::size_t total = static_cast<std::size_t>(nx) * ny * nz;
  if (nx <= 0 || ny <= 0 || nz <= 0 || esdf.size() != total ||
      !origin.allFinite() || !position.allFinite() ||
      !std::isfinite(resolution) || resolution <= 0.0)
    return std::nullopt;
  const double ux = (position.x() - origin.x()) / resolution;
  const double uy = (position.y() - origin.y()) / resolution;
  const double uz = (position.z() - origin.z()) / resolution;
  if (ux < 0.0 || ux > double(nx) || uy < 0.0 || uy > double(ny) ||
      uz < 0.0 || uz > double(nz))
    return std::nullopt;
  const std::size_t yz = static_cast<std::size_t>(ny) * nz;
  const auto eval = [&](double cx, double cy, double cz) -> double {
    cx = std::clamp(cx, 0.0, double(nx - 1));
    cy = std::clamp(cy, 0.0, double(ny - 1));
    cz = std::clamp(cz, 0.0, double(nz - 1));
    const int x0 = std::min(nx - 1, static_cast<int>(std::floor(cx)));
    const int y0 = std::min(ny - 1, static_cast<int>(std::floor(cy)));
    const int z0 = std::min(nz - 1, static_cast<int>(std::floor(cz)));
    const int x1 = std::min(nx - 1, x0 + 1);
    const int y1 = std::min(ny - 1, y0 + 1);
    const int z1 = std::min(nz - 1, z0 + 1);
    const double fx = cx - double(x0);
    const double fy = cy - double(y0);
    const double fz = cz - double(z0);
    const auto at = [&](int x, int y, int z) {
      return double(esdf[static_cast<std::size_t>(x) * yz +
                         static_cast<std::size_t>(y) * nz + z]);
    };
    const double c000 = at(x0, y0, z0), c100 = at(x1, y0, z0);
    const double c010 = at(x0, y1, z0), c110 = at(x1, y1, z0);
    const double c001 = at(x0, y0, z1), c101 = at(x1, y0, z1);
    const double c011 = at(x0, y1, z1), c111 = at(x1, y1, z1);
    if (!std::isfinite(c000) || !std::isfinite(c100) || !std::isfinite(c010) ||
        !std::isfinite(c110) || !std::isfinite(c001) || !std::isfinite(c101) ||
        !std::isfinite(c011) || !std::isfinite(c111))
      return std::numeric_limits<double>::infinity();
    const double c00 = c000 + fx * (c100 - c000);
    const double c10 = c010 + fx * (c110 - c010);
    const double c01 = c001 + fx * (c101 - c001);
    const double c11 = c011 + fx * (c111 - c011);
    const double c0 = c00 + fy * (c10 - c00);
    const double c1 = c01 + fy * (c11 - c01);
    return c0 + fz * (c1 - c0);
  };
  const double cx = std::clamp(ux - 0.5, 0.0, double(nx - 1));
  const double cy = std::clamp(uy - 0.5, 0.0, double(ny - 1));
  const double cz = std::clamp(uz - 0.5, 0.0, double(nz - 1));
  const double dist = eval(cx, cy, cz);
  if (!std::isfinite(dist)) {
    return DistanceGradient{std::numeric_limits<double>::infinity(),
                            Eigen::Vector3d::Zero()};
  }
  const double x_lo = std::max(0.0, cx - 0.5), x_hi = std::min(double(nx - 1), cx + 0.5);
  const double y_lo = std::max(0.0, cy - 0.5), y_hi = std::min(double(ny - 1), cy + 0.5);
  const double z_lo = std::max(0.0, cz - 0.5), z_hi = std::min(double(nz - 1), cz + 0.5);
  const double gx = x_hi > x_lo + 1e-9
                        ? (eval(x_hi, cy, cz) - eval(x_lo, cy, cz)) / ((x_hi - x_lo) * resolution)
                        : 0.0;
  const double gy = y_hi > y_lo + 1e-9
                        ? (eval(cx, y_hi, cz) - eval(cx, y_lo, cz)) / ((y_hi - y_lo) * resolution)
                        : 0.0;
  const double gz = z_hi > z_lo + 1e-9
                        ? (eval(cx, cy, z_hi) - eval(cx, cy, z_lo)) / ((z_hi - z_lo) * resolution)
                        : 0.0;
  return DistanceGradient{dist, Eigen::Vector3d(gx, gy, gz)};
}

}  // namespace mgg
