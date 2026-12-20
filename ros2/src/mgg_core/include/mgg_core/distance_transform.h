// Exact separable Euclidean Distance Transform (Felzenszwalb & Huttenlocher)
// and continuous bilinear/trilinear signed distance + gradient sampling.
#ifndef MGG_CORE_DISTANCE_TRANSFORM_H_
#define MGG_CORE_DISTANCE_TRANSFORM_H_

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

#include <Eigen/Core>

namespace mgg {

/// Continuous signed distance (metres) to the nearest obstacle surface and
/// its analytic spatial gradient pointing away from obstacles.
struct DistanceGradient {
  double distance = std::numeric_limits<double>::infinity();
  Eigen::Vector3d gradient = Eigen::Vector3d::Zero();
};

/// Exact 1D squared Euclidean distance transform of `f` (size `n`), writing
/// `out[p] = min_q ((p - q)^2 + f[q])`. Entries >= kEdtInf are treated as +inf.
inline constexpr float kEdtInf = 1e20f;
void edt1d(const float* f, std::size_t n, float* out,
           std::vector<int>& v_scratch, std::vector<double>& z_scratch);

/// Exact 2D signed Euclidean distance field (metres) over a row-major grid
/// (`y * width + x`). `occupied[i] != 0` marks obstacle cells. The zero level
/// set lies at the boundary between free and occupied cells (+/- 0.5 * res).
/// If no cell is occupied, every entry is +inf.
void computeSignedEdt2D(const std::vector<std::uint8_t>& occupied,
                        int width, int height, double resolution,
                        std::vector<float>& esdf_out);

/// Exact 3D signed Euclidean distance field (metres) over a Z-fastest grid
/// (`((x * ny) + y) * nz + z`). `occupied[i] != 0` marks obstacle voxels.
/// The zero level set lies at the boundary between free and occupied voxels.
/// If no voxel is occupied, every entry is +inf.
void computeSignedEdt3D(const std::vector<std::uint8_t>& occupied,
                        int nx, int ny, int nz, double resolution,
                        std::vector<float>& esdf_out);

/// Bilinearly interpolated signed distance and analytic 2D gradient (z = 0)
/// for `position` inside `[origin, origin + resolution * (width, height)]`.
/// Returns std::nullopt outside the grid or on non-finite input.
std::optional<DistanceGradient> sampleEsdf2D(const std::vector<float>& esdf,
                                             int width, int height,
                                             const Eigen::Vector2d& origin,
                                             double resolution,
                                             const Eigen::Vector2d& position);

/// Trilinearly interpolated signed distance and analytic 3D gradient for
/// `position` inside `[origin, origin + resolution * (nx, ny, nz)]`.
/// Returns std::nullopt outside the grid or on non-finite input.
std::optional<DistanceGradient> sampleEsdf3D(const std::vector<float>& esdf,
                                             int nx, int ny, int nz,
                                             const Eigen::Vector3d& origin,
                                             double resolution,
                                             const Eigen::Vector3d& position);

}  // namespace mgg

#endif  // MGG_CORE_DISTANCE_TRANSFORM_H_
