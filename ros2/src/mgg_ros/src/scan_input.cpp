#include "mgg_ros/scan_input.h"

#include <chrono>
#include <cmath>
#include <cstring>

#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <tf2/exceptions.h>

namespace mgg {
namespace {

bool hasFloatField(const sensor_msgs::msg::PointCloud2& cloud,
                   const std::string& name) {
  for (const auto& field : cloud.fields)
    if (field.name == name)
      return field.datatype == sensor_msgs::msg::PointField::FLOAT32;
  return false;
}

}  // namespace

std::optional<sensor_msgs::msg::PointCloud2> depthCloud(
    const sensor_msgs::msg::Image& image,
    const sensor_msgs::msg::CameraInfo& info, bool body_frame) {
  const bool is_32f = image.encoding == "32FC1";
  const bool is_16u = image.encoding == "16UC1";
  if ((!is_32f && !is_16u) || image.header.frame_id.empty() ||
      image.header.frame_id != info.header.frame_id ||
      image.width != info.width || image.height != info.height ||
      image.width == 0 || image.height == 0 ||
      static_cast<std::uint64_t>(image.width) * image.height > 1920 * 1080)
    return std::nullopt;
  const std::size_t elem_size = is_32f ? sizeof(float) : sizeof(std::uint16_t);
  if (image.step < static_cast<std::uint64_t>(image.width) * elem_size ||
      image.data.size() != static_cast<std::uint64_t>(image.step) * image.height)
    return std::nullopt;
  double fx = 0.0, fy = 0.0, cx = 0.0, cy = 0.0;
  if (is_32f) {
    // Simulation 32FC1 depth requires undistorted pinhole intrinsics (d == 0).
    for (double d : info.d)
      if (d != 0) return std::nullopt;
    for (double k : info.k)
      if (!std::isfinite(k)) return std::nullopt;
    if (info.k[0] <= 0 || info.k[4] <= 0 || info.k[1] != 0 ||
        info.k[3] != 0 || info.k[6] != 0 || info.k[7] != 0 || info.k[8] != 1)
      return std::nullopt;
    fx = info.k[0];
    fy = info.k[4];
    cx = info.k[2];
    cy = info.k[5];
  } else {
    // Hardware stereo 16UC1 depth (millimeters, e.g. OAK-D) is rectified onto P
    // even when CameraInfo still carries lens distortion coefficients in d.
    bool p_finite = true;
    for (double p : info.p)
      if (!std::isfinite(p)) p_finite = false;
    if (p_finite && info.p[0] > 0 && info.p[5] > 0 && info.p[1] == 0 &&
        info.p[4] == 0 && info.p[8] == 0 && info.p[9] == 0 && info.p[10] == 1) {
      fx = info.p[0];
      fy = info.p[5];
      cx = info.p[2];
      cy = info.p[6];
    } else {
      for (double k : info.k)
        if (!std::isfinite(k)) return std::nullopt;
      if (info.k[0] <= 0 || info.k[4] <= 0 || info.k[1] != 0 ||
          info.k[3] != 0 || info.k[6] != 0 || info.k[7] != 0 || info.k[8] != 1)
        return std::nullopt;
      fx = info.k[0];
      fy = info.k[4];
      cx = info.k[2];
      cy = info.k[5];
    }
  }
  const std::uint16_t endian_probe = 1;
  const bool host_big = *reinterpret_cast<const std::uint8_t*>(&endian_probe) == 0;
  sensor_msgs::msg::PointCloud2 cloud;
  cloud.header = image.header;
  sensor_msgs::PointCloud2Modifier modifier(cloud);
  modifier.setPointCloud2FieldsByString(1, "xyz");
  constexpr std::uint32_t stride = 4;
  modifier.resize(((image.width + stride - 1) / stride) *
                  ((image.height + stride - 1) / stride));
  sensor_msgs::PointCloud2Iterator<float> x(cloud, "x"), y(cloud, "y"), z(cloud, "z");
  const float min_depth = is_32f ? 0.05f : 0.25f;
  const float max_depth = is_32f ? 8.0f : 6.0f;
  std::size_t count = 0;
  for (std::uint32_t row = 0; row < image.height; row += stride) {
    for (std::uint32_t col = 0; col < image.width; col += stride) {
      const auto* bytes =
          image.data.data() + static_cast<std::size_t>(row) * image.step + col * elem_size;
      float forward = 0.0f;
      if (is_32f) {
        std::uint8_t ordered[sizeof(float)];
        for (std::size_t i = 0; i < sizeof(float); ++i)
          ordered[i] = bytes[bool(image.is_bigendian) == host_big ? i : sizeof(float) - 1 - i];
        std::memcpy(&forward, ordered, sizeof(float));
      } else {
        std::uint8_t ordered[sizeof(std::uint16_t)];
        for (std::size_t i = 0; i < sizeof(std::uint16_t); ++i)
          ordered[i] = bytes[bool(image.is_bigendian) == host_big ? i : sizeof(std::uint16_t) - 1 - i];
        std::uint16_t mm = 0;
        std::memcpy(&mm, ordered, sizeof(std::uint16_t));
        forward = static_cast<float>(mm) * 0.001f;
      }
      if (!std::isfinite(forward) || forward < min_depth || forward > max_depth) continue;
      const float right = static_cast<float>((col - cx) * forward / fx);
      const float down = static_cast<float>((row - cy) * forward / fy);
      *x = body_frame ? forward : right;
      *y = body_frame ? -right : down;
      *z = body_frame ? -down : forward;
      ++x; ++y; ++z; ++count;
    }
  }
  modifier.resize(count);
  return cloud;
}

std::optional<OdomScan> scanInOdom(const sensor_msgs::msg::PointCloud2& cloud,
                                   const tf2::BufferCore& buffer,
                                   const std::string& odom_frame) {
  if (cloud.header.frame_id.empty() || odom_frame.empty() ||
      !hasFloatField(cloud, "x") || !hasFloatField(cloud, "y") ||
      !hasFloatField(cloud, "z"))
    return std::nullopt;
  // TF reads a zero time as "latest": an unstamped cloud has no stamp to
  // place it at.
  if (cloud.header.stamp.sec == 0 && cloud.header.stamp.nanosec == 0)
    return std::nullopt;
  const tf2::TimePoint stamp(std::chrono::nanoseconds(
      static_cast<int64_t>(cloud.header.stamp.sec) * 1000000000LL +
      cloud.header.stamp.nanosec));
  geometry_msgs::msg::TransformStamped tf;
  try {
    // At the stamp only: lookupTransform throws instead of extrapolating.
    tf = buffer.lookupTransform(odom_frame, cloud.header.frame_id, stamp);
  } catch (const tf2::TransformException&) {
    return std::nullopt;
  }
  const auto& t = tf.transform.translation;
  const auto& r = tf.transform.rotation;
  const Eigen::Quaterniond rotation(r.w, r.x, r.y, r.z);
  if (!std::isfinite(rotation.norm()) || rotation.norm() < 1e-9)
    return std::nullopt;
  Eigen::Isometry3d odom_T_sensor = Eigen::Isometry3d::Identity();
  odom_T_sensor.linear() = rotation.normalized().toRotationMatrix();
  odom_T_sensor.translation() = Eigen::Vector3d(t.x, t.y, t.z);
  if (!odom_T_sensor.matrix().allFinite()) return std::nullopt;

  OdomScan scan;
  scan.origin = odom_T_sensor.translation();
  scan.points.reserve(static_cast<size_t>(cloud.width) * cloud.height);
  sensor_msgs::PointCloud2ConstIterator<float> x(cloud, "x"), y(cloud, "y"),
      z(cloud, "z");
  for (; x != x.end(); ++x, ++y, ++z) {
    // Organised clouds carry NaN where a ray had no return.
    if (!std::isfinite(*x) || !std::isfinite(*y) || !std::isfinite(*z))
      continue;
    scan.points.push_back(odom_T_sensor * Eigen::Vector3d(*x, *y, *z));
  }
  return scan;
}

}  // namespace mgg
