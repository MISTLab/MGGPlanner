// Ground scan input (C5a): the cloud is placed with TF at its own stamp, the
// scan origin is the sensor frame's origin, and a cloud without TF at its
// stamp is dropped rather than placed with the latest transform.

#include <cmath>
#include <cstring>

#include <geometry_msgs/msg/transform_stamped.hpp>
#include <gtest/gtest.h>
#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <tf2/buffer_core.h>

#include "mgg_ros/scan_input.h"

using namespace mgg;

namespace {

builtin_interfaces::msg::Time stampAt(double t) {
  builtin_interfaces::msg::Time stamp;
  stamp.sec = static_cast<int32_t>(std::floor(t));
  stamp.nanosec =
      static_cast<uint32_t>(std::llround((t - std::floor(t)) * 1e9));
  return stamp;
}

void addTransform(tf2::BufferCore& buffer, double t, double x, double yaw) {
  geometry_msgs::msg::TransformStamped tf;
  tf.header.frame_id = "odom";
  tf.header.stamp = stampAt(t);
  tf.child_frame_id = "lidar";
  tf.transform.translation.x = x;
  tf.transform.translation.z = 0.6;
  tf.transform.rotation.z = std::sin(yaw / 2);
  tf.transform.rotation.w = std::cos(yaw / 2);
  buffer.setTransform(tf, "test", false);
}

sensor_msgs::msg::PointCloud2 cloudAt(double t, const std::string& frame) {
  sensor_msgs::msg::PointCloud2 cloud;
  cloud.header.frame_id = frame;
  cloud.header.stamp = stampAt(t);
  sensor_msgs::PointCloud2Modifier modifier(cloud);
  modifier.setPointCloud2FieldsByString(1, "xyz");
  modifier.resize(2);
  sensor_msgs::PointCloud2Iterator<float> x(cloud, "x"), y(cloud, "y"),
      z(cloud, "z");
  *x = 1;
  *y = 0;
  *z = 0;
  ++x;
  ++y;
  ++z;
  *x = NAN;
  *y = 0;
  *z = 0;
  return cloud;
}

}  // namespace

TEST(ScanInput, TfAtStampAndSensorOrigin) {
  tf2::BufferCore buffer;
  addTransform(buffer, 10.0, 1.0, 0.0);
  addTransform(buffer, 11.0, 2.0, 0.0);
  addTransform(buffer, 12.0, 3.0, M_PI / 2);

  const auto scan = scanInOdom(cloudAt(10.5, "lidar"), buffer, "odom");
  ASSERT_TRUE(scan);
  const Eigen::Vector3d origin_at_stamp(1.5, 0, 0.6);
  EXPECT_TRUE(scan->origin.isApprox(origin_at_stamp, 1e-9));
  // The non-finite return is dropped; the other is placed at the stamp.
  ASSERT_EQ(scan->points.size(), 1u);
  EXPECT_TRUE(scan->points[0].isApprox(Eigen::Vector3d(2.5, 0, 0.6), 1e-6));

  // Rotation at the stamp, not the latest yaw.
  const auto rotated = scanInOdom(cloudAt(12.0, "lidar"), buffer, "odom");
  ASSERT_TRUE(rotated);
  EXPECT_TRUE(rotated->points[0].isApprox(Eigen::Vector3d(3, 1, 0.6), 1e-6));

  // After the newest transform there is no TF at the stamp: no scan.
  const auto cloud_without_tf = cloudAt(12.5, "lidar");
  EXPECT_FALSE(scanInOdom(cloud_without_tf, buffer, "odom"));
  EXPECT_FALSE(scanInOdom(cloudAt(10.5, "unknown_lidar"), buffer, "odom"));
  // A zero stamp is TF's "latest": it must not place the cloud with the
  // newest dynamic transform.
  EXPECT_FALSE(scanInOdom(cloudAt(0.0, "lidar"), buffer, "odom"));
}

namespace {
std::pair<sensor_msgs::msg::Image, sensor_msgs::msg::CameraInfo> depthInput() {
  sensor_msgs::msg::Image image;
  image.header.frame_id = "camera";
  image.header.stamp = stampAt(10.5);
  image.width = 8; image.height = 4; image.step = 8 * sizeof(float);
  image.encoding = "32FC1";
  image.data.resize(image.step * image.height);
  for (std::size_t i = 0; i < image.data.size(); i += sizeof(float)) {
    const float d = 2;
    std::memcpy(image.data.data() + i, &d, sizeof(d));
  }
  sensor_msgs::msg::CameraInfo info;
  info.header = image.header;
  info.width = image.width; info.height = image.height;
  info.k = {4, 0, 2, 0, 4, 2, 0, 0, 1};
  return {image, info};
}
}

TEST(ScanInput, DepthBodyAndOpticalAxesUseCameraCaptureOrigin) {
  auto [image, info] = depthInput();
  tf2::BufferCore buffer;
  geometry_msgs::msg::TransformStamped tf;
  tf.header.frame_id = "odom"; tf.child_frame_id = "camera";
  tf.header.stamp = stampAt(10);
  tf.transform.translation.x = 3; tf.transform.translation.z = 0.8;
  tf.transform.rotation.w = 1;
  buffer.setTransform(tf, "test", false);
  tf.header.stamp = stampAt(11); tf.transform.translation.x = 5;
  buffer.setTransform(tf, "test", false);
  const auto body = depthCloud(image, info, true);
  ASSERT_TRUE(body);
  const auto scan = scanInOdom(*body, buffer, "odom");
  ASSERT_TRUE(scan);
  ASSERT_EQ(scan->points.size(), 2u);
  EXPECT_TRUE(scan->origin.isApprox(Eigen::Vector3d(4, 0, 0.8)));
  EXPECT_TRUE(scan->points.front().isApprox(Eigen::Vector3d(6, 1, 1.8)));
  const auto optical = depthCloud(image, info, false);
  ASSERT_TRUE(optical);
  const auto optical_scan = scanInOdom(*optical, buffer, "odom");
  ASSERT_TRUE(optical_scan);
  EXPECT_TRUE(optical_scan->points.front().isApprox(Eigen::Vector3d(3, -1, 2.8)));
  image.header.stamp = stampAt(12);
  EXPECT_FALSE(scanInOdom(*depthCloud(image, info, true), buffer, "odom"));
}

TEST(ScanInput, DepthRejectsInvalidCalibrationAndLayout) {
  auto [image, info] = depthInput();
  auto wrong = info;
  wrong.header.frame_id = "lidar";
  EXPECT_FALSE(depthCloud(image, wrong, true));
  wrong = info; wrong.width = 1;
  EXPECT_FALSE(depthCloud(image, wrong, true));
  wrong = info; wrong.k[0] = 0;
  EXPECT_FALSE(depthCloud(image, wrong, true));
  wrong = info; wrong.k[4] = NAN;
  EXPECT_FALSE(depthCloud(image, wrong, true));
  wrong = info; wrong.d = {0.1};
  EXPECT_FALSE(depthCloud(image, wrong, true));
  image.data.pop_back();
  EXPECT_FALSE(depthCloud(image, info, true));
}

TEST(ScanInput, DepthNoReturnsNeverBecomeClearingRays) {
  for (float value : {0.f, -1.f, 9.f, float(INFINITY), float(NAN)}) {
    auto [image, info] = depthInput();
    for (std::size_t i = 0; i < image.data.size(); i += sizeof(float))
      std::memcpy(image.data.data() + i, &value, sizeof(value));
    const auto cloud = depthCloud(image, info, true);
    ASSERT_TRUE(cloud);
    EXPECT_EQ(cloud->width, 0u);
  }
}

TEST(ScanInput, DepthReadsBigEndianAndPaddedRows) {
  auto [image, info] = depthInput();
  image.step += 8;
  image.data.assign(image.step * image.height, 0);
  image.is_bigendian = true;
  for (std::uint32_t row = 0; row < image.height; ++row)
    for (std::uint32_t col = 0; col < image.width; ++col)
      image.data[row * image.step + col * 4] = 0x40;  // 2.0f big endian.
  const auto cloud = depthCloud(image, info, true);
  ASSERT_TRUE(cloud);
  sensor_msgs::PointCloud2ConstIterator<float> x(*cloud, "x");
  EXPECT_FLOAT_EQ(*x, 2.f);
}

TEST(ScanInput, Depth16UC1RectifiedHardwareOptical) {
  sensor_msgs::msg::Image image;
  image.header.frame_id = "oak_stereo_optical_frame";
  image.header.stamp = stampAt(10.5);
  image.width = 8;
  image.height = 4;
  image.step = image.width * sizeof(std::uint16_t);
  image.encoding = "16UC1";
  image.data.resize(image.step * image.height, 0);
  // Stride is 4: sampled pixels are (row=0, col=0) and (row=0, col=4).
  // Put valid 2000 mm (2.0 m) at (0,0) and out-of-range 100 mm (0.1 m < 0.25 m) at (0,4).
  const std::uint16_t d_ok = 2000;
  const std::uint16_t d_near = 100;
  std::memcpy(image.data.data() + 0 * sizeof(std::uint16_t), &d_ok, sizeof(d_ok));
  std::memcpy(image.data.data() + 4 * sizeof(std::uint16_t), &d_near, sizeof(d_near));

  sensor_msgs::msg::CameraInfo info;
  info.header = image.header;
  info.width = image.width;
  info.height = image.height;
  // Hardware rectified stereo often still populates d while rectifying onto P.
  info.d = {0.1, -0.05, 0.0, 0.0, 0.0};
  info.k = {10, 0, 1, 0, 10, 1, 0, 0, 1};
  info.p = {4, 0, 2, 0, 0, 4, 2, 0, 0, 0, 1, 0};

  const auto cloud = depthCloud(image, info, /*body_frame=*/false);
  ASSERT_TRUE(cloud);
  ASSERT_EQ(cloud->width, 1u);
  sensor_msgs::PointCloud2ConstIterator<float> x(*cloud, "x"), y(*cloud, "y"),
      z(*cloud, "z");
  // Optical frame using P=(fx=4, fy=4, cx=2, cy=2), pixel (col=0, row=0), forward=2.0 m:
  // right = (0 - 2) * 2 / 4 = -1, down = (0 - 2) * 2 / 4 = -1, forward = 2.
  EXPECT_FLOAT_EQ(*x, -1.0f);
  EXPECT_FLOAT_EQ(*y, -1.0f);
  EXPECT_FLOAT_EQ(*z, 2.0f);

  // Too-far (> 6.0 m) and zero returns produce no clearing rays.
  const std::uint16_t d_far = 7000;
  const std::uint16_t d_zero = 0;
  std::memcpy(image.data.data() + 0 * sizeof(std::uint16_t), &d_far, sizeof(d_far));
  std::memcpy(image.data.data() + 4 * sizeof(std::uint16_t), &d_zero, sizeof(d_zero));
  const auto empty_cloud = depthCloud(image, info, false);
  ASSERT_TRUE(empty_cloud);
  EXPECT_EQ(empty_cloud->width, 0u);
}
