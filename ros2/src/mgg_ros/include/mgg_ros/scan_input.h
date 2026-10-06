// Ground scan input (cross-plan contract C5a): the robot's own cloud,
// transformed into its odometry frame with TF at the cloud's stamp. Ground
// robots never use scan/points_odom.

#ifndef MGG_ROS_SCAN_INPUT_H_
#define MGG_ROS_SCAN_INPUT_H_

#include <optional>
#include <string>

#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <tf2/buffer_core.h>

#include "mgg_ros/local_planning_core.h"

namespace mgg {

/// The cloud's finite returns and the sensor frame's origin in `odom_frame`,
/// both from TF at the cloud's stamp; nullopt when TF has no transform at
/// that stamp (never the latest transform instead), the stamp is zero (TF's
/// "latest"), or the cloud has no float x/y/z fields.
std::optional<OdomScan> scanInOdom(const sensor_msgs::msg::PointCloud2& cloud,
                                   const tf2::BufferCore& buffer,
                                   const std::string& odom_frame);

/// Bounded samples from a rectified 32FC1 depth image (metres). Invalid and
/// no-return pixels produce no ray. Body frames use forward/left/up axes;
/// optical frames use right/down/forward. Preserves the image stamp/frame
/// so scanInOdom uses the camera origin and capture-time TF.
std::optional<sensor_msgs::msg::PointCloud2> depthCloud(
    const sensor_msgs::msg::Image& image,
    const sensor_msgs::msg::CameraInfo& info, bool body_frame);

}  // namespace mgg

#endif  // MGG_ROS_SCAN_INPUT_H_
