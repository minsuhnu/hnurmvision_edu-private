#pragma once
#include <Eigen/Geometry>
#include <opencv2/core.hpp>
#include <array>
#include <chrono>
#include <cstdint>

#include "motion_predictor.hpp"

namespace training {
using Clock = std::chrono::steady_clock;
using TimePoint = Clock::time_point;
constexpr double kPi = 3.14159265358979323846;

// IO 提供的算法输入；错误、连接状态和设备模式留在 IO 层。
struct CameraCalibration {
  cv::Mat matrix; // 3x3 CV_64F，相机光学坐标系
  cv::Mat distortion;
  Eigen::Matrix3d camera_to_gimbal = Eigen::Matrix3d::Identity();
  Eigen::Vector3d camera_to_gimbal_translation = Eigen::Vector3d::Zero();
  unsigned width=0, height=0;
  bool valid() const { return !matrix.empty(); }
};

struct SensorData {
  cv::Mat image;  // CV_8UC3，BGR，独立拥有像素内存
  TimePoint timestamp{};
  Eigen::Quaterniond imu_q = Eigen::Quaterniond::Identity();
  double bullet_speed = 0;  // m/s
  std::int64_t ros_stamp_ns = 0;  // 图像 header 时间戳（ROS 系统时钟），仅用于离线对时/诊断日志
};

// 第三讲输出：一块装甲板的图像观测。
struct Armor {
  std::array<cv::Point2f, 4> corners{};  // 左上、右上、右下、左下
  bool large_armor = false;
  int class_id = -1;
  double confidence = 0;
};

// 第四讲输出：当前观测时刻的单目标状态。无目标用 std::nullopt 表示。
struct Target {
  Eigen::Vector3d position = Eigen::Vector3d::Zero();  // m，IMU稳定系中相对云台原点的目标向量
  Eigen::Vector3d velocity = Eigen::Vector3d::Zero();  // m/s，同一坐标系
  // 更高阶的运动模型（匀速/二次/正弦/整车旋转）。valid=false 时调用方回退
  // position + velocity*dt 的匀速外推，行为与旧实现一致。
  TargetMotion motion{};
  // 平滑后的水平距离（EMA）。单目 PnP 的距离噪声远大于角度噪声，旋转靶实测
  // 3.6–5.4 m 抖动；弹道解算用平滑距离，角度仍用模型的预测方向，可以避免
  // 俯仰指令抖动把大半帧送进"云台未到位"的门控拒绝。
  double range_smoothed = 0;
  // 横向正弦预测（旋转靶）：在参考系 x 上拟合
  // x(dt)=a*sin(omega*dt)+b*cos(omega*dt)+c。只用于命中时刻的 yaw 提前量，
  // y/z 仍走原有运动模型；拟合残差/振幅不达标时 valid=false。
  bool lateral_valid = false;
  double lateral_omega = 0;
  double lateral_a = 0;
  double lateral_b = 0;
  double lateral_c = 0;
};

// 第五讲输出：绝对角使用 rad，IO 边界统一转换单位和方向。
struct Command {
  bool control = false;
  bool shoot = false;
  double yaw = 0;
  double pitch = 0;
  double target_distance = 0;  // m，预测命中位置相对云台原点的距离
};
}  // namespace training
