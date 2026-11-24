#pragma once
#include "types.hpp"
#include "tracking_state.hpp"
#include <optional>
#include <vector>

namespace training {
std::vector<Armor> lesson03_detection(const cv::Mat& image);
std::optional<Target> lesson04_tracking(const std::vector<Armor>& armors,
    TimePoint timestamp, const Eigen::Quaterniond& imu_q, const CameraCalibration& calibration, TrackingState& state);
// extra_lead_s: 在"图像时间→解算时间"之外再补偿的执行链路时延（发布、仿真收帧、
// 云台到位、击发），用于运动目标的提前量；静止目标不受影响。
Command lesson05_aiming(const Target& target, TimePoint timestamp, double bullet_speed,
                        double extra_lead_s = 0.0);
}  // namespace training
