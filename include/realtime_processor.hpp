#pragma once
#include "lessons.hpp"
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

namespace training {
std::vector<Armor> lesson03_lightbars(const cv::Mat& image);

struct ProcessedFrame {
  std::uint64_t sequence = 0;
  SensorData input;
  std::vector<Armor> armors;
  TrackingState tracking;
  Command command;
  // 本帧是否用 ROI 低阈值兜底重检过（诊断用）。
  bool roi_recovery = false;
  double processing_ms = 0;
  std::string error;
};

class RealtimeProcessor {
 public:
  explicit RealtimeProcessor(CameraCalibration calibration);
  ~RealtimeProcessor();
  void submit(std::uint64_t sequence, const SensorData& input);
  // 现场仿真窗口分辨率可能与 YAML 不同：按实际图像尺寸更新标定里的宽高，
  // 避免选板中心锚点与角点边界仍按旧分辨率计算。
  void set_resolution(unsigned width, unsigned height);
  std::shared_ptr<const ProcessedFrame> latest() const;
  std::uint64_t overwritten() const;
  void stop();

 private:
  struct Job {
    std::uint64_t sequence;
    SensorData input;
  };
  void run();
  CameraCalibration calibration_;
  TrackingState tracking_;
  mutable std::mutex mutex_;
  std::condition_variable ready_;
  std::optional<Job> pending_;
  std::shared_ptr<const ProcessedFrame> completed_;
  bool stopping_ = false;
  std::uint64_t overwritten_ = 0;
  // 指令低通（yaw+pitch，α=0.45，τ≈30 ms）。单目 PnP 的横向噪声会让静止靶的
  // yaw 指令逐帧跳 0.017 rad（3 m 上 5 cm），云台追不动，"云台到位"门控实测
  // 失败 14–18%，射速从 10 Hz 掉到 6–7.5 Hz。低通把指令抖动压到门控容差内；
  // 对运动目标（旋转靶 yaw 速率 ~0.09 rad/s）引入的滞后只有 ~0.002 rad。
  double cmd_yaw_ = 0;
  double cmd_pitch_ = 0;
  bool cmd_valid_ = false;
  std::thread thread_;
};
}  // namespace training
