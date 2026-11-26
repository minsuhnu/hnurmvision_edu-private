#pragma once

// 整车旋转状态估计（针对小陀螺/旋转靶）。
//
// 现有跟踪器只为"被观测到的那块装甲板"维护 position/velocity：四块板每隔
// (pi/2)/omega 秒换一次，每次换板都要重新收敛速度，而命中提前量（图像年龄 +
// 弹道飞行 ≈ 0.2 s）远大于换板间隔，于是旋转靶的提前量长期处在"刚重新学习"的
// 暂态里。本模块不再单独预测一块板，而是估计整车状态：
//
//   转轴位置 C、板心半径 R、角速度 omega、相位 phi（板心相对"正对方向"的转角）
//
// 关键设计：**用方位角（方向）而不是三维位置做拟合**。单目 PnP 的距离噪声在
// 旋转靶上实测 ±0.35 m（相邻板半径只有 0.21 m），三维位置拟圆必然失败；而横向
// 方位角由像素位置决定，误差 ~0.2°，板心横向偏移 R*sin(phi) 在 4.5 m 处对应
// ±2.7°，信噪比足够。于是：
//
//   delta_i = 板心相对"枪口→转轴"方向的横向夹角
//   sin(phi_i) = delta_i * d0 / R          （d0 = 转轴距离）
//
// 相邻槽位相差 pi/2，换板只是相位跨分支，不再中断跟踪；命中时刻可预测四块板的
// 位置与朝向，按届时最正对己方的一块选板。所有输入用观测时间（秒，单调时钟）。

#include <array>
#include <cmath>
#include <cstddef>
#include <deque>
#include <optional>
#include <string>

#include <Eigen/Geometry>

namespace training {

// 装甲板安装倾角：小板 125 mm 高、外法线向上倾斜约 15°。只用水平法线做朝向
// 评分（倾角对 n·(-u) 的影响 < 4%），避免 IPPE 二义性带来的符号噪声。
constexpr double kArmorNormalTilt = 0.2588190451;  // sin(15 deg)

struct RotationParameters {
  bool enabled = true;
  double window_s = 1.20;      // 参与拟合的历史长度
  double min_window_s = 0.35;  // 至少覆盖的时间
  int min_samples = 8;
  double max_gap_s = 0.25;     // 与上一帧间隔超过此值则丢弃更早的历史
  double nominal_radius = 0.210;  // 小板板心到转轴距离（仿真/实车量级）
  double radius_min = 0.14;
  double radius_max = 0.32;
  double min_rate = 0.8;   // rad/s；低于此不认为整车在转
  double max_rate = 9.0;
  double max_phase_residual_rad = 0.20;  // 相位直线拟合 RMS 上限（含 PnP 横向噪声）
  double min_lateral_span_m = 0.06;      // 窗口内横向偏移范围下限（静止靶不会通过）
  double max_normal_radial_angle_rad = 1.2;  // 法线与径向方向一致性（宽松）
  // 法线水平方位角跨度下限（度）。整车在转时板法线会扫过几十度（实测旋转靶
  // p10/p50/p90 = 23/39/68°），平移/静止靶的"法线"几乎不变（p50/p90 = 8.8/12°、静止 0°）。
  // 用它把"目标其实没在转"的窗口拒掉——实测平移靶上误用整车模型的射击命中率 0–6%
  // （GT 弹着横向偏 0.56–0.71 m），这是修复该错误的关键判据。0 = 关闭（旧行为）。
  double min_normal_azimuth_span_deg = 18.0;
};

// 一次拟合得到的整车状态。anchor 是拟合窗口最后一帧的观测时间（秒，单调时钟）。
struct RotationEstimate {
  bool valid = false;
  Eigen::Vector3d center = Eigen::Vector3d::Zero();  // 转轴参考点（水平位置 + 平均板心高度）
  Eigen::Vector3d los = Eigen::Vector3d(0, -1, 0);   // 单位向量：枪口→转轴（水平）
  Eigen::Vector3d lateral = Eigen::Vector3d(1, 0, 0);  // 垂直于 los 的水平单位向量
  double radius = 0.21;
  double omega = 0.0;   // rad/s，d(phi)/dt
  double phase = 0.0;   // anchor 时刻 0 号槽位的 phi（0 = 正对枪口）
  double anchor_t = 0.0;
  std::array<double, 4> height{{0, 0, 0, 0}};  // 各槽位板心相对 center.z 的高度
  double phase_residual = 0.0;
  double lateral_residual = 0.0;
  int samples = 0;
  int slots_seen = 0;

  static double slot_phase(double phase_at_anchor, double omega, double dt, int slot) {
    return phase_at_anchor + omega * dt + slot * (3.14159265358979323846 / 2.0);
  }
  // anchor 之后 dt 秒、槽位 slot 的板心位置与水平朝外法线。
  Eigen::Vector3d slot_center(double dt, int slot) const;
  Eigen::Vector3d slot_normal(double dt, int slot) const;
  // 从 origin（枪口）看向 dt 秒后的 slot 板：n·(-u)。+1 正对，0 侧向，<0 背向。
  double facing(double dt, int slot, const Eigen::Vector3d& origin) const;
  int best_slot(double dt, const Eigen::Vector3d& origin, double* facing_out = nullptr) const;
  // 槽位板心的瞬时速度（圆周运动切向速度）。
  Eigen::Vector3d slot_velocity(double dt, int slot) const;
};

// 观测缓冲 + 拟合。每次跟踪到一块板就 observe 一次；estimate() 返回当前窗口的
// 整车状态（不可靠时 valid=false）。
class RotationEstimator {
 public:
  void configure(const RotationParameters& parameters);
  const RotationParameters& parameters() const { return parameters_; }
  void reset();
  void observe(double t, const Eigen::Vector3d& position, const Eigen::Vector3d& normal);
  std::optional<RotationEstimate> estimate() const { return current_; }
  bool empty() const { return samples_.empty(); }
  std::size_t size() const { return samples_.size(); }
  int last_slot() const { return last_slot_; }
  std::string debug_string() const;
  // 最近一次 recompute 的失败原因（诊断用，成功时清空）。
  const std::string& last_reason() const { return last_reason_; }

 private:
  struct Sample {
    double t = 0;
    Eigen::Vector3d position = Eigen::Vector3d::Zero();
    Eigen::Vector3d normal = Eigen::Vector3d::Zero();
  };
  void trim(double newest);
  void recompute();
  RotationParameters parameters_{};
  std::deque<Sample> samples_;
  std::optional<RotationEstimate> current_{};
  int last_slot_ = 0;
  std::string last_reason_;
};

}  // namespace training
