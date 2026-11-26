// 蒙特卡洛对照实验：IPPE（保留双解 + 现有排序）/ 迭代法 / 联合选解。
//
// 目的：回答课程文档"对比不同的 PnP 解法（如 IPPE、迭代法），观察距离和 yaw 的
// 稳定性"。完全离线：只做几何投影 + 像素噪声 + 单帧 PnP，不启动仿真器、不读图像。
//
// 几何：configs/lesson04.yaml 的 small 虚拟灯条平面 AABB 四点（这是
// solve_pnp_observation() 实际吃到的物点，宽 125.8 mm × 高 59.6 mm），
// 按 15° 安装上倾放置。另提供 --geometry plate 作为"物理板面
// 135.2 mm × 125.4 mm"的敏感性对照（不是当前检测器输出）。
//
// 噪声：横向 σx = 0.30 px、竖直 σy = 1.88 px（3 m 静止靶 2880 帧实测角点抖动）。
// 相机：fx = fy = 1303.6753236814714, cx = 720, cy = 540，零畸变。
//
// 排序规则与 src/lesson04_runtime.cpp 完全一致：
//   rank = rmse_px + 1.0 * |n_z - (-cos15°)|;
//   若上一帧位姿存在且 rank < 0.5，再加 0.02 * ||t - t_prev||。
// 联合选解在此基础上把 ITERATIVE 候选并入，并加"旋转连续性迟滞"。
//
// 用法：pose_compare [--trials N] [--frames F] [--seed S]
//                    [--geometry lightbar|plate|both]
//                    [--margin M] [--consistency-deg D]
// 输出：CSV 到 stdout（# SECTION 分块），进度到 stderr。

#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kDeg = 180.0 / kPi;
constexpr double kRad = kPi / 180.0;

// 仿真相机（configs/simulation.yaml）
constexpr double kFx = 1303.6753236814714;
constexpr double kFy = 1303.6753236814714;
constexpr double kCx = 720.0;
constexpr double kCy = 540.0;

// 实测角点噪声（3 m 静止靶 2880 帧）
constexpr double kSigmaX = 0.30;
constexpr double kSigmaY = 1.88;

// 安装上倾 15°：模型 +z 是外法线。相机水平时 n_cam = (0, +sin15, -cos15)，
// 其相机系 z = -cos15° = -0.9659；换到稳定系（z 向上 = 相机 -y）后 z = -sin15°，
// 且与目标 yaw 无关 —— 这才是 src/lesson04_runtime.cpp 里实际用的先验
// （configs/lesson04.yaml: expected_model_normal_z = -0.2588190451）。
constexpr double kTiltDeg = 15.0;
constexpr double kPriorNormalZ = -std::cos(kTiltDeg * kRad);       // 相机系 z（仅 yaw=0 时成立）
constexpr double kPriorStableZ = -std::sin(kTiltDeg * kRad);        // 稳定系 z（yaw 不变）
constexpr double kPriorWeightPx = 1.0;      // configs/lesson04.yaml: normal_prior_weight_px
constexpr double kTemporalWeight = 0.02;     // src/lesson04_runtime.cpp: 0.02 * 米
constexpr double kTemporalGatePx = 0.5;      // 只有 rank < 0.5 才加时序项（原实现）

// 先验所在的坐标系：与代码一致的稳定系（默认），或任务描述里的相机系 z。
enum class PriorFrame { Stable, Camera };

struct Camera {
  cv::Mat matrix;
  cv::Mat distortion;
  Camera()
      : matrix((cv::Mat_<double>(3, 3) << kFx, 0.0, kCx, 0.0, kFy, kCy, 0.0, 0.0, 1.0)),
        distortion(cv::Mat::zeros(1, 5, CV_64F)) {}
};

struct ObjectModel {
  std::string name;
  std::vector<cv::Point3d> points;
  cv::Point3d center;
};

ObjectModel make_lightbar_model() {
  // configs/lesson04.yaml: models.small.points_m（GLB 虚拟灯条平面 AABB 端点）
  ObjectModel m;
  m.name = "lightbar";
  m.points = {
      {-0.06290216977112872, -0.029789554358130233, 0.0},
      {0.06289913774644634, -0.02981854688792445, 0.0},
      {0.06289913774644634, 0.029793005493548852, 0.0},
      {-0.06290216977112872, 0.029820406079049018, 0.0},
  };
  m.center = cv::Point3d(0.0, 0.0, 0.0);
  for (const auto& p : m.points) m.center += p;
  m.center *= 1.0 / static_cast<double>(m.points.size());
  return m;
}

ObjectModel make_plate_model() {
  // 物理小板板面 0.1352 m × 0.1254 m（半宽 0.0676 / 半高 0.0627）。
  // 仅作敏感性对照：当前检测器输出的是灯条端点，不是板面四角。
  ObjectModel m;
  m.name = "plate";
  m.points = {
      {-0.0676, -0.0627, 0.0},
      {0.0676, -0.0627, 0.0},
      {0.0676, 0.0627, 0.0},
      {-0.0676, 0.0627, 0.0},
  };
  m.center = cv::Point3d(0.0, 0.0, 0.0);
  return m;
}

cv::Matx33d rot_y(double radians) {
  const double c = std::cos(radians);
  const double s = std::sin(radians);
  return cv::Matx33d(c, 0.0, s, 0.0, 1.0, 0.0, -s, 0.0, c);
}

// 模型 +z = 外法线：朝向相机（-z）并偏 15°（相机 y 向下，故 n_y = +sin15）。
// 稳定系 z = -n_y_cam = -sin15，正好等于配置里的 expected_model_normal_z。
cv::Matx33d tilted_base_rotation() {
  const double c = std::cos(kTiltDeg * kRad);
  const double s = std::sin(kTiltDeg * kRad);
  return cv::Matx33d(1.0, 0.0, 0.0, 0.0, -c, s, 0.0, -s, -c);
}

struct Pose {
  cv::Matx33d R = cv::Matx33d::eye();
  cv::Vec3d t{};
};

// 板心放在 p（相机系），相对"正对相机"再偏 yaw_rel。
Pose ground_truth_pose(const cv::Vec3d& p, double yaw_rel_rad) {
  const double facing_az = std::atan2(-p[0], p[2]);  // 法线朝向相机的方位角
  Pose g;
  g.R = rot_y(-(facing_az + yaw_rel_rad)) * tilted_base_rotation();
  g.t = p;
  return g;
}

double clamp_unit(double v) { return std::max(-1.0, std::min(1.0, v)); }

double rotation_angle(const cv::Matx33d& a, const cv::Matx33d& b) {
  const cv::Matx33d rel = a.t() * b;
  const double c = clamp_unit((rel(0, 0) + rel(1, 1) + rel(2, 2) - 1.0) * 0.5);
  const double sx = rel(2, 1) - rel(1, 2);
  const double sy = rel(0, 2) - rel(2, 0);
  const double sz = rel(1, 0) - rel(0, 1);
  const double s = 0.5 * std::sqrt(sx * sx + sy * sy + sz * sz);
  return std::atan2(s, c);
}

double wrap_pi(double a) {
  while (a > kPi) a -= 2.0 * kPi;
  while (a < -kPi) a += 2.0 * kPi;
  return a;
}

// 板面法线方位角：0 = 正对相机，正 = 法线偏向 +x。
double normal_azimuth(const cv::Matx33d& R) {
  return std::atan2(R(0, 2), -R(2, 2));
}

struct Candidate {
  bool valid = false;
  cv::Matx33d R = cv::Matx33d::eye();
  cv::Vec3d t{};
  cv::Vec3d normal{};
  double rmse = std::numeric_limits<double>::infinity();
  int solver = -1;  // 0/1 = IPPE 候选；2 = ITERATIVE
};

bool mat_to_vec3(const cv::Mat& m, cv::Vec3d& out) {
  if (m.empty() || m.total() != 3) return false;
  cv::Mat data;
  m.reshape(1, 3).convertTo(data, CV_64F);
  out = cv::Vec3d(data.at<double>(0), data.at<double>(1), data.at<double>(2));
  return std::isfinite(out[0]) && std::isfinite(out[1]) && std::isfinite(out[2]);
}

Candidate evaluate(const ObjectModel& model, const std::vector<cv::Point2d>& image,
                   const Camera& camera, const cv::Mat& rvec, const cv::Mat& tvec, int solver) {
  Candidate c;
  c.solver = solver;
  cv::Vec3d rv, tv;
  if (!mat_to_vec3(rvec, rv) || !mat_to_vec3(tvec, tv)) return c;
  try {
    cv::Rodrigues(rv, c.R);
    c.t = tv;
    c.normal = cv::Vec3d(c.R(0, 2), c.R(1, 2), c.R(2, 2));
    std::vector<cv::Point2d> projected;
    cv::projectPoints(model.points, rv, tv, camera.matrix, camera.distortion, projected);
    if (projected.size() != image.size() || image.size() != model.points.size()) return c;
    double squared = 0.0;
    for (std::size_t i = 0; i < image.size(); ++i) {
      const cv::Point2d residual = projected[i] - image[i];
      if (!std::isfinite(residual.x) || !std::isfinite(residual.y)) return c;
      squared += residual.x * residual.x + residual.y * residual.y;
    }
    c.rmse = std::sqrt(squared / static_cast<double>(image.size()));
    for (const auto& p : model.points) {  // 正深度检查（与 evaluate_pnp_candidate 一致）
      const cv::Vec3d camera_point = c.R * cv::Vec3d(p.x, p.y, p.z) + c.t;
      if (!(camera_point[2] > 0.0)) return c;
    }
    c.valid = std::isfinite(c.rmse);
  } catch (const cv::Exception&) {
    return Candidate{};
  }
  return c;
}

std::vector<Candidate> solve_ippe(const ObjectModel& model, const std::vector<cv::Point2d>& image,
                                  const Camera& camera) {
  std::vector<Candidate> out;
  std::vector<cv::Mat> rotations;
  std::vector<cv::Mat> translations;
  try {
    const int reported = cv::solvePnPGeneric(model.points, image, camera.matrix,
                                             camera.distortion, rotations, translations, false,
                                             cv::SOLVEPNP_IPPE);
    if (reported < 0) return out;
  } catch (const cv::Exception&) {
    return out;
  }
  for (std::size_t i = 0; i < rotations.size() && i < translations.size(); ++i)
    out.push_back(evaluate(model, image, camera, rotations[i], translations[i], static_cast<int>(i)));
  return out;
}

Candidate solve_iterative(const ObjectModel& model, const std::vector<cv::Point2d>& image,
                          const Camera& camera) {
  cv::Mat rvec, tvec;
  try {
    if (!cv::solvePnP(model.points, image, camera.matrix, camera.distortion, rvec, tvec, false,
                      cv::SOLVEPNP_ITERATIVE))
      return Candidate{};
  } catch (const cv::Exception&) {
    return Candidate{};
  }
  return evaluate(model, image, camera, rvec, tvec, 2);
}

struct Choice {
  int index = -1;
  double rank = std::numeric_limits<double>::infinity();
  bool valid() const { return index >= 0; }
};

double normal_prior_term(const Candidate& c, PriorFrame frame) {
  if (frame == PriorFrame::Stable) {
    // 相机水平时稳定系 z 向上 = 相机 -y；该分量与目标 yaw 无关，只反映 15° 安装俯仰。
    const double stable_z = -c.normal[1];
    return std::abs(stable_z - kPriorStableZ);
  }
  return std::abs(c.normal[2] - kPriorNormalZ);
}

double base_rank(const Candidate& c, bool use_prior, PriorFrame frame, double prior_weight) {
  double rank = c.rmse;
  if (use_prior) rank += prior_weight * normal_prior_term(c, frame);
  return rank;
}

// 现有实现（src/lesson04_runtime.cpp 第 638–659 行）的排序：重投影 + 安装角先验 +
// 受 rank < 0.5 门控的上一帧位置项。
Choice select_pipeline(const std::vector<Candidate>& candidates, bool use_prior, PriorFrame frame,
                       double prior_weight, const cv::Vec3d* previous_t) {
  Choice best;
  for (std::size_t i = 0; i < candidates.size(); ++i) {
    const Candidate& c = candidates[i];
    if (!c.valid) continue;
    double rank = base_rank(c, use_prior, frame, prior_weight);
    if (previous_t != nullptr && rank < kTemporalGatePx)
      rank += kTemporalWeight * cv::norm(c.t - *previous_t);
    if (rank < best.rank) {
      best.rank = rank;
      best.index = static_cast<int>(i);
    }
  }
  return best;
}

// 联合选解：同样的重投影 + 先验，再加"旋转连续性迟滞"。
// 若存在与上一帧旋转差 <= consistency 的候选（"连续候选"），只有挑战者的基础分
// 比连续候选好 margin 像素以上才换解；否则保持连续候选。
Choice select_joint(const std::vector<Candidate>& candidates, bool use_prior, PriorFrame frame,
                    double prior_weight, const cv::Matx33d* previous_R, double margin_px,
                    double consistency_rad) {
  std::vector<double> ranks(candidates.size(), std::numeric_limits<double>::infinity());
  int best_any = -1;
  int best_consistent = -1;
  for (std::size_t i = 0; i < candidates.size(); ++i) {
    if (!candidates[i].valid) continue;
    ranks[i] = base_rank(candidates[i], use_prior, frame, prior_weight);
    if (best_any < 0 || ranks[i] < ranks[best_any]) best_any = static_cast<int>(i);
    if (previous_R != nullptr && rotation_angle(*previous_R, candidates[i].R) <= consistency_rad &&
        (best_consistent < 0 || ranks[i] < ranks[best_consistent]))
      best_consistent = static_cast<int>(i);
  }
  Choice choice;
  if (best_any < 0) return choice;
  if (best_consistent >= 0 && ranks[best_any] - ranks[best_consistent] < margin_px)
    choice.index = best_consistent;
  else
    choice.index = best_any;
  choice.rank = ranks[choice.index];
  return choice;
}

// 联合选解（时序版）：同时跟踪两支假设，把每帧的 (重投影 + 先验) 证据累加成一个
// 泄漏积分器，用积累后的符号决定支解。单帧证据只有 ~60-90% 正确，但多帧累积后
// 错误率指数下降；这是"重投影 + 先验 + 时序"里时序真正起作用的地方。
struct JointState {
  bool initialized = false;
  cv::Matx33d reference[2] = {cv::Matx33d::eye(), cv::Matx33d::eye()};
  double score = 0.0;  // >0 偏向 reference[0]，<0 偏向 reference[1]
  double decay = 0.85;
  double limit = 4.0;
  double reference_ema = 0.35;  // 支参考姿态的平滑系数，抑制逐帧抖动导致的错配
};

// ref <- ref * exp(alpha * log(ref^T * R))
cv::Matx33d blend_rotation(const cv::Matx33d& ref, const cv::Matx33d& R, double alpha) {
  cv::Vec3d delta;
  cv::Rodrigues(ref.t() * R, delta);
  cv::Matx33d increment;
  cv::Rodrigues(alpha * delta, increment);
  return ref * increment;
}

Choice select_joint_temporal(const std::vector<Candidate>& candidates,
                             const std::vector<Candidate>& ippe, bool use_prior, PriorFrame frame,
                             double prior_weight, JointState& state) {
  Choice choice;
  if (candidates.empty()) return choice;
  std::vector<double> ranks(candidates.size(), std::numeric_limits<double>::infinity());
  for (std::size_t i = 0; i < candidates.size(); ++i)
    if (candidates[i].valid) ranks[i] = base_rank(candidates[i], use_prior, frame, prior_weight);

  if (!state.initialized) {
    if (ippe.size() == 2) {
      state.reference[0] = ippe[0].R;
      state.reference[1] = ippe[1].R;
      state.score = 0.0;
      state.initialized = true;
    }
    // 第一帧没有历史，退回与默认实现相同的规则。
    int best = -1;
    for (std::size_t i = 0; i < candidates.size(); ++i)
      if (candidates[i].valid && (best < 0 || ranks[i] < ranks[best])) best = static_cast<int>(i);
    choice.index = best;
    if (best >= 0) choice.rank = ranks[static_cast<std::size_t>(best)];
    return choice;
  }

  const double kAssignRad = 35.0 * kRad;  // 两支夹角 >= 42°，35° 足够且能抗抖动
  double branch_rank[2] = {std::numeric_limits<double>::infinity(),
                           std::numeric_limits<double>::infinity()};
  int branch_index[2] = {-1, -1};
  for (std::size_t i = 0; i < candidates.size(); ++i) {
    if (!candidates[i].valid) continue;
    const double d0 = rotation_angle(candidates[i].R, state.reference[0]);
    const double d1 = rotation_angle(candidates[i].R, state.reference[1]);
    const int branch = d0 <= d1 ? 0 : 1;
    if (std::min(d0, d1) > kAssignRad) continue;
    if (branch_index[branch] < 0 || ranks[i] < branch_rank[branch]) {
      branch_index[branch] = static_cast<int>(i);
      branch_rank[branch] = ranks[i];
    }
  }
  if (branch_index[0] >= 0 && branch_index[1] >= 0) {
    // 单帧证据限幅到 ±1 px：避免个别帧的大残差差一次性翻转判决。
    const double evidence =
        std::max(-1.0, std::min(1.0, branch_rank[1] - branch_rank[0]));
    state.score = state.decay * state.score + evidence;
    state.score = std::max(-state.limit, std::min(state.limit, state.score));
  }
  int branch = -1;
  if (branch_index[0] >= 0 && branch_index[1] >= 0)
    branch = state.score >= 0.0 ? 0 : 1;
  else if (branch_index[0] >= 0)
    branch = 0;
  else if (branch_index[1] >= 0)
    branch = 1;
  if (branch >= 0 && branch_index[branch] >= 0) {
    choice.index = branch_index[branch];
    choice.rank = branch_rank[branch];
  } else {
    int best = -1;
    for (std::size_t i = 0; i < candidates.size(); ++i)
      if (candidates[i].valid && (best < 0 || ranks[i] < ranks[best])) best = static_cast<int>(i);
    choice.index = best;
    if (best >= 0) choice.rank = ranks[static_cast<std::size_t>(best)];
  }
  // 更新两支参考姿态（本帧该支的最优解，指数平滑）。
  for (int b = 0; b < 2; ++b)
    if (branch_index[b] >= 0)
      state.reference[b] = blend_rotation(
          state.reference[b], candidates[static_cast<std::size_t>(branch_index[b])].R,
          state.reference_ema);
  return choice;
}

struct Accumulator {
  std::vector<double> dist_error;
  std::vector<double> yaw_error;
  std::vector<double> rotation_error;
  std::vector<double> rmse;
  long long frames = 0;
  long long invalid = 0;
  long long pairs = 0;
  long long flips = 0;
  void add(const Accumulator& other) {
    dist_error.insert(dist_error.end(), other.dist_error.begin(), other.dist_error.end());
    yaw_error.insert(yaw_error.end(), other.yaw_error.begin(), other.yaw_error.end());
    rotation_error.insert(rotation_error.end(), other.rotation_error.begin(), other.rotation_error.end());
    rmse.insert(rmse.end(), other.rmse.begin(), other.rmse.end());
    frames += other.frames;
    invalid += other.invalid;
    pairs += other.pairs;
    flips += other.flips;
  }
};

double percentile(std::vector<double> values, double q) {
  if (values.empty()) return std::numeric_limits<double>::quiet_NaN();
  std::sort(values.begin(), values.end());
  const double index = q * static_cast<double>(values.size() - 1);
  const std::size_t lo = static_cast<std::size_t>(std::floor(index));
  const std::size_t hi = std::min(lo + 1, values.size() - 1);
  const double frac = index - static_cast<double>(lo);
  return values[lo] * (1.0 - frac) + values[hi] * frac;
}

struct MethodStats {
  Accumulator acc;
  long long wrong5 = 0;      // 旋转误差 > 5°
  long long wrong10 = 0;     // 旋转误差 > 10°
  long long switches = 0;    // 整姿态相邻帧跳变 > 5°（含倾角翻转，比 yaw 跳变更宽）
  long long branch_flips = 0;  // 相邻帧的"镜像支"符号翻转（n·n_gt 符号变化）
  long long wrong_branch = 0;  // n·n_gt < 0，即选到了镜像支
  void add(const MethodStats& other) {
    acc.add(other.acc);
    wrong5 += other.wrong5;
    wrong10 += other.wrong10;
    switches += other.switches;
    branch_flips += other.branch_flips;
    wrong_branch += other.wrong_branch;
  }
};

struct Diagnostics {
  long long frames = 0;
  long long gate_open = 0;              // 现有 rank < 0.5 门控打开的帧数
  long long rmse_only_differs = 0;      // 纯重投影排序与"重投影+先验"排序结果不同
  long long rmse_only_wrong5 = 0;       // 纯重投影选到另一支解
  long long prior_only_wrong5 = 0;      // 重投影+先验选到另一支解
  long long iterative_closer = 0;       // ITERATIVE 解比 IPPE 选择更接近真值
  long long iterative_wrong5 = 0;
  long long best_possible_wrong5 = 0;   // 三候选中最好的一个都 > 5°（几何本身无解）
  std::vector<double> twin_rotation_sep;   // 两个 IPPE 候选的旋转夹角
  std::vector<double> twin_depth_sep;      // 两个 IPPE 候选的深度差
  std::vector<double> twin_rmse_sep;       // 两个 IPPE 候选的 RMSE 差
  std::vector<double> twin_mirror_dot;     // 两个 IPPE 候选法线点积（<0 = 镜像支）
  void add(const Diagnostics& other) {
    frames += other.frames;
    gate_open += other.gate_open;
    rmse_only_differs += other.rmse_only_differs;
    rmse_only_wrong5 += other.rmse_only_wrong5;
    prior_only_wrong5 += other.prior_only_wrong5;
    iterative_closer += other.iterative_closer;
    iterative_wrong5 += other.iterative_wrong5;
    best_possible_wrong5 += other.best_possible_wrong5;
    twin_rotation_sep.insert(twin_rotation_sep.end(), other.twin_rotation_sep.begin(),
                             other.twin_rotation_sep.end());
    twin_depth_sep.insert(twin_depth_sep.end(), other.twin_depth_sep.begin(),
                          other.twin_depth_sep.end());
    twin_rmse_sep.insert(twin_rmse_sep.end(), other.twin_rmse_sep.begin(),
                         other.twin_rmse_sep.end());
    twin_mirror_dot.insert(twin_mirror_dot.end(), other.twin_mirror_dot.begin(),
                           other.twin_mirror_dot.end());
  }
};

struct Condition {
  double distance = 0.0;
  double yaw_deg = 0.0;
  double lateral = 0.0;
};

struct Options {
  int trials = 600;
  int frames = 12;
  unsigned long seed = 20261126u;
  std::string geometry = "both";
  double margin_px = 0.5;
  double consistency_deg = 15.0;
  PriorFrame prior = PriorFrame::Stable;
  double prior_weight = kPriorWeightPx;
};

const char* kMethodNames[] = {"ippe", "iterative", "union", "joint_hyst", "joint"};
constexpr int kMethodCount = 5;

struct FrameResult {
  bool valid[kMethodCount] = {false, false, false, false, false};
  cv::Matx33d R[kMethodCount];
  cv::Vec3d t[kMethodCount];
  double yaw_error_deg[kMethodCount] = {0, 0, 0, 0, 0};
  double rotation_error_deg[kMethodCount] = {0, 0, 0, 0, 0};
  double dist_error[kMethodCount] = {0, 0, 0, 0, 0};
  double rmse[kMethodCount] = {0, 0, 0, 0, 0};
};

void run_condition(const ObjectModel& model, const Camera& camera, const Condition& condition,
                   const Options& options, MethodStats* stats, Diagnostics& diagnostics) {
  const double yaw_rel = condition.yaw_deg * kRad;
  const cv::Vec3d center(condition.lateral, 0.0, condition.distance);
  const Pose gt = ground_truth_pose(center, yaw_rel);
  const cv::Vec3d object_center(model.center.x, model.center.y, model.center.z);
  const double gt_distance = cv::norm(gt.t + gt.R * object_center);
  const double gt_yaw = normal_azimuth(gt.R);

  std::mt19937_64 generator(static_cast<std::uint64_t>(options.seed) * 1000003u +
                            static_cast<std::uint64_t>(std::llround(condition.distance * 10.0)) * 1000u +
                            static_cast<std::uint64_t>(std::llround((condition.yaw_deg + 180.0) * 10.0)) * 10u +
                            static_cast<std::uint64_t>(condition.lateral > 0 ? 1 : 0));
  std::normal_distribution<double> noise_x(0.0, kSigmaX);
  std::normal_distribution<double> noise_y(0.0, kSigmaY);

  cv::Vec3d gt_rvec;
  cv::Rodrigues(gt.R, gt_rvec);

  for (int trial = 0; trial < options.trials; ++trial) {
    // 每种方法维护自己的"上一帧输出"：默认实现里 model_pose_camera 就是本方法
    // 上一帧选出的位姿，所以三种方法必须各自独立（同一份输入、各自的时序）。
    cv::Vec3d previous_t[kMethodCount];
    cv::Matx33d previous_R[kMethodCount];
    bool has_previous[kMethodCount] = {false, false, false, false, false};
    int previous_branch[kMethodCount] = {0, 0, 0, 0, 0};
    JointState joint_state;
    for (int frame = 0; frame < options.frames; ++frame) {
      std::vector<cv::Point2d> image;
      cv::projectPoints(model.points, gt_rvec, gt.t, camera.matrix, camera.distortion, image);
      for (auto& point : image) {
        point.x += noise_x(generator);
        point.y += noise_y(generator);
      }
      const std::vector<Candidate> ippe_all = solve_ippe(model, image, camera);
      const Candidate iterative = solve_iterative(model, image, camera);

      std::vector<Candidate> ippe_usable;
      for (const auto& c : ippe_all)
        if (c.valid) ippe_usable.push_back(c);

      std::vector<Candidate> all = ippe_usable;
      if (iterative.valid) all.push_back(iterative);

      Choice choices[kMethodCount];
      // 方法 0：IPPE 双候选 + 现有排序（默认行为）
      choices[0] = select_pipeline(ippe_usable, true, options.prior, options.prior_weight,
                                   has_previous[0] ? &previous_t[0] : nullptr);
      // 方法 1：ITERATIVE（单解，无选择）
      if (iterative.valid) {
        choices[1].index = 0;
        choices[1].rank = iterative.rmse;
      }
      // 方法 2：IPPE + ITERATIVE 并集，沿用同一套排序（只多给解，不改规则）
      choices[2] = select_pipeline(all, true, options.prior, options.prior_weight,
                                   has_previous[2] ? &previous_t[2] : nullptr);
      // 方法 3：并集 + 旋转连续性迟滞
      choices[3] = select_joint(all, true, options.prior, options.prior_weight,
                                has_previous[3] ? &previous_R[3] : nullptr,
                                options.margin_px, options.consistency_deg * kRad);
      // 方法 4：并集 + 时序支解证据累积（真正的"联合选解"）
      choices[4] = select_joint_temporal(all, ippe_usable, true, options.prior,
                                         options.prior_weight, joint_state);

      // 支解标签：两个 IPPE 候选里，离真值更近的是"真支"（T），另一个是"镜像支"（M）。
      // 真值只用于给候选贴标签做统计，选解本身不使用真值。
      int true_branch = -1;
      int mirror_branch = -1;
      if (ippe_usable.size() == 2) {
        const double e0 = rotation_angle(ippe_usable[0].R, gt.R);
        const double e1 = rotation_angle(ippe_usable[1].R, gt.R);
        true_branch = e0 <= e1 ? 0 : 1;
        mirror_branch = 1 - true_branch;
      }

      FrameResult result;
      const std::vector<Candidate>* pools[kMethodCount] = {&ippe_usable, &ippe_usable, &all, &all,
                                                           &all};
      for (int method = 0; method < kMethodCount; ++method) {
        if (!choices[method].valid()) continue;
        const Candidate& c = (*pools[method])[static_cast<std::size_t>(choices[method].index)];
        result.valid[method] = true;
        result.R[method] = c.R;
        result.t[method] = c.t;
        result.rmse[method] = c.rmse;
        const cv::Vec3d estimated_center = c.t + c.R * object_center;
        result.dist_error[method] = std::abs(cv::norm(estimated_center) - gt_distance);
        result.yaw_error_deg[method] = std::abs(wrap_pi(normal_azimuth(c.R) - gt_yaw)) * kDeg;
        result.rotation_error_deg[method] = rotation_angle(c.R, gt.R) * kDeg;
      }

      // 诊断：排序规则本身的影响
      {
        ++diagnostics.frames;
        double best_rotation = std::numeric_limits<double>::infinity();
        for (const auto& c : all) best_rotation = std::min(best_rotation, rotation_angle(c.R, gt.R) * kDeg);
        if (best_rotation > 5.0) ++diagnostics.best_possible_wrong5;
        if (all.size() == 3) {
          int rmse_best = -1;
          double rmse_min = std::numeric_limits<double>::infinity();
          for (std::size_t i = 0; i < all.size(); ++i)
            if (all[i].rmse < rmse_min) {
              rmse_min = all[i].rmse;
              rmse_best = static_cast<int>(i);
            }
          int prior_best = -1;
          double prior_min = std::numeric_limits<double>::infinity();
          for (std::size_t i = 0; i < all.size(); ++i) {
            const double rank = base_rank(all[i], true, options.prior, options.prior_weight);
            if (rank < prior_min) {
              prior_min = rank;
              prior_best = static_cast<int>(i);
            }
          }
          if (rmse_best != prior_best) ++diagnostics.rmse_only_differs;
          if (rmse_best >= 0 && rotation_angle(all[static_cast<std::size_t>(rmse_best)].R, gt.R) * kDeg > 5.0)
            ++diagnostics.rmse_only_wrong5;
          if (prior_best >= 0 && rotation_angle(all[static_cast<std::size_t>(prior_best)].R, gt.R) * kDeg > 5.0)
            ++diagnostics.prior_only_wrong5;
          if (iterative.valid && choices[0].valid()) {
            const Candidate& ippe_choice = ippe_usable[static_cast<std::size_t>(choices[0].index)];
            if (rotation_angle(iterative.R, gt.R) + 1e-9 < rotation_angle(ippe_choice.R, gt.R))
              ++diagnostics.iterative_closer;
            if (rotation_angle(iterative.R, gt.R) * kDeg > 5.0) ++diagnostics.iterative_wrong5;
          }
        }
        if (choices[0].valid() && choices[0].rank < kTemporalGatePx) ++diagnostics.gate_open;
        if (ippe_usable.size() == 2) {
          diagnostics.twin_rotation_sep.push_back(rotation_angle(ippe_usable[0].R, ippe_usable[1].R) * kDeg);
          diagnostics.twin_depth_sep.push_back(std::abs(ippe_usable[0].t[2] - ippe_usable[1].t[2]));
          diagnostics.twin_rmse_sep.push_back(std::abs(ippe_usable[0].rmse - ippe_usable[1].rmse));
          diagnostics.twin_mirror_dot.push_back(ippe_usable[0].normal.dot(ippe_usable[1].normal));
        }
      }

      for (int method = 0; method < kMethodCount; ++method) {
        MethodStats& s = stats[method];
        ++s.acc.frames;
        if (!result.valid[method]) {
          ++s.acc.invalid;
          continue;
        }
        s.acc.dist_error.push_back(result.dist_error[method]);
        s.acc.yaw_error.push_back(result.yaw_error_deg[method]);
        s.acc.rotation_error.push_back(result.rotation_error_deg[method]);
        s.acc.rmse.push_back(result.rmse[method]);
        if (result.rotation_error_deg[method] > 5.0) ++s.wrong5;
        if (result.rotation_error_deg[method] > 10.0) ++s.wrong10;
        int branch = 0;
        if (mirror_branch >= 0) {
          const double to_true =
              rotation_angle(result.R[method], ippe_usable[static_cast<std::size_t>(true_branch)].R);
          const double to_mirror =
              rotation_angle(result.R[method], ippe_usable[static_cast<std::size_t>(mirror_branch)].R);
          branch = to_mirror < to_true ? 1 : 0;
        }
        if (branch == 1) ++s.wrong_branch;
        if (has_previous[method]) {
          // 翻转（任务定义）：相邻两帧的板法线方位角跳变 > 5°。
          const double previous_yaw = normal_azimuth(previous_R[method]);
          const double jump_deg = std::abs(wrap_pi(normal_azimuth(result.R[method]) - previous_yaw)) * kDeg;
          if (jump_deg > 5.0) ++s.acc.flips;
          // 换支解：相邻帧选到另一支 IPPE 解（"另一支解"的严格定义）。
          if (previous_branch[method] != branch) ++s.branch_flips;
          // 整姿态旋转跳变 > 5°（含纯倾角抖动，比 yaw 跳变更宽）。
          if (rotation_angle(previous_R[method], result.R[method]) * kDeg > 5.0) ++s.switches;
          ++s.acc.pairs;
        }
        previous_branch[method] = branch;
        previous_R[method] = result.R[method];
        previous_t[method] = result.t[method];
        has_previous[method] = true;
      }
    }
  }
}

void print_row(const std::string& geometry, const Condition& condition, const std::string& method,
               const MethodStats& s) {
  const Accumulator& a = s.acc;
  const long long evaluated = a.frames - a.invalid;
  const auto pct = [](long long count, long long total) {
    return total > 0 ? 100.0 * static_cast<double>(count) / static_cast<double>(total) : 0.0;
  };
  std::printf(
      "%s,%.3f,%.1f,%.2f,%s,%lld,%lld,%lld,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.4f\n",
      geometry.c_str(), condition.distance, condition.yaw_deg, condition.lateral, method.c_str(),
      a.frames, evaluated, a.invalid, percentile(a.dist_error, 0.5), percentile(a.dist_error, 0.9),
      percentile(a.yaw_error, 0.5), percentile(a.yaw_error, 0.9),
      percentile(a.rotation_error, 0.5), percentile(a.rotation_error, 0.9),
      pct(a.flips, a.pairs), pct(s.branch_flips, a.pairs), pct(s.switches, a.pairs),
      pct(s.wrong_branch, evaluated), pct(s.wrong5, evaluated), pct(s.wrong10, evaluated),
      percentile(a.rmse, 0.5));
}

void print_diagnostics(const std::string& geometry, const Condition& condition,
                       const Diagnostics& d) {
  const double frames = d.frames > 0 ? 100.0 / static_cast<double>(d.frames) : 0.0;
  std::printf("%s,%.3f,%.1f,%.2f,%lld,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.3f,%.4f,%.4f,%.3f\n",
              geometry.c_str(), condition.distance, condition.yaw_deg, condition.lateral, d.frames,
              frames * static_cast<double>(d.gate_open),
              frames * static_cast<double>(d.rmse_only_differs),
              frames * static_cast<double>(d.rmse_only_wrong5),
              frames * static_cast<double>(d.prior_only_wrong5),
              frames * static_cast<double>(d.iterative_closer),
              frames * static_cast<double>(d.iterative_wrong5),
              frames * static_cast<double>(d.best_possible_wrong5),
              percentile(d.twin_rotation_sep, 0.5), percentile(d.twin_depth_sep, 0.5),
              percentile(d.twin_rmse_sep, 0.5), percentile(d.twin_mirror_dot, 0.5));
}

void run_geometry(const ObjectModel& model, const Camera& camera, const Options& options) {
  const double distances[] = {3.0, 4.5, 6.0};
  const double yaws[] = {-70.0, -55.0, -30.0, 0.0, 30.0, 55.0, 70.0};
  const double lateral = 0.2;

  struct Cell {
    Condition condition;
    MethodStats stats[kMethodCount];
    Diagnostics diagnostics;
  };
  std::vector<Cell> cells;
  for (double distance : distances) {
    for (double yaw : yaws) {
      for (double side : {-lateral, lateral}) {
        Cell cell;
        cell.condition = Condition{distance, yaw, side};
        run_condition(model, camera, cell.condition, options, cell.stats, cell.diagnostics);
        cells.push_back(cell);
      }
    }
  }

  std::printf("# GEOMETRY %s points=%zu\n", model.name.c_str(), model.points.size());
  std::printf(
      "# COLUMNS geometry,distance_m,yaw_deg,method,frames,evaluated,invalid,dist_p50_m,dist_p90_m,"
      "yaw_p50_deg,yaw_p90_deg,rot_p50_deg,rot_p90_deg,yawjump_pct,branchflip_pct,switch_pct,"
      "wrongbranch_pct,wrong5_pct,wrong10_pct,rmse_p50_px\n");
  std::printf("# SECTION per_condition\n");
  for (const auto& cell : cells)
    for (int method = 0; method < kMethodCount; ++method)
      print_row(model.name, cell.condition, kMethodNames[method], cell.stats[method]);

  std::printf("# SECTION aggregate_abs_yaw\n");
  std::printf(
      "# COLUMNS geometry,distance_m,abs_yaw_deg,method,frames,evaluated,invalid,dist_p50_m,"
      "dist_p90_m,yaw_p50_deg,yaw_p90_deg,rot_p50_deg,rot_p90_deg,yawjump_pct,branchflip_pct,"
      "switch_pct,wrongbranch_pct,wrong5_pct,wrong10_pct,rmse_p50_px\n");
  for (double distance : distances) {
    for (double abs_yaw : {0.0, 30.0, 55.0, 70.0}) {
      MethodStats merged[kMethodCount];
      for (const auto& cell : cells) {
        if (cell.condition.distance != distance) continue;
        if (std::abs(cell.condition.yaw_deg) != abs_yaw) continue;
        for (int method = 0; method < kMethodCount; ++method) merged[method].add(cell.stats[method]);
      }
      Condition condition{distance, abs_yaw, 0.0};
      for (int method = 0; method < kMethodCount; ++method) {
        MethodStats s = merged[method];
        const Accumulator& a = s.acc;
        const long long evaluated = a.frames - a.invalid;
        const auto pct = [](long long count, long long total) {
          return total > 0 ? 100.0 * static_cast<double>(count) / static_cast<double>(total) : 0.0;
        };
        std::printf(
            "%s,%.3f,%.1f,%s,%lld,%lld,%lld,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.2f,%.2f,%.2f,%.2f,%.2f,"
            "%.2f,%.4f\n",
            model.name.c_str(), distance, abs_yaw, kMethodNames[method], a.frames, evaluated, a.invalid,
            percentile(a.dist_error, 0.5), percentile(a.dist_error, 0.9),
            percentile(a.yaw_error, 0.5), percentile(a.yaw_error, 0.9),
            percentile(a.rotation_error, 0.5), percentile(a.rotation_error, 0.9),
            pct(a.flips, a.pairs), pct(s.branch_flips, a.pairs), pct(s.switches, a.pairs),
            pct(s.wrong_branch, evaluated), pct(s.wrong5, evaluated), pct(s.wrong10, evaluated),
            percentile(a.rmse, 0.5));
      }
      (void)condition;
    }
  }

  std::printf("# SECTION diagnostics\n");
  std::printf(
      "# COLUMNS geometry,distance_m,yaw_deg,lateral_m,frames,gate_open_pct,rmse_only_differs_pct,"
      "rmse_only_wrong5_pct,prior_only_wrong5_pct,iterative_closer_pct,iterative_wrong5_pct,"
      "best_possible_wrong5_pct,twin_rot_p50_deg,twin_depth_p50_m,twin_rmse_p50_px,"
      "twin_mirror_dot_p50\n");
  for (const auto& cell : cells) print_diagnostics(model.name, cell.condition, cell.diagnostics);
  std::printf("# END GEOMETRY %s\n", model.name.c_str());
}

void usage() {
  std::printf(
      "usage: pose_compare [--trials N] [--frames F] [--seed S] "
      "[--geometry lightbar|plate|both] [--margin PX] [--consistency-deg DEG] "
      "[--prior stable|camera] [--prior-weight W]\n");
}

}  // namespace

int main(int argc, char** argv) {
  Options options;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    const auto next = [&](double& out) {
      if (i + 1 >= argc) {
        usage();
        std::exit(2);
      }
      out = std::atof(argv[++i]);
    };
    if (arg == "--trials") {
      if (i + 1 >= argc) return 2;
      options.trials = std::atoi(argv[++i]);
    } else if (arg == "--frames") {
      if (i + 1 >= argc) return 2;
      options.frames = std::atoi(argv[++i]);
    } else if (arg == "--seed") {
      if (i + 1 >= argc) return 2;
      options.seed = static_cast<unsigned long>(std::strtoul(argv[++i], nullptr, 10));
    } else if (arg == "--geometry") {
      if (i + 1 >= argc) return 2;
      options.geometry = argv[++i];
    } else if (arg == "--margin") {
      double value = 0.0;
      next(value);
      options.margin_px = value;
    } else if (arg == "--consistency-deg") {
      double value = 0.0;
      next(value);
      options.consistency_deg = value;
    } else if (arg == "--prior-weight") {
      double value = 0.0;
      next(value);
      options.prior_weight = value;
    } else if (arg == "--prior") {
      if (i + 1 >= argc) return 2;
      const std::string value = argv[++i];
      if (value == "stable") options.prior = PriorFrame::Stable;
      else if (value == "camera") options.prior = PriorFrame::Camera;
      else {
        std::fprintf(stderr, "--prior must be stable or camera\n");
        return 2;
      }
    } else if (arg == "--help" || arg == "-h") {
      usage();
      return 0;
    } else {
      std::fprintf(stderr, "unknown argument: %s\n", arg.c_str());
      usage();
      return 2;
    }
  }
  if (options.trials <= 0 || options.frames <= 0) {
    std::fprintf(stderr, "--trials/--frames must be positive\n");
    return 2;
  }
  const Camera camera;
  if (options.geometry == "lightbar" || options.geometry == "both")
    run_geometry(make_lightbar_model(), camera, options);
  if (options.geometry == "plate" || options.geometry == "both")
    run_geometry(make_plate_model(), camera, options);
  return 0;
}
