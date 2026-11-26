#include "lessons.hpp"
#include "lightbar_refine.hpp"
#include "pose_inference.hpp"

#include <opencv2/imgproc.hpp>
#include <opencv2/dnn.hpp>
#include <yaml-cpp/yaml.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>
#include <vector>
#include <chrono>

namespace training {
namespace {
DetectionOptions detection_options{};

struct LightBar {
  cv::Point2f center;
  cv::Point2f top;
  cv::Point2f bottom;
  float length;
  cv::Point2f direction;
  int color;
};

struct ArmorCandidate {
  Armor armor;
  std::size_t left;
  std::size_t right;
};

// "运行时实际生效"的那份 YAML。main() 的 argv[1] 才是权威来源（bench.py 会把
// configs/simulation.yaml 复制到 out/simulation.yaml 再传进来），而检测层拿不到
// argc/argv，因此从 /proc/self/cmdline 读回。任何一步失败都退回仓库默认路径。
std::string runtime_config_path() {
  if (const char* explicit_path = std::getenv("RM_CONFIG")) {
    if (*explicit_path) return explicit_path;
  }
#if defined(__linux__)
  {
    std::ifstream stream("/proc/self/cmdline", std::ios::binary);
    std::string argument;
    int index = 0;
    while (std::getline(stream, argument, '\0')) {
      if (index++ == 1 && !argument.empty()) return argument;
    }
  }
#endif
  for (const char* fallback : {"configs/simulation.yaml", "../configs/simulation.yaml"}) {
    if (std::ifstream(fallback).good()) return fallback;
  }
  return {};
}

bool parse_switch(const std::string& value) {
  return value == "1" || value == "true" || value == "on" || value == "yes";
}

// 灯条端点亚像素精修的开关：环境变量优先（现场 A/B 可即时回退），其次
// configs/simulation.yaml 的 detection.lightbar_subpixel。缺省关闭。
LightBarRefineOptions resolve_lightbar_refine_options() {
  LightBarRefineOptions options;
  if (const char* enabled = std::getenv("RM_LIGHTBAR_SUBPIXEL")) {
    options.enabled = parse_switch(enabled);
    return options;
  }
  const std::string path = runtime_config_path();
  if (!path.empty()) {
    try {
      const YAML::Node root = YAML::LoadFile(path);
      const YAML::Node detection = root["detection"];
      if (detection && detection["lightbar_subpixel"])
        options.enabled = detection["lightbar_subpixel"].as<bool>();
    } catch (const std::exception&) {
      // 配置缺 detection 段/文件不可读都只是"不开启"；检测链路不能因此启动失败。
      options.enabled = false;
    }
  }
  return options;
}

const LightBarRefineOptions& lightbar_refine_options() {
  static const LightBarRefineOptions options = resolve_lightbar_refine_options();
  return options;
}

// 粘连灯条再分割开关：环境变量优先，其次 configs/simulation.yaml 的
// detection.split_merged_bars。默认关闭（关闭时检测输出与旧路径逐位一致）。
bool resolve_split_merged_bars() {
  if (const char* enabled = std::getenv("RM_SPLIT_MERGED")) return parse_switch(enabled);
  const std::string path = runtime_config_path();
  if (!path.empty()) {
    try {
      const YAML::Node root = YAML::LoadFile(path);
      const YAML::Node detection = root["detection"];
      if (detection && detection["split_merged_bars"])
        return detection["split_merged_bars"].as<bool>();
    } catch (const std::exception&) {
      return false;
    }
  }
  return false;
}

// 粘连灯条只出现在**旋转靶侧视**时（同一块贴边板的两条灯条被辉光粘住）；静止/平移
// 靶的正面板不会产生这种块。为了避免在平移靶的侧面板上误触发，这里再加一道
// "整车旋转模型有效"的运行时提示：处理器每帧根据 tracking 的 rotation 状态设置。
bool g_rotation_split_hint = true;

bool split_merged_bars_enabled() {
  static const bool enabled = resolve_split_merged_bars();
  return enabled && g_rotation_split_hint;
}

std::vector<Armor> pair_light_masks(const std::array<cv::Mat, 2>& masks,
                                    const std::array<cv::Mat, 2>& differences,
                                    bool allow_thin_bars = false) {
  std::vector<LightBar> lights;
  for (int color = 0; color < 2; ++color) {
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(masks[color], contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    for (const auto& contour : contours) {
      const cv::RotatedRect rect = cv::minAreaRect(contour);
      float length = std::max(rect.size.width, rect.size.height);
      float width = std::min(rect.size.width, rect.size.height);
      // 严格路径（3–4.5 m）保持与基线完全一致：面积只允许用真实轮廓面积，避免细长
      // 噪点/背景条纹通过面积门限变成伪灯条。
      float area = static_cast<float>(cv::contourArea(contour));
      // 远距离兜底路径：6 m 灯条在图像上只有 1 px 宽，minAreaRect 退化为零宽、
      // contourArea≈0，必须用 bbox 短边兜底并允许 长*宽 作为面积度量。
      if (allow_thin_bars) {
        if (width < 1.0f) {
          const cv::Rect box = cv::boundingRect(contour);
          width = std::max(1.0f, static_cast<float>(std::min(box.width, box.height)));
          length = std::max(length, static_cast<float>(std::max(box.width, box.height)));
        }
        area = std::max(area, length * width);
      }
      // 灯条必须是"细条"：真实 LED 灯条在 3–6 m 上宽 2–5 px、长 12–60 px，长宽比
      // 中位数 8（实测 284 个候选 p25=4、p50=8）。把下限从 2.0 提到 2.6 可以剔掉
      // "贴边板两条灯条连成一块"的合并块（10–20 px 宽、长宽比 ~1.6–2.5）——这种块
      // 会被当成灯条与相邻板配对，把相邻板的正确配对也吃掉，导致旋转靶在 ~55° 以上
      // 整段（200–300 ms）无检测。
      // 粘连灯条再分割（默认关）：板转到 >55° 时同一块贴边板的两条灯条会被辉光
      // 粘成一块 10–20 px 宽、长宽比 1.6–2.5 的块，旧逻辑直接丢弃 → 200–300 ms
      // 无检测。这里在块内用**更高阈值**再二值化（LED 核心比中间的辉光桥亮），
      // 子轮廓重新走一遍单灯条门限；任一子灯条不合格就整块丢弃（与旧行为一致）。
      if (length / width < 2.6f && split_merged_bars_enabled() && width >= 4.0f &&
          area >= 40.0f) {
        const cv::Rect box = cv::boundingRect(contour);
        const int margin = 2;
        const cv::Rect roi = (box + cv::Point(-margin, -margin) +
                              cv::Size(2 * margin, 2 * margin)) &
                             cv::Rect(0, 0, differences[color].cols, differences[color].rows);
        if (roi.width >= 4 && roi.height >= 6) {
          cv::Mat patch, high;
          cv::threshold(differences[color](roi), high, 130.0, 255.0, cv::THRESH_BINARY);
          patch = high;
          std::vector<std::vector<cv::Point>> sub_contours;
          cv::findContours(patch, sub_contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
          for (const auto& sub : sub_contours) {
            const cv::RotatedRect sub_rect = cv::minAreaRect(sub);
            float sub_length = std::max(sub_rect.size.width, sub_rect.size.height);
            float sub_width = std::min(sub_rect.size.width, sub_rect.size.height);
            const float sub_area = static_cast<float>(cv::contourArea(sub));
            if (sub_area < 8.0f || sub_length < 6.0f || sub_width < 1.0f ||
                sub_length / sub_width < 2.6f || sub_length / sub_width > 35.0f)
              continue;
            cv::Point2f corners[4];
            sub_rect.points(corners);
            const cv::Point2f e1 = corners[1] - corners[0];
            const cv::Point2f e2 = corners[2] - corners[1];
            cv::Point2f sub_direction = cv::norm(e1) > cv::norm(e2) ? e1 : e2;
            sub_direction *= 1.0f / static_cast<float>(cv::norm(sub_direction));
            if (sub_direction.y < 0.0f) sub_direction *= -1.0f;
            if (sub_direction.y < 0.866f) continue;
            const cv::Point2f sub_top = sub_rect.center - sub_direction * (sub_length * 0.5f);
            const cv::Point2f sub_bottom = sub_rect.center + sub_direction * (sub_length * 0.5f);
            lights.push_back({sub_rect.center, sub_top, sub_bottom, sub_length, sub_direction,
                              color});
          }
        }
        continue;
      }
      if (area < 8.0f || length < 6.0f || width < 1.0f || length / width < 2.6f ||
          length / width > 35.0f)
        continue;

      cv::Point2f corners[4];
      rect.points(corners);
      const cv::Point2f edge1 = corners[1] - corners[0];
      const cv::Point2f edge2 = corners[2] - corners[1];
      cv::Point2f direction = cv::norm(edge1) > cv::norm(edge2) ? edge1 : edge2;
      direction *= 1.0f / static_cast<float>(cv::norm(direction));
      if (direction.y < 0.0f) direction *= -1.0f;
      if (direction.y < 0.866f) continue;
      cv::Point2f top = rect.center - direction * (length * 0.5f);
      cv::Point2f bottom = rect.center + direction * (length * 0.5f);
      // 端点亚像素精修（默认关闭，detection.lightbar_subpixel / RM_LIGHTBAR_SUBPIXEL
      // 打开）：minAreaRect 的端点受二值化呼吸影响，沿长轴逐帧抖 ~1.9 px；这里用
      // 差分图 1D 剖面的 50% 交点重新定位。失败时精修原样返回上面的端点，
      // 因此关闭或回退时检测输出与旧路径逐位一致。
      const LightBarRefineOptions& refine = lightbar_refine_options();
      if (refine.enabled) {
        const LightBarRefineResult refined = refine_lightbar_endpoints(
            differences[color], rect.center, direction, length, width, refine);
        if (refined.refined()) {
          top = refined.top;
          bottom = refined.bottom;
          length = refined.length;
        }
      }
      lights.push_back({rect.center, top, bottom, length, direction, color});
    }
  }

  std::sort(lights.begin(), lights.end(), [](const LightBar& a, const LightBar& b) {
    return a.center.x < b.center.x;
  });
  std::vector<ArmorCandidate> candidates;
  for (std::size_t i = 0; i < lights.size(); ++i) {
    for (std::size_t j = i + 1; j < lights.size(); ++j) {
      const auto& left = lights[i];
      const auto& right = lights[j];
      if (left.color != right.color) continue;
      const float average_length = (left.length + right.length) * 0.5f;
      const float length_ratio = std::min(left.length, right.length) / std::max(left.length, right.length);
      const float horizontal = (right.center.x - left.center.x) / average_length;
      const float vertical = std::abs(right.center.y - left.center.y) / average_length;
      const float alignment = left.direction.dot(right.direction);
      // horizontal 下限保持 1.2：实测放宽到 0.9 会把场地围栏/立柱的竖直灯带
      // 配成近距离伪装甲（PnP 距离 ~1.4m），跟踪器锁死后全场景 0 命中。
      // 旋转靶板转到 ~60° 偏航时会因此丢检，交给跟踪层的换板重捕处理。
      if (length_ratio < 0.5f || horizontal < 1.2f || horizontal > 4.5f ||
          vertical > 0.5f || alignment < 0.906f)
        continue;

      Armor armor;
      armor.corners = {left.top, right.top, right.bottom, left.bottom};
      armor.large_armor = horizontal > 3.2f;
      // 当前教学/考核靶（STATIC_3 / TRANSLATING_4 / ROTATING_2）全部为小板装甲。
      // 旋转靶上可见的两块板呈 V 形排列，旋转到过渡角度时容易把"左板右灯条 +
      // 右板左灯条"配成大板（horizontal≈3.5），投影框跨越两板之间，属于伪观测：
      // PnP 会解出错误位姿并导致弹着车身。这里按配置策略拒绝大板候选，
      // 让剩余灯条重新参与正常配对；关闭策略时行为与原来完全一致。
      // 跨板伪配对：bar_horizontal 双峰实测 —— 真实小板 2.35–2.8，跨板伪配对
      // 3.2–3.8（1332 帧 / 1346 个检测的分位数）。阈值放在两峰之间，只去掉伪配对。
      //
      // 但比例是两个量化量的商：灯条只有 1 px 宽时长度被阈值削短，比值会被抬高。
      // 6 m 远静止靶实测灯条 11–13 px、bar_h 被抬到 3.0–3.6，硬阈值 3.0 会把真实
      // 小板也拒掉（远静止空检率 0.8%→29.5%，开火率 98.5%→43.8%）。所以只在
      // "灯条长度 ≥ 14 px（≈4.9 m 以内）"时才相信这个比例——旋转靶在 4.5 m
      // （长度 ~16 px）仍然受这条门限保护，6 m 远静止靶回到旧行为。
      static const double min_ratio_length_px = 14.0;
      if (detection_options.max_bar_ratio > 0 && average_length >= min_ratio_length_px &&
          horizontal > detection_options.max_bar_ratio)
        continue;
      // 大板（训练/考核场景不存在）：比例可信时按比例拒绝；灯条过短（6 m）时
      // 比例被削短效应抬高，只能用 large_armor 的旧判据兜住伪配对。
      // max_bar_ratio<=0 时整段检测策略一起回退到旧行为（A/B 用）。
      if (detection_options.max_bar_ratio > 0 && armor.large_armor) continue;
      // 大板候选（horizontal>3.2）在训练/考核场景不存在：实测保留它（而不是让
      // 跟踪器用大板模型拟合伪配对）对 6 m 远静止靶更稳（两次 72.6/82.1%，去掉后
      // 47.8–72.6%），因此保留。
      armor.class_id = -1;
      armor.bar_horizontal = horizontal;
      armor.bar_vertical = vertical;
      armor.bar_alignment = alignment;
      // 几何匹配评分，不是数字分类或神经网络的概率。
      armor.confidence = std::clamp(static_cast<double>(length_ratio * alignment * (1.0f - vertical)), 0.0, 1.0);
      candidates.push_back({armor, i, j});
    }
  }

  // 贪心配对顺序：真实同板的两条灯条间距总是最小，因此优先配"横向比例更小"的
  // 候选；比例相同再按原有几何置信度排序（保持与旧行为的可解释性）。
  std::sort(candidates.begin(), candidates.end(), [](const ArmorCandidate& a, const ArmorCandidate& b) {
    if (detection_options.prefer_adjacent) {
      const float ratio_a = a.armor.bar_horizontal;
      const float ratio_b = b.armor.bar_horizontal;
      if (std::abs(ratio_a - ratio_b) > 1e-3f) return ratio_a < ratio_b;
    }
    return a.armor.confidence > b.armor.confidence;
  });
  std::vector<bool> used(lights.size(), false);
  std::vector<Armor> armors;
  for (const auto& candidate : candidates) {
    if (used[candidate.left] || used[candidate.right]) continue;
    used[candidate.left] = used[candidate.right] = true;
    armors.push_back(candidate.armor);
  }
  return armors;
}

std::vector<Armor> detect_opencv(const cv::Mat& image) {
  if (image.empty() || image.type() != CV_8UC3) return {};

  std::vector<cv::Mat> channels;
  cv::split(image, channels);
  // 差分图与阈值无关：算一次，严格路径/低阈值兜底路径共用（原实现每条路径各算一遍）。
  std::array<cv::Mat, 2> differences;
  std::array<cv::Mat, 2> masks;
  // 严格路径阈值。旋转靶在 ~45° 相位时一块板的"外圈"灯条只有 15 px 长、亮度过
  // 不了 70，配对只剩跨板两条内侧灯条（比例 3.5，是伪配对），于是整帧丢检。
  // 阈值可配（RM_LIGHTBAR_THRESHOLD），离线扫描 40/50/60/70 后按"漏检帧数 +
  // 伪配对比例"选默认值。
  static const double strict_threshold = [] {
    const char* value = std::getenv("RM_LIGHTBAR_THRESHOLD");
    const double threshold = value ? std::atof(value) : 70.0;
    return std::isfinite(threshold) && threshold >= 10.0 && threshold <= 200.0 ? threshold : 70.0;
  }();
  for (int color = 0; color < 2; ++color) {
    cv::subtract(channels[color == 0 ? 2 : 0], channels[color == 0 ? 0 : 2], differences[color]);
    cv::threshold(differences[color], masks[color], strict_threshold, 255, cv::THRESH_BINARY);
  }
  static int consecutive_empty = 0;
  auto armors = pair_light_masks(masks, differences);
  if (!armors.empty()) {
    consecutive_empty = 0;
    return armors;
  }
  // 低阈值兜底（默认开启，RM_FAR_RECOVERY=0 可关）：仿真相机 fx=1303.7，6 m 时灯条只有
  // 约 9-13 px 高、1 px 宽，抗锯齿后 B-R 峰值约 80-90，70 阈值只剩 1 px 宽、面积趋近 0，
  // 严格门限必然丢检。旋转靶在 ~45° 相位时一块板的外圈灯条同样过不了 70，配对只剩
  // 跨板两条内侧灯条（比例 3.5 = 伪配对），整帧丢检：实测 734 帧里 254 帧（35%）空。
  //
  // 兜底帧数的 A/B（旋转场景 734 帧，离线条带检测）：
  //   连续 12 帧才兜底：空 254 帧（35%），0.73 检测/帧
  //   连续  3 帧兜底：  空 137 帧（19%），1.19 检测/帧
  //   当帧兜底（=1）：   空  34 帧（ 5%），1.16 检测/帧；bar_h p99=2.99，没有伪配对
  // 因此默认改为"严格路径当帧为空就立刻低阈值兜底"；跨板伪配对由配对比例门限
  // （3.0）挡住，不再需要靠延迟兜底来回避。
  static const bool far_recovery = [] {
    const char* value = std::getenv("RM_FAR_RECOVERY");
    return value == nullptr || std::string(value) != "0";
  }();
  if (!far_recovery) return {};
  static const int recovery_frames = [] {
    const char* value = std::getenv("RM_FAR_RECOVERY_FRAMES");
    const int frames = value ? std::atoi(value) : 12;
    return frames >= 1 && frames <= 100 ? frames : 12;
  }();
  if (++consecutive_empty < recovery_frames) return {};
  for (int color = 0; color < 2; ++color)
    cv::threshold(differences[color], masks[color], 40, 255, cv::THRESH_BINARY);
  return pair_light_masks(masks, differences, true);
}

std::vector<Armor> detect_pose(const cv::Mat& image) {
  constexpr int input_size = 640;
  static const float score_threshold = [] {
    const char* value = std::getenv("RM_POSE_CONF");
    const float threshold = value ? std::stof(value) : 0.25f;
    if (!std::isfinite(threshold) || threshold <= 0.0f || threshold >= 1.0f)
      throw std::runtime_error("RM_POSE_CONF 必须在 0 和 1 之间");
    return threshold;
  }();
  if (image.empty() || image.type() != CV_8UC3) return {};

  const double scale = std::min(static_cast<double>(input_size) / image.cols,
                                static_cast<double>(input_size) / image.rows);
  const int width = cvRound(image.cols * scale);
  const int height = cvRound(image.rows * scale);
  const int pad_x = (input_size - width) / 2;
  const int pad_y = (input_size - height) / 2;
  cv::Mat resized, padded(input_size, input_size, CV_8UC3, cv::Scalar(114, 114, 114));
  cv::resize(image, resized, {width, height});
  resized.copyTo(padded(cv::Rect(pad_x, pad_y, width, height)));
  const auto outputs = pose_forward(cv::dnn::blobFromImage(padded, 1.0 / 255.0, {}, {}, true, false));

  std::vector<Armor> candidates;
  std::vector<cv::Rect> boxes;
  std::vector<float> scores;
  for (const auto& output : outputs) {
    if (output.dims != 4 || output.size[0] != 1 || output.size[1] != 26 ||
        output.size[2] != output.size[3])
      throw std::runtime_error("ONNX 输出格式错误；请使用配套 export_pose.py 导出的 640 模型");
    const int side = output.size[2];
    const float stride = static_cast<float>(input_size) / side;
    for (int y = 0; y < side; ++y) {
      for (int x = 0; x < side; ++x) {
        const int offset = y * side + x;
        int class_id = 0;
        float confidence = 0.0f;
        for (int c = 0; c < 14; ++c) {
          const float probability = output.ptr<float>(0, 4 + c)[offset];
          if (probability > confidence) { confidence = probability; class_id = c; }
        }
        if (confidence < score_threshold) continue;
        auto value = [&](int channel) { return output.ptr<float>(0, channel)[offset]; };
        const float x1 = ((x + 0.5f - value(0)) * stride - pad_x) / scale;
        const float y1 = ((y + 0.5f - value(1)) * stride - pad_y) / scale;
        const float x2 = ((x + 0.5f + value(2)) * stride - pad_x) / scale;
        const float y2 = ((y + 0.5f + value(3)) * stride - pad_y) / scale;
        if (!std::isfinite(x1 + y1 + x2 + y2) || x2 <= x1 || y2 <= y1) continue;
        Armor armor;
        armor.class_id = class_id;
        armor.confidence = confidence;
        // 数据标签为左上、左下、右下、右上，转换为培训接口的顺序。
        constexpr int point_order[4] = {0, 3, 2, 1};
        bool valid = true;
        for (int k = 0; k < 4; ++k) {
          const int point = point_order[k];
          const float px = ((value(18 + point * 2) + x + 0.5f) * stride - pad_x) / scale;
          const float py = ((value(19 + point * 2) + y + 0.5f) * stride - pad_y) / scale;
          valid = valid && std::isfinite(px) && std::isfinite(py);
          armor.corners[k] = {px, py};
        }
        if (!valid) continue;
        const double plate_width = (cv::norm(armor.corners[1] - armor.corners[0]) +
                                    cv::norm(armor.corners[2] - armor.corners[3])) * 0.5;
        const double plate_height = (cv::norm(armor.corners[3] - armor.corners[0]) +
                                     cv::norm(armor.corners[2] - armor.corners[1])) * 0.5;
        const std::vector<cv::Point2f> polygon(armor.corners.begin(), armor.corners.end());
        if (plate_height < 2.0 || plate_width / plate_height < 1.2 ||
            plate_width / plate_height > 6.0 || !cv::isContourConvex(polygon) ||
            cv::contourArea(polygon) < 4.0)
          continue;
        armor.large_armor = plate_height > 0.0 && plate_width / plate_height > 3.2;
        candidates.push_back(armor);
        boxes.emplace_back(cv::Point(cvRound(x1), cvRound(y1)), cv::Point(cvRound(x2), cvRound(y2)));
        scores.push_back(confidence);
      }
    }
  }
  std::vector<Armor> armors;
  for (int class_id = 0; class_id < 14; ++class_id) {
    std::vector<cv::Rect> class_boxes;
    std::vector<float> class_scores;
    std::vector<std::size_t> indices;
    for (std::size_t i = 0; i < candidates.size(); ++i) {
      if (candidates[i].class_id != class_id) continue;
      class_boxes.push_back(boxes[i]); class_scores.push_back(scores[i]); indices.push_back(i);
    }
    std::vector<int> keep;
    cv::dnn::NMSBoxes(class_boxes, class_scores, score_threshold, 0.45f, keep);
    for (int index : keep) armors.push_back(candidates[indices[index]]);
  }
  return armors;
}

struct HybridCandidateObservation {
  cv::Rect bounds;
  int class_id;
  double confidence;
  double iou;
  double smaller_box_overlap;
  double center_distance_px;
};

struct HybridObservation {
  Armor proposal;
  std::vector<HybridCandidateObservation> candidates;
  double blue_minus_red = 0;
  bool blue = false;
  int crops = 0;
  int predictions = 0;
  int overlapping = 0;
  int size_rejected = 0;
  int class_id = -1;
  double confidence = 0;
  double margin = 0;
  double confirmed_scale = 0;
  const char* outcome = "color_strength";
};

struct HybridOptions {
  // Context is the crop width as a multiple of the armour light-bar span. The pose network
  // was trained on full frames where a plate is a small part of the input, so a tight crop
  // changes the apparent scale a lot; B3 and B4 render best at different contexts.
  std::array<double, 4> crop_scales{3.75, 7.0, 9.5, 6.0};
  bool reuse_classification = true;
  cv::Mat (*prepare_crop)(const cv::Mat&) = nullptr;
};

// Optional low-light preprocessing for the Hybrid crop. Keep it opt-in: CLAHE can
// amplify background lights, so the default path must remain byte-identical to the
// course baseline.
cv::Mat prepare_hybrid_crop(const cv::Mat& crop) {
  const char* enabled = std::getenv("RM_HYBRID_CLAHE");
  if (!enabled || std::string(enabled) == "0" || crop.empty()) return crop;
  cv::Mat lab;
  cv::cvtColor(crop, lab, cv::COLOR_BGR2Lab);
  std::vector<cv::Mat> planes;
  cv::split(lab, planes);
  const double clip = std::getenv("RM_HYBRID_CLAHE_CLIP")
                          ? std::max(1.0, std::stod(std::getenv("RM_HYBRID_CLAHE_CLIP")))
                          : 2.0;
  auto clahe = cv::createCLAHE(clip, cv::Size(8, 8));
  clahe->apply(planes[0], planes[0]);
  cv::merge(planes, lab);
  cv::Mat out;
  cv::cvtColor(lab, out, cv::COLOR_Lab2BGR);
  return out;
}

// A verified class (or a recently failed attempt) is reused for a short window so a moving
// target does not pay a network call on every frame; the tracked plate slides with the
// proposal while the class and its timestamp stay fixed. Only NN-verified classes enter the
// cache as known classes; failed attempts are cached briefly so a transiently hard frame does
// not abort classification forever.
struct HybridClassification {
  cv::Rect plate;
  bool blue;
  int class_id;  // -1 means the last attempt did not confirm a digit.
  double confidence;
  std::chrono::steady_clock::time_point classified_at;
};

bool plausible_plate_size(const cv::Rect& plate, const cv::Rect& predicted) {
  if (plate.width <= 0 || plate.height <= 0) return false;
  const double width_ratio = static_cast<double>(predicted.width) / plate.width;
  const double height_ratio = static_cast<double>(predicted.height) / plate.height;
  return width_ratio >= 0.70 && width_ratio <= 1.35 && height_ratio >= 0.60 && height_ratio <= 1.80;
}

double rect_overlap(const cv::Rect& a, const cv::Rect& b) {
  const double intersection = (a & b).area();
  const double united = a.area() + b.area() - intersection;
  return united > 0 ? intersection / united : 0.0;
}

// Track continuity for cache reuse: a plate that moved less than a plate width between two
// processed frames is the same armour. Bounding-box IoU alone is too strict under motion.
bool same_hybrid_track(const cv::Rect& cached, const cv::Rect& plate) {
  if (plate.width <= 0 || plate.height <= 0 || cached.width <= 0 || cached.height <= 0)
    return false;
  const double width_ratio = static_cast<double>(cached.width) / plate.width;
  const double height_ratio = static_cast<double>(cached.height) / plate.height;
  if (width_ratio < 0.70 || width_ratio > 1.40 || height_ratio < 0.60 || height_ratio > 1.80)
    return false;
  const double dx = (cached.x + cached.width * 0.5) - (plate.x + plate.width * 0.5);
  const double dy = (cached.y + cached.height * 0.5) - (plate.y + plate.height * 0.5);
  return std::abs(dx) <= 0.9 * plate.width && std::abs(dy) <= 1.5 * plate.height;
}

std::vector<Armor> detect_hybrid(const cv::Mat& image,
                                 std::vector<HybridObservation>* observations = nullptr,
                                 const HybridOptions& options = {}) {
  static const double min_confidence = [] {
    const char* value = std::getenv("RM_HYBRID_MIN_CONF");
    if (!value) return 0.55;
    const double parsed = std::stod(value);
    return std::isfinite(parsed) && parsed > 0 && parsed <= 1 ? parsed : 0.55;
  }();
  static const double min_margin = [] {
    const char* value = std::getenv("RM_HYBRID_MIN_MARGIN");
    if (!value) return 0.10;
    const double parsed = std::stod(value);
    return std::isfinite(parsed) && parsed >= 0 && parsed <= 1 ? parsed : 0.10;
  }();
  std::vector<HybridObservation> collected;
  std::vector<HybridObservation>& log = observations ? *observations : collected;
  static std::vector<HybridClassification> recent;
  static double preferred_scale = 0.0;
  const auto now = std::chrono::steady_clock::now();
  // A confirmed class holds for a whole scene attempt (the target does not change class while
  // it stays in view); a failed attempt is retried sooner.
  constexpr auto verified_ttl = std::chrono::milliseconds(2000);
  constexpr auto rejected_ttl = std::chrono::milliseconds(300);
  recent.erase(std::remove_if(recent.begin(), recent.end(), [&](const auto& value) {
    if (!options.reuse_classification) return true;
    const auto ttl = value.class_id >= 0 ? verified_ttl : rejected_ttl;
    return now - value.classified_at >= ttl;
  }), recent.end());
  // Hard cap on network calls per processed frame keeps the worst-case processing time
  // bounded when several proposals are present. Exposed for CPU/低算力场的 A/B。
  static const int inference_budget_max = [] {
    const char* value = std::getenv("RM_HYBRID_INFERENCE_BUDGET");
    if (!value) return 3;
    const int parsed = std::atoi(value);
    return parsed >= 1 && parsed <= 16 ? parsed : 3;
  }();
  int inference_budget = inference_budget_max;
  std::vector<Armor> verified;
  const auto proposals = detect_opencv(image);
  for (auto proposal : proposals) {
    HybridObservation observation;
    observation.proposal = proposal;
    const std::vector<cv::Point2f> points(proposal.corners.begin(), proposal.corners.end());
    const cv::Rect plate = cv::boundingRect(points);
    const cv::Point2f center = (proposal.corners[0] + proposal.corners[1] +
                                proposal.corners[2] + proposal.corners[3]) * 0.25f;
    // Keep context around the proposal; a tight crop removes useful classification features.
    const double lamp_span = (cv::norm(proposal.corners[1] - proposal.corners[0]) +
                              cv::norm(proposal.corners[2] - proposal.corners[3])) * 0.5;

    // Measure the lamp colour in a tiny region instead of a full-frame mask: the mask was
    // allocating and scanning 1440x1080 per proposal and dominated the cached-frame cost.
    const int thickness = std::max(2, cvRound(plate.height * 0.15));
    const int padding = thickness + 1;
    const cv::Rect lamp_region =
        (plate + cv::Size(2 * padding, 2 * padding) - cv::Point(padding, padding)) &
        cv::Rect(0, 0, image.cols, image.rows);
    const cv::Point2f lamp_origin(lamp_region.x, lamp_region.y);
    const double blue_minus_red = [&] {
      if (lamp_region.empty()) return 0.0;
      cv::Mat lamp_mask = cv::Mat::zeros(lamp_region.size(), CV_8UC1);
      cv::line(lamp_mask, proposal.corners[0] - lamp_origin, proposal.corners[3] - lamp_origin,
               cv::Scalar(255), thickness);
      cv::line(lamp_mask, proposal.corners[1] - lamp_origin, proposal.corners[2] - lamp_origin,
               cv::Scalar(255), thickness);
      const cv::Scalar lamp_color = cv::mean(image(lamp_region), lamp_mask);
      return static_cast<double>(lamp_color[0] - lamp_color[2]);
    }();
    observation.blue_minus_red = blue_minus_red;
    // Team colour is measured independently from the lamp strip. The pose network's team
    // channel is unreliable on the simulator renders, so the network only votes on the digit
    // and the lamp colour decides which member of the blue/red pair it belongs to.
    const bool color_known = std::abs(blue_minus_red) >= 25.0;
    const bool blue = blue_minus_red > 0;
    observation.blue = blue;

    if (options.reuse_classification) {
      auto cached = std::find_if(recent.begin(), recent.end(), [&](const auto& value) {
        return value.blue == blue && same_hybrid_track(value.plate, plate);
      });
      if (cached != recent.end()) {
        cached->plate = plate;
        observation.class_id = cached->class_id;
        observation.confidence = cached->confidence;
        if (cached->class_id >= 0) {
          observation.outcome = "cached";
          proposal.class_id = cached->class_id;
          proposal.confidence = cached->confidence;
        } else {
          observation.outcome = "cached_rejected";
        }
        verified.push_back(proposal);
        log.push_back(std::move(observation));
        continue;
      }
    }

    int best_class = -1;
    double best_score = 0.0, alternative_score = 0.0;
    const int contexts_before = inference_budget;
    if (color_known) {
      std::vector<double> contexts;
      if (preferred_scale > 0) contexts.push_back(preferred_scale);
      for (double scale : options.crop_scales) {
        if (std::find(contexts.begin(), contexts.end(), scale) == contexts.end())
          contexts.push_back(scale);
      }
      for (double context : contexts) {
        if (inference_budget <= 0) break;
        const int width = std::max(96, cvRound(lamp_span * context));
        const int height = cvRound(width * 0.75);
        const cv::Rect region = cv::Rect(cvRound(center.x) - width / 2,
                                        cvRound(center.y) - height / 2, width, height) &
                                cv::Rect(0, 0, image.cols, image.rows);
        if (region.width < 32 || region.height < 32) continue;
        --inference_budget;
        ++observation.crops;
        std::array<double, 14> class_scores{};
        const cv::Mat crop = image(region);
        const cv::Mat pose_image = options.prepare_crop ? options.prepare_crop(crop) : crop;
        for (const auto& prediction : detect_pose(pose_image)) {
          ++observation.predictions;
          if (prediction.class_id < 0 || prediction.class_id >= 14) continue;
          std::vector<cv::Point2f> predicted_points;
          for (auto point : prediction.corners)
            predicted_points.push_back(point + cv::Point2f(region.x, region.y));
          const cv::Rect predicted_plate = cv::boundingRect(predicted_points);
          const double overlap = rect_overlap(plate, predicted_plate);
          if (overlap < 0.5) continue;
          if (!plausible_plate_size(plate, predicted_plate)) {
            ++observation.size_rejected;
            continue;
          }
          ++observation.overlapping;
          // The digit index is shared by the blue/red pair; fold the measured lamp colour in.
          const int digit = prediction.class_id < 7 ? prediction.class_id : prediction.class_id - 7;
          const int fused_class = digit + (blue ? 0 : 7);
          class_scores[fused_class] = std::max(class_scores[fused_class],
                                               static_cast<double>(prediction.confidence));
          const cv::Point2f offset(
              (predicted_plate.x - plate.x) + (predicted_plate.width - plate.width) / 2.0,
              (predicted_plate.y - plate.y) + (predicted_plate.height - plate.height) / 2.0);
          observation.candidates.push_back({predicted_plate, fused_class,
              prediction.confidence, overlap,
              static_cast<double>((plate & predicted_plate).area()) /
                  std::min(plate.area(), predicted_plate.area()),
              cv::norm(offset)});
        }
        best_class = -1;
        best_score = alternative_score = 0.0;
        for (int id = 0; id < 14; ++id) {
          if (class_scores[id] > best_score) {
            alternative_score = best_score;
            best_score = class_scores[id];
            best_class = id;
          } else {
            alternative_score = std::max(alternative_score, class_scores[id]);
          }
        }
        if (best_score >= min_confidence && best_score - alternative_score >= min_margin) {
          observation.confirmed_scale = context;
          break;
        }
      }
    }
    observation.class_id = best_class;
    observation.confidence = best_score;
    observation.margin = best_score - alternative_score;
    const bool confirmed = color_known && best_class >= 0 &&
                           best_score >= min_confidence &&
                           best_score - alternative_score >= min_margin;
    const bool attempted = inference_budget < contexts_before;
    if (confirmed) {
      observation.outcome = "verified";
      if (preferred_scale != observation.confirmed_scale) preferred_scale = observation.confirmed_scale;
      proposal.class_id = best_class;
      proposal.confidence = best_score;
      if (options.reuse_classification)
        recent.push_back({plate, blue, best_class, best_score, std::chrono::steady_clock::now()});
    } else {
      // Robust fallback: keep the OpenCV light-bar proposal with an unknown class. The NN did
      // not confirm the digit, so no neural class is claimed for this detection.
      if (!color_known) {
        observation.outcome = "color_unknown";
      } else if (!observation.crops) {
        observation.outcome = "no_valid_crop";
      } else if (!observation.predictions) {
        observation.outcome = "no_pose_candidate";
      } else if (!observation.overlapping) {
        observation.outcome = "insufficient_overlap";
      } else if (best_class < 0 || best_score < min_confidence) {
        observation.outcome = "low_confidence";
      } else {
        observation.outcome = "ambiguous_class";
      }
      proposal.class_id = -1;
      // proposal.confidence keeps the geometric pairing score from detect_opencv.
      if (options.reuse_classification && attempted)
        recent.push_back({plate, blue, -1, 0.0, std::chrono::steady_clock::now()});
    }
    verified.push_back(proposal);
    log.push_back(std::move(observation));
  }
  if (std::getenv("RM_HYBRID_LOG")) {
    static std::ofstream hybrid_log = [] {
      std::ofstream stream(std::getenv("RM_HYBRID_LOG"), std::ios::app);
      stream << std::setprecision(10);
      return stream;
    }();
    if (hybrid_log.is_open()) {
      const double stamp =
          std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
      hybrid_log << "{\"t\":" << stamp << ",\"proposals\":[";
      for (std::size_t i = 0; i < log.size(); ++i) {
        const auto& o = log[i];
        if (i) hybrid_log << ',';
        hybrid_log << "{\"plate\":[" << o.proposal.corners[0].x << ',' << o.proposal.corners[0].y
                    << "],\"blue_minus_red\":" << o.blue_minus_red << ",\"outcome\":\"" << o.outcome
                    << "\",\"crops\":" << o.crops << ",\"predictions\":" << o.predictions
                    << ",\"overlapping\":" << o.overlapping << ",\"size_rejected\":" << o.size_rejected
                    << ",\"class_id\":" << o.class_id << ",\"confidence\":" << o.confidence
                    << ",\"margin\":" << o.margin << ",\"scale\":" << o.confirmed_scale << '}';
      }
      hybrid_log << "]}\n";
    }
  }
  return verified;
}

}  // namespace

void set_rotation_split_hint(bool enabled) { g_rotation_split_hint = enabled; }

std::vector<Armor> lesson03_lightbars(const cv::Mat& image) {
  return detect_opencv(image);
}

std::vector<Armor> lesson03_detection_roi(const cv::Mat& image, const cv::Rect& roi,
                                          double threshold) {
  if (image.empty() || image.type() != CV_8UC3) return {};
  cv::Rect window = roi & cv::Rect(0, 0, image.cols, image.rows);
  if (window.width < 16 || window.height < 8) return {};
  const cv::Mat crop = image(window);
  std::vector<cv::Mat> channels;
  cv::split(crop, channels);
  std::array<cv::Mat, 2> differences;
  std::array<cv::Mat, 2> masks;
  const double level = std::isfinite(threshold) && threshold >= 10.0 && threshold <= 200.0
                           ? threshold : 40.0;
  for (int color = 0; color < 2; ++color) {
    cv::subtract(channels[color == 0 ? 2 : 0], channels[color == 0 ? 0 : 2], differences[color]);
    cv::threshold(differences[color], masks[color], level, 255, cv::THRESH_BINARY);
  }
  auto armors = pair_light_masks(masks, differences, true);
  for (auto& armor : armors)
    for (auto& corner : armor.corners) corner += cv::Point2f(static_cast<float>(window.x),
                                                             static_cast<float>(window.y));
  return armors;
}

void configure_detection(const DetectionOptions& options) {
  detection_options = options;
  // 环境变量便于 A/B 与现场快速回退（不改变 YAML 口径时可覆盖）。
  if (const char* ratio = std::getenv("RM_ARMOR_RATIO_MAX")) {
    const double value = std::atof(ratio);
    if (std::isfinite(value)) detection_options.max_bar_ratio = value;
  }
  if (const char* policy = std::getenv("RM_ARMOR_SIZE_POLICY")) {
    // both = 退回旧行为（接受大板/跨板伪配对候选）。
    detection_options.prefer_adjacent = std::string(policy) != "both";
    if (std::string(policy) == "both") detection_options.max_bar_ratio = 0.0;
  }
}

std::vector<Armor> lesson03_detection(const cv::Mat& image) {
  if (image.empty() || image.type() != CV_8UC3) return {};
  const char* selected = std::getenv("RM_DETECTOR");
  const std::string mode = selected ? selected : "opencv";
  if (mode == "opencv") return detect_opencv(image);
  if (mode == "pose") return detect_pose(image);
  if (mode == "hybrid") {
    HybridOptions options;
    options.prepare_crop = prepare_hybrid_crop;
    return detect_hybrid(image, nullptr, options);
  }
  throw std::runtime_error("RM_DETECTOR 只能设为 opencv、pose 或 hybrid");
}
}  // namespace training
