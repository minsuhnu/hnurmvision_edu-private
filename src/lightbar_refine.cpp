#include "lightbar_refine.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace training {
namespace {

float pixel_at(const cv::Mat& image, int x, int y) {
  return image.depth() == CV_32F ? image.at<float>(y, x)
                                 : static_cast<float>(image.at<uchar>(y, x));
}

// 双线性采样。坐标由调用方保证落在图像内（窗口越界在采样前就整体回退）。
float sample_bilinear(const cv::Mat& image, float x, float y) {
  const int x0 = static_cast<int>(std::floor(x));
  const int y0 = static_cast<int>(std::floor(y));
  const int x1 = std::min(x0 + 1, image.cols - 1);
  const int y1 = std::min(y0 + 1, image.rows - 1);
  const float fx = x - static_cast<float>(x0);
  const float fy = y - static_cast<float>(y0);
  const float top = pixel_at(image, x0, y0) * (1.0f - fx) + pixel_at(image, x1, y0) * fx;
  const float bottom = pixel_at(image, x0, y1) * (1.0f - fx) + pixel_at(image, x1, y1) * fx;
  return top * (1.0f - fy) + bottom * fy;
}

float median_of(const std::vector<float>& values, std::size_t begin, std::size_t end) {
  begin = std::min(begin, values.size());
  end = std::min(end, values.size());
  if (begin >= end) return 0.0f;
  std::vector<float> window(values.begin() + static_cast<std::ptrdiff_t>(begin),
                            values.begin() + static_cast<std::ptrdiff_t>(end));
  const std::size_t middle = window.size() / 2;
  std::nth_element(window.begin(), window.begin() + static_cast<std::ptrdiff_t>(middle), window.end());
  return window[middle];
}

struct Crossing {
  bool found = false;
  float t = 0.0f;
};

// 从剖面中心向外找"峰值 50% 与局部背景"的第一个交点，并在相邻两个采样点之间线性插值。
Crossing find_crossing(const std::vector<float>& profile, int center_index, int step,
                       float t0, float ds, float threshold) {
  const int count = static_cast<int>(profile.size());
  if (center_index < 0 || center_index >= count) return {};
  // 中轴必须真的在亮条上，否则（例如 minAreaRect 中心落在两条粘连灯条之间）不精修。
  if (profile[center_index] < threshold) return {};
  int previous = center_index;
  for (int i = center_index + step; i >= 0 && i < count; i += step) {
    if (profile[i] < threshold) {
      const float high = profile[previous];
      const float low = profile[i];
      const float denominator = high - low;
      const float fraction = denominator > 1e-6f ? (high - threshold) / denominator : 0.5f;
      return {true, t0 + (static_cast<float>(previous) +
                          static_cast<float>(step) * std::clamp(fraction, 0.0f, 1.0f)) * ds};
    }
    previous = i;
  }
  return {};
}

}  // namespace

const char* lightbar_refine_status_text(LightBarRefineStatus status) {
  switch (status) {
    case LightBarRefineStatus::kRefined: return "refined";
    case LightBarRefineStatus::kDisabled: return "disabled";
    case LightBarRefineStatus::kEmptyImage: return "empty_image";
    case LightBarRefineStatus::kInvalidGeometry: return "invalid_geometry";
    case LightBarRefineStatus::kOutOfBounds: return "out_of_bounds";
    case LightBarRefineStatus::kWeakContrast: return "weak_contrast";
    case LightBarRefineStatus::kNoEdge: return "no_edge";
    case LightBarRefineStatus::kLengthRejected: return "length_rejected";
  }
  return "unknown";
}

LightBarRefineResult refine_lightbar_endpoints(const cv::Mat& difference,
                                               const cv::Point2f& center,
                                               const cv::Point2f& direction, float length,
                                               float width,
                                               const LightBarRefineOptions& options) {
  LightBarRefineResult result;
  result.length = length;
  // 方向先归一化，回退端点也用它——即使调用方传进来的是非单位向量，回退的
  // top/bottom 仍然是正确的 minAreaRect 端点。
  const float direction_norm = static_cast<float>(cv::norm(direction));
  if (!std::isfinite(direction.x) || !std::isfinite(direction.y) ||
      !std::isfinite(direction_norm) || direction_norm < 1e-6f) {
    result.top = center;
    result.bottom = center;
    result.status = LightBarRefineStatus::kInvalidGeometry;
    return result;
  }
  const cv::Point2f axis = direction * (1.0f / direction_norm);
  result.top = center - axis * (length * 0.5f);
  result.bottom = center + axis * (length * 0.5f);

  if (!options.enabled) {
    result.status = LightBarRefineStatus::kDisabled;
    return result;
  }
  if (difference.empty() ||
      (difference.depth() != CV_8U && difference.depth() != CV_32F) ||
      difference.channels() != 1) {
    result.status = LightBarRefineStatus::kEmptyImage;
    return result;
  }
  if (!std::isfinite(length) || length < options.min_length_px) {
    result.status = LightBarRefineStatus::kInvalidGeometry;
    return result;
  }

  const cv::Point2f normal(-axis.y, axis.x);
  const float step = std::clamp(options.axis_step_px, 0.05f, 1.0f);
  const int lateral_samples = std::clamp(options.width_samples, 1, 15);
  // 细条（1–2 px 宽）横向只取很窄的一束：窗口比灯条宽太多会把峰值摊薄，
  // 端点亮斑衰减的差异也会被平均掉。
  const float half_width = std::min(options.half_width_px, std::max(0.5f, 0.5f * width));
  // 二值化掩膜每帧可能长 1–2 px（光晕呼吸），剖面必须在 minAreaRect 长度之外多看
  // 一段，否则"掩膜偏长"时 50% 交点会落在窗口外。
  const float margin = std::max(4.0f, 0.30f * length);
  const float half_window = 0.5f * length + margin;
  int count = static_cast<int>(std::ceil(2.0f * half_window / step)) + 1;
  if (count < 9) {
    result.status = LightBarRefineStatus::kInvalidGeometry;
    return result;
  }
  if (count % 2 == 0) ++count;  // 保证正中一个采样点（t=0），左右对称
  const float ds = 2.0f * half_window / static_cast<float>(count - 1);
  const float t0 = -half_window;

  // 采样窗口的外接框：越界（ROI 贴边）直接回退，避免把裁剪边界当成灯条边缘。
  const float reach = half_window + half_width + 1.5f;
  const float min_x = center.x - reach;
  const float max_x = center.x + reach;
  const float min_y = center.y - reach;
  const float max_y = center.y + reach;
  if (min_x < 0.0f || min_y < 0.0f || max_x > static_cast<float>(difference.cols - 1) ||
      max_y > static_cast<float>(difference.rows - 1)) {
    result.status = LightBarRefineStatus::kOutOfBounds;
    return result;
  }

  std::vector<float> profile(static_cast<std::size_t>(count), 0.0f);
  for (int i = 0; i < count; ++i) {
    const float t = t0 + static_cast<float>(i) * ds;
    const cv::Point2f base = center + axis * t;
    float sum = 0.0f;
    for (int j = 0; j < lateral_samples; ++j) {
      const float fraction = lateral_samples == 1
                                 ? 0.0f
                                 : 2.0f * static_cast<float>(j) /
                                           static_cast<float>(lateral_samples - 1) - 1.0f;
      const cv::Point2f point = base + normal * (fraction * half_width);
      sum += sample_bilinear(difference, point.x, point.y);
    }
    profile[static_cast<std::size_t>(i)] = sum / static_cast<float>(lateral_samples);
  }

  // 中心平台峰值：只取 |t| <= 0.30*length 的中段，避开两端光晕。
  const int center_index = count / 2;
  const int plateau = std::max(2, static_cast<int>(0.30f * length / ds));
  float peak = 0.0f;
  for (int i = std::max(0, center_index - plateau);
       i <= std::min(count - 1, center_index + plateau); ++i)
    peak = std::max(peak, profile[static_cast<std::size_t>(i)]);
  const std::size_t background_window =
      static_cast<std::size_t>(std::clamp(count / 10, 2, 8));
  const float background_left = median_of(profile, 0, background_window);
  const float background_right = median_of(profile, static_cast<std::size_t>(count) -
                                                        background_window,
                                           static_cast<std::size_t>(count));
  const float contrast_left = peak - background_left;
  const float contrast_right = peak - background_right;
  result.contrast = std::min(contrast_left, contrast_right);
  // 至少要比局部背景高一个门限，并且两侧都要有可分辨的落差。
  if (contrast_left < options.min_contrast || contrast_right < options.min_contrast ||
      peak <= 0.0f) {
    result.status = LightBarRefineStatus::kWeakContrast;
    return result;
  }

  // 50% 交点：对整体亮度缩放不敏感（LED 亮度逐帧呼吸时端点不动）。
  const float half_level_left = background_left + 0.5f * contrast_left;
  const float half_level_right = background_right + 0.5f * contrast_right;
  const Crossing rise =
      find_crossing(profile, center_index, -1, t0, ds, half_level_left);
  const Crossing fall =
      find_crossing(profile, center_index, +1, t0, ds, half_level_right);
  if (!rise.found || !fall.found || !(rise.t < 0.0f) || !(fall.t > 0.0f)) {
    result.status = LightBarRefineStatus::kNoEdge;
    return result;
  }

  const float half_length = 0.5f * length;
  const float shift_top = std::abs(rise.t + half_length);
  const float shift_bottom = std::abs(fall.t - half_length);
  const float refined_length = fall.t - rise.t;
  if (shift_top > options.max_endpoint_shift_px ||
      shift_bottom > options.max_endpoint_shift_px ||
      refined_length < std::max(4.0f, options.min_length_scale * length) ||
      refined_length > options.max_length_scale * length + 4.0f) {
    result.status = LightBarRefineStatus::kLengthRejected;
    return result;
  }

  result.top = center + axis * rise.t;
  result.bottom = center + axis * fall.t;
  result.length = refined_length;
  result.status = LightBarRefineStatus::kRefined;
  return result;
}

}  // namespace training
