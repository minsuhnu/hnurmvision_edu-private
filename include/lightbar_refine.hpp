#pragma once
#include <opencv2/core.hpp>

namespace training {
// 灯条端点亚像素精修（第 3 讲"在模型/传统检测输出的基础上做角点精修"）。
//
// 背景：现有检测把 B-R 差分图二值化后取轮廓的 minAreaRect，用长轴端点当灯条端点。
// 二值化阈值固定时，LED 光晕在端点的衰减会让整行/整列像素逐帧翻进翻出，端点沿长轴
// 抖动 ~1.9 px（3 m 静止靶 2880 帧实测），经 PnP 放大成 ~±0.35 m 的距离噪声。
//
// 做法：在 minAreaRect 给出的中心/长轴方向/长度附近，沿长轴以 0.25 px 步长对差分图
// 做双线性采样（横向 ±1.5 px 内多行平均），得到 1D 灰度剖面；把"剖面峰值 50% 与
// 两端局部背景的交点"用线性插值定位，就是两个亚像素端点。50% 交点对整体亮度缩放
// 不敏感（仿真渲染的 LED 亮度逐帧呼吸），因此比固定阈值二值化的端点稳定得多。
//
// 失败即回退：图像越界、对比度太低、剖面没有单调下降沿、精修长度偏离 minAreaRect
// 长度过多时，返回原端点并置 refined=false，调用方无需特殊处理。

enum class LightBarRefineStatus {
  kRefined = 0,   // 已精修
  kDisabled,      // options.enabled == false
  kEmptyImage,    // 差分图为空/类型不支持
  kInvalidGeometry,  // 长度/方向非法
  kOutOfBounds,   // 采样窗口越出差分图（ROI 贴边），回退
  kWeakContrast,  // 峰值-局部背景 < min_contrast（暗灯条/无灯条），回退
  kNoEdge,        // 剖面在窗口内没有下降沿（与相邻亮块粘连），回退
  kLengthRejected,  // 精修长度/端点位移超出合理范围，回退
};

const char* lightbar_refine_status_text(LightBarRefineStatus status);

struct LightBarRefineOptions {
  // 总开关。默认关闭：只有显式打开（detection.lightbar_subpixel / RM_LIGHTBAR_SUBPIXEL）
  // 才改变检测输出，保证基线行为字节级不变。
  bool enabled = false;
  float axis_step_px = 0.25f;      // 沿长轴的剖面采样步长
  float half_width_px = 1.5f;      // 垂直长轴方向的最大半宽（±1.5 px）
  int width_samples = 5;           // 横向采样条数（1 = 只用中轴）
  float min_contrast = 12.0f;      // 峰值相对两端局部背景的最小落差（差分图 DN）
  float max_endpoint_shift_px = 3.5f;  // 相对 minAreaRect 端点的最大允许位移
  float min_length_px = 6.0f;      // 比这更短的灯条不做精修（剖面没有平台）
  float min_length_scale = 0.55f;  // 精修长度 / minAreaRect 长度的下限
  float max_length_scale = 1.60f;  // 上限
};

struct LightBarRefineResult {
  // 方向约定与检测层一致：direction 指向"下"（y>0），bottom = center + direction*L/2。
  // 未精修时 top/bottom 就是传入的 minAreaRect 端点。
  cv::Point2f top;
  cv::Point2f bottom;
  float length = 0.0f;
  float contrast = 0.0f;
  LightBarRefineStatus status = LightBarRefineStatus::kDisabled;
  bool refined() const { return status == LightBarRefineStatus::kRefined; }
};

// difference: CV_8UC1（检测层的 B-R / R-B 差分，可与 rect 同坐标系的 ROI 子图）。
// center/direction/length/width: minAreaRect 的几何量，direction 会被归一化。
// 返回值永远可用：失败时 top/bottom = 原端点。
LightBarRefineResult refine_lightbar_endpoints(const cv::Mat& difference,
                                               const cv::Point2f& center,
                                               const cv::Point2f& direction, float length,
                                               float width,
                                               const LightBarRefineOptions& options);
}  // namespace training
