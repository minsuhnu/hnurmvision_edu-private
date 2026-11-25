// 诊断工具：把当前检测结果画到图像上，并打印配对几何，用于确认伪配对/漏检来源。
#include "lessons.hpp"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "Usage: overlay_detections IMAGE_LIST OUT_DIR\n";
    return 2;
  }
  training::DetectionOptions options;
  if (const char* ratio = std::getenv("RM_ARMOR_RATIO_MAX")) options.max_bar_ratio = std::atof(ratio);
  training::configure_detection(options);
  std::ifstream inputs(argv[1]);
  std::string path;
  int index = 0;
  while (std::getline(inputs, path)) {
    const auto image = cv::imread(path, cv::IMREAD_COLOR);
    if (image.empty()) continue;
    const auto detections = training::lesson03_detection(image);
    cv::Mat canvas = image.clone();
    std::printf("%s: %zu detections\n", path.c_str(), detections.size());
    for (const auto& armor : detections) {
      cv::Point2f center(0, 0);
      for (const auto& corner : armor.corners) center += corner;
      center *= 0.25f;
      const double width = (cv::norm(armor.corners[1] - armor.corners[0]) +
                            cv::norm(armor.corners[2] - armor.corners[3])) * 0.5;
      const double height = (cv::norm(armor.corners[3] - armor.corners[0]) +
                             cv::norm(armor.corners[2] - armor.corners[1])) * 0.5;
      std::printf("  center=(%.1f,%.1f) w=%.1f h=%.1f bar_h=%.2f bar_v=%.2f large=%d\n",
                  center.x, center.y, width, height, armor.bar_horizontal, armor.bar_vertical,
                  armor.large_armor ? 1 : 0);
      std::vector<cv::Point> polygon;
      for (const auto& corner : armor.corners) polygon.emplace_back(cvRound(corner.x), cvRound(corner.y));
      cv::polylines(canvas, polygon, true, {0, 255, 0}, 2);
      char label[96];
      std::snprintf(label, sizeof(label), "h=%.2f w=%.0f", armor.bar_horizontal, width);
      cv::putText(canvas, label, {cvRound(center.x) - 60, cvRound(center.y) - 8},
                  cv::FONT_HERSHEY_SIMPLEX, 0.6, {0, 255, 0}, 2, cv::LINE_AA);
    }
    char out[512];
    std::snprintf(out, sizeof(out), "%s/overlay_%03d.png", argv[2], index++);
    cv::imwrite(out, canvas);
  }
  return 0;
}
