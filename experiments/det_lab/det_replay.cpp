// det-lab 离线检测回放入口。
//
// 读取一个会话目录（/tmp/rm-gtds/<scene>/images/*.jpg），逐帧调用**生产代码**
// training::lesson03_detection()，输出 JSONL（每帧检测角点/几何量/耗时），供
// experiments/det_lab/eval_detection.py 与 GT 标签比对。
//
// 构建（独立 build 目录，不碰仓库 build/）：
//   cmake -S . -B build-det-lab -DCMAKE_BUILD_TYPE=Release
//   cmake --build build-det-lab --target det_replay -j4
// 运行：
//   RM_CONFIG=/tmp/rm-gtds/rotation/simulation.yaml ./build-det-lab/det_replay
//       --dataset /tmp/rm-gtds/rotation --out /tmp/runs/base_rotation.jsonl
#include "lessons.hpp"

#include <opencv2/imgcodecs.hpp>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

struct Options {
  fs::path dataset;
  fs::path out;
  int limit = 0;
  int warmup = 20;
  bool quiet = false;
};

Options parse(int argc, char** argv) {
  Options options;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto next = [&](const char* name) -> std::string {
      if (i + 1 >= argc) {
        std::cerr << "missing value after " << name << "\n";
        std::exit(2);
      }
      return argv[++i];
    };
    if (arg == "--dataset") options.dataset = next("--dataset");
    else if (arg == "--out") options.out = next("--out");
    else if (arg == "--limit") options.limit = std::stoi(next("--limit"));
    else if (arg == "--warmup") options.warmup = std::stoi(next("--warmup"));
    else if (arg == "--quiet") options.quiet = true;
    else {
      std::cerr << "unknown argument: " << arg << "\n";
      std::exit(2);
    }
  }
  if (options.dataset.empty() || options.out.empty()) {
    std::cerr << "Usage: det_replay --dataset DIR --out FILE.jsonl [--limit N] [--warmup N]\n";
    std::exit(2);
  }
  return options;
}

// 与 src/main.cpp 一致：检测层配对策略来自运行配置的 detection 段。
void configure_detection_from_yaml() {
  training::DetectionOptions detection;
  const char* env = std::getenv("RM_CONFIG");
  const std::string path = env ? env : "configs/simulation.yaml";
  try {
    const YAML::Node root = YAML::LoadFile(path);
    const YAML::Node section = root["detection"];
    if (section) {
      if (section["max_bar_ratio"])
        detection.max_bar_ratio = section["max_bar_ratio"].as<double>();
      if (section["prefer_adjacent"])
        detection.prefer_adjacent = section["prefer_adjacent"].as<bool>();
    }
  } catch (const std::exception& error) {
    std::cerr << "warning: cannot load " << path << ": " << error.what() << "\n";
  }
  training::configure_detection(detection);
}

std::vector<fs::path> list_images(const fs::path& dataset) {
  std::vector<fs::path> images;
  const fs::path dir = dataset / "images";
  for (const auto& entry : fs::directory_iterator(dir)) {
    if (!entry.is_regular_file()) continue;
    const auto ext = entry.path().extension().string();
    if (ext == ".jpg" || ext == ".png" || ext == ".jpeg") images.push_back(entry.path());
  }
  std::sort(images.begin(), images.end(), [](const auto& a, const auto& b) {
    return a.filename().string() < b.filename().string();
  });
  return images;
}

void write_detections(std::ostream& out, const std::string& stamp,
                      const std::vector<training::Armor>& detections,
                      double processing_ms, size_t frame_index) {
  out << "{\"stamp_ns\":\"" << stamp << "\",\"frame\":" << frame_index
      << ",\"processing_ms\":" << processing_ms << ",\"detections\":[";
  for (size_t i = 0; i < detections.size(); ++i) {
    const auto& armor = detections[i];
    if (i) out << ',';
    out << "{\"class_id\":" << armor.class_id << ",\"confidence\":" << armor.confidence
        << ",\"large\":" << (armor.large_armor ? 1 : 0) << ",\"bar_h\":" << armor.bar_horizontal
        << ",\"bar_v\":" << armor.bar_vertical << ",\"bar_a\":" << armor.bar_alignment
        << ",\"corners\":[";
    for (int k = 0; k < 4; ++k) {
      if (k) out << ',';
      out << '[' << armor.corners[k].x << ',' << armor.corners[k].y << ']';
    }
    out << "]}";
  }
  out << "]}\n";
}

}  // namespace

int main(int argc, char** argv) {
  const Options options = parse(argc, argv);
  cv::setNumThreads(2);
  configure_detection_from_yaml();
  // 离线回放把"整车旋转有效"提示恒置 true：让 RM_SPLIT_MERGED 在所有场景可用，
  // 与运行时只在旋转靶上开启的保守策略不同，便于 A/B 评估最坏情况。
  training::set_rotation_split_hint(true);
  // 离线回放没有跟踪状态，把 D 的运行时提示恒置 true，让 RM_PAIR_GLOBAL 在全部场景可用；
  // 生产链路由 realtime_processor 按"整车旋转模型有效"逐帧设置。
  training::set_global_pairing_hint(true);

  std::vector<fs::path> images = list_images(options.dataset);
  if (options.limit > 0 || options.warmup > 0) {
    // 暖机帧只跑检测不输出，避免首帧 OpenCV 惰性初始化污染耗时统计。
    std::vector<fs::path> selected;
    for (size_t i = 0; i < images.size(); ++i) {
      if (options.limit > 0 && i >= static_cast<size_t>(options.limit)) break;
      if (i < static_cast<size_t>(options.warmup)) {
        const cv::Mat warm = cv::imread(images[i].string(), cv::IMREAD_COLOR);
        if (!warm.empty()) (void)training::lesson03_detection(warm);
        continue;
      }
      selected.push_back(images[i]);
    }
    images = std::move(selected);
  }

  std::ofstream out(options.out);
  if (!out) {
    std::cerr << "cannot open output: " << options.out << "\n";
    return 2;
  }
  out << std::setprecision(10);
  size_t frames = 0;
  double total_ms = 0.0;
  for (size_t i = 0; i < images.size(); ++i) {
    const cv::Mat image = cv::imread(images[i].string(), cv::IMREAD_COLOR);
    if (image.empty()) {
      std::cerr << "cannot read image: " << images[i] << "\n";
      return 1;
    }
    const auto start = std::chrono::steady_clock::now();
    const auto detections = training::lesson03_detection(image);
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - start).count();
    std::string stamp = images[i].stem().string();
    write_detections(out, stamp, detections, ms, i);
    total_ms += ms;
    ++frames;
    if (!options.quiet && frames % 500 == 0)
      std::cerr << "  " << frames << "/" << images.size() << " frames, avg "
                << (total_ms / frames) << " ms\n";
  }
  if (!options.quiet) {
    std::cerr << "done: " << frames << " frames, avg processing "
              << (frames ? total_ms / frames : 0.0) << " ms\n";
  }
  return 0;
}
