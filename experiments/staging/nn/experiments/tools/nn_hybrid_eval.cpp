// Offline evaluation of the production hybrid backend on a labelled image manifest.
// Uses the real lesson03_detection() entry point (RM_DETECTOR=hybrid, RM_POSE_SOCKET worker),
// so the measured class/fallback/detection behaviour is exactly the online one.
#include "../../lessons/lesson03_detection.cpp"

#include <opencv2/imgcodecs.hpp>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "usage: nn_hybrid_eval <manifest-jsonl> <output-jsonl>\n"
                 "manifest fields: image, expected_class (optional), scene (optional)\n";
    return 2;
  }
  setenv("RM_DETECTOR", "hybrid", 1);
  std::ifstream manifest(argv[1]);
  std::ofstream output(argv[2]);
  if (!manifest || !output) { std::cerr << "cannot open files\n"; return 2; }
  output << std::setprecision(10);
  cv::setNumThreads(2);
  std::string line;
  std::size_t frames = 0;
  while (std::getline(manifest, line)) {
    if (line.empty()) continue;
    auto field = [&](const std::string& key) -> std::string {
      const auto at = line.find("\"" + key + "\"");
      if (at == std::string::npos) return {};
      auto colon = line.find(':', at);
      if (colon == std::string::npos) return {};
      auto begin = line.find_first_not_of(" \t\"", colon + 1);
      if (begin == std::string::npos) return {};
      auto end = line.find_first_of(",}\"", begin);
      return line.substr(begin, end - begin);
    };
    const std::string path = field("image");
    const auto image = cv::imread(path, cv::IMREAD_COLOR);
    if (image.empty()) { std::cerr << "cannot read " << path << '\n'; return 1; }
    const auto started = std::chrono::steady_clock::now();
    const auto opencv = training::lesson03_lightbars(image);
    const auto detected = training::lesson03_detection(image);
    const double milliseconds =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    output << "{\"image\":\"" << path << "\",\"expected\":" << (field("expected_class").empty() ? "-99" : field("expected_class"))
           << ",\"opencv\":" << opencv.size() << ",\"detections\":[";
    for (std::size_t i = 0; i < detected.size(); ++i) {
      output << (i ? "," : "") << "{\"class_id\":" << detected[i].class_id
             << ",\"confidence\":" << detected[i].confidence << ",\"corners\":[";
      for (int k = 0; k < 4; ++k)
        output << (k ? "," : "") << "[" << detected[i].corners[k].x << "," << detected[i].corners[k].y << "]";
      output << "]}";
    }
    output << "],\"ms\":" << milliseconds << "}\n";
    output.flush();
    ++frames;
  }
  std::cerr << "frames " << frames << '\n';
  return 0;
}
