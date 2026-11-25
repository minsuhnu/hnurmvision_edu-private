#include "lessons.hpp"

#include <opencv2/imgcodecs.hpp>

#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "Usage: replay_detection IMAGE_LIST\n";
    return 2;
  }
  std::ifstream inputs(argv[1]);
  if (!inputs) {
    std::cerr << "Cannot open image list: " << argv[1] << '\n';
    return 2;
  }
  cv::setNumThreads(2);
  std::cout << std::setprecision(10);
  std::string path;
  try {
    while (std::getline(inputs, path)) {
      const auto image = cv::imread(path, cv::IMREAD_COLOR);
      if (image.empty()) throw std::runtime_error("Cannot read image: " + path);
      const auto detections = training::lesson03_detection(image);
      std::cout << "{\"image\":" << std::quoted(path) << ",\"detections\":[";
      for (std::size_t i = 0; i < detections.size(); ++i) {
        const auto& detection = detections[i];
        cv::Point2f center{};
        for (const auto& corner : detection.corners) center += corner;
        center *= 0.25f;
        std::cout << (i ? "," : "") << "{\"center\":[" << center.x << ',' << center.y
                  << "],\"class_id\":" << detection.class_id << '}';
      }
      std::cout << "]}\n";
    }
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
