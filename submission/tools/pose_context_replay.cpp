// Image-only comparison for the numbered objects in saved course frames.
#include "../../lessons/lesson03_detection.cpp"

#include <opencv2/imgcodecs.hpp>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <utility>

namespace {

cv::Rect box(const training::Armor& object) {
  return cv::boundingRect(std::vector<cv::Point2f>(object.corners.begin(), object.corners.end()));
}

double overlap(const cv::Rect& a, const cv::Rect& b) {
  const double intersection = (a & b).area();
  const double union_area = a.area() + b.area() - intersection;
  return union_area > 0 ? intersection / union_area : 0;
}

cv::Point2f center(const training::Armor& object) {
  const auto& c = object.corners;
  return (c[0] + c[1] + c[2] + c[3]) * .25f;
}

struct Classification {
  int id = -1;
  float score = 0;
  float margin = 0;
};

Classification rank(const std::array<float, 14>& scores) {
  Classification result;
  float second = 0;
  for (int i = 0; i < static_cast<int>(scores.size()); ++i) {
    if (scores[i] > result.score) {
      second = result.score;
      result.id = i;
      result.score = scores[i];
    } else {
      second = std::max(second, scores[i]);
    }
  }
  result.margin = result.score - second;
  return result;
}

int lamp_color(const cv::Mat& image, const training::Armor& object) {
  const auto bounds = box(object);
  const int thickness = std::max(2, cvRound(bounds.height * .15));
  // Only allocate the region that can contain the two painted lines.
  const int padding = thickness + 1;
  const cv::Rect region = (bounds + cv::Size(2 * padding, 2 * padding) - cv::Point(padding, padding)) &
                          cv::Rect(0, 0, image.cols, image.rows);
  if (region.empty()) return -1;
  cv::Mat mask = cv::Mat::zeros(region.size(), CV_8UC1);
  const cv::Point2f origin(region.x, region.y);
  cv::line(mask, object.corners[0] - origin, object.corners[3] - origin, cv::Scalar(255), thickness);
  cv::line(mask, object.corners[1] - origin, object.corners[2] - origin, cv::Scalar(255), thickness);
  const auto mean = cv::mean(image(region), mask);
  if (std::abs(mean[0] - mean[2]) < 25) return -1;
  return mean[0] > mean[2] ? 0 : 1;
}

struct Context {
  double scale;
  double milliseconds = 0;
  int predictions = 0;
  int overlapping = 0;
  int same_color = 0;
  Classification classification;
};

Context classify_crop(const cv::Mat& image, const training::Armor& object, int color, double scale) {
  Context result{};
  result.scale = scale;
  const auto midpoint = center(object);
  const auto& c = object.corners;
  const double span = (cv::norm(c[1] - c[0]) + cv::norm(c[2] - c[3])) * .5;
  const int width = std::max(96, cvRound(span * scale));
  const int height = cvRound(width * .75);
  const cv::Rect region = cv::Rect(cvRound(midpoint.x) - width / 2, cvRound(midpoint.y) - height / 2,
                                  width, height) & cv::Rect(0, 0, image.cols, image.rows);
  if (region.width < 32 || region.height < 32 || color < 0) return result;

  std::array<float, 14> scores{};
  const auto bounds = box(object);
  const auto started = std::chrono::steady_clock::now();
  for (auto prediction : training::detect_pose(image(region))) {
    ++result.predictions;
    if (prediction.class_id < 0 || prediction.class_id >= static_cast<int>(scores.size())) continue;
    for (auto& point : prediction.corners) point += cv::Point2f(region.x, region.y);
    if (overlap(bounds, box(prediction)) < .5) continue;
    ++result.overlapping;
    if ((prediction.class_id < 7 ? 0 : 1) != color) continue;
    ++result.same_color;
    auto& score = scores[prediction.class_id];
    score = std::max(score, static_cast<float>(prediction.confidence));
  }
  result.classification = rank(scores);
  result.milliseconds = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - started).count();
  return result;
}

void write_object(const training::Armor& object, int color, const std::vector<Context>& contexts) {
  std::cout << "{\"corners\":[";
  for (std::size_t i = 0; i < object.corners.size(); ++i) {
    const auto& point = object.corners[i];
    std::cout << (i ? "," : "") << '[' << point.x << ',' << point.y << ']';
  }
  std::cout << "],\"color\":" << color << ",\"contexts\":[";
  for (std::size_t i = 0; i < contexts.size(); ++i) {
    const auto& context = contexts[i];
    const auto& classification = context.classification;
    std::cout << (i ? "," : "") << "{\"scale\":" << context.scale
              << ",\"elapsed_ms\":" << context.milliseconds << ",\"predictions\":" << context.predictions
              << ",\"overlapping\":" << context.overlapping << ",\"same_color\":" << context.same_color
              << ",\"class_id\":" << classification.id << ",\"score\":" << classification.score
              << ",\"margin\":" << classification.margin << '}';
  }
  std::cout << "]}";
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "Usage: pose_context_replay <image-list> [--stop-on-confirmed] <context-scale> [context-scale ...]\n";
    return 2;
  }
  std::ifstream input(argv[1]);
  if (!input) {
    std::cerr << "Cannot open image list: " << argv[1] << '\n';
    return 2;
  }
  cv::setNumThreads(2);
  std::cout << std::setprecision(10);
  std::string path;
  std::size_t frames = 0;
  try {
    const bool stop_on_confirmed = std::string(argv[2]) == "--stop-on-confirmed";
    std::vector<double> scales;
    for (int i = stop_on_confirmed ? 3 : 2; i < argc; ++i) {
      std::size_t consumed = 0;
      const std::string text(argv[i]);
      const double scale = std::stod(text, &consumed);
      if (consumed != text.size() || !std::isfinite(scale) || scale < 1 || scale > 24) {
        throw std::invalid_argument("context scales must be finite numbers between 1 and 24");
      }
      scales.push_back(scale);
    }
    if (scales.empty()) throw std::invalid_argument("provide at least one context scale");
    while (std::getline(input, path)) {
      if (path.empty()) continue;
      const auto image = cv::imread(path, cv::IMREAD_COLOR);
      if (image.empty()) throw std::runtime_error("cannot read image");
      const auto started = std::chrono::steady_clock::now();
      const auto proposals = training::detect_opencv(image);
      std::cout << "{\"image\":" << std::quoted(path) << ",\"objects\":[";
      for (std::size_t i = 0; i < proposals.size(); ++i) {
        const int color = lamp_color(image, proposals[i]);
        std::vector<Context> contexts;
        for (const double scale : scales) {
          contexts.push_back(classify_crop(image, proposals[i], color, scale));
          const auto& classification = contexts.back().classification;
          if (stop_on_confirmed && classification.score >= .55f && classification.margin >= .10f) break;
        }
        if (i) std::cout << ',';
        write_object(proposals[i], color, contexts);
      }
      const double elapsed = std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - started).count();
      std::cout << "],\"elapsed_ms\":" << elapsed << "}\n";
      ++frames;
    }
  } catch (const std::exception& error) {
    std::cerr << path << ": " << error.what() << '\n';
    return 1;
  }
  return frames ? 0 : 2;
}
