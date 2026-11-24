// Offline probe for hybrid pose classification: per-proposal, per-context candidate dump.
// Includes the production detection source so the decode/pipeline is identical.
#include "../../lessons/lesson03_detection.cpp"

#include <opencv2/imgcodecs.hpp>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace {
struct ContextPrediction {
  int class_id;
  double confidence;
  double iou;
  bool same_color;
  cv::Rect box;
};

double overlap(const cv::Rect& a, const cv::Rect& b) {
  const double intersection = (a & b).area();
  const double united = a.area() + b.area() - intersection;
  return united > 0 ? intersection / united : 0.0;
}

cv::Point2f midpoint(const training::Armor& object) {
  const auto& c = object.corners;
  return (c[0] + c[1] + c[2] + c[3]) * 0.25f;
}

int lamp_color(const cv::Mat& image, const training::Armor& object) {
  const cv::Rect bounds = cv::boundingRect(std::vector<cv::Point2f>(object.corners.begin(), object.corners.end()));
  const int thickness = std::max(2, cvRound(bounds.height * 0.15));
  cv::Mat mask = cv::Mat::zeros(image.size(), CV_8UC1);
  cv::line(mask, object.corners[0], object.corners[3], cv::Scalar(255), thickness);
  cv::line(mask, object.corners[1], object.corners[2], cv::Scalar(255), thickness);
  const auto mean = cv::mean(image, mask);
  if (std::abs(mean[0] - mean[2]) < 25.0) return -1;
  return mean[1] > mean[2] ? 0 : 1;  // 0 = blue-ish ambiguous, not used; only sign reported
}

const char* color_name(int) { return "?"; }
}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "usage: nn_probe <manifest-jsonl> <output-jsonl> [scale ...]\n"
                 "manifest fields: image, gt_center_x, gt_center_y, expected_class\n";
    return 2;
  }
  setenv("RM_POSE_CONF", "0.05", 0);
  std::vector<double> scales;
  for (int i = 3; i < argc; ++i) scales.push_back(std::stod(argv[i]));
  if (scales.empty()) scales = {3.75, 3.0};
  std::ifstream manifest(argv[1]);
  std::ofstream output(argv[2]);
  if (!manifest || !output) { std::cerr << "cannot open files\n"; return 2; }
  output << std::setprecision(10);
  cv::setNumThreads(2);
  std::string line;
  while (std::getline(manifest, line)) {
    if (line.empty()) continue;
    // Parse minimal JSON manifest by hand (keys are simple strings/numbers).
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
    const auto proposals = training::detect_opencv(image);
    output << "{\"image\":\"" << path << "\",\"width\":" << image.cols << ",\"height\":" << image.rows
           << ",\"gt\":[" << (field("gt_center_x").empty() ? "null" : field("gt_center_x")) << ","
           << (field("gt_center_y").empty() ? "null" : field("gt_center_y")) << "]"
           << ",\"expected\":" << (field("expected_class").empty() ? "-99" : field("expected_class"))
           << ",\"proposals\":[";
    for (std::size_t i = 0; i < proposals.size(); ++i) {
      const auto& proposal = proposals[i];
      const cv::Rect plate = cv::boundingRect(std::vector<cv::Point2f>(proposal.corners.begin(), proposal.corners.end()));
      const auto center = midpoint(proposal);
      const double span = (cv::norm(proposal.corners[1] - proposal.corners[0]) +
                           cv::norm(proposal.corners[2] - proposal.corners[3])) * 0.5;
      const cv::Rect bounds = plate;
      const int thickness = std::max(2, cvRound(bounds.height * 0.15));
      cv::Mat mask = cv::Mat::zeros(image.size(), CV_8UC1);
      cv::line(mask, proposal.corners[0], proposal.corners[3], cv::Scalar(255), thickness);
      cv::line(mask, proposal.corners[1], proposal.corners[2], cv::Scalar(255), thickness);
      const auto lamp = cv::mean(image, mask);
      const double blue_minus_red = lamp[0] - lamp[2];
      if (i) output << ',';
      output << "{\"corners\":[";
      for (int k = 0; k < 4; ++k) {
        const auto& p = proposal.corners[k];
        output << (k ? "," : "") << "[" << p.x << "," << p.y << "]";
      }
      output << "],\"plate\":[" << plate.x << "," << plate.y << "," << plate.width << "," << plate.height
             << "],\"span\":" << span << ",\"blue_minus_red\":" << blue_minus_red
             << ",\"contexts\":[";
      for (std::size_t s = 0; s < scales.size(); ++s) {
        const double context = scales[s];
        const int width = std::max(96, cvRound(span * context));
        const int height = cvRound(width * 0.75);
        const cv::Rect region = cv::Rect(cvRound(center.x) - width / 2, cvRound(center.y) - height / 2,
                                         width, height) & cv::Rect(0, 0, image.cols, image.rows);
        if (s) output << ',';
        output << "{\"scale\":" << context << ",\"region\":[" << region.x << "," << region.y << ","
               << region.width << "," << region.height << "],\"predictions\":[";
        if (region.width >= 32 && region.height >= 32 && std::abs(blue_minus_red) >= 25.0) {
          const cv::Mat crop = image(region);
          const bool blue = blue_minus_red > 0;
          bool first = true;
          for (const auto& prediction : training::detect_pose(crop)) {
            std::vector<cv::Point2f> points;
            for (auto point : prediction.corners) points.push_back(point + cv::Point2f(region.x, region.y));
            const cv::Rect predicted = cv::boundingRect(points);
            const double iou = overlap(plate, predicted);
            const bool color_match = (prediction.class_id < 7) == blue;
            if (!first) output << ',';
            first = false;
            output << "{\"class_id\":" << prediction.class_id << ",\"confidence\":" << prediction.confidence
                   << ",\"iou\":" << iou << ",\"color_match\":" << color_match
                   << ",\"box\":[" << predicted.x << "," << predicted.y << "," << predicted.width << ","
                   << predicted.height << "]}";
            (void)ContextPrediction{};
          }
        }
        output << "]}";
      }
      output << "]}";
    }
    output << "]}\n";
    output.flush();
  }
  return 0;
}
