// Offline image replay. This executable links the detector, without ROS or control code.
#include "../../lessons/lesson03_detection.cpp"

#include <opencv2/imgcodecs.hpp>
#include <fstream>
#include <iomanip>
#include <iostream>

namespace {

std::array<cv::Mat, 2> color_masks(const cv::Mat& image) {
  std::array<cv::Mat, 2> masks{cv::Mat(image.size(), CV_8UC1), cv::Mat(image.size(), CV_8UC1)};
  cv::parallel_for_(cv::Range(0, image.rows), [&](const cv::Range& rows) {
    for (int y = rows.start; y < rows.end; ++y) {
      const auto* input = image.ptr<cv::Vec3b>(y);
      auto* red = masks[0].ptr<uchar>(y);
      auto* blue = masks[1].ptr<uchar>(y);
      for (int x = 0; x < image.cols; ++x) {
        const int difference = static_cast<int>(input[x][2]) - input[x][0];
        red[x] = difference > 70 ? 255 : 0;
        blue[x] = difference < -70 ? 255 : 0;
      }
    }
  });
  return masks;
}

std::vector<training::Armor> detect_fused(const cv::Mat& image) {
  return training::pair_light_masks(color_masks(image));
}

double box_overlap(const training::Armor& first, const training::Armor& second) {
  const auto box = [](const training::Armor& armor) {
    return cv::boundingRect(std::vector<cv::Point2f>(armor.corners.begin(), armor.corners.end()));
  };
  const auto a = box(first);
  const auto b = box(second);
  const double intersection = (a & b).area();
  const double union_area = a.area() + b.area() - intersection;
  return union_area > 0 ? intersection / union_area : 0;
}

std::vector<training::Armor> append_distinct(std::vector<training::Armor> original,
                                            std::vector<training::Armor> extra) {
  std::stable_sort(extra.begin(), extra.end(), [](const auto& first, const auto& second) {
    return first.confidence > second.confidence;
  });
  for (const auto& observation : extra) {
    const auto same_region = [&](const auto& accepted) { return box_overlap(observation, accepted) >= 0.35; };
    if (std::none_of(original.begin(), original.end(), same_region)) original.push_back(observation);
  }
  return original;
}

std::vector<training::Armor> detect_with_upsampling(const cv::Mat& image, bool only_when_empty) {
  auto original = detect_fused(image);
  if (only_when_empty && !original.empty()) return original;
  cv::Mat enlarged;
  cv::resize(image, enlarged, {}, 2, 2, cv::INTER_LINEAR);
  auto extra = detect_fused(enlarged);
  for (auto& observation : extra) {
    // Undo the pixel-center mapping used by resize.
    for (auto& point : observation.corners) {
      point = (point + cv::Point2f(.5f, .5f)) * .5f - cv::Point2f(.5f, .5f);
    }
  }
  return append_distinct(std::move(original), std::move(extra));
}

std::vector<training::Armor> detect_with_tiles(const cv::Mat& image, bool only_when_empty) {
  auto original = training::detect_pose(image);
  if (only_when_empty && !original.empty()) return original;
  const int width = (image.cols * 5 + 7) / 8;
  const int height = (image.rows * 5 + 7) / 8;
  if (width < 32 || height < 32) return original;
  std::vector<training::Armor> extra;
  for (const int y : {0, image.rows - height}) {
    for (const int x : {0, image.cols - width}) {
      const cv::Rect region(x, y, width, height);
      for (auto observation : training::detect_pose(image(region))) {
        const bool touches_boundary = std::any_of(observation.corners.begin(), observation.corners.end(),
            [width, height](const auto& point) {
              return point.x < 1 || point.y < 1 || point.x >= width - 1 || point.y >= height - 1;
            });
        if (touches_boundary) continue;
        for (auto& point : observation.corners) point += cv::Point2f(x, y);
        extra.push_back(observation);
      }
    }
  }
  return append_distinct(std::move(original), std::move(extra));
}

cv::Mat change_appearance(const cv::Mat& image, const std::string& condition) {
  cv::Mat changed;
  if (condition == "dim") image.convertTo(changed, -1, 0.45);
  else if (condition == "warm") {
    cv::transform(image, changed, cv::Matx33f(0.70f, 0, 0, 0, 1, 0, 0, 0, 1.25f));
  } else if (condition == "blur") {
    cv::blur(image, changed, cv::Size(9, 1));
  } else {
    return image;
  }
  return changed;
}

template <int GammaPercent>
cv::Mat brighten_crop(const cv::Mat& crop) {
  static const cv::Mat lookup = [] {
    cv::Mat values(1, 256, CV_8UC1);
    for (int i = 0; i < 256; ++i) {
      values.at<uchar>(0, i) = cv::saturate_cast<uchar>(255 * std::pow(i / 255.0, GammaPercent / 100.0));
    }
    return values;
  }();
  cv::Mat adjusted;
  cv::LUT(crop, lookup, adjusted);
  return adjusted;
}

cv::Mat equalize_crop_luminance(const cv::Mat& crop) {
  cv::Mat adjusted;
  cv::cvtColor(crop, adjusted, cv::COLOR_BGR2YCrCb);
  std::vector<cv::Mat> channels;
  cv::split(adjusted, channels);
  cv::createCLAHE(2.0, cv::Size(4, 4))->apply(channels[0], channels[0]);
  cv::merge(channels, adjusted);
  cv::cvtColor(adjusted, adjusted, cv::COLOR_YCrCb2BGR);
  return adjusted;
}

struct Comparison {
  double baseline_ms;
  double fused_ms;
  bool equal;
};

template <typename Detector>
auto timed_detection(Detector detect, const cv::Mat& image) {
  const auto start = std::chrono::steady_clock::now();
  auto output = detect(image);
  const double elapsed = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - start).count();
  return std::make_pair(std::move(output), elapsed);
}

bool same_detection(const training::Armor& lhs, const training::Armor& rhs) {
  return lhs.corners == rhs.corners && lhs.large_armor == rhs.large_armor &&
         lhs.class_id == rhs.class_id && lhs.confidence == rhs.confidence;
}

void write_armor(const training::Armor& armor) {
  std::cout << "{\"class_id\":" << armor.class_id << ",\"confidence\":" << armor.confidence
            << ",\"large\":" << (armor.large_armor ? "true" : "false") << ",\"corners\":[";
  for (std::size_t i = 0; i < armor.corners.size(); ++i) {
    const auto& point = armor.corners[i];
    std::cout << (i ? "," : "") << '[' << point.x << ',' << point.y << ']';
  }
  std::cout << "]}";
}

void write_frame(const std::string& path, double elapsed_ms,
                 const std::vector<training::Armor>& armors,
                 const std::vector<training::HybridObservation>& observations,
                 const Comparison* comparison = nullptr) {
  std::cout << "{\"image\":" << std::quoted(path) << ",\"elapsed_ms\":" << elapsed_ms
            << ",\"detections\":[";
  for (std::size_t i = 0; i < armors.size(); ++i) {
    if (i) std::cout << ',';
    write_armor(armors[i]);
  }
  std::cout << "],\"hybrid_observations\":[";
  for (std::size_t i = 0; i < observations.size(); ++i) {
    const auto& observation = observations[i];
    std::cout << (i ? "," : "") << "{\"proposal\":";
    write_armor(observation.proposal);
    std::cout << ",\"color_difference\":" << observation.blue_minus_red
              << ",\"crops\":" << observation.crops
              << ",\"predictions\":" << observation.predictions
              << ",\"same_color\":" << observation.same_color
              << ",\"overlapping\":" << observation.overlapping
              << ",\"class_id\":" << observation.class_id
              << ",\"confidence\":" << observation.confidence
              << ",\"margin\":" << observation.margin
              << ",\"outcome\":" << std::quoted(observation.outcome) << ",\"same_color_candidates\":[";
    for (std::size_t j = 0; j < observation.candidates.size(); ++j) {
      const auto& candidate = observation.candidates[j];
      const auto& bounds = candidate.bounds;
      std::cout << (j ? "," : "") << "{\"class_id\":" << candidate.class_id
                << ",\"confidence\":" << candidate.confidence << ",\"iou\":" << candidate.iou
                << ",\"smaller_box_overlap\":" << candidate.smaller_box_overlap
                << ",\"center_distance_px\":" << candidate.center_distance_px
                << ",\"bounds\":[" << bounds.x << ',' << bounds.y << ',' << bounds.width << ','
                << bounds.height << "]}";
    }
    std::cout << "]}";
  }
  std::cout << ']';
  if (comparison) {
    std::cout << ",\"comparison\":{\"baseline_ms\":" << comparison->baseline_ms
              << ",\"fused_ms\":" << comparison->fused_ms
              << ",\"equal\":" << (comparison->equal ? "true" : "false") << '}';
  }
  std::cout << "}\n";
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3 || argc > 4) {
    std::cerr << "Usage: dual_vision_replay <mode> <image-list> [plain|dim|warm|blur]\n"
                 "Modes: opencv, opencv-fused, opencv-compare, opencv-upsample, opencv-recover, "
                 "pose, pose-tiles, pose-recover, hybrid, hybrid-tight, "
                 "hybrid-fresh, hybrid-gamma, hybrid-gamma-light, hybrid-gamma-strong, hybrid-clahe\n";
    return 2;
  }
  const std::string mode(argv[1]);
  const std::string condition = argc == 4 ? argv[3] : "plain";
  const bool replay_hybrid = mode == "hybrid" || mode == "hybrid-tight" || mode == "hybrid-fresh" ||
                             mode == "hybrid-gamma" || mode == "hybrid-gamma-light" ||
                             mode == "hybrid-gamma-strong" || mode == "hybrid-clahe";
  if (mode != "opencv" && mode != "opencv-fused" && mode != "opencv-compare" &&
      mode != "opencv-upsample" && mode != "opencv-recover" &&
      mode != "pose" && mode != "pose-tiles" && mode != "pose-recover" && !replay_hybrid) {
    std::cerr << "Unknown offline replay mode: " << mode << '\n';
    return 2;
  }
  if (condition != "plain" && condition != "dim" && condition != "warm" && condition != "blur") {
    std::cerr << "Unknown offline image condition: " << condition << '\n';
    return 2;
  }
  training::HybridOptions hybrid_options;
  if (mode == "hybrid-tight") hybrid_options.crop_scales = {2.25, 1.75};
  hybrid_options.reuse_classification = mode == "hybrid" || mode == "hybrid-tight";
  if (mode == "hybrid-gamma") hybrid_options.prepare_crop = brighten_crop<65>;
  if (mode == "hybrid-gamma-light") hybrid_options.prepare_crop = brighten_crop<82>;
  if (mode == "hybrid-gamma-strong") hybrid_options.prepare_crop = brighten_crop<48>;
  if (mode == "hybrid-clahe") hybrid_options.prepare_crop = equalize_crop_luminance;
  std::ifstream input(argv[2]);
  if (!input) {
    std::cerr << "Cannot open image list: " << argv[2] << '\n';
    return 2;
  }
  cv::setNumThreads(2);
  std::cout << std::setprecision(10);
  std::string path;
  std::size_t frames = 0;
  try {
    while (std::getline(input, path)) {
      if (path.empty()) continue;
      const auto source = cv::imread(path, cv::IMREAD_COLOR);
      if (source.empty()) throw std::runtime_error("cannot read image: " + path);
      const cv::Mat image = change_appearance(source, condition);
      std::vector<training::HybridObservation> observations;
      if (mode == "opencv-compare") {
        std::pair<std::vector<training::Armor>, double> baseline, fused;
        if (frames % 2 == 0) {
          baseline = timed_detection(training::detect_opencv, image);
          fused = timed_detection(detect_fused, image);
        } else {
          fused = timed_detection(detect_fused, image);
          baseline = timed_detection(training::detect_opencv, image);
        }
        const Comparison comparison{baseline.second, fused.second,
            std::equal(baseline.first.begin(), baseline.first.end(), fused.first.begin(),
                       fused.first.end(), same_detection)};
        write_frame(path, baseline.second, baseline.first, observations, &comparison);
      } else {
        const auto result = timed_detection([&](const cv::Mat& frame) {
          if (mode == "opencv") return training::detect_opencv(frame);
          if (mode == "opencv-fused") return detect_fused(frame);
          if (mode == "opencv-upsample" || mode == "opencv-recover") {
            return detect_with_upsampling(frame, mode == "opencv-recover");
          }
          if (mode == "pose") return training::detect_pose(frame);
          if (mode == "pose-tiles" || mode == "pose-recover") return detect_with_tiles(frame, mode == "pose-recover");
          return training::detect_hybrid(frame, &observations, hybrid_options);
        }, image);
        write_frame(path, result.second, result.first, observations);
      }
      ++frames;
    }
  } catch (const std::exception& error) {
    std::cerr << path << ": " << error.what() << '\n';
    return 1;
  }
  if (!frames) {
    std::cerr << "No images listed\n";
    return 2;
  }
  return 0;
}
