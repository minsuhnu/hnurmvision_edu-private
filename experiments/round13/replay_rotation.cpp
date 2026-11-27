// 离线复算整车旋转估计：输入 "t px py pz nx ny nz" 文本（每帧一行，参考系板心+法线），
// 按实时同样的窗口/参数逐帧喂入 RotationEstimator，输出每帧的估计结果。
// 用法：replay_rotation OBSERVATIONS.txt [--window-ms 1200] [--print-every 60]
#include "rotation_model.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "Usage: %s OBSERVATIONS.txt [--window-ms N] [--print-every N]\n", argv[0]);
    return 2;
  }
  training::RotationParameters parameters;
  int print_every = 60;
  for (int i = 2; i + 1 < argc; ++i) {
    const std::string flag = argv[i];
    if (flag == "--window-ms") parameters.window_s = std::atof(argv[++i]) / 1000.0;
    else if (flag == "--min-window-ms") parameters.min_window_s = std::atof(argv[++i]) / 1000.0;
    else if (flag == "--phase-res") parameters.max_phase_residual_rad = std::atof(argv[++i]);
    else if (flag == "--normal-span-deg") parameters.min_normal_azimuth_span_deg = std::atof(argv[++i]);
    else if (flag == "--min-span") parameters.min_lateral_span_m = std::atof(argv[++i]);
    else if (flag == "--min-samples") parameters.min_samples = std::atoi(argv[++i]);
    else if (flag == "--max-gap") parameters.max_gap_s = std::atof(argv[++i]);
    else if (flag == "--depth-dev") parameters.max_depth_deviation_m = std::atof(argv[++i]);
    else if (flag == "--lateral-ratio") parameters.phase_max_lateral_ratio = std::atof(argv[++i]);
    else if (flag == "--outlier-run") parameters.max_lateral_outlier_run = std::atoi(argv[++i]);
    else if (flag == "--latch") parameters.latch_s = std::atof(argv[++i]);
    else if (flag == "--print-every") print_every = std::atoi(argv[++i]);
  }
  std::string valid_csv;
  for (int i = 2; i + 1 < argc; ++i) {
    if (std::string(argv[i]) == "--valid-csv") valid_csv = argv[++i];
  }
  std::FILE* csv = nullptr;
  if (!valid_csv.empty()) csv = std::fopen(valid_csv.c_str(), "w");
  training::RotationEstimator estimator;
  estimator.configure(parameters);
  std::ifstream input(argv[1]);
  if (!input) {
    std::fprintf(stderr, "cannot open %s\n", argv[1]);
    return 2;
  }
  std::string line;
  int index = 0, valid = 0, fed = 0;
  double last_print = -1e9;
  while (std::getline(input, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream stream(line);
    double t, px, py, pz, nx, ny, nz;
    if (!(stream >> t >> px >> py >> pz >> nx >> ny >> nz)) continue;
    estimator.observe(t, {px, py, pz}, {nx, ny, nz});
    ++fed;
    const auto estimate = estimator.estimate();
    const bool ok = estimate && estimate->valid;
    if (ok) ++valid;
    if (csv != nullptr)
      std::fprintf(csv, "%.6f %d %.5f\n", t, ok ? 1 : 0,
                   ok ? estimate->omega : 0.0);
    if (ok && (t - last_print >= 0.25 || t - last_print < 0)) {
      std::printf("t=%.3f valid omega=%.3f radius=%.3f center=(%.3f,%.3f,%.3f) los=(%.2f,%.2f) "
                  "phase=%.3f slots=%d n=%zu phase_res=%.3f span=%.3f\n",
                  t, estimate->omega, estimate->radius, estimate->center.x(), estimate->center.y(),
                  estimate->center.z(), estimate->los.x(), estimate->los.y(), estimate->phase,
                  estimate->slots_seen, estimator.size(), estimate->phase_residual,
                  estimate->lateral_residual);
      last_print = t;
    }
    if (print_every > 0 && (++index % print_every) == 0 && !ok)
      std::printf("t=%.3f INVALID (%s)\n", t, estimator.debug_string().c_str());
  }
  if (csv != nullptr) std::fclose(csv);
  std::printf("fed=%d valid=%d (%.1f%%)\n", fed, valid, fed ? 100.0 * valid / fed : 0.0);
  return 0;
}
