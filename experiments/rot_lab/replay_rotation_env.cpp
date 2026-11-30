// Offline replay of the real C++ RotationEstimator on the exact observation stream the
// online runtime fed it (see extract_observations.py).  This is the only sanctioned
// offline A/B path for the rotation estimator: it links src/rotation_model.cpp directly,
// never re-implements the fitting logic in Python.
//
// Usage:
//   replay_rotation_env OBS.txt --params PARAMS.txt --out ESTIMATES.csv
//                      [--predict-grid 0:0.5:0.05] [--predict FILE] [--latch 0.45]
//
// Outputs:
//   ESTIMATES.csv  one row per observation:
//     obs,t,valid,omega,radius,phase,anchor_t,phase_residual,lateral_residual,samples,
//     slots,size,reason,cx,cy,cz,los_x,los_y,lat_x,lat_y,h0,h1,h2,h3,last_slot
//   PREDICT.csv (with --predict-grid/--predict):
//     obs,t,dt,best_slot,cx,cy,cz,facing
//   For --predict, the input is "query_t dt" lines; the estimate used is the most recent
//   observation with obs_t <= query_t (same staleness rule as the runtime).
#include "rotation_model.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

namespace {
struct EstimateRow {
  double t = 0.0;
  training::RotationEstimate est;
  bool valid = false;
  std::string reason;
  std::size_t size = 0;
  int last_slot = 0;
};

std::string sanitize(const std::string& text) {
  std::string out = text.empty() ? "-" : text;
  for (char& c : out)
    if (static_cast<unsigned char>(c) < 0x20 || c == ',' || c == '"' || c == '\\') c = ' ';
  return out;
}

void write_row(std::FILE* fh, std::size_t index, const EstimateRow& row) {
  const auto& e = row.est;
  std::fprintf(fh,
               "%zu,%.9f,%d,%.6f,%.6f,%.6f,%.9f,%.6f,%.6f,%d,%d,%zu,%s,"
               "%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.6f,%.6f,%.6f,%.6f,%d\n",
               index, row.t, row.valid ? 1 : 0, e.omega, e.radius, e.phase, e.anchor_t,
               e.phase_residual, e.lateral_residual, e.samples, e.slots_seen, row.size,
               row.reason.c_str(), e.center.x(), e.center.y(), e.center.z(), e.los.x(),
               e.los.y(), e.lateral.x(), e.lateral.y(), e.height[0], e.height[1], e.height[2],
               e.height[3], row.last_slot);
}

const EstimateRow* latest_at(const std::vector<EstimateRow>& rows, double query_t) {
  // rows are strictly increasing in t
  if (rows.empty()) return nullptr;
  std::size_t lo = 0, hi = rows.size();
  while (lo < hi) {
    const std::size_t mid = (lo + hi) / 2;
    if (rows[mid].t <= query_t) lo = mid + 1;
    else hi = mid;
  }
  if (lo == 0) return nullptr;
  return &rows[lo - 1];
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s OBS.txt --params P.txt --out E.csv [--predict-grid a:b:s]\n",
                 argv[0]);
    return 2;
  }
  std::string obs_path = argv[1];
  std::string params_path, out_path, predict_path, grid_spec;
  std::vector<double> dt_grid;
  double latch = -1.0;
  for (int i = 2; i < argc; ++i) {
    const std::string flag = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "missing value for %s\n", flag.c_str());
        std::exit(2);
      }
      return argv[++i];
    };
    if (flag == "--params") params_path = next();
    else if (flag == "--out") out_path = next();
    else if (flag == "--predict") predict_path = next();
    else if (flag == "--predict-grid") grid_spec = next();
    else if (flag == "--latch") latch = std::atof(next().c_str());
    else {
      std::fprintf(stderr, "unknown flag %s\n", flag.c_str());
      return 2;
    }
  }
  training::RotationParameters parameters;
  if (!params_path.empty()) {
    std::ifstream pf(params_path);
    std::string line;
    while (std::getline(pf, line)) {
      std::istringstream stream(line);
      std::string key;
      double value = 0.0;
      if (!(stream >> key >> value)) continue;
      if (key == "window_s") parameters.window_s = value;
      else if (key == "min_window_s") parameters.min_window_s = value;
      else if (key == "min_samples") parameters.min_samples = static_cast<int>(value);
      else if (key == "max_gap_s") parameters.max_gap_s = value;
      else if (key == "nominal_radius") parameters.nominal_radius = value;
      else if (key == "min_rate") parameters.min_rate = value;
      else if (key == "max_rate") parameters.max_rate = value;
      else if (key == "max_phase_residual_rad") parameters.max_phase_residual_rad = value;
      else if (key == "min_lateral_span_m") parameters.min_lateral_span_m = value;
      else if (key == "min_normal_azimuth_span_deg") parameters.min_normal_azimuth_span_deg = value;
      else if (key == "max_depth_deviation_m") parameters.max_depth_deviation_m = value;
      else if (key == "phase_max_lateral_ratio") parameters.phase_max_lateral_ratio = value;
      else if (key == "max_lateral_outlier_run") parameters.max_lateral_outlier_run = static_cast<int>(value);
      else if (key == "latch_s") parameters.latch_s = value;
    }
  }
  if (latch >= 0.0) parameters.latch_s = latch;
  training::RotationEstimator estimator;
  estimator.configure(parameters);

  std::vector<EstimateRow> rows;
  std::ifstream input(obs_path);
  if (!input) {
    std::fprintf(stderr, "cannot open %s\n", obs_path.c_str());
    return 2;
  }
  std::string line;
  double t, px, py, pz, nx, ny, nz;
  while (std::getline(input, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream stream(line);
    if (!(stream >> t >> px >> py >> pz >> nx >> ny >> nz)) continue;
    estimator.observe(t, {px, py, pz}, {nx, ny, nz});
    EstimateRow row;
    row.t = t;
    row.size = estimator.size();
    row.last_slot = estimator.last_slot();
    row.reason = sanitize(estimator.last_reason());
    if (const auto estimate = estimator.estimate(); estimate && estimate->valid) {
      row.valid = true;
      row.est = *estimate;
    }
    rows.push_back(row);
  }

  if (!out_path.empty()) {
    std::FILE* fh = std::fopen(out_path.c_str(), "w");
    if (fh == nullptr) {
      std::fprintf(stderr, "cannot write %s\n", out_path.c_str());
      return 2;
    }
    std::fprintf(fh,
                 "obs,t,valid,omega,radius,phase,anchor_t,phase_residual,lateral_residual,"
                 "samples,slots,size,reason,cx,cy,cz,los_x,los_y,lat_x,lat_y,h0,h1,h2,h3,last_slot\n");
    for (std::size_t i = 0; i < rows.size(); ++i) write_row(fh, i, rows[i]);
    std::fclose(fh);
  }

  // Prediction queries at fixed horizons after each observation's anchor time.
  if (!grid_spec.empty()) {
    double lo = 0.0, hi = 0.0, step = 0.1;
    std::sscanf(grid_spec.c_str(), "%lf:%lf:%lf", &lo, &hi, &step);
    if (!(step > 0.0)) step = 0.1;
    if (dt_grid.empty()) {
      for (double dt = lo; dt <= hi + 1e-12; dt += step) dt_grid.push_back(dt);
    }
    std::printf("grid");
    for (double dt : dt_grid) std::printf(" %.3f", dt);
    std::printf("\n");
  }
  if (!grid_spec.empty()) {
    std::printf("obs,t,dt,best_slot,cx,cy,cz,facing\n");
    for (std::size_t i = 0; i < rows.size(); ++i) {
      if (!rows[i].valid) continue;
      const auto& e = rows[i].est;
      for (double dt : dt_grid) {
        double facing = 0.0;
        const int slot = e.best_slot(dt, Eigen::Vector3d::Zero(), &facing);
        const Eigen::Vector3d center = e.slot_center(dt, slot);
        std::printf("%zu,%.9f,%.6f,%d,%.9f,%.9f,%.9f,%.6f\n", i, rows[i].t, dt, slot,
                    center.x(), center.y(), center.z(), facing);
      }
    }
  }

  if (!predict_path.empty()) {
    std::ifstream pf(predict_path);
    if (!pf) {
      std::fprintf(stderr, "cannot open %s\n", predict_path.c_str());
      return 2;
    }
    std::printf("query_t,dt,obs,t,best_slot,valid,cx,cy,cz,facing,omega,phase,anchor_t\n");
    while (std::getline(pf, line)) {
      std::istringstream stream(line);
      double query_t = 0.0, dt = 0.0;
      if (!(stream >> query_t >> dt)) continue;
      const EstimateRow* row = latest_at(rows, query_t);
      if (row == nullptr || !row->valid) {
        std::printf("%.9f,%.6f,-1,-1,0,0,0,0,0,0,0,0,0\n", query_t, dt);
        continue;
      }
      const auto& e = row->est;
      // Runtime semantics: prediction horizon counted from the estimate anchor.
      const double from_anchor = (query_t - e.anchor_t) + dt;
      double facing = 0.0;
      const int slot = e.best_slot(from_anchor, Eigen::Vector3d::Zero(), &facing);
      const Eigen::Vector3d center = e.slot_center(from_anchor, slot);
      std::size_t obs_index = static_cast<std::size_t>(row - rows.data());
      std::printf("%.9f,%.6f,%zu,%.9f,%d,1,%.9f,%.9f,%.9f,%.6f,%.6f,%.6f,%.9f\n",
                  query_t, dt, obs_index, row->t, slot, center.x(), center.y(), center.z(),
                  facing, e.omega, e.phase, e.anchor_t);
    }
  }
  return 0;
}
