// results_csv.h -- one CSV row per engine run; every plot reads these files.
#pragma once

#include <cstdint>
#include <string>

namespace vs {

struct CsvRow {
  std::string label, experiment, dataset;
  int64_t nb = 0, nq = 0;
  int d = 0, k = 0;
  std::string kernel, topk;
  int batch = 0, chunk = 0, streams = 1;
  std::string mode;
  int nodes = 0, gpus = 0;
  std::string gather;
  int repeat = 0;
  double t_total_s = 0, t_compute_s = 0, t_comm_s = 0, t_max_rank_s = 0;
  double qps = 0;
  double recall_at_k = -1;  // < 0: no ground truth, written as an empty field
  double gflops = 0, gbps = 0;
  std::string gpu_name;
};

// The header line (no newline) and one data line (no newline).
std::string csv_header();
std::string csv_line(const CsvRow& r);

// Appends r to path, writing the header first if the file is new or empty.
// Not safe for jobs running at the same time: give each job its own file
// (e.g. with the Slurm job id in the name) and concatenate them afterwards.
// Throws std::runtime_error if the file starts with a different header (an
// old schema), so rows never end up under the wrong columns.
void append_csv_row(const std::string& path, const CsvRow& r);

}  // namespace vs
