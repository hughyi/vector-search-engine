// options.h -- command-line options of the engine (bin/vsearch).
//
// [CSCI596: hmdarg.c] Every parameter is a flag, so scaling runs change the
// command line, not the code.
#pragma once

#include <cstdint>
#include <string>

#include "search_gpu.h"

namespace vs {

enum class Mode { RankPerNode, RankPerGpu };
enum class GatherMode { Gather, Reduce };
enum class Backend { Gpu, Cpu };

struct Options {
  std::string base, query, gt;   // fbin / fbin / ibin
  int64_t max_base = -1;         // use only the first rows (-1: all)
  int64_t max_query = -1;
  SearchParams search;           // k, batch, chunk, kernel, top-k, streams
  Mode mode = Mode::RankPerNode;
  int gpus_per_rank = 2;         // OpenMP threads (one per GPU) per MPI rank
  GatherMode gather = GatherMode::Gather;
  Backend backend = Backend::Gpu;
  std::string out_ids, out_dist;  // results (ibin / fbin), optional
  std::string csv, label, experiment, dataset;
  int repeat = 3;  // timed runs; the report uses their median
  int warmup = 1;  // untimed runs before them
  bool help = false;
};

// Parses argv[1..argc-1]. Returns "" on success, otherwise an error message
// (nothing is printed). Fills defaults, e.g. dataset = the base file's folder.
std::string parse_options(int argc, const char* const* argv, Options* out);
std::string usage();

const char* to_string(Mode m);
const char* to_string(GatherMode g);
const char* to_string(Backend b);

}  // namespace vs
