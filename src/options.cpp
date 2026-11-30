// options.cpp -- command-line parsing for bin/vsearch. See options.h.
#include "options.h"

#include <cerrno>
#include <cstdlib>
#include <limits>
#include <string>

namespace vs {

const char* to_string(Mode m) { return m == Mode::RankPerNode ? "rank-per-node" : "rank-per-gpu"; }
const char* to_string(GatherMode g) { return g == GatherMode::Gather ? "gather" : "reduce"; }
const char* to_string(Backend b) { return b == Backend::Gpu ? "gpu" : "cpu"; }

std::string usage() {
  return "usage: vsearch --base FILE.fbin --query FILE.fbin [options]\n"
         "  --max-base N          use only the first N database rows\n"
         "  --max-query M         use only the first M queries\n"
         "  --gt FILE.ibin        ground truth: report recall@k\n"
         "  --k K                 neighbours per query (default 10)\n"
         "  --kernel v0..v4       distance kernel (default v0)\n"
         "  --topk t0..t2         top-k kernel (default t0)\n"
         "  --batch B             queries per tile (default 1024)\n"
         "  --chunk C             database rows per tile (default 1048576)\n"
         "  --streams 1|2         CUDA streams per GPU (default 1)\n"
         "  --mode rank-per-node|rank-per-gpu   (default rank-per-node)\n"
         "  --gpus-per-rank G     GPUs (OpenMP threads) per rank in rank-per-node mode (default 2)\n"
         "  --gather gather|reduce  MPI_Gather + merge, or MPI_Reduce with a custom MPI_Op\n"
         "  --backend gpu|cpu     cpu searches each shard with the CPU reference (testing)\n"
         "  --out-ids FILE.ibin   --out-dist FILE.fbin   write the results\n"
         "  --csv FILE            append one result row\n"
         "  --label TEXT  --experiment E2  --dataset NAME   CSV fields\n"
         "  --repeat R            timed runs, median reported (default 3)\n"
         "  --warmup W            untimed runs first (default 1)\n";
}

namespace {

bool parse_int64(const std::string& s, int64_t* out) {
  if (s.empty()) return false;
  char* end = nullptr;
  errno = 0;
  const long long v = std::strtoll(s.c_str(), &end, 10);
  if (errno != 0 || *end != '\0') return false;
  *out = v;
  return true;
}

bool parse_int(const std::string& s, int* out) {
  int64_t v = 0;
  if (!parse_int64(s, &v) || v < std::numeric_limits<int>::min() ||
      v > std::numeric_limits<int>::max())
    return false;
  *out = static_cast<int>(v);
  return true;
}

// "data/sift1m/base.fbin" -> "sift1m"; "base.fbin" -> "base"
std::string dataset_from_path(const std::string& path) {
  const size_t slash = path.find_last_of('/');
  if (slash != std::string::npos && slash > 0) {
    const size_t prev = path.find_last_of('/', slash - 1);
    const std::string dir = path.substr(prev == std::string::npos ? 0 : prev + 1,
                                        slash - (prev == std::string::npos ? 0 : prev + 1));
    if (!dir.empty() && dir != "." && dir != "..") return dir;
  }
  std::string file = slash == std::string::npos ? path : path.substr(slash + 1);
  const size_t dot = file.find_last_of('.');
  return dot == std::string::npos ? file : file.substr(0, dot);
}

}  // namespace

std::string parse_options(int argc, const char* const* argv, Options* out) {
  Options o;
  bool gpus_given = false;
  for (int i = 1; i < argc; ++i) {
    const std::string flag = argv[i];
    if (flag == "--help" || flag == "-h") {
      o.help = true;
      continue;
    }
    if (i + 1 >= argc) return "missing value after " + flag;
    const std::string v = argv[++i];
    auto bad = [&]() { return "bad value for " + flag + ": '" + v + "'"; };
    int iv = 0;
    int64_t lv = 0;
    if (flag == "--base") o.base = v;
    else if (flag == "--query") o.query = v;
    else if (flag == "--gt") o.gt = v;
    else if (flag == "--max-base") { if (!parse_int64(v, &lv) || lv < 1) return bad(); o.max_base = lv; }
    else if (flag == "--max-query") { if (!parse_int64(v, &lv) || lv < 1) return bad(); o.max_query = lv; }
    else if (flag == "--k") { if (!parse_int(v, &iv) || iv < 1 || iv > kMaxK) return bad() + " (1.." + std::to_string(kMaxK) + ")"; o.search.k = iv; }
    else if (flag == "--kernel") { if (!parse_kernel(v, &o.search.kernel)) return bad() + " (v0..v4)"; }
    else if (flag == "--topk") { if (!parse_topk(v, &o.search.topk)) return bad() + " (t0..t2)"; }
    else if (flag == "--batch") { if (!parse_int(v, &iv) || iv < 1) return bad(); o.search.query_batch = iv; }
    else if (flag == "--chunk") { if (!parse_int(v, &iv) || iv < 1) return bad(); o.search.base_chunk = iv; }
    else if (flag == "--streams") { if (!parse_int(v, &iv) || iv < 1 || iv > 2) return bad() + " (1 or 2)"; o.search.n_streams = iv; }
    else if (flag == "--mode") {
      if (v == "rank-per-node") o.mode = Mode::RankPerNode;
      else if (v == "rank-per-gpu") o.mode = Mode::RankPerGpu;
      else return bad() + " (rank-per-node or rank-per-gpu)";
    }
    else if (flag == "--gpus-per-rank") { if (!parse_int(v, &iv) || iv < 1 || iv > 64) return bad(); o.gpus_per_rank = iv; gpus_given = true; }
    else if (flag == "--gather") {
      if (v == "gather") o.gather = GatherMode::Gather;
      else if (v == "reduce") o.gather = GatherMode::Reduce;
      else return bad() + " (gather or reduce)";
    }
    else if (flag == "--backend") {
      if (v == "gpu") o.backend = Backend::Gpu;
      else if (v == "cpu") o.backend = Backend::Cpu;
      else return bad() + " (gpu or cpu)";
    }
    else if (flag == "--out-ids") o.out_ids = v;
    else if (flag == "--out-dist") o.out_dist = v;
    else if (flag == "--csv") o.csv = v;
    else if (flag == "--label") o.label = v;
    else if (flag == "--experiment") o.experiment = v;
    else if (flag == "--dataset") o.dataset = v;
    else if (flag == "--repeat") { if (!parse_int(v, &iv) || iv < 1) return bad(); o.repeat = iv; }
    else if (flag == "--warmup") { if (!parse_int(v, &iv) || iv < 0) return bad(); o.warmup = iv; }
    else return "unknown option " + flag;
  }
  if (o.help) {
    *out = o;
    return "";
  }
  if (o.base.empty()) return "--base is required";
  if (o.query.empty()) return "--query is required";
  if (o.mode == Mode::RankPerGpu) {
    // One GPU per rank by definition; an explicit --gpus-per-rank must say 1.
    if (gpus_given && o.gpus_per_rank != 1)
      return "rank-per-gpu mode uses one GPU per rank (--gpus-per-rank must be 1)";
    o.gpus_per_rank = 1;
  }
  if (o.dataset.empty()) o.dataset = dataset_from_path(o.base);
  *out = o;
  return "";
}

}  // namespace vs
