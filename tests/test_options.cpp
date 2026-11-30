// test_options.cpp -- command-line parsing of bin/vsearch.
#include <string>
#include <vector>

#include "options.h"
#include "test_util.h"

using namespace vs;
using namespace vs_test;

namespace {

// Parses a command line given as a list of words (argv[0] added here).
std::string parse(std::vector<std::string> words, Options* o) {
  words.insert(words.begin(), "vsearch");
  std::vector<const char*> argv;
  for (const std::string& w : words) argv.push_back(w.c_str());
  return parse_options(static_cast<int>(argv.size()), argv.data(), o);
}

bool fails(const std::vector<std::string>& words, const std::string& needle) {
  Options o;
  const std::string err = parse(words, &o);
  return !err.empty() && err.find(needle) != std::string::npos;
}

}  // namespace

int main() {
  Reporter R("test_options");
  const std::vector<std::string> need = {"--base", "data/sift1m/base.fbin", "--query", "q.fbin"};

  {  // defaults
    Options o;
    EXPECT(R, parse(need, &o).empty(), "minimal command line rejected");
    EXPECT(R, o.search.k == 10 && o.search.query_batch == 1024 && o.search.base_chunk == 1 << 20,
           "search defaults");
    EXPECT(R, o.search.kernel == KernelVer::V0 && o.search.topk == TopkVer::T0, "kernel defaults");
    EXPECT(R, o.mode == Mode::RankPerNode && o.gpus_per_rank == 2, "mode defaults");
    EXPECT(R, o.gather == GatherMode::Gather && o.backend == Backend::Gpu, "gather/backend defaults");
    EXPECT(R, o.repeat == 3 && o.warmup == 1 && o.max_base == -1 && o.max_query == -1,
           "run defaults");
    EXPECT(R, o.dataset == "sift1m", "dataset from the base path: got '%s'", o.dataset.c_str());
  }
  {  // every flag
    Options o;
    std::vector<std::string> w = need;
    for (const char* x : {"--max-base", "199999", "--max-query", "500", "--gt", "gt.ibin", "--k",
                          "100", "--kernel", "v3", "--topk", "t2", "--batch", "77", "--chunk",
                          "9999", "--streams", "2", "--gather", "reduce", "--backend", "cpu",
                          "--out-ids", "o.ibin", "--out-dist", "o.fbin", "--csv", "r.csv",
                          "--label", "a,b", "--experiment", "E4", "--dataset", "deep10m",
                          "--repeat", "5", "--warmup", "0", "--gpus-per-rank", "4"})
      w.push_back(x);
    EXPECT(R, parse(w, &o).empty(), "full command line rejected");
    EXPECT(R, o.max_base == 199999 && o.max_query == 500 && o.gt == "gt.ibin", "sizes, gt");
    EXPECT(R, o.search.k == 100 && o.search.kernel == KernelVer::V3 &&
                  o.search.topk == TopkVer::T2 && o.search.query_batch == 77 &&
                  o.search.base_chunk == 9999 && o.search.n_streams == 2,
           "search flags");
    EXPECT(R, o.gather == GatherMode::Reduce && o.backend == Backend::Cpu && o.gpus_per_rank == 4,
           "engine flags");
    EXPECT(R, o.out_ids == "o.ibin" && o.out_dist == "o.fbin" && o.csv == "r.csv" &&
                  o.label == "a,b" && o.experiment == "E4" && o.dataset == "deep10m",
           "output flags");
    EXPECT(R, o.repeat == 5 && o.warmup == 0, "run flags");
  }
  {  // rank-per-gpu: one GPU per rank
    Options o;
    std::vector<std::string> w = need;
    w.insert(w.end(), {"--mode", "rank-per-gpu"});
    EXPECT(R, parse(w, &o).empty() && o.mode == Mode::RankPerGpu && o.gpus_per_rank == 1,
           "rank-per-gpu sets one GPU per rank");
    w.insert(w.end(), {"--gpus-per-rank", "1"});
    EXPECT(R, parse(w, &o).empty(), "rank-per-gpu with --gpus-per-rank 1 rejected");
    w.back() = "2";
    EXPECT(R, !parse(w, &o).empty(), "rank-per-gpu with --gpus-per-rank 2 accepted");
  }
  {  // --help needs nothing else
    Options o;
    EXPECT(R, parse({"--help"}, &o).empty() && o.help, "--help");
    EXPECT(R, usage().find("--base") != std::string::npos, "usage text");
  }
  {  // errors
    auto with = [&](std::vector<std::string> extra) {
      std::vector<std::string> w = need;
      w.insert(w.end(), extra.begin(), extra.end());
      return w;
    };
    EXPECT(R, fails({"--query", "q.fbin"}, "--base"), "missing --base");
    EXPECT(R, fails({"--base", "b.fbin"}, "--query"), "missing --query");
    EXPECT(R, fails(with({"--k"}), "missing value"), "flag without value");
    EXPECT(R, fails(with({"--bogus", "1"}), "unknown option"), "unknown flag");
    EXPECT(R, fails(with({"--k", "0"}), "--k"), "k = 0");
    EXPECT(R, fails(with({"--k", "1025"}), "--k"), "k > kMaxK");
    EXPECT(R, fails(with({"--k", "10x"}), "--k"), "trailing junk in a number");
    EXPECT(R, fails(with({"--kernel", "v9"}), "--kernel"), "bad kernel");
    EXPECT(R, fails(with({"--topk", "t3"}), "--topk"), "bad top-k");
    EXPECT(R, fails(with({"--mode", "per-node"}), "--mode"), "bad mode");
    EXPECT(R, fails(with({"--gather", "allgather"}), "--gather"), "bad gather");
    EXPECT(R, fails(with({"--backend", "tpu"}), "--backend"), "bad backend");
    EXPECT(R, fails(with({"--streams", "3"}), "--streams"), "3 streams");
    EXPECT(R, fails(with({"--batch", "-1"}), "--batch"), "negative batch");
    EXPECT(R, fails(with({"--chunk", "4294967296"}), "--chunk"), "chunk beyond int");
    EXPECT(R, fails(with({"--repeat", "0"}), "--repeat"), "zero repeats");
    EXPECT(R, fails(with({"--max-base", "0"}), "--max-base"), "zero rows");
  }
  return R.finish();
}
