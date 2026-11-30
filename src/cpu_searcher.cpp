// cpu_searcher.cpp -- the CPU backend of the engine: each shard is searched
// with the CPU reference. Kernel, top-k and tile settings are ignored.
#include <vector>

#include "cpu_ref.h"
#include "shard_searcher.h"

namespace vs {

namespace {

class CpuSearcher : public ShardSearcher {
 public:
  void load(const float* base, int64_t n, int d) override {
    base_.assign(base, base + n * d);
    n_ = n;
    d_ = d;
  }
  void search(const float* queries, int nq, const SearchParams& p, float* out_dist,
              int32_t* out_ids, Timings* t) override {
    const double w0 = wall_seconds();
    // Called from inside the engine's parallel region: cpu_knn's own
    // parallel region is nested, so each shard runs on its thread alone.
    cpu_knn(base_.data(), n_, queries, nq, d_, p.k, out_dist, out_ids);
    if (t) t->total_ms += (wall_seconds() - w0) * 1e3;
  }
  std::string device_name() const override { return "cpu"; }

 private:
  std::vector<float> base_;
  int64_t n_ = 0;
  int d_ = 0;
};

}  // namespace

std::unique_ptr<ShardSearcher> make_cpu_searcher() { return std::make_unique<CpuSearcher>(); }

}  // namespace vs
