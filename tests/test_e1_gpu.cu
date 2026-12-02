// test_e1_gpu.cu -- the CUDA pair histogram (pdf.cu in d dimensions) must
// equal the CPU histogram count for count. Sizes that are not multiples of
// the block decomposition exercise the "last block takes the remainder" rule.
#include <cstdio>
#include <vector>

#include "../e1/e1.h"
#include "test_util.h"

using namespace vs_test;

int main() {
  Reporter R("test_e1_gpu");
  if (!e1::pair_hist_gpu_available()) {
    std::printf("no GPU\n");
    return 1;
  }
  struct Case { int n, d, nbins; };
  for (const Case c : {Case{2, 3, 64}, Case{1000, 3, 1024}, Case{3001, 17, 4096},
                       Case{2049, 128, 16384}, Case{20001, 8, 16384}}) {
    std::vector<float> x(static_cast<size_t>(c.n) * c.d);
    e1::uniform_points(77, c.d, c.n, c.d, x.data());
    const double r_max = e1::distance_upper_bound(x.data(), c.n, c.d);
    const float inv = static_cast<float>(c.nbins / r_max);
    std::vector<uint64_t> cpu(c.nbins, 0), gpu(c.nbins, 0);
    e1::pair_hist_cpu(x.data(), c.n, c.d, inv, c.nbins, cpu.data());
    e1::pair_hist_gpu(x.data(), c.n, c.d, inv, c.nbins, gpu.data());
    uint64_t total = 0, diff = 0;
    for (int b = 0; b < c.nbins; ++b) {
      total += gpu[b];
      diff += cpu[b] > gpu[b] ? cpu[b] - gpu[b] : gpu[b] - cpu[b];
    }
    EXPECT(R, total == static_cast<uint64_t>(c.n) * (c.n - 1) / 2, "n=%d d=%d: %llu pairs", c.n, c.d,
           static_cast<unsigned long long>(total));
    EXPECT(R, diff == 0, "n=%d d=%d: GPU and CPU histograms differ by %llu counts", c.n, c.d,
           static_cast<unsigned long long>(diff));
  }
  return R.finish();
}
