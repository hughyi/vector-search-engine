// dimension.cpp -- bin/e1_dim (CPU) and bin/e1_dim_gpu: pair distances in d dimensions.
//
// For uniform random points (--uniform: one data set per dimension) or a
// random sample of a real data set (--data FILE.fbin), it computes the
// histogram of all pair distances (pdf.cu in d dimensions, on the CPU or the
// GPU) and reads from it
//   - distance concentration: the spread std/mean of the pair distance
//   - the correlation (intrinsic) dimension D: C(r) ~ r^D at small r
// and, from the k nearest neighbours of separate query points, the
// Levina-Bickel local dimension.
//
//   bin/e1_dim --uniform [--dims 2-24,32,48,64,96,128]
//   bin/e1_dim --data base.fbin --name SIFT1M
//   common: [--n 10000] [--seeds 596-598] [--queries 512] [--lb-k 8,16,32]
//           [--nbins 16384] [--fit 1e-4,1e-2] [--device cpu|gpu] [--check]
//           [--out bench/results/e1]
// Appends to OUT_pairs.csv, OUT_pair_hist.csv (first seed only) and
// OUT_local_dim.csv. hist_seconds is the wall time of the histogram call; on
// the GPU it includes the allocation and the copies (and, for the first data
// set, starting CUDA).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "e1.h"
#include "io.h"

namespace {

const char* kUsage =
    "usage: e1_dim --uniform [--dims 2-24,32,48,64,96,128]\n"
    "       e1_dim --data FILE.fbin --name NAME\n"
    "  common: [--n 10000] [--seeds 596-598] [--queries 512] [--lb-k 8,16,32]\n"
    "          [--nbins 16384] [--fit 1e-4,1e-2] [--device cpu|gpu] [--check]\n"
    "          [--out bench/results/e1]\n";

const char* kPairsHeader =
    "dataset,dimension,seed,n,pairs,mean_distance,std_over_mean,corr_dim,fit_c_lo,fit_c_hi,"
    "fit_r_lo,fit_r_hi,device,hist_seconds";
const char* kHistHeader = "dataset,dimension,r_over_mean_lo,r_over_mean_hi,density";
const char* kLocalHeader =
    "dataset,dimension,seed,reference_n,query_n,k,local_dimension,zero_distance_pairs";

struct Args {
  bool uniform = false;
  std::string data, name;
  std::vector<int> dims = e1::parse_int_list("2-24,32,48,64,96,128");
  std::vector<int> seeds = {596, 597, 598};
  std::vector<int> lb_k = {8, 16, 32};
  int n = 10000, queries = 512, nbins = 16384;
  double c_lo = 1e-4, c_hi = 1e-2;
  std::string device = "cpu", out = "bench/results/e1";
  bool check = false;
};

std::string fmt(const char* f, double v) {
  char b[64];
  std::snprintf(b, sizeof b, f, v);
  return b;
}

// n + nq distinct rows of a data set, chosen by a seeded partial shuffle.
std::vector<float> sample_rows(const vs::HostMatrix<float>& all, int64_t need, uint64_t seed) {
  const int64_t total = all.n;
  VS_REQUIRE(need <= total, "the data set has only " + std::to_string(total) + " rows");
  std::vector<int64_t> idx(static_cast<size_t>(total));
  for (int64_t i = 0; i < total; ++i) idx[i] = i;
  const uint64_t key = e1::stream_key(seed, 7);
  for (int64_t i = 0; i < need; ++i) {
    const int64_t j = i + static_cast<int64_t>(e1::splitmix64(key + i) % static_cast<uint64_t>(total - i));
    std::swap(idx[i], idx[j]);
  }
  const int d = all.d;
  std::vector<float> out(static_cast<size_t>(need) * d);
  for (int64_t r = 0; r < need; ++r)
    std::copy(all.data.begin() + idx[r] * d, all.data.begin() + (idx[r] + 1) * d, out.begin() + r * d);
  return out;
}

void run(const Args& a, const std::string& dataset, int d, int seed, bool first_seed,
         const std::vector<float>& points) {
  const float* x = points.data();             // first a.n rows: the sample
  const float* q = x + static_cast<int64_t>(a.n) * d;  // next a.queries rows
  const double r_max = e1::distance_upper_bound(x, a.n, d);
  const float inv_width = static_cast<float>(a.nbins / r_max);
  const double width = 1.0 / static_cast<double>(inv_width);

  std::vector<uint64_t> hist(static_cast<size_t>(a.nbins), 0);
  const double t0 = vs::wall_seconds();
  if (a.device == "gpu") e1::pair_hist_gpu(x, a.n, d, inv_width, a.nbins, hist.data());
  else e1::pair_hist_cpu(x, a.n, d, inv_width, a.nbins, hist.data());
  const double seconds = vs::wall_seconds() - t0;
  if (a.check && a.device == "gpu") {
    std::vector<uint64_t> cpu(static_cast<size_t>(a.nbins), 0);
    e1::pair_hist_cpu(x, a.n, d, inv_width, a.nbins, cpu.data());
    VS_REQUIRE(cpu == hist, "GPU pair histogram differs from the CPU one (" + dataset + ", d=" +
                                std::to_string(d) + ")");
    std::printf("[e1_dim] check: GPU histogram equals the CPU histogram (%s, d=%d)\n", dataset.c_str(), d);
  }

  const e1::HistSummary s = e1::summarize(hist, width);
  VS_REQUIRE(s.pairs == static_cast<double>(a.n) * (a.n - 1) / 2, "histogram lost pairs");
  const e1::CorrDim cd = e1::correlation_dimension(hist, width, a.c_lo, a.c_hi);
  e1::append_csv(a.out + "_pairs.csv", kPairsHeader,
                 dataset + "," + std::to_string(d) + "," + std::to_string(seed) + "," +
                     std::to_string(a.n) + "," + fmt("%.0f", s.pairs) + "," + fmt("%.6g", s.mean) +
                     "," + fmt("%.6f", s.std / s.mean) + "," + fmt("%.4f", cd.D) + "," +
                     fmt("%g", a.c_lo) + "," + fmt("%g", a.c_hi) + "," + fmt("%.6g", cd.r_lo) +
                     "," + fmt("%.6g", cd.r_hi) + "," + a.device + "," + fmt("%.3f", seconds));

  if (first_seed) {  // distance distribution in units of the mean distance
    const double step = 0.02;
    const int nb = 150;  // r / mean in [0, 3)
    std::vector<double> coarse(nb, 0.0);
    for (size_t b = 0; b < hist.size(); ++b) {
      if (!hist[b]) continue;
      const double ratio = (static_cast<double>(b) + 0.5) * width / s.mean;
      coarse[std::min(nb - 1, static_cast<int>(ratio / step))] += static_cast<double>(hist[b]);
    }
    for (int c = 0; c < nb; ++c)
      e1::append_csv(a.out + "_pair_hist.csv", kHistHeader,
                     dataset + "," + std::to_string(d) + "," + fmt("%.2f", c * step) + "," +
                         fmt("%.2f", (c + 1) * step) + "," + fmt("%.6g", coarse[c] / (s.pairs * step)));
  }

  int64_t zeros = 0;
  const std::vector<double> lb = e1::levina_bickel(x, a.n, q, a.queries, d, a.lb_k, &zeros);
  for (size_t i = 0; i < lb.size(); ++i)
    e1::append_csv(a.out + "_local_dim.csv", kLocalHeader,
                   dataset + "," + std::to_string(d) + "," + std::to_string(seed) + "," +
                       std::to_string(a.n) + "," + std::to_string(a.queries) + "," +
                       std::to_string(a.lb_k[i]) + "," + fmt("%.4f", lb[i]) + "," +
                       std::to_string(zeros));
  std::printf("%-10s d=%3d seed=%d  spread=%.4f  corr_dim=%6.2f  local_dim(k=%d)=%6.2f  %s %.2f s\n",
              dataset.c_str(), d, seed, s.std / s.mean, cd.D, a.lb_k[lb.size() / 2],
              lb[lb.size() / 2], a.device.c_str(), seconds);
  std::fflush(stdout);
}

}  // namespace

int main(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    const std::string f = argv[i];
    if (f == "--help" || f == "-h") {
      std::fputs(kUsage, stdout);
      return 0;
    }
    if (f == "--uniform") { a.uniform = true; continue; }
    if (f == "--check") { a.check = true; continue; }
    VS_REQUIRE(i + 1 < argc, f + " needs a value\n" + kUsage);
    const std::string v = argv[++i];
    if (f == "--data") a.data = v;
    else if (f == "--name") a.name = v;
    else if (f == "--dims") a.dims = e1::parse_int_list(v);
    else if (f == "--seeds") a.seeds = e1::parse_int_list(v);
    else if (f == "--lb-k") a.lb_k = e1::parse_int_list(v);
    else if (f == "--n") a.n = std::stoi(v);
    else if (f == "--queries") a.queries = std::stoi(v);
    else if (f == "--nbins") a.nbins = std::stoi(v);
    else if (f == "--device") a.device = v;
    else if (f == "--out") a.out = v;
    else if (f == "--fit") {
      const size_t comma = v.find(',');
      VS_REQUIRE(comma != std::string::npos, "--fit takes C_LO,C_HI");
      a.c_lo = std::stod(v.substr(0, comma));
      a.c_hi = std::stod(v.substr(comma + 1));
    } else VS_FATAL("unknown flag " + f + "\n" + kUsage);
  }
  VS_REQUIRE(a.uniform != !a.data.empty(), "give either --uniform or --data FILE\n" + std::string(kUsage));
  VS_REQUIRE(a.device == "cpu" || a.device == "gpu", "--device is cpu or gpu");
  VS_REQUIRE(a.device == "cpu" || e1::pair_hist_gpu_available(),
             "--device gpu: no GPU in this build or on this machine");
  VS_REQUIRE(a.n >= 2 && a.queries >= 1 && a.nbins >= 16, "bad --n, --queries or --nbins");

  if (a.uniform) {
    for (int d : a.dims)
      for (size_t s = 0; s < a.seeds.size(); ++s) {
        std::vector<float> pts(static_cast<size_t>(a.n + a.queries) * d);
        e1::uniform_points(a.seeds[s], 1000 + static_cast<uint64_t>(d), a.n + a.queries, d, pts.data());
        run(a, "Uniform", d, a.seeds[s], s == 0, pts);
      }
  } else {
    VS_REQUIRE(!a.name.empty(), "--data needs --name (the dataset column of the CSV)");
    const vs::HostMatrix<float> all = vs::read_fbin(a.data);
    for (size_t s = 0; s < a.seeds.size(); ++s)
      run(a, a.name, all.d, a.seeds[s], s == 0, sample_rows(all, a.n + a.queries, a.seeds[s]));
  }
  return 0;
}
