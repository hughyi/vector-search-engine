// pairs.cpp -- pair-distance histogram (pdf.cu in d dimensions) on the CPU,
// and the dimension estimates read from it.
#include <algorithm>
#include <cmath>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "cpu_ref.h"
#include "e1.h"

namespace e1 {

void pair_hist_cpu(const float* x, int64_t n, int d, float inv_width, int nbins, uint64_t* hist) {
#ifdef _OPENMP
  const int nthreads = omp_get_max_threads();
#else
  const int nthreads = 1;
#endif
  // [CSCI596: hpi.c/hmd.c data privatization] every thread fills its own
  // histogram, allocated separately by that thread (no shared array of
  // counters, so no race and no false sharing); merged in thread order.
  std::vector<std::vector<uint64_t>> priv(static_cast<size_t>(nthreads));
#pragma omp parallel
  {
#ifdef _OPENMP
    const int tid = omp_get_thread_num();
#else
    const int tid = 0;
#endif
    std::vector<uint64_t>& h = priv[tid];
    h.assign(static_cast<size_t>(nbins), 0);
    // Row i has n-1-i pairs (a triangle), so equal static chunks would leave
    // the first threads with most of the work: dynamic chunks balance it.
#pragma omp for schedule(dynamic, 16)
    for (int64_t i = 0; i < n; ++i) {
      const float* xi = x + i * d;
      for (int64_t j = i + 1; j < n; ++j) ++h[dist_bin(sq_dist_fma(xi, x + j * d, d), inv_width, nbins)];
    }
  }
  for (const auto& h : priv)
    for (int b = 0; b < nbins && !h.empty(); ++b) hist[b] += h[b];
}

double distance_upper_bound(const float* x, int64_t n, int d) {
  std::vector<double> c(static_cast<size_t>(d), 0.0);
  for (int64_t i = 0; i < n; ++i)
    for (int t = 0; t < d; ++t) c[t] += x[i * d + t];
  for (double& v : c) v /= static_cast<double>(n);
  double far = 0.0;
  for (int64_t i = 0; i < n; ++i) {
    double s = 0.0;
    for (int t = 0; t < d; ++t) s += (x[i * d + t] - c[t]) * (x[i * d + t] - c[t]);
    far = std::max(far, s);
  }
  VS_REQUIRE(std::isfinite(far), "the data contain NaN or infinite values");
  // Triangle inequality: |x_i - x_j| <= |x_i - c| + |x_j - c|. The padding
  // covers float rounding in sq_dist_fma.
  return 2.0 * std::sqrt(far) * (1.0 + 1e-5) + 1e-30;
}

HistSummary summarize(const std::vector<uint64_t>& hist, double width) {
  HistSummary s;
  double sum = 0.0, sum2 = 0.0;
  for (size_t b = 0; b < hist.size(); ++b) {
    const double r = (static_cast<double>(b) + 0.5) * width, c = static_cast<double>(hist[b]);
    s.pairs += c;
    sum += c * r;
    sum2 += c * r * r;
  }
  if (s.pairs > 0) {
    s.mean = sum / s.pairs;
    s.std = std::sqrt(std::max(0.0, sum2 / s.pairs - s.mean * s.mean));
  }
  return s;
}

CorrDim correlation_dimension(const std::vector<uint64_t>& hist, double width, double c_lo,
                              double c_hi) {
  VS_REQUIRE(0 < c_lo && c_lo < c_hi && c_hi < 1, "fit range needs 0 < c_lo < c_hi < 1");
  // cum[b] = pairs closer than the bin edge r_b = b * width.
  std::vector<double> cum(hist.size() + 1, 0.0);
  for (size_t b = 0; b < hist.size(); ++b) cum[b + 1] = cum[b] + static_cast<double>(hist[b]);
  const double pairs = cum.back();
  VS_REQUIRE(pairs > 0, "empty histogram");
  // Points evenly spaced in log C; r where C(r) crosses each, linear within a bin.
  const int npts = 16;
  std::vector<double> lx, ly;
  size_t b = 1;
  for (int p = 0; p < npts; ++p) {
    const double c = c_lo * std::pow(c_hi / c_lo, static_cast<double>(p) / (npts - 1));
    const double target = c * pairs;
    while (b < cum.size() && cum[b] < target) ++b;
    if (b >= cum.size()) break;
    const double r = width * (static_cast<double>(b - 1) + (target - cum[b - 1]) / (cum[b] - cum[b - 1]));
    if (r <= 0) continue;
    lx.push_back(std::log(r));
    ly.push_back(std::log(c));
  }
  VS_REQUIRE(lx.size() >= 2, "too few pairs in the fit range");
  const double n = static_cast<double>(lx.size());
  double mx = 0, my = 0;
  for (size_t i = 0; i < lx.size(); ++i) mx += lx[i] / n, my += ly[i] / n;
  double sxy = 0, sxx = 0;
  for (size_t i = 0; i < lx.size(); ++i) {
    sxy += (lx[i] - mx) * (ly[i] - my);
    sxx += (lx[i] - mx) * (lx[i] - mx);
  }
  CorrDim cd;
  cd.D = sxx > 0 ? sxy / sxx : 0.0;
  cd.r_lo = std::exp(lx.front());
  cd.r_hi = std::exp(lx.back());
  return cd;
}

std::vector<double> levina_bickel(const float* ref, int64_t nref, const float* queries, int nq,
                                  int d, const std::vector<int>& ks, int64_t* zero_pairs) {
  VS_REQUIRE(!ks.empty() && *std::min_element(ks.begin(), ks.end()) >= 3,
             "Levina-Bickel needs k >= 3");
  const int kmax = *std::max_element(ks.begin(), ks.end());
  const int extra = 16;  // room to skip duplicates of the query
  const int kreq = static_cast<int>(std::min<int64_t>(nref, kmax + extra));
  VS_REQUIRE(kreq >= kmax, "too few reference points for k = " + std::to_string(kmax));
  std::vector<float> dist(static_cast<size_t>(nq) * kreq);
  std::vector<int32_t> ids(static_cast<size_t>(nq) * kreq);
  vs::cpu_knn(ref, nref, queries, nq, d, kreq, dist.data(), ids.data());

  std::vector<double> sum(ks.size(), 0.0);
  int64_t zeros = 0;
  std::vector<double> radius(static_cast<size_t>(kmax));
  for (int q = 0; q < nq; ++q) {
    int have = 0;
    for (int r = 0; r < kreq && have < kmax; ++r) {
      const float s = dist[static_cast<size_t>(q) * kreq + r];
      if (s <= 0.0f) {
        ++zeros;
        continue;
      }
      radius[have++] = std::sqrt(static_cast<double>(s));
    }
    VS_REQUIRE(have == kmax, "query " + std::to_string(q) + " has too many duplicate neighbours");
    for (size_t i = 0; i < ks.size(); ++i) {
      const int k = ks[i];
      double logs = 0.0;
      for (int j = 0; j < k - 1; ++j) logs += std::log(radius[k - 1] / radius[j]);
      VS_REQUIRE(logs > 0, "degenerate neighbourhood (all k distances equal)");
      sum[i] += (k - 2) / logs;
    }
  }
  if (zero_pairs) *zero_pairs = zeros;
  for (double& v : sum) v /= nq;
  return sum;
}

}  // namespace e1
