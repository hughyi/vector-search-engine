// kmeans.cpp -- Lloyd's k-means for the IVF centroids (OpenMP). See ivf.h.
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include "common.h"
#include "ivf.h"

namespace vs {

namespace {

uint64_t splitmix64(uint64_t& state) {
  uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

}  // namespace

void assign_nearest(const float* x, int64_t n, int d, const float* centroids, int nlist,
                    int32_t* out, float* out_dist) {
  VS_REQUIRE(n >= 0 && d > 0 && nlist > 0, "assign_nearest");
#pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < n; ++i) {
    const float* xi = x + i * d;
    float best = std::numeric_limits<float>::infinity();
    int32_t arg = 0;
    for (int c = 0; c < nlist; ++c) {
      const float s = sq_dist_ref(xi, centroids + static_cast<int64_t>(c) * d, d);
      if (s < best) {  // strict: ties keep the smaller centroid index
        best = s;
        arg = c;
      }
    }
    out[i] = arg;
    if (out_dist) out_dist[i] = best;
  }
}

KMeansResult kmeans(const float* x, int64_t n, int d, int nlist, int iters, uint64_t seed) {
  VS_REQUIRE(nlist > 0 && n >= nlist, "k-means needs at least nlist = " + std::to_string(nlist) +
                                          " training vectors, got " + std::to_string(n));
  KMeansResult r;
  r.centroids.resize(static_cast<size_t>(nlist) * d);

  // Initial centroids: nlist distinct training vectors (partial Fisher-Yates
  // with a fixed seed, so the result does not depend on the library).
  {
    std::vector<int64_t> perm(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) perm[i] = i;
    uint64_t state = seed;
    for (int c = 0; c < nlist; ++c) {
      const int64_t j = c + static_cast<int64_t>(splitmix64(state) % static_cast<uint64_t>(n - c));
      std::swap(perm[c], perm[j]);
      std::copy(x + perm[c] * d, x + (perm[c] + 1) * d, r.centroids.begin() + static_cast<int64_t>(c) * d);
    }
  }

  std::vector<int32_t> assign(static_cast<size_t>(n));
  std::vector<float> dist(static_cast<size_t>(n));
  const int nthreads = omp_get_max_threads();
  for (int it = 0; it <= iters; ++it) {
    assign_nearest(x, n, d, r.centroids.data(), nlist, assign.data(), dist.data());
    if (it == iters) break;  // the last pass only measures the final centroids

    // [CSCI596: hpi.c/hmd.c data privatization] Each thread sums its own
    // points into its own accumulators (allocated by that thread, so no
    // shared array of counters and no race); the partial sums are combined in
    // thread order afterwards. The GPU version of this step would use atomicAdd
    // as in the pdf.cu histogram.
    std::vector<std::vector<double>> sums(static_cast<size_t>(nthreads));
    std::vector<std::vector<int64_t>> counts(static_cast<size_t>(nthreads));
#pragma omp parallel num_threads(nthreads)
    {
      const int tid = omp_get_thread_num();
      std::vector<double>& s = sums[tid];
      std::vector<int64_t>& cnt = counts[tid];
      s.assign(static_cast<size_t>(nlist) * d, 0.0);
      cnt.assign(static_cast<size_t>(nlist), 0);
#pragma omp for schedule(static)
      for (int64_t i = 0; i < n; ++i) {
        const int64_t c = assign[i];
        ++cnt[c];
        for (int j = 0; j < d; ++j) s[c * d + j] += x[i * d + j];
      }
    }
    std::vector<double> total(static_cast<size_t>(nlist) * d, 0.0);
    std::vector<int64_t> size(static_cast<size_t>(nlist), 0);
    for (int t = 0; t < nthreads; ++t) {
      if (counts[t].empty()) continue;
      for (int c = 0; c < nlist; ++c) size[c] += counts[t][c];
      for (size_t v = 0; v < total.size(); ++v) total[v] += sums[t][v];
    }
    for (int c = 0; c < nlist; ++c)
      if (size[c] > 0)
        for (int j = 0; j < d; ++j)
          r.centroids[static_cast<size_t>(c) * d + j] = static_cast<float>(total[static_cast<size_t>(c) * d + j] / size[c]);

    // An empty cluster takes half of the largest one: copy its centroid and
    // push the two copies slightly apart (as FAISS does). The push is scaled
    // to the data, so components that are zero separate as well.
    double scale = 0;
    for (const float v : r.centroids) scale += std::fabs(v);
    scale /= static_cast<double>(r.centroids.size());
    for (int c = 0; c < nlist; ++c) {
      if (size[c] > 0) continue;
      const int big = static_cast<int>(std::max_element(size.begin(), size.end()) - size.begin());
      const double eps = 1.0 / 1024.0;
      for (int j = 0; j < d; ++j) {
        const float v = r.centroids[static_cast<size_t>(big) * d + j];
        const float delta = static_cast<float>(eps * (std::fabs(v) + scale));
        const float up = v + delta, down = v - delta;
        r.centroids[static_cast<size_t>(c) * d + j] = (j % 2 == 0) ? up : down;
        r.centroids[static_cast<size_t>(big) * d + j] = (j % 2 == 0) ? down : up;
      }
      size[c] = size[big] / 2;
      size[big] -= size[c];
      ++r.splits;
    }
  }

  r.sizes.assign(static_cast<size_t>(nlist), 0);
  r.objective = 0;
  for (int64_t i = 0; i < n; ++i) {
    ++r.sizes[assign[i]];
    r.objective += dist[i];
  }
  return r;
}

}  // namespace vs
