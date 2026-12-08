// test_ivf.cpp -- the IVF index (E6) against direct computations and the CPU
// reference: with every list probed it must return exactly cpu_knn's answer.
#include <algorithm>
#include <cmath>
#include <set>
#include <vector>

#include "cpu_ref.h"
#include "ivf.h"
#include "test_util.h"

using namespace vs;
using namespace vs_test;

// Four far-apart blobs: k-means must find one centroid per blob.
static void kmeans_blobs(Reporter& R) {
  const int d = 8, per = 500, nb = 4;
  std::vector<float> noise(static_cast<size_t>(per) * nb * d);
  fill_uniform(noise.data(), noise.size(), 3);
  std::vector<float> x(noise.size());
  for (int b = 0; b < nb; ++b)
    for (int i = 0; i < per; ++i)
      for (int j = 0; j < d; ++j)
        x[(static_cast<size_t>(b) * per + i) * d + j] = (j == b ? 100.0f : 0.0f) + noise[(static_cast<size_t>(b) * per + i) * d + j];
  const KMeansResult km = kmeans(x.data(), static_cast<int64_t>(per) * nb, d, nb, 10, 7);
  std::set<int> blobs;
  for (int c = 0; c < nb; ++c) {
    const float* ce = km.centroids.data() + static_cast<size_t>(c) * d;
    const int b = static_cast<int>(std::max_element(ce, ce + d) - ce);
    blobs.insert(b);
    EXPECT(R, std::fabs(ce[b] - 100.5f) < 1.0f, "centroid %d: %g on its blob's axis", c, ce[b]);
    EXPECT(R, km.sizes[c] == per, "cluster %d has %lld points, expected %d", c, static_cast<long long>(km.sizes[c]), per);
  }
  EXPECT(R, blobs.size() == static_cast<size_t>(nb), "the centroids do not cover the 4 blobs");
}

// Only 3 distinct points for 5 centroids: empty clusters must be split, not
// left as NaN.
static void kmeans_empty(Reporter& R) {
  const int d = 4, n = 300;
  std::vector<float> x(static_cast<size_t>(n) * d);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < d; ++j) x[static_cast<size_t>(i) * d + j] = static_cast<float>((i % 3) * 10 + j);
  const KMeansResult km = kmeans(x.data(), n, d, 5, 5, 1);
  EXPECT(R, std::all_of(km.centroids.begin(), km.centroids.end(), [](float v) { return std::isfinite(v); }),
         "a centroid is not finite");
  int64_t total = 0;
  for (int64_t s : km.sizes) total += s;
  EXPECT(R, total == n, "sizes add up to %lld, expected %d", static_cast<long long>(total), n);

  // A cluster at the origin: splitting by a relative factor alone would leave
  // its two copies identical and one cluster empty for good.
  const std::vector<float> y = {1, 0, -1, 0, 0, 1, 0, -1, 5, 5};
  int stuck = 0;
  for (uint64_t seed = 0; seed < 50; ++seed) {
    const KMeansResult k3 = kmeans(y.data(), 5, 2, 3, 10, seed);
    stuck += std::count(k3.sizes.begin(), k3.sizes.end(), 0) > 0;
  }
  EXPECT(R, stuck == 0, "%d of 50 seeds end with an empty cluster", stuck);
  // Split copies sit a factor 1 +- 1/1024 apart, so the fit is close but not exact.
  EXPECT(R, km.objective < 1.0, "3 distinct points should be fitted almost exactly, objective %g", km.objective);
}

// The lists hold every vector once, in the list of its nearest centroid, with
// ascending ids and the vectors copied in list order.
static void lists_and_search(Reporter& R) {
  const int d = 32, n = 6000, nq = 60, k = 10, nlist = 40;
  std::vector<float> x(static_cast<size_t>(n) * d), q(static_cast<size_t>(nq) * d);
  fill_uniform(x.data(), x.size(), 11);
  fill_uniform(q.data(), q.size(), 12);
  const KMeansResult km = kmeans(x.data(), n, d, nlist, 8, 5);
  const IvfIndex ix = build_ivf(x.data(), n, d, km.centroids, nlist);

  std::vector<int32_t> cell(n);
  assign_nearest(x.data(), n, d, km.centroids.data(), nlist, cell.data());
  std::vector<int> seen(n, 0);
  bool sorted = true, right_list = true, copied = true;
  for (int c = 0; c < nlist; ++c)
    for (int64_t r = ix.offsets[c]; r < ix.offsets[c + 1]; ++r) {
      const int32_t id = ix.ids[r];
      ++seen[id];
      sorted &= r == ix.offsets[c] || ix.ids[r - 1] < id;
      right_list &= cell[id] == c;
      copied &= std::equal(x.begin() + static_cast<int64_t>(id) * d, x.begin() + (static_cast<int64_t>(id) + 1) * d,
                           ix.vectors.begin() + r * d);
    }
  EXPECT(R, std::all_of(seen.begin(), seen.end(), [](int s) { return s == 1; }), "a vector is missing or repeated");
  EXPECT(R, sorted && right_list && copied, "lists: ids ascending %d, nearest centroid %d, vectors copied %d",
         sorted, right_list, copied);

  // Every list probed: exactly the CPU reference, distances and ids.
  std::vector<float> ref_d(static_cast<size_t>(nq) * k), got_d(ref_d.size());
  std::vector<int32_t> ref_i(ref_d.size()), got_i(ref_d.size());
  cpu_knn(x.data(), n, q.data(), nq, d, k, ref_d.data(), ref_i.data());
  int64_t scanned = 0;
  search_ivf(ix, q.data(), nq, k, nlist, got_d.data(), got_i.data(), &scanned);
  EXPECT(R, got_d == ref_d && got_i == ref_i, "nprobe = nlist differs from cpu_knn");
  EXPECT(R, scanned == static_cast<int64_t>(nq) * n, "nprobe = nlist scanned %lld", static_cast<long long>(scanned));

  // Fewer lists: the scanned count is the probed lists' sizes, recall never
  // drops as nprobe grows, and the first probed list is the nearest centroid.
  double last = -1;
  for (int nprobe : {1, 2, 5, 10, 20, 40}) {
    search_ivf(ix, q.data(), nq, k, nprobe, got_d.data(), got_i.data(), &scanned);
    std::vector<int32_t> probes(static_cast<size_t>(nq) * nprobe);
    probe_lists(ix, q.data(), nq, nprobe, probes.data());
    int64_t expect_scanned = 0;
    for (int32_t c : probes) expect_scanned += ix.list_size(c);
    EXPECT(R, scanned == expect_scanned, "nprobe %d: scanned %lld, lists hold %lld", nprobe,
           static_cast<long long>(scanned), static_cast<long long>(expect_scanned));
    int64_t hits = 0;
    for (int i = 0; i < nq; ++i)
      for (int r = 0; r < k; ++r) hits += got_d[i * k + r] <= ref_d[i * k + k - 1];
    const double recall = static_cast<double>(hits) / (nq * k);
    EXPECT(R, recall >= last, "nprobe %d: recall %g dropped below %g", nprobe, recall, last);
    last = recall;
    if (nprobe == 1) {
      std::vector<int32_t> nearest(nq);
      assign_nearest(q.data(), nq, d, km.centroids.data(), nlist, nearest.data());
      bool same = true;
      for (int i = 0; i < nq; ++i) same &= probes[i] == nearest[i];
      EXPECT(R, same, "the first probed list is not the nearest centroid");
    }
  }
  EXPECT(R, last == 1.0, "recall with every list probed is %g", last);
}

int main() {
  Reporter R("test_ivf");
  kmeans_blobs(R);
  kmeans_empty(R);
  lists_and_search(R);
  return R.finish();
}
