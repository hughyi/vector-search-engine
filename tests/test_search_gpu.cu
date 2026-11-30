// test_search_gpu.cu -- correctness tests on one GPU (numbers as in docs/testing.md).
//
//   test 1  v0 + t0 vs the CPU reference on the Test1Config data: ids exact,
//           distances within 1e-4 relative
//   test 3  the top-k step alone vs a CPU sort, on tiles full of ties. When t1/t2
//           exist they join kTopkVersions, which makes this "same ids as t0"
//   test 4  results bit-identical for many query_batch / base_chunk values,
//           including chunks smaller than k and chunks of one row
//   also    exact ties across chunk boundaries (integer-valued data), batches
//           of > 500 rows (CUB's partitioned sort path, as in production),
//           padding (k > nb, nb = 0), d = 1, k = kMaxK, workspace reuse, norms
// Test 6 (SIFT1M recall) is tests/sift_recall.cu.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <utility>
#include <vector>

#include "common.h"
#include "cpu_ref.h"
#include "search_gpu.h"
#include "test_util.h"
#include "topk_merge.h"

using namespace vs;
using namespace vs_test;

namespace {

// Top-k versions checked by the tile test (test 3); add T1, T2 when they exist.
const TopkVer kTopkVersions[] = {TopkVer::T0};

// A device copy of a host vector, freed at scope exit.
template <typename T>
struct DeviceArray {
  T* ptr = nullptr;
  size_t n = 0;
  explicit DeviceArray(size_t count) : n(count) {
    CUDA_CHECK(cudaMalloc(&ptr, std::max<size_t>(n, 1) * sizeof(T)));
  }
  explicit DeviceArray(const std::vector<T>& h) : DeviceArray(h.size()) {
    if (n) CUDA_CHECK(cudaMemcpy(ptr, h.data(), n * sizeof(T), cudaMemcpyHostToDevice));
  }
  ~DeviceArray() { cudaFree(ptr); }
  DeviceArray(const DeviceArray&) = delete;
  DeviceArray& operator=(const DeviceArray&) = delete;
  std::vector<T> to_host() const {
    std::vector<T> h(n);
    if (n) CUDA_CHECK(cudaMemcpy(h.data(), ptr, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
  }
};

struct Knn {
  std::vector<float> dist;
  std::vector<int32_t> ids;
  bool operator==(const Knn& o) const { return ids == o.ids && dist == o.dist; }
};

SearchParams params(int k, int batch, int chunk) {
  SearchParams p;
  p.k = k;
  p.query_batch = batch;
  p.base_chunk = chunk;
  return p;
}

Knn cpu_search(const std::vector<float>& base, const std::vector<float>& queries, int d, int k) {
  const int64_t nb = static_cast<int64_t>(base.size()) / d;
  const int64_t nq = static_cast<int64_t>(queries.size()) / d;
  Knn r;
  r.dist.resize(nq * k);
  r.ids.resize(nq * k);
  cpu_knn(base.data(), nb, queries.data(), nq, d, k, r.dist.data(), r.ids.data());
  return r;
}

Knn gpu_search(const std::vector<float>& base, const std::vector<float>& queries, int d,
               const SearchParams& p, SearchWorkspace* ws = nullptr, Timings* t = nullptr) {
  const int64_t nb = static_cast<int64_t>(base.size()) / d;
  const int nq = static_cast<int>(queries.size() / d);
  DeviceArray<float> db(base), dq(queries);
  Knn r;  // sentinels, so a slot the search never writes is caught
  r.dist.assign(static_cast<size_t>(nq) * p.k, -1.0f);
  r.ids.assign(static_cast<size_t>(nq) * p.k, -7);
  search_gpu(dq.ptr, nq, db.ptr, nullptr, nb, d, p, r.dist.data(), r.ids.data(), t, ws);
  return r;
}

// Prints the first row where two results differ (for debugging a failure).
void show_first_diff(const Knn& ref, const Knn& got, int k) {
  const size_t rows = ref.ids.size() / k;
  for (size_t q = 0; q < rows; ++q) {
    bool same = true;
    for (int r = 0; r < k; ++r)
      same = same && ref.ids[q * k + r] == got.ids[q * k + r] &&
             ref.dist[q * k + r] == got.dist[q * k + r];
    if (same) continue;
    std::fprintf(stderr, "    first differing row %zu (first entries, id:dist)\n      expected:", q);
    for (int r = 0; r < std::min(k, 8); ++r)
      std::fprintf(stderr, " %d:%g", ref.ids[q * k + r], ref.dist[q * k + r]);
    std::fprintf(stderr, "\n      got:     ");
    for (int r = 0; r < std::min(k, 8); ++r)
      std::fprintf(stderr, " %d:%g", got.ids[q * k + r], got.dist[q * k + r]);
    std::fprintf(stderr, "\n");
    return;
  }
}

void test_norms(Reporter& R) {
  const int64_t n = 1000;  // not a multiple of the block size
  const int d = 37;
  std::vector<float> x(n * d);
  fill_uniform(x.data(), x.size(), 41);
  DeviceArray<float> dx(x), dn(static_cast<size_t>(n));
  compute_norms_gpu(dx.ptr, n, d, dn.ptr);
  const std::vector<float> got = dn.to_host();
  double worst = 0.0;
  for (int64_t i = 0; i < n; ++i) {
    double ref = 0.0;
    for (int j = 0; j < d; ++j) ref += static_cast<double>(x[i * d + j]) * x[i * d + j];
    worst = std::max(worst, std::fabs(got[i] - ref) / ref);
  }
  EXPECT(R, worst <= 1e-5, "norms: max rel err %.3g > 1e-5", worst);
}

void test1_v0(Reporter& R) {
  const Test1Config c;
  const Test1Data t = make_test1_data(c);
  const Knn ref = cpu_search(t.base, t.queries, c.d, c.k);
  Timings tm;
  const Knn got = gpu_search(t.base, t.queries, c.d, params(c.k, 1024, 1 << 20), nullptr, &tm);

  const KnnDiff diff = compare_knn(ref.dist.data(), ref.ids.data(), got.dist.data(),
                                   got.ids.data(), c.nq, c.k);
  EXPECT(R, diff.rows_with_id_mismatch == 0,
         "test 1: v0 ids differ from the CPU reference in %lld rows (first row %lld)",
         (long long)diff.rows_with_id_mismatch, (long long)diff.first_bad_row);
  if (diff.rows_with_id_mismatch) {
    show_first_diff(ref, got, c.k);
    std::fprintf(stderr, "    rows not explained by near-ties: %lld\n",
                 (long long)rows_not_tie_equivalent(t.base.data(), c.nb, t.queries.data(), c.d,
                                                    ref.dist.data(), ref.ids.data(),
                                                    got.ids.data(), c.nq, c.k, 1e-5));
  }
  EXPECT(R, diff.max_rel_dist_err <= 1e-4, "test 1: max rel distance error %.3g > 1e-4",
         diff.max_rel_dist_err);
  const int64_t bad = first_invalid_row(got.dist.data(), got.ids.data(), c.nq, c.k, c.nb);
  EXPECT(R, bad < 0, "test 1: row %lld is not sorted by (dist, id) or has bad ids",
         (long long)bad);
  EXPECT(R, tm.dist_ms >= 0 && tm.topk_ms >= 0 && tm.merge_ms >= 0 && tm.d2h_ms >= 0 &&
                tm.total_ms > 0,
         "timings must be non-negative");
  std::printf("  test 1 (v0 + t0; nq=%lld nb=%lld d=%d k=%d): %lld of %lld rows have the "
              "reference ids, max rel dist err %.2e\n",
              (long long)c.nq, (long long)c.nb, c.d, c.k,
              (long long)(c.nq - diff.rows_with_id_mismatch), (long long)c.nq,
              diff.max_rel_dist_err);
  std::printf("    phases (ms, first call incl. allocation): dist %.3f, topk %.3f, merge %.3f, "
              "d2h %.3f, total %.3f\n",
              tm.dist_ms, tm.topk_ms, tm.merge_ms, tm.d2h_ms, tm.total_ms);
}

// Test 4: the result must not depend on how the work is tiled. Distances
// are computed per pair, independent of the tile, so "the same" means bit
// for bit.
void test_chunk_batch_invariance(Reporter& R) {
  const Test1Config c;
  const Test1Data t = make_test1_data(c);
  const Knn ref = gpu_search(t.base, t.queries, c.d, params(c.k, 1024, 1 << 20));
  const std::pair<int, int> shapes[] = {
      {100, 10000},  // exactly one tile
      {32, 1000},    // even split of the chunks, remainder batch
      {33, 4097},    // remainders in both directions
      {7, 13},       // many small tiles
      {100, 1},      // chunks of one row: every candidate list is mostly padding
      {1, 9},        // chunk smaller than k
      {1, 4096},     // one query per batch
  };
  int ok = 0;
  for (const auto& s : shapes) {
    const Knn got = gpu_search(t.base, t.queries, c.d, params(c.k, s.first, s.second));
    const bool same = got == ref;
    ok += same;
    EXPECT(R, same, "test 4: batch %d, chunk %d gives a different result", s.first, s.second);
    if (!same) show_first_diff(ref, got, c.k);
  }
  std::printf("  test 4: %d of %zu (batch, chunk) shapes bit-identical to one tile\n", ok,
              sizeof(shapes) / sizeof(shapes[0]));
}

// Integer-valued vectors: distances are small exact integers, so there are
// thousands of exact ties and float = double. The tie-break by id must hold
// within and across chunks, so every shape must equal the CPU reference bit
// for bit.
void test_exact_ties(Reporter& R) {
  const int d = 8, k = 16;
  const int64_t nb = 5000, nq = 64;
  std::vector<float> base(nb * d), queries(nq * d);
  std::mt19937_64 rng(77);
  for (float& v : base) v = static_cast<float>(rng() >> 62);  // 0..3
  for (float& v : queries) v = static_cast<float>(rng() >> 62);
  const Knn ref = cpu_search(base, queries, d, k);

  int64_t rows_with_ties = 0;
  for (int64_t q = 0; q < nq; ++q)
    for (int r = 1; r < k; ++r)
      if (ref.dist[q * k + r] == ref.dist[q * k + r - 1]) {
        ++rows_with_ties;
        break;
      }
  EXPECT(R, rows_with_ties > nq / 2, "tie data has too few ties (%lld rows)",
         (long long)rows_with_ties);

  const std::pair<int, int> shapes[] = {{1024, 1 << 20}, {64, 5000}, {10, 777},
                                        {64, 1},         {3, 16},    {64, 4999}};
  int ok = 0;
  for (const auto& s : shapes) {
    const Knn got = gpu_search(base, queries, d, params(k, s.first, s.second));
    const bool same = got == ref;
    ok += same;
    EXPECT(R, same, "exact ties: batch %d, chunk %d differs from the CPU reference", s.first,
           s.second);
    if (!same) show_first_diff(ref, got, k);
  }
  std::printf("  exact ties (%lld of %lld rows tie inside the top-%d): %d of %zu shapes equal "
              "the CPU reference bit for bit\n",
              (long long)rows_with_ties, (long long)nq, k, ok,
              sizeof(shapes) / sizeof(shapes[0]));
}

// Batches above 500 rows take a different CUB path than the small tests:
// CUB partitions the rows into small (<= 18 items), medium (<= 352) and large
// groups and sorts each with its own kernel. Production batches (1024 rows)
// go this way. Integer data again, so the CPU reference is exact.
void test_large_batches(Reporter& R) {
  const int d = 8, k = 10;
  const int64_t nb = 3000, nq = 1100;
  std::vector<float> base(nb * d), queries(nq * d);
  std::mt19937_64 rng(78);
  for (float& v : base) v = static_cast<float>(rng() >> 62);
  for (float& v : queries) v = static_cast<float>(rng() >> 62);
  const Knn ref = cpu_search(base, queries, d, k);
  // chunk 3000: large rows; 300: medium; 17: small; 1: one item per row
  const std::pair<int, int> shapes[] = {{1100, 3000}, {600, 300}, {1100, 17}, {600, 1}};
  int ok = 0;
  for (const auto& s : shapes) {
    const Knn got = gpu_search(base, queries, d, params(k, s.first, s.second));
    const bool same = got == ref;
    ok += same;
    EXPECT(R, same, "large batches: batch %d, chunk %d differs from the CPU reference", s.first,
           s.second);
    if (!same) show_first_diff(ref, got, k);
  }
  std::printf("  large batches (nq=%lld, > 500 rows per tile): %d of %zu shapes equal the CPU "
              "reference bit for bit\n",
              (long long)nq, ok, sizeof(shapes) / sizeof(shapes[0]));
}

// CPU version of the top-k step: each row sorted by (dist, column).
Knn cpu_sort_rows(const std::vector<float>& tile, int rows, int cols) {
  Knn out;
  out.dist.resize(static_cast<size_t>(rows) * cols);
  out.ids.resize(static_cast<size_t>(rows) * cols);
  std::vector<Neighbor> row(cols);
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c) row[c] = {tile[static_cast<size_t>(r) * cols + c], c};
    std::sort(row.begin(), row.end(),
              [](const Neighbor& a, const Neighbor& b) { return result_less(a, b); });
    for (int c = 0; c < cols; ++c) {
      out.dist[static_cast<size_t>(r) * cols + c] = row[c].dist;
      out.ids[static_cast<size_t>(r) * cols + c] = row[c].id;
    }
  }
  return out;
}

// The first k of each sorted row, padded when cols < k.
Knn first_k(const Knn& sorted, int rows, int cols, int k) {
  Knn out;
  out.dist.assign(static_cast<size_t>(rows) * k, kNoDist);
  out.ids.assign(static_cast<size_t>(rows) * k, kNoId);
  for (int r = 0; r < rows; ++r)
    for (int j = 0; j < std::min(k, cols); ++j) {
      out.dist[static_cast<size_t>(r) * k + j] = sorted.dist[static_cast<size_t>(r) * cols + j];
      out.ids[static_cast<size_t>(r) * k + j] = sorted.ids[static_cast<size_t>(r) * cols + j];
    }
  return out;
}

// Test 3 scaffold: the top-k step on tiles with heavy ties (64 distinct
// values, some negative as the GEMM form can produce), k above and below
// cols. 37 rows: CUB sorts every row in one kernel. 600 rows (> 500): CUB's
// partitioned path with separate small / medium / large kernels.
void test_topk_tiles(Reporter& R) {
  SearchWorkspace* ws = workspace_create();
  std::mt19937_64 rng(5);
  int cases = 0, ok = 0;
  const std::pair<int, std::vector<int>> tiles[] = {{37, {1, 5, 100, 1000, 4099, 70000}},
                                                     {600, {5, 100, 1000, 4099}}};
  auto check_tile = [&](int rows, int cols) {
    std::vector<float> tile(static_cast<size_t>(rows) * cols);
    for (float& v : tile) v = static_cast<float>(static_cast<int>(rng() >> 58) - 8) * 0.25f;
    DeviceArray<float> dt(tile);
    const Knn sorted = cpu_sort_rows(tile, rows, cols);
    for (int k : {1, 10, 100}) {
      const Knn ref = first_k(sorted, rows, cols, k);
      DeviceArray<float> od(static_cast<size_t>(rows) * k);
      DeviceArray<int32_t> oi(static_cast<size_t>(rows) * k);
      for (TopkVer v : kTopkVersions) {
        topk_tile_gpu(v, dt.ptr, rows, cols, k, od.ptr, oi.ptr, ws);
        const Knn got{od.to_host(), oi.to_host()};
        const bool same = got == ref;
        ++cases;
        ok += same;
        EXPECT(R, same, "top-k %s on a %d x %d tile, k=%d: differs from a CPU sort",
               to_string(v), rows, cols, k);
        if (!same) show_first_diff(ref, got, k);
      }
    }
  };
  for (const auto& t : tiles)
    for (int cols : t.second) check_tile(t.first, cols);
  workspace_destroy(ws);
  std::printf("  test 3 (top-k step alone, versions:");
  for (TopkVer v : kTopkVersions) std::printf(" %s", to_string(v));
  std::printf("): %d of %d tiles equal a CPU sort by (dist, id)\n", ok, cases);
}

void test_edges(Reporter& R) {
  std::mt19937_64 rng(3);
  // k > nb: the tail of every row is padding. Integer values keep the float
  // distances exact (random d = 3 floats differ from the double reference
  // by an ulp), so the comparison can be bit for bit.
  {
    const int d = 3, k = 8;
    std::vector<float> base(5 * d), queries(4 * d);
    for (float& v : base) v = static_cast<float>(rng() >> 61);  // 0..7
    for (float& v : queries) v = static_cast<float>(rng() >> 61);
    const Knn ref = cpu_search(base, queries, d, k);
    const std::pair<int, int> shapes[] = {{1024, 1 << 20}, {3, 2}};
    for (const auto& s : shapes) {
      const Knn got = gpu_search(base, queries, d, params(k, s.first, s.second));
      EXPECT(R, got == ref, "k > nb (batch %d, chunk %d): differs from the CPU reference",
             s.first, s.second);
    }
  }
  // nb = 0: only padding.
  {
    const int d = 4, k = 5;
    std::vector<float> queries(3 * d, 0.5f);
    const Knn got = gpu_search({}, queries, d, params(k, 1024, 1 << 20));
    bool all_pad = true;
    for (size_t i = 0; i < got.ids.size(); ++i)
      all_pad = all_pad && got.ids[i] == kNoId && std::isinf(got.dist[i]);
    EXPECT(R, all_pad, "nb = 0 must give only padding");
  }
  // nq = 0: a no-op.
  {
    std::vector<float> base(10 * 2, 1.0f);
    DeviceArray<float> db(base);
    search_gpu(nullptr, 0, db.ptr, nullptr, 10, 2, params(3, 4, 4), nullptr, nullptr, nullptr);
  }
  // d = 1, k = 1. Single-term distances round the same in float and double,
  // so even ties must match the reference exactly.
  {
    std::vector<float> base(1000), queries(50);
    fill_uniform(base.data(), base.size(), 31);
    fill_uniform(queries.data(), queries.size(), 32);
    const Knn ref = cpu_search(base, queries, 1, 1);
    const Knn got = gpu_search(base, queries, 1, params(1, 16, 300));
    EXPECT(R, got == ref, "d = 1, k = 1: differs from the CPU reference");
  }
  // k = kMaxK with several chunks: float vs double may swap near-ties, so
  // compare by tie-equivalence.
  {
    const int d = 16, k = kMaxK;
    const int64_t nb = 3000, nq = 5;
    std::vector<float> base(nb * d), queries(nq * d);
    fill_uniform(base.data(), base.size(), 51);
    fill_uniform(queries.data(), queries.size(), 52);
    const Knn ref = cpu_search(base, queries, d, k);
    const Knn got = gpu_search(base, queries, d, params(k, 4, 1000));
    EXPECT(R, first_invalid_row(got.dist.data(), got.ids.data(), nq, k, nb) < 0,
           "k = %d: result not sorted or has bad ids", k);
    const int64_t bad = rows_not_tie_equivalent(base.data(), nb, queries.data(), d,
                                                ref.dist.data(), ref.ids.data(), got.ids.data(),
                                                nq, k, 1e-5);
    EXPECT(R, bad == 0, "k = %d: %lld rows differ beyond near-ties", k, (long long)bad);
  }
}

// One workspace reused across calls of different shapes (buffers grow, the
// CUB scratch is re-sized) must give the same results as a fresh one.
void test_workspace_reuse(Reporter& R) {
  const int d = 32;
  const int64_t nb = 4000, nq = 50;
  std::vector<float> base(nb * d), queries(nq * d);
  fill_uniform(base.data(), base.size(), 61);
  fill_uniform(queries.data(), queries.size(), 62);
  SearchWorkspace* ws = workspace_create();
  struct Shape { int k, batch, chunk; };
  size_t peak = 0;
  for (const Shape& s : {Shape{10, 16, 500}, Shape{5, 50, 4000}, Shape{32, 50, 3000},
                         Shape{10, 16, 500}}) {
    const SearchParams p = params(s.k, s.batch, s.chunk);
    const Knn reused = gpu_search(base, queries, d, p, ws);
    const Knn fresh = gpu_search(base, queries, d, p, nullptr);
    EXPECT(R, reused == fresh, "workspace reuse (k %d, batch %d, chunk %d) changes the result",
           s.k, s.batch, s.chunk);
    peak = std::max(peak, workspace_bytes(ws));
  }
  EXPECT(R, peak > 0, "workspace_bytes reports nothing");
  workspace_destroy(ws);
  std::printf("  workspace reuse: 4 shapes on one workspace match fresh workspaces (peak %.1f "
              "MiB)\n",
              peak / 1048576.0);
}

}  // namespace

int main() {
  int ndev = 0;
  CUDA_CHECK(cudaGetDeviceCount(&ndev));
  VS_REQUIRE(ndev > 0, "no CUDA device visible");
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  std::printf("  device 0: %s (cc %d.%d, %d SMs, %.1f GB)\n", prop.name, prop.major, prop.minor,
              prop.multiProcessorCount, prop.totalGlobalMem / 1e9);

  Reporter R("test_search_gpu");
  test_norms(R);
  test1_v0(R);
  test_chunk_batch_invariance(R);
  test_exact_ties(R);
  test_large_batches(R);
  test_topk_tiles(R);
  test_edges(R);
  test_workspace_reuse(R);
  return R.finish();
}
