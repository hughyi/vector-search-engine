// test_util.h -- tiny test harness shared by the CPU tests now and the GPU
// tests (test_search_gpu runs the v0 kernel on the same test-1 setup).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include "topk_merge.h"

namespace vs_test {

// ---- reporting ----
struct Reporter {
  const char* suite;
  int checks = 0;
  int failures = 0;

  explicit Reporter(const char* s) : suite(s) {}

  void expect(bool ok, const char* file, int line, const char* fmt, ...) {
    ++checks;
    if (ok) return;
    ++failures;
    std::fprintf(stderr, "  FAIL %s:%d: ", file, line);
    va_list ap;
    va_start(ap, fmt);
    std::vfprintf(stderr, fmt, ap);
    va_end(ap);
    std::fputc('\n', stderr);
  }

  int finish() const {
    std::printf("[%s] %d checks, %d failures -> %s\n", suite, checks, failures,
                failures ? "FAILED" : "OK");
    return failures ? 1 : 0;
  }
};

#define EXPECT(rep, cond, ...) (rep).expect(static_cast<bool>(cond), __FILE__, __LINE__, __VA_ARGS__)

// ---- deterministic data ----
// std::mt19937_64's output sequence is fixed by the C++ standard, but
// std::uniform_real_distribution is not, so the bits are converted by hand:
// the same seed gives the same data with g++, clang and nvcc's host compiler.
inline void fill_uniform(float* x, size_t n, uint64_t seed) {
  std::mt19937_64 rng(seed);
  for (size_t i = 0; i < n; ++i)
    x[i] = static_cast<float>(rng() >> 40) * (1.0f / 16777216.0f);  // 24 bits -> [0, 1)
}

// Correctness test 1 (docs/testing.md): random data, fixed seeds.
struct Test1Config {
  int64_t nq = 100;
  int64_t nb = 10000;
  int d = 128;
  int k = 10;
  uint64_t seed_base = 596;
  uint64_t seed_query = 597;
};

struct Test1Data {
  std::vector<float> base, queries;
};
inline Test1Data make_test1_data(const Test1Config& c) {
  Test1Data t;
  t.base.resize(c.nb * c.d);
  t.queries.resize(c.nq * c.d);
  fill_uniform(t.base.data(), t.base.size(), c.seed_base);
  fill_uniform(t.queries.data(), t.queries.size(), c.seed_query);
  return t;
}

// Serial brute force by full sort: an implementation independent of cpu_knn's
// heap and OpenMP loop, used to validate the reference itself.
inline void naive_knn(const float* base, int64_t nb, const float* queries, int64_t nq, int d,
                      int k, float* out_dist, int32_t* out_ids) {
  std::vector<vs::Neighbor> all(static_cast<size_t>(nb));
  for (int64_t q = 0; q < nq; ++q) {
    for (int64_t i = 0; i < nb; ++i) {
      double acc = 0.0;
      for (int j = 0; j < d; ++j) {
        const double t = static_cast<double>(queries[q * d + j]) - base[i * d + j];
        acc += t * t;
      }
      all[i] = {static_cast<float>(acc), static_cast<int32_t>(i)};
    }
    std::sort(all.begin(), all.end(),
              [](const vs::Neighbor& a, const vs::Neighbor& b) { return vs::result_less(a, b); });
    for (int r = 0; r < k; ++r) {
      const bool have = r < nb;
      out_dist[q * k + r] = have ? all[r].dist : vs::kNoDist;
      out_ids[q * k + r] = have ? all[r].id : vs::kNoId;
    }
  }
}

// ---- comparing two k-NN results ----
struct KnnDiff {
  int64_t rows_with_id_mismatch = 0;
  int64_t first_bad_row = -1;
  double max_rel_dist_err = 0.0;  // max |a-b| / max(|a|,|b|) over all slots
};

inline double rel_err(float a, float b) {
  if (a == b) return 0.0;  // includes inf == inf (padding)
  if (std::isinf(a) || std::isinf(b)) return INFINITY;
  return std::fabs(static_cast<double>(a) - b) / std::max(std::fabs(a), std::fabs(b));
}

inline KnnDiff compare_knn(const float* ref_d, const int32_t* ref_i, const float* got_d,
                           const int32_t* got_i, int64_t nq, int k) {
  KnnDiff diff;
  for (int64_t q = 0; q < nq; ++q) {
    bool ids_ok = true;
    for (int r = 0; r < k; ++r) {
      const int64_t s = q * k + r;
      ids_ok = ids_ok && ref_i[s] == got_i[s];
      diff.max_rel_dist_err = std::max(diff.max_rel_dist_err, rel_err(ref_d[s], got_d[s]));
    }
    if (!ids_ok) {
      if (diff.first_bad_row < 0) diff.first_bad_row = q;
      ++diff.rows_with_id_mismatch;
    }
  }
  return diff;
}

// Squared L2 by the reference formula (double accumulation, stored as float).
inline float ref_dist(const float* a, const float* b, int d) {
  double acc = 0.0;
  for (int j = 0; j < d; ++j) {
    const double t = static_cast<double>(a[j]) - b[j];
    acc += t * t;
  }
  return static_cast<float>(acc);
}

// Counts rows whose ids differ from the reference in a way near-equal
// distances cannot explain. A float kernel may order two neighbours whose
// distances differ by less than its rounding error differently from the
// double reference; such a row is "tie-equivalent" if every returned id is a
// real, distinct row whose TRUE distance (recomputed here, not taken from the
// kernel) matches the reference distance at that position within rel_tol.
// A wrong id -- e.g. a missing chunk offset -- fails this even when the
// kernel's own distances look right.
inline int64_t rows_not_tie_equivalent(const float* base, int64_t nb, const float* queries, int d,
                                       const float* ref_d, const int32_t* ref_i,
                                       const int32_t* got_i, int64_t nq, int k, double rel_tol) {
  int64_t bad = 0;
  for (int64_t q = 0; q < nq; ++q) {
    const int32_t* ri = ref_i + q * k;
    const int32_t* gi = got_i + q * k;
    if (std::equal(ri, ri + k, gi)) continue;
    bool ok = true;
    for (int r = 0; r < k && ok; ++r) {
      if (gi[r] == vs::kNoId) {
        ok = ri[r] == vs::kNoId;
        continue;
      }
      ok = gi[r] >= 0 && gi[r] < nb && std::find(gi, gi + r, gi[r]) == gi + r &&
           rel_err(ref_dist(queries + q * d, base + static_cast<int64_t>(gi[r]) * d, d),
                   ref_d[q * k + r]) <= rel_tol;
    }
    if (!ok) ++bad;
  }
  return bad;
}

// Smallest relative gap (d[r+1]-d[r])/d[r+1] between consecutive distances
// over all rows of a top-k1 result: how close the nearest near-tie is. An
// exact-id comparison is only meaningful if this is well above the float
// rounding error of the kernel under test.
inline double min_relative_gap(const float* dist, int64_t nq, int k1) {
  double gap = INFINITY;
  for (int64_t q = 0; q < nq; ++q)
    for (int r = 0; r + 1 < k1; ++r) {
      const float a = dist[q * k1 + r], b = dist[q * k1 + r + 1];
      if (std::isinf(b) || b == 0.0f) continue;
      gap = std::min(gap, (static_cast<double>(b) - a) / b);
    }
  return gap;
}

// Each row sorted by (dist, id), real ids unique and in [0, nb), padding only
// at the tail. Returns the first offending row, or -1.
inline int64_t first_invalid_row(const float* dist, const int32_t* ids, int64_t nq, int k,
                                 int64_t nb) {
  for (int64_t q = 0; q < nq; ++q) {
    const float* d = dist + q * k;
    const int32_t* id = ids + q * k;
    bool padding = false;
    for (int r = 0; r < k; ++r) {
      if (id[r] == vs::kNoId) {
        padding = true;
        if (!std::isinf(d[r])) return q;
        continue;
      }
      if (padding || id[r] < 0 || id[r] >= nb) return q;
      if (r > 0 && !vs::result_less(d[r - 1], id[r - 1], d[r], id[r])) return q;
    }
  }
  return -1;
}

}  // namespace vs_test
