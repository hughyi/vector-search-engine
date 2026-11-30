// test_cpu_ref.cpp -- section 8, test 1 (CPU side).
//
// Test 1 compares the v0 GPU kernel with the CPU reference. Before any GPU
// kernel exists, the reference itself is validated here:
//   1. against an independent serial full-sort brute force (exact ids)
//      [CSCI596: hmd lecture -- validate against the serial code]
//   2. results identical for any OpenMP thread count
//   3. ties broken by smaller id, k > nb padding, empty inputs
//   4. test 1 itself is a fair bar for a float kernel: a CPU stand-in for v0
//      (float sums, index order) passes it exactly, and the seed's closest
//      near-tie is far above float rounding error, so exact ids are expected;
//      for other seeds, near-tie swaps are recognised as tie-equivalent while
//      a real id bug is not.
// Phase 1 adds the v0-vs-reference comparison on the same Test1Config data.
#include <omp.h>

#include <cmath>
#include <vector>

#include "common.h"
#include "cpu_ref.h"
#include "test_util.h"
#include "topk_merge.h"

using namespace vs;
using namespace vs_test;

// CPU stand-in for the v0 kernel: float accumulation in index order, then a
// full sort by (dist, id). Used to check that test 1 is passable by a correct
// float kernel before the real v0 exists.
static void float_knn(const float* base, int64_t nb, const float* queries, int64_t nq, int d,
                      int k, float* out_dist, int32_t* out_ids) {
  std::vector<Neighbor> all(nb);
  for (int64_t q = 0; q < nq; ++q) {
    for (int64_t i = 0; i < nb; ++i) {
      float acc = 0.0f;
      for (int j = 0; j < d; ++j) {
        const float t = queries[q * d + j] - base[i * d + j];
        acc += t * t;
      }
      all[i] = {acc, static_cast<int32_t>(i)};
    }
    std::sort(all.begin(), all.end(),
              [](const Neighbor& a, const Neighbor& b) { return result_less(a, b); });
    for (int r = 0; r < k; ++r) {
      out_dist[q * k + r] = all[r].dist;
      out_ids[q * k + r] = all[r].id;
    }
  }
}

struct Test1Data {
  std::vector<float> base, queries;
};
static Test1Data make_test1_data(const Test1Config& c) {
  Test1Data t;
  t.base.resize(c.nb * c.d);
  t.queries.resize(c.nq * c.d);
  fill_uniform(t.base.data(), t.base.size(), c.seed_base);
  fill_uniform(t.queries.data(), t.queries.size(), c.seed_query);
  return t;
}

static void test1_reference(Reporter& R) {
  const Test1Config c;
  const Test1Data t = make_test1_data(c);
  const float* base = t.base.data();
  const float* queries = t.queries.data();
  const int k = c.k, k1 = c.k + 1;

  std::vector<float> ref_d(c.nq * k), naive_d(c.nq * k), ref1_d(c.nq * k1), f_d(c.nq * k);
  std::vector<int32_t> ref_i(c.nq * k), naive_i(c.nq * k), ref1_i(c.nq * k1), f_i(c.nq * k);

  const double t0 = wall_seconds();
  cpu_knn(base, c.nb, queries, c.nq, c.d, k, ref_d.data(), ref_i.data());
  const double t1 = wall_seconds();
  naive_knn(base, c.nb, queries, c.nq, c.d, k, naive_d.data(), naive_i.data());
  const double t2 = wall_seconds();

  // 1. Reference vs serial full sort.
  const KnnDiff diff = compare_knn(naive_d.data(), naive_i.data(), ref_d.data(), ref_i.data(),
                                   c.nq, k);
  EXPECT(R, diff.rows_with_id_mismatch == 0,
         "cpu_knn ids differ from serial full sort in %lld rows (first row %lld)",
         (long long)diff.rows_with_id_mismatch, (long long)diff.first_bad_row);
  EXPECT(R, diff.max_rel_dist_err <= 1e-6, "cpu_knn distances differ: max rel err %.3g",
         diff.max_rel_dist_err);
  const int64_t bad = first_invalid_row(ref_d.data(), ref_i.data(), c.nq, k, c.nb);
  EXPECT(R, bad < 0, "cpu_knn row %lld not sorted / has bad ids", (long long)bad);

  // The top-(k+1) result starts with the top-k result (total order => prefix).
  cpu_knn(base, c.nb, queries, c.nq, c.d, k1, ref1_d.data(), ref1_i.data());
  bool prefix = true;
  for (int64_t q = 0; q < c.nq; ++q)
    for (int r = 0; r < k; ++r)
      prefix = prefix && ref1_i[q * k1 + r] == ref_i[q * k + r] &&
               ref1_d[q * k1 + r] == ref_d[q * k + r];
  EXPECT(R, prefix, "top-%d is not a prefix of top-%d", k, k1);

  // 4. Float error of a v0-like kernel vs the closest near-tie in this data.
  float_knn(base, c.nb, queries, c.nq, c.d, k, f_d.data(), f_i.data());
  const KnnDiff fdiff = compare_knn(ref_d.data(), ref_i.data(), f_d.data(), f_i.data(), c.nq, k);
  const double gap = min_relative_gap(ref1_d.data(), c.nq, k1);
  EXPECT(R, fdiff.max_rel_dist_err <= 1e-4,
         "float accumulation differs from reference by %.3g (> 1e-4)", fdiff.max_rel_dist_err);
  EXPECT(R, gap >= 10 * fdiff.max_rel_dist_err,
         "seed too close to a near-tie for exact ids: min gap %.2e < 10 x float error %.2e",
         gap, fdiff.max_rel_dist_err);
  EXPECT(R, fdiff.rows_with_id_mismatch == 0,
         "float v0 stand-in fails test 1: %lld rows differ (first row %lld)",
         (long long)fdiff.rows_with_id_mismatch, (long long)fdiff.first_bad_row);

  std::printf("  test 1 data: nq=%lld nb=%lld d=%d k=%d; cpu_knn %.3f s (%d threads), "
              "serial full sort %.3f s\n",
              (long long)c.nq, (long long)c.nb, c.d, k, t1 - t0, omp_get_max_threads(),
              t2 - t1);
  std::printf("  float v0 stand-in: max rel distance error %.2e (tolerance 1e-4); closest "
              "near-tie in top-%d: rel gap %.2e (%.0fx the float error)\n",
              fdiff.max_rel_dist_err, k1, gap, gap / fdiff.max_rel_dist_err);
  std::printf("  query 0: ids %d %d %d ..., dists %.5f %.5f %.5f ...\n", ref_i[0], ref_i[1],
              ref_i[2], ref_d[0], ref_d[1], ref_d[2]);
}

// Other seeds can put two neighbours closer than float rounding error, so a
// correct float kernel may swap them (about 3% of seeds at test-1 size do:
// 6 of seeds 1..141). The tie-equivalence check must accept those swaps and
// still reject a real id bug. Seeds 26, 37, 57, 70 each have one swapped row;
// seed 1 has none and carries the negative control.
static void near_tie_tolerance(Reporter& R) {
  int64_t swapped_rows = 0;
  for (uint64_t seed : {1, 26, 37, 57, 70}) {
    Test1Config c;
    c.seed_base = 1000 + seed;
    c.seed_query = 2000 + seed;
    const Test1Data t = make_test1_data(c);
    std::vector<float> ref_d(c.nq * c.k), f_d(c.nq * c.k);
    std::vector<int32_t> ref_i(c.nq * c.k), f_i(c.nq * c.k);
    cpu_knn(t.base.data(), c.nb, t.queries.data(), c.nq, c.d, c.k, ref_d.data(), ref_i.data());
    float_knn(t.base.data(), c.nb, t.queries.data(), c.nq, c.d, c.k, f_d.data(), f_i.data());
    swapped_rows +=
        compare_knn(ref_d.data(), ref_i.data(), f_d.data(), f_i.data(), c.nq, c.k)
            .rows_with_id_mismatch;
    const int64_t nte = rows_not_tie_equivalent(t.base.data(), c.nb, t.queries.data(), c.d,
                                                ref_d.data(), ref_i.data(), f_i.data(), c.nq,
                                                c.k, 1e-5);
    EXPECT(R, nte == 0, "seed %llu: %lld float rows differ beyond near-ties",
           (unsigned long long)seed, (long long)nte);

    if (seed == 1) {  // negative control: ids off by one (e.g. a missing +offset)
      std::vector<int32_t> shifted(ref_i);
      for (int32_t& id : shifted) id = (id + 1) % static_cast<int32_t>(c.nb);
      const int64_t caught = rows_not_tie_equivalent(t.base.data(), c.nb, t.queries.data(), c.d,
                                                     ref_d.data(), ref_i.data(), shifted.data(),
                                                     c.nq, c.k, 1e-5);
      EXPECT(R, caught == c.nq, "off-by-one ids: only %lld of %lld rows flagged",
             (long long)caught, (long long)c.nq);
    }
  }
  EXPECT(R, swapped_rows >= 4, "expected near-tie swaps on seeds 26/37/57/70, got %lld rows",
         (long long)swapped_rows);
  std::printf("  near-tie seeds 26/37/57/70: %lld float rows swap neighbours, all "
              "tie-equivalent; off-by-one ids flagged in every row\n",
              (long long)swapped_rows);
}

static void thread_count_invariance(Reporter& R) {
  Test1Config c;
  c.nq = 37;  // not a multiple of the thread counts
  c.nb = 3001;
  std::vector<float> base(c.nb * c.d), queries(c.nq * c.d);
  fill_uniform(base.data(), base.size(), 11);
  fill_uniform(queries.data(), queries.size(), 12);

  const int saved = omp_get_max_threads();
  std::vector<float> d1(c.nq * c.k), dt(c.nq * c.k);
  std::vector<int32_t> i1(c.nq * c.k), it(c.nq * c.k);
  omp_set_num_threads(1);
  cpu_knn(base.data(), c.nb, queries.data(), c.nq, c.d, c.k, d1.data(), i1.data());
  for (int threads : {2, 3, 8}) {
    omp_set_num_threads(threads);
    cpu_knn(base.data(), c.nb, queries.data(), c.nq, c.d, c.k, dt.data(), it.data());
    EXPECT(R, it == i1 && dt == d1, "result with %d threads differs from 1 thread", threads);
  }
  omp_set_num_threads(saved);
}

static void ties_and_edges(Reporter& R) {
  // d = 2. Row 0 is far; rows 1..4 are all at distance 1 from the origin.
  // A heap that replaced on "<=" would keep the later ids 3, 4.
  {
    const float base[] = {2, 0, 0, 1, 1, 0, 0, -1, -1, 0};
    const float query[] = {0, 0};
    float d[5];
    int32_t id[5];
    cpu_knn(base, 5, query, 1, 2, 2, d, id);
    EXPECT(R, id[0] == 1 && id[1] == 2 && d[0] == 1.0f && d[1] == 1.0f,
           "tie-break: expected ids 1,2 at dist 1, got %d,%d at %g,%g", id[0], id[1], d[0], d[1]);
    cpu_knn(base, 5, query, 1, 2, 5, d, id);
    EXPECT(R, id[0] == 1 && id[1] == 2 && id[2] == 3 && id[3] == 4 && id[4] == 0,
           "tie-break k=5: got %d,%d,%d,%d,%d", id[0], id[1], id[2], id[3], id[4]);
  }
  // Exact duplicates of one vector at ids 3, 12, 40; query equals that vector.
  {
    const int nb = 50, dim = 16, k = 4;
    std::vector<float> base(nb * dim);
    fill_uniform(base.data(), base.size(), 99);
    for (int dup : {3, 12})
      std::copy(base.begin() + 40 * dim, base.begin() + 41 * dim, base.begin() + dup * dim);
    std::vector<float> query(base.begin() + 40 * dim, base.begin() + 41 * dim);
    float d[k];
    int32_t id[k];
    cpu_knn(base.data(), nb, query.data(), 1, dim, k, d, id);
    EXPECT(R, id[0] == 3 && id[1] == 12 && id[2] == 40 && d[0] == 0 && d[1] == 0 && d[2] == 0,
           "duplicates: expected ids 3,12,40 at dist 0, got %d,%d,%d", id[0], id[1], id[2]);
    EXPECT(R, d[3] > 0, "4th neighbour should be a different vector");
  }
  // k > nb: tail padded with (inf, -1).
  {
    const float base[] = {0, 3, 1};
    const float query[] = {0.9f};
    float d[5];
    int32_t id[5];
    cpu_knn(base, 3, query, 1, 1, 5, d, id);
    EXPECT(R, id[0] == 2 && id[1] == 0 && id[2] == 1 && id[3] == kNoId && id[4] == kNoId,
           "k > nb: got ids %d,%d,%d,%d,%d", id[0], id[1], id[2], id[3], id[4]);
    EXPECT(R, std::isinf(d[3]) && std::isinf(d[4]), "k > nb: padding distances must be inf");
  }
  // Empty base and empty query batch.
  {
    const float query[] = {1, 2};
    float d[2];
    int32_t id[2];
    cpu_knn(nullptr, 0, query, 1, 2, 2, d, id);
    EXPECT(R, id[0] == kNoId && id[1] == kNoId, "nb = 0 must give only padding");
    cpu_knn(query, 1, nullptr, 0, 2, 2, nullptr, nullptr);  // nq = 0: no-op
  }
}

int main() {
  Reporter R("test_cpu_ref");
  test1_reference(R);
  near_tie_tolerance(R);
  thread_count_invariance(R);
  ties_and_edges(R);
  std::printf("  test 1 status: CPU reference validated; the v0 comparison is added in Phase 1\n");
  return R.finish();
}
