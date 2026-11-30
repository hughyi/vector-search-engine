// test_topk_merge.cpp -- host-side merge of per-shard top-k lists.
//
// The merged result must equal "concatenate everything with global ids, sort
// by (dist, id), take k", including when distances tie across shards (the
// tie must go to the smaller GLOBAL id) and when short shards are padded.
#include <algorithm>
#include <random>
#include <vector>

#include "test_util.h"
#include "topk_merge.h"

using namespace vs;
using namespace vs_test;

static void random_merge_case(Reporter& R, int m, int k, int64_t nq, uint64_t seed) {
  std::mt19937_64 rng(seed);
  const int shard_rows = 50;  // local ids 0..49 in every shard, so they overlap
  std::vector<std::vector<float>> dists(m, std::vector<float>(nq * k));
  std::vector<std::vector<int32_t>> ids(m, std::vector<int32_t>(nq * k));
  std::vector<int64_t> offset(m);
  for (int j = 0; j < m; ++j) offset[j] = static_cast<int64_t>(j) * shard_rows;

  std::vector<float> want_d(nq * k);
  std::vector<int32_t> want_i(nq * k);
  for (int64_t q = 0; q < nq; ++q) {
    std::vector<Neighbor> pool;
    for (int j = 0; j < m; ++j) {
      // Some shards have fewer than k valid results (padding at the tail).
      const int valid = static_cast<int>(rng() % (std::min(k, shard_rows) + 1));
      std::vector<int32_t> local(shard_rows);
      for (int i = 0; i < shard_rows; ++i) local[i] = i;
      std::shuffle(local.begin(), local.end(), rng);
      std::vector<Neighbor> list;
      for (int r = 0; r < valid; ++r) {
        // Only 4 distinct distances, so ties within and across shards are common.
        const float dist = 0.5f * static_cast<float>(1 + rng() % 4);
        list.push_back({dist, local[r]});
        pool.push_back({dist, static_cast<int32_t>(local[r] + offset[j])});
      }
      std::sort(list.begin(), list.end(),
                [](const Neighbor& a, const Neighbor& b) { return result_less(a, b); });
      for (int r = 0; r < k; ++r) {
        dists[j][q * k + r] = r < valid ? list[r].dist : kNoDist;
        ids[j][q * k + r] = r < valid ? list[r].id : kNoId;
      }
    }
    std::sort(pool.begin(), pool.end(),
              [](const Neighbor& a, const Neighbor& b) { return result_less(a, b); });
    for (int r = 0; r < k; ++r) {
      const bool have = r < static_cast<int>(pool.size());
      want_d[q * k + r] = have ? pool[r].dist : kNoDist;
      want_i[q * k + r] = have ? pool[r].id : kNoId;
    }
  }

  std::vector<const float*> dp(m);
  std::vector<const int32_t*> ip(m);
  for (int j = 0; j < m; ++j) {
    dp[j] = dists[j].data();
    ip[j] = ids[j].data();
  }
  std::vector<float> got_d(nq * k);
  std::vector<int32_t> got_i(nq * k);
  merge_topk_lists(m, dp.data(), ip.data(), offset.data(), nq, k, got_d.data(), got_i.data());

  const KnnDiff diff = compare_knn(want_d.data(), want_i.data(), got_d.data(), got_i.data(), nq, k);
  EXPECT(R, diff.rows_with_id_mismatch == 0 && diff.max_rel_dist_err == 0.0,
         "merge m=%d k=%d: %lld rows differ from sort-all (first row %lld)", m, k,
         (long long)diff.rows_with_id_mismatch, (long long)diff.first_bad_row);
}

static void cross_shard_tie(Reporter& R) {
  // Shard 0 (offset 100) and shard 1 (offset 0) both hold a vector at dist 1.
  // Local ids say shard 0 wins (local 2 < local 7), global ids say shard 1
  // wins (global 7 < global 102). The merge must use global ids.
  const int k = 2;
  const float d0[] = {1.0f, 5.0f}, d1[] = {1.0f, 6.0f};
  const int32_t i0[] = {2, 3}, i1[] = {7, 8};
  const float* dp[] = {d0, d1};
  const int32_t* ip[] = {i0, i1};
  const int64_t off[] = {100, 0};
  float out_d[k];
  int32_t out_i[k];
  merge_topk_lists(2, dp, ip, off, 1, k, out_d, out_i);
  EXPECT(R, out_i[0] == 7 && out_i[1] == 102, "cross-shard tie: expected 7,102, got %d,%d",
         out_i[0], out_i[1]);
}

static void single_list_and_padding(Reporter& R) {
  // m = 1 with an offset is just "shift the ids"; padding keeps kNoId.
  const float d0[] = {0.1f, 0.2f, kNoDist};
  const int32_t i0[] = {4, 0, kNoId};
  const float* dp[] = {d0};
  const int32_t* ip[] = {i0};
  const int64_t off[] = {1000};
  float out_d[3];
  int32_t out_i[3];
  merge_topk_lists(1, dp, ip, off, 1, 3, out_d, out_i);
  EXPECT(R, out_i[0] == 1004 && out_i[1] == 1000 && out_i[2] == kNoId,
         "m=1: got %d,%d,%d", out_i[0], out_i[1], out_i[2]);
}

int main() {
  Reporter R("test_topk_merge");
  uint64_t seed = 1;
  for (int m : {1, 2, 3, 5})
    for (int k : {1, 10, 33}) random_merge_case(R, m, k, 40, seed++);
  cross_shard_tie(R);
  single_list_and_padding(R);
  return R.finish();
}
