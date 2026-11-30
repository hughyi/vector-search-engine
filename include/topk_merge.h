// topk_merge.h -- result type, the (dist, id) ordering, and host-side merging
// of per-shard top-k lists.
//
// [CSCI596: MapReduce] Each shard's top-k is the "map" output; merging the
// sorted lists of all shards into one top-k is the "reduce".
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "common.h"

namespace vs {

// Padding for result slots that have no neighbour (k > rows searched).
constexpr int32_t kNoId = -1;
constexpr float kNoDist = std::numeric_limits<float>::infinity();

// One result. The {float, int} layout matches MPI_FLOAT_INT, so arrays of
// Neighbor can be sent or reduced by MPI directly (e.g. by a custom MPI_Op).
struct Neighbor {
  float dist;
  int32_t id;
};
static_assert(sizeof(Neighbor) == 8, "Neighbor must match MPI_FLOAT_INT (float, int)");

// [CSCI596: order-invariant summation] A total order on results: by distance,
// then by id. Without a deterministic tie-break, which of two equidistant
// vectors lands in the top-k would depend on chunk size, GPU count and merge
// order. Ids compare as unsigned, so kNoId (-1) sorts after every real id.
// Distances must not be NaN (NaN is unordered and would break the sort).
VS_HD inline bool result_less(float da, int32_t ia, float db, int32_t ib) {
  return da < db || (da == db && static_cast<uint32_t>(ia) < static_cast<uint32_t>(ib));
}
VS_HD inline bool result_less(const Neighbor& a, const Neighbor& b) {
  return result_less(a.dist, a.id, b.dist, b.id);
}

// Merges m top-k lists per query into one top-k list per query.
//
//   dists[j], ids[j] : list j, row-major nq x k, each row sorted by result_less
//                      on its LOCAL ids, padded with (kNoDist, kNoId)
//   id_offset[j]     : added to list j's ids to make them global (e.g. the
//                      shard's first row); nullptr means all offsets are 0
//   out_dist/out_ids : nq x k; must not alias the inputs
//
// Adding a constant offset keeps each list's order, and ties between lists are
// broken by GLOBAL id, so the merged result is the same however the database
// was split. Merged global ids must fit in int32 (N < 2^31).
inline void merge_topk_lists(int m, const float* const* dists, const int32_t* const* ids,
                             const int64_t* id_offset, int64_t nq, int k, float* out_dist,
                             int32_t* out_ids) {
  VS_REQUIRE(m >= 1 && k >= 1 && nq >= 0, "merge_topk_lists(m=" + std::to_string(m) +
                                              ", k=" + std::to_string(k) + ")");
  auto global_id = [&](int j, int32_t local) -> int32_t {
    if (local == kNoId) return kNoId;
    const int64_t g = static_cast<int64_t>(local) + (id_offset ? id_offset[j] : 0);
    VS_REQUIRE(g >= 0 && g <= std::numeric_limits<int32_t>::max(),
               "global id " + std::to_string(g) + " does not fit in int32");
    return static_cast<int32_t>(g);
  };

  std::vector<int> pos(static_cast<size_t>(m));
  for (int64_t q = 0; q < nq; ++q) {
    const int64_t row = q * k;
    std::fill(pos.begin(), pos.end(), 0);
    for (int r = 0; r < k; ++r) {
      // r < k entries taken so far, so at least one list still has pos < k.
      int best = -1;
      float best_d = kNoDist;
      int32_t best_id = kNoId;
      for (int j = 0; j < m; ++j) {
        if (pos[j] >= k) continue;
        const float dj = dists[j][row + pos[j]];
        const int32_t ij = global_id(j, ids[j][row + pos[j]]);
        if (best < 0 || result_less(dj, ij, best_d, best_id)) {
          best = j;
          best_d = dj;
          best_id = ij;
        }
      }
      out_dist[row + r] = best_d;
      out_ids[row + r] = best_id;
      ++pos[best];
    }
  }
}

// Merges two sets of per-query top-k lists that already hold GLOBAL ids:
// inout[q] = the k smallest of in[q] and inout[q] by result_less. Both
// inputs are nq x k, each row sorted. This is the combining step of the
// custom MPI_Op reduction (mpi_topk_op): result_less is a total order, so the
// step is associative and commutative and any reduction tree gives the same
// answer.
inline void merge_topk_pair(const Neighbor* in, Neighbor* inout, int64_t nq, int k) {
  std::vector<Neighbor> merged(static_cast<size_t>(k));
  for (int64_t q = 0; q < nq; ++q) {
    const Neighbor* a = in + q * k;
    Neighbor* b = inout + q * k;
    int i = 0, j = 0;
    for (int r = 0; r < k; ++r) {
      // i + j == r < k, so at least one list still has entries.
      if (j >= k || (i < k && !result_less(b[j], a[i])))
        merged[r] = a[i++];
      else
        merged[r] = b[j++];
    }
    std::copy(merged.begin(), merged.end(), b);
  }
}

}  // namespace vs
