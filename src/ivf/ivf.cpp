// ivf.cpp -- build and search the IVF index (OpenMP). See ivf.h.
#include <algorithm>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

#include "common.h"
#include "ivf.h"
#include "topk_merge.h"

namespace vs {

IvfIndex build_ivf(const float* base, int64_t n, int d, const std::vector<float>& centroids,
                   int nlist) {
  VS_REQUIRE(n >= 0 && n <= std::numeric_limits<int32_t>::max(), "ids must fit in int32");
  VS_REQUIRE(static_cast<int64_t>(centroids.size()) == static_cast<int64_t>(nlist) * d,
             "centroids must be nlist x d");
  IvfIndex ix;
  ix.d = d;
  ix.nlist = nlist;
  ix.centroids = centroids;

  std::vector<int32_t> cell(static_cast<size_t>(n));
  assign_nearest(base, n, d, centroids.data(), nlist, cell.data());

  // [CSCI596: lmd.c linked-list cell method] First the lists exactly as lmd.c
  // builds its cells: next[i] = head[c]; head[c] = i.
  constexpr int64_t kEmpty = -1;
  std::vector<int64_t> head(static_cast<size_t>(nlist), kEmpty), next(static_cast<size_t>(n));
  std::vector<int64_t> count(static_cast<size_t>(nlist), 0);
  for (int64_t i = 0; i < n; ++i) {
    next[i] = head[cell[i]];
    head[cell[i]] = i;
    ++count[cell[i]];
  }

  // Then one contiguous array (CSR): offsets by a prefix sum of the list
  // sizes, and the vectors copied into list order. A linked list sends every
  // step to a random place in memory; scanning a list should read memory in
  // order, which caches and prefetchers (and a GPU's coalesced loads) need.
  // [CSCI596: OptMD lecture, data re-ordering for locality]
  ix.offsets.assign(static_cast<size_t>(nlist) + 1, 0);
  for (int c = 0; c < nlist; ++c) ix.offsets[c + 1] = ix.offsets[c] + count[c];
  ix.ids.resize(static_cast<size_t>(n));
  for (int c = 0; c < nlist; ++c) {
    // The linked list runs from the largest id down; fill from the end of the
    // list's range so ids come out ascending.
    int64_t pos = ix.offsets[c + 1];
    for (int64_t j = head[c]; j != kEmpty; j = next[j]) ix.ids[--pos] = static_cast<int32_t>(j);
  }
  ix.vectors.resize(static_cast<size_t>(n) * d);
#pragma omp parallel for schedule(static)
  for (int64_t p = 0; p < n; ++p)
    std::copy(base + static_cast<int64_t>(ix.ids[p]) * d, base + (static_cast<int64_t>(ix.ids[p]) + 1) * d,
              ix.vectors.begin() + p * d);
  return ix;
}

namespace {

// The nprobe nearest centroids of one query by (distance, index).
void nearest_lists(const IvfIndex& ix, const float* q, int nprobe, std::vector<Neighbor>& work,
                   int32_t* out) {
  work.resize(static_cast<size_t>(ix.nlist));
  for (int c = 0; c < ix.nlist; ++c)
    work[c] = {sq_dist_ref(q, ix.centroids.data() + static_cast<int64_t>(c) * ix.d, ix.d), c};
  std::partial_sort(work.begin(), work.begin() + nprobe, work.end(),
                    [](const Neighbor& a, const Neighbor& b) { return result_less(a, b); });
  for (int p = 0; p < nprobe; ++p) out[p] = work[p].id;
}

}  // namespace

void probe_lists(const IvfIndex& ix, const float* queries, int64_t nq, int nprobe, int32_t* out) {
  VS_REQUIRE(nprobe >= 1 && nprobe <= ix.nlist, "need 1 <= nprobe <= nlist");
#pragma omp parallel
  {
    std::vector<Neighbor> work;
#pragma omp for schedule(static)
    for (int64_t q = 0; q < nq; ++q) nearest_lists(ix, queries + q * ix.d, nprobe, work, out + q * nprobe);
  }
}

void search_ivf(const IvfIndex& ix, const float* queries, int64_t nq, int k, int nprobe,
                float* out_dist, int32_t* out_ids, int64_t* scanned) {
  VS_REQUIRE(k >= 1 && nprobe >= 1 && nprobe <= ix.nlist, "need k >= 1 and 1 <= nprobe <= nlist");
  const int d = ix.d;
  auto less = [](const Neighbor& a, const Neighbor& b) { return result_less(a, b); };
  int64_t total = 0;
  // Lists differ in size, so queries differ in cost: dynamic scheduling.
#pragma omp parallel reduction(+ : total)
  {
    // [CSCI596: hpi.c/hmd.c data privatization] per-thread heap and buffers
    std::vector<Neighbor> heap, work;
    std::vector<int32_t> lists(static_cast<size_t>(nprobe));
    heap.reserve(static_cast<size_t>(k));
#pragma omp for schedule(dynamic, 8)
    for (int64_t q = 0; q < nq; ++q) {
      const float* qv = queries + q * d;
      nearest_lists(ix, qv, nprobe, work, lists.data());
      heap.clear();
      for (int p = 0; p < nprobe; ++p) {
        const int c = lists[p];
        for (int64_t r = ix.offsets[c]; r < ix.offsets[c + 1]; ++r) {
          const Neighbor cand{sq_dist_ref(qv, ix.vectors.data() + r * d, d), ix.ids[r]};
          if (static_cast<int>(heap.size()) < k) {
            heap.push_back(cand);
            std::push_heap(heap.begin(), heap.end(), less);
          } else if (result_less(cand, heap.front())) {
            std::pop_heap(heap.begin(), heap.end(), less);
            heap.back() = cand;
            std::push_heap(heap.begin(), heap.end(), less);
          }
        }
        total += ix.list_size(c);
      }
      std::sort_heap(heap.begin(), heap.end(), less);
      const int found = static_cast<int>(heap.size());
      for (int r = 0; r < k; ++r) {
        out_dist[q * k + r] = r < found ? heap[r].dist : kNoDist;
        out_ids[q * k + r] = r < found ? heap[r].id : kNoId;
      }
    }
  }
  if (scanned) *scanned = total;
}

}  // namespace vs
