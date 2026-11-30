// cpu_ref.cpp -- exact brute-force k-NN on the CPU (OpenMP). See cpu_ref.h.
#include "cpu_ref.h"

#include <omp.h>

#include <algorithm>
#include <limits>
#include <string>
#include <vector>

#include "common.h"
#include "topk_merge.h"

namespace vs {

void cpu_knn(const float* base, int64_t nb, const float* queries, int64_t nq, int d, int k,
             float* out_dist, int32_t* out_ids) {
  VS_REQUIRE(d > 0 && k > 0 && nb >= 0 && nq >= 0, "cpu_knn(d=" + std::to_string(d) +
                                                       ", k=" + std::to_string(k) + ")");
  VS_REQUIRE(nb <= std::numeric_limits<int32_t>::max(), "ids must fit in int32");

  auto less = [](const Neighbor& a, const Neighbor& b) { return result_less(a, b); };

  // One parallel region; queries are split among threads.
  #pragma omp parallel
  {
    // [CSCI596: hpi.c/hmd.c data privatization] Each thread owns its heap,
    // allocated inside the parallel region (no shared array of per-thread
    // accumulators to false-share). Threads write only their own query rows.
    std::vector<Neighbor> heap;
    heap.reserve(static_cast<size_t>(k));

    #pragma omp for schedule(static)
    for (int64_t q = 0; q < nq; ++q) {
      const float* qv = queries + q * d;
      heap.clear();
      // Max-heap of the k best so far (front = current worst under result_less).
      for (int64_t i = 0; i < nb; ++i) {
        const float* xv = base + i * d;
        double acc = 0.0;
        for (int j = 0; j < d; ++j) {
          const double t = static_cast<double>(qv[j]) - static_cast<double>(xv[j]);
          acc += t * t;
        }
        const Neighbor c{static_cast<float>(acc), static_cast<int32_t>(i)};
        if (static_cast<int>(heap.size()) < k) {
          heap.push_back(c);
          std::push_heap(heap.begin(), heap.end(), less);
        } else if (result_less(c, heap.front())) {
          std::pop_heap(heap.begin(), heap.end(), less);
          heap.back() = c;
          std::push_heap(heap.begin(), heap.end(), less);
        }
      }
      std::sort_heap(heap.begin(), heap.end(), less);  // ascending by (dist, id)

      float* od = out_dist + q * k;
      int32_t* oi = out_ids + q * k;
      const int found = static_cast<int>(heap.size());
      for (int r = 0; r < found; ++r) {
        od[r] = heap[r].dist;
        oi[r] = heap[r].id;
      }
      for (int r = found; r < k; ++r) {  // k > nb: pad
        od[r] = kNoDist;
        oi[r] = kNoId;
      }
    }
  }
}

}  // namespace vs
