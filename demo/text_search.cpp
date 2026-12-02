// Adapter for one live text query using the engine's shard search and merge.
#include "cpu_ref.h"
#include "topk_merge.h"

extern "C" void search_text(const float* base, int n, int dim, const float* query,
                            float* distances, int32_t* ids, int32_t* candidates) {
    constexpr int k = 5;
    const int split = n / 2;
    const int64_t offsets[] = {0, split};
    float local[2][k];
    const float* lists[] = {local[0], local[1]};
    const int32_t* indices[] = {candidates, candidates + k};
    vs::cpu_knn(base, split, query, 1, dim, k, local[0], candidates);
    vs::cpu_knn(base + static_cast<int64_t>(split) * dim, n - split, query, 1,
                dim, k, local[1], candidates + k);
    vs::merge_topk_lists(2, lists, indices, offsets, 1, k, distances, ids);
    for (int i = k; i < 2 * k; ++i) candidates[i] += split;
}
