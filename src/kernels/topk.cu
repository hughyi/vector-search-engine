// topk.cu -- per-row top-k of a distance tile, and the running top-k merge
// across base chunks.
//
//   t0  sort every row with CUB, keep the first k     (implemented)
//   t1  one warp per row, warp-shuffle bitonic merge  (not yet)
//   t2  one block per row, shared-memory bitonic      (not yet)
//
// [CSCI596: order-invariant summation] Every version returns each row in
// (dist, id) order, ties broken by the smaller id (result_less), so results
// do not depend on chunk size, GPU count or merge order.
#include <cub/version.cuh>
#if CUB_VERSION < 101500
#error "t0 needs cub::DeviceSegmentedSort, which arrived in CUB 1.15 (CUDA 11.6)"
#endif
#include <cub/device/device_segmented_sort.cuh>

#include <climits>
#include <string>

#include "common.h"
#include "kernels.h"
#include "topk_merge.h"

namespace vs {
namespace gpu {

namespace {
constexpr int kThreads = 256;

// [CSCI596: pi.cu thread interleaving] All the helper kernels below are
// grid-stride loops: i += nthreads*nblocks.
__global__ void fill_padding_kernel(float* __restrict__ dist, int32_t* __restrict__ ids,
                                    int64_t n) {
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += stride) {
    dist[i] = kNoDist;
    ids[i] = kNoId;
  }
}

// vals[e] = column of element e in a row-major tile with `cols` columns.
__global__ void column_index_kernel(int32_t* __restrict__ vals, int64_t total, int cols) {
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (int64_t e = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; e < total;
       e += stride)
    vals[e] = static_cast<int32_t>(e % cols);
}

// offsets[r] = r*cols for r = 0..rows: row r is the segment [offsets[r], offsets[r+1]).
__global__ void row_offsets_kernel(int* __restrict__ offsets, int rows, int cols) {
  const int stride = blockDim.x * gridDim.x;
  for (int r = blockIdx.x * blockDim.x + threadIdx.x; r <= rows; r += stride)
    offsets[r] = r * cols;
}

// out[r][j] = sorted[r][j] for j < min(k, cols); padding after that.
__global__ void first_k_kernel(const float* __restrict__ sorted_dist,
                               const int32_t* __restrict__ sorted_ids, int rows, int cols, int k,
                               float* __restrict__ out_dist, int32_t* __restrict__ out_ids) {
  const int64_t total = static_cast<int64_t>(rows) * k;
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (int64_t e = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; e < total;
       e += stride) {
    const int64_t r = e / k;
    const int j = static_cast<int>(e - r * k);
    if (j < cols) {
      out_dist[e] = sorted_dist[r * cols + j];
      out_ids[e] = sorted_ids[r * cols + j];
    } else {
      out_dist[e] = kNoDist;
      out_ids[e] = kNoId;
    }
  }
}

// One thread per row merges two sorted lists of length k, keeping the k
// smallest. cand ids become global by adding the chunk offset; padding
// (kNoId) stays padding. Cheap at k = 10; at k >= 100 a thread walks long
// uncoalesced rows, so revisit (warp per row) when E3 measures large k.
__global__ void merge_running_topk_kernel(const float* __restrict__ run_dist,
                                          const int32_t* __restrict__ run_ids,
                                          const float* __restrict__ cand_dist,
                                          const int32_t* __restrict__ cand_ids,
                                          int64_t cand_offset, int rows, int k,
                                          float* __restrict__ out_dist,
                                          int32_t* __restrict__ out_ids) {
  const int stride = blockDim.x * gridDim.x;
  for (int r = blockIdx.x * blockDim.x + threadIdx.x; r < rows; r += stride) {
    const int64_t base = static_cast<int64_t>(r) * k;
    const float* rd = run_dist + base;
    const int32_t* ri = run_ids + base;
    const float* cd = cand_dist + base;
    const int32_t* ci = cand_ids + base;
    auto global = [cand_offset](int32_t local) {
      return local == kNoId ? kNoId : static_cast<int32_t>(local + cand_offset);
    };
    int a = 0, b = 0;
    float ad = rd[0], bd = cd[0];
    int32_t ai = ri[0], bi = global(ci[0]);
    for (int o = 0; o < k; ++o) {
      // a + b == o < k, so at least one list still has entries. On equal
      // (dist, id) -- only possible for two padding entries -- take run.
      const bool take_run = a < k && (b >= k || !result_less(bd, bi, ad, ai));
      if (take_run) {
        out_dist[base + o] = ad;
        out_ids[base + o] = ai;
        if (++a < k) { ad = rd[a]; ai = ri[a]; }
      } else {
        out_dist[base + o] = bd;
        out_ids[base + o] = bi;
        if (++b < k) { bd = cd[b]; bi = global(ci[b]); }
      }
    }
  }
}
}  // namespace

void launch_fill_padding(float* d_dist, int32_t* d_ids, int64_t n, cudaStream_t stream) {
  if (n <= 0) return;
  fill_padding_kernel<<<grid_stride_blocks(n, kThreads), kThreads, 0, stream>>>(d_dist, d_ids, n);
  CUDA_CHECK_LAUNCH();
}

size_t t0_temp_bytes(int rows, int cols) {
  const int64_t items = static_cast<int64_t>(rows) * cols;
  VS_REQUIRE(rows >= 0 && cols >= 0 && items <= INT_MAX,
             "t0 sorts a tile with int item counts: rows*cols = " + std::to_string(items) +
                 " must be < 2^31 (lower query_batch or base_chunk)");
  size_t bytes = 0;
  CUDA_CHECK(cub::DeviceSegmentedSort::StableSortPairs(
      nullptr, bytes, static_cast<const float*>(nullptr), static_cast<float*>(nullptr),
      static_cast<const int32_t*>(nullptr), static_cast<int32_t*>(nullptr),
      static_cast<int>(items), rows, static_cast<const int*>(nullptr),
      static_cast<const int*>(nullptr)));
  return bytes;
}

// t0, the correctness baseline: sort each whole row, keep the first k.
// StableSortPairs keeps equal distances in input order, and the values are
// the column indices in increasing order, so the sort yields exactly the
// (dist, id) order of result_less on every CUB path (radix sort and the
// small-segment merge sorts are stable; both treat -0.0 as +0.0). Distances
// must not be NaN.
//
// Memory: about 6x the tile (keys_out, vals_in, vals_out, plus CUB's own
// double buffer in temp). The DoubleBuffer overload could reuse the tile as
// one of the buffers; t0 is the baseline, so it stays the simple version.
// Above 500 rows CUB also syncs the stream once per call (it copies segment
// group sizes to the host), so t0 cannot overlap with copies on another stream.
void launch_topk_t0(const float* d_tile, int rows, int cols, int k, const T0Scratch& s,
                    float* d_out_dist, int32_t* d_out_ids, cudaStream_t stream) {
  if (rows <= 0) return;
  const int64_t items = static_cast<int64_t>(rows) * cols;
  if (items > 0) {
    VS_REQUIRE(s.temp_bytes >= t0_temp_bytes(rows, cols), "t0 scratch too small");
    column_index_kernel<<<grid_stride_blocks(items, kThreads), kThreads, 0, stream>>>(
        s.vals_in, items, cols);
    CUDA_CHECK_LAUNCH();
    row_offsets_kernel<<<grid_stride_blocks(rows + 1, kThreads), kThreads, 0, stream>>>(
        s.offsets, rows, cols);
    CUDA_CHECK_LAUNCH();
    size_t bytes = s.temp_bytes;
    CUDA_CHECK(cub::DeviceSegmentedSort::StableSortPairs(
        s.temp, bytes, d_tile, s.keys_out, s.vals_in, s.vals_out, static_cast<int>(items), rows,
        static_cast<const int*>(s.offsets), static_cast<const int*>(s.offsets + 1), stream));
  }
  const int64_t out_n = static_cast<int64_t>(rows) * k;
  first_k_kernel<<<grid_stride_blocks(out_n, kThreads), kThreads, 0, stream>>>(
      s.keys_out, s.vals_out, rows, cols, k, d_out_dist, d_out_ids);
  CUDA_CHECK_LAUNCH();
}

void launch_merge_running_topk(const float* d_run_dist, const int32_t* d_run_ids,
                               const float* d_cand_dist, const int32_t* d_cand_ids,
                               int64_t cand_offset, int rows, int k, float* d_out_dist,
                               int32_t* d_out_ids, cudaStream_t stream) {
  if (rows <= 0) return;
  merge_running_topk_kernel<<<grid_stride_blocks(rows, kThreads), kThreads, 0, stream>>>(
      d_run_dist, d_run_ids, d_cand_dist, d_cand_ids, cand_offset, rows, k, d_out_dist,
      d_out_ids);
  CUDA_CHECK_LAUNCH();
}

}  // namespace gpu
}  // namespace vs
