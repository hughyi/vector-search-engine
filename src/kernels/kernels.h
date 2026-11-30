// kernels.h -- launchers for the CUDA kernels in src/kernels/ (internal).
//
// search_gpu.cu strings them together into the chunked search. Every
// launcher is asynchronous on the given stream and checks the launch
// configuration (CUDA_CHECK_LAUNCH); faults inside a kernel surface at the
// next synchronization.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace vs {
namespace gpu {

// Blocks for a grid-stride loop over n items: one item per thread up to a
// cap, beyond which the threads loop (see the pi.cu tags in the kernels).
inline unsigned grid_stride_blocks(int64_t n, int threads_per_block) {
  const int64_t b = (n + threads_per_block - 1) / threads_per_block;
  return static_cast<unsigned>(b < 1 ? 1 : (b > 65535 ? 65535 : b));
}

// ---- norms.cu ----------------------------------------------------------
// norms[i] = ||x_i||^2 for the n rows of x (row-major n x d).
void launch_norms(const float* d_x, int64_t n, int d, float* d_norms, cudaStream_t stream);

// ---- distance.cu -------------------------------------------------------
// Copies the vector dimension into the __constant__ memory read by the
// hand-written distance kernels. Each device has its own copy: call it with
// the device current, before launching those kernels there. Synchronous.
void set_distance_constants(int d);

// v0: tile[i*nx + j] = ||q_i - x_j||^2 for nq queries and nx base rows
// (row-major, contiguous). Needs set_distance_constants(d) first.
void launch_distance_v0(const float* d_q, int nq, const float* d_x, int nx, float* d_tile,
                        cudaStream_t stream);

// ---- topk.cu -----------------------------------------------------------
// Sets n (dist, id) slots to the padding value (kNoDist, kNoId).
void launch_fill_padding(float* d_dist, int32_t* d_ids, int64_t n, cudaStream_t stream);

// Scratch buffers of the t0 top-k for a rows x cols tile.
struct T0Scratch {
  float* keys_out = nullptr;    // rows*cols  distances, sorted per row
  int32_t* vals_in = nullptr;   // rows*cols  column index of each distance
  int32_t* vals_out = nullptr;  // rows*cols  column indices in sorted order
  int* offsets = nullptr;       // rows+1     row starts (CUB segment offsets)
  void* temp = nullptr;         // CUB temporary storage
  size_t temp_bytes = 0;        // its size; at least t0_temp_bytes(rows, cols)
};

// CUB temporary storage t0 needs for a rows x cols tile (rows*cols < 2^31).
size_t t0_temp_bytes(int rows, int cols);

// t0: for each row of a rows x cols tile, the k smallest (dist, column)
// pairs in result_less order -> out (rows x k). Ids are column indices,
// i.e. local to the tile; rows with cols < k are padded with (kNoDist, kNoId).
void launch_topk_t0(const float* d_tile, int rows, int cols, int k, const T0Scratch& s,
                    float* d_out_dist, int32_t* d_out_ids, cudaStream_t stream);

// Running top-k merge, k + k -> k per row:
//   out = the k smallest of run (global ids) and cand (local ids + cand_offset)
// by result_less. Rows of run and cand are sorted; out must not alias them.
void launch_merge_running_topk(const float* d_run_dist, const int32_t* d_run_ids,
                               const float* d_cand_dist, const int32_t* d_cand_ids,
                               int64_t cand_offset, int rows, int k, float* d_out_dist,
                               int32_t* d_out_ids, cudaStream_t stream);

}  // namespace gpu
}  // namespace vs
