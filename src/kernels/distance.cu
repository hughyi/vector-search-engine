// distance.cu -- squared-L2 distance tiles: the optimization ladder.
//
//   v0  direct per-pair loop on a 2D grid   (implemented)
//   v1  shared-memory tiles                 (not yet)
//   v2  register blocking                   (not yet)
//   v3  cuBLAS GEMM form                    (not yet)
//   v4  v3 in fp16 on tensor cores          (not yet)
// Every version stays selectable: the ladder itself is a result (E2).
#include <algorithm>

#include "common.h"
#include "kernels.h"

namespace vs {
namespace gpu {

// [CSCI596: pdf.cu __constant__ memory + cudaMemcpyToSymbol] Read-only
// parameters that every thread reads. Constant memory is cached, and a read
// is broadcast when all threads of a warp load the same address, as here.
// Each device holds its own copy, so each OpenMP thread sets it on its GPU.
__constant__ int c_dim;

void set_distance_constants(int d) {
  CUDA_CHECK(cudaMemcpyToSymbol(c_dim, &d, sizeof(int)));
}

// v0: each thread computes whole (query, base row) distances, reading both
// vectors straight from global memory.
//
// [CSCI596: pdf.cu block decomposition + thread interleaving] As in pdf.cu's
// pair-distance kernel, the 2D grid splits the pair space into blocks:
// blockIdx.x owns a contiguous range of queries, blockIdx.y a contiguous range
// of base rows, and the last block in each direction takes the remainder.
// Inside a block the threads interleave: thread (tx, ty) handles queries
// q_begin+ty, q_begin+ty+blockDim.y, ... against rows x_begin+tx,
// x_begin+tx+blockDim.x, ...
//
// threadIdx.x runs over base rows, so a warp writes 32 consecutive tile
// entries (coalesced) and reads the same query element (one broadcast). Its
// base-row reads are d floats apart, so every load touches 32 cache lines:
// that uncoalesced access is what v1's shared-memory tiles remove.
__global__ void distance_v0_kernel(const float* __restrict__ q, int nq,
                                   const float* __restrict__ x, int nx,
                                   float* __restrict__ tile) {
  const int d = c_dim;
  const int q_per = nq / gridDim.x;
  const int q_begin = q_per * blockIdx.x;
  // [CSCI596: pdf.cu remainder] if (blockIdx.x == gridDim.x-1) iBlockEnd = DN
  const int q_end = (blockIdx.x == gridDim.x - 1) ? nq : q_begin + q_per;
  const int x_per = nx / gridDim.y;
  const int x_begin = x_per * blockIdx.y;
  const int x_end = (blockIdx.y == gridDim.y - 1) ? nx : x_begin + x_per;

  for (int i = q_begin + threadIdx.y; i < q_end; i += blockDim.y) {
    const float* qi = q + static_cast<int64_t>(i) * d;
    float* row = tile + static_cast<int64_t>(i) * nx;
    for (int j = x_begin + threadIdx.x; j < x_end; j += blockDim.x) {
      const float* xj = x + static_cast<int64_t>(j) * d;
      float acc = 0.0f;
      for (int t = 0; t < d; ++t) {
        const float diff = qi[t] - xj[t];
        acc += diff * diff;
      }
      row[j] = acc;
    }
  }
}

void launch_distance_v0(const float* d_q, int nq, const float* d_x, int nx, float* d_tile,
                        cudaStream_t stream) {
  if (nq <= 0 || nx <= 0) return;
  // 32 x 8 threads, each block owning about 16 queries x 128 rows, so a thread
  // computes about 2 x 4 distances. The grid is sized so every block gets at
  // least that much (q_per, x_per >= 1) and the remainders stay below 16 and
  // 128. gridDim.y is capped at CUDA's 65535: tiles wider than 65535*128 rows
  // still work, but the last block's remainder then grows (keep base_chunk
  // below ~8M rows).
  const dim3 block(32, 8);
  const unsigned gx = static_cast<unsigned>(std::max(1, nq / 16));
  const unsigned gy = static_cast<unsigned>(std::min(65535, std::max(1, nx / 128)));
  distance_v0_kernel<<<dim3(gx, gy), block, 0, stream>>>(d_q, nq, d_x, nx, d_tile);
  CUDA_CHECK_LAUNCH();
}

}  // namespace gpu
}  // namespace vs
