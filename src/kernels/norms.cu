// norms.cu -- squared norms ||x_i||^2 of database rows, for the GEMM form of
// the distance (v3/v4): ||q - x||^2 = ||q||^2 + ||x||^2 - 2 q.x
#include "common.h"
#include "kernels.h"

namespace vs {
namespace gpu {

// [CSCI596: pi.cu thread interleaving] Grid-stride loop: global thread t
// handles rows t, t + nthreads*nblocks, t + 2*nthreads*nblocks, ... as in
// pi.cu's "for (i = idx; i < NUM_STEP; i += nthreads*nblocks)", so any n
// works with a bounded grid.
__global__ void norms_kernel(const float* __restrict__ x, int64_t n, int d,
                             float* __restrict__ norms) {
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += stride) {
    const float* xi = x + i * d;
    float acc = 0.0f;
    for (int t = 0; t < d; ++t) acc += xi[t] * xi[t];
    norms[i] = acc;
  }
}

void launch_norms(const float* d_x, int64_t n, int d, float* d_norms, cudaStream_t stream) {
  if (n <= 0) return;
  constexpr int kThreads = 256;
  norms_kernel<<<grid_stride_blocks(n, kThreads), kThreads, 0, stream>>>(d_x, n, d, d_norms);
  CUDA_CHECK_LAUNCH();
}

}  // namespace gpu
}  // namespace vs
