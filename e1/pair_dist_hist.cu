// pair_dist_hist.cu -- pdf.cu from the course, taken from 3 to d dimensions.
//
// pdf.cu histograms the distances between all pairs of atoms; here the atoms
// are d-dimensional vectors (no periodic boundary). The structure is the
// same: a 2D grid of blocks decomposes the (i, j) pair space, the threads of
// a block interleave over i, and the histogram update is an atomicAdd.
// The GPU histogram must equal pair_hist_cpu count for count (see e1.h).
#include <cuda_runtime.h>

#include <algorithm>

#include "e1.h"

namespace e1 {

namespace {

// [CSCI596: pdf.cu __constant__ memory + cudaMemcpyToSymbol] read-only
// parameters every thread needs.
__constant__ int c_dim;
__constant__ int c_nbins;
__constant__ float c_inv_width;

__global__ void pair_hist_kernel(const float* __restrict__ x, int64_t n,
                                 unsigned long long* hist) {
  // [CSCI596: pdf.cu block decomposition] blockIdx.x takes a range of i and
  // blockIdx.y a range of j; the last block in each direction takes the
  // remainder: if (blockIdx.x == gridDim.x-1) iBlockEnd = DN
  const int64_t per_i = n / gridDim.x, per_j = n / gridDim.y;
  const int64_t i_begin = per_i * blockIdx.x;
  const int64_t i_end = (blockIdx.x == gridDim.x - 1) ? n : i_begin + per_i;
  const int64_t j_begin = per_j * blockIdx.y;
  const int64_t j_end = (blockIdx.y == gridDim.y - 1) ? n : j_begin + per_j;
  if (j_end <= i_begin + 1) return;  // every pair of this block has j <= i
  // [CSCI596: pdf.cu thread interleaving] thread t takes i = i_begin + t,
  // i_begin + t + blockDim.x, ...
  for (int64_t i = i_begin + threadIdx.x; i < i_end; i += blockDim.x) {
    const float* xi = x + i * c_dim;
    for (int64_t j = (j_begin > i + 1 ? j_begin : i + 1); j < j_end; ++j) {
      const int b = dist_bin(sq_dist_fma(xi, x + j * c_dim, c_dim), c_inv_width, c_nbins);
      // [CSCI596: pdf.cu race condition -> atomicAdd] many threads update the
      // same bin at once.
      atomicAdd(&hist[b], 1ULL);
    }
  }
}

}  // namespace

bool pair_hist_gpu_available() {
  int count = 0;
  return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

void pair_hist_gpu(const float* x, int64_t n, int d, float inv_width, int nbins, uint64_t* hist) {
  static_assert(sizeof(unsigned long long) == sizeof(uint64_t), "64-bit counters");
  float* d_x = nullptr;
  unsigned long long* d_hist = nullptr;
  const size_t bytes = static_cast<size_t>(n) * d * sizeof(float);
  CUDA_CHECK(cudaMalloc(&d_x, bytes > 0 ? bytes : sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_hist, static_cast<size_t>(nbins) * sizeof(unsigned long long)));
  if (bytes > 0) CUDA_CHECK(cudaMemcpy(d_x, x, bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(d_hist, 0, static_cast<size_t>(nbins) * sizeof(unsigned long long)));
  CUDA_CHECK(cudaMemcpyToSymbol(c_dim, &d, sizeof(int)));
  CUDA_CHECK(cudaMemcpyToSymbol(c_nbins, &nbins, sizeof(int)));
  CUDA_CHECK(cudaMemcpyToSymbol(c_inv_width, &inv_width, sizeof(float)));

  // About 256 rows of i and of j per block; at most 1024 x 1024 blocks.
  const unsigned g = static_cast<unsigned>(std::max<int64_t>(1, std::min<int64_t>(1024, n / 256)));
  const dim3 grid(g, g), block(128);
  if (n > 1) {
    pair_hist_kernel<<<grid, block>>>(d_x, n, d_hist);
    CUDA_CHECK_LAUNCH();
  }
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<unsigned long long> h(static_cast<size_t>(nbins));
  CUDA_CHECK(cudaMemcpy(h.data(), d_hist, h.size() * sizeof(unsigned long long),
                        cudaMemcpyDeviceToHost));
  for (int b = 0; b < nbins; ++b) hist[b] += h[b];
  CUDA_CHECK(cudaFree(d_x));
  CUDA_CHECK(cudaFree(d_hist));
}

}  // namespace e1
