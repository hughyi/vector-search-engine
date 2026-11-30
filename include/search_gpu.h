// search_gpu.h -- single-GPU search (section 6.3): the one function the
// distributed engine calls on each GPU. Keep this interface stable.
#pragma once

#include <cstddef>
#include <cstdint>

#include "common.h"

namespace vs {

struct SearchParams {
  int k = 10;                        // neighbours per query, 1..kMaxK
  int query_batch = 1024;            // queries per tile
  int base_chunk = 1 << 20;          // database rows per tile (bounds tile memory)
  KernelVer kernel = KernelVer::V0;  // distance kernel (implemented: v0)
  TopkVer topk = TopkVer::T0;        // per-tile top-k (implemented: t0)
  int n_streams = 1;                 // 1 (two-stream overlap arrives in Phase 7)
};

constexpr int kMaxK = 1024;

// Device buffers that search_gpu reuses across calls on one device: the
// distance tile, top-k scratch, the running top-k, a CUDA stream and timing
// events. Buffers only grow. Opaque; create one per GPU (per OpenMP thread)
// and pass it to every call so the timed loop does no cudaMalloc.
struct SearchWorkspace;
SearchWorkspace* workspace_create();          // on the current device
void workspace_destroy(SearchWorkspace* ws);  // frees on the device it was created on
size_t workspace_bytes(const SearchWorkspace* ws);

// Searches nq queries against a database shard already resident on the
// current device. Writes the k nearest per query, (dist, id) ascending with
// ties broken by the smaller id; ids are LOCAL row indices (0..nb-1) and slots
// beyond nb are padded with (kNoDist, kNoId).
//
//   d_queries      nq x d on the device (row-major)
//   d_base         nb x d on the device; nb < 2^31
//   d_base_norms   ||x_i||^2 (compute_norms_gpu); only the GEMM-form kernels
//                  (v3/v4) read it, nullptr is fine for v0-v2
//   h_out_*        nq x k on the host; pinned memory makes the copies faster
//   t              if not null, this call's phase times are ADDED to *t
//   ws             if null, a temporary workspace is created and freed
//
// The inputs must be ready before the call: the workspace stream is a
// blocking stream, so it waits for work on the legacy default stream (e.g.
// cudaMemcpy uploads), but not under nvcc --default-stream per-thread, where
// the caller must synchronize first. Returns after the results are on the host.
// Memory: t0 needs about 6 x 4 bytes per tile element (query_batch x
// base_chunk), e.g. 24 GiB at the defaults; lower base_chunk on smaller GPUs. Fails loudly on bad
// parameters or a version that is not implemented yet.
void search_gpu(const float* d_queries, int nq, const float* d_base, const float* d_base_norms,
                int64_t nb, int d, const SearchParams& p, float* h_out_dist, int32_t* h_out_ids,
                Timings* t, SearchWorkspace* ws = nullptr);

// d_norms[i] = ||x_i||^2 for n rows. Synchronous.
void compute_norms_gpu(const float* d_x, int64_t n, int d, float* d_norms);

// The two steps of one tile, exposed for tests (v1/v2 vs v0, t1/t2 vs t0)
// and microbenchmarks. Both run on ws's stream and return when done.
//   distance_tile_gpu: d_tile[i*nx + j] = ||q_i - x_j||^2   (nq x nx)
//   topk_tile_gpu:     per row of a rows x cols tile, the k smallest
//                      (dist, column) pairs in (dist, id) order, padded
void distance_tile_gpu(KernelVer v, const float* d_q, int nq, const float* d_x,
                       const float* d_x_norms, int nx, int d, float* d_tile, SearchWorkspace* ws);
void topk_tile_gpu(TopkVer v, const float* d_tile, int rows, int cols, int k, float* d_out_dist,
                   int32_t* d_out_ids, SearchWorkspace* ws);

}  // namespace vs
