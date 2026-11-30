// search_gpu.cu -- chunked single-GPU search (see search_gpu.h).
//
// The full nq x nb distance matrix never exists (the memory wall): queries go
// in batches, the database in chunks, and each (batch, chunk) tile is reduced
// to its per-row top-k right away and merged into a running top-k:
//
//   for each query batch Qb:
//     run = (+inf, -1) for every query
//     for each base chunk Xc (the last chunk takes the remainder):
//       D    = distance_tile(Qb, Xc)            v0..v4
//       cand = topk_per_row(D, k)                t0..t2, ids local to Xc
//       run  = merge(run, cand + offset of Xc)   ids become shard-local
//     copy run to the host
#include "search_gpu.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <limits>
#include <string>

#include "kernels/kernels.h"
#include "topk_merge.h"

namespace vs {

namespace {

// A device allocation that only grows; *total tracks the workspace's bytes.
template <typename T>
struct DeviceBuffer {
  T* ptr = nullptr;
  int64_t cap = 0;  // elements

  void reserve(int64_t n, size_t* total) {
    if (n <= cap) return;
    release(total);
    const size_t bytes = static_cast<size_t>(n) * sizeof(T);
    const cudaError_t err = cudaMalloc(&ptr, bytes);
    if (err != cudaSuccess) {
      ptr = nullptr;
      VS_FATAL("cudaMalloc of " + std::to_string(bytes >> 20) + " MiB failed (" +
               cudaGetErrorString(err) + ") with " + std::to_string(*total >> 20) +
               " MiB already in the search workspace; lower query_batch or base_chunk");
    }
    cap = n;
    *total += bytes;
  }
  void release(size_t* total) {
    if (ptr) CUDA_CHECK(cudaFree(ptr));  // cudaFree waits for work using it
    *total -= static_cast<size_t>(cap) * sizeof(T);
    ptr = nullptr;
    cap = 0;
  }
};

}  // namespace

struct SearchWorkspace {
  int device = -1;
  cudaStream_t stream = nullptr;
  cudaEvent_t ev[4] = {};  // phase boundaries within one chunk step
  size_t bytes = 0;        // device memory held by the buffers below

  DeviceBuffer<float> tile;  // query_batch x base_chunk distances

  // t0 scratch (see gpu::T0Scratch)
  DeviceBuffer<float> t0_keys;
  DeviceBuffer<int32_t> t0_vals_in, t0_vals_out;
  DeviceBuffer<int> t0_offsets;
  DeviceBuffer<char> t0_temp;

  // Per-tile candidates and the running top-k (double-buffered: the merge
  // reads run[cur] and writes run[1-cur]).
  DeviceBuffer<float> cand_dist, run_dist[2];
  DeviceBuffer<int32_t> cand_ids, run_ids[2];
};

SearchWorkspace* workspace_create() {
  auto* ws = new SearchWorkspace;
  CUDA_CHECK(cudaGetDevice(&ws->device));
  CUDA_CHECK(cudaStreamCreate(&ws->stream));
  for (cudaEvent_t& e : ws->ev) CUDA_CHECK(cudaEventCreate(&e));
  return ws;
}

void workspace_destroy(SearchWorkspace* ws) {
  if (!ws) return;
  int current = 0;
  CUDA_CHECK(cudaGetDevice(&current));
  CUDA_CHECK(cudaSetDevice(ws->device));
  size_t* b = &ws->bytes;
  ws->tile.release(b);
  ws->t0_keys.release(b);
  ws->t0_vals_in.release(b);
  ws->t0_vals_out.release(b);
  ws->t0_offsets.release(b);
  ws->t0_temp.release(b);
  ws->cand_dist.release(b);
  ws->cand_ids.release(b);
  for (int i = 0; i < 2; ++i) {
    ws->run_dist[i].release(b);
    ws->run_ids[i].release(b);
  }
  for (cudaEvent_t e : ws->ev) CUDA_CHECK(cudaEventDestroy(e));
  CUDA_CHECK(cudaStreamDestroy(ws->stream));
  CUDA_CHECK(cudaSetDevice(current));
  delete ws;
}

size_t workspace_bytes(const SearchWorkspace* ws) { return ws ? ws->bytes : 0; }

namespace {

void check_device(const SearchWorkspace* ws) {
  VS_REQUIRE(ws != nullptr, "null workspace");
  int current = 0;
  CUDA_CHECK(cudaGetDevice(&current));
  VS_REQUIRE(current == ws->device, "workspace belongs to device " + std::to_string(ws->device) +
                                        " but device " + std::to_string(current) +
                                        " is current");
}

void require_implemented(KernelVer kv, TopkVer tv) {
  VS_REQUIRE(kv == KernelVer::V0, std::string("distance kernel ") + to_string(kv) +
                                      " is not implemented yet (available: v0)");
  VS_REQUIRE(tv == TopkVer::T0,
             std::string("top-k ") + to_string(tv) + " is not implemented yet (available: t0)");
}

// t0 scratch for a rows x cols tile.
void reserve_t0(SearchWorkspace* ws, int rows, int cols) {
  const int64_t items = static_cast<int64_t>(rows) * cols;
  const size_t temp = gpu::t0_temp_bytes(rows, cols);  // also checks items < 2^31
  ws->t0_keys.reserve(items, &ws->bytes);
  ws->t0_vals_in.reserve(items, &ws->bytes);
  ws->t0_vals_out.reserve(items, &ws->bytes);
  ws->t0_offsets.reserve(static_cast<int64_t>(rows) + 1, &ws->bytes);
  ws->t0_temp.reserve(static_cast<int64_t>(std::max<size_t>(temp, 1)), &ws->bytes);
}

void run_distance(KernelVer v, const float* q, int nq, const float* x, const float* x_norms,
                  int nx, float* tile, cudaStream_t s) {
  (void)x_norms;  // read by the GEMM-form kernels (v3/v4)
  switch (v) {
    case KernelVer::V0:
      gpu::launch_distance_v0(q, nq, x, nx, tile, s);
      return;
    default:
      require_implemented(v, TopkVer::T0);
  }
}

void run_topk(TopkVer v, SearchWorkspace* ws, const float* tile, int rows, int cols, int k,
              float* out_dist, int32_t* out_ids) {
  switch (v) {
    case TopkVer::T0: {
      reserve_t0(ws, rows, cols);  // no-op once the buffers are big enough
      gpu::T0Scratch s;
      s.keys_out = ws->t0_keys.ptr;
      s.vals_in = ws->t0_vals_in.ptr;
      s.vals_out = ws->t0_vals_out.ptr;
      s.offsets = ws->t0_offsets.ptr;
      s.temp = ws->t0_temp.ptr;
      s.temp_bytes = static_cast<size_t>(ws->t0_temp.cap);
      gpu::launch_topk_t0(tile, rows, cols, k, s, out_dist, out_ids, ws->stream);
      return;
    }
    default:
      require_implemented(KernelVer::V0, v);
  }
}

float elapsed_ms(cudaEvent_t a, cudaEvent_t b) {
  float ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
  return ms;
}

}  // namespace

void search_gpu(const float* d_queries, int nq, const float* d_base, const float* d_base_norms,
                int64_t nb, int d, const SearchParams& p, float* h_out_dist, int32_t* h_out_ids,
                Timings* t, SearchWorkspace* ws) {
  VS_REQUIRE(nq >= 0 && nb >= 0 && d >= 1, "search_gpu(nq=" + std::to_string(nq) + ", nb=" +
                                               std::to_string(nb) + ", d=" + std::to_string(d) +
                                               ")");
  VS_REQUIRE(nb <= std::numeric_limits<int32_t>::max(),
             "shard-local ids are int32: nb must be < 2^31");
  VS_REQUIRE(p.k >= 1 && p.k <= kMaxK, "k must be in 1.." + std::to_string(kMaxK));
  VS_REQUIRE(p.query_batch >= 1 && p.base_chunk >= 1, "query_batch and base_chunk must be >= 1");
  VS_REQUIRE(p.n_streams == 1, "n_streams = 2 is not implemented yet");
  require_implemented(p.kernel, p.topk);
  if (nq == 0) return;

  SearchWorkspace* owned = nullptr;
  if (!ws) ws = owned = workspace_create();
  check_device(ws);
  const double wall0 = wall_seconds();
  const cudaStream_t s = ws->stream;
  const int k = p.k;

  // Size every buffer for the largest tile up front, so the loop allocates
  // nothing. The last batch and the last chunk may be smaller (remainders).
  const int rows_max = std::min(p.query_batch, nq);
  const int cols_max = static_cast<int>(std::min<int64_t>(p.base_chunk, std::max<int64_t>(nb, 1)));
  if (p.topk == TopkVer::T0)
    VS_REQUIRE(static_cast<int64_t>(rows_max) * cols_max <= INT_MAX,
               "t0 sorts a tile with int item counts: query_batch x base_chunk = " +
                   std::to_string(static_cast<int64_t>(rows_max) * cols_max) +
                   " must be < 2^31");
  ws->tile.reserve(static_cast<int64_t>(rows_max) * cols_max, &ws->bytes);
  ws->cand_dist.reserve(static_cast<int64_t>(rows_max) * k, &ws->bytes);
  ws->cand_ids.reserve(static_cast<int64_t>(rows_max) * k, &ws->bytes);
  for (int i = 0; i < 2; ++i) {
    ws->run_dist[i].reserve(static_cast<int64_t>(rows_max) * k, &ws->bytes);
    ws->run_ids[i].reserve(static_cast<int64_t>(rows_max) * k, &ws->bytes);
  }
  if (p.topk == TopkVer::T0 && nb > 0) {
    const int rows_last = nq - (nq - 1) / p.query_batch * p.query_batch;
    const int cols_last = static_cast<int>(nb - (nb - 1) / p.base_chunk * p.base_chunk);
    for (int r : {rows_max, rows_last})
      for (int c : {cols_max, cols_last}) reserve_t0(ws, r, c);  // CUB temp may vary by shape
  }
  gpu::set_distance_constants(d);

  Timings local;
  for (int q0 = 0; q0 < nq; q0 += p.query_batch) {
    const int rows = std::min(p.query_batch, nq - q0);  // the last batch takes the remainder
    const float* qb = d_queries + static_cast<int64_t>(q0) * d;
    int cur = 0;
    gpu::launch_fill_padding(ws->run_dist[0].ptr, ws->run_ids[0].ptr,
                             static_cast<int64_t>(rows) * k, s);

    for (int64_t x0 = 0; x0 < nb; x0 += p.base_chunk) {
      // [CSCI596: pdf.cu remainder] the last chunk takes what is left of nb.
      const int cols = static_cast<int>(std::min<int64_t>(p.base_chunk, nb - x0));
      if (t) CUDA_CHECK(cudaEventRecord(ws->ev[0], s));
      run_distance(p.kernel, qb, rows, d_base + x0 * d, d_base_norms ? d_base_norms + x0 : nullptr,
                   cols, ws->tile.ptr, s);
      if (t) CUDA_CHECK(cudaEventRecord(ws->ev[1], s));
      run_topk(p.topk, ws, ws->tile.ptr, rows, cols, k, ws->cand_dist.ptr, ws->cand_ids.ptr);
      if (t) CUDA_CHECK(cudaEventRecord(ws->ev[2], s));
      gpu::launch_merge_running_topk(ws->run_dist[cur].ptr, ws->run_ids[cur].ptr,
                                     ws->cand_dist.ptr, ws->cand_ids.ptr, x0, rows, k,
                                     ws->run_dist[1 - cur].ptr, ws->run_ids[1 - cur].ptr, s);
      cur = 1 - cur;
      if (t) {
        // Per-phase times need a sync per chunk. (Without t the loop itself
        // does not wait, but t0 above 500 rows syncs inside CUB.)
        CUDA_CHECK(cudaEventRecord(ws->ev[3], s));
        CUDA_CHECK(cudaEventSynchronize(ws->ev[3]));
        local.dist_ms += elapsed_ms(ws->ev[0], ws->ev[1]);
        local.topk_ms += elapsed_ms(ws->ev[1], ws->ev[2]);
        local.merge_ms += elapsed_ms(ws->ev[2], ws->ev[3]);
      }
    }

    const size_t n_out = static_cast<size_t>(rows) * k;
    const int64_t out0 = static_cast<int64_t>(q0) * k;
    if (t) CUDA_CHECK(cudaEventRecord(ws->ev[0], s));
    CUDA_CHECK(cudaMemcpyAsync(h_out_dist + out0, ws->run_dist[cur].ptr, n_out * sizeof(float),
                               cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaMemcpyAsync(h_out_ids + out0, ws->run_ids[cur].ptr, n_out * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, s));
    if (t) CUDA_CHECK(cudaEventRecord(ws->ev[1], s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    if (t) local.d2h_ms += elapsed_ms(ws->ev[0], ws->ev[1]);
  }
  local.total_ms = (wall_seconds() - wall0) * 1e3;
  if (t) t->add(local);
  if (owned) workspace_destroy(owned);
}

void compute_norms_gpu(const float* d_x, int64_t n, int d, float* d_norms) {
  VS_REQUIRE(n >= 0 && d >= 1, "compute_norms_gpu(n=" + std::to_string(n) + ", d=" +
                                   std::to_string(d) + ")");
  gpu::launch_norms(d_x, n, d, d_norms, 0);
  CUDA_CHECK(cudaStreamSynchronize(0));
}

void distance_tile_gpu(KernelVer v, const float* d_q, int nq, const float* d_x,
                       const float* d_x_norms, int nx, int d, float* d_tile, SearchWorkspace* ws) {
  check_device(ws);
  VS_REQUIRE(nq >= 0 && nx >= 0 && d >= 1, "distance_tile_gpu: bad shape");
  require_implemented(v, TopkVer::T0);
  gpu::set_distance_constants(d);
  run_distance(v, d_q, nq, d_x, d_x_norms, nx, d_tile, ws->stream);
  CUDA_CHECK(cudaStreamSynchronize(ws->stream));
}

void topk_tile_gpu(TopkVer v, const float* d_tile, int rows, int cols, int k, float* d_out_dist,
                   int32_t* d_out_ids, SearchWorkspace* ws) {
  check_device(ws);
  VS_REQUIRE(rows >= 0 && cols >= 0, "topk_tile_gpu: bad shape");
  VS_REQUIRE(k >= 1 && k <= kMaxK, "k must be in 1.." + std::to_string(kMaxK));
  require_implemented(KernelVer::V0, v);
  run_topk(v, ws, d_tile, rows, cols, k, d_out_dist, d_out_ids);
  CUDA_CHECK(cudaStreamSynchronize(ws->stream));
}

}  // namespace vs
