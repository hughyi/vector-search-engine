// common.h -- error checks, timers and small shared types.
//
// Host-only on purpose: this header includes no CUDA, cuBLAS or MPI headers.
// The *_CHECK macros need those headers only where they are expanded (.cu files
// and the engine), so CPU-only code (io.cpp, cpu_ref.cpp, tests) can include
// this file and build on a machine without CUDA or MPI.
#pragma once

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

// Functions usable from both host and device code (e.g. the result comparator).
#ifdef __CUDACC__
#define VS_HD __host__ __device__
#else
#define VS_HD
#endif

namespace vs {

// ---------------------------------------------------------------------------
// Fatal errors: print file and line, then abort. Under mpirun, one rank
// aborting makes mpirun terminate the whole job.
// ---------------------------------------------------------------------------
[[noreturn]] inline void fatal_at(const char* file, int line, const std::string& msg) {
  std::fprintf(stderr, "[vsearch] FATAL %s:%d: %s\n", file, line, msg.c_str());
  std::fflush(stderr);
  std::abort();
}

}  // namespace vs

#define VS_FATAL(msg) ::vs::fatal_at(__FILE__, __LINE__, (msg))

#define VS_REQUIRE(cond, msg)                                                   \
  do {                                                                          \
    if (!(cond)) VS_FATAL(std::string("check failed: " #cond " -- ") + (msg));  \
  } while (0)

// CUDA runtime calls. After a kernel launch use CUDA_CHECK_LAUNCH() to catch
// launch-configuration errors; asynchronous faults surface at the next sync.
#define CUDA_CHECK(call)                                                        \
  do {                                                                          \
    cudaError_t vs_err_ = (call);                                               \
    if (vs_err_ != cudaSuccess)                                                 \
      ::vs::fatal_at(__FILE__, __LINE__,                                        \
                     std::string(#call) + " -> " + cudaGetErrorName(vs_err_) +  \
                         ": " + cudaGetErrorString(vs_err_));                   \
  } while (0)

#define CUDA_CHECK_LAUNCH() CUDA_CHECK(cudaGetLastError())

// cuBLAS calls (cublasGetStatusString needs cuBLAS >= 11.4).
#define CUBLAS_CHECK(call)                                                      \
  do {                                                                          \
    cublasStatus_t vs_st_ = (call);                                             \
    if (vs_st_ != CUBLAS_STATUS_SUCCESS)                                        \
      ::vs::fatal_at(__FILE__, __LINE__,                                        \
                     std::string(#call) + " -> cuBLAS status " +                \
                         std::to_string(static_cast<int>(vs_st_)) + " (" +      \
                         cublasGetStatusString(vs_st_) + ")");                  \
  } while (0)

// MPI calls. Effective only after
//   MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN);
// with the default MPI_ERRORS_ARE_FATAL handler, MPI aborts before returning.
#define MPI_CHECK(call)                                                         \
  do {                                                                          \
    int vs_mpi_err_ = (call);                                                   \
    if (vs_mpi_err_ != MPI_SUCCESS) {                                           \
      char vs_msg_[MPI_MAX_ERROR_STRING];                                       \
      int vs_len_ = 0;                                                          \
      MPI_Error_string(vs_mpi_err_, vs_msg_, &vs_len_);                         \
      std::fprintf(stderr, "[vsearch] FATAL %s:%d: %s -> %s\n", __FILE__,       \
                   __LINE__, #call, vs_msg_);                                   \
      std::fflush(stderr);                                                      \
      MPI_Abort(MPI_COMM_WORLD, vs_mpi_err_);                                   \
    }                                                                           \
  } while (0)

namespace vs {

// ---------------------------------------------------------------------------
// Timers. Host phases use wall_seconds() (or MPI_Wtime in the engine); device
// phases use cudaEvent timing inside search_gpu.
// ---------------------------------------------------------------------------
inline double wall_seconds() {
  using clock = std::chrono::steady_clock;
  return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

// Per-thread phase times in milliseconds (cudaEventElapsedTime reports ms).
// [CSCI596: hpi.c/hmd.c padding against false sharing] alignas(64): when the
// OpenMP threads keep their Timings in one array, every element sits on its
// own 64-byte cache line, so a thread updating its timers never invalidates a
// line that another thread is writing.
struct alignas(64) Timings {
  double h2d_ms = 0;    // host -> device copies (queries)
  double dist_ms = 0;   // distance tiles
  double topk_ms = 0;   // per-tile top-k selection
  double merge_ms = 0;  // running top-k merge across base chunks
  double d2h_ms = 0;    // device -> host copies (results)
  double total_ms = 0;  // wall time of the whole search call

  void add(const Timings& o) {
    h2d_ms += o.h2d_ms;
    dist_ms += o.dist_ms;
    topk_ms += o.topk_ms;
    merge_ms += o.merge_ms;
    d2h_ms += o.d2h_ms;
    total_ms += o.total_ms;
  }
};
static_assert(sizeof(Timings) == 64, "Timings must fill exactly one cache line");

// ---------------------------------------------------------------------------
// Kernel / top-k versions (the optimization ladder; all stay selectable).
// ---------------------------------------------------------------------------
enum class KernelVer : int { V0 = 0, V1, V2, V3, V4 };
enum class TopkVer : int { T0 = 0, T1, T2 };

inline const char* to_string(KernelVer v) {
  static const char* const names[] = {"v0", "v1", "v2", "v3", "v4"};
  return names[static_cast<int>(v)];
}
inline const char* to_string(TopkVer v) {
  static const char* const names[] = {"t0", "t1", "t2"};
  return names[static_cast<int>(v)];
}
inline bool parse_kernel(const std::string& s, KernelVer* out) {
  for (int i = 0; i <= static_cast<int>(KernelVer::V4); ++i)
    if (s == to_string(static_cast<KernelVer>(i))) { *out = static_cast<KernelVer>(i); return true; }
  return false;
}
inline bool parse_topk(const std::string& s, TopkVer* out) {
  for (int i = 0; i <= static_cast<int>(TopkVer::T2); ++i)
    if (s == to_string(static_cast<TopkVer>(i))) { *out = static_cast<TopkVer>(i); return true; }
  return false;
}

// ---------------------------------------------------------------------------
// Decomposition of the database rows.
// ---------------------------------------------------------------------------
struct RowRange {
  int64_t begin = 0;
  int64_t count = 0;
};

// Rows owned by shard s out of nshards. In rank-per-node mode the shard index
// is s = gpus_per_rank*myid + tid, so shard_range(n, nproc*G, s).begin is
// [CSCI596: pi3.cu offset decomposition] offset = (NUM_DEVICE*myid + mpid)*nbin
// and the last shard takes the remainder of n:
// [CSCI596: pdf.cu remainder] if (blockIdx.x == gridDim.x-1) iBlockEnd = DN
// If n < nshards, every shard but the last is empty.
inline RowRange shard_range(int64_t n, int nshards, int s) {
  VS_REQUIRE(n >= 0 && nshards > 0 && s >= 0 && s < nshards,
             "shard_range(n=" + std::to_string(n) + ", nshards=" + std::to_string(nshards) +
                 ", s=" + std::to_string(s) + ")");
  const int64_t per = n / nshards;
  RowRange r;
  r.begin = per * s;
  r.count = (s == nshards - 1) ? n - r.begin : per;
  return r;
}

inline int64_t ceil_div(int64_t a, int64_t b) { return (a + b - 1) / b; }

}  // namespace vs
