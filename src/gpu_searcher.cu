// gpu_searcher.cu -- the GPU backend of the engine: one shard resident on one
// device, searched with search_gpu.
#include <cuda_runtime.h>

#include <cstdio>
#include <string>

#include "search_gpu.h"
#include "shard_searcher.h"

namespace vs {

namespace {

class GpuSearcher : public ShardSearcher {
 public:
  explicit GpuSearcher(int device) : device_(device) {
    // [CSCI596: pi3.cu] each OpenMP thread drives its own GPU.
    CUDA_CHECK(cudaSetDevice(device_));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device_));
    name_ = prop.name;
    ws_ = workspace_create();
  }

  ~GpuSearcher() override {
    cudaSetDevice(device_);
    workspace_destroy(ws_);
    cudaFree(d_base_);
    cudaFree(d_norms_);
    cudaFree(d_queries_);
  }

  void load(const float* base, int64_t n, int d) override {
    CUDA_CHECK(cudaSetDevice(device_));
    n_ = n;
    d_ = d;
    const size_t bytes = static_cast<size_t>(n) * d * sizeof(float);
    CUDA_CHECK(cudaMalloc(&d_base_, bytes > 0 ? bytes : sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_norms_, (n > 0 ? n : 1) * sizeof(float)));
    if (n > 0) {
      CUDA_CHECK(cudaMemcpy(d_base_, base, bytes, cudaMemcpyHostToDevice));
      compute_norms_gpu(d_base_, n, d, d_norms_);
    }
  }

  void search(const float* queries, int nq, const SearchParams& p, float* out_dist,
              int32_t* out_ids, Timings* t) override {
    CUDA_CHECK(cudaSetDevice(device_));
    const size_t bytes = static_cast<size_t>(nq) * d_ * sizeof(float);
    if (bytes > q_bytes_) {
      CUDA_CHECK(cudaFree(d_queries_));
      CUDA_CHECK(cudaMalloc(&d_queries_, bytes));
      q_bytes_ = bytes;
    }
    const double w0 = wall_seconds();
    if (bytes > 0) {
      CUDA_CHECK(cudaMemcpy(d_queries_, queries, bytes, cudaMemcpyHostToDevice));
      // From pageable memory cudaMemcpy may return before the last DMA ends;
      // wait, so the copy is not counted as distance time.
      CUDA_CHECK(cudaDeviceSynchronize());
    }
    if (t) t->h2d_ms += (wall_seconds() - w0) * 1e3;
    search_gpu(d_queries_, nq, d_base_, d_norms_, n_, d_, p, out_dist, out_ids, t, ws_);
  }

  std::string device_name() const override { return name_; }

 private:
  int device_;
  std::string name_;
  SearchWorkspace* ws_ = nullptr;
  float* d_base_ = nullptr;
  float* d_norms_ = nullptr;
  float* d_queries_ = nullptr;
  size_t q_bytes_ = 0;
  int64_t n_ = 0;
  int d_ = 0;
};

// FP32 cores per SM by compute capability (CUDA C Programming Guide,
// "Arithmetic Instructions"); 0 when not listed.
int fp32_cores_per_sm(int major, int minor) {
  if (major == 7) return 64;                    // V100, T4
  if (major == 8) return minor == 0 ? 64 : 128;  // A100: 64; A40, L40S: 128
  if (major == 9) return 128;                   // H100
  return 0;
}

}  // namespace

bool gpu_backend_available() { return true; }

int gpu_device_count() {
  int n = 0;
  CUDA_CHECK(cudaGetDeviceCount(&n));
  return n;
}

std::unique_ptr<ShardSearcher> make_gpu_searcher(int device) {
  return std::make_unique<GpuSearcher>(device);
}

DevicePeak gpu_peak(int device) {
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
  int clock_khz = 0, mem_clock_khz = 0, bus_bits = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, device));
  CUDA_CHECK(cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, device));
  CUDA_CHECK(cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, device));
  DevicePeak p;
  p.name = prop.name;
  char pci[32];
  std::snprintf(pci, sizeof pci, "%04x:%02x:%02x", prop.pciDomainID, prop.pciBusID,
                prop.pciDeviceID);
  p.pci = pci;
  p.sms = prop.multiProcessorCount;
  p.mem_gb = prop.totalGlobalMem / 1e9;
  p.fp32_gflops = 2.0 * prop.multiProcessorCount * fp32_cores_per_sm(prop.major, prop.minor) *
                  (clock_khz * 1e3) / 1e9;
  p.mem_gbps = 2.0 * (mem_clock_khz * 1e3) * (bus_bits / 8.0) / 1e9;
  return p;
}

}  // namespace vs
