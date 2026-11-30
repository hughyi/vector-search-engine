// shard_searcher.h -- what the engine needs from one OpenMP thread's backend:
// hold one shard of the database and search it.
//
//   gpu  search_gpu on one device (the engine proper)
//   cpu  the CPU reference (cpu_knn). Lets the MPI + OpenMP side of the
//        engine run, and be tested, on machines without a GPU.
#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "common.h"
#include "search_gpu.h"

namespace vs {

class ShardSearcher {
 public:
  virtual ~ShardSearcher() = default;
  // Copies the shard (n x d, row-major, host memory) into the backend.
  virtual void load(const float* base, int64_t n, int d) = 0;
  // Searches nq host queries against the shard: nq x k results, (dist, id)
  // order, ids LOCAL to the shard. Adds phase times to *t.
  virtual void search(const float* queries, int nq, const SearchParams& p, float* out_dist,
                      int32_t* out_ids, Timings* t) = 0;
  virtual std::string device_name() const = 0;
};

std::unique_ptr<ShardSearcher> make_cpu_searcher();

// GPU backend (gpu_searcher.cu). make_gpu_searcher calls cudaSetDevice(device):
// create, use and destroy it on the same OpenMP thread. In a build without
// CUDA, gpu_backend_available() is false and make_gpu_searcher fails.
bool gpu_backend_available();
int gpu_device_count();
std::unique_ptr<ShardSearcher> make_gpu_searcher(int device);

// [CSCI596: theoretical peak performance] Peak FP32 rate and memory
// bandwidth of a device, from its properties (for the roofline).
struct DevicePeak {
  std::string name, pci;
  int sms = 0;
  double mem_gb = 0;
  double fp32_gflops = 0;  // SMs x FP32 cores per SM x 2 (FMA) x clock; 0 if unknown
  double mem_gbps = 0;     // 2 (DDR) x memory clock x bus width
};
DevicePeak gpu_peak(int device);

}  // namespace vs
