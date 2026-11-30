// gpu_stub.cpp -- stands in for gpu_searcher.cu in a build without CUDA
// (bin/vsearch-cpu), so the engine links and runs with --backend cpu.
#include "shard_searcher.h"

namespace vs {

bool gpu_backend_available() { return false; }
int gpu_device_count() { return 0; }

std::unique_ptr<ShardSearcher> make_gpu_searcher(int) {
  VS_FATAL("this binary was built without CUDA: use --backend cpu, or build bin/vsearch with nvcc");
}

DevicePeak gpu_peak(int) { return DevicePeak{}; }

}  // namespace vs
