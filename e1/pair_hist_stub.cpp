// pair_hist_stub.cpp -- the GPU pair histogram in builds without CUDA
// (bin/e1_dim, bin/e1_cells, the CPU tests). bin/e1_dim_gpu links
// pair_dist_hist.cu instead.
#include "e1.h"

namespace e1 {

bool pair_hist_gpu_available() { return false; }

void pair_hist_gpu(const float*, int64_t, int, float, int, uint64_t*) {
  VS_FATAL("this build has no CUDA; on a GPU node use bin/e1_dim_gpu (make e1-gpu)");
}

}  // namespace e1
