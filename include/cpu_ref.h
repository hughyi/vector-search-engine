// cpu_ref.h -- exact brute-force k-NN on the CPU (OpenMP).
//
// The correctness reference for every GPU kernel. Used only in tests on small
// data. [CSCI596: hmd lecture -- validate the parallel code against a serial
// reference to 5-6 digits]
#pragma once

#include <cstdint>

namespace vs {

// Squared L2 distance accumulated in double, stored as float. cpu_knn and the
// IVF index both use it, so their distances agree bit for bit.
inline float sq_dist_ref(const float* a, const float* b, int d) {
  double acc = 0.0;
  for (int j = 0; j < d; ++j) {
    const double t = static_cast<double>(a[j]) - static_cast<double>(b[j]);
    acc += t * t;
  }
  return static_cast<float>(acc);
}

// For each of the nq queries, finds the k nearest of the nb base vectors by
// squared L2 distance.
//   - Distances are accumulated in double and stored as float.
//   - Each output row (k entries) is sorted by (dist, id), see result_less.
//   - ids are row indices into base (int32, so nb < 2^31).
//   - If k > nb, the tail of each row is padded with (kNoDist, kNoId).
// out_dist and out_ids are row-major nq x k.
void cpu_knn(const float* base, int64_t nb, const float* queries, int64_t nq, int d, int k,
             float* out_dist, int32_t* out_ids);

}  // namespace vs
