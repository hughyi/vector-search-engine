// e1.h -- E1: at what dimension do cell lists break down?
//
// Shared by the E1 programs (bin/e1_cells, bin/e1_dim), the CUDA pair-distance
// histogram and the tests. Two experiments:
//
//   cells  The MD cell list of lmd.c taken from 3 to d dimensions: m bins per
//          axis over [0,1)^d. How full are the cells, and does a query's own
//          cell (or its 3^d neighbour stencil) still hold its true nearest
//          neighbours?
//   pairs  The pair-distance histogram of pdf.cu taken from 3 to d dimensions:
//          distance concentration, and the correlation (intrinsic) dimension
//          from the cumulative pair count C(r) ~ r^D.
#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "common.h"

// The CPU and GPU pair histograms agree count for count only with IEEE
// float arithmetic (see sq_dist_fma); fast-math would break that silently.
#ifdef __FAST_MATH__
#error "E1 needs exact float arithmetic: do not build it with -ffast-math"
#endif

namespace e1 {

// ---------------------------------------------------------------------------
// Deterministic random numbers. splitmix64 used as a counter-based generator:
// value i of a stream depends only on (seed, stream, i), so generated data is
// the same for any number of OpenMP threads.
// ---------------------------------------------------------------------------
VS_HD inline uint64_t splitmix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

inline uint64_t stream_key(uint64_t seed, uint64_t stream) {
  return splitmix64(splitmix64(seed) ^ (stream * 0xd1b54a32d192ed03ULL));
}

// Uniform float in [0, 1) with 24 random bits.
inline float uniform01(uint64_t key, uint64_t i) {
  return static_cast<float>(splitmix64(key + i) >> 40) * (1.0f / 16777216.0f);
}

// n x d points uniform in [0,1)^d, row-major. Different streams give
// independent sets (e.g. database points and queries) for the same seed.
void uniform_points(uint64_t seed, uint64_t stream, int64_t n, int d, float* out);

// ---------------------------------------------------------------------------
// Squared distance shared by the CPU and the GPU pair histogram. Fixed order
// with an explicit fused multiply-add: fmaf is correctly rounded on both
// sides, so the CPU and the GPU compute the same float bit for bit and put
// every pair in the same bin. The GPU histogram is checked against the CPU one
// count for count. [CSCI596: hmd lecture, validate against the serial code]
// ---------------------------------------------------------------------------
VS_HD inline float sq_dist_fma(const float* a, const float* b, int d) {
  float s = 0.0f;
  for (int t = 0; t < d; ++t) {
    const float diff = a[t] - b[t];
    s = fmaf(diff, diff, s);
  }
  return s;
}

// Histogram bin of the Euclidean distance sqrt(sq): bins of width
// 1/inv_width starting at 0. The bin range is chosen to cover every pair;
// the clamp only guards the last bin.
VS_HD inline int dist_bin(float sq, float inv_width, int nbins) {
  const int b = static_cast<int>(sqrtf(sq) * inv_width);
  return b < 0 ? 0 : (b < nbins ? b : nbins - 1);
}

// ---------------------------------------------------------------------------
// Cells
// ---------------------------------------------------------------------------
// A cell is the d-tuple of per-axis bin indices. With m bins per axis there
// are m^d cells (2^128 ~ 3e38 at d = 128), so lmd.c's head[] array indexed by
// cell number cannot be allocated. Instead the tuple is packed into a 256-bit
// key (log2(m) bits per axis, m = 2, 4 or 16) and only the occupied cells
// get a number.
constexpr int kKeyBits = 256;
using CellKey = std::array<uint64_t, kKeyBits / 64>;

// log2(m) for m in {2, 4, 16}; fatal otherwise or if d*log2(m) > 256.
int bits_per_axis(int m, int d);

inline int axis_bin(float x, int m) {
  const int b = static_cast<int>(x * static_cast<float>(m));
  return b < 0 ? 0 : (b < m ? b : m - 1);
}

CellKey cell_key(const float* x, int d, int m);

// The linked-list cell structure of lmd.c over the occupied cells only.
// [CSCI596: lmd.c linked-list cell method] lmd.c builds it with
//   lscl[i] = head[c]; head[c] = i;
// where c is the cell number of atom i. Here c is the index of the atom's
// cell key among the occupied cells (sorted), found by binary search.
struct CellList {
  int d = 0, m = 0;
  std::vector<CellKey> keys;    // occupied cells, sorted
  std::vector<int64_t> head;    // head[c]: one point in cell c (lmd.c head[])
  std::vector<int64_t> lscl;    // lscl[i]: next point in i's cell, kEmpty ends
  std::vector<int64_t> count;   // points in cell c
  static constexpr int64_t kEmpty = -1;  // lmd.c's EMPTY
  int64_t find(const CellKey& key) const;  // cell index, or kEmpty
};

CellList build_cells(const float* x, int64_t n, int d, int m);

// Exact k nearest database points of each query by (squared distance, id),
// and each query's nearest and farthest distance (not squared).
struct ExactNeighbors {
  int k = 0;
  std::vector<int64_t> ids;   // nq x k
  std::vector<double> nearest, farthest;
};
ExactNeighbors exact_neighbors(const float* base, int64_t n, const float* queries, int nq, int d,
                               int k);

// Means over the queries, except the occupancy numbers.
struct CellStats {
  int64_t occupied = 0;
  double points_per_occupied = 0;  // n / occupied
  double singleton_fraction = 0;   // points alone in their cell
  double own_recall = 0;           // true k-NN found by searching the own cell
  double own_scan = 0;             // fraction of the database in the own cell
  double stencil_recall = 0;       // true k-NN inside the stencil
  double stencil_scan = 0;         // fraction of the database in the stencil
  // log10 of the mean number of cells in the stencil. The grid does not wrap
  // around (no periodic boundary, unlike MD), so a query in an edge bin has
  // two candidate bins on that axis instead of three: 2.5^d cells on
  // average for m = 4, and 3^d only in a periodic box.
  double stencil_cells_log10 = 0;
};
CellStats cell_stats(const float* base, int64_t n, const float* queries, int nq, int d, int m,
                     const ExactNeighbors& nn);

// ---------------------------------------------------------------------------
// Pair distances
// ---------------------------------------------------------------------------
// Histogram of the distances of all n(n-1)/2 pairs i < j, bins of width
// 1/inv_width from 0. hist must hold nbins zeroed counts.
void pair_hist_cpu(const float* x, int64_t n, int d, float inv_width, int nbins, uint64_t* hist);
// The same on the current GPU (pair_dist_hist.cu); the CPU-only build has a
// stub that reports no GPU.
bool pair_hist_gpu_available();
void pair_hist_gpu(const float* x, int64_t n, int d, float inv_width, int nbins, uint64_t* hist);

// An upper bound on every pair distance: 2 * max_i |x_i - centroid|, padded.
double distance_upper_bound(const float* x, int64_t n, int d);

struct HistSummary {
  double pairs = 0, mean = 0, std = 0;  // from bin centres
};
HistSummary summarize(const std::vector<uint64_t>& hist, double width);

// Correlation dimension (Grassberger-Procaccia): the slope of log C(r) vs
// log r, C(r) = fraction of pairs closer than r, fitted where c_lo <= C <= c_hi.
struct CorrDim {
  double D = 0;
  double r_lo = 0, r_hi = 0;  // the fitted range of r
};
CorrDim correlation_dimension(const std::vector<uint64_t>& hist, double width, double c_lo,
                              double c_hi);

// Levina-Bickel maximum-likelihood estimate of the local dimension around
// each query from its k nearest reference points (with the k-2 bias
// correction), averaged over the queries; one value per k in ks. Neighbours at
// distance zero (duplicates) are skipped and counted in *zero_pairs.
std::vector<double> levina_bickel(const float* ref, int64_t nref, const float* queries, int nq,
                                  int d, const std::vector<int>& ks, int64_t* zero_pairs);

// ---------------------------------------------------------------------------
// Small helpers for the programs
// ---------------------------------------------------------------------------
std::vector<int> parse_int_list(const std::string& s);  // "2-24,32,64" -> 2,3,...,24,32,64
// Appends line to a CSV file, writing header first if the file is new or
// empty; fatal if the file starts with a different header.
void append_csv(const std::string& path, const std::string& header, const std::string& line);

}  // namespace e1
