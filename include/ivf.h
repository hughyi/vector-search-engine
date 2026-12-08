// ivf.h -- IVF (inverted file) index on the CPU: cells shaped by the data.
//
// The MD cell list cuts space into a uniform grid, which fails in high
// dimensions (E1). IVF keeps the idea of "search only the nearby cells" but
// draws the cells around the data: k-means places nlist centroids, every
// vector joins the list of its nearest centroid, and a query scans only the
// lists of its nprobe nearest centroids. Approximate: a true neighbour in a
// list that is not probed is missed. With nprobe = nlist it is exact.
//
// Distances use the same arithmetic as cpu_knn (double accumulation, stored
// as float) and results the same (dist, id) order, so nprobe = nlist returns
// exactly the cpu_knn result.
#pragma once

#include <cstdint>
#include <vector>

#include "cpu_ref.h"  // sq_dist_ref, the distance cpu_knn uses

namespace vs {

// Index of the nearest of nlist centroids for each of n vectors; ties go to
// the smaller index. Optionally the squared distance to it.
void assign_nearest(const float* x, int64_t n, int d, const float* centroids, int nlist,
                    int32_t* out, float* out_dist = nullptr);

struct KMeansResult {
  std::vector<float> centroids;  // nlist x d
  std::vector<int64_t> sizes;    // training points per centroid at the last assignment
  double objective = 0;          // sum of squared distances to the assigned centroid
  int splits = 0;                // empty clusters re-seeded by splitting a large one
};

// Lloyd's k-means on n training vectors: nlist distinct training vectors,
// chosen with a fixed seed, as the first centroids, then `iters` rounds of
// assignment and centroid update.
KMeansResult kmeans(const float* x, int64_t n, int d, int nlist, int iters, uint64_t seed);

struct IvfIndex {
  int d = 0;
  int nlist = 0;
  std::vector<float> centroids;  // nlist x d
  std::vector<int64_t> offsets;  // nlist + 1: list c is rows offsets[c] .. offsets[c+1]-1
  std::vector<int32_t> ids;      // original row id of each stored vector, ascending per list
  std::vector<float> vectors;    // the base vectors re-ordered into list order
  int64_t size() const { return static_cast<int64_t>(ids.size()); }
  int64_t list_size(int c) const { return offsets[c + 1] - offsets[c]; }
};

// Puts every base vector in the list of its nearest centroid.
IvfIndex build_ivf(const float* base, int64_t n, int d, const std::vector<float>& centroids,
                   int nlist);

// The nprobe nearest lists of each query, nearest first (nq x nprobe).
void probe_lists(const IvfIndex& ix, const float* queries, int64_t nq, int nprobe, int32_t* out);

// k nearest per query among the vectors of its nprobe nearest lists, sorted by
// (dist, id) and padded like cpu_knn. *scanned (optional) = vectors compared.
void search_ivf(const IvfIndex& ix, const float* queries, int64_t nq, int k, int nprobe,
                float* out_dist, int32_t* out_ids, int64_t* scanned = nullptr);

}  // namespace vs
