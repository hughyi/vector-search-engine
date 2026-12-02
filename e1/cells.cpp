// cells.cpp -- the MD cell list (lmd.c) in d dimensions, and what it finds.
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <limits>
#include <numeric>
#include <sstream>
#include <utility>

#if defined(__GLIBCXX__) && defined(_OPENMP)
#include <parallel/algorithm>  // __gnu_parallel::sort (libstdc++ with OpenMP)
#endif

#include "e1.h"

namespace e1 {

void uniform_points(uint64_t seed, uint64_t stream, int64_t n, int d, float* out) {
  const uint64_t key = stream_key(seed, stream);
  const int64_t total = n * d;
#pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < total; ++i) out[i] = uniform01(key, static_cast<uint64_t>(i));
}

int bits_per_axis(int m, int d) {
  int bits = 0;
  if (m == 2) bits = 1;
  else if (m == 4) bits = 2;
  else if (m == 16) bits = 4;  // bit fields never straddle a 64-bit word
  else VS_FATAL("bins per axis must be 2, 4 or 16, got " + std::to_string(m));
  VS_REQUIRE(d >= 1 && d * bits <= kKeyBits,
             "a cell key holds 256 bits: d * log2(m) = " + std::to_string(d * bits));
  return bits;
}

CellKey cell_key(const float* x, int d, int m) {
  const int bits = bits_per_axis(m, d);
  CellKey key{};
  for (int t = 0; t < d; ++t) {
    const int pos = t * bits;
    key[pos / 64] |= static_cast<uint64_t>(axis_bin(x[t], m)) << (pos % 64);
  }
  return key;
}

int64_t CellList::find(const CellKey& key) const {
  const auto it = std::lower_bound(keys.begin(), keys.end(), key);
  return (it != keys.end() && *it == key) ? static_cast<int64_t>(it - keys.begin()) : kEmpty;
}

CellList build_cells(const float* x, int64_t n, int d, int m) {
  bits_per_axis(m, d);
  CellList cl;
  cl.d = d;
  cl.m = m;
  // Sort (key, point) pairs to number the occupied cells. lmd.c computes the
  // cell number arithmetically instead; that needs an array of m^d heads.
  std::vector<std::pair<CellKey, int64_t>> sorted(static_cast<size_t>(n));
#pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < n; ++i) sorted[i] = {cell_key(x + i * d, d, m), i};
#if defined(__GLIBCXX__) && defined(_OPENMP)
  __gnu_parallel::sort(sorted.begin(), sorted.end());
#else
  std::sort(sorted.begin(), sorted.end());
#endif
  std::vector<int64_t> cell_of(static_cast<size_t>(n));
  for (int64_t r = 0; r < n; ++r) {
    if (r == 0 || sorted[r].first != sorted[r - 1].first) cl.keys.push_back(sorted[r].first);
    cell_of[sorted[r].second] = static_cast<int64_t>(cl.keys.size()) - 1;
  }
  const size_t ncell = cl.keys.size();
  cl.head.assign(ncell, CellList::kEmpty);
  cl.count.assign(ncell, 0);
  cl.lscl.assign(static_cast<size_t>(n), CellList::kEmpty);
  // [CSCI596: lmd.c] the linked list of each cell: lscl[i] = head[c]; head[c] = i;
  for (int64_t i = 0; i < n; ++i) {
    const int64_t c = cell_of[i];
    cl.lscl[i] = cl.head[c];
    cl.head[c] = i;
    ++cl.count[c];
  }
  return cl;
}

namespace {

// Squared distance for the neighbour search. Unlike sq_dist_fma it lets the
// compiler vectorize (and so reorder) the sum; only this file uses it, for
// both the exact search and the cell search, so they agree with each other.
inline float sq_dist(const float* a, const float* b, int d) {
  float s = 0.0f;
#pragma omp simd reduction(+ : s)
  for (int t = 0; t < d; ++t) {
    const float diff = a[t] - b[t];
    s += diff * diff;
  }
  return s;
}

// The k smallest (squared distance, id) pairs seen so far, sorted ascending.
// Ties go to the smaller id, as everywhere in the project.
struct TopK {
  int k;
  int size = 0;
  std::vector<float> dist;
  std::vector<int64_t> id;
  explicit TopK(int k_) : k(k_), dist(k_), id(k_) {}
  void push(float s, int64_t i) {
    if (size == k && !(s < dist[k - 1] || (s == dist[k - 1] && i < id[k - 1]))) return;
    int pos = size < k ? size++ : k - 1;
    while (pos > 0 && (s < dist[pos - 1] || (s == dist[pos - 1] && i < id[pos - 1]))) {
      dist[pos] = dist[pos - 1];
      id[pos] = id[pos - 1];
      --pos;
    }
    dist[pos] = s;
    id[pos] = i;
  }
};

}  // namespace

ExactNeighbors exact_neighbors(const float* base, int64_t n, const float* queries, int nq, int d,
                               int k) {
  VS_REQUIRE(k >= 1 && k <= n, "exact_neighbors: need 1 <= k <= n");
  ExactNeighbors nn;
  nn.k = k;
  nn.ids.assign(static_cast<size_t>(nq) * k, -1);
  nn.nearest.assign(nq, 0.0);
  nn.farthest.assign(nq, 0.0);
  // One query per iteration; each thread keeps its own TopK (privatized).
#pragma omp parallel for schedule(dynamic)
  for (int q = 0; q < nq; ++q) {
    const float* y = queries + static_cast<int64_t>(q) * d;
    TopK top(k);
    float lo = std::numeric_limits<float>::infinity(), hi = 0.0f;
    for (int64_t j = 0; j < n; ++j) {
      const float s = sq_dist(y, base + j * d, d);
      lo = std::min(lo, s);
      hi = std::max(hi, s);
      top.push(s, j);
    }
    std::copy(top.id.begin(), top.id.end(), nn.ids.begin() + static_cast<int64_t>(q) * k);
    nn.nearest[q] = std::sqrt(static_cast<double>(lo));
    nn.farthest[q] = std::sqrt(static_cast<double>(hi));
  }
  return nn;
}

CellStats cell_stats(const float* base, int64_t n, const float* queries, int nq, int d, int m,
                     const ExactNeighbors& nn) {
  const CellList cl = build_cells(base, n, d, m);
  CellStats st;
  st.occupied = static_cast<int64_t>(cl.keys.size());
  st.points_per_occupied = static_cast<double>(n) / static_cast<double>(st.occupied);
  int64_t singles = 0;
  for (const int64_t c : cl.count) singles += (c == 1);
  st.singleton_fraction = static_cast<double>(singles) / static_cast<double>(n);

  // With m <= 3 bins per axis, every cell is within one bin of every other
  // on each axis, so the 3^d stencil is the whole grid: no search saved.
  const bool stencil_is_all = (m <= 3);
  const int k = nn.k;
  std::vector<double> cells_log10(static_cast<size_t>(nq), 0.0);  // per query, no race
  double own_recall = 0, own_scan = 0, st_recall = 0, st_scan = 0;
  // [CSCI596: hpi.c reduction clause] per-thread partial sums combined by OpenMP.
#pragma omp parallel for schedule(dynamic) reduction(+ : own_recall, own_scan, st_recall, st_scan)
  for (int q = 0; q < nq; ++q) {
    const float* y = queries + static_cast<int64_t>(q) * d;
    const int64_t* truth = nn.ids.data() + static_cast<int64_t>(q) * k;

    // Cell-list search of the query's own cell: walk the lmd.c linked list.
    const int64_t c = cl.find(cell_key(y, d, m));
    TopK top(k);
    if (c != CellList::kEmpty) {
      for (int64_t j = cl.head[c]; j != CellList::kEmpty; j = cl.lscl[j])
        top.push(sq_dist(y, base + j * d, d), j);
      own_scan += static_cast<double>(cl.count[c]) / static_cast<double>(n);
    }
    int found = 0;
    for (int r = 0; r < top.size; ++r)
      found += static_cast<int>(std::count(truth, truth + k, top.id[r]));
    own_recall += static_cast<double>(found) / k;

    // The stencil: the own cell and every cell within one bin on all axes
    // (27 cells in 3D MD). Its cells number up to 3^d, too many to list for
    // large d (3^24 ~ 3e11), so each database point is tested for being in
    // the stencil instead, and the cells are only counted: on each axis the
    // bins b-1, b, b+1 that exist.
    std::vector<int> qb(d);
    for (int t = 0; t < d; ++t) {
      qb[t] = axis_bin(y[t], m);
      const int lo = std::max(qb[t] - 1, 0), hi = std::min(qb[t] + 1, m - 1);
      cells_log10[q] += std::log10(static_cast<double>(hi - lo + 1));
    }
    if (stencil_is_all) {
      st_recall += 1.0;
      st_scan += 1.0;
      continue;
    }
    auto in_stencil = [&](int64_t j) {
      const float* x = base + j * d;
      for (int t = 0; t < d; ++t)
        if (std::abs(axis_bin(x[t], m) - qb[t]) > 1) return false;
      return true;
    };
    int64_t inside = 0;
    for (int64_t j = 0; j < n; ++j) inside += in_stencil(j);
    int hits = 0;
    for (int r = 0; r < k; ++r) hits += in_stencil(truth[r]);
    st_scan += static_cast<double>(inside) / static_cast<double>(n);
    st_recall += static_cast<double>(hits) / k;
  }
  st.own_recall = own_recall / nq;
  st.own_scan = own_scan / nq;
  st.stencil_recall = st_recall / nq;
  st.stencil_scan = st_scan / nq;
  // log10 of the mean of 10^cells_log10[q], without overflowing a double.
  const double top = *std::max_element(cells_log10.begin(), cells_log10.end());
  double sum = 0;
  for (const double v : cells_log10) sum += std::pow(10.0, v - top);
  st.stencil_cells_log10 = top + std::log10(sum / nq);
  return st;
}

std::vector<int> parse_int_list(const std::string& s) {
  std::vector<int> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (item.empty()) continue;
    const size_t dash = item.find('-', 1);
    try {
      if (dash == std::string::npos) {
        out.push_back(std::stoi(item));
      } else {
        const int a = std::stoi(item.substr(0, dash)), b = std::stoi(item.substr(dash + 1));
        VS_REQUIRE(a <= b, "bad range " + item);
        for (int v = a; v <= b; ++v) out.push_back(v);
      }
    } catch (const std::logic_error&) {
      VS_FATAL("not a list of integers: " + s);
    }
  }
  VS_REQUIRE(!out.empty(), "empty list: " + s);
  return out;
}

void append_csv(const std::string& path, const std::string& header, const std::string& line) {
  std::string first;
  {
    std::ifstream in(path);
    if (in) std::getline(in, first);
  }
  std::ofstream out(path, std::ios::app);
  VS_REQUIRE(static_cast<bool>(out), "cannot write " + path);
  if (first.empty()) out << header << '\n';
  else VS_REQUIRE(first == header, path + " has a different header; delete it or use another file");
  out << line << '\n';
}

}  // namespace e1
