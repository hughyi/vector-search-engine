// test_e1.cpp -- the E1 building blocks against direct, serial computations
// and against known answers (uniform data in d dimensions has dimension d).
#include <algorithm>
#include <cmath>
#include <set>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "../e1/e1.h"
#include "cpu_ref.h"
#include "test_util.h"

using namespace vs_test;

static std::vector<float> uniform(uint64_t seed, int64_t n, int d) {
  std::vector<float> x(static_cast<size_t>(n) * d);
  e1::uniform_points(seed, 0, n, d, x.data());
  return x;
}

// The generator must not depend on the thread count and must stay in [0,1).
static void generator(Reporter& R) {
#ifdef _OPENMP
  const int saved = omp_get_max_threads();
  omp_set_num_threads(1);
  const std::vector<float> one = uniform(5, 1000, 7);
  omp_set_num_threads(std::max(2, saved));
  const std::vector<float> many = uniform(5, 1000, 7);
  omp_set_num_threads(saved);
  EXPECT(R, one == many, "uniform_points depends on the number of threads");
#endif
  const std::vector<float> x = uniform(5, 1000, 7);
  EXPECT(R, *std::min_element(x.begin(), x.end()) >= 0.0f && *std::max_element(x.begin(), x.end()) < 1.0f,
         "uniform_points outside [0,1)");
  EXPECT(R, uniform(5, 10, 3) != uniform(6, 10, 3), "different seeds give the same points");
  EXPECT(R, (e1::parse_int_list("2-4,7") == std::vector<int>{2, 3, 4, 7}), "parse_int_list");
}

// The linked lists hold every point exactly once, and a cell's points share its key.
static void cell_lists(Reporter& R) {
  for (int m : {2, 4}) {
    const int n = 3000, d = 5;
    const std::vector<float> x = uniform(11, n, d);
    const e1::CellList cl = e1::build_cells(x.data(), n, d, m);
    std::set<e1::CellKey> distinct;
    for (int i = 0; i < n; ++i) distinct.insert(e1::cell_key(x.data() + i * d, d, m));
    EXPECT(R, cl.keys.size() == distinct.size(), "m=%d: %zu cells, expected %zu", m, cl.keys.size(),
           distinct.size());
    EXPECT(R, std::is_sorted(cl.keys.begin(), cl.keys.end()), "cell keys not sorted");
    std::vector<int> seen(n, 0);
    for (size_t c = 0; c < cl.keys.size(); ++c) {
      int64_t walked = 0;
      for (int64_t j = cl.head[c]; j != e1::CellList::kEmpty; j = cl.lscl[j]) {
        ++seen[j];
        ++walked;
        EXPECT(R, e1::cell_key(x.data() + j * d, d, m) == cl.keys[c], "point %lld in the wrong cell",
               static_cast<long long>(j));
      }
      EXPECT(R, walked == cl.count[c], "cell %zu: list length %lld, count %lld", c,
             static_cast<long long>(walked), static_cast<long long>(cl.count[c]));
      EXPECT(R, cl.find(cl.keys[c]) == static_cast<int64_t>(c), "find() misses cell %zu", c);
    }
    EXPECT(R, std::all_of(seen.begin(), seen.end(), [](int s) { return s == 1; }),
           "a point is missing from or repeated in the lists");
  }
  // Bin edges: x = 0.5 with m = 2 is bin 1; values just below 1 stay in the last bin.
  EXPECT(R, e1::axis_bin(0.5f, 2) == 1 && e1::axis_bin(0.4999f, 2) == 0 && e1::axis_bin(0.99999994f, 4) == 3,
         "axis_bin edges");
}

// cell_stats against a direct computation: a true neighbour is found by the
// own-cell search iff it has the query's key, and is in the stencil iff its
// bins differ from the query's by at most one on every axis.
static void cell_search(Reporter& R) {
  const int n = 4000, nq = 40, d = 6, k = 10;
  const std::vector<float> x = uniform(21, n, d);
  std::vector<float> q(static_cast<size_t>(nq) * d);
  e1::uniform_points(21, 1, nq, d, q.data());
  const e1::ExactNeighbors nn = e1::exact_neighbors(x.data(), n, q.data(), nq, d, k);

  // The exact neighbours equal the project's CPU reference.
  std::vector<float> ref_d(static_cast<size_t>(nq) * k);
  std::vector<int32_t> ref_i(static_cast<size_t>(nq) * k);
  vs::cpu_knn(x.data(), n, q.data(), nq, d, k, ref_d.data(), ref_i.data());
  // Ids may differ only where two neighbours are a near tie (float SIMD sum
  // vs cpu_knn's double sum).
  auto dist2 = [&](int qi, int64_t j) {
    double s = 0;
    for (int t = 0; t < d; ++t) s += (double(q[qi * d + t]) - x[j * d + t]) * (double(q[qi * d + t]) - x[j * d + t]);
    return s;
  };
  int same = 0, near_ties = 0;
  for (int i = 0; i < nq * k; ++i) {
    if (nn.ids[i] == ref_i[i]) { ++same; continue; }
    const double a = dist2(i / k, nn.ids[i]), b = dist2(i / k, ref_i[i]);
    near_ties += std::fabs(a - b) <= 1e-5 * b;
  }
  EXPECT(R, same + near_ties == nq * k, "exact_neighbors vs cpu_knn: %d equal, %d near ties, of %d",
         same, near_ties, nq * k);

  for (int m : {2, 4}) {
    const e1::CellStats st = e1::cell_stats(x.data(), n, q.data(), nq, d, m, nn);
    double own = 0, scan = 0, sten = 0, sten_scan = 0;
    for (int qi = 0; qi < nq; ++qi) {
      const float* y = q.data() + qi * d;
      const e1::CellKey key = e1::cell_key(y, d, m);
      int in_cell = 0, in_sten = 0, cell_size = 0, sten_size = 0;
      auto stencil = [&](int j) {
        for (int t = 0; t < d; ++t)
          if (std::abs(e1::axis_bin(x[j * d + t], m) - e1::axis_bin(y[t], m)) > 1) return false;
        return true;
      };
      for (int r = 0; r < k; ++r) {
        const int j = static_cast<int>(nn.ids[qi * k + r]);
        in_cell += e1::cell_key(x.data() + j * d, d, m) == key;
        in_sten += stencil(j);
      }
      for (int j = 0; j < n; ++j) {
        cell_size += e1::cell_key(x.data() + j * d, d, m) == key;
        sten_size += stencil(j);
      }
      own += static_cast<double>(in_cell) / k / nq;
      scan += static_cast<double>(cell_size) / n / nq;
      sten += static_cast<double>(in_sten) / k / nq;
      sten_scan += static_cast<double>(sten_size) / n / nq;
    }
    EXPECT(R, std::fabs(st.own_recall - own) < 1e-12, "m=%d own recall %g, direct %g", m, st.own_recall, own);
    EXPECT(R, std::fabs(st.own_scan - scan) < 1e-12, "m=%d own scan %g, direct %g", m, st.own_scan, scan);
    EXPECT(R, std::fabs(st.stencil_recall - sten) < 1e-12, "m=%d stencil recall %g, direct %g", m,
           st.stencil_recall, sten);
    EXPECT(R, std::fabs(st.stencil_scan - sten_scan) < 1e-12, "m=%d stencil scan %g, direct %g", m,
           st.stencil_scan, sten_scan);
    double cells = 0;
    for (int qi = 0; qi < nq; ++qi) {
      double c = 1;
      for (int t = 0; t < d; ++t) {
        const int b = e1::axis_bin(q[qi * d + t], m);
        c *= (b > 0) + 1 + (b < m - 1);
      }
      cells += c / nq;
    }
    EXPECT(R, std::fabs(st.stencil_cells_log10 - std::log10(cells)) < 1e-9,
           "m=%d stencil cells 10^%g, direct %g", m, st.stencil_cells_log10, cells);
  }
}

// The parallel histogram equals a serial double loop, count for count.
static void pair_histogram(Reporter& R) {
  for (int d : {1, 3, 33}) {
    const int n = 1501, nbins = 257;
    const std::vector<float> x = uniform(31 + d, n, d);
    const double r_max = e1::distance_upper_bound(x.data(), n, d);
    const float inv = static_cast<float>(nbins / r_max);
    std::vector<uint64_t> par(nbins, 0), ser(nbins, 0);
    e1::pair_hist_cpu(x.data(), n, d, inv, nbins, par.data());
    for (int i = 0; i < n; ++i)
      for (int j = i + 1; j < n; ++j)
        ++ser[e1::dist_bin(e1::sq_dist_fma(&x[i * d], &x[j * d], d), inv, nbins)];
    EXPECT(R, par == ser, "d=%d: parallel histogram differs from the serial one", d);
    uint64_t total = 0;
    for (uint64_t c : par) total += c;
    EXPECT(R, total == static_cast<uint64_t>(n) * (n - 1) / 2, "d=%d: %llu pairs", d,
           static_cast<unsigned long long>(total));
    EXPECT(R, par[nbins - 1] < total / 1000, "d=%d: the bin range does not cover the pairs", d);
  }
  // summarize(): two pairs in bin 0 and two in bin 2 of width 1 -> mean 1.5, std 1.
  const e1::HistSummary s = e1::summarize({2, 0, 2}, 1.0);
  EXPECT(R, s.pairs == 4 && std::fabs(s.mean - 1.5) < 1e-12 && std::fabs(s.std - 1.0) < 1e-12,
         "summarize: pairs %g mean %g std %g", s.pairs, s.mean, s.std);
}

// Known answers: uniform data in d dimensions has dimension d. Both
// estimators come out a little low (points near the faces of the cube have
// fewer neighbours), so the check allows 15% below and 5% above.
static void dimension_estimates(Reporter& R) {
  for (int d : {2, 3, 5}) {
    const int n = 4000, nbins = 16384;
    const std::vector<float> x = uniform(41 + d, n, d);
    const double r_max = e1::distance_upper_bound(x.data(), n, d);
    const float inv = static_cast<float>(nbins / r_max);
    std::vector<uint64_t> h(nbins, 0);
    e1::pair_hist_cpu(x.data(), n, d, inv, nbins, h.data());
    const e1::CorrDim cd = e1::correlation_dimension(h, 1.0 / inv, 1e-4, 1e-2);
    EXPECT(R, cd.D > 0.85 * d && cd.D < 1.05 * d, "d=%d: correlation dimension %.3f", d, cd.D);

    std::vector<float> q(static_cast<size_t>(300) * d);
    e1::uniform_points(41 + d, 1, 300, d, q.data());
    int64_t zeros = -1;
    const std::vector<double> lb = e1::levina_bickel(x.data(), n, q.data(), 300, d, {10, 20}, &zeros);
    EXPECT(R, lb[0] > 0.85 * d && lb[0] < 1.05 * d, "d=%d: Levina-Bickel(k=10) %.3f", d, lb[0]);
    EXPECT(R, zeros == 0, "d=%d: %lld zero distances", d, static_cast<long long>(zeros));
    std::printf("  uniform d=%d: correlation dimension %.2f, Levina-Bickel %.2f (k=10) %.2f (k=20)\n",
                d, cd.D, lb[0], lb[1]);
  }
}

int main() {
  Reporter R("test_e1");
  generator(R);
  cell_lists(R);
  cell_search(R);
  pair_histogram(R);
  dimension_estimates(R);
  return R.finish();
}
