// cell_occupancy.cpp -- bin/e1_cells: at what dimension does the cell list fail?
//
// Uniform random points in [0,1)^d, a grid of m bins per axis (the MD cell
// list of lmd.c in d dimensions). For each dimension it measures
//   - occupancy: occupied cells, points per occupied cell, lonely points
//   - own cell:  search only the query's own cell through the linked list;
//                which fraction of the true k nearest neighbours is found,
//                and which fraction of the database had to be scanned
//   - stencil:   the own cell plus all cells within one bin on every axis
//                (the 27 cells of 3D MD); recall, scanned fraction, and the
//                number of cells to look up (up to 3^d; 2.5^d on average
//                for m = 4, since this grid does not wrap around)
//   - the nearest/farthest distance ratio of the proposal
// One CSV row per (seed, n, m, d). At the end it prints, for each n and m,
// the first dimension where the cell list fails: it finds fewer than half of
// the true neighbours, or (stencil) it must look up more cells than there are
// points, i.e. at least the work of comparing every point.
//
//   bin/e1_cells [--n 10000,100000,1000000] [--bins 2,4] [--dims 2-24,32,48,64,96,128]
//                [--seeds 596-598] [--queries 256] [--k 10] [--csv bench/results/e1_cells.csv]
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <string>
#include <tuple>
#include <vector>

#include "e1.h"

namespace {

const char* kUsage =
    "usage: e1_cells [--n 10000,100000,1000000] [--bins 2,4] [--dims 2-24,32,48,64,96,128]\n"
    "                [--seeds 596-598] [--queries 256] [--k 10] [--csv bench/results/e1_cells.csv]\n";

const char* kHeader =
    "seed,n,queries,k,bins_per_axis,dimension,cells_log10,occupied_cells,occupied_fraction,"
    "points_per_occupied_cell,singleton_fraction,own_cell_recall,own_cell_scan_fraction,"
    "stencil_cells_log10,stencil_recall,stencil_scan_fraction,nearest_farthest_ratio,"
    "relative_contrast";

int key_bits(int m) { return m == 2 ? 1 : m == 4 ? 2 : m == 16 ? 4 : 0; }

}  // namespace

int main(int argc, char** argv) {
  std::vector<int> ns = {10000, 100000, 1000000}, bins = {2, 4};
  std::vector<int> dims = e1::parse_int_list("2-24,32,48,64,96,128");
  std::vector<int> seeds = {596, 597, 598};
  int nq = 256, k = 10;
  std::string csv = "bench/results/e1_cells.csv";
  for (int a = 1; a < argc; ++a) {
    const std::string f = argv[a];
    if (f == "--help" || f == "-h") {
      std::fputs(kUsage, stdout);
      return 0;
    }
    VS_REQUIRE(a + 1 < argc, f + " needs a value\n" + kUsage);
    const std::string v = argv[++a];
    if (f == "--n") ns = e1::parse_int_list(v);
    else if (f == "--bins") bins = e1::parse_int_list(v);
    else if (f == "--dims") dims = e1::parse_int_list(v);
    else if (f == "--seeds") seeds = e1::parse_int_list(v);
    else if (f == "--queries") nq = std::stoi(v);
    else if (f == "--k") k = std::stoi(v);
    else if (f == "--csv") csv = v;
    else VS_FATAL("unknown flag " + f + "\n" + kUsage);
  }
  for (int m : bins) VS_REQUIRE(key_bits(m) > 0, "bins per axis must be 2, 4 or 16");
  const int nmax = *std::max_element(ns.begin(), ns.end());
  VS_REQUIRE(*std::min_element(ns.begin(), ns.end()) >= k && nq >= 1, "need n >= k and queries >= 1");

  // Means over seeds, for the summary.
  struct Mean { double own = 0, stencil = 0, cells_log10 = 0; };
  std::map<std::tuple<int, int, int>, Mean> mean;
  std::printf("%5s %8s %3s %4s %10s %8s %9s %9s %9s %9s %7s\n", "seed", "n", "m", "d", "occupied",
              "pts/cell", "own_rec", "own_scan", "sten_rec", "sten_scan", "nn/far");
  for (int seed : seeds) {
    for (int d : dims) {
      const double t0 = vs::wall_seconds();
      std::vector<float> base(static_cast<size_t>(nmax) * d), queries(static_cast<size_t>(nq) * d);
      // Stream 2d: database points, 2d+1: queries. Smaller n use a prefix.
      e1::uniform_points(seed, 2 * static_cast<uint64_t>(d), nmax, d, base.data());
      e1::uniform_points(seed, 2 * static_cast<uint64_t>(d) + 1, nq, d, queries.data());
      for (int n : ns) {
        const e1::ExactNeighbors nn = e1::exact_neighbors(base.data(), n, queries.data(), nq, d, k);
        double ratio = 0, contrast = 0;
        for (int q = 0; q < nq; ++q) {
          ratio += nn.nearest[q] / nn.farthest[q] / nq;
          contrast += (nn.farthest[q] - nn.nearest[q]) / nn.nearest[q] / nq;
        }
        for (int m : bins) {
          if (d * key_bits(m) > e1::kKeyBits) continue;  // key would not fit in 256 bits
          const e1::CellStats st = e1::cell_stats(base.data(), n, queries.data(), nq, d, m, nn);
          const double occupied_fraction =
              std::exp(std::log(static_cast<double>(st.occupied)) - d * std::log(static_cast<double>(m)));
          char line[1024];
          std::snprintf(line, sizeof line,
                        "%d,%d,%d,%d,%d,%d,%.6f,%lld,%.6e,%.6f,%.6f,%.6f,%.6e,%.6f,%.6f,%.6e,%.6f,%.6f",
                        seed, n, nq, k, m, d, d * std::log10(static_cast<double>(m)),
                        static_cast<long long>(st.occupied), occupied_fraction,
                        st.points_per_occupied, st.singleton_fraction, st.own_recall, st.own_scan,
                        st.stencil_cells_log10, st.stencil_recall,
                        st.stencil_scan, ratio, contrast);
          e1::append_csv(csv, kHeader, line);
          Mean& acc = mean[{n, m, d}];
          acc.own += st.own_recall / seeds.size();
          acc.stencil += st.stencil_recall / seeds.size();
          acc.cells_log10 += st.stencil_cells_log10 / seeds.size();
          std::printf("%5d %8d %3d %4d %10lld %8.2f %9.4f %9.2e %9.4f %9.2e %7.4f\n", seed, n, m, d,
                      static_cast<long long>(st.occupied), st.points_per_occupied, st.own_recall,
                      st.own_scan, st.stencil_recall, st.stencil_scan, ratio);
        }
      }
      std::fprintf(stderr, "[e1_cells] seed %d d %d done in %.1f s\n", seed, d, vs::wall_seconds() - t0);
      std::fflush(stdout);
    }
  }

  std::printf("\nFirst dimension where the cell list fails (means over %zu seeds):\n"
              "  recall: finds fewer than half of the true %d nearest neighbours\n"
              "  cost:   the stencil has more cells to look up than there are points\n",
              seeds.size(), k);
  std::printf("%8s %3s %14s %16s %14s\n", "n", "m", "own: recall", "stencil: recall", "stencil: cost");
  for (int n : ns) {
    for (int m : bins) {
      int own = -1, sten = -1, cost = -1;
      for (int d : dims) {
        const auto it = mean.find({n, m, d});
        if (it == mean.end()) continue;
        if (own < 0 && it->second.own < 0.5) own = d;
        if (sten < 0 && it->second.stencil < 0.5) sten = d;
        if (cost < 0 && m > 3 && it->second.cells_log10 > std::log10(static_cast<double>(n))) cost = d;
      }
      auto show = [](int d) { return d < 0 ? std::string("-") : "d = " + std::to_string(d); };
      std::printf("%8d %3d %14s %16s %14s\n", n, m, show(own).c_str(), show(sten).c_str(),
                  show(cost).c_str());
    }
  }
  if (std::find(bins.begin(), bins.end(), 2) != bins.end())
    std::printf("(m = 2: the stencil is the whole grid, so it finds everything and saves nothing)\n");
  return 0;
}
