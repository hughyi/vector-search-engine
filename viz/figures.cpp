// figures.cpp -- bin/figures: the README figures, drawn from bench/results/*.csv.
//
//   bin/figures [--results bench/results] [--out docs/figures]
//
// Each figure is drawn only if its CSV exists:
//   e1_cells.svg  E1: where the cell list fails          (e1_cells.csv)
//   e6_ivf.svg    E6: what cells shaped by the data buy  (e6_ivf.csv)
//   scaling.svg   E4/E5: speedup and efficiency          (e4_strong_cpu.csv, e5_weak_cpu.csv)
//   e2_gpu.svg    E2: queries per second on one GPU      (e2_gpu.csv)
// Scaling numbers (speedup, efficiency, Karp-Flatt, the Amdahl fit) are also
// printed, so they can be quoted from the log.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include "analysis.h"
#include "svgplot.h"

namespace {

std::string results_dir = "bench/results", out_dir = "docs/figures";

std::string points_label(double n) { return svg::pow10_label(static_cast<int>(std::lround(std::log10(n)))) + " points"; }

// ---------------------------------------------------------------------------
// E1: the own cell misses the neighbours; adding the neighbour cells costs
// more cells than there are points.
// ---------------------------------------------------------------------------
void e1_cells() {
  viz::Table t;
  if (!viz::read_table(results_dir + "/e1_cells.csv", t)) return;
  const int m = 4, d_max = 32;  // 4 bins per axis; with 2, the neighbour cells are the whole grid
  std::map<std::pair<double, int>, std::vector<double>> recall, cells;
  std::set<double> ns;
  for (size_t r = 0; r < t.rows.size(); ++r) {
    if (static_cast<int>(t.num(r, "bins_per_axis")) != m) continue;
    const int d = static_cast<int>(t.num(r, "dimension"));
    if (d > d_max) continue;
    const double n = t.num(r, "n");
    ns.insert(n);
    recall[{n, d}].push_back(t.num(r, "own_cell_recall"));
    cells[{n, d}].push_back(t.num(r, "stencil_cells_log10"));
  }
  if (ns.empty()) return;

  svg::Figure fig(1000, 400);
  const std::vector<double> dticks = {2, 4, 8, 16, 32};
  svg::Panel& a = fig.add(0, 0, 500, 400, "Search the own cell: misses the neighbours");
  a.x = {1.8, 36, true, dticks, {}, "dimensions d"};
  a.y = {-0.03, 1.03, false, {0, 0.2, 0.4, 0.6, 0.8, 1.0}, {}, "true 10 nearest found"};
  std::vector<svg::LegendItem> legend;
  size_t ci = 0;
  for (double n : ns) {
    const std::string& color = svg::kBlue3[std::min(ci++, svg::kBlue3.size() - 1)];
    std::vector<double> xs, ys;
    for (const auto& [key, v] : recall)
      if (key.first == n) {
        xs.push_back(key.second);
        ys.push_back(viz::mean(v));  // over the seeds
      }
    a.line(xs, ys, color, 2, "", 2.6);
    legend.emplace_back(points_label(n), color, "");
  }
  a.hline(0.5, svg::kMuted, 1, "2,3");
  a.text(32, 0.5, "half", 0, -6, "end", svg::kMuted, 11);
  a.legend(legend);

  svg::Panel& b = fig.add(500, 0, 500, 400, "Add the neighbour cells: more cells than points");
  std::vector<double> yt;
  std::vector<std::string> yl;
  for (int e = 0; e <= 12; e += 2) {
    yt.push_back(std::pow(10.0, e));
    yl.push_back(svg::pow10_label(e));
  }
  b.x = {1.8, 36, true, dticks, {}, "dimensions d"};
  b.y = {0.6, 3e13, true, yt, yl, "count"};
  // The stencil's cell count depends only on the queries, not on n.
  const double n0 = *ns.begin();
  std::vector<double> xs, ys;
  for (const auto& [key, v] : cells)
    if (key.first == n0) {
      xs.push_back(key.second);
      ys.push_back(std::pow(10.0, viz::mean(v)));
    }
  b.line(xs, ys, svg::kInk, 2, "", 2.6);
  b.text(xs.back(), ys.back(), "cells to check", -10, 4, "end", svg::kInk, 12);
  ci = 0;
  for (double n : ns) {
    const std::string& color = svg::kBlue3[std::min(ci++, svg::kBlue3.size() - 1)];
    b.hline(n, color, 1.6);
    b.text(2, n, points_label(n), 0, -6, "start", svg::kInk, 11.5);
    for (size_t i = 0; i < xs.size(); ++i)
      if (ys[i] > n) {  // first d with more cells to check than points to compare
        b.marker(xs[i], ys[i], color, 6);
        b.text(xs[i], ys[i], "d = " + svg::num_label(xs[i]), 10, 15, "start", svg::kInk, 12);
        break;
      }
  }
  fig.save(out_dir + "/e1_cells.svg");
}

// ---------------------------------------------------------------------------
// E6: recall against the share of the database scanned, one line per nlist.
// ---------------------------------------------------------------------------
void e6_ivf() {
  viz::Table t;
  if (!viz::read_table(results_dir + "/e6_ivf.csv", t)) return;
  std::map<int, std::vector<size_t>> by_nlist;
  for (size_t r = 0; r < t.rows.size(); ++r) by_nlist[static_cast<int>(t.num(r, "nlist"))].push_back(r);
  if (by_nlist.empty()) return;

  svg::Figure fig(640, 420);
  svg::Panel& p = fig.add(0, 0, 640, 420, "IVF on SIFT1M: share of the true 10 nearest found");
  std::vector<double> xt = {0.1, 0.3, 1, 3, 10, 30, 100};
  std::vector<std::string> xl = {"0.1%", "0.3%", "1%", "3%", "10%", "30%", "100%"};
  p.x = {0.06, 140, true, xt, xl, "share of the database compared with each query (log scale)"};
  double lowest = 1;
  for (size_t r = 0; r < t.rows.size(); ++r) lowest = std::min(lowest, t.num(r, "recall_at_k"));
  const double ylo = std::floor(lowest * 10 - 0.5) / 10;  // a tenth below the lowest point
  std::vector<double> yt;
  for (double v = ylo; v <= 1.0001; v += 0.1) yt.push_back(v);
  p.y = {ylo, 1.03, false, yt, {}, "recall@10"};
  std::vector<svg::LegendItem> legend;
  size_t ci = by_nlist.size() >= 3 ? 0 : 1;
  const int labelled = by_nlist.rbegin()->first;  // nprobe labels on one line only
  for (const auto& [nlist, rows] : by_nlist) {
    const std::string& color = svg::kBlue3[std::min(ci++, svg::kBlue3.size() - 1)];
    std::vector<double> xs, ys;
    for (size_t r : rows) {
      xs.push_back(100 * t.num(r, "scanned_fraction"));
      ys.push_back(t.num(r, "recall_at_k"));
    }
    p.line(xs, ys, color, 2, "", 3.2);
    if (nlist == labelled)
      for (size_t r : rows) {
        const int np = static_cast<int>(t.num(r, "nprobe"));
        if (np == 1 || np == 8 || np == 64) {
          // Above-left of the point stays clear of both lines; the others go below-right.
          const bool upper_left = np == 8;
          p.text(100 * t.num(r, "scanned_fraction"), t.num(r, "recall_at_k"), "nprobe " + std::to_string(np),
                 upper_left ? -8 : 8, upper_left ? -8 : 14, upper_left ? "end" : "start", svg::kMuted, 11);
        }
      }
    legend.emplace_back(std::to_string(nlist) + " lists", color, "");
  }
  p.marker(100, 1.0, svg::kInk, 5);
  p.text(100, 1.0, "exact search", -10, -8, "end", svg::kInk, 12);
  p.legend(legend, true, false);
  fig.save(out_dir + "/e6_ivf.svg");

  std::printf("E6: nlist nprobe recall scanned%% speedup\n");
  for (size_t r = 0; r < t.rows.size(); ++r)
    std::printf("  %5s %6s %6.4f %8.2f %7.1fx\n", t.get(r, "nlist").c_str(), t.get(r, "nprobe").c_str(),
                t.num(r, "recall_at_k"), 100 * t.num(r, "scanned_fraction"), t.num(r, "speedup"));
}

// ---------------------------------------------------------------------------
// E4/E5: speedup (with the ideal line and the Amdahl fit) and efficiency.
// ---------------------------------------------------------------------------
// Median time per number of parts P (the CSV's gpus column counts the parts),
// from the one-node runs or from the runs on several nodes. They are kept
// apart because nodes can have different CPU models: the one-node runs share
// one machine, so only they give a clean curve and the Amdahl fit.
// Rows for the same P but a different problem size (nb, nq) would be pooled
// by mistake, so they are reported.
std::map<int, double> times_by_p(const viz::Table& t, bool multi_node) {
  std::map<int, std::vector<double>> v;
  std::map<int, std::set<std::string>> sizes;
  for (size_t r = 0; r < t.rows.size(); ++r) {
    if ((t.num(r, "nodes") > 1) != multi_node) continue;
    const int p = static_cast<int>(t.num(r, "gpus"));
    v[p].push_back(t.num(r, "t_total_s"));
    sizes[p].insert(t.get(r, "nb") + "x" + t.get(r, "nq"));
  }
  for (const auto& [p, s] : sizes)
    if (s.size() > 1) std::printf("warning: P = %d has runs with different problem sizes; their median is used\n", p);
  std::map<int, double> out;
  for (const auto& [p, ts] : v) out[p] = viz::median(ts);
  return out;
}

void scaling() {
  viz::Table strong, weak;
  const bool has_strong = viz::read_table(results_dir + "/e4_strong_cpu.csv", strong);
  const bool has_weak = viz::read_table(results_dir + "/e5_weak_cpu.csv", weak);
  if (!has_strong && !has_weak) return;
  const std::map<int, double> ts = has_strong ? times_by_p(strong, false) : std::map<int, double>{};
  const std::map<int, double> tw = has_weak ? times_by_p(weak, false) : std::map<int, double>{};
  if ((!ts.empty() && !ts.count(1)) || (!tw.empty() && !tw.count(1))) {
    std::printf("scaling: no run with P = 1 yet, nothing to compare against\n");
    return;
  }
  // Several nodes: printed against the one-node T(1), not drawn.
  for (const auto& [name, tab, t1] : {std::tuple{"E4 strong", &strong, &ts}, std::tuple{"E5 weak", &weak, &tw}}) {
    if (t1->empty()) continue;
    const std::map<int, double> tm = times_by_p(*tab, true);
    for (const auto& [p, t] : tm) {
      const double s = t1->at(1) / t;
      std::printf("%s, several nodes: P = %d, T = %.4f s, %s = %.3f\n", name, p, t,
                  std::string(name) == "E4 strong" ? "speedup" : "efficiency", s);
    }
  }
  int pmax = 1;
  for (const auto& m : {ts, tw})
    for (const auto& [p, t] : m) pmax = std::max(pmax, p);
  std::vector<double> pt;
  for (int p = 1; p <= pmax * 2; p *= 2) pt.push_back(p);

  svg::Figure fig(1000, 400);
  svg::Panel& a = fig.add(0, 0, 500, 400, "Strong scaling on one node: speedup");
  a.x = {0.85, pt.back() * 1.15, true, pt, {}, "parts P (one thread per part)"};
  a.y = {0.85, pt.back() * 1.15, true, pt, {}, "speedup T(1) / T(P)"};
  a.line({1, pt.back()}, {1, pt.back()}, svg::kMuted, 1.2, "4,4");
  a.text(pt.back(), pt.back(), "ideal", 4, 4, "start", svg::kMuted, 11);
  std::vector<double> ps, ss;
  if (!ts.empty()) {
    for (const auto& [p, t] : ts) {
      ps.push_back(p);
      ss.push_back(ts.at(1) / t);
    }
    const double f = viz::fit_serial_fraction(ps, ss);
    if (std::isfinite(f)) {
      std::vector<double> fx, fy;
      for (double p = 1; p <= pt.back(); p *= 1.2) {
        fx.push_back(p);
        fy.push_back(viz::amdahl_speedup(f, p));
      }
      a.line(fx, fy, svg::kBlue3[0], 1.6, "2,4");
      char lab[96];
      std::snprintf(lab, sizeof lab, "Amdahl fit, serial fraction %.2f%%", 100 * f);
      a.legend({{"measured", svg::kBlue3[2], ""}, {lab, svg::kBlue3[0], "2,4"}}, false, true);
    }
    a.line(ps, ss, svg::kBlue3[2], 2, "", 3.5);

    std::printf("E4 strong scaling (f = %.4f):\n  %5s %10s %8s %8s %11s\n", f, "P", "T(P) s", "S(P)", "E(P)",
                "Karp-Flatt");
    for (size_t i = 0; i < ps.size(); ++i)
      std::printf("  %5.0f %10.4f %8.2f %8.3f %11s\n", ps[i], ts.at(static_cast<int>(ps[i])), ss[i], ss[i] / ps[i],
                  ps[i] > 1 ? std::to_string(viz::karp_flatt(ss[i], ps[i])).c_str() : "-");
  }

  svg::Panel& b = fig.add(500, 0, 500, 400, "Efficiency");
  b.x = a.x;
  b.y = {0, 1.15, false, {0, 0.2, 0.4, 0.6, 0.8, 1.0}, {}, "efficiency"};
  b.hline(1.0, svg::kMuted, 1.2, "4,4");
  std::vector<svg::LegendItem> legend;
  if (!ts.empty()) {
    std::vector<double> e;
    for (size_t i = 0; i < ps.size(); ++i) e.push_back(ss[i] / ps[i]);
    b.line(ps, e, svg::kBlue3[2], 2, "", 3.5);
    legend.emplace_back("strong: S(P) / P, same work", svg::kBlue3[2], "");
  }
  if (!tw.empty()) {
    std::vector<double> pw, ew;
    std::printf("E5 weak scaling:\n  %5s %10s %8s\n", "P", "T(P) s", "E(P)");
    for (const auto& [p, t] : tw) {
      pw.push_back(p);
      ew.push_back(tw.at(1) / t);
      std::printf("  %5d %10.4f %8.3f\n", p, t, tw.at(1) / t);
    }
    b.line(pw, ew, svg::kOrange, 2, "", 3.5);
    legend.emplace_back("weak: T(1) / T(P), work grows with P", svg::kOrange, "");
  }
  b.legend(legend, false, false);
  fig.save(out_dir + "/scaling.svg");
}

// ---------------------------------------------------------------------------
// E2: queries per second per kernel version on one GPU (FAISS in orange).
// ---------------------------------------------------------------------------
void e2_gpu() {
  viz::Table t;
  if (!viz::read_table(results_dir + "/e2_gpu.csv", t)) return;
  std::vector<std::string> labels;
  std::map<std::string, std::vector<double>> qps;
  for (size_t r = 0; r < t.rows.size(); ++r) {
    if (t.num(r, "gpus") != 1) continue;
    const std::string lab = t.get(r, "kernel");
    if (!qps.count(lab)) labels.push_back(lab);
    qps[lab].push_back(t.num(r, "qps"));
  }
  if (labels.size() < 2) return;  // a figure compares versions; one is quoted in the text
  double top = 0;
  for (const auto& l : labels) top = std::max(top, viz::median(qps[l]));
  svg::Figure fig(640, 400);
  svg::Panel& p = fig.add(0, 0, 640, 400, "One GPU, SIFT1M: queries per second");
  std::vector<double> xt;
  std::vector<std::string> xl;
  for (size_t i = 0; i < labels.size(); ++i) {
    xt.push_back(static_cast<double>(i) + 0.5);
    xl.push_back(svg::esc(labels[i]));
  }
  p.x = {0, static_cast<double>(labels.size()), false, xt, xl, "version"};
  const auto yt = svg::nice_ticks(0, top * 1.1, 5);
  p.y = {0, yt.empty() ? top * 1.1 : std::max(top * 1.1, yt.back()), false, yt, {}, "queries per second"};
  for (size_t i = 0; i < labels.size(); ++i) {
    const double v = viz::median(qps[labels[i]]);
    p.rect(i + 0.2, i + 0.8, 0, v, labels[i] == "faiss" ? svg::kOrange : svg::kBlue3[2]);
    p.text(i + 0.5, v, svg::num_label(std::round(v)), 0, -6, "middle", svg::kInk, 11.5);
  }
  fig.save(out_dir + "/e2_gpu.svg");
}

}  // namespace

int main(int argc, char** argv) {
  const char* usage = "usage: figures [--results bench/results] [--out docs/figures]\n";
  if (argc % 2 == 0) {  // every flag takes a value
    std::fputs(usage, stderr);
    return 1;
  }
  for (int a = 1; a + 1 < argc; a += 2) {
    const std::string f = argv[a];
    if (f == "--results") results_dir = argv[a + 1];
    else if (f == "--out") out_dir = argv[a + 1];
    else {
      std::fputs(usage, stderr);
      return 1;
    }
  }
  e1_cells();
  e6_ivf();
  scaling();
  e2_gpu();
  return 0;
}
