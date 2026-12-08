// test_figures.cpp -- the scaling formulas and the SVG helpers behind bin/figures.
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include <unistd.h>

#include "../viz/analysis.h"
#include "../viz/svgplot.h"
#include "test_util.h"

using namespace vs_test;

// Exact Amdahl data must give back its serial fraction, from the fit and from
// the Karp-Flatt metric at every P.
static void amdahl(Reporter& R) {
  const double f = 0.04;
  std::vector<double> p = {1, 2, 4, 8, 16, 32, 64}, s;
  for (double x : p) s.push_back(viz::amdahl_speedup(f, x));
  EXPECT(R, std::fabs(viz::fit_serial_fraction(p, s) - f) < 1e-12, "fit %g", viz::fit_serial_fraction(p, s));
  for (size_t i = 1; i < p.size(); ++i)
    EXPECT(R, std::fabs(viz::karp_flatt(s[i], p[i]) - f) < 1e-12, "Karp-Flatt at P=%g", p[i]);
  EXPECT(R, std::fabs(viz::amdahl_speedup(0, 16) - 16) < 1e-12, "no serial part: S = P");
  EXPECT(R, std::fabs(viz::amdahl_speedup(1, 16) - 1) < 1e-12, "all serial: S = 1");
  // Perfect scaling fits f = 0; a speedup above P is clamped to 0.
  EXPECT(R, viz::fit_serial_fraction({1, 2, 4}, {1, 2, 4}) == 0.0, "perfect scaling");
  EXPECT(R, viz::fit_serial_fraction({1, 2}, {1, 2.5}) == 0.0, "superlinear clamps to 0");
  EXPECT(R, std::isnan(viz::fit_serial_fraction({1}, {1})), "no P > 1: no fit");
}

static void csv(Reporter& R) {
  const std::string path = "/tmp/vs_test_figures_" + std::to_string(::getpid()) + ".csv";
  {
    FILE* f = std::fopen(path.c_str(), "w");
    std::fputs("a,b,label\n1,2.5,x\n3,4,\n", f);
    std::fclose(f);
  }
  viz::Table t;
  EXPECT(R, viz::read_table(path, t), "read_table");
  EXPECT(R, t.rows.size() == 2 && t.num(1, "a") == 3 && t.num(0, "b") == 2.5 && t.get(0, "label") == "x" &&
                t.get(1, "label").empty() && !t.has("c"),
         "parsed table");
  std::remove(path.c_str());
  EXPECT(R, !viz::read_table(path, t), "a missing file reads as absent");
  EXPECT(R, viz::median({3, 1, 2}) == 2 && viz::median({4, 1, 3, 2}) == 2.5 && viz::mean({1, 2, 6}) == 3,
         "median and mean");
}

static void plot(Reporter& R) {
  EXPECT(R, svg::esc("a<b & \"c\">") == "a&lt;b &amp; &quot;c&quot;&gt;", "esc");
  const auto t = svg::nice_ticks(0, 1.05, 5);
  EXPECT(R, t.size() == 6 && std::fabs(t[1] - 0.2) < 1e-12 && std::fabs(t.back() - 1.0) < 1e-12, "nice ticks");
  svg::Figure fig(400, 300);
  svg::Panel& p = fig.add(0, 0, 400, 300, "t");
  p.x = {1, 100, true, {1, 10, 100}, {}, "x"};
  p.y = {0, 1, false, {0, 1}, {}, "y"};
  EXPECT(R, std::fabs(p.px(10) - (p.px(1) + p.px(100)) / 2) < 1e-9, "log axis: 10 is halfway from 1 to 100");
  EXPECT(R, p.py(0) > p.py(1), "y grows upwards");
  p.line({1, 10, 100}, {0, 0.5, 1}, svg::kInk, 2, "", 3);
  const std::string s = fig.str();
  EXPECT(R, s.rfind("<svg", 0) == 0 && s.find("<polyline") != std::string::npos &&
                s.find("</svg>") != std::string::npos,
         "an SVG with a polyline");
}

int main() {
  Reporter R("test_figures");
  amdahl(R);
  csv(R);
  plot(R);
  return R.finish();
}
