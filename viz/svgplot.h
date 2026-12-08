// svgplot.h -- a small SVG chart writer for the README figures, so the
// figures are drawn from the CSV files in C++ with no plotting library.
//
// A Figure holds Panels. Set a panel's axes first, then add lines, markers
// and labels in data coordinates. Colors: one blue ramp for ordered values
// (light to dark), ink and muted grays for text and reference lines.
#pragma once

#include <deque>
#include <string>
#include <tuple>
#include <vector>

namespace svg {

extern const char* const kInk;
extern const char* const kMuted;
extern const char* const kGrid;
extern const char* const kOrange;
extern const std::vector<std::string> kBlue3;  // light, mid, dark

std::string esc(const std::string& s);  // escapes & < > "
std::string pow10_label(int e);          // 10 with a superscript exponent (SVG markup)
std::string num_label(double v);         // compact number: 0.5, 2, 1e+06 -> "1000000"
// About `target` round ticks covering [lo, hi] (steps of 1, 2 or 5 x 10^k).
std::vector<double> nice_ticks(double lo, double hi, int target = 5);

struct Axis {
  double lo = 0, hi = 1;
  bool log = false;                 // logarithmic scale (any base: positions use log10)
  std::vector<double> ticks;        // in data units
  std::vector<std::string> labels;  // SVG markup, one per tick; empty -> num_label
  std::string title;
};

// One legend row: label markup, color, dash pattern ("" = solid).
using LegendItem = std::tuple<std::string, std::string, std::string>;

class Panel {
 public:
  Panel(int id, double x, double y, double w, double h, std::string title);
  Axis x, y;  // set before drawing anything

  double px(double v) const;  // data -> pixel
  double py(double v) const;

  void line(const std::vector<double>& xs, const std::vector<double>& ys, const std::string& color,
            double width = 2, const std::string& dash = "", double marker_r = 0);
  void marker(double x, double y, const std::string& color, double r = 4);
  void hline(double y, const std::string& color, double width = 1.5, const std::string& dash = "");
  void rect(double x0, double x1, double y0, double y1, const std::string& color);
  // Text at a data point, shifted by (dx, dy) pixels. anchor: start|middle|end.
  void text(double x, double y, const std::string& markup, double dx = 0, double dy = 0,
            const char* anchor = "start", const std::string& color = kInk, double size = 12);
  void legend(const std::vector<LegendItem>& items, bool right = true, bool top = true);

  std::string render() const;

 private:
  int id_;
  double x0_, y0_, w_, h_;
  double l_ = 64, r_ = 16, t_ = 36, b_ = 46;  // margins around the plot area
  std::string title_;
  std::vector<std::string> body_;  // clipped to the plot area
  std::vector<std::string> over_;  // labels and legend, not clipped
  double left() const { return x0_ + l_; }
  double right() const { return x0_ + w_ - r_; }
  double top() const { return y0_ + t_; }
  double bottom() const { return y0_ + h_ - b_; }
};

class Figure {
 public:
  Figure(double w, double h) : w_(w), h_(h) {}
  Panel& add(double x, double y, double w, double h, const std::string& title);
  std::string str() const;
  void save(const std::string& path) const;  // fatal if the file cannot be written

 private:
  double w_, h_;
  std::deque<Panel> panels_;  // a deque: adding a panel keeps references to earlier ones valid
};

}  // namespace svg
