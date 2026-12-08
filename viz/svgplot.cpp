// svgplot.cpp -- see svgplot.h.
#include "svgplot.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>

namespace svg {

const char* const kInk = "#1f1f1f";
const char* const kMuted = "#6b6b6b";
const char* const kGrid = "#e6e6e6";
const char* const kOrange = "#f47230";
const std::vector<std::string> kBlue3 = {"#84b9f3", "#257de0", "#0f4a96"};

namespace {

const char* kFont = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif";

std::string f2(double v) {
  char b[32];
  std::snprintf(b, sizeof b, "%.2f", v);
  return b;
}

std::string dash_attr(const std::string& dash) {
  return dash.empty() ? "" : " stroke-dasharray=\"" + dash + "\"";
}

double pos(const Axis& a, double v) { return a.log ? std::log10(v) : v; }

}  // namespace

std::string esc(const std::string& s) {
  std::string o;
  for (char c : s) {
    if (c == '&') o += "&amp;";
    else if (c == '<') o += "&lt;";
    else if (c == '>') o += "&gt;";
    else if (c == '"') o += "&quot;";
    else o += c;
  }
  return o;
}

std::string pow10_label(int e) {
  return "10<tspan dy=\"-0.5em\" font-size=\"0.72em\">" + std::to_string(e) + "</tspan>";
}

std::string num_label(double v) {
  char b[32];
  if (v == std::floor(v) && std::fabs(v) < 1e7) std::snprintf(b, sizeof b, "%.0f", v);
  else std::snprintf(b, sizeof b, "%g", v);
  return b;
}

std::vector<double> nice_ticks(double lo, double hi, int target) {
  std::vector<double> t;
  if (!(hi > lo) || target < 1) return t;
  const double raw = (hi - lo) / target;
  const double mag = std::pow(10.0, std::floor(std::log10(raw)));
  // The step (1, 2 or 5 x 10^k) whose tick count comes closest to target.
  double step = mag, best = 1e300;
  for (double m : {1.0, 2.0, 5.0, 10.0}) {
    const double miss = std::fabs((hi - lo) / (m * mag) - target);
    if (miss < best) {
      best = miss;
      step = m * mag;
    }
  }
  for (double v = std::ceil(lo / step - 1e-9) * step; v <= hi + step * 1e-9; v += step)
    t.push_back(std::fabs(v) < step * 1e-9 ? 0.0 : v);
  return t;
}

Panel::Panel(int id, double x, double y, double w, double h, std::string title)
    : id_(id), x0_(x), y0_(y), w_(w), h_(h), title_(std::move(title)) {}

double Panel::px(double v) const {
  return left() + (pos(x, v) - pos(x, x.lo)) / (pos(x, x.hi) - pos(x, x.lo)) * (right() - left());
}
double Panel::py(double v) const {
  return bottom() - (pos(y, v) - pos(y, y.lo)) / (pos(y, y.hi) - pos(y, y.lo)) * (bottom() - top());
}

void Panel::line(const std::vector<double>& xs, const std::vector<double>& ys, const std::string& color,
                 double width, const std::string& dash, double marker_r) {
  std::string pts;
  for (size_t i = 0; i < xs.size() && i < ys.size(); ++i) pts += f2(px(xs[i])) + "," + f2(py(ys[i])) + " ";
  body_.push_back("<polyline fill=\"none\" stroke=\"" + color + "\" stroke-width=\"" + f2(width) +
                  "\" stroke-linejoin=\"round\" stroke-linecap=\"round\"" + dash_attr(dash) + " points=\"" +
                  pts + "\"/>");
  if (marker_r > 0)
    for (size_t i = 0; i < xs.size() && i < ys.size(); ++i) marker(xs[i], ys[i], color, marker_r);
}

void Panel::marker(double xv, double yv, const std::string& color, double r) {
  // A white ring keeps overlapping markers apart.
  body_.push_back("<circle cx=\"" + f2(px(xv)) + "\" cy=\"" + f2(py(yv)) + "\" r=\"" + f2(r) + "\" fill=\"" +
                  color + "\" stroke=\"#ffffff\" stroke-width=\"1.5\"/>");
}

void Panel::hline(double yv, const std::string& color, double width, const std::string& dash) {
  body_.push_back("<line x1=\"" + f2(left()) + "\" x2=\"" + f2(right()) + "\" y1=\"" + f2(py(yv)) + "\" y2=\"" +
                  f2(py(yv)) + "\" stroke=\"" + color + "\" stroke-width=\"" + f2(width) + "\"" +
                  dash_attr(dash) + "/>");
}

void Panel::rect(double xa, double xb, double ya, double yb, const std::string& color) {
  const double l = std::min(px(xa), px(xb)), t = std::min(py(ya), py(yb));
  body_.push_back("<rect x=\"" + f2(l) + "\" y=\"" + f2(t) + "\" width=\"" + f2(std::fabs(px(xb) - px(xa))) +
                  "\" height=\"" + f2(std::fabs(py(yb) - py(ya))) + "\" rx=\"3\" fill=\"" + color + "\"/>");
}

void Panel::text(double xv, double yv, const std::string& markup, double dx, double dy, const char* anchor,
                 const std::string& color, double size) {
  over_.push_back("<text x=\"" + f2(px(xv) + dx) + "\" y=\"" + f2(py(yv) + dy) + "\" text-anchor=\"" + anchor +
                  "\" fill=\"" + color + "\" font-size=\"" + f2(size) + "\">" + markup + "</text>");
}

void Panel::legend(const std::vector<LegendItem>& items, bool at_right, bool at_top) {
  const double row = 18, sw = 22;
  double wmax = 0;
  for (const auto& it : items) {
    // Rough text width: tags removed, about 6.6 px per character at 12 px.
    std::string plain;
    bool tag = false;
    for (char c : std::get<0>(it)) {
      if (c == '<') tag = true;
      else if (c == '>') tag = false;
      else if (!tag) plain += c;
    }
    wmax = std::max(wmax, 6.6 * static_cast<double>(plain.size()));
  }
  const double bw = sw + 8 + wmax, bh = row * static_cast<double>(items.size());
  const double bx = at_right ? right() - bw - 6 : left() + 10;
  const double by = at_top ? top() + 8 : bottom() - bh - 8;
  for (size_t i = 0; i < items.size(); ++i) {
    const double yy = by + row * (static_cast<double>(i) + 0.5);
    const auto& [label, color, dash] = items[i];
    over_.push_back("<line x1=\"" + f2(bx) + "\" x2=\"" + f2(bx + sw) + "\" y1=\"" + f2(yy) + "\" y2=\"" + f2(yy) +
                    "\" stroke=\"" + color + "\" stroke-width=\"2.5\" stroke-linecap=\"round\"" + dash_attr(dash) +
                    "/>");
    over_.push_back("<text x=\"" + f2(bx + sw + 8) + "\" y=\"" + f2(yy + 4) + "\" fill=\"" + kInk +
                    "\" font-size=\"12\">" + label + "</text>");
  }
}

std::string Panel::render() const {
  std::ostringstream o;
  const std::string clip = "clip" + std::to_string(id_);
  o << "<clipPath id=\"" << clip << "\"><rect x=\"" << f2(left() - 6) << "\" y=\"" << f2(top() - 6)
    << "\" width=\"" << f2(right() - left() + 12) << "\" height=\"" << f2(bottom() - top() + 12)
    << "\"/></clipPath>\n";
  // Grid and tick labels.
  for (size_t i = 0; i < x.ticks.size(); ++i) {
    const double xx = px(x.ticks[i]);
    o << "<line x1=\"" << f2(xx) << "\" x2=\"" << f2(xx) << "\" y1=\"" << f2(top()) << "\" y2=\"" << f2(bottom())
      << "\" stroke=\"" << kGrid << "\"/>\n";
    o << "<text x=\"" << f2(xx) << "\" y=\"" << f2(bottom() + 17) << "\" text-anchor=\"middle\" fill=\"" << kMuted
      << "\" font-size=\"11.5\">" << (i < x.labels.size() ? x.labels[i] : num_label(x.ticks[i])) << "</text>\n";
  }
  for (size_t i = 0; i < y.ticks.size(); ++i) {
    const double yy = py(y.ticks[i]);
    o << "<line x1=\"" << f2(left()) << "\" x2=\"" << f2(right()) << "\" y1=\"" << f2(yy) << "\" y2=\"" << f2(yy)
      << "\" stroke=\"" << kGrid << "\"/>\n";
    o << "<text x=\"" << f2(left() - 8) << "\" y=\"" << f2(yy + 4) << "\" text-anchor=\"end\" fill=\"" << kMuted
      << "\" font-size=\"11.5\">" << (i < y.labels.size() ? y.labels[i] : num_label(y.ticks[i])) << "</text>\n";
  }
  // Axes lines (left and bottom).
  o << "<path d=\"M" << f2(left()) << "," << f2(top()) << " V" << f2(bottom()) << " H" << f2(right())
    << "\" fill=\"none\" stroke=\"" << kMuted << "\" stroke-width=\"1\"/>\n";
  o << "<g clip-path=\"url(#" << clip << ")\">\n";
  for (const auto& b : body_) o << b << '\n';
  o << "</g>\n";
  for (const auto& t : over_) o << t << '\n';
  // Titles.
  o << "<text x=\"" << f2(left()) << "\" y=\"" << f2(y0_ + 20) << "\" fill=\"" << kInk
    << "\" font-size=\"14\" font-weight=\"600\">" << title_ << "</text>\n";
  o << "<text x=\"" << f2((left() + right()) / 2) << "\" y=\"" << f2(y0_ + h_ - 10)
    << "\" text-anchor=\"middle\" fill=\"" << kInk << "\" font-size=\"12\">" << x.title << "</text>\n";
  o << "<text transform=\"translate(" << f2(x0_ + 16) << "," << f2((top() + bottom()) / 2)
    << ") rotate(-90)\" text-anchor=\"middle\" fill=\"" << kInk << "\" font-size=\"12\">" << y.title
    << "</text>\n";
  return o.str();
}

Panel& Figure::add(double x, double y, double w, double h, const std::string& title) {
  panels_.emplace_back(static_cast<int>(panels_.size()), x, y, w, h, title);
  return panels_.back();
}

std::string Figure::str() const {
  std::ostringstream o;
  o << "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"" << f2(w_) << "\" height=\"" << f2(h_)
    << "\" viewBox=\"0 0 " << f2(w_) << " " << f2(h_) << "\" font-family=\"" << kFont << "\">\n";
  // A white card, so the figure stays readable on a dark page.
  o << "<rect x=\"0.5\" y=\"0.5\" width=\"" << f2(w_ - 1) << "\" height=\"" << f2(h_ - 1)
    << "\" rx=\"12\" fill=\"#ffffff\" stroke=\"#e3e3e3\"/>\n";
  for (const auto& p : panels_) o << p.render();
  o << "</svg>\n";
  return o.str();
}

void Figure::save(const std::string& path) const {
  std::ofstream f(path, std::ios::trunc);
  if (!f) {
    std::fprintf(stderr, "figures: cannot write %s\n", path.c_str());
    std::exit(1);
  }
  f << str();
  std::printf("wrote %s\n", path.c_str());
}

}  // namespace svg
