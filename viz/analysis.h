// analysis.h -- reading the result CSVs, and the scaling formulas of the
// course: speedup, efficiency, Amdahl's law and the Karp-Flatt metric.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace viz {

// A CSV file with a header row (no quoted fields: our files never need them).
struct Table {
  std::vector<std::string> header;
  std::vector<std::vector<std::string>> rows;

  int col(const std::string& name) const {
    for (size_t i = 0; i < header.size(); ++i)
      if (header[i] == name) return static_cast<int>(i);
    return -1;
  }
  bool has(const std::string& name) const { return col(name) >= 0; }
  std::string get(size_t r, const std::string& name) const {
    const int c = col(name);
    return c >= 0 && static_cast<size_t>(c) < rows[r].size() ? rows[r][c] : std::string();
  }
  double num(size_t r, const std::string& name) const { return std::atof(get(r, name).c_str()); }
};

inline std::vector<std::string> split_csv_line(const std::string& line) {
  std::vector<std::string> out;
  std::stringstream ss(line);
  std::string item;
  while (std::getline(ss, item, ',')) out.push_back(item);
  if (!line.empty() && line.back() == ',') out.emplace_back();
  return out;
}

// False if the file does not exist or is empty.
inline bool read_table(const std::string& path, Table& t) {
  std::ifstream f(path);
  if (!f) return false;
  std::string line;
  if (!std::getline(f, line)) return false;
  t.header = split_csv_line(line);
  t.rows.clear();
  while (std::getline(f, line))
    if (!line.empty()) t.rows.push_back(split_csv_line(line));
  return true;
}

inline double mean(const std::vector<double>& v) {
  if (v.empty()) return NAN;
  double s = 0;
  for (double x : v) s += x;
  return s / static_cast<double>(v.size());
}

inline double median(std::vector<double> v) {
  if (v.empty()) return NAN;
  std::sort(v.begin(), v.end());
  const size_t m = v.size() / 2;
  return v.size() % 2 ? v[m] : 0.5 * (v[m - 1] + v[m]);
}

// [CSCI596: parallel computing lectures, strong scaling]
// Amdahl's law: with a serial fraction f, P processors give S(P) = 1 / (f + (1-f)/P).
inline double amdahl_speedup(double f, double p) { return 1.0 / (f + (1.0 - f) / p); }

// Karp-Flatt metric: the serial fraction implied by one measured speedup S at
// P > 1 processors, e = (1/S - 1/P) / (1 - 1/P). If Amdahl's law holds exactly,
// e equals f at every P; a value that grows with P points to overhead (such as
// communication) that grows with P.
inline double karp_flatt(double s, double p) { return (1.0 / s - 1.0 / p) / (1.0 - 1.0 / p); }

// Least-squares f for Amdahl's law over the points with P > 1. Rewritten as
// 1/S - 1/P = f (1 - 1/P), it is a line through the origin: f = sum(xy)/sum(xx)
// with x = 1 - 1/P, y = 1/S - 1/P. Clamped to [0, 1].
inline double fit_serial_fraction(const std::vector<double>& p, const std::vector<double>& s) {
  double sxy = 0, sxx = 0;
  for (size_t i = 0; i < p.size() && i < s.size(); ++i) {
    if (p[i] <= 1 || s[i] <= 0) continue;
    const double x = 1.0 - 1.0 / p[i], y = 1.0 / s[i] - 1.0 / p[i];
    sxy += x * y;
    sxx += x * x;
  }
  if (sxx <= 0) return NAN;
  return std::min(1.0, std::max(0.0, sxy / sxx));
}

}  // namespace viz
