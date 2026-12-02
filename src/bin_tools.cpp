// bin_tools.cpp -- convert, crop and summarize vector files (bin/bintool).
#include "bin_tools.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace vs {
namespace {

constexpr int64_t kBlockRows = int64_t{1} << 16;  // rows per read/write, bounds memory
constexpr int64_t kInfoRows = 100000;             // rows summarized by bin_info

[[noreturn]] void fail(const std::string& msg) { throw std::runtime_error(msg); }

bool has_ext(const std::string& path, const char* ext) {
  return std::filesystem::path(path).extension() == ext;
}

std::string rows_text(int64_t a, int64_t b) {
  return "[" + std::to_string(a) + ", " + std::to_string(b) + ")";
}

// Writes an fbin/ibin file as dst.tmp and renames it in commit(); if commit()
// is never reached (an error was thrown), the destructor removes dst.tmp.
class TmpWriter {
 public:
  TmpWriter(const std::string& dst, int64_t n, int d) : dst_(dst), tmp_(dst + ".tmp") {
    if (n < 0 || n > std::numeric_limits<uint32_t>::max())
      fail(dst + ": " + std::to_string(n) + " rows do not fit the uint32 header");
    f_ = std::fopen(tmp_.c_str(), "wb");
    if (!f_) fail("cannot create " + tmp_);
    const uint32_t header[2] = {static_cast<uint32_t>(n), static_cast<uint32_t>(d)};
    write(header, sizeof header);
  }
  TmpWriter(const TmpWriter&) = delete;
  TmpWriter& operator=(const TmpWriter&) = delete;
  ~TmpWriter() {
    if (f_) std::fclose(f_);
    if (!committed_) std::remove(tmp_.c_str());
  }
  void write(const void* p, size_t bytes) {
    if (std::fwrite(p, 1, bytes, f_) != bytes) fail("cannot write " + tmp_);
  }
  void commit() {
    const int closed = std::fclose(f_);
    f_ = nullptr;
    if (closed != 0) fail("cannot write " + tmp_);
    if (std::rename(tmp_.c_str(), dst_.c_str()) != 0) fail("cannot rename " + tmp_ + " to " + dst_);
    committed_ = true;
  }

 private:
  std::string dst_, tmp_;
  FILE* f_ = nullptr;
  bool committed_ = false;
};

template <typename T>
BinHeader convert_rows(const std::string& src, const std::string& dst, int d, int64_t n_out) {
  TmpWriter out(dst, n_out, d);
  for (int64_t r0 = 0; r0 < n_out; r0 += kBlockRows) {
    const int64_t count = std::min(kBlockRows, n_out - r0);
    HostMatrix<T> block;
    if constexpr (std::is_same_v<T, float>) {
      block = read_fvecs(src, r0, count);  // checks each row's dimension
      const auto bad = std::count_if(block.data.begin(), block.data.end(),
                                     [](float v) { return !std::isfinite(v); });
      if (bad > 0)
        fail(src + ": " + std::to_string(bad) + " NaN/inf values in rows " +
             rows_text(r0, r0 + count) + " (distances would be unordered)");
    } else {
      block = read_ivecs(src, r0, count);
    }
    out.write(block.data.data(), block.data.size() * sizeof(T));
  }
  out.commit();
  return {n_out, d};
}

}  // namespace

BinHeader convert_vecs(const std::string& src, const std::string& dst, const ConvertLimits& lim) {
  const bool floats = has_ext(src, ".fvecs");
  if (!floats && !has_ext(src, ".ivecs")) fail(src + ": expected a .fvecs or .ivecs file");
  const char* out_ext = floats ? ".fbin" : ".ibin";
  if (!has_ext(dst, out_ext)) fail(dst + ": expected a " + out_ext + " file for " + src);
  const BinHeader in = read_vecs_header(src);
  if (in.n == 0) fail(src + ": empty file");
  if (lim.expect_n >= 0 && in.n != lim.expect_n)
    fail(src + ": " + std::to_string(in.n) + " rows, expected " + std::to_string(lim.expect_n));
  if (lim.expect_d >= 0 && in.d != lim.expect_d)
    fail(src + ": dimension " + std::to_string(in.d) + ", expected " + std::to_string(lim.expect_d));
  const int64_t n_out = lim.max_rows >= 0 ? std::min(in.n, lim.max_rows) : in.n;
  return floats ? convert_rows<float>(src, dst, in.d, n_out)
                : convert_rows<int32_t>(src, dst, in.d, n_out);
}

BinHeader crop_bin(const std::string& src, const std::string& dst, int64_t offset, int64_t count) {
  const bool floats = has_ext(src, ".fbin");
  if (!floats && !has_ext(src, ".ibin")) fail(src + ": expected a .fbin or .ibin file");
  if (!has_ext(dst, floats ? ".fbin" : ".ibin")) fail(dst + ": must have the same type as " + src);
  std::error_code ec;
  if (std::filesystem::absolute(src) == std::filesystem::absolute(dst) ||
      std::filesystem::equivalent(src, dst, ec))
    fail("crop: source and destination are the same file");
  const BinHeader h = read_bin_header(src);  // checks the size against the header
  if (offset < 0 || count < 0 || offset + count > h.n)
    fail(src + ": rows " + rows_text(offset, offset + count) + " are outside " + rows_text(0, h.n));
  TmpWriter out(dst, count, h.d);
  std::vector<uint32_t> buf;  // raw 4-byte values: the same code for floats and ids
  for (int64_t r = 0; r < count; r += kBlockRows) {
    const int64_t rows = std::min(kBlockRows, count - r);
    buf.resize(static_cast<size_t>(rows) * h.d);
    if (read_bin_rows(src, offset + r, rows, buf.data()) != rows) fail(src + ": short read");
    out.write(buf.data(), buf.size() * 4);
  }
  out.commit();
  return {count, h.d};
}

std::string bin_info(const std::string& path, int rows) {
  const bool floats = has_ext(path, ".fbin");
  if (!floats && !has_ext(path, ".ibin")) fail(path + ": expected a .fbin or .ibin file");
  const BinHeader h = read_bin_header(path);  // throws if the size does not match
  char line[512];
  std::string out;
  std::snprintf(line, sizeof line, "%s: n=%lld d=%d %s, %lld B (size matches the header)\n",
                path.c_str(), static_cast<long long>(h.n), h.d, floats ? "float32" : "int32",
                static_cast<long long>(8 + h.n * h.d * 4));
  out += line;
  if (h.n == 0) return out;

  const int64_t m = std::min(h.n, kInfoRows);
  const int shown_d = std::min(h.d, 8);
  if (floats) {
    const HostMatrix<float> x = read_fbin(path, 0, m);
    for (int64_t i = 0; i < std::min<int64_t>(rows, m); ++i) {
      out += "  row " + std::to_string(i) + ":";
      for (int t = 0; t < shown_d; ++t) {
        std::snprintf(line, sizeof line, " %.4g", x.row(i)[t]);
        out += line;
      }
      out += h.d > 8 ? " ...\n" : "\n";
    }
    double lo = INFINITY, hi = -INFINITY, sum = 0, sum2 = 0;
    int64_t nonfinite = 0;
    for (int64_t i = 0; i < m; ++i) {
      double s = 0;
      for (int t = 0; t < h.d; ++t) {
        const double v = x.row(i)[t];
        if (!std::isfinite(v)) {
          ++nonfinite;
          continue;
        }
        lo = std::min(lo, v);
        hi = std::max(hi, v);
        s += v * v;
      }
      sum += std::sqrt(s);
      sum2 += s;
    }
    const double mean = sum / m, var = std::max(0.0, sum2 / m - mean * mean);
    std::snprintf(line, sizeof line,
                  "  first %lld rows: min=%.4g max=%.4g mean L2 norm=%.4g (std %.3g) NaN/inf=%lld\n",
                  static_cast<long long>(m), lo, hi, mean, std::sqrt(var),
                  static_cast<long long>(nonfinite));
    out += line;
  } else {
    const HostMatrix<int32_t> x = read_ibin(path, 0, m);
    for (int64_t i = 0; i < std::min<int64_t>(rows, m); ++i) {
      out += "  row " + std::to_string(i) + ":";
      for (int t = 0; t < shown_d; ++t) out += " " + std::to_string(x.row(i)[t]);
      out += h.d > 8 ? " ...\n" : "\n";
    }
    const auto [lo, hi] = std::minmax_element(x.data.begin(), x.data.end());
    std::snprintf(line, sizeof line, "  first %lld rows: min id=%d max id=%d\n",
                  static_cast<long long>(m), *lo, *hi);
    out += line;
  }
  return out;
}

}  // namespace vs
