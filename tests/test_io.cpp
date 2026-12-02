// test_io.cpp -- file formats, shard reads, shard_range, and the data tool
// (bin/bintool: convert, crop, info).
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "common.h"
#include "bin_tools.h"
#include "io.h"
#include "test_util.h"

using namespace vs;
using namespace vs_test;
namespace fs = std::filesystem;

namespace {

struct TempDir {
  fs::path path;
  TempDir() {
    path = fs::temp_directory_path() / ("vs_test_io_" + std::to_string(::getpid()));
    fs::create_directories(path);
  }
  ~TempDir() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
  std::string file(const char* name) const { return (path / name).string(); }
};

template <typename F>
bool throws(F&& f) {
  try {
    f();
  } catch (const std::runtime_error&) {
    return true;
  }
  return false;
}

// fvecs/ivecs writer for the tests (the engine never writes these).
// bad_row >= 0 writes a wrong dimension in that row.
template <typename T>
void write_vecs(const std::string& path, const std::vector<T>& x, int64_t n, int d,
                int64_t bad_row = -1) {
  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) throw std::runtime_error("cannot create " + path);
  for (int64_t i = 0; i < n; ++i) {
    const int32_t dim = (i == bad_row) ? d + 1 : d;
    std::fwrite(&dim, 4, 1, f);
    std::fwrite(x.data() + i * d, 4, d, f);
  }
  std::fclose(f);
}

std::vector<float> random_floats(size_t n, uint64_t seed) {
  std::vector<float> x(n);
  fill_uniform(x.data(), n, seed);
  return x;
}

}  // namespace

static void test_shard_range(Reporter& R) {
  // n = 10 over 3 shards: 3, 3 and the remainder 4 on the last shard.
  const RowRange a = shard_range(10, 3, 0), b = shard_range(10, 3, 1), c = shard_range(10, 3, 2);
  EXPECT(R, a.begin == 0 && a.count == 3 && b.begin == 3 && b.count == 3 && c.begin == 6 &&
                c.count == 4,
         "shard_range(10,3): got (%lld,%lld) (%lld,%lld) (%lld,%lld)", (long long)a.begin,
         (long long)a.count, (long long)b.begin, (long long)b.count, (long long)c.begin,
         (long long)c.count);
  // n < nshards: all but the last shard are empty.
  const RowRange e = shard_range(2, 4, 1), l = shard_range(2, 4, 3);
  EXPECT(R, e.count == 0 && l.begin == 0 && l.count == 2, "shard_range(2,4) wrong");
  // Shards tile [0, n) exactly, in order, for many (n, nshards).
  for (int64_t n : {0LL, 1LL, 7LL, 100LL, 1000003LL}) {
    for (int s = 1; s <= 9; ++s) {
      int64_t next = 0;
      for (int i = 0; i < s; ++i) {
        const RowRange r = shard_range(n, s, i);
        EXPECT(R, r.begin == next && r.count >= 0, "shard_range(%lld,%d,%d) leaves a gap",
               (long long)n, s, i);
        next = r.begin + r.count;
      }
      EXPECT(R, next == n, "shard_range(%lld,%d) does not cover n", (long long)n, s);
    }
  }
}

static void test_bin_roundtrip(Reporter& R, const TempDir& tmp) {
  const int64_t n = 1000;
  const int d = 7;
  const std::vector<float> x = random_floats(n * d, 1);
  const std::string path = tmp.file("x.fbin");
  write_fbin(path, x.data(), n, d);

  const BinHeader h = read_bin_header(path);
  EXPECT(R, h.n == n && h.d == d, "header: got n=%lld d=%d", (long long)h.n, h.d);
  const HostMatrix<float> all = read_fbin(path);
  EXPECT(R, all.n == n && all.d == d && all.data == x, "full fbin read differs");

  const HostMatrix<float> part = read_fbin(path, 100, 50);
  EXPECT(R, part.n == 50 && std::equal(part.data.begin(), part.data.end(), x.begin() + 100 * d),
         "partial fbin read [100,150) differs");
  const HostMatrix<float> tail = read_fbin(path, 990);
  EXPECT(R, tail.n == 10 && std::equal(tail.data.begin(), tail.data.end(), x.begin() + 990 * d),
         "tail read (count=-1) differs");

  // [CSCI596: offset decomposition] Each shard read at its own offset; the
  // shards put back together are the whole file.
  for (int nshards = 1; nshards <= 7; ++nshards) {
    std::vector<float> joined;
    for (int s = 0; s < nshards; ++s) {
      const RowRange r = shard_range(n, nshards, s);
      std::vector<float> buf(r.count * d);
      const int64_t got = read_bin_rows(path, r.begin, r.count, buf.data());
      EXPECT(R, got == r.count, "shard %d/%d read %lld rows", s, nshards, (long long)got);
      joined.insert(joined.end(), buf.begin(), buf.end());
    }
    EXPECT(R, joined == x, "%d shards joined differ from the file", nshards);
  }

  // ibin with negative values.
  std::vector<int32_t> ids(30 * 4);
  for (size_t i = 0; i < ids.size(); ++i) ids[i] = static_cast<int32_t>(i * 7919) - 400;
  const std::string ipath = tmp.file("ids.ibin");
  write_ibin(ipath, ids.data(), 30, 4);
  const HostMatrix<int32_t> iall = read_ibin(ipath);
  EXPECT(R, iall.n == 30 && iall.d == 4 && iall.data == ids, "ibin round trip differs");

  // Empty matrix (n = 0) is valid.
  const std::string epath = tmp.file("empty.fbin");
  write_fbin(epath, x.data(), 0, d);
  const HostMatrix<float> empty = read_fbin(epath);
  EXPECT(R, empty.n == 0 && empty.d == d, "empty fbin: n=%lld", (long long)empty.n);
}

static void test_bin_errors(Reporter& R, const TempDir& tmp) {
  const int64_t n = 100;
  const int d = 5;
  const std::vector<float> x = random_floats(n * d, 2);
  const std::string path = tmp.file("e.fbin");
  write_fbin(path, x.data(), n, d);

  EXPECT(R, throws([&] { read_fbin(path, 101); }), "offset > n must throw");
  EXPECT(R, throws([&] { read_fbin(path, 90, 11); }), "offset+count > n must throw");
  EXPECT(R, throws([&] { read_fbin(path, -1); }), "negative offset must throw");
  EXPECT(R, !throws([&] { read_fbin(path, 100, 0); }), "empty read at offset n must work");
  EXPECT(R, throws([&] { read_fbin(tmp.file("missing.fbin")); }), "missing file must throw");

  // Truncated file: header says 100 rows, the data stops early.
  const std::string trunc = tmp.file("trunc.fbin");
  fs::copy_file(path, trunc);
  fs::resize_file(trunc, 8 + 60 * d * 4);
  EXPECT(R, throws([&] { read_bin_header(trunc); }), "truncated fbin must throw");

  // A file whose header was not rewritten after cropping has too much data.
  const std::string extra = tmp.file("extra.fbin");
  fs::copy_file(path, extra);
  fs::resize_file(extra, 8 + n * d * 4 + 4);
  EXPECT(R, throws([&] { read_bin_header(extra); }), "oversized fbin must throw");

  // Bad headers: d = 0, and a garbage header whose n*d*4 would overflow int64.
  auto write_header_only = [&](const char* name, uint32_t hn, uint32_t hd) {
    const std::string p = tmp.file(name);
    FILE* f = std::fopen(p.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot create " + p);
    const uint32_t hdr[2] = {hn, hd};
    std::fwrite(hdr, 4, 2, f);
    std::fclose(f);
    return p;
  };
  const std::string zero = write_header_only("zero.fbin", 0, 0);
  EXPECT(R, throws([&] { read_bin_header(zero); }), "d = 0 must throw");
  const std::string huge = write_header_only("huge.fbin", 0xFFFFFFFFu, 0x7FFFFFFFu);
  EXPECT(R, throws([&] { read_bin_header(huge); }), "garbage header (n*d*4 > 2^63) must throw");
}

// More rows than one 64K-row read block, so the block loops run more than
// once (otherwise that path would first run on SIFT1M).
static void test_multi_block(Reporter& R, const TempDir& tmp) {
  const int64_t n = 70000;
  const int d = 1;
  std::vector<float> x(n);
  for (int64_t i = 0; i < n; ++i) x[i] = static_cast<float>(i);
  const std::string fpath = tmp.file("long.fvecs");
  write_vecs(fpath, x, n, d);
  EXPECT(R, read_fvecs(fpath).data == x, "multi-block fvecs read differs");
  // Blocks count from the read offset: 8000 rows = one block, 69990 rows = two.
  const HostMatrix<float> mid = read_fvecs(fpath, 60000, 8000);
  const HostMatrix<float> span = read_fvecs(fpath, 10, n - 10);
  EXPECT(R, std::equal(mid.data.begin(), mid.data.end(), x.begin() + 60000) &&
                std::equal(span.data.begin(), span.data.end(), x.begin() + 10),
         "multi-block partial fvecs reads differ");
  const std::string bpath = tmp.file("long.fbin");
  write_fbin(bpath, x.data(), n, d);
  const HostMatrix<float> b = read_fbin(bpath, 65530, 100);
  EXPECT(R, b.n == 100 && b.data[0] == 65530.0f && b.data[99] == 65629.0f,
         "fbin read across row 65536 differs");
}

// A sparse file larger than 4 GB checks the 64-bit seek path that DEEP
// shards rely on, without writing gigabytes.
static void test_large_offset(Reporter& R, const TempDir& tmp) {
  const int64_t n = 700000000;  // 700M rows x 4 dims x 4 B = 11.2 GB (sparse)
  const int d = 4;
  const std::string path = tmp.file("sparse.fbin");
  const int64_t row = n - 3;  // byte offset ~11.2e9, past 2^31 and 2^32
  const float marker[d] = {1.5f, -2.5f, 3.25f, 42.0f};
  try {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot create " + path);
    const uint32_t hdr[2] = {static_cast<uint32_t>(n), static_cast<uint32_t>(d)};
    std::fwrite(hdr, 4, 2, f);
    std::fclose(f);
    fs::resize_file(path, 8 + n * d * 4);
    f = std::fopen(path.c_str(), "r+b");
    if (!f) throw std::runtime_error("cannot reopen " + path);
    const bool ok = ::fseeko(f, static_cast<off_t>(8 + row * d * 4), SEEK_SET) == 0 &&
                    std::fwrite(marker, 4, d, f) == static_cast<size_t>(d);
    if (std::fclose(f) != 0 || !ok) throw std::runtime_error("cannot write the marker row");
  } catch (const std::exception& e) {
    std::printf("  SKIP large-offset test (cannot create sparse file: %s)\n", e.what());
    std::error_code ec;
    fs::remove(path, ec);
    return;
  }
  float got[2 * d] = {};
  const int64_t rows = read_bin_rows(path, row, 2, got);
  EXPECT(R, rows == 2 && std::memcmp(got, marker, sizeof marker) == 0 && got[d] == 0.0f,
         "read at byte offset %lld returned wrong data", (long long)(8 + row * d * 4));
  fs::remove(path);
}

static void test_vecs(Reporter& R, const TempDir& tmp) {
  const int64_t n = 500;
  const int d = 13;
  const std::vector<float> x = random_floats(n * d, 3);
  const std::string fpath = tmp.file("x.fvecs");
  write_vecs(fpath, x, n, d);

  const BinHeader h = read_vecs_header(fpath);
  EXPECT(R, h.n == n && h.d == d, "fvecs header: n=%lld d=%d", (long long)h.n, h.d);
  EXPECT(R, read_fvecs(fpath).data == x, "full fvecs read differs");
  const HostMatrix<float> part = read_fvecs(fpath, 123, 77);
  EXPECT(R, part.n == 77 && std::equal(part.data.begin(), part.data.end(), x.begin() + 123 * d),
         "partial fvecs read differs");

  std::vector<int32_t> gt(n * 3);
  for (size_t i = 0; i < gt.size(); ++i) gt[i] = static_cast<int32_t>(i % 997);
  const std::string ipath = tmp.file("gt.ivecs");
  write_vecs(ipath, gt, n, 3);
  EXPECT(R, read_ivecs(ipath).data == gt, "ivecs read differs");

  const std::string bad = tmp.file("bad.fvecs");
  write_vecs(bad, x, n, d, /*bad_row=*/250);
  EXPECT(R, throws([&] { read_fvecs(bad); }), "row with wrong dimension must throw");
  EXPECT(R, !throws([&] { read_fvecs(bad, 0, 250); }),
         "rows before the bad row must still read (header check alone is not enough)");

  const std::string ragged = tmp.file("ragged.fvecs");
  fs::copy_file(fpath, ragged);
  fs::resize_file(ragged, fs::file_size(fpath) - 4);
  EXPECT(R, throws([&] { read_vecs_header(ragged); }), "size not a multiple of 4(d+1) must throw");
}

// bin/bintool's operations: convert, crop and info, including multi-block
// files and the inputs they must reject without leaving a file behind.
static void test_bin_tools(Reporter& R, const TempDir& tmp) {
  const int64_t n = 1000;
  const int d = 16;
  const std::vector<float> x = random_floats(static_cast<size_t>(n) * d, 7);
  const std::string xv = tmp.file("x.fvecs"), xb = tmp.file("x.fbin");
  write_vecs(xv, x, n, d);
  ConvertLimits lim;
  lim.expect_n = n;
  lim.expect_d = d;
  const BinHeader h = convert_vecs(xv, xb, lim);
  const HostMatrix<float> full = read_fbin(xb);
  EXPECT(R, h.n == n && h.d == d && full.data == x, "convert fvecs -> fbin differs");

  std::vector<int32_t> g(50 * 7);
  for (size_t i = 0; i < g.size(); ++i) g[i] = static_cast<int32_t>((i * 7919) % 1000);
  const std::string gv = tmp.file("g.ivecs"), gb = tmp.file("g.ibin");
  write_vecs(gv, g, 50, 7);
  convert_vecs(gv, gb);
  EXPECT(R, read_ibin(gb).data == g, "convert ivecs -> ibin differs");

  ConvertLimits first;
  first.max_rows = 300;
  convert_vecs(xv, tmp.file("x300.fbin"), first);
  EXPECT(R, read_fbin(tmp.file("x300.fbin")).data == read_fbin(xb, 0, 300).data, "--max-rows 300");

  crop_bin(xb, tmp.file("crop.fbin"), 0, 300);
  EXPECT(R, read_fbin(tmp.file("crop.fbin")).data == read_fbin(xb, 0, 300).data, "crop of the first rows");
  crop_bin(xb, tmp.file("mid.fbin"), 900, 100);
  EXPECT(R, read_fbin(tmp.file("mid.fbin")).data == read_fbin(xb, 900, 100).data, "crop at offset 900");
  crop_bin(gb, tmp.file("g_crop.ibin"), 10, 5);
  EXPECT(R, read_ibin(tmp.file("g_crop.ibin")).data == read_ibin(gb, 10, 5).data, "crop of an ibin file");

  // More rows than one 64K-row block, so the block loops run twice.
  const int64_t nl = 70000;
  const std::vector<float> lx = random_floats(static_cast<size_t>(nl) * 2, 8);
  write_vecs(tmp.file("long.fvecs"), lx, nl, 2);
  convert_vecs(tmp.file("long.fvecs"), tmp.file("long.fbin"));
  EXPECT(R, read_fbin(tmp.file("long.fbin")).data == lx, "convert across blocks");
  crop_bin(tmp.file("long.fbin"), tmp.file("long_crop.fbin"), 1000, 66000);
  EXPECT(R, read_fbin(tmp.file("long_crop.fbin")).data == read_fbin(tmp.file("long.fbin"), 1000, 66000).data,
         "crop across blocks");

  const std::string info = bin_info(xb, 1);
  EXPECT(R, info.find("n=1000 d=16") != std::string::npos && info.find("NaN/inf=0") != std::string::npos,
         "bin_info: %s", info.c_str());
  EXPECT(R, bin_info(gb).find("min id=") != std::string::npos, "bin_info on ibin");

  // Rejected inputs: an error, and neither the output nor its .tmp is left.
  auto rejected = [&](const char* what, const std::string& out, auto&& f) {
    EXPECT(R, throws(f), "%s must be rejected", what);
    EXPECT(R, !fs::exists(out) && !fs::exists(out + ".tmp"), "%s left a file behind", what);
  };
  write_vecs(tmp.file("bad.fvecs"), x, n, d, /*bad_row=*/500);
  rejected("a row with the wrong dimension", tmp.file("bad.fbin"),
           [&] { convert_vecs(tmp.file("bad.fvecs"), tmp.file("bad.fbin")); });
  std::vector<float> xn = x;
  xn[3 * d + 4] = NAN;
  write_vecs(tmp.file("nan.fvecs"), xn, n, d);
  rejected("NaN", tmp.file("nan.fbin"), [&] { convert_vecs(tmp.file("nan.fvecs"), tmp.file("nan.fbin")); });
  ConvertLimits wrong_n;
  wrong_n.expect_n = 999;
  rejected("--expect-n 999", tmp.file("y.fbin"), [&] { convert_vecs(xv, tmp.file("y.fbin"), wrong_n); });
  rejected("fvecs -> ibin", tmp.file("y.ibin"), [&] { convert_vecs(xv, tmp.file("y.ibin")); });
  rejected("a crop past the end", tmp.file("z.fbin"), [&] { crop_bin(xb, tmp.file("z.fbin"), 0, 1001); });
  EXPECT(R, throws([&] { crop_bin(xb, xb, 0, 10); }), "crop onto its own source must be rejected");
  EXPECT(R, read_fbin(xb).data == x, "the source changed after a rejected crop");
}

int main() {
  Reporter R("test_io");
  TempDir tmp;
  try {
    test_shard_range(R);
    test_bin_roundtrip(R, tmp);
    test_bin_errors(R, tmp);
    test_large_offset(R, tmp);
    test_vecs(R, tmp);
    test_multi_block(R, tmp);
    test_bin_tools(R, tmp);
  } catch (const std::exception& e) {
    EXPECT(R, false, "unexpected exception: %s", e.what());
  }
  return R.finish();
}
