// io.cpp -- fbin/ibin and fvecs/ivecs readers and writers. See io.h.
#include "io.h"

#include <sys/stat.h>
#include <sys/types.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>

namespace vs {
namespace {

// DEEP shards are tens of GB, so byte offsets need 64 bits.
static_assert(sizeof(off_t) == 8, "need 64-bit file offsets (off_t)");

struct FileCloser {
  void operator()(FILE* f) const {
    if (f) std::fclose(f);
  }
};
using FilePtr = std::unique_ptr<FILE, FileCloser>;

[[noreturn]] void io_error(const std::string& path, const std::string& what) {
  throw std::runtime_error("io: " + path + ": " + what);
}

FilePtr open_or_throw(const std::string& path, const char* mode) {
  FILE* f = std::fopen(path.c_str(), mode);
  if (!f) io_error(path, std::string("cannot open (") + std::strerror(errno) + ")");
  return FilePtr(f);
}

int64_t file_size(const std::string& path) {
  struct stat st;
  if (::stat(path.c_str(), &st) != 0)
    io_error(path, std::string("cannot stat (") + std::strerror(errno) + ")");
  return static_cast<int64_t>(st.st_size);
}

void seek_or_throw(FILE* f, int64_t byte_pos, const std::string& path) {
  if (::fseeko(f, static_cast<off_t>(byte_pos), SEEK_SET) != 0)
    io_error(path, "cannot seek to byte " + std::to_string(byte_pos));
}

// fread in pieces of at most 1 GiB; any short read is an error.
void read_exact(FILE* f, void* dst, int64_t bytes, const std::string& path) {
  char* p = static_cast<char*>(dst);
  while (bytes > 0) {
    const size_t want = static_cast<size_t>(std::min<int64_t>(bytes, int64_t(1) << 30));
    const size_t got = std::fread(p, 1, want, f);
    if (got != want) io_error(path, std::feof(f) ? "unexpected end of file" : "read error");
    p += got;
    bytes -= static_cast<int64_t>(got);
  }
}

void write_exact(FILE* f, const void* src, int64_t bytes, const std::string& path) {
  const char* p = static_cast<const char*>(src);
  while (bytes > 0) {
    const size_t want = static_cast<size_t>(std::min<int64_t>(bytes, int64_t(1) << 30));
    if (std::fwrite(p, 1, want, f) != want) io_error(path, "write error");
    p += want;
    bytes -= static_cast<int64_t>(want);
  }
}

// Resolves a (offset, count) request against n rows; count < 0 = to the end.
int64_t resolve_rows(const std::string& path, int64_t n, int64_t offset, int64_t count) {
  if (offset < 0 || offset > n)
    io_error(path, "row offset " + std::to_string(offset) + " outside [0, n=" +
                       std::to_string(n) + "]");
  if (count < 0) return n - offset;
  if (count > n - offset)
    io_error(path, "rows [" + std::to_string(offset) + ", " + std::to_string(offset + count) +
                       ") go past n=" + std::to_string(n));
  return count;
}

void write_bin(const std::string& path, const void* data, int64_t n, int d) {
  if (n < 0 || n > std::numeric_limits<uint32_t>::max() || d <= 0)
    io_error(path, "cannot write header n=" + std::to_string(n) + ", d=" + std::to_string(d));
  FilePtr f = open_or_throw(path, "wb");
  const uint32_t hdr[2] = {static_cast<uint32_t>(n), static_cast<uint32_t>(d)};
  write_exact(f.get(), hdr, sizeof hdr, path);
  write_exact(f.get(), data, n * d * 4, path);
  // fclose flushes buffered data, so a full disk shows up here.
  if (std::fclose(f.release()) != 0) io_error(path, "error closing file after write");
}

template <typename T>
HostMatrix<T> read_bin(const std::string& path, int64_t offset, int64_t count) {
  static_assert(sizeof(T) == 4, "fbin/ibin hold 4-byte values");
  const BinHeader h = read_bin_header(path);
  HostMatrix<T> m;
  m.d = h.d;
  m.n = resolve_rows(path, h.n, offset, count);
  m.data.resize(static_cast<size_t>(m.n) * m.d);
  read_bin_rows(path, offset, m.n, m.data.data());
  return m;
}

template <typename T>
HostMatrix<T> read_vecs(const std::string& path, int64_t offset, int64_t count) {
  static_assert(sizeof(T) == 4, "fvecs/ivecs hold 4-byte values");
  const BinHeader h = read_vecs_header(path);
  const int64_t row_bytes = 4 * (static_cast<int64_t>(h.d) + 1);
  HostMatrix<T> m;
  m.d = h.d;
  m.n = resolve_rows(path, h.n, offset, count);
  m.data.resize(static_cast<size_t>(m.n) * m.d);
  if (m.n == 0) return m;

  FilePtr f = open_or_throw(path, "rb");
  seek_or_throw(f.get(), offset * row_bytes, path);  // [CSCI596: offset decomposition]
  // Read blocks of rows, check each row's leading dimension, strip it.
  const int64_t block_rows = 1 << 16;
  std::vector<int32_t> buf(static_cast<size_t>(std::min(block_rows, m.n)) * (h.d + 1));
  for (int64_t r0 = 0; r0 < m.n; r0 += block_rows) {
    const int64_t rows = std::min(block_rows, m.n - r0);
    read_exact(f.get(), buf.data(), rows * row_bytes, path);
    for (int64_t r = 0; r < rows; ++r) {
      const int32_t* src = buf.data() + r * (h.d + 1);
      if (src[0] != h.d)
        io_error(path, "row " + std::to_string(offset + r0 + r) + " has dimension " +
                           std::to_string(src[0]) + ", expected " + std::to_string(h.d));
      std::memcpy(m.row(r0 + r), src + 1, static_cast<size_t>(h.d) * 4);
    }
  }
  return m;
}

}  // namespace

// ---------------------------------------------------------------------------
// fbin / ibin
// ---------------------------------------------------------------------------
BinHeader read_bin_header(const std::string& path) {
  FilePtr f = open_or_throw(path, "rb");
  uint32_t hdr[2];
  read_exact(f.get(), hdr, sizeof hdr, path);
  if (hdr[1] == 0 || hdr[1] > static_cast<uint32_t>(std::numeric_limits<int>::max()))
    io_error(path, "bad dimension " + std::to_string(hdr[1]) + " in header");
  BinHeader h;
  h.n = hdr[0];
  h.d = static_cast<int>(hdr[1]);
  // n < 2^32 and d < 2^31, so n*d fits in int64 but n*d*4 may not (garbage
  // header): compare value counts instead of byte counts.
  const int64_t values = h.n * h.d;
  const int64_t actual = file_size(path);
  if (actual < 8 || (actual - 8) % 4 != 0 || (actual - 8) / 4 != values)
    io_error(path, "file size " + std::to_string(actual) + " B does not match header n=" +
                       std::to_string(h.n) + ", d=" + std::to_string(h.d) +
                       " (expected 8 + 4*n*d B; not fbin/ibin, truncated, or header n not "
                       "rewritten after cropping?)");
  return h;
}

int64_t read_bin_rows(const std::string& path, int64_t offset, int64_t count, void* dst) {
  const BinHeader h = read_bin_header(path);
  const int64_t rows = resolve_rows(path, h.n, offset, count);
  if (rows == 0) return 0;
  FilePtr f = open_or_throw(path, "rb");
  // [CSCI596: offset decomposition, hypi.cu/pi3.cu] Each rank/thread seeks
  // straight to its own shard and never touches the rest of the file.
  seek_or_throw(f.get(), 8 + offset * h.d * 4, path);
  read_exact(f.get(), dst, rows * h.d * 4, path);
  return rows;
}

HostMatrix<float> read_fbin(const std::string& path, int64_t offset, int64_t count) {
  return read_bin<float>(path, offset, count);
}
HostMatrix<int32_t> read_ibin(const std::string& path, int64_t offset, int64_t count) {
  return read_bin<int32_t>(path, offset, count);
}

void write_fbin(const std::string& path, const float* data, int64_t n, int d) {
  write_bin(path, data, n, d);
}
void write_ibin(const std::string& path, const int32_t* data, int64_t n, int d) {
  write_bin(path, data, n, d);
}

// ---------------------------------------------------------------------------
// fvecs / ivecs
// ---------------------------------------------------------------------------
BinHeader read_vecs_header(const std::string& path) {
  const int64_t size = file_size(path);
  BinHeader h;
  if (size == 0) return h;  // empty file: n = 0, d = 0
  FilePtr f = open_or_throw(path, "rb");
  int32_t d = 0;
  read_exact(f.get(), &d, sizeof d, path);
  if (d <= 0) io_error(path, "bad dimension " + std::to_string(d) + " in first row");
  const int64_t row_bytes = 4 * (static_cast<int64_t>(d) + 1);
  if (size % row_bytes != 0)
    io_error(path, "file size " + std::to_string(size) + " is not a multiple of 4*(d+1) = " +
                       std::to_string(row_bytes) + " (d=" + std::to_string(d) + ")");
  h.n = size / row_bytes;
  h.d = d;
  return h;
}

HostMatrix<float> read_fvecs(const std::string& path, int64_t offset, int64_t count) {
  return read_vecs<float>(path, offset, count);
}
HostMatrix<int32_t> read_ivecs(const std::string& path, int64_t offset, int64_t count) {
  return read_vecs<int32_t>(path, offset, count);
}

}  // namespace vs
