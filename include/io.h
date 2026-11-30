// io.h -- readers and writers for the vector file formats.
//
//   fbin / ibin (big-ann-benchmarks; DEEP and our own files):
//       uint32 n, uint32 d, then n*d float32 (fbin) or int32 (ibin), row-major.
//   fvecs / ivecs (TEXMEX; SIFT1M):
//       per row: int32 d, then d float32 (fvecs) or int32 (ivecs).
//
// Every reader takes (offset_rows, count_rows) so a rank or thread reads only
// its own shard. count < 0 means "to the end of the file". Errors throw
// std::runtime_error with the path in the message. Little-endian is assumed
// (x86-64 and ARM64 both are).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace vs {

struct BinHeader {
  int64_t n = 0;  // rows
  int d = 0;      // dimension (values per row)
};

template <typename T>
struct HostMatrix {
  int64_t n = 0;
  int d = 0;
  std::vector<T> data;  // row-major n x d

  T* row(int64_t i) { return data.data() + i * d; }
  const T* row(int64_t i) const { return data.data() + i * d; }
};

// ---- fbin / ibin ----

// Reads the header and checks that the file size is exactly 8 + n*d*4 bytes.
BinHeader read_bin_header(const std::string& path);

// Reads rows [offset, offset+count) into dst, which must hold count*d 4-byte
// values (for example a pinned buffer from cudaMallocHost). Returns the number
// of rows read. Seeks with 64-bit offsets, so shards past 2 GB work.
int64_t read_bin_rows(const std::string& path, int64_t offset, int64_t count, void* dst);

HostMatrix<float> read_fbin(const std::string& path, int64_t offset = 0, int64_t count = -1);
HostMatrix<int32_t> read_ibin(const std::string& path, int64_t offset = 0, int64_t count = -1);

void write_fbin(const std::string& path, const float* data, int64_t n, int d);
void write_ibin(const std::string& path, const int32_t* data, int64_t n, int d);

// ---- fvecs / ivecs ----

// Takes d from the first row and checks that the file size is a multiple of
// 4*(d+1). Rows are checked for a matching dimension when they are read.
BinHeader read_vecs_header(const std::string& path);

HostMatrix<float> read_fvecs(const std::string& path, int64_t offset = 0, int64_t count = -1);
HostMatrix<int32_t> read_ivecs(const std::string& path, int64_t offset = 0, int64_t count = -1);

}  // namespace vs
