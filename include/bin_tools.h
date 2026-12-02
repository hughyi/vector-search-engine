// bin_tools.h -- data preparation behind bin/bintool: convert TEXMEX
// fvecs/ivecs to fbin/ibin, crop rows out of an fbin/ibin file, and print a
// summary of one. Errors throw std::runtime_error with the path in the message.
#pragma once

#include <cstdint>
#include <string>

#include "io.h"

namespace vs {

struct ConvertLimits {
  int64_t max_rows = -1;  // keep only the first rows; < 0 keeps all
  int64_t expect_n = -1;  // fail unless the input has this many rows; < 0 skips the check
  int expect_d = -1;      // fail unless the input has this dimension; < 0 skips the check
};

// IN.fvecs -> OUT.fbin, or IN.ivecs -> OUT.ibin. Rejects rows with the wrong
// dimension and NaN/inf floats (their distances would be unordered). Writes
// OUT.tmp and renames it at the end, so a failed run never leaves a file that
// looks valid. Returns the header of the output.
BinHeader convert_vecs(const std::string& src, const std::string& dst, const ConvertLimits& lim = {});

// Copies rows [offset, offset+count) of an fbin/ibin file into a new file of
// the same type with its own header (a SIFT subset, a DEEP prefix). Same
// .tmp rule as convert_vecs.
BinHeader crop_bin(const std::string& src, const std::string& dst, int64_t offset, int64_t count);

// The header, the first `rows` rows, and a summary of the first 100,000 rows:
// value range, mean L2 norm and NaN/inf count (fbin) or the id range (ibin).
std::string bin_info(const std::string& path, int rows = 2);

}  // namespace vs
