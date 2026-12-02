// bintool.cpp -- bin/bintool: prepare vector files for the engine.
//
//   bintool convert IN.fvecs OUT.fbin [--max-rows N] [--expect-n N] [--expect-d D]
//   bintool convert IN.ivecs OUT.ibin [same flags]
//   bintool crop    IN.fbin  OUT.fbin --n N [--offset O]      (or .ibin)
//   bintool info    FILE.fbin|FILE.ibin [--rows R]
//
// The engine reads only fbin/ibin, so SIFT1M's fvecs/ivecs are converted once
// (scripts/data/download_sift1m.sh). crop cuts a subset for quick runs.
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <map>
#include <string>
#include <vector>

#include "bin_tools.h"

namespace {

const char* kUsage =
    "usage: bintool convert IN.fvecs OUT.fbin [--max-rows N] [--expect-n N] [--expect-d D]\n"
    "       bintool convert IN.ivecs OUT.ibin [same flags]\n"
    "       bintool crop IN.fbin OUT.fbin --n N [--offset O]   (or .ibin)\n"
    "       bintool info FILE.fbin|FILE.ibin [--rows R]\n";

struct Args {
  std::vector<std::string> pos;
  std::map<std::string, long long> flags;
};

// Positional arguments and "--flag value" pairs; only the flags in `allowed`.
Args parse(int argc, char** argv, const std::vector<std::string>& allowed) {
  Args a;
  for (int i = 2; i < argc; ++i) {
    const std::string s = argv[i];
    if (s.rfind("--", 0) != 0) {
      a.pos.push_back(s);
      continue;
    }
    bool known = false;
    for (const auto& f : allowed) known |= (f == s);
    if (!known) throw std::runtime_error("unknown flag " + s);
    if (i + 1 >= argc) throw std::runtime_error(s + " needs a value");
    a.flags[s] = std::stoll(argv[++i]);
  }
  return a;
}

long long flag(const Args& a, const char* name, long long fallback) {
  const auto it = a.flags.find(name);
  return it == a.flags.end() ? fallback : it->second;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string cmd = argc > 1 ? argv[1] : "";
  try {
    if (cmd == "convert") {
      const Args a = parse(argc, argv, {"--max-rows", "--expect-n", "--expect-d"});
      if (a.pos.size() != 2) throw std::runtime_error("convert needs IN and OUT");
      vs::ConvertLimits lim;
      lim.max_rows = flag(a, "--max-rows", -1);
      lim.expect_n = flag(a, "--expect-n", -1);
      lim.expect_d = static_cast<int>(flag(a, "--expect-d", -1));
      const vs::BinHeader h = vs::convert_vecs(a.pos[0], a.pos[1], lim);
      std::printf("%s -> %s: n=%lld d=%d\n", a.pos[0].c_str(), a.pos[1].c_str(),
                  static_cast<long long>(h.n), h.d);
    } else if (cmd == "crop") {
      const Args a = parse(argc, argv, {"--n", "--offset"});
      if (a.pos.size() != 2 || !a.flags.count("--n")) throw std::runtime_error("crop needs IN, OUT and --n");
      const long long offset = flag(a, "--offset", 0), n = flag(a, "--n", 0);
      const vs::BinHeader h = vs::crop_bin(a.pos[0], a.pos[1], offset, n);
      std::printf("%s rows [%lld, %lld) -> %s: n=%lld d=%d\n", a.pos[0].c_str(), offset, offset + n,
                  a.pos[1].c_str(), static_cast<long long>(h.n), h.d);
    } else if (cmd == "info") {
      const Args a = parse(argc, argv, {"--rows"});
      if (a.pos.size() != 1) throw std::runtime_error("info needs one file");
      std::fputs(vs::bin_info(a.pos[0], static_cast<int>(flag(a, "--rows", 2))).c_str(), stdout);
    } else {
      std::fputs(kUsage, cmd == "--help" || cmd == "-h" ? stdout : stderr);
      return cmd == "--help" || cmd == "-h" ? 0 : 1;
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "bintool: error: %s\n%s", e.what(), kUsage);
    return 1;
  }
  return 0;
}
