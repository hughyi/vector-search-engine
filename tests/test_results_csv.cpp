// test_results_csv.cpp -- one CSV row per run: header once, quoting, schema check.
#include <unistd.h>

#include <algorithm>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "results_csv.h"
#include "test_util.h"

using namespace vs;
using namespace vs_test;

namespace {

std::vector<std::string> lines_of(const std::string& path) {
  std::ifstream in(path);
  std::vector<std::string> out;
  for (std::string l; std::getline(in, l);) out.push_back(l);
  return out;
}

size_t count_fields(const std::string& header) {
  return static_cast<size_t>(std::count(header.begin(), header.end(), ',')) + 1;
}

}  // namespace

int main() {
  Reporter R("test_results_csv");
  char tmpl[] = "/tmp/vs_csv_XXXXXX";
  const int fd = mkstemp(tmpl);
  EXPECT(R, fd >= 0, "mkstemp failed");
  if (fd < 0) return R.finish();
  close(fd);  // an empty file: the header must still be written
  const std::string path = tmpl;

  EXPECT(R, count_fields(csv_header()) == 26, "header has %zu fields, expected 26",
         count_fields(csv_header()));

  CsvRow r;
  r.label = "v0, first \"try\"";  // comma and quotes must be quoted
  r.experiment = "E2";
  r.dataset = "sift1m";
  r.nb = 1000000;
  r.nq = 10000;
  r.d = 128;
  r.k = 10;
  r.kernel = "v0";
  r.topk = "t0";
  r.batch = 1024;
  r.chunk = 1 << 20;
  r.mode = "rank-per-node";
  r.nodes = 1;
  r.gpus = 2;
  r.gather = "gather";
  r.repeat = 3;
  r.t_total_s = 1.5;
  r.qps = 6666.67;
  r.gpu_name = "NVIDIA A100-SXM4-40GB";
  append_csv_row(path, r);  // no ground truth: empty recall field
  r.recall_at_k = 0.9994;
  append_csv_row(path, r);

  const std::vector<std::string> lines = lines_of(path);
  EXPECT(R, lines.size() == 3, "expected header + 2 rows, got %zu lines", lines.size());
  if (lines.size() == 3) {
    EXPECT(R, lines[0] == csv_header(), "first line is not the header");
    EXPECT(R, lines[1].rfind("\"v0, first \"\"try\"\"\",E2,sift1m,1000000,", 0) == 0,
           "label not quoted: %s", lines[1].c_str());
    EXPECT(R, lines[1].find(",6666.67,,0,0,NVIDIA A100-SXM4-40GB") != std::string::npos,
           "empty recall field expected: %s", lines[1].c_str());
    EXPECT(R, lines[2].find(",0.9994,") != std::string::npos, "recall missing: %s",
           lines[2].c_str());
  }

  // A file with another header is refused rather than mixed.
  {
    std::ofstream(path, std::ios::trunc) << "label,old_schema\n";
    bool threw = false;
    try {
      append_csv_row(path, r);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    EXPECT(R, threw, "a different header must be refused");
    EXPECT(R, lines_of(path).size() == 1, "the old file must stay untouched");
  }
  unlink(path.c_str());
  return R.finish();
}
