// results_csv.cpp -- see results_csv.h.
#include "results_csv.h"

#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace vs {

namespace {

// Quotes a field that contains a comma, quote or newline (RFC 4180).
std::string field(const std::string& s) {
  if (s.find_first_of(",\"\n\r") == std::string::npos) return s;
  std::string q = "\"";
  for (char c : s) {
    if (c == '"') q += '"';
    q += c;
  }
  return q + "\"";
}

std::string num(double v) {
  char buf[64];
  std::snprintf(buf, sizeof buf, "%.6g", v);
  return buf;
}

}  // namespace

std::string csv_header() {
  return "label,experiment,dataset,nb,nq,d,k,kernel,topk,batch,chunk,streams,mode,nodes,gpus,"
         "gather,repeat,t_total_s,t_compute_s,t_comm_s,t_max_rank_s,qps,recall_at_k,"
         "gflops,gbps,gpu_name";
}

std::string csv_line(const CsvRow& r) {
  std::ostringstream o;
  o << field(r.label) << ',' << field(r.experiment) << ',' << field(r.dataset) << ',' << r.nb
    << ',' << r.nq << ',' << r.d << ',' << r.k << ',' << field(r.kernel) << ','
    << field(r.topk) << ',' << r.batch << ',' << r.chunk << ',' << r.streams << ','
    << field(r.mode) << ',' << r.nodes << ',' << r.gpus << ',' << field(r.gather) << ','
    << r.repeat << ',' << num(r.t_total_s) << ',' << num(r.t_compute_s) << ','
    << num(r.t_comm_s) << ',' << num(r.t_max_rank_s) << ',' << num(r.qps) << ','
    << (r.recall_at_k < 0 ? std::string() : num(r.recall_at_k)) << ',' << num(r.gflops) << ','
    << num(r.gbps) << ',' << field(r.gpu_name);
  return o.str();
}

void append_csv_row(const std::string& path, const CsvRow& r) {
  bool need_header = true;
  {
    std::ifstream in(path);
    std::string first;
    if (in && std::getline(in, first) && !first.empty()) {
      if (first != csv_header())
        throw std::runtime_error("csv: " + path +
                                 " has a different header; write to a new file");
      need_header = false;
    }
  }
  std::ofstream out(path, std::ios::app);
  if (!out) throw std::runtime_error("csv: cannot open " + path);
  if (need_header) out << csv_header() << '\n';
  out << csv_line(r) << '\n';
  if (!out) throw std::runtime_error("csv: write to " + path + " failed");
}

}  // namespace vs
