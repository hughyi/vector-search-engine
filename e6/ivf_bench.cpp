// ivf_bench.cpp -- bin/e6_ivf: do cells shaped by the data work where the grid failed?
//
// E1 showed that a uniform grid of cells (the MD cell list) cannot search
// high-dimensional vectors. This program measures the alternative used by
// search libraries, IVF, on real data:
//   - accuracy and work: k-means centroids from the training set, every base
//     vector in the list of its nearest centroid, then for each nprobe the
//     recall@k against exact search and the fraction of the database scanned,
//     with the time against exact search on the same CPU;
//   - load balance, the question of spatial decomposition: with S shards, how
//     evenly is the scanning work spread when each shard holds contiguous
//     rows (as the engine splits the database) or whole lists (each shard
//     owns a region of the space, as a processor owns a region in parallel MD)?
//
//   bin/e6_ivf --base B.fbin --query Q.fbin --train T.fbin [--max-query 1000]
//              [--nlist 256,1024] [--nprobe 1,2,4,8,16,32,64,128] [--k 10]
//              [--iters 20] [--shards 4,16] [--seed 596] [--repeat 3]
//              [--out bench/results/e6]
// Writes OUT_ivf.csv, OUT_clusters.csv and OUT_shards.csv (replacing them).
#include <omp.h>

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include "common.h"
#include "cpu_ref.h"
#include "io.h"
#include "ivf.h"
#include "topk_merge.h"

using namespace vs;

namespace {

const char* kUsage =
    "usage: e6_ivf --base B.fbin --query Q.fbin --train T.fbin [--max-query 1000]\n"
    "              [--nlist 256,1024] [--nprobe 1,2,4,8,16,32,64,128] [--k 10] [--iters 20]\n"
    "              [--shards 4,16] [--seed 596] [--repeat 3] [--out bench/results/e6]\n";

std::vector<int> int_list(const std::string& s) {
  std::vector<int> v;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ','))
    if (!item.empty()) v.push_back(std::stoi(item));
  VS_REQUIRE(!v.empty(), "empty list: " + s);
  return v;
}

template <typename F>
double median_seconds(int repeat, F&& f) {
  std::vector<double> t;
  for (int r = 0; r < repeat; ++r) {
    const double t0 = wall_seconds();
    f();
    t.push_back(wall_seconds() - t0);
  }
  std::sort(t.begin(), t.end());
  return t[t.size() / 2];
}

struct Load {
  double storage = 0, work = 0, shards_per_query = 0;  // max/mean, max/mean, mean
};

double max_over_mean(const std::vector<double>& v) {
  const double mean = std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
  return mean > 0 ? *std::max_element(v.begin(), v.end()) / mean : 0.0;
}

// Shards hold contiguous rows, as in the engine: every shard holds a part of
// almost every list, so every shard works on every query.
Load rows_load(const IvfIndex& ix, const std::vector<int32_t>& probes, int64_t nq, int nprobe, int S) {
  const int64_t n = ix.size();
  std::vector<int64_t> first(S + 1);
  for (int s = 0; s < S; ++s) first[s] = shard_range(n, S, s).begin;
  first[S] = n;
  auto shard_of = [&](int64_t id) {
    return static_cast<int>(std::upper_bound(first.begin(), first.end(), id) - first.begin()) - 1;
  };
  std::vector<int64_t> part(static_cast<size_t>(ix.nlist) * S, 0);  // part[c*S+s]: list c's rows in shard s
  for (int c = 0; c < ix.nlist; ++c)
    for (int64_t r = ix.offsets[c]; r < ix.offsets[c + 1]; ++r) ++part[static_cast<size_t>(c) * S + shard_of(ix.ids[r])];
  std::vector<double> storage(S), work(S, 0.0);
  for (int s = 0; s < S; ++s) storage[s] = static_cast<double>(first[s + 1] - first[s]);
  double touched = 0;
  std::vector<int64_t> q_work(S);
  for (int64_t q = 0; q < nq; ++q) {
    std::fill(q_work.begin(), q_work.end(), 0);
    for (int p = 0; p < nprobe; ++p)
      for (int s = 0; s < S; ++s) q_work[s] += part[static_cast<size_t>(probes[q * nprobe + p]) * S + s];
    for (int s = 0; s < S; ++s) {
      work[s] += static_cast<double>(q_work[s]);
      touched += q_work[s] > 0;
    }
  }
  return {max_over_mean(storage), max_over_mean(work), touched / static_cast<double>(nq)};
}

// Shards own whole lists, like processors owning regions of space. Lists are
// dealt out largest first to the least loaded shard, so the stored vectors are
// balanced; the work still follows which lists the queries probe.
Load lists_load(const IvfIndex& ix, const std::vector<int32_t>& probes, int64_t nq, int nprobe, int S) {
  std::vector<int> order(static_cast<size_t>(ix.nlist));
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return ix.list_size(a) > ix.list_size(b); });
  std::vector<int> owner(static_cast<size_t>(ix.nlist));
  std::vector<double> storage(S, 0.0), work(S, 0.0);
  for (int c : order) {
    const int s = static_cast<int>(std::min_element(storage.begin(), storage.end()) - storage.begin());
    owner[c] = s;
    storage[s] += static_cast<double>(ix.list_size(c));
  }
  double touched = 0;
  std::vector<char> hit(S);
  for (int64_t q = 0; q < nq; ++q) {
    std::fill(hit.begin(), hit.end(), 0);
    for (int p = 0; p < nprobe; ++p) {
      const int c = probes[q * nprobe + p];
      work[owner[c]] += static_cast<double>(ix.list_size(c));
      hit[owner[c]] = 1;
    }
    touched += std::count(hit.begin(), hit.end(), 1);
  }
  return {max_over_mean(storage), max_over_mean(work), touched / static_cast<double>(nq)};
}

std::ofstream open_csv(const std::string& path, const char* header) {
  std::ofstream f(path, std::ios::trunc);
  VS_REQUIRE(static_cast<bool>(f), "cannot write " + path);
  f << header << '\n';
  return f;
}

}  // namespace

int main(int argc, char** argv) {
  std::string base_path, query_path, train_path, out = "bench/results/e6";
  int64_t max_query = 1000;
  std::vector<int> nlists = {256, 1024}, nprobes = {1, 2, 4, 8, 16, 32, 64, 128}, shards = {4, 16};
  int k = 10, iters = 20, repeat = 3;
  uint64_t seed = 596;
  for (int a = 1; a < argc; ++a) {
    const std::string f = argv[a];
    if (f == "--help" || f == "-h") {
      std::fputs(kUsage, stdout);
      return 0;
    }
    VS_REQUIRE(a + 1 < argc, f + " needs a value\n" + kUsage);
    const std::string v = argv[++a];
    if (f == "--base") base_path = v;
    else if (f == "--query") query_path = v;
    else if (f == "--train") train_path = v;
    else if (f == "--max-query") max_query = std::stoll(v);
    else if (f == "--nlist") nlists = int_list(v);
    else if (f == "--nprobe") nprobes = int_list(v);
    else if (f == "--shards") shards = int_list(v);
    else if (f == "--k") k = std::stoi(v);
    else if (f == "--iters") iters = std::stoi(v);
    else if (f == "--seed") seed = std::stoull(v);
    else if (f == "--repeat") repeat = std::stoi(v);
    else if (f == "--out") out = v;
    else VS_FATAL("unknown flag " + f + "\n" + kUsage);
  }
  VS_REQUIRE(!base_path.empty() && !query_path.empty() && !train_path.empty(), kUsage);
  VS_REQUIRE(k >= 1 && iters >= 1 && repeat >= 1 && max_query >= 1, "need k, iters, repeat, max-query >= 1");
  for (int v : nlists) VS_REQUIRE(v >= 1, "nlist must be >= 1");
  for (int v : nprobes) VS_REQUIRE(v >= 1, "nprobe must be >= 1");
  for (int v : shards) VS_REQUIRE(v >= 1, "shards must be >= 1");

  const HostMatrix<float> base = read_fbin(base_path);
  const HostMatrix<float> queries = read_fbin(query_path, 0, max_query);
  const HostMatrix<float> train = read_fbin(train_path);
  VS_REQUIRE(base.d == queries.d && base.d == train.d, "base, queries and training set differ in dimension");
  const int d = base.d;
  const int64_t n = base.n, nq = queries.n;
  VS_REQUIRE(nq >= 1 && n >= k, "need at least one query and k base vectors");
  const int threads = omp_get_max_threads();
  std::printf("[e6] base %lld x %d, %lld queries, training set %lld, k=%d, %d threads\n",
              static_cast<long long>(n), d, static_cast<long long>(nq), static_cast<long long>(train.n), k, threads);

  // Exact search: the answers to compare against, and the time to beat.
  std::vector<float> ex_d(static_cast<size_t>(nq) * k);
  std::vector<int32_t> ex_i(static_cast<size_t>(nq) * k);
  const double t_exact = median_seconds(repeat, [&] {
    cpu_knn(base.data.data(), n, queries.data.data(), nq, d, k, ex_d.data(), ex_i.data());
  });
  std::printf("[e6] exact search: %.3f ms per query\n", 1e3 * t_exact / nq);

  std::ofstream ivf_csv = open_csv(out + "_ivf.csv",
      "nlist,nprobe,k,nq,n,recall_at_k,id_recall_at_k,scanned_fraction,ms_per_query,exact_ms_per_query,speedup,threads");
  std::ofstream cl_csv = open_csv(out + "_clusters.csv", "nlist,list,size");
  std::ofstream sh_csv = open_csv(out + "_shards.csv",
      "nlist,nprobe,shards,split,storage_imbalance,work_imbalance,shards_per_query");

  std::vector<float> got_d(static_cast<size_t>(nq) * k);
  std::vector<int32_t> got_i(static_cast<size_t>(nq) * k);
  for (int nlist : nlists) {
    if (train.n < 39LL * nlist)
      std::printf("[e6] note: %lld training vectors for %d centroids (fewer than 39 per centroid)\n",
                  static_cast<long long>(train.n), nlist);
    double t0 = wall_seconds();
    const KMeansResult km = kmeans(train.data.data(), train.n, d, nlist, iters, seed);
    const double t_train = wall_seconds() - t0;
    t0 = wall_seconds();
    const IvfIndex ix = build_ivf(base.data.data(), n, d, km.centroids, nlist);
    const double t_build = wall_seconds() - t0;

    std::vector<int64_t> sizes(static_cast<size_t>(nlist));
    for (int c = 0; c < nlist; ++c) {
      sizes[c] = ix.list_size(c);
      cl_csv << nlist << ',' << c << ',' << sizes[c] << '\n';
    }
    std::vector<int64_t> sorted = sizes;
    std::sort(sorted.begin(), sorted.end());
    std::printf("[e6] nlist %d: k-means %.1f s (%d splits), lists built in %.1f s; list sizes "
                "min %lld, median %lld, max %lld (mean %.0f)\n",
                nlist, t_train, km.splits, t_build, static_cast<long long>(sorted.front()),
                static_cast<long long>(sorted[sorted.size() / 2]), static_cast<long long>(sorted.back()),
                static_cast<double>(n) / nlist);
    std::printf("%8s %8s %9s %9s %9s %9s\n", "nprobe", "recall", "scanned", "ms/query", "speedup", "");

    for (int nprobe : nprobes) {
      if (nprobe > nlist) continue;
      int64_t scanned = 0;
      const double t = median_seconds(repeat, [&] {
        search_ivf(ix, queries.data.data(), nq, k, nprobe, got_d.data(), got_i.data(), &scanned);
      });
      // Recall: a result counts if it is at least as close as the true k-th
      // neighbour (so an equally distant vector is not counted as a miss);
      // id_recall counts only the exact ids.
      int64_t hits = 0, id_hits = 0;
      for (int64_t q = 0; q < nq; ++q) {
        const float kth = ex_d[q * k + k - 1];
        for (int r = 0; r < k; ++r) {
          hits += got_i[q * k + r] != kNoId && got_d[q * k + r] <= kth;
          id_hits += got_i[q * k + r] != kNoId &&
                     std::count(ex_i.begin() + q * k, ex_i.begin() + (q + 1) * k, got_i[q * k + r]) > 0;
        }
      }
      const double recall = static_cast<double>(hits) / (nq * k);
      const double id_recall = static_cast<double>(id_hits) / (nq * k);
      const double frac = static_cast<double>(scanned) / (static_cast<double>(nq) * n);
      char line[512];
      std::snprintf(line, sizeof line, "%d,%d,%d,%lld,%lld,%.6f,%.6f,%.6e,%.6f,%.6f,%.3f,%d", nlist, nprobe, k,
                    static_cast<long long>(nq), static_cast<long long>(n), recall, id_recall, frac,
                    1e3 * t / nq, 1e3 * t_exact / nq, t_exact / t, threads);
      ivf_csv << line << '\n';
      std::printf("%8d %8.4f %8.2f%% %9.3f %8.1fx\n", nprobe, recall, 100 * frac, 1e3 * t / nq, t_exact / t);

      std::vector<int32_t> probes(static_cast<size_t>(nq) * nprobe);
      probe_lists(ix, queries.data.data(), nq, nprobe, probes.data());
      for (int S : shards) {
        const Load rl = rows_load(ix, probes, nq, nprobe, S), ll = lists_load(ix, probes, nq, nprobe, S);
        std::snprintf(line, sizeof line, "%d,%d,%d,rows,%.4f,%.4f,%.3f\n%d,%d,%d,lists,%.4f,%.4f,%.3f", nlist,
                      nprobe, S, rl.storage, rl.work, rl.shards_per_query, nlist, nprobe, S, ll.storage, ll.work,
                      ll.shards_per_query);
        sh_csv << line << '\n';
      }
    }
    // Load balance at one setting, for the log.
    for (int S : shards) {
      const int np = std::min(nlist, 16);
      std::vector<int32_t> probes(static_cast<size_t>(nq) * np);
      probe_lists(ix, queries.data.data(), nq, np, probes.data());
      const Load rl = rows_load(ix, probes, nq, np, S), ll = lists_load(ix, probes, nq, np, S);
      std::printf("[e6] nlist %d, nprobe %d, %d shards: work max/mean %.2f with row shards "
                  "(%.1f shards per query), %.2f with list shards (%.1f shards per query)\n",
                  nlist, np, S, rl.work, rl.shards_per_query, ll.work, ll.shards_per_query);
    }
  }
  std::printf("[e6] wrote %s_ivf.csv, %s_clusters.csv, %s_shards.csv\n", out.c_str(), out.c_str(), out.c_str());
  return 0;
}
