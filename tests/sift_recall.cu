// sift_recall.cu -- correctness test 6 (docs/testing.md): search SIFT1M on one GPU and check
// recall@k against the ground truth that ships with it.
//
//   bin/tests/sift_recall [--data data/sift1m] [--nq 10000] [--k 10]
//                         [--batch 1024] [--chunk 262144] [--cpu-check 200]
//
// Two recalls are reported:
//   id-set recall     |ours ∩ gt| / k, the number FAISS and papers report
//   tie-aware recall  the fraction of our k results whose true distance is
//                     <= the ground truth's k-th distance
// SIFT values are integers, so squared distances are exact integers and real
// ties occur. The ground truth breaks them differently from our (dist, id)
// order, so even an exact search scores slightly below 1.0 on id-set recall
// (0.9994 for the CPU reference on the first 1000 queries). The test asserts
// tie-aware recall@k = 1.0 (the spec's "recall@10 = 1.0" for an exact search)
// and, on the first --cpu-check queries, the same ids as the CPU reference.
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

#include "common.h"
#include "cpu_ref.h"
#include "io.h"
#include "search_gpu.h"
#include "test_util.h"
#include "topk_merge.h"

using namespace vs;
using namespace vs_test;

namespace {

void usage() {
  std::fprintf(stderr,
               "usage: sift_recall [--data DIR] [--nq N] [--k K] [--batch B] [--chunk C] "
               "[--cpu-check M]\n"
               "  DIR holds base.fbin, query.fbin, gt.ibin (scripts/data/download_sift1m.sh)\n");
}

double exact_dist(const float* a, const float* b, int d) {
  double acc = 0.0;
  for (int j = 0; j < d; ++j) {
    const double t = static_cast<double>(a[j]) - b[j];
    acc += t * t;
  }
  return acc;
}

}  // namespace

int main(int argc, char** argv) {
  std::string dir = "data/sift1m";
  int64_t nq_arg = -1, cpu_check = 200;
  int k = 10, batch = 1024, chunk = 262144;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (i + 1 >= argc) {
      usage();
      return 2;
    }
    const std::string v = argv[++i];
    if (a == "--data") dir = v;
    else if (a == "--nq") nq_arg = std::stoll(v);
    else if (a == "--k") k = std::stoi(v);
    else if (a == "--batch") batch = std::stoi(v);
    else if (a == "--chunk") chunk = std::stoi(v);
    else if (a == "--cpu-check") cpu_check = std::stoll(v);
    else {
      usage();
      return 2;
    }
  }

  const int64_t nq_file = read_bin_header(dir + "/query.fbin").n;
  const int64_t nq = nq_arg < 0 ? nq_file : std::min(nq_arg, nq_file);
  const HostMatrix<float> base = read_fbin(dir + "/base.fbin");
  const HostMatrix<float> queries = read_fbin(dir + "/query.fbin", 0, nq);
  const HostMatrix<int32_t> gt = read_ibin(dir + "/gt.ibin", 0, nq);
  const int d = base.d;
  const int64_t nb = base.n;
  VS_REQUIRE(queries.d == d, "query dimension differs from base");
  VS_REQUIRE(gt.d >= k, "ground truth has fewer than k neighbours per query");
  VS_REQUIRE(nq <= 1 << 30, "too many queries");

  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  std::printf("  SIFT: base %lld x %d, %lld queries, ground truth top-%d; device %s\n",
              (long long)nb, d, (long long)nq, gt.d, prop.name);

  float *d_base = nullptr, *d_queries = nullptr, *h_dist = nullptr;
  int32_t* h_ids = nullptr;
  CUDA_CHECK(cudaMalloc(&d_base, base.data.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_queries, queries.data.size() * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_base, base.data.data(), base.data.size() * sizeof(float),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_queries, queries.data.data(), queries.data.size() * sizeof(float),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMallocHost(&h_dist, static_cast<size_t>(nq) * k * sizeof(float)));
  CUDA_CHECK(cudaMallocHost(&h_ids, static_cast<size_t>(nq) * k * sizeof(int32_t)));

  SearchParams p;
  p.k = k;
  p.query_batch = batch;
  p.base_chunk = chunk;
  SearchWorkspace* ws = workspace_create();
  // Warm-up on the first batch: allocates the workspace and loads the kernels.
  search_gpu(d_queries, static_cast<int>(std::min<int64_t>(nq, batch)), d_base, nullptr, nb, d,
             p, h_dist, h_ids, nullptr, ws);
  Timings tm;
  const double w0 = wall_seconds();
  search_gpu(d_queries, static_cast<int>(nq), d_base, nullptr, nb, d, p, h_dist, h_ids, &tm, ws);
  const double secs = wall_seconds() - w0;

  Reporter R("sift_recall");

  // Structure: every row sorted by (dist, id), ids distinct and in range.
  const int64_t bad_row = first_invalid_row(h_dist, h_ids, nq, k, nb);
  EXPECT(R, bad_row < 0, "row %lld is not sorted by (dist, id) or has bad ids",
         (long long)bad_row);

  // Recalls, and our distances vs exact ones.
  int64_t hits_idset = 0, hits_tie = 0, rows_as_gt = 0;
  double max_dist_err = 0.0;
  for (int64_t q = 0; q < nq; ++q) {
    const float* qv = queries.data.data() + q * d;
    const int32_t* ours = h_ids + q * k;
    const int32_t* g = gt.data.data() + q * gt.d;
    const double kth = exact_dist(qv, base.data.data() + static_cast<int64_t>(g[k - 1]) * d, d);
    rows_as_gt += std::equal(ours, ours + k, g);
    for (int j = 0; j < k; ++j) {
      const int32_t id = ours[j];
      if (id < 0 || id >= nb) continue;
      hits_idset += std::find(g, g + k, id) != g + k;
      const double ex = exact_dist(qv, base.data.data() + static_cast<int64_t>(id) * d, d);
      hits_tie += ex <= kth;
      max_dist_err = std::max(max_dist_err, rel_err(static_cast<float>(ex), h_dist[q * k + j]));
    }
  }
  const double total = static_cast<double>(nq) * k;
  const double recall_idset = hits_idset / total, recall_tie = hits_tie / total;
  EXPECT(R, hits_tie == static_cast<int64_t>(nq) * k,
         "tie-aware recall@%d = %.6f, expected 1 for an exact search", k, recall_tie);
  EXPECT(R, max_dist_err <= 1e-6, "reported distances differ from exact ones by up to %.3g",
         max_dist_err);

  // Same ids as the CPU reference on the first queries (SIFT distances are
  // exact in float, so the order, ties included, must match exactly).
  const int64_t nc = std::min(cpu_check, nq);
  std::vector<float> cd(nc * k);
  std::vector<int32_t> ci(nc * k);
  const double c0 = wall_seconds();
  cpu_knn(base.data.data(), nb, queries.data.data(), nc, d, k, cd.data(), ci.data());
  const double cpu_secs = wall_seconds() - c0;
  const KnnDiff diff = compare_knn(cd.data(), ci.data(), h_dist, h_ids, nc, k);
  EXPECT(R, diff.rows_with_id_mismatch == 0,
         "GPU ids differ from the CPU reference in %lld of the first %lld rows (first row %lld)",
         (long long)diff.rows_with_id_mismatch, (long long)nc, (long long)diff.first_bad_row);

  std::printf("  recall@%d: id-set %.6f (as FAISS reports it), tie-aware %.6f\n", k,
              recall_idset, recall_tie);
  std::printf("  rows identical to the ground truth, ids and order: %lld of %lld\n",
              (long long)rows_as_gt, (long long)nq);
  std::printf("  CPU reference, first %lld queries: %lld rows differ, max rel dist diff %.2e "
              "(CPU took %.2f s)\n",
              (long long)nc, (long long)diff.rows_with_id_mismatch, diff.max_rel_dist_err,
              cpu_secs);
  std::printf("  search: %lld queries in %.3f s with batch %d, chunk %d (single run with "
              "per-phase timing syncs, not a benchmark)\n",
              (long long)nq, secs, batch, chunk);
  std::printf("    phases (ms): dist %.1f, topk %.1f, merge %.1f, d2h %.1f, total %.1f; "
              "workspace %.0f MiB\n",
              tm.dist_ms, tm.topk_ms, tm.merge_ms, tm.d2h_ms, tm.total_ms,
              workspace_bytes(ws) / 1048576.0);

  workspace_destroy(ws);
  CUDA_CHECK(cudaFreeHost(h_dist));
  CUDA_CHECK(cudaFreeHost(h_ids));
  CUDA_CHECK(cudaFree(d_base));
  CUDA_CHECK(cudaFree(d_queries));
  return R.finish();
}
