// engine.cpp -- the distributed search engine, bin/vsearch.
//
//   rank 0 reads the queries (and the ground truth)
//   one OpenMP parallel region for the whole program:
//     thread tid owns shard s = G*myid + tid and drives one GPU
//     each run:  master   MPI_Bcast the queries
//                threads  search their own shard
//                master   merge this rank's G lists, then MPI_Gather (or
//                         MPI_Reduce with the top-k MPI_Op) to rank 0,
//                         which merges the ranks' lists
//   rank 0 reports compute and communication times, recall, a CSV row
//
// Modes: rank-per-node (one rank per node, G OpenMP threads, one per GPU)
// and rank-per-gpu (one rank per GPU, chosen by the node-local rank).
#include <mpi.h>
#include <omp.h>

#include <algorithm>
#include <climits>
#include <cstdio>
#include <exception>
#include <memory>
#include <string>
#include <vector>

#include "common.h"
#include "io.h"
#include "mpi_topk_op.h"
#include "options.h"
#include "results_csv.h"
#include "shard_searcher.h"
#include "topk_merge.h"

using namespace vs;

// The course's "#pragma omp master" (hmdm.c) is called "masked" since
// OpenMP 5.1, and new compilers warn about the old name; older compilers
// know only "master".
#if defined(_OPENMP) && _OPENMP >= 202011
#define VS_OMP_MASTER _Pragma("omp masked")
#else
#define VS_OMP_MASTER _Pragma("omp master")
#endif

namespace {

// Times of one run on one rank, in seconds.
struct RunTimes {
  double bcast = 0;        // queries to every rank
  double search = 0;       // slowest thread of this rank (copy in, search, copy out)
  double local_merge = 0;  // the rank's G lists -> one
  double wait = 0;         // barrier before the gather: waiting for slower ranks
  double gather = 0;       // MPI_Gather or MPI_Reduce
  double final_merge = 0;  // rank 0: the ranks' lists -> one
  double total = 0;        // rank 0: start barrier to final result
  double compute() const { return search + local_merge + final_merge; }
  double comm() const { return bcast + gather; }
};

// [CSCI596: hpi.c/hmd.c padding against false sharing] Per-thread clocks in
// one shared array, each on its own 64-byte cache line.
struct alignas(64) ThreadClock {
  double load_s = 0;    // read the shard from disk and copy it to the device
  double search_s = 0;  // the last run's search
};

double median(std::vector<double> v) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  const size_t n = v.size();
  return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

// Reduces one value per run across ranks onto rank 0.
std::vector<double> reduce_runs(const std::vector<double>& mine, MPI_Op op) {
  std::vector<double> out(mine.size());
  MPI_CHECK(MPI_Reduce(mine.data(), out.data(), static_cast<int>(mine.size()), MPI_DOUBLE, op, 0,
                       MPI_COMM_WORLD));
  return out;
}

int run(const Options& opt, int myid, int nproc) {
  const int k = opt.search.k;
  const bool reduce_mode = opt.gather == GatherMode::Reduce;

  // [CSCI596: communicators] Ranks that share a node get a node-local rank
  // (and the number of nodes follows from the node leaders).
  MPI_Comm node_comm;
  MPI_CHECK(MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node_comm));
  int local_rank = 0, local_size = 1, nodes = 0;
  MPI_CHECK(MPI_Comm_rank(node_comm, &local_rank));
  MPI_CHECK(MPI_Comm_size(node_comm, &local_size));
  const int leader = local_rank == 0 ? 1 : 0;
  MPI_CHECK(MPI_Allreduce(&leader, &nodes, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD));

  const int G = opt.gpus_per_rank;  // 1 in rank-per-gpu mode
  const int nshards = nproc * G;

  // The device each of this rank's threads drives.
  std::vector<int> device(G, -1);
  if (opt.backend == Backend::Gpu) {
    const int ndev = gpu_device_count();
    if (opt.mode == Mode::RankPerNode) {
      VS_REQUIRE(ndev >= G, "rank " + std::to_string(myid) + " sees " + std::to_string(ndev) +
                                " GPU(s), but --gpus-per-rank is " + std::to_string(G));
      // [CSCI596: pi3.cu] cudaSetDevice(tid). With one rank per node that is
      // all there is; if several ranks share a node's GPUs, each rank takes
      // the next G of them.
      const int first = ndev >= local_size * G ? local_rank * G : 0;
      for (int t = 0; t < G; ++t) device[t] = first + t;
    } else {
      // [CSCI596: hypi_setdevice.cu] Choosing the GPU by global rank (myid %
      // 2) breaks when mpirun places ranks 0 and 2 on the same node. The
      // node-local rank is right for any placement. If Slurm shows each rank
      // only its own GPU, that GPU is device 0.
      VS_REQUIRE(ndev >= 1, "rank " + std::to_string(myid) + " sees no GPU");
      device[0] = local_rank % ndev;
    }

    // No two threads on a node may drive the same physical GPU (e.g. when
    // Slurm shows every rank the same single GPU): the results would still be
    // right, but every timing would be wrong. Compare PCI addresses node-wide.
    constexpr int kPci = 32;
    std::vector<char> mine(static_cast<size_t>(G) * kPci, '\0'), all(mine.size() * local_size);
    for (int t = 0; t < G; ++t)
      gpu_peak(device[t]).pci.copy(&mine[static_cast<size_t>(t) * kPci], kPci - 1);
    MPI_CHECK(MPI_Allgather(mine.data(), G * kPci, MPI_CHAR, all.data(), G * kPci, MPI_CHAR,
                            node_comm));
    for (int i = 0; i < local_size * G; ++i)
      for (int j = 0; j < i; ++j)
        if (std::string(&all[static_cast<size_t>(i) * kPci]) == std::string(&all[static_cast<size_t>(j) * kPci]))
          VS_FATAL("two threads on one node would drive the same GPU (PCI " +
                   std::string(&all[static_cast<size_t>(i) * kPci]) +
                   "); request the GPUs per node (--gpus-per-node) and check the job's "
                   "CUDA_VISIBLE_DEVICES");
  }

  // Database size: every rank reads the header itself.
  const BinHeader bh = read_bin_header(opt.base);
  const int d = bh.d;
  const int64_t nb = opt.max_base < 0 ? bh.n : std::min(bh.n, opt.max_base);
  VS_REQUIRE(nb <= INT32_MAX, "global ids are int32: the database must have < 2^31 rows");

  // Queries and ground truth on rank 0; the queries go to every rank in each run.
  int64_t nq = 0;
  std::vector<float> queries;
  HostMatrix<int32_t> gt;
  if (myid == 0) {
    const BinHeader qh = read_bin_header(opt.query);
    VS_REQUIRE(qh.d == d, "queries have dimension " + std::to_string(qh.d) +
                              " but the database has " + std::to_string(d));
    nq = opt.max_query < 0 ? qh.n : std::min(qh.n, opt.max_query);
    queries = read_fbin(opt.query, 0, nq).data;
    if (!opt.gt.empty()) {
      gt = read_ibin(opt.gt, 0, nq);
      VS_REQUIRE(gt.n == nq && gt.d >= k, "ground truth must have one row per query and >= k ids");
    }
  }
  MPI_CHECK(MPI_Bcast(&nq, 1, MPI_INT64_T, 0, MPI_COMM_WORLD));
  VS_REQUIRE(nq >= 1, "no queries");
  VS_REQUIRE(nq * d <= INT_MAX && nq * k * nproc <= INT_MAX,
             "too many queries for one MPI message; use --max-query");
  queries.resize(static_cast<size_t>(nq) * d);
  const size_t nres = static_cast<size_t>(nq) * k;

  if (myid == 0) {
    std::printf("[vsearch] %d rank(s) on %d node(s), %d %s(s) per rank = %d shards (%s, backend %s)\n",
                nproc, nodes, G, opt.backend == Backend::Gpu ? "GPU" : "thread", nshards,
                to_string(opt.mode), to_string(opt.backend));
    std::printf("[vsearch] database %lld x %d (%s), %lld queries, k=%d, %s\n", (long long)nb, d,
                opt.dataset.c_str(), (long long)nq, k, to_string(opt.gather));
    if (opt.backend == Backend::Gpu)
      std::printf("[vsearch] kernel %s, top-k %s, batch %d, chunk %d, %d stream(s)\n",
                  to_string(opt.search.kernel), to_string(opt.search.topk),
                  opt.search.query_batch, opt.search.base_chunk, opt.search.n_streams);
    else
      std::printf("[vsearch] each shard searched by the CPU reference (kernel and tile flags unused)\n");
    std::fflush(stdout);
  }

  // Shared buffers. Each thread's results live in their own vectors,
  // allocated by that thread inside the parallel region.
  std::vector<std::vector<float>> t_dist(G);
  std::vector<std::vector<int32_t>> t_ids(G);
  std::vector<int64_t> shard_begin(G, 0);
  std::vector<ThreadClock> clocks(G);
  std::vector<Timings> phases(G);  // alignas(64): one cache line each
  std::vector<std::string> dev_name(G);

  std::vector<float> rank_dist(nres);
  std::vector<int32_t> rank_ids(nres);
  std::vector<Neighbor> send(nres);
  const size_t nrecv = myid == 0 ? nres * (reduce_mode ? 1 : nproc) : 0;
  std::vector<Neighbor> recv(nrecv);
  std::vector<float> all_dist(myid == 0 && !reduce_mode ? nrecv : 0);
  std::vector<int32_t> all_ids(myid == 0 && !reduce_mode ? nrecv : 0);
  std::vector<float> final_dist(myid == 0 ? nres : 0);
  std::vector<int32_t> final_ids(myid == 0 ? nres : 0);

  TopkMpiOp topk_op;
  if (reduce_mode) topk_op = topk_mpi_op_create(k);

  std::vector<RunTimes> runs;
  RunTimes cur;
  double t_start = 0;

  // [CSCI596: hmdm.c] One parallel region around everything: the threads
  // are created once, and barrier/master order the runs inside it. Only the
  // master thread calls MPI (MPI_THREAD_FUNNELED).
  omp_set_dynamic(0);  // exactly G threads, or the region below stops
  #pragma omp parallel num_threads(G)
  {
    const int tid = omp_get_thread_num();
    if (omp_get_num_threads() != G)
      VS_FATAL("OpenMP gave " + std::to_string(omp_get_num_threads()) + " threads, not " +
               std::to_string(G) + " (check OMP_THREAD_LIMIT)");
    // [CSCI596: pi3.cu offset decomposition] shard = G*myid + tid, as in
    // offset = (NUM_DEVICE*myid + mpid)*nbin; the last shard takes the remainder.
    const RowRange rows = shard_range(nb, nshards, G * myid + tid);
    shard_begin[tid] = rows.begin;

    std::unique_ptr<ShardSearcher> searcher;
    const double l0 = wall_seconds();
    try {
      searcher = opt.backend == Backend::Gpu ? make_gpu_searcher(device[tid]) : make_cpu_searcher();
      // Each thread reads only its own rows from disk.
      std::vector<float> host(static_cast<size_t>(rows.count) * d);
      if (rows.count > 0) read_bin_rows(opt.base, rows.begin, rows.count, host.data());
      searcher->load(host.data(), rows.count, d);
    } catch (const std::exception& e) {
      VS_FATAL(std::string("loading shard: ") + e.what());
    }
    clocks[tid].load_s = wall_seconds() - l0;

    // [CSCI596: hpi.c/hmd.c data privatization] each thread allocates and
    // fills its own result buffers; the master only reads them after a barrier.
    t_dist[tid].assign(nres, 0.0f);
    t_ids[tid].assign(nres, 0);
    dev_name[tid] = searcher->device_name();

    #pragma omp critical
    {
      std::string where = dev_name[tid];
      if (opt.backend == Backend::Gpu) {
        const DevicePeak pk = gpu_peak(device[tid]);
        char buf[160];
        std::snprintf(buf, sizeof buf, " (GPU %d, PCI %s, %d SMs, peak FP32 %.1f TFLOP/s, %.0f GB/s)",
                      device[tid], pk.pci.c_str(), pk.sms, pk.fp32_gflops / 1e3, pk.mem_gbps);
        where += buf;
      }
      std::printf("[vsearch] rank %d (node-local %d of %d) thread %d: rows [%lld, %lld) on %s\n",
                  myid, local_rank, local_size, tid, (long long)rows.begin,
                  (long long)(rows.begin + rows.count), where.c_str());
      std::fflush(stdout);
    }
    #pragma omp barrier

    for (int r = 0; r < opt.warmup + opt.repeat; ++r) {
      VS_OMP_MASTER
      {
        if (r == opt.warmup)
          for (Timings& p : phases) p = Timings{};  // keep only the timed runs
        cur = RunTimes{};
        MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
        t_start = MPI_Wtime();
        // [CSCI596: MPI global operations] the queries to every rank
        MPI_CHECK(MPI_Bcast(queries.data(), static_cast<int>(nq * d), MPI_FLOAT, 0, MPI_COMM_WORLD));
        cur.bcast = MPI_Wtime() - t_start;
      }
      #pragma omp barrier

      const double s0 = wall_seconds();
      searcher->search(queries.data(), static_cast<int>(nq), opt.search, t_dist[tid].data(),
                       t_ids[tid].data(), &phases[tid]);
      clocks[tid].search_s = wall_seconds() - s0;

      #pragma omp barrier
      VS_OMP_MASTER
      {
        for (int t = 0; t < G; ++t) cur.search = std::max(cur.search, clocks[t].search_s);

        // [CSCI596: MapReduce] the reduce step: this rank's G shard lists
        // become one, ids made global by each shard's first row.
        double t0 = MPI_Wtime();
        std::vector<const float*> dp(G);
        std::vector<const int32_t*> ip(G);
        for (int t = 0; t < G; ++t) {
          dp[t] = t_dist[t].data();
          ip[t] = t_ids[t].data();
        }
        merge_topk_lists(G, dp.data(), ip.data(), shard_begin.data(), nq, k, rank_dist.data(),
                         rank_ids.data());
        for (size_t i = 0; i < nres; ++i) send[i] = Neighbor{rank_dist[i], rank_ids[i]};
        cur.local_merge = MPI_Wtime() - t0;

        // Wait for the slowest rank first, so that the gather below measures
        // communication, not load imbalance.
        t0 = MPI_Wtime();
        MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
        cur.wait = MPI_Wtime() - t0;

        t0 = MPI_Wtime();
        if (reduce_mode) {
          MPI_CHECK(MPI_Reduce(send.data(), recv.data(), static_cast<int>(nq), topk_op.type,
                               topk_op.op, 0, MPI_COMM_WORLD));
        } else {
          MPI_CHECK(MPI_Gather(send.data(), static_cast<int>(nres), MPI_FLOAT_INT, recv.data(),
                               static_cast<int>(nres), MPI_FLOAT_INT, 0, MPI_COMM_WORLD));
        }
        cur.gather = MPI_Wtime() - t0;

        if (myid == 0) {
          t0 = MPI_Wtime();
          if (reduce_mode) {  // already merged along the reduction tree
            for (size_t i = 0; i < nres; ++i) {
              final_dist[i] = recv[i].dist;
              final_ids[i] = recv[i].id;
            }
          } else {
            std::vector<const float*> rd(nproc);
            std::vector<const int32_t*> ri(nproc);
            for (size_t i = 0; i < nrecv; ++i) {
              all_dist[i] = recv[i].dist;
              all_ids[i] = recv[i].id;
            }
            for (int p = 0; p < nproc; ++p) {
              rd[p] = all_dist.data() + p * nres;
              ri[p] = all_ids.data() + p * nres;
            }
            merge_topk_lists(nproc, rd.data(), ri.data(), nullptr, nq, k, final_dist.data(),
                             final_ids.data());
          }
          cur.final_merge = MPI_Wtime() - t0;
          cur.total = MPI_Wtime() - t_start;
        }
        if (r >= opt.warmup) runs.push_back(cur);
      }
      // No barrier needed here: the next run's master block ends in one.
    }
  }  // each thread's searcher is destroyed here, on its own thread and device

  // [CSCI596: MPI global operations] The slowest rank sets the pace:
  // MPI_Reduce with MPI_MAX per run (and MPI_SUM for the mean).
  const int R = static_cast<int>(runs.size());
  std::vector<double> compute(R), comm(R), wait(R), search(R), bcast(R), gather(R), lmerge(R),
      fmerge(R), total(R);
  for (int i = 0; i < R; ++i) {
    compute[i] = runs[i].compute();
    comm[i] = runs[i].comm();
    wait[i] = runs[i].wait;
    search[i] = runs[i].search;
    bcast[i] = runs[i].bcast;
    gather[i] = runs[i].gather;
    lmerge[i] = runs[i].local_merge;
    fmerge[i] = runs[i].final_merge;
    total[i] = runs[i].total;
  }
  const std::vector<double> compute_max = reduce_runs(compute, MPI_MAX);
  const std::vector<double> compute_sum = reduce_runs(compute, MPI_SUM);
  const std::vector<double> comm_max = reduce_runs(comm, MPI_MAX);
  const std::vector<double> wait_max = reduce_runs(wait, MPI_MAX);
  const std::vector<double> search_max = reduce_runs(search, MPI_MAX);
  const std::vector<double> bcast_max = reduce_runs(bcast, MPI_MAX);
  const std::vector<double> gather_max = reduce_runs(gather, MPI_MAX);
  const std::vector<double> lmerge_max = reduce_runs(lmerge, MPI_MAX);
  double load_s = 0, load_max = 0;
  for (const ThreadClock& c : clocks) load_s = std::max(load_s, c.load_s);
  MPI_CHECK(MPI_Reduce(&load_s, &load_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD));

  if (myid == 0) {
    std::vector<double> compute_mean(R);
    for (int i = 0; i < R; ++i) compute_mean[i] = compute_sum[i] / nproc;
    const double t_total = median(total), t_compute = median(compute_mean),
                 t_max_rank = median(compute_max), t_comm = median(comm_max);
    const double qps = nq / t_total;
    const double flops = 2.0 * nq * nb * d;  // the brute-force count, 2*nq*nb*d
    // Estimated device traffic: the database read once per query batch, the
    // distance tiles written and read once. Kernel-level roofline points come
    // from Nsight Compute; this is the whole-run average.
    const double batches = static_cast<double>((nq + opt.search.query_batch - 1) / opt.search.query_batch);
    const double bytes = batches * nb * d * 4.0 + 2.0 * nq * nb * 4.0;

    // [CSCI596: hmd "CPU & COMT"] compute and communication time, separately.
    std::printf("[vsearch] shards loaded in %.3f s (slowest thread)\n", load_max);
    std::printf("[vsearch] median of %d run(s): total %.4f s = %.0f queries/s\n", R, t_total, qps);
    std::printf("[vsearch]   compute %.4f s (mean rank), slowest rank %.4f s: search %.4f, "
                "local merge %.4f, final merge on rank 0 %.4f\n",
                t_compute, t_max_rank, median(search_max), median(lmerge_max), median(fmerge));
    std::printf("[vsearch]   comm %.4f s: bcast %.4f, %s %.4f; waiting for the slowest rank %.4f\n",
                t_comm, median(bcast_max), reduce_mode ? "reduce" : "gather", median(gather_max),
                median(wait_max));
    if (opt.backend == Backend::Gpu && R > 0) {
      const Timings& p = phases[0];
      std::printf("[vsearch]   rank 0 GPU 0 per run (ms): h2d %.2f, distance %.2f, top-k %.2f, "
                  "merge %.2f, d2h %.2f\n",
                  p.h2d_ms / R, p.dist_ms / R, p.topk_ms / R, p.merge_ms / R, p.d2h_ms / R);
    }
    std::printf("[vsearch]   %.3g FLOP (2*nq*nb*d) -> %.1f GFLOP/s, ~%.1f GB/s estimated traffic\n",
                flops, flops / t_total / 1e9, bytes / t_total / 1e9);

    double recall = -1;
    if (!opt.gt.empty()) {
      int64_t hits = 0;
      for (int64_t q = 0; q < nq; ++q) {
        const int32_t* g = gt.row(q);
        for (int j = 0; j < k; ++j) hits += std::find(g, g + k, final_ids[q * k + j]) != g + k;
      }
      recall = static_cast<double>(hits) / (static_cast<double>(nq) * k);
      std::printf("[vsearch] recall@%d = %.6f (id overlap with the ground truth; exact ties "
                  "can keep an exact search below 1, see docs/testing.md)\n", k, recall);
    }
    if (!opt.out_ids.empty()) write_ibin(opt.out_ids, final_ids.data(), nq, k);
    if (!opt.out_dist.empty()) write_fbin(opt.out_dist, final_dist.data(), nq, k);

    if (!opt.csv.empty()) {
      CsvRow row;
      row.label = opt.label;
      row.experiment = opt.experiment;
      row.dataset = opt.dataset;
      row.nb = nb;
      row.nq = nq;
      row.d = d;
      row.k = k;
      row.kernel = opt.backend == Backend::Gpu ? to_string(opt.search.kernel) : "cpu";
      row.topk = opt.backend == Backend::Gpu ? to_string(opt.search.topk) : "cpu";
      row.batch = opt.search.query_batch;
      row.chunk = opt.search.base_chunk;
      row.streams = opt.search.n_streams;
      row.mode = to_string(opt.mode);
      row.nodes = nodes;
      row.gpus = nshards;
      row.gather = to_string(opt.gather);
      row.repeat = R;
      row.t_total_s = t_total;
      row.t_compute_s = t_compute;
      row.t_comm_s = t_comm;
      row.t_max_rank_s = t_max_rank;
      row.qps = qps;
      row.recall_at_k = recall;
      row.gflops = flops / t_total / 1e9;
      row.gbps = bytes / t_total / 1e9;
      row.gpu_name = dev_name[0];
      append_csv_row(opt.csv, row);
      std::printf("[vsearch] appended a row to %s\n", opt.csv.c_str());
    }
    std::fflush(stdout);
  }

  if (reduce_mode) topk_mpi_op_free(&topk_op);
  MPI_CHECK(MPI_Comm_free(&node_comm));
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  // FUNNELED: one OpenMP region, and only its master thread calls MPI.
  int provided = 0;
  MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
  MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN);  // so MPI_CHECK sees errors
  int myid = 0, nproc = 1;
  MPI_CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &myid));
  MPI_CHECK(MPI_Comm_size(MPI_COMM_WORLD, &nproc));
  if (provided < MPI_THREAD_FUNNELED) {
    if (myid == 0) std::fprintf(stderr, "vsearch: MPI provides thread level %d < FUNNELED\n", provided);
    MPI_Abort(MPI_COMM_WORLD, 1);
  }

  Options opt;
  std::string err = parse_options(argc, argv, &opt);
  if (err.empty() && !opt.help && opt.backend == Backend::Gpu && !gpu_backend_available())
    err = "this binary was built without CUDA: use --backend cpu";
  if (!err.empty() || opt.help) {
    // Every rank parsed the same command line, so all of them stop here.
    if (myid == 0) {
      if (!err.empty()) std::fprintf(stderr, "vsearch: %s\n\n", err.c_str());
      std::fputs(usage().c_str(), err.empty() ? stdout : stderr);
    }
    MPI_Finalize();
    return err.empty() ? 0 : 2;
  }

  int rc = 0;
  try {
    rc = run(opt, myid, nproc);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[vsearch] rank %d: %s\n", myid, e.what());
    std::fflush(stderr);
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  MPI_Finalize();
  return rc;
}
