# Distributed GPU Vector Search

**Exact k-nearest-neighbour search across GPUs and nodes, built from the parallel molecular-dynamics toolbox.**

C++/CUDA · MPI · OpenMP · cuBLAS — on USC CARC Discovery (NVIDIA A100, 2 GPUs per node)

<p align="center">
  <img src="docs/figures/overview.svg" width="100%"
       alt="Left: a molecular-dynamics cell list, where each atom scans the 27 uniform cells around it. Right: vector search with data-adaptive IVF cells, where a query scans only the few cells nearest to it.">
</p>

> [!NOTE]
> **Status.** The CPU foundations (file I/O, the CPU reference search, top-k merging, Slurm scripts, the SIFT1M pipeline) are done and tested. The single-GPU search (distance kernel v0, top-k t0) and its tests are written but have not run on a GPU yet. Next is the MPI + OpenMP engine. There are no performance numbers yet; every number that appears here will trace to a CSV in [`bench/results/`](bench/results/).

## The idea

A molecular-dynamics code finds each atom's neighbours with a **cell list**: it cuts space into cells at least as wide as the cutoff, so an atom only scans the 27 cells around it. The retrieval layer of an AI system (the "R" in RAG) asks the same question — *which k stored vectors are closest to this one?* — in 128 to 768 dimensions.

This project tests which parts of the MD toolbox survive that jump:

| Step | Molecular dynamics (3D) | Vector search (d = 128) | Tested by |
| --- | --- | --- | --- |
| Find neighbours | uniform cell list, 27 cells | uniform cells should collapse: 3<sup>128</sup> ≈ 10<sup>61</sup> neighbour cells, nearly all empty, and distances concentrate. Data-adaptive cells (IVF) should not | E1, E6 |
| Split the work | spatial decomposition across ranks | shard the database across GPUs and nodes | E4, E5 |
| Combine results | global reductions (`MPI_Allreduce`) | merge per-shard top-k lists (`MPI_Gather`, or a custom `MPI_Op`) | E4 |

On top of that, the CUDA kernels are optimized one step at a time (v0 → v4), compared with FAISS, and the remaining gap is explained with a roofline (E2, E3). All of this is hypothesis until the experiments below have run.

## How it works

Queries are broadcast, each GPU searches only its own shard, and only top-k lists travel back.

```mermaid
flowchart LR
    Q[("queries")] --> B["rank 0 reads the queries<br/>MPI_Bcast to all ranks"]
    B --> N0
    B --> N1
    subgraph N0["node 0 · MPI rank 0"]
        direction TB
        G00["OpenMP thread 0 → GPU 0<br/>searches shard 0"]
        G01["OpenMP thread 1 → GPU 1<br/>searches shard 1"]
    end
    subgraph N1["node 1 · MPI rank 1"]
        direction TB
        G10["OpenMP thread 0 → GPU 0<br/>searches shard 2"]
        G11["OpenMP thread 1 → GPU 1<br/>searches shard 3"]
    end
    N0 --> R["top-k per query<br/>MPI_Gather or custom MPI_Op"]
    N1 --> R
    R --> M["rank 0 merges<br/>ids · distances · recall"]
```

Shard *s* starts at row `s · ⌊N / shards⌋`, and the last shard takes the remainder. Each rank reads only its own rows from disk. On one GPU, the full query × database distance matrix never exists; the search walks it in tiles and keeps a running top-k:

```
for each query batch Q:
    best ← (+∞, −1) for every query
    for each database chunk X:                  # last chunk takes the remainder
        D    ← ‖q − x‖² for all q ∈ Q, x ∈ X     # distance kernel v0 … v4
        cand ← k smallest per row of D          # top-k kernel t0 … t2
        best ← merge(best, cand)                # ids shifted by the chunk offset
```

### The optimization ladder

Every version stays in the code behind a command-line flag, because the ladder itself is a result.

| Stage | Version | Design |
| --- | --- | --- |
| Distance | v0 | one thread per (query, vector) pair on a 2D grid |
|  | v1 | shared-memory tiling |
|  | v2 | register blocking: each thread computes a small block of outputs |
|  | v3 | GEMM form ‖q‖² + ‖x‖² − 2 q·x, with cuBLAS |
|  | v4 | v3 in fp16 on tensor cores, fp32 accumulation |
| Top-k | t0 | CUB segmented sort (baseline) |
|  | t1 | one warp per row, warp-shuffle bitonic merge |
|  | t2 | one block per row, shared-memory bitonic sort |

## Experiments

| | Question | Data |
| --- | --- | --- |
| **E1** | Where do uniform cell lists break down as dimension grows? | uniform [0,1]<sup>d</sup>, d = 2 … 128 |
| **E2** | How much does each kernel step buy, and how close does it get to FAISS? | SIFT1M, 1 GPU |
| **E3** | Which top-k kernel wins at k = 1, 10, 100? | SIFT1M |
| **E4** | Strong scaling, 1 → 4 GPUs | DEEP, 10M vectors |
| **E5** | Weak scaling, 1 → 4 GPUs | DEEP subset or synthetic |
| **E6** | IVF: recall vs speed, and load imbalance across GPUs | SIFT1M, DEEP |

Every run appends one row to a CSV (timings split into compute and communication, QPS, recall, GFLOP/s, GPU model), and every plot is drawn from those CSVs.

## Correctness first

Each result list is ordered by **(distance, id)**, so ties break the same way whatever the chunk size, GPU count or merge order. That makes "1 GPU = 2 GPUs = 2 nodes" a test with an exact answer. The numbered tests, as the code refers to them:

| # | Test | Status |
| --- | --- | --- |
| 1 | Random data (100 queries, 10,000 vectors, d = 128, k = 10): kernel v0 returns the CPU reference's ids, distances within 10<sup>−4</sup> | CPU side passes; GPU side written |
| 2 | Kernels v1 and v2 match v0; v3 and v4 (GEMM form) reach recall ≥ 0.999 against the CPU reference | not yet |
| 3 | Top-k kernels t1 and t2 return the same ids as t0 | t0 vs a CPU sort written; t1, t2 not yet |
| 4 | Bit-identical results for any chunk and batch size | written |
| 5 | Same ids on 1 GPU, 2 GPUs and 2 ranks × 2 GPUs | not yet |
| 6 | SIFT1M: recall@10 = 1.0 against the provided ground truth | written |
| 7 | `MPI_Gather` and the custom `MPI_Op` merge give the same results | not yet |

"Written" means the test exists and waits for its first run on a GPU. On test 6: SIFT vectors are integer-valued, so exact distance ties are real, and the ground truth breaks them differently from our (distance, id) order. Even the exact CPU search scores 0.9994 on plain id-overlap recall (first 1,000 queries). The test therefore counts a result as correct when its distance is at most the ground truth's 10th distance, and both numbers are reported.

Below the numbered tests, `make test` also checks the foundations on CPU:

- [x] File formats, shard reads at 64-bit offsets (including an 11 GB sparse file), corrupted-file detection
- [x] CPU reference against an independent serial sort; identical for any thread count; ties; k > N
- [x] Merging per-shard top-k lists, including ties across shards
- [x] Near-tie handling: a float stand-in for v0 passes test 1 exactly, and near-tie swaps are told apart from real id bugs
- [x] Python data converters cross-checked against the C++ readers

## Roadmap

**Minimum** — a complete project on its own

- [x] Foundations: I/O, CPU reference, tests, Slurm scripts, SIFT1M pipeline
- [ ] Single-GPU search: v0 distance kernel, t0 top-k, chunked tiles *(written, first GPU run pending)*
- [ ] Distributed engine: MPI + OpenMP, 1 node × 2 GPUs, then 2 nodes
- [ ] Kernels v1–v3, FAISS baseline, E2
- [ ] E1: cell lists in high dimensions
- [ ] Demo: text and image search over COCO with CLIP embeddings

**Target**

- [ ] Warp- and block-level top-k, fp16 kernel, Nsight profiling, roofline, E3
- [ ] DEEP scaling (E4, E5), two CUDA streams, custom `MPI_Op`, rank-per-GPU mode
- [ ] The embedding space rendered as atoms in OVITO

**Stretch**

- [ ] IVF index and E6

## Build and run

On Discovery, from a login node:

```bash
git clone git@github.com:hughyi/vector-search-engine.git && cd vector-search-engine
module purge; module load usc; module load cuda

make test                               # CPU test suite
bash scripts/check_env.sh               # checks modules, nvcc, MPI, account, scratch space
sbatch scripts/slurm/env_check.sl       # on a GPU node: MPI + OpenMP + CUDA + cuBLAS check
bash scripts/data/download_sift1m.sh    # SIFT1M → /scratch1/$USER/vsearch-data, linked as ./data
sbatch scripts/slurm/test_gpu.sl        # GPU tests on one A100 (make test-gpu), incl. SIFT1M recall
```

On a laptop only the CPU parts build. macOS needs GCC for OpenMP: `make test CXX=g++-16`.

Submit jobs from the repo root. Engine flags go after the script name, so scaling runs need no edits or recompiling:

| Job script | Shape | Engine mode |
| --- | --- | --- |
| [`vsearch_1node.sl`](scripts/slurm/vsearch_1node.sl) | 1 node × 1 rank × 2 GPUs | rank-per-node (default) |
| [`vsearch_2node.sl`](scripts/slurm/vsearch_2node.sl) | 2 nodes × 1 rank × 2 GPUs | rank-per-node |
| [`vsearch_rank_per_gpu.sl`](scripts/slurm/vsearch_rank_per_gpu.sl) | 1 rank per GPU | rank-per-gpu |
| [`env_check.sl`](scripts/slurm/env_check.sl) | 1 node × 2 GPUs | toolchain check |
| [`test_gpu.sl`](scripts/slurm/test_gpu.sl) | 1 node × 1 GPU | GPU tests |

**Data.** Vectors are stored as `fbin`/`ibin`: a `uint32 n`, a `uint32 d`, then n·d float32 or int32 values, row-major. [`scripts/data/`](scripts/data/) converts SIFT1M from `fvecs`/`ivecs`, crops subsets (`crop_bin.py`) and sanity-checks files (`bin_info.py`).

## Course concepts in the code

This is a CSCI 596 project, and the course's parallel-computing patterns appear in the code where they are used, tagged `[CSCI596: ...]` in comments.

| Course concept | Where it is used |
| --- | --- |
| Offset decomposition (`pi3.cu`: `offset = (NUM_DEVICE*myid + mpid)*nbin`) | [`shard_range`](include/common.h#L158); each rank seeks straight to its shard in [`read_bin_rows`](src/io.cpp#L163) |
| Last block takes the remainder (`pdf.cu`) | [`shard_range`](include/common.h#L158), the blocks of [kernel v0](src/kernels/distance.cu#L48), the last database chunk in [`search_gpu`](src/search_gpu.cu#L237) |
| Block decomposition + thread interleaving on a 2D grid (`pdf.cu`) | distance [kernel v0](src/kernels/distance.cu#L42): `blockIdx.x` over queries, `blockIdx.y` over database rows |
| `__constant__` memory + `cudaMemcpyToSymbol` (`pdf.cu`) | the vector dimension in [`c_dim`](src/kernels/distance.cu#L21) |
| Grid-stride loops (`pi.cu`: `i += nthreads*nblocks`) | [norms](src/kernels/norms.cu#L9) and the [top-k helper kernels](src/kernels/topk.cu#L30) |
| Data privatization (`hpi.c`, `hmd.c`) | per-thread heaps in [`cpu_knn`](src/cpu_ref.cpp#L25) |
| Padding against false sharing | [`Timings`](include/common.h#L100) is one 64-byte cache line |
| Order-invariant results | the (distance, id) order in [`result_less`](include/topk_merge.h#L35) |
| MapReduce: per-shard top-k is the map, merging is the reduce | [`merge_topk_lists`](include/topk_merge.h#L53) |
| Validation against the serial code (`hmd`) | [`tests/test_cpu_ref.cpp`](tests/test_cpu_ref.cpp) |
| One MPI rank per node, one OpenMP thread per GPU (`pi3.cu`) | [`hello_gpu.cu`](tests/hello_gpu.cu#L59), [`vsearch_1node.sl`](scripts/slurm/vsearch_1node.sl) |
| Node-local rank via `MPI_Comm_split_type` (fix for `hypi_setdevice.cu`) | [`hello_gpu.cu`](tests/hello_gpu.cu#L40), [`vsearch_rank_per_gpu.sl`](scripts/slurm/vsearch_rank_per_gpu.sl) |
| `mpirun -bind-to none`, `--cpus-per-task` (`hmd`) | every script in [`scripts/slurm/`](scripts/slurm/) |

Still to come: one OpenMP region around the whole engine (`hmdm.c`), `MPI_Bcast`/`MPI_Gather` and a custom `MPI_Op`, `atomicAdd` histograms (E1), the `lmd.c` linked-list cells (E1, IVF), and strong/weak scaling efficiency (E4, E5).

## Repository layout

```
include/        common.h · io.h · topk_merge.h · cpu_ref.h · search_gpu.h
src/            io.cpp · cpu_ref.cpp · search_gpu.cu · kernels/ (norms, distance, top-k)
tests/          CPU tests, GPU tests (test_search_gpu, sift_recall), hello_gpu.cu toolchain check
scripts/        check_env.sh · slurm/ job scripts · data/ download and conversion
viz/            figure scripts (overview_figure.py draws the figure above)
bench/results/  one CSV row per run
docs/figures/   figures used here
```

---

<sub>CSCI 596: Scientific Computing and Visualization · University of Southern California · Fall 2026</sub>
