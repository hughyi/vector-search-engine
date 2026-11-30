# Distributed GPU Vector Search

**Exact k-nearest-neighbour search across GPUs and nodes, built from the parallel molecular-dynamics toolbox.**

C++/CUDA · MPI · OpenMP · cuBLAS — on USC CARC Discovery (NVIDIA A100, 2 GPUs per node)

<p align="center">
  <img src="docs/figures/overview.svg" width="100%"
       alt="Left: a molecular-dynamics cell list, where each atom scans the 27 uniform cells around it. Right: vector search with data-adaptive IVF cells, where a query scans only the few cells nearest to it.">
</p>

> [!NOTE]
> **Status: Phase 0 (foundations) is complete.** File I/O, the CPU reference search, top-k merging, the test suite, Slurm job scripts and the SIFT1M data pipeline are in place and pass on CPU. The CUDA search arrives in Phase 1 and the MPI + OpenMP engine in Phase 2. There are no performance numbers yet; every number that appears here will trace to a CSV in [`bench/results/`](bench/results/).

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

Each result list is ordered by **(distance, id)**, so ties break the same way whatever the chunk size, GPU count or merge order. That makes "1 GPU = 2 GPUs = 2 nodes" a test with an exact answer. `make test` runs:

- [x] File formats, shard reads at 64-bit offsets (including an 11 GB sparse file), corrupted-file detection
- [x] CPU reference against an independent serial sort; identical for any thread count; ties; k > N
- [x] Merging per-shard top-k lists, including ties across shards
- [x] Kernel test harness: a float stand-in for the first GPU kernel passes exactly, and near-tie swaps are told apart from real id bugs
- [x] Python data converters cross-checked against the C++ readers
- [ ] GPU kernels against the CPU reference (Phases 1, 3)
- [ ] Same results for any chunk and batch size; recall@10 = 1.0 on SIFT1M (Phase 1)
- [ ] Same results on 1 GPU, 2 GPUs and 2 ranks × 2 GPUs (Phase 2)
- [ ] `MPI_Gather` and the custom `MPI_Op` agree (Phase 7)

## Roadmap

- [x] **0** — Foundations: I/O, CPU reference, tests, Slurm scripts, SIFT1M pipeline
- [ ] **1** — Single-GPU search: v0 distance kernel, t0 top-k, chunked tiles
- [ ] **2** — Distributed engine: MPI + OpenMP, 1 node × 2 GPUs, then 2 nodes
- [ ] **3** — Kernels v1–v3, FAISS baseline, E2
- [ ] **4** — E1: cell lists in high dimensions
- [ ] **5** — Demo: text and image search over COCO with CLIP embeddings
- [ ] **6** — Warp- and block-level top-k, fp16, Nsight profiling, roofline, E3
- [ ] **7** — DEEP scaling (E4, E5), two CUDA streams, custom `MPI_Op`, rank-per-GPU mode
- [ ] **8** — The embedding space rendered as atoms in OVITO
- [ ] **9** — IVF index and E6

## Build and run

On Discovery, from a login node:

```bash
git clone git@github.com:hughyi/vector-search-engine.git && cd vector-search-engine
module purge; module load usc; module load cuda

make test                               # CPU test suite
bash scripts/check_env.sh               # checks modules, nvcc, MPI, account, scratch space
sbatch scripts/slurm/env_check.sl       # on a GPU node: MPI + OpenMP + CUDA + cuBLAS check
bash scripts/data/download_sift1m.sh    # SIFT1M → /scratch1/$USER/vsearch-data, linked as ./data
```

On a laptop only the CPU parts build. macOS needs GCC for OpenMP: `make test CXX=g++-16`.

Submit jobs from the repo root. Engine flags go after the script name, so scaling runs need no edits or recompiling:

| Job script | Shape | Engine mode |
| --- | --- | --- |
| [`vsearch_1node.sl`](scripts/slurm/vsearch_1node.sl) | 1 node × 1 rank × 2 GPUs | rank-per-node (default) |
| [`vsearch_2node.sl`](scripts/slurm/vsearch_2node.sl) | 2 nodes × 1 rank × 2 GPUs | rank-per-node |
| [`vsearch_rank_per_gpu.sl`](scripts/slurm/vsearch_rank_per_gpu.sl) | 1 rank per GPU | rank-per-gpu |
| [`env_check.sl`](scripts/slurm/env_check.sl) | 1 node × 2 GPUs | toolchain check |

**Data.** Vectors are stored as `fbin`/`ibin`: a `uint32 n`, a `uint32 d`, then n·d float32 or int32 values, row-major. [`scripts/data/`](scripts/data/) converts SIFT1M from `fvecs`/`ivecs`, crops subsets (`crop_bin.py`) and sanity-checks files (`bin_info.py`).

## Course concepts in the code

This is a CSCI 596 project, and the course's parallel-computing patterns appear in the code where they are used, tagged `[CSCI596: ...]` in comments.

| Course concept | Where it is used |
| --- | --- |
| Offset decomposition (`pi3.cu`: `offset = (NUM_DEVICE*myid + mpid)*nbin`) | [`shard_range`](include/common.h#L158); each rank seeks straight to its shard in [`read_bin_rows`](src/io.cpp#L163) |
| Last block takes the remainder (`pdf.cu`) | [`shard_range`](include/common.h#L158) |
| Data privatization (`hpi.c`, `hmd.c`) | per-thread heaps in [`cpu_knn`](src/cpu_ref.cpp#L25) |
| Padding against false sharing | [`Timings`](include/common.h#L100) is one 64-byte cache line |
| Order-invariant results | the (distance, id) order in [`result_less`](include/topk_merge.h#L35) |
| MapReduce: per-shard top-k is the map, merging is the reduce | [`merge_topk_lists`](include/topk_merge.h#L53) |
| Validation against the serial code (`hmd`) | [`tests/test_cpu_ref.cpp`](tests/test_cpu_ref.cpp) |
| One MPI rank per node, one OpenMP thread per GPU (`pi3.cu`) | [`hello_gpu.cu`](tests/hello_gpu.cu#L59), [`vsearch_1node.sl`](scripts/slurm/vsearch_1node.sl) |
| Node-local rank via `MPI_Comm_split_type` (fix for `hypi_setdevice.cu`) | [`hello_gpu.cu`](tests/hello_gpu.cu#L40), [`vsearch_rank_per_gpu.sl`](scripts/slurm/vsearch_rank_per_gpu.sl) |
| `mpirun -bind-to none`, `--cpus-per-task` (`hmd`) | every script in [`scripts/slurm/`](scripts/slurm/) |

More rows arrive with each phase: the `pdf.cu` 2D grid in kernel v0, grid-stride loops, `__constant__` memory, `atomicAdd` histograms (E1), the `lmd.c` linked-list cells (E1, IVF), and strong/weak scaling efficiency (E4, E5).

## Repository layout

```
include/        common.h · io.h · topk_merge.h · cpu_ref.h
src/            io.cpp · cpu_ref.cpp          (kernels, search_gpu, engine: Phases 1–2)
tests/          C++ tests, data-script test, hello_gpu.cu toolchain check
scripts/        check_env.sh · slurm/ job scripts · data/ download and conversion
viz/            figure scripts (overview_figure.py draws the figure above)
bench/results/  one CSV row per run
docs/figures/   figures used here
```

---

<sub>CSCI 596: Scientific Computing and Visualization · University of Southern California · Fall 2026</sub>
