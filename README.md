# Distributed GPU Vector Search

A search engine that finds the most similar items in a database of millions of vectors, with the work split across several GPUs and computers. Written from scratch in C++/CUDA, MPI and OpenMP for USC's CSCI 596 (Scientific Computing and Visualization) and run on the university's Discovery cluster with NVIDIA A100 GPUs.

> [!NOTE]
> **Work in progress.** The single-GPU search and the multi-GPU engine are written. The engine's MPI and OpenMP side already gives identical results however the database is split, tested with a CPU stand-in for the GPUs; nothing has run on a GPU yet (Discovery's GPU queue is long), so there are no performance numbers yet. The first experiment (E1) is done on the CPU, and the scaling experiments will run on CPU nodes.

## What it does

AI systems turn images and text into **vectors**: lists of a few hundred numbers, where similar things get similar numbers. "Find photos like this one" or "find the documents that answer this question" (the retrieval step of RAG) then becomes one question: **given a query vector, which k vectors in the database are closest to it?**

This engine answers that question exactly, by comparing the query with every vector, and it splits the work across GPUs:

```mermaid
flowchart LR
    Q[("queries")] --> B["rank 0 reads the queries<br/>and sends them to every node<br/>(MPI_Bcast)"]
    B --> N0
    B --> N1
    subgraph N0["node 0"]
        direction TB
        G00["GPU 0 searches part 1"]
        G01["GPU 1 searches part 2"]
    end
    subgraph N1["node 1"]
        direction TB
        G10["GPU 0 searches part 3"]
        G11["GPU 1 searches part 4"]
    end
    N0 --> R["each GPU sends back only<br/>its k best per query<br/>(MPI_Gather)"]
    N1 --> R
    R --> M["rank 0 merges them<br/>into the final k nearest"]
```

The database is cut into equal parts, one per GPU. Only the small lists of best results travel between computers, never the database. Inside each GPU the search walks through its part in chunks and keeps the best k found so far, so the full table of query-to-vector distances never has to fit in memory.

## The question behind it

Physics simulations solve the same problem. A molecular-dynamics code has to find the atoms near each atom, and it uses two tricks from this course: a **cell list** (cut space into small boxes, look only in the 27 boxes around an atom) and **spatial decomposition** (give each processor its own region). We want to find out which of these tricks still work when space has 128 dimensions instead of 3.

<p align="center">
  <img src="docs/figures/overview.svg" width="100%"
       alt="Left: a molecular-dynamics cell list, where each atom scans the 27 uniform cells around it. Right: vector search with data-adaptive cells, where a query scans only the few cells nearest to it.">
</p>

Left: the cell list from molecular dynamics. Right: IVF (inverted file), the cells that search libraries such as FAISS shape around the data; a query scans only the few nearest cells. Our engine compares the query with every vector for now, and IVF is a later experiment (E6).

What we expect, and what the experiments will test:

1. **Cell lists stop working.** Even with two slices per axis, a 128-dimensional grid has 2<sup>128</sup> ≈ 10<sup>38</sup> boxes, so almost all are empty, and every point has 3<sup>128</sup> ≈ 10<sup>61</sup> neighbouring boxes. Distances between random points also become nearly equal. Real data should escape this because its points lie near a much lower-dimensional surface (its intrinsic dimension), which is why search libraries can use cells shaped by the data (k-means clusters, called IVF) instead of a grid.
2. **Splitting the work still works.** Giving each GPU a part of the database and merging small result lists should scale the way splitting space across processors does in a simulation. Unlike a simulation, the parts never need each other's data: a query's distance to a vector depends on that vector alone, so no boundary atoms have to be copied between processors.
3. **The speed can be explained.** We build the GPU search one optimization at a time, compare it with FAISS (Meta's vector search library), and explain the remaining gap from the hardware's limits with a roofline model.

## Experiments

| | Question | Data |
| --- | --- | --- |
| **E1** | At what dimension do cell lists break down, and how many dimensions does real data actually use? | random points in 2 to 128 dimensions; SIFT1M, DEEP, CLIP |
| **E2** | How much does each GPU optimization speed up the search, and how close do we get to FAISS? | SIFT1M: 1 million image descriptors, 128 numbers each; one GPU |
| **E3** | Which way of picking the k best results on a GPU is fastest? | SIFT1M; one GPU |
| **E4** | Does a fixed search get faster as the parts multiply, and which serial part limits it (Amdahl's law)? | SIFT1M on CPU nodes: 1 to 16 threads on one node, then 2 and 4 nodes |
| **E5** | Does the time stay flat when data and parts grow together? | SIFT1M subsets, 15,625 vectors per part; CPU nodes |
| **E6** | How much accuracy do data-shaped cells (IVF) trade for speed, and do uneven clusters slow some parts down? | SIFT1M |

The scaling experiments E4 and E5 run on CPU nodes. Discovery's GPU nodes wait too long in the queue for a series of multi-GPU jobs, and the question is how well the work splits, not how fast a GPU is. The engine runs unchanged with a CPU thread in place of each GPU, so the query broadcast, the gather and the merge are the same code. A CPU computes more slowly than a GPU, which makes the serial share look smaller, so we also measure the serial time and use Amdahl's law to estimate the speedup on GPUs. Everything that needs a GPU (the correctness tests and E2) runs in a single one-GPU job.

**E1 result: with up to a million points, cell lists fail by 16 dimensions.** We put a molecular-dynamics cell grid (4 cells per axis) over uniform random points and searched it for each query's 10 nearest neighbours ([`e1/`](e1/), data in `bench/results/e1_*.csv`).

<img src="docs/figures/e1_cells.png" width="760" alt="Left: the share of true neighbours found in the query's own cell falls below one half at 5 to 7 dimensions. Right: the number of neighbour cells grows exponentially and passes 10^4, 10^5 and 10^6 points at d = 11, 13 and 16.">

Searching only the query's own cell misses most true neighbours from 5 to 7 dimensions on. Adding the neighbouring cells finds them, but from 11, 13 and 16 dimensions there are more cells to check than points, so comparing every point is cheaper.

**Real data uses far fewer dimensions than it has.** How fast the number of neighbours grows with distance tells how many dimensions the data really uses: doubling the radius multiplies the neighbours by 2<sup>D</sup> in D dimensions. We measured it in two standard ways (pair counts, and distances to the nearest neighbours) on 10,000-point samples:

| Data | Numbers per vector | Behaves like (pair counts) | Behaves like (nearest neighbours) |
| --- | --- | --- | --- |
| Random points, a check with a known answer | 8 | 7.0 | 7.1 |
| Random points | 128 | 52 | 57 |
| **SIFT1M** | **128** | **9** | **19** |

Random 128-dimensional points come out below 128 only because 10,000 points are too few to show that many dimensions. SIFT1M, measured the same way, behaves like a 9 to 19 dimensional space: its points lie close to a low-dimensional surface. That is why cells shaped by the data (IVF, the right half of the picture above) work where a uniform grid fails.

The optimization steps measured in E2 are a straightforward kernel (v0), shared-memory tiling (v1), register blocking (v2), the distance rewritten as a matrix multiplication with cuBLAS (v3), and v3 in half precision on tensor cores (v4). Every version stays in the code behind a command-line flag.

The [image-by-example demo](demo/README.md) lets you choose a COCO query photo, compare its five closest matches, and inspect how two CPU shards contributed to the result. Download [the standalone HTML](demo/image-search.html) and open it in a browser. The demo guide also covers live text search and the 16-frame OVITO embedding map.

## Correct before fast

Every GPU result is checked against a simple CPU search. Ties between equally distant vectors are broken by the smaller id, so the answer is exactly the same however the database is split into chunks, GPUs or computers. That turns "1 GPU gives the same answer as 4 GPUs" into a test with an exact answer. The tests and their status are listed in [docs/testing.md](docs/testing.md).

## Build and run

On Discovery, from a login node:

```bash
git clone git@github.com:hughyi/vector-search-engine.git && cd vector-search-engine
module purge; module load usc; module load cuda
make test                              # CPU tests
bash scripts/data/download_sift1m.sh   # SIFT1M into /scratch1/$USER, linked as ./data
sbatch scripts/slurm/gpu_all.sl        # GPU tests and SIFT1M timings, one job, any A100/A40/L40S
sbatch scripts/slurm/scale_cpu.sl      # E4/E5 on one CPU node; again with --nodes=2 and --nodes=4
```

E1 runs on any machine with OpenMP: `make e1 && bash e1/run_e1.sh` writes `bench/results/e1_*.csv`. `make e1-gpu` builds the GPU version of the pair histogram.

`bin/vsearch --help` lists the options. `scripts/check_env.sh` and `scripts/slurm/env_check.sl` check the toolchain, and [`scripts/slurm/`](scripts/slurm/) has job scripts for one node, two nodes and one process per GPU. Without a GPU, `make vsearch-cpu` builds the same engine with a CPU stand-in for the GPUs (`--backend cpu`); on macOS add `CXX=g++-16`.

## Course concepts in the code

The course's parallel-computing patterns appear in the code where they are used, tagged `[CSCI596: ...]` in comments.

| Course concept | Where it is used |
| --- | --- |
| Offset decomposition (`pi3.cu`: `offset = (NUM_DEVICE*myid + mpid)*nbin`) | [`shard_range`](include/common.h#L158); each process reads only its own part of the file in [`read_bin_rows`](src/io.cpp#L163) |
| Last block takes the remainder (`pdf.cu`) | [`shard_range`](include/common.h#L158), the blocks of [kernel v0](src/kernels/distance.cu#L48), the last database chunk in [`search_gpu`](src/search_gpu.cu#L237) |
| Block decomposition and thread interleaving on a 2D grid (`pdf.cu`) | distance [kernel v0](src/kernels/distance.cu#L42): `blockIdx.x` over queries, `blockIdx.y` over database rows; E1's [pair-distance histogram](e1/pair_dist_hist.cu#L26), `pdf.cu` itself taken to d dimensions |
| Race condition fixed with `atomicAdd` (`pdf.cu` histogram) | the bins of E1's [pair-distance histogram](e1/pair_dist_hist.cu#L41) |
| `__constant__` memory and `cudaMemcpyToSymbol` (`pdf.cu`) | the vector dimension in [`c_dim`](src/kernels/distance.cu#L21) and in the [E1 histogram](e1/pair_dist_hist.cu#L18) |
| Linked-list cell method (`lmd.c`: `head[]`, `lscl[]`) | E1's [cell list in d dimensions](e1/cells.cpp#L75), over the occupied cells only because `head[]` would need m<sup>d</sup> entries |
| Grid-stride loops (`pi.cu`: `i += nthreads*nblocks`) | [norms](src/kernels/norms.cu#L9) and the [top-k helper kernels](src/kernels/topk.cu#L30) |
| Data privatization (`hpi.c`, `hmd.c`) | per-thread heaps in [`cpu_knn`](src/cpu_ref.cpp#L25), per-thread result buffers in the [engine](src/engine.cpp#L235), per-thread histograms in E1's [CPU pair histogram](e1/pairs.cpp#L21) |
| OpenMP `reduction` clause (`hpi.c`) | E1's [per-query recall sums](e1/cells.cpp#L165) |
| Padding against false sharing | [`Timings`](include/common.h#L100) and the engine's [thread clocks](src/engine.cpp#L60) fill one 64-byte cache line each |
| Order-invariant results | the (distance, id) order in [`result_less`](include/topk_merge.h#L35) |
| MapReduce: each part's top-k is the map, merging is the reduce | [`merge_topk_lists`](include/topk_merge.h#L53), [in the engine](src/engine.cpp#L282) |
| Validation against the serial code (`hmd`) | [`tests/test_cpu_ref.cpp`](tests/test_cpu_ref.cpp); the GPU pair histogram must equal the CPU one count for count ([`tests/test_e1_gpu.cu`](tests/test_e1_gpu.cu)) |
| One MPI process per node, one OpenMP thread per GPU, `cudaSetDevice(tid)` (`pi3.cu`) | the engine's [device choice](src/engine.cpp#L106) and [shards](src/engine.cpp#L217), [`vsearch_1node.sl`](scripts/slurm/vsearch_1node.sl) |
| Node-local rank via `MPI_Comm_split_type` (fix for `hypi_setdevice.cu`) | [rank-per-gpu mode](src/engine.cpp#L112), [`vsearch_rank_per_gpu.sl`](scripts/slurm/vsearch_rank_per_gpu.sl) |
| One OpenMP parallel region for the whole run, synchronized with `barrier`/`master` (`hmdm.c`) | [the engine's main loop](src/engine.cpp#L207) |
| `MPI_Bcast`, `MPI_Gather`, `MPI_Reduce` with a user-defined `MPI_Op` | [query broadcast](src/engine.cpp#L266), [result gather or reduce](src/engine.cpp#L304), [the top-k `MPI_Op`](include/mpi_topk_op.h#L3), slowest rank by [`MPI_MAX`](src/engine.cpp#L342) |
| Compute and communication time reported separately ("CPU & COMT", `hmd`) | [engine report](src/engine.cpp#L383) |
| Parameters as command-line flags (`hmdarg.c`) | [`options.h`](include/options.h#L3) |
| Theoretical peak performance | [`gpu_peak`](include/shard_searcher.h#L39), printed for every GPU at start |
| `mpirun -bind-to none`, `--cpus-per-task` (`hmd`) | every script in [`scripts/slurm/`](scripts/slurm/), spelled `--bind-to none` (Open MPI 5 misreads the single dash) |

---

<sub>CSCI 596: Scientific Computing and Visualization · University of Southern California · Fall 2026</sub>
