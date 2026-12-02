# Distributed GPU Vector Search

A search engine that finds the most similar items in a database of millions of vectors, with the work split across several GPUs and computers. Written from scratch in C++/CUDA, MPI and OpenMP for USC's CSCI 596 (Scientific Computing and Visualization) and run on the university's Discovery cluster with NVIDIA A100 GPUs.

> [!NOTE]
> **Work in progress.** The single-GPU search and the multi-GPU engine are written. The engine's MPI and OpenMP side already gives identical results however the database is split, tested with a CPU stand-in for the GPUs; nothing has run on a GPU yet, so there are no performance numbers yet. The first experiment (E1) is done on the CPU.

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

What we expect, and what the experiments will test:

1. **Cell lists stop working.** Even with two slices per axis, a 128-dimensional grid has 2<sup>128</sup> ≈ 10<sup>38</sup> boxes, so almost all are empty, and every point has 3<sup>128</sup> ≈ 10<sup>61</sup> neighbouring boxes. Distances between random points also become nearly equal. Real data should escape this because its points lie near a much lower-dimensional surface (its intrinsic dimension), which is why search libraries can use cells shaped by the data (k-means clusters, called IVF) instead of a grid.
2. **Splitting the work still works.** Giving each GPU a part of the database and merging small result lists should scale the way splitting space across processors does in a simulation.
3. **The speed can be explained.** We build the GPU search one optimization at a time, compare it with FAISS (Meta's vector search library), and explain the remaining gap from the hardware's limits with a roofline model.

## Experiments

| | Question | Data |
| --- | --- | --- |
| **E1** | At what dimension do cell lists break down, and how many dimensions does real data actually use? | random points in 2 to 128 dimensions; SIFT1M, DEEP, CLIP |
| **E2** | How much does each GPU optimization speed up the search, and how close do we get to FAISS? | SIFT1M: 1 million image descriptors, 128 numbers each |
| **E3** | Which way of picking the k best results on a GPU is fastest? | SIFT1M |
| **E4** | Does a fixed search get faster with 1, 2 and 4 GPUs, and which serial part limits it (Amdahl's law)? | DEEP: 10 million vectors |
| **E5** | Does the time stay flat when data and GPUs grow together? | DEEP or generated data |
| **E6** | How much accuracy do data-shaped cells (IVF) trade for speed, and do uneven clusters slow some GPUs down? | SIFT1M, DEEP |

**E1 result: with up to a million points, cell lists fail by 16 dimensions.** We put a grid of cells over uniform random points, as a molecular-dynamics cell list does, and searched it for each query's 10 nearest neighbours, from 2 to 128 dimensions (C++ with OpenMP, [`e1/`](e1/)).

- Searching only the query's own cell finds fewer than half of the true neighbours from 5 to 10 dimensions on, depending on the number of points and cells.
- Searching the neighbouring cells as well finds them longer (below half only from d = 14, 17 and 20), but the number of neighbouring cells grows exponentially: about 2.5<sup>d</sup> in our grid (3<sup>d</sup> in a periodic box as in MD). From d = 11, 13 and 16 (for 10<sup>4</sup>, 10<sup>5</sup> and 10<sup>6</sup> points) there are more cells to look up than points to compare, so the cell list does at least as much work as checking every point. At 128 dimensions it would pay off only with more than 2.5<sup>128</sup> ≈ 10<sup>51</sup> points.
- Distances become alike: with 10,000 points, the closest point is 0.005 of the farthest one's distance in 2 dimensions and 0.68 in 128.

<img src="docs/figures/e1_cells.png" width="760" alt="Four panels against the dimension: points per occupied cell drop to one; recall of the own-cell search drops below one half between 5 and 10 dimensions; recall of the neighbour-cell search drops later; the neighbour cells outnumber the points at d = 11, 13 and 16.">

Real data uses far fewer dimensions than it has. From 10,000-point samples, SIFT1M's 128 numbers behave like about 9 dimensions by the correlation dimension (how the count of close pairs grows with distance) and about 19 by a nearest-neighbour estimate (Levina-Bickel), against 52 and 57 for uniform 128-dimensional points. The uniform estimates stay below 128 only because 10,000 points are too few to reveal that many dimensions, and SIFT1M's 9 may be held down by the sample size too; a GPU run with 100,000 points will check both. Even so, real data sits close to where grids already fail, which is why vector search uses cells shaped by the data (IVF) instead. DEEP and CLIP are still to be measured. See also the [distance](docs/figures/e1_concentration.png) and [dimension](docs/figures/e1_intrinsic_dim.png) figures; every number comes from `bench/results/e1_*.csv`.

The optimization steps measured in E2 are a straightforward kernel (v0), shared-memory tiling (v1), register blocking (v2), the distance rewritten as a matrix multiplication with cuBLAS (v3), and v3 in half precision on tensor cores (v4). Every version stays in the code behind a command-line flag.

## Demo

The [image-by-example demo](demo/README.md) lets you choose a COCO query photo, compare its five closest matches, and inspect how two CPU shards contributed to the result. Download [the standalone HTML](demo/image-search.html) and open it in a browser. The demo guide also covers live text search and the 16-frame OVITO embedding map.

<p align="center">
  <img src="docs/figures/demo_search.jpg" width="54%" alt="The demo page: a query photo of a lunch box with fruit and broccoli, its closest match, a table of dishes, and five matches that are all food."> <img src="docs/figures/demo_ovito.png" width="44%" alt="The same query in OVITO: every photo is a sphere placed by its vector; the orange query sits among its five green matches.">
</p>

Left: a query photo and the five photos whose vectors are closest to it. Right: the same search drawn in OVITO like atoms, with every photo a sphere placed by its vector (projected to 3D and coloured by cluster), the query in orange and its five matches in green.

## Correct before fast

Every GPU result is checked against a simple CPU search. Ties between equally distant vectors are broken by the smaller id, so the answer is exactly the same however the database is split into chunks, GPUs or computers. That turns "1 GPU gives the same answer as 4 GPUs" into a test with an exact answer. The tests and their status are listed in [docs/testing.md](docs/testing.md).

## Build and run

On Discovery, from a login node:

```bash
git clone git@github.com:hughyi/vector-search-engine.git && cd vector-search-engine
module purge; module load usc; module load cuda
make test                              # CPU tests
bash scripts/data/download_sift1m.sh   # SIFT1M into /scratch1/$USER, linked as ./data
sbatch scripts/slurm/test_gpu.sl       # GPU tests on one A100
sbatch scripts/slurm/test_engine.sl    # the engine: same results on 1 or 2 GPUs and ranks
make vsearch                           # the engine, bin/vsearch
sbatch scripts/slurm/vsearch_1node.sl --base data/sift1m/base.fbin \
       --query data/sift1m/query.fbin --gt data/sift1m/gt.ibin --k 10
```

E1 runs on any machine with OpenMP: `make e1 && bash e1/run_e1.sh` writes `bench/results/e1_*.csv`, and `python3 viz/plots.py` draws the figures from them. `make e1-gpu` builds the GPU version of the pair histogram.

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
