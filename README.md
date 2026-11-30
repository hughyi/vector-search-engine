# Distributed GPU Vector Search

A search engine that finds the most similar items in a database of millions of vectors, with the work split across several GPUs and computers. Written from scratch in C++/CUDA, MPI and OpenMP for USC's CSCI 596 (Scientific Computing and Visualization) and run on the university's Discovery cluster with NVIDIA A100 GPUs.

> [!NOTE]
> **Work in progress.** The single-GPU search is written and waiting for its first run on a GPU. The multi-GPU engine is next. There are no performance numbers yet.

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

The optimization steps measured in E2 are a straightforward kernel (v0), shared-memory tiling (v1), register blocking (v2), the distance rewritten as a matrix multiplication with cuBLAS (v3), and v3 in half precision on tensor cores (v4). Every version stays in the code behind a command-line flag.

There is also a demo: search COCO images by text or by example image using CLIP embeddings, with the embedding space rendered like atoms in OVITO.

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
```

`scripts/check_env.sh` and `scripts/slurm/env_check.sl` check the toolchain, and [`scripts/slurm/`](scripts/slurm/) has job scripts for one node, two nodes and one process per GPU. On a laptop only the CPU parts build (on macOS: `make test CXX=g++-16`).

## Course concepts in the code

The course's parallel-computing patterns appear in the code where they are used, tagged `[CSCI596: ...]` in comments.

| Course concept | Where it is used |
| --- | --- |
| Offset decomposition (`pi3.cu`: `offset = (NUM_DEVICE*myid + mpid)*nbin`) | [`shard_range`](include/common.h#L158); each process reads only its own part of the file in [`read_bin_rows`](src/io.cpp#L163) |
| Last block takes the remainder (`pdf.cu`) | [`shard_range`](include/common.h#L158), the blocks of [kernel v0](src/kernels/distance.cu#L48), the last database chunk in [`search_gpu`](src/search_gpu.cu#L237) |
| Block decomposition and thread interleaving on a 2D grid (`pdf.cu`) | distance [kernel v0](src/kernels/distance.cu#L42): `blockIdx.x` over queries, `blockIdx.y` over database rows |
| `__constant__` memory and `cudaMemcpyToSymbol` (`pdf.cu`) | the vector dimension in [`c_dim`](src/kernels/distance.cu#L21) |
| Grid-stride loops (`pi.cu`: `i += nthreads*nblocks`) | [norms](src/kernels/norms.cu#L9) and the [top-k helper kernels](src/kernels/topk.cu#L30) |
| Data privatization (`hpi.c`, `hmd.c`) | per-thread heaps in [`cpu_knn`](src/cpu_ref.cpp#L25) |
| Padding against false sharing | [`Timings`](include/common.h#L100) fills exactly one 64-byte cache line |
| Order-invariant results | the (distance, id) order in [`result_less`](include/topk_merge.h#L35) |
| MapReduce: each part's top-k is the map, merging is the reduce | [`merge_topk_lists`](include/topk_merge.h#L53) |
| Validation against the serial code (`hmd`) | [`tests/test_cpu_ref.cpp`](tests/test_cpu_ref.cpp) |
| One MPI process per node, one OpenMP thread per GPU (`pi3.cu`) | [`hello_gpu.cu`](tests/hello_gpu.cu#L59), [`vsearch_1node.sl`](scripts/slurm/vsearch_1node.sl) |
| Node-local rank via `MPI_Comm_split_type` (fix for `hypi_setdevice.cu`) | [`hello_gpu.cu`](tests/hello_gpu.cu#L40), [`vsearch_rank_per_gpu.sl`](scripts/slurm/vsearch_rank_per_gpu.sl) |
| `mpirun -bind-to none`, `--cpus-per-task` (`hmd`) | every script in [`scripts/slurm/`](scripts/slurm/) |

---

<sub>CSCI 596: Scientific Computing and Visualization · University of Southern California · Fall 2026</sub>
