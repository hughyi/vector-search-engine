# Distributed GPU Vector Search

We took the high-performance computing techniques of USC's CSCI 596 (MPI, OpenMP, CUDA, and the methods of molecular dynamics) to an AI workload, vector search, to see which of them still work. The project is a search engine written from scratch in C++/CUDA with MPI and OpenMP, and the experiments that test each technique.

**In short:** the uniform cell grid of molecular dynamics fails in high dimensions, its idea works once the cells follow the data, and spatial decomposition carries over almost unchanged.

## What we are doing

AI systems turn documents and photos into **vectors**: lists of a few hundred numbers in which similar things get similar numbers. Answering a question (the retrieval step of RAG) or finding similar photos then starts with one task: **find the k vectors closest to a query.** A molecular-dynamics code solves the same problem when it finds the atoms near each atom, so we tested the course's two tools for it on AI vectors:

- **Cell lists** (results 1 to 3): search only the cells near a query instead of comparing every pair.
- **Spatial decomposition** (result 4): split the database so that each processor searches its own part. Our engine compares the query with every vector (exact search), with one MPI rank per node and one OpenMP thread per GPU. Only short lists of best results travel; the database never moves.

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

<p align="center">
  <img src="docs/figures/overview.svg" width="100%"
       alt="Left: a molecular-dynamics cell list, where each atom scans the 27 uniform cells around it. Right: vector search with data-adaptive cells, where a query scans only the few cells nearest to it.">
</p>

Left: the molecular-dynamics cell list checks the 27 cells around an atom. Right: IVF (inverted file), the cells that search libraries such as FAISS draw around the data; a query scans only the few nearest cells.

## Results

The measurements below are stored as CSV files in [`bench/results/`](bench/results/).

**1. The cell list breaks by 16 dimensions.** We put a molecular-dynamics cell grid (4 cells per axis) over random points and searched it for each query's 10 nearest neighbours. Searching only the query's own cell misses most of them from 5 to 7 dimensions on. Adding the neighbouring cells finds them, but from 11, 13 and 16 dimensions (10<sup>4</sup>, 10<sup>5</sup> and 10<sup>6</sup> points) there are more cells to check than points to compare. AI vectors have hundreds of dimensions.

<img src="docs/figures/e1_cells.svg" width="820" alt="Left: the share of true neighbours found in the query's own cell falls below one half at 5 to 7 dimensions. Right: the number of neighbour cells grows exponentially and passes 10^4, 10^5 and 10^6 points at d = 11, 13 and 16.">

**2. Real data uses far fewer dimensions than it has.** How fast the number of neighbours grows with distance gives the dimension the data really uses: doubling the radius multiplies the neighbours by 2<sup>D</sup> in D dimensions. Measured in two standard ways on 10,000-point samples:

| Data | Numbers per vector | Behaves like (pair counts) | Behaves like (nearest neighbours) |
| --- | --- | --- | --- |
| Random points, a check with a known answer | 8 | 7.0 | 7.1 |
| Random points | 128 | 52 | 57 |
| **SIFT1M** (image descriptors) | **128** | **9** | **19** |

Random points come out somewhat low (points near the edges of the cube have fewer neighbours, and 10,000 points are too few to show 128 dimensions), but SIFT1M, measured the same way, behaves like a 9 to 19 dimensional space: its points lie close to a low-dimensional surface.

**3. Cells shaped by the data work.** We built IVF on the CPU (k-means centroids, one list of vectors per centroid) and searched SIFT1M: 1 million vectors, 1,000 queries. With 1,024 lists, scanning the 16 nearest compares each query with 1.7% of the database and finds 92% of its true 10 nearest neighbours, 53 times faster than comparing everything on the same CPU (an Apple M4 Pro, 14 threads); scanning 3.4% finds 98%.

<img src="docs/figures/e6_ivf.svg" width="560" alt="Recall at 10 against the share of the database scanned, for 256 and 1024 lists: recall rises from about 0.4 at 0.1 percent to 0.92 at 1.7 percent and 0.98 at 3.4 percent with 1024 lists.">

The lists are uneven (4 to 4,186 vectors, 977 on average). Split across 16 parts by rows, as the engine splits the database, the busiest part does 9 to 11% more work than the average. Giving each part whole lists, as each processor owns a region in parallel molecular dynamics, sends a query to fewer parts (1 to 10 of 16 on average when scanning 1 to 16 lists), but the busiest part does 12 to 36% more.

**4. Splitting the work scales, and the parts barely need to talk.** The engine returns identical results however the database is split, because ties between equally distant vectors go to the smaller id, and on the GPU it finds the exact 10 nearest neighbours of all 10,000 SIFT1M queries ([tests](docs/testing.md)). Searching all 1 million SIFT1M vectors on Discovery:

| Hardware | Queries per second |
| --- | --- |
| 1 CPU core | 9.4 |
| 1 node, 16 CPU cores | 127 |
| 4 nodes, 64 CPU cores | 379 |
| 1 NVIDIA A40 GPU | 859 |
| 2 NVIDIA A40 GPUs | 1,717 |

Neither side is tuned yet. The CPU runs our plain reference loop (AMD EPYC 7542 nodes; the 4-node run also had two EPYC 7513). The GPU runs our simplest kernel, which reaches 0.6% of the A40's peak arithmetic rate (220 of 37,400 GFLOP/s); faster kernels (shared-memory tiles, then cuBLAS matrix multiplication) are the next step.

<img src="docs/figures/scaling.svg" width="820" alt="Left: speedup on one node rises to 13.5 at 16 cores, close to the ideal line, with an Amdahl fit of 1.41% serial fraction. Right: strong and weak efficiency both stay above 0.92 up to 8 cores and reach 0.84 at 16.">

- **One node.** 16 cores search 13.5 times faster than one (84% efficiency), and with the work per core fixed, efficiency is also 84%. Amdahl's law fits a serial fraction of 1.4%, but the steps that really are serial (broadcasting the queries, gathering and merging the results) take under 1 ms of a 4 s run. The loss comes from the cores slowing each other down: with the same work per core, 16 cores take 19% longer than one.
- **Two GPUs** are 2.00 times faster than one; communication takes 0.2 ms of 5.8 s.
- **Several nodes: the slowest node sets the pace.** The 2-node job got one AMD node and one older Intel node; the faster node waited 2.3 s of the 4.1 s, so the job was no faster than one node. The 4-node job mixed two AMD models, and its fastest node waited 0.5 s of 1.3 s. Equal parts suit equal processors only, the load-balancing problem of parallel molecular dynamics.

## Why it matters

- **The cell idea carries over; the uniform grid does not.** A cell list pays off when the data's real dimension is low. SIFT1M has 128 numbers per vector but behaves like 9 to 19 dimensions, and cells drawn around its data (IVF) do what a grid cannot.
- **Spatial decomposition carries over more easily than in molecular dynamics.** A query's distance to a vector depends on that vector alone, so the parts never exchange boundary atoms (no atom caching), and only short top-k lists travel (under 1 ms per run). What limits scaling is load balance: the slowest processor sets the pace, and parts that own whole clusters communicate less but balance worse, the same trade-off as in parallel molecular dynamics.
- **The core computation is the one from the course.** Exact search and IVF both come down to computing many query-to-vector distances and keeping the k smallest, the all-pairs pattern of the course's pair-distribution kernel.
- **For RAG systems.** Exact search splits across GPUs with almost no communication, so it grows by adding GPUs. Past that, cells shaped by the data find most of the neighbours for a small fraction of the work, which is why search libraries use them for large collections.

## Run it

```bash
module purge; module load usc; module load cuda   # on Discovery
make test                                 # CPU tests (on macOS: make test CXX=g++-16)
bash scripts/data/download_sift1m.sh      # SIFT1M, converted by bin/bintool
make e1 e6 figures
bash e1/run_e1.sh && bash e6/run_e6.sh    # E1 and E6 on the CPU
bin/figures                               # docs/figures/*.svg from bench/results/*.csv
sbatch scripts/slurm/gpu_all.sl           # GPU tests and timings in one job
sbatch scripts/slurm/scale_cpu.sl         # scaling; repeat with --nodes=2 and --nodes=4
```

The [demo](demo/README.md) searches COCO photos by text or by photo with CLIP vectors. [docs/course-concepts.md](docs/course-concepts.md) links each course concept to the code that uses it.

---

<sub>CSCI 596: Scientific Computing and Visualization · University of Southern California · Fall 2026</sub>
