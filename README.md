# Distributed GPU Vector Search

**Do the HPC techniques of CSCI 596 still work for AI?** We wrote a vector search engine from scratch in C++/CUDA with MPI and OpenMP and tested the course's molecular-dynamics methods on it.

**[Try the demo](https://hughyi.github.io/vector-search-engine/demo/image-search.html)**: pick a photo and see the five most similar ones that our engine finds among COCO images.

<p align="center">
  <img src="docs/figures/overview.svg" width="100%"
       alt="Left: a molecular-dynamics cell list, where each atom scans the 27 uniform cells around it. Right: vector search with data-adaptive cells, where a query scans only the few cells nearest to it.">
</p>
<p align="center"><sub>Left: molecular dynamics checks the 27 cells around an atom. Right: IVF (inverted file) draws the cells around the data, and a query scans only the few nearest.</sub></p>

## The idea

AI systems turn documents and photos into **vectors**, lists of a few hundred numbers in which similar things get similar numbers. Retrieval, the "R" in RAG, then comes down to one task: **find the k vectors closest to a query.** Molecular dynamics solves the same problem when it finds the atoms near each atom, so we tested its two main tools:

- **Cell lists** (results 1 to 3): search only the cells near a query instead of every vector.
- **Spatial decomposition** (result 4): split the database so that each processor searches its own part. Our engine does exact search this way, with one MPI rank per node and one OpenMP thread per GPU. Only each part's k best results travel; the database never moves.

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

## Results

The measurements are stored as CSV files in [`bench/results/`](bench/results/).

### 1. The uniform cell grid fails in high dimensions

We put a molecular-dynamics cell grid (4 cells per axis) over random points. From 5 to 7 dimensions on, a query's own cell misses most of its 10 nearest neighbours. Adding the neighbouring cells finds them, but from 11 to 16 dimensions (10<sup>4</sup> to 10<sup>6</sup> points) there are more cells to check than points to compare. AI vectors have hundreds of dimensions.

<img src="docs/figures/e1_cells.svg" width="820" alt="Left: the share of true neighbours found in the query's own cell falls below one half at 5 to 7 dimensions. Right: the number of neighbour cells grows exponentially and passes 10^4, 10^5 and 10^6 points at d = 11, 13 and 16.">

### 2. Real data uses far fewer dimensions than it has

In D dimensions, doubling the search radius multiplies the neighbours found by 2<sup>D</sup>, so counting neighbours gives the dimension the data really uses. Two standard estimates on 10,000-point samples:

| Data | Numbers per vector | Behaves like |
| --- | --- | --- |
| Random points (a check) | 8 | 7.0 to 7.1 dimensions |
| Random points | 128 | 52 to 57 dimensions |
| **SIFT1M** (image descriptors) | **128** | **9 to 19 dimensions** |

Random points read low (points near the cube's edges have fewer neighbours, and 10,000 samples are too few to show 128 dimensions). SIFT1M, measured the same way, lies close to a low-dimensional surface, so cells can still work if they follow the data.

### 3. Cells shaped by the data work

We built IVF on the CPU: k-means places 1,024 cells around SIFT1M (1 million vectors, 1,000 queries), and each query scans only its nearest cells. Scanning 16 cells compares a query with **1.7% of the database and finds 92% of its true 10 nearest neighbours, 53 times faster** than comparing everything on the same CPU (Apple M4 Pro, 14 threads). Scanning 3.4% finds 98%.

<img src="docs/figures/e6_ivf.svg" width="560" alt="Recall at 10 against the share of the database scanned, for 256 and 1024 lists: recall rises from about 0.4 at 0.1 percent to 0.92 at 1.7 percent and 0.98 at 3.4 percent with 1024 lists.">

The cells are uneven (4 to 4,186 vectors). Giving each of 16 processors whole cells, as each owns a region in parallel molecular dynamics, sends a query to fewer processors, but the busiest one does 12 to 36% more work than average, against 9 to 11% when the rows are split evenly.

### 4. Spatial decomposition carries over, and the parts barely talk

Exact search of all 1 million SIFT1M vectors on Discovery. The answer is the same however the database is split (ties go to the smaller id), and the GPU finds the exact 10 nearest neighbours of all 10,000 queries ([tests](docs/testing.md)).

| Hardware | Queries per second |
| --- | --- |
| 1 CPU core | 9.4 |
| 1 node, 16 CPU cores | 127 |
| 4 nodes, 64 CPU cores | 379 |
| 1 NVIDIA A40 GPU | 859 |
| 2 NVIDIA A40 GPUs | 1,717 |

- **Two GPUs are 2.00 times faster than one.** Communication takes 0.2 ms of 5.8 s.
- **16 cores are 13.5 times faster than one** (84% efficiency, strong and weak scaling alike). Amdahl's law fits a 1.4% serial fraction, yet the truly serial steps (sending the queries, gathering and merging the results) take under 1 ms of a 4 s run: the cores slow each other down (with the same work per core, 16 cores take 19% longer than one).
- **Across nodes, the slowest node sets the pace.** A 2-node job that got one older Intel node beside an AMD node was no faster than one node: the faster node waited 2.3 s of 4.1 s.

<img src="docs/figures/scaling.svg" width="820" alt="Left: speedup on one node rises to 13.5 at 16 cores, close to the ideal line, with an Amdahl fit of 1.41% serial fraction. Right: strong and weak efficiency both stay above 0.92 up to 8 cores and reach 0.84 at 16.">

Neither side is tuned yet: the CPU runs a plain reference loop (AMD EPYC 7542 nodes; the 4-node run also had two EPYC 7513), and the GPU runs our simplest kernel at 0.6% of the A40's peak (220 of 37,400 GFLOP/s). Faster kernels (shared-memory tiles, then cuBLAS matrix multiplication) are the next step.

## Takeaways

1. **Keep the cell idea, drop the uniform grid.** Searching only nearby cells is still what makes search fast, but in hundreds of dimensions the cells must follow the data. This works because real data uses far fewer dimensions than it has.
2. **Spatial decomposition is easier than in molecular dynamics.** A query's distance to a vector needs only that vector, so the parts never exchange boundary atoms and only short top-k lists travel. What limits scaling is load balance, not communication: the slowest processor sets the pace.
3. **For RAG systems:** exact search grows by adding GPUs, and beyond that, cells shaped by the data find most neighbours for a small fraction of the work, which is why vector search libraries use them.

## Run it

```bash
module purge; module load usc; module load cuda   # on Discovery
make test                                 # CPU tests (on macOS: make test CXX=g++-16)
bash scripts/data/download_sift1m.sh      # SIFT1M, converted by bin/bintool
make e1 e6 figures
bash e1/run_e1.sh && bash e6/run_e6.sh    # results 1 to 3 on the CPU
bin/figures                               # docs/figures/*.svg from bench/results/*.csv
sbatch scripts/slurm/gpu_all.sl           # GPU tests and timings in one job
sbatch scripts/slurm/scale_cpu.sl         # scaling; repeat with --nodes=2 and --nodes=4
bash demo/run_demo.sh                     # demo at http://127.0.0.1:8741/ (macOS: CXX=g++-16)
```

The [demo](https://hughyi.github.io/vector-search-engine/demo/image-search.html) searches COCO photos by photo with CLIP vectors and the engine's two-shard search; [demo/README.md](demo/README.md) runs it with live text search on your own computer. [docs/course-concepts.md](docs/course-concepts.md) links each course concept to the code that uses it.

---

<sub>CSCI 596: Scientific Computing and Visualization · University of Southern California · Fall 2026</sub>
