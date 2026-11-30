# Distributed GPU Vector Search Engine

CSCI 596 final project (USC, Fall 2026). Exact k-nearest-neighbour search over
large sets of float vectors, written in C++/CUDA + MPI + OpenMP and run on USC
CARC Discovery (A100 nodes, 2 GPUs per node). The database is split into
shards across GPUs and nodes. Queries are broadcast, each GPU searches its own
shard, and only the top-k results travel back to be merged.

The guiding idea is that molecular dynamics finds neighbours with cell lists
and spatial decomposition, and vector search is the same problem in 128+
dimensions. This project tests which parts of the MD toolbox survive that move.

> **Status: Phase 0.** Scaffold, file I/O, CPU reference search, tests, Slurm
> templates and SIFT1M data scripts are in place. The single-GPU search arrives
> in Phase 1 and the distributed engine in Phase 2. There are no performance
> results yet.

## Build and test

On Discovery (login node, from the repo root):

```bash
module purge; module load usc; module load cuda
bash scripts/check_env.sh 2>&1 | tee logs/check_env.txt   # verify the environment
make test                                                  # CPU tests
sbatch scripts/slurm/env_check.sl                          # GPU node: nvcc+MPI+OpenMP+cuBLAS check
```

On a laptop, only the CPU parts build. macOS needs GCC for OpenMP:
`make test CXX=g++-16`.

## Data

```bash
bash scripts/data/download_sift1m.sh      # -> /scratch1/$USER/vsearch-data/sift1m/
```

This writes `base.fbin` (1M x 128), `query.fbin` (10K x 128), `learn.fbin`
(100K x 128) and `gt.ibin` (10K x 100 true neighbour ids). It also links `./data`
to the data directory. Files use the big-ann `fbin`/`ibin` format: a `uint32 n`
and `uint32 d` header, then the values row-major. The tools are
`scripts/data/fvecs_to_bin.py`, `crop_bin.py` (subsets) and `bin_info.py` (check a file).

## Running jobs

Submit from the repo root (Slurm writes to `logs/`). Engine flags go after the
script name, so scaling runs need no edits:

| Script | Shape | Engine mode |
| --- | --- | --- |
| `scripts/slurm/vsearch_1node.sl` | 1 node x 1 rank x 2 GPUs | `rank-per-node` |
| `scripts/slurm/vsearch_2node.sl` | 2 nodes x 1 rank x 2 GPUs | `rank-per-node` |
| `scripts/slurm/vsearch_rank_per_gpu.sl` | 1 rank per GPU (`--nodes=2` for 2 nodes) | `rank-per-gpu` |
| `scripts/slurm/env_check.sl` | 1 node x 2 GPUs | toolchain check |

## Layout

```
include/   common.h (checks, timers, shard_range), io.h, topk_merge.h, cpu_ref.h
src/       io.cpp, cpu_ref.cpp                 (kernels, search_gpu, engine: Phases 1-2)
tests/     test_io, test_cpu_ref (test 1 harness), test_topk_merge, test_data_scripts.sh, hello_gpu.cu
scripts/   check_env.sh, slurm/*.sl, data/*.py|sh
bench/results/   CSV results (one row per run)
docs/figures/    plots
```

## Course concepts used (filled in as each phase lands)

| Course concept | Where |
| --- | --- |
| Offset decomposition (`pi3.cu`: `offset = (NUM_DEVICE*myid + mpid)*nbin`) | [`shard_range`](include/common.h#L158), shard reads by `fseeko` in [`read_bin_rows`](src/io.cpp#L161) |
| Last block takes the remainder (`pdf.cu`) | [`shard_range`](include/common.h#L158) |
| Data privatization (`hpi.c`, `hmd.c`) | per-thread heaps in [`cpu_knn`](src/cpu_ref.cpp#L25) |
| Padding against false sharing | [`Timings`](include/common.h#L100) is `alignas(64)` |
| Order-invariant results | (dist, id) total order in [`result_less`](include/topk_merge.h#L35) |
| Validation against serial code (`hmd`) | [`tests/test_cpu_ref.cpp`](tests/test_cpu_ref.cpp) |
| MapReduce (top-k = map, merge = reduce) | [`merge_topk_lists`](include/topk_merge.h#L53) |
| One rank per node, one OpenMP thread per GPU (`pi3.cu`) | [`tests/hello_gpu.cu`](tests/hello_gpu.cu), [`vsearch_1node.sl`](scripts/slurm/vsearch_1node.sl) |
| `mpirun -bind-to none`, `--cpus-per-task` (`hmd`) | all scripts in [`scripts/slurm/`](scripts/slurm/) |
