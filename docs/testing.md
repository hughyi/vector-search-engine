# Correctness tests

Every result list is ordered by **(distance, id)**: ties between equally distant vectors go to the smaller id. Because of that, the answer does not depend on the chunk size, the number of GPUs or the order in which partial results are merged, and each test below has one exact expected answer.

`make test` runs the CPU tests on any machine. `make test-gpu` runs the GPU tests; on Discovery, `sbatch scripts/slurm/gpu_all.sl` runs them, then the timings, on any recent GPU. The code refers to the tests by these numbers.

| # | Test | Status |
| --- | --- | --- |
| 1 | Random data (100 queries, 10,000 vectors, 128 dimensions, k = 10): GPU kernel v0 returns the same ids as the CPU search, distances within 10<sup>-4</sup> | passes on an NVIDIA A40: 100 of 100 rows, largest relative distance error 5.1 × 10<sup>-7</sup> |
| 2 | Kernels v1 and v2 match v0; v3 and v4 (matrix-multiplication form) reach recall ≥ 0.999 against the CPU search | not yet |
| 3 | Top-k kernels t1 and t2 return the same ids as t0 | t0 passes against a CPU sort on an A40 (30 of 30 tiles); t1 and t2 not yet |
| 4 | Bit-identical results for any chunk and batch size | passes on an A40 (7 of 7 shapes, plus exact ties and large batches) |
| 5 | Same ids and distances on 1 GPU, 2 GPUs, 2 ranks and 2 nodes | passes with the CPU backend on one machine; GPU and two-node runs written |
| 6 | SIFT1M: recall@10 = 1.0 against the ground truth that ships with it | passes on an A40: 1.0 on all 10,000 queries counting ties (0.99944 plain id overlap) |
| 7 | `MPI_Gather` and the custom `MPI_Op` merge give the same results | passes with the CPU backend on one machine; GPU run written |

"Written" means the test exists and is waiting for its first run on a GPU.

Tests 5 and 7 run the whole engine several times on the same data, split in different ways, and compare the output files byte for byte (`tests/test_engine.sh`). With `--backend cpu`, where each shard is searched by the CPU reference, they run on any machine with MPI; `sbatch scripts/slurm/test_engine.sl` runs them on GPUs.

## Why test 6 counts ties

SIFT vectors contain whole numbers, so two database vectors can be at exactly the same distance from a query. The ground truth file breaks those ties differently from our (distance, id) rule. Because of that, even the exact CPU search scores 0.9994 on plain id-overlap recall (first 1,000 queries), although every result it returns is correct.

Test 6 therefore counts a returned vector as correct when its distance is at most the ground truth's 10th distance. Both numbers are printed: the tie-aware one is asserted, and the plain one is the figure to compare with FAISS and published results.

## Checked on CPU

`make test` also checks the parts everything else builds on:

- [x] File formats, reading one part of a file at a 64-bit offset (including an 11 GB sparse file), detection of corrupted files
- [x] The CPU search against an independent serial sort; identical results for any thread count; ties; k larger than the database
- [x] Merging the top-k lists of several parts, including ties across parts
- [x] Near ties: a float version of v0 passes test 1 exactly, and swaps of nearly equal neighbours are told apart from real id bugs
- [x] The data tool (`bin/bintool`): converting SIFT1M files, cropping across read blocks, and rejecting bad rows, NaN values and wrong sizes without leaving a file behind
- [x] E1: every point sits in exactly one cell list; the cell-list recall and the scanned fractions equal a direct count; the parallel pair histogram equals a serial double loop; uniform data in 2, 3 and 5 dimensions comes out as 2, 3 and 5 dimensions (within 15%) with both dimension estimates
- [x] E6 (IVF): k-means finds well-separated clusters and survives empty ones; every vector sits once in the list of its nearest centroid; with every list probed the search returns exactly the CPU reference; recall never drops as more lists are probed
- [x] Figures: the Amdahl fit and the Karp-Flatt metric give back the serial fraction of exact Amdahl data; CSV reading; the SVG writer

`make test-gpu` also checks that E1's GPU pair histogram equals the CPU one count for count (`tests/test_e1_gpu.cu`); it passes on an A40.
