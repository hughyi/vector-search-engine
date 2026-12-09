# Course concepts in the code

The course's parallel-computing patterns appear in the code where they are used, tagged `[CSCI596: ...]` in comments.

| Course concept | Where it is used |
| --- | --- |
| Offset decomposition (`pi3.cu`: `offset = (NUM_DEVICE*myid + mpid)*nbin`) | [`shard_range`](../include/common.h#L158); each process reads only its own part of the file in [`read_bin_rows`](../src/io.cpp#L163) |
| Last block takes the remainder (`pdf.cu`) | [`shard_range`](../include/common.h#L158), the blocks of [kernel v0](../src/kernels/distance.cu#L48), the last database chunk in [`search_gpu`](../src/search_gpu.cu#L237) |
| Block decomposition and thread interleaving on a 2D grid (`pdf.cu`) | distance [kernel v0](../src/kernels/distance.cu#L42): `blockIdx.x` over queries, `blockIdx.y` over database rows; E1's [pair-distance histogram](../e1/pair_dist_hist.cu#L26), `pdf.cu` itself taken to d dimensions |
| Race condition fixed with `atomicAdd` (`pdf.cu` histogram) | the bins of E1's [pair-distance histogram](../e1/pair_dist_hist.cu#L41) |
| `__constant__` memory and `cudaMemcpyToSymbol` (`pdf.cu`) | the vector dimension in [`c_dim`](../src/kernels/distance.cu#L21) and in the [E1 histogram](../e1/pair_dist_hist.cu#L18) |
| Linked-list cell method (`lmd.c`: `head[]`, `lscl[]`) | E1's [cell list in d dimensions](../e1/cells.cpp#L75), over the occupied cells only because `head[]` would need m<sup>d</sup> entries; the [IVF lists](../src/ivf/ivf.cpp#L27), built as `head`/`next` linked lists and then copied into one array |
| Data re-ordering for locality (Optimizing MD lecture) | the [IVF lists](../src/ivf/ivf.cpp#L42) store their vectors contiguously, so a scan reads memory in order |
| Grid-stride loops (`pi.cu`: `i += nthreads*nblocks`) | [norms](../src/kernels/norms.cu#L9) and the [top-k helper kernels](../src/kernels/topk.cu#L30) |
| Data privatization (`hpi.c`, `hmd.c`) | per-thread heaps in [`cpu_knn`](../src/cpu_ref.cpp#L25), per-thread result buffers in the [engine](../src/engine.cpp#L235), per-thread histograms in E1's [CPU pair histogram](../e1/pairs.cpp#L21), per-thread centroid sums in [k-means](../src/ivf/kmeans.cpp#L72) |
| OpenMP `reduction` clause (`hpi.c`) | E1's [per-query recall sums](../e1/cells.cpp#L165) |
| Padding against false sharing | [`Timings`](../include/common.h#L100) and the engine's [thread clocks](../src/engine.cpp#L60) fill one 64-byte cache line each |
| Order-invariant results | the (distance, id) order in [`result_less`](../include/topk_merge.h#L35) |
| MapReduce: each part's top-k is the map, merging is the reduce | [`merge_topk_lists`](../include/topk_merge.h#L53), [in the engine](../src/engine.cpp#L282) |
| Validation against the serial code (`hmd`) | [`tests/test_cpu_ref.cpp`](../tests/test_cpu_ref.cpp); the GPU pair histogram must equal the CPU one count for count ([`tests/test_e1_gpu.cu`](../tests/test_e1_gpu.cu)) |
| Strong and weak scaling, Amdahl's law, Karp-Flatt metric | [`scale_cpu.sl`](../scripts/slurm/scale_cpu.sl) and the fit in [`viz/analysis.h`](../viz/analysis.h#L69) |
| One MPI process per node, one OpenMP thread per GPU, `cudaSetDevice(tid)` (`pi3.cu`) | the engine's [device choice](../src/engine.cpp#L106) and [shards](../src/engine.cpp#L217), [`vsearch_1node.sl`](../scripts/slurm/vsearch_1node.sl) |
| Node-local rank via `MPI_Comm_split_type` (fix for `hypi_setdevice.cu`) | [rank-per-gpu mode](../src/engine.cpp#L112), [`vsearch_rank_per_gpu.sl`](../scripts/slurm/vsearch_rank_per_gpu.sl) |
| One OpenMP parallel region for the whole run, synchronized with `barrier`/`master` (`hmdm.c`) | [the engine's main loop](../src/engine.cpp#L207) |
| `MPI_Bcast`, `MPI_Gather`, `MPI_Reduce` with a user-defined `MPI_Op` | [query broadcast](../src/engine.cpp#L266), [result gather or reduce](../src/engine.cpp#L304), [the top-k `MPI_Op`](../include/mpi_topk_op.h#L3), slowest rank by [`MPI_MAX`](../src/engine.cpp#L342) |
| Compute and communication time reported separately ("CPU & COMT", `hmd`) | [engine report](../src/engine.cpp#L383) |
| Parameters as command-line flags (`hmdarg.c`) | [`options.h`](../include/options.h#L3) |
| Theoretical peak performance | [`gpu_peak`](../include/shard_searcher.h#L39), printed for every GPU at start |
| `mpirun -bind-to none`, `--cpus-per-task` (`hmd`) | every script in [`scripts/slurm/`](../scripts/slurm/), spelled `--bind-to none` (Open MPI 5 misreads the single dash) |
