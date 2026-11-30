// hello_gpu.cu -- toolchain check: MPI + OpenMP + CUDA + cuBLAS in one binary,
// laid out like the engine's rank-per-node mode.
//
// [CSCI596: pi3.cu] one MPI rank per node, one OpenMP thread per GPU,
// cudaSetDevice(tid). Also prints the node-local rank from MPI_Comm_split_type
// (what rank-per-gpu mode will use) and runs a tiny atomicAdd kernel, which
// fails with "no kernel image" if ARCH does not match the GPU.
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <mpi.h>
#include <omp.h>

#include <cstdio>
#include <cstdlib>

#include "common.h"

// [CSCI596: pdf.cu atomicAdd] every thread increments one counter; without
// the atomic this is a race and the count comes out short.
__global__ void count_threads(int* counter) { atomicAdd(counter, 1); }

int main(int argc, char** argv) {
  // FUNNELED: the engine opens one OpenMP region and makes MPI calls only from
  // the master thread, so this is the thread level it needs.
  int provided = 0;
  MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
  MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN);  // so MPI_CHECK sees errors
  int myid = 0, nproc = 1;
  MPI_CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &myid));
  MPI_CHECK(MPI_Comm_size(MPI_COMM_WORLD, &nproc));
  if (provided < MPI_THREAD_FUNNELED) {
    if (myid == 0) std::fprintf(stderr, "MPI provides thread level %d < MPI_THREAD_FUNNELED\n", provided);
    MPI_Abort(MPI_COMM_WORLD, 1);
  }

  // [CSCI596: communicators, hypi_setdevice.cu] Ranks that share a node get a
  // node-local rank 0, 1, ... however mpirun places them; rank-per-gpu mode
  // uses it as the device id.
  MPI_Comm node_comm;
  MPI_CHECK(MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node_comm));
  int local_rank = 0, local_size = 1;
  MPI_CHECK(MPI_Comm_rank(node_comm, &local_rank));
  MPI_CHECK(MPI_Comm_size(node_comm, &local_size));

  char host[MPI_MAX_PROCESSOR_NAME];
  int len = 0;
  MPI_CHECK(MPI_Get_processor_name(host, &len));
  int ndev = 0;
  CUDA_CHECK(cudaGetDeviceCount(&ndev));
  const char* cvd = std::getenv("CUDA_VISIBLE_DEVICES");
  std::printf("rank %d/%d on %s: node-local rank %d/%d, %d visible GPU(s), CUDA_VISIBLE_DEVICES=%s\n",
              myid, nproc, host, local_rank, local_size, ndev, cvd ? cvd : "<unset>");
  std::fflush(stdout);

  // [CSCI596: hpi.c reduction clause] each thread counts its own failures in
  // a private copy; OpenMP sums them at the end of the region.
  int failures = 0;
  omp_set_num_threads(ndev);
  #pragma omp parallel reduction(+ : failures)
  {
    const int tid = omp_get_thread_num();
    CUDA_CHECK(cudaSetDevice(tid));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, tid));

    int* d_counter = nullptr;
    CUDA_CHECK(cudaMalloc(&d_counter, sizeof(int)));
    CUDA_CHECK(cudaMemset(d_counter, 0, sizeof(int)));
    count_threads<<<4, 64>>>(d_counter);
    CUDA_CHECK_LAUNCH();
    int h_counter = 0;
    CUDA_CHECK(cudaMemcpy(&h_counter, d_counter, sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_counter));

    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    int cublas_version = 0;
    CUBLAS_CHECK(cublasGetVersion(handle, &cublas_version));
    CUBLAS_CHECK(cublasDestroy(handle));

    if (h_counter != 4 * 64) ++failures;
    #pragma omp critical
    std::printf("  rank %d thread %d -> device %d: %s (cc %d.%d, %d SMs, %.1f GB, PCI %02x:%02x) "
                "kernel %s, cuBLAS %d\n",
                myid, tid, tid, prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                prop.totalGlobalMem / 1e9, prop.pciBusID, prop.pciDeviceID,
                h_counter == 4 * 64 ? "OK" : "WRONG COUNT", cublas_version);
  }

  int total_failures = 0;  // [CSCI596: MPI global operations]
  MPI_CHECK(MPI_Reduce(&failures, &total_failures, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD));
  if (myid == 0)
    std::printf("hello_gpu: %s\n", total_failures == 0 ? "OK" : "FAILED");
  MPI_CHECK(MPI_Comm_free(&node_comm));
  MPI_Finalize();
  return total_failures == 0 ? 0 : 1;
}
