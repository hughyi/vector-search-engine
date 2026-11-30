#!/bin/bash
# Phase 0 toolchain check on a GPU node, in the rank-per-node shape:
#   1. builds bin/hello_gpu with nvcc + MPI + OpenMP + cuBLAS (the course's compile line)
#   2. runs it: one OpenMP thread per GPU, cudaSetDevice(tid), a small kernel and a cuBLAS handle
#   3. builds and runs the CPU tests with the compute node's compiler
#
# Submit from the repo root:  sbatch scripts/slurm/env_check.sl
# Two nodes:                  sbatch --nodes=2 scripts/slurm/env_check.sl
#SBATCH --job-name=vs-envcheck
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --partition=gpu
#SBATCH --gpus-per-task=2
#SBATCH --constraint=a100-40gb
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x-%j.out
#SBATCH -A anakano_429

module purge
module load usc
module load cuda
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

source scripts/slurm/job_header.sh
module list 2>&1
echo "nvcc: $(nvcc --version | tail -n 1)"
echo "host compiler: $(g++ --version | head -n 1)"
echo "OPENMPI_ROOT=${OPENMPI_ROOT:-<unset>}"

make hello
mpirun -bind-to none -n "$SLURM_NTASKS" ./bin/hello_gpu

make test
