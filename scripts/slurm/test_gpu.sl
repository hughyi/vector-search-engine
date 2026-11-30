#!/bin/bash
# Single-GPU tests on one A100 (test numbers as in docs/testing.md):
#   bin/tests/test_search_gpu   tests 1, 3, 4 and edge cases on generated data
#   bin/tests/sift_recall       test 6 on SIFT1M (skipped if data/sift1m is missing;
#                               bash scripts/data/download_sift1m.sh on a login node)
#
# Submit from the repo root:  sbatch scripts/slurm/test_gpu.sl
#SBATCH --job-name=vs-test-gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --partition=gpu
#SBATCH --gpus-per-task=1
#SBATCH --constraint=a100-40gb
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.out
#SBATCH -A anakano_429

module purge
module load usc
module load cuda
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
# cpus-per-task threads for the OpenMP CPU reference that the tests compare against
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

source scripts/slurm/job_header.sh
echo "nvcc: $(nvcc --version | tail -n 1)"
echo "host compiler: $(g++ --version | head -n 1)"

make -j 4 gpu-tests
make test-gpu
