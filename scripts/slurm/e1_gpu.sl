#!/bin/bash
# E1 on one GPU: the CUDA pair-distance histogram (pdf.cu in d dimensions)
# must equal the CPU histogram count for count; then the pair-distance
# measurements again with 100,000 points (5e9 pairs per data set, ten times
# the laptop run), which lets the dimension estimates reach further.
#
#   sbatch scripts/slurm/e1_gpu.sl
#
# SIFT1M is included when data/sift1m/base.fbin exists.
#SBATCH --job-name=vs-e1-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --partition=gpu
#SBATCH --gpus-per-task=1
#SBATCH --constraint=a100-40gb
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH -A anakano_429

module purge
module load usc
module load cuda
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}

source scripts/slurm/job_header.sh
make -j 4 e1-gpu bin/tests/test_e1_gpu

echo "== GPU histogram vs CPU histogram"
./bin/tests/test_e1_gpu
./bin/e1_dim_gpu --uniform --device gpu --check --dims 2,8,32,128 --seeds 596 \
  --out "${TMPDIR:-/tmp}/e1_check_$SLURM_JOB_ID"

echo "== 100,000 points on the GPU"
out=bench/results/e1_gpu_n100k
rm -f ${out}_pairs.csv ${out}_pair_hist.csv ${out}_local_dim.csv
./bin/e1_dim_gpu --uniform --device gpu --n 100000 --seeds 596 --out $out
if [ -f data/sift1m/base.fbin ]; then
  ./bin/e1_dim_gpu --data data/sift1m/base.fbin --name SIFT1M --device gpu --n 100000 --seeds 596 --out $out
fi
