#!/bin/bash
# One node, one MPI rank, two GPUs: engine mode rank-per-node (the default).
# [CSCI596: pi3.cu] one MPI rank per node, one OpenMP thread per GPU, cudaSetDevice(tid).
#
# Submit from the repo root (logs/ must exist there); engine flags follow the
# script name, so scaling runs need no edits or recompiling [CSCI596: hmdarg.c]:
#   sbatch scripts/slurm/vsearch_1node.sl --base data/sift1m/base.fbin \
#          --query data/sift1m/query.fbin --gt data/sift1m/gt.ibin --k 10 --kernel v0
#SBATCH --job-name=vs-1n2g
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

# [CSCI596: hmd lecture] --cpus-per-task reserves one core per OpenMP thread
# (one thread per GPU); --bind-to none stops mpirun from pinning the rank, and
# with it all of its threads, to a single core.
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

source scripts/slurm/job_header.sh
[ -x bin/vsearch ] || { echo "bin/vsearch is missing: run 'make vsearch' on a login node first" >&2; exit 1; }
mpirun --bind-to none -n "$SLURM_NTASKS" ./bin/vsearch --mode rank-per-node --gpus-per-rank 2 "$@"
