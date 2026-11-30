#!/bin/bash
# Two nodes, one MPI rank per node, two GPUs per rank (4 GPUs): rank-per-node.
# [CSCI596: pi3.cu] one MPI rank per node, one OpenMP thread per GPU.
#
# Submit from the repo root; engine flags follow the script name:
#   sbatch scripts/slurm/vsearch_2node.sl --base ... --query ... --k 10
#SBATCH --job-name=vs-2n4g
#SBATCH --nodes=2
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

# [CSCI596: hmd lecture] one core per OpenMP thread; --bind-to none.
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

source scripts/slurm/job_header.sh
[ -x bin/vsearch ] || { echo "bin/vsearch is missing: run 'make vsearch' on a login node first" >&2; exit 1; }
mpirun --bind-to none -n "$SLURM_NTASKS" ./bin/vsearch --mode rank-per-node --gpus-per-rank 2 "$@"
