#!/bin/bash
# One MPI rank per GPU (2 ranks per node): engine mode rank-per-gpu.
# [CSCI596: hypi_setdevice.cu, communicators] Each rank picks its GPU from its
# node-local rank (MPI_Comm_split_type with MPI_COMM_TYPE_SHARED), so the
# choice is right however mpirun places ranks -- the fix for the
# "ranks 0 & 2 on the same node" problem.
#
# TO VERIFY when rank-per-gpu mode is implemented: mpirun starts its per-node daemons with srun, which may
# inherit --gpus-per-task=1 and leave each node's ranks with ONE visible GPU
# (job_header.sh prints CUDA_VISIBLE_DEVICES per rank). If so, request the GPUs
# per node instead: --gpus-per-node=2 (or --gres=gpu:2) in place of --gpus-per-task=1.
#
# Submit from the repo root. One node by default; for two nodes:
#   sbatch --nodes=2 scripts/slurm/vsearch_rank_per_gpu.sl --base ... --query ...
#SBATCH --job-name=vs-rpg
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=1
#SBATCH --partition=gpu
#SBATCH --gpus-per-task=1
#SBATCH --constraint=a100-40gb
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x-%j.out
#SBATCH -A anakano_429

module purge
module load usc
module load cuda
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

# [CSCI596: hmd lecture] one core per rank; -bind-to none.
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

source scripts/slurm/job_header.sh
[ -x bin/vsearch ] || { echo "bin/vsearch is missing: run 'make vsearch' on a login node first" >&2; exit 1; }
mpirun -bind-to none -n "$SLURM_NTASKS" ./bin/vsearch --mode rank-per-gpu --gpus-per-rank 1 "$@"
