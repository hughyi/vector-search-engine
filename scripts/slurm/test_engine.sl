#!/bin/bash
# Correctness tests 5 and 7 on GPUs (docs/testing.md): the engine must give
# byte-identical results on 1 GPU, 2 GPUs in one rank, 2 ranks of 1 GPU,
# with MPI_Gather or the custom MPI_Op, and for other tile sizes. On two
# nodes it adds the cross-node cases. Then one full SIFT1M run with recall.
#
#   sbatch scripts/slurm/test_engine.sl              # one node
#   sbatch --nodes=2 scripts/slurm/test_engine.sl    # also across two nodes
#
# Needs data/sift1m (bash scripts/data/download_sift1m.sh on a login node).
#
# GPUs are requested per node, not per task, so every rank on a node sees
# both GPUs and the engine chooses (rank-per-node: thread tid -> GPU tid;
# rank-per-gpu: node-local rank -> GPU).
#SBATCH --job-name=vs-test-engine
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=2
#SBATCH --partition=gpu
#SBATCH --gpus-per-node=2
#SBATCH --constraint=a100-40gb
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.out
#SBATCH -A anakano_429

module purge
module load usc
module load cuda
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

source scripts/slurm/job_header.sh
make -j 4 vsearch
[ -f data/sift1m/base.fbin ] || { echo "data/sift1m is missing: run bash scripts/data/download_sift1m.sh" >&2; exit 1; }

bash tests/test_engine.sh ./bin/vsearch gpu data/sift1m/base.fbin data/sift1m/query.fbin 199999 1000

echo "== full SIFT1M, one rank, two GPUs"
mpirun --bind-to none -n 1 ./bin/vsearch --mode rank-per-node --gpus-per-rank 2 \
  --base data/sift1m/base.fbin --query data/sift1m/query.fbin --gt data/sift1m/gt.ibin \
  --k 10 --chunk 262144 --repeat 3 --warmup 1
