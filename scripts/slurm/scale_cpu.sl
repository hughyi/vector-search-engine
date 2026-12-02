#!/bin/bash
# Strong and weak scaling of the engine (E4, E5) on CPU nodes.
#
# GPU nodes wait too long in the queue, and the question here is about how
# the work is split, not about the GPU. The engine runs unchanged with
# --backend cpu: one OpenMP thread searches one shard, where a GPU would, so
# the query broadcast, the gather and the merge are the same code as on GPUs.
# [CSCI596: pi3.cu offset decomposition, hmd scaling]
#
# Submit once per node count, from the repo root (logs/ must exist):
#   sbatch scripts/slurm/scale_cpu.sl              # 1 node: 1, 2, 4, 8, 16 threads
#   sbatch --nodes=2 scripts/slurm/scale_cpu.sl    # 2 nodes x 16 threads
#   sbatch --nodes=4 scripts/slurm/scale_cpu.sl    # 4 nodes x 16 threads
#
# Strong scaling (E4): all of SIFT1M (1M x 128) and its first 500 queries,
#   so P = 1 ... 64 shards share a fixed amount of work.
# Weak scaling (E5): 15,625 database rows per shard (1M rows at P = 64).
# Rows are appended to $OUT_DIR/e4_strong_cpu.csv and e5_weak_cpu.csv.
# The log names the CPU model of every node: compare runs on the same model
# only (pin one with --constraint if the nodes differ).
#
# Needs data/sift1m (bash scripts/data/download_sift1m.sh on a login node).
#SBATCH --job-name=vs-scale-cpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.out
#SBATCH -A anakano_429

module purge
module load usc
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

source scripts/slurm/job_header.sh
mpirun --bind-to none -n "$SLURM_NTASKS" bash -c \
  'echo "$(hostname): $(lscpu | sed -n "s/^Model name: *//p"), $(nproc) usable cores"'

SIFT_DIR=${SIFT_DIR:-data/sift1m}
OUT_DIR=${OUT_DIR:-bench/results}
NQ=${NQ:-500}
ROWS_PER_SHARD=${ROWS_PER_SHARD:-15625}
NB_MAX=1000000
[ -f "$SIFT_DIR/base.fbin" ] || { echo "$SIFT_DIR is missing: run bash scripts/data/download_sift1m.sh" >&2; exit 1; }
make -s vsearch-cpu

NODES=${SLURM_NNODES:-1}
CORES=${SLURM_CPUS_PER_TASK:-1}
# One node: sweep the threads (OpenMP scaling). More nodes: every core of
# every node (MPI scaling across nodes).
THREADS=""
if [ "$NODES" -eq 1 ]; then
  for t in 1 2 4 8 16 32 64; do [ "$t" -le "$CORES" ] && THREADS="$THREADS $t"; done
else
  THREADS=$CORES
fi

# run EXPERIMENT ROWS THREADS: one engine run, median of 3 after 1 warm-up.
# [CSCI596: hmd lecture] --bind-to none, so the rank's threads use all cores.
run() {
  local exp=$1 rows=$2 t=$3 csv
  csv=$OUT_DIR/$([ "$exp" = E4 ] && echo e4_strong_cpu || echo e5_weak_cpu).csv
  OMP_NUM_THREADS=$t mpirun --bind-to none -n "$SLURM_NTASKS" ./bin/vsearch-cpu --backend cpu \
    --mode rank-per-node --gpus-per-rank "$t" \
    --base "$SIFT_DIR/base.fbin" --max-base "$rows" --query "$SIFT_DIR/query.fbin" --max-query "$NQ" \
    --k 10 --repeat 3 --warmup 1 \
    --csv "$csv" --experiment "$exp" --dataset sift1m --label "cpu-${NODES}n-${t}t"
}

for t in $THREADS; do
  P=$((NODES * t))
  echo "== E4 strong: $NODES node(s) x $t thread(s) = $P shards, $NB_MAX rows"
  run E4 "$NB_MAX" "$t"
  rows=$((ROWS_PER_SHARD * P))
  if [ "$rows" -le "$NB_MAX" ]; then
    echo "== E5 weak: $P shards x $ROWS_PER_SHARD rows = $rows rows"
    run E5 "$rows" "$t"
  else
    echo "== E5 weak: skipped, $rows rows is more than SIFT1M has"
  fi
done
echo "=== done $(date '+%Y-%m-%d %H:%M:%S')"
