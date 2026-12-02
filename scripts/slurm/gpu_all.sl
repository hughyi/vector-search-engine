#!/bin/bash
# Everything that needs a GPU, in one job, so the queue is waited for once:
#   1. the GPU correctness tests (make test-gpu: the search against the CPU
#      reference, E1's GPU pair histogram, SIFT1M recall)
#   2. SIFT1M on one GPU with each implemented kernel -> $OUT_DIR/e2_gpu.csv
#   3. if the job has two GPUs, the same on both (1 -> 2 GPUs)
# Correctness comes first: a failed test stops the job before any timing.
#
# Any GPU of compute capability 8.0 or newer works (A100, A40, L40S): the
# script builds for the GPU it gets, so the type can be left open to shorten
# the wait. Pin the type for timings that go into the report.
#   sbatch scripts/slurm/gpu_all.sl                           # 1 GPU, any recent type
#   sbatch --gpus-per-task=2 scripts/slurm/gpu_all.sl         # also 1 -> 2 GPUs
#   sbatch --constraint=a100-40gb scripts/slurm/gpu_all.sl    # on an A100
#   KERNELS="v0 v1" sbatch scripts/slurm/gpu_all.sl           # once more kernels exist
#
# Needs data/sift1m (bash scripts/data/download_sift1m.sh on a login node).
#SBATCH --job-name=vs-gpu-all
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --partition=gpu
#SBATCH --gpus-per-task=1
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH -A anakano_429

module purge
module load usc
module load cuda
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
# threads for the OpenMP CPU reference that the tests compare against
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

source scripts/slurm/job_header.sh

SIFT_DIR=${SIFT_DIR:-data/sift1m}
OUT_DIR=${OUT_DIR:-bench/results}
KERNELS=${KERNELS:-v0}

# Build for this GPU: A100 = sm_80, A40 = sm_86, L40S = sm_89. Separate build
# folders per architecture, so objects for another GPU are never reused.
CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d '. ' || true)
case "$CAP" in
  8*|9*) ARCH=sm_$CAP ;;
  "") ARCH=sm_80; echo "could not read the compute capability; building for sm_80 (A100)" ;;
  *) echo "this GPU has compute capability $CAP; the project needs 8.0 or newer (A100, A40, L40S)" >&2; exit 1 ;;
esac
BIN=bin-$ARCH
MK="ARCH=$ARCH BUILD=build-$ARCH BIN=$BIN SIFT_DIR=$SIFT_DIR"
echo "building for $ARCH into $BIN/"
make -j "$SLURM_CPUS_PER_TASK" $MK gpu-tests vsearch

echo "=== 1. correctness"
make $MK test-gpu

[ -f "$SIFT_DIR/base.fbin" ] || { echo "$SIFT_DIR is missing: no timings (bash scripts/data/download_sift1m.sh)" >&2; exit 1; }
NGPU=$(nvidia-smi -L | wc -l)
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)
echo "=== 2. SIFT1M timings on $NGPU x $GPU_NAME, kernels: $KERNELS"
for kv in $KERNELS; do
  for g in 1 2; do
    [ "$g" -le "$NGPU" ] || continue
    echo "== kernel $kv, $g GPU(s)"
    mpirun --bind-to none -n 1 "./$BIN/vsearch" --mode rank-per-node --gpus-per-rank "$g" --kernel "$kv" \
      --base "$SIFT_DIR/base.fbin" --query "$SIFT_DIR/query.fbin" --gt "$SIFT_DIR/gt.ibin" --k 10 \
      --repeat 3 --warmup 1 --csv "$OUT_DIR/e2_gpu.csv" --experiment E2 --dataset sift1m \
      --label "$kv-${g}gpu"
  done
done
echo "=== done $(date '+%Y-%m-%d %H:%M:%S')"
