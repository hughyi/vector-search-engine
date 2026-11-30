# Sourced by every job script: records where and on what the job runs, so
# each log in logs/ carries its own context (nodes, GPUs, git commit).
echo "=== job ${SLURM_JOB_ID:-?} (${SLURM_JOB_NAME:-?}) started $(date '+%Y-%m-%d %H:%M:%S')"
echo "nodes: $(scontrol show hostnames "${SLURM_JOB_NODELIST:-}" 2>/dev/null | tr '\n' ' ')"
echo "ntasks=${SLURM_NTASKS:-?} cpus-per-task=${SLURM_CPUS_PER_TASK:-?} git=$(git rev-parse --short HEAD 2>/dev/null || echo none)"
nvidia-smi --query-gpu=index,name,memory.total,pci.bus_id --format=csv,noheader || true
# GPUs each rank will see. rank-per-node expects 2 per rank; under mpirun,
# rank-per-gpu ranks on one node may all see both GPUs (the hypi_setdevice.cu
# placement problem), which is why that mode picks the GPU by node-local rank.
mpirun -bind-to none -n "${SLURM_NTASKS:-1}" bash -c \
  'echo "rank ${OMPI_COMM_WORLD_RANK:-?} on $(hostname): CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"'
echo "==="
