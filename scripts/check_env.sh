#!/bin/bash
# Checks the Discovery environment this project assumes (modules, nvcc, MPI,
# account, A100 constraints, scratch space). Run on a login node from the repo
# root and share the output:
#   bash scripts/check_env.sh 2>&1 | tee logs/check_env.txt
# Then check a GPU node with:  sbatch scripts/slurm/env_check.sl
# Nothing here changes any state; every check prints what it found.

section() { echo; echo "=== $*"; }

section "modules (module purge; module load usc; module load cuda)"
module purge
module load usc
module load cuda
module list 2>&1

section "compilers and MPI"
for t in nvcc g++ mpicc mpicxx mpirun python3; do
  printf '%-8s %s\n' "$t" "$(command -v "$t" || echo 'NOT FOUND')"
done
nvcc --version 2>&1 | tail -n 2
g++ --version 2>&1 | head -n 1
mpirun --version 2>&1 | head -n 1
echo "OPENMPI_ROOT=${OPENMPI_ROOT:-<unset>}"
if [ -n "${OPENMPI_ROOT:-}" ]; then
  ls -l "$OPENMPI_ROOT/include/mpi.h" "$OPENMPI_ROOT"/lib/libmpi.so 2>&1
fi
echo "mpicxx include dirs: $(mpicxx --showme:incdirs 2>&1)"
echo "mpicxx lib dirs:     $(mpicxx --showme:libdirs 2>&1)"
CUDA_ROOT=$(dirname "$(dirname "$(command -v nvcc)")" 2>/dev/null)
echo "CUDA root: $CUDA_ROOT"
ls "$CUDA_ROOT"/lib64/libcublas.so "$CUDA_ROOT"/lib64/libcurand.so 2>&1
ls -d "$CUDA_ROOT"/include/cub "$CUDA_ROOT"/include/thrust 2>&1

section "python (numpy for the data scripts; FAISS/plots come later in conda)"
python3 -c 'import sys, numpy; print(sys.version.split()[0], "numpy", numpy.__version__)' 2>&1
module avail conda 2>&1 | grep -i -E 'conda|mamba' | head -n 5

section "account, partitions, A100 constraints"
sacctmgr -n show assoc user="$USER" format=account%20,partition%15 2>&1 | sort -u
sinfo -p gpu -o '%f' -h 2>&1 | tr ',' '\n' | sort -u | grep -i -E 'a100|a40|l40|v100|p100' | tr '\n' ' '; echo
sinfo -p debug -o '%N %G %f' -h 2>&1 | head -n 5
echo "--- noderes -c -g (first 30 lines)"
noderes -c -g 2>&1 | head -n 30

section "storage"
myquota 2>&1 | head -n 30
ls -ld "/scratch1/$USER" 2>&1
df -h "/scratch1/$USER" 2>&1 | tail -n 1

section "network (SIFT1M download source; prints the file size)"
curl -sI --max-time 20 ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz 2>&1 | grep -i -E 'content-length' || echo "cannot reach ftp.irisa.fr from this node"
