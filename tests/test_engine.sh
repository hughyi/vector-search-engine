#!/bin/bash
# Correctness tests 5 and 7 (docs/testing.md): the engine must return the
# same ids and distances, byte for byte, however the database is split
# (1 or 2 shards per rank, 1 or 2 ranks, 1 or 2 nodes), however the results
# are combined (MPI_Gather or MPI_Reduce with the top-k MPI_Op), and for any
# tile size. [CSCI596: validate the parallel run against the serial one]
#
#   tests/test_engine.sh BINARY BACKEND BASE.fbin QUERY.fbin [MAX_BASE] [MAX_QUERY]
#
# MAX_BASE defaults to an odd number so the last shard takes a remainder.
# Set MPIRUN to change the launcher (default: mpirun --bind-to none). With two
# or more nodes in the Slurm allocation, the cross-node cases run as well.
# With BACKEND=gpu the one-GPU result is also compared with the CPU reference
# (--backend cpu): exact for integer-valued data such as SIFT, whose squared
# distances stay below 2^24 and so are exact in float.
set -euo pipefail

BIN=${1:?binary}
BACKEND=${2:?backend gpu or cpu}
BASE=${3:?base fbin}
QUERY=${4:?query fbin}
NB=${5:-199999}
NQ=${6:-1000}
MPIRUN=${MPIRUN:-mpirun --bind-to none}
OUT=$(mktemp -d "${TMPDIR:-/tmp}/vs_engine.XXXXXX")
keep=0  # set on failure: keep the outputs for inspection
trap 'if [ "$keep" = 0 ]; then rm -rf "$OUT"; else echo "outputs kept in $OUT"; fi' EXIT

common=(--backend "$BACKEND" --base "$BASE" --query "$QUERY" --max-base "$NB" --max-query "$NQ"
        --k 10 --repeat 1 --warmup 0)

run() {  # run NAME NPROC [extra mpirun args --] engine flags...
  local name=$1 np=$2
  shift 2
  local launch=()
  if [ "${1:-}" = "--launch" ]; then launch=($2); shift 2; fi
  echo "== $name: $MPIRUN -n $np ${launch[*]:-} $BIN $*"
  if ! $MPIRUN -n "$np" ${launch[@]+"${launch[@]}"} "$BIN" "${common[@]}" "$@" \
         --out-ids "$OUT/$name.ibin" --out-dist "$OUT/$name.fbin" > "$OUT/$name.log" 2>&1; then
    cat "$OUT/$name.log"
    echo "FAIL $name: the engine exited with an error"
    keep=1
    exit 1
  fi
  grep -E "median|recall" "$OUT/$name.log" | sed 's/^/   /'
}

run one     1 --mode rank-per-node --gpus-per-rank 1
run two     1 --mode rank-per-node --gpus-per-rank 2
run ranks   2 --mode rank-per-gpu
run reduce  2 --mode rank-per-gpu --gather reduce
run tiles   1 --mode rank-per-node --gpus-per-rank 2 --batch 77 --chunk 9999
run repeat  2 --mode rank-per-gpu --repeat 2 --warmup 1   # buffers reused across runs
names=(two ranks reduce tiles repeat)
if [ "$BACKEND" = gpu ]; then
  run cpu   1 --mode rank-per-node --gpus-per-rank 1 --backend cpu   # last --backend wins
  names+=(cpu)
fi

NODES=${SLURM_NNODES:-1}
if [ "$NODES" -ge 2 ]; then
  run nodes        2 --launch "--map-by ppr:1:node" --mode rank-per-node --gpus-per-rank 2
  run nodes_reduce 2 --launch "--map-by ppr:1:node" --mode rank-per-node --gpus-per-rank 2 --gather reduce
  run nodes_ranks  4 --launch "--map-by ppr:2:node" --mode rank-per-gpu
  names+=(nodes nodes_reduce nodes_ranks)
fi

fail=0
for n in "${names[@]}"; do
  if cmp -s "$OUT/one.ibin" "$OUT/$n.ibin" && cmp -s "$OUT/one.fbin" "$OUT/$n.fbin"; then
    echo "OK   $n gives the same ids and distances as one shard"
  else
    echo "FAIL $n differs from one shard"
    fail=1
    keep=1
  fi
done
[ "$fail" = 0 ] && echo "[test_engine] OK" || { echo "[test_engine] FAILED"; exit 1; }
