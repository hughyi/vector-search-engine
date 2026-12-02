#!/bin/bash
# Regenerates every E1 table in bench/results on the CPU (a few minutes on a
# laptop; build with make e1, on macOS make e1 CXX=g++-16):
#   e1_cells.csv       cell occupancy and cell-list recall per dimension
#   e1_pairs.csv       distance spread and correlation dimension
#   e1_pair_hist.csv   pair-distance histograms scaled by the mean distance
#   e1_local_dim.csv   Levina-Bickel local dimension
# SIFT1M is included when $SIFT_DIR/base.fbin exists (default data/sift1m).
set -euo pipefail
cd "$(dirname "$0")/.."
[ -x bin/e1_cells ] && [ -x bin/e1_dim ] || { echo "build first: make e1" >&2; exit 1; }

out=bench/results
rm -f $out/e1_cells.csv $out/e1_pairs.csv $out/e1_pair_hist.csv $out/e1_local_dim.csv

./bin/e1_cells --csv $out/e1_cells.csv
./bin/e1_dim --uniform --out $out/e1

sift=${SIFT_DIR:-data/sift1m}/base.fbin
if [ -f "$sift" ]; then
  ./bin/e1_dim --data "$sift" --name SIFT1M --out $out/e1
else
  echo "SKIP SIFT1M: $sift not found (bash scripts/data/download_sift1m.sh)"
fi
