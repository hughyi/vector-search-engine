#!/bin/bash
# E6: IVF (cells shaped by the data) on SIFT1M, on the CPU. Run from the repo
# root after `make e6` and `bash scripts/data/download_sift1m.sh`:
#   bash e6/run_e6.sh            # writes bench/results/e6_{ivf,clusters,shards}.csv
# then `make figures && bin/figures` draws docs/figures/e6_ivf.svg.
# Recall and the share of the database scanned do not depend on the machine;
# the speedup over exact search is measured on the machine it runs on.
set -euo pipefail
SIFT_DIR=${SIFT_DIR:-data/sift1m}
[ -f "$SIFT_DIR/base.fbin" ] || { echo "$SIFT_DIR is missing: run bash scripts/data/download_sift1m.sh" >&2; exit 1; }
[ -x bin/e6_ivf ] || { echo "bin/e6_ivf is missing: run make e6" >&2; exit 1; }
./bin/e6_ivf --base "$SIFT_DIR/base.fbin" --query "$SIFT_DIR/query.fbin" --train "$SIFT_DIR/learn.fbin" \
  --max-query 1000 --nlist 256,1024 --nprobe 1,2,4,8,16,32,64,128 --shards 4,16 --repeat 3 \
  --out bench/results/e6 "$@"
