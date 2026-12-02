#!/bin/bash
# Download SIFT1M (TEXMEX corpus, IRISA) and convert it to fbin/ibin.
#
#   bash scripts/data/download_sift1m.sh [DATA_DIR]
#
# DATA_DIR defaults to $VS_DATA_DIR, else /scratch1/$USER/vsearch-data
# (large data goes in scratch, not $HOME). Run it on a login node: compute
# nodes may have no internet access.
#
# Result in DATA_DIR/sift1m/:
#   base.fbin   1,000,000 x 128 float32
#   query.fbin     10,000 x 128 float32
#   learn.fbin    100,000 x 128 float32 (training sample, for IVF later)
#   gt.ibin        10,000 x 100 int32   (true 100 nearest base ids per query)
# If the repo has no ./data yet, it becomes a symlink to DATA_DIR.
set -euo pipefail

# Checked 2026-11-30: the file is 168,280,445 bytes, last modified 2009-12-16.
URL="ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz"
EXPECT_BYTES=168280445

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
DATA_DIR=${1:-${VS_DATA_DIR:-/scratch1/$USER/vsearch-data}}
# The converter is C++ (bin/bintool); build it first so a missing compiler
# shows up before the download. On macOS pass CXX=g++-16.
TOOL="$REPO/bin/bintool"
make -C "$REPO" -s bin/bintool ${CXX:+CXX=$CXX}
mkdir -p "$DATA_DIR/sift1m"
DATA_DIR=$(cd "$DATA_DIR" && pwd)  # absolute, so the ./data symlink works from anywhere
OUT="$DATA_DIR/sift1m"
TARBALL="$OUT/sift.tar.gz"

size_of() { wc -c < "$1" | tr -d ' '; }

if [ ! -f "$TARBALL" ] || [ "$(size_of "$TARBALL")" != "$EXPECT_BYTES" ]; then
  echo "downloading $URL -> $TARBALL"
  curl --fail --retry 3 -C - -o "$TARBALL" "$URL"
fi
if [ "$(size_of "$TARBALL")" != "$EXPECT_BYTES" ]; then
  echo "error: $TARBALL is $(size_of "$TARBALL") bytes, expected $EXPECT_BYTES" >&2
  exit 1
fi

# Extract into a fresh directory next to the outputs.
EXTRACT="$OUT/extract"
rm -rf "$EXTRACT"
mkdir -p "$EXTRACT"
tar -xzf "$TARBALL" -C "$EXTRACT"

find_one() {
  local f
  f=$(find "$EXTRACT" -name "$1" -type f | head -n 1)
  [ -n "$f" ] || { echo "error: $1 not found in $TARBALL" >&2; exit 1; }
  echo "$f"
}

# Plain assignments, so set -e stops here if find_one fails (an "exit" inside
# a $(...) passed as an argument would only leave the subshell).
BASE_F=$(find_one sift_base.fvecs)
QUERY_F=$(find_one sift_query.fvecs)
LEARN_F=$(find_one sift_learn.fvecs)
GT_F=$(find_one sift_groundtruth.ivecs)

"$TOOL" convert "$BASE_F"  "$OUT/base.fbin"  --expect-n 1000000 --expect-d 128
"$TOOL" convert "$QUERY_F" "$OUT/query.fbin" --expect-n 10000   --expect-d 128
"$TOOL" convert "$LEARN_F" "$OUT/learn.fbin" --expect-n 100000  --expect-d 128
"$TOOL" convert "$GT_F"    "$OUT/gt.ibin"    --expect-n 10000   --expect-d 100

# Keep the tarball (can re-extract), drop the 0.6 GB of extracted fvecs.
[ "${KEEP_FVECS:-0}" = 1 ] || rm -rf "$EXTRACT"

for f in base.fbin query.fbin learn.fbin gt.ibin; do
  "$TOOL" info "$OUT/$f" --rows 1
done

if [ ! -e "$REPO/data" ]; then
  ln -s "$DATA_DIR" "$REPO/data"
  echo "linked $REPO/data -> $DATA_DIR"
fi
echo "SIFT1M ready in $OUT"
