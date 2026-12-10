#!/bin/bash
# The live demo in one command: search COCO photos by photo or by a typed
# description, with the engine's CPU search on two shards.
#
#   bash demo/run_demo.sh                 # then open http://127.0.0.1:8741/
#   CXX=g++-16 bash demo/run_demo.sh      # macOS (Apple clang has no OpenMP)
#   PYTHON=/path/to/python DEMO_DIR=/path PORT=8741 bash demo/run_demo.sh
#
# The first run downloads COCO128 (128 photos, 7 MB) and a pinned CLIP
# ViT-B/32 snapshot (610 MB) into $DEMO_DIR (default ./demo-data); later runs
# reuse them. Needs g++ with OpenMP, Open MPI, and Python with torch, numpy,
# pillow and transformers (4.57.6 reproduces the page's numbers exactly).
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$REPO"
DIR=${DEMO_DIR:-demo-data}
PY=${PYTHON:-python3}
CXX=${CXX:-g++}
PORT=${PORT:-8741}
REV=3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268  # CLIP snapshot used for the page
IMAGES="$DIR/coco/coco128/images/train2017"
WORK="$DIR/work"

if ! "$PY" -c "import torch, numpy, PIL, transformers" 2> /dev/null; then
  echo "$PY needs torch, numpy, pillow and transformers:" >&2
  echo "  $PY -m pip install torch numpy pillow transformers==4.57.6" >&2
  exit 1
fi
echo "== Python $("$PY" -c 'import transformers; print("transformers", transformers.__version__)')"

echo "== 1. photos and CLIP model (downloaded once)"
mkdir -p "$DIR/coco" "$DIR/clip-model" "$WORK"
if [ ! -d "$IMAGES" ]; then
  curl -fL --retry 3 -o "$DIR/coco/coco128.zip" \
    https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip
  unzip -q -o "$DIR/coco/coco128.zip" -d "$DIR/coco"
fi
for f in config.json preprocessor_config.json tokenizer.json tokenizer_config.json \
         special_tokens_map.json pytorch_model.bin; do
  [ -s "$DIR/clip-model/$f" ] || curl -fL --retry 3 -o "$DIR/clip-model/$f" \
    "https://huggingface.co/openai/clip-vit-base-patch32/resolve/$REV/$f"
done

echo "== 2. CLIP vectors of the photos (512 numbers each)"
"$PY" demo/build_demo.py prepare "$IMAGES" "$WORK" "$DIR/clip-model"

echo "== 3. the engine searches them on two CPU shards"
make -s vsearch-cpu CXX="$CXX"
mpirun --bind-to none -n 1 bin/vsearch-cpu --backend cpu --gpus-per-rank 2 \
  --base "$WORK/base.fbin" --query "$WORK/query.fbin" --k 5 \
  --out-ids "$WORK/ids.ibin" --out-dist "$WORK/dist.fbin" > "$WORK/vsearch.log"
# render checks every id and distance against an exhaustive NumPy search
"$PY" demo/build_demo.py render "$WORK" "$WORK/image-search.html"
echo "   engine results match an exhaustive search"

echo "== 4. live text search"
"$CXX" -std=c++17 -O2 -shared -fPIC -fopenmp -Iinclude src/cpu_ref.cpp demo/text_search.cpp \
  -o "$WORK/text_search.so"
echo "   open http://127.0.0.1:$PORT/ and type a description (Ctrl+C stops the server)"
exec "$PY" demo/serve_text.py "$DIR/clip-model" "$WORK" "$WORK/text_search.so" --port "$PORT"
