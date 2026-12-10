# COCO image and text search

Search 112 COCO photos by photo or by a typed description. CLIP turns every photo and every description into 512 numbers, and the project's engine finds the five nearest, on two shards whose top-five lists are merged.

## Run it

```bash
bash demo/run_demo.sh              # on macOS: CXX=g++-16 bash demo/run_demo.sh
```

Then open http://127.0.0.1:8741/, pick a query photo or type a description such as "a zebra standing in grass". The first run downloads 128 COCO photos (7 MB) and a pinned CLIP ViT-B/32 model (610 MB) into `demo-data/`; later runs reuse them. It needs g++ with OpenMP, Open MPI, and Python with torch, numpy, pillow and transformers (4.57.6 reproduces the page's numbers exactly).

Without the server, the photo queries work in any browser with precomputed results: [open the page](https://hughyi.github.io/vector-search-engine/demo/image-search.html), or open [`image-search.html`](image-search.html) from a checkout.

## What the page shows

- The five nearest photos with their distances. Vectors are unit length, so ranking by squared distance is the same as ranking by cosine similarity.
- For a photo query, an OVITO picture of the embedding space: the query in orange, its five matches in green.
- Under "How did two shards find these five?", each shard's own top five and the merged result.

The 16 query photos (every eighth photo by filename) are held out of the gallery.

## What the script does

1. Downloads [COCO128](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip) and the [pinned CLIP snapshot](https://huggingface.co/openai/clip-vit-base-patch32/tree/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268).
2. `build_demo.py prepare` turns the photos into unit-length CLIP vectors (`base.fbin`, `query.fbin`).
3. `bin/vsearch-cpu` searches them on two CPU shards; `build_demo.py render` checks every id and distance against an exhaustive NumPy search and writes the page.
4. `text_search.cpp` wraps the engine's CPU search and top-k merge for one text query, and `serve_text.py` serves the page with live text search. Each answer is checked against an exhaustive search before it is returned.

[clip-map.xyz](clip-map.xyz) opens in OVITO to rotate the map and step through the 16 queries; `python demo/build_map.py demo-data/work demo/ovito-frames` redraws the frames (needs the OVITO Python package).
