# Image-by-example search on COCO128

Open `image-search.html` in a browser and select a query image. Each displayed result is one of the five nearest images returned by the project's `vsearch-cpu` executable. Choose a query thumbnail and click any ranked match to compare the photos side by side. Expand the shard breakdown to see which candidates made the final five. Shard candidates are reconstructed from the embeddings. The query images are held out of the gallery. The page includes its thumbnails and precomputed results for offline presentation.

## Reproduce from the project checkout

Use Python with PyTorch, NumPy, Pillow and Transformers 4.57.6. Obtain [COCO128](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip), a sample of COCO 2017 training images, and the `config.json`, `preprocessor_config.json` and `pytorch_model.bin` files from the [pinned CLIP ViT-B/32 snapshot](https://huggingface.co/openai/clip-vit-base-patch32/tree/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268). From the repository root, run:

```bash
python demo/build_demo.py prepare coco128/images/train2017 demo-data clip-model
make vsearch-cpu
mpirun --bind-to none -n 1 bin/vsearch-cpu --backend cpu --gpus-per-rank 2 \
    --base demo-data/base.fbin --query demo-data/query.fbin --k 5 \
    --out-ids demo-data/ids.ibin --out-dist demo-data/dist.fbin
python demo/build_demo.py render demo-data demo/image-search.html
```

Images are sorted by filename, with every eighth held out as a query. The encoder produces unit-normalized 512-dimensional vectors. The engine ranks by squared L2 distance, which gives the same ordering as cosine similarity for unit vectors. Rendering checks every neighbor ID and distance against exhaustive NumPy search before writing the page. The two shards in this demonstration both use the CPU backend. GPU timings belong to the separate SIFT1M experiment.
