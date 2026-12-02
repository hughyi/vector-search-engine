"""Build a static, offline demo using COCO images and the project's vsearch binary.

prepare IMAGES WORK MODEL encodes JPEGs using a local CLIP ViT-B/32 snapshot.
render WORK HTML checks engine output and writes the offline demo.
See README.md for the intervening search command.
"""
import argparse
import base64
import io
import json
import struct
from pathlib import Path

import numpy as np


def save_matrix(path, data):
    with path.open("wb") as f:
        f.write(struct.pack("<ii", *data.shape))
        data.tofile(f)


def load_matrix(path, dtype):
    with path.open("rb") as f:
        shape = struct.unpack("<ii", f.read(8))
        return np.fromfile(f, dtype=dtype).reshape(shape)


def prepare(images, work, model_path):
    import torch
    from PIL import Image, ImageOps
    from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection
    model = CLIPVisionModelWithProjection.from_pretrained(model_path).eval()
    processor = CLIPImageProcessor.from_pretrained(model_path)
    paths = sorted(images.glob("*.jpg"))
    if len(paths) < 12:
        raise ValueError("At least 12 distinct JPEGs are required")
    work.mkdir(parents=True, exist_ok=True)
    cards, batches = [], []
    with torch.inference_mode():
        for start in range(0, len(paths), 8):
            batch = []
            for path in paths[start:start+8]:
                with Image.open(path) as src:
                    im = ImageOps.exif_transpose(src).convert("RGB")
                batch.append(im)
                thumb = im.copy()
                thumb.thumbnail((300, 220))
                buf = io.BytesIO()
                thumb.save(buf, format="JPEG", quality=80)
                cards.append(dict(id=path.stem, jpg=base64.b64encode(buf.getvalue()).decode()))
            features = model(**processor(images=batch, return_tensors="pt")).image_embeds
            batches.append(torch.nn.functional.normalize(features).numpy())
    vectors = np.concatenate(batches).astype("<f4")
    # Disjoint query and gallery sets prevent trivial self-matches.
    query = np.arange(len(paths)) % 8 == 0
    for name, mask in [("query", query), ("base", ~query)]:
        save_matrix(work / (name + ".fbin"), vectors[mask])
        (work / (name + ".json")).write_text(json.dumps([c for c, keep in zip(cards, mask) if keep]))


def render(work, html):
    base = load_matrix(work / "base.fbin", "<f4")
    query = load_matrix(work / "query.fbin", "<f4")
    ids = load_matrix(work / "ids.ibin", "<i4")
    dist = load_matrix(work / "dist.fbin", "<f4")
    exact = np.array([np.sum((base.astype(float)-q)**2, axis=1) for q in query])
    if ids.shape != (len(query), 5):
        raise ValueError("Expected five engine results per query")
    np.testing.assert_array_equal(ids, np.argsort(exact, kind="stable")[:, :5])
    np.testing.assert_allclose(dist, np.take_along_axis(exact, ids, axis=1), rtol=1e-5, atol=1e-6)
    queries, gallery = [json.loads((work / (name+".json")).read_text()) for name in ("query","base")]
    half = len(base) // 2
    shards = []
    for row in exact:
        left = np.argsort(row[:half], kind="stable")[:5]
        right = half + np.argsort(row[half:], kind="stable")[:5]
        shards.append([left.tolist(), right.tolist()])
    data = json.dumps(dict(q=queries, b=gallery, ids=ids.tolist(), dist=dist.tolist(),
                           shards=shards, split=half)).replace("<", "\\u003c")
    template = Path(__file__).with_name("demo-template.html").read_text()
    frames = {}
    for card in queries:
        image = Path(__file__).parent / "ovito-frames" / ("query-%d.png" % int(card["id"]))
        frames[card["id"]] = base64.b64encode(image.read_bytes()).decode("ascii")
    template = template.replace("/* OVITO_FRAMES */", json.dumps(frames))

    html.write_text(template.replace("/* DEMO_DATA */", data), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for cmd, names in [("prepare", ["images","work","model"]), ("render", ["work","html"])]:
        p = sub.add_parser(cmd)
        for name in names:
            p.add_argument(name, type=Path)
    a = parser.parse_args()
    if a.command == "prepare":
        prepare(a.images, a.work, a.model)
    else:
        render(a.work, a.html)
