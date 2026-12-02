"""Serve the image demo and live CLIP text retrieval on the loopback interface."""
import argparse
import ctypes
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import torch
from transformers import CLIPTokenizerFast, CLIPTextModelWithProjection
from build_demo import load_matrix


class Search:
    def __init__(self, model, work, library):
        self.tokenizer = CLIPTokenizerFast.from_pretrained(model)
        self.model = CLIPTextModelWithProjection.from_pretrained(model).eval()
        self.base = load_matrix(work / "base.fbin", "<f4")
        self.native = ctypes.CDLL(str(library.resolve())).search_text
        floats = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
        ints = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
        self.native.argtypes = [floats, ctypes.c_int, ctypes.c_int, floats, floats, ints, ints]
        self.native.restype = None

    @torch.inference_mode()
    def run(self, text):
        if not isinstance(text, str) or not text.strip() or len(text) > 500:
            raise ValueError("Enter a description of 1 to 500 characters.")
        tokens = self.tokenizer(text.strip(), return_tensors="pt")
        if tokens.input_ids.shape[1] > self.model.config.max_position_embeddings:
            raise ValueError("This description exceeds CLIP’s token limit. Try a shorter phrase.")
        q = torch.nn.functional.normalize(self.model(**tokens).text_embeds).numpy()
        if self.base.shape[1] != q.shape[1] or len(self.base) < 10:
            raise ValueError("The gallery does not match the text encoder.")
        ids = np.empty(5, np.int32)
        distances = np.empty(5, np.float32)
        shards = np.empty((2, 5), np.int32)
        self.native(self.base, *self.base.shape, q, distances, ids, shards)
        exact = np.sum((self.base.astype(float) - q)**2, axis=1).astype(np.float32)
        np.testing.assert_array_equal(ids, np.argsort(exact, kind="stable")[:5])
        np.testing.assert_allclose(distances, exact[ids], atol=1e-6)
        return dict(ids=ids.tolist(), dist=distances.tolist(), shards=shards.tolist())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "work", "library"):
        p.add_argument(name, type=Path)
    p.add_argument("--port", type=int, default=8741)
    a = p.parse_args()
    search = Search(a.model, a.work, a.library)
    page = Path(__file__).with_name("image-search.html")

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, content_type, body):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                self.reply(200, "text/html; charset=utf-8", page.read_bytes())
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path != "/search" or self.headers.get("Content-Type") != "application/json":
                return self.send_error(400)
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 8192:
                    raise ValueError("Invalid request size.")
                payload = json.loads(self.rfile.read(size))
                result = search.run(payload["text"])
                status = 200
            except (ValueError, KeyError, TypeError) as exc:
                result, status = {"error": str(exc)}, 400
            self.reply(status, "application/json", json.dumps(result).encode())

    HTTPServer(("127.0.0.1", a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
