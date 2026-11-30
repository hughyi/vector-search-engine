#!/usr/bin/env python3
"""Convert TEXMEX .fvecs/.ivecs files to big-ann .fbin/.ibin.

fvecs/ivecs: per row, int32 d then d float32/int32 values.
fbin/ibin:   uint32 n, uint32 d, then n*d float32/int32 values, row-major.

The engine reads only fbin/ibin, so SIFT1M is converted once.

    fvecs_to_bin.py IN.fvecs OUT.fbin [--max-rows N] [--expect-n N] [--expect-d D]
    fvecs_to_bin.py IN.ivecs OUT.ibin ...

The output is written to OUT.tmp and renamed at the end, so an interrupted run
never leaves a half-written file that looks valid.
"""
import argparse
import os
import sys

import numpy as np

BLOCK_ROWS = 1 << 16


def fail(msg):
    sys.exit(f"fvecs_to_bin: error: {msg}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="input .fvecs or .ivecs")
    ap.add_argument("dst", help="output .fbin or .ibin")
    ap.add_argument("--max-rows", type=int, default=None, help="keep only the first N rows")
    ap.add_argument("--expect-n", type=int, default=None, help="fail unless the input has N rows")
    ap.add_argument("--expect-d", type=int, default=None, help="fail unless the input has dimension D")
    args = ap.parse_args()

    ext = os.path.splitext(args.src)[1]
    if ext not in (".fvecs", ".ivecs"):
        fail(f"{args.src}: expected a .fvecs or .ivecs file")
    out_dtype = np.float32 if ext == ".fvecs" else np.int32

    if os.path.getsize(args.src) == 0:
        fail(f"{args.src}: empty file")
    raw = np.memmap(args.src, dtype=np.int32, mode="r")
    d = int(raw[0])
    if d <= 0:
        fail(f"{args.src}: bad dimension {d} in the first row")
    if raw.size % (d + 1):
        fail(f"{args.src}: size {raw.size * 4} B is not a multiple of 4*(d+1) = {4 * (d + 1)} (d={d})")
    n = raw.size // (d + 1)
    rows = raw.reshape(n, d + 1)
    bad = np.flatnonzero(rows[:, 0] != d)
    if bad.size:
        fail(f"{args.src}: row {bad[0]} has dimension {rows[bad[0], 0]}, expected {d}")
    if args.expect_n is not None and n != args.expect_n:
        fail(f"{args.src}: {n} rows, expected {args.expect_n}")
    if args.expect_d is not None and d != args.expect_d:
        fail(f"{args.src}: dimension {d}, expected {args.expect_d}")

    n_out = n if args.max_rows is None else min(n, args.max_rows)
    if n_out >= 2**32:
        fail(f"{n_out} rows do not fit the uint32 header")

    tmp = args.dst + ".tmp"
    nonfinite = 0
    with open(tmp, "wb") as f:
        np.array([n_out, d], dtype=np.uint32).tofile(f)
        for r0 in range(0, n_out, BLOCK_ROWS):
            r1 = min(r0 + BLOCK_ROWS, n_out)
            block = np.ascontiguousarray(rows[r0:r1, 1:]).view(out_dtype)
            if out_dtype == np.float32:
                nonfinite += int(np.count_nonzero(~np.isfinite(block)))
            block.tofile(f)
    expected_size = 8 + n_out * d * 4
    written = os.path.getsize(tmp)
    if written != expected_size:
        os.remove(tmp)
        fail(f"wrote {written} B, expected {expected_size} B")
    if nonfinite:
        os.remove(tmp)
        fail(f"{args.src}: {nonfinite} NaN/inf values (distances would be unordered)")
    os.replace(tmp, args.dst)
    print(f"{args.src} -> {args.dst}: n={n_out} (of {n}), d={d}, {np.dtype(out_dtype).name}, {expected_size} B")


if __name__ == "__main__":
    main()
