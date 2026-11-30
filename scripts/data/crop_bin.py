#!/usr/bin/env python3
"""Copy rows [offset, offset+n) of an fbin/ibin file into a new fbin/ibin file.

The header's n is rewritten, so the result is a valid file on its own
(e.g. a 100K-row SIFT subset for quick runs, or a DEEP prefix).

    crop_bin.py IN.fbin OUT.fbin --n N [--offset O]
"""
import argparse
import os
import sys

import numpy as np

BLOCK_ROWS = 1 << 16


def fail(msg):
    sys.exit(f"crop_bin: error: {msg}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--n", type=int, required=True, help="number of rows to keep")
    ap.add_argument("--offset", type=int, default=0, help="first row to keep (default 0)")
    args = ap.parse_args()

    if os.path.abspath(args.src) == os.path.abspath(args.dst):
        fail("source and destination are the same file")
    with open(args.src, "rb") as f:
        n, d = (int(v) for v in np.fromfile(f, dtype=np.uint32, count=2))
    size = os.path.getsize(args.src)
    if d == 0 or size != 8 + n * d * 4:
        fail(f"{args.src}: size {size} B does not match header n={n}, d={d} (8 + n*d*4 = {8 + n * d * 4})")
    if args.offset < 0 or args.n < 0 or args.offset + args.n > n:
        fail(f"rows [{args.offset}, {args.offset + args.n}) are outside [0, {n})")

    data = np.memmap(args.src, dtype=np.uint32, mode="r", offset=8, shape=(n, d))
    tmp = args.dst + ".tmp"
    with open(tmp, "wb") as f:
        np.array([args.n, d], dtype=np.uint32).tofile(f)
        for r0 in range(args.offset, args.offset + args.n, BLOCK_ROWS):
            r1 = min(r0 + BLOCK_ROWS, args.offset + args.n)
            np.ascontiguousarray(data[r0:r1]).tofile(f)  # raw 4-byte values, type-agnostic
    os.replace(tmp, args.dst)
    print(f"{args.src} rows [{args.offset}, {args.offset + args.n}) -> {args.dst}: n={args.n}, d={d}")


if __name__ == "__main__":
    main()
