#!/usr/bin/env python3
"""Print the header and a sanity summary of an fbin/ibin file.

    bin_info.py FILE.fbin|FILE.ibin [--rows R]

fbin: NaN/inf count, value range, mean L2 norm (first 100K rows).
ibin: id range (first 100K rows), e.g. to check ground-truth ids against nb.
"""
import argparse
import os
import sys

import numpy as np

SAMPLE_ROWS = 100_000


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path")
    ap.add_argument("--rows", type=int, default=2, help="rows to print (default 2)")
    args = ap.parse_args()

    ext = os.path.splitext(args.path)[1]
    if ext not in (".fbin", ".ibin"):
        sys.exit(f"bin_info: error: {args.path}: expected .fbin or .ibin")
    dtype = np.float32 if ext == ".fbin" else np.int32

    with open(args.path, "rb") as f:
        n, d = (int(v) for v in np.fromfile(f, dtype=np.uint32, count=2))
    size = os.path.getsize(args.path)
    ok = d > 0 and size == 8 + n * d * 4
    print(f"{args.path}: n={n} d={d} {np.dtype(dtype).name} size={size} B "
          f"({'OK' if ok else 'MISMATCH: expected ' + str(8 + n * d * 4) + ' B'})")
    if not ok:
        sys.exit(1)
    if n == 0:
        return

    data = np.memmap(args.path, dtype=dtype, mode="r", offset=8, shape=(n, d))
    for i in range(min(args.rows, n)):
        row = data[i]
        shown = " ".join(f"{v:.4g}" if dtype == np.float32 else str(v) for v in row[:8])
        print(f"  row {i}: {shown}{' ...' if d > 8 else ''}")

    sample = np.asarray(data[:min(n, SAMPLE_ROWS)])
    label = f"first {len(sample)} rows"
    if dtype == np.float32:
        nonfinite = int(np.count_nonzero(~np.isfinite(sample)))
        norms = np.linalg.norm(sample.astype(np.float64), axis=1)
        print(f"  {label}: min={sample.min():.4g} max={sample.max():.4g} "
              f"mean L2 norm={norms.mean():.4g} (std {norms.std():.3g}) NaN/inf={nonfinite}")
    else:
        print(f"  {label}: min id={sample.min()} max id={sample.max()}")


if __name__ == "__main__":
    main()
