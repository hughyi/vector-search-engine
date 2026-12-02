"""Usage: python sift_dimension.py data/sift1m/base.fbin > dimensions.csv

Requires NumPy. Distances use the engine's raw Euclidean geometry. Samples
contain 10,000 reference rows and 512 disjoint query rows. For each query,
average local Levina-Bickel estimates with the k-2 bias correction across
queries. Zero-distance neighbors are excluded and counted.
"""
import csv
import struct
import sys
from pathlib import Path

import numpy as np


def measure(ref, queries):
    norm = np.sum(ref * ref, axis=1)
    neighbors = []
    zeros = 0
    for block in np.array_split(queries, 8):
        squared = norm + np.sum(block * block, axis=1)[:, None] - 2 * block @ ref.T
        zeros += np.count_nonzero(squared <= 0)
        squared[squared <= 0] = np.inf
        radii = np.sqrt(np.sort(np.partition(squared, 31, axis=1)[:, :32], axis=1))
        neighbors.append(radii)
    radii = np.vstack(neighbors)
    eig = np.linalg.eigvalsh(np.cov(ref, rowvar=False))[::-1]
    pca90 = 1 + np.searchsorted(np.cumsum(eig), 0.90 * eig.sum())
    for k in (8, 16, 32):
        logs = np.log(radii[:, k-1:k] / radii[:, :k-1]).sum(axis=1)
        if not np.all(np.isfinite(logs) & (logs > 0)):
            raise ValueError("Degenerate neighborhood")
        yield k, np.mean((k - 2) / logs), pca90, zeros


def main():
    path = Path(sys.argv[1])
    with path.open("rb") as f:
        n, d = struct.unpack("<ii", f.read(8))
    if (n, d) != (1_000_000, 128) or path.stat().st_size != 8 + 4*n*d:
        raise ValueError("Expected the full SIFT1M base.fbin")
    base = np.memmap(path, dtype="<f4", mode="r", offset=8, shape=(n, d))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("dataset", "seed", "reference_n", "query_n", "k", "local_dimension",
                     "pca_components_90pct", "zero_distance_pairs"))
    for seed in range(596, 601):
        rng = np.random.default_rng(seed)
        sift = base[rng.choice(n, 10512, replace=False)].astype(np.float64)
        for name, sample in (("SIFT1M", sift), ("Uniform", rng.random(sift.shape))):
            for row in measure(sample[:10000], sample[10000:]):
                writer.writerow((name, seed, 10000, 512, *row))


if __name__ == "__main__":
    main()
