"""Run with the demo's prepared vectors directory and an output directory."""
import json
import sys
from pathlib import Path

import numpy as np
from ovito.io import import_file
from ovito.vis import TachyonRenderer, Viewport


def matrix(path, dtype):
    with path.open("rb") as stream:
        n, d = np.fromfile(stream, "<i4", 2)
        return np.fromfile(stream, dtype).reshape(n, d)


def build(work, out):
    out.mkdir(exist_ok=True, parents=True)
    base, query = [matrix(work / f"{name}.fbin", "<f4") for name in ("base", "query")]
    found = matrix(work / "ids.ibin", "<i4")
    vectors = np.vstack([base, query]).astype(float)
    centered = vectors - base.mean(axis=0)
    _, _, axes = np.linalg.svd(centered[:len(base)], full_matrices=False)
    xyz = centered @ axes[:3].T
    # Cluster in the original embedding space; fit using gallery images only.
    centers = base[np.random.default_rng(596).choice(len(base), 5, replace=False)].copy()
    for _ in range(100):
        groups = np.linalg.norm(base[:, None] - centers, axis=2).argmin(axis=1)
        updated = np.array([base[groups == i].mean(axis=0) if np.any(groups == i) else c
                            for i, c in enumerate(centers)])
        if np.array_equal(updated, centers):
            break
        centers = updated
    groups = np.linalg.norm(vectors[:, None] - centers, axis=2).argmin(axis=1)
    colors = np.array([[.24,.42,.57],[.58,.52,.74],[.35,.65,.68],[.66,.49,.39],[.55,.61,.37]])
    cards = sum([json.loads((work / f"{name}.json").read_text()) for name in ("base","query")], [])
    file = out / "clip-map.xyz"
    with file.open("w") as f:
        for frame, matches in enumerate(found):
            selected = len(base) + frame
            print(len(cards), file=f)
            print('Properties=id:I:1:pos:R:3:color:R:3:radius:R:1:cluster:I:1:MatchRank:I:1:Query:I:1 pbc="F F F"', file=f)
            ranks = {int(idx):r for r,idx in enumerate(matches, 1)}
            for i,(card,pos) in enumerate(zip(cards, xyz)):
                rank = ranks.get(i, 0)
                rgb = (1,.26,.05) if i == selected else ((.08,.87,.43) if rank else colors[groups[i]])
                radius = .037 if i == selected else (.027 if rank else .013)
                print(int(card["id"]), *pos, *rgb, radius, groups[i]+1, rank, int(i==selected), file=f)
    pipe = import_file(str(file))
    assert pipe.source.num_frames == len(query)
    for j in range(len(query)):
        particles = pipe.compute(j).particles
        assert particles.count == len(cards)
        rank = np.asarray(particles['MatchRank'])
        assert np.array_equal(np.sort(rank[rank > 0]), np.arange(1, 6))
        expected = [int(cards[i]['id']) for i in found[j]]
        actual = [np.asarray(particles['Particle Identifier'])[rank == r][0] for r in range(1, 6)]
        assert np.array_equal(actual, expected)
        assert np.sum(particles['Query']) == 1
    pipe.add_to_scene()
    vp = Viewport(type=Viewport.Type.Ortho, camera_dir=(0,0,-1))
    vp.zoom_all(size=(1000,720))
    for frame, card in enumerate(cards[len(base):]):
        image = out / ("query-%d.png" % int(card["id"]))
        vp.render_image(filename=str(image), size=(1000,720), frame=frame,
                    background=(.98,.98,.96), renderer=TachyonRenderer())
    pipe.remove_from_scene()


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
