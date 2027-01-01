"""Stage 392, what is read of the first code in the leftovers, and what they share: peel392.py's own measure() and choose() on made-up numbers at the real sizes (1,121 training and 431 new people, 100 components, 6,000 voxels, two regions).
    python test_b392.py CASE...      straight: the first code shows in the scans as straight lines only; bent: also in a curved way, in few images; edges: as edges that move; heart: bent, and 20 of its 32 numbers are a training person's own; few: bent, and the 32 numbers are mixtures of only 4 factors; CASE_quiet: with a tenth of the other anatomy; nothing: the scans share the first code's straight lines and nothing else (must STOP)"""
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

import peel392 as E

N, NEW, VOX = 1121, 431, 6000
E.REGIONS, E.ENOUGH = ("g05", "g10"), 2


def smooth(rng, n, width=40):
    x = np.linspace(-4, 4, 8 * width)
    f = np.apply_along_axis(lambda r: np.convolve(r, np.exp(-(x**2) / 2), "same"), 1, rng.standard_normal((n, VOX)))
    return f / f.std(1, keepdims=True)


def world(case, g):
    rng = np.random.default_rng([E.REGIONS.index(g), 392])
    n, real = N + NEW, 12 if case == "heart" else 32
    z, own = rng.standard_normal((n, real)), rng.standard_normal((2, n, 32 - real))
    own[1, :N] = own[0, :N]
    mix = np.linalg.qr(rng.standard_normal((32, 32)))[0]
    if case.startswith("few"):
        z, own = z[:, :4], np.zeros((2, n, 28))
    code = np.stack([np.hstack([z + 0.1 * rng.standard_normal(z.shape), o]) @ mix + (0.05 * rng.standard_normal((n, 32)) if case.startswith("few") else 0) for o in own])
    if case.startswith("edges"):  # 32 edges, each moved by one factor, about 25 voxels a standard deviation; the edge is 10 voxels wide
        at, x = np.linspace(100, VOX - 100, real), np.arange(VOX)
        both = 3 * sum(np.tanh((x[None] - a - 25 * z[:, [j]]) / 10) for j, a in enumerate(at))
        both = both - np.mean(both, 0)
    else:
        both = z @ smooth(rng, z.shape[1])
        if case not in ("straight", "nothing"):
            both = both + 0.6 * np.hstack([np.cos(1.5 * z[:, :12]), np.sin(1.5 * z[:, :12])]) @ smooth(rng, 2 * min(12, z.shape[1]))
    apart = [rng.standard_normal((n, 60)) @ smooth(rng, 60) for _ in E.VIEWS] if case == "nothing" else (0, 0)
    both = both + (case != "nothing") * (0.3 if case.endswith("_quiet") else 1) * rng.standard_normal((n, 60)) @ smooth(rng, 60)  # anatomy that the first code misses
    scans = {v: (s * both + a + 0.7 * rng.standard_normal((n, VOX))).astype(np.float32) for v, s, a in zip(E.VIEWS, (1, -1), apart)}
    cut = lambda x: dict(zip(E.SPLITS, np.split(x, [N, N + 200], axis=1)))
    return cut(code), scans


for case in sys.argv[1:]:
    t0, out = time.time(), Path(tempfile.mkdtemp(prefix="b392_"))
    for f in ("fits", "regions"):
        (out / f).mkdir()
    worlds = {g: world(case, g) for g in E.REGIONS}
    E.first_code = lambda adni, g: worlds[g][0]
    E.region_scans = lambda adni, g, view, sizes: (worlds[g][1][view], None)
    print(f"=== {case}")
    for g in E.REGIONS:
        E.measure(None, out, g)
    E.choose(out)
    print(f"{time.time() - t0:.0f} s", flush=True)
