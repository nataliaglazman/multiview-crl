"""Stage 430's own code on made-up numbers, processor only.   python test430.py BOXES430 PARCELS212   (path: stage430, stage415, ...)"""
import sys

import numpy as np
import torch

import boxes430
import local415 as L
import local430 as M

box, old = np.load(sys.argv[1]), np.load(sys.argv[2])
domain = old["domain"].astype(bool)
assert (box["G256"] == old["GEO256"]).all() and (box["G64"] == old["GEO64"]).all() and len(np.unique(box["G1024"][domain])) == 1024 and (box["G1024"][~domain] == -1).all()
cell, want, n = box["CELL"], np.full((24,) * 3, -1), 0
for i in range(24):
    for j in range(24):
        for k in range(24):
            block = (slice(4 * i, 4 * i + 4), slice(4 * j, 4 * j + 4), slice(4 * k, 4 * k + 4))
            if domain[block].sum() >= 32:
                want[i, j, k], n = n, n + 1
            assert (cell[block] == want[i, j, k]).all()
w = L.shares(cell)
assert w.shape == (n, 24**3) and (w.argmax(1) == np.flatnonzero(want.ravel() >= 0)).all() and np.allclose(w.max(1), 1) and np.allclose(w.sum(1), 1)
print(f"1 PASS: 64 and 256 boxes are stage 212's, 1,024 cover the same voxels, {n} cells each stand alone")
for name in ("G64", "G1024"):  # box averages against a direct sum over voxels
    maps = np.random.default_rng(1).random((2, 24, 24, 24))
    big, lab = maps.repeat(4, 1).repeat(4, 2).repeat(4, 3), box[name]
    direct = np.stack([np.bincount(lab[domain], x[domain]) / np.bincount(lab[domain]) for x in big])
    assert np.abs(maps.reshape(2, -1) @ L.shares(lab).T - direct).max() < 1e-9
print("2 PASS: averages of 64 and 1,024 boxes equal direct sums over voxels")
torch.manual_seed(0)
weight = L.shares(np.random.default_rng(2).integers(0, 5, (48,) * 3))
kept, apart = L.SmallMatches(6, 4, weight), M.Apart(6, 4, weight)
apart.load_state_dict(kept.state_dict())
x, pair = [torch.randn(8, 4, 12, 12, 12) for _ in range(2)], torch.randn(2, 8, 6)
z = lambda a: (a - a.mean(0)) / (a.std(0) + 1e-6)
apart.seen = list(x)
loss, _ = apart.losses(pair)
for v in range(2):
    means = torch.stack([torch.stack([(x[1 - v][p].flatten(1) * apart.weight[b]).sum(1) for b in range(5)]) for p in range(8)])  # person, box, channel
    for b in range(5):
        q, k = z(apart.ask[v](z(pair[v]))[:, b * 8:(b + 1) * 8]), z((means[:, b] - means.mean(1)) @ apart.box[1 - v][b])
        s = torch.stack([torch.stack([torch.cosine_similarity(q[i], k[j], 0) for j in range(8)]) for i in range(8)]) / .1
        assert abs(float(-torch.log_softmax(s, 1).diag().mean()) - float(loss[v, b])) < 1e-4, (v, b)
def losses(m, change):
    m.seen = [a + c for a, c in zip(x, change)]
    return m.losses(pair)[0].detach()
same = [torch.randn(8, 4, 1, 1, 1) * 3 for _ in range(2)]  # one shift for a whole person
none = [torch.zeros(1)] * 2
assert (losses(apart, same) - losses(apart, none)).abs().max() < 1e-3 and (losses(kept, same) - losses(kept, none)).abs().max() > .05
print("3 PASS: avg equals a plain loop, and does not see what is added to all of a person's boxes; stage 415's does")
print("ALL TESTS PASS")
