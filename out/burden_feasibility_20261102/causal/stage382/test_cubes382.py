"""Stage 382: the swap itself on made-up scans.   python test_cubes382.py"""
import numpy as np
import torch

import cubes382 as K

r = np.random.default_rng(0)
N, E = 60, 40


class Bank:
    def __init__(self):
        brain = np.zeros((E, E, E), bool)
        brain[4:36, 4:36, 4:36] = True
        self.x = torch.from_numpy((r.random((2, N, E, E, E)) + 1) * brain).float()  # no 0 inside, and no two voxels alike
        self.x[0, :20, 4:20, 4:36, 4:36] = 0  # a third of the people lack one side

    def __len__(self):
        return N

    def images(self, rows, device):
        rows = np.asarray(rows)
        return torch.cat([self.x[0, rows], self.x[1, rows]])[:, None]


bank = Bank()
counts = K.brain_counts(bank, "cpu", step=7)
assert np.array_equal(counts, (bank.x[0].numpy() != 0).sum(0))
places = K.corners(counts, N)
share = counts / N
for s, c in places.items():  # against plain counting of every corner
    good = {tuple(q) for q in c.tolist()}
    slow = {(i, j, k) for i in range(E - s + 1) for j in range(0, E - s + 1, 3) for k in range(0, E - s + 1, 5) if share[i : i + s, j : j + s, k : k + s].mean() >= .75 - 1e-12}
    assert slow == {q for q in good if q[1] % 3 == 0 and q[2] % 5 == 0} and max(max(q) for q in good) + s <= E, s
rng, sides, corner_seen = np.random.default_rng(7), [], set()
for trial in range(400):
    batch = r.choice(N, 32, replace=False)
    x = bank.images(batch, "cpu")
    keep, state = x.clone(), rng.bit_generator.state
    out, got = K.swapped(x, batch, bank, places, rng, "cpu")
    donors, groups = K.plan(batch, N, places, (lambda g: (setattr(g.bit_generator, "state", state), g)[1])(np.random.default_rng()))
    assert torch.equal(x, keep) and [s for s, _ in groups] == got  # the batch it was given is untouched
    assert len(set(donors)) == 16 and not set(donors) & set(batch)  # 16 people, nobody from the batch: a host is never its own donor
    sides += got
    if trial >= 40:
        continue
    for v in range(2):
        a, b = x[v * 32 : v * 32 + 32, 0], out[v * 32 : v * 32 + 32, 0]
        assert torch.equal(a[:16], b[:16])
        for g, (s, cube) in enumerate(groups):
            assert cube[0].stop - cube[0].start == s and share[cube].mean() >= .75 - 1e-12
            inside = torch.zeros(E, E, E, dtype=bool)
            inside[cube] = True
            for d in range(4):
                row = 16 + 4 * g + d
                assert torch.equal(b[row][~inside], a[16 + g][~inside])  # the host outside the cube, up to its very edge
                assert torch.equal(b[row][inside], bank.x[v, donors[4 * g + d]][inside])  # the donor inside it, the same donor in T1 and FLAIR
            assert all(not torch.equal(b[16 + 4 * g + i], b[16 + 4 * g + j]) for i in range(4) for j in range(i))
share_of = np.array([sides.count(s) for s in K.SIDES]) / len(sides)
assert (abs(share_of - .25) < .05).all(), share_of
hits = np.zeros(len(places[8]))
for _ in range(20000):
    s, cube = K.draw({s: places[8] if s == 8 else places[s] for s in K.SIDES}, rng)
    if s == 8:
        corner_seen.add(tuple(c.start for c in cube))
assert len(corner_seen) > .45 * len(places[8]) * min(1, 5000 / len(places[8]))
for bad in (lambda: K.swapped(x[:20], batch[:10], bank, places, rng, "cpu"), lambda: K.corners(counts, 5)):
    try:
        bad()
        raise SystemExit("a wrong call was accepted")
    except ValueError:
        pass
try:
    K.corners(counts // 4, N)
    raise AssertionError
except SystemExit as e:
    assert "no place" in str(e)
print("CUBE TEST PASSES; shares of the sides", share_of.round(3).tolist())
