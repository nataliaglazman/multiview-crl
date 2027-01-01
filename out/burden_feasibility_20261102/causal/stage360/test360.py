"""Stage 360: checks of the program's own pieces on made-up numbers.   python test360.py WORK   (WORK from "adni360.py mock WORK"; needs stage187, stage90, the study folder, the shim and /tmp/effects_try on PYTHONPATH)"""
import sys
import tempfile
from pathlib import Path

import numpy as np

import adni360 as A
import core360 as M

work = sys.argv.pop(1)
with np.load(Path(work) / "data.npz") as d:
    A.D.update({k: d[k] for k in d.files})
rng, z = np.random.default_rng(0), A.D["z"]

# the scans' main patterns are stage 105's, person by person, whatever the order asked for
import adni_anchors

with tempfile.TemporaryDirectory() as t:
    ball = np.linalg.norm(np.indices((96,) * 3) - 47.5, axis=0) < 40
    n, first = {"train": 9, "val": 4, "test": 3}, 0
    for s, k in n.items():
        for v in ("t1", "flair"):
            np.save(f"{t}/{s}_{v}.npy", ((rng.normal(size=(k, 96, 96, 96)) + 3) * ball).astype(np.float16))
        np.save(f"{t}/{s}_ids.npy", np.array([f"made{first + i}" for i in range(k)]))
        first += k
    inside = (np.load(f"{t}/train_flair.npy") != 0).mean(0) >= 0.5
    for v in ("t1", "flair"):
        np.savez(f"{t}/basis_{v}.npz", mean=rng.normal(size=int(inside.sum())).astype(np.float32), basis=rng.normal(size=(int(inside.sum()), 64)).astype(np.float32))
    rows = np.array([15, 0, 10, 8, 12])
    got, want = A.scans_of(t, rows), adni_anchors.image_scores(t)
    for i, v in enumerate(("T1", "FLAIR")):
        full = np.concatenate([want[s][i] for s in n])
        assert np.allclose(got[v][0], full[rows], rtol=1e-4, atol=1e-2), v
        x = np.load(f"{t}/test_{'t1' if i == 0 else 'flair'}.npy")[2].astype(np.float32)
        x = np.where(ball, (x - x[x != 0].mean()) / x[x != 0].std(), 0)
        assert np.isclose(got[v][1][0].max(), max(x[a:a + 4, b:b + 4, c:c + 4].sum() / inside[a:a + 4, b:b + 4, c:c + 4].sum() for a in range(0, 96, 4) for b in range(0, 96, 4) for c in range(0, 96, 4)
                                                if inside[a:a + 4, b:b + 4, c:c + 4].sum() >= 32), atol=1e-3), "cubes"
print("scans: as stage 105 reads them")

# the looks learned by subtraction are those of a plain line on the people outside the trial
pool = A.subset(3, len(z))
k = rng.choice(pool, 400, replace=False)
code = A.Code("C2_T1_42", pool, z)
assert np.allclose(code.looks(k), M.looks(z[np.setdiff1d(pool, k)], code.y[np.setdiff1d(pool, k)]), atol=1e-8)
assert len(pool) == 786 and len(np.unique(k)) == 400
# an own part has nothing left of the other eleven
own = A.own_parts(z)
assert max(abs(np.corrcoef(own[:, i], z[:, j])[0, 1]) for i in range(12) for j in range(12) if i != j) < 1e-10
# left minus right, and the means of measures
names = [str(c) for c in sorted({c.lstrip("-") for cs in A.THINGS.values() for c in cs})]
x = rng.normal(size=(50, len(names)))
u = A.things(x, names)
q = (x - x.mean(0)) / x.std(0)
assert np.allclose(u[:, 11], A.one_scale(q[:, names.index("ST37SV")] - q[:, names.index("ST96SV")])) and np.allclose(u[:, 2], A.one_scale(q[:, names.index("ST29SV")] + q[:, names.index("ST88SV")]))
# the unit search's first pick is the first pick of the search used on simulated scans; turning a code changes nothing in the test
sys.argv = ["x", "1"]
import units as U

for i in range(40):
    k, t = M.draw(rng, own[:, i % 12], np.arange(len(z)), 400)
    s, _ = U.nes(t, A.D["units_U2_T1_42"][k].astype(float))
    assert (s[0] if s else None) == M.unit(A.D["units_U2_T1_42"][k].astype(float), t)
    y = A.D["y_P_T1_0"][k]
    r, _ = np.linalg.qr(rng.normal(size=(64, 64)))
    lab = M.shuffled(np.random.default_rng(i), t)
    a, b = M.whole(y, lab, 64.0), M.whole(y @ r, lab, 64.0)
    assert np.isclose(a[0], b[0])
    f, g = M.fits(M.looks(z[k], y), *a[1:]), M.fits(M.looks(z[k], y @ r), *b[1:])
    assert np.allclose(f, g, rtol=1e-6)
print("looks, own parts, unit search, turning: as they should be")
print("TESTS PASS")
