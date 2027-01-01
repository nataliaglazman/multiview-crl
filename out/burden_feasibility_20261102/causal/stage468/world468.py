"""Stage 468's scoring rehearsed on stage 447's 430 made-up people. No real data.   python world468.py good|flat|hides"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

import world384r as Z

A, world = Path("out/burden_feasibility_20261102/adni"), sys.argv[1]
r, n = np.random.default_rng([468, len(world)]), Z.N
B = "adni_n4_96_codebatch_predict0_{}c512_20k_j1p5_{}_scanonly_s42_step20000"
(A / "stage468/exports").mkdir(parents=True, exist_ok=True)
(A / "stage468/style").mkdir(exist_ok=True)
(A / "stage420/style").mkdir(parents=True, exist_ok=True)
truth = {"moved": r.uniform(-3, 3, (2, n, 6)), "curve": r.uniform(-.3, .3, (2, n))}
np.savez(A / "stage420/style/truth.npz", **truth)


def changed(x, size):
    move, bend = r.standard_normal((6, x.shape[2])), r.standard_normal(x.shape[2])
    return dict(clean=x, moved=(x + size * truth["moved"] / 3 @ move).astype(np.float32), curve=(x + size * (truth["curve"] / .3)[:, :, None] * bend).astype(np.float32))


def saved(name):
    with np.load(A / name) as d:
        return np.concatenate([d[f"code_{s}"] for s in ("train", "val", "test")], 1)


own = r.standard_normal((2, n, 8))  # what one scan alone shows
def made(e, private, units=512, z=1.):
    x = np.hstack([z * Z.Z, e * Z.E])
    mix, extra = r.standard_normal((x.shape[1], units)), r.standard_normal((8, units))
    return np.stack([x @ mix / x.shape[1]**.5 + private * own[v] @ extra / 8**.5 + .7 * r.standard_normal((n, units)) for v in range(2)]).astype(np.float32)


code = {"S42": made(1.6 if world == "good" else .5, 0 if world == "good" else 1.5), "R42": made(.5, 1.5)}
s = made(2., 1.5, 32) if world == "hides" else made(0., 1.5, 32, 0.)
for k, name in (("S42", "style468_"), ("R42", "own468_")):
    f = B.format(name, "aeenc")
    np.savez(A / f"stage468/exports/{f}.npz", **{f"code_{a}": code[k][:, b] for a, b in Z.SPLIT.items()}, **{f"ids_{a}": Z.IDS[b] for a, b in Z.SPLIT.items()}, meta=json.dumps({"run": f, "step": 20000}))
    np.savez(A / f"stage468/style/{k}.npz", **changed(code[k], .1 if k == "S42" and world == "good" else 1.))
np.savez(A / "stage468/style/S42s.npz", **changed(s, 2.))
for k, f in (("s42", "stage333/exports/" + B.format("", "aeenc")), ("q42", "stage344/exports/" + B.format("", "aerecon"))):
    np.savez(A / f"stage420/style/{k}.npz", **changed(saved(f + ".npz"), .3))
new = n - int(np.load(A / "stage418five/local/people.npz")["n_train"])
e = .2 + .03 * r.random((2, new))
for arm in "SR":
    up = {"content of another person": 1.5, "style of another person": 1.2 if world == "good" else 1.01, "content of the other scan": 1.05, "average style": 1.1, "both of another person": 1.8}
    np.savez(A / f"stage468/errors_{arm}.npz", new=np.arange(new), own=e, **{k.replace(" ", "_"): e * v + .001 * r.standard_normal(e.shape) for k, v in up.items() if arm == "S" or k.startswith("content of an")})
for f in ("bank_n4_64", "stage105"):
    (A / f).mkdir(exist_ok=True)
site = r.integers(0, 6, n)
row = lambda i: dict(subject=str(Z.IDS[i]), excluded=0, group="CN", t1_file=f"x_{i}_t1.nii.gz", flair_file=f"x_{i}_flair.nii.gz", phase=f"ADNI{site[i] % 3}", field_strength="3.0", pair_gap_days=0)
for f in ("bank_n4_64/manifest.csv", "stage105/anchors.csv"):
    with open(A / f, "w", newline="") as h:
        w = csv.DictWriter(h, list(row(0)))
        w.writeheader()
        w.writerows(row(i) for i in range(n))
print("made", world, n, new)
