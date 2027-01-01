"""Recount of collect402.py's agreement numbers (reasons 1 and 2) with numpy alone, written from RULES.md's words and not from
answers402.py. Group results only.

  python recount_why.py ADNI --offsets CSV --out JSON [--jobs 4]
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

SPLITS = ("train", "val", "test")


class Bank:
    def __init__(self, root):
        self.parts = {v: [np.load(Path(root) / f"{s}_{v}.npy", mmap_mode="r") for s in SPLITS] for v in ("t1", "flair")}
        self.ids = [np.load(Path(root) / f"{s}_ids.npy", allow_pickle=True).astype(str) for s in SPLITS]
        self.sizes = [len(i) for i in self.ids]
        self.starts = np.r_[0, np.cumsum(self.sizes)]
        self.edge = self.parts["t1"][0].shape[1]

    def person(self, view, i):
        k = int(np.searchsorted(self.starts, i, side="right")) - 1
        return self.parts[view][k][i - self.starts[k]]


def patch_means(x, s):
    d, h, w = x.shape
    return x if s == 1 else x.reshape(d // s, s, h // s, s, w // s, s).mean((1, 3, 5))


def three(x, axis):
    """Sum over a cell and its two neighbours along one axis; outside the volume counts as nothing."""
    x = np.moveaxis(x, axis, 0)
    y = x.copy()
    y[1:] += x[:-1]
    y[:-1] += x[1:]
    return np.moveaxis(y, 0, axis)


def around(x):
    top = three(three(three(x, 0), 1), 2)
    return top / three(three(three(np.ones_like(x), 0), 1), 2)


def local(bank, view, rows, z, s, block, count=False):
    """People x cells of the slab [z, z + block): each patch minus the mean of its 27; and how often the area holds brain."""
    lo, hi = max(0, z - s), min(bank.edge, z + block + s)
    skip, keep = (z - lo) // s, block // s
    out, filled = [], 0.0
    for i in rows:
        x = np.asarray(bank.person(view, i)[lo:hi], np.float32)
        p = patch_means(x, s)
        out.append((p - around(p))[skip : skip + keep].ravel())
        if count:
            filled = filled + (x != 0)
    if not count:
        return np.stack(out)
    return np.stack(out), around(patch_means((filled / len(rows)).astype(np.float32), s))[skip : skip + keep].ravel()


def broad(bank, view, fit, groups):
    """An intercept and the scores on the fitting people's four main patterns of 27 block means."""
    e = bank.edge // 3

    def blocks(rows):
        return np.stack([np.asarray(bank.person(view, i), np.float64).reshape(3, e, 3, e, 3, e).mean((1, 3, 5)).ravel() for i in rows])

    a = blocks(fit)
    mean = a.mean(0)
    vals, vecs = np.linalg.eigh(np.cov(a.T))
    axes = vecs[:, ::-1][:, :4] / np.sqrt(vals[::-1][:4])
    return [np.column_stack([np.ones(len(r)), (b - mean) @ axes]).astype(np.float32) for r, b in [(fit, a)] + [(g, blocks(g)) for g in groups]]


def corr2(a, b):
    a, b = a - a.mean(0), b - b.mean(0)
    return (a * b).sum(0) ** 2 / np.maximum((a * a).sum(0) * (b * b).sum(0), 1e-30)


def slab(bank, fit, groups, design, z, s, block):
    """Per block: the best place's squared correlation in the fitting people, and that place's in each group."""
    left, full = [], True
    for view in ("t1", "flair"):
        x, filled = local(bank, view, fit, z, s, block, count=True)
        q = design[view]
        coef = np.linalg.lstsq(q[0], x, rcond=None)[0]
        left.append((x - q[0] @ coef, coef))
        full = full & (filled >= 0.90)
    r = np.where(full, corr2(left[0][0], left[1][0]), 0.0)
    m, c = bank.edge // s, block // s
    n = bank.edge // block
    cells = np.arange(len(r)).reshape(c, m, m).reshape(c, n, c, n, c).transpose(1, 3, 0, 2, 4).reshape(n * n, -1)
    at = cells[np.arange(len(cells)), r[cells].argmax(1)]
    got = [r[at]]
    for g, rows in enumerate(groups):
        pair = [local(bank, v, rows, z, s, block)[:, at] - design[v][g + 1] @ left[k][1][:, at] for k, v in enumerate(("t1", "flair"))]
        got.append(corr2(*pair))
    return np.stack(got)


def agreement(bank, fit, groups, sizes, block, jobs):
    design = {v: broad(bank, v, fit, groups) for v in ("t1", "flair")}
    out = []
    for s in sizes:
        r = np.concatenate(Parallel(jobs)(delayed(slab)(bank, fit, groups, design, z, s, block) for z in range(0, bank.edge, block)), 1)
        out.append((r[1:] * r[0]).sum(1) / r[0].sum())
    return np.array(out)  # patch sizes x groups


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("adni", type=Path)
    ap.add_argument("--offsets", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--bank", default="bank_n4_192")
    a = ap.parse_args()
    t0, res = time.time(), {}
    old, new = Bank(a.adni / "bank_n4_96"), Bank(a.adni / "bank_n4_96_coreg")
    where = {s: i for i, s in enumerate(np.concatenate(old.ids))}
    rows = np.array([where[s] for s in np.concatenate(new.ids)])
    n = new.sizes[0]
    for name, bank, r in (("stored", old, rows), ("aligned", new, np.arange(len(rows)))):
        res[f"2 mm {name}"] = agreement(bank, r[:n], [r[n:]], (1,), 3, a.jobs)[:, 0].tolist()
        print(f"[{time.time() - t0:.0f} s]", name, res[f"2 mm {name}"], flush=True)
    fine = Bank(a.adni / a.bank)
    n, total = fine.sizes[0], sum(fine.sizes)
    res["1 mm new people"] = agreement(fine, np.arange(n), [np.arange(n, total)], (1, 2), 6, a.jobs)[:, 0].tolist()
    print(f"[{time.time() - t0:.0f} s]", "1 mm", res["1 mm new people"], flush=True)
    with open(a.offsets) as f:
        mm = {r["subject"]: float(r["offset_mm"]) for r in csv.DictReader(f)}
    known = [i for i, s in enumerate(np.concatenate(fine.ids)) if s in mm]
    order = sorted(known, key=lambda i: mm[np.concatenate(fine.ids)[i]]) if len(known) < 50 else np.array(known)[np.argsort([mm[s] for s in np.concatenate(fine.ids)[known]], kind="stable")]
    best, middle, worst = (np.sort(x) for x in np.array_split(np.asarray(order), 3))
    r = agreement(fine, middle, [best, worst], (1, 2), 6, a.jobs)
    res["best third"], res["worst third"] = r[:, 0].tolist(), r[:, 1].tolist()
    print(f"[{time.time() - t0:.0f} s]", "thirds", res["best third"], res["worst third"], flush=True)
    a.out.write_text(json.dumps(res, indent=1))
    print("DONE recount", flush=True)


if __name__ == "__main__":
    main()
