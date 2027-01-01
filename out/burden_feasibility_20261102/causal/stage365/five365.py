"""Stage 365 (rules in NOTES.md, written before this code): does the bias rule, price x unread share, hold when five brain measures act together? Stage
323's `several` study made again: what drives the treatment (u) and the outcome (v) is read from every code with stage 323's own reader, folds, people and
resamples. This script saves the shares that could not be read; read365.py compares them with the bias stage 323 found. Nothing is trained. Group
results only: no subject ID, no per-person value.

  python five365.py list                                                                             # the parts: HOW CODE CHUNK
  python five365.py part OUT.npz --how both|T1|FLAIR --code E|R|A|X|W|Wraw|P|Praw|true --chunk I/N --measures F <input flags>        # cluster
"""

import argparse
import time
from pathlib import Path

import numpy as np

import bias304 as F
import both304 as B
import core281 as C
import studies323 as D
import ways323 as M

SHOWN = ("as now", "a tenth")
PARTS = [(h, c, "0/1") for h in ("both",) + C.VIEWS for c in D.CODES] + [("both", D.TRUE, f"{i}/6") for i in range(6)]


def sets(z, names, pick):
    """The five measures of each set (sets, 5), what drives the treatment and the outcome (people, sets) each, and the drawn studies, all stage 323's own."""
    drawn = [D.several(z, j, names[j]) for j in pick]
    studies = [D.studies(z, names, j)["several"] for j in pick]
    u, v = (np.column_stack([d[i] for d in drawn]) for i in (1, 2))
    assert np.array_equal(u, np.hstack([s[0] for s in studies]))
    return np.array([d[0] for d in drawn]), u, v, np.hstack([s[1] for s in studies]), np.hstack([s[2] for s in studies])


def price(w, a, y, q):
    """The bias with nothing adjusted, the mean over each set's studies: (1 + resamples, sets)."""
    return F.price(w, a, y).reshape(len(w), q, -1).mean(2)


def unread_both(w, u, v, pu, pv):
    """The share of what u and v have in common that the code cannot read: (1 + resamples, sets)."""
    return (w @ ((u - pu) * (v - pv))) / (w @ (u * v) - (w @ u) * (w @ v) / w.sum(1)[:, None])


def shares(x, u, v, held, seed):
    """One code (people, columns). {"u", "v", "both"}: the unread shares, each (ways, 1 + resamples, sets), in the held-out people. "as now": u and v with
    their own settings. "a tenth": both with v's settings and a tenth of the penalties, as the gentler adjustment reads treatment and outcome."""
    import code_to_code as T

    n, w = len(x), F.weights(int(held.sum()), seed)
    pu, pv = {way: np.zeros(u.shape) for way in SHOWN}, {way: np.zeros(v.shape) for way in SHOWN}
    for h in T.fold_list(n):
        fit = np.setdiff1d(np.arange(n), h)
        _, got = M.fold_fits(*T.standardize(x[fit], x[h]), u[fit], u[fit], v[fit])
        for way in SHOWN:
            pu[way][h], pv[way][h] = got[way]
    u, v = u[held], v[held]
    return {"u": np.array([F.unread(w, u, pu[way][held]) for way in SHOWN]), "v": np.array([F.unread(w, v, pv[way][held]) for way in SHOWN]),
            "both": np.array([unread_both(w, u, v, pu[way][held], pv[way][held]) for way in SHOWN])}


def part_cmd(a):
    import adni_anchors as A

    t0 = time.time()
    if a.code == D.TRUE:
        codes, ids = None, A.representations({"any": str(Path(a.adni) / "stage317" / "codes" / "W512_s0.npz")}, {}, [], None)[1]
    else:
        codes, ids = D.load(a)
    table, rows, y, _, seed = B.table("whole", ids, a)
    held, names = rows >= len(ids[0]), F.measures_of(a.measures)
    z = D.unit(y[:, [table.index(x) for x in names]])
    i, n = (int(x) for x in a.chunk.split("/"))
    pick = list(range(len(names)))[i::n]
    five, u, v, treated, outcome = sets(z, names, pick)
    if a.code == D.TRUE:
        each = [shares(z[:, five[j]], u[:, [j]], v[:, [j]], held, seed) for j in range(len(pick))]
        copies = [{k: np.concatenate([e[k] for e in each], axis=-1) for k in each[0]}]
    else:
        order = np.random.default_rng(323).permutation(len(rows)) if a.code == "X" else np.arange(len(rows))
        copies = [shares(x[rows][order], u, v, held, seed) for x in codes]
    np.savez(a.out, names=[names[j] for j in pick], ways=SHOWN, held=int(held.sum()), price=price(F.weights(int(held.sum()), seed), treated[held], outcome[held], len(pick)),
             **{f"unread {k}": np.array([c[k] for c in copies]) for k in copies[0]})
    print(f"PART {a.how} {a.code} {a.chunk}: {len(pick)} sets, {len(copies)} copies, {int(held.sum())} held out, {time.time() - t0:.0f} s", flush=True)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("part")
    r.add_argument("out")
    r.add_argument("--how", choices=B.HOW, required=True)
    r.add_argument("--code", choices=(*D.CODES, D.TRUE), required=True)
    r.add_argument("--chunk", required=True)
    for flag in ("--measures", *B.FLAGS):
        r.add_argument(flag, required=True)
    sub.add_parser("list")
    a = p.parse_args()
    {"part": part_cmd, "list": lambda a: print("\n".join(" ".join(x) for x in PARTS))}[a.cmd](a)


if __name__ == "__main__":
    main()
