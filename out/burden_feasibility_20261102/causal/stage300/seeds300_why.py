"""Stage 300, seed stability: why do E's blocks agree less between seeds than C's? Post hoc, described (plan: NOTES.md, 22 Dec).
    python seeds300_why.py truth OUT.json      # a of each block from the seven factors, the views' style, and both
    python seeds300_why.py ranks OUT.json      # agreement per target component, by its share of variance; and P
Stage 184's functions unchanged; codes as in seeds300.py, each target turned to its principal components."""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

if sys.argv[1] == "ranks":
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
import numpy as np  # noqa: E402

import seeds300 as S  # noqa: E402

A = S.S184
ARMS = ("ER", "R")
SOURCES = (166, 167, 168)


def truth():
    paths = S.load()
    zc = np.load(paths[("ER", 166)])["zc_test"].astype(np.float64)
    z = zc[:, [0, 1, 2, 5, 6, 7, 8]]
    with np.load(A.SYN_STYLE) as d:
        style = np.hstack([d["t1"], d["flair"]]).astype(np.float64)[: len(z)]
    codes = {f"{arm}/{S.PARCELS[p]}/{s}": np.stack([S.turned(S.CODES[(arm, s)][v][:, 8 * p:8 * p + 8]) for v in range(2)])
             for arm in ("ER", "R", "untrained") for p in range(16) for s in S.SEEDS}
    got = A.truth_shares(codes, z, style, A.fold_list(len(z)))
    out = {}
    print(f"style columns: {style.shape[1]}; a (K'), views averaged, medians over the five seeds")
    print(f"  {'parcel':8s}" + "".join(f"{arm + ' ' + src:>24s}" for arm in ("ER", "R", "untrained") for src in ("content", "style", "content+style")))
    for p in S.PARCELS:
        line = f"  {p:8s}"
        for arm in ("ER", "R", "untrained"):
            for src in ("content", "style", "content+style"):
                v = [np.mean([got[f"{arm}/{p}/{s}"][src][w]["kernel"] for w in A.VIEWS]) for s in S.SEEDS]
                out[f"{arm}/{p}/{src}"] = [float(x) for x in v]
                line += f"{np.median(v):24.3f}"
        print(line)
    for arm in ("ER", "R", "untrained"):
        print(f"  {arm}: median over parcels " + ", ".join(f"{src} {np.median([np.median(out[f'{arm}/{p}/{src}']) for p in S.PARCELS]):.3f}" for src in ("content", "style", "content+style")))
    return out


def job(a):
    arm, p, s, v = a
    cut = slice(8 * p, 8 * p + 8)
    others = [t for t in S.SEEDS if t != s]
    targets = [S.turned(S.CODES[(arm, t)][v][:, cut]) for t in others]
    rows = []
    for t, tgt, (y, pred) in zip(others, targets, A.cross_fit(S.CODES[(arm, s)][v][:, cut], targets, A.fold_list(len(tgt_len(arm))))):
        r2 = 1 - ((y - pred["kernel"]) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)
        share = tgt.var(0) / tgt.var(0).sum()
        rows.append((arm, p, r2.tolist(), share.tolist(), float((r2 * share).sum())))
    return rows


def tgt_len(arm):
    return S.CODES[(arm, 166)][0]


def ranks():
    S.load()
    jobs = [(arm, p, s, v) for arm in ARMS for p in range(16) for s in SOURCES for v in range(2)]
    with ProcessPoolExecutor(6) as ex:
        rows = [r for part in ex.map(job, jobs) for r in part]
    out = {}
    for arm in ARMS:
        for name, keep in (("15 parcels without g09", lambda p: p != 9), ("g09", lambda p: p == 9)):
            r2 = np.array([r[2] for r in rows if r[0] == arm and keep(r[1])])
            sh = np.array([r[3] for r in rows if r[0] == arm and keep(r[1])])
            pw = np.array([r[4] for r in rows if r[0] == arm and keep(r[1])])
            out[f"{arm}/{name}"] = {"r2": np.median(r2, 0).tolist(), "share": np.median(sh, 0).tolist(), "weighted": float(np.median(pw))}
            print(f"{arm:3s} {name:24s} agreement by component " + " ".join(f"{x:.2f}" for x in np.median(r2, 0))
                  + " | share of variance " + " ".join(f"{x:.2f}" for x in np.median(sh, 0)) + f" | weighted by variance {np.median(pw):.3f}")
    return out


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(json.dumps({"truth": truth, "ranks": ranks}[sys.argv[1]](), indent=1))
