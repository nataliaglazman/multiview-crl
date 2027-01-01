"""Stage 498, gate 5: the lesion volumes read again, the readings by stage 433's second reader, the graphs by stage 488's second PC, own intervals and words.
Shared with the first program: who the people are, their folds and FreeSurfer measures, the made-up studies, the subsets of people.
  python recount498.py graphs | compare O --adni A [--jobs J]"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

import recount496 as R6
import score496 as S

SEEDS = (42, 1, 2)
MAIN = [(v, s) for v in "RACnsNE" for s in S.COPIES[v]]


def volumes(A):
    """The lesion volume of each of the 982 people, without the line on head size; nan where there is none."""
    import read384 as Q

    p = Q.people_of(A / "stage384", "all")
    who = [str(x) for x in np.load(A / "stage384/ids.npy")[p.rows]]
    head, *rows = csv.reader((A / "stage173/tables/UCD_WMH_07Dec2026.csv").read_text(encoding="utf-8-sig").splitlines())
    person, image, status, ml = (head.index(x) for x in ("PTID", "IMAGEUID", "STATUS", "TOTAL_WMH"))
    table = {(r[person].strip(), r[image].strip().removeprefix("I")): r[ml].strip() for r in rows if r[status].strip() != "BAD FLAIR" and r[ml].strip()}
    top, *own = csv.reader((A / "stage105/anchors.csv").read_text().splitlines())
    s, i, c = (top.index(x) for x in ("subject", "flair_image_id", "icv"))
    of = {r[s]: (r[i].strip().removeprefix("I"), r[c]) for r in own}
    y, size = np.full(len(who), np.nan), np.ones(len(who))
    for k, q in enumerate(who):
        flair, icv = of.get(q, ("", ""))
        if flair and icv and (q, flair) in table:
            y[k], size[k] = math.log(float(table[q, flair]) + .1), math.log(float(icv))
    fit = np.flatnonzero(~p.held & ~np.isnan(y))
    d = np.column_stack([np.ones(len(y)), size])
    return p, y - d @ np.linalg.solve(d[fit].T @ d[fit], d[fit].T @ y[fit])


def graph(O, A, version, seed):
    import pc331 as P
    from again433 import reader
    from scipy.stats import norm

    p, y = volumes(A)
    keep, (big, seven) = np.flatnonzero(~np.isnan(y)), S.measures(p)
    m = big[keep][:, seven]
    m[:, 2] = y[keep]
    m, held, home = (m - m.mean(0)) / m.std(0), p.held[keep], {int(k): i for i, k in enumerate(keep)}
    train = np.flatnonzero(~held)
    with np.load(A / f"stage496/local/code_{version}_{seed}.npz") as d:
        x = np.hstack([(c - c[train].mean(0)) / (c[train].std(0) + 1e-12) for c in d["clean"][:, p.rows[keep]].astype(float)])
    read = np.empty(m.shape)
    for fit, out in p.folds:
        fit, out = (np.array([home[int(k)] for k in q if int(k) in home]) for q in (fit, out))
        for j in range(7):
            read[out, j] = reader(x[fit], m[fit, j], x[out])
    scores = []
    for t, true in zip(*P.draw(m, held, range(100 if S.trial() else 400))):
        on = R6.links_kept(np.column_stack([read[held], t]), norm.ppf(.975))
        real, got = {(i, j) for i in range(7) for j in range(7, 12) if true[i, j] or true[j, i]}, {(i, j) for i in range(7) for j in on[i] if j >= 7}
        scores.append(2 * len(real & got) / max(len(real) + len(got), 1))
    (O / "again").mkdir(exist_ok=True)
    (O / f"again/{version}_{seed}.json").write_text(json.dumps(float(np.mean(scores))))
    print("AGAIN", version, seed, flush=True)


def graphs(a):
    from joblib import Parallel, delayed

    import recount498 as me

    Parallel(n_jobs=a.jobs)(delayed(me.graph)(a.o, a.adni, v, s) for v, s in MAIN)
    print("GRAPHS AGAIN", len(MAIN), flush=True)


def words(score):
    """score(version) -> (copies, 1 + subsets). Every word of RULES.md."""
    out = {}
    for name, x, y in (("1, code", "R", "C"), ("1, answers", "A", "C")):
        v, lo, hi = R6.by_subsets(score(x) - score(y))
        out[name] = "BETTER GRAPH" if v >= .05 and lo > 0 else "WORSE GRAPH" if v <= -.05 and hi < 0 else "NO CLEAR DIFFERENCE"
    for name, x, y in (("2, code", "n", "N"), ("2, answers", "s", "E")):
        v, lo, hi = R6.by_subsets(score(x) - score(y))
        out[name] = "FORMULA DOES AS WELL" if hi < .05 else "NEEDS THE NETWORK" if v >= .05 and lo > 0 else "CAN'T TELL"
    return out


def compare(a):
    _, y = volumes(a.adni)
    with np.load(a.o / "local/lesions.npz") as d:
        same = np.array_equal(np.flatnonzero(~np.isnan(y)), d["keep"])
        far = {"lesion volumes": float(np.nanmax(np.abs(y - d["y"]))) if same else 9.}
    first = {(v, s): np.load(a.o / f"parts/{v}_{s}_side.npz")["merged, score"] for v, s in MAIN}
    far |= {f"F1 {v}{s}": abs(json.loads((a.o / f"again/{v}_{s}.json").read_text()) - float(x[0])) for (v, s), x in first.items()}
    mine, theirs = words(lambda v: np.stack([first[v, s] for s in S.COPIES[v]])), json.loads((a.o / "answer.json").read_text())["words"]
    top = max(v for k, v in far.items() if k.startswith("F1"))
    ok = bool(same and far["lesion volumes"] < 1e-6 and top <= .003 and mine == theirs)
    (a.o / "again.json").write_text(json.dumps({"ok": ok, "distances": far, "words, second program": mine}, indent=1))
    print("SECOND PROGRAM", "AGREES" if ok else "DIFFERS", f"lesion volumes {far['lesion volumes']:.1e}, F1 {top:.1e}, same words {mine == theirs}", flush=True)


if __name__ == "__main__":
    import recount498 as me

    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("graphs", "compare"))
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path)
    q.add_argument("--jobs", type=int, default=8)
    a = q.parse_args()
    getattr(me, a.what)(a)
