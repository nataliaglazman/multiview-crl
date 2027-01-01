"""Stage 497, gate 3: the lesion volumes read again, the readings by stage 433's second reader, the graphs by stage 488's second PC, the main word once more.
  python recount497.py [jobs]"""
import json
import math
import sys

import numpy as np

import nodes497 as N

O, F1 = N.O, N.F1
MAIN = [(v, s) for v in "nc" for s in N.SEEDS]


def lesions():
    import pandas as pd

    import adni439
    import look471 as L

    with np.load(L.L / "people.npz") as d:
        who, held = np.concatenate(adni439.ids()[0]).astype(str)[d["rows"]], d["held"]
    a = pd.read_csv(L.L / "anchors.csv", dtype=str).set_index("subject")
    t = pd.read_csv(N.TABLE, dtype=str, encoding="utf-8-sig")
    t = t[(t.STATUS.str.strip() != "BAD FLAIR") & t.TOTAL_WMH.notna()]
    t = t.assign(image=t.IMAGEUID.str.strip().str.lstrip("I"), volume=t.TOTAL_WMH.astype(float)).drop_duplicates(["PTID", "image"], keep="last").set_index(["PTID", "image"]).volume
    own = a.reindex(who)
    y = np.log(t.reindex(list(zip(who, own.flair_image_id.str.lstrip("I")))).to_numpy() + .1)
    size = np.log(own.icv.astype(float).to_numpy())
    y[~np.isfinite(size)] = np.nan
    fit = ~held & np.isfinite(y)
    d = np.column_stack([np.ones(len(y)), size])
    return y - d @ np.linalg.lstsq(d[fit], y[fit], rcond=None)[0]


def one(version, seed):
    F1.people()
    if str(N.C / "stage433") not in sys.path:
        sys.path += [str(N.C / "stage433"), str(N.HERE.parent / "stage488")]
    import pc331 as P
    from again433 import reader
    from recount488 import links_kept
    from scipy.stats import norm

    p, m, flair, rows = N.group(False)
    m[:, N.LESION] = flair
    train, new = np.flatnonzero(~p.held), np.flatnonzero(p.held)
    with np.load(O / f"local/{N.KIND[version]}_{seed}.npz") as d:
        x = np.hstack([(c[rows] - c[rows][train].mean(0)) / (c[rows][train].std(0) + 1e-12) for c in d["clean"].astype(float)])
    read = np.empty(m.shape)
    for fit, out in p.folds:
        for j in range(7):
            read[out, j] = reader(x[fit], m[fit, j], x[out])
    scores, crit = [], norm.ppf(.975)
    for t, true in zip(*P.draw(m, p.held, range(40 if N.TRIAL else 400))):
        on = links_kept(np.column_stack([read[new], t]), crit)
        real, got = {(i, j) for i in range(7) for j in range(7, 12) if true[i, j] or true[j, i]}, {(i, j) for i in range(7) for j in on[i] if j >= 7}
        scores.append(2 * len(real & got) / max(len(real) + len(got), 1))
    return version, seed, float(np.mean(scores))


def main(jobs):
    from joblib import Parallel, delayed

    import recount497 as me

    F1.people()
    from scipy.stats import t

    y = lesions()
    if N.TRIAL:
        y = y[np.random.default_rng(1).permutation(len(y))]
    with np.load(O / "local/lesions.npz") as d:
        same = np.array_equal(np.flatnonzero(np.isfinite(y)), d["keep"])
        far = {"lesion volumes": float(np.nanmax(np.abs(y - d["y"]))) if same else 9.}
    first = {(v, s): np.load(O / f"parts/{v}_{s}_side.npz")["FLAIR lesions, score"] for v, s in MAIN}
    for v, s, f in Parallel(n_jobs=jobs)(delayed(me.one)(*k) for k in MAIN):
        far[f"F1 {v}{s}"] = abs(f - float(first[v, s][0]))
    x = np.stack([first["n", s] - first["c", s] for s in N.SEEDS])
    a, b = 4 * np.var(x[:, 1:].mean(0)), np.var(x[:, 0], ddof=1) / 3
    half, mean = t.ppf(.975, (a + b) ** 2 / (b**2 / 2)) * (a + b) ** .5, x[:, 0].mean()
    word = "BETTER GRAPH" if mean >= .05 and mean - half > 0 else "WORSE GRAPH" if mean <= -.05 and mean + half < 0 else "NO CLEAR DIFFERENCE"
    ok = same and far["lesion volumes"] < 1e-6 and max(q for k, q in far.items() if k.startswith("F1")) <= .003 and word == json.loads((O / "answer.json").read_text())["words"]["1"]
    (O / "again.json").write_text(json.dumps({"ok": bool(ok), "distances": far, "word 1": word}, indent=1))
    print("SECOND PROGRAM", "AGREES" if ok else "DIFFERS", json.dumps({k: float(f"{q:.2g}") for k, q in far.items()}), word, flush=True)


if __name__ == "__main__":
    import recount497 as me

    me.main(int((sys.argv[1:] or [6])[0]))
