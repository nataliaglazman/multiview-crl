"""Stage 381, Natalia, 28 Dec, 03:28 their time: "What about the autoencoder? How much bias is left for it" - outside381.py's test on the 100 diffusion measures with the autoencoders and the contrastive
code beside them, alone and with FreeSurfer's list. What counts: NOTES.md. No training. Group results only.   python auto381.py PARTS_DIR SEED OUT.json INPUT_FLAGS"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

import share381 as H  # takes PARTS_DIR and SEED from the command line
import adni_anchors as A
import all371 as X
import both304 as B
import fair344 as O
import outside381 as S
import pairs328 as P
import rest380 as R
import ways323 as M

KINDS = {"T40": "tuned autoencoder, whole brain, 2 mm", "Se": "contrastive, whole brain, 2 mm", "Ap": "autoencoder, 16 regions, 1 mm", "F16": "contrastive, 16 regions, 1 mm"}
G = {}


def task(t):
    _, what, run, js = t
    kind, how = what.split("-")
    x, y, names = G["codes"][kind][run], G["y"][:, js], [G["names"][j] for j in js]
    if how == "list":
        got = R.estimate(G["table"], x, y, names[0], G["held"], G["seed"])[0]
    else:
        got = M.estimate(x[:, :512] if how == "T1" else x, y, names, G["held"], G["seed"])
    ways = list(M.WAYS)
    return t, got[0], got[1], got[2][ways.index(M.GENTLE)], got[2][ways.index("as now")]


def stack(folder, name, runs, size, n):
    """{bias, usual, reading: (runs, 1001, measures)} from saved parts."""
    got = {k: np.full((runs, 1001, n), np.nan) for k in ("bias", "usual", "reading")}
    for run in range(runs):
        for j in range(0, n, size):
            with np.load(Path(folder) / f"{name}_{run}_{j}.npz") as d:
                got["reading"][run][:, j : j + size], got["bias"][run][:, j : j + size], got["usual"][run][:, j : j + size] = 1 - d["arr_1"], d["arr_2"], d["arr_3"]
    assert all(np.isfinite(v).all() for v in got.values()), name
    return got


def main():
    import score281

    p = argparse.ArgumentParser()
    p.add_argument("out")
    for flag in B.FLAGS:
        p.add_argument(flag, required=True)
    a = p.parse_args()
    t0 = time.time()
    _, ids = R.load(a.adni, "F16", "side")
    names, rows, y, held, seed = X.table(ids, a)
    every = np.concatenate(ids).astype(str)
    values, family, _, _ = score281.clinical_labels(a, every, list(np.asarray(ids[0]).astype(str)))
    who = every[rows]
    dti = sorted(x for x, f in family.items() if f == "white matter" and x != "wmh_ucd")
    at = np.array([i for i, s in enumerate(who) if all(x in values[s] for x in dti)])
    G.update(seed=seed, held=held[at], names=dti, y=np.array([[values[s][x] for x in dti] for s in who[at]], dtype=float), table=y[at][:, [names.index(x) for x in R.NAMES]], codes={})
    for k in ("T40", "Se", "Ap"):
        for f, h in X.FILES[k]:
            assert hashlib.sha256((Path(a.adni) / f).read_bytes()).hexdigest()[:12] == h, f
        reps, mine = A.representations({f"{k}_{i}": str(Path(a.adni) / f) for i, (f, _) in enumerate(X.FILES[k])}, {}, [], None)
        place = {s: j for j, s in enumerate(np.concatenate(mine).astype(str))}
        order = np.array([place[s] for s in who[at]])
        G["codes"][k] = [np.hstack([P.columns(reps[f"{k}_{i}"], h) for h in ("T1", "FLAIR")])[order] for i in range(len(reps))]
        assert all(c.shape == (len(at), 1024) for c in G["codes"][k])
    n, runs, old = len(dti), {k: len(v) for k, v in G["codes"].items()} | {"F16": 3}, Path(a.adni) / "stage381/parts"
    print(f"{n} DTI measures, {len(at)} people, {int(held[at].sum())} new; runs {runs}; loaded in {time.time() - t0:.0f} s", flush=True)
    S.task, S.get_context = task, H.Context
    w, f = np.full(n, 1 / n), lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
    got = {"list alone": stack(old, "DTI_list", 1, 5, n)} | {f"F16-{h}": stack(old, f"DTI_{s}", 3, 5, n) for h, s in (("both", "code"), ("T1", "codeT1alone"))}
    nothing = float(np.mean([np.load(old / f"DTI_list_0_{j}.npz")["arr_0"][0].mean() for j in range(0, n, 5)]))
    out = {"nothing adjusted": nothing, "people": [len(at), int(held[at].sum())], "left": {}, "gaps": {}}
    one = lambda v, i: {k: x[[i]] for k, x in v.items()}
    with H.Context("fork").Pool(14) as pool:
        for hows, size in ((("both", "T1"), 5), (("list",), 1)):
            todo = [("auto", f"{k}-{h}", run, list(range(i, min(n, i + size)))) for h in hows for k in G["codes"] for run in range(runs[k]) for i in range(0, n, size)]
            for _ in pool.imap_unordered(None, todo):
                pass
            for h in hows:
                got |= {f"{k}-{h}": stack(H.DIR, f"auto_{k}-{h}", runs[k], size, n) for k in G["codes"]}
            if "list" in hows:
                got["F16-list"] = stack(old, "DTI_list+code", 3, 1, n)
            for k, v in got.items():
                out["left"][k] = {q: O.ends(R.runs_of(v[q] @ w)) for q in v} | {"runs": (v["bias"][:, 0] @ w).tolist()}
            for h in hows:
                pairs = [(f"Se-{h}", got[f"Se-{h}"], f"T40-{h}", got[f"T40-{h}"]), (f"F16-{h} run 0", one(got[f"F16-{h}"], 0), f"Ap-{h}", got[f"Ap-{h}"]), (f"F16-{h}", got[f"F16-{h}"], f"Se-{h}", got[f"Se-{h}"])]
                pairs += [(f"{k}-{h}", got[f"{k}-{h}"], "list alone", got["list alone"]) for k in KINDS]
                for p1, v1, p2, v2 in pairs:
                    g = {q: R.gap(v1, v2, w, q) for q in ("bias", "usual", "reading")}
                    out["gaps"][f"{p1} against {p2}"] = g | {"word": X.word(g["bias"], R.LINE), "first leaves less": int((np.median(v1["bias"][:, 0], 0) < np.median(v2["bias"][:, 0], 0)).sum())}
            print(f"nothing adjusted {nothing:.3f}; list: with FreeSurfer's list; {time.time() - t0:.0f} s")
            for k, v in out["left"].items():
                print(f"   {k:12s} bias {f(v['bias'])} ({v['bias'][0] / nothing:.0%}) usual {f(v['usual'])} R2 {f(v['reading'])} runs {', '.join(f'{x:.3f}' for x in v['runs'])}")
            for k, v in out["gaps"].items():
                print(f"   {k:32s} bias {f(v['bias'])} {v['word']}; usual {f(v['usual'])}; R2 {f(v['reading'])}; first leaves less for {v['first leaves less']}")
            print("PART DONE", flush=True)
            Path(a.out).write_text(json.dumps(out))
    print(f"DONE in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    H.DIR.mkdir(parents=True, exist_ok=True)
    main()
