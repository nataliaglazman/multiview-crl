"""Stage 381, Natalia, 28 Dec, 02:17 their time: do FreeSurfer's measures leave less bias than our code only because every missing confounder in stage 380 was a FreeSurfer measure? The same test with
missing confounders that FreeSurfer did not make. What counts: NOTES.md. No training. Group results only.   python outside381.py OUT.json INPUT_FLAGS"""
import argparse
import json
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

import both304 as B
import fair344 as O
import rest380 as R
import ways323 as M
from left381 import SKIP

FAMILIES = ("hippocampal subfields", "cognition and diagnosis", "fluids and PET", "white matter")  # beside the DTI measures; the last is then UC Davis's lesion volume alone
HIPPOCAMPUS = ["ST29SV", "ST88SV"]
G = {}


def task(t):
    """One input for some measures of one group of people: (bias with nothing adjusted, unread share, bias left by way)."""
    where, what, run, js = t
    g, seed = G["groups"][where], G["seed"]
    r, held, y, names = g["rows"], g["held"], g["y"][:, js], [g["names"][j] for j in js]
    if what == "list" and where == "own":  # one measure, from its own list
        keep = [i for i, x in enumerate(R.NAMES) if x not in R.LIST[js[0]]["out A"]]
        got = M.estimate(G["table"][r][:, keep], y, names, held, seed)
    elif what == "list":
        got = M.estimate(G["table"][r], y, names, held, seed)
    elif what == "list + code":
        got = R.estimate(G["table"][r], G["code"][run][r], y, names[0], held, seed)[0]
    else:
        got = M.estimate(G[what][run][r], y, names, held, seed)
    ways = list(M.WAYS)
    return t, got[0], got[1], got[2][ways.index(M.GENTLE)], got[2][ways.index("as now")]


def tasks(where, what, size):
    n = len(G["groups"][where]["names"])
    return [(where, what, run, list(range(i, min(n, i + size)))) for run in (range(1) if what == "list" else range(3)) for i in range(0, n, size)]


def run_all(pool, todo, got):
    t0 = time.time()
    for t, price, unread, bias, usual in pool.imap_unordered(task, todo):
        where, what, run, js = t
        n = len(G["groups"][where]["names"])
        d = got.setdefault((where, what), {k: np.full((1 if what == "list" else 3, 1001, n), np.nan) for k in ("price", "reading", "bias", "usual")})
        for k, v in (("price", price), ("reading", 1 - unread), ("bias", bias), ("usual", usual)):
            d[k][run][:, js] = v
    print(f"{len(todo)} parts in {time.time() - t0:.0f} s", flush=True)


def summary(got):
    out = {}
    weigh = {"own": {"FreeSurfer's own measures": R.weights("families alike")}}
    for where, g in G["groups"].items():
        if where in ("own", "check"):
            continue
        fam = np.array(g["family"])
        weigh[where] = {f: (fam == f) / (fam == f).sum() for f in dict.fromkeys(g["family"])}
        if where == "DTI":
            weigh[where] |= {f"DTI, {k}": np.array([x == k or x.startswith(k + "_") for x in g["names"]], float) for k in ("fa", "md", "rd", "ad")}
            weigh[where] = {k: w / w.sum() for k, w in weigh[where].items() if w.sum()}
    drawn = {}
    for where, ws in weigh.items():
        g = G["groups"][where]
        for name, w in ws.items():
            label = name if where in ("own", "DTI") else f"{name}, {int((w > 0).sum())} measures, {len(g['rows'])} people"
            o = out[label] = {"measures": int((w > 0).sum()), "people": [len(g["rows"]), int(g["held"].sum())], "nothing adjusted": float(got[where, "list"]["price"][0, 0] @ w)}
            for what in ("list", "code", "code, T1 alone", "list + code"):
                if (where, what) in got:
                    assert np.isfinite(got[where, what]["bias"]).all()
                    o[what] = {k: O.ends(R.runs_of(got[where, what][k] @ w)) for k in ("bias", "usual", "reading")}
            for p, q in (("list", "code"), ("list", "code, T1 alone"), ("list + code", "list")):
                if (where, p) in got and (where, q) in got:
                    o[f"{p} against {q}"] = {k: R.gap(got[where, p], got[where, q], w, k) for k in ("bias", "usual", "reading")}
                    a, b = (np.median(got[where, x]["bias"][:, 0], 0) for x in (p, q))
                    o[f"{p} against {q}"]["first leaves less"] = int(((a < b) & (w > 0)).sum())
            drawn[label] = {k: R.runs_of(got[where, "code"][k] @ w) - R.runs_of(got[where, "list"][k] @ w) for k in ("bias", "usual", "reading")}
    own, dti = (drawn[k] for k in ("FreeSurfer's own measures", "DTI"))
    out["gap on FreeSurfer's own measures minus gap on DTI"] = {k: O.ends(own[k] - dti[k]) for k in own}
    d, e = out["DTI"]["list against code"]["bias"], out["gap on FreeSurfer's own measures minus gap on DTI"]["bias"]
    out["answer"] = "YES" if d[1] <= 0 else "PARTLY" if e[1] > 0 else "NO"
    return out


def show(out):
    f = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
    for k, o in out.items():
        if not isinstance(o, dict) or "measures" not in o:
            print(f"{k}: " + ("; ".join(f"{y} {f(v)}" for y, v in o.items()) if isinstance(o, dict) else o))
            continue
        print(f"{k}: {o['measures']} measures, {o['people'][0]} people, {o['people'][1]} new; nothing adjusted {o['nothing adjusted']:.3f}")
        for what, v in o.items():
            if isinstance(v, dict):
                print(f"   {what:32s} bias {f(v['bias'])} usual {f(v['usual'])} R2 {f(v['reading'])}" + (f"; share of the bias left {v['bias'][0] / o['nothing adjusted']:.0%}" if "against" not in what else f"; first leaves less for {v['first leaves less']}"))
    print(flush=True)


def main():
    import score281 as S

    p = argparse.ArgumentParser()
    p.add_argument("out")
    for flag in B.FLAGS:
        p.add_argument(flag, required=True)
    a = p.parse_args()
    t0 = time.time()
    R.files_cmd(a)
    codes, ids = R.load(a.adni, "F16", "side")
    names, rows, y, held, seed = R.X.table(ids, a)
    every = np.concatenate(ids).astype(str)
    values, family, _, _ = S.clinical_labels(a, every, list(np.asarray(ids[0]).astype(str)))
    who = every[rows]
    G.update(seed=seed, table=y[:, [names.index(x) for x in R.NAMES]], code=[codes[f"F16_{i}"][rows] for i in range(3)])
    t1 = R.load(a.adni, "F16", "T1")[0]
    G["code, T1 alone"] = [t1[f"F16_{i}"][rows] for i in range(3)]
    assert all(c.shape == (len(rows), 1024) and t.shape == (len(rows), 512) and np.array_equal(c[:, :512], t) for c, t in zip(G["code"], G["code, T1 alone"]))
    dti = sorted(x for x, f in family.items() if f == "white matter" and x != "wmh_ucd")
    by = {}
    for x in sorted(set(family) - set(SKIP) - set(dti)):
        r = tuple(i for i, s in enumerate(who) if x in values[s])
        if family[x] in FAMILIES and len(r) >= 250 and held[list(r)].sum() >= 50 and np.std([values[who[i]][x] for i in r]) > 0:
            by.setdefault(r, []).append(x)
    group = lambda r, xs: {"rows": r, "held": held[r], "names": xs, "family": [family[x] for x in xs], "y": np.array([[values[who[i]][x] for x in xs] for i in r], dtype=float)}
    at = np.array([i for i, s in enumerate(who) if all(x in values[s] for x in dti)])
    G["groups"] = {"DTI": group(at, dti) | {"family": ["DTI"] * len(dti)}, "own": {"rows": at, "held": held[at], "names": R.NAMES, "y": G["table"][at]},
                   "check": {"rows": np.arange(len(rows)), "held": held, "names": HIPPOCAMPUS, "y": G["table"][:, [R.NAMES.index(x) for x in HIPPOCAMPUS]]}}
    G["groups"] |= {f"group {j}": group(np.array(r), xs) for j, (r, xs) in enumerate(by.items())}
    print(f"{len(dti)} DTI measures, {len(at)} people, {int(held[at].sum())} new; {len(by)} other groups, {sum(map(len, by.values()))} measures; loaded in {time.time() - t0:.0f} s", flush=True)
    got, others = {}, [k for k in G["groups"] if k.startswith("group")]
    with get_context("fork").Pool(14) as pool:
        run_all(pool, [("check", "code", 0, [0, 1])], got)
        old = R.old(a.adni, "F16", "side", HIPPOCAMPUS)
        far = max(float(np.abs(got["check", "code"][k][0] - old[k][0]).max()) for k in ("bias", "usual", "reading"))
        print(f"CHECK hippocampus volume repeats stage 371 to {far:.1e}", flush=True)
        assert far <= R.ROUND, far
        run_all(pool, tasks("DTI", "list", 5) + tasks("DTI", "code", 5) + tasks("DTI", "code, T1 alone", 5) + tasks("own", "list", 1) + tasks("own", "code", 9)
                + [t for k in others for what in ("list", "code", "code, T1 alone") for t in tasks(k, what, 5)], got)
        out = summary(got)
        show(out)
        Path(a.out).write_text(json.dumps(out | {"check": far}))
        print("FIRST PART DONE", flush=True)
        run_all(pool, [t for k in ["DTI", *others] for t in tasks(k, "list + code", 1)], got)
    out = summary(got)
    show(out)
    each = {k: {what: {y: np.median(got[k, what][y][:, 0], 0).tolist() for y in ("bias", "reading")} for what in ("list", "code", "list + code") if (k, what) in got} | {"names": list(G["groups"][k]["names"])} for k in G["groups"] if k != "check"}
    Path(a.out).write_text(json.dumps(out | {"check": far, "each": each}))
    print(f"DONE in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
