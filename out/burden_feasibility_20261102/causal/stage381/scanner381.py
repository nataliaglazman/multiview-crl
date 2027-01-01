"""Stage 381: is our code's lead for the diffusion scan's measures (outside381.py) only the scanner, age or sex? The same test with those adjusted for in both arms. What counts: NOTES.md.
No training. Group results only.   python scanner381.py PARTS_DIR SEED OUT.json INPUT_FLAGS"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

import share381 as H  # takes PARTS_DIR and SEED from the command line
import bias304 as F
import both304 as B
import fair344 as O
import left381 as L
import outside381 as S
import rest380 as R
import ways323 as M

G, FIRST = S.G, "scanner, age, sex"


def inputs(what, run):
    return G["table"] if what == "list" else G[what][run]


def task(t):
    _, what, run, js = t
    y, names = G["y"][:, js], [G["names"][j] for j in js]
    got = M.estimate(G["cov"], y, names, G["held"], G["seed"]) if what == FIRST else R.estimate(G["cov"], inputs(what, run), y, names[0], G["held"], G["seed"])[0]
    ways = list(M.WAYS)
    return t, got[0], got[1], got[2][ways.index(M.GENTLE)], got[2][ways.index("as now")]


def beyond(t):
    x, new = inputs(*t), G["held"]
    p = L.cross(x - L.cross(G["cov"], x), G["e"])
    v = (G["w"] @ (G["base"] - ((G["e"] - p) ** 2)[new])) / G["total"]
    return t, v.mean(1)


def main():
    import score281
    import swap_tests as SW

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
    values, family, _, _ = score281.clinical_labels(a, every, list(np.asarray(ids[0]).astype(str)))
    acq, mask, who = SW.acquisition_table(a.manifest, a.anchors, every), {}, every[rows]
    for r in csv.DictReader(open(a.manifest)):
        try:
            mask[r["subject"]] = [float(r[k]) for k in ("mask_ml_t1", "mask_ml_flair", "mask_dice", "cut_ml_t1", "cut_ml_flair")]
        except ValueError:
            pass
    dti = sorted(x for x, f in family.items() if f == "white matter" and x != "wmh_ucd")
    at = np.array([i for i, s in enumerate(who) if s in acq and s in mask and all(x in values[s] for x in (*dti, "age", "male"))])
    who, new = who[at], held[at]
    one = np.array([acq[s] for s in who], dtype=float)
    one = one[:, (one.sum(0) >= 10) & (one.sum(0) <= len(one) - 10)]
    cov = np.hstack([one, [mask[s] for s in who], [[values[s]["age"], values[s]["male"]] for s in who]])
    few = (np.abs(cov - np.median(cov, 0)) > 1e-9).sum(0)  # as in left381: a column on which fewer than ten people differ is constant in some folds, and its scaled values then run away
    print("people who differ from the middle value, brain-mask columns:", few[one.shape[1] : one.shape[1] + 5].tolist(), flush=True)
    cov = cov[:, few >= 10]
    both = [codes[f"F16_{i}"][rows][at] for i in range(3)]
    G.update(seed=seed, held=new, names=dti, cov=cov, table=y[at][:, [names.index(x) for x in R.NAMES]], code=both, y=np.array([[values[s][x] for x in dti] for s in who], dtype=float))
    G["code, T1 alone"] = [c[:, :512] for c in both]
    z = (G["y"] - G["y"].mean(0)) / G["y"].std(0)
    e, w = z - L.cross(cov, z), F.weights(int(new.sum()), seed)
    G.update(e=e, w=w, total=w @ ((z - z[new].mean(0)) ** 2)[new], base=((e - e[new].mean(0)) ** 2)[new])
    print(f"{len(dti)} DTI measures, {len(at)} people, {int(new.sum())} new; {one.shape[1]} scanner, site and protocol columns, about the brain mask, age, sex: {cov.shape[1]} columns in all; loaded in {time.time() - t0:.0f} s", flush=True)
    out, got, f = {"people": [len(at), int(new.sum())]}, {}, lambda v: f"{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]"
    S.task, S.get_context = task, H.Context
    todo = [("list", 0)] + [(k, i) for k in ("code", "code, T1 alone") for i in range(3)]
    parts = lambda what, size: [("scan", what, run, list(range(i, i + size))) for run in (range(1) if what in ("list", FIRST) else range(3)) for i in range(0, len(dti), size)]
    with H.Context("fork").Pool(14) as pool:
        r = {}
        for (what, run), v in pool.pool.imap_unordered(beyond, todo):
            r.setdefault(what, np.zeros((1 if what == "list" else 3, 1001)))[run] = v
        r = {k: R.runs_of(v) for k, v in r.items()}
        out["added R2"] = {k: O.ends(v) for k, v in r.items()} | {f"{k} minus list": O.ends(r[k] - r["list"]) for k in r if k != "list"}
        out["R2 of scanner, age, sex"] = O.ends((1 - (w @ (e[new] ** 2)) / G["total"]).mean(1))
        print("ADDED BEYOND scanner, age, sex (R2 " + f(out["R2 of scanner, age, sex"]) + "): " + "; ".join(f"{k} {f(v)}" for k, v in out["added R2"].items()), flush=True)
        for arms in ((FIRST, "list", "code"), ("code, T1 alone",)):
            for t, price, unread, bias, usual in pool.imap_unordered(None, [t for k in arms for t in parts(k, 5 if k == FIRST else 1)]):
                d = got.setdefault(t[1], {k: np.full((1 if t[1] in ("list", FIRST) else 3, 1001, len(dti)), np.nan) for k in ("price", "reading", "bias", "usual")})
                for k, v in (("price", price), ("reading", 1 - unread), ("bias", bias), ("usual", usual)):
                    d[k][t[2]][:, t[3]] = v
            assert all(np.isfinite(d["bias"]).all() and np.abs(d["reading"]).max() < 2 for d in got.values()), "a value ran away"
            mean = np.full(len(dti), 1 / len(dti))
            out["nothing adjusted"] = float(got[FIRST]["price"][0, 0] @ mean)
            out["left"] = {k: {y: O.ends(R.runs_of(d[y] @ mean)) for y in ("bias", "usual", "reading")} for k, d in got.items()}
            out["code against list"] = {k: {y: R.gap(got[k], got["list"], mean, y) for y in ("bias", "usual", "reading")} | {"code leaves less": int((np.median(got[k]["bias"][:, 0], 0) < got["list"]["bias"][0, 0]).sum())} for k in got if k.startswith("code")}
            g = out["code against list"]["code"]["bias"]
            out["answer"] = "HOLDS" if g[1] > 0 else "TURNS" if g[2] < 0 else "NOT SHOWN"
            print(f"nothing adjusted {out['nothing adjusted']:.3f}")
            for k, v in out["left"].items():
                print(f"   {k:20s} bias {f(v['bias'])} ({v['bias'][0] / out['nothing adjusted']:.0%}) usual {f(v['usual'])} R2 {f(v['reading'])}")
            for k, v in out["code against list"].items():
                print(f"   {k} against list: bias {f(v['bias'])} usual {f(v['usual'])} R2 {f(v['reading'])}; code leaves less for {v['code leaves less']} of {len(dti)}")
            print(out["answer"], flush=True)
            Path(a.out).write_text(json.dumps(out))
    print(f"DONE in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    H.DIR.mkdir(parents=True, exist_ok=True)
    main()
