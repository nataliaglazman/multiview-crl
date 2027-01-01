"""Stage 381: the autoencoder in outside381.py's test, on the 100 DTI measures. What counts: NOTES.md. No training. Group results only.   python auto381.py PARTS_DIR SEED OUT.json INPUT_FLAGS"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

import share381 as H  # takes PARTS_DIR and SEED from the command line
import both304 as B
import fair344 as O
import outside381 as S
import rest380 as R

KINDS = ("Se", "T40", "F16", "Ap")
HOWS = {"both scans": "side", "T1 alone": "T1"}


def main():
    import score281

    p = argparse.ArgumentParser()
    p.add_argument("out")
    for flag in B.FLAGS:
        p.add_argument(flag, required=True)
    a = p.parse_args()
    t0 = time.time()
    R.FILES = {k: R.X.FILES[k][:1] if k in ("F16", "Ap") else R.X.FILES[k] for k in KINDS}
    R.files_cmd(a)
    codes, first = {}, None
    for k in KINDS:
        for label, how in HOWS.items():
            codes[f"{k} {label}"], ids = R.load(a.adni, k, how)
            first = first or [np.asarray(x).astype(str).tolist() for x in ids]
            assert first == [np.asarray(x).astype(str).tolist() for x in ids]
    names, rows, _, held, seed = R.X.table(ids, a)
    every = np.concatenate(ids).astype(str)
    values, family, _, _ = score281.clinical_labels(a, every, list(np.asarray(ids[0]).astype(str)))
    who = every[rows]
    dti = sorted(x for x, f in family.items() if f == "white matter" and x != "wmh_ucd")
    at = np.array([i for i, s in enumerate(who) if all(x in values[s] for x in dti)])
    S.G.update(seed=seed, groups={"DTI": {"rows": at, "held": held[at], "names": dti, "y": np.array([[values[who[i]][x] for x in dti] for i in at], dtype=float)}})
    for k, runs in codes.items():
        S.G[k] = [x[rows] for x in runs.values()]
    print(f"{len(dti)} DTI measures, {len(at)} people, {int(held[at].sum())} new; loaded in {time.time() - t0:.0f} s", flush=True)
    assert (len(dti), len(at), int(held[at].sum())) == (100, 800, 224)
    got = {}
    todo = [("DTI", k, run, list(range(i, i + 5))) for k in codes for run in range(len(S.G[k])) for i in range(0, 100, 5)]
    with H.Context("fork").Pool(14) as pool:
        for t, price, unread, bias, usual in pool.imap_unordered(None, todo):
            d = got.setdefault(t[1], {k: np.full((len(S.G[t[1]]), 1001, 100), np.nan) for k in ("price", "reading", "bias", "usual")})
            for k, v in (("price", price), ("reading", 1 - unread), ("bias", bias), ("usual", usual)):
                d[k][t[2]][:, t[3]] = v
    assert all(np.isfinite(d[k]).all() for d in got.values() for k in d)
    with np.load(Path(a.adni) / "stage381/parts/DTI_code_0_0.npz") as d:
        mine = got["F16 both scans"]
        far = max(float(np.abs(d[f"arr_{j}"] - v).max()) for j, v in enumerate((mine["price"][0][:, :5], 1 - mine["reading"][0][:, :5], mine["bias"][0][:, :5], mine["usual"][0][:, :5])))
    print(f"CHECK F16 seed 42 repeats outside381.py to {far:.1e}", flush=True)
    assert far < 1e-6
    w, f = np.full(100, 0.01), lambda v: f"{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]"
    what = ("bias", "usual", "reading")
    out = {"check": far, "people": [len(at), int(held[at].sum())], "nothing adjusted": float(mine["price"][0, 0] @ w)}
    out["left"] = {k: {y: O.ends(R.runs_of(d[y] @ w)) for y in what} | {"runs": (d["bias"][:, 0] @ w).tolist()} for k, d in got.items()}
    out["contrastive against autoencoder"] = {}
    for one, two in (("Se", "T40"), ("F16", "Ap")):
        for h in HOWS:
            x, y = got[f"{one} {h}"], got[f"{two} {h}"]
            out["contrastive against autoencoder"][f"{one} against {two}, {h}"] = {k: R.gap(x, y, w, k) for k in what} | {"first leaves less": int((np.median(x["bias"][:, 0], 0) < np.median(y["bias"][:, 0], 0)).sum())}
    g = out["contrastive against autoencoder"]["Se against T40, both scans"]["bias"]
    out["answer"] = "CONTRASTIVE LEAVES LESS" if g[1] > 0 else "AUTOENCODER LEAVES LESS" if g[2] < 0 else "NOT SHOWN"
    print(f"nothing adjusted {out['nothing adjusted']:.3f}")
    for k, v in out["left"].items():
        print(f"   {k:16s} bias {f(v['bias'])} ({v['bias'][0] / out['nothing adjusted']:.0%}) usual {f(v['usual'])} R2 {f(v['reading'])}; runs {[round(x, 3) for x in v['runs']]}")
    for k, v in out["contrastive against autoencoder"].items():
        print(f"   {k}: bias {f(v['bias'])} usual {f(v['usual'])} R2 {f(v['reading'])}; first leaves less for {v['first leaves less']} of 100")
    print(out["answer"], flush=True)
    Path(a.out).write_text(json.dumps(out))
    print(f"DONE in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    H.DIR.mkdir(parents=True, exist_ok=True)
    main()
