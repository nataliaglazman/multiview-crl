"""Stage 381, Natalia, 28 Dec, 02:03 their time ("that does seem like a plausible explanation"): did matching T1 to FLAIR teach the T1 network the white matter information that FreeSurfer's measures
miss? The DTI check from one scan's half of the code, for pairs of codes that differ only in the loss. No training. Group results only.   python match381.py OUT.json INPUT_FLAGS"""
import hashlib
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

import left381 as L

ALL = "FreeSurfer + scanner + age, sex"
KINDS = {"F16": "16 regions, contrastive, 1 mm", "Ap": "16 regions, autoencoder, 1 mm", "R1e": "whole brain, contrastive, 1 mm, step 20,000", "P1e": "whole brain, autoencoder, 1 mm, step 20,000",
         "Se": "whole brain, contrastive, 2 mm", "Qe": "whole brain, autoencoder, 2 mm", "ER": "16 regions, contrastive, 2 mm", "W16": "16 whole-brain networks, contrastive, 2 mm", "T40": "whole brain, tuned autoencoder, 2 mm"}
PAIRS = (("F16 run 0", "Ap run 0"), ("F16", "Ap"), ("R1e", "P1e"), ("Se", "Qe"), ("Se", "T40"), ("F16", "ER"), ("ER", "W16"), ("F16", "R1e"))  # the first is the question; the others are beside it
HALF = {"T1": slice(0, 512), "FLAIR": slice(512, None), "both": slice(None)}
G = {}


class Loaded(Exception):
    pass


def stop(_):
    G.update({k: v for k, v in sys._getframe(1).f_locals.items() if k in ("values", "who", "family")})  # left381's loaded labels
    raise Loaded


def ready(c, y, rows, new, names):
    """The DTI measures without what the covariates explain, and 1,000 draws of the new people."""
    c = c[rows]
    c = c[:, (np.abs(c - np.median(c, 0)) > 1e-9).sum(0) >= 10]
    y = (y - y.mean(0)) / y.std(0)
    e, new = y - L.cross(c, y), new[rows]
    n = int(new.sum())
    w = np.vstack([np.ones(n), [np.bincount(d, minlength=n) for d in np.random.default_rng(381).integers(0, n, (1000, n))]])
    G.update(rows=rows, new=new, e=e, w=w, names=names, total=w @ ((y - y[new].mean(0)) ** 2)[new], base=((e - e[new].mean(0)) ** 2)[new])


def task(key):
    t0, code, new, out = time.time(), L.G["codes"][key], G["new"], {}
    left = (code - L.cross(L.G["take"][ALL], code))[G["rows"]]
    for half, s in HALF.items():
        for tag, order in (("", None), ("; other people", L.shuffled(new, 1))):
            if tag and half == "both":
                continue
            p = L.cross((left if order is None else left[order])[:, s], G["e"])
            v = (G["w"] @ (G["base"] - ((G["e"] - p) ** 2)[new])) / G["total"]
            out[half + tag] = {"mean": v.mean(1).tolist(), "clear": int((np.percentile(v[1:], 2.5, 0) > 0).sum()), "median": float(np.median(v[0]))}
    return f"{key[0]} run {key[1]}", out, time.time() - t0


def drawn(codes, name, half):
    runs = [v[half]["mean"] for k, v in codes.items() if k == name or k.startswith(name + " run")]
    return np.mean(runs, 0)


def interval(v):
    return [float(v[0]), float(np.percentile(v[1:], 2.5)), float(np.percentile(v[1:], 97.5))]


if __name__ == "__main__":
    t0 = time.time()
    adni = sys.argv[sys.argv.index("--adni") + 1]
    for k in KINDS:
        for f, h in L.X.FILES[k]:
            assert hashlib.sha256((Path(adni) / f).read_bytes()).hexdigest()[:12] == h, f
    L.KINDS, L.get_context = KINDS, stop
    try:
        L.main()
    except Loaded:
        pass
    values, who = G["values"], G["who"]
    names = sorted(x for x, f in G["family"].items() if f == "white matter" and x != "wmh_ucd")
    rows = np.array([i for i, s in enumerate(who) if all(x in values[s] for x in names)])
    ready(L.G["take"][ALL], np.array([[values[who[i]][x] for x in names] for i in rows], dtype=float), rows, L.G["new"], names)
    print(f"{len(names)} DTI measures, {len(rows)} people, {int(G['new'].sum())} new, {time.time() - t0:.0f} s", flush=True)
    codes = {}
    with get_context("fork").Pool(12) as pool:
        for key, got, sec in pool.imap_unordered(task, sorted(L.G["codes"], key=lambda k: (k[1], list(KINDS).index(k[0])))):
            codes[key] = got
            print(f"{KINDS[key.split()[0]]}, {key} ({sec:.0f} s): " + "; ".join(f"{h} {v['clear']} clear, mean {v['mean'][0]:+.4f}" for h, v in got.items()), flush=True)
    out = {"measures": len(names), "people": [len(rows), int(G["new"].sum())], "codes": {k: {h: {**v, "mean": interval(v["mean"])} for h, v in got.items()} for k, got in codes.items()},
           "gaps": {f"{a} - {b}": {h: interval(drawn(codes, a, h) - drawn(codes, b, h)) for h in HALF} for a, b in PAIRS}}
    Path(sys.argv[1]).write_text(json.dumps(out))
    for p, v in out["gaps"].items():
        print(p, "; ".join(f"{h} {q[0]:+.4f} [{q[1]:+.4f}, {q[2]:+.4f}]" for h, q in v.items()), flush=True)
    print(f"DONE in {time.time() - t0:.0f} s", flush=True)
