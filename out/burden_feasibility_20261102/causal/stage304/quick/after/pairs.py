"""Group-level follow-up on quick check Q's stored resamples (no per-person values): intervals for comparisons that mix
one scan and both. Runs where the parts are."""
import json, sys
import numpy as np
P = sys.argv[1]
def load(t, h, c):
    d = np.load(f"{P}/{t}_{h}_{c}.npz"); return d["r2"].astype(float), d["boot"].astype(float), [str(x) for x in d["names"]]
def med(x): return np.median(x, 0)
def line(name, p, b):
    lo, hi = np.percentile(b, [2.5, 97.5]); print(f"{name:78s} {p:+.4f} [{lo:+.4f}, {hi:+.4f}]")
ref = json.load(open(sys.argv[2]))
for t in ("whole", "own", "wmh"):
    X = {(h, c): load(t, h, c) for h in ("T1", "FLAIR", "both") for c in ("R", "A", "image")}
    names = X["both", "R"][2]
    k = np.ones(1, bool) if t == "wmh" else np.array([{f["name"]: f for f in ref["freesurfer"][t]["features"]}[n]["image_readable_old"] for n in names])
    m = {q: (med(v[0]), med(v[1])) for q, v in X.items()}
    one = {c: (med((X["T1", c][0] + X["FLAIR", c][0]) / 2), med((X["T1", c][1] + X["FLAIR", c][1]) / 2)) for c in ("R", "A", "image")}
    best = {c: tuple(np.maximum.reduce([m[h, c][i] for h in ("T1", "FLAIR", "both")]) for i in (0, 1)) for c in ("R", "A", "image")}
    print(f"== {t}, mean over {int(k.sum())} readable measures")
    mean = lambda a: (a[0][k].mean(), a[1][:, k].mean(1))
    def cmp(name, a, b):
        (pa, ba), (pb, bb) = mean(a), mean(b); line(f"{name}: {pa:.4f} against {pb:.4f}", pa - pb, ba - bb)
    cmp("contrastive both - autoencoder both", m["both", "R"], m["both", "A"])
    cmp("contrastive T1 alone - autoencoder both", m["T1", "R"], m["both", "A"])
    cmp("contrastive FLAIR alone - autoencoder both", m["FLAIR", "R"], m["both", "A"])
    cmp("contrastive one scan - autoencoder both", one["R"], m["both", "A"])
    cmp("contrastive both - contrastive T1 alone", m["both", "R"], m["T1", "R"])
    cmp("each at its best of three ways: contrastive - autoencoder", best["R"], best["A"])
    cmp("image both - contrastive both", m["both", "image"], m["both", "R"])
    cmp("image both - autoencoder both", m["both", "image"], m["both", "A"])
    (r1, b1), (a1, c1), (r2, b2), (a2, c2) = (mean(x) for x in (one["R"], one["A"], m["both", "R"], m["both", "A"]))
    line("how much the lead shrinks (one scan's lead - both scans' lead)", (r1 - a1) - (r2 - a2), (b1 - c1) - (b2 - c2))
    for n in ("ST128SV", "wmh_ucd"):
        if n in names:
            j = names.index(n); g = lambda a: (a[0][j], a[1][:, j])
            print(f"-- {t} {n}")
            for name, a, b in (("contrastive both - autoencoder both", m["both", "R"], m["both", "A"]), ("contrastive FLAIR alone - autoencoder both", m["FLAIR", "R"], m["both", "A"]),
                               ("contrastive T1 alone - autoencoder both", m["T1", "R"], m["both", "A"]), ("contrastive one scan - autoencoder both", one["R"], m["both", "A"]),
                               ("contrastive both - image both", m["both", "R"], m["both", "image"]), ("autoencoder both - image both", m["both", "A"], m["both", "image"]),
                               ("contrastive both - contrastive FLAIR alone", m["both", "R"], m["FLAIR", "R"])):
                (pa, ba), (pb, bb) = g(a), g(b); line(f"{name}: {pa:.3f} against {pb:.3f}", pa - pb, ba - bb)
            (r1, b1), (a1, c1), (r2, b2), (a2, c2) = (g(x) for x in (one["R"], one["A"], m["both", "R"], m["both", "A"]))
            line("how much the lead shrinks", (r1 - a1) - (r2 - a2), (b1 - c1) - (b2 - c2))
