"""Rules: ../RULES_where.md.   python where418.py OUT --adni A"""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    import all371 as X
    import layers409 as L
    import read384 as Q
    import read406 as V
    import real_k418 as R

    q = argparse.ArgumentParser()
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    a = q.parse_args()
    O, A = a.o, a.adni
    O.mkdir(parents=True, exist_ok=True)
    people = A / "stage418u"
    p = Q.people_of(people, "all")
    fit = p.rows < 1121
    if (fit & p.held).any():
        raise SystemExit("A CHECK FAILS: scored people among the training people")
    y = (p.y[fit][:, :253] - p.y[fit][:, :253].mean(0)) / p.y[fit][:, :253].std(0)
    loud = []
    for v in L.VIEWS:
        x = np.asarray(np.load(A / f"bank_n4_96/train_{v}.npy", mmap_mode="r")[p.rows[fit]], np.float32).reshape(fit.sum(), -1)
        x = x[:, x.std(0) > 0]
        x -= x.mean(0)
        loud.append(((x.T @ y.astype(np.float32) / len(y)).astype(np.float64) ** 2).sum(0) / x.var(0, dtype=np.float64).sum())
    loud = np.array(loud)
    if not (loud > 0).all():
        raise SystemExit("A CHECK FAILS: loudness")
    log = np.log(loud.mean(0))
    read = lambda folder, n, h: 1 - np.load(A / folder / "reads" / f"{n}_{h}.npy")[:, :253]
    agree = {}
    for k, (folder, n) in {"all voxels": ("stage418k", "scanN"), "all voxels, equal spread": ("stage418k", "scaneqN"), "512 loudest patterns": ("stage418u", "asN")}.items():
        one, two = (np.maximum(read(folder, n, h), 0) for h in ("T1", "FLAIR"))
        agree[k] = np.sqrt(one * two)
    copies = lambda k: [s for s in (42, 1, 2) if (people / f"reads/{k}{s}_T1.npy").exists()]
    seeds = [s for s in copies("r") if s in copies("q")]
    if not seeds:
        raise SystemExit("no autoencoder with the task")
    half = lambda k, ss: np.mean([(read("stage418u", f"{k}{s}", "T1") + read("stage418u", f"{k}{s}", "FLAIR")) / 2 for s in ss], 0)
    both = lambda k, ss: np.mean([read("stage418u", f"{k}{s}", "side") for s in ss], 0)
    all3 = (42, 1, 2)
    one = {"contrastive": half("c", all3), "autoencoder": half("e", all3)}
    two = {"contrastive": both("c", all3), "autoencoder": both("e", all3)}
    target = {"edge, one scan at a time": one["contrastive"] - one["autoencoder"], "edge, both scans": two["contrastive"] - two["autoencoder"],
              "contrastive R2, one scan": one["contrastive"], "autoencoder R2, one scan": one["autoencoder"], "contrastive R2, both scans": two["contrastive"], "autoencoder R2, both scans": two["autoencoder"],
              f"with the task, one scan ({len(seeds)})": half("q", seeds) - half("r", seeds), f"with the task, both scans ({len(seeds)})": both("q", seeds) - both("r", seeds)}

    def slopes(t, g, on):
        """(1 + 1,000, 2): slopes of agreement and log loudness, each at spread 1 over these measures."""
        l_, out = (log[on] - log[on].mean()) / log[on].std(), []
        for i in range(len(t)):
            w = g[i, on]
            m = np.column_stack([np.ones(on.sum()), (w - w.mean()) / w.std(), l_])
            out.append(np.linalg.lstsq(m, t[i, on], rcond=None)[0][1:])
        return np.array(out)

    f3 = lambda v: f"{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]"
    every, out, lines = np.ones(253, bool), {}, []
    for k, g in agree.items():
        c = np.array([np.corrcoef(g[i], log)[0, 1] for i in range(len(g))])
        out[f"agreement ({k}) and log loudness"] = V.ends(c)
        lines += ["", f"AGREEMENT FROM {k.upper()}: middle measure {np.median(g[0]):.2f}, quarter {np.percentile(g[0], 25):.2f} to {np.percentile(g[0], 75):.2f}; correlation with log loudness {f3(V.ends(c))}"]
        for n, t in target.items():
            s = slopes(t, g, every)
            v = {"agreement": V.ends(s[:, 0]), "loudness": V.ends(s[:, 1])}
            fitted = np.column_stack([np.ones(253), g[0], log])
            left = t[0] - fitted @ np.linalg.lstsq(fitted, t[0], rcond=None)[0]
            v["R2 of the fit"], v["mean"] = float(1 - left.var() / t[0].var()), V.ends(t.mean(1))
            out[f"{k}: {n}"] = v
            lines.append(f"  {n}: slope of agreement {f3(v['agreement'])}, of loudness {f3(v['loudness'])}; fit R2 {v['R2 of the fit']:.2f}; mean {f3(v['mean'])}")
    g, t = agree["all voxels"], target["edge, one scan at a time"]
    v = out["all voxels: edge, one scan at a time"]
    up, down = v["agreement"][1] > 0, v["loudness"][2] < 0
    word = "HOLDS" if up and down else "HALF" if up or down else "FAILS"
    out["RULE"] = word
    third = lambda x: np.searchsorted(np.percentile(x, [100 / 3, 200 / 3]), x, side="right")
    i, j = third(g[0]), third(log)
    lines += ["", "edge by thirds (rows: agreement low, middle, high; columns: loudness low, middle, high): one scan, both scans (measures)"]
    for a_ in range(3):
        cells = [(i == a_) & (j == b_) for b_ in range(3)]
        lines.append("  " + " | ".join(f"{t[0, c].mean():+.3f}, {target['edge, both scans'][0, c].mean():+.3f} ({c.sum()})" if c.any() else "none (0)" for c in cells))
        out[f"thirds, agreement {a_}"] = [[float(t[0, c].mean()), float(target["edge, both scans"][0, c].mean()), int(c.sum())] if c.any() else [None, None, 0] for c in cells]
    lines += ["", "within each kind of measure, all voxels"]
    for k, w in R.tissue().items():
        on = np.asarray(w) > 0
        for n in ("edge, one scan at a time", "edge, both scans"):
            s = slopes(target[n], g, on)
            out[f"{k}: {n}"] = {"measures": int(on.sum()), "agreement": V.ends(s[:, 0]), "loudness": V.ends(s[:, 1]), "mean": V.ends(target[n][:, on].mean(1))}
            lines.append(f"  {k} ({on.sum()}), {n}: agreement {f3(V.ends(s[:, 0]))}, loudness {f3(V.ends(s[:, 1]))}; mean edge {f3(V.ends(target[n][:, on].mean(1)))}")
    lines.insert(0, f"THE PREDICTION {word}; {fit.sum()} training people have measures; loudness from {loud.mean(0).min():.1e} to {loud.mean(0).max():.1e} of the picture's variance; r of T1's and FLAIR's log loudness {np.corrcoef(np.log(loud))[0, 1]:.2f}")
    out["measures"] = {n: {"log loudness": float(log[m]), "agreement": float(g[0, m]), "edge, one scan": float(t[0, m]), "edge, both": float(target["edge, both scans"][0, m]), "contrastive": float(one["contrastive"][0, m]), "autoencoder": float(one["autoencoder"][0, m])} for m, n in enumerate(X.NAMES[:253])}
    (O / "result.json").write_text(json.dumps(out, indent=1))
    (O / "result.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nRESULT DONE", flush=True)


if __name__ == "__main__":
    main()
