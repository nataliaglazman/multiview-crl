"""Two-visit check (rules: RULES.md): readings, checks, the sealed score, and its opening. Nothing is trained.

  python score_visits.py read O --jobs J     # the paper's reader (stage 384's kernel_of, stage 260's kprime_columns: ridge, then a Gaussian kernel on what is left) and ridge alone, fitted on the 710
  python score_visits.py checks O            # check 2; stops the job if it fails
  python score_visits.py seal O              # sealed.json, nothing printed; recount_visits.py then writes its own
  python score_visits.py open O              # check 3; only then result.json, result.txt
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

SEEDS, KINDS, LAYERS, READERS = (42, 1, 2), "stqumb", ("code", "p8"), ("paper", "ridge")
WORDS = {"s": "contrastive", "t": "tuned autoencoder", "q": "plain autoencoder", "u": "untrained", "m": "contrastive, small matches", "b": "autoencoder, small matches"}
LAYER = {"code": "code", "p8": "8 mm layer"}
DRAWS, LEVEL, LINE, NEAR, SAME, SEED = 10000, 97.5, .05, .10, 5e-7, 20261229
SHORT, LONG = 512, 2048


def table(O):
    with np.load(O / "local/people.npz") as d:
        return {k: d[k] for k in d.files}


def products(O, net, layer, fit):
    """Products between people, both scans side by side, scaled on the 710 (stage 406's `products`, one fit instead of five folds): people = the 982, first visits, second visits."""
    import read384 as Q

    k, wide = 0.0, 0
    with np.load(O / f"feat/{net}.npz") as d:
        x3 = [d[f"{layer}_{p}"] for p in ("bank", "1", "2")]
    for v in range(2):
        x = np.concatenate([x[v] for x in x3]).astype(np.float64)
        if layer == "p8":
            sd = x[fit].std(0)
            on = sd > Q.FLAT
            x = Q.tidy((x[:, on] - x[fit][:, on].mean(0)) / sd[on])
        x = (x - x[fit].mean(0)) / (x[fit].std(0) + 1e-12)
        if layer == "p8":
            x = Q.tidy(x)
        n = x.shape[1]
        k, wide = k + x @ x.T * (SHORT / n if n > LONG else 1), wide + (SHORT if n > LONG else n)
    return k, wide


def read_one(O, net, layer):
    import read384 as Q
    import score260
    from sklearn.linear_model import RidgeCV

    path = O / f"parts/{layer}_{net}.npz"
    if path.exists():
        return
    t0, p, grid = time.time(), table(O), score260.GRIDS["wide"]
    n, new = len(p["bank"]), len(p["gap"])
    fit = np.flatnonzero(p["fit"])
    out = np.r_[np.flatnonzero(~p["fit"]), n : n + 2 * new]
    k, wide = products(O, net, layer, fit)
    mean, sd = p["y_bank"][fit].mean(0), p["y_bank"][fit].std(0)
    y, kern = (p["y_bank"][fit] - mean) / sd, Q.kernel_of(k, wide, fit, out, grid)
    paper = score260.kprime_columns(kern, y, grid["ridge"])[0]
    line = RidgeCV(alphas=grid["ridge"], alpha_per_target=True).fit(kern.design_train[:, 1:], y).predict(kern.design_test[:, 1:])
    if not (np.isfinite(paper).all() and np.isfinite(line).all()):
        raise SystemExit(f"READ FAILS: {layer} {net} is not finite")
    q = len(out) - 2 * new
    cut = lambda z: {"test": z[:q], "one": z[q : q + new], "two": z[q + new :]}
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.npz")
    np.savez(tmp, **{f"{r}_{a}": b * sd + mean for r, z in (("paper", paper), ("ridge", line)) for a, b in cut(z).items()})
    os.replace(tmp, path)
    print(f"READ {layer} {net}: {time.time() - t0:.0f} s", flush=True)


def read(O, jobs):
    from joblib import Parallel, delayed

    import score_visits as me

    (O / "parts").mkdir(exist_ok=True)
    Parallel(n_jobs=jobs)(delayed(me.read_one)(O, f"{k}{s}", layer) for layer in LAYERS for k in KINDS for s in SEEDS)
    print("READ COMPLETE", flush=True)


def r2(y, z):
    ok = np.isfinite(y)
    return float(1 - ((y - z)[ok] ** 2).sum() / ((y[ok] - y[ok].mean()) ** 2).sum())


def checks(O):
    """Check 2: R2 of the one-visit reading, mean of the four measures and three runs, in the new people (first visit) and in the 272."""
    p, out, good = table(O), {}, True
    held = ~p["fit"]
    for layer in LAYERS:
        for kind in KINDS:
            a, b = [], []
            for s in SEEDS:
                with np.load(O / f"parts/{layer}_{kind}{s}.npz") as d:
                    a.append([r2(p["y_bank"][held, j], d["paper_test"][:, j]) for j in range(4)]), b.append([r2(p["y1"][:, j], d["paper_one"][:, j]) for j in range(4)])
            gap = float(np.mean(b) - np.mean(a))
            out[f"{LAYER[layer]}, {WORDS[kind]}"] = {"the 272": float(np.mean(a)), "new people": float(np.mean(b)), "difference": gap, "by measure, the 272": np.mean(a, 0).tolist(), "by measure, new people": np.mean(b, 0).tolist()}
            good &= kind not in "st" or abs(gap) <= NEAR
    (O / "checks.json").write_text(json.dumps({"check 2 passes": bool(good), "readings": out}, indent=1))
    for k, v in out.items():
        print(f"{k}: 272 {v['the 272']:.3f}, new people {v['new people']:.3f}")
    if not good:
        raise SystemExit("CHECK 2 FAILS: the one-visit reading differs by more than .10; the score stays closed")
    print("CHECK 2 PASSES", flush=True)


def moments(x, y, w):
    """(draws, columns): means, covariance and variances of x and y under each draw's weights, over the people who have y"""
    ok = np.isfinite(y) & np.isfinite(x)
    x, y = np.where(ok, x, 0), np.where(ok, y, 0)
    n = w @ ok
    mx, my = w @ x / n, w @ y / n
    return w @ (x * y) / n - mx * my, w @ (x * x) / n - mx**2, w @ (y * y) / n - my**2


def corr(x, y, w):
    c, a, b = moments(x, y, w)
    return c / np.sqrt(a * b)


def ends(x, level=LEVEL):
    return [float(x[0]), *(float(v) for v in np.nanpercentile(x[1:], [(100 - level) / 2, (100 + level) / 2]))]


def word(lead, pairs):
    if lead[0] >= LINE and lead[1] > 0 and min(pairs) > 0:
        return "CONTRASTIVE FOLLOWS CHANGE BETTER"
    return "NO LEAD WORTH HAVING" if lead[2] < LINE else "CAN'T TELL"


def changes(O, p, layer, net, reader):
    """Later minus earlier, whichever of the two scans the networks' bank holds."""
    with np.load(O / f"parts/{layer}_{net}.npz") as d:
        return (d[f"{reader}_two"] - d[f"{reader}_one"]) * np.sign(p["gap"])[:, None]


def arms_needed(change, years, slowing=.25):
    """People per arm for a two-year trial seen at its start and end: 80% power, 5% two-sided; mean and spread of the yearly change in these people."""
    ok = np.isfinite(change)
    a = change[ok] / years[ok]
    return float(2 * (1.959964 + .841621) ** 2 * a.var(ddof=1) / (slowing * a.mean()) ** 2)


def seal(O):
    if not json.loads((O / "checks.json").read_text())["check 2 passes"]:
        raise SystemExit("CHECK 2 did not pass")
    p = table(O)
    true, years, n = (p["y2"] - p["y1"]) * np.sign(p["gap"])[:, None], np.abs(p["gap"]), len(p["gap"])
    w = np.vstack([np.ones(n), np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), DRAWS)])
    groups = {"same scanner": p["same"], "scanner changed": p["scanner_known"] & ~p["same"], "two years or more": years >= 2, "less than two years": years < 2, "no near-twin in training": p["twin"] < .80, "outside the bank": p["split"] == "outside"}
    seen = {(r, l, k, s): changes(O, p, l, f"{k}{s}", r) for r in READERS for l in LAYERS for k in KINDS for s in SEEDS}
    main = {key: corr(x[:, :4], true[:, :4], w) for key, x in seen.items()}  # (draws, four measures)
    out = {"people": {m: int(np.isfinite(true[:, j]).sum()) for j, m in enumerate(p["names"][:4])} | {"all": n}, "score": {}, "leads": {}, "groups": {}, "slope": {}, "r squared": {}, "other measures": {}, "other measures, contrastive minus tuned autoencoder": {}, "head size out": {}, "scanner, spread": {}, "scanner, share": {}, "trial": {}}
    mean3 = lambda r, l, k: np.mean([main[r, l, k, s] for s in SEEDS], 0)
    for r in READERS:
        for l in LAYERS:
            for k in KINDS:
                x = mean3(r, l, k)
                out["score"][f"{r}; {l}; {k}"] = {"mean": ends(x.mean(1)), "runs": [float(main[r, l, k, s][0].mean()) for s in SEEDS], "by measure": {m: ends(x[:, j]) for j, m in enumerate(p["names"][:4])}}
            for a, b in ("st", "sq", "mb", "su", "tu", "ms", "bt"):
                x, pairs = mean3(r, l, a) - mean3(r, l, b), [float((main[r, l, a, s][0] - main[r, l, b, s][0]).mean()) for s in SEEDS]
                out["leads"][f"{r}; {l}; {a}-{b}"] = {"lead": ends(x.mean(1)), "pairs": pairs, "word": word(ends(x.mean(1)), pairs), "by measure, 95%": {m: ends(x[:, j], 95) for j, m in enumerate(p["names"][:4])}}
    names, fam, rest, kept = p["names"], p["families"], {}, {}
    for l in LAYERS:
        for k in KINDS:
            x3, key = [seen["paper", l, k, s] for s in SEEDS], f"{l}; {k}"
            c = [moments(x[:, :4], true[:, :4], w) for x in x3]
            out["slope"][key] = {m: ends(np.mean([a[:, j] / v[:, j] for a, _, v in c], 0)) for j, m in enumerate(names[:4])}
            out["r squared"][key] = {m: ends(np.mean([a[:, j] ** 2 / (u[:, j] * v[:, j]) for a, u, v in c], 0)) for j, m in enumerate(names[:4])}
            adj = np.mean([corr(x[:, fam == "adjusted"], true[:, fam == "adjusted"], w) for x in x3], 0)
            out["head size out"][key] = {"mean": ends(adj.mean(1), 95)} | {m: float(adj[0, j]) for j, m in enumerate(names[:4])}
            kept[l, k] = adj.mean(1)
            every = np.mean([corr(x, true, w[:1])[0] for x in x3], 0)
            out["other measures"][key] = {f: float(np.nanmean(every[fam == f])) for f in ("SV", "CV", "SA", "TA")}
            rest[l, k] = every[np.isin(fam, ("SV", "CV", "SA", "TA"))]
            out["trial"][key] = {m: float(np.mean([arms_needed(x[:, j], years) for x in x3])) for j, m in enumerate(names[:4])}
            changed, same = groups["scanner changed"], p["same"]
            wide, share = [], []  # share: of the read change's variance, what 'the scanner changed' adds to FreeSurfer's change; spread of the read change that FreeSurfer's change doesn't explain, scanner changed over scanner kept
            for x in x3:
                for j in range(4):
                    ok = np.isfinite(true[:, j])
                    left = x[ok, j] - np.polyval(np.polyfit(true[ok, j], x[ok, j], 1), true[ok, j])
                    known = ok & p["scanner_known"]
                    base = np.column_stack([np.ones(known.sum()), true[known, j]])
                    sse = lambda z: ((x[known, j] - z @ np.linalg.lstsq(z, x[known, j], rcond=None)[0]) ** 2).sum()
                    share.append((sse(base) - sse(np.column_stack([base, changed[known]]))) / ((x[known, j] - x[known, j].mean()) ** 2).sum())
                    wide.append(left[changed[ok]].std() / left[same[ok]].std())
            out["scanner, spread"][key], out["scanner, share"][key] = float(np.mean(wide)), float(np.mean(share))
    for l in LAYERS:
        d = rest[l, "s"] - rest[l, "t"]
        out["other measures, contrastive minus tuned autoencoder"][l] = {"mean lead": float(np.nanmean(d)), "contrastive ahead in": int((d > 0).sum()), "behind in": int((d < 0).sum())}
        out["head size out"][f"{l}; s-t"] = {"mean": ends(kept[l, "s"] - kept[l, "t"], 95)}
    out["trial"]["FreeSurfer"] = {m: arms_needed(true[:, j], years) for j, m in enumerate(names[:4])}
    for g, on in groups.items():
        if on.sum() < 20:
            out["groups"][g] = {"people": int(on.sum())}
            continue
        out["groups"][g] = {"people": int(on.sum())} | {l: {"s": float(np.mean(a := [corr(seen["paper", l, "s", s][:, :4], true[:, :4], w * on) for s in SEEDS], 0)[0].mean()), "t": float(np.mean(b := [corr(seen["paper", l, "t", s][:, :4], true[:, :4], w * on) for s in SEEDS], 0)[0].mean()), "lead, 95%": ends((np.mean(a, 0) - np.mean(b, 0)).mean(1), 95)} for l in LAYERS}
    (O / "sealed.json").write_text(json.dumps(out, indent=1))
    print("SEALED", flush=True)


def open_(O):
    a, b = json.loads((O / "sealed.json").read_text()), json.loads((O / "sealed_second.json").read_text())
    far = max(abs(x - y) for l in LAYERS for k in "st" for x, y in zip(a["score"][f"paper; {l}; {k}"]["runs"], b[f"{l}; {k}"]))
    if not far <= SAME:
        raise SystemExit(f"CHECK 3 FAILS: the two programs differ by {far:.1e}; the score stays closed")
    a["check 3, largest distance between the two programs"] = far
    (O / "result.json").write_text(json.dumps(a, indent=1))
    f = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
    lines = [f"check 3 passes: {far:.1e}", f"people {a['people']}"]
    for r in READERS:
        for l in LAYERS:
            v = a["leads"][f"{r}; {l}; s-t"]
            lines.append(f"{'ANSWER' if r == 'paper' else 'ridge alone'}, {LAYER[l]}: {v['word']}: {f(v['lead'])}; pairs " + " ".join(f"{x:+.3f}" for x in v["pairs"]))
    for key, v in a["score"].items():
        r, l, k = key.split("; ")
        lines.append(f"  {r}, {LAYER[l]}, {WORDS[k]}: {f(v['mean'])}; " + "; ".join(f"{m} {x[0]:.3f}" for m, x in v["by measure"].items()))
    for key, v in a["leads"].items():
        lines.append(f"  lead {key}: {f(v['lead'])}; " + "; ".join(f"{m} {f(x)}" for m, x in v["by measure, 95%"].items()))
    for part in ("slope", "r squared", "head size out", "other measures", "other measures, contrastive minus tuned autoencoder", "scanner, spread", "scanner, share", "trial", "groups"):
        lines += [part] + [f"  {k}: {json.dumps(v)}" for k, v in a[part].items()]
    (O / "result.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:6]) + "\nOPENED", flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("cmd", choices=("read", "checks", "seal", "open"))
    q.add_argument("o", type=Path)
    q.add_argument("--jobs", type=int, default=8)
    a = q.parse_args()
    read(a.o, a.jobs) if a.cmd == "read" else {"checks": checks, "seal": seal, "open": open_}[a.cmd](a.o)
