"""Stage 418 (rules: RULES_G.md): stage 331's causal graph test on the sets of RULES_LOCAL.md, from that job's finished folder. Processor only.
  python graph418.py draw|result O --adni A --old FOLDER_OF_RULES_LOCAL [--jobs J]"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

import graph331 as G
import levels_real418 as J
import pc331 as P
import read384 as Q

SEEDS, HOWS = J.SEEDS, {"T1": "T1", "FLAIR": "FLAIR", "side": "both"}
ARMS = {"contrastive": "c{}", "contrastive + plain 128": "c{}+as128N", "contrastive + local 128": "c{}+t128N", "small matches": "w{}", "small matches + plain 128": "w{}+as128N", "small matches + local 128": "w{}+t128N", "autoencoder": "e{}", "autoencoder + local 128": "e{}+t128N"}
RULED = [(f"{c} + local 128", x) for c in ("contrastive", "small matches") for x in (c, f"{c} + plain 128")]
BESIDE = [("contrastive", "autoencoder"), ("small matches", "contrastive"), ("contrastive + local 128", "autoencoder + local 128"), ("autoencoder + local 128", "autoencoder"), ("small matches + local 128", "autoencoder")]


def measured(old):
    import all371 as X

    p = Q.people_of(old, "all")
    at = [list(X.NAMES).index(x) for x in G.NODES.values()]
    return p, (p.y[:, at] - p.y[:, at].mean(0)) / p.y[:, at].std(0)


def one(old, O, name, how):
    """The seven measures read from one set in RULES_LOCAL.md's folds, and the graphs drawn from them."""
    import score260

    path = O / f"parts/{name}_{how}.npz"
    if path.exists():
        return
    os.sched_setaffinity(0, range(os.cpu_count()))
    p, m = measured(old)
    n = int(p.held.sum())
    if name == "true":
        pred = m
    else:
        grid, pred = score260.GRIDS["wide"], np.zeros(m.shape)
        k, wide = Q.joined(old, (name[:-2] if name.endswith("_X") else name).split("+"), how, "all")
        if name.endswith("_X"):
            order = np.random.default_rng(323).permutation(len(m))
            k = k[:, order][:, :, order]
        for f, (fit, out) in enumerate(p.folds):
            pred[out] = score260.kprime_columns(Q.kernel_of(k[f], wide[f], fit, out, grid), m[fit], grid["ridge"])[0]
    z, truth = P.draw(m, p.held, range(G.STUDIES))
    x, w, who = pred[p.held], P.subsets(n, round(G.KEEP * n), G.SUBSETS), P.parents(truth)
    full = P.links_of(np.ones((1, n)), x, z)
    every = [P.f1(full, truth)["brain-table"]] + [P.f1(P.links_of(w[i:i + 10], x, z), truth)["brain-table"] for i in range(0, G.SUBSETS, 10)]
    linked = [float(np.mean([full[0][s, who[s, r], P.SEVEN + 3 + r] for r in (0, 1) for s in np.flatnonzero(who[:, r] == q)] or [np.nan])) for q in range(P.SEVEN)]
    got = dict(score=np.concatenate([e[0].mean(1) for e in every]), hits=every[0][1].mean(), false=every[0][2].mean(), linked=linked, r2=1 - ((m[p.held] - x) ** 2).sum(0) / ((m[p.held] - m[p.held].mean(0)) ** 2).sum(0))
    np.savez(path.with_name(f".{path.name}"), **got)
    os.replace(path.with_name(f".{path.name}"), path)
    print(f"GRAPHS {name} {how}", flush=True)


def draw(a):
    from joblib import Parallel, delayed

    if not (a.old / "logs/result.done").exists() or not (a.old / "result.json").exists():
        raise SystemExit("the job of RULES_LOCAL.md has not ended well")
    (a.o / "parts").mkdir(exist_ok=True)
    jobs = [(n.format(s), h) for n in ARMS.values() for s in SEEDS for h in HOWS] + [("true", "side")] + [(f"e{s}_X", "side") for s in SEEDS]
    Parallel(n_jobs=a.jobs)(delayed(one)(a.old, a.o, n, h) for n, h in jobs)
    print("DRAWN", len(jobs), flush=True)


def ends(x):
    """Stage 344's ends_graph: (seeds, 1 + subsets) -> [mean, low, high]."""
    from scipy.stats import t

    people, runs = (2 * x[:, 1:].mean(0).std()) ** 2, x[:, 0].var(ddof=1) / len(x)
    df = (people + runs) ** 2 / (runs**2 / (len(x) - 1)) if runs > 0 else np.inf
    d, half = float(x[:, 0].mean()), float(t.ppf(0.975, df) * np.sqrt(people + runs))
    return [d, d - half, d + half]


def word(v):
    return "BETTER GRAPH" if v[0] >= G.LINE and v[1] > 0 else "WORSE GRAPH" if v[0] <= -G.LINE and v[2] < 0 else "NO CLEAR DIFFERENCE"


def result(a):
    O, A, part = a.o, a.adni, {}
    for f in (O / "parts").glob("*.npz"):
        with np.load(f) as d:
            part[tuple(f.stem.rsplit("_", 1))] = {k: d[k] for k in d.files}
    get = lambda n, h, k: (get(n, "T1", k) + get(n, "FLAIR", k)) / 2 if h == "one" else np.stack([part[ARMS[n].format(s), h][k] for s in SEEDS])
    far = {}
    for n, c in (("contrastive", "Se"), ("autoencoder", "Qe")):
        for h, old in HOWS.items():
            with np.load(A / f"stage344/parts/graph_{c}_{old}_0of1.npz") as d:
                at = [d["names"].astype(str).tolist().index(x) for x in G.NODES.values()]
                order = [next(i for i, q in enumerate(d["labels"].astype(str)) if q.endswith(f"_s{s}")) for s in SEEDS]
                far[f"{n}, {h}"] = [float(np.abs(get(n, h, "r2") - d["r2"][order][:, at]).max()), float(np.abs(get(n, h, "score")[:, 0] - d["score"][order, 0]).max())]
    with np.load(A / "stage331/parts/both_true.npz") as d:
        true = float(part["true", "side"]["score"][0])
        far["measured values"] = [0.0, abs(true - float(d["score"][0, 0]))]
    useless = float(np.mean([part[f"e{s}_X", "side"]["score"][0] for s in SEEDS]))
    ok = all(r <= .002 and f <= .01 for r, f in far.values()) and far["measured values"][1] <= .001 and true >= G.READABLE and useless <= G.FLOOR and all(np.isfinite(v[k]).all() for v in part.values() for k in ("score", "r2"))
    if not ok:
        raise SystemExit(f"A GATE FAILS: {json.dumps(far)}; measured {true:.3f}, shuffled {useless:.3f}")
    out = {"gates": far, "measured values": true, "shuffled": useless, "ruled": {}, "beside": {}, "sets": {}}
    lines, f3 = [f"gates pass (readings, F1): {json.dumps(far)}", f"measured values {true:.3f}, shuffled people {useless:.3f}", ""], lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
    for what, pairs in (("ruled", RULED), ("beside", BESIDE)):
        for x, y in pairs:
            v = {h: ends(get(x, h, "score") - get(y, h, "score")) for h in ("one", "side", "T1", "FLAIR")}
            v["each seed"] = {h: (get(x, h, "score") - get(y, h, "score"))[:, 0].tolist() for h in ("one", "side")}
            v["word"] = {h: word(v[h]) for h in ("one", "side")}
            out[what][f"{x} - {y}"] = v
            say = (lambda h: f" {v['word'][h]}") if what == "ruled" else lambda h: ""
            lines.append(f"{x} - {y}: one scan{say('one')} {f3(v['one'])}; both{say('side')} {f3(v['side'])}; T1 {f3(v['T1'])}; FLAIR {f3(v['FLAIR'])}")
    lines += ["", "set, scans: F1 (seeds) | true links found of 2, false links | read (R2) and link found: " + ", ".join(G.NODES)]
    for n in ARMS:
        for h in ("one", "side"):
            v = {k: get(n, h, k) for k in ("score", "hits", "false", "r2", "linked")}
            s = out["sets"][f"{n}, {h}"] = {"F1": float(v["score"][:, 0].mean()), "seeds": v["score"][:, 0].tolist(), "found": float(v["hits"].mean()), "false": float(v["false"].mean()), "read": dict(zip(G.NODES, v["r2"].mean(0).tolist())), "link found": dict(zip(G.NODES, v["linked"].mean(0).tolist()))}
            lines.append(f"{n}, {'one scan' if h == 'one' else 'both'}: {s['F1']:.3f} ({', '.join(f'{x:.3f}' for x in s['seeds'])}) | {s['found']:.2f}, {s['false']:.2f} | " + " ".join(f"{x:.2f}" for x in s["read"].values()) + " | " + " ".join(f"{x:.2f}" for x in s["link found"].values()))
    (O / "result.json").write_text(json.dumps(out, indent=1))
    (O / "result.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nRESULT DONE", flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("draw", "result"))
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--old", type=Path)
    q.add_argument("--jobs", type=int, default=16)
    a = q.parse_args()
    a.o.mkdir(parents=True, exist_ok=True)
    import graph418

    getattr(graph418, a.what)(a)
