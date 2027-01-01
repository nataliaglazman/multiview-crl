"""Stage 399's looks (rules: rules_frozen.md), with stage 302's reader and stage 394's functions. Repository root, env399.sh.

    python causal/stage399/score399.py look ROUND [--workers 6]        all codes of each chain together, beside as many plain networks
    python causal/stage399/score399.py stop ROUND                      exit 0 if the stage ends after this round
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import peel399 as P
import score394 as Z

sys.path.insert(0, str(P.D / "causal" / "stage96"))
S6, KEYS, HOLD, LINE, WHO = Z.S6, Z.KEYS, 0.40, 0.02, P.CHAINS
REAL = P.STEPS == 20000
RUN = P.OUT / "run"


def plain(a, r):
    """The control of chain a at round r: Wr's network a and r - 1 others of the ten (seeds 6 to 15), in cyclic order from a + 5 on (stage 394's plain copy first)."""
    return [a, *(6 + (a - 6 + 5 + i) % 10 for i in range(r - 1))]


def member(kind, a, r):
    return [P.bundle(a, k) for k in range(1, r + 1)] if kind == "chain" else [P.bundle(s, 1) for s in plain(a, r)]


def together(kind, a, r, first=True):
    """Bundles side by side, each code divided by its size (one number a code); without the first code, for the treatment task, which holds it already."""
    import effect302 as E

    files = member(kind, a, r)[0 if first else 1 :]
    parts = [Z.of(f) for f in files]
    if not all(np.array_equal(parts[0]["z_own"], p["z_own"]) for p in parts):
        raise SystemExit(f"{kind} {a}: other test people")
    out = dict(parts[0])
    for _, key in KEYS:
        out[key] = np.hstack([E.block(p[key]) for p in parts])
    path = P.OUT / "joined" / f"{kind}_a{a}_r{r}{'' if first else '_added'}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **out)
    return path


def curve(job):
    """How much of a code's numbers earlier numbers predict: a kernel ridge, five folds of new people, one setting for all numbers."""
    from nonlinear_complete import GRID
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.model_selection import GridSearchCV, KFold, cross_val_predict
    from threadpoolctl import threadpool_limits

    label, x, y = job
    s = lambda v: (v - v.mean(0)) / v.std(0)
    with threadpool_limits(limits=1):
        p = cross_val_predict(GridSearchCV(KernelRidge(kernel="rbf"), GRID, cv=3), s(x), s(y), cv=KFold(5, shuffle=True, random_state=0))
    return label, float((1 - ((s(y) - p) ** 2).mean(0)).mean())


def halved(a, r):
    import re

    text = (P.D / "logs" / f"{P.run(a, r)}.log").read_text()
    if REAL:
        first, last = S6.losses(text)
        return bool(S6.finished(text) and first and last is not None and last <= 0.5 * first), (first, last)
    return True, re.findall(r"global ([0-9.]+)", text)[-1:]


def arguments(a, r):
    mine, wr = (json.loads((P.D / "runs" / n / "report.json").read_text())["args"] for n in (P.run(a, r), P.run(a, 1)))
    differ = {k for k in mine | wr if mine.get(k) != wr.get(k)}
    return differ <= {"bank", "out", "seed"} | (set() if REAL else {"steps", "every", "device"}) and Path(mine["bank"]).name == P.bank(a, r).name and int(mine["seed"]) == a + P.SEED[r]


def answer(held, other, n=5):
    word = "finds the missed factor" if held >= 4 else "sometimes" if held >= 2 else "does not"
    return word, ("because of the peeling" if held - other >= 3 else "not shown to be the peeling") if held >= 2 else ""


def look(r, workers, tasks):
    import effect302 as E
    import tally as T

    RUN.mkdir(parents=True, exist_ok=True)
    jobs, rel = [], lambda f: str(Path(f).relative_to(P.D.parents[1]))
    for a in WHO:
        jobs += [(f"chain_{a}", "chain", rel(together("chain", a, r))), (f"plain_{a}", "plain", rel(together("plain", a, r))), (f"new_{a}", "new", rel(P.bundle(a, r))), (f"floor_{a}", "floor", rel(P.bundle(a, r, True)))]
    jobs += [(f"wr_{s}", "wr", rel(P.bundle(s, 1))) for s in range(6, 16)]
    with ProcessPoolExecutor(workers) as pool:
        rows = dict(pool.map(T.one, jobs))
    names, past = rows["wr_6"]["names"], json.loads((Z.S302 / "run/scores_wr.json").read_text())["rows"]
    again = max(abs(x - y) for s in range(6, 16) for v, _ in KEYS for x, y in zip(rows[f"wr_{s}"][v]["r2"], past[f"wr_s{s}"][v]["r2"]))
    group = lambda k: [rows[f"{k}_{a}"] for a in WHO]
    held = {k: S6.held_count(group(k), names, "spot") for k in ("chain", "plain", "new", "floor")}
    loss = {a: halved(a, r) for a in WHO}
    gates = {"stage 302's readings of the ten Wr codes again": again <= 1e-6, "arguments": all(arguments(a, r) for a in WHO), "untrained networks do not hold the spot": held["floor"] == 0,
             "leftovers built and checked": all((P.bank(a, r) / "DONE").exists() for a in WHO)}
    word, why = answer(held["chain"], held["plain"])
    out = {"round": r, "gates": gates, "held": held, "word": word, "peeling": why, "loss halved": [sum(v[0] for v in loss.values()), {a: v[1] for a, v in loss.items()}], "own parts": {k: S6.describe(group(k), names) for k in held},
           "both views": {k: {v: [[round(x, 3) for x in q[v]["r2"]] for q in group(k)] for v, _ in KEYS} for k in held}}
    for key, kind in (("p", "chain"), ("c", "plain")):
        E.run({a: P.bundle(a, 1) for a in WHO}, {a: together(kind, a, r, first=False) for a in WHO}, RUN / f"r{r}" / key, workers, tasks)
    out["treatment task"] = Z.gain(RUN / f"r{r}", tasks, sorted(WHO))
    z, told = {a: Z.of(P.bundle(a, 1)) for a in WHO}, []
    for a in WHO:
        for v, key in KEYS:
            new, last = Z.of(P.bundle(a, r))[key].astype(float), Z.of(member("plain", a, r)[-1])[key].astype(float)
            seven = np.delete(z[a]["z_content"], 3, 1).astype(float)
            told += [(("new from the chain so far", a, v), np.hstack([Z.of(f)[key] for f in member("chain", a, r)[:-1]]).astype(float), new), (("new from the seven factors", a, v), seven, new),
                     (("plain from plain", a, v), np.hstack([Z.of(f)[key] for f in member("plain", a, r)[:-1]]).astype(float), last), (("plain from the seven factors", a, v), seven, last)]
    with ProcessPoolExecutor(workers) as pool:
        got = dict(pool.map(curve, told))
    out["predicted by a curve"] = {k: float(np.mean([v for q, v in got.items() if q[0] == k])) for k in dict.fromkeys(q[0] for q in got)}
    out["leftovers"] = {a: {v: json.loads((P.bank(a, r) / "left399.json").read_text())[v] for v in P.B.VIEWS} for a in WHO}
    (RUN / f"look_{r}.json").write_text(json.dumps(out, indent=1) + "\n")
    show(out, names)


def show(o, names):
    f = lambda v: f"{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]"
    n, h, t = len(WHO), o["held"], o["treatment task"]
    lines = [f"check, {k}: {'passes' if v else 'FAILS'}" for k, v in o["gates"].items()]
    good = all(o["gates"].values())
    lines += [f"LOOK after round {o['round']}: all codes together hold the spot in {h['chain']} of {n}, as many plain networks in {h['plain']} of {n}: {o['word']}{', ' + o['peeling'] if o['peeling'] else ''}; treatment task {t['word']}" if good else "LOOK: A CHECK FAILS, NOTHING IS READ",
              f"the new network alone {h['new']} of {n}, untrained {h['floor']}; loss halved in {o['loss halved'][0]} of {n}: {o['loss halved'][1]}"]
    lines += [f"{k:6s} median (chains holding): " + " ".join(f"{x[:5]} {v[x]['median']:.2f} ({v[x]['held']})" for x in names) + "; the spot, each: " + " ".join(f"{r:.2f}" for r in v["spot"]["reads"]) for k, v in o["own parts"].items()]
    lines += [f"  {v}: bias " + ", ".join(f"{k.replace('A + P', 'chain').replace('A + C', 'plain')} {x:+.4f}" for k, x in t[v]["bias"].items()) + f"; plain minus chain {f(t[v]['A + C minus A + P'])}; the spot out of the task {f(t[v]['the same, the spot out of the task'])}" for v, _ in KEYS]
    lines += ["predicted by a curve: " + ", ".join(f"{k} {v:.2f}" for k, v in o["predicted by a curve"].items())]
    lines += [f"leftovers, {v}: share left {np.mean([x[v]['share left'] for x in o['leftovers'].values()]):.3f}, spot left {np.mean([x[v]['spot']['left'] for x in o['leftovers'].values()]):.3f}, beside the rest of its cube {np.mean([x[v]['spot']['scans'] for x in o['leftovers'].values()]):.3f} -> {np.mean([x[v]['spot']['leftovers'] for x in o['leftovers'].values()]):.3f}" for v in P.B.VIEWS]
    print("\n".join(lines), flush=True)


def stop(r):
    o = json.loads((RUN / f"look_{r}.json").read_text())
    why = "a check fails" if not all(o["gates"].values()) else "4 of 5 chains hold the spot" if o["held"]["chain"] >= 4 else "fewer than 3 runs halved their loss" if o["loss halved"][0] < min(3, len(WHO)) else "the last round" if r == 5 else ""
    print("stop:" if why else "go on", why)
    return 0 if why else 1


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("look", "stop"))
    p.add_argument("round", type=int)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    sys.exit(stop(a.round) if a.cmd == "stop" else look(a.round, a.workers, 100 if REAL else 10))
