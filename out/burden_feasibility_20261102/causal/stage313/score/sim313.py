"""Stage 313's simulation (gate N; rules in causal/stage313/NOTES.md): made-up codes only, read by the code that reads the
real ones (split313.target). Sets f and L and checks rule 3's words, before the scoring job.

  python sim313.py run OUT.json [--jobs 8]        python sim313.py read OUT.json

Every code has 512 units and a T1 and a FLAIR side. All hold what both scans show (12 things, some curved), what one scan
shows (6 things a scan; the contrastive codes hold them at a third of the strength), parts of their own run, and noise. On
top, each at .05 of the code: detail at 1 mm that both 1 mm models hold; detail only P1 holds; detail R1 holds in its T1 code
and P1 only in its FLAIR code (the fair cut must take it out); and what the two losses keep at both sizes. The planted part,
only R1 holds: in both of its scan types, or in T1 alone. The T1 code is read.
"""
import argparse
import json
import time
from multiprocessing import Pool

import numpy as np

import split311 as X
import split313 as Y
from sim311 import harmonics, mixing

N_TRAIN, N_NEW, UNITS = 1121, 431, 512
KINDS = ("R1", "P1", "Rstop", "ae512")
CONTRASTIVE = ("R1", "Rstop")
NOISE = (.6, 1.0, 1.4)
SHARE = .05
HELD = {  # who holds each extra, on which scan type
    "fine_both": {"R1": (0, 1), "P1": (0, 1)}, "fine_rebuild": {"P1": (0, 1)}, "fine_swapped": {"R1": (0,), "P1": (1,)},
    "contrastive": {"R1": (0, 1), "Rstop": (0, 1)}, "rebuilding": {"P1": (0, 1), "ae512": (0, 1)}}
WORLDS = {"nothing": (24, 0, ()), "both scans .02": (6, .02, (0, 1)), "both scans .03": (6, .03, (0, 1)),
          "both scans .05": (10, .05, (0, 1)), "one scan .05": (10, .05, (0,))}  # draws at each noise, planted share, where
FULL = 2  # the first draws of each cell are also read with rule 1's control and with stage 311's cut


def make(rng, world, noise):
    n = N_TRAIN + N_NEW
    _, planted, where = WORLDS[world]
    held = {**HELD, "planted": {"R1": where}}
    c = rng.standard_normal((n, 12))
    seen = c + .3 * rng.standard_normal(c.shape)
    single = [rng.standard_normal((n, 6)) for _ in range(2)]
    extra = {k: rng.standard_normal((n, 4)) for k in held}
    out = {}
    for kind in KINDS:
        out[kind] = {}
        for s in X.SEEDS:
            sides = []
            for v in range(2):
                z = (seen @ mixing(rng, 12, UNITS) + .3 * harmonics(seen) @ mixing(rng, 6, UNITS)
                     + (1 / 3 if kind in CONTRASTIVE else 1) * single[v] @ mixing(rng, 6, UNITS)
                     + noise * .6 * rng.standard_normal((n, 6)) @ mixing(rng, 6, UNITS)
                     + noise * .3 * np.sqrt(64 / UNITS) * rng.standard_normal((n, UNITS)))
                base = X.ss(z)
                for k, who in held.items():
                    share = planted if k == "planted" else SHARE
                    if share == 0 or v not in who.get(kind, ()):
                        continue
                    t = (extra[k] + .3 * rng.standard_normal(extra[k].shape)) @ mixing(rng, 4, UNITS)
                    z = z + np.sqrt(share / (1 - share) * base / X.ss(t)) * t
                sides.append(X.standardized(z[:N_TRAIN], z[N_TRAIN:]))
            out[kind][s] = tuple(np.stack([side[i] for side in sides]) for i in (0, 1))
    return out


def draw(job):
    world, noise, seed, full = job
    codes = make(np.random.default_rng(seed), world, noise)
    labels, counts = X.fold_labels(N_TRAIN), X.resample_counts(N_NEW, 400)
    per = {}
    for s in X.SEEDS:
        got, _, _ = Y.target(codes, "R1", "P1", s, 0, labels, counts, control=full, old_cut=full)
        for name, value in got.items():
            per.setdefault(name, {})[(s, 0)] = value
    rec = {"world": world, "noise": noise, "seed": seed}
    boots = {}
    for name, v in per.items():
        point, boot, _ = X.over_seeds(v)
        boots[name] = (point, boot)
        rec[name] = [point, *X.interval(boot)]
    o, iv = Y.ratio(boots["from_other_scan"], boots["only"])
    rec["o"] = [o, *iv]
    return rec


def summary(rows):
    get = lambda w, n: [r for r in rows if r["world"] == w and r["noise"] == n]
    floors = {n: float(np.percentile([r["only"][0] for r in get("nothing", n)], 95)) for n in NOISE}
    f = max(floors.values())
    line = max(.02, f)
    lines = [f"f, 95th percentile of 'only' with nothing planted: " + ", ".join(
        f"noise {n}: {x:.4f} (largest {max(r['only'][0] for r in get('nothing', n)):.4f})" for n, x in floors.items())
        + f"; f = {f:.4f}, L = {line:.4f}"]
    out = {"f": f, "L": line, "floors": floors, "cells": {}}
    for w in WORLDS:
        for n in NOISE:
            rs = get(w, n)
            found = float(np.mean([r["only"][1] > f for r in rs]))
            size = float(np.mean([r["only"][0] >= line and r["only"][1] > f for r in rs]))
            three = [Y.rule_3(*r["o"]) for r in rs]
            full = [r for r in rs if "excess" in r]
            m = lambda k: float(np.mean([r[k][0] for r in rs if k in r]))
            out["cells"][f"{w} | {n}"] = {"draws": len(rs), "above_f": found, "yes_size": size, "rule_3": {k: three.count(k) for k in sorted(set(three))},
                                          "control_passes": sum(r["excess"][1] > 0 for r in full), "control_read": len(full)}
            lines.append(f"{w:15s} noise {n}: {len(rs):2d} draws | 2 mm {m('coarse'):.3f}, P1 adds {m('other'):.3f}, only {m('only'):.4f}, from the other "
                         f"scan {m('from_other_scan'):.4f} | above f {found:.2f}, yes by size {size:.2f}; control passes {out['cells'][f'{w} | {n}']['control_passes']}"
                         f" of {len(full)} | rule 3 {out['cells'][f'{w} | {n}']['rule_3']} | stage 311's cut would read {m('only_old_cut'):.4f}")
    cell = lambda w, n: out["cells"][f"{w} | {n}"]
    right = lambda w, n, word: cell(w, n)["rule_3"].get(word, 0) / cell(w, n)["draws"]
    out["gate_N_size"] = all(cell("both scans .05", n)["yes_size"] >= .8 for n in NOISE)
    out["gate_N_rule_3"] = all(right("both scans .05", n, "both scans") >= .8 and right("one scan .05", n, "one scan type") >= .8 for n in NOISE)
    out["gate_N"] = out["gate_N_size"] and out["gate_N_rule_3"]
    lines.append(f"gate N: planted .05 found in at least 80% at every noise {out['gate_N_size']}; rule 3's words right in at least 80% "
                 f"{out['gate_N_rule_3']} -> {'passes' if out['gate_N'] else 'FAILS'}")
    return out, lines


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("run", "read"))
    p.add_argument("out")
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--scale", type=float, default=1.0)
    a = p.parse_args()
    if a.cmd == "run":
        t = time.time()
        jobs = [(w, n, 313_000_000 + 10_000 * i + 1000 * j + k, k < FULL) for i, w in enumerate(WORLDS) for j, n in enumerate(NOISE)
                for k in range(max(1, round(WORLDS[w][0] * a.scale)))]
        jobs.sort(key=lambda j: not j[3])
        rows = []
        with Pool(a.jobs) as pool:
            for r in pool.imap_unordered(draw, jobs):
                rows.append(r)
                if len(rows) % 20 == 0:
                    print(f"{len(rows)} of {len(jobs)}, {time.time() - t:.0f} s", flush=True)
        rows.sort(key=lambda r: r["seed"])
        json.dump(rows, open(a.out, "w"))
        print(f"{len(rows)} draws, {time.time() - t:.0f} s")
    out, lines = summary(json.load(open(a.out)))
    print("\n".join(lines))
    json.dump(out, open(a.out.replace(".json", "_summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
