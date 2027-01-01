"""Stage 315's simulation (gate N; rules in causal/stage315/NOTES.md): stage 313's made-up worlds and its split, unchanged, but
with the pair's codes at 256, 128 or 64 units (the 2 mm codes keep 512). Sets f and L at each width, before the scoring job.
  python sim315.py run OUT.json [--jobs 8]        python sim315.py read OUT.json
"""
import argparse
import json
import time
from multiprocessing import Pool

import numpy as np

import sim313 as M
import split311 as X
import split313 as Y
from sim311 import harmonics, mixing

WIDTHS = (256, 128, 64)
DRAWS = {"nothing": 12, "both scans .05": 6, "one scan .05": 6}
FULL = 2  # the first draws of each cell are also read with rule 1's control and with gate P's copies


def make(rng, world, noise, width):
    """sim313.make, with the pair's codes (R1, P1) at ``width`` units."""
    n = M.N_TRAIN + M.N_NEW
    _, planted, where = M.WORLDS[world]
    held = {**M.HELD, "planted": {"R1": where}}
    c = rng.standard_normal((n, 12))
    seen = c + .3 * rng.standard_normal(c.shape)
    single = [rng.standard_normal((n, 6)) for _ in range(2)]
    extra = {k: rng.standard_normal((n, 4)) for k in held}
    out = {}
    for kind in M.KINDS:
        u = width if kind in ("R1", "P1") else M.UNITS
        out[kind] = {}
        for s in X.SEEDS:
            sides = []
            for v in range(2):
                z = (seen @ mixing(rng, 12, u) + .3 * harmonics(seen) @ mixing(rng, 6, u)
                     + (1 / 3 if kind in M.CONTRASTIVE else 1) * single[v] @ mixing(rng, 6, u)
                     + noise * .6 * rng.standard_normal((n, 6)) @ mixing(rng, 6, u)
                     + noise * .3 * np.sqrt(64 / u) * rng.standard_normal((n, u)))
                base = X.ss(z)
                for k, who in held.items():
                    share = planted if k == "planted" else M.SHARE
                    if share == 0 or v not in who.get(kind, ()):
                        continue
                    t = (extra[k] + .3 * rng.standard_normal(extra[k].shape)) @ mixing(rng, 4, u)
                    z = z + np.sqrt(share / (1 - share) * base / X.ss(t)) * t
                sides.append(X.standardized(z[:M.N_TRAIN], z[M.N_TRAIN:]))
            out[kind][s] = tuple(np.stack([side[i] for side in sides]) for i in (0, 1))
    return out


def draw(job):
    width, world, noise, seed, full = job
    codes = make(np.random.default_rng(seed), world, noise, width)
    labels, counts, per = X.fold_labels(M.N_TRAIN), X.resample_counts(M.N_NEW, 400), {}
    for s in X.SEEDS:
        got, _, _ = Y.target(codes, "R1", "P1", s, 0, labels, counts, control=full, copies=(1, .5, .25, .125) if full and world != "nothing" else ())
        for name, value in got.items():
            per.setdefault(name, {})[(s, 0)] = value
    rec, boots = {"width": width, "world": world, "noise": noise, "seed": seed}, {}
    for name, v in per.items():
        point, boot, _ = X.over_seeds(v)
        boots[name] = (point, boot)
        rec[name] = [point, *X.interval(boot)]
    o, iv = Y.ratio(boots["from_other_scan"], boots["only"])
    rec["o"] = [o, *iv]
    return rec


def summary(rows):
    out, lines = {}, []
    for w in WIDTHS:
        get = lambda world, n: [r for r in rows if r["width"] == w and r["world"] == world and r["noise"] == n]
        floors = {n: float(np.percentile([r["only"][0] for r in get("nothing", n)], 95)) for n in M.NOISE}
        f = max(floors.values())
        line = max(.02, f)
        cells = {}
        lines.append(f"{w} units: f = {f:.4f}, L = {line:.4f}")
        for world in DRAWS:
            for n in M.NOISE:
                rs = get(world, n)
                m = lambda k: float(np.mean([r[k][0] for r in rs if k in r]))
                full = [r for r in rs if "excess" in r]
                gate = [Y.gate_p({c: r[f"only_copy_{c}"][0] / r["only"][0] for c in (1, .5, .25, .125)}) for r in rs if "only_copy_1" in r]
                words = [Y.rule_3(*r["o"]) for r in rs]
                cells[f"{world} | {n}"] = {"draws": len(rs), "yes_size": float(np.mean([r["only"][0] >= line and r["only"][1] > f for r in rs])),
                                           "rule_3": {k: words.count(k) for k in sorted(set(words))}, "control_passes": sum(r["excess"][1] > 0 for r in full), "control_read": len(full)}
                c = cells[f"{world} | {n}"]
                lines.append(f"  {world:15s} noise {n}: {len(rs):2d} draws | 2 mm {m('coarse'):.3f}, P adds {m('other'):.3f}, only {m('only'):.4f}, from the other scan {m('from_other_scan'):.4f} | "
                             f"yes by size {c['yes_size']:.2f}; control {c['control_passes']} of {len(full)} | rule 3 {c['rule_3']}" + (f" | gate P {gate}" if gate else ""))
        ok = all(cells[f"both scans .05 | {n}"]["yes_size"] >= .8 for n in M.NOISE)
        lines.append(f"  gate N at {w} units: a planted .05 found in at least 80% at every noise: {'passes' if ok else 'FAILS'}")
        out[str(w)] = {"f": f, "L": line, "floors": {str(k): v for k, v in floors.items()}, "cells": cells, "gate_N": ok}
    return lines, out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("run", "read"))
    p.add_argument("out")
    p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args()
    if a.cmd == "run":
        jobs = [(w, world, n, 315000 + 10000 * i + 1000 * j + 100 * k + q, q < FULL) for i, w in enumerate(WIDTHS) for j, (world, d) in enumerate(DRAWS.items())
                for k, n in enumerate(M.NOISE) for q in range(d)]
        jobs.sort(key=lambda j: not j[4])
        t0, rows = time.time(), []
        with Pool(a.jobs) as pool:
            for r in pool.imap_unordered(draw, jobs, chunksize=1):
                rows.append(r)
                if len(rows) % 20 == 0:
                    print(f"{len(rows)} of {len(jobs)}, {time.time() - t0:.0f} s", flush=True)
        json.dump(rows, open(a.out, "w"))
        print(f"{len(rows)} draws, {time.time() - t0:.0f} s", flush=True)
    lines, out = summary(json.load(open(a.out)))
    print("\n".join(lines))
    json.dump(out, open(a.out.replace(".json", "_summary.json"), "w"), indent=1)
