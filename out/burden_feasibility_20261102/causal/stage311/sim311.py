"""Stage 311's simulation (rules in causal/stage311/NOTES.md, written 22 Dec 2026 11:45): made-up codes only, read by the
same code as the real ones (split311.study). It sets f and L and checks what the split can see, before the job runs.

  python sim311.py run OUT.json [--jobs 9] [--scale 1.0]
  python sim311.py read OUT.json
"""
import argparse
import json
import time
from multiprocessing import Pool

import numpy as np

import split311 as X

N_TRAIN, N_NEW = 1121, 431
UNITS = {"C1": 64, "A1": 64, "C2": 64, "A2": 64, "B1": 512}
CONTENT, OWN, EXTRA = 12, 6, 4  # stage 207's common content, seed-specific part and extra latents
PAIRS = ((0, 0), (0, 1), (1, 1), (2, 3), (4, 4), (5, 6))  # stage 188's curves
NOISE = (0.6, 1.0, 1.4)
SHARE = 0.05
WHO = {"fine_both": ("C1", "A1", "B1"), "fine_ae": ("A1",), "con": ("C1", "C2", "B1"), "ae": ("A1", "A2"),
       "fine_con": ("C1", "B1")}
WORLDS = {"empty": (24, 0.0), "planted .02": (10, 0.02), "planted .03": (10, 0.03), "planted .05": (10, 0.05),
          "curved": (5, 0.0), "faint": (5, 0.0), "network": (5, 0.05)}  # draws at each noise, contrastive-only detail
FULL = 3  # the first draws of each cell are also read with the one-run control (rule 1b) and for A1 (rule 2)
FAINT = 0.01


def mixing(rng, latent, units):
    """Stage 188's: each latent onto its own orthonormal direction, scaled by 0.6-1.4."""
    q, _ = np.linalg.qr(rng.standard_normal((units, latent)))
    return (q * rng.uniform(0.6, 1.4, latent)).T


def harmonics(c):
    h = np.stack([c[:, i] * c[:, j] for i, j in PAIRS], 1)
    return (h - h.mean(0)) / h.std(0)


def bent(rng, x, features=32, gain=3.0):
    """The same latents through many saturating curves (stage 287's tanh features at gain 3)."""
    w = rng.standard_normal((x.shape[1], features))
    h = np.tanh(gain * (x @ (w / np.linalg.norm(w, axis=0)) + 0.5 * rng.standard_normal(features)))
    return h - h.mean(0)


def worlds_codes(rng, world, noise):
    n = N_TRAIN + N_NEW
    shares = {k: SHARE for k in WHO}
    shares["fine_con"] = WORLDS[world][1]
    who = dict(WHO)
    if world == "network":
        who["fine_con"] = ("C1",)
    c = rng.standard_normal((n, CONTENT))
    seen = c + 0.3 * rng.standard_normal(c.shape)
    extra = {k: rng.standard_normal((n, EXTRA)) for k in WHO}
    extra = {k: v + 0.3 * rng.standard_normal(v.shape) for k, v in extra.items()}
    out = {}
    for kind, units in UNITS.items():
        out[kind] = {}
        for s in X.SEEDS:
            z = (seen @ mixing(rng, CONTENT, units) + 0.3 * harmonics(seen) @ mixing(rng, len(PAIRS), units)
                 + noise * 0.6 * rng.standard_normal((n, OWN)) @ mixing(rng, OWN, units)
                 + noise * 0.3 * np.sqrt(64 / units) * rng.standard_normal((n, units)))
            base = X.ss(z)
            for k, kinds in who.items():
                share = shares[k]
                if world == "faint" and k == "fine_both" and kind == "A1":
                    share = FAINT
                if kind not in kinds or share == 0:
                    continue
                if world == "curved" and k == "fine_both" and kind == "A1":
                    h = bent(rng, extra[k])
                    t = h @ mixing(rng, h.shape[1], units)
                else:
                    t = extra[k] @ mixing(rng, EXTRA, units)
                z = z + np.sqrt(share / (1 - share) * base / X.ss(t)) * t
            a, b = X.standardized(z[:N_TRAIN], z[N_TRAIN:])
            out[kind][s] = (a[None], b[None])
    return out


def draw(job):
    world, noise, seed, full = job
    codes = worlds_codes(np.random.default_rng(seed), world, noise)
    labels, counts = X.fold_labels(N_TRAIN), X.resample_counts(N_NEW, 400)
    rec = {"world": world, "noise": noise, "seed": seed}
    per = {}
    for kind, other in (("C1", "A1"), ("A1", "C1"))[: 2 if full else 1]:
        for s in X.SEEDS:
            got, _, _ = X.study(codes, kind, other, ("C2", "A2"), s, 0, labels, counts,
                                bridge="B1" if kind == "C1" else None, control=full and kind == "C1", cross_scan=False)
            for name, value in got.items():
                per.setdefault((kind, name), {})[(s, 0)] = value
    boots = {}
    for (kind, name), v in per.items():
        point, boot, _ = X.over_seeds(v)
        boots[(kind, name)] = (point, boot)
        rec[f"{kind} {name}"] = [point] + X.interval(boot)
    (c, cb), (b, bb) = boots[("C1", "only")], boots[("C1", "bridge")]
    if full:
        a, ab = boots[("A1", "only")]
        rec["D"] = [c - a] + X.interval(cb - ab)
    rec["rho"] = [b / c] + X.interval(bb / np.where(np.abs(cb) < 1e-6, 1e-6, cb))
    return rec


def summary(rows):
    lines = []
    get = lambda w, n: [r for r in rows if r["world"] == w and r["noise"] == n]  # noqa: E731
    floors = {n: float(np.percentile([r["C1 only"][0] for r in get("empty", n)], 95)) for n in NOISE}
    f = max(floors.values())
    line = max(0.02, f)
    lines.append(f"f (95th percentile of C1's 'only' with nothing planted) by noise: "
                 + ", ".join(f"{n}: {x:.4f} (largest {max(r['C1 only'][0] for r in get('empty', n)):.4f})"
                             for n, x in floors.items()) + f"; f = {f:.4f}, L = {line:.4f}")
    out = {"f": f, "L": line, "floors": floors, "cells": {}}
    for w in WORLDS:
        for n in NOISE:
            rs = get(w, n)
            if not rs:
                continue
            a = [X.rule_1a(r["C1 only"][0], r["C1 only"][1], f, line) for r in rs]
            both = [r for r in rs if "D" in r]
            whole = [X.rule_1(r["C1 only"][0], r["C1 only"][1], f, line, r["C1 excess"][1]) for r in both]
            two = [X.rule_2(*r["D"]) for r in both]
            three = [X.rule_3(*r["rho"]) for r in rs]
            m = lambda k, i=0: float(np.mean([r[k][i] for r in rs if k in r]))  # noqa: E731
            cell = {"draws": len(rs), "yes_1a": a.count("yes") / len(rs), "no_1a": a.count("no") / len(rs),
                    "yes_1": whole.count("yes") / len(both), "read_in_full": len(both), "rule_2": {k: two.count(k) for k in sorted(set(two))},
                    "rule_3": {k: three.count(k) for k in sorted(set(three))}}
            out["cells"][f"{w} | {n}"] = cell
            lines.append(
                f"{w:12s} noise {n}: {len(rs):2d} draws | coarse {m('C1 coarse'):.3f} both {m('C1 both'):.3f} only "
                f"{m('C1 only'):.4f} rest {m('C1 rest'):.3f} | after one autoencoder {m('C1 after_other'):.3f}, after one "
                f"contrastive {m('C1 after_own'):.3f} | bridge {m('C1 bridge'):.4f} | A1 only {m('A1 only'):.3f} | rule 1a "
                f"yes {cell['yes_1a']:.2f}, rule 1 yes {cell['yes_1']:.2f}; rule 2 {cell['rule_2']}; rule 3 "
                f"{cell['rule_3']}")
    out["gate_N"] = all(out["cells"][f"planted .05 | {n}"]["yes_1a"] >= 0.8 for n in NOISE)
    seen = [s for s in ("planted .02", "planted .03", "planted .05")
            if all(out["cells"][f"{s} | {n}"]["yes_1a"] >= 0.8 for n in NOISE)]
    out["smallest_seen"] = seen[0].split()[1] if seen else None
    lines.append(f"gate N (planted .05 found in at least 80% of draws at every noise): "
                 f"{'passes' if out['gate_N'] else 'FAILS'}; smallest size found in 80% at every noise: "
                 f"{out['smallest_seen']}")
    return out, lines


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("run", "read"))
    p.add_argument("out")
    p.add_argument("--jobs", type=int, default=9)
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--worlds", default=",".join(WORLDS))
    a = p.parse_args()
    if a.cmd == "run":
        t = time.time()
        jobs = [(w, n, 311_000_000 + 10_000 * i + 1000 * j + k, k < FULL) for i, w in enumerate(WORLDS) for j, n in enumerate(NOISE)
                for k in range(max(1, round(WORLDS[w][0] * a.scale))) if w in a.worlds.split(",")]
        jobs.sort(key=lambda j: not j[3])  # the long draws first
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
