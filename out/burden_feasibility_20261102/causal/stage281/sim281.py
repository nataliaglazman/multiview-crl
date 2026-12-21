"""Stage 281, noise check N (rules in causal/stage281/NOTES.md, written 20 Dec before this code or any result): what rule
F lets through when two codes read every feature equally well, at this stage's numbers of people and features.

    python sim281.py OUT.json [--worlds 3] [--pilot]      # PC, a few threads

Each world: 1,552 people (the first 1,121 "trained", the rest held out), 25 latent factors and, per view, 25 factors of
its own (each scan's own content, shared by every code that reads that scan). Two codes, three seeds each, two views:
every code, seed and view is a 512-unit draw of random tanh features of the factors plus its own noise, all from one
generator, so the codes read every feature equally well. Features: 254 whole-like and 254 own-like on 982 people (272
held out); clinical-like groups on 1,412, 1,237, 607 and 290 people (held out in the bank's share), read with a made-up
acquisition block (site one-hot) as the real clinical labels are. Every feature is read by core281's reader (the wide
grid) on its folds and resamples, and rule F is applied in both directions: each world gives two false counts.
Everything here is made up; no ADNI file is read.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

import core281 as C

N, N_TRAIN, LATENT, OWN, UNITS, UNIT_NOISE = 1552, 1121, 25, 25, 512, 0.3
FS = (982, 272, 254, 254)  # people, held out, whole-like, own-like
CLINICAL = ((1412, 30), (1237, 114), (607, 15), (290, 14))  # (people, labels); amendment A1: the real label counts
SIGNAL = {"whole": 0.8, "own": 0.4, "clinical": 0.6}  # the largest signal share (uniform from 0); amendment A1: the pilot
# read .19 for readable whole-like features at .5 (codes recover about .48 of the share), the rules want about .25
SITES = 50
ARMS = {"R": "simR", "A": "simA"}


def labels_of(arm):
    return [f"{ARMS[arm]}_s{s}" for s in C.SEEDS]


def world(seed):
    """The people's factors, every code (as adni_anchors.representations' tuples) and the signal per feature family."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((N, LATENT))
    own = [rng.standard_normal((N, OWN)) for _ in C.VIEWS]
    reps = {}
    for arm in ARMS:
        for lab in labels_of(arm):
            views = []
            for v in range(len(C.VIEWS)):
                h = np.column_stack([z, own[v]])
                w = rng.standard_normal((h.shape[1], UNITS)) / np.sqrt(h.shape[1])
                b = rng.standard_normal(UNITS)
                views.append(np.tanh(h @ w * 1.5 + b) + UNIT_NOISE * rng.standard_normal((N, UNITS)))
            x = np.stack(views).astype(np.float32)
            reps[lab] = ("code", UNITS, None, x[:, :N_TRAIN], x[:, N_TRAIN:])
    return rng, z, reps


def make_labels(rng, z, m, top):
    """m features of the shared factors: sqrt(s) g(z) + sqrt(1 - s) noise, g a standardized mildly curved direction, s
    uniform on (0, top)."""
    s = rng.uniform(0, top, m)
    c1 = rng.standard_normal((LATENT, m))
    c2 = rng.standard_normal((LATENT, m))
    c1, c2 = c1 / np.linalg.norm(c1, axis=0), c2 / np.linalg.norm(c2, axis=0)
    g = z @ c1 + 0.5 * ((z @ c2) ** 2 - 1)
    g = (g - g.mean(0)) / g.std(0)
    return np.sqrt(s) * g + np.sqrt(1 - s) * rng.standard_normal(g.shape), s


def pick_rows(rng, people, held):
    tr = rng.choice(N_TRAIN, people - held, replace=False)
    he = N_TRAIN + rng.choice(N - N_TRAIN, held, replace=False)
    return np.sort(np.concatenate([tr, he]))


def one_world(seed, predict, labels_r, labels_a, pilot=False):
    rng, z, reps = world(seed)
    site = rng.integers(0, SITES, N)
    acq = np.eye(SITES)[site]
    groups = []
    people, held, m_whole, m_own = FS
    if pilot:
        m_whole, m_own = 40, 0
    y_w, s_w = make_labels(rng, z, m_whole, SIGNAL["whole"])
    parts, shares, names = [y_w], [s_w], [f"whole{j}" for j in range(m_whole)]
    if m_own:
        y_o, s_o = make_labels(rng, z, m_own, SIGNAL["own"])
        parts.append(y_o)
        shares.append(s_o)
        names += [f"own{j}" for j in range(m_own)]
    rows = pick_rows(rng, people, held)
    groups.append(("fs", rows, np.column_stack(parts)[rows], None, names, np.concatenate(shares)))
    for g, (people, m) in enumerate(CLINICAL if not pilot else ()):
        held = int(round(people * (N - N_TRAIN) / N))
        rows = pick_rows(rng, people, held)
        y, s = make_labels(rng, z, m, SIGNAL["clinical"])
        groups.append((f"clinical{g}", rows, y[rows], acq[rows], [f"c{g}_{j}" for j in range(m)], s))
    out = {"seed": seed, "groups": {}}
    for name, rows, y, cov, names, s in groups:
        t0 = time.time()
        res = C.read_group(reps, rows, N_TRAIN, y, predict, cov=cov, labels=labels_r + labels_a,
                           boot_seed=C.BOOT_SEED)
        feats = C.features(res, names, labels_r, labels_a)
        both = C.features(res, names, labels_a, labels_r)  # the other direction: the codes' roles swapped
        held_ok = res["held"] >= C.MIN_HELD
        out["groups"][name] = {
            "n": res["n"], "held": res["held"], "features": len(names), "in_rules": bool(held_ok),
            "counts": C.counts(feats), "counts_swapped": C.counts(both),
            "mean_read": float(np.mean([f["R"] for f in feats] + [f["A"] for f in feats])),
            "readable_mean": float(np.mean([x for f in feats for x in (f["R"], f["A"]) if x >= C.BAR] or [np.nan])),
            "share_vs_read": float(np.corrcoef(s, [f["R"] for f in feats])[0, 1]),
            "eta": float(np.mean([f["R"] / sh for f, sh in zip(feats, s) if sh > 0.2] or [np.nan])),
            "seconds": round(time.time() - t0, 1)}
        print(f"world {seed} {name}: {res['n']} people ({res['held']} held out), {len(names)} features, "
              f"{out['groups'][name]['seconds']} s; cells {out['groups'][name]['counts']}; swapped "
              f"{out['groups'][name]['counts_swapped']}; readable mean {out['groups'][name]['readable_mean']:.3f}",
              flush=True)
    false = {d: sum(g[k][C.CONTRASTIVE] for g in out["groups"].values() if g["in_rules"])
             for d, k in (("R over A", "counts"), ("A over R", "counts_swapped"))}
    out["false"] = false
    out["candidates"] = {d: sum(g[k][C.CONTRASTIVE] + g[k][C.UNRESOLVED] + g[k][C.NEITHER]
                                for g in out["groups"].values() if g["in_rules"])
                         for d, k in (("R over A", "counts"), ("A over R", "counts_swapped"))}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--worlds", type=int, default=3)
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    predict = C.predict_k("wide")
    lr, la = labels_of("R"), labels_of("A")
    report = {"settings": {"N": N, "N_TRAIN": N_TRAIN, "LATENT": LATENT, "OWN": OWN, "UNITS": UNITS,
                           "UNIT_NOISE": UNIT_NOISE, "FS": FS, "CLINICAL": CLINICAL, "SIGNAL": SIGNAL, "SITES": SITES,
                           "BAR": C.BAR, "MARGIN": C.MARGIN, "MIN_HELD": C.MIN_HELD},
              "worlds": []}
    for w in range(1 if a.pilot else a.worlds):
        report["worlds"].append(one_world(2810 + w, predict, lr, la, pilot=a.pilot))
        counts = [x for wr in report["worlds"] for x in wr["false"].values()]
        report["false_counts"] = counts
        report["n95"] = max(counts)
        report["mean_false"] = float(np.mean(counts))
        Path(a.out).write_text(json.dumps(report, indent=1))
        print(f"after world {w}: false counts {counts}", flush=True)
    print("DONE", a.out, flush=True)


if __name__ == "__main__":
    main()
