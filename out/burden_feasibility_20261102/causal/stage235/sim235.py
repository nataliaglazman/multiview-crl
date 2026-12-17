"""Stage 235's null and power simulation (PC, synthetic only; rules in causal/stage235/NOTES.md): at the real n, does
the shared-fold own part (stage 156's) bias a read by an amount that depends on the representation, does the corrected
read (core235: stage 209's design) remove that, and what margin keeps a paired comparison's false calls at 5%?

The world copies stage 156's table: 37 measures in its seven groups (GLOBAL 4, VENT 6, MTL 12, THICK 4, DGM 8, WMH 1,
ASYM 2), driven by shared latents (every group), each group's own latents (that group only) and noise, mildly
non-linear. The targets are the MTL-like and DGM-like groups (12 and 8 measures; 25 and 29 measures removed), as on
ADNI. n = 1,019 study subjects, plus 3,000 reference subjects from the same world that only the reference design uses.

Representations of a target group (64 features, like a box's components; calibrated so that A reads the raw measures
at about .3 and the own parts at about .06-.10, as the boxes do):
  A    the group's own latents and the shared latents, each seen with noise, mixed into 64 features with feature noise
  A2   A's twin: the same mixing, independent seeing and feature noise (exchangeable with A)
  C    A's very signal (the same draws and mixing) plus a non-linear function of the removed measures themselves, with
       independent feature noise: it encodes the other groups and holds no more own-part information than A
  F    like A with the own latents seen through more noise (a FLAIR-like weaker read; the power pair)
  N    only the function of the removed measures (nothing beyond the table)

Designs, each read through the real readout (score212.fast_reads' grid) on the same five folds:
  original   stage 156's own parts (shared folds)
  corrected  core235.corrected_reads (honest residuals for the readout's fitting rows)
  nested     core235.nested_reads (honest down to the readout's inner grid search)
  reference  own parts from a base fitted on the 3,000 reference subjects: no study subject's target comes from a fit
             that saw any study subject, so no fold is shared at any level (a different, better base: absolute reads
             differ; differences between representations are the yardstick)

Null pairs (equal own-part information): A-A2, A-C. Power pair: A-F.

    python sim235.py run OUT.json [--runs N] [--jobs J] [--seed S] [--setting NAME] [--groups MTL,DGM]
        [--designs original,corrected,nested,reference]
    python sim235.py summary OUT.json [--margin M]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stage212"), str(HERE.parent / "stage156")]
import core235 as K  # noqa: E402

N, N_REF = 1019, 3000
GROUP_SIZES = {"GLOBAL": 4, "VENT": 6, "MTL": 12, "THICK": 4, "DGM": 8, "WMH": 1, "ASYM": 2}
TARGETS = ("MTL", "DGM")
SHARED = 4  # shared latents (head size, atrophy, age-like, vascular-like)
OWN = 2  # each group's own latents (1 for groups of one or two measures)
FEATURES = 64
REPS = ("A", "A2", "C", "F", "N")
DESIGNS = ("original", "corrected", "nested", "reference")
NULL_PAIRS = (("A", "A2"), ("A", "C"))
POWER_PAIRS = (("A", "F"),)
RESAMPLES = 1000
SETTINGS = {  # shares of a measure's variance (shared, own, noise); how the representations see them
    "base": {"shared": 0.45, "own": 0.35, "noise": 0.20, "seen": 1.6, "seen_f": 2.4, "seen_shared": 0.6,
             "feat_noise": 3.0, "x_weight": 2.0},
    "strong_x": {"shared": 0.45, "own": 0.35, "noise": 0.20, "seen": 1.6, "seen_f": 2.4, "seen_shared": 0.6,
                 "feat_noise": 3.0, "x_weight": 4.0},
    "high_base": {"shared": 0.65, "own": 0.20, "noise": 0.15, "seen": 1.2, "seen_f": 1.8, "seen_shared": 0.6,
                  "feat_noise": 3.0, "x_weight": 2.0},
}


def groups_of():
    out, j = {}, 0
    for g, k in GROUP_SIZES.items():
        out[g] = list(range(j, j + k))
        j += k
    return out


def world(rng, p, n=N + N_REF):
    """The table z (standardized on the first N rows, the study), each group's own latents, the shared latents."""
    groups = groups_of()
    s = rng.standard_normal((n, SHARED))
    cols, own = [], {}
    for g, idx in groups.items():
        k = OWN if len(idx) > 2 else 1
        lat = rng.standard_normal((n, k))
        own[g] = lat
        for _ in idx:
            a, b = rng.standard_normal(SHARED), rng.standard_normal(k)
            sh, ow = s @ a / np.linalg.norm(a), lat @ b / np.linalg.norm(b)
            lin = np.sqrt(p["shared"]) * sh + np.sqrt(p["own"]) * ow
            cols.append(lin + 0.25 * np.tanh(2 * lin) + 0.15 * sh * ow + np.sqrt(p["noise"]) * rng.standard_normal(n))
    z = np.column_stack(cols)
    z = (z - z[:N].mean(0)) / z[:N].std(0)
    return z, own, s, groups


def representations(rng, z, own, s, groups, g, p):
    """The study rows' representations of group g (see the module's docstring)."""
    zs, lat, sh = z[:N], own[g][:N], s[:N]
    others = [k for k in range(z.shape[1]) if k not in groups[g]]

    def unit(x):
        return (x - x.mean(0)) / x.std(0)

    def seen(x, noise):
        return unit(x + noise * rng.standard_normal(x.shape))

    def mixing(d):
        return rng.standard_normal((d, FEATURES))

    def noise():
        return p["feat_noise"] * rng.standard_normal((N, FEATURES))

    h = zs[:, others] @ (rng.standard_normal((len(others), 4)) / np.sqrt(len(others)))
    removed = p["x_weight"] * (unit(np.column_stack([np.tanh(h), h])) @ mixing(8))
    wl, ws = mixing(lat.shape[1]), mixing(SHARED)
    signal = seen(lat, p["seen"]) @ wl + seen(sh, p["seen_shared"]) @ ws
    return {
        "A": signal + noise(),
        "A2": seen(lat, p["seen"]) @ wl + seen(sh, p["seen_shared"]) @ ws + noise(),
        "C": signal + removed + noise(),
        "F": seen(lat, p["seen_f"]) @ mixing(lat.shape[1]) + seen(sh, p["seen_shared"]) @ mixing(SHARED) + noise(),
        "N": removed + noise(),
    }


def reference_parts(z, groups, g):
    """Own parts of the study rows from a base fitted on the reference rows only (standardized as the study's)."""
    import crop_gate as G

    others = [k for k in range(z.shape[1]) if k not in groups[g]]
    x, y = z[:, others], z[:, groups[g]]
    mx, sx = x[:N].mean(0), x[:N].std(0)
    my, sy = y[:N].mean(0), y[:N].std(0)
    xs, ys = (x - mx) / sx, (y - my) / sy
    pred, _ = K.grid_fit(xs[N:], ys[N:], G.standardized(x[:N]))
    return K.standardized_cols(y[:N]) - pred


def one_run(seed, setting, targets, designs):
    import region_adni as R  # noqa: F401  (group_read's weighting lives there)

    p = SETTINGS[setting]
    rng = np.random.default_rng(seed)
    z, own, s, groups = world(rng, p)
    zs = z[:N]
    splits = K.outer_splits(N)
    out = {"seed": seed, "setting": setting, "groups": {}}
    for g in targets:
        t_start = time.time()
        ms = list(range(len(groups[g])))
        others = [k for k in range(z.shape[1]) if k not in groups[g]]
        u = K.base_oof(zs[:, others], zs[:, groups[g]], splits)
        t, w = K.standardized_cols(u), u.var(0)
        parts = {}
        if "corrected" in designs:
            parts["honest"] = K.honest_targets(zs[:, others], zs[:, groups[g]], splits)
        if "nested" in designs:
            parts["nested"] = K.nested_targets(zs[:, others], zs[:, groups[g]], splits)
        if "reference" in designs:
            u_ref = reference_parts(z, groups, g)
            t_ref, w_ref = K.standardized_cols(u_ref), u_ref.var(0)
        reps = representations(rng, z, own, s, groups, g, p)
        preds, reads = {}, {}
        for name, f in reps.items():
            preds[name], reads[name] = {}, {}
            for d in designs:
                if d == "original":
                    pr, _ = K.original_reads(f, u, splits)
                elif d == "corrected":
                    pr, _ = K.corrected_reads(f, parts["honest"], u, splits)
                elif d == "nested":
                    pr, _ = K.nested_reads(f, parts["nested"], u, splits)
                else:
                    pr, _ = K.original_reads(f, u_ref, splits)
                preds[name][d] = pr
                tt, ww = (t_ref, w_ref) if d == "reference" else (t, w)
                reads[name][d] = K.group_read(tt, pr, ms, ww)
        pairs = {}
        for a, b in NULL_PAIRS + POWER_PAIRS:
            pairs[f"{a}-{b}"] = {}
            for d in designs:
                tt, ww = (t_ref, w_ref) if d == "reference" else (t, w)
                pairs[f"{a}-{b}"][d] = {"gain": reads[a][d] - reads[b][d],
                                        "interval": K.paired_interval(tt, preds[a][d], preds[b][d], ms, ww, seed=seed,
                                                                      resamples=RESAMPLES)}
        out["groups"][g] = {"base_r2": float(1 - w.mean()), "reads": reads, "pairs": pairs,
                            "seconds": time.time() - t_start}
    return out


def run(path, runs, jobs, seed, setting, targets, designs):
    from joblib import Parallel, delayed

    t0 = time.time()
    res = Parallel(n_jobs=jobs, backend="loky")(delayed(one_run)(seed + i, setting, targets, designs)
                                                for i in range(runs))
    path = Path(path)
    old = json.loads(path.read_text()) if path.exists() else {"runs": []}
    old["runs"] += res
    old["seconds"] = old.get("seconds", 0.0) + time.time() - t0
    path.write_text(json.dumps(old, indent=1) + "\n")
    print(f"{len(res)} runs ({setting}; {', '.join(targets)}; {', '.join(designs)}) in {time.time() - t0:.0f} s; "
          f"{len(old['runs'])} in {path.name}", flush=True)


def fires(d, m):
    lo, hi = d["interval"]
    return (d["gain"] >= m and lo > 0) or (d["gain"] <= -m and hi < 0)


def margin_for(rows, quantile=95):
    """The smallest margin, at least .02, at which the paired rule fires in at most 5% of the null pairs: the 95th
    percentile over the null pairs of |gain| where the interval clears zero (0 where it does not)."""
    vals = np.array([abs(d["gain"]) if (d["interval"][0] > 0 or d["interval"][1] < 0) else 0.0 for d in rows])
    return float(max(0.02, np.percentile(vals, quantile) + 1e-6))


def summarize(path):
    """Per setting, group and design: mean reads, each representation's shift against the reference design, each
    pair's mean gain and its call rates; the margin from the corrected (and nested) null pairs."""
    data = json.loads(Path(path).read_text())
    out = {"runs": len(data["runs"]), "cells": {}}
    for setting in sorted({r["setting"] for r in data["runs"]}):
        rs = [r for r in data["runs"] if r["setting"] == setting]
        for g in TARGETS:
            rg = [r for r in rs if g in r["groups"]]
            if not rg:
                continue
            designs = [d for d in DESIGNS if d in rg[0]["groups"][g]["reads"]["A"]]
            cell = {"runs": len(rg), "base_r2": float(np.mean([r["groups"][g]["base_r2"] for r in rg])),
                    "reads": {}, "pairs": {}, "shift": {}}
            for name in REPS:
                cell["reads"][name] = {d: float(np.mean([r["groups"][g]["reads"][name][d] for r in rg])) for d in designs}
            for pair in [f"{a}-{b}" for a, b in NULL_PAIRS + POWER_PAIRS]:
                cell["pairs"][pair] = {}
                for d in designs:
                    rows = [r["groups"][g]["pairs"][pair][d] for r in rg]
                    gains = np.array([x["gain"] for x in rows])
                    cell["pairs"][pair][d] = {"mean": float(gains.mean()), "se": float(gains.std() / np.sqrt(len(gains))),
                                              "sd": float(gains.std()), "fires_02": float(np.mean([fires(x, .02) for x in rows])),
                                              "width": float(np.mean([x["interval"][1] - x["interval"][0] for x in rows])),
                                              "rows": rows}
            if "reference" in designs:
                for d in designs:
                    if d == "reference":
                        continue
                    # representation dependence: (C - A) under design d minus (C - A) under the reference
                    diffs = np.array([(r["groups"][g]["reads"]["C"][d] - r["groups"][g]["reads"]["A"][d])
                                      - (r["groups"][g]["reads"]["C"]["reference"] - r["groups"][g]["reads"]["A"]["reference"])
                                      for r in rg])
                    cell["shift"][d] = {"mean": float(diffs.mean()), "se": float(diffs.std() / np.sqrt(len(diffs)))}
            out["cells"][f"{setting} {g}"] = cell
    for d in ("corrected", "nested", "original"):
        rows = [x for c in out["cells"].values() for (a, b) in NULL_PAIRS
                for x in c["pairs"][f"{a}-{b}"].get(d, {}).get("rows", [])]
        if rows:
            out[f"margin_{d}"] = margin_for(rows)
    return out


def summary(path, margin=None):
    s = summarize(path)
    lines = [f"{s['runs']} runs"]
    for name, c in s["cells"].items():
        lines.append(f"-- {name}: {c['runs']} runs, base R2 {c['base_r2']:.2f}")
        for rep, rd in c["reads"].items():
            lines.append(f"   {rep:3s} " + "  ".join(f"{d} {v:+.4f}" for d, v in rd.items()))
        for d, x in c["shift"].items():
            lines.append(f"   (C - A) under {d} minus under the reference: {x['mean']:+.4f} (se {x['se']:.4f})")
        for pair, per in c["pairs"].items():
            for d, x in per.items():
                m = margin if margin is not None else 0.02
                rate = np.mean([fires(r, m) for r in x["rows"]])
                lines.append(f"   {pair:5s} {d:9s} gain {x['mean']:+.4f} (se {x['se']:.4f}, sd {x['sd']:.4f}); fires at "
                             f"{m:.3f}: {rate:.2f}; mean width {x['width']:.3f}")
    for d in ("corrected", "nested", "original"):
        if f"margin_{d}" in s:
            lines.append(f"margin from the {d} null pairs (fires at most 5%, at least .02): {s[f'margin_{d}']:.4f}")
    text = "\n".join(lines)
    print(text)
    return text


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("out")
    r.add_argument("--runs", type=int, default=4)
    r.add_argument("--jobs", type=int, default=4)
    r.add_argument("--seed", type=int, default=235000)
    r.add_argument("--setting", default="base", choices=sorted(SETTINGS))
    r.add_argument("--groups", default=",".join(TARGETS))
    r.add_argument("--designs", default=",".join(DESIGNS))
    s = sub.add_parser("summary")
    s.add_argument("out")
    s.add_argument("--margin", type=float)
    a = p.parse_args(argv)
    if a.cmd == "run":
        run(a.out, a.runs, a.jobs, a.seed, a.setting, a.groups.split(","), a.designs.split(","))
    else:
        summary(a.out, a.margin)


if __name__ == "__main__":
    main()
