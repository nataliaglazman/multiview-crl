"""Stage 252's margin check (rules in causal/stage252/NOTES.md, written before this code or any result): how often would
rule R252 pass a network that holds no more than the boxes' T1 components, at the real number of subjects? Synthetic
data only.

The world is stage 235's simulated table (sim235.world, setting "base": stage 156's 37 measures in seven groups) with
its own parts, honest targets and corrected readout, at n = 1,019. Per run and target group (MTL 12 measures, DGM 8),
each representation is 64 features that see the group's own latents and the shared latents through their own noise,
their own mixing and their own feature noise (sim235's "A"; here nothing is shared between two representations, where
the real ones come from one scan, so differences spread more here than they should on ADNI):
    bar                     the boxes' T1 components
    twin_a, twin_r          the random twins of anatomix and of ResEnc-L
    net_1, net_2, net_3     anatomix, MAE and SimCLR holding no more than the bar (the null)
    up_1, up_2, up_3        networks that see the own latents better (SEEN_UP), for the power
R252's call: a network passes a group when its read is at least m above the bar and at least m above its twin, both
paired 95% intervals above zero. A run is a false pass when any of its six null calls passes.

    python noise252.py pilot OUT.json [--runs 6] [--jobs 6]     (mean reads over a grid of seeing noise, to set SEEN_UP)
    python noise252.py run OUT.json [--runs 120] [--jobs 6]
    python noise252.py summary OUT.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / s) for s in ("stage235", "stage212", "stage156")]
import core235 as K  # noqa: E402
import sim235 as S  # noqa: E402

N, GROUPS, SEED, RESAMPLES = 1019, ("MTL", "DGM"), 252000, 1000
P = S.SETTINGS["base"]
PILOT_SEEN = (1.6, 1.35, 1.15, 0.95, 0.75)
SEEN_UP = {"up_1": 1.31, "up_2": 1.21, "up_3": 1.11}  # from the pilot: about .05, .075 and .10 above the bar
NULLS = {"net_1": "twin_a", "net_2": "twin_r", "net_3": "twin_r"}
UPS = {"up_1": "twin_r", "up_2": "twin_r", "up_3": "twin_r"}
MARGINS = (0.02, 0.03, 0.035, 0.04, 0.045, 0.05, 0.06)
MARGIN, LIMIT = 0.05, 0.05


def seen_by(rng, lat, sh, noise):
    """One representation: 64 features seeing `lat` with `noise` (sim235's A, every draw its own)."""

    def unit(x):
        return (x - x.mean(0)) / x.std(0)

    def part(x, s):
        return unit(x + s * rng.standard_normal(x.shape)) @ rng.standard_normal((x.shape[1], S.FEATURES))

    return part(lat, noise) + part(sh, P["seen_shared"]) + P["feat_noise"] * rng.standard_normal((len(lat), S.FEATURES))


def targets_of(z, groups, g, splits):
    """The group's own parts, their standardized form and weights, and the corrected readout's honest targets."""
    others = [k for k in range(z.shape[1]) if k not in groups[g]]
    u = K.base_oof(z[:, others], z[:, groups[g]], splits)
    return u, K.standardized_cols(u), u.var(0), K.honest_targets(z[:, others], z[:, groups[g]], splits)


def one(seed, noises):
    """Every representation's read of both groups; then each network's two gains with their intervals."""
    rng = np.random.default_rng(seed)
    z, own, shared, groups = S.world(rng, P, n=N)
    splits = K.outer_splits(N)
    out = {"seed": seed, "groups": {}}
    for g in GROUPS:
        u, t, w, honest = targets_of(z, groups, g, splits)
        ms = list(range(u.shape[1]))
        pred = {name: K.corrected_reads(seen_by(rng, own[g], shared, s), honest, u, splits)[0]
                for name, s in noises.items()}
        reads = {name: K.group_read(t, p, ms, w) for name, p in pred.items()}
        calls = {}
        for net, twin in {**NULLS, **UPS}.items():
            if net in pred:
                calls[net] = {k: {"gain": reads[net] - reads[b],
                                  "interval": K.paired_interval(t, pred[net], pred[b], ms, w, seed, RESAMPLES)}
                              for k, b in (("bar", "bar"), ("twin", twin))}
        out["groups"][g] = {"reads": reads, "calls": calls}
    return out


def run(path, runs, jobs, noises):
    from joblib import Parallel, delayed

    t0 = time.time()
    path = Path(path)
    rep = json.loads(path.read_text()) if path.exists() else {"noises": noises, "runs": [], "seconds": 0.0}
    assert rep["noises"] == noises, "the file was made with other settings"
    while len(rep["runs"]) < runs:
        k = len(rep["runs"])
        rep["runs"] += Parallel(n_jobs=jobs, backend="loky")(delayed(one)(SEED + i, noises)
                                                             for i in range(k, min(k + 4 * jobs, runs)))
        rep["seconds"] += time.time() - t0
        t0 = time.time()
        path.write_text(json.dumps(rep) + "\n")
        print(f"{len(rep['runs'])} of {runs} runs ({rep['seconds']:.0f} s)", flush=True)
    return rep


def least(call):
    """The smaller of a call's two gains when both intervals lie above zero, else 0: the largest margin it passes."""
    return min(c["gain"] for c in call.values()) if all(c["interval"][0] > 0 for c in call.values()) else 0.0


def summary(path):
    rep = json.loads(Path(path).read_text())
    runs = rep["runs"]
    v = {net: np.array([[least(r["groups"][g]["calls"][net]) for g in GROUPS] for r in runs]) for net in {**NULLS, **UPS}}
    null = np.stack([v[n] for n in NULLS], 1).reshape(len(runs), -1)  # six calls a run
    worst = null.max(1)
    lines = [f"{len(runs)} runs, n = {N}; {rep['seconds']:.0f} s; seeing noise {rep['noises']}"]
    for g in GROUPS:
        lines.append(f"-- {g} mean reads: " + ", ".join(
            f"{n} {np.mean([r['groups'][g]['reads'][n] for r in runs]):.3f}" for n in rep["noises"]))
        for k in ("bar", "twin"):
            d = np.array([r["groups"][g]["calls"][n][k]["gain"] for r in runs for n in NULLS])
            wide = np.mean([np.diff(r["groups"][g]["calls"][n][k]["interval"])[0] for r in runs for n in NULLS])
            lines.append(f"   null network minus {k}: mean {d.mean():+.4f}, SD {d.std():.4f}, interval width {wide:.3f}")
    rates = {m: float((worst >= m).mean()) for m in MARGINS}
    lines.append("-- runs in which any of the six null calls passes, by margin: "
                 + ", ".join(f"{m:g}: {r:.3f}" for m, r in rates.items()))
    need = next(m for m in np.arange(0.02, 0.2001, 0.005) if (worst >= m - 1e-12).mean() <= LIMIT)
    kept = MARGIN if rates[MARGIN] <= LIMIT else float(need)
    lines.append(f"-- smallest multiple of .005 (from .02) with at most {LIMIT:.0%}: {need:.3f}; "
                 f"the rule's margin: {kept:.3f}")
    power = {}
    for n in UPS:
        for j, g in enumerate(GROUPS):
            true = float(np.mean([r["groups"][g]["reads"][n] - r["groups"][g]["reads"]["bar"] for r in runs]))
            power[f"{n} {g}"] = {"true_gain": true, "passes": float((v[n][:, j] >= kept).mean())}
    lines.append(f"-- how often a better network passes at {kept:.3f}: " + "; ".join(
        f"{k} (reads {x['true_gain']:+.3f} more) {x['passes']:.2f}" for k, x in power.items()))
    text = "\n".join(lines)
    print(text)
    rep["summary"] = {"runs": len(runs), "any_null_passes": {str(m): r for m, r in rates.items()},
                      "smallest_margin": float(need), "margin": kept, "power": power}
    Path(path).write_text(json.dumps(rep) + "\n")
    return rep["summary"]


def pilot(path, runs, jobs):
    noises = {f"seen {s:g}": s for s in PILOT_SEEN}
    rep = run(path, runs, jobs, noises)
    for g in GROUPS:
        print(g, {n: round(float(np.mean([r["groups"][g]["reads"][n] for r in rep["runs"]])), 4) for n in noises})


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("pilot", "run", "summary"))
    p.add_argument("out")
    p.add_argument("--runs", type=int)
    p.add_argument("--jobs", type=int, default=6)
    a = p.parse_args(argv)
    if a.cmd == "pilot":
        pilot(a.out, a.runs or 6, a.jobs)
    elif a.cmd == "run":
        noises = {n: P["seen"] for n in ("bar", "twin_a", "twin_r", *NULLS)} | SEEN_UP
        run(a.out, a.runs or 120, a.jobs, noises)
        summary(a.out)
    else:
        summary(a.out)


if __name__ == "__main__":
    main()
