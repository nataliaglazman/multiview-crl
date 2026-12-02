"""Stage 108 (no training; rules in HANDOFF.md section 6, written 2 Dec 2026 about 10:52, before any of its results):
can TwoNN, the one width estimator stage 107 trusted, see a width of 12 to 16 at ADNI's sample size?

    python twonn_calibration.py run OUT.json [--draws 10]
    python twonn_calibration.py read OUT.json [--summary SUMMARY.txt]

Synthetic codes of known shared width D: D latents (uniform on [-1, 1] or Gaussian, sd 1/sqrt(3) each) embedded by W
random sine features sin(c @ w + b), with w ~ N(0, s^2) and s set so that the phase c @ w has sd SIGMA whatever D is, and
b uniform. Each view adds its own Gaussian noise, scaled so that the views' disagreement (stage 107's noise ratio: trace
of e's covariance over m's, set before standardizing) is RATIO. Stage 107's protocol: n = 1,412, each view standardized
on the first 1,016, m the views' mean; TwoNN, Levina-Bickel and the subset checks come from stage 107's
width_estimators.py.

R1, can TwoNN see a rise from 12 to 16? Per judged condition, delta = mean TwoNN at D = 16 minus at D = 12. Sees if
    every delta >= 2.5; saturates if delta < 1.5 in at least half; otherwise unresolved.
R2, does the code's width alone move TwoNN? For the judged condition pairs differing only in W, mean TwoNN at W = 64
    minus at W = 32, at D = 12 and 16. Clean if every |difference| <= 0.5; confounded if at least half are >= 1.5.
Wider ADNI codes are worth proposing if R1 sees and R2 is clean, not worth it if R1 saturates or R2 is confounded.
Judged conditions (changed 2 Dec about 10:57, before any result at n = 1,412): the bank-like ones, whose W = 32 twin reads
    D = 7 inside the main bank's 32-unit range, or all if none is; noise levels 0 and .005 were added at the same time,
    after the end-to-end test (n = 400) read 9.1 at D = 7 with noise .025. The verdicts over all conditions are described.
"""

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage107"))
import width_estimators as WE  # noqa: E402

N, N_FIT = 1412, 1016  # ADNI's same-visit subjects, and those used for standardizing (stage 107)
SD = 1 / np.sqrt(3)
LAWS, SIGMAS, RATIOS, WIDTHS = ("uniform", "gaussian"), (0.75, 1.5), (0.0, 0.005, 0.025, 0.06), (32, 64)
SIZE_RATIOS = (0.0, 0.025)
DIMS = (7, 10, 12, 14, 16, 20, 24)
DRAWS = 10
SOFT = {"soft .9": 0.9, "soft .8": 0.8}
SOFT_LATENTS = 24
SIZES, SIZE_DIMS, SIZE_DRAWS = (706, 1412, 2824, 5648), (10, 12, 16), 5
SEES, SATURATES, CLEAN, CONFOUNDED = 2.5, 1.5, 0.5, 1.5
ADNI = {16: 8.27, 20: 9.99, 24: 9.83, 32: 11.08}  # stage 107 R3: TwoNN medians over seeds
ADNI_QUARTER = 0.4  # the smallest rise of ADNI's TwoNN on a quarter of its subjects (stage 107, all eleven codes)
BANK_32 = (6.91, 7.87)  # main bank (|C| = 7), 32-unit codes: TwoNN over seeds (median 7.43)


# --- the synthetic codes -------------------------------------------------------------------------------------------


def latents(n, sds, law, rng):
    sds = np.asarray(sds, dtype=float)
    if law == "gaussian":
        return rng.standard_normal((n, len(sds))) * sds
    return rng.uniform(-1, 1, (n, len(sds))) * sds * np.sqrt(3)


def phase_scale(sds, sigma):
    """The weights' sd s that gives the phase c @ w the sd ``sigma`` (Var = s^2 * sum of the latents' variances)."""
    return sigma / np.sqrt((np.asarray(sds, dtype=float) ** 2).sum())


def codes(n, sds, units, law, sigma, ratio, rng):
    """(2, n, units): latents with sds ``sds`` on ``units`` random sine features with phase sd ``sigma``, plus each
    view's own noise, scaled so that trace cov(e) / trace cov(m) = ``ratio`` before standardizing."""
    c = latents(n, sds, law, rng)
    w = rng.normal(0, phase_scale(sds, sigma), (len(sds), units))
    f = np.sin(c @ w + rng.uniform(0, 2 * np.pi, units))
    # m = f + noise (e1 + e2) / 2 and e = noise (e1 - e2) / 2: each adds units * noise^2 / 2 to its trace
    noise = np.sqrt(2 * ratio * f.var(0).sum() / ((1 - ratio) * units))
    return np.stack([f + noise * rng.standard_normal((n, units)) for _ in range(2)])


def measure(x, n_fit, subsets=True, seed=0):
    """Stage 107's protocol on one pair of codes: standardize each view on the first ``n_fit`` rows, m and e over all."""
    fit, read = WE.standardize(x[:, :n_fit], x[:, n_fit:])
    both = np.concatenate([fit, read], axis=1)
    m, e = (both[0] + both[1]) / 2, (both[0] - both[1]) / 2
    out = {"twonn": WE.twonn(m), "levina_bickel": WE.levina_bickel(m)}
    if subsets:
        checks = WE.noise_checks(m, e, seed=seed)
        out.update(
            noise_ratio=checks["noise_ratio"],
            half=checks["twonn_0.5"],
            quarter=checks["twonn_0.25"],
            eighth=checks["twonn_0.125"],
        )
    else:
        out["noise_ratio"] = float(np.trace(np.cov(e.T)) / np.trace(np.cov(m.T)))
    return out


def conditions():
    return [
        {"law": law, "sigma": s, "ratio": r, "units": w}
        for law, s, r, w in itertools.product(LAWS, SIGMAS, RATIOS, WIDTHS)
    ]


def key(c):
    return f"{c['law']} sigma {c['sigma']} noise {c['ratio']} W {c['units']}"


def run(out, draws=DRAWS):
    path = Path(out)
    report = json.loads(path.read_text()) if path.exists() else {"main": {}, "soft": {}, "size": {}}

    def save():
        path.write_text(json.dumps(report, indent=1) + "\n")

    for ci, c in enumerate(conditions()):
        k = key(c)
        if k in report["main"]:
            continue
        rows = {}
        for d in DIMS:
            rows[str(d)] = [
                measure(
                    codes(
                        N,
                        [SD] * d,
                        c["units"],
                        c["law"],
                        c["sigma"],
                        c["ratio"],
                        np.random.default_rng([108, 1, ci, d, i]),
                    ),
                    N_FIT,
                    seed=i,
                )
                for i in range(draws)
            ]
        report["main"][k] = rows
        save()
        print(
            f"{k}: TwoNN " + " / ".join(f"{np.mean([r['twonn'] for r in rows[str(d)]]):.2f}" for d in DIMS), flush=True
        )
    for ci, c in enumerate(conditions()):
        for si, (name, ratio) in enumerate(SOFT.items()):
            k = f"{key(c)} | {name}"
            if k in report["soft"]:
                continue
            sds = SD * ratio ** np.arange(SOFT_LATENTS)
            report["soft"][k] = [
                measure(
                    codes(
                        N, sds, c["units"], c["law"], c["sigma"], c["ratio"], np.random.default_rng([108, 2, ci, si, i])
                    ),
                    N_FIT,
                    seed=i,
                )
                for i in range(draws)
            ]
            save()
            print(f"{k}: TwoNN {np.mean([r['twonn'] for r in report['soft'][k]]):.2f}", flush=True)
    for ci, c in enumerate(conditions()):
        if c["units"] != 32 or c["ratio"] not in SIZE_RATIOS:
            continue
        for n, d in itertools.product(SIZES, SIZE_DIMS):
            k = f"{key(c)} | n {n} | D {d}"
            if k in report["size"]:
                continue
            n_fit = int(round(n * N_FIT / N))
            report["size"][k] = [
                measure(
                    codes(
                        n,
                        [SD] * d,
                        c["units"],
                        c["law"],
                        c["sigma"],
                        c["ratio"],
                        np.random.default_rng([108, 3, ci, n, d, i]),
                    ),
                    n_fit,
                    subsets=False,
                )
                for i in range(SIZE_DRAWS)
            ]
            save()
        print(f"{key(c)}: sample sizes done", flush=True)


# --- the rules -----------------------------------------------------------------------------------------------------


def mean_of(rows, field="twonn"):
    return float(np.mean([r[field] for r in rows]))


def curve(cell, field="twonn"):
    return [mean_of(cell[str(d)], field) for d in DIMS]


def rule_r1(main, keys=None):
    keys = list(main) if keys is None else keys
    deltas = {k: mean_of(main[k]["16"]) - mean_of(main[k]["12"]) for k in keys}
    if len(main) < len(conditions()) or not deltas:
        return "incomplete", deltas
    if all(v >= SEES for v in deltas.values()):
        return "sees", deltas
    if sum(v < SATURATES for v in deltas.values()) >= len(deltas) / 2:
        return "saturates", deltas
    return "unresolved", deltas


def width_pairs():
    return [(key(c), key({**c, "units": 64})) for c in conditions() if c["units"] == 32]


def rule_r2(main, keys=None):
    keys = set(main if keys is None else keys)
    deltas = {}
    for k32, k64 in width_pairs():
        if k32 in keys and k64 in keys:
            for d in ("12", "16"):
                deltas[f"{k32} -> 64, D {d}"] = mean_of(main[k64][d]) - mean_of(main[k32][d])
    if len(main) < len(conditions()) or not deltas:
        return "incomplete", deltas
    if all(abs(v) <= CLEAN for v in deltas.values()):
        return "clean", deltas
    if sum(abs(v) >= CONFOUNDED for v in deltas.values()) >= len(deltas) / 2:
        return "confounded", deltas
    return "unresolved", deltas


def decision(r1, r2):
    if r1 == "sees" and r2 == "clean":
        return "worth proposing wider ADNI codes"
    if r1 == "saturates" or r2 == "confounded":
        return "wider ADNI codes not worth it"
    return "unresolved: the numbers go to the user"


def bank_like(main):
    """Conditions whose W = 32 twin reads D = 7 inside the main bank's 32-unit range; both widths of each are kept."""
    keep = set()
    for k32, k64 in width_pairs():
        if k32 in main and BANK_32[0] <= mean_of(main[k32]["7"]) <= BANK_32[1]:
            keep.update((k32, k64))
    return [k for k in main if k in keep]


def judged(main):
    """The conditions R1 and R2 are judged on: the bank-like ones, or all if none is."""
    keys = bank_like(main)
    return (keys, "bank-like") if keys else (list(main), "all (none bank-like)")


def inverse(readings, target):
    """The D at which a mean-reading curve (over DIMS) first reaches ``target``, by linear interpolation; None outside."""
    for i, y in enumerate(readings):
        if y >= target:
            if i == 0:
                return None if y > target else float(DIMS[0])
            x0, x1, y0 = DIMS[i - 1], DIMS[i], readings[i - 1]
            return float(x0 + (target - y0) * (x1 - x0) / (y - y0))
    return None


# --- the reading ---------------------------------------------------------------------------------------------------


def fmt(v, spec=".2f"):
    return "-" if v is None else format(v, spec)


def read(path, summary=None):
    report = json.loads(Path(path).read_text())
    main = report["main"]
    keys, basis = judged(main)
    r1, d1 = rule_r1(main, keys)
    r2, d2 = rule_r2(main, keys)
    all_r1, all_d1 = rule_r1(main)
    all_r2, all_d2 = rule_r2(main)
    banks = bank_like(main)
    lines = [
        "Stage 108: can TwoNN see a width of 12 to 16 at ADNI's sample size (n = 1,412)?",
        f"Judged on {basis}: {len(keys)} of {len(main)} conditions",
        "",
        f"R1 {r1}: TwoNN at D = 16 minus at D = 12, per judged condition: "
        + ", ".join(f"{v:.2f}" for v in d1.values()),
        f"R2 {r2}: TwoNN at W = 64 minus at W = 32, at D = 12 and 16: " + ", ".join(f"{v:+.2f}" for v in d2.values()),
        f"Decision: {decision(r1, r2)}",
        f"Over all {len(main)} conditions (described): R1 {all_r1} (deltas {min(all_d1.values(), default=0):.2f} to "
        f"{max(all_d1.values(), default=0):.2f}), R2 {all_r2} (differences {min(all_d2.values(), default=0):+.2f} to "
        f"{max(all_d2.values(), default=0):+.2f})",
        "",
        "D1, mean TwoNN (sd over draws) at D = "
        + " / ".join(str(d) for d in DIMS)
        + "; Levina-Bickel; noise ratio after standardizing:",
    ]
    for k, cell in main.items():
        sds = [float(np.std([r["twonn"] for r in cell[str(d)]])) for d in DIMS]
        lines.append(
            f"  {k:36s} "
            + " / ".join(f"{m:.2f}" for m in curve(cell))
            + f"  (sd {min(sds):.2f}-{max(sds):.2f}){'  bank-like' if k in banks else ''}"
        )
        lines.append(
            f"  {'':36s} LB "
            + " / ".join(f"{m:.2f}" for m in curve(cell, "levina_bickel"))
            + f"; noise {np.mean([r['noise_ratio'] for d in DIMS for r in cell[str(d)]]):.3f}"
        )
    lines += [
        "",
        f"D2, bank anchor: main bank 32-unit codes {BANK_32[0]}-{BANK_32[1]} (median 7.43) at |C| = 7; drawn "
        "bank 9.0-9.3 at |C| = 10. Bank-like conditions: " + (", ".join(banks) if banks else "none"),
    ]
    for k in main:
        if k.endswith("W 32"):
            lines.append(f"  {k:36s} D = 7: {mean_of(main[k]['7']):.2f}; D = 10: {mean_of(main[k]['10']):.2f}")
    lines += [
        "",
        "D3, the D at which each condition reads ADNI's medians (16 / 20 / 24 / 32 units: "
        + " / ".join(f"{v:.2f}" for v in ADNI.values())
        + "):",
    ]
    mapped = {}
    for k, cell in main.items():
        mapped[k] = [inverse(curve(cell), t) for t in ADNI.values()]
        lines.append(f"  {k:36s} " + " / ".join(fmt(v, ".1f") for v in mapped[k]))
    for label, keys in (("all", list(main)), ("bank-like", banks)):
        if keys:
            cols = [[mapped[k][j] for k in keys if mapped[k][j] is not None] for j in range(len(ADNI))]
            lines.append(
                f"  median over {label} ({len(keys)}): "
                + " / ".join(fmt(float(np.median(c)) if c else None, ".1f") for c in cols)
            )
    lines += [
        "",
        "D4, subset signature: mean change of TwoNN from all subjects to a quarter / an eighth (ADNI: a "
        f"quarter +0.4 to +1.7; main bank: an eighth -0.6 to -0.9). Cells rising >= {ADNI_QUARTER} at a quarter:",
    ]
    rising = []
    for k, cell in main.items():
        q = [mean_of(cell[str(d)], "quarter") - mean_of(cell[str(d)]) for d in DIMS]
        e = [mean_of(cell[str(d)], "eighth") - mean_of(cell[str(d)]) for d in DIMS]
        lines.append(
            f"  {k:36s} quarter "
            + " / ".join(f"{v:+.2f}" for v in q)
            + "  eighth "
            + " / ".join(f"{v:+.2f}" for v in e)
        )
        rising += [f"{k}, D {d}" for d, v in zip(DIMS, q) if v >= ADNI_QUARTER]
    for k, rows in report["soft"].items():
        q = mean_of(rows, "quarter") - mean_of(rows)
        e = mean_of(rows, "eighth") - mean_of(rows)
        lines.append(
            f"  {k:46s} TwoNN {mean_of(rows):.2f}, LB {mean_of(rows, 'levina_bickel'):.2f}; quarter {q:+.2f}, "
            f"eighth {e:+.2f}"
        )
        if q >= ADNI_QUARTER:
            rising.append(k)
    lines.append("  rising at a quarter: " + (", ".join(rising) if rising else "none"))
    lines += ["", "D5, sample size: mean TwoNN at n = " + " / ".join(str(n) for n in SIZES) + ":"]
    for c in conditions():
        if c["units"] != 32 or c["ratio"] not in SIZE_RATIOS:
            continue
        for d in SIZE_DIMS:
            vals = [report["size"].get(f"{key(c)} | n {n} | D {d}") for n in SIZES]
            lines.append(f"  {key(c):36s} D {d:2d}: " + " / ".join(fmt(mean_of(v) if v else None) for v in vals))
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if summary:
        Path(summary).write_text(text)
    return text


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("out", type=Path)
    r.add_argument("--draws", type=int, default=DRAWS)
    s = sub.add_parser("read")
    s.add_argument("report", type=Path)
    s.add_argument("--summary", type=Path)
    a = p.parse_args()
    if a.command == "run":
        run(a.out, a.draws)
    else:
        read(a.report, a.summary)


if __name__ == "__main__":
    main()
