"""Stage 244's reader on the PC (rules in causal/stage244/NOTES.md, with correction 1).

From the job's score.json (aggregates only):
  gate G   per 2 mm code, the held-out TwoNN of m and noise ratio equal stage 242's (to 1e-6), with its subject counts;
  rule 1   S_V = median over the five widths of the per-width median over seeds of dv (the larger single view's
           TwoNN minus m's): not even noise <= +5.516, more than even noise >= +8.157;
  rule 2   S_P = the same of PR(e) / PR_E (the simulation's even-noise participation ratio per width): fewer
           directions <= .870;
  rule 3   S_N = the same of R_N (10 neighbours): tied to the person >= 0;
then the described readings: each view's TwoNN, TwoNN of e, PR(m), e's components for 90%, R_N with 5 and 20
neighbours and with the gain removed, the gain share, the cross-seed size correlation, the training sets, where S_V
falls among the simulated worlds, and W_0 / W_pool,0 (the held-out and pooled readings calibrated with no view noise:
stage 242's held-out curves and stage 150's pooled curves, same RNG keys, noise 0). The calibrations are synthetic;
nothing per subject is read or written here.

    python read244.py run/score.json --out run/read.json --summary run/summary.txt [--draws 10] [--jobs 5]
"""

import argparse
import json
import statistics
import sys
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
CAUSAL = HERE.parent
sys.path[:0] = [str(CAUSAL / "stage242"), str(CAUSAL / "stage150")]
import analyze_s150 as A150  # noqa: E402
import read242 as R242  # noqa: E402

WIDTHS = (32, 64, 128, 512, 1024)
SEEDS = ("42", "1", "2")
CUTS = {"v_lo": 5.516, "v_hi": 8.157, "p_lo": 0.870, "n_hi": 0.0}  # recorded 17 Dec 08:26 (correction 1)
PR_E_NOTES = {32: 24.4, 64: 48.6, 128: 88.5, 512: 213.3, 1024: 276.7}
G_TOL = 1e-6
SCORE242 = CAUSAL / "stage242" / "run" / "score.json"
FOLLOWS = {
    "not even noise": "the calibrations at measured view noise count disagreement that does not raise TwoNN as if it "
                      "did; W_0 and W_pool,0 described; a proposal on finding 9 and A1 goes to the user",
    "as even noise": "the calibrations' model is not contradicted by this test; described; finding 9 and A1 unchanged",
    "more than even noise": "the calibrations' model is not contradicted by this test; described; finding 9 and A1 "
                            "unchanged",
}


def label(units, seed):
    return f"2mm_c{units}_s{seed}"


def sim_cuts():
    """The simulation's cuts and PR_E, checked against the values recorded in the notes."""
    cj = json.loads((HERE / "sim" / "cuts.json").read_text())
    for key, value in CUTS.items():
        assert abs(cj["cuts"][key] - value) < 5e-4, (key, cj["cuts"][key], value)
    pr_e = {int(u): float(v) for u, v in cj["pr_e"].items()}
    for u, value in PR_E_NOTES.items():
        assert abs(pr_e[u] - value) < 0.05 + 1e-9, (u, pr_e[u], value)
    return pr_e


def gate_g(codes, codes242):
    problems = []
    for units in WIDTHS:
        for s in SEEDS:
            key = label(units, s)
            if key not in codes:
                problems.append(f"{key}: missing")
                continue
            row, ref = codes[key], codes242[key]
            h = row["held"]
            if abs(h["t_m"] - ref["held"]["twonn"]) > G_TOL:
                problems.append(f"{key}: held-out TwoNN {h['t_m']:.9f} against stage 242's {ref['held']['twonn']:.9f}")
            if abs(h["nu"] - ref["held"]["noise_ratio"]) > G_TOL:
                problems.append(f"{key}: held-out noise ratio {h['nu']:.9f} against {ref['held']['noise_ratio']:.9f}")
            if (row["counts"]["fit"], row["counts"]["read"]) != (ref["counts"]["fit"], ref["counts"]["read"]):
                problems.append(f"{key}: counts {row['counts']} against {ref['counts']}")
            if h["subjects"] != ref["counts"]["read"]:
                problems.append(f"{key}: {h['subjects']} held-out subjects read")
    return problems


DESCRIBED = ("t_m", "t_1", "t_2", "t_e", "dv_mean", "pr_e", "pr_m", "k90_e", "rn5", "rn20", "rn10_gain_removed", "gain",
             "nu")


def per_width(codes, pr_e):
    table = {}
    for units in WIDTHS:
        rows = [codes[label(units, s)] for s in SEEDS]
        med = lambda f: statistics.median(f(r) for r in rows)  # noqa: E731
        table[units] = {
            "dv": med(lambda r: r["held"]["dv"]),
            "p": med(lambda r: r["held"]["pr_e"] / pr_e[units]),
            "rn": med(lambda r: r["held"]["rn10"]),
            "dv_by_seed": {s: codes[label(units, s)]["held"]["dv"] for s in SEEDS},
            "described": {k: med(lambda r, k=k: r["held"][k]) for k in DESCRIBED},
            "train_sets": {k: med(lambda r, k=k: r["train_sets"][k]) for k in ("dv", "pr_e", "rn10", "nu", "t_m")},
        }
        table[units]["train_sets"]["p"] = table[units]["train_sets"]["pr_e"] / pr_e[units]
    return table


def rules(table):
    s_v = statistics.median(table[u]["dv"] for u in WIDTHS)
    s_p = statistics.median(table[u]["p"] for u in WIDTHS)
    s_n = statistics.median(table[u]["rn"] for u in WIDTHS)
    rule1 = ("not even noise" if s_v <= CUTS["v_lo"] else "more than even noise" if s_v >= CUTS["v_hi"]
             else "as even noise")
    rule2 = "fewer directions" if s_p <= CUTS["p_lo"] else "as spread as even noise"
    rule3 = "tied to the person" if s_n >= CUTS["n_hi"] else "not shown"
    return {"s_v": s_v, "s_p": s_p, "s_n": s_n, "rule1": rule1, "rule2": rule2, "rule3": rule3}


def world_ranges(pr_e):
    """Each simulated world type's pooled S_V (D pooled): 5th percentile, median, 95th percentile."""
    import numpy as np

    sys.path.insert(0, str(HERE))
    import noise244 as N

    by_type = {}
    for w in N.load(HERE / "sim"):
        by_type.setdefault(w["type"], []).append(N.pooled(w, pr_e)["s_v"])
    return {k: [float(np.quantile(v, .05)), float(np.median(v)), float(np.quantile(v, .95))] for k, v in by_type.items()}


def pooled_curves0(units, draws):
    """Stage 150's pooled calibration loop (analyze_s150.calibrate_group) with no view noise: the same generator,
    conditions, dimensions, draws and RNG keys, so its curves are stage 150's without the noise."""
    import numpy as np

    sys.path.insert(0, str(CAUSAL / "stage113"))
    import calibration as C113

    T = C113.T
    dims = tuple(d for d in A150.ALL_DIMS if d <= units)
    conditions = list(dict.fromkeys((law, sigma) for law, sigma, _ in C113.bank_like()))
    curves = {}
    for ci, (law, sigma) in enumerate(conditions):
        curve = []
        for di, d in enumerate(dims):
            estimates = []
            for draw in range(draws):
                rng = np.random.default_rng([150, 2, units, ci, di, draw])
                x = T.codes(T.N, [T.SD] * d, units, law, sigma, 0.0, rng)
                estimates.append(T.measure(x, T.N_FIT, subsets=False)["twonn"])
            curve.append(statistics.mean(estimates))
        curves[f"{law}|{sigma}"] = curve
    return {"width": units, "protocol": "pooled", "input_noise_ratio": 0.0,
            "conditions": [[law, sigma] for law, sigma in conditions], "dimensions": list(dims), "curves": curves,
            "readable": A150.calibration_readable(dims, curves)}


def _calibrate(task):
    kind, units, draws = task
    if kind == "pool0":
        return kind, units, pooled_curves0(units, draws)
    return kind, units, R242.held_calibration(units, 0.0, draws)


def calibrate(draws=10, jobs=5):
    tasks = [(kind, units, draws) for units in WIDTHS for kind in ("pool0", "held0")]
    out = {"pool0": {}, "held0": {}}
    with Pool(max(1, min(jobs, len(tasks)))) as pool:
        for kind, units, result in pool.imap_unordered(_calibrate, tasks):
            out[kind][units] = result
            print(f"calibration {kind} at {units} units done", flush=True)
    return out


def noise_free_widths(codes, codes242, cal):
    out = {}
    for units in WIDTHS:
        held0, pool0 = cal["held0"][units], cal["pool0"][units]
        out[units] = {
            "w0": {s: R242.invert(held0, codes[label(units, s)]["held"]["t_m"]) for s in SEEDS},
            "w_pool0": {s: R242.invert(pool0, codes242[label(units, s)]["pool"]["twonn"]) for s in SEEDS},
            "held0_readable": bool(held0["readable"]), "pool0_readable": bool(pool0["readable"]),
        }
    return out


def fmt(x, spec=".2f"):
    return "-" if x is None else format(x, spec)


def summary_text(report):
    lines = ["Stage 244: what ADNI's T1-FLAIR disagreement is on the 396 held-out subjects (rules in "
             "causal/stage244/NOTES.md, correction 1)", ""]
    if report["gate_g"]:
        lines += ["gate G FAILS; no rule is read:"] + [f"  {p}" for p in report["gate_g"]]
        return "\n".join(lines) + "\n"
    lines.append("gate G passes: every code's held-out TwoNN of m and noise ratio equal stage 242's, with its counts")
    lines += ["", "width | dv by seed (42 / 1 / 2) | dv median | PR(e) / PR_E | R_N (10) | TwoNN m / T1 / FLAIR / e | "
              "dv (mean views) | PR(m) | e comps 90% | R_N 5 / 20 / gain removed | gain share | noise ratio | "
              "size Spearman (42-1 / 42-2 / 1-2)"]
    for u in WIDTHS:
        t, d = report["per_width"][u], report["per_width"][u]["described"]
        sp = report["widths"][f"2mm_c{u}"]["size_spearman"]
        lines.append(
            f"{u:>5d} | " + " / ".join(f"{t['dv_by_seed'][s]:+.2f}" for s in SEEDS) + f" | {t['dv']:+.2f} | "
            f"{t['p']:.3f} | {t['rn']:+.3f} | {d['t_m']:.2f} / {d['t_1']:.2f} / {d['t_2']:.2f} / {d['t_e']:.1f} | "
            f"{d['dv_mean']:+.2f} | {d['pr_m']:.1f} | {d['k90_e']:.0f} | {d['rn5']:+.3f} / {d['rn20']:+.3f} / "
            f"{d['rn10_gain_removed']:+.3f} | {d['gain']:.4f} | {d['nu']:.3f} | "
            + " / ".join(f"{sp.get(k, float('nan')):+.3f}" for k in ("42-1", "42-2", "1-2")))
    r = report["rules"]
    lines += [
        "",
        f"VERDICT 1: {r['rule1']} (S_V {r['s_v']:+.3f}; cuts {CUTS['v_lo']:+.3f} / {CUTS['v_hi']:+.3f})",
        f"VERDICT 2: {r['rule2']} (S_P {r['s_p']:.3f}; cut {CUTS['p_lo']:.3f})",
        f"VERDICT 3: {r['rule3']} (S_N {r['s_n']:+.3f}; cut {CUTS['n_hi']:+.3f})",
        f"what follows (rule 1): {FOLLOWS[r['rule1']]}",
        "",
        "S_V among the simulated worlds (5th / median / 95th percentile, D pooled): " + "; ".join(
            f"{k} {v[0]:+.2f} / {v[1]:+.2f} / {v[2]:+.2f}" for k, v in report["worlds"].items())
        + f"; ADNI {r['s_v']:+.2f} lies inside: "
        + (", ".join(k for k, v in report["worlds"].items() if v[0] <= r["s_v"] <= v[2]) or "none"),
    ]
    if report.get("noise_free"):
        lines += ["", "no-noise calibration (described): width | W_0 by seed (held-out) | curves readable | "
                  "W_pool,0 by seed (pooled) | curves readable"]
        for u in WIDTHS:
            nf = report["noise_free"][u]
            lines.append(f"{u:>5d} | " + " / ".join(fmt(nf["w0"][s]) for s in SEEDS) + f" | {nf['held0_readable']} | "
                         + " / ".join(fmt(nf["w_pool0"][s]) for s in SEEDS) + f" | {nf['pool0_readable']}")
    lines += ["", "training sets of 396 (described; mean over 5 sets, median over seeds): width | dv | PR(e) / PR_E | "
              "R_N | noise ratio | TwoNN m"]
    for u in WIDTHS:
        t = report["per_width"][u]["train_sets"]
        lines.append(f"{u:>5d} | {t['dv']:+.2f} | {t['p']:.3f} | {t['rn10']:+.3f} | {t['nu']:.3f} | {t['t_m']:.2f}")
    return "\n".join(lines) + "\n"


def read(score_path, out=None, summary=None, draws=10, jobs=5, calibrations=None, score242=SCORE242):
    blob = json.loads(Path(score_path).read_text())
    codes, widths = blob["codes"], blob["widths"]
    codes242 = json.loads(Path(score242).read_text())["codes"]
    pr_e = sim_cuts()
    report = {"gate_g": gate_g(codes, codes242), "widths": widths}
    if not report["gate_g"]:
        report["per_width"] = per_width(codes, pr_e)
        report["rules"] = rules(report["per_width"])
        report["worlds"] = world_ranges(pr_e)
        cal = calibrations if calibrations is not None else calibrate(draws, jobs)
        report["noise_free"] = noise_free_widths(codes, codes242, cal)
        report["calibrations"] = cal
    text = summary_text(report)
    print(text, end="")
    if summary:
        Path(summary).write_text(text)
    if out:
        Path(out).write_text(json.dumps(report, indent=1, default=str) + "\n")
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("score")
    ap.add_argument("--out")
    ap.add_argument("--summary")
    ap.add_argument("--draws", type=int, default=10)
    ap.add_argument("--jobs", type=int, default=5)
    a = ap.parse_args()
    read(a.score, a.out, a.summary, a.draws, a.jobs)


if __name__ == "__main__":
    main()
