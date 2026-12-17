"""Stage 242's reader on the PC (rules in causal/stage242/NOTES.md, with correction 1).

From the job's score.json (aggregates only):
  gate G   each 2 mm code's pooled TwoNN and noise ratio equal stage 150's (to 1e-6), with its subject counts;
  gate C   stage 150's pooled calibration, recomputed with its own code, equals calibration_s150.json (within .01):
           that gives W_pool;
  W_ho     the held-out TwoNN calibrated as stage 150 calibrates, with the synthetic codes read on their last 396
           subjects and drawn at the held-out subjects' median noise ratio over seeds;
  gate R   per width, every held-out curve rises by at least 1.5 from D = 16 to 20 and every seed's W_ho is inside
           its calibrated range (rule H only);
  rule M   S_M = median over the five widths of the per-width median over seeds of T_tr - T_ho;
  rule H   S_H = median over the readable of 128, 512 and 1,024 units (at least 2) of the per-width median over seeds
           of W_ho - W_pool;
then the described readings (noise ratios, Levina-Bickel, all training subjects, held-out subsets, the 3 mm codes).
The calibrations are synthetic; nothing per subject is read or written here.

    python read242.py run/score.json --out run/read.json --summary run/summary.txt [--draws 10] [--jobs 5]
"""

import argparse
import json
import statistics
import sys
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
CAUSAL = HERE.parent
sys.path.insert(0, str(CAUSAL / "stage150"))
import analyze_s150 as A150  # noqa: E402

WIDTHS = (32, 64, 128, 512, 1024)
WIDE = (128, 512, 1024)
SEEDS = ("42", "1", "2")
CUTS_M = (-1.004, 1.126)  # correction 1: the null's 5th and 95th percentiles of S_M (recorded 16 Dec 21:09)
CUTS_H = (-1.072, 2.381)  # correction 1: the same for S_H
G_TOL, C_TOL = 1e-6, 0.01
STAGE150 = CAUSAL / "stage150" / "out"
REFERENCES_3MM = {  # the 3 mm codes' pooled TwoNN as their stages reported them (described)
    16: (CAUSAL / "stage107/adni/r3.json", "codes"),
    32: (CAUSAL / "stage107/adni/r3.json", "codes"),
    64: (CAUSAL / "stage109/twonn_c64.json", None),
    128: (CAUSAL / "stage113/twonn_c128.json", None),
    256: (CAUSAL / "stage114/twonn_c256.json", None),
    512: (CAUSAL / "stage127/twonn_c512.json", None),
}


def label(units, seed, resolution="2mm"):
    return f"{resolution}_c{units}_s{seed}"


def gate_g(codes):
    problems = []
    for units in WIDTHS:
        for seed in SEEDS:
            key = label(units, seed)
            row = codes.get(key)
            if row is None:
                problems.append(f"{key} missing")
                continue
            ref = json.loads((STAGE150 / f"{key}.json").read_text())[key]
            for ours, theirs in (("twonn", "twonn"), ("noise_ratio", "noise_ratio")):
                if abs(row["pool"][ours] - float(ref[theirs])) > G_TOL:
                    problems.append(f"{key} pooled {ours} {row['pool'][ours]:.9f} against {float(ref[theirs]):.9f}")
            if row["counts"] != ref["counts"] or row["pool"]["subjects"] != ref["subjects"]:
                problems.append(f"{key} counts {row['counts']} against {ref['counts']}")
            n_read = row["counts"]["read"]
            if row["held"]["subjects"] != n_read or row["train_sub"]["subjects"] != n_read:
                problems.append(f"{key} held-out or training subsets not of the held-out size")
    return problems


def pooled_calibration(units, rows, draws):
    """Stage 150's calibrate_group on the pooled readings (gate C; its estimates are W_pool)."""
    return A150.calibrate_group(units, {s: {"twonn": r["pool"]["twonn"], "noise_ratio": r["pool"]["noise_ratio"]}
                                        for s, r in rows.items()}, "2mm", draws)


def held_calibration(units, noise, draws):
    """Stage 150's calibration with the held-out protocol: the same generator, conditions, dimensions and draws, each
    synthetic code standardized on its first 1,016 subjects and TwoNN read on its last 396, at ``noise``."""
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
                rng = np.random.default_rng([242, 2, units, ci, di, draw])
                x = T.codes(T.N, [T.SD] * d, units, law, sigma, noise, rng)
                _, read = T.WE.standardize(x[:, : T.N_FIT], x[:, T.N_FIT :])
                estimates.append(T.WE.twonn((read[0] + read[1]) / 2))
            curve.append(statistics.mean(estimates))
        curves[f"{law}|{sigma}"] = curve
    return {
        "width": units, "protocol": "held-out", "input_noise_ratio": noise,
        "conditions": [[law, sigma] for law, sigma in conditions], "dimensions": list(dims), "curves": curves,
        "readable": A150.calibration_readable(dims, curves),
    }


def invert(calibration, reading):
    """Stage 150's inverse: the median over conditions of the linear interpolation; None if any is out of range."""
    dims = calibration["dimensions"]
    inverses = [A150.interpolate_dimension(dims, curve, reading) for curve in calibration["curves"].values()]
    return statistics.median(inverses) if all(v is not None for v in inverses) else None


def _calibrate(task):
    kind, units, payload, draws = task
    if kind == "pool":
        return kind, units, pooled_calibration(units, payload, draws)
    return kind, units, held_calibration(units, payload, draws)


def calibrate(codes, draws=10, jobs=5):
    tasks = []
    for units in WIDTHS:
        rows = {s: codes[label(units, s)] for s in SEEDS}
        tasks.append(("pool", units, rows, draws))
        tasks.append(("held", units, statistics.median(r["held"]["noise_ratio"] for r in rows.values()), draws))
    out = {"pool": {}, "held": {}}
    with Pool(max(1, min(jobs, len(tasks)))) as pool:
        for kind, units, result in pool.imap_unordered(_calibrate, tasks):
            out[kind][units] = result
            print(f"calibration {kind} at {units} units done", flush=True)
    return out


def gate_c(pool_cal):
    stored = json.loads((STAGE150 / "calibration_s150.json").read_text())
    problems = []
    for units in WIDTHS:
        ours = pool_cal[units]["estimated_dimensions"]
        theirs = stored[f"2mm_c{units}"]["estimated_dimensions"]
        for seed in SEEDS:
            a, b = ours.get(seed), theirs.get(seed)
            if (a is None) != (b is None) or (a is not None and abs(a - b) > C_TOL):
                problems.append(f"2mm_c{units} seed {seed}: W_pool {a} against stage 150's {b}")
    return problems


def per_width(codes, cal):
    table = {}
    for units in WIDTHS:
        rows = {s: codes[label(units, s)] for s in SEEDS}
        held = cal["held"][units]
        w_pool = {s: cal["pool"][units]["estimated_dimensions"].get(s) for s in SEEDS}
        w_ho = {s: invert(held, rows[s]["held"]["twonn"]) for s in SEEDS}
        readable = bool(held["readable"]) and all(w_ho[s] is not None for s in SEEDS)
        d_h = None
        if readable and all(w_pool[s] is not None for s in SEEDS):
            d_h = statistics.median(w_ho[s] - w_pool[s] for s in SEEDS)
        table[units] = {
            "d_m": statistics.median(rows[s]["train_sub"]["twonn"] - rows[s]["held"]["twonn"] for s in SEEDS),
            "d_nu": statistics.median(rows[s]["held"]["noise_ratio"] - rows[s]["train_sub"]["noise_ratio"] for s in SEEDS),
            "d_h": d_h, "gate_r": readable, "curves_readable": bool(held["readable"]),
            "w_ho": w_ho, "w_pool": w_pool,
            "w_ho_median": statistics.median(w_ho.values()) if all(v is not None for v in w_ho.values()) else None,
            "w_pool_median": statistics.median(w_pool.values()) if all(v is not None for v in w_pool.values()) else None,
            "held_noise": held["input_noise_ratio"],
        }
    return table


def rules(table):
    s_m = statistics.median(table[u]["d_m"] for u in WIDTHS)
    readable = [u for u in WIDE if table[u]["d_h"] is not None]
    s_h = statistics.median(table[u]["d_h"] for u in readable) if len(readable) >= 2 else None
    m = ("training reads wider" if s_m >= CUTS_M[1] else "held-out reads wider" if s_m <= CUTS_M[0] else "not shown")
    if s_h is None:
        h = "incomplete"
    else:
        h = ("the pooled width reads high" if s_h <= CUTS_H[0] else "it reads low" if s_h >= CUTS_H[1]
             else "it stands")
    span = None
    if readable:
        span = [statistics.median(table[u]["w_ho_median"] for u in readable),
                statistics.median(table[u]["w_pool_median"] for u in readable)]
    return {"s_m": s_m, "s_h": s_h, "rule_m": m, "rule_h": h, "readable_wide": readable, "range": span,
            "s_nu": statistics.median(table[u]["d_nu"] for u in WIDTHS)}


FOLLOWS = {
    "the pooled width reads high": "memorisation inflates the pooled width; finding 9 and A1 would give ADNI's width as "
    "the range from W_ho to W_pool (medians over the readable wide widths), not 15-16",
    "it stands": "the pooled 15-16 stands; the caveat in finding 9 and A1 narrows to what the simulation cannot exclude "
    "(a phi .05 fingerprint gives 'stands' in 20-25% of worlds and raises W_pool by about 1-2)",
    "it reads low": "the held-out calibration reads wider than the pooled one, which memorisation does not do in the "
    "simulation; described, finding 9 and A1 keep 15-16 and add the reading",
    "incomplete": "W_ho described where readable; finding 9 and A1 unchanged",
}


def described_3mm(codes):
    out = {}
    for units, (path, group) in REFERENCES_3MM.items():
        rows = {s: codes.get(label(units, s, "3mm")) for s in SEEDS}
        if not all(rows.values()):
            continue
        ref = json.loads(path.read_text())
        ref = ref[group] if group else ref
        out[units] = {
            "pool_vs_reported": max(abs(rows[s]["pool"]["twonn"] - ref[f"c{units}_s{s}"]["twonn"]) for s in SEEDS),
            "t_pool": [rows[s]["pool"]["twonn"] for s in SEEDS],
            "t_ho": [rows[s]["held"]["twonn"] for s in SEEDS],
            "t_tr": [rows[s]["train_sub"]["twonn"] for s in SEEDS],
            "d_m": statistics.median(rows[s]["train_sub"]["twonn"] - rows[s]["held"]["twonn"] for s in SEEDS),
            "d_nu": statistics.median(rows[s]["held"]["noise_ratio"] - rows[s]["train_sub"]["noise_ratio"]
                                      for s in SEEDS),
        }
    return out


def fmt(x, spec=".2f"):
    return "-" if x is None else format(x, spec)


def summary_text(report):
    lines = ["Stage 242: ADNI's TwoNN width on training against held-out subjects (rules in causal/stage242/NOTES.md, "
             "correction 1)", ""]
    if report["gate_g"]:
        return "\n".join(lines + ["GATE G FAILS (stage 150's pooled numbers not reproduced); no rule is read:"]
                         + [f"  {p}" for p in report["gate_g"]]) + "\n"
    lines.append("gate G passes: every 2 mm code's pooled TwoNN and noise ratio equal stage 150's")
    if report["gate_c"]:
        return "\n".join(lines + ["GATE C FAILS (stage 150's calibration not reproduced); no rule is read:"]
                         + [f"  {p}" for p in report["gate_c"]]) + "\n"
    lines.append("gate C passes: stage 150's pooled calibration reproduced within .01 (W_pool)")
    table, r = report["per_width"], report["rules"]
    lines += ["", "width | T_tr - T_ho (median) | held-out noise (input) | gate R | W_ho by seed (42 / 1 / 2) | W_pool "
              "by seed | W_ho - W_pool (median) | noise held - training (median)"]
    for units in WIDTHS:
        t = table[str(units)] if str(units) in table else table[units]
        lines.append(
            f"{units:>5d} | {t['d_m']:+.2f} | {t['held_noise']:.3f} | {'passes' if t['gate_r'] else 'fails'}"
            f"{'' if t['curves_readable'] else ' (curves)'} | " + " / ".join(fmt(t["w_ho"][s]) for s in SEEDS)
            + " | " + " / ".join(fmt(t["w_pool"][s]) for s in SEEDS) + f" | {fmt(t['d_h'], '+.2f')} | {t['d_nu']:+.3f}"
        )
    lines += [
        "",
        f"VERDICT M: {r['rule_m']} (S_M {r['s_m']:+.3f}; cuts {CUTS_M[0]:+.3f} / {CUTS_M[1]:+.3f})",
        f"VERDICT H: {r['rule_h']} (S_H {fmt(r['s_h'], '+.3f')} over {r['readable_wide'] or 'no'} units; cuts "
        f"{CUTS_H[0]:+.3f} / {CUTS_H[1]:+.3f})",
        f"what follows: {FOLLOWS[r['rule_h']]}",
    ]
    if r["range"]:
        lines.append(f"W_ho to W_pool (medians over the readable wide widths): {r['range'][0]:.2f} to {r['range'][1]:.2f}")
    lines.append(f"described: noise ratio held-out minus training, median over widths {r['s_nu']:+.4f}")
    lines += ["", "per code | T_pool | T_ho | T_tr (sd) | T_all-training | noise pool / held / training subsets | "
              "Levina-Bickel pool / held / training subsets | held-out half / quarter"]
    for units in WIDTHS:
        for seed in SEEDS:
            c = report["codes"][label(units, seed)]
            lines.append(
                f"{label(units, seed)} | {c['pool']['twonn']:.2f} | {c['held']['twonn']:.2f} | "
                f"{c['train_sub']['twonn']:.2f} ({c['train_sub']['twonn_sd']:.2f}) | {c['train_all']['twonn']:.2f} | "
                f"{c['pool']['noise_ratio']:.3f} / {c['held']['noise_ratio']:.3f} / {c['train_sub']['noise_ratio']:.3f}"
                f" | {c['pool']['levina_bickel']:.2f} / {c['held']['levina_bickel']:.2f} / "
                f"{c['train_sub']['levina_bickel']:.2f} | {c['held']['twonn_0.5']:.2f} / {c['held']['twonn_0.25']:.2f}"
            )
    if report["described_3mm"]:
        lines += ["", "3 mm codes (described; raw readings only) | pooled TwoNN vs reported (max abs) | T_pool | T_ho | "
                  "T_tr | T_tr - T_ho | noise held - training"]
        for units, d in sorted(report["described_3mm"].items(), key=lambda kv: int(kv[0])):
            lines.append(
                f"3mm c{units} | {d['pool_vs_reported']:.1e} | " + " / ".join(f"{x:.2f}" for x in d["t_pool"]) + " | "
                + " / ".join(f"{x:.2f}" for x in d["t_ho"]) + " | " + " / ".join(f"{x:.2f}" for x in d["t_tr"])
                + f" | {d['d_m']:+.2f} | {d['d_nu']:+.3f}"
            )
    return "\n".join(lines) + "\n"


def read(score_path, out=None, summary=None, draws=10, jobs=5, calibrations=None):
    codes = json.loads(Path(score_path).read_text())["codes"]
    report = {"codes": codes, "gate_g": gate_g(codes), "gate_c": [], "described_3mm": described_3mm(codes)}
    if not report["gate_g"]:
        cal = calibrations if calibrations is not None else calibrate(codes, draws, jobs)
        report["calibrations"] = cal
        report["gate_c"] = gate_c(cal["pool"])
        if not report["gate_c"]:
            report["per_width"] = per_width(codes, cal)
            report["rules"] = rules(report["per_width"])
    text = summary_text(report)
    print(text)
    if out:
        Path(out).write_text(json.dumps(report, indent=1, default=str) + "\n")
    if summary:
        Path(summary).write_text(text)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("score")
    parser.add_argument("--out")
    parser.add_argument("--summary")
    parser.add_argument("--draws", type=int, default=10)
    parser.add_argument("--jobs", type=int, default=5)
    a = parser.parse_args()
    read(a.score, a.out, a.summary, a.draws, a.jobs)


if __name__ == "__main__":
    main()
