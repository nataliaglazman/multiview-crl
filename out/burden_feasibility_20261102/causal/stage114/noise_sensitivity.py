"""Stage 114, described only (post hoc; the 3 Dec code audit's item 3): rule X's calibration at ADNI's measured view
disagreement. numpy only; no ADNI data. Rule X's verdict stays as recorded (levels off, +1.13).

Stage 114's calibration drew its codes with view noise ratios 0, .005 and .025, but ADNI's codes measure .051-.063 at
128 units (stage 113) and .069-.072 at 256 (stage 114). Here the same synthetic codes and protocol (stage 108's codes
and measure, stage 113's inverse, imported unchanged) are drawn in the four (law, sigma) pairs of stage 114's
conditions, at each width's median ADNI noise ratio, at W = 128 and 256, D = 7 ... 32, ten draws each. Three readings:
matched (each width at its own ADNI noise: T_128 at the 128-unit median, T_256 at the 256-unit median), and the rise
with both widths at the one noise level and at the other, to separate the noise's level from its growth with width.

Expectation, written before this ran: view noise raises TwoNN at a fixed true width (stage 114's own curves: .025
against .005 adds about 0.9 at D = 16), so each calibrated width falls at ADNI's noise; and ADNI's noise grows with
the code's width, so the matched 128 -> 256 rise should be at most stage 114's +1.13 and "levels off" should stand.
If the matched rise is above 1.5, the reading depends on the calibration's noise and is reported as such.

    python noise_sensitivity.py run OUT.json [--draws 10]
    python noise_sensitivity.py read OUT.json [--summary TXT]
"""

import argparse
import json
import statistics
from pathlib import Path

import numpy as np

import calibration_256 as C  # stage 114's, unchanged; brings stage 113's calibration as C.V and stage 108's as C.V.T

V, T = C.V, C.V.T
HERE = Path(__file__).resolve().parent
TWONN = {128: HERE.parents[0] / "stage113" / "twonn_c128.json", 256: HERE / "twonn_c256.json"}
WIDTHS = (128, 256)
PAIRS = (("uniform", 0.75), ("uniform", 1.5), ("gaussian", 0.75), ("gaussian", 1.5))  # stage 114's (law, sigma)
LEVELS, GROWS = C.LEVELS, C.GROWS


def adni():
    """units -> (seed -> (TwoNN, noise ratio)), from stages 113 and 114's adni_twonn.py score files."""
    out = {}
    for units, path in TWONN.items():
        for key, v in json.loads(path.read_text()).items():
            out.setdefault(units, {})[key.rsplit("_s", 1)[1]] = (v["twonn"], v["noise_ratio"])
    return out


def noise_levels(readings):
    return {units: round(statistics.median(n for _, n in seeds.values()), 4) for units, seeds in readings.items()}


def key(law, sigma, noise, units):
    return f"{law} sigma {sigma} noise {noise} W {units}"


def run(out, draws=10):
    path = Path(out)
    noise = noise_levels(adni())
    report = json.loads(path.read_text()) if path.exists() else {"noise": noise, "dims": list(V.DIMS), "main": {}}
    if report["noise"] != {str(k): v for k, v in noise.items()} and report["noise"] != noise:
        raise SystemExit(f"{path} was drawn at other noise levels: {report['noise']}")
    for pi, (law, sigma) in enumerate(PAIRS):
        for ni, units_noise in enumerate(WIDTHS):
            for units in WIDTHS:
                k = key(law, sigma, noise[units_noise], units)
                if k in report["main"]:
                    continue
                report["main"][k] = {
                    str(d): [
                        T.measure(
                            T.codes(T.N, [T.SD] * d, units, law, sigma, noise[units_noise],
                                    np.random.default_rng([1143, pi, ni, units, d, i])),
                            T.N_FIT,
                            subsets=False,
                        )
                        for i in range(draws)
                    ]
                    for d in V.DIMS
                }
                path.write_text(json.dumps(report, indent=1) + "\n")
                rows = report["main"][k]
                print(f"{k}: TwoNN " + " / ".join(f"{T.mean_of(rows[str(d)]):.2f}" for d in V.DIMS)
                      + f"; measured noise {np.mean([r['noise_ratio'] for d in V.DIMS for r in rows[str(d)]]):.4f}",
                      flush=True)


def curves(report, noise):
    """(law, sigma) -> W -> mean TwoNN at each D, all drawn at one noise level."""
    return {(law, sigma): {units: [T.mean_of(report["main"][key(law, sigma, noise, units)][str(d)]) for d in V.DIMS]
                           for units in WIDTHS} for law, sigma in PAIRS}


def shown(x):
    return "none" if x is None else f"{x:.2f}"


def verdict(rise):
    return "levels off" if abs(rise) <= LEVELS else "keeps growing" if rise >= GROWS else "unresolved"


def read(path, summary=None):
    report = json.loads(Path(path).read_text())
    readings = adni()
    noise = noise_levels(readings)
    medians = {u: statistics.median(t for t, _ in seeds.values()) for u, seeds in readings.items()}
    cv = {units: curves(report, noise[units]) for units in WIDTHS}  # keyed by the width whose noise is used
    lines = [f"== Stage 114, described (code audit item 3): rule X's calibration at ADNI's measured view noise "
             f"(post hoc; rule X's verdict stays as recorded, levels off at +1.13)",
             "ADNI's noise ratio by seed: " + "; ".join(
                 f"{u} units " + ", ".join(f"s{s} {n:.4f}" for s, (_, n) in readings[u].items()) for u in WIDTHS),
             f"noise levels drawn (each width's median): {noise[128]} (128 units), {noise[256]} (256 units); stage "
             f"114's conditions: 0, .005, .025",
             f"ADNI median TwoNN: {medians[128]:.2f} (128 units), {medians[256]:.2f} (256 units)",
             f"mean TwoNN at D = {' / '.join(map(str, V.DIMS))}:"]
    for n_units in WIDTHS:
        for c, per in cv[n_units].items():
            for units in WIDTHS:
                lines.append(f"  {key(*c, noise[n_units], units):42s} " + " / ".join(f"{x:.2f}" for x in per[units]))
    t = {(n, u): V.calibrated(cv[n], u, medians[u]) for n in WIDTHS for u in WIDTHS}
    lines.append("\ncalibrated width T (median over the four pairs; each pair's value in brackets):")
    for n in WIDTHS:
        for u in WIDTHS:
            value, per = t[(n, u)]
            lines.append(f"  {u} units at noise {noise[n]}: T = {shown(value)} "
                         f"({', '.join('-' if v is None else f'{v:.1f}' for v in per)})")
    rows = [("matched (each width at its own noise)", t[(128, 128)][0], t[(256, 256)][0]),
            (f"both at {noise[128]}", t[(128, 128)][0], t[(128, 256)][0]),
            (f"both at {noise[256]}", t[(256, 128)][0], t[(256, 256)][0])]
    lines.append("\nrise 128 -> 256 units (stage 114 recorded 15.65 -> 16.78, +1.13; levels off within 1.5):")
    for name, a, b in rows:
        rise = None if a is None or b is None else b - a
        lines.append(f"  {name}: {shown(a)} -> {shown(b)}, {'none' if rise is None else f'{rise:+.2f}'}"
                     + ("" if rise is None else f" ({verdict(rise)} by rule X's thresholds)"))
    lines.append("by seed, matched noise (T at 128 / 256 units; rise):")
    for s in C.SEEDS:
        a = V.calibrated(cv[128], 128, readings[128][s][0])[0]
        b = V.calibrated(cv[256], 256, readings[256][s][0])[0]
        lines.append(f"  seed {s}: {shown(a)} / {shown(b)}; "
                     + ("-" if a is None or b is None else f"{b - a:+.2f}"))
    text = "\n".join(lines)
    print(text)
    if summary:
        Path(summary).write_text(text + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("out", type=Path)
    r.add_argument("--draws", type=int, default=10)
    s = sub.add_parser("read")
    s.add_argument("report", type=Path)
    s.add_argument("--summary", type=Path)
    a = p.parse_args()
    if a.cmd == "run":
        run(a.out, a.draws)
    else:
        read(a.report, a.summary)


if __name__ == "__main__":
    main()
