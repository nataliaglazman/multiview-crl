"""Stage 113, part C (rules in HANDOFF section 6, written 2 Dec about 16:35, before this code ran and before the runs
were submitted): TwoNN's calibration at the widths of stage 113's ADNI codes, and rule V's read. numpy only; no ADNI
data.

Stage 108's synthetic codes and protocol, imported unchanged from twonn_calibration.py (codes, measure, inverse; n =
1,412, each view standardized on the first 1,016), in its seven bank-like (law, sigma, noise) conditions, at W = 32,
64, 96 and 128 and true widths D = 7 ... 32, ten draws each. ADNI's median TwoNN at a width W maps, per condition, to
the D where that condition's mean curve at W reaches it; T_W is the median over the conditions.

    python calibration.py run OUT.json [--draws 10]
    python calibration.py read OUT.json [--twonn C96.json C128.json] [--adni 96=M 128=M] [--summary SUMMARY.txt]
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "stage108"))
import twonn_calibration as T  # noqa: E402  (it puts stage107's width_estimators on the path)

WIDTHS = (32, 64, 96, 128)
DIMS = (7, 10, 12, 14, 16, 18, 20, 24, 28, 32)
DRAWS = 10
STAGE108 = HERE.parents[0] / "stage108" / "calibration.json"
ADNI = {16: 8.27, 20: 9.99, 24: 9.83, 32: 11.08, 48: 13.75, 64: 14.65}  # stages 107 and 109: median TwoNN over seeds
LEVELS, GROWS, SEES = 1.5, 3.0, 1.5  # rule V
RAW_LEVELS, RAW_GROWS = 1.2, 3.0  # described: stage 109's thresholds on the raw medians
T.DIMS = DIMS  # stage 108's inverse reads its module's DIMS


def bank_like():
    """Stage 108's bank-like (law, sigma, noise) conditions, from its calibration (both of its widths share them)."""
    main = json.loads(STAGE108.read_text())["main"]
    out = []
    for k in T.bank_like(main):
        law, _, sigma, _, ratio, _, _ = k.split()
        c = (law, float(sigma), float(ratio))
        if c not in out:
            out.append(c)
    return out


def label(c, units):
    return f"{c[0]} sigma {c[1]} noise {c[2]} W {units}"


def run(out, draws=DRAWS):
    path = Path(out)
    report = json.loads(path.read_text()) if path.exists() else {"conditions": [], "main": {}}
    conds = bank_like()
    report["conditions"] = [list(c) for c in conds]
    report["dims"] = list(DIMS)
    for ci, c in enumerate(conds):
        for wi, units in enumerate(WIDTHS):
            k = label(c, units)
            if k in report["main"]:
                continue
            rows = {}
            for d in DIMS:
                rows[str(d)] = [
                    T.measure(T.codes(T.N, [T.SD] * d, units, c[0], c[1], c[2],
                                      np.random.default_rng([113, wi, ci, d, i])), T.N_FIT, subsets=False)
                    for i in range(draws)
                ]
            report["main"][k] = rows
            path.write_text(json.dumps(report, indent=1) + "\n")
            print(f"{k}: TwoNN " + " / ".join(f"{np.mean([r['twonn'] for r in rows[str(d)]]):.2f}" for d in DIMS),
                  flush=True)


def curves(report):
    """condition -> W -> mean TwoNN over draws at each D."""
    out = {}
    for c in report["conditions"]:
        c = tuple(c)
        out[c] = {units: [T.mean_of(report["main"][label(c, units)][str(d)]) for d in DIMS] for units in WIDTHS}
    return out


def calibrated(cv, units, reading):
    """T_W: the median over conditions of the D where each condition's curve at W reaches the reading; inf past the
    largest D, and None if the reading lies below every curve's start."""
    values = []
    for per in cv.values():
        d = T.inverse(per[units], reading)
        if d is None:
            d = float("inf") if reading > per[units][-1] else None
        values.append(d)
    finite = [v for v in values if v is not None]
    return (statistics.median(finite) if len(finite) == len(values) else None), values


def medians(paths):
    """Median TwoNN over each width's codes (stage 109's adni_twonn.py score layout), with the code counts."""
    out = {}
    for p in paths:
        d = json.loads(Path(p).read_text())
        by = {}
        for v in d.values():
            by.setdefault(int(v["units"]), []).append(v["twonn"])
        for units, values in by.items():
            out[units] = (statistics.median(values), len(values), values)
    return out


def rule_v(t, readable):
    if not readable:
        return "described only: TwoNN does not see growth at 128 units"
    if any(t.get(w) is None for w in (64, 96, 128)):
        return "incomplete"
    rise96, rise128 = t[96] - t[64], t[128] - t[64]
    if abs(rise96) <= LEVELS and abs(rise128) <= LEVELS:
        return "levels off"
    if rise128 >= GROWS and rise96 > 0:
        return "keeps growing"
    return "unresolved"


def read(path, twonn=(), adni=(), summary=None):
    report = json.loads(Path(path).read_text())
    cv = curves(report)
    lines = [f"== Stage 113 part C: TwoNN calibration at {', '.join(map(str, WIDTHS))} units; {len(cv)} bank-like "
             f"conditions; mean TwoNN at D = {' / '.join(map(str, DIMS))}"]
    for c, per in cv.items():
        for units in WIDTHS:
            lines.append(f"  {label(c, units):38s} " + " / ".join(f"{x:.2f}" for x in per[units]))
    i16, i20 = DIMS.index(16), DIMS.index(20)
    sees = [per[128][i20] - per[128][i16] for per in cv.values()]
    readable = all(s >= SEES for s in sees)
    lines.append(f"\nreadable (every condition's W = 128 curve rises by >= {SEES} from D = 16 to 20): "
                 f"{'yes' if readable else 'no'} (rises {min(sees):.2f}-{max(sees):.2f})")
    for a, b in ((32, 64), (64, 96), (64, 128)):
        effect = [per[b][DIMS.index(d)] - per[a][DIMS.index(d)] for per in cv.values() for d in (14, 16, 18)]
        lines.append(f"width alone, {a} -> {b} units, at D = 14-18: {min(effect):+.2f} to {max(effect):+.2f}")
    readings = dict(ADNI)
    counts = {}
    for units, (median, n, values) in medians(twonn).items():
        readings[units], counts[units] = median, n
        lines.append(f"ADNI {units} units: TwoNN " + ", ".join(f"{v:.2f}" for v in values) + f" (median {median:.2f})")
    for item in adni:
        units, value = item.split("=")
        readings[int(units)] = float(value)
    t = {}
    for units in sorted(readings):
        if units in WIDTHS:
            t[units], per = calibrated(cv, units, readings[units])
            shown = "none" if t[units] is None else f"{t[units]:.2f}"
            lines.append(f"calibrated width at {units} units (raw median {readings[units]:.2f}): T = {shown} "
                         f"(conditions {', '.join('-' if v is None else f'{v:.1f}' for v in per)})")
    for units in (96, 128):
        if units in counts and counts[units] < 2:
            t[units] = None  # a width counts only with at least 2 of its 3 codes
    verdict = rule_v(t, readable)
    if all(t.get(w) is not None for w in (64, 96, 128)):
        lines.append(f"\nRULE V: {verdict} (T_96 - T_64 = {t[96] - t[64]:+.2f}, T_128 - T_64 = {t[128] - t[64]:+.2f}; "
                     f"levels off: both within {LEVELS}; keeps growing: T_128 at least {GROWS} above and T_96 above)")
    else:
        lines.append(f"\nRULE V: {verdict}")
    if 96 in readings and 128 in readings:
        r96, r128 = readings[96] - readings[64], readings[128] - readings[64]
        raw = ("levels off" if abs(r96) <= RAW_LEVELS and abs(r128) <= RAW_LEVELS else
               "keeps growing" if r128 >= RAW_GROWS and r96 > 0 else "unresolved")
        lines.append(f"described, raw medians against 64 units' {readings[64]:.2f} (stage 109's thresholds): {raw} "
                     f"({r96:+.2f} at 96, {r128:+.2f} at 128)")
    lines.append("series of raw medians: " + " / ".join(f"{u}: {readings[u]:.2f}" for u in sorted(readings)))
    text = "\n".join(lines)
    print(text)
    if summary:
        Path(summary).write_text(text + "\n")
    return verdict


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("out", type=Path)
    r.add_argument("--draws", type=int, default=DRAWS)
    s = sub.add_parser("read")
    s.add_argument("report", type=Path)
    s.add_argument("--twonn", nargs="*", default=[])
    s.add_argument("--adni", nargs="*", default=[])
    s.add_argument("--summary", type=Path)
    a = p.parse_args()
    if a.cmd == "run":
        run(a.out, a.draws)
    else:
        read(a.report, a.twonn, a.adni, a.summary)


if __name__ == "__main__":
    main()
