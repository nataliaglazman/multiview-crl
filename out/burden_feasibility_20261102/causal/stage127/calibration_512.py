"""Stage 127, part C (rules in HANDOFF section 6, written 4 Dec about 15:20, before this code ran and before the run
was submitted): TwoNN's calibration at 512 units, and rule Y's read. numpy only; no ADNI data.

Stage 114's calibration.json is copied unchanged, so W = 32, 64, 96, 128 and 256 keep their draws and values. W = 512
is drawn with stage 108's codes and protocol (through stage 113's calibration.py, imported unchanged), in the same seven
bank-like (law, sigma, noise) conditions, at D = 7 ... 32, ten draws each. ADNI's median TwoNN at a width W maps, per
condition, to the D where that condition's mean curve at W reaches it; T_W is the median over the conditions. Rule X
reads T_512 against T_256, with rule X's thresholds.

    python calibration_512.py run OUT.json [--draws 10]
    python calibration_512.py read OUT.json --twonn C64.json C96.json C128.json C256.json C512.json [--summary TXT]
"""

import argparse
import json
import shutil
import statistics
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "stage113"))
import calibration as V  # noqa: E402  (stage 113's, unchanged; it brings stage 108's twonn_calibration as V.T)

WIDE, BASE = 512, 256
WIDTHS = (32, 64, 96, 128, 256, WIDE)
DRAWS = 10
STAGE114 = HERE.parents[0] / "stage114" / "calibration.json"
LEVELS, GROWS, SEES = 1.5, 3.0, 1.5  # rule Y: rule X's thresholds
RAW_LEVELS, RAW_GROWS = 1.2, 3.0  # described: stage 109's thresholds on the raw medians
SEEDS = ("42", "1", "2")


def run(out, draws=DRAWS):
    path = Path(out)
    if not path.exists():
        shutil.copyfile(STAGE114, path)
    report = json.loads(path.read_text())
    conds = [tuple(c) for c in report["conditions"]]
    if conds != V.bank_like() or report["dims"] != list(V.DIMS):
        raise SystemExit(f"{path} does not hold stages 113's and 114's conditions and dims")
    for ci, c in enumerate(conds):
        k = V.label(c, WIDE)
        if k in report["main"]:
            continue
        rows = {}
        for d in V.DIMS:
            rows[str(d)] = [
                V.T.measure(V.T.codes(V.T.N, [V.T.SD] * d, WIDE, c[0], c[1], c[2],
                                      np.random.default_rng([127, ci, d, i])), V.T.N_FIT, subsets=False)
                for i in range(draws)
            ]
        report["main"][k] = rows
        path.write_text(json.dumps(report, indent=1) + "\n")
        print(f"{k}: TwoNN " + " / ".join(f"{np.mean([r['twonn'] for r in rows[str(d)]]):.2f}" for d in V.DIMS),
              flush=True)


def curves(report):
    """condition -> W -> mean TwoNN over draws at each D, for W = 32 ... 512."""
    out = {}
    for c in report["conditions"]:
        c = tuple(c)
        out[c] = {units: [V.T.mean_of(report["main"][V.label(c, units)][str(d)]) for d in V.DIMS]
                  for units in WIDTHS}
    return out


def by_seed(paths):
    """units -> seed -> TwoNN, from stage 109's adni_twonn.py score layout (keys like c256_s42)."""
    out = {}
    for p in paths:
        for key, v in json.loads(Path(p).read_text()).items():
            out.setdefault(int(v["units"]), {})[key.rsplit("_s", 1)[1]] = v["twonn"]
    return out


def rule_y(t_base, t_wide, readable, codes):
    if not readable:
        return f"described only: TwoNN does not see growth at {WIDE} units"
    if codes < 2 or t_base is None or t_wide is None:
        return "incomplete"
    rise = t_wide - t_base
    if abs(rise) <= LEVELS:
        return "levels off"
    if rise >= GROWS:
        return "keeps growing"
    return "unresolved"


def shown(x):
    return "none" if x is None else f"{x:.2f}"


def read(path, twonn=(), summary=None):
    report = json.loads(Path(path).read_text())
    cv = curves(report)
    dims = V.DIMS
    lines = [f"== Stage 127 part C: TwoNN calibration at {WIDE} units (32-256: stages 113's and 114's, unchanged); {len(cv)} "
             f"bank-like conditions; mean TwoNN at D = {' / '.join(map(str, dims))}"]
    for c, per in cv.items():
        for units in (BASE, WIDE):
            lines.append(f"  {V.label(c, units):38s} " + " / ".join(f"{x:.2f}" for x in per[units]))
    i16, i20 = dims.index(16), dims.index(20)
    sees = [per[WIDE][i20] - per[WIDE][i16] for per in cv.values()]
    readable = all(s >= SEES for s in sees)
    lines.append(f"\nreadable (every condition's W = {WIDE} curve rises by >= {SEES} from D = 16 to 20): "
                 f"{'yes' if readable else 'no'} (rises {min(sees):.2f}-{max(sees):.2f})")
    for a, b in ((64, BASE), (BASE, WIDE), (64, WIDE)):
        effect = [per[b][dims.index(d)] - per[a][dims.index(d)] for per in cv.values() for d in (14, 16, 18)]
        lines.append(f"width alone, {a} -> {b} units, at D = 14-18: {min(effect):+.2f} to {max(effect):+.2f}")
    readings = dict(V.ADNI)
    seeds = by_seed(twonn)
    counts = {}
    for units in sorted(seeds):
        values = list(seeds[units].values())
        readings[units], counts[units] = statistics.median(values), len(values)
        lines.append(f"ADNI {units} units: TwoNN " + ", ".join(f"s{s} {v:.2f}" for s, v in seeds[units].items())
                     + f" (median {readings[units]:.2f})")
    t = {}
    for units in WIDTHS:
        if units in readings:
            t[units], per = V.calibrated(cv, units, readings[units])
            lines.append(f"calibrated width at {units} units (raw median {readings[units]:.2f}): T = {shown(t[units])} "
                         f"(conditions {', '.join('-' if v is None else f'{v:.1f}' for v in per)})")
    verdict = rule_y(t.get(BASE), t.get(WIDE), readable, counts.get(WIDE, 0))
    if verdict in ("levels off", "keeps growing", "unresolved"):
        lines.append(f"\nRULE Y: {verdict} (T_{WIDE} - T_{BASE} = {t[WIDE] - t[BASE]:+.2f}; levels off: within "
                     f"{LEVELS}; keeps growing: at least {GROWS} above)")
    else:
        lines.append(f"\nRULE Y: {verdict}")
    if WIDE in readings and BASE in readings:
        r = readings[WIDE] - readings[BASE]
        raw = "levels off" if abs(r) <= RAW_LEVELS else "keeps growing" if r >= RAW_GROWS else "unresolved"
        lines.append(f"described, raw median against {BASE} units' {readings[BASE]:.2f} (stage 109's thresholds): "
                     f"{raw} ({r:+.2f})")
    lines.append(f"by seed (calibrated width at 64 / {BASE} / {WIDE} units; rises {BASE} -> {WIDE} and 64 -> {WIDE}):")
    for s in SEEDS:
        ts = {u: V.calibrated(cv, u, seeds[u][s])[0] if s in seeds.get(u, {}) else None for u in (64, BASE, WIDE)}
        rises = [f"{ts[WIDE] - ts[a]:+.2f}" if ts[WIDE] is not None and ts[a] is not None else "-" for a in (BASE, 64)]
        lines.append(f"  seed {s}: " + " / ".join(shown(ts[u]) for u in (64, BASE, WIDE)) + f"; {rises[0]}, {rises[1]}")
    lines.append("series of raw medians: " + " / ".join(f"{u}: {readings[u]:.2f}" for u in sorted(readings)))
    lines.append("series of calibrated widths: " + " / ".join(f"{u}: {shown(t[u])}" for u in sorted(t)))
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
    s.add_argument("--summary", type=Path)
    a = p.parse_args()
    if a.cmd == "run":
        run(a.out, a.draws)
    else:
        read(a.report, a.twonn, a.summary)


if __name__ == "__main__":
    main()
