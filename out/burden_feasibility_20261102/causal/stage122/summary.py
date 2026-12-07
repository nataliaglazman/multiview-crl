"""Stage 122's reading (rules in HANDOFF section 6, written 4 Dec about 11:30, before any result): rules A (task G) and
B (the single structures) on score.json's held-out subjects with the rbf learner, then, described, every adjustment
set's share of confounding removed, and whether stage 112b's sets reproduce its shares.

The share removed is 1 - bias / bias of W alone (stage 112b's). Calibration as 112b: a task where the anchors remove
less than .80 is reported and left out of the rules.

    python summary.py SCORE_JSON [--reference causal/stage112/b_score.json]
"""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parent / "stage112" / "b_score.json"  # stage 112b's score.json (aggregates)
STRUCTURES = ("brain", "ventricle", "hippocampus", "thickness", "wmh")
TASKS = ("G",) + tuple(f"O:{s}" for s in STRUCTURES)
VIEWS = ("T1", "FLAIR")
ORACLE, GAIN = 0.80, 0.10
CHART, AUTOENCODER = "20/chart", "ae64/code"
ROWS = (("W", "W alone"), ("anchors", "the anchors (oracle)"), ("20/code", "20-unit code"),
        ("20/twin", "its untrained twin"), ("20/chart", "its 14-unit chart"), ("16/code", "16-unit code"),
        ("16/chart", "its 11-unit chart"), ("ae64/code", "64³ autoencoder"), ("ae64/twin", "untrained"),
        ("ae16/code", "16³ autoencoder"), ("ae16/twin", "untrained"), ("image", "image PCA (64)"))


def rule_a(d):
    if all(x >= GAIN for x in d):
        return "the chart is the better adjustment set for general anatomy"
    if all(x <= 0 for x in d):
        return "no advantage: the reconstruction code adjusts as well or better"
    return "unresolved"


def rule_b(passes, cells):
    if not cells:
        return "unreadable: no single-structure task is calibrated"
    if passes >= 0.75 * cells:
        return "works: the chart is the better adjustment set for single structures"
    if passes <= 0.50 * cells:
        return "fails"
    return "unresolved"


def share(cells, key):
    cell = cells.get(key)
    return None if cell is None else cell["removed"]


def fmt(x):
    return "  –  " if x is None else f"{x:+.2f}"


def read(path, reference=REFERENCE):
    report = json.loads(Path(path).read_text())
    eff = report["effects"]["heldout"]["rbf"]
    calibrated = [t for t in TASKS if t in eff and (share(eff[t], "anchors") or 0) >= ORACLE]
    subjects = report["subjects"]
    lines = ["== Stage 122: the method's 14-unit chart against a 14-unit reconstruction code as an adjustment set",
             f"   stage 112b's benchmark; held-out subjects ({subjects['heldout']}), rbf learner; share of confounding "
             "removed (1 = all of it); T1 / FLAIR",
             f"   calibrated tasks (the anchors remove at least {ORACLE:.2f}): {', '.join(calibrated) or 'none'}"]
    result = {"calibrated": calibrated}

    lines.append("\n-- Rule A, general anatomy (task G): d = chart − 64³ autoencoder")
    if "G" in calibrated:
        chart = [share(eff["G"], f"{CHART}/{v}") for v in VIEWS]
        auto = [share(eff["G"], f"{AUTOENCODER}/{v}") for v in VIEWS]
        d = [c - a for c, a in zip(chart, auto)]
        lines.append(f"  chart {' / '.join(map(fmt, chart))}; 64³ autoencoder {' / '.join(map(fmt, auto))}; "
                     f"d = {' / '.join(map(fmt, d))}")
        result["A"] = rule_a(d)
        result["d_G"] = d
    else:
        result["A"] = "unreadable: task G is not calibrated"
    lines.append(f"rule A: {result['A']}")

    lines.append("\n-- Rule B, single structures (calibrated O tasks): cells where d ≥ .10")
    cells = []
    for task in calibrated:
        if task == "G":
            continue
        for v in VIEWS:
            d = share(eff[task], f"{CHART}/{v}") - share(eff[task], f"{AUTOENCODER}/{v}")
            cells.append((task[2:], v, d))
            lines.append(f"  {task[2:]:12s}{v:6s} chart {fmt(share(eff[task], f'{CHART}/{v}'))}, autoencoder "
                         f"{fmt(share(eff[task], f'{AUTOENCODER}/{v}'))}: d {fmt(d)}")
    passes = sum(d >= GAIN for *_, d in cells)
    result["B"] = rule_b(passes, len(cells))
    lines.append(f"rule B: {passes} of {len(cells)} cells; {result['B']}")

    for subset, learner in (("heldout", "rbf"), ("heldout", "linear"), ("all", "rbf")):
        effects = report["effects"].get(subset, {}).get(learner)
        if not effects:
            continue
        lines.append(f"\n-- Described: {subset} subjects, {learner} learner")
        lines.append("  " + f"{'':22s}" + "".join(f"{t:>16s}" for t in TASKS))
        for key, name in ROWS:
            values = []
            for task in TASKS:
                cells_t = effects.get(task, {})
                if key in ("W", "anchors"):
                    values.append(fmt(share(cells_t, key)))
                else:
                    values.append(" / ".join(fmt(share(cells_t, f"{key}/{v}")) for v in VIEWS))
            lines.append("  " + f"{name:22s}" + "".join(f"{x:>16s}" for x in values))

    if reference and Path(reference).exists():
        old = json.loads(Path(reference).read_text())["effects"]
        diffs = [abs(cell["removed"] - old[s][lrn][t][k]["removed"])
                 for s, by_learner in report["effects"].items() for lrn, by_task in by_learner.items()
                 for t, by_key in by_task.items() for k, cell in by_key.items()
                 if k in old.get(s, {}).get(lrn, {}).get(t, {}) and cell["removed"] is not None
                 and old[s][lrn][t][k]["removed"] is not None]
        worst = max(diffs) if diffs else None
        lines.append(f"\n-- Stage 112b's sets against its own read ({len(diffs)} shares): largest difference "
                     + ("none compared" if worst is None else f"{worst:.4f}")
                     + ("" if worst is None or worst < 1e-6 else " (not an exact replica)"))
        result["replica"] = worst
    return result, "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("score", type=Path)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    args = parser.parse_args()
    print(read(args.score, args.reference)[1], end="")
