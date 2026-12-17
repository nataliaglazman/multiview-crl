"""Stage 250's reading (rule R in NOTES.md, written before the runs): the matched-width recipe on 20,000 training
subjects (n20k) beside stage 76 B's codes at the same seeds on 2,000 (n2k).

    python causal/stage250/summary.py causal/stage250

Reads a.json (the non-linear reading, which decides), detect.json (the linear reading), each run's report.json and each
code's export in causal/pool/.
"""

import json
import sys
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parents[2]
SEEDS = range(6, 16)
VIEWS = ("T1", "FLAIR")
# the reference's stored verdicts (stages 76 B and 110): they must come out the same in this call
COMPLETE = {6, 10, 11, 12, 13, 15}
HOLDS = {6, 10, 11, 12, 13}
DRAFT = {
    "changes": "draft B: C4 is reworded",
    "unresolved": "draft C: C4 is limited to 2,000 subjects",
    "stands": "draft A: C4 stands, with this control added",
}


def rule_r(n):
    if n >= 9:
        return "changes"
    return "stands" if n <= 7 else "unresolved"


def top1(code, rows=1000):
    """How often a subject's other view is the nearest among the first ``rows`` subjects, by cosine, each view
    standardized over them; the mean of T1 to FLAIR and FLAIR to T1 (warm.cross_view_top1)."""
    z = [np.asarray(v[:rows], dtype=np.float64) for v in code]
    z = [(v - v.mean(0)) / (v.std(0) + 1e-8) for v in z]
    z = [v / np.linalg.norm(v, axis=1, keepdims=True) for v in z]
    similar = z[0] @ z[1].T
    own = np.arange(len(similar))
    return float(((similar.argmax(1) == own).mean() + (similar.argmax(0) == own).mean()) / 2)


def described(run, runs, pool):
    """Last-eval loss, cross-view agreement and neighbourhood spread, and top-1 on training and test subjects."""
    out = {}
    report = Path(runs) / run / "report.json"
    if report.exists():
        last = json.loads(report.read_text())["history"][-1]
        out = {"loss": last["loss"]["global"], "r": last["test"].get("cross_view_code_r"), "spread": last.get("spread")}
    export = Path(pool) / f"{run}.npz"
    if export.exists():
        d = np.load(export)
        out["train"], out["test"] = top1(d["code_train"]), top1(d["code_test"])
    return out


def mean(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else float("nan")


def read(folder, runs=D / "runs", pool=D / "causal" / "pool"):
    """(result, text). ``result`` is None when the rule cannot be read."""
    folder = Path(folder)
    kernel = json.loads((folder / "a.json").read_text())
    linear = json.loads((folder / "detect.json").read_text())["rows"]
    lines = [
        "== Stage 250: the recipe at 8 units on 20,000 training subjects (n20k) and on 2,000 (n2k, stage 76 B)",
        "   complete: kernel readout, last own-part direction and ventricle-burden worst direction >= .40 in both views",
        "   holds: the same two with a linear readout. Values T1 / FLAIR",
    ]
    missing = [f"{arm}_s{s}" for arm in ("n20k", "n2k") for s in SEEDS if f"{arm}_s{s}" not in kernel or f"{arm}_s{s}" not in linear]
    if missing:
        return None, "\n".join([*lines, f"NOT READ: rule R needs all ten seeds of both arms; missing {', '.join(missing)}"]) + "\n"
    complete = {arm: {s for s in SEEDS if kernel[f"{arm}_s{s}"]["holds_kernel"]} for arm in ("n20k", "n2k")}
    holds = {arm: {s for s in SEEDS if linear[f"{arm}_s{s}"]["holds"]} for arm in ("n20k", "n2k")}
    more = {arm: {s: described(linear[f"{arm}_s{s}"]["run"], runs, pool) for s in SEEDS} for arm in ("n20k", "n2k")}
    for s in SEEDS:
        cells = []
        for arm in ("n20k", "n2k"):
            k, l, m = kernel[f"{arm}_s{s}"], linear[f"{arm}_s{s}"], more[arm][s]
            text = f"{arm:4s} {'complete' if s in complete[arm] else '   -    '} {'holds' if s in holds[arm] else '  -  '}"
            text += " kernel last " + "/".join(f"{k[v]['kernel'][0]:.2f}" for v in VIEWS)
            text += " linear last " + "/".join(f"{x:+.2f}" for x in l["last"])
            if "train" in m:
                text += f" top-1 train {m['train']:.2f} test {m['test']:.2f}"
            if "loss" in m:
                text += f" loss {m['loss']:.3f}" + (f" r {m['r']:.3f}" if m["r"] is not None else "")
            cells.append(text)
        lines.append(f"  s{s:<3d}" + " | ".join(cells))
    if complete["n2k"] != COMPLETE or holds["n2k"] != HOLDS:
        lines.append(
            f"\nNOT READ: the reference reads differently here (complete {sorted(complete['n2k'])}, holds "
            f"{sorted(holds['n2k'])}) from its stored verdicts (complete {sorted(COMPLETE)}, holds {sorted(HOLDS)})"
        )
        return None, "\n".join(lines) + "\n"
    k_new, l_new = len(complete["n20k"]), len(holds["n20k"])
    verdict, linear_verdict = rule_r(k_new), rule_r(l_new)
    lines += [
        f"\ncomplete (decides): {k_new} of 10 on 20,000 subjects, {len(COMPLETE)} of 10 on 2,000",
        f"holds (described):  {l_new} of 10 on 20,000 subjects, {len(HOLDS)} of 10 on 2,000",
        f"RULE R: {verdict}. {DRAFT[verdict]}",
        f"the same cut on the linear reading: {linear_verdict}",
    ]
    if verdict != "changes" and linear_verdict == "changes":
        lines.append("the linear count passes the cut and the non-linear one does not: check the readouts before any wording")
    elif verdict != linear_verdict:
        lines.append("the two readings disagree: the non-linear one decides; give both counts")
    for name, sets in (("complete", complete), ("holds", holds)):
        up, down = sorted(sets["n20k"] - sets["n2k"]), sorted(sets["n2k"] - sets["n20k"])
        lines.append(f"paired, {name}: gained {['s%d' % s for s in up]}, lost {['s%d' % s for s in down]}".replace("'", ""))
    gaps = {arm: mean([m["train"] - m["test"] if "train" in m else None for m in more[arm].values()]) for arm in more}
    lines.append(
        f"\ndid the arm do its job? top-1, training minus test subjects: {gaps['n20k']:+.3f} on 20,000, "
        f"{gaps['n2k']:+.3f} on 2,000"
    )
    for label, key in (("last loss", "loss"), ("cross-view agreement r", "r")):
        values = {arm: mean([m.get(key) for m in more[arm].values()]) for arm in more}
        lines.append(f"{label}: {values['n20k']:.3f} on 20,000, {values['n2k']:.3f} on 2,000")
    blocks = [m["spread"] for m in more["n2k"].values() if m.get("spread")]
    for block in blocks[0] if blocks else ():
        values = {arm: mean([(m.get("spread") or {}).get(block) for m in more[arm].values()]) for arm in more}
        lines.append(f"neighbourhood spread, {block}: {values['n20k']:.3f} on 20,000, {values['n2k']:.3f} on 2,000")
    result = {"complete": k_new, "holds": l_new, "verdict": verdict, "linear_verdict": linear_verdict, "gaps": gaps}
    return result, "\n".join(lines) + "\n"


def main(folder):
    print(read(folder)[1], end="")


if __name__ == "__main__":
    main(sys.argv[1])
