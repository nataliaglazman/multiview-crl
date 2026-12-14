"""Stage 131's reading (rules in HANDOFF section 6, written 4 Dec about 17:29, before any result): the replica check
against stage 105, then rules T and K on held-out same-visit kernel R2, 2 mm codes against the same seeds at 3 mm.

    python summary.py SCORE_JSON STAGE105_SCORE_JSON [TRAINING_LOG ...]

Δ is the median over seeds at 2 mm minus the median at 3 mm; "apart" means every 2 mm seed lies on the same side of
every 3 mm seed.
"""

import json
import re
import statistics
import sys
from pathlib import Path

VIEWS = ("T1", "FLAIR")
FINE = ("thickness", "hippocampus")
REST = ("icv", "brain", "ventricle", "wmh", "asymmetry")
ORDER = ("icv", "brain", "ventricle", "hippocampus", "thickness", "wmh", "asymmetry")
SEEDS = (42, 1, 2)
P3 = "adni_codebatch_predict1_c20_20k_s{}"
P2 = "2mm_s{}"
REPLICA = 0.005


def seeds_of(report):
    reps = report["representations"]
    return [s for s in SEEDS if P2.format(s) in reps and P3.format(s) in reps]


def values(report, label, view, target, readout="kernel", subset="same_visit"):
    return report["r2"][subset][label][view][readout][target]["r2"]


def cell(report, target, view, seeds, readout="kernel", subset="same_visit"):
    two = [values(report, P2.format(s), view, target, readout, subset) for s in seeds]
    three = [values(report, P3.format(s), view, target, readout, subset) for s in seeds]
    return {"2mm": two, "3mm": three, "delta": statistics.median(two) - statistics.median(three),
            "above": min(two) > max(three), "below": max(two) < min(three)}


def replica(report, reference, seeds):
    """The largest |R2 difference| between this run's 3 mm codes and stage 105's, per readout, same-visit cells."""
    worst = {}
    for readout in ("kernel", "linear"):
        diffs = []
        for s in seeds:
            label = P3.format(s)
            for view in VIEWS:
                ours = report["r2"]["same_visit"][label][view][readout]
                theirs = reference["r2"]["same_visit"][label][view][readout]
                diffs += [abs(ours[t]["r2"] - theirs[t]["r2"]) for t in ours]
        worst[readout] = max(diffs)
    return worst


def rule_t(cells):
    """cells: target -> view -> cell, for thickness and the hippocampus."""
    gains = [t for t in FINE if all(cells[t][v]["delta"] >= 0.05 and cells[t][v]["above"] for v in VIEWS)]
    if gains:
        return f"gain ({', '.join(gains)}): training at 2 mm reads the fine anatomy better"
    losses = [t for t in FINE if all(cells[t][v]["delta"] <= -0.05 and cells[t][v]["below"] for v in VIEWS)]
    if losses:
        return f"loss ({', '.join(losses)}): training at 2 mm reads the fine anatomy worse"
    if all(abs(cells[t][v]["delta"]) < 0.03 for t in FINE for v in VIEWS):
        return "no gain: training at 2 mm reads thickness and the hippocampus as 3 mm does"
    return "unresolved"


def rule_k(cells):
    """cells: target -> view -> cell, for the other five targets."""
    losses = [t for t in REST if all(cells[t][v]["delta"] <= -0.10 and cells[t][v]["below"] for v in VIEWS)]
    if losses:
        return f"loses ({', '.join(losses)})"
    if all(cells[t][v]["delta"] > -0.05 for t in REST for v in VIEWS):
        return "keeps: no other anchor drops by .05 or more"
    return "unresolved"


def training(paths):
    """Per log: the last recalibrated cross-view top-1 (and @32) and the mean seconds per step."""
    out = {}
    for path in paths:
        text = Path(path).read_text(errors="replace")
        seed = re.search(r"_s(\d+)\.log$", str(path))
        top = re.findall(r"^step\s+(\d+) readouts:.*recalibrated top-1 ([\d.]+) @32 ([\d.]+)", text, re.M)
        speed = [float(x) for x in re.findall(r"([\d.]+)s/step", text)]
        out[seed.group(1) if seed else Path(path).name] = {
            "step": int(top[-1][0]) if top else None,
            "top1": float(top[-1][1]) if top else None,
            "top1_32": float(top[-1][2]) if top else None,
            "s_per_step": speed[-1] if speed else None,  # warm.py prints the running mean since the start
            "done": bool(re.search(r"^(TEST|DONE)", text, re.M)),
        }
    return out


def fmt(c):
    two = " ".join(f"{x:+.2f}" for x in c["2mm"])
    three = " ".join(f"{x:+.2f}" for x in c["3mm"])
    mark = " apart↑" if c["above"] else " apart↓" if c["below"] else ""
    return f"Δ {c['delta']:+.3f}{mark} (2 mm {two}; 3 mm {three})"


def read(score_path, reference_path, logs=()):
    report = json.loads(Path(score_path).read_text())
    reference = json.loads(Path(reference_path).read_text())
    seeds = seeds_of(report)
    lines = ["== Stage 131: the recipe trained at 2 mm against the same seeds at 3 mm (20 units, 20,000 steps)",
             "   held-out same-visit subjects; kernel R²; Δ = median(2 mm) − median(3 mm); seeds 42, 1, 2 in order",
             f"   seeds scored: {', '.join(map(str, seeds))}"]
    result = {"seeds": seeds}
    if len(seeds) < 2:
        lines.append("fewer than 2 seeds scored: nothing is read")
        result["T"] = result["K"] = "not read"
        return result, "\n".join(lines)
    worst = replica(report, reference, seeds)
    result["replica"] = worst
    lines.append(f"\n-- Replica: the 3 mm codes against stage 105, largest |ΔR²|: kernel {worst['kernel']:.4f}, "
                 f"linear {worst['linear']:.4f} (limit {REPLICA} on kernel)")
    if worst["kernel"] > REPLICA:
        lines.append("the 3 mm codes do not reproduce stage 105: nothing is read")
        result["T"] = result["K"] = "not read"
        return result, "\n".join(lines)
    cells = {t: {v: cell(report, t, v, seeds) for v in VIEWS} for t in ORDER}
    result["T"], result["K"] = rule_t(cells), rule_k(cells)
    lines.append("\n-- Rule T, the fine anatomy (adjusted for icv), T1 | FLAIR")
    lines += [f"  {t:<12} {fmt(cells[t]['T1'])} | {fmt(cells[t]['FLAIR'])}" for t in FINE]
    lines.append(f"rule T: {result['T']}")
    lines.append("\n-- Rule K, the other anchors (adjusted for icv), T1 | FLAIR")
    lines += [f"  {t:<12} {fmt(cells[t]['T1'])} | {fmt(cells[t]['FLAIR'])}" for t in REST]
    lines.append(f"rule K: {result['K']}")
    for title, readout, subset, targets in (
        ("linear, same-visit", "linear", "same_visit", ORDER),
        ("kernel, raw anchors, same-visit", "kernel", "same_visit", tuple(f"raw:{t}" for t in ORDER if t != "icv")),
        ("kernel, all subjects", "kernel", "all", ORDER),
    ):
        lines.append(f"\n-- Described: {title}, T1 | FLAIR")
        for t in targets:
            try:
                row = [fmt(cell(report, t, v, seeds, readout, subset)) for v in VIEWS]
            except KeyError:
                continue
            lines.append(f"  {t:<16} {row[0]} | {row[1]}")
    if logs:
        lines.append("\n-- Described: training at 2 mm (recalibrated cross-view top-1 among the validation subjects)")
        for seed, t in training(logs).items():
            top = "no readout" if t["top1"] is None else f"step {t['step']}: top-1 {t['top1']:.3f}, @32 {t['top1_32']:.3f}"
            speed = "" if t["s_per_step"] is None else f"; {t['s_per_step']:.2f} s/step"
            lines.append(f"  seed {seed}: {'done' if t['done'] else 'NOT done'}; {top}{speed}")
    return result, "\n".join(lines)


if __name__ == "__main__":
    print(read(sys.argv[1], sys.argv[2], sys.argv[3:])[1])
