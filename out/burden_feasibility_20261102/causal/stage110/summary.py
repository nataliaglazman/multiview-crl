"""Stage 110's reading (rules in HANDOFF section 6, written before the runs): rule P on the ten plain-InfoNCE codes,
beside stage 76 B's recipe at the same seeds, from one pool_check.py detect call. Described: seed by seed, each run's
InfoNCE loss and cross-view code correlation at its last eval, and stage 96's non-linear readout when a.json exists.

    python causal/stage110/summary.py causal/stage110
"""

import json
import sys
from pathlib import Path

D = Path(__file__).resolve().parents[2]
SEEDS = range(6, 16)
ARMS = ("plain8", "c8")
KERNEL_HOLDS = 0.40  # the hold rule's threshold, applied to the kernel readout's last value in both views


def rule_p(n):
    if n <= 2:
        return "the recipe is stronger"
    if n >= 5:
        return "the additions do not help at matched width"
    return "unresolved"


def last_eval(run, runs):
    """(InfoNCE loss, cross-view code correlation) at the run's last eval, or None."""
    path = Path(runs) / run / "report.json"
    if not path.exists():
        return None
    row = json.loads(path.read_text())["history"][-1]
    return row["loss"]["global"], row["test"].get("cross_view_code_r")


def read(folder, runs=D / "runs"):
    folder = Path(folder)
    rows = json.loads((folder / "detect.json").read_text())["rows"]
    kernel = json.loads((folder / "a.json").read_text()) if (folder / "a.json").exists() else {}
    held = dict.fromkeys(ARMS, 0)
    kernel_held = dict.fromkeys(ARMS, 0)
    lines = [
        "== Stage 110: plain InfoNCE (plain8) against the recipe (c8) at 8 units, seeds 6-15, one detect call",
        "   holds by the linear hold rule; last and worst own-part R2 per view (T1 / FLAIR)",
    ]
    for s in SEEDS:
        cells = []
        for arm in ARMS:
            r = rows[f"{arm}_s{s}"]
            held[arm] += bool(r["holds"])
            text = (
                f"{arm} {'holds' if r['holds'] else 'fails'} last {r['last'][0]:+.2f}/{r['last'][1]:+.2f} "
                f"worst {r['worst'][0]:.2f}/{r['worst'][1]:.2f}"
            )
            k = kernel.get(f"{arm}_s{s}")
            if k:
                last = [k[v]["kernel"][0] for v in ("T1", "FLAIR")]
                kernel_held[arm] += min(last) >= KERNEL_HOLDS
                text += " kernel last " + "/".join(f"{x:.2f}" for x in last)
            fit = last_eval(r["run"], runs)
            if fit is not None:
                text += f" loss {fit[0]:.3f}" + (f" r {fit[1]:.3f}" if fit[1] is not None else "")
            cells.append(text)
        lines.append(f"  s{s:<3d}" + " | ".join(cells))
    lines.append(f"\nplain InfoNCE holds {held['plain8']} of 10; the recipe {held['c8']} of 10 (item 61: 5 of 10)")
    lines.append(f"rule P: {rule_p(held['plain8'])}")
    flips = [s for s in SEEDS if rows[f"plain8_s{s}"]["holds"] != rows[f"c8_s{s}"]["holds"]]
    lines.append("seeds where the arms differ: " + (", ".join(f"s{s}" for s in flips) if flips else "none"))
    if kernel:
        lines.append(
            f"read non-linearly (kernel last >= {KERNEL_HOLDS:.2f} in both views): plain InfoNCE "
            f"{kernel_held['plain8']} of 10, the recipe {kernel_held['c8']} of 10 (described)"
        )
    lines.append("losses are not comparable across the arms: code batches hold harder negatives")
    return held, "\n".join(lines) + "\n"


def main(folder):
    print(read(folder)[1], end="")


if __name__ == "__main__":
    main(sys.argv[1])
