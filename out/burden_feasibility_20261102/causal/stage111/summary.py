"""Stage 111's reading (rules in HANDOFF section 6, written before the runs): rule L on each Euclidean-loss arm's ten
codes, beside its reference at the same seeds, from one pool_check.py detect call. Arm E (euc8) is read against stage
76 B's recipe (c8), arm EP (peuc8) against stage 110's plain InfoNCE (plain8). Described: seed by seed, each new run's
last-eval losses (the trained Euclidean one and the logged cosine) and cross-view code correlation, and stage 96's
non-linear readout on the new codes when a.json exists.

    python causal/stage111/summary.py causal/stage111
"""

import json
import sys
from pathlib import Path

D = Path(__file__).resolve().parents[2]
SEEDS = range(6, 16)
ARMS = (
    ("euc8", "c8", "E, the recipe with the Euclidean loss", "stage 76 B's recipe"),
    ("peuc8", "plain8", "EP, plain batches with the Euclidean loss", "stage 110's plain InfoNCE"),
)
KERNEL_HOLDS = 0.40  # the hold rule's threshold, applied to the kernel readout's last value in both views


def rule_l(n):
    if n >= 8:
        return "the loss repairs the matched-width code"
    if n <= 5:
        return "the loss does not help"
    return "unresolved"


def last_eval(run, runs):
    """(Euclidean loss, logged cosine loss, cross-view code correlation) at the run's last eval, or None."""
    path = Path(runs) / run / "report.json"
    if not path.exists():
        return None
    row = json.loads(path.read_text())["history"][-1]
    return row["loss"].get("global"), row["loss"].get("cosine"), row["test"].get("cross_view_code_r")


def cell(r):
    return (
        f"{'holds' if r['holds'] else 'fails'} last {r['last'][0]:+.2f}/{r['last'][1]:+.2f} "
        f"worst {r['worst'][0]:.2f}/{r['worst'][1]:.2f}"
    )


def read(folder, runs=D / "runs"):
    folder = Path(folder)
    rows = json.loads((folder / "detect.json").read_text())["rows"]
    kernel = json.loads((folder / "a.json").read_text()) if (folder / "a.json").exists() else {}
    held = {}
    lines = [
        "== Stage 111: check S10's Euclidean loss at 8 units, seeds 6-15, one detect call with four arms",
        "   holds by the linear hold rule; last and worst own-part R2 per view (T1 / FLAIR)",
    ]
    for new, ref, name, ref_name in ARMS:
        held[new] = held[ref] = kernel_held = 0
        lines.append(f"\n-- {name} ({new}) against {ref_name} ({ref})")
        for s in SEEDS:
            r, q = rows[f"{new}_s{s}"], rows[f"{ref}_s{s}"]
            held[new] += bool(r["holds"])
            held[ref] += bool(q["holds"])
            text = f"{new} {cell(r)}"
            k = kernel.get(f"{new}_s{s}")
            if k:
                last = [k[v]["kernel"][0] for v in ("T1", "FLAIR")]
                kernel_held += min(last) >= KERNEL_HOLDS
                text += " kernel last " + "/".join(f"{x:.2f}" for x in last)
            fit = last_eval(r["run"], runs)
            if fit is not None:
                text += "".join(f" {key} {v:.3f}" for key, v in zip(("loss", "cosine", "r"), fit) if v is not None)
            lines.append(f"  s{s:<3d}{text} | {ref} {cell(q)}")
        lines.append(f"{name}: holds {held[new]} of 10; {ref_name} {held[ref]} of 10")
        lines.append(f"rule L, {new}: {rule_l(held[new])}")
        gained = [s for s in SEEDS if rows[f"{new}_s{s}"]["holds"] and not rows[f"{ref}_s{s}"]["holds"]]
        lost = [s for s in SEEDS if rows[f"{ref}_s{s}"]["holds"] and not rows[f"{new}_s{s}"]["holds"]]
        lines.append(
            "  holds where the reference fails: " + (", ".join(f"s{s}" for s in gained) or "none")
            + "; fails where the reference holds: " + (", ".join(f"s{s}" for s in lost) or "none")
        )
        if kernel:
            lines.append(f"  read non-linearly (kernel last >= {KERNEL_HOLDS:.2f} in both views): {kernel_held} of 10"
                         " (described)")
    lines.append("\nthe paper's reading rests on E; losses are not comparable across batch rules")
    return held, "\n".join(lines) + "\n"


def main(folder):
    print(read(folder)[1], end="")


if __name__ == "__main__":
    main(sys.argv[1])
