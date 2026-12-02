"""Stage 100's reading (rules in HANDOFF section 6, written before the runs): rule G on the ten AnInfoNCE codes, beside
stage 76 B's cosine-InfoNCE reference at the same seeds, from one pool_check.py detect call. Described: seed by seed,
the learned weights at the last eval, and stage 96's non-linear readout when a.json exists.

    python causal/stage100/summary.py causal/stage100
"""

import json
import sys
from pathlib import Path

D = Path(__file__).resolve().parents[2]
SEEDS = range(6, 16)


def rule_g(n):
    return "works" if n >= 8 else "fails" if n <= 5 else "unresolved"


def weights(run):
    """The learned AnInfoNCE weights at the run's last eval, or None."""
    path = D / "runs" / run / "report.json"
    if not path.exists():
        return None
    rows = [r for r in json.loads(path.read_text())["history"] if "critic_weights" in r]
    return rows[-1]["critic_weights"].get("an") if rows else None


def main(folder):
    folder = Path(folder)
    rows = json.loads((folder / "detect.json").read_text())["rows"]
    kernel = {}
    if (folder / "a.json").exists():
        kernel = json.loads((folder / "a.json").read_text())
    held = {"an8": 0, "c8": 0}
    print("== Stage 100: AnInfoNCE (an8) against cosine InfoNCE (c8) at 8 units, seeds 6-15, one detect call")
    print("   holds by the linear hold rule; last and worst own-part R2 per view (T1 / FLAIR)")
    for s in SEEDS:
        cells = []
        for arm in ("an8", "c8"):
            r = rows[f"{arm}_s{s}"]
            held[arm] += bool(r["holds"])
            k = kernel.get(f"{arm}_s{s}")
            extra = ""
            if k:
                extra = " kernel last " + "/".join(f"{k[v]['kernel'][0]:.2f}" for v in ("T1", "FLAIR"))
            cells.append(
                f"{arm} {'holds' if r['holds'] else 'fails'} last {r['last'][0]:+.2f}/{r['last'][1]:+.2f} "
                f"worst {r['worst'][0]:.2f}/{r['worst'][1]:.2f}{extra}"
            )
        w = weights(rows[f"an8_s{s}"]["run"])
        lam = f" | lambda {min(w):.2f}-{max(w):.2f}" if w else ""
        print(f"  s{s:<3d}" + " | ".join(cells) + lam)
    print(f"\nAnInfoNCE holds {held['an8']} of 10; the cosine reference {held['c8']} of 10 (item 61: 5 of 10)")
    print(f"rule G: {rule_g(held['an8'])}")
    flips = [s for s in SEEDS if rows[f"an8_s{s}"]["holds"] != rows[f"c8_s{s}"]["holds"]]
    print("seeds where the arms differ: " + (", ".join(f"s{s}" for s in flips) if flips else "none"))


if __name__ == "__main__":
    main(sys.argv[1])
