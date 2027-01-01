"""Stage 355, part 2 (rules: NOTES.md): the pilot's order and its pick. Standard Python only, because the login node runs it.

  python next355.py ADNI          what the rules want trained and read by now but is not, one run a line; END when nothing is left
"""

import json
import sys
from pathlib import Path

KEPT, GAP = 0.30, 0.10


def plan(passing, low):
    """low: {tag: the lower of T1 and FLAIR at the last step} of the runs read so far. What should be trained by now; None in place of a strength's name: no pick (4 times the contrast)."""
    if not passing:
        return [], []
    big = max(passing)
    first = [f"con_{big}", f"ae_{big}"]
    if first[0] not in low:
        return first, []
    if low[first[0]] < KEPT:
        return first + [f"con_{big}x4", f"ae_{big}x4"], []
    others = sorted(set(passing) - {big}, reverse=True)
    return first + [f"{k}_{c}" for c in others for k in ("con", "ae")], sorted(passing)


def pick(strengths, low):
    """The strength with the largest gap among those where the contrastive model reads KEPT in both scans; the smaller one on a tie."""
    gaps = {c: low[f"con_{c}"] - low[f"ae_{c}"] for c in strengths if low[f"con_{c}"] >= KEPT}
    best = max(sorted(gaps), key=gaps.get, default=None)
    return (best if best is not None and gaps[best] >= GAP else None), gaps


if __name__ == "__main__":
    folder = Path(sys.argv[1]) / "stage355"
    low = {f.stem: json.loads(f.read_text())["low"] for f in (folder / "lows").glob("*.json") if (folder / f"parts/{f.stem}.npz").exists()}
    left = [t for t in plan(json.loads((folder / "read.json").read_text())["pass"], low)[0] if t not in low]
    print("\n".join(left) if left else "END")
