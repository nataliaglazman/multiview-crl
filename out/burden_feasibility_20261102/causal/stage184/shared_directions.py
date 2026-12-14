"""Stage 184, described after the readings (post hoc): how many of the target code's directions does another seed's
code reproduce? From each pair's stored spectrum of `explained` (K′; the whitened share per direction, sorted): the
number of directions at .5 or more and at .9 or more, per view, averaged over the two views; median and range over
the pairs of each (predictor group, target group). Reads synthetic.json and adni.json; computes nothing new.
    python causal/stage184/shared_directions.py [--out shared_directions.txt]
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
VIEWS = ("T1", "FLAIR")


def counts(rec, level, readout="kernel"):
    return float(np.mean([np.sum(np.asarray(rec[v][readout]["spectrum"]) >= level) for v in VIEWS]))


def table(pairs, label):
    groups = defaultdict(list)
    for key, rec in pairs.items():
        i, j = key.split(" -> ")
        groups[(i.rsplit("_s", 1)[0], j.rsplit("_s", 1)[0])].append(rec)
    lines = []
    for (gi, gj), recs in sorted(groups.items()):
        k = len(recs[0]["T1"]["kernel"]["spectrum"])
        c5 = [counts(r, 0.5) for r in recs]
        c9 = [counts(r, 0.9) for r in recs]
        lines.append(f"{label:<9} {gi:>8} -> {gj:<8} ({len(recs):>2} pairs, {k:>2} target directions): at .5 or more "
                     f"{np.median(c5):4.1f} ({min(c5):.1f}–{max(c5):.1f}); at .9 or more {np.median(c9):4.1f} "
                     f"({min(c9):.1f}–{max(c9):.1f})")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    lines = ["directions of the target code another seed's code reproduces (K′; views averaged; median, range)"]
    syn = json.loads((HERE / "synthetic.json").read_text())
    for w, blk in syn["widths"].items():
        lines += table(blk["pairs"], f"syn {w}")
    lines += table(json.loads((HERE / "adni.json").read_text())["pairs"], "ADNI")
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if a.out:
        a.out.write_text(text)


if __name__ == "__main__":
    main()
