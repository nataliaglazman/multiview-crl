"""Stage 184, described after the readings (post hoc): A3e's gap G at 2 mm with a 64-unit autoencoder as the
predictor. Stage 181's design (contrastive seeds 1 and 2 as targets, the other as partner, same view, K′, views
averaged), with the predictor swapped from the 20-unit seed-42 autoencoder (G .133 same view, stage 181) to each
64-unit autoencoder (stage 175). Each code's whole width predicts here; stage 181 cut its partner to 20 components,
which for a 20-unit code is a rotation. G = P(target | partner) − P(target | autoencoder); also with a, and with the
64-unit contrastive codes as predictors for comparison. Reads adni.json; computes nothing new.
    python causal/stage184/wide_gap.py [--out wide_gap.txt]
"""

import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
VIEWS = ("T1", "FLAIR")
TARGETS = {"c20mm2_s1": "c20mm2_s2", "c20mm2_s2": "c20mm2_s1"}


def share(pairs, predictor, target, stat, readout="kernel"):
    return float(np.mean([pairs[f"{predictor} -> {target}"][v][readout][stat] for v in VIEWS]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    pairs = json.loads((HERE / "adni.json").read_text())["pairs"]
    lines = ["A3e's G at 2 mm with 64-unit predictors (targets contrastive seeds 1, 2; partner the other; K′; views "
             "averaged)"]
    for stat in ("P", "a"):
        ceil = {t: share(pairs, p, t, stat) for t, p in TARGETS.items()}
        lines.append(f"  {stat}: partner predicts " + ", ".join(f"{t[-2:]} {c:.3f}" for t, c in ceil.items()))
        for group in ("ae64mm2", "c64mm2"):
            for s in (42, 1, 2):
                pred = f"{group}_s{s}"
                got = {t: share(pairs, pred, t, stat) for t in TARGETS}
                gap = np.median([ceil[t] - got[t] for t in TARGETS])
                lines.append(f"    {pred:<12} predicts " + ", ".join(f"{t[-2:]} {g:.3f}" for t, g in got.items())
                             + f"; G {gap:+.3f}")
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if a.out:
        a.out.write_text(text)


if __name__ == "__main__":
    main()
