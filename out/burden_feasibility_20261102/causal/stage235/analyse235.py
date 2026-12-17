"""Stage 235 (NOTES.md): what the simulation (sim.json, from sim235.py) says about the rules, by pair and design.

  - each pair's call rates at the stages' .02 margin ("above"/"below": at least .02 with the paired interval clear of
    zero), per design;
  - how often the original and corrected designs call a pair differently (R235's "changes" rate): for the twins A-A2,
    whose members encode the removed measures equally, that is the chance of a change with no leak to remove;
  - the twins' margin: the smallest margin, at least .02, at which at most 5% of twin comparisons fire under the
    corrected design (A-A2 only; A-C differs in truth by the base's misses, so it is not a null).

    python analyse235.py sim.json [--out analysis.txt]
"""

import argparse
import json
from pathlib import Path

import numpy as np

import core235 as K

PAIRS = ("A-A2", "A-C", "A-F")
DESIGNS = ("original", "corrected", "nested", "reference")
MARGIN = 0.02


def calls(rows, m):
    return [K.call(r["gain"], r["interval"], m) for r in rows]


def twin_margin(rows, share=0.05):
    """The smallest margin, at least .02 (in steps of .001), at which at most `share` of the rows fire."""
    for m in np.arange(MARGIN, 0.2, 0.001):
        if np.mean([c != "level" for c in calls(rows, m)]) <= share:
            return float(round(m, 3))
    return float("nan")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("path")
    p.add_argument("--out")
    a = p.parse_args(argv)
    runs = json.loads(Path(a.path).read_text())["runs"]
    lines = []
    twins = {}
    for setting in sorted({r["setting"] for r in runs}):
        rs = [r for r in runs if r["setting"] == setting]
        for g in sorted({g for r in rs for g in r["groups"]}):
            rg = [r["groups"][g] for r in rs if g in r["groups"]]
            lines.append(f"-- {setting} {g}: {len(rg)} worlds")
            for pair in PAIRS:
                per = {d: [x["pairs"][pair][d] for x in rg] for d in DESIGNS if d in rg[0]["pairs"][pair]}
                rates = {d: np.mean([c != "level" for c in calls(rows, MARGIN)]) for d, rows in per.items()}
                co, cc = calls(per["original"], MARGIN), calls(per["corrected"], MARGIN)
                flips = np.mean([x != y for x, y in zip(co, cc)])
                lines.append(f"   {pair:5s} fires at .02: " + ", ".join(f"{d} {v:.2f}" for d, v in rates.items())
                             + f"; original and corrected call it differently in {flips:.2f}")
                if pair == "A-A2":
                    for d, rows in per.items():
                        twins.setdefault(d, []).extend(rows)
    lines.append("-- the twins (A-A2), every setting and group pooled:")
    for d, rows in twins.items():
        fire = np.mean([c != "level" for c in calls(rows, MARGIN)])
        lines.append(f"   {d:9s}: {len(rows)} comparisons, fire at .02 in {fire:.3f}; at most 5% from margin "
                     f"{twin_margin(rows):.3f}")
    text = "\n".join(lines)
    if a.out:
        Path(a.out).write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
