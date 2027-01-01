"""Stage 326, described only (NOTES.md, "Why the estimate with the whole-brain code alone is so far off"): does longer training bend the small code? The
seven features other than the spot (their values, which an estimate must adjust for) read from the whole-brain codes by a straight line (ridge) and by the
stage's flexible reader (one kernel), at 10,000 to 50,000 steps. A bent code: the straight line loses them, the flexible reader does not. Also the spot
from the 128-unit code with the pair of regions beside it, for the picture. From the repository root:

    python causal/stage326/bend326.py          -> course/bend.txt, .json"""

import json
import statistics

import numpy as np

import preview326 as V
import read326 as K
from check_rule3 import line

L, Q = V.L, V.Q
SETS = [(kind, units, steps) for kind, units, steps in (("alike", 11, (10000, 20000, 30000, 40000, 50000)), ("random", 11, (20000, 50000)),
                                                       ("alike", 128, (10000, 20000, 30000, 40000, 50000)), ("random", 128, (20000, 50000)))]

if __name__ == "__main__":
    names, own, value, codes, main = V.load()
    seven = [i for i, n in enumerate(names) if n != "spot"]
    target, spot = value[:, seven], names.index("spot")
    lines, report = ["Stage 326: the seven features other than the spot, read from the whole-brain codes (R2 of their values, worse of T1 and FLAIR; mean of the seven, median of seeds 6-10; "
                     "then feature by feature)", f"  {'':28s}{'straight line':>14s}{'flexible':>10s}   " + "  ".join(f"{names[i][:9]:>9s}" for i in seven) + "   (straight line)"], {}
    for kind, units, steps in SETS:
        for step in steps:
            rows = {"line": [], "flexible": []}
            for s in L.FIVE:
                views = codes(L.run_name(V.TAG, kind, units, s), step)
                rows["line"].append(np.min([[line(x, target[:, k]) for k in range(7)] for x in views], axis=0))
                rows["flexible"].append(np.min([K.read_gpu(x, target, [units]) for x in views], axis=0))
            label = f"{units} units, {kind}, step {step:,}"
            report[label] = {k: [r.tolist() for r in v] for k, v in rows.items()}
            mid = {k: statistics.median(float(r.mean()) for r in v) for k, v in rows.items()}
            lines.append(f"  {label:28s}{mid['line']:14.2f}{mid['flexible']:10.2f}   " + "  ".join(f"{statistics.median(r[k] for r in rows['line']):9.2f}" for k in range(7)))
            print(lines[-1], flush=True)
    both = []
    for s in L.FIVE:
        wide, two = codes(L.run_name(V.TAG, "alike", 128, s), L.STEPS), [V.parts(codes, main, s, v, "pair") for v in (0, 1)]
        read = lambda cut: np.min([K.read_gpu(np.hstack([wide[v], *two[v]]), own, [*cut, 8, 8]) for v in (0, 1)], axis=0)
        both.append(np.maximum(read([128]), read(Q.EIGHT)).tolist())  # the better of the two readings, as in rule 3
    report["128 units, alike, step 50,000 + pair"] = both
    lines.append("  128 units with the pair beside it, own parts at step 50,000, median: " + " ".join(f"{n} {statistics.median(b[i] for b in both):.2f}" for i, n in enumerate(names))
                 + "; the spot, seed by seed: " + L.spell(b[spot] for b in both) + f"; all eight held in {sum(min(b) >= L.R.HOLD for b in both)} of 5")
    (V.HERE / "course" / "bend.json").write_text(json.dumps(report) + "\n")
    (V.HERE / "course" / "bend.txt").write_text("\n".join(lines) + "\n")
    print(lines[-1])
