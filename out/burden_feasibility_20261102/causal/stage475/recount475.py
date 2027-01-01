"""Stage 475: counts the scoring job's effects again with its own arithmetic, and works out what NOTES.md asks for beyond them: the trend over the five strengths, whether it is monotone, and the conflict rule.
Written 31 Dec 2026 before any score of this stage existed. Reads group numbers only.   python recount475.py FOLDER   (holds groups.npz and report.json)
Trend = least-squares slope of R2 on the strength a = 0, 1/8, 1/4, 1/2, 1, in R2 per full unit of a. Intervals: the 1,000 saved draws of people, the three training seeds drawn again, 2.5 to 97.5%.
Monotone = the mean of the three seeds never rises (or never falls) from one strength to the next. No line for "worth it" was set in NOTES.md, so none is used here."""
import json
import sys
from pathlib import Path

import numpy as np

O = Path(sys.argv[1])
report = json.loads((O / "report.json").read_text())
with np.load(O / "groups.npz") as z:
    g = {k: z[k] for k in z.files}
STRENGTHS = np.array([0, 1, 2, 4, 8])
ROWS = {"independent": "own part of the 253 measures (primary)", "whole": "the 253 measures", "faint": "own part of the faintest 64"}
pick = np.random.default_rng(0).integers(0, 3, (1000, 3))


def three(x):
    """x: 3 seeds x (all people, then 1,000 draws) -> mean, low, high, each seed."""
    if x.shape != (3, 1001) or not np.isfinite(x).all():
        sys.exit("RECOUNT FAILS: a table of another size")
    b = sum(x[pick[:, j], np.arange(1, 1001)] for j in range(3)) / 3
    return [float(x[:, 0].sum() / 3), *map(float, np.percentile(b, (2.5, 97.5))), [float(v) for v in x[:, 0]]]


def show(t):
    return f"{t[0]:+.4f} [{t[1]:+.4f}, {t[2]:+.4f}] (" + " ".join(f"{v:+.4f}" for v in t[3]) + ")"


a = STRENGTHS / 8
slope = (a - a.mean()) / ((a - a.mean()) ** 2).sum()
far = 0.0
for row, what in ROWS.items():
    print(f"\n{what}")
    table = [g[f"x{x}_{row}"] for x in STRENGTHS]
    for x, t in zip(STRENGTHS, table):
        line = f"  reconstruction {x}/8: R2 {show(three(t))}"
        d, e = three(t - table[0]), report["effects"][f"x{x}_{row}"]
        far = max(far, abs(d[0] - e["lead"]), abs(d[1] - e["interval"][0]), abs(d[2] - e["interval"][1]))
        print(line + ("" if x == 0 else f"; minus none {show(d)}"))
    means = [t[:, 0].mean() for t in table]
    steps = np.diff(means)
    print("  trend:", show(three(np.tensordot(slope, np.stack(table), 1))), "| monotone:", "falls at every step" if (steps <= 0).all() else "rises at every step" if (steps >= 0).all() else "NO")
    for name, words in (("original_local", "small matches alone, fixed weight 4 (stage 462)"), ("contrastive", "small matches + T1-FLAIR match (stage 420)")):
        print(f"  beside it, {words}: R2 {show(three(g[f'{name}_{row}']))}; reconstruction 0/8 minus it {show(three(table[0] - g[f'{name}_{row}']))}")

print("\nDo the two gradients conflict? (shared encoder, ten checkpoints weighing alike; persistent = cosine below 0 AND most batches below 0, in all three seeds)")
for x in STRENGTHS[:0:-1]:
    runs = [m["gradients"] for m in report["metrics"][str(x)]]
    part = lambda rows, k, f="encoder": float(np.mean([r["stats"][f][k] for r in rows]))
    cos, neg = [part(r, "cosine") for r in runs], [part(r, "negative") for r in runs]
    persistent = max(cos) < 0 and min(neg) > .5
    text = lambda v: " ".join(f"{q:+.3f}" for q in v)
    print(f"  {x}/8: {'PERSISTENT CONFLICT' if persistent else 'no persistent conflict'}; cosine {text(cos)}; share of batches below 0 {text(neg)}; first five checkpoints {text([part(r[:5], 'cosine') for r in runs])}, last five {text([part(r[5:], 'cosine') for r in runs])};"
          f" early layers {text([part(r, 'cosine', 'early') for r in runs])}, late {text([part(r, 'cosine', 'late') for r in runs])}; reconstruction's pull over the matches' {text([part(r, 'weighted_ratio') for r in runs])}; turns the matches' descent round in {text([part(r, 'reverses_local') for r in runs])}")
    if x < 8:
        print(f"       in training itself: cosine {text([m['online']['encoder']['cosine'] for m in report['metrics'][str(x)]])}")

print("\nLast step, new people (three seeds): right in a small match (chance .031), then the reconstruction error")
for x in STRENGTHS:
    m = report["metrics"][str(x)]
    print(f"  {x}/8: " + " ".join(f"{q['local'][-1]:.3f}" for q in m) + " | training people " + " ".join(f"{q['training'][-1]:.3f}" for q in m) + (" | error " + " ".join(str(q["recon"][-1])[:120] for q in m) if x else " | no decoder"))
print("\n" + (f"RECOUNT AGREES (largest distance {far:.1e})" if far < 1e-9 else f"RECOUNT DISAGREES ({far:.1e})"))
