"""Stage 326, described only (no rule reads it): how much longer does E's network need for sulcal width when it is half as strong?

    python causal/stage326/late326.py predict      -> course/late_prediction.txt: what the runs at 10% should read at steps 30,000 to 50,000 if
                                                      going from 20% to 10% costs the same factor in steps as going from 40% to 20%. Written
                                                      before any of them was read after step 20,000; refused once the end was read.
    python causal/stage326/late326.py compare      -> course/late.txt: the prediction beside what they read
    python causal/stage326/late326.py full         -> the same question upwards: full strength is 2.5 times 40%, so it should take 1 / 6.25 of
                                                      the steps if the steps go with one over the strength squared. First course/
                                                      late_full_prediction.txt; once course326.py has read stage 302's whole-brain runs of the
                                                      same seeds (11 units, 20,000 steps; course/pilot100.json), course/late_full.txt

The read is sulcal width's own part, the lower of T1 and FLAIR, five codes per strength (seeds 16-20). At 40%: stage 295's scans, 10 units, 20,000
steps; at 20% and 10%: this stage's scans, 11 units, 50,000 steps. Steps between two kept networks are filled in by a straight line."""

import datetime
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SEEDS = range(16, 21)
LEVELS = (0.05, 0.10, 0.20, 0.40)
MARKS = (20000, 30000, 40000, 50000)
HELD, CLIMB = 0.40, 0.05  # the rules' bar, and the rise from step 40,000 to 50,000 that counts as still climbing


def curves(dose):
    """{seed: {step: lower view's read}} from the reads kept for the pilots and from course326.py."""
    out = {s: {} for s in SEEDS}
    pilot = HERE / "pilot" / str(dose) / "reads.json"
    for key, views in json.loads(pilot.read_text() if pilot.exists() else "{}").items():
        name, _, step = key.partition(" @")  # "s16 @20000"; in the pilot at 40% "s16" (step 20,000) and "untrained s16"
        seed = int(name.rsplit("s", 1)[1])
        out[seed][int(step or (0 if name.startswith("untrained") else 20000))] = min(v[-1] for v in views)  # sulcal width comes last
    course = HERE / "course" / f"pilot{dose}.json"
    if course.exists():
        for key, reads in json.loads(course.read_text()).items():
            name, step = key.split()
            out[int(name.rsplit("_s", 1)[1])][int(step)] = min(reads["sulcal"])
    for c in out.values():
        c.setdefault(0, 0.0)
    return {s: dict(sorted(c.items())) for s, c in out.items()}


def at(curve, step):
    return float(np.interp(step, list(curve), list(curve.values())))


def crossing(curve, level):
    """The step at which the read first reaches the level, or None."""
    steps, reads = list(curve), list(curve.values())
    for a, b, u, v in zip(steps, steps[1:], reads, reads[1:]):
        if u < level <= v:
            return a + (b - a) * (level - u) / (v - u)
    return None


def median_curve(by_seed):
    steps = sorted(set.intersection(*(set(c) for c in by_seed.values())))
    return {k: float(np.median([c[k] for c in by_seed.values()])) for k in steps}


def stretch(slow, fast, last):
    """The factor r for which the slow curve at step t is closest to the fast curve at step t / r, up to the slow curve's step `last`."""
    grid, best = np.arange(1.5, 6.001, 0.05), []
    for r in grid:
        steps = [t for t in slow if 0 < t <= last and t / r <= max(fast)]
        best.append(np.mean([(slow[t] - at(fast, t / r)) ** 2 for t in steps]))
    i = int(np.argmin(best))
    return float(grid[i]), float(np.sqrt(best[i]))


def word(reads40, reads50):
    held = sum(v >= HELD for v in reads50)
    rise = float(np.median(reads50) - np.median(reads40))
    return f"held in {held} of 5, rise {rise:+.2f}: " + ("learned" if held >= 2 else "still climbing" if rise >= CLIMB else "missed")


def predict():
    c40, c20 = curves(40), curves(20)
    m40, m20 = median_curve(c40), median_curve(c20)
    lines = ["Median read of the five codes, by training step:"]
    for dose, m in ((40, m40), (20, m20)):
        lines.append(f"  {dose}%: " + "  ".join(f"{k // 1000}k {v:.2f}" for k, v in m.items() if k))
    lines.append("Step at which the read first reaches a level (median of the five codes, lowest and highest):")
    for level in LEVELS:
        a, b = ([crossing(c, level) for c in cs.values()] for cs in (c40, c20))
        if None in a or None in b:
            lines.append(f"  {level:.2f}: not reached by every code")
            continue
        show = [f"{np.median(x):,.0f} ({min(x):,.0f} to {max(x):,.0f})" for x in (a, b)]
        lines.append(f"  {level:.2f}: at 40% {show[0]}; at 20% {show[1]}; factor {np.median(b) / np.median(a):.1f}")
    r, off = stretch(m20, m40, 30000)
    lines.append(f"The curve at 20% is the curve at 40% with {r:.1f} times the steps (up to step 30,000; typical distance {off:.3f}).")
    lines.append("So the runs at 10% should read, if their curve is the one at 20% with r times the steps (median, lowest and highest code):")
    for factor in (r, 4.0):
        reads = {k: [at(c, k / factor) for c in c20.values()] for k in MARKS}
        lines.append(f"  r = {factor:.1f}: " + "; ".join(f"step {k:,}: {np.median(v):.2f} ({min(v):.2f} to {max(v):.2f})" for k, v in reads.items()))
        lines.append(f"           the rule's word would be: {word(reads[40000], reads[50000])}")
        hold = [factor * crossing(c, HELD) for c in c20.values()]
        lines.append(f"           .40 is reached at about step {np.median(hold):,.0f} ({min(hold):,.0f} to {max(hold):,.0f})")
    return lines


def full():
    c40 = curves(40)
    lines = ["Full strength from the runs at 40%, with 1 / 6.25 of the steps (median of the five codes, lowest and highest):"]
    hold = [crossing(c, HELD) / 6.25 for c in c40.values()]
    lines.append(f"  .40 is reached at about step {np.median(hold):,.0f} ({min(hold):,.0f} to {max(hold):,.0f})")
    each = [at(c, 2000 * 6.25) for c in c40.values()]
    lines.append(f"  step 2,000: {np.median(each):.2f} ({min(each):.2f} to {max(each):.2f}); steps 4,000 and later: level, at the end value of 40% or above it")
    return lines


def main(what):
    if what == "full":
        first, reads = HERE / "course" / "late_full_prediction.txt", HERE / "course" / "pilot100.json"
        if not first.exists():
            assert not reads.exists(), "the runs at full strength were already read"
            first.write_text(f"Written {datetime.datetime.now():%d %b %Y, %H:%M}, before these codes were read over training.\n" + "\n".join(full()) + "\n")
        text = first.read_text()
        if reads.exists():
            c100 = curves(100)
            text += "\nWhat the runs at full strength read:\n"
            for k, v in median_curve(c100).items():
                each = [c[k] for c in c100.values()]
                text += f"  step {k:,}: {v:.2f} ({min(each):.2f} to {max(each):.2f})\n" if k else ""
            (HERE / "course" / "late_full.txt").write_text(text)
        print(text, end="")
        return
    if what == "predict":
        read = HERE / "pilot" / "10" / "read.txt"
        later = [k for c in curves(10).values() for k in c if k > 20000]
        assert not read.exists() and not later, "the runs at 10% were already read after step 20,000"
        lines, out = predict(), HERE / "course" / "late_prediction.txt"
        assert not out.exists(), f"{out} exists"
        lines.insert(0, f"Written {datetime.datetime.now():%d %b %Y, %H:%M}, before the runs at 10% were read after step 20,000 (late326.py).")
    else:
        c10 = curves(10)
        lines, out = (HERE / "course" / "late_prediction.txt").read_text().splitlines(), HERE / "course" / "late.txt"
        lines += ["", "What the runs at 10% read (median, lowest and highest code):"]
        for k, v in median_curve(c10).items():
            each = [c[k] for c in c10.values()]
            lines.append(f"  step {k:,}: {v:.2f} ({min(each):.2f} to {max(each):.2f})")
        if all(50000 in c and 40000 in c for c in c10.values()):
            lines.append("  the rule's word: " + word([c[40000] for c in c10.values()], [c[50000] for c in c10.values()]))
    out.write_text("\n".join(lines) + "\n")
    print(out.read_text(), end="")


if __name__ == "__main__":
    main(sys.argv[1])
