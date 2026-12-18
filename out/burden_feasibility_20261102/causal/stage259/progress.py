"""Stage 259: a look at progress while the jobs run. Not the rule's reading; it decides nothing.

    bash causal/stage259/progress.sh     fetches every block's report.json from the cluster, then runs this

The trainer checks the code every 2,000 steps on the test subjects: a linear reading (R2) of each factor from the 8
units, per view. This prints, per seed, the reading of burden (lesion volume; the mean of T1 and FLAIR) from stage 250's
end at 20,000 steps to the newest evaluation, and writes progress/progress.csv and progress/progress.png. Burden is the
one to watch: in stage 250 the four complete codes read it at .75 or more from steps 10,000-18,000 on and the six
others never did (a description after the fact, not a rule). Rule R259 uses another reading (kernel ridge on each
factor's own part, both views) and is read once, at 200,000 steps, by score.sh.
"""

import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent
D = S.parents[1]
sys.path.insert(0, str(S))
from summary import SEEDS, burden, run_name  # noqa: E402

OUT = S / "progress"
VIEWS = ("t1", "flair")
FACTORS = {"burden": "code_volume_r2"} | {
    n: f"code_{n}" for n in ("brain", "ventricle", "thickness", "temporal", "lr", "sulcal")
}
LEVEL = 0.75


def series(seed):
    """([(total step, evaluation)], notes): stage 250's run, then every block fetched so far, in order."""
    rows = [(r["step"], r) for r in json.loads((D / "runs" / run_name(20, seed) / "report.json").read_text())["history"]]
    notes = []
    for end in range(40, 201, 20):
        path = OUT / "reports" / run_name(end, seed) / "report.json"
        if not path.exists():
            break
        try:
            history = json.loads(path.read_text())["history"]
        except ValueError:
            notes.append(f"s{seed}: the report of the block to {end},000 steps could not be read (run this again)")
            break
        if abs(burden(history[0]) - burden(rows[-1][1])) > 1e-4:
            notes.append(f"s{seed}: the block to {end},000 steps does not start where the run before ended")
        rows += [((end - 20) * 1000 + r["step"], r) for r in history[1:]]
        if history[-1]["step"] < 20000:
            break
    return rows, notes


def weakest(row):
    """(value, name) of the lowest reading among the six other factors, taking each factor's lower view."""
    return min((min(row["test"][v][key] for v in VIEWS), name) for name, key in FACTORS.items() if name != "burden")


def short(x):
    return f"{x:+.3f}".replace("0.", ".") if x < 0 else f"{x:.3f}".replace("0.", ".", 1)


def signed(x):
    return f"{x:+.3f}".replace("0.", ".", 1)


def table(data, complete):
    lines = [
        "seed  at 20,000 steps   steps now   burden at 20,000   now    change   first at .75   weakest other factor: at 20,000 -> now",
    ]
    for seed, rows in data.items():
        at20 = next(row for step, row in rows if step == 20000)
        step, now = rows[-1]
        crossed = next((s for s, row in rows if s > 20000 and burden(row) >= LEVEL), None) if burden(at20) < LEVEL else None
        (w0, n0), (w1, n1) = weakest(at20), weakest(now)
        lines.append(
            f" s{seed:<3d} {'complete' if seed in complete else 'not complete':<17s} {step:>7,d}     {short(burden(at20)):>8s}"
            f"         {short(burden(now)):>5s}   {signed(burden(now) - burden(at20)):>6s}   "
            f"{(f'{crossed:,}' if crossed else 'before' if burden(at20) >= LEVEL else '-'):<14s} {n0} {short(w0)} -> {n1} {short(w1)}"
        )
    return lines


def recent(data):
    ends = [e for e in range(40000, 200001, 20000) if all(rows[-1][0] >= e for rows in data.values())]
    lines = ["burden at each evaluation of the block that is running (2,000 steps apart), after the block ends reached"]
    for seed, rows in data.items():
        values = dict((step, burden(row)) for step, row in rows)
        start = (rows[-1][0] - 1) // 20000 * 20000 if rows[-1][0] > 20000 else 20000
        done = "  ".join(f"{e // 1000}k {short(values[e])}" for e in [20000, *[e for e in ends if e <= start]])
        lines.append(f" s{seed:<3d} {done} | " + " ".join(short(v) for s, v in values.items() if s > start))
    return lines


def figure(data, complete, when):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, soft, grid, mark, blue = "#191919", "#666666", "#e6e6e6", "#b0b0b0", "#257de0"
    newest = max(rows[-1][0] for rows in data.values()) / 1000
    right = max(40, int(np.ceil(newest / 20)) * 20)
    fig, axes = plt.subplots(2, 5, figsize=(13, 5.6), sharex=True, sharey=True, facecolor="white")
    for ax, (seed, rows) in zip(axes.flat, data.items()):
        x, y = [step / 1000 for step, _ in rows], [burden(row) for _, row in rows]
        for level in (0, 0.25, 0.5, 1):
            ax.axhline(level, color=grid, lw=0.8, zorder=1)
        ax.axhline(LEVEL, color=mark, lw=0.8, zorder=1)
        ax.axvline(20, color=mark, lw=0.8, zorder=1)
        ax.plot(x, y, color=blue, lw=2, solid_capstyle="round", solid_joinstyle="round", zorder=3)
        ax.plot(x[-1], y[-1], "o", ms=7, color=blue, mec="white", mew=1.5, zorder=4)
        ax.annotate(f"{y[-1]:.2f}".replace("0.", ".", 1), (x[-1], y[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", ha="left", color=ink, fontsize=9.5)
        ax.set_title(f"seed {seed}", loc="left", fontsize=10.5, color=ink, fontweight="bold", pad=16)
        ax.text(0, 1.03, "complete at 20,000 steps" if seed in complete else "not complete at 20,000 steps",
                transform=ax.transAxes, fontsize=8.5, color=soft, va="bottom")
        ax.set_xlim(0, right * 1.18)
        ax.set_ylim(min(-0.05, min(min(burden(r) for _, r in rows) for rows in data.values()) - 0.03), 1.0)
        ax.set_xticks(range(0, right + 1, 20 if right <= 100 else 40))
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_yticklabels(["0", ".25", ".50", ".75", "1"])
        ax.tick_params(length=0, labelsize=8.5, labelcolor=soft)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(mark)
    first = axes.flat[0]
    first.annotate("stage 259\nstarts", (20, first.get_ylim()[0]), xytext=(4, 4), textcoords="offset points",
                   fontsize=7.5, color=soft, va="bottom", ha="left", linespacing=1.1)
    for ax in axes[:, 0]:
        ax.set_ylabel("burden read from the code (R²)", fontsize=8.5, color=soft)
    for ax in axes[1]:
        ax.set_xlabel("training steps (thousands)", fontsize=8.5, color=soft)
    fig.suptitle("Stage 259: how well each 8-unit code reads burden as training goes on", x=0.012, y=0.985,
                 ha="left", fontsize=12.5, color=ink, fontweight="bold")
    fig.text(0.012, 0.93, "The trainer's own check every 2,000 steps (linear R², mean of T1 and FLAIR, test subjects)."
             f" Not the rule's reading, which comes once, at 200,000 steps. Read {when}.\nDarker lines: .75, the level"
             " that only the four complete codes had passed by 20,000 steps, and 20,000 steps, where this stage starts.",
             ha="left", va="top", fontsize=8.8, color=soft, linespacing=1.35)
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=1.2, h_pad=1.6)
    fig.savefig(OUT / "progress.png", dpi=150, facecolor="white")


def main():
    when = datetime.now().strftime("%d %b %H:%M")
    stored = json.loads((D / "causal" / "stage250" / "a.json").read_text())
    complete = {s for s in SEEDS if stored[f"n20k_s{s}"]["holds_kernel"]}
    data, notes = {}, []
    for seed in SEEDS:
        data[seed], n = series(seed)
        notes += n
    print(f"Stage 259, the trainer's own evaluations, read {when}. Not the rule's reading: this decides nothing.")
    print("burden: linear R2 of lesion volume from the 8-unit code, test subjects, mean of T1 and FLAIR")
    print("at 20,000 steps: complete or not by the rule's reading of stage 250's codes (kernel ridge, own parts)\n")
    print("\n".join(table(data, complete)))
    since = {s: burden(rows[-1][1]) - burden(next(r for st, r in rows if st == 20000)) for s, rows in data.items()}
    now = {s: burden(rows[-1][1]) for s, rows in data.items()}
    behind = sorted(set(SEEDS) - complete)
    print(
        f"\nthe {len(behind)} codes not complete at 20,000 steps: {sum(now[s] >= LEVEL for s in behind)} now read burden at "
        f"{LEVEL:.2f} or more; change since 20,000 steps " + ", ".join(f"s{s} {signed(since[s])}" for s in behind)
    )
    print(f"the {len(complete)} complete ones: change since 20,000 steps " + ", ".join(f"s{s} {signed(since[s])}" for s in sorted(complete)))
    steps = [burden(b) - burden(a) for s in sorted(complete) for (sa, a), (sb, b) in zip(data[s], data[s][1:]) if sa >= 20000]
    if steps:
        print(f"yardstick: the complete codes' burden reading moves by {np.mean(np.abs(steps)):.3f} on average between two"
              f" evaluations since 20,000 steps (largest {np.max(np.abs(steps)):.3f}, n {len(steps)})")
    print()
    print("\n".join(recent(data)))
    for note in notes:
        print("NOTE", note)
    OUT.mkdir(exist_ok=True)
    with open(OUT / "progress.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "complete_at_20k", "step", *[f"{n}_{v}" for n in FACTORS for v in VIEWS], "loss_global", "loss_predict"])
        for seed, rows in data.items():
            for step, row in rows:
                w.writerow([seed, int(seed in complete), step, *[f"{row['test'][v][k]:.4f}" for k in FACTORS.values() for v in VIEWS],
                            *[f"{row['loss'].get(k, float('nan')):.4f}" for k in ("global", "predict")]])
    figure(data, complete, when)
    print(f"\nwritten: {OUT.relative_to(D.parent.parent)}/progress.csv and progress.png")


if __name__ == "__main__":
    main()
