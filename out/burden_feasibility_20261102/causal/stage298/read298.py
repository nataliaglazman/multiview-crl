"""Apply the prespecified rules to the paired stage 298 results."""

import argparse
import csv
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from score298 import (
    HERE,
    CONDITIONS,
    CONTROLS,
    SEEDS,
    TASKS,
    VIEWS,
    MARGIN,
    inside,
    interval,
    require,
    sensitivity,
    weights,
)


def load(path, control):
    shape = (100, 2) if control else (10, 100, 2)
    keys = (
        [(c, arm) for c in CONDITIONS for arm in CONTROLS]
        if control
        else [(c, g, b, w, v) for c in CONDITIONS for g in (0, 1) for b in ("h", "l") for w in (9, 11) for v in VIEWS]
    )
    values = {k: np.full(shape, np.nan) for k in keys}
    with path.open() as f:
        for row in csv.DictReader(f):
            task = int(row["task"])
            require(task in TASKS, row)
            if control:
                idx = task
                key = row["condition"], row["arm"]
            else:
                idx = SEEDS.index(int(row["seed"])), task
                key = (row["condition"], int(row["given"]), row["bank"], int(row["width"]), row["view"])
            require(np.isnan(values[key][idx]).all(), "duplicate estimate")
            values[key][idx] = float(row["error"]), float(row["clipped"])
            require(np.isfinite(values[key][idx]).all() and 0 <= values[key][idx][1] <= 1, row)
    require(all(np.isfinite(v).all() for v in values.values()), f"incomplete table in {path}")
    return values


def contrasts(data, view):
    result = {}
    for width in (9, 11):
        for given, suffix in ((0, ""), (1, "_given")):

            def gap(c):
                return data[c, given, "l", width, view][..., 0] - data[c, given, "h", width, view][..., 0]

            on, off = gap("on"), gap("off")
            result[f"G_on{suffix}_{width}"] = on
            result[f"G_off{suffix}_{width}"] = off
            result[f"D{suffix}_{width}"] = on - off
        result[f"removed_{width}"] = result[f"D_{width}"] - result[f"D_given_{width}"]
    result["D9_minus_D11"] = result["D_9"] - result["D_11"]
    result["L9_minus_L11_on"] = data["on", 0, "l", 9, view][..., 0] - data["on", 0, "l", 11, view][..., 0]
    return result


def verdicts(cis):
    def both(key, test):
        return all(test(cis[v][key]) for v in VIEWS)

    def positive(key):
        return both(key, lambda x: x[1] > 0)

    supported = both("D_9", lambda x: x[0] >= MARGIN and x[1] > 0) and positive("G_on_9")
    if supported:
        r1 = "supported"
    elif both("D_9", lambda x: x[0] <= -MARGIN and x[2] < 0):
        r1 = "reversed"
    elif both("D_9", lambda x: x[2] < MARGIN):
        r1 = "a positive penalty of 0.02 is excluded in both views"
    else:
        r1 = "unresolved"
    r2 = "descriptive only"
    if supported:
        if positive("removed_9") and both("D_given_9", inside):
            r2 = "removed by supplying the spot"
        elif both("D_given_9", lambda x: x[1] > MARGIN):
            r2 = "a material penalty remains"
        else:
            r2 = "unresolved"
    return [
        f"R1 {r1}",
        f"Off gap negligible at 9 units: {both('G_off_9', inside)}",
        f"R2 {r2}",
        f"R3 attenuation supported: {supported and positive('D9_minus_D11')}",
        f"R3 lower L bias on task at 11 units supported: {positive('L9_minus_L11_on')}",
    ]


def figure(out, rows, cis):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 5.7), sharey=True, sharex=True, layout="constrained")
    for ax, v in zip(axes, VIEWS):
        ax.axvline(0, color="#687380", lw=1)
        ax.axvline(MARGIN, color="#687380", lw=1, ls="--")
        for i, (w, color) in enumerate(((9, "#007376"), (11, "#90412C"))):
            name = f"D_{w}"
            y = np.arange(10) + (i - 0.5) * 0.32
            ax.scatter(rows[v][name].mean(axis=1), y, s=32, c=color, label=f"{w} units")
            mid, lo, hi = cis[v][name]
            ax.hlines(y[-1] + 1.5, lo, hi, color=color, lw=2.6)
            ax.scatter(mid, y[-1] + 1.5, marker="D", s=46, c=color)
        ax.set_yticks([*range(10), 10.5], [*map(str, SEEDS), "Mean"])
        ax.set_title(v, loc="left", fontweight="bold")
        ax.grid(axis="y", alpha=0.18)
        ax.spines[["top", "right", "left"]].set_visible(False)
    axes[0].invert_yaxis()
    axes[0].set_ylabel("Training seed")
    axes[0].legend(frameon=False, loc="upper left")
    fig.suptitle("Extra treatment-effect bias from weaker spot visibility", fontweight="bold")
    fig.supxlabel(
        "Weak minus strong bias with confounding, less the same gap without it\n"
        "Bars show paired 95% bootstrap intervals. Dashed line marks 0.02.",
        fontsize=10,
    )
    fig.savefig(out / "penalty.png", dpi=170)
    plt.close(fig)


@threadpool_limits.wrap(limits=1)
def read(out):
    boot = weights()
    passed, text = sensitivity(load(out / "controls.csv", True), boot)
    require(text == (out / "controls.txt").read_text(), "controls disagree")
    if not passed:
        print(text)
        return
    data = load(out / "codes.csv", False)
    rows = {v: contrasts(data, v) for v in VIEWS}
    cis = {v: {k: interval(a, boot) for k, a in panel.items()} for v, panel in rows.items()}
    lines = [text, *verdicts(cis), "", "Contrast                  T1 / FLAIR (mean and paired 95% interval)"]
    with (out / "contrasts.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["contrast", "view", "mean", "low", "high", *[f"s{s}" for s in SEEDS]])
        for name in rows["T1"]:
            cells = []
            for v in VIEWS:
                m, l, h = cis[v][name]
                cells.append(f"{m:+.5f} [{l:+.5f}, {h:+.5f}]")
                writer.writerow([name, v, m, l, h, *rows[v][name].mean(axis=1)])
            lines.append(f"{name:24} " + " / ".join(cells))
    lines += ["", "Task given bank width view     ATE     bias     MAE    clipped    seed bias range"]
    for (c, g, b, w, v), arr in data.items():
        x = arr[..., 0]
        by_seed = x.mean(axis=1)
        lines.append(
            f"{c:4} {g:4} {b.upper():5} {w:5} {v:5} {1+x.mean():.5f} {x.mean():+.5f} "
            f"{abs(x).mean():.5f} {arr[...,1].mean():.5f} [{by_seed.min():+.5f}, {by_seed.max():+.5f}]"
        )
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    figure(out, rows, cis)
    print("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=HERE / "results")
    read(parser.parse_args().out)
