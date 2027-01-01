"""Stage 488: three pictures from the group results.   python draw488.py ANSWER.json RESULT.json FOLDER [TITLES.json]"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK, GREY, LIGHT, HAIR, BLUE, PALE, WHITE = "#191919", "#666666", "#b9b9b9", "#e4e4e4", "#257de0", "#9dc8f7", "#ffffff"
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 11, "text.color": INK, "axes.labelcolor": GREY, "xtick.color": GREY, "ytick.color": INK, "figure.facecolor": WHITE, "savefig.facecolor": WHITE})
NETS = {"c": "contrastive", "e": "autoencoder"}
AGREE = {"g": .231, "n": .512, "s": .641, "c": .599}  # T1-FLAIR agreement, stages 481 and 486
FAMILY = {"g": "agnostic, no alignment", "n": "new network, its code", "s": "new network, its answers"}  # one trained copy each
BESIDE = {"q": "contrastive + hand-made fine detail", "r": "autoencoder + hand-made fine detail"}
NODE = {"age": "age", "sex": "sex", "APOE4": "APOE4", "ab42_40": "Aβ42/40", "ptau217": "p-tau217", "nfl": "NfL", "cognition": "cognition", "brain": "brain (the code)"}
MARKER = {"ptau217": "p-tau217", "ab42_40": "Aβ42/40", "nfl": "NfL", "tau_ent": "tau PET, entorhinal", "tau_meta": "tau PET, meta-temporal"}
SEVEN = ["grey matter", "ventricle", "lesion load", "hippocampus", "entorhinal thickness", "thalamus", "frontal area"]
STRONG, WEAK = .5, .2


def heading(fig, title, sub, top):
    fig.text(.02, top, title, fontsize=15, fontweight="bold", va="top")
    fig.text(.02, top - .42 / fig.get_figheight(), sub, fontsize=11, color=GREY, va="top", linespacing=1.35)


def key(fig, y, x=.02):
    ax = fig.add_axes([x, y, .96, .3 / fig.get_figheight()])
    ax.set(xlim=(0, 100), ylim=(0, 1))
    ax.axis("off")
    ax.plot([.4, 4], [.5, .5], color=BLUE, lw=3.4, solid_capstyle="round")
    ax.text(5, .5, "kept in at least half of the repeats (thicker: more often)", va="center", fontsize=10.5, color=GREY)
    ax.plot([52, 56], [.5, .5], color=PALE, lw=1.6, solid_capstyle="round")
    ax.text(57, .5, "kept in a fifth to a half", va="center", fontsize=10.5, color=GREY)


def line(ax, p, q, share):
    if share >= WEAK:
        on = share >= STRONG
        ax.plot(*zip(p, q), color=BLUE if on else PALE, lw=1.4 + 3.2 * (share - STRONG) if on else 1.4, zorder=2 if on else 1, solid_capstyle="round")


def known(a, r, out, t):
    """A: the test whose true links are known."""
    rows, fig = [*NETS, *FAMILY, *BESIDE], plt.figure(figsize=(10.4, 5.9))
    ax, best = fig.add_axes([.42, .118, .545, .665]), r["graph"]["measured values"][0]
    low = min(a["A"][k]["F1"][1] for k in rows)
    for i, k in enumerate(rows):
        v, y, colour = a["A"][k], len(rows) - i - (0 if k in NETS else .35 if k in FAMILY else .7), BLUE if k in FAMILY else GREY if k in NETS else LIGHT
        ax.plot(v["F1"][1:], [y, y], color=colour, lw=2, solid_capstyle="round", zorder=2)
        if len(v["copies"]) > 1:
            ax.scatter(v["copies"], [y - .24] * len(v["copies"]), s=14, color=colour, zorder=3, linewidths=0)
        ax.scatter([v["F1"][0]], [y], s=92, color=colour, edgecolors=WHITE, linewidths=1.8, zorder=4)
        ax.text(v["F1"][0], y + .2, f"{v['F1'][0]:.2f}", ha="center", va="bottom", fontsize=11, fontweight="normal" if k in BESIDE else "bold", color=GREY if k in BESIDE else INK)
        ax.text(-.02, y, {**NETS, **FAMILY, **BESIDE}[k] + (f" (agreement {AGREE[k]:.2f})" if k in AGREE else ""), transform=ax.get_yaxis_transform(), ha="right", va="center", color=GREY if k in BESIDE else INK, fontweight="bold" if k in "ns" else "normal")
    ax.axvline(best, color=GREY, lw=1.5, dashes=(4, 2.7), zorder=1)
    ax.text(best, len(rows) + .78, f"measured brain values {best:.2f}", ha="center", va="bottom", color=GREY, fontsize=10.5)
    ax.set(ylim=(-.25, len(rows) + .7), xlim=(np.floor(low * 10 - .2) / 10, 1.0), yticks=[], xlabel="how well the true links are found (F1: 1 = all links right, none false)")
    ax.grid(axis="x", color=HAIR, lw=1)
    ax.set_axisbelow(True)
    [s.set_visible(False) for s in ax.spines.values()]
    ax.tick_params(length=0)
    heading(fig, *t["known"], .975)
    fig.savefig(out / "known488.png", dpi=170)


def real(a, out, t):
    """C2: markers, cognition and the whole code as one node."""
    c, fig = a["C2"], plt.figure(figsize=(10.4, 9.6))
    at = {n: (np.cos(np.radians(w)), np.sin(np.radians(w))) for n, w in {"brain": 90, "cognition": 45, "ptau217": 0, "ab42_40": -45, "APOE4": -90, "sex": -135, "age": 180, "nfl": 135}.items()}
    for i, (k, name) in enumerate({**NETS, "n": FAMILY["n"], "s": FAMILY["s"]}.items()):
        left, low = .02 + (i % 2) * .49, .475 - (i // 2) * .425
        ax = fig.add_axes([left, low, .47, .355])
        ax.set(xlim=(-1.75, 1.75), ylim=(-1.32, 1.42), aspect="equal")
        ax.axis("off")
        for pair, share in c["share of repeats"][k].items():
            x, y = pair.split("|")
            line(ax, at[x], at[y], share)
        for n, (x, y) in at.items():
            ax.scatter([x], [y], s=150 if n == "brain" else 90, color=INK if n == "brain" else GREY, edgecolors=WHITE, linewidths=2, zorder=4)
            ax.text(x * 1.13 + (.02 if x > .1 else -.02 if x < -.1 else 0), y * 1.16, NODE[n], ha="left" if x > .1 else "right" if x < -.1 else "center", va="center" if abs(y) < .9 else "bottom" if y > 0 else "top", fontsize=11, fontweight="bold" if n == "brain" else "normal")
        fig.text(left + .235, low + .362, name, ha="center", fontsize=12.5, fontweight="bold", color=INK)
    key(fig, .015)
    heading(fig, *t["real"], .975)
    fig.savefig(out / "real488.png", dpi=170)


def regions(a, out, t):
    """D: each marker beside the seven measures."""
    sets, fig = {"FreeSurfer": "measured brain values (FreeSurfer)", **FAMILY}, plt.figure(figsize=(12.6, 9.2))
    for i, (k, name) in enumerate(sets.items()):
        left, low = .16 + (i % 2) * .5, .505 - (i // 2) * .425
        ax = fig.add_axes([left, low, .195, .325])
        ax.set(xlim=(-.02, 1.02), ylim=(-.5, 6.5))
        ax.axis("off")
        y0, y1 = np.linspace(5.6, .4, 5), np.linspace(6, 0, 7)
        for j, m in enumerate(MARKER):
            for h in range(7):
                line(ax, (0, y0[j]), (1, y1[h]), a["D"][m][k][h])
        ax.scatter([0] * 5, y0, s=80, color=GREY, edgecolors=WHITE, linewidths=2, zorder=4, clip_on=False)
        ax.scatter([1] * 7, y1, s=80, color=INK, edgecolors=WHITE, linewidths=2, zorder=4, clip_on=False)
        [ax.text(-.07, y, n, ha="right", va="center") for y, n in zip(y0, MARKER.values())]
        [ax.text(1.07, y, n, ha="left", va="center") for y, n in zip(y1, SEVEN)]
        fig.text(left + .0975, low + .335, name, ha="center", fontsize=12.5, fontweight="bold")
    key(fig, .012)
    heading(fig, *t["regions"], .982)
    fig.savefig(out / "regions488.png", dpi=170)


if __name__ == "__main__":
    a, r, out = json.loads(Path(sys.argv[1]).read_text()), json.loads(Path(sys.argv[2]).read_text()), Path(sys.argv[3])
    n = a["C2"]["people"]
    t = {"known": ("Graphs whose true links are known", "400 made-up studies on the brain measures of people no network saw. Bars: 95% interval. Small dots: the three trained copies."),
         "real": ("Real graph: blood markers, cognition and the whole code as one brain node", f"{n} people no network saw. A line: the PC method keeps a link that the other variables don't explain. Lines have no direction."),
         "regions": ("Which brain measure is each marker linked to?", "Seven brain measures as read from each code, against the measured values. Lines: links that the PC method keeps in 400 random subsets of people no network saw.")}
    if len(sys.argv) > 4:
        t |= {k: tuple(v) for k, v in json.loads(Path(sys.argv[4]).read_text()).items()}
    out.mkdir(parents=True, exist_ok=True)
    known(a, r, out, t), real(a, out, t), regions(a, out, t)
    print("three pictures in", out)
