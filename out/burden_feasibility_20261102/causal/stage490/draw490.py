"""Stage 490: one picture for Natalia from answer.json and extra.json (group numbers only).   python draw490.py ANSWER.json EXTRA.json OUT.png
Left: a code's variance in the agreeing part, and the left-over split by question 2's two guesses. Right: own parts read from FLAIR's agreeing part, and what the left-over adds; beside it the agreeing part against the usual network's whole code."""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

a, extra = (json.load(open(f)) for f in sys.argv[1:3])
KINDS = {"one": "usual contrastive", "detail": "+ fine detail (LD)", "agnostic": "+ agnostic fine detail", "aligned": "alignment built in"}
INK, SOFT, GRID, PAPER = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
STRONG, WEAK, OPEN, ONLY = "#2a78d6", "#9ec5f4", "#d5d4ce", "#eb6834"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK, "axes.edgecolor": GRID, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": INK, "figure.facecolor": PAPER, "axes.facecolor": PAPER})
fig, (l, r) = plt.subplots(1, 2, figsize=(13.2, 4.1), sharey=True, gridspec_kw={"wspace": .1, "width_ratios": [1.15, 1]})
most = max(a[k]["whole"]["own FLAIR"][0] for k in KINDS)
for i, k in enumerate(KINDS):
    s, g = a[k]["left .5"], a[k]["agree .5"]
    v, lo, hi = s["share of the variance"], s["low guess"][0], s["high guess"][0]
    x = 0
    for size, c, ink in ((1 - v, STRONG, "white"), (v * lo, WEAK, INK), (v * (hi - lo), OPEN, INK), (v * (1 - hi), ONLY, INK)):
        l.barh(-i, size, .56, left=x, color=c, edgecolor=PAPER, lw=2)
        if size >= .035:
            l.text(x + size / 2, -i, f"{size:.0%}", ha="center", va="center", fontsize=10.5, color=ink)
        x += size
    kept, lost = g["own FLAIR"][0], max(s["loss, own FLAIR"][0], 0)
    r.barh(-i, kept, .56, color=STRONG, edgecolor=PAPER, lw=2)
    r.barh(-i, lost, .56, left=kept, color=WEAK, edgecolor=PAPER, lw=2)
    if k in extra:
        r.text(kept + lost + most * .025, -i, f"{extra[k]['own FLAIR']['as a share of the usual'][0]:+.0%} vs usual, where they agree", va="center", fontsize=10.5, color=INK)
l.set_yticks([-i for i in range(len(KINDS))], KINDS.values())
l.set(xlim=(0, 1), ylim=(-len(KINDS) + .5, .5), xticks=[])
r.set_xlim(0, most * 1.62)
r.set_xticks([0, .05, .1])
l.set_title("What a code holds\n(share of its variance)", loc="left", fontsize=12, color=INK, pad=10)
r.set_title("Brain detail that both scan types show\n(read from FLAIR, R²)", loc="left", fontsize=12, color=INK, pad=10)
for x in (l, r):
    x.set_axisbelow(True)
    x.tick_params(length=0)
    for q in x.spines.values():
        q.set_visible(False)
r.grid(axis="x", color=GRID, lw=.8)
h = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (STRONG, WEAK, OPEN, ONLY)]
fig.legend(h, ["T1 and FLAIR agree", "agree little, but both show it", "can't tell", "only one scan type shows it"], loc="upper left", bbox_to_anchor=(.118, 1.16), ncol=4, frameon=False, fontsize=11, handlelength=1.1)
fig.savefig(sys.argv[3], dpi=170, bbox_inches="tight")
print("PICTURE", sys.argv[3])
