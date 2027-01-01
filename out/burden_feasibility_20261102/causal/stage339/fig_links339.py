"""One simulated study at 1 mm: the true graph and the graphs found from each code (T1 and FLAIR together). Stage 331's rule and drawing (fig_adni.pick, draw_graph.panel), unchanged; only the font and
the heading are new.   PYTHONPATH=../stage331:<repository root> python fig_links339.py out/links339.npz out/study339.png"""
import sys

import numpy as np

import draw_graph as D
import fig_adni as F
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "Liberation Sans"  # this PC has no Arial
with np.load(sys.argv[1]) as z:
    d = {k: z[k] for k in z.files}
k, run, far = F.pick(d)
truth, brain = d["truth"][k], np.arange(12) < 7
hide = brain[:, None] & brain
link, up = truth | truth.T, np.triu(np.ones((12, 12), bool), 1) & ~hide
print(f"study {k}: distance {far[k]:.3f} (the next {np.sort(far)[1]:.3f}); true: " + "; ".join(f"{F.N[i]} -> {F.N[j]}" for i, j in np.argwhere(truth)))
say = lambda m: [f"{F.N[i]} - {F.N[j]}" for i, j in np.argwhere(m & up)]
for c, name in F.CODES:
    runs = d[f"both_{c}"][:, k]
    f = runs.mean(0) >= 0.5
    print(f"{name}: missed {say(~f & link)}; false {say(f & ~link)}; runs that find each brain link: " + ", ".join(f"{F.N[i]} {int(runs[:, i, j].sum())} of {len(runs)}" for i, j in np.argwhere(truth & brain[:, None])))
fig, ax = plt.subplots(2, 2, figsize=(11.6, 10.6))
fig.subplots_adjust(left=0.02, right=0.98, top=0.875, bottom=0.06, wspace=0.05, hspace=0.13)
fig.text(0.5, 0.965, "One example study at 1 mm", ha="center", va="center", fontsize=19, fontweight="bold", color=D.INK)
fig.text(0.5, 0.932, "Only links from the brain measures (left side of each graph) count in the score", ha="center", va="center", fontsize=13.5, color="#555555")
names = {"A": "Autoencoder, trained as long", "R": "Contrastive", "E": "16 regions"}
for a, (title, g) in zip(ax.ravel(), [("True graph", None)] + [(names[c], (d[f"both_{c}"][:, k].mean(0) >= 0.5) & ~hide) for c in "ARE"]):
    D.panel(a, title, F.N, F.AT, truth, g, bend={("Thalamus", "Covariate 2"): 0.22}, size=13)  # around the name "Treatment"
D.key(fig, bbox_to_anchor=(0.5, 0))
fig.savefig(sys.argv[2], dpi=200)
