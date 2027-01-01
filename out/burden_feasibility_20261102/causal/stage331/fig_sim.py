"""One simulated study: the true causal graph and the graphs found from each model's code. The study is the one whose scores are nearest the averages.
A line is a link that at least half of the model's ten runs find."""
import numpy as np
from draw_graph import *
N = ["Brain size", "Ventricles", "Lesion burden", "Cortical thickness", "Temporal lobe", "Left-right", "Sulcal width", "Covariate 1", "Covariate 2", "Covariate 3", "Covariate 4", "Covariate 5", "Treatment", "Outcome"]
AT = {"Brain size": (2.2, 9.5), "Ventricles": (.9, 7.4), "Cortical thickness": (4.1, 7.4), "Lesion burden": (.9, 5.0), "Temporal lobe": (2.2, 3.2), "Sulcal width": (2.2, .6), "Covariate 5": (.5, 1.75),
      "Covariate 4": (7.6, 9.2), "Left-right": (4.9, .6), "Treatment": (6.3, 3.0), "Outcome": (9.0, 5.0), "Covariate 1": (7.4, .6), "Covariate 2": (9.0, 2.2), "Covariate 3": (9.0, 7.6)}
d = np.load("sim_graphs.npz"); names = [str(x) for x in d["names"]]; s = 35; t = d["truth"][s]; g = lambda m: d["found"][[k for k, n in enumerate(names) if n.startswith(m)], s].mean(0) >= .5
f, ax = plt.subplots(1, 3, figsize=(15.5, 5.6)); f.subplots_adjust(left=.02, right=.985, top=.9, bottom=.1, wspace=.07)
for a, (title, found) in zip(ax, (("True graph", None), ("Autoencoder", g("autoencoder")), ("Contrastive", g("contrastive")))): panel(a, title, N, AT, t, found)
key(f, bbox_to_anchor=(.5, 0)); f.savefig("graph_sim.png", dpi=200)
i = lambda m: [k for k, n in enumerate(names) if n.startswith(m)]
T = (d["truth"] | d["truth"].swapaxes(1, 2)).astype(bool); up = np.triu(np.ones((14, 14), bool), 1)
for m in ("true", "autoencoder", "contrastive"):
    F = d["found"][i(m)].astype(bool); print(m, "of 15 true links, found %.1f; missed %.1f; false %.1f" % ((F & T & up).sum((2, 3)).mean(), (~F & T & up).sum((2, 3)).mean(), (F & ~T & up).sum((2, 3)).mean()))
q = (t | t.T).astype(bool)
for m in ("true", "autoencoder", "contrastive"):
    b = g(m); w = lambda x: [f"{N[a]} - {N[c]}" for a, c in np.argwhere(x & up)]; print("study 35,", m, "right", int((b & q & up).sum()), "missed", w(~b & q), "false", w(b & ~q))
