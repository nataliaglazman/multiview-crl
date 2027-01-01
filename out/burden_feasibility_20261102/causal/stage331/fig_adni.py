"""One simulated study on real ADNI scans: the true graph and the graphs found from each code (both scans).   python fig_adni.py LINKS.npz OUT.png [made-up]
The study is chosen by the rule in NOTES.md, written before any link was seen. A line is a link that at least half of the code's runs find (2 of 3).
Links between two brain measures are left out: their truth is not known."""
import sys
import numpy as np
from draw_graph import *
import pc331 as P
N = ["Grey matter", "Ventricles", "Lesion load", "Hippocampus", "Entorhinal thickness", "Thalamus", "Frontal area", "Covariate 1", "Covariate 2", "Covariate 3", "Treatment", "Outcome"]
ROWS = ["Grey matter", "Ventricles", "Lesion load", "Thalamus", "Hippocampus", "Entorhinal thickness", "Frontal area"]
AT = {**{n: (1.9, 9.4 - 1.45 * k) for k, n in enumerate(ROWS)}, "Treatment": (5.7, 6.2), "Outcome": (7.0, 2.7), "Covariate 1": (7.4, 9.4), "Covariate 2": (9.1, 6.6), "Covariate 3": (9.1, .7)}
CODES = (("true", "Measured values"), ("A", "Autoencoder"), ("R", "Contrastive"), ("E", "16 regions"))


def pick(d):
    """The study nearest the averages (and, for the notes, each code's run nearest them)."""
    t, far, own = d["truth"], 0, {}
    for c, _ in CODES:
        f = P.f1(d[f"both_{c}"], t); s = np.stack([f[g][0] for g in ("brain-table", "known")])  # (2 scores, seeds, studies)
        mean = s.mean((1, 2)); far = far + np.abs(s.mean(1) - mean[:, None]).sum(0); own[c] = np.abs(s - mean[:, None, None]).sum(0)
    k = int(np.argmin(np.round(far, 12))); return k, {c: int(np.argmin(np.round(own[c][:, k], 12))) for c in own}, far


if __name__ == "__main__":
    with np.load(sys.argv[1]) as z: d = {k: z[k] for k in z.files}
    k, run, far = pick(d); t = d["truth"][k]; brain = np.arange(12) < 7; hide = brain[:, None] & brain
    print(f"study {k}: total distance {far[k]:.3f} (the next {np.sort(far)[1]:.3f}); runs {run}"); print("true:", [f"{N[i]} -> {N[j]}" for i, j in np.argwhere(t)])
    sk, up = t | t.T, np.triu(np.ones((12, 12), bool), 1) & ~hide
    for c, name in CODES:
        f = d[f"both_{c}"][:, k].mean(0) >= .5; say = lambda m: [f"{N[i]} - {N[j]}" for i, j in np.argwhere(m & up)]
        print(f"{name}: right {(f & sk & up).sum()} of {(sk & up).sum()}; missed {say(~f & sk)}; false {say(f & ~sk)}; links between brain measures {(f & hide).sum() // 2}")
        allf = d[f"both_{c}"]; T = d["truth"] | d["truth"].swapaxes(1, 2); print(f"     over all studies: right {(allf & T & up).sum((-1, -2)).mean():.2f}, missed {(~allf & T & up).sum((-1, -2)).mean():.2f}, false {(allf & ~T & up).sum((-1, -2)).mean():.2f}")
    f, ax = plt.subplots(2, 2, figsize=(11.6, 9.8)); f.subplots_adjust(left=.02, right=.98, top=.95, bottom=.065, wspace=.05, hspace=.13)
    for a, (title, g) in zip(ax.ravel(), (("True graph", None), *((name, (d[f"both_{c}"][:, k].mean(0) >= .5) & ~hide) for c, name in CODES if c != "true"))): panel(a, title, N, AT, t, g, size=13)
    key(f, bbox_to_anchor=(.5, 0))
    if len(sys.argv) > 3: f.text(.5, .5, "MADE-UP PEOPLE", ha="center", fontsize=40, color="#dddddd")
    f.savefig(sys.argv[2], dpi=200)
