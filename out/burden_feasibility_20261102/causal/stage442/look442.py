"""A look at the made-up movement on two people of MR-ART chosen beforehand (000103, 000149): still, strong movement as recorded, and made-up movement at full strength.  python look442.py OUT.png"""
import sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, torch
import move442 as M
torch.set_num_threads(2)
P = "/data/natalia/stage439/prep/B_sub-{}_{}_1_t1.npz"
fig, ax = plt.subplots(4, 6, figsize=(18, 12.5))
def rough(x):  # spread of the finest differences inside the brain
    b = x != 0; d = np.diff(x, axis=2)[b[:, :, 1:] & b[:, :, :-1]]; return d.std()
for p, who in enumerate(("000103", "000149")):
    still, strong = (np.load(P.format(who, c))["x"].astype(np.float32) for c in ("standard", "headmotion2"))
    t = torch.from_numpy(still)[None, None].repeat(40, 1, 1, 1, 1)
    many = M.apply(t, M.plan(20, 1, 96, np.random.default_rng(p), still=0, strength=1.0, kind='nods') + M.plan(20, 1, 96, np.random.default_rng(p), still=0, strength=1.0, kind='jumps'))[:, 0].numpy()
    b = still != 0; r = lambda y: np.corrcoef(still[b], y[b])[0, 1]
    made = [r(y) for y in many]
    print(who, "likeness to the still scan: recorded", round(r(strong), 3), "made-up quartiles", np.percentile(made, [10, 25, 50, 75, 90]).round(3), "| roughness still", rough(still).round(3), "recorded", rough(strong).round(3), "made-up", np.percentile([rough(y) for y in many], [25, 50, 75]).round(3))
    for j, (n, v) in enumerate([("still", still), ("strong, recorded", strong)] + [(f"made-up {k}", many[k]) for k in (0, 1, 20, 21)]):
        for q, im in enumerate((v[:, :, 52], v[44, :, :])):
            a = ax[2 * p + q, j]; a.imshow(np.rot90(im), cmap="gray", vmin=-3, vmax=2.5); a.axis("off"); a.set_title(n)
plt.tight_layout(); plt.savefig(sys.argv[1], dpi=65)
