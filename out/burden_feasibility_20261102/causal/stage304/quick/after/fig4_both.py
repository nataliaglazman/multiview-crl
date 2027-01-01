"""Does Figure 4's pattern (faint measures go unread) hold with both scans? FreeSurfer measures only, group results."""
import csv, json, math
import numpy as np
d = json.load(open("result.json"))
def fit(x, y):
    b0 = b1 = 0.; xs = (x - .1) / .05
    for _ in range(80):
        p = 1 / (1 + np.exp(-np.clip(b0 + b1 * xs, -30, 30))); w = p * (1 - p) + 1e-9
        g0, g1 = (y - p).sum(), ((y - p) * xs).sum() - .01 * b1
        h00, h01, h11 = w.sum(), (w * xs).sum(), (w * xs * xs).sum() + .01
        D = h00 * h11 - h01 * h01; s0, s1 = (h11 * g0 - h01 * g1) / D, (h00 * g1 - h01 * g0) / D
        b0 += s0; b1 += s1
        if abs(s0) + abs(s1) < 1e-9: break
    return .1 - .05 * b0 / b1
fam = {}
for r in csv.DictReader(open("../../adni/features.csv")): fam[r["family"]] = fam.get(r["family"], 0) + 1
print("Figure 4's measures by family:", fam)
E = [-9, .025, .05, .075, .10, .15, .20, .30, 9]
for h in ("one", "both"):
    X = {k: np.concatenate([d[t][h][k] for t in ("whole", "own")]) for k in ("R", "A", "image")}
    x = X["image"]; print(f"\n{h}: visibility = what the image's 64 patterns read with the same scans; {len(x)} measures")
    print("   visibility      n   read by contrastive / autoencoder (R2 .10 or more)")
    for a, b in zip(E, E[1:]):
        s = (x >= a) & (x < b); n = s.sum()
        print(f"   {a:>6} to {b:<5} {n:4d}   {100*(X['R'][s]>=.1).mean():5.0f}%  {100*(X['A'][s]>=.1).mean():5.0f}%")
    hp = {k: fit(x, (X[k] >= .1).astype(float)) for k in ("R", "A")}
    rng = np.random.default_rng(0); D = []
    for _ in range(400):
        i = rng.integers(0, len(x), len(x)); D.append(fit(x[i], (X["A"][i] >= .1).astype(float)) - fit(x[i], (X["R"][i] >= .1).astype(float)))
    print("   half-point: contrastive %.3f, autoencoder %.3f; difference %+.3f [%+.3f, %+.3f] over resampled measures" % (hp["R"], hp["A"], hp["A"] - hp["R"], *np.percentile(D, [2.5, 97.5])))
    print("   rank correlation of visibility with what is read: contrastive %.2f, autoencoder %.2f" % tuple(np.corrcoef(np.argsort(np.argsort(x)), np.argsort(np.argsort(X[k])))[0, 1] for k in ("R", "A")))
    print("   read only by contrastive %d, only by autoencoder %d" % (((X["R"] >= .1) & (X["A"] < .1)).sum(), ((X["A"] >= .1) & (X["R"] < .1)).sum()))
