"""Descriptive look at quick check Q's file (group results only): which measures each model leads on, one scan vs both."""
import json
import numpy as np
from both304 import word
d = json.load(open("result.json"))
for t in ("whole", "own", "wmh"):
    r = d[t]; n = r["names"]
    print(f"\n== {t}: {len(n)} measures, {r['held']} held out")
    for h in ("one", "T1", "FLAIR", "both"):
        q = r[h]; w = [word(a, b, c) for a, b, c in zip(q["delta"], q["lo"], q["hi"])]
        R, A, I = (np.array(q[k]) for k in ("R", "A", "image"))
        print(f"{h:5s} contrastive leads on {w.count('the lead holds'):3d}, autoencoder on {w.count('the lead reverses'):3d}, "
              f"neither {w.count('no clear difference'):3d}; read at .10 or more: contrastive {(R>=.1).sum()}, autoencoder {(A>=.1).sum()}, image {(I>=.1).sum()}")
        if h in ("one", "both"):
            for x in ("the lead holds", "the lead reverses"):
                k = [j for j, y in enumerate(w) if y == x]; k.sort(key=lambda j: -abs(q["delta"][j]))
                print("       ", x, [(n[j], round(q["R"][j], 2), round(q["A"][j], 2), f"{q['delta'][j]:+.2f}") for j in k[:9]])
    if t != "wmh":
        best = {c: np.maximum.reduce([np.array(r[h][c]) for h in ("T1", "FLAIR", "both")]) for c in ("R", "A", "image")}
        k = np.array([m >= .1 for m in np.maximum(np.array(r["one"]["R"]), np.array(r["one"]["A"]))])
        print("each model's best of T1 / FLAIR / both, mean over all measures: ", {c: round(float(v.mean()), 4) for c, v in best.items()})
        for h in ("T1", "FLAIR", "both"):
            print(f"   mean over all {len(n)} measures, {h}: contrastive {np.mean(r[h]['R']):.4f}, autoencoder {np.mean(r[h]['A']):.4f}, image {np.mean(r[h]['image']):.4f}; "
                  f"readable {r[h]['mean']['R']:.4f}, {r[h]['mean']['A']:.4f}, {r[h]['mean']['image']:.4f}, delta {r[h]['mean']['delta']:+.4f} [{r[h]['mean']['lo']:+.4f}, {r[h]['mean']['hi']:+.4f}]")
        for c in ("R", "A"):
            g = r[f"gain_{c}"]; print(f"   second scan, {c}: helps {sum(x > 0 for x in g['lo'])} measures clearly, hurts {sum(x < 0 for x in g['hi'])}")
