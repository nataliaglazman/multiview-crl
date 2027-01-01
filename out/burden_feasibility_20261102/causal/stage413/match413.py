"""Described, asked for by the coordinator (29 Dec 06:09 GMT): the match in the 1,000 new people at each kept step, beside the spot. stage 398's own loss function on the saved codes."""
import sys
from pathlib import Path
import numpy as np
S = Path(__file__).resolve().parent
sys.path[:0] = [str(S.parent / "stage398"), str(S.parent / "stage326"), str(S.parent.parent), str(S.parents[3])]
import json, inspect, textwrap
import score398 as P

d = json.loads((S / "scores.json").read_text()); i = d["names"].index("spot"); lines = ["the match in 1,000 new people by training step: held-out loss / right partner of 32 / nearest of all 1,000 | the spot T1 / FLAIR"]
def nearest(a, b):
    z = [(x - x.mean(0)) / (x.std(0) + 1e-6) for x in (a, b)]
    z = [x / np.linalg.norm(x, axis=1, keepdims=True) for x in z]
    s = z[0] @ z[1].T
    return float(((s.argmax(1) == np.arange(len(s))).mean() + (s.argmax(0) == np.arange(len(s))).mean()) / 2)
for k, r in d["runs"].items():
    kind, c, s = ("new" if k.startswith("turned") else "old"), k.split(", ")[1].split()[0], k.rsplit(" ", 1)[1]
    with np.load(S / f"codes/{kind}_{c}_{s}_course.npz") as h:
        for t in (2000, 4000, 8000, 12000, 16000, 20000):
            x = h[f"test_{t}"]
            m = P.matching(x, x)
            lines.append(f"{k}, step {t:,}: {m['held-out loss']:.4f} / {m['right of 32, new people']:.4f} / {nearest(*x.astype(float)):.3f} | {r[f'step {t}']['T1'][i]:.2f} / {r[f'step {t}']['FLAIR'][i]:.2f}" + (f"   (stage's own at the end {r['matching']['held-out loss']:.4f})" if t == 20000 else ""))
(S / "match_steps.txt").write_text("\n".join(lines) + "\n"); print("\n".join(lines))
