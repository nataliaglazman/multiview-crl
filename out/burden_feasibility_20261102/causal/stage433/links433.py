"""Stage 433, for the figures: the graphs of bio433.py drawn once more from its saved readings, with every link counted. Nothing is scored anew: the job stops unless the saved scores and shares come out again.
Group counts only.   python links433.py O OUT.json"""
import json
import sys
from pathlib import Path

import numpy as np

import bio433 as B

O, OUT = Path(sys.argv[1]), Path(sys.argv[2])
G, P, G4 = B.G, B.P, B.G4
p, m = G4.measured(O)
c, n = B.cohort(O), int(p.held.sum())
z, truth = P.draw(m, p.held, range(G.STUDIES))
true = (truth | truth.swapaxes(1, 2))[:, :7, 7:]
i, j = np.triu_indices(7, 1)
place, far = {r: q for q, r in enumerate(c["rows"].tolist())}, 0.0
out = {"nodes": list(G.NODES), "pairs among the seven": [f"{list(G.NODES)[a]} - {list(G.NODES)[b]}" for a, b in zip(i, j)], "test": {}, "markers": {}}
for k in ["true", *B.MAIN]:
    test, marker = [], {}
    for name in ["true"] if k == "true" else [f"{k}{s}" for s in B.SEEDS]:
        x = m if name == "true" else np.load(O / f"seven/{name}.npy")
        links = P.links_of(np.ones((1, n)), x[p.held], z)
        score = P.f1(links, truth)["brain-table"]
        with np.load(O / f"parts/{name}_side.npz") as d:
            far = max(far, abs(score[0].mean() - d["score"][0]), abs(score[2].mean() - d["false"]))
        extra = links[0][:, :7, 7:] & ~true
        test.append([extra.any(2).mean(0), extra[:, :, 3:].any(2).mean(0), extra[:, :, :3].any(2).mean(0), extra.sum(2).mean(0)])
        for q, mark in enumerate(B.MARKERS):
            at = np.array([a for a, r in enumerate(p.rows.tolist()) if r in place and np.isfinite(c["y"][place[r], q]) and p.held[a]])
            mine = np.array([place[r] for r in p.rows[at].tolist()])
            w = P.subsets(len(at), round(G.KEEP * len(at)), G.SUBSETS)
            for adjust, given in (("as in the paper", None), ("age and sex out", B.design(c, mine, "base"))):
                s = B.skeleton(np.column_stack([x[at], B.normal(c["y"][mine, q])]), w, given)
                with np.load(O / f"seven/node_{name}_{mark}.npz") as d:
                    far = max(far, float(np.abs(s[:, :7, 7].mean(0) - d[f"new|{adjust}|share"]).max()))
                marker.setdefault(f"{mark}|{adjust}", []).append(s[:, i, j].mean(0))
    t = np.mean(test, 0).round(4).tolist()
    out["test"][k] = {"any false link": t[0], "false link to treatment or outcome": t[1], "false link to a table variable": t[2], "false links a study": t[3]}
    out["markers"][k] = {a: np.mean(v, 0).round(4).tolist() for a, v in marker.items()}
    print(k, flush=True)
if far > 1e-9:
    raise SystemExit(f"the saved numbers do not come out again: {far:.1e}")
out["saved numbers come out again within"] = far
OUT.write_text(json.dumps(out, indent=1))
print("LINKS DONE", far, flush=True)
