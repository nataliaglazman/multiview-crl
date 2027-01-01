"""Stage 490, ADDED AFTER READING the answer; no word hangs on it. Group numbers only -> extra.json.   python extra490.py
1. The agreeing part alone of each fine-detail network against the usual network's WHOLE code: is the gain there without anything that the two scan types agree little on?
2. How much of the gain over the usual network sits in the agreeing part.   3. The same for the graphs from FLAIR alone.
Networks with one copy are compared with the usual network's copy of the same seed (42)."""
import json

import numpy as np

import answer490 as R

n = R.Numbers()
out = {}
g = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
for k in ("detail", "agnostic", "aligned"):
    r, same = {}, slice(0, len(R.COPIES[k]))
    for x in ("own", "own, no scanner", "read"):
        for h in ("FLAIR", "T1", "both"):
            usual, whole, agree = n.get("one", "whole", h, x)[same], n.get(k, "whole", h, x), n.get(k, "agree .5", h, x)
            r[f"{x} {h}"] = {"agreeing part - usual whole": R.full(agree - usual, n.over), "as a share of the usual": R.full(agree / usual - 1, n.over), "whole - usual whole": R.full(whole - usual, n.over),
                             "share of the gain in the agreeing part": R.full((agree - usual) / (whole - usual), n.over), "usual, whole, agreeing": [float(q[:, 0].mean()) for q in (usual, whole, agree)]}
    usual, whole, agree = n.get("one", "whole", "FLAIR", "score")[same], n.get(k, "whole", "FLAIR", "score"), n.get(k, "agree .5", "FLAIR", "score")
    r["F1 FLAIR"] = {"agreeing part - usual whole": R.graph_ends(agree - usual), "whole - usual whole": R.graph_ends(whole - usual)}
    spent = n.get(k, "whole", "FLAIR", "score") - agree
    usual_spent = usual - n.get("one", "agree .5", "FLAIR", "score")[same]
    r["F1 FLAIR"]["cost of the cut, more than in the usual network"] = R.graph_ends(spent - usual_spent)
    out[k] = r
    print(R.NAME[k].upper())
    for q in ("own FLAIR", "own both", "own, no scanner FLAIR", "read FLAIR", "read both"):
        v = r[q]
        print(f"  {q}: usual, whole, agreeing {', '.join(f'{x:.3f}' for x in v['usual, whole, agreeing'])}; agreeing - usual {g(v['agreeing part - usual whole'])} ({v['as a share of the usual'][0]:+.0%}); whole - usual {g(v['whole - usual whole'])}; share of the gain {v['share of the gain in the agreeing part'][0]:.2f} [{v['share of the gain in the agreeing part'][1]:.2f}, {v['share of the gain in the agreeing part'][2]:.2f}]")
    print("  F1 FLAIR: " + "; ".join(f"{a} {g(b)}" for a, b in r["F1 FLAIR"].items()))
(R.O / "extra.json").write_text(json.dumps(out, indent=1) + "\n")
