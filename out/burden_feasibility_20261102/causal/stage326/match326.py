"""Stage 326, described only (no rule reads it): do the long whole-brain runs begin to memorise their 2,000 training people? The matching loss (how well a
person's T1 code finds their FLAIR code among their 31 nearest neighbours; stage 316's function, unchanged) on the 1,000 test people and on the first
1,000 training people, over training. The codes come from stage 316's codes316.py, also unchanged:

    python causal/stage316/codes316.py runs/NAME FOLDER/a10_s16.npz 10000 20000 30000 40000 50000      (stage 267's folder first on PYTHONPATH)
    python causal/stage326/match326.py FOLDER         -> course/match.txt, course/match.json           (from the repository root, PYTHONPATH as stage 316)"""

import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "stage316"))
from score316 import matching_loss  # noqa: E402

out, table = {}, []
for f in sorted(Path(sys.argv[1]).glob("a*_s*.npz")):
    dose, seed = re.fullmatch(r"a(\d+)_s(\d+)", f.stem).groups()
    with np.load(f) as z:
        meta = json.loads(str(z["meta"]))
        assert f"_s326a{dose}_" in meta["source_run"] and str(meta["seed"]) == seed
        out[f.stem] = {side: {k: matching_loss(z[f"{side}_{k}"].astype(np.float64)) for k in meta["steps"]} for side in ("test", "train")}
for dose in sorted({k.split("_")[0] for k in out}, reverse=True):
    runs = {k: v for k, v in out.items() if k.startswith(dose + "_")}
    steps = sorted(int(k) for k in next(iter(runs.values()))["test"])
    table.append(f"scans at {dose[1:]}%, {len(runs)} runs (seeds {' '.join(k.split('_s')[1] for k in runs)}); matching loss, median (lowest to highest)")
    for side, words in (("test", "new people"), ("train", "training people")):
        table.append(f"  {words:16s}" + "  ".join(f"{k // 1000}k {np.median(x):.2f} ({min(x):.2f} to {max(x):.2f})" for k in steps for x in [[r[side][k] for r in runs.values()]]))
    low = [min(steps, key=lambda k: r["test"][k]) for r in runs.values()]
    table.append("  lowest on new people at step " + " ".join(f"{k:,}" for k in low))
(HERE / "course" / "match.json").write_text(json.dumps(out, indent=1) + "\n")
(HERE / "course" / "match.txt").write_text("\n".join(table) + "\n")
print("\n".join(table))
