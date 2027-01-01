"""The trial's six new runs: the made-up old ones under the new names."""
import json
import sys
from pathlib import Path

import numpy as np
import score315  # noqa: F401
import score313 as Z

import test338 as T

adni = Path(sys.argv[1])
old, out = Z.paths(adni), adni / "stage338"
for d in ("stops", "exports"):
    (out / d).mkdir(parents=True, exist_ok=True)
for s, was, r, p in zip(T.SEEDS, (42, 1, 2), (10000, 12000, 8000), (4000, 2000, 8000)):  # one own step equal to the partner's
    (out / f"stops/R_s{s}.txt").write_text(f"{r}\n"), (out / f"stops/P_s{s}.txt").write_text(f"{p}\n")
    for t in "RP":
        (out / f"DONE_{t}_s{s}").write_text("DONE\n")
    for kind, source in (("U", "Rstop"), ("R", "R1"), ("Pown", "P1"), ("P", "P1t")):
        net = "aerecon5" if kind[0] == "P" else "aeenc5"
        step = {"U": 0, "R": r, "P": r, "Pown": p}[kind]
        f = out / f"exports/{T.NAME.format(net, s)}{'_untrained' if kind == 'U' else f'_step{step}'}.npz"
        with np.load(old[source][was][0], allow_pickle=True) as d:
            np.savez(f, **{**{k: d[k] for k in d.files if k != "meta"}, "meta": np.array(json.dumps({"step": step}))})
