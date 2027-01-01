"""Validate 1 mm trainer parity and reduce the logs to aggregate diagnostics."""
import json
import sys
from pathlib import Path

import numpy as np


def check(arm, seed, report, partner, log, out, steps):
    m, p = [json.loads(Path(f).read_text()) for f in (report, partner)]
    keep = lambda x: {k: str(v) for k, v in x["args"].items() if k not in ("small_matches", "out")}
    if keep(m) != keep(p):
        raise ValueError({k: (v, keep(p).get(k)) for k,v in keep(m).items() if keep(p).get(k) != v})
    a = m["args"]
    if str(a["seed"]) != seed or not a["small_matches"].startswith(f"independent second movement, {arm}, "):
        raise ValueError("wrong settings")
    first = lambda z: z["history"][0]["heldout"]["heldout_loss"]
    if abs(first(m)-first(p)) > .002:
        raise ValueError("start differs")
    if arm == "auto" and abs(m["history"][0]["heldout_recon"] - p["history"][0]["heldout_recon"]) > .002:
        raise ValueError("reconstruction start differs")
    rows = [dict(step=r["step"], heldout_loss=r["heldout"]["heldout_loss"], small=r["small"],
                 recon=r.get("heldout_recon")) for r in m["history"]]
    if [r["step"] for r in rows] != [i * (int(steps)//10) for i in range(11)]:
        raise ValueError("incomplete history")
    if any(r["small"]["weight now"] <= 0 for r in rows[1:]):
        raise ValueError("local weights")
    lines = Path(log).read_text().splitlines()
    if not any(line.startswith("step ") and line.split()[1:3] == [steps,"global"] and "small" in line for line in lines):
        raise ValueError("final loss missing")
    if arm == "auto":
        ratios = {int(l.split()[1]): list(map(float, l.split()[2:])) for l in lines if l.startswith("ratio462 ")}
        if sorted(ratios) != [1, *range(50,int(steps)+1,50)] or not np.isfinite(list(ratios.values())).all():
            raise ValueError("missing gradient measurements")
    Path(out).write_text(json.dumps(dict(seed=int(seed), curve=rows), allow_nan=False))
    print("CHECKS PASS", arm, seed, rows[-1]["small"]["validation"]["right"])


if __name__ == "__main__":
    check(*sys.argv[1:])
