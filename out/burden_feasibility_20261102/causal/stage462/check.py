"""Check 2 mm controls against stage 420's independent second movement and final exports."""
import json
import sys
from pathlib import Path

import numpy as np


def check(curve, ref, path, arm, steps):
    lines = Path(path).read_text().splitlines()
    c = json.loads(Path(curve).read_text())["curve"]
    r = json.loads(Path(ref).read_text())
    if r["args"]["small_matches"] != "own scan, second look, weight 4.0":
        raise ValueError("wrong reference")
    if abs(c[0]["heldout_loss"] - r["history"][0]["heldout"]["heldout_loss"]) > .002:
        raise ValueError("different encoder start")
    for k in ("training", "validation"):
        if abs(c[0]["small"][k]["loss"] - r["history"][0]["small"][k]["loss"]) > .002:
            raise ValueError("different local start")
    for z in c[1:]:
        a = z["small"]["weight now"]
        if not np.isfinite(a) or a <= 0 or (arm == "local" and a != 4):
            raise ValueError("bad local weight")
        if (arm == "auto") != (z["heldout_recon"] is not None):
            raise ValueError("wrong reconstruction")
    ratios = {int(x.split()[1]): list(map(float, x.split()[2:])) for x in lines if x.startswith("ratio462 ")}
    if arm == "auto":
        expected = [1, *range(50, int(steps)+1, 50)]
        if sorted(ratios) != expected:
            raise ValueError("missing gradient ratios")
        a, b = np.array([ratios[i] for i in expected]).T
        if not (np.isfinite(b).all() and (b > 0).all() and np.isclose(a[0], b[0], rtol=1e-4)):
            raise ValueError("gradient adjustment failed")
        print("target and achieved geometric mean ratios", *np.exp(np.log([a, b]).mean(1)))
    elif ratios:
        raise ValueError("global objective for local-only control")
    if not any(x.startswith("early462 ") for x in lines):
        raise ValueError("no early gradient record")
    print("START AND GRADIENT CHECKS PASS")


def exported(file, steps):
    with np.load(file) as z:
        m = json.loads(str(z["meta"]))
        if m["step"] != int(steps) or not m["run"].startswith(Path(file).stem):
            raise ValueError("wrong export")
        for split in ("train", "val", "test"):
            x = z["code_" + split]
            if x.shape[0] != 2 or x.shape[2] != 512 or not np.isfinite(x).all():
                raise ValueError("wrong code")
    print("EXPORT PASSES")


if __name__ == "__main__":
    (exported if len(sys.argv) == 3 else check)(*sys.argv[1:])
