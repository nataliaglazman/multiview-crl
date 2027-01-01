"""Stage 341: the pilot's rule. python pilot341.py  -> out/pilot.txt, out/pilot.json"""
import json

import numpy as np

import run341 as R
from rules341 import held

FACTORS = ("hill", "sun", "house", "tree", "cloud", "boat", "disc", "stripes")


def reads(name, step):
    d = np.load(R.RUNS / name / "reads.npz")
    return d["r2"][d["steps"].tolist().index(step)]   # run x look x factor


if __name__ == "__main__":
    lines, ok = [], True
    for goal in ("match", "rebuild"):
        best = [max(held(reads(f"pilot_{goal}_full", s)[:, :, j]) for s in (20000, 50000)) for j in range(8)]
        r = reads(f"pilot_{goal}_full", 50000).min(1)
        lines.append(f"{goal}: held in how many of 3: " + ", ".join(f"{f} {n}" for f, n in zip(FACTORS, best)) + "; median at 50,000: " + " ".join(f"{v:.2f}" for v in np.median(r, 0)))
        if goal == "match":
            ok &= min(best) == 3
    for name in R.SETS[1:]:
        j = FACTORS.index(name[:-2])
        r = reads(f"pilot_labels_{name}", 50000)[0, :, j]
        ok &= bool(r.min() >= .60)
        lines.append(f"twin, {name}: painted {r[0]:.2f}, ink {r[1]:.2f}")
    seconds = {n: json.loads((R.RUNS / n / "run.json").read_text())["seconds"] for n, *_ in R.calls("pilot")}
    lines += [f"seconds: {seconds}", f"the pilot {'passes' if ok else 'DOES NOT PASS'}"]
    (R.HERE / "out").mkdir(exist_ok=True)
    (R.HERE / "out/pilot.txt").write_text("\n".join(lines) + "\n")
    (R.HERE / "out/pilot.json").write_text(json.dumps(dict(passes=bool(ok), seconds=seconds)))
    print("\n".join(lines))
