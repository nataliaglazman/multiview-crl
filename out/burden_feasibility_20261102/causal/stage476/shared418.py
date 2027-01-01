"""Stage 418, attempt 24, version "shared" (rules: RULES_L9.md): a straight line from one scan's 256 local-detail patterns to the other scan's, fitted once on the 1,121 unmoved training scans. Processor only.
  python shared418.py --adni A --targets targets_local.npz --out shared_local.npz
Prints how well the line guesses the other scan's patterns in the 272 new people (group numbers only). The file holds the two lines, no person's values."""
import argparse
import json
from pathlib import Path

import numpy as np

PENALTIES = 10.0 ** np.arange(-1, 6.01, .25)


def line(x, y, penalties=PENALTIES):
    """Ridge with a free intercept, one penalty for all patterns with the smallest leave-one-out error."""
    mx, my = x.mean(0), y.mean(0)
    u, s, vt = np.linalg.svd(x - mx, full_matrices=False)
    uy, errors = u.T @ (y - my), []
    for a in penalties:
        shrink = s**2 / (s**2 + a)
        hat = 1 / len(x) + (u**2) @ shrink
        errors.append(float((((y - my - u @ (shrink[:, None] * uy)) / (1 - hat)[:, None]) ** 2).mean()))
    a = penalties[int(np.argmin(errors))]
    w = vt.T @ ((s / (s**2 + a))[:, None] * uy)
    return w, my - mx @ w, float(a), errors


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--targets", type=Path, required=True)
    q.add_argument("--out", type=Path, required=True)
    a = q.parse_args()
    with np.load(a.targets) as d:
        train, rest, ids = d["train"].astype(float), d["rest"].astype(float), str(d["ids"])
    with np.load(a.adni / "stage384/local/people.npz") as d:   # stage 384's people, as in every reading
        new, half = d["rows"][d["held"]], train.shape[1] // 2
    if new.min() < len(train) or len(new) != 272 and len(train) == 1121:
        raise SystemExit("REFUSED: not the 272 new people")
    new = rest[new - len(train)]
    fixed, told = {"ids": ids}, {}
    for v, name in enumerate(("T1 to FLAIR", "FLAIR to T1")):
        x, y = (slice(v * half, (v + 1) * half), slice((1 - v) * half, (2 - v) * half))
        w, b, penalty, errors = line(train[:, x], train[:, y])
        guess, seen = new[:, x] @ w + b, new[:, y]
        r2 = 1 - ((seen - guess) ** 2).sum(0) / ((seen - seen.mean(0)) ** 2).sum(0)
        own = train[:, x] @ w + b
        scale = float(np.sqrt(own.var(0).mean()))
        spread = own.std(0) / scale
        told[name] = {"penalty": penalty, "at the edge": penalty in (PENALTIES[0], PENALTIES[-1]), "R2 in training people, left out": 1 - min(errors) / float(train[:, y].var(0).mean()),
                      "R2 in new people, all": float(r2.mean()), "loudest 10": float(r2[:10].mean()), "loudest 50": float(r2[:50].mean()), "highest": float(r2.max()), "patterns above .1": int((r2 > .1).sum()),
                      "one number": scale, "spread of the targets, lowest, middle, highest": [float(k) for k in (spread.min(), np.median(spread), spread.max())],
                      "directions that hold 90% of the targets": int(np.searchsorted(np.cumsum(np.linalg.svd(own - own.mean(0), compute_uv=False) ** 2) / ((own - own.mean(0)) ** 2).sum(), .9) + 1)}
        fixed |= {f"w_{v}": (w / scale).astype(np.float32), f"b_{v}": (b / scale).astype(np.float32)}
    made = a.out.with_name(f".{a.out.name}")
    np.savez(made, **fixed)
    made.rename(a.out)
    print(json.dumps(told, indent=1) + "\nSHARED DONE", flush=True)
