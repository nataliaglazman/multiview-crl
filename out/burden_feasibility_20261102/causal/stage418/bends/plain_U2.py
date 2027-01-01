"""Parts U2 and U3, for the graphs and the R2 column only: the codes on their OWN numbers. The studies use one scale for the whole code, so a turn of the axes changes nothing there (checked: 4e-09);
the usual reader and the graph program scale every number by itself, so turned codes give other readings.   python plain_U2.py"""
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import study_U2 as U

def main():
    raw = {(n, t): b[v] for n, (a, b) in U.networks().items() for v, t in enumerate(U.SCANS)} | {k: b for k, (a, b) in U.lines().items()}
    with np.load(U.S / "U2_pack1.npz") as d:
        rest = {k: d[k] for k in ("z", "own", "adj", "names", "wide")}
        for (n, t), b in raw.items():   # the same people and codes: all distances between people are the same
            q = d[f"{n}|{t}"].astype(float)[:60]; p = b[:60].astype(float)
            far = lambda x: ((x[:, None] - x[None]) ** 2).sum(-1)
            if np.abs(far(q) - far(p)).max() > 1e-3 * far(p).max(): raise SystemExit(f"A CHECK FAILS: {n} {t}")
    import sys
    sys.path[:0] = [str(U.C / f"stage{k}") for k in (413, 326, 302, 296, 278)]
    import wide413
    with ProcessPoolExecutor(4) as pool:
        r2 = {f"{n}|{t}": r[0] for (n, t), r in zip(raw, pool.map(wide413.read, [(x, rest["own"][:, [3]]) for x in raw.values()]))}
    was = json.loads((U.C / "stage413/fresh30.json").read_text())["reads"]
    print({k: round(v, 3) for k, v in r2.items()})
    gap = max(abs(r2[f"{a} {s}|{t}"] - was[f"{b} {s} {t}"][3]) for a, b in (("alike", "look-alikes"), ("random", "random")) for s in (6, 7, 8) for t in U.SCANS)
    print("against attempt 30's readings in the same people, largest gap", gap)
    if gap > 2e-2: raise SystemExit("A CHECK FAILS: other readings")
    np.savez_compressed(U.S / "U2_pack1_plain.npz", **rest, r2=json.dumps(r2), **{f"{n}|{t}": x.astype(np.float32) for (n, t), x in raw.items()})
    print("PLAIN DONE", flush=True)

if __name__ == "__main__":
    main()
