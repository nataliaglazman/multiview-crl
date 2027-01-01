"""Attempt 33's rules 2 and 4 from saved readings, and best saved steps. Partners: new_128 of stage 413, read here with the usual reader."""
import json, os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
sys.argv = ["score34.py", "none"]
import numpy as np
import score34 as Q
S = Q.S
names, own = Q.W.truth(); i = names.index("spot")
c = np.load(S / "cache34.npz")
def main():
    jobs = {}
    for s in (6, 7):
        with np.load(S / f"codes/new_128_{s}_course.npz") as h:
            for v, t in enumerate(Q.SCANS): jobs[s, t] = h["test_20000"][v], own
    with ProcessPoolExecutor(4) as pool: r = {k: q[0] for k, q in zip(jobs, pool.map(Q.told, jobs.values()))}
    out = ["rule 2: contrastive 128 minus the 128 loudest patterns [95% over people]"]
    for s in (6, 7, 8):
        for t in Q.SCANS:
            a, b = (Q.drawn(c[f"{k}|{t}|y"], c[f"{k}|{t}|p"]) for k in (f"contrastive 128|{s}|20000", "128 loudest patterns|0|20000"))
            d = c[f"contrastive 128|{s}|20000|{t}|r2"][i] - c[f"128 loudest patterns|0|20000|{t}|r2"][i]
            out.append(f"  seed {s} {t}: {d:+.3f} [{np.percentile(a - b, 2.5):+.3f}, {np.percentile(a - b, 97.5):+.3f}]")
    out.append("rule 4: own parts, look-alikes / random partner (difference)")
    low = []
    for s in (6, 7):
        for t in Q.SCANS:
            a, b = c[f"contrastive 128|{s}|20000|{t}|r2"], r[s, t]
            low += [a[j] - b[j] for j in range(8) if j != i]
            out.append(f"  seed {s} {t}: " + ", ".join(f"{n} {x:.3f}/{y:.3f} ({x - y:+.3f})" for n, x, y in zip(names, a, b)))
    out.append(f"  lowest difference of the seven {min(low):+.3f}: rule 4 {'MET' if min(low) >= -.05 else 'NOT MET'}")
    (S / "close33.txt").write_text("\n".join(out) + "\n"); print("\n".join(out))
if __name__ == "__main__": main()
