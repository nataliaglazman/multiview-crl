"""The spot in the 1,000 newly drawn people of the studies, 128 numbers, each network by itself (saved codes only).   py26.sh fresh128.py x"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import score34 as Q

B = Q.C / "stage418/bends"
CON, AUTO = [f"contrastive128 {s}" for s in (6, 7, 8)], ["strong128 6", "strong128 7", "strong128 crossed 6"]


def main():
    codes, own = {}, None
    for f in ("U2_pack1_plain.npz", "U2_pack3_plain.npz", "U2_pack4_plain.npz"):
        with np.load(B / f) as d:
            assert own is None or np.array_equal(own, d["own"])
            own, names = d["own"], [str(n) for n in d["names"]]
            codes |= {k: d[k] for k in d.files if k.rsplit("|", 1)[0] in CON + AUTO}
    i, jobs = 3, {f"{n}|{t}": (codes[f"{n}|{t}"], own) for n in CON + AUTO for t in Q.SCANS}
    print(names, own.shape, "column", names[i])
    with ProcessPoolExecutor(4) as pool:
        got = dict(zip(jobs, pool.map(Q.told, jobs.values())))
    rest = [j for j in range(8) if j != i]
    r = {n: [got[f"{n}|{t}"][0] for t in Q.SCANS] for n in CON + AUTO}
    lines = [f"{n}: spot T1 {a[i]:.3f}, FLAIR {b[i]:.3f}; seven others T1 {a[rest].mean():.3f}, FLAIR {b[rest].mean():.3f}" for n, (a, b) in r.items()]
    cloud = {k: Q.drawn(y[:, i], p[:, i]) for k, (_, y, p) in got.items()}
    for a in AUTO:
        good = []
        for c in CON:
            gap = min(x[i] for x in r[c]) - min(x[i] for x in r[a])
            d = np.min([cloud[f"{c}|{t}"] for t in Q.SCANS], 0) - np.min([cloud[f"{a}|{t}"] for t in Q.SCANS], 0)
            low, high = np.percentile(d, (2.5, 97.5))
            good.append(gap >= .15 and low > 0)
            each = "; ".join("{} {:+.3f} [{:+.3f}, {:+.3f}]".format(t, r[c][v][i] - r[a][v][i], *np.percentile(cloud[f"{c}|{t}"] - cloud[f"{a}|{t}"], (2.5, 97.5))) for v, t in enumerate(Q.SCANS))
            lines.append(f"{c} minus {a}: weaker scan {gap:+.3f} [{low:+.3f}, {high:+.3f}]; {each}")
        lines.append(f"  against {a}: {'MET' if all(good) else 'NOT MET'} ({sum(good)} of 3)")
    (Q.S / "fresh128.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
