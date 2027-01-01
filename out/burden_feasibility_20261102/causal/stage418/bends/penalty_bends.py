"""bends/RULES_AA2.md.   python penalty_bends.py OUT A JOBS      Group averages only; saved networks and codes only."""
import sys
from pathlib import Path

import numpy as np
import scanner_bends as Z

GRIDS = {"41 penalties, as part AA": np.logspace(-9, 1, 41), "two smaller ones added": np.logspace(-9.5, 1, 43)}


def line(x, y, new, grid):
    """scanner_bends.line with the grid given; how often the smallest penalty won."""
    m, s = x.mean(0), x.std(0)
    on = s > 1e-6 * max(s.max(), 1e-30)
    x, new = (np.clip((q[:, on] - m[on]) / s[on], -20, 20) for q in (x, new))
    m, c, n = x.mean(0), y.mean(0), len(x)
    u, s, vt = np.linalg.svd(x - m, full_matrices=False)
    uy, out, first = u.T @ (y - c), np.full(y.shape[1], np.inf), np.zeros(y.shape[1], int)
    keep = np.zeros((len(s), y.shape[1]))
    for i, lam in enumerate(s[0]**2 * grid):
        h = s**2 / (s**2 + lam)
        e = (y - c - u @ (h[:, None] * uy)) / (1 - 1 / n - (u**2) @ h)[:, None]
        q = (e**2).mean(0)
        k = q < out
        out[k], keep[:, k], first[k] = q[k], (s / (s**2 + lam))[:, None] * uy[:, k], i
    return c + (new - m) @ (vt.T @ keep), first == 0


def one(both, sides):
    """{(grid, sides, target): (R2 of each pattern, how often the smallest penalty won, each pattern)}"""
    from share_bends import apart, toward
    from threadpoolctl import threadpool_limits

    out, x = {}, [np.asarray(q, np.float64) for q in both]
    mean = lambda q, i: q
    with threadpool_limits(limits=1):
        for g, grid in GRIDS.items():
            Z.line = lambda a, b, c: line(a, b, c, grid)
            for z, todo in ((x[0], [(Z.OTHER[0], toward(1), 0)]), (x[1], [(Z.OTHER[1], toward(0), 0)]), (np.concatenate(x, 1), [("MEAN", mean, 1), ("DIFF", apart, 0)])):
                names = [(s, t) for s in sides for t, _, _ in todo]
                for (s, t), (y, p, small) in zip(names, Z.halves(z, [(sides[s][at], make) for s in sides for _, make, at in todo])):
                    out[g, s, t] = np.mean([Z.B.r2(a, q) for a, q in zip(y, p)], 0), small
    return out


def main(out, A, jobs):
    import first_bends as F
    import aside418 as S
    from joblib import Parallel, delayed

    A, out, NO, OUT, CO, AU, UN = Path(A), Path(out), "nothing taken out", "site and protocol out", Z.CO, Z.AU, Z.UN
    everyone = np.load(A / "stage384/ids.npy").astype(str)
    x = Z.networks(A, tuple(everyone[a:b] for a, b in ((0, 1121), (1121, 1396), (1396, 1552))))
    for k, n in zip("cau", (CO, AU, UN)):
        for s in Z.SIX:
            with np.load(A / f"stage406/{k}{s}.npz") as d:
                x["1 mm", "code", n, s], x["1 mm", "inside", n, s] = d["code"], d["p8"]
    r, _, _, side, _ = F.sides(A)
    info = S.info_of(A, everyone)
    clean = [S.average_out(S.average_out(q, info[f"{v}_protocol"], 1121), info["site"], 1121) for q, v in zip(side, ("t1", "flair"))]
    z_ = lambda q: (q - q[:1121].mean(0)) / q[:1121].std(0)

    def made(two):
        two = [z_(q) for q in two]
        value = np.mean(two, 0)
        return [q[1121:] for q in two], (value / value[:1121].std(0))[1121:]

    sides = {NO: made(side), OUT: made(clean)}
    got = dict(zip(x, Parallel(n_jobs=jobs)(delayed(one)(q[:, 1121:], sides) for q in x.values())))
    A_, B_ = GRIDS
    box = lambda h: np.array([h[(r >= low) & (r < high)].mean() for low, high in F.BINS])
    text = [k for k in (out / "scanner.txt").read_text().splitlines()]
    far = 0
    for (z, where, n, s), v in got.items():
        i = (Z.SIX if z == "1 mm" else Z.SEEDS).index(s)
        for c in (NO, OUT):
            for t in (*Z.OTHER, "MEAN", "DIFF"):
                row = next(k for k in text if k.startswith(f"{t}, {z}, {n}, {where}, {c}: "))
                far = max(far, abs(box(v[A_, c, t][0])[2] - float(row.split("; ")[1].split(", ")[i])))
    lines = [f"part AA's readings again within {far:.4f}"]
    if far > 6e-4:
        raise SystemExit(f"A CHECK FAILS: part AA's readings come out {far} away")
    every = sorted(((float(v[A_, c, t][1].mean()), z, where, n, s, c, t, box(v[A_, c, t][1]), box(v[B_, c, t][1])) for (z, where, n, s), v in got.items() for c in (NO, OUT) for t in (*Z.OTHER, "MEAN", "DIFF")), key=lambda q: -q[0])
    show = lambda h: " | ".join(f"{e:.2f}" for e in h)
    lines += ["", "the 12 sets where the smallest penalty won most often: all 300 patterns; by agreement above .8 | .6 to .8 | .4 to .6 | .2 to .4 | below .2; the same with two smaller penalties"]
    lines += [f"{m:.3f} {z}, {where}, {n} {s}, {c}, {t}: {show(a)}; {show(b)}" for m, z, where, n, s, c, t, a, b in every[:12]]
    lines += ["", "the group .4 to .6: share of patterns with the smallest penalty, highest over the copies, and leads with both grids"]
    lead = {}
    for z, where, t in (("1 mm", "code", "OTHER"), ("2 mm", "code", "OTHER"), ("2 mm", "inside", "MEAN"), ("2 mm", "inside", "OTHER"), ("1 mm", "inside", "OTHER"), ("1 mm", "inside", "MEAN"), ("1 mm", "code", "MEAN"), ("2 mm", "code", "MEAN")):
        copies, on = Z.SIX if z == "1 mm" else Z.SEEDS, Z.OTHER if t == "OTHER" else (t,)
        for c in (NO, OUT):
            read = {(g, n): np.array([np.mean([box(got[z, where, n, s][g, c, q][0])[2] for q in on]) for s in copies]) for g in GRIDS for n in (CO, AU, UN)}
            small = {(g, n): max(box(got[z, where, n, s][g, c, q][1])[2] for q in on for s in copies) for g in GRIDS for n in (CO, AU, UN)}
            lines.append(f"{z}, {where}, {t}, {c}: " + "; ".join(f"{g}: smallest wins " + ", ".join(f"{n} {small[g, n]:.2f}" for n in (CO, AU, UN)) + f", over the autoencoder {(read[g, CO] - read[g, AU]).mean():+.4f} (lowest pair {(read[g, CO] - read[g, AU]).min():+.4f}), over the untrained start {(read[g, CO] - read[g, UN]).mean():+.4f}" for g in GRIDS))
    (out / "scanner_penalty.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nPENALTY DONE", flush=True)


if __name__ == "__main__":
    import penalty_bends

    penalty_bends.main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
