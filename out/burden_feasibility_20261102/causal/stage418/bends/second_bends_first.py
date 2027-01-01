"""bends/RULES_Z.md.   python second_bends.py OUT A JOBS      Group averages only; saved products only."""
import sys
from pathlib import Path

import numpy as np

SEEDS, SIX, HOWS = (42, 1, 2), (42, 1, 2, 3, 4, 5), ("T1", "FLAIR", "side")
ENDS = ("contrastive", "autoencoder", "untrained")


def main(out, A, jobs):
    import all371 as X
    from joblib import Parallel, delayed
    from share_bends import measures

    A, out = Path(A), Path(out)
    O, w = A / "stage418five", X.weights(X.COUNTS)
    name = {(z, where, n, s): ("Z" if z == "1 mm" else "Y" if (k, where) == ("u", "code") else "") + f"{k}{s}{'m' if where == 'inside' else ''}"
            for z in ("1 mm", "2 mm") for k, n in zip("cau" if z == "1 mm" else "ceu", ENDS) for where in ("code", "inside") for s in (SIX if z == "1 mm" else SEEDS)}
    Parallel(n_jobs=jobs)(delayed(measures)(O, n, h) for n in name.values() for h in HOWS)
    r = {(*k, h): (1 - np.load(O / f"reads/{n}_{h}.npy"))[:, :253] @ w for k, n in name.items() for h in HOWS}      # the 272 people, then the resamples
    if any(x.shape != (1001,) or not np.isfinite(x).all() for x in r.values()):
        raise SystemExit("A CHECK FAILS: " + str({x.shape for x in r.values()}))
    far = max(abs(r["1 mm", "code", n, s, "side"][0] - (1 - np.load(A / f"stage406/parts/code_{k}{s}.npz")["unread"][0, :253]) @ w) for k, n in zip("cau", ENDS) for s in SIX)
    near = [abs(np.mean([r["2 mm", "inside", n, s, "side"][0] for s in SEEDS]) - x) for n, x in zip(ENDS, (.3091, .2464))]
    if far > 2e-3 or max(near) > 2e-3:
        raise SystemExit(f"A CHECK FAILS: other readings than stage 406's or part S's: {far} {near}")
    one = {k: (r[(*k, "T1")] + r[(*k, "FLAIR")]) / 2 for k in name}
    gain = {k: r[(*k, "side")] - one[k] for k in name}
    lines = [f"checks pass: 1 mm codes from both scans within {far:.1e} of stage 406's, 2 mm inside within {max(near):.1e} of part S's", "R2 of the 253 measures, 272 new people: T1 alone | FLAIR alone | both | gain of the second scan (each network)"]
    seeds = {"1 mm": SIX, "2 mm": SEEDS}
    for z in seeds:
        for n in ENDS:
            for where in ("code", "inside"):
                h = np.array([[*(r[z, where, n, s, q][0] for q in HOWS), gain[z, where, n, s][0]] for s in seeds[z]])
                lines += [f"{z}, {n}, {where}: mean " + " | ".join(f"{x:.3f}" for x in h.mean(0))] + [f"    seed {s}: " + " | ".join(f"{x:.3f}" for x in q) for s, q in zip(seeds[z], h)]

    def gap(what, a, b, z):
        d = np.array([what[(z, *a, s)] - what[(z, *b, s)] for s in seeds[z]])
        return d[:, 0], ", ".join(f"{x:+.3f}" for x in d[:, 0]) + "; mean {:+.3f} [{:+.3f}, {:+.3f}]".format(d[:, 0].mean(), *np.percentile(d.mean(0)[1:], (2.5, 97.5)))

    C, I, E = ("code", "contrastive"), ("inside", "contrastive"), ("code", "autoencoder")
    for word, what, a, b, rule in (("z1", gain, I, C, lambda d: d.min() >= .02), ("z2", one, I, C, lambda d: d.mean() < .02), ("z3", gain, E, C, lambda d: d.min() >= .02)):
        got = {z: gap(what, a, b, z) for z in seeds}
        lines.append(f"{word} {'HOLDS' if all(rule(x[0]) for x in got.values()) else 'FAILS'}: {'gain of the second scan' if what is gain else 'from one scan'}, {a[1]} {a[0]} minus {b[1]} {b[0]}: " + "; ".join(f"{z} ({'holds' if rule(x[0]) else 'fails'}): {x[1]}" for z, x in got.items()))
    both = {k: r[(*k, "side")] for k in name}
    lines += [f"described: {t}, {a[1]} {a[0]} minus {b[1]} {b[0]}, {z}: {gap(what, a, b, z)[1]}" for t, what in (("both scans", both), ("one scan", one), ("gain", gain)) for a, b in ((I, C), (C, E), (I, ("inside", "autoencoder")), (I, ("inside", "untrained"))) for z in seeds]
    lines.append("Known limit: the 8 mm layer was picked on these 272 people.")
    (out / "second.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nBENDS Z DONE", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
