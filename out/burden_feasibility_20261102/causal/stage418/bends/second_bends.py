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
    print("\n".join(lines), flush=True)
    more(out, A, jobs, w, r, gain, seeds, gap)
    print("BENDS Z DONE", flush=True)


def more(out, A, jobs, w, r, gain, seeds, gap):
    """The additions to RULES_Z.md: described only."""
    import adni_bends as P
    import back_things as N
    import levels_real418 as J
    import read384 as Q
    from joblib import Parallel, delayed
    from share_bends import measures

    O, ids = A / "stage418five", np.load(A / "stage384/ids.npy").astype(str)
    ids, p = tuple(ids[a:b] for a, b in ((0, 1121), (1121, 1396), (1396, 1552))), Q.people_of(O, "all")
    task = lambda n, s: A / P.KIND[n][0] / "exports" / (P.HEAD.format(P.KIND[n][1], P.KIND[n][2], s) + f"_step{P.KIND[n][3]:05d}.npz")
    kinds = {"small matches across scans, contrastive": ("Wa", lambda s: A / N.SMALL.format(s)), "small matches within one scan, contrastive": ("Wb", lambda s: A / N.OWN.format(s)),
             "small matches within one scan, autoencoder": ("Wc", lambda s: A / N.OWN.format(s).replace("own256w4", "own256share").replace("aeenc", "aerecon")),
             "fine-detail task, contrastive": ("Wd", lambda s: task("contrastive + task", s)), "fine-detail task, autoencoder": ("We", lambda s: task("autoencoder + task", s))}
    lines, new = ["ADDED, described only. R2 of the 253 measures, 272 new people, 2 mm codes: T1 alone | FLAIR alone | both | gain of the second scan (each network)"], {}
    for n, (k, file) in kinds.items():
        for s in SEEDS:
            if not file(s).exists():
                lines.append(f"not saved: {n}, seed {s}")
                continue
            if not (O / f"local/gram_{k}{s}.npz").exists():
                J.save(O, f"{k}{s}", list(Q.code_file(file(s), ids)[0]), p)
            new[n, s] = f"{k}{s}"
    Parallel(n_jobs=jobs)(delayed(measures)(O, n, h) for n in new.values() for h in HOWS)
    for (n, s), k in new.items():
        for h in HOWS:
            r["2 mm", "code", n, s, h] = (1 - np.load(O / f"reads/{k}_{h}.npy"))[:, :253] @ w
        gain["2 mm", "code", n, s] = r["2 mm", "code", n, s, "side"] - (r["2 mm", "code", n, s, "T1"] + r["2 mm", "code", n, s, "FLAIR"]) / 2
    ends = lambda x: "{:+.3f} [{:+.3f}, {:+.3f}]".format(x[0], *np.percentile(x[1:], (2.5, 97.5)))
    for n in kinds:
        have = [s for s in SEEDS if (n, s) in new]
        h = np.array([[*(r["2 mm", "code", n, s, q][0] for q in HOWS), gain["2 mm", "code", n, s][0]] for s in have])
        if have:
            lines += [f"{n}: mean " + " | ".join(f"{x:.3f}" for x in h.mean(0))] + [f"    seed {s}: " + " | ".join(f"{x:.3f}" for x in q) for s, q in zip(have, h)]
    lines.append("gain of the second scan, mean of the networks [95% over people]")
    for z, where, n in dict.fromkeys(k[:3] for k in gain):
        lines.append(f"{z}, {n}, {where}: " + ends(np.mean([x for k, x in gain.items() if k[:3] == (z, where, n)], 0)))
    lines.append("contrastive inside minus its code, pair by pair")
    for z in seeds:
        from_ = {h: {k: r[(*k, h)] for k in gain} for h in ("T1", "FLAIR")}
        from_["the gap from T1 minus the gap from FLAIR"] = {k: from_["T1"][k] - from_["FLAIR"][k] for k in gain}
        lines += [f"{z}, {h}{' alone' if len(h) < 6 else ''}: {gap(q, ('inside', 'contrastive'), ('code', 'contrastive'), z)[1]}" for h, q in from_.items()]
    (out / "second_more.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
