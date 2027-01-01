"""bends/RULES.md, part F.   python level_bends.py OUT A JOBS      Group numbers only; saved codes only."""
import json
import sys
from pathlib import Path

import bend418 as B
import first_bends as F
import numpy as np
import thrown3_bends as T

SIX, SEEDS = (42, 1, 2, 3, 4, 5), (42, 1, 2)


def one(x, y, w, on):
    """R2 by halves, R2 by the 1,121, and the mean R2 (halves) of each group of targets for every draw."""
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        t = y[1121:]
        p = T.halves(x[1121:], t)
        return np.mean([B.r2(t, q) for q in p], 0), B.r2(t, B.line(x[:1121], y[:1121], x[1121:])), {k: np.mean([B.r2(t[:, o], q[:, o], w).mean(1) for q in p], 0) for k, o in on.items()}


def level(held, r):
    order = np.argsort(-r)
    h, a = (np.convolve(x[order], np.ones(15) / 15, "valid") for x in (held, r))
    low = np.flatnonzero(h <= held[r >= .8].mean() / 2)
    return float(a[low[0]]) if len(low) else float(r.min())


def main(out, A, jobs):
    import adni_bends as P
    import read384 as Q
    from joblib import Parallel, delayed

    A, out = Path(A), Path(out)
    who = np.load(A / "stage384/ids.npy").astype(str)
    ids = tuple(who[a:b] for a, b in ((0, 1121), (1121, 1396), (1396, 1552)))
    if not np.array_equal(np.load(A / "stage406/ids.npy").astype(str), who):
        raise SystemExit("A CHECK FAILS: stage 406's codes are of other people")
    code = {}
    for word, kind in (("1 mm contrastive", "c"), ("1 mm autoencoder", "a"), ("1 mm contrastive, step 20,000", "ce"), ("1 mm autoencoder, step 20,000", "ae")):
        for s in SIX:
            with np.load(A / f"stage406/{kind}{s}.npz") as d:
                code[word, s] = d["code"]
    for name in ("usual contrastive", "autoencoder", "contrastive + task", "autoencoder + task"):
        stage, tag, loss, step = P.KIND[name]
        for s in SEEDS:
            code[name, s] = Q.code_file(A / stage / "exports" / (P.HEAD.format(tag, loss, s) + f"_step{step:05d}.npz"), ids)[0]
    for s in SEEDS:
        code["tuned autoencoder", s] = Q.code_file(A / f"stage353/exports/final_s{s}_40000.npz", ids)[0]
        code["contrastive, batches of 64", s] = Q.code_file(A / f"stage404/exports/adni_n4_96_s404_codebatch_b64_predict0_c512_20k_j1p5_aeenc_scanonly_s{s}_step20000.npz", ids)[0]
    r, ten, bend, side, loud = F.sides(A)
    before = json.loads((out / "cond.json").read_text())["moved"]
    if np.abs(np.sort(r)[::-1][:10] - before["agreements"][:10]).max() > 1e-3:
        raise SystemExit("A CHECK FAILS: other directions than in C1")
    value = np.mean([(x - x[:1121].mean(0)) / x[:1121].std(0) for x in side], 0)
    value = value / value[:1121].std(0)
    code["512 loudest patterns of each scan", 0] = loud
    share = np.zeros(300)
    for p in loud:
        z, d = p[:1121] - p[:1121].mean(0), value[:1121] - value[:1121].mean(0)
        share += ((z.T @ d) ** 2).sum(0) / (d**2).sum(0) / (z**2).sum() / 2
    wide = {n: np.concatenate(list(x), 1).astype(np.float64) for n, x in code.items()}
    wide["shuffled", 0] = wide["usual contrastive", 42][np.random.default_rng(0).permutation(1552)]
    if any(x.shape != (1552, 1024) or not np.isfinite(x).all() for x in wide.values()):
        raise SystemExit("A CHECK FAILS: codes")
    on = {"high": r >= .8, "mid": (r >= .4) & (r < .6)}
    w = np.stack([np.bincount(np.random.default_rng([418, 431, i]).integers(431, size=431), minlength=431) for i in range(10000)]).astype(float)
    got = dict(zip(wide, Parallel(n_jobs=jobs)(delayed(one)(x, value, w, on) for x in wide.values())))
    if got["shuffled", 0][0].mean() > .02:
        raise SystemExit("A CHECK FAILS: shuffled people")
    lines, js = [f"F: directions above .8: {on['high'].sum()}, .4 to .6: {on['mid'].sum()}; loudness and agreement, rank correlation {np.corrcoef(np.argsort(np.argsort(share)), np.argsort(np.argsort(r)))[0, 1]:.2f}"], {}

    def compare(a, b, seeds, need, h):
        m = {k: [got[a, s][h][o].mean() - got[b, s][h][o].mean() for s in seeds] for k, o in on.items()}
        ends = np.percentile(np.mean([got[a, s][2]["mid"] - got[b, s][2]["mid"] for s in seeds], 0), [2.5, 97.5])
        ok = sum(x < 0 for x in m["mid"]) >= need and np.mean(m["mid"]) <= -.10 and ends[1] < 0
        return ok, m, ends

    for h, word in ((0, "MAIN (halves of the 431)"), (1, "BESIDE IT (fitted on the 1,121; intervals are the main reader's)")):
        c, a = "1 mm contrastive", "1 mm autoencoder"
        f1, m, ends = compare(c, a, SIX, 5, h)
        f2 = abs(np.mean(m["high"])) < abs(np.mean(m["mid"])) / 3
        lv = {n: [level(got[n, s][h], r) for s in SIX] for n in (c, a)}
        inside, below = sum(.37 <= x <= .57 for x in lv[c]), sum(y < x for x, y in zip(lv[c], lv[a]))
        f3 = inside >= 5 and below >= 5
        f4, m4, ends4 = compare("usual contrastive", "tuned autoencoder", SEEDS, 3, h)
        show = lambda x: ", ".join(f"{e:+.3f}" for e in x)
        lines += [word, f"  (f1) {'HOLDS' if f1 else 'FAILS'}: 1 mm, .4 to .6, contrastive minus autoencoder {np.mean(m['mid']):+.3f} [{ends[0]:+.3f}, {ends[1]:+.3f}], pairs {show(m['mid'])}",
                  f"  (f2) {'HOLDS' if f2 else 'FAILS'}: above .8 {np.mean(m['high']):+.3f}, pairs {show(m['high'])}",
                  f"  (f3) {'HOLDS' if f3 else 'FAILS'}: level contrastive {', '.join(f'{x:.2f}' for x in lv[c])} ({inside} of 6 between .37 and .57); autoencoder {', '.join(f'{x:.2f}' for x in lv[a])} (below its partner in {below} of 6)",
                  f"  (f4) {'HOLDS' if f4 else 'FAILS'}: 2 mm, .4 to .6, usual contrastive minus tuned autoencoder {np.mean(m4['mid']):+.3f} [{ends4[0]:+.3f}, {ends4[1]:+.3f}], pairs {show(m4['mid'])}; above .8 {np.mean(m4['high']):+.3f}"]
        if h == 0:
            lines.append("VERDICT: " + ("on ADNI a match drops what the two scans agree on less than about half; an autoencoder doesn't" if f1 and f2 and f3 else "not said"))
    names = list(dict.fromkeys(n for n, _ in wide))
    unit = lambda x: (x - x.mean()) / x.std()
    for h, word in ((0, "main reader"), (1, "fitted on the 1,121")):
        lines.append(f"Described, {word}: mean R2 by agreement: above .8 | .6 to .8 | .4 to .6 | .2 to .4 | below .2; level; held on agreement and log loudness, each per spread")
        for n in names:
            k = [s for q, s in wide if q == n]
            box = [np.mean([got[n, s][h][(r >= low) & (r < high)].mean() for s in k]) for low, high in F.BINS]
            b = [np.linalg.lstsq(np.c_[np.ones(300), unit(r), unit(np.log(share))], got[n, s][h], rcond=None)[0][1:] for s in k]
            js[f"{word} | {n}"] = {"bins": [float(x) for x in box], "slopes": np.array(b).tolist(), "levels": [level(got[n, s][h], r) for s in k]}
            lines.append(f"  {n}: " + " | ".join(f"{x:.3f}" for x in box) + f"; level {np.mean([level(got[n, s][h], r) for s in k]):.2f}; agreement {np.mean(b, 0)[0]:+.3f} (" + ", ".join(f"{x[0]:+.3f}" for x in b) + f"), loudness {np.mean(b, 0)[1]:+.3f} (" + ", ".join(f"{x[1]:+.3f}" for x in b) + ")")
    (out / "level.json").write_text(json.dumps(js, indent=1))
    (out / "level.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nBENDS F DONE", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
