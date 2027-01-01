"""s189/RULES.md.   python read189.py OUT A JOBS     group numbers only"""
import json
import os
import sys
from pathlib import Path

import numpy as np

SEEDS = (42, 1, 2)
FILES = {"alike": "stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s{}.npz", "random": "stage189/exports/adni_n4_96_uniform_predict1_c20_20k_j3_s{}.npz"}


def halved(x, y, w):
    import bend418 as B
    import thrown3_bends as T
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        p = T.halves(x, y)
        return np.mean([B.r2(y, q) for q in p], 0), np.mean([B.r2(y, q, w).mean(1) for q in p], 0)


def usual(O, name, how):
    import levels_real418 as J
    J.SETS[name] = [name]
    J.read_one(O, name, how)


def match(both):
    """Loss and share of right partners in batches of 32 new people."""
    import price418 as C
    c1, c2 = (C.nrm(C.standard(x[:1121], x[1121:])) for x in both)
    s, out = c1 @ c2.T, {}
    for word, alike in (("random people", False), ("look-alikes", True)):
        idx = C.batches(c1, c2, alike)
        q = s[idx[:, :, None], idx[:, None, :]]
        out[word] = [C.loss(s, idx, .1), float(((q.argmax(2) == np.arange(32)).mean() + (q.argmax(1) == np.arange(32)).mean()) / 2)]
    return out


def main(O, A, jobs):
    import all371 as X
    import levels_real418 as J
    import read384 as Q
    from joblib import Parallel, delayed

    O, A = Path(O), Path(A)
    p, ids = Q.people_of(O, "all"), np.load(A / "stage384/ids.npy").astype(str)
    held = np.asarray(p.held, bool)
    if held.sum() != 272 or (p.rows[held] < 1121).any() or p.y.shape[1] != 253:
        raise SystemExit("A CHECK FAILS: other people or measures")
    code = {}
    for side, f in FILES.items():
        for s in SEEDS:
            x, who = Q.code_file(A / f.format(s))
            if not np.array_equal(np.concatenate(who), ids) or x.shape != (2, 1552, 20) or not np.isfinite(x).all():
                raise SystemExit("A CHECK FAILS: a code of other people, or not finite")
            code[side, s] = x.astype(np.float64)
            J.save(O, f"{side}{s}", list(x), p)
    with np.load(O / "local/own.npz") as d:
        own = d["own"][held]
    y, wmh = p.y[held], np.load(O / "local/wmh.npy")[held]
    faint = np.isin(X.NAMES, json.loads((Path(__file__).parent / "groups419.json").read_text())["groups"]["faint"])
    if faint.sum() != 64 or own.shape != y.shape:
        raise SystemExit("A CHECK FAILS: the faintest third")
    has = np.isfinite(wmh)
    rng = lambda n: np.stack([np.bincount(np.random.default_rng([418, 189, i]).integers(n, size=n), minlength=n) for i in range(10000)]).astype(float)
    w = {272: rng(272), int(has.sum()): rng(int(has.sum()))}
    wide = {k: np.concatenate(list(x), 1)[p.rows[held]] for k, x in code.items()}
    wide["shuffled", 0] = wide["alike", 42][np.random.default_rng(0).permutation(272)]
    unit = lambda v: (v - v.mean(0)) / v.std(0)
    want = {"253 measures": (unit(y), slice(None)), "own part, faintest third": (unit(own[:, faint]), slice(None)), "lesion volume": (unit(wmh[has][:, None]), has)}
    keys = [(k, t) for k in wide for t in want]
    got = dict(zip(keys, Parallel(n_jobs=jobs)(delayed(halved)(wide[k][want[t][1]], want[t][0], w[len(want[t][0])]) for k, t in keys)))
    if got[("shuffled", 0), "253 measures"][0].mean() > .02:
        raise SystemExit("A CHECK FAILS: shuffled people")
    (O / "reads").mkdir(exist_ok=True)
    Parallel(n_jobs=6)(delayed(usual)(O, f"{side}{s}", "side") for side in FILES for s in SEEDS)
    lines, js = [], {}
    for t in want:
        a, b = ([got[(side, s), t] for s in SEEDS] for side in FILES)
        pairs = [float(i[0].mean() - j[0].mean()) for i, j in zip(a, b)]
        ends = np.percentile(np.mean([i[1] - j[1] for i, j in zip(a, b)], 0), [2.5, 97.5])
        js[t] = {"alike": [float(i[0].mean()) for i in a], "random": [float(i[0].mean()) for i in b], "pairs": pairs, "ends": ends.tolist()}
        lines.append(f"{t}, halves of {len(want[t][0])}: look-alikes {np.mean(js[t]['alike']):.3f}, random {np.mean(js[t]['random']):.3f}, difference {np.mean(pairs):+.4f} [{ends[0]:+.4f}, {ends[1]:+.4f}], pairs " + ", ".join(f"{x:+.4f}" for x in pairs))
    old = {k: 1 - np.load(O / f"reads/{k[0]}{k[1]}_side.npy") for k in code}
    for t, on in (("253 measures", np.arange(253)), ("own part, faintest third", 253 + np.flatnonzero(faint))):
        d = [old["alike", s][:, on].mean(1) - old["random", s][:, on].mean(1) for s in SEEDS]
        ends = np.percentile(np.mean(d, 0)[1:], [2.5, 97.5])
        js[f"usual reader, {t}"] = [float(x[0]) for x in d]
        lines.append(f"usual reader, {t}: look-alikes {np.mean([old['alike', s][0, on].mean() for s in SEEDS]):.3f}, random {np.mean([old['random', s][0, on].mean() for s in SEEDS]):.3f}, difference {np.mean([x[0] for x in d]):+.4f} [{ends[0]:+.4f}, {ends[1]:+.4f}], pairs " + ", ".join(f"{x[0]:+.4f}" for x in d))
    m, beside = js["253 measures"], np.mean(js["usual reader, 253 measures"])
    d = np.mean(m["pairs"])
    word = "HARDER BATCHES KEEP MORE ON ADNI" if d >= .015 and m["ends"][0] > 0 and min(m["pairs"]) > 0 else "THEY DON'T" if m["ends"][1] < .015 else "CAN'T TELL"
    if d * beside < 0:
        word = f"CAN'T TELL (the usual reader has the other sign; the main reader alone: {word})"
    lines.insert(0, f"VERDICT: {word}")
    for k, x in code.items():
        js[f"match {k[0]} {k[1]}"] = q = match(x)
        lines.append(f"match on new people, {k[0]} {k[1]}: " + "; ".join(f"among {n}: loss {v[0]:.3f}, right {v[1]:.3f}" for n, v in q.items()))
    lines.append(f"shuffled people: {got[('shuffled', 0), '253 measures'][0].mean():+.3f}")
    (O / "result.json").write_text(json.dumps(js, indent=1))
    (O / "result.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nREAD 189 DONE", flush=True)


if __name__ == "__main__":
    os.sched_setaffinity(0, range(os.cpu_count()))
    import read189
    read189.main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
