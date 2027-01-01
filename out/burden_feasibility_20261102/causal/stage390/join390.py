"""Stage 390 (rules: RULES.md): one reader for T1 and FLAIR codes that weighs their average and their difference itself. Group numbers only in every file written.
  python join390.py gate  GATE.json --adni DIR --anchors CSV --freesurfer CSV --manifest CSV [--jobs 8]
  python join390.py read  READ.npz  (the same inputs) --gate GATE.json
  python join390.py rule  GATE.json READ.npz --out TXT --json JSON
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from ways386 import RIDGE, Ridge, best_of, scaled, squared

H = Path(__file__).resolve().parent
CODES = json.loads((H / "codes390.json").read_text())  # kind -> seed -> {file, sha}
OLD = [m["name"] for m in json.loads((H / "measures371.json").read_text())["measures"] if m["old"]]
WHAT = {m["name"]: m["what"] for m in json.loads((H / "measures371.json").read_text())["measures"]}
KINDS, SEEDS = ("R1", "P1t", "P1", "C512", "A512"), ("42", "1", "2")
CON, AUTO, LESION = "R1", "P1t", "ST128SV"
WEIGHTS = (0, 1 / 16, 1 / 4, 1 / 2, 1, 2, 4, np.inf)
WIDTHS, PARTS = (.0625, .125, .25, .5, 1.), (.1, .3, .6, .9)
ALL = tuple(range(len(WEIGHTS)))
NEW, PEOPLE = 272, 982
REPEAT, FLOOR, LINE = 1e-5, .02, .01


def models(parts):
    """Every similarity of one way of joining. parts: [(fit, held, weight)], added up."""
    parts = [p for p in parts if p[2] > 0]
    lin, linh = (sum(w * v @ f.T for (f, h, w) in parts for v in [(f, h)[i]]) for i in (0, 1))
    d, dh = (sum(w * squared((f, h)[i], f) for f, h, w in parts) for i in (0, 1))
    n = len(lin)
    size = n * WIDTH_OF[0] / np.trace(lin)  # every similarity is brought to one total size, so the penalties mean the same
    lin, linh = lin * size, linh * size
    mid = np.median(d[np.triu_indices(n, 1)])
    yield Ridge(lin, linh)
    for w in WIDTHS:
        k, kh = np.exp(-w * d / mid), np.exp(-w * dh / mid)
        s = n * WIDTH_OF[0] / (np.trace(k) - k.mean() * n)
        for part in PARTS:
            yield Ridge((1 - part) * lin + part * s * k, (1 - part) * linh + part * s * kh)


WIDTH_OF = [1024.]
BACKEND = "loky"


def halves(a, b, ah, bh):
    r = 2**-.5
    return (a + b) * r, (a - b) * r, (ah + bh) * r, (ah - bh) * r


def rotation(a, b):
    """The rotation that turns b's numbers onto a's (people x numbers, both centred)."""
    u, _, vt = np.linalg.svd(b.T @ a)
    return u @ vt


def errors_and_best(gen, y, some):
    """best_of, and also the lowest leave-one-out error per measure; and the chosen model's error over some of the people only."""
    low, part = {}, np.zeros(y.shape[1])

    class Seen:
        def __init__(self, m):
            self.m = m

        def errors(self, y):
            e = self.m.errors(y)
            low["e"] = np.minimum(low.get("e", np.inf), e.min(0))
            return e

        def predict(self, which, cols):
            m, alpha = self.m, np.asarray(RIDGE)[which]
            c = m.s2[:, None] / (m.s2[:, None] + alpha)
            left = y[:, cols] - m.mean[cols] - m.u @ (c * m.p[:, cols])
            part[cols] = ((left / (1 - m.u**2 @ c - 1 / len(y)))[some] ** 2).sum(0)
            return m.predict(which, cols)

    p, _ = best_of((Seen(m) for m in gen), y)
    return p, low["e"], part


def fold(a, b, y, fit, held, rest, lined, seed, small=False, new=None):
    """Every way's predictions for the held people. a, b: T1 and FLAIR codes of ALL people with codes; fit, held: rows; rest: rows the rotation may use."""
    (af, ah), (bf, bh) = scaled(a[fit], a[held]), scaled(b[fit], b[held])
    if lined:
        q = rotation(scaled(a[fit], a[rest])[1], scaled(b[fit], b[rest])[1])
        bf, bh = bf @ q, bh @ q
    s, d, sh, dh = halves(af, bf, ah, bh)
    pred, low, low_new = {}, [], []
    some = np.ones(len(fit), bool) if new is None else new[fit]
    for w in WEIGHTS:
        parts = [(d, dh, 1.)] if w == np.inf else [(s, sh, 1.), (d, dh, w)]
        p, e, e_new = errors_and_best(models(parts), y[fit], some)
        pred[w] = p
        low.append(e)
        low_new.append(e_new)
    pick = np.argmin(low, 0)
    out = {"one reader": np.choose(pick, [pred[w] for w in WEIGHTS]), "chosen on new people": np.choose(np.argmin(low_new, 0), [pred[w] for w in WEIGHTS]), "average": pred[0], "side by side": pred[1], "difference": pred[np.inf]}
    if small:
        return out, pick, None
    r = np.random.default_rng([390, seed])
    i, j = r.permutation(len(fit)), r.permutation(len(held))
    out["average + somebody else's difference"] = best_of(models([(s, sh, 1.), (d[i], dh[j], 1.)]), y[fit])[0]
    out["difference, people shuffled"] = best_of(models([(d[i], dh[j], 1.)]), y[fit])[0]
    if not lined:
        out["T1"] = best_of(models([(af, ah, 1.)]), y[fit])[0]
        out["FLAIR"] = best_of(models([(bf, bh, 1.)]), y[fit])[0]
    dp = best_of([Ridge(x_fit=s, x_held=sh)], d)[0]
    return out, pick, dp


def save(path, x):
    tmp = f"{path}.new"
    if str(path).endswith(".npz"):
        with open(tmp, "wb") as f:
            np.savez(f, **x)
    else:
        Path(tmp).write_text(json.dumps(x, indent=1, default=float) + "\n")
    os.replace(tmp, path)


def load(a):
    import adni_anchors as A
    import both304 as B

    files = {}
    for k in KINDS:
        for s in SEEDS:
            f = Path(a.adni) / CODES[k][s]["file"]
            if hashlib.sha256(f.read_bytes()).hexdigest()[:12] != CODES[k][s]["sha"]:
                raise SystemExit(f"GATE G1 FAILS: {k} {s} is another file")
            files[f"{k}_{s}"] = str(f)
    reps, ids = A.representations(files, {}, [], None)
    names, rows, y, cov, seed = B.table("whole", ids, a)
    if len(rows) != PEOPLE or int((rows >= len(ids[0])).sum()) != NEW or cov is not None or len(np.unique(rows)) != len(rows):
        raise SystemExit("GATE G1 FAILS: other people")
    return reps, len(ids[0]), list(names), rows, y, seed


def study_folds(n):
    import code_to_code as T

    f = T.fold_list(n)
    if sorted(np.concatenate(f).tolist()) != list(range(n)):
        raise SystemExit("GATE G3 FAILS")
    return f


def one_read(rep, rows, n_train, y, seed, how, label):
    """Stage 313's own reading: per-measure R2."""
    import both304 as B

    return B.read({label: rep}, rows, n_train, y, None, seed, how, [label])[0][0]


def averaged(rep):
    """Stage 314's averaged code, as stage 313 had it."""
    kind, units, parent, tr, new = rep
    z = [scaled(np.asarray(tr[v], float), np.asarray(new[v], float)) for v in (0, 1)]
    return (kind, units, parent, *(np.stack([(z[0][i] + z[1][i]) / 2] * 2) for i in (0, 1)))


def gate(a):
    from joblib import Parallel, delayed

    reps, n_train, names, rows, y, seed = load(a)
    study_folds(len(y))
    jobs = [(k, s, how) for k in (CON, AUTO) for s in SEEDS for how in ("both", "average")]
    got = Parallel(n_jobs=a.jobs)(delayed(one_read)(averaged(reps[f"{k}_{s}"]) if how == "average" else reps[f"{k}_{s}"], rows, n_train, y, seed, "T1" if how == "average" else how, f"{k}_{s}") for k, s, how in jobs)
    far, means = {}, {}
    at = [names.index(m) for m in OLD]
    for (k, s, how), r in zip(jobs, got):
        with np.load(Path(a.adni) / f"stage313/score/parts/read_{k}_{how}.npz", allow_pickle=False) as d:
            assert [str(x) for x in d["names"]] == names
            far[f"{k} {s} {how}"] = float(np.abs(d["r2"][SEEDS.index(s)] - r).max())
        means.setdefault(f"{k} {how}", []).append(float(r[at].mean()))
    ok = max(far.values()) <= REPEAT
    save(a.path, {"passes": ok, "largest distance": max(far.values()), "far": far, "stage 313's reader, 84 measures": means})
    print(f"G2 {'passes' if ok else 'FAILS'}: largest distance {max(far.values()):.1e}; {means}", flush=True)
    if not ok:
        raise SystemExit("GATE G2 FAILS")


def r2_draws(y, p, w):
    return 1 - (w @ (y - p) ** 2) / (w @ y**2 - (w @ y) ** 2 / w.sum(1)[:, None])


def read(a):
    from joblib import Parallel, delayed

    import adni_anchors as A
    import both304 as B

    if not json.loads(Path(a.gate).read_text())["passes"]:
        raise SystemExit("the gate failed")
    t0 = time.time()
    reps, n_train, names, rows, y, seed = load(a)
    y = y[:, [names.index(m) for m in OLD]]
    n, new, folds = len(y), rows >= n_train, study_folds(len(y))
    w = np.vstack([np.ones(NEW), [np.bincount(i, minlength=NEW) for i in A.boot_indices(NEW, seed=seed)]]).astype(float)
    # everybody with a code: the measured people first, in the table's order, then the rest (only the rotation uses them)
    total = len(B.block(next(iter(reps.values())), "T1"))
    order = np.concatenate([rows, np.setdiff1d(np.arange(total), rows)])
    x = {k: [np.asarray(B.block(r, v)[order], float) for v in ("T1", "FLAIR")] for k, r in reps.items()}
    at = np.flatnonzero(new)
    inner = [at[h] for h in np.array_split(np.random.default_rng(390).permutation(NEW), 5)]
    yy = np.vstack([y, np.full((total - n, y.shape[1]), np.nan)])
    jobs = [(k, s, lined, where) for k in KINDS for s in SEEDS for lined in (False, True) for where in ("all", "new only") if where == "all" or k in (CON, AUTO)]
    calls = []
    for k, s, lined, where in jobs:
        for q, h in enumerate(folds if where == "all" else inner):
            pool = np.arange(n) if where == "all" else at
            calls.append((*x[f"{k}_{s}"], yy, np.setdiff1d(pool, h), h, np.setdiff1d(np.arange(total), h), lined, q, where != "all", new))
    got = Parallel(n_jobs=a.jobs, backend=BACKEND, verbose=5)(delayed(fold)(*c) for c in calls)
    out = {}
    for i, (k, s, lined, where) in enumerate(jobs):
        five, tag = got[5 * i : 5 * i + 5], f"{k}|{s}|{'lined up' if lined else 'plain'}|{where}"
        held = [c[4] for c in calls[5 * i : 5 * i + 5]]
        for way in five[0][0]:
            p = np.full(y.shape, np.nan)
            for h, f in zip(held, five):
                p[h] = f[0][way]
            out[f"r2|{tag}|{way}"] = r2_draws(y[new], p[new], w).astype(np.float32)
        out[f"pick|{tag}"] = np.array([[np.bincount(f[1], minlength=len(WEIGHTS))] for f in five]).sum((0, 1))
        if where == "all":
            a0, b0 = x[f"{k}_{s}"]
            rss = tss = 0
            for h, c, f in zip(held, calls[5 * i : 5 * i + 5], five):
                fit, keep = c[3], new[h]
                (af, ah), (bf, bh) = scaled(a0[fit], a0[h]), scaled(b0[fit], b0[h])
                if lined:
                    q = rotation(scaled(a0[fit], a0[c[5]])[1], scaled(b0[fit], b0[c[5]])[1])
                    bf, bh = bf @ q, bh @ q
                d = halves(af, bf, ah, bh)[3][keep]
                both = halves(af, bf, ah, bh)
                out.setdefault(f"size in the 710|{tag}", []).append(float((both[3][~new[h]] ** 2).sum() / (both[2][~new[h]] ** 2).sum()))
                rss, tss = rss + ((d - f[2][keep]) ** 2).sum(), tss + ((d - d.mean(0)) ** 2).sum()
                out.setdefault(f"size|{tag}", []).append(float((d**2).sum() / (halves(af, bf, ah, bh)[2][keep] ** 2).sum()))
            for g in ("size", "size in the 710"):
                out[f"{g}|{tag}"] = np.mean(out[f"{g}|{tag}"])
            out[f"known|{tag}"] = 1 - rss / tss
    out["names"] = np.array(OLD)
    save(a.path, out)
    print(f"READ {len(calls)} fits ({time.time() - t0:.0f} s)", flush=True)


# --- the rules -------------------------------------------------------------------------------------------------------------


def f3(x, sign=False):
    return f"{x:+.3f}" if sign else f"{x:.3f}"


def rule(a):
    g = json.loads(Path(a.path).read_text())
    d = np.load(a.read)
    runs = np.random.default_rng(0).integers(3, size=(1000, 3))
    names, lines, res = [str(x) for x in d["names"]], [], {}

    def get(kind, way, mode="plain", where="all"):  # (3 runs, 1 + 1000 draws, 84)
        return np.array([d[f"r2|{kind}|{s}|{mode}|{where}|{way}"] for s in SEEDS], float)

    def number(v):  # v: (3, 1001) -> point, low, high; people and runs drawn again
        b = np.array([v[r, i + 1].mean() for i, r in enumerate(runs)])
        return float(v[:, 0].mean()), *(float(q) for q in np.percentile(b, (2.5, 97.5)))

    def show(q, sign=False):
        return f"{f3(q[0], sign)} [{f3(q[1], sign)}, {f3(q[2], sign)}]"

    def say(t=""):
        lines.append(t)

    def word(q, line, yes, no):
        return yes if q[0] >= line and q[1] > 0 else no if q[2] < line else "CANNOT TELL"

    def m(v):
        return v.mean(2)

    say(f"Gate G2 (stage 313's readings repeated): {'passes' if g['passes'] else 'FAILS'}, {g['largest distance']:.1e}")
    floor = max(m(get(k, "difference, people shuffled", mode))[:, 0].max() for k in KINDS for mode in ("plain", "lined up"))
    say(f"Gate G4 (people shuffled, highest of all runs): {floor:.3f} {'passes' if floor <= FLOOR else 'FAILS'}")
    res["G4"] = float(floor)
    if not g["passes"] or floor > FLOOR:
        say("A gate fails: nothing is read.")
        return done(a, lines, res)
    ways = ("one reader", "chosen on new people", "average", "side by side", "difference", "average + somebody else's difference", "difference, people shuffled", "T1", "FLAIR")
    title = {"R1": "contrastive 1 mm", "P1t": "autoencoder 1 mm (partner's step)", "P1": "autoencoder 1 mm (own stop)", "C512": "contrastive 2 mm", "A512": "autoencoder 2 mm"}
    for mode in ("plain", "lined up"):
        for where in ("all", "new only"):
            say(f"\n== Mean R2, 84 measures, {mode}, fitted on {'all folds' if where == 'all' else 'the 272 only'}")
            for k in KINDS if where == "all" else (CON, AUTO):
                for way in ways:
                    if f"r2|{k}|42|{mode}|{where}|{way}" in d.files:
                        q = number(m(get(k, way, mode, where)))
                        res[f"{k}|{mode}|{where}|{way}"] = q
                        say(f"  {title[k]:36s} {way:38s} {show(q)}  runs " + " ".join(f3(v) for v in m(get(k, way, mode, where))[:, 0]))
    say("\n== STEP 1: contrastive minus autoencoder")
    words = {}
    for c, x in ((CON, AUTO), (CON, "P1"), ("C512", "A512")):
        for mode in ("plain", "lined up"):
            for where in ("all", "new only") if x == AUTO else ("all",):
                for way in ways[:5]:
                    q = number(m(get(c, way, mode, where)) - m(get(x, way, mode, where)))
                    res[f"lead|{c}-{x}|{mode}|{where}|{way}"] = q
                    t = word(q, LINE, "LEAD", "NO LEAD THAT COUNTS")
                    if x == AUTO and where == "all" and way in ways[:2]:
                        words[mode] = t if words.get(mode, t) == t else f"CANNOT TELL ({words[mode]}, but {t} when chosen on new people)"
                    say(f"  {c} - {x:5s} {mode:8s} {where:8s} {way:13s} {show(q, True)}  {t}")
    say(f"  VERDICT: plain {words['plain']}; lined up {words['lined up']}")
    res["step 1"] = words
    for k in KINDS:
        for mode in ("plain", "lined up"):
            best = max(("average", "side by side"), key=lambda w: res[f"{k}|{mode}|all|{w}"][0])
            q = number(m(get(k, "one reader", mode)) - m(get(k, best, mode)))
            say(f"  {k:5s} {mode:8s}: one reader minus its better fixed way ({best}) {show(q, True)} {'ok' if q[0] >= -LINE else 'THE READER FAILED'}")
    say("\n== What the one reader chose: share of measures and folds with weight on the difference of 0, 1/16, 1/4, 1/2, 1, 2, 4, only the difference")
    for k in KINDS:
        for mode in ("plain", "lined up"):
            p = sum(d[f"pick|{k}|{s}|{mode}|all"] for s in SEEDS)
            res[f"picks|{k}|{mode}"] = (p / p.sum()).tolist()
            say(f"  {k:5s} {mode:8s} " + " ".join(f"{v:.0%}" for v in p / p.sum()))
    say("\n== STEP 2: the difference")
    for k in KINDS:
        for mode in ("plain", "lined up"):
            alone = number(m(get(k, "difference", mode)))
            adds = number(m(get(k, "one reader", mode)) - m(get(k, "average", mode)))
            adds_new = number(m(get(k, "chosen on new people", mode)) - m(get(k, "average", mode)))
            real = number(m(get(k, "side by side", mode)) - m(get(k, "average + somebody else's difference", mode)))
            cost = number(m(get(k, "side by side", mode)) - m(get(k, "average", mode)))
            res[f"step 2|{k}|{mode}"] = {"alone": alone, "adds": adds, "side minus someone else's": real, "side minus average": cost}
            say(f"  {k:5s} {mode:8s} alone {show(alone)} {word(alone, FLOOR, 'READS SOMETHING', 'ALMOST NOTHING')}; adds to the average {show(adds, True)} {word(adds, LINE, 'ADDS SOMETHING', 'ADDS NOTHING THAT COUNTS')}")
            say(f"                 chosen on new people it adds {show(adds_new, True)} {word(adds_new, LINE, 'ADDS SOMETHING', 'ADDS NOTHING THAT COUNTS')}")
            say(f"                 side by side minus average {show(cost, True)}; side by side minus average + somebody else's difference {show(real, True)}")
            say(f"                 predicted from the average, in new people {np.mean([d[f'known|{k}|{s}|{mode}|all'] for s in SEEDS]):.3f}; size of the difference beside the average {np.mean([d[f'size|{k}|{s}|{mode}|all'] for s in SEEDS]):.3f} (in the 710: {np.mean([d[f'size in the 710|{k}|{s}|{mode}|all'] for s in SEEDS]):.3f})")
    say("\n== By measure (R1, plain, all folds): average / difference alone / one reader minus average. Lesion load was named beforehand; the rest is described")
    v = {w: get(CON, w) for w in ways if w not in ("difference, people shuffled",)}
    rows = {x: number((v["one reader"] - v["average"])[:, :, j]) for j, x in enumerate(names)}
    res["by measure"] = {x: {"adds": rows[x], **{w: float(v[w][:, 0, j].mean()) for w in v}} for j, x in enumerate(names)}
    order = [LESION] + sorted((x for x in names if x != LESION), key=lambda x: -rows[x][0])
    for x in order[:13] + order[-5:]:
        r = res["by measure"][x]
        say(f"  {WHAT[x]:36s} {r['average']:.3f} / {r['difference']:.3f} / {show(rows[x], True)}   T1 {r['T1']:.3f} FLAIR {r['FLAIR']:.3f}")
    say(f"  clear gain in {sum(q[1] > 0 for q in rows.values())}, clear loss in {sum(q[2] < 0 for q in rows.values())} of {len(rows)}")
    done(a, lines, res)


def done(a, lines, res):
    Path(a.out).write_text("\n".join(lines) + "\n")
    save(a.json, res)
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("gate", "read", "rule"))
    p.add_argument("path")
    p.add_argument("read", nargs="?")
    for f in ("adni", "anchors", "freesurfer", "manifest", "gate", "out", "json"):
        p.add_argument(f"--{f}")
    p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args()
    {"gate": gate, "read": read, "rule": rule}[a.cmd](a)
