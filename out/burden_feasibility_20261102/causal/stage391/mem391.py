"""Stage 391 (rules: RULES.md, frozen before this code): do the region networks memorise, and does it lower contrastive's readings?
Saved codes, nothing trained. Every file written holds group numbers only.   python mem391.py memorise|read|recount|rule OUT ... """
import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent
STAGES = H.parent
SEEDS = (42, 1, 2)
STEP = {42: 16, 1: 10, 2: 12}
ONE = "adni_n4_192_codebatch_predict0_c512_20k_j3_{}5_scanonly_s{}_step{}.npz"
REGION = "stage330/exports/adni_n4_192_F16_g{:02d}_codebatch_predict0_c32_20k_j3_aeenc_scanonly_s{}_step20000.npz"
FILES = {
    **{("F16", s): (f"stage330/joined/F16_s{s}.npz", h) for s, h in zip(SEEDS, ("8e14e1679c13", "728fb4f9e34c", "7fa6fdb5dec1"))},
    ("Ap", 42): ("stage352/joined/Ap_s42.npz", "ce88f95a1a57"),
    **{("U16", s): (f"stage330/joined/U16_s{s}.npz", h) for s, h in zip(SEEDS, ("d0da07a69058", "5e349db28e39", "c6345491ec8e"))},
    **{("R1", s): ("stage290/exports/" + ONE.format("aeenc", s, f"{STEP[s]}k"), h) for s, h in zip(SEEDS, ("8692c5af8675", "2a2a2f66e123", "3a5f6d91ff55"))},
    **{("P1t", s): ("stage313/exports/" + ONE.format("aerecon", s, STEP[s] * 1000), h) for s, h in zip(SEEDS, ("c4cc77fb4f26", "5c6fc88bea08", "114819a51d38"))},
}
KEYS = list(FILES) + [("F16e", s) for s in SEEDS]
SIDES = ("F16", "F16e", "Ap", "U16", "R1", "P1t")
REGIONAL = ("F16", "F16e", "Ap", "U16")
SAVED_R1 = {42: .30046, 1: .29427, 2: .2841}  # stage 333's F512 (own-part drop)
TRAINED, NEW, DRAWS, UNITS, TOP, REG = 710, 272, 10, 512, 20, 32
PAIRS = (("F16", "Ap"), ("R1", "P1t"))
HOWS = ("T1", "FLAIR", "side")
SCANS = ("one scan", "both scans")
HURT, MARGIN, NOISE = .01, .08, .027


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def codes(a):
    """{(side, seed): (2, people, 512)} in the bank's order, training people first; (training IDs, new IDs)."""
    import adni_anchors as A

    out, ids = {}, None

    def take(path):
        nonlocal ids
        with np.load(path) as d:
            mine = (d["ids_train"].astype(str), A.heldout_ids(d))
            x = np.concatenate([d["code_train"], A.heldout_codes(d)], axis=1).astype(np.float64)
        if ids is None:
            ids = mine
        if not all(np.array_equal(p, q) for p, q in zip(ids, mine)):
            raise SystemExit(f"GATE G1 FAILS: {Path(path).name} holds other people")
        return x

    root = Path(a.adni)
    for key, (f, sha) in FILES.items():
        got = hashlib.sha256((root / f).read_bytes()).hexdigest()[:12]
        if got != sha:
            raise SystemExit(f"GATE G1 FAILS: {f} is {got}, not {sha}")
        out[key] = take(root / f)
    for s in SEEDS:
        out["F16e", s] = np.concatenate([take(root / REGION.format(g, s)) for g in range(16)], axis=2)
    for k, x in out.items():
        if x.shape[2] != UNITS or not np.isfinite(x).all():
            raise SystemExit(f"GATE G1 FAILS: {k} {x.shape}")
    return out, ids


def table(a, ids):
    import both304 as B

    names, rows, y, _, seed = B.table("whole", ids, a)
    new = rows >= len(ids[0])
    listed = [m["name"] for m in json.loads((STAGES / "stage386/measures371.json").read_text())["measures"]]
    y = y[:, [list(names).index(n) for n in listed]]
    if (int((~new).sum()), int(new.sum())) != (TRAINED, NEW) or len(np.unique(rows)) != len(rows):
        raise SystemExit("GATE G3 FAILS: other people")
    return rows, y, new, seed


def plan():
    """[(which teaching, draw, taught rows, scored rows)] with rows 0..709 trained on and 710..981 new."""
    r = np.random.default_rng(391)
    out = []
    for held in np.array_split(TRAINED + r.permutation(NEW), 5):
        rest = np.setdiff1d(np.arange(TRAINED, TRAINED + NEW), held)
        out.append(("N", 0, rest, held))
        out += [("T", d, np.sort(r.choice(TRAINED, len(rest), replace=False)), held) for d in range(DRAWS)]
        out.append(("all", 0, np.arange(TRAINED), held))
    for _, _, fit, held in out:
        if np.intersect1d(fit, held).size:
            raise SystemExit("GATE G3 FAILS: somebody is both taught and scored")
    return out


def shape(x, how):
    return np.hstack(list(x)) if how == "side" else x[HOWS.index(how)]


def ridge(x, y, fit, held):
    import ways386 as W

    a, b = W.scaled(x[fit], x[held])
    return W.one_ridge(a, b, y[fit])[0]


def second(x, y, fit, held):
    """The same reader written another way: scikit-learn's ridge, one penalty per measure by leave-one-out."""
    from sklearn.linear_model import RidgeCV

    m, s = x[fit].mean(0), x[fit].std(0) + 1e-12
    model = RidgeCV(alphas=np.logspace(-3, 5, 17), alpha_per_target=True, gcv_mode="svd").fit((x[fit] - m) / s, y[fit])
    return model.predict((x[held] - m) / s)


def readings(a, reader, keys, draws_kept=DRAWS):
    from joblib import Parallel, delayed

    x, ids = codes(a)
    rows, y, new, seed = table(a, ids)
    order = np.argsort(new, kind="stable")  # the 710, then the 272
    rows, y = rows[order], y[order]
    jobs = [p for p in plan() if p[1] < draws_kept]
    cells = [(k, h) for k in keys for h in HOWS]
    data = {k: x[k][:, rows] for k in keys}
    got = Parallel(n_jobs=a.jobs)(delayed(reader)(shape(data[k], h), y, fit, held) for k, h in cells for _, _, fit, held in jobs)
    mixed = np.random.default_rng([391, 4]).permutation(len(y))
    shuffled = np.zeros((NEW, y.shape[1]))
    for t, _, fit, held in jobs:
        if t == "all":
            shuffled[held - TRAINED] = reader(shape(data[keys[0]], "side")[mixed], y, fit, held)
    preds = {}
    for c, (k, h) in enumerate(cells):
        for j, (t, d, _, held) in enumerate(jobs):
            preds.setdefault((k, h, t, d), np.zeros((NEW, y.shape[1])))[held - TRAINED] = got[c * len(jobs) + j]
    return preds, y[TRAINED:], seed, shuffled


def read(a):
    import adni_anchors as A
    import combine386 as X

    t0 = time.time()
    preds, y, seed, shuffled = readings(a, ridge, KEYS)
    w = np.vstack([np.ones(NEW), [np.bincount(i, minlength=NEW) for i in A.boot_indices(NEW, seed=seed)]]).astype(float)
    kinds = {}
    for (k, h, t, d), p in preds.items():
        kinds.setdefault((k, h, t), []).append(X.kinds(X.r2_of(y, p, w))[X.ALIKE])  # (1 + 1000,)
    out = {f"{k[0]}|{k[1]}|{h}|{t}": np.mean(v, 0).tolist() for (k, h, t), v in kinds.items()}
    floor = float(X.kinds(X.r2_of(y, shuffled))[X.ALIKE][0])
    Path(a.out).write_text(json.dumps({"r2": out, "shuffled": floor}))
    print(f"READ {len(out)} readings, shuffled people {floor:.4f} ({time.time() - t0:.0f} s)", flush=True)


def recount(a):
    import combine386 as X

    saved, far = json.loads(Path(a.saved).read_text())["r2"], 0.
    preds, y, _, _ = readings(a, second, [("F16", 42), ("Ap", 42), ("R1", 1), ("P1t", 1)])
    got = {}
    for (k, h, t, d), p in preds.items():
        got.setdefault((k, h, t), []).append(float(X.kinds(X.r2_of(y, p))[X.ALIKE][0]))
    far = max(abs(np.mean(v) - saved[f"{k[0]}|{k[1]}|{h}|{t}"][0]) for (k, h, t), v in got.items())
    Path(a.out).write_text(json.dumps({"largest distance": far, "passes": bool(far <= 1e-6)}))
    print(f"RECOUNT {'AGREES' if far <= 1e-6 else 'DISAGREES'}: {len(got)} readings within {far:.1e}", flush=True)


def memorise(a):
    from joblib import Parallel, delayed

    M = module("mem222", STAGES / "stage222/memorisation.py")
    S = module("stab222", STAGES / "stage222/seed_stability.py")
    x, ids = codes(a)
    n = len(ids[0])
    labels, fit, out = M.fold_labels(n), np.arange(n), {}
    top = {k: S.reduce(v, fit, TOP) for k, v in x.items()}
    own = [side for side in SIDES if side != "Ap"]
    rows = Parallel(n_jobs=min(a.jobs, len(own)))(delayed(measured)({s: (top[side, s][:, :n], top[side, s][:, n:]) for s in SEEDS}, labels) for side in own)
    out["own"] = {side: {str(s): r["own"] for s, r in row.items()} for side, row in zip(own, rows)}
    plain = {}
    for side in SIDES:
        for k in [k for k in KEYS if k[0] == side]:
            parts = [x[k][:, :, i : i + REG] for i in range(0, UNITS, REG)] if side in REGIONAL else [top[k]]
            got = Parallel(n_jobs=a.jobs)(delayed(plain_drop)(p, n) for p in parts)
            plain.setdefault(side, {})[str(k[1])] = {"trained on": [g[0] for g in got], "new": [g[1] for g in got]}
    out["plain"] = plain
    gap = max(abs(out["own"]["R1"][str(s)]["drop"] - v) for s, v in SAVED_R1.items())
    out["gate"] = {"largest distance to R1's saved drops": gap, "passes": bool(gap <= .002)}
    Path(a.out).write_text(json.dumps(out, default=float))
    print(f"MEMORISED; G2 {'passes' if gap <= .002 else 'FAILS'}: R1's saved drops within {gap:.5f}", flush=True)


def measured(codes_, labels):
    return module("mem222", STAGES / "stage222/memorisation.py").measure(codes_, labels)


def plain_drop(p, n):
    M = module("mem222", STAGES / "stage222/memorisation.py")
    m, s = p[:, :n].mean(1, keepdims=True), p[:, :n].std(1, keepdims=True) + 1e-12
    z = (p - m) / s
    return M.cross_view(z[:, :n], z[:, n:])


def rule(a):
    mem, d = json.loads(Path(a.mem).read_text()), json.loads(Path(a.saved).read_text())
    if not mem["gate"]["passes"] or d["shuffled"] > .02 or not json.loads(Path(a.recount).read_text())["passes"]:
        raise SystemExit("a gate failed: nothing is read")
    lines, res = ["== Part 1: own-part drop (stage 188; .027 is noise)"], {"own": {}, "plain": {}, "read": {}, "extra": {}, "cost": {}}
    for side, r in mem["own"].items():
        v = [r[str(s)]["drop"] for s in SEEDS]
        m = float(np.median(v))
        word = "MEMORISES" if m >= MARGIN else "LITTLE" if m >= NOISE else "NO"
        res["own"][side] = {"drops": v, "median": m, "word": word}
        lines.append(f"{side:5s} " + ", ".join(f"{x:.3f}" for x in v) + f"; median {m:.3f}: {word}")
    lines.append("-- plain drop: T1 half against FLAIR half, trained on / new / drop (mean of runs)")
    for side, r in mem["plain"].items():
        t, w = (float(np.mean([np.mean(v[k]) for v in r.values()])) for k in ("trained on", "new"))
        res["plain"][side] = [t, w, t - w]
        lines.append(f"{side:5s} {t:.3f} / {w:.3f} / {t - w:+.3f}")
    r2 = {k: np.array(v) for k, v in d["r2"].items()}

    def runs(side, scans, t):
        s = [k[1] for k in KEYS if k[0] == side]
        g = lambda h: np.mean([r2[f"{side}|{q}|{h}|{t}"] for q in s], 0)
        return g("side") if scans == "both scans" else (g("T1") + g("FLAIR")) / 2

    span = lambda v: [float(v[0]), *(float(q) for q in np.percentile(v[1:], [2.5, 97.5]))]
    f = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
    for scans in SCANS:
        lines.append(f"== Part 2, {scans}: reading taught on new (N), as many trained on (T), all 710; cost N - T")
        cost = {}
        for side in SIDES:
            n, t, al = (runs(side, scans, q) for q in ("N", "T", "all"))
            cost[side] = n - t
            res["read"][f"{side}; {scans}"] = [float(n[0]), float(t[0]), float(al[0])]
            res["cost"][f"{side}; {scans}"] = span(cost[side])
            lines.append(f"{side:5s} {n[0]:.3f} / {t[0]:.3f} / {al[0]:.3f}; cost {f(span(cost[side]))}")
        for c, b in PAIRS:
            e = span(cost[c] - cost[b])
            word = "IT HURTS CONTRASTIVE" if e[0] >= HURT and e[1] > 0 else "NOT THE REASON" if e[2] < HURT else "CANNOT TELL"
            gaps = [span(runs(c, scans, q) - runs(b, scans, q)) for q in ("N", "T", "all")]
            res["extra"][f"{c} - {b}; {scans}"] = {"extra": e, "word": word, "gap N, T, all": gaps}
            lines.append(f"VERDICT {c} - {b}, {scans}: extra cost {f(e)}: {word}; gap N {f(gaps[0])}, T {f(gaps[1])}, all {f(gaps[2])}")
        u = res["cost"][f"U16; {scans}"]
        if abs(u[0]) >= HURT and u[1] * u[2] > 0:
            lines.append("CONTROL: the untrained networks' cost is not near 0; the two groups of people differ in themselves")
    text = "\n".join(lines) + "\n"
    Path(a.out).write_text(text)
    Path(a.out).with_suffix(".json").write_text(json.dumps(res, indent=1))
    print(text)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("memorise", "read", "recount", "rule"))
    p.add_argument("out")
    for k in ("adni", "anchors", "freesurfer", "manifest", "saved", "mem", "recount"):
        p.add_argument(f"--{k}")
    p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args()
    {"memorise": memorise, "read": read, "recount": recount, "rule": rule}[a.cmd](a)


if __name__ == "__main__":
    main()
