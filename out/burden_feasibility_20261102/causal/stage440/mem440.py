"""Stage 440 (rules: RULES.md and RULES_ADD.md, frozen before this code; stage 391's mem391.py on other codes): does memorising make contrastive's lead over the autoencoder small?
Saved codes, nothing trained. Every file written holds group numbers only.   python mem440.py memorise|read|recount|rule OUT ... """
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
TWO = "stage333/exports/adni_n4_96_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s{}_step20000.npz"
STOP2 = "stage272/exports_ckpt/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s{}_step{}k.npz"
ONE = "stage290/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly_s{}_step{}k.npz"
MORE2 = "stage290/exports/adni_n4_96_codebatch_predict0_c512_48k_j3_aeenc_scanonly_amigo_s{}_step{}k.npz"
MORE1 = "stage290/exports/adni_n4_192_codebatch_predict0_c512_48k_j3_aeenc5_scanonly_amigo_s{}_step{}k.npz"
FILES = {  # {(side, seed): (file under adni/, checksum taken on the cluster 29 Dec 2026)}
    **{("T", s): (f"stage404/exports/final_s{s}_20000.npz", h) for s, h in zip(SEEDS, ("27af9ec65fd5", "947c06e97992", "91df82ddcfa4"))},
    **{("AE", s): (f"stage353/exports/final_s{s}_40000.npz", h) for s, h in zip(SEEDS, ("83002e4d6751", "216469a0f975", "7ffb52cc6255"))},
    **{("S", s): (TWO.format(s), h) for s, h in zip(SEEDS, ("8f8d0ba8fc6c", "f0a165c58f89", "e36dc258eb2e"))},
    **{("Rstop", s): (STOP2.format(s, k), h) for s, k, h in zip(SEEDS, (8, 16, 8), ("29212ee9aaf6", "0dd3c0132ad9", "2de3e93819fb"))},
    **{("G2", s): (MORE2.format(s, k), h) for s, k, h in zip(SEEDS, (44, 46, 38), ("aef4638617d3", "17f3e55914da", "b49a162e3853"))},
    **{("R1", s): (ONE.format(s, k), h) for s, k, h in zip(SEEDS, (16, 10, 12), ("8692c5af8675", "2a2a2f66e123", "3a5f6d91ff55"))},
    **{("G1", s): (MORE1.format(s, k), h) for s, k, h in zip(SEEDS, (48, 48, 46), ("c130c5ab33d2", "a7cb7939df46", "53f2f06070a2"))},
}
KEYS = list(FILES)
SIDES = ("T", "AE", "S", "Rstop", "G2", "R1", "G1")
SAVED_DROPS = {"R1": {42: .30046, 1: .29427, 2: .2841}, "Rstop": {42: .17981, 1: .23497, 2: .113}}  # stage 290's own-part drops
TRAINED, NEW, DRAWS, UNITS, TOP = 710, 272, 10, 512, 20
PAIRS = (("T", "AE", "both scans", "VERDICT"), ("T", "AE", "one scan", "SECOND, no verdict"), ("S", "AE", "both scans", "described"), ("S", "AE", "one scan", "described"))
MORE = (("G2", "Rstop"), ("G1", "R1"))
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
    preds, y, _, _ = readings(a, second, [k for k in KEYS if k[0] in ("T", "AE")])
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
    own = list(SIDES)
    rows = Parallel(n_jobs=min(a.jobs, len(own)))(delayed(measured)({s: (top[side, s][:, :n], top[side, s][:, n:]) for s in SEEDS}, labels) for side in own)
    out["own"] = {side: {str(s): r["own"] for s, r in row.items()} for side, row in zip(own, rows)}
    plain = {}
    for side in SIDES:
        for k in [k for k in KEYS if k[0] == side]:
            got = [plain_drop(top[k], n)]
            plain.setdefault(side, {})[str(k[1])] = {"trained on": [g[0] for g in got], "new": [g[1] for g in got]}
    out["plain"] = plain
    gap = max(abs(out["own"][side][str(s)]["drop"] - v) for side, saved in SAVED_DROPS.items() for s, v in saved.items())
    out["gate"] = {"largest distance to the saved drops of R1 and Rstop": gap, "passes": bool(gap <= .002)}
    Path(a.out).write_text(json.dumps(out, default=float))
    print(f"MEMORISED; G2 {'passes' if gap <= .002 else 'FAILS'}: the saved drops of R1 and Rstop within {gap:.5f}", flush=True)


def measured(codes_, labels):
    return module("mem222", STAGES / "stage222/memorisation.py").measure(codes_, labels)


def plain_drop(p, n):
    M = module("mem222", STAGES / "stage222/memorisation.py")
    m, s = p[:, :n].mean(1, keepdims=True), p[:, :n].std(1, keepdims=True) + 1e-12
    z = (p - m) / s
    return M.cross_view(z[:, :n], z[:, n:])


def rule(a):
    mem, d, again = (json.loads(Path(f).read_text()) for f in (a.mem, a.saved, a.recount))
    if not mem["gate"]["passes"] or d["shuffled"] > .02 or not again["passes"]:
        raise SystemExit("a gate failed: nothing is read")
    res = {"own": {}, "plain": {}, "read": {}, "cost": {}, "extra": {}, "more people": {}}
    lines = [f"GATES PASS: checksums and people; saved drops within {list(mem['gate'].values())[0]:.5f}; nobody taught and scored; second program within {again['largest distance']:.1e}; shuffled people read {d['shuffled']:.4f}",
             "== Part 1: own-part drop (seeds 42, 1, 2; .027 is noise)"]
    for side in SIDES:
        v = [mem["own"][side][str(s)]["drop"] for s in SEEDS]
        m = float(np.median(v))
        word = "MEMORISES" if m >= MARGIN else "LITTLE" if m >= NOISE else "NO"
        res["own"][side] = {"drops": v, "median": m, "word": word}
        lines.append(f"{side:5s} " + ", ".join(f"{x:.3f}" for x in v) + f"; median {m:.3f}: {word}")
    lines.append("-- plain drop: T1 half against FLAIR half, trained on / new / drop (mean of runs)")
    for side in SIDES:
        t, w = (float(np.mean([np.mean(v[k]) for v in mem["plain"][side].values()])) for k in ("trained on", "new"))
        res["plain"][side] = [t, w, t - w]
        lines.append(f"{side:5s} {t:.3f} / {w:.3f} / {t - w:+.3f}")
    r2 = {k: np.array(v) for k, v in d["r2"].items()}

    def runs(side, scans, t):
        g = lambda h: np.mean([r2[f"{side}|{q}|{h}|{t}"] for q in SEEDS], 0)
        return g("side") if scans == "both scans" else (g("T1") + g("FLAIR")) / 2

    span = lambda v: [float(v[0]), *(float(q) for q in np.percentile(v[1:], [2.5, 97.5]))]
    f = lambda v: f"{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]"
    cost = {(side, scans): runs(side, scans, "N") - runs(side, scans, "T") for side in SIDES for scans in SCANS}
    for scans in SCANS:
        lines.append(f"== Part 2, {scans}: reading taught on new (N), as many trained on (T10), all 710; cost N - T10")
        for side in SIDES:
            v = [float(runs(side, scans, q)[0]) for q in ("N", "T", "all")]
            res["read"][f"{side}; {scans}"], res["cost"][f"{side}; {scans}"] = v, span(cost[side, scans])
            lines.append(f"{side:5s} {v[0]:.3f} / {v[1]:.3f} / {v[2]:.3f}; cost {f(span(cost[side, scans]))}")
    lines.append("== Part 2: extra cost and the lead")
    for c, b, scans, part in PAIRS:
        e = span(cost[c, scans] - cost[b, scans])
        word = "MEMORISING HIDES PART OF THE LEAD" if e[0] >= HURT and e[1] > 0 else "IT DOES NOT, BY THIS ROUTE" if e[2] < HURT else "CANNOT TELL"
        word = "no word" if part == "described" else word
        gaps = [span(runs(c, scans, q) - runs(b, scans, q)) for q in ("N", "T", "all")]
        res["extra"][f"{c} - {b}; {scans}"] = {"part": part, "extra": e, "word": word, "lead N, T10, all": gaps}
        lines.append(f"{part}: {c} - {b}, {scans}: extra cost {f(e)}: {word}; lead under N {f(gaps[0])}, T10 {f(gaps[1])}, all {f(gaps[2])}")
    lines.append("== Part 3: more people (stage 290 measured these drops first: RULES_ADD.md, 2)")
    for g, r in MORE:
        now, was = res["own"][g]["median"], res["own"][r]["median"]
        word = "NOTHING TO CURE" if was < MARGIN else "MORE PEOPLE CURE MEMORISING" if now <= was / 2 else "HELP" if was - now >= MARGIN else "NO CLEAR HELP"
        change = {scans: span(runs(g, scans, "all") - runs(r, scans, "all")) for scans in SCANS}
        res["more people"][f"{g} - {r}"] = {"medians": [was, now], "word": word, "change in reading, all 710": change}
        lines.append(f"{g} against {r}: median drop {was:.3f} -> {now:.3f}: {word}; change in reading, all 710: both scans {f(change['both scans'])}, one scan {f(change['one scan'])}")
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
