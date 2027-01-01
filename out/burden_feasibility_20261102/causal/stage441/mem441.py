"""Stage 441 (rules: RULES.md and RULES_ADD.md, frozen before this code; stage 440's mem440.py on three splits): the same people, seen by one network and new to another: does memorising hide part of contrastive's lead?
Saved codes, nothing trained. Every file written holds group numbers only.   python mem441.py memorise|read|rule OUT --adni DIR ... """
import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent
STAGES = H.parent
SPLITS, SIDES, SEEDS = ("P", "a", "b"), ("T", "AE"), (42, 1)
STEPS = {"T": 20000, "AE": 40000}
FILES = {("P", m, s): f"stage{d}/exports/final_s{s}_{STEPS[m]}.npz" for m, d in (("T", 404), ("AE", 353)) for s in SEEDS}
FILES |= {(q, m, s): f"stage438/exports/{m}_{q}_s{s}.npz" for q in ("a", "b") for m in SIDES for s in SEEDS}
KEYS = list(FILES)
LISTS = {"P": "stage384", "a": "stage418n2/a", "b": "stage418n2/b"}
MEASURED, NEW, TRAIN, DRAWS, UNITS, TOP = 982, 272, 1121, 10, 512, 20
HOWS = ("T1", "FLAIR", "side")
SCANS = ("both scans", "one scan")
HURT = .01


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def people(adni):
    """(IDs of the 982 in stage 440's order, group 0 P, 1 A, 2 B, or -1; measures; {split: its training IDs})."""
    group, trained = None, {}
    for g, s in enumerate(SPLITS):
        ids = np.load(adni / LISTS[s] / "ids.npy").astype(str)
        with np.load(adni / LISTS[s] / "local/people.npz") as d:
            rows, held, n, y, seed = d["rows"], d["held"].astype(bool), int(d["n_train"]), d["y"], int(d["seed"])
        if s == "P":
            order = np.argsort(rows, kind="stable")  # the 710 trained on, then the 272
            who, values, group, first = ids[rows[order]], y[order], np.full(len(rows), -1), seed
        trained[s] = set(ids[:n])
        if not np.array_equal(ids[rows[order]], who) or not np.array_equal(y[order], values) or n != TRAIN or len(trained[s]) != n or len(set(ids)) != len(ids):
            raise SystemExit(f"GATE FAILS: split {s} has other people or measures")
        mine = held[order]
        if mine.sum() != NEW or (group[mine] != -1).any():
            raise SystemExit("GATE FAILS: a group has another size, or somebody is in two groups")
        group[mine] = g
    if len(set(who)) != MEASURED or values.shape != (MEASURED, 253) or not np.isfinite(values).all():
        raise SystemExit("GATE FAILS: other people or measures")
    return who, group, values, trained, first


def codes(adni, trained):
    """{(split, side, seed): ((2, people, 512) in the file's order, training people first; its IDs)}."""
    out = {}
    for key, f in FILES.items():
        with np.load(adni / f) as d:
            ids = [d[f"ids_{s}"].astype(str) for s in ("train", "val", "test")]
            x = np.concatenate([d[f"code_{s}"] for s in ("train", "val", "test")], axis=1).astype(np.float64)
            step = int(json.loads(str(d["meta"]))["step"])
        if set(ids[0]) != trained[key[0]] or len(ids[0]) != TRAIN or x.shape != (2, sum(map(len, ids)), UNITS) or not np.isfinite(x).all() or step != STEPS[key[1]]:
            raise SystemExit(f"GATE FAILS: {key}: other training people than its split's list, another size or another step ({x.shape}, step {step})")
        out[key] = x, np.concatenate(ids)
    return out


def plan(g, group):
    """[(which teaching, draw, taught rows, scored rows)] for the networks of split g."""
    own, others = np.flatnonzero(group == g), [np.flatnonzero(group == o) for o in range(3) if o != g]
    r, q, out = np.random.default_rng([441, g] if g else 391), np.random.default_rng([441, g, 1]), []
    for f, held in enumerate(np.array_split(own[r.permutation(NEW)], 5)):
        rest = np.setdiff1d(own, held)
        out.append(("N", 0, rest, held))
        for d in range(DRAWS):
            some = [len(rest) // 2 + (len(rest) % 2 and (d + f) % 2 == i) for i in (0, 1)]
            out.append(("S", d, np.sort(np.concatenate([q.choice(o, k, replace=False) for o, k in zip(others, some)])), held))
        out.append(("all", 0, np.flatnonzero(group != g), held))
    return out


def check_plan(jobs, who, group, g, trained):
    if sorted(np.concatenate([h for t, _, _, h in jobs if t == "N"]).tolist()) != np.flatnonzero(group == g).tolist():
        raise SystemExit("GATE FAILS: somebody of the group is scored twice or never")
    for t, _, fit, held in jobs:
        seen = [w in trained for w in who[fit]]
        if set(who[fit]) & set(who[held]) or len(set(who[fit])) != len(fit):
            raise SystemExit("GATE FAILS: somebody is both taught and scored, or taught twice")
        if any(w in trained for w in who[held]) or (any(seen) if t == "N" else not all(seen)):
            raise SystemExit("GATE FAILS: a teacher or a scored person has the wrong history with this network")
        if t == "S" and (len(fit) != NEW - len(held) or abs(np.diff(np.unique(group[fit], return_counts=True)[1])).max() > 1 or (group[fit] == g).any()):
            raise SystemExit("GATE FAILS: the trained-on teachers are not as many, or not half from each group")


def shape(x, how):
    return np.hstack(list(x)) if how == "side" else x[HOWS.index(how)]


def ridge(x, y, fit, held):
    import ways386 as W

    a, b = W.scaled(x[fit], x[held])
    return W.one_ridge(a, b, y[fit])[0]


def read(a):
    from joblib import Parallel, delayed

    import combine386 as X

    t0, adni = time.time(), Path(a.adni)
    who, group, y, trained, seed = people(adni)
    data, plans = {}, {}
    for key, (x, ids) in codes(adni, trained).items():
        at = {w: i for i, w in enumerate(ids)}
        data[key] = x[:, [at[w] for w in who]]
    for g, s in enumerate(SPLITS):
        plans[s] = plan(g, group)
        check_plan(plans[s], who, group, g, trained[s])
    todo = [(k, h, j) for k in KEYS for h in HOWS for j in range(len(plans[k[0]]))]
    got = Parallel(n_jobs=a.jobs)(delayed(ridge)(shape(data[k], h), y, *plans[k[0]][j][2:]) for k, h, j in todo)
    out, floor, preds = {}, {}, {}
    place = {s: {int(r): i for i, r in enumerate(np.flatnonzero(group == g))} for g, s in enumerate(SPLITS)}
    for (k, h, j), p in zip(todo, got):
        t, d, _, held = plans[k[0]][j]
        preds.setdefault((k, h, t, d), np.full((NEW, y.shape[1]), np.nan))[[place[k[0]][int(r)] for r in held]] = p
    weights = {}
    for g, s in enumerate(SPLITS):
        idx = np.random.default_rng([441, g] if g else seed).integers(0, NEW, (1000, NEW))
        weights[s] = np.vstack([np.ones(NEW), [np.bincount(i, minlength=NEW) for i in idx]]).astype(float)
        mixed, p = np.random.default_rng([441, g, 4]).permutation(len(y)), np.zeros((NEW, y.shape[1]))
        for t, _, fit, held in plans[s]:
            if t == "all":
                p[[place[s][int(r)] for r in held]] = ridge(shape(data[s, "T", 42], "side")[mixed], y, fit, held)
        floor[s] = float(X.kinds(X.r2_of(y[group == g], p))[X.ALIKE][0])
    for (k, h, t, d), p in preds.items():
        out.setdefault((k, h, t), []).append(X.kinds(X.r2_of(y[group == SPLITS.index(k[0])], p, weights[k[0]]))[X.ALIKE])
    out = {f"{k[0]}|{k[1]}|{k[2]}|{h}|{t}": np.mean(v, 0) for (k, h, t), v in out.items()}
    if not all(np.isfinite(v).all() for v in out.values()):
        raise SystemExit("GATE FAILS: a reading is not finite")
    ref = json.loads(Path(a.ref).read_text())["r2"]
    far = {t: max(float(np.abs(out[f"P|{m}|{s}|{h}|{t}"] - np.array(ref[f"{m}|{s}|{h}|{t}"])).max()) for m in SIDES for s in SEEDS for h in HOWS) for t in ("N", "all")}
    Path(a.out).write_text(json.dumps({"r2": {k: v.tolist() for k, v in out.items()}, "shuffled": floor, "stage 440": far}))
    print(f"READ {len(out)} readings; shuffled people at most {max(floor.values()):.4f}; stage 440's N readings again within {far['N']:.1e}, its 'all' within {far['all']:.1e} ({time.time() - t0:.0f} s)", flush=True)


def memorise(a):
    from joblib import Parallel, delayed

    S = module("stab222", STAGES / "stage222/seed_stability.py")
    *_, trained, _ = people(Path(a.adni))
    top = {k: S.reduce(x, np.arange(TRAIN), TOP) for k, (x, _) in codes(Path(a.adni), trained).items()}
    pairs = [(s, m) for s in SPLITS for m in SIDES]
    own = Parallel(n_jobs=min(a.jobs, len(pairs)))(delayed(measured)({q: (top[s, m, q][:, :TRAIN], top[s, m, q][:, TRAIN:]) for q in SEEDS}) for s, m in pairs)
    plain = {f"{k[0]}|{k[1]}|{k[2]}": plain_drop(p) for k, p in top.items()}
    Path(a.out).write_text(json.dumps({"own": {f"{s}|{m}|{q}": r[str(q)]["own"] for (s, m), r in zip(pairs, own) for q in SEEDS}, "plain": plain}, default=float))
    print("MEMORISED", len(plain), "networks", flush=True)


def measured(codes_):
    M = module("mem222", STAGES / "stage222/memorisation.py")
    return M.measure(codes_, M.fold_labels(TRAIN))


def plain_drop(p):
    M = module("mem222", STAGES / "stage222/memorisation.py")
    m, s = p[:, :TRAIN].mean(1, keepdims=True), p[:, :TRAIN].std(1, keepdims=True) + 1e-12
    z = (p - m) / s
    return M.cross_view(z[:, :TRAIN], z[:, TRAIN:])


def span(v):
    return [float(v[0]), *(float(q) for q in np.percentile(v[1:], [2.5, 97.5]))]


def word_of(e, each):
    """The rules' word. e: the extra cost and its interval; each: the extra cost in split a and in split b."""
    if e[0] >= HURT and e[1] > 0 and np.sign(each[0]) == np.sign(each[1]):
        return "MEMORISING HIDES PART OF THE LEAD"
    return "IT DOES NOT, BY THIS ROUTE" if e[2] < HURT else "CANNOT TELL"


def rule(a):
    mem, d, again = (json.loads(Path(f).read_text()) for f in (a.mem, a.saved, a.recount))
    floor, far = max(d["shuffled"].values()), d["stage 440"]
    if floor > .02 or not far["N"] <= 1e-6 or not again["passes"]:
        raise SystemExit(f"a gate failed, nothing is read: shuffled people {floor:.4f}, stage 440's N readings {far['N']:.1e}, second program {again['passes']}")
    r2 = {k: np.array(v) for k, v in d["r2"].items()}

    def runs(s, m, scans, t):
        g = lambda h: np.mean([r2[f"{s}|{m}|{q}|{h}|{t}"] for q in SEEDS], 0)
        return g("side") if scans == "both scans" else (g("T1") + g("FLAIR")) / 2

    pool = lambda f, splits: np.mean([f(s) for s in splits], 0)
    cost = lambda m, scans: lambda s: runs(s, m, scans, "N") - runs(s, m, scans, "S")
    extra = lambda scans: lambda s: cost("T", scans)(s) - cost("AE", scans)(s)
    lead = lambda scans, t: lambda s: runs(s, "T", scans, t) - runs(s, "AE", scans, t)
    f = lambda v: f"{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]"
    sets = {"a and b": ("a", "b"), "all three splits": SPLITS, "split a": ("a",), "split b": ("b",), "paper's split": ("P",)}
    res = {"answer": {}, "extra": {}, "cost": {}, "lead": {}, "reading": {}, "drops": {}}
    lines = [f"GATES PASS: checksums; nobody both taught and scored; every N teacher new, every S teacher trained on; stage 440's N readings again within {far['N']:.1e}; second program within {again['largest distance']:.1e}; shuffled people read at most {floor:.4f}"]
    for scans in SCANS:
        e, each = span(pool(extra(scans), ("a", "b"))), [float(extra(scans)(s)[0]) for s in ("a", "b")]
        if max(abs(x - y) for x, y in zip(e, again["extra"][scans])) > 1e-6:
            raise SystemExit("GATE FAILS: the second program has another extra cost")
        res["answer"][scans] = {"extra": e, "each split": each, "word": word_of(e, each)}
        lines.append(f"{'VERDICT' if scans == 'both scans' else 'SECOND, no verdict'}, {scans}, splits a and b: extra cost T - AE {f(e)} (a {each[0]:+.4f}, b {each[1]:+.4f}): {word_of(e, each)}")
    for scans in SCANS:
        lines.append(f"== described, {scans}")
        for name, splits in sets.items():
            res["extra"][f"{name}; {scans}"] = span(pool(extra(scans), splits))
            lines.append(f"{name}: extra cost {f(span(pool(extra(scans), splits)))}")
            for m in SIDES:
                v = [float(pool(lambda s: runs(s, m, scans, t), splits)[0]) for t in ("N", "S", "all")]
                res["reading"][f"{name}; {m}; {scans}"], res["cost"][f"{name}; {m}; {scans}"] = v, span(pool(cost(m, scans), splits))
                lines.append(f"  {m:2s} reads {v[0]:.3f} taught on new (N) / {v[1]:.3f} on as many trained on (S) / {v[2]:.3f} on all 710; cost N - S {f(span(pool(cost(m, scans), splits)))}")
            gaps = {t: span(pool(lead(scans, t), splits)) for t in ("N", "S", "all")}
            res["lead"][f"{name}; {scans}"] = gaps
            lines.append("  lead T - AE: " + ", ".join(f"{t} {f(v)}" for t, v in gaps.items()))
    lines.append("== described: own-part drop (two seeds: not stage 440's three-seed measure) and plain drop, seeds 42, 1; plain also trained on / new")
    for s in SPLITS:
        for m in SIDES:
            own, plain = [mem["own"][f"{s}|{m}|{q}"]["drop"] for q in SEEDS], [mem["plain"][f"{s}|{m}|{q}"] for q in SEEDS]
            res["drops"][f"{s}; {m}"] = {"own": own, "plain": plain}
            lines.append(f"{s} {m:2s} own " + ", ".join(f"{x:.3f}" for x in own) + "; plain " + ", ".join(f"{t - n:+.3f} ({t:.3f} / {n:.3f})" for t, n in plain))
    text = "\n".join(lines) + "\n"
    Path(a.out).write_text(text)
    Path(a.out).with_suffix(".json").write_text(json.dumps(res, indent=1))
    print(text)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("memorise", "read", "rule"))
    p.add_argument("out")
    for k in ("adni", "ref", "saved", "mem", "recount"):
        p.add_argument(f"--{k}")
    p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args()
    {"memorise": memorise, "read": read, "rule": rule}[a.cmd](a)


if __name__ == "__main__":
    main()
