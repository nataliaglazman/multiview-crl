"""Stage 418, attempt M (rules: RULES_N2.md): two new splits of the ADNI people.
  python split418.py make O --adni A                       the splits and their scans (files with people's rows: they stay on the cluster)
  python split418.py sets|reads|bias|result O --adni A [--jobs J]"""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np

H, SPLITS, HELD, NEAR, RUNS = Path(__file__).resolve().parent, ("a", "b"), int(os.environ.get("S418_HELD", 272)), .80, {"a": 42, "b": 1}
FILE = "adni_n4_96_codebatch_predict0_new418{}_c512_20k_j1p5_aeenc_scanonly_s{}_step20000.npz"
SETS = {n: n.split("+") for n in ("c", "t512N", "t128N", "as128N", "c+t128N", "c+as128N", "c+t512N")}
OUT, ALONE = {"zc": ["zc"], "zt512": ["zt512"]}, ("c", "t512N")
MINE, BASE = "t512N", "c"


def twins(scans):
    """People whose scan correlates NEAR or more with another person's."""
    import all371 as X

    found = set()
    for x in scans:
        found |= set(X.alike(x)[0].ravel().tolist())
    return found


def draw(groups, can, seed=418):
    """Two sets of HELD people without overlap, in the shares of the groups. groups: a word for everybody; can: who may be drawn."""
    rng, words = np.random.default_rng(seed), sorted(set(groups[can]))
    order = {g: rng.permutation(can[groups[can] == g]) for g in words}
    share = np.array([len(order[g]) for g in words]) * HELD / len(can)
    n = np.floor(share).astype(int)
    n[np.argsort(-(share - n))[:HELD - n.sum()]] += 1
    return [np.sort(np.concatenate([order[g][i * k:(i + 1) * k] for g, k in zip(words, n)])) for i in range(2)]


def make(a):
    import layers409 as L
    import levels_real418 as J

    O, A = a.o, a.adni
    ids = np.load(A / "stage384/ids.npy").astype(str)
    with np.load(A / "stage384/local/people.npz") as d:
        old = {k: d[k] for k in d.files}
    n = int(old["n_train"])
    x = J.scans(A, "bank_n4_96")
    with open(A / "bank_n4_64/manifest.csv", newline="") as f:
        group = {r["subject"]: r["group"] for r in csv.DictReader(f)}
    pairs, words = twins(x), np.array([group.get(i, "") for i in ids])
    measured, first = old["rows"][~old["held"].astype(bool)], old["rows"][old["held"].astype(bool)]
    can = np.array([i for i in measured if i not in pairs])
    held = draw(words, can)
    others = np.setdiff1d(np.arange(n, len(ids)), first)
    for s, new in zip(SPLITS, held):
        train = np.concatenate([np.setdiff1d(np.arange(n), new), first])
        order = np.concatenate([train, others, new])
        if len(train) != n or not np.array_equal(np.sort(order), np.arange(len(ids))) or set(new) & set(first):
            raise SystemExit("A CHECK FAILS: the split does not hold everybody once")
        bank = O / s / "bank_n4_96"
        bank.mkdir(parents=True, exist_ok=True)
        (O / s / "local").mkdir(exist_ok=True)
        cut = np.cumsum([0, n, len(others), len(new)])
        for name, lo, hi in zip(L.SPLITS, cut, cut[1:]):
            np.save(bank / f"{name}_ids.npy", ids[order[lo:hi]])
            for v, y in zip(L.VIEWS, x):
                np.save(bank / f"{name}_{v}.npy", y[order[lo:hi]])
        (bank / "bank_meta.json").write_text((A / "bank_n4_96/bank_meta.json").read_text())
        at = np.empty(len(ids), int)
        at[order] = np.arange(len(ids))
        rows = at[old["rows"]]
        np.savez(O / s / "local/people.npz", **{**old, "rows": rows, "held": rows >= n + len(others), "seed": int(old["seed"]) + SPLITS.index(s)})
        np.save(O / s / "local/order.npy", order)
        np.save(O / s / "ids.npy", ids[order])
        print(json.dumps({"split": s, "training": len(train), "measured training": int((rows < n).sum()), "new": len(new), "of them in the first split's training": int((new < n).sum()), "others": len(others), "diagnosis groups of the new": sorted(np.unique(words[new], return_counts=True)[1].tolist()),
                          "of all measured training": sorted(np.unique(words[measured], return_counts=True)[1].tolist())}), flush=True)
    print("SPLITS DONE", len(pairs), "people with a near-twin; the two splits share", len(set(held[0]) & set(held[1])), "new people", flush=True)


def sets(a):
    import aside418 as S
    import layers409 as L
    import levels_real418 as J
    import local418 as D
    import look418 as K
    import read384 as Q

    for s in SPLITS:
        O, x = a.o / s, J.scans(a.o / s, "bank_n4_96")
        for f in ("reads", "bias"):
            (O / f).mkdir(exist_ok=True)
        if not (O / "local/own.npz").exists():
            (O / "local/own.npz").symlink_to((a.adni / "stage418l/local/own.npz").resolve())
        with np.load(O / "local/people.npz") as d:
            n = int(d["n_train"])
        if n != L.N:
            raise SystemExit("another number of training people")
        p, pc, ids = Q.people_of(O, "all"), Q.people_of(O, "cov"), np.load(O / "ids.npy").astype(str)
        code, who = Q.code_file(a.o / f"exports/{FILE.format(s, RUNS[s])}")
        if not np.array_equal(np.concatenate(who), ids) or code.shape != (2, len(ids), 512):
            raise SystemExit("a code of other people, or of another size")
        wmh, old = np.load(a.adni / "stage418l/local/wmh.npy"), np.load(a.adni / "stage384/local/people.npz")
        if not np.array_equal(p.y, old["y"]):
            raise SystemExit("the 982 people are in another order")
        np.save(O / "local/wmh.npy", wmh)
        K.N_FIT = n
        shape, vox = x[0].shape[1:], K.flat(x)
        del x
        plain, local = [D.numbers(y, 128) for _, y in vox], [D.numbers(D.seven(at, y, shape, own=False)) for at, y in vox]
        J.save(O, "c", list(code), p)
        J.save(O, "t512N", L.turned(local), p)
        J.save(O, "t128N", L.turned([y[:, :128] for y in local]), p)
        J.save(O, "as128N", L.turned(plain), p)
        S.store(O, "zc", list(code), pc.folds, pc.rows, pc.cov)
        S.store(O, "zt512", L.turned(local), pc.folds, pc.rows, pc.cov)
        np.savez(O / "local/new_codes.npz", c=code[:, p.rows[p.held]], t512N=np.stack(L.turned(local))[:, p.rows[p.held]])   # one row a person: stays on the cluster
    print("SETS", flush=True)


def alone_one(O, name, how):
    """The reader fitted on the new people alone, five folds of them: 1 - R2, (1,001, 253)."""
    import bias304 as F
    import levels_real418 as J
    import read384 as Q
    import score260

    path = O / f"reads/alone_{name}_{how}.npy"
    if path.exists():
        return
    p = Q.people_of(O, "all")
    y, n = p.y[p.held], int(p.held.sum())
    m = (y - y.mean(0)) / y.std(0)
    folds = [(np.setdiff1d(np.arange(n), h), h) for h in np.array_split(np.random.default_rng(418).permutation(n), 5)]
    with np.load(O / "local/new_codes.npz") as d:
        x = d[name]
    k, wide = 0.0, 0.0
    for v in {"T1": (0,), "FLAIR": (1,), "side": (0, 1)}[how]:
        g, w = J.product(x[v].astype(np.float64), folds, False)
        k, wide = k + g, wide + w
    pred, grid = np.zeros(m.shape), score260.GRIDS["wide"]
    for f, (fit, out) in enumerate(folds):
        pred[out] = score260.kprime_columns(Q.kernel_of(k[f], wide[f], fit, out, grid), m[fit], grid["ridge"])[0]
    np.save(path, F.unread(F.weights(n, p.seed), m, pred))


def read_one(O, name, how, what):
    import aside418 as S

    if what == "alone":
        alone_one(O, name, how)
    elif what == "lesion":
        S.lesion_one(O, name, how, SETS[name])
    else:
        S.read_one(O, name, how, SETS.get(name) or OUT[name])


def bias_one(O, name):
    import aside418 as S

    S.bias_one(O, name, SETS.get(name) or OUT[name])


def reads(a):
    from joblib import Parallel, delayed

    todo = [(a.o / s, n, h, w) for s in SPLITS for h in ("T1", "FLAIR", "side") for w, names in (("read", [*SETS, *OUT]), ("lesion", SETS), ("alone", ALONE)) for n in names]
    Parallel(n_jobs=a.jobs)(delayed(read_one)(*t) for t in todo)
    print("READS", len(todo), flush=True)


def bias(a):
    from joblib import Parallel, delayed

    Parallel(n_jobs=a.jobs)(delayed(bias_one)(a.o / s, n) for s in SPLITS for n in [*SETS, *OUT])
    print("BIAS", flush=True)


def verdict(less, more, each):
    """less, more: the pooled gains [middle, low, high]; each: the four gains of the single splits."""
    if less[0] < .02 or more[0] < .03:
        return "NOT CONFIRMED"
    return "CONFIRMED" if less[1] > 0 and more[1] > 0 and min(each) > 0 else "CAN'T TELL"


def result(a):
    import all371 as X
    import local418 as D
    import read406 as V
    import real_k418 as R

    main, kinds = X.weights(X.COUNTS), R.tissue()
    lesion, zero, ten = (np.array(X.NAMES) == D.LESION).astype(float), np.zeros(253), np.zeros(10)
    faint = np.isin(X.NAMES, json.loads((H / "groups419.json").read_text())["groups"]["faint"])
    columns = {"whole": np.r_[main, zero, ten], "own": np.r_[zero, main, ten], "own, faint third": np.r_[zero, faint / faint.sum(), ten], "lesion load, T1": np.r_[lesion, zero, ten], **{f"whole, {k}": np.r_[v, zero, ten] for k, v in kinds.items()}}
    seen, left = {}, {}
    for s in SPLITS:
        O = a.o / s
        for n in [*SETS, *OUT]:
            for h in D.HOWS:
                r = 1 - np.load(O / f"reads/{'cov_' if n in OUT else ''}{n}_{h}.npy")
                seen |= {(s, n, h, c): r @ w for c, w in columns.items()}
                if n in SETS:
                    seen[s, n, h, "lesion volume, FLAIR"] = 1 - np.load(O / f"reads/wmh_{n}_{h}.npy")[:, 0]
                if n in ALONE:
                    seen[s, n, h, "whole, reader fitted on new people only"] = (1 - np.load(O / f"reads/alone_{n}_{h}.npy")) @ main
            with np.load(O / f"bias/{n}_0_side.npz") as d:
                left |= {(s, n, k): d[k] @ main for k in ("usual", "bias", "price")}
    if not all(np.isfinite(x).all() for x in (*seen.values(), *left.values())):
        raise SystemExit("A CHECK FAILS: not finite")
    gain = lambda x, y, c, s: seen[s, x, "side", c] - seen[s, y, "side", c]
    less = lambda x, y, s, k="usual": left[s, y, k] - left[s, x, k]
    both = lambda f: {**{s: V.ends(f(s)) for s in SPLITS}, "pooled": V.ends(np.mean([f(s) for s in SPLITS], 0))}
    out = {"compared": {}, "sets": {}}
    for x, y in ((MINE, BASE), ("t128N", BASE), ("c+t128N", "c+as128N"), ("c+t128N", BASE), ("c+t512N", BASE), ("c+t512N", MINE), ("zt512", "zc")):
        cols = [c for c in (*columns, "lesion volume, FLAIR", "whole, reader fitted on new people only") if ("a", x, "side", c) in seen and ("a", y, "side", c) in seen]
        out["compared"][f"{x} against {y}"] = {"less bias by": both(lambda s: less(x, y, s)), "gentler": both(lambda s: less(x, y, s, "bias")), **{c: both(lambda s, c=c: gain(x, y, c, s)) for c in cols}}
    v = out["compared"][f"{MINE} against {BASE}"]
    out["question 1"] = {"less bias by": v["less bias by"], "R2": v["whole"], "word": verdict(v["less bias by"]["pooled"], v["whole"]["pooled"], [v[k][s][0] for k in ("less bias by", "whole") for s in SPLITS])}
    for n in [*SETS, *OUT]:
        out["sets"][n] = {s: {**{f"bias, {k}": float(left[s, n, k][0]) for k in ("usual", "bias")}, **{f"{c}, {h}": float(seen[s, n, h, c][0]) for c in (*columns, "lesion volume, FLAIR", "whole, reader fitted on new people only") for h in D.HOWS if (s, n, h, c) in seen}} for s in SPLITS}
    (a.o / "result.json").write_text(json.dumps(out, indent=1))
    f3 = lambda w: f"{w[0]:+.3f} [{w[1]:+.3f}, {w[2]:+.3f}]"
    each = lambda w: f"{f3(w['pooled'])} (a {f3(w['a'])}, b {f3(w['b'])})"
    q = out["question 1"]
    lines = [f"QUESTION 1, local detail alone (512) against the usual contrastive code, two new splits: {q['word']}; less bias by {each(q['less bias by'])} (line .02); R2 {each(q['R2'])} (line .03)", "", "c: contrastive; t: local detail; as: plain patterns; z: scanner, age and sex taken out. above 0: the first is better"]
    lines += [f"{k}: " + "; ".join(f"{c} {each(w)}" for c, w in v.items()) for k, v in out["compared"].items()]
    lines += ["", "set, split | bias usual | gentler | whole | own | own, faint third | lesion load T1 (R2, T1, FLAIR, both)"]
    lines += [f"{n}, {s} | {v['bias, usual']:.3f} | {v['bias, bias']:.3f} | " + " | ".join(", ".join(f"{v[f'{c}, {h}']:.3f}" for h in D.HOWS) for c in list(columns)[:4]) for n, w in out["sets"].items() for s, v in w.items()]
    (a.o / "result.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nRESULT DONE", flush=True)


def main():
    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("make", "sets", "reads", "bias", "result"))
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--jobs", type=int, default=8)
    a = q.parse_args()
    import look418

    look418.free()
    a.o.mkdir(parents=True, exist_ok=True)
    globals()[a.what](a)


if __name__ == "__main__":
    import split418  # so that workers load these functions by name

    split418.main()
