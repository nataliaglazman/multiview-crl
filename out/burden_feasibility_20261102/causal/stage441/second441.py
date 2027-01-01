"""Stage 441, the second program: stage 441's readings and extra costs worked out again without mem441.py's code (scikit-learn's ridge, people looked up by ID, resampled people picked out one by one). Group numbers only.
   python second441.py OUT.json --adni DIR --saved read.json --names measures371.json --jobs 8"""
import argparse
import json
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

SEEDS = (42, 1)
WHERE = {"P": "stage384", "a": "stage418n2/a", "b": "stage418n2/b"}


def table(adni):
    first, group, train, y = None, {}, {}, {}
    for s, f in WHERE.items():
        ids = [str(i) for i in np.load(adni / f / "ids.npy")]
        d = np.load(adni / f / "local/people.npz")
        measured = [ids[r] for r in d["rows"]]
        train[s] = set(ids[: int(d["n_train"])])
        group[s] = [i for i, h in zip(measured, d["held"]) if h]
        if s == "P":
            y = dict(zip(measured, d["y"]))
            rank = {i: r for i, r in zip(measured, d["rows"])}  # stage 440 lists people by their place in the bank
            first = int(d["seed"])
    return {s: sorted(v, key=rank.get) for s, v in group.items()}, train, y, first


def code(adni, s, m, seed):
    f = f"stage438/exports/{m}_{s}_s{seed}.npz" if s != "P" else f"stage404/exports/final_s{seed}_20000.npz" if m == "T" else f"stage353/exports/final_s{seed}_40000.npz"
    d, out = np.load(adni / f), {}
    for part in ("train", "val", "test"):
        block = d[f"code_{part}"].astype(float)
        out.update({str(who): block[:, i] for i, who in enumerate(d[f"ids_{part}"])})
    return out, {str(i) for i in d["ids_train"]}


def fit_and_read(x, y, teach, score):
    from sklearn.linear_model import RidgeCV

    xt, yt, xs = np.array([x[i] for i in teach]), np.array([y[i] for i in teach]), np.array([x[i] for i in score])
    m, s = xt.mean(0), xt.std(0) + 1e-12
    return RidgeCV(alphas=np.logspace(-3, 5, 17), alpha_per_target=True, gcv_mode="svd").fit((xt - m) / s, yt).predict((xs - m) / s)


def one(adni, s, m, seed, how, names):
    """This network's readings under N, S and all, (1 + 1000,) each: all of the group, then 1,000 redrawn groups."""
    group, train, y, first = table(adni)
    x, seen = code(adni, s, m, seed)
    own, g = group[s], "Pab".index(s)
    others = [group[o] for o in "Pab" if o != s]
    if seen != train[s] or seen & set(own) or not set(others[0]) | set(others[1]) <= seen:
        raise SystemExit("the groups are not new and trained on as they should be")
    x = {i: {"T1": v[0], "FLAIR": v[1], "side": np.concatenate(v)}[how] for i, v in x.items()}
    folds = np.array_split(np.random.default_rng([441, g] if g else 391).permutation(len(own)), 5)
    pick, pred = np.random.default_rng([441, g, 1]), {}
    everyone = sorted(set(y) - set(own))
    for f, places in enumerate(folds):
        out = set(places.tolist())
        score, rest = [own[i] for i in places], [w for i, w in enumerate(own) if i not in out]
        lessons = {("N", 0): rest, ("all", 0): everyone}
        for d in range(10):
            k = [len(rest) // 2] * 2
            k[(d + f) % 2] += len(rest) % 2
            lessons["S", d] = [o[i] for o, n in zip(others, k) for i in pick.choice(len(o), n, replace=False)]
        for t, teach in lessons.items():
            pred.setdefault(t, {}).update(zip(score, fit_and_read(x, y, teach, score)))
    truth = np.array([y[i] for i in own])
    draws = [np.arange(len(own)), *np.random.default_rng([441, g] if g else first).integers(0, len(own), (1000, len(own)))]
    kinds = [np.array([n == k for n in names]) for k in sorted(set(names))]
    res = {}
    for (t, d), p in pred.items():
        wrong, vals = (truth - np.array([p[i] for i in own])) ** 2, []
        for i in draws:
            r = 1 - wrong[i].sum(0) / (truth[i].var(0) * len(i))
            vals.append(np.mean([r[k].mean() for k in kinds]))
        res.setdefault(t, []).append(vals)
    return {f"{s}|{m}|{seed}|{how}|{t}": np.mean(v, 0) for t, v in res.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    for k in ("adni", "saved", "names"):
        p.add_argument(f"--{k}", required=True)
    p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args()
    names = [m["family"] for m in json.loads(Path(a.names).read_text())["measures"]]
    parts = Parallel(n_jobs=a.jobs)(delayed(one)(Path(a.adni), s, m, q, h, names) for s in "Pab" for m in ("T", "AE") for q in SEEDS for h in ("T1", "FLAIR", "side"))
    mine = {k: v for p_ in parts for k, v in p_.items()}
    saved = json.loads(Path(a.saved).read_text())["r2"]
    if set(mine) != set(saved):
        raise SystemExit("the two programs have other readings")
    far = max(float(np.abs(v - np.array(saved[k])).max()) for k, v in mine.items())
    extra = {}
    for scans, hows in (("both scans", ("side",)), ("one scan", ("T1", "FLAIR"))):
        v = sum(sign * way * mine[f"{s}|{m}|{q}|{h}|{t}"] for s in "ab" for m, sign in (("T", 1), ("AE", -1)) for q in SEEDS for h in hows for t, way in (("N", 1), ("S", -1))) / (4 * len(hows))
        low, high = np.quantile(v[1:], [.025, .975])
        extra[scans] = [float(v[0]), float(low), float(high)]
    Path(a.out).write_text(json.dumps({"largest distance": far, "passes": bool(far <= 1e-6), "extra": extra}))
    print(f"RECOUNT {'AGREES' if far <= 1e-6 else 'DISAGREES'}: {len(mine)} readings, each with its 1,000 draws, within {far:.1e}", flush=True)


if __name__ == "__main__":
    main()
