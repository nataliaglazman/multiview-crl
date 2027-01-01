"""Parts U2 and U3 (RULES_U2.md, RULES_U3.md). Simulated people only.
  python study_U2.py pack OUT.npz                 (lab PC) codes of the newly drawn people, turned to the main directions of the training people, true values, graph
  python study_U2.py run PACK DIR SHARD OF JOBS   the studies; kept piece by piece
  python study_U2.py graph PACK OUT.json JOBS     20 graphs a network
  python study_U2.py result                       -> U2_result.txt"""
import json
import os
import sys
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent
C, D = S.parents[1], S.parents[2]
sys.path[:0] = [str(S), str(S.parent / "simn"), str(C / "stage303"), str(C / "stage96"), str(D), str(D.parents[1])]
SCANS, STUDIES, FIRST, DRAWS, CUTS = ("T1", "FLAIR"), 200, 200, 10000, (64, 128, 256)
VIEWS, FRESH = {"T1": "t1_04", "FLAIR": "flair"}, Path("/data/natalia/stage413_fresh")
ALONE = ("nothing", "true eight", "true seven")


def turned(train, new):
    """The code on its main directions, learned in the training people (a turn of the axes: distances stay), and how many directions hold 95% of the spread there."""
    m = train.mean(0, dtype=np.float64)
    var, v = np.linalg.eigh(np.cov(train.astype(np.float64), rowvar=False))
    var, v = np.maximum(var[::-1], 0), v[:, ::-1]
    return ((new - m) @ v).astype(np.float32), int(np.searchsorted(np.cumsum(var) / var.sum(), .95) + 1)


def networks():
    """{name: (training people's codes, new people's codes)}, each (2 scans, people, numbers)"""
    s4, out = C / "stage413/codes", {}
    with np.load(s4 / "fresh30.npz") as a, np.load(s4 / "fresh31.npz") as b:
        new = {**{f"alike {s}": a[f"look-alikes {s}"] for s in (6, 7, 8)}, **{f"random {s}": a[f"random {s}"] for s in (6, 7, 8)}, **{f"detail {s}": b[f"31a {s}"] for s in (6, 7, 8)}, **{f"none {s}": b[f"none {s}"] for s in (6, 7)}}
    was = {"alike": s4 / "alikeA_512_{}_course.npz", "random": s4 / "new_512_{}_course.npz", "none": s4 / "old_512_{}_course.npz", "detail": S.parent / "m31/still_{}_course.npz"}
    for n, x in new.items():
        with np.load(str(was[n.split()[0]]).format(n[-1])) as h:
            out[n] = h["train_20000"], x
    for f in ("U2_export.npz", "U2_export2.npz"):
        with np.load(S / f) as h:
            out |= {k[:-4]: (h[f"{k[:-4]}|train"], h[k]) for k in h.files if k.endswith("|new")}
    return out


def lines():
    """The loudest patterns (as drawn, turned up) and the straight-line match of rule 17, fitted on the 2,000 training people, for the newly drawn people."""
    sys.path[:0] = [str(C / "stage413"), str(C / "stage398")]
    import cca34 as K

    chosen, out, both = json.loads((C / "stage413/cca34.json").read_text())["chosen"], {}, {}
    for kind, bank in (("drawn", D / "bank_causal_nofield_fixedpos_s302a"), ("up", K.BANK)):
        for t, view in VIEWS.items():
            at = np.load(K.STORE / f"fit_{view}.npz")["at"]
            x = np.concatenate([np.load(f, mmap_mode="r").reshape(n, -1)[:, at].astype(np.float32) for f, n in ((bank / f"train_{view}.npy", 2000), (FRESH / ("old" if kind == "drawn" else "new") / f"test_{view}.npy", 1000))])
            x -= x[:2000].mean(0, dtype=np.float64).astype(np.float32)
            p = K.patterns((x @ x.T).astype(np.float64), np.arange(2000), np.arange(2000, 3000))
            del x
            for k in (512, 128):
                out[f"loudest {k} {kind}", t] = p[0][:, :k], p[1][:, :k]
            if kind == "up":
                both[t] = p
    for k in (128, 512):
        q = chosen[str(k)]
        c = K.match(both, None if q["patterns"] == "all" else int(q["patterns"]), float(q["ridge"]))
        for t in VIEWS:
            out[f"match {k}", t] = c[t][0][:, :k], c[t][1][:, :k]
    return out


def pack(out):
    sys.path[:0] = [str(C / f"stage{k}") for k in (413, 326, 302, 296, 278)]
    import causal_bundle
    import wide413

    root, names = FRESH / "old", wide413.truth()[0]
    zc = np.load(root / "test_zc.npy").astype(np.float64)
    own = np.insert(np.asarray(causal_bundle.own_noise(zc, str(root), [0, 1, 2, 5, 6, 7, 8]), float), 3, zc[:, 3], 1)
    if not np.array_equal(zc, np.load(FRESH / "new/test_zc.npy")) or names.index("spot") != 3:
        raise SystemExit("A CHECK FAILS: other people")
    with np.load(wide413.OLD.format(6), allow_pickle=True) as b:   # the paper's eight columns of the hidden values
        old, adj = b["z_content"].astype(float), b["causal_adj"].astype(int)
    before = np.load(D / "bank_causal_nofield_fixedpos_s302a/test_zc.npy").astype(np.float64)

    def eight(q):   # stage 302's bundle302: the spot's value is .6 brain + .8 its own column
        v = q[:, [0, 1, 2, 3, 5, 6, 7, 8]].copy()
        v[:, 3] = .6 * q[:, 0] + .8 * q[:, 3]
        return v

    if np.abs(eight(before) - old).max() > 1e-4:
        raise SystemExit("A CHECK FAILS: the hidden values are other columns")
    raw = {(n, t): (a[v], b[v]) for n, (a, b) in networks().items() for v, t in enumerate(SCANS)} | lines()
    keep, wide = {}, {}
    for (n, t), (a, b) in raw.items():
        if len(a) != 2000 or len(b) != 1000 or not np.isfinite(b).all():
            raise SystemExit(f"A CHECK FAILS: {n} {t}")
        keep[f"{n}|{t}"], wide[f"{n}|{t}"] = turned(a, b)
    r2 = {k: wide413.read((x, own[:, [3]]))[0] for k, x in keep.items()}
    np.savez_compressed(out, z=eight(zc), own=own, adj=adj, names=np.array(names), r2=json.dumps(r2), wide=json.dumps(wide), **keep)
    print("PACKED", {k: (round(v, 3), wide[k]) for k, v in r2.items()})


def load(file):
    with np.load(file) as d:
        d = {k: d[k] for k in d.files}
    return {k: d.pop(k) for k in ("z", "own", "adj")} | {"names": d.pop("names").tolist(), "r2": json.loads(str(d.pop("r2"))), "wide": json.loads(str(d.pop("wide"))), "codes": d}


def block(x):
    return x / np.sqrt((x.std(0) ** 2).mean())


def gentle(s, x, folds, own_scale=3):
    """The paper's gentler adjustment on part U's folds and features: the outcome's ridge penalty, a tenth of it, for treatment and outcome; the slope of what is left, minus the true effect."""
    from sklearn.linear_model import Ridge, RidgeCV

    from est418 import PENALTIES
    from eval.causal.effect_estimation import _fold_features

    a, y = s["a"].astype(float), s["y"]
    ra, ry = np.empty(len(a)), np.empty(len(a))
    for f, (tr, te) in enumerate(folds):
        u, v = _fold_features(x, tr, te, own_scale, "rbf", f)
        c = RidgeCV(alphas=PENALTIES).fit(u, y[tr]).alpha_ / 10
        p = Ridge(alpha=c).fit(u, np.c_[a[tr], y[tr]]).predict(v)
        ra[te], ry[te] = a[te] - p[:, 0], y[te] - p[:, 1]
    return float(ra @ ry / (ra @ ra) - 1)


def one(d, name, scan, t):
    """Estimate minus the true effect: usual with the spot a cause, without; gentler with, without; usual, cut to 64, 128 and 256 main directions, with."""
    os.sched_setaffinity(0, range(os.cpu_count()))
    import cost303 as B
    from est418 import chosen
    from threadpoolctl import threadpool_limits

    z, j = d["z"], d["names"].index("spot")
    folds, both = B.folds_for(len(z)), B.studies(z, FIRST + t, j)
    if name == "nothing":
        raw = lambda s: float(s["y"][s["a"] == 1].mean() - s["y"][s["a"] == 0].mean() - 1)
        return [B.fit(both[k], None, folds, 3)[0] for k in ("on", "off")] + [raw(both[k]) for k in ("on", "off")] + [np.nan] * 3
    true = name in ALONE
    x = z if name == "true eight" else np.delete(z, j, 1) if true else d["codes"][f"{name}|{scan}"].astype(float)
    wide, got = 3 + (x.shape[1] if true else 0), []
    with threadpool_limits(limits=1):
        for way in (chosen, gentle):
            for k in ("on", "off"):
                got.append(way(both[k], np.c_[both[k]["w"], x if true else block(x)], folds, wide))
        for c in CUTS:
            got.append(np.nan if true or c >= x.shape[1] else chosen(both["on"], np.c_[both["on"]["w"], block(x[:, :c])], folds, 3))
    return got


def rows_of(codes):
    return [(n, "-") for n in ALONE] + [tuple(k.split("|")) for k in codes]


def run(file, out, shard, of, jobs):
    from joblib import Parallel, delayed

    out, d = Path(out), load(file)
    out.mkdir(parents=True, exist_ok=True)
    for i, (n, v) in enumerate(rows_of(d["codes"])):
        f = out / f"{n}_{v}.npy".replace(" ", "_")
        if i % int(of) != int(shard) or f.exists():
            continue
        few = d | {"codes": {k: x for k, x in d["codes"].items() if k == f"{n}|{v}"}}
        got = np.array(Parallel(n_jobs=int(jobs))(delayed(one)(few, n, v, t) for t in range(STUDIES)))
        if got.shape != (STUDIES, 7) or not np.isfinite(got[:, :4]).all():
            raise SystemExit("A CHECK FAILS: an estimate is not finite")
        np.save(out / f".{f.name}", got), os.replace(out / f".{f.name}", f)
        print(n, v, got.mean(0).round(4).tolist(), flush=True)
    print("SHARD DONE", flush=True)


def graph(file, out, jobs):
    """Part U's graphs, on the newly drawn people."""
    from joblib import Parallel, delayed

    import study_U

    d = load(file)
    todo = [(*key.split("|"), k, block(x.astype(float)), d["z"], d["adj"], d["names"]) for key, x in d["codes"].items() for k in range(10)]
    todo += [("true factors", "-", k, d["z"], d["z"], d["adj"], d["names"]) for k in range(10)]
    got = Parallel(n_jobs=int(jobs))(delayed(study_U.network)(j) for j in todo)
    Path(out).write_text(json.dumps(got))
    print("GRAPHS DONE", len(got), flush=True)


if __name__ == "__main__":
    import study_U2   # workers load these functions by name

    getattr(study_U2, sys.argv[1])(*sys.argv[2:])
