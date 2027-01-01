"""Stage 453 (rules: RULES.md): saved codes joined, and how much of a parcel's code the other parcels tell. Stage 384's reader (read384.py). Nothing is trained; group results only leave the cluster.

  python read453.py prepare O ADNI --jobs J   gates 1 and 4, products between people
  python read453.py arms O --jobs J
  python read453.py parcels O ADNI --jobs J   part C
  python read453.py result O ADNI             gates 2 and 3, result.json, rule.txt; exit 1 if a gate fails
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np

import read384 as Q

SEEDS, G4, G16 = (42, 1, 2), ("g03", "g05", "g09", "g10"), tuple(f"g{i:02d}" for i in range(16))
WHERE = {
    **{f"P{s}": (f"stage426/joined/{n}.npz", 128) for s, n in zip(SEEDS, ("P20", "P20b", "P20c"))},
    **{k: (f"stage426/joined/{k}20.npz", 128) for k in "ST"},
    **{f"n{s}": (f"stage421/exports/adni_n4_192_codebatch_predict0_small256w4_c512_20k_j3_aeenc5_scanonly_s{s}_step20000.npz", 512) for s in SEEDS},
    **{f"d{s}": (f"stage276/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly_s{s}_step20k.npz", 512) for s in SEEDS},
    **{f"{g}s{s}": (f"stage330/exports/adni_n4_192_F16_{g}_codebatch_predict0_c32_20k_j3_aeenc_scanonly_s{s}_step20000.npz", 32) for s in SEEDS for g in G16},
}
FIRST = f"{G16[0]}s42"  # its people, in its order
Q.CODES = {k: f for k, (f, _) in WHERE.items()}
WHOLE = [k for k in WHERE if k[0] != "g"]
JOINS = {
    **{k: [k] for k in WHOLE}, **{f"R{s}": [f"{g}s{s}" for g in G16] for s in SEEDS},
    "P42+S": ["P42", "S"], "P42+T": ["P42", "T"], "P42+P1": ["P42", "P1"], "P42+P2": ["P42", "P2"], "P1+P2": ["P1", "P2"],
    **{f"P{s}+{k}": [f"P{s}", k] for s in (1, 2) for k in "ST"},
    **{f"R{s}+{k}{s}": [*(f"{g}s{s}" for g in G16), f"{k}{s}"] for s in SEEDS for k in "nd"},
}
Q.ARMS = {k: [v] for k, v in JOINS.items()}
OLD = {"P42": "P20", "P1": "P20b", "P2": "P20c", "S": "S20", "T": "T20"}
LINE, KEEP, NEAR, DRAWS, OTHERS = .015, 1e-4, 1e-3, 1000, 31
PENALTIES = 10.0 ** np.arange(-2, 6.01, .5)
FITS = {"outside": "fit 1, everybody outside the 272", "unseen": "fit 2, only people the networks never saw"}


def code(adni, k, ids):
    x, who = Q.code_file(Path(adni) / WHERE[k][0], ids)
    if x.shape[2] != WHERE[k][1] or not np.isfinite(x).all():
        raise SystemExit(f"GATE 1 FAILS, {k}: {x.shape[2]} numbers, or one is not finite")
    return x, who


def held_rows(o):
    """Places among all 1,552 of the people who are scored, and the number of training people."""
    with np.load(o / "local/people.npz") as d:
        rows, n_train = d["rows"][d["held"]], int(d["n_train"])
    if rows.min() < n_train:
        raise SystemExit("GATE 4 FAILS: a scored person trained the networks")
    return rows, n_train


def one_gram(o, adni, k):
    import read453  # noqa: F401  a worker gets this stage's codes

    Q.gram(o, adni, k)


def prepare(o, adni, jobs):
    from joblib import Parallel, delayed

    (o / "local").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(adni / "stage384/local/people.npz", o / "local/people.npz")
    held, _ = held_rows(o)
    _, ids = code(adni, FIRST, None)
    for k in WHERE:
        code(adni, k, ids)
    Parallel(n_jobs=jobs)(delayed(one_gram)(o, adni, k) for k in WHERE)
    print(f"PREPARED {len(WHERE)} codes, {sum(len(i) for i in ids)} people, {len(held)} scored; gates 1 and 4 pass", flush=True)


def one_arm(o, k, how):
    import read453

    read453.Q.arm_part(o, "all", k, 0, how)


def arms(o, jobs):
    from joblib import Parallel, delayed

    (o / "parts").mkdir(exist_ok=True)
    todo = [(k, h) for k in JOINS for h in Q.HOWS]
    Parallel(n_jobs=jobs)(delayed(one_arm)(o, *t) for t in todo)
    print("ARMS", len(todo), flush=True)


# --- part C ----------------------------------------------------------------------------------------------------------


def scaled(x, on):
    return (x - x[on].mean(0)) / (x[on].std(0) + 1e-12)


def ridge(x, y, fit, out):
    """y's prediction for `out`, learned on `fit`: one penalty per column of y by five-fold cross-validation inside `fit`, everything scaled on the people a fit uses. In y's units."""

    def solve(a, b):
        """Predictions for b at every penalty, (penalties, b, columns)."""
        mx, sx, my = x[a].mean(0), x[a].std(0) + 1e-12, y[a].mean(0)
        za, zb = (x[a] - mx) / sx, (x[b] - mx) / sx
        lam, v = np.linalg.eigh(za.T @ za)
        right, left = v.T @ (za.T @ (y[a] - my)), zb @ v
        return np.stack([left @ (right / (np.maximum(lam, 0) + p)[:, None]) for p in PENALTIES]) + my

    error = np.zeros((len(PENALTIES), y.shape[1]))
    for part in np.array_split(np.random.default_rng(453).permutation(len(fit)), 5):
        b, a = fit[part], np.delete(fit, part)
        error += ((solve(a, b) - y[b]) ** 2).sum(1)
    return solve(fit, out)[error.argmin(0), :, np.arange(y.shape[1])].T


def nearest(pair):
    """(people, 32): each person, then the 31 nearest others, over both scans' numbers."""
    z = np.concatenate([scaled(v, slice(None)) for v in pair], 1)
    far = ((z[:, None] - z[None]) ** 2).sum(2)
    np.fill_diagonal(far, -1)
    return np.argsort(far, 1, kind="stable")[:, : OTHERS + 1]


def found(ask, answer, lists):
    """1 where, among a person's 32, the person's own answer is the most alike by cosine."""
    a, b = (scaled(v, slice(None)) for v in (ask, answer))
    a, b = (v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-12) for v in (a, b))
    s = np.einsum("pc,pkc->pk", a, b[lists])
    return (s[:, 0] > s[:, 1:].max(1)).astype(float)


def one_parcel(o, adni, seed, at):
    """Per scored person: hits (what, direction), and the pieces of the share told, (fit, scan)."""
    held, n_train = held_rows(o)
    codes = np.stack([Q.code_file(adni / WHERE[f"{g}s{seed}"][0])[0].astype(np.float64) for g in G16])  # parcels, scans, people, numbers
    n = codes.shape[2]
    mine, rest = codes[at], np.concatenate(np.delete(codes, at, 0), axis=2)
    lists, out = nearest(mine[:, held]), {}
    out["whole"] = np.stack([found(mine[0, held], mine[1, held], lists), found(mine[1, held], mine[0, held], lists)])
    unseen = np.arange(n_train, n)
    for name in FITS:
        said = np.full(mine.shape, np.nan)
        for v in range(2):
            if name == "outside":
                said[v, held] = ridge(rest[v], mine[v], np.setdiff1d(np.arange(n), held), held)
            else:
                for part in np.array_split(np.random.default_rng(454).permutation(len(unseen)), 5):
                    said[v, unseen[part]] = ridge(rest[v], mine[v], np.delete(unseen, part), unseen[part])
        left, true = (mine - said)[:, held], mine[:, held]
        if not np.isfinite(left).all():
            raise SystemExit("part C: a prediction is not finite")
        out[name] = np.stack([found(left[0], left[1], lists), found(left[1], left[0], lists)])
        out[f"{name}, told"] = (1 - (left**2).sum(1) / ((true - true.mean(1, keepdims=True)) ** 2).sum(1)).mean(1)
    np.savez(o / f"parcels/{G16[at]}_s{seed}.npz", **out)


def parcels(o, adni, jobs):
    from joblib import Parallel, delayed

    (o / "parcels").mkdir(exist_ok=True)
    todo = [(s, i) for s in SEEDS for i in range(16)]
    Parallel(n_jobs=jobs)(delayed(one_parcel)(o, adni, *t) for t in todo)
    print("PARCELS", len(todo), flush=True)


def part_c(o):
    get = lambda k: np.stack([np.stack([np.load(o / f"parcels/{g}_s{s}.npz")[k] for g in G16]) for s in SEEDS])  # seeds, parcels, ...
    hits = {k: get(k) for k in ("whole", *FITS)}
    n = hits["whole"].shape[-1]
    draw = np.random.default_rng(455).integers(0, n, (DRAWS, n))

    def ends(x):  # x: a value a person
        return Q.ends(np.r_[x.mean(), x[draw].mean(1)], 95.0)

    out = {"chance": 1 / (OTHERS + 1), "people": n, "found, T1 to FLAIR": {}, "found, FLAIR to T1": {}, "less than the whole code, T1 to FLAIR": {}, "told by the other 15": {}}
    for d, way in enumerate(("T1 to FLAIR", "FLAIR to T1")):
        for k, x in hits.items():
            y = x[:, :, d]
            out[f"found, {way}"][k] = {"mean": ends(y.mean((0, 1))), "per seed": dict(zip(map(str, SEEDS), y.mean((1, 2)).tolist())), "per parcel": dict(zip(G16, y.mean((0, 2)).tolist()))}
    for k in FITS:
        out["less than the whole code, T1 to FLAIR"][k] = ends((hits[k] - hits["whole"])[:, :, 0].mean((0, 1)))
        t = get(f"{k}, told")
        out["told by the other 15"][k] = {"mean": float(t.mean()), "T1": float(t[:, :, 0].mean()), "FLAIR": float(t[:, :, 1].mean()), "per seed": dict(zip(map(str, SEEDS), t.mean((1, 2)).tolist())), "per parcel": dict(zip(G16, t.mean((0, 2)).tolist()))}
    return out


# --- the answer ------------------------------------------------------------------------------------------------------


def word(v, yes, no):
    return yes if v[0] >= LINE and v[1] > 0 else no if v[2] < LINE else "CAN'T TELL"


def result(o, adni):
    g = Q.groups()
    main = next(iter(g))
    line = lambda k, s=Q.BOTH, n=main: Q.reading(o, k, s)[0] @ g[n]
    far = max(float(np.abs(np.load(Q.file_of(o, "all", k, 0, h)) - np.load(Q.file_of(adni / "stage426", "all", v, 0, h))).max()) for k, v in OLD.items() for h in Q.HOWS)
    old = json.loads((adni / "stage421/result.json").read_text())["arms"]
    apart = max(abs(float(line(f"{k}{s}")[0]) - old[f"{was}_side"]["copies"][i]) for k, was in (("n", "n"), ("d", "c")) for i, s in enumerate(SEEDS))
    good = far <= KEEP and apart <= NEAR
    out = {"gates": {"1 and 4": "pass (prepare)", "2, largest distance to stage 426": far, "3, largest distance to stage 421's main numbers": apart, "pass": good}}
    if not good:
        (o / "result.json").write_text(json.dumps(out, indent=1))
        print("RESULT A GATE FAILS", json.dumps(out["gates"]), flush=True)
        return False
    less = {
        "A, main: P42+S less P42 with a second plain copy": (("P42+S",), ("P42+P1", "P42+P2")),
        "A: P42+T less P42 with a second plain copy": (("P42+T",), ("P42+P1", "P42+P2")),
        "A: P1+S and P2+S less P1+P2": (("P1+S", "P2+S"), ("P1+P2",)), "A: P1+T and P2+T less P1+P2": (("P1+T", "P2+T"), ("P1+P2",)),
        "A: P42+S less P42": (("P42+S",), ("P42",)), "A: P42 with a second plain copy less P42": (("P42+P1", "P42+P2"), ("P42",)),
        "B, main: R42+n42 less R42+d42": (("R42+n42",), ("R42+d42",)),
        **{f"B: R{s}+n{s} less R{s}+d{s}": ((f"R{s}+n{s}",), (f"R{s}+d{s}",)) for s in (1, 2)},
        "B: mean of the three seeds": (tuple(f"R{s}+n{s}" for s in SEEDS), tuple(f"R{s}+d{s}" for s in SEEDS)),
        "B: R42+n42 less n42": (("R42+n42",), ("n42",)), "B: R42+n42 less R42": (("R42+n42",), ("R42",)), "B: R42+d42 less R42": (("R42+d42",), ("R42",)),
    }
    mean = lambda ks, s, n: np.mean([line(k, s, n) for k in ks], axis=0)
    out["differences"] = {q: {f"{s}; {n}": Q.ends(mean(a, s, n) - mean(b, s, n), 95.0) for s in (Q.BOTH, "one scan") for n in (g if s == Q.BOTH else (main,))} for q, (a, b) in less.items()}
    key = f"{Q.BOTH}; {main}"
    a, b = (next(v for q, v in out["differences"].items() if q.startswith(f"{x}, main")) for x in "AB")
    out["A"], out["B"] = word(a[key], "WORTH TRAINING", "NOT WORTH TRAINING"), word(b[key], "ADDS", "DOES NOT ADD")
    out["R2"] = {k: {s: Q.ends(line(k, s), 95.0) for s in (Q.BOTH, "one scan")} for k in JOINS}
    out["C"] = part_c(o)
    (o / "result.json").write_text(json.dumps(out, indent=1))
    f = lambda v: f"{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]"
    lines = [f"Gates: 1 and 4 pass; 2, {far:.0e}; 3, {apart:.0e}", f"A: {out['A']}  {f(a[key])}", f"B: {out['B']}  {f(b[key])}", "Differences (line .015)"]
    lines += [f"  {q}; {n}: {f(x)}" for q, v in out["differences"].items() for n, x in v.items() if "main" in q or n.endswith(main)]
    lines += ["R2 alone and joined"] + [f"  {k}: both scans {f(v[Q.BOTH])}; one scan {f(v['one scan'])}" for k, v in out["R2"].items()]
    c = out["C"]
    lines += [f"C ({c['people']} people, chance {c['chance']:.3f}); {', '.join(f'{k} = {v}' for k, v in FITS.items())}"]
    for way in ("found, T1 to FLAIR", "found, FLAIR to T1"):
        for k, v in c[way].items():
            lines += [f"  {way}, {k}: {f(v['mean'])}; seeds " + " ".join(f"{x:.3f}" for x in v["per seed"].values()), "    parcels " + " ".join(f"{p} {x:.3f}" for p, x in v["per parcel"].items())]
    for k in FITS:
        t = c["told by the other 15"][k]
        lines += [f"  leftover less whole, T1 to FLAIR, {k}: {f(c['less than the whole code, T1 to FLAIR'][k])}", f"  told by the other 15, {k}: {t['mean']:.3f} (T1 {t['T1']:.3f}, FLAIR {t['FLAIR']:.3f}); seeds " + " ".join(f"{x:.3f}" for x in t["per seed"].values()), "    parcels " + " ".join(f"{p} {x:.3f}" for p, x in t["per parcel"].items())]
    (o / "rule.txt").write_text("\n".join(lines) + "\n")
    print(f"RESULT the gates pass; A: {out['A']}; B: {out['B']}", flush=True)
    return True


if __name__ == "__main__":
    import read453 as R  # one module, also for the workers

    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("prepare", "arms", "parcels", "result"))
    p.add_argument("o", type=Path)
    p.add_argument("adni", type=Path, nargs="?")
    p.add_argument("--jobs", type=int, default=1)
    a = p.parse_args()
    if a.what == "arms":
        R.arms(a.o, a.jobs)
    elif a.what == "result":
        raise SystemExit(0 if R.result(a.o, a.adni) else 1)
    else:
        getattr(R, a.what)(a.o, a.adni, a.jobs)
