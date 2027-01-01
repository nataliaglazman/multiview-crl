"""Rules: RULES_TAB.md.   python table418.py sets|reads|bias|result O --adni A [--jobs J]"""
import argparse
import json
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent
FROM = {"old": "stage418u", "a": "stage418n3/a", "b": "stage418n3/b"}
RUNS = {"old": (42, 1, 2), "a": (42,), "b": (1,)}
F = "adni_n4_96_codebatch_predict0_{}c512_20k_j1p5_aeenc_scanonly_s{}_step20000.npz"
L2 = "aimlocal418_small256w0_"
SAY = {"usual": "c", "L2": "q", "512 local detail, no network": "t512N", "L2 + 512 local detail": "q+t512N", "256 local detail (what L2 must say), no network": "t256N", "attempt 24": "i", "attempt 25": "s"}
KIND = ("usual", "L2", "512 local detail, no network")


def names(split, arm):
    """The arm's sets in this split's folder, one a run."""
    x = SAY[arm]
    if split != "old":
        return [x] if x not in "is" else []
    return [x] if x[0] == "t" else [f"{x}42"] if x in "is" else ["+".join([f"{x[0]}{s}", *x.split("+")[1:]]) for s in RUNS["old"]]


def every(O, split):
    here = [n for arm in SAY for n in names(split, arm)]
    return {n: n.split("+") for n in here if all((O / split / f"local/gram_{b}.npz").exists() for b in n.split("+"))}


def code_of(A, split, run, kind):
    tag = {"c": "", "q": L2, "i": L2 + "itsmove_", "s": L2 + "shared_"}[kind]
    if split == "old":
        return A / ("stage333" if kind == "c" else "stage418p") / "exports" / F.format(tag, run)
    return A / ("stage418n2" if kind == "c" else "stage418n3") / "exports" / F.format(f"{tag}new418{split}_", run)


def sets(a):
    import adni_audit as AU
    import layers409 as L
    import levels_real418 as J
    import local418 as D
    import look418 as K
    import read384 as Q
    from joblib import Parallel, delayed

    O, A, jobs = a.o, a.adni, {}
    info, _ = AU.subjects(A / "bank_n4_64/manifest.csv", A / "stage105/anchors.csv")
    for s, src in FROM.items():
        for f in ("local", "reads", "bias"):
            (O / s / f).mkdir(parents=True, exist_ok=True)
            for x in (A / src / f).iterdir():
                if x.is_file() and not x.name.startswith(("new_", ".")) and not (O / s / f / x.name).exists():
                    (O / s / f / x.name).symlink_to(x.resolve())
        bank = A if s == "old" else A / f"stage418n2/{s}"
        ids = np.load(A / "stage384/ids.npy" if s == "old" else bank / "ids.npy").astype(str)
        K.N_FIT, x, p = L.N, J.scans(bank, "bank_n4_96"), Q.people_of(O / s, "all")
        shape, vox = x[0].shape[1:], K.flat(x)
        del x
        local = [D.numbers(D.seven(at, y, shape, own=False)) for at, y in vox]
        del vox
        whole = L.turned(local)
        with np.load(O / s / "local/gram_t512N.npz") as d:
            far = max(float(np.abs(J.product(y[p.rows], p.folds, False)[0] - d[f"all_{v}"]).max() / np.abs(d[f"all_{v}"]).max()) for v, y in enumerate(whole))
        print(f"CHECK {s}: 512 numbers made again, largest gap {far:.1e}", flush=True)
        if not far <= 1e-6:
            raise SystemExit("A CHECK FAILS: the 512 numbers")
        if (O / s / "local/gram_t256N.npz").is_symlink():
            (O / s / "local/gram_t256N.npz").unlink()
        J.save(O / s, "t256N", L.turned([y[:, :256] for y in local]), p)
        new, lab = ids[L.N:], np.full(len(ids) - L.N, -1)
        there = np.array([i in info for i in new])
        y, _ = AU.label_codes(info, new[there])["t1_protocol"]
        lab[there] = y
        t1 = {"t512N": local[0][L.N:], "t256N": local[0][L.N:, :256]}
        for kind in "cqis" if s == "old" else "cq":
            for run in RUNS[s]:
                f = code_of(A, s, run, kind)
                if f.exists():
                    code, who = Q.code_file(f)
                    if not np.array_equal(np.concatenate(who), ids):
                        raise SystemExit("a code of other people")
                    t1[f"{kind}{run}" if s == "old" else kind] = code[0][L.N:].astype(float)
        t1 |= {f"{n}+t512N": np.hstack([y, t1["t512N"]]) for n, y in list(t1.items()) if n[0] == "q"}
        jobs |= {(s, n): (y, lab) for n, y in t1.items()}
    got = Parallel(n_jobs=a.jobs)(delayed(D.tell)(*x) for x in jobs.values())
    (O / "protocol.json").write_text(json.dumps({s: {n: g for (q, n), g in zip(jobs, got) if q == s} | {"people": int((jobs[s, "t512N"][1] >= 0).sum()), "classes": int(len(set(jobs[s, "t512N"][1])) - (-1 in jobs[s, "t512N"][1]))} for s in FROM}, indent=1))
    print("SETS", len(jobs), flush=True)


def one(O, name, blocks, what):
    import local418 as D

    D.SETS[name] = blocks
    D.bias_one(O, name) if what == "bias" else D.read_one(O, name, what)


def reads(a):
    from joblib import Parallel, delayed

    todo = [(a.o / s, n, b, "side") for s in FROM for n, b in every(a.o, s).items()]
    Parallel(n_jobs=a.jobs)(delayed(one)(*t) for t in todo)
    print("READS", len(todo), flush=True)


def bias(a):
    from joblib import Parallel, delayed

    todo = [(a.o / s, n, b, "bias") for s in FROM for n, b in every(a.o, s).items()]
    Parallel(n_jobs=a.jobs)(delayed(one)(*t) for t in todo)
    print("BIAS", len(todo), flush=True)


def result(a):
    import all371 as X
    import aside418 as S
    import levels_real418 as J
    import local418 as D
    import read406 as V
    import real_k418 as R

    O, main, kinds, told = a.o, X.weights(X.COUNTS), R.tissue(), json.loads((a.o / "protocol.json").read_text())
    lesion, zero, ten = (np.array(X.NAMES) == D.LESION).astype(float), np.zeros(253), np.zeros(10)
    faint = np.isin(X.NAMES, json.loads((H / "groups419.json").read_text())["groups"]["faint"])
    columns = {"whole": np.r_[main, zero, ten], "own, faint third": np.r_[zero, faint / faint.sum(), ten], "lesion load": np.r_[lesion, zero, ten]}
    out, left, price = {}, {}, {}
    for s in FROM:
        have = every(O, s)
        for arm in SAY:
            runs = [n for n in names(s, arm) if n in have]
            if not runs:
                continue
            read, raw = [1 - np.load(O / s / f"reads/{n}_side.npy") for n in runs], [dict(np.load(O / s / f"bias/{n}_0_side.npz")) for n in runs]
            for d in raw:
                if float(np.abs(d["price"] - price.setdefault(s, d["price"])).max()) > 1e-9 or not all(np.isfinite(x).all() for x in d.values()):
                    raise SystemExit("A CHECK FAILS: other studies, or not finite")
            left |= {(s, arm, k): J.drawn(np.stack([d["usual"] @ w for d in raw])) for k, w in {"all": main, "lesion load": lesion, **kinds}.items()}
            t1 = [told[s][n] for n in runs]
            out[f"{arm} | {s}"] = {"runs": len(runs), **{c: float(np.mean([r[0] @ w for r in read])) for c, w in columns.items()}, "bias, usual": float(np.mean([d["usual"][0] @ main for d in raw])), "bias, gentler": float(np.mean([d["bias"][0] @ main for d in raw])),
                                    "halved of 245": S.halved(O / s, a.adni, [O / s / f"bias/{n}_0_side.npz" for n in runs])[0], "T1 protocol told": float(np.mean(t1))}
    cols = list(next(iter(out.values())))
    lines = ["code | split | " + " | ".join(cols)] + [f"{k} | " + " | ".join(str(v) if isinstance(v, int) else f"{v:.3f}" for v in x.values()) for k, x in out.items()]
    lines += [f"T1 protocol: " + "; ".join(f"{s} {told[s]['people']} people, {told[s]['classes']} classes" for s in FROM), "", "bias left by kind of measure, usual adjustment | " + " | ".join(f"{k}, {s}" for s in FROM for k in KIND)]
    f3 = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
    by = {}
    for k in ("all", "lesion load", *kinds):
        gain = {arm: V.ends(np.mean([left[s, "usual", k] - left[s, arm, k] for s in "ab"], 0)) for arm in KIND[1:]}
        by[k] = {"left": {f"{arm}, {s}": float(left[s, arm, k][0]) for s in FROM for arm in KIND}, "less than usual, mean of a and b": gain}
        lines.append(f"{k} | " + " | ".join(f"{v:.3f}" for v in by[k]["left"].values()) + " | new splits, less than usual: " + "; ".join(f"{arm} {f3(v)}" for arm, v in gain.items()))
    (O / "result.json").write_text(json.dumps({"table": out, "by kind": by}, indent=1))
    (O / "result.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nRESULT DONE", flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("sets", "reads", "bias", "result"))
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--jobs", type=int, default=8)
    a = q.parse_args()
    import look418
    import table418   # so that workers load these functions by name

    look418.free()
    getattr(table418, a.what)(a)
