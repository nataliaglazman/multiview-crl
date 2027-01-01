"""Stage 418, new splits, question 2 (rules: RULES_N3.md): attempt L's winning network, trained again on each new split, read in that split's held-out people. Uses RULES_N2.md's finished folder. Processor only.
  python split3.py sets|reads|bias|result O --adni A --first FOLDER_OF_RULES_N2 [--jobs J]"""
import argparse
import json
from pathlib import Path

import numpy as np

import split418 as M

H, SPLITS = Path(__file__).resolve().parent, M.SPLITS
FILE = "adni_n4_96_codebatch_predict0_aimlocal418_small256w0_new418{}_c512_20k_j1p5_aeenc_scanonly_s{}_step20000.npz"
NEW = {"q": ["q"], "q+t128N": ["q", "t128N"]}
OLD = ("c", "t512N", "t128N", "c+t128N")
SAY = {"q": "L2", "c": "usual", "t512N": "512 local detail alone", "t128N": "128 local detail alone", "c+t128N": "usual + 128 local detail", "q+t128N": "L2 + 128 local detail"}


def sets(a):
    import levels_real418 as J
    import read384 as Q

    if not (a.first / "logs/result.done").exists():
        raise SystemExit("the job of RULES_N2.md has not ended well")
    for s in SPLITS:
        O = a.o / s
        for folder in ("local", "reads", "bias"):
            (O / folder).mkdir(parents=True, exist_ok=True)
            for f in (a.first / s / folder).iterdir():
                if f.is_file() and f.name != "new_codes.npz" and not (O / folder / f.name).exists():
                    (O / folder / f.name).symlink_to(f.resolve())
        p, ids = Q.people_of(O, "all"), np.load(a.first / s / "ids.npy").astype(str)
        code, who = Q.code_file(a.o / f"exports/{FILE.format(s, M.RUNS[s])}")
        if not np.array_equal(np.concatenate(who), ids) or code.shape != (2, len(ids), 512) or not np.isfinite(code).all():
            raise SystemExit("a code of other people, of another size, or not finite")
        J.save(O, "q", list(code), p)
        np.savez(O / "local/new_codes.npz", q=code[:, p.rows[p.held]])   # one row a person: stays on the cluster
    print("SETS", flush=True)


def one(O, name, how, what):
    M.SETS.update(NEW)
    if what == "bias":
        M.bias_one(O, name)
    else:
        M.read_one(O, name, how, what)


def reads(a):
    from joblib import Parallel, delayed

    todo = [(a.o / s, n, h, w) for s in SPLITS for h in ("T1", "FLAIR", "side") for w, names in (("read", NEW), ("lesion", NEW), ("alone", ("q",))) for n in names]
    Parallel(n_jobs=a.jobs)(delayed(one)(*t) for t in todo)
    print("READS", len(todo), flush=True)


def bias(a):
    from joblib import Parallel, delayed

    Parallel(n_jobs=a.jobs)(delayed(one)(a.o / s, n, "side", "bias") for s in SPLITS for n in NEW)
    print("BIAS", flush=True)


def verdict(more, less):
    """more, less: {"a", "b", "pooled"}: [middle, low, high]."""
    if more["pooled"][0] < .03 or less["pooled"][0] <= 0:
        return "NOT CONFIRMED"
    return "CONFIRMED ON NEW PEOPLE" if min(x["pooled"][1] for x in (more, less)) > 0 and min(x[s][0] for x in (more, less) for s in SPLITS) > 0 else "CAN'T TELL"


def result(a):
    import all371 as X
    import aside418 as S
    import local418 as D
    import read406 as V
    import real_k418 as R

    main, kinds, names = X.weights(X.COUNTS), R.tissue(), [*NEW, *OLD]
    lesion, zero, ten = (np.array(X.NAMES) == D.LESION).astype(float), np.zeros(253), np.zeros(10)
    faint = np.isin(X.NAMES, json.loads((H / "groups419.json").read_text())["groups"]["faint"])
    columns = {"whole": np.r_[main, zero, ten], "own": np.r_[zero, main, ten], "own, faint third": np.r_[zero, faint / faint.sum(), ten], "lesion load, T1": np.r_[lesion, zero, ten], **{f"whole, {k}": np.r_[v, zero, ten] for k, v in kinds.items()}, **{f"own, {k}": np.r_[zero, v, ten] for k, v in kinds.items()}}
    seen, left, price = {}, {}, {}
    for s in SPLITS:
        O = a.o / s
        for n in names:
            for h in D.HOWS:
                r = 1 - np.load(O / f"reads/{n}_{h}.npy")
                seen |= {(s, n, h, c): r @ w for c, w in columns.items()} | {(s, n, h, "lesion volume, FLAIR"): 1 - np.load(O / f"reads/wmh_{n}_{h}.npy")[:, 0]}
                if n in ("q", *M.ALONE):
                    seen[s, n, h, "whole, reader fitted on new people only"] = (1 - np.load(O / f"reads/alone_{n}_{h}.npy")) @ main
            with np.load(O / f"bias/{n}_0_side.npz") as d:
                left |= {(s, n, k): d[k] @ main for k in ("usual", "bias")}
                price[s, n] = d["price"]
    first = json.loads((a.first / "result.json").read_text())["sets"]
    far = max(*(abs(float(seen[s, n, "side", "whole"][0]) - first[n][s]["whole, side"]) for s in SPLITS for n in OLD), *(float(np.abs(price[s, n] - price[s, "c"]).max()) for s in SPLITS for n in names))
    if not far <= 1e-9 or not all(np.isfinite(x).all() for x in (*seen.values(), *left.values())):
        raise SystemExit(f"A CHECK FAILS: the first job's readings or studies come out {far:.1e} away, or something is not finite")
    both = lambda f: {**{s: V.ends(f(s)) for s in SPLITS}, "pooled": V.ends(np.mean([f(s) for s in SPLITS], 0))}
    out = {"check": far, "compared": {}, "sets": {}}
    for x, y in (("q", "c"), ("q", "c+t128N"), ("q", "t512N"), ("q+t128N", "q"), ("q+t128N", "c+t128N")):
        cols = [c for c in (*columns, "lesion volume, FLAIR", "whole, reader fitted on new people only") if ("a", x, "side", c) in seen and ("a", y, "side", c) in seen]
        out["compared"][f"{SAY[x]} against {SAY[y]}"] = {"less bias by": both(lambda s: left[s, y, "usual"] - left[s, x, "usual"]), "gentler": both(lambda s: left[s, y, "bias"] - left[s, x, "bias"]), **{c: both(lambda s, c=c: seen[s, x, "side", c] - seen[s, y, "side", c]) for c in cols}}
    v = out["compared"]["L2 against usual"]
    word, worth = verdict(v["whole"], v["less bias by"]), v["less bias by"]["pooled"][0] >= .02 and v["less bias by"]["pooled"][1] > 0
    out["question 2"] = {"word": word, "bias gain worth having": bool(worth), "R2": v["whole"], "less bias by": v["less bias by"]}
    f3 = lambda w: f"{w[0]:+.3f} [{w[1]:+.3f}, {w[2]:+.3f}]"
    each = lambda w: f"{f3(w['pooled'])} (a {f3(w['a'])}, b {f3(w['b'])})"
    lines = [f"QUESTION 2, L2 against the usual network, two new splits: {word}; R2 {each(v['whole'])} (line .03); less bias by {each(v['less bias by'])}, {'worth having' if worth else 'not worth having by the line of .02'}", "", "above 0: the first is better"]
    lines += [f"{k}: " + "; ".join(f"{c} {each(w)}" for c, w in x.items()) for k, x in out["compared"].items()]
    lines += ["", "set, split | bias usual | gentler | halved of 245 | whole | own | own, faint third | lesion load T1 (R2, T1, FLAIR, both)"]
    for n in names:
        for s in SPLITS:
            x = out["sets"].setdefault(n, {})[s] = {**{f"bias, {k}": float(left[s, n, k][0]) for k in ("usual", "bias")}, "halved": S.halved(a.o / s, a.adni, [a.o / s / f"bias/{n}_0_side.npz"])[0], **{f"{c}, {h}": float(seen[s, n, h, c][0]) for c in (*columns, "lesion volume, FLAIR", "whole, reader fitted on new people only") for h in D.HOWS if (s, n, h, c) in seen}}
            lines.append(f"{SAY[n]}, {s} | {x['bias, usual']:.3f} | {x['bias, bias']:.3f} | {x['halved']} | " + " | ".join(", ".join(f"{x[f'{c}, {h}']:.3f}" for h in D.HOWS) for c in list(columns)[:4]))
    (a.o / "result.json").write_text(json.dumps(out, indent=1))
    (a.o / "result.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nRESULT DONE", flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("sets", "reads", "bias", "result"))
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--first", type=Path, required=True)
    q.add_argument("--jobs", type=int, default=8)
    a = q.parse_args()
    import look418
    import split3  # so that workers load these functions by name

    look418.free()
    getattr(split3, a.what)(a)
