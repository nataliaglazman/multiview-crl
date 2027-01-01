"""Stage 438's rehearsal of the reading job on made-up people, in a copy of stage 384's rehearsal checkout (world384r.py's 430 people: 250 trained, 220 of them measured; 80 measured new). Two new splits are drawn
from the measured trained people as stage 418's split418.py did (another 80 each). The right words are known in each world:
   lead   T holds signals that AE lacks, on both splits      LEAD CONFIRMED
   small  T holds a little more                               a clear lead under .03: CONFIRMED IN PART
   none   T holds what AE holds                               NOT CONFIRMED
Stage 418's saved numbers for S are made with stage 418's own functions (levels_real418.py: its products, its reader, its bias), not with read438.py, so gate G5 is tried against another program's output.
   python world438r.py make ADNI WORLD FUNCTION      in that checkout, with the job's PYTHONPATH (FUNCTION: levels_real418.py)
   python world438r.py driver SCRIPT ARGS            read438.py for the made-up numbers of people"""
import ast
import json
import sys
from pathlib import Path

import numpy as np
import world384r as Z

Z.F.K = 100  # world384r.py makes 20 studies a measure to save time, but only in the process that imports it: the workers of the job keep the real 100, so the saved numbers need 100 too


def functions(path):
    """product, save, read_one and bias_one of stage 418's file, from its text."""
    import os
    from types import SimpleNamespace

    import read384 as Q

    text = Path(path).read_text()
    nodes = [x for x in ast.parse(text).body if isinstance(x, ast.FunctionDef) and x.name in ("product", "save", "read_one", "bias_one")]
    space = {"Q": Q, "np": np, "os": os, "SETS": {"c": ["c"]}, "L": SimpleNamespace(say=lambda *a: None)}
    exec(compile(ast.Module(nodes, []), str(path), "exec"), space)
    return space


def make(adni, world, function):
    import all371 as X
    import read384 as Q
    import score305 as S

    adni, r = Path(adni), np.random.default_rng(438)
    o, n, runs = adni / "stage438", 250, {"T": 20000, "AE": 40000}
    with np.load(adni / "stage384/local/people.npz") as d:
        old = {k: d[k] for k in d.files}
    measured, first = old["rows"][~old["held"].astype(bool)], old["rows"][old["held"].astype(bool)]
    faint = np.isin(X.NAMES, json.loads((Path(__file__).resolve().parent.parent / "stage424_faint/groups419.json").read_text())["groups"]["faint"])
    own = Z.Z @ r.standard_normal((Z.D, 253)) / Z.D**0.5
    own[:, faint] = Z.E @ r.standard_normal((6, int(faint.sum()))) / 6**0.5
    own += 0.5 * r.standard_normal(own.shape)
    (adni / "stage418d/local").mkdir(parents=True, exist_ok=True)
    np.savez(adni / "stage418d/local/own.npz", own=own[Z.ROWS], size=r.standard_normal((len(Z.ROWS), 10)), structures=np.array([f"s{i}" for i in range(10)]))
    drawn, others, saved = r.permutation(measured)[:160].reshape(2, 80), np.setdiff1d(np.arange(n, Z.N), first), {}
    less = Z.Z[:, :18]
    holds = {"S": Z.Z[:, :20], "F": np.hstack([Z.Z, 0.35 * Z.E]), "AE": less, "T": {"lead": np.hstack([Z.Z, 0.5 * Z.E]), "small": np.hstack([less, 0.65 * Z.Z[:, 18:19]]), "none": less}[world]}
    for d in ("curves", "exports"):
        (o / d).mkdir(parents=True, exist_ok=True)
    for i, s in enumerate("ab"):
        new = np.sort(drawn[i])
        order = np.concatenate([np.setdiff1d(np.arange(n), new), first, others, new])
        cut = np.cumsum([0, n, len(others), len(new)])
        assert len(order) == Z.N and len(set(order)) == Z.N
        at = np.empty(Z.N, int)
        at[order] = np.arange(Z.N)
        rows, f = at[old["rows"]], adni / f"stage418n2/{s}"
        for d in ("local", "bank_n4_96", "reads", "bias"):
            (f / d).mkdir(parents=True, exist_ok=True)
        np.savez(f / "local/people.npz", **{**old, "rows": rows, "held": rows >= n + len(others), "seed": int(old["seed"]) + i})
        np.save(f / "ids.npy", Z.IDS[order])
        part = {k: slice(a, b) for k, a, b in zip(("train", "val", "test"), cut, cut[1:])}

        def code(m, seed, path):
            q = np.random.default_rng([438, i, seed, sum(map(ord, m))])  # each code its own noise, the same in every world
            x = np.stack([holds[m] @ q.standard_normal((holds[m].shape[1], 512)) / holds[m].shape[1] ** 0.5 + 1.5 * q.standard_normal((Z.N, 512)) for _ in range(2)])[:, order].astype(np.float32)
            path.parent.mkdir(parents=True, exist_ok=True)
            S.save(path.parent, path.stem, {k: x[:, b] for k, b in part.items()}, {k: Z.IDS[order][b] for k, b in part.items()}, {"step": runs.get(m, 20000), "made": "up"})
            return x

        import read438 as R

        for m, last in runs.items():
            for seed in R.SEEDS:
                x, f8, q = code(m, seed, o / f"exports/{m}_{s}_s{seed}.npz"), o / f"inner/{m}_{s}_s{seed}", np.random.default_rng([8, i, seed, len(m)])
                f8.mkdir(parents=True)  # the inner layer: 2,100 columns that hold everything, for both models
                np.savez(f8 / f"n{seed}.npz", p8=np.stack([Z.Z @ q.standard_normal((Z.Z.shape[1], 2100)) / Z.Z.shape[1] ** 0.5 + 1.5 * q.standard_normal((Z.N, 2100)) for _ in range(2)])[:, order].astype(np.float32), code=x)
                np.save(f8 / "ids.npy", Z.IDS[order])
                (o / f"INNER_{m}_{s}_s{seed}").write_text("done\n")
                point = lambda k: {"step": k, "loss on new people": 1.0, "new people matched": 0.5, "training people matched": 1.0, "directions in use": 50.0}
                (o / f"curves/{m}_{s}_s{seed}.json").write_text(json.dumps({"model": m, "split": s, "seed": seed, "training": {"first": 1.0, "last": 0.1}, "curve": [point(k) for k in range(0, last + 1, 2000)]}))
                (o / f"DONE_{m}_{s}_s{seed}").write_text("made up\n")
        both = {m: code(m, R.FIRST[s], adni / R.BESIDE[m].format(s=s, i=R.FIRST[s])) for m in R.BESIDE}
        if world == "lead":  # the saved numbers, once
            link = f / "local/own.npz"
            link.symlink_to((adni / "stage418d/local/own.npz").resolve())
            g, p = functions(function), Q.people_of(f, "all")
            g["save"](f, "c", list(both["S"]), p)
            main, zero, ten, saved[s] = X.weights(X.COUNTS), np.zeros(253), np.zeros(10), {}
            for h in Q.HOWS:
                g["read_one"](f, "c", h)
                x = 1 - np.load(f / f"reads/c_{h}.npy")[0]
                saved[s] |= {f"whole, {h}": float(x @ np.r_[main, zero, ten]), f"own, {h}": float(x @ np.r_[zero, main, ten]), f"own, faint third, {h}": float(x @ np.r_[zero, faint / faint.sum(), ten])}
            g["bias_one"](f, "c")
            with np.load(f / "bias/c_0_side.npz") as d:
                saved[s] |= {f"bias, {k}": float(d[k][0] @ main) for k in ("usual", "bias")}
    if saved:
        (adni / "stage418n2/result.json").write_text(json.dumps({"sets": {"c": saved}}))
        print("stage 418's functions, S:", {s: {k: round(v[k], 3) for k in ("whole, side", "bias, usual")} for s, v in saved.items()})
    print("made", world)


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make(*sys.argv[2:5])
    else:
        import read438 as R

        R.PEOPLE, R.NEW, sys.argv = 300, 80, sys.argv[2:]
        if sys.argv[0].endswith("inner438.py"):
            import inner438

            raise SystemExit(inner438.main())
        raise SystemExit(R.main())
