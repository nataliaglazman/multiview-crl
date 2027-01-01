"""Rules: RULES_O.md.   python order418.py sets|read|result O --adni A --blind FOLDER_OF_RULES_B [--jobs J]"""
import argparse
import json
from pathlib import Path

import numpy as np

import blind418 as B

F = "adni_n4_96_codebatch_predict0_{}c512_20k_j1p5_{}_scanonly_s{}_step{:05d}.npz"
MORE = {"L1 42": ("aimlocal418_small256w4_", 20000, "p1_42_20000"), **{f"L2 step {t} 42": (B.L2, t, f"p2_42_{t}") for t in (1250, 2500, 5000)}, "attempt 24 step 7500 42": (B.L2 + "itsmove_", 7500, None), "attempt 25 step 7500 42": (B.L2 + "shared_", 7500, None)}
KEYS = {"usual": "c{}", "L2": "q{}", "autoencoder": "e{}", "small matches": "w{}", "1 mm": "x{}", "attempt 24": "i{}", "attempt 25": "s{}", "no match (L5)": "n{}", "plain patterns (L6)": "g{}", "autoencoder with the task": "r{}"}
PUBLIC = {"S": "SimCLR", "V": "VoCo", "M": "MAE", "D": "S3D"}
READS = ("stage418u", "stage418p", "stage418s2", "stage418fine", "stage418l", "stage418j")
DESIGN = ("L1", "L2", "attempt 24", "attempt 25", "no match (L5)", "autoencoder with the task")
by_design = lambda n: n.startswith(DESIGN)


def sets(a):
    import aside418 as S
    import layers409 as L
    import levels418 as T
    import levels_real418 as J
    import local418 as D
    import one418 as E
    import predict418 as P
    import read384 as Q

    O, A = a.o, a.adni
    for f in ("sets", "reads", "local"):
        (O / f).mkdir(parents=True, exist_ok=True)
    for x, y in ((O / "sets/t.npz", a.blind / "sets/t.npz"), (O / "local/people.npz", A / "stage384/local/people.npz"), (O / "local/own.npz", A / "stage418l/local/own.npz")):
        if not x.exists():
            x.symlink_to(y.resolve())
    ids = [np.load(A / f"bank_n4_96/{s}_ids.npy", allow_pickle=True).astype(str) for s in B.SPLITS]
    info, p = S.info_of(A, np.concatenate(ids)), Q.people_of(O, "all")
    group, n, where = [(info[f"{v}_protocol"], info["site"]) for v in ("t1", "flair")], L.N, {}
    if not np.array_equal(np.concatenate(ids), np.load(A / "stage384/ids.npy").astype(str)):
        raise SystemExit("A CHECK FAILS: other people")

    def keep(name, both, key):
        """The code's numbers of the new people, and where its R2 of the 253 measures is."""
        both = [np.asarray(x, np.float64) for x in both]
        if any(x.shape != (len(p_all), 512) or not np.isfinite(x).all() for x in both):
            raise SystemExit(f"{name}: not 512 finite numbers")
        np.savez(O / f"sets/{name}.npz", **{f"{v}|{B.MAIN}": B.clean(both[v], *group[v])[n:] for v in range(2)})
        old = [f for f in (A / k / f"reads/{key}_side.npy" for k in READS) if key and f.exists()]
        where[name] = str(old[0]) if old else str(O / f"reads/{name.replace(' ', '_')}_side.npy")
        if not old:
            J.save(O, name.replace(" ", "_"), both, p)

    p_all = np.concatenate(ids)
    files = {k: (A / f, None) for k, f in B.CODES.items()} | {k: (A / "stage418p/exports" / F.format(tag, "aeenc", 42, t), key) for k, (tag, t, key) in MORE.items()}
    missing = []
    for name, (file, key) in files.items():
        if not file.exists():
            missing.append(name)
            continue
        code, who = Q.code_file(file)
        if not all(np.array_equal(x, y) for x, y in zip(who, ids)):
            raise SystemExit(f"{name}: other people")
        arm, s = name.rsplit(" ", 1)
        key = key or (f"Rc{B.SEEDS.index(int(s))}" if arm == "16 regions" else KEYS[arm].format(s) if arm in KEYS else None)
        keep(name, code, key)
    for k, name in PUBLIC.items():
        keep(f"public {name}", np.load(A / f"stage384/local/{k}.npy"), "S" if k == "S" else None)
    D.K.N_FIT, x = n, J.scans(A, "bank_n4_96")
    shape, vox = x[0].shape[1:], D.K.flat(x)
    del x
    again = {"asN": L.turned([D.numbers(y) for _, y in vox])}
    lev = [np.concatenate(T.levels(at, y, shape), axis=1) for at, y in vox]
    del vox
    s = [T.scores(y) for y in lev]
    del lev
    again["d2N"] = L.turned([(s[v] @ P.learn(s[v][:n], s[1 - v][:n], n)[0][:, :512]).numpy() for v in (0, 1)])
    s = [E.scaled(y, n) for y in s]
    for start in E.STARTS:
        w = E.train(s, n, start, True)[1]
        again[f"one{start}"] = [(y @ m).numpy().astype(np.float64) for y, m in zip(s, w)]
    far = {}
    for b, both in again.items():
        file = next(f for f in (A / k / f"local/gram_{b}.npz" for k in ("stage418l", "stage418j")) if f.exists())
        with np.load(file) as d:
            far[b] = max(float(np.abs(J.product(y[p.rows], p.folds, False)[0] - d[f"all_{v}"]).max() / np.abs(d[f"all_{v}"]).max()) for v, y in enumerate(both))
    print("CHECK", json.dumps(far), flush=True)
    good = {b: x <= 1e-6 for b, x in far.items()}
    if not (good["asN"] and good["d2N"]):
        raise SystemExit("A CHECK FAILS: the patterns made again")
    for b, name in {"asN": "plain main patterns", "d2N": "D2", **{f"one{k}": f"E1 {k}" for k in E.STARTS}}.items():
        keep(name, again[b], b if good[b] else None)   # E1 is trained in the job: another machine may round differently; its own code is then read
    (O / "names.json").write_text(json.dumps({"where": where, "missing": missing, "check": far}))
    print("SETS", len(where), "missing", missing, flush=True)


def measure(O, name):
    import levels_real418 as J

    b = name.replace(" ", "_")
    J.SETS[b] = [b]
    J.read_one(O, b, "side")


def read(a):
    from joblib import Parallel, delayed

    where = json.loads((a.o / "names.json").read_text())["where"]
    todo = [delayed(B.one)(a.o, n, B.MAIN, w, k) for n in where for w in (0, 1) for k in B.WITH[:2]] + [delayed(measure)(a.o, n) for n, f in where.items() if f.startswith(str(a.o))]
    Parallel(n_jobs=a.jobs)(todo)
    print("READ", len(todo), flush=True)


def arm_of(n):
    head, _, tail = n.rpartition(" ")
    return head if tail in ("42", "1", "2", "3") else n


def result(a):
    import all371 as X
    from scipy.stats import spearmanr

    O, now, w = a.o, json.loads((a.o / "names.json").read_text()), X.weights(X.COUNTS)
    told = lambda n, way, k: float(1 - np.load(O / f"reads/{n}|{B.MAIN}|{way}|{k}.npy")[0].mean())
    rows = {}
    for n, f in now["where"].items():
        alone, both = ([told(n, way, k) for way in (0, 1)] for k in B.WITH[:2])
        rows[n] = {"alone": alone, "adds": [q - p for p, q in zip(alone, both)], "R2": float((1 - np.load(f)[0][:253]) @ w), "local detail by design": by_design(n)}
    order = lambda names, key, table=None: float(spearmanr([np.mean((table or rows)[n][key]) for n in names], [(table or rows)[n]["R2"] for n in names])[0])
    arms = {}
    for n in rows:
        arms.setdefault(arm_of(n), []).append(rows[n])
    one = {k: {"alone": np.mean([x["alone"] for x in v]), "adds": np.mean([x["adds"] for x in v]), "R2": np.mean([x["R2"] for x in v])} for k, v in arms.items()}
    free, free1 = [n for n in rows if not by_design(n)], [k for k in one if not by_design(k)]
    out = {key: {"without local-detail codes": order(free, key), "all": order(list(rows), key), "copies averaged, without": order(free1, key, one), "copies averaged, all": order(list(one), key, one)} for key in ("adds", "alone")}
    main = out["adds"]["without local-detail codes"]
    word = "THE SAME ORDER" if main <= -.6 else "ON ADNI THE CHECK DOESN'T RANK CODES"
    lines = [f"{word}: rank correlation of what the own detail adds with R2 of the 253 measures, {len(free)} networks not trained to say local detail: {main:+.2f} (line -.60)", f"all {len(rows)} networks {out['adds']['all']:+.2f}; copies averaged: {len(free1)} codes {out['adds']['copies averaged, without']:+.2f}, all {len(one)} codes {out['adds']['copies averaged, all']:+.2f}",
             f"what the code alone says of the other scan, with R2: {out['alone']['without local-detail codes']:+.2f} without local-detail codes, {out['alone']['all']:+.2f} all; copies averaged {out['alone']['copies averaged, without']:+.2f}, {out['alone']['copies averaged, all']:+.2f}", f"missing: {', '.join(now['missing']) or 'none'}; made again: {json.dumps(now['check'])}", "",
             "code | alone, T1 to FLAIR / FLAIR to T1 | own detail adds | R2 of the 253 | trained to say local detail"]
    for n, x in sorted(rows.items(), key=lambda q: q[1]["R2"]):
        lines.append(f"{n} | {x['alone'][0]:.3f} / {x['alone'][1]:.3f} | {x['adds'][0]:+.3f} / {x['adds'][1]:+.3f} | {x['R2']:.3f} | {'yes' if x['local detail by design'] else ''}")
    (O / "result.json").write_text(json.dumps({"word": word, "rank correlations": out, "codes": rows}, indent=1))
    (O / "result.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nRESULT DONE", flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("sets", "read", "result"))
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--blind", type=Path, required=True)
    q.add_argument("--jobs", type=int, default=8)
    a = q.parse_args()
    import look418
    import order418   # so that workers load these functions by name

    look418.free()
    getattr(order418, a.what)(a)
