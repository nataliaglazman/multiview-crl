"""Stage 418, a check without labels (rules: RULES_B.md). Processor only.
  python blind418.py sets|read|result O --adni A [--jobs J]      may be run again when more networks have ended"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

SPLITS, SEEDS, N, PER = ("train", "val", "test"), (42, 1, 2), int(os.environ.get("S409_TRAIN", 1121)), int(os.environ.get("S418_PER", 256))
F = "adni_n4_96_codebatch_predict0_{}c512_20k_j1p5_{}_scanonly_s{}_step20000.npz"
L2 = "aimlocal418_small256w0_"
CODES = {**{f"usual {s}": "stage333/exports/" + F.format("", "aeenc", s) for s in SEEDS}, **{f"L2 {s}": "stage418p/exports/" + F.format(L2, "aeenc", s) for s in SEEDS},
         "attempt 24 42": "stage418p/exports/" + F.format(L2 + "itsmove_", "aeenc", 42), "attempt 25 42": "stage418p/exports/" + F.format(L2 + "shared_", "aeenc", 42),
         **{f"autoencoder {s}": "stage344/exports/" + F.format("", "aerecon", s) for s in SEEDS}, **{f"small matches {s}": "stage415/exports/" + F.format("small256w4_", "aeenc", s) for s in SEEDS},
         **{f"own small matches {s}": "stage420/exports/" + F.format("own256w4_", "aeenc", s) for s in SEEDS}, "no match (L5) 42": "stage418p/exports/" + F.format(L2 + "nomatch_", "aeenc", 42),
         "plain patterns (L6) 42": "stage418p/exports/" + F.format("aimplain418_small256w0_", "aeenc", 42), "autoencoder with the task 42": "stage418p/exports/" + F.format(L2, "aerecon", 42),
         **{f"1 mm {s}": f"stage276/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly_s{s}_step20k.npz" for s in SEEDS}, **{f"16 regions {s}": f"stage330/joined/F16_s{s}.npz" for s in SEEDS}}
MAIN, VERSIONS, WAYS, WITH = "scanners out", ("scanners out", "as it is"), ("T1 to FLAIR", "FLAIR to T1"), ("code", "code + own t", "code + another's t")
LOUD = {"loudest 10": slice(0, 10), "11 to 50": slice(10, 50), "the rest": slice(50, None)}


def arms(names):
    out = {}
    for n in names:
        out.setdefault(n.rsplit(" ", 1)[0], []).append(n)
    return out


def clean(x, protocol, site):
    from aside418 import average_out

    return average_out(average_out(x, protocol, N), site, N)


def sets(a):
    """Products are not kept, only the numbers of the new people: one row a person, they stay on the cluster."""
    import aside418 as S
    import layers409 as L
    import levels_real418 as J
    import local418 as D
    import read384 as Q

    (a.o / "sets").mkdir(parents=True, exist_ok=True)
    ids = [np.load(a.adni / f"bank_n4_96/{s}_ids.npy", allow_pickle=True).astype(str) for s in SPLITS]
    info = S.info_of(a.adni, np.concatenate(ids))
    group = [(info[f"{v}_protocol"], info["site"]) for v in ("t1", "flair")]
    if not (a.o / "sets/t.npz").exists():
        D.K.N_FIT, x = L.N, J.scans(a.adni, "bank_n4_96")
        shape, vox = x[0].shape[1:], D.K.flat(x)
        del x
        local = [D.numbers(D.seven(at, y, shape, own=False)) for at, y in vox]
        with np.load(a.adni / "stage418p/targets_local.npz") as d:
            old, half = np.concatenate([d["train"], d["rest"]]), d["train"].shape[1] // 2
        r = [min(abs(np.corrcoef(local[v][:, k], old[:, v * half + k])[0, 1]) for k in range(half)) for v in range(2)]
        if not min(r) >= .99 or half != PER:
            raise SystemExit(f"A CHECK FAILS: these are not the task's patterns, r {r}")
        keep, read, whole = {}, L.turned([y[:, :PER] for y in local]), L.turned(local)
        for v in range(2):
            for tag, y in (("aim", local[v][:, :PER]), ("t", read[v]), ("t512", whole[v])):
                keep[f"{tag}|{v}|as it is"], keep[f"{tag}|{v}|{MAIN}"] = y[N:], clean(y, *group[v])[N:]
            for version in VERSIONS:
                keep[f"aim|{v}|{version}"] = keep[f"aim|{v}|{version}"] / local[v][:N, :PER].std(0)
        np.savez(a.o / "sets/t.npz", lowest_r=r, **keep)
    names = []
    for name, file in CODES.items():
        out = a.o / f"sets/{name}.npz"
        if (a.adni / file).exists():
            names.append(name)
            if not out.exists():
                code, who = Q.code_file(a.adni / file)
                if not all(np.array_equal(p, q) for p, q in zip(who, ids)) or not np.isfinite(code).all():
                    raise SystemExit(f"{name}: other people, or not finite")
                np.savez(out, **{f"{v}|as it is": code[v][N:].astype(float) for v in range(2)}, **{f"{v}|{MAIN}": clean(code[v], *group[v])[N:] for v in range(2)})
    if not all(f"{k} {s}" in names for k in ("usual", "L2") for s in SEEDS):
        raise SystemExit("the usual networks or the copies of L2 are missing")
    with np.load(a.o / "sets/t.npz") as d:
        (a.o / "names.json").write_text(json.dumps({"codes": names, "missing": [n for n in CODES if n not in names], "people": len(d[f"t|0|{MAIN}"]), "patterns again, lowest r": d["lowest_r"].tolist()}))
    print("SETS", len(names), flush=True)


def one(O, name, version, way, what):
    """Squared errors and targets are summed per person with the draws' weights: (1,001, 256) of 1 - R2."""
    import bias304 as B
    import read384 as Q
    import score260

    path = O / f"reads/{name}|{version}|{way}|{what}.npy"
    if path.exists():
        return
    os.sched_setaffinity(0, range(os.cpu_count()))
    with np.load(O / "sets/t.npz") as d:
        y, t, whole = d[f"aim|{1 - way}|{version}"], d[f"t|{way}|{version}"], d[f"t512|{way}|{version}"]
    n = len(y)
    if what == "own t alone":
        x = [t]
    else:
        x = [whole] if name == "512 local detail" else [np.load(O / f"sets/{name}.npz")[f"{way}|{version}"]]
        if what != "code":
            other = (np.arange(n) + 1) % n if what == "code + another's t" else np.arange(n)
            turn = np.random.default_rng(4181).permutation(n)   # somebody else, at random, never oneself
            x.append(t[turn[other][np.argsort(turn)]] if what == "code + another's t" else t)
    x = np.hstack(x)
    pred, grid = np.empty_like(y), score260.GRIDS["wide"]
    for out in np.array_split(np.random.default_rng(418).permutation(n), 5):
        fit = np.setdiff1d(np.arange(n), out)
        sd = x[fit].std(0)
        on = sd > 1e-9
        z = np.clip((x[:, on] - x[fit][:, on].mean(0)) / sd[on], -Q.FAR, Q.FAR)
        mean = y[fit].mean(0)
        pred[out] = mean + score260.kprime_columns(Q.kernel_of(z @ z.T, z.shape[1], fit, out, grid), y[fit] - mean, grid["ridge"])[0]
    np.save(path.with_name(f".{path.name}"), B.unread(B.weights(n, 418), y, pred).astype(np.float32))
    path.with_name(f".{path.name}").rename(path)


def read(a):
    from joblib import Parallel, delayed

    (a.o / "reads").mkdir(exist_ok=True)
    names = json.loads((a.o / "names.json").read_text())["codes"]
    todo = [("t", v, w, "own t alone") for v in VERSIONS for w in (0, 1)] + [("512 local detail", v, w, k) for v in VERSIONS for w in (0, 1) for k in WITH[:2]]
    todo += [(n, v, w, k) for n in names for v in VERSIONS for w in (0, 1) for k in (WITH if v == MAIN else WITH[:2])]
    Parallel(n_jobs=a.jobs)(delayed(one)(a.o, *t) for t in todo)
    print("READ", len(todo), flush=True)


def ends(x):
    return [float(x[0]), *map(float, np.percentile(x[1:], [2.5, 97.5]))]


def result(a):
    now = json.loads((a.o / "names.json").read_text())
    arm, f3 = arms(now["codes"]), lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
    raw = lambda n, k, w, v=MAIN: 1 - np.load(a.o / f"reads/{n}|{v}|{w}|{k}.npy").astype(float)
    r = lambda k, what, w, v=MAIN, part=slice(None): np.mean([raw(n, what, w, v)[:, part].mean(1) for n in arm[k]], 0)
    gap = lambda k, w, v=MAIN, part=slice(None): r(k, WITH[1], w, v, part) - r(k, WITH[0], w, v, part)
    seed = lambda n, what, w: raw(n, what, w).mean(1)
    out = {"people and codes": now, "safety": {}, "words": {}, "arms": {}}
    for k in ("usual", "L2"):
        for w, way in enumerate(WAYS):
            out["safety"][f"another person's t beside {k}, {way}"] = ends(r(k, WITH[2], w) - r(k, WITH[0], w))
    for w, way in enumerate(WAYS):
        out["safety"][f"512 local detail as the code, gap, {way}"] = ends(raw("512 local detail", WITH[1], w).mean(1) - raw("512 local detail", WITH[0], w).mean(1))
    safe = all(v[0] < .005 for v in out["safety"].values())
    out["safe"] = bool(safe)
    lines = [f"{now['people']} people no network was trained on; the patterns made again, lowest r {min(now['patterns again, lowest r']):.4f}; missing: {', '.join(now['missing']) or 'none'}", f"SAFETY {'PASSES' if safe else 'FAILS'} (lines .005): " + "; ".join(f"{k} {f3(v)}" for k, v in out["safety"].items()), ""]
    both = lambda f: (f(0) + f(1)) / 2
    first = [ends(gap("usual", w)) for w in (0, 1)]
    out["words"]["R1"] = "CAN'T TELL" if not safe else "THE USUAL CONTRASTIVE CODE LACKS SHARED CONTENT" if all(g[0] >= .02 and g[1] > 0 for g in first) else "NOT SHOWN"
    lines.append(f"R1: {out['words']['R1']}; gap of the usual code " + "; ".join(f"{way} {f3(g)}" for way, g in zip(WAYS, first)) + " (line .02)")

    def back(own, base, better):
        ok = own[0] <= base[0] / 2 and better[0] >= .02 and better[1] > 0
        return "CAN'T TELL" if not safe else "THE SECOND TASK BRINGS IT BACK" if ok else "NOT SHOWN"

    mine, base, better = ends(both(lambda w: gap("L2", w))), ends(both(lambda w: gap("usual", w))), ends(both(lambda w: r("L2", "code", w) - r("usual", "code", w)))
    out["words"]["R2"], out["R2"] = back(mine, base, better), {"L2's gap": mine, "usual gap": base, "code alone, L2 - usual": better}
    lines.append(f"R2: {out['words']['R2']}; gap L2 {f3(mine)}, usual {f3(base)} (at most half); code alone, L2 minus usual {f3(better)} (line .02)")
    for k in ("attempt 24", "attempt 25"):
        if k in arm:
            one_gap = lambda n: both(lambda w: seed(n, WITH[1], w) - seed(n, WITH[0], w))
            mine, base, better = ends(one_gap(f"{k} 42")), ends(one_gap("usual 42")), ends(both(lambda w: seed(f"{k} 42", "code", w) - seed("usual 42", "code", w)))
            out["words"][k], out[k] = back(mine, base, better), {"its gap": mine, "usual gap, seed 42": base, "code alone, its - usual": better}
            lines.append(f"{k}, seed 42: {out['words'][k]}; gap {f3(mine)}, usual {f3(base)}; code alone, minus usual {f3(better)}")
    for v in VERSIONS:
        lines += ["", f"{v}: R2 of the other scan's {PER} numbers, T1 to FLAIR / FLAIR to T1. set | code alone | code + own t | gap | gap in the loudest 10, 11 to 50, the rest (both directions)"]
        lines.append("own t alone | " + " / ".join(f"{raw('t', 'own t alone', w, v)[0].mean():.3f}" for w in (0, 1)))
        lines.append("512 local detail | " + " / ".join(f"{raw('512 local detail', WITH[0], w, v)[0].mean():.3f}" for w in (0, 1)) + " | " + " / ".join(f"{raw('512 local detail', WITH[1], w, v)[0].mean():.3f}" for w in (0, 1)))
        for k in arm:
            x = out["arms"].setdefault(k, {"codes": len(arm[k])})[v] = {"code": [ends(r(k, WITH[0], w, v)) for w in (0, 1)], "code + own t": [ends(r(k, WITH[1], w, v)) for w in (0, 1)], "gap": [ends(gap(k, w, v)) for w in (0, 1)], **{p: ends(both(lambda w: gap(k, w, v, q))) for p, q in LOUD.items()}}
            lines.append(f"{k} ({len(arm[k])}) | " + " / ".join(f"{e[0]:.3f}" for e in x["code"]) + " | " + " / ".join(f"{e[0]:.3f}" for e in x["code + own t"]) + " | " + " / ".join(f3(e) for e in x["gap"]) + " | " + ", ".join(f"{x[p][0]:+.3f}" for p in LOUD) + (" | another person's t: " + " / ".join(f"{(r(k, WITH[2], w) - r(k, WITH[0], w))[0]:+.3f}" for w in (0, 1)) if v == MAIN else ""))
    (a.o / "result.json").write_text(json.dumps(out, indent=1))
    (a.o / "result.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nRESULT DONE", flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("sets", "read", "result"))
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--jobs", type=int, default=8)
    a = q.parse_args()
    import blind418   # so that workers load these functions by name
    import look418

    look418.free()
    getattr(blind418, a.what)(a)
