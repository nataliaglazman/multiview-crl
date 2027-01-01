"""Stage 418, attempt K1 (rules: RULES_1MM.md): RULES_LOCAL.md's local detail from the 1 mm scans, beside the codes, on the 253 real measures. Processor only, no network trained.
  python detail192.py sets|reads|bias|scanner|result O --adni A --old FOLDER_OF_RULES_LOCAL [--jobs J]"""
import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

import layers409 as L
import levels_real418 as J
import local418 as D
import look418 as K
import read384 as Q
import read406 as V
import real_k418 as R

H, HOWS, SEEDS = Path(__file__).resolve().parent, J.HOWS, J.SEEDS
BANK, SIZES, NEAR, STEP, KS = "bank_n4_192", (.7, 1.4, 2.8, 5.6), 5.0, 4, (512, 256, 128, 32)   # voxels of 1 mm
FINE = "stage276/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly_s{}_step20k.npz"   # the 1 mm whole-brain contrastive networks (stages 276, 333)
FROM = ("Rc0", "Rc1", "S")   # stage 384: the 16 regions' codes, seeds 42 and 1; the public network's features
ALL = "x42+w42+Rc0+S"
SETS = {n: n.split("+") for n in [
    *(f"{c}{s}{b}" for s in SEEDS for c in "x" for b in ("", "+h128N", "+p128N", "+t128N")), *(f"x42+{b}{k}N" for k in (32, 256, 512) for b in "hp"), *(f"{b}{k}N" for k in KS for b in "hp"), "x42+x1",
    *(f"{c}{b}" for c in ("w42", "c42", "Rc0", "S", ALL) for b in ("+h128N", "+p128N")), "Rc0", "S", ALL, "h128N+t128N",
    "Rc0+gN", "Rc0+gpN", "Rc0+gtN", "Rc0+Rc1", "Rc0+Rc1+gN", "gN", "gpN", "gtN", "Rc0+h512N", "Rc0+t512N", "x42+gN", "w42+gN", "S+gN", f"{ALL}+gN"]}   # g: the 32 loudest local-detail patterns of each of the 16 regions; gp: plain patterns; gt: local detail at 2 mm
OLD = ("c42", "w42", "c42+t128N", "c42+as128N", "w42+t128N", "w42+as128N", "t128N", "t512N", "as128N", "asN")
BIAS = [*(f"x{s}{b}" for s in SEEDS for b in ("", "+h128N", "+p128N")), "x42+t128N", "c42+h128N", "w42+h128N", "w42+p128N", "h128N", "Rc0", "Rc0+gN", "Rc0+gpN", "gN", "Rc0+Rc1"]
COV = ["x42", "x42+h128N", "x42+p128N", "h512N", "Rc0", "Rc0+gN", "Rc0+gpN", "Rc0+Rc1", "gN", "gpN"]   # read once more with scanner, protocol, mask, age and sex taken out, as in stage 384
ASK, ASK2 = ("x42+h128N", "x42+p128N"), ("Rc0+gN", "Rc0+gpN")
BESIDE = (("x42+h128N", "x42"), ("x42+h128N", "x42+x1"), ("x42+h128N", "x42+t128N"), ("c42+h128N", "c42+t128N"), ("c42+h128N", "c42+as128N"), ("w42+h128N", "w42+p128N"), ("w42+h128N", "w42"), ("w42+h128N", "w42+t128N"), ("Rc0+h128N", "Rc0+p128N"), ("S+h128N", "S+p128N"),
          (f"{ALL}+h128N", f"{ALL}+p128N"), (f"{ALL}+h128N", ALL), *((f"x42+h{k}N", f"x42+p{k}N") for k in (32, 256, 512)), *((f"h{k}N", f"p{k}N") for k in KS), ("h512N", "h128N"), ("h128N", "t128N"), ("h512N", "t512N"), ("h512N", "x42"), ("h128N+t128N", "h128N"), ("x42", "c42"),
          ("Rc0+gN", "Rc0"), ("Rc0+gN", "Rc0+Rc1"), ("Rc0+gN", "Rc0+gtN"), ("Rc0+gN", "Rc0+h512N"), ("Rc0+h512N", "Rc0+Rc1"), ("Rc0+t512N", "Rc0+Rc1"), ("Rc0+Rc1+gN", "Rc0+Rc1"), ("gN", "Rc0"), ("gN", "gpN"), ("gN", "gtN"), ("gN", "h512N"), ("x42+gN", "x42+h512N"), ("w42+gN", "w42"), ("S+gN", "S"), (f"{ALL}+gN", ALL))
D.SETS |= SETS


def bend(v, sizes, near, step, mask, norm, keep):
    """(2 x sizes + 1, kept voxels): local418.seven's maps of one scan before scaling, with the separable filters shared. v: the scan inside the mask, 0 outside."""
    f = lambda x, s, axis, order=0: gaussian_filter1d(x, s, axis=axis, order=order, mode="constant")
    maps = []
    for s in sizes:
        a = [f(v, s, 0, i) for i in range(3)]
        still = f(a[0], s, 1)
        maps.append(np.sqrt(f(f(a[1], s, 1), s, 2) ** 2 + f(f(a[0], s, 1, 1), s, 2) ** 2 + f(still, s, 2, 1) ** 2))
        maps.append(np.abs(f(f(a[2], s, 1) + f(a[0], s, 1, 2), s, 2) + f(still, s, 2, 2)))
    out = np.zeros((len(maps) + 1, int(keep.sum())), np.float32)
    for m, y in enumerate([*maps, v]):
        y = np.where(mask, y, 0).astype(np.float32)
        for axis in range(3):   # only the kept places of an axis are carried on
            y = f(y, near, axis)[tuple(slice(None, None, step) if i == axis else slice(None) for i in range(3))]
        out[m] = y[keep] / norm
    return out


def detail(x, sizes=SIZES, near=NEAR, step=STEP, jobs=16, places=False):
    """(people, maps x kept voxels), each at equal spread over the training people and cut: what K.patterns gets. x: people x volume, any number type. places: also where in the flat scan each kept voxel lies."""
    n, shape = K.N_FIT, x.shape[1:]
    with ThreadPoolExecutor(jobs) as pool:
        parts = np.array_split(np.arange(n), min(n, 64))
        there = sum(pool.map(lambda i: (x[i] != 0).sum(0, dtype=np.int32), parts))
        low = np.min(list(pool.map(lambda i: x[i].min(0), parts)), 0) != np.max(list(pool.map(lambda i: x[i].max(0), parts)), 0)
        mask = (there / n >= K.HALF) & low   # K.flat's voxels (they vary) of K.spreads' brain
        edge = [np.flatnonzero(mask.any(tuple(j for j in range(3) if j != i))) for i in range(3)]
        box = tuple(slice(e[0] // step * step, e[-1] + 1) for e in edge)
        cut = mask[box]
        norm = cut.astype(np.float32)
        for axis in range(3):
            norm = gaussian_filter1d(norm, near, axis=axis, mode="constant")
        keep = cut[::step, ::step, ::step]
        norm = norm[::step, ::step, ::step][keep]
        one = lambda i: bend(np.where(cut, x[i][box], 0).astype(np.float32), sizes, near, step, cut, norm, keep)
        out = np.stack(list(pool.map(one, range(len(x)))), 1)
    if not places:
        return D.side(out)
    at = np.arange(int(np.prod(shape))).reshape(shape)[box][::step, ::step, ::step][keep]
    return D.side(out), at


def regions(A, shape):
    """Of every voxel of a scan the number of its region, -1 for none: the boxes that the 16 region networks saw (stage 330)."""
    import window330 as W

    geo = np.load(Path(W.__file__).with_name("maps330.npz"))[W.MAPS[16][0]]
    if hashlib.sha256(geo.tobytes()).hexdigest()[:12] != os.environ.get("S418_GEO", W.MAPS[16][1]):
        raise SystemExit("other regions than stage 330's")
    if geo.shape == shape:
        return geo.ravel()
    out = np.full(shape, -1, np.int16)
    for g in range(16):
        out[W.to_1mm(geo == g)] = g
    return out.ravel()


def by_region(y, at, geo, maps=1):
    """(people, 16 x 32): each region's 32 loudest patterns. y: people x (maps x voxels at `at`)."""
    out = []
    for g in range(16):
        here = np.flatnonzero(geo[at] == g)
        if len(here) * maps < 64:
            raise SystemExit(f"region {g} holds {len(here)} voxels")
        out.append(K.patterns(np.concatenate([y[:, here + m * len(at)] for m in range(maps)], axis=1))["numbers"].double().numpy()[:, :32])
    return np.hstack(out)


def plain_regions(x, geo):
    """The same from the scans themselves: every voxel at equal spread over the training people, cut."""
    n, flat, out = K.N_FIT, x.reshape(len(x), -1), []
    for g in range(16):
        y = flat[:, np.flatnonzero(geo == g)].astype(np.float32)
        y = y[:, ((y[:n] != 0).mean(0) >= K.HALF) & (y[:n].max(0) != y[:n].min(0))]
        out.append(K.patterns(np.clip(D.T.scaled(y), -K.CUT, K.CUT))["numbers"].double().numpy()[:, :32])
    return np.hstack(out)


def save(O, block, both, p, pc=None):
    """levels_real418.save; with pc also the products of the people whose scanner, age and sex are known, those taken out (read384.gram)."""
    got = {}
    for v, x in enumerate(both):
        if not np.isfinite(x).all():
            raise SystemExit(f"{block} is not finite")
        got[f"all_{v}"], got[f"all_{v}_columns"] = J.product(x[p.rows], p.folds, False)
        if pc is not None:
            each = [J.product(Q.without(pc.cov, x[pc.rows].astype(np.float64), fit), [(fit, out)], False) for fit, out in pc.folds]
            got[f"cov_{v}"], got[f"cov_{v}_columns"] = np.stack([k[0] for k, _ in each]), np.array([w[0] for _, w in each])
    np.savez(O / f"local/.{block}.npz", **got)
    os.replace(O / f"local/.{block}.npz", O / f"local/gram_{block}.npz")
    L.say(f"products of {block}")


def plain(x):
    """K.patterns' numbers of all voxels as they are, from products between people (the scans are too large to hold twice)."""
    import torch

    n, y, k = K.N_FIT, x.reshape(len(x), -1), 0.0
    for i in range(0, y.shape[1], 200000):
        z = torch.from_numpy(y[:, i:i + 200000].astype(np.float32))
        z = z - z[:n].double().mean(0).float()
        k = k + (z @ z[:n].T).double()
    lam, u = torch.linalg.eigh((k[:n] + k[:n].T) / 2)
    on = lam > 1e-7 * lam[-1]
    lam, u = lam[on].flip(0), u[:, on].flip(1)
    return (k @ (u / lam.sqrt()))[:, :max(KS)].numpy()


def sets(a):
    O, A = a.o, a.adni
    if not (a.old / "result.json").exists() or not (a.old / "logs/result.done").exists():
        raise SystemExit("the job of RULES_LOCAL.md has not ended well")
    for folder in ("local", "reads", "bias"):
        (O / folder).mkdir(exist_ok=True)
        for f in (a.old / folder).iterdir():
            if f.is_file() and f.name != "new_people.npz" and not (O / folder / f.name).exists():
                (O / folder / f.name).symlink_to(f.resolve())
    for b in FROM:   # the same people, folds and products as here
        if not (O / f"local/gram_{b}.npz").exists():
            (O / f"local/gram_{b}.npz").symlink_to((A / f"stage384/local/gram_{b}.npz").resolve())
    pc = Q.people_of(O, "cov")
    p, everyone, codes = Q.people_of(O, "all"), np.load(A / "stage384/ids.npy").astype(str), {}
    K.N_FIT = L.N
    if not np.array_equal(np.concatenate([np.load(A / BANK / f"{s}_ids.npy", allow_pickle=True).astype(str) for s in L.SPLITS]), everyone):
        raise SystemExit("the 1 mm scans are of other people, or in another order")
    for s in SEEDS:
        code, who = Q.code_file(A / FINE.format(s))
        if not np.array_equal(np.concatenate(who), everyone) or code.shape != (2, len(everyone), 512):
            raise SystemExit("a code of other people, or of another size")
        save(O, f"x{s}", list(code), p, pc if s == 42 else None)
        codes[f"1 mm contrastive {s}"] = list(code)
    code, who = Q.code_file(A / Q.CODES["Rc0"])
    if not np.array_equal(np.concatenate(who), everyone):
        raise SystemExit("a code of other people")
    codes["16 region codes"] = list(code)
    fine, flat, near, bare, two = [], [], [], [], []
    for v in L.VIEWS:
        kept = O / f"local/numbers_{v}.npz"   # one row a person: stays on the cluster
        if not kept.exists():
            files = [np.load(A / BANK / f"{s}_{v}.npy", mmap_mode="r") for s in L.SPLITS]
            x, at = np.empty((sum(map(len, files)), *files[0].shape[1:]), files[0].dtype), 0
            for y in files:   # one copy in memory, 22 GB
                for i in range(0, len(y), 32):
                    x[at:at + len(y[i:i + 32])] = y[i:i + 32]
                    at += len(y[i:i + 32])
            L.say(f"{v} read: {x.shape} {x.dtype}")
            y = plain(x)
            L.say("plain patterns made")
            geo = regions(A, x.shape[1:])
            each = plain_regions(x, geo)
            L.say("plain patterns by region made")
            z, at_ = detail(x, places=True)
            del x
            part = by_region(z, at_, geo, 2 * len(SIZES) + 1)
            z = K.patterns(z)["numbers"].double().numpy()[:, :max(KS)]
            x = np.concatenate([np.load(A / f"bank_n4_96/{s}_{v}.npy") for s in L.SPLITS])
            half, at_ = detail(x, D.SIZES, D.NEAR, 2, places=True)
            half = by_region(half, at_, regions(A, x.shape[1:]), 2 * len(D.SIZES) + 1)
            del x
            np.savez(O / f"local/.numbers_{v}.npz", plain=y, detail=z, regions=part, plain_regions=each, regions_2mm=half)
            os.replace(O / f"local/.numbers_{v}.npz", kept)
            L.say("nine maps made")
        with np.load(kept) as d:
            flat.append(d["plain"])
            fine.append(d["detail"])
            near.append(d["regions"])
            bare.append(d["plain_regions"])
            two.append(d["regions_2mm"])
    for k in KS:
        save(O, f"h{k}N", L.turned([y[:, :k] for y in fine]), p, pc if k in (128, 512) else None)
        save(O, f"p{k}N", L.turned([y[:, :k] for y in flat]), p, pc if k == 128 else None)
    for name, both in (("gN", near), ("gpN", bare), ("gtN", two)):
        save(O, name, L.turned(both), p, pc if name != "gtN" else None)
    codes |= {"local 128 at 1 mm": L.turned([y[:, :128] for y in fine]), "plain 128 at 1 mm": L.turned([y[:, :128] for y in flat]), "local detail by region": L.turned(near)}
    np.savez(O / "local/new_people.npz", **{f"{n}_{v}": np.asarray(y)[L.N:] for n, both in codes.items() for v, y in enumerate(both)})   # one row a person: stays on the cluster
    print("SETS", len(SETS), flush=True)


def read_one(O, name, how):
    D.SETS[name] = SETS[name]
    D.read_one(O, name, how)


def cov_one(O, name, how):
    """levels_real418.read_one with scanner, protocol, mask, age and sex taken out of measures and codes, as read384.read_one does."""
    import bias304 as F
    import score260

    path = O / f"reads/cov_{name}_{how}.npy"
    if path.exists():
        return
    os.sched_setaffinity(0, range(os.cpu_count()))
    p, grid = Q.people_of(O, "cov"), score260.GRIDS["wide"]
    with np.load(O / "local/own.npz") as d, np.load(O / "local/people.npz") as e:
        y = np.hstack([p.y, d["own"][e["at"]], d["size"][e["at"]]])
    m = (y - y.mean(0)) / y.std(0)
    k, wide = Q.joined(O, SETS[name], how, "cov")
    pred, seen = np.zeros(m.shape), np.zeros(m.shape)
    for f, (fit, out) in enumerate(p.folds):
        left = Q.without(p.cov, m, fit)
        pred[out] = score260.kprime_columns(Q.kernel_of(k[f], wide[f], fit, out, grid), left[fit], grid["ridge"])[0]
        seen[out] = left[out]
    got = F.unread(F.weights(int(p.held.sum()), p.seed), seen[p.held], pred[p.held])
    np.save(path.with_name(f".{path.name}"), got)
    os.replace(path.with_name(f".{path.name}"), path)
    print(f"READ, scanner, age and sex out: {name} {how}", flush=True)


def lesion_one(O, name, how):
    D.SETS[name] = SETS[name]
    D.lesion_one(O, name, how)


def bias_one(O, name):
    D.SETS[name] = SETS[name]
    D.bias_one(O, name)


def reads(a):
    from joblib import Parallel, delayed

    Parallel(n_jobs=a.jobs)(delayed(f)(a.o, n, h) for f, group in ((read_one, SETS), (lesion_one, SETS), (cov_one, COV)) for n in group for h in HOWS)
    print("READS", (2 * len(SETS) + len(COV)) * 3, flush=True)


def bias(a):
    from joblib import Parallel, delayed

    Parallel(n_jobs=a.jobs)(delayed(bias_one)(a.o, n) for n in BIAS)
    print("BIAS", len(BIAS), flush=True)


def scanner(a):
    D.scanner(a)


def result(a):
    import all371 as X

    O, A = a.o, a.adni
    names, left = [*SETS, *OLD], [*BIAS, *(n for n in OLD if n in ("c42", "w42", "c42+t128N", "c42+as128N", "w42+t128N", "w42+as128N", "t128N"))]
    read = {(n, h): 1 - np.load(O / f"reads/{n}_{h}.npy") for n in names for h in HOWS}
    flair = {(n, h): 1 - np.load(O / f"reads/wmh_{n}_{h}.npy")[:, 0] for n in names for h in HOWS if (O / f"reads/wmh_{n}_{h}.npy").exists()}
    raw = {n: dict(np.load(O / f"bias/{n}_0_side.npz")) for n in left}
    with np.load(A / "stage415/parts/me42.npz") as d:
        far = {"studies": max(float(np.abs(x["price"] - np.load(A / "stage384/bias/Rc_0_side.npz")["price"]).max()) for x in raw.values()), "stage 415, reading": max(float(np.abs(1 - d[h][:, :253] - read["w42", h][:, :253]).max()) for h in HOWS)}
    if not (far["studies"] <= 1e-9 and far["stage 415, reading"] <= 1e-4 and all(np.isfinite(x).all() for x in (*read.values(), *flair.values())) and all(np.isfinite(x[k]).all() for x in raw.values() for k in ("bias", "usual"))):
        raise SystemExit(f"A CHECK FAILS: {far}")
    groups, main, lesion = json.loads((H / "groups419.json").read_text())["groups"], X.weights(X.COUNTS), (np.array(X.NAMES) == D.LESION).astype(float)
    zero, ten, kinds = np.zeros(253), np.zeros(10), R.tissue()
    columns = {"whole": np.r_[main, zero, ten], "own": np.r_[zero, main, ten], "own, faint third": np.r_[zero, np.isin(X.NAMES, groups["faint"]) / len(groups["faint"]), ten], "lesion load, T1": np.r_[lesion, zero, ten],
               "own size, four ventricles": np.r_[zero, zero, [.25] * 4, [0] * 6], "own size, six grey": np.r_[zero, zero, [0] * 4, [1 / 6] * 6], **{f"whole, {k}": np.r_[v, zero, ten] for k, v in kinds.items()}, **{f"own, {k}": np.r_[zero, v, ten] for k, v in kinds.items()}}
    r, b = lambda n, c="whole", h="side": flair[n, h] if c == "lesion volume, FLAIR" else read[n, h] @ columns[c], lambda n, how="usual": raw[n][how] @ main
    f3 = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
    out = {"checks": far, "compared": {}, "sets": {}}
    for x, y in (ASK, ASK2, *BESIDE):
        cols = [*columns, *(["lesion volume, FLAIR"] if (x, "side") in flair and (y, "side") in flair else [])]
        out["compared"][f"{x} against {y}"] = {c: V.ends(r(x, c) - r(y, c)) for c in cols} | {f"whole, {h}": V.ends(r(x, "whole", h) - r(y, "whole", h)) for h in HOWS[:2]} | ({"less bias by": V.ends(b(y) - b(x)), "gentler": V.ends(b(y, "bias") - b(x, "bias"))} if x in raw and y in raw else {})
    plainly = {(n, h): 1 - np.load(O / f"reads/cov_{n}_{h}.npy") for n in COV for h in HOWS}
    rc = lambda n, c, h="side": plainly[n, h] @ columns[c]
    three_ = ("whole", "own", "own, faint third")
    out["scanner, age and sex taken out"] = {"sets": {n: {f"{c}, {h}": float(rc(n, c, h)[0]) for c in three_ for h in HOWS} for n in COV}, "compared": {f"{x} against {y}": {c: V.ends(rc(x, c) - rc(y, c)) for c in three_} for x, y in (ASK, ASK2, ("x42+h128N", "x42"), ("Rc0+gN", "Rc0"), ("Rc0+gN", "Rc0+Rc1"), ("gN", "Rc0"), ("gN", "gpN"), ("h512N", "x42"))}}
    main_, second = (out["compared"][f"{x} against {y}"] for x, y in (ASK, ASK2))
    out["questions"] = {"1, bias of the 253": {"by": main_["less bias by"], "word": J.word(main_["less bias by"]), "line": .02}, "2, R2 of the 253": {"by": main_["whole"], "word": D.helps(main_["whole"], .015), "line": .015}}
    out["questions, by region"] = {"1, bias of the 253": {"by": second["less bias by"], "word": J.word(second["less bias by"]), "line": .02}, "2, R2 of the 253": {"by": second["whole"], "word": D.helps(second["whole"], .015), "line": .015}, "3, own variation of the 253": {"by": second["own"], "word": D.helps(second["own"], .015), "line": .015}}
    three = lambda f, x, y: V.ends(J.drawn(np.stack([f(f"x{s}{x}") - f(f"x{s}{y}") for s in SEEDS])))
    out["three copies of the 1 mm network, described"] = {**{c: three(lambda n: r(n, c), "+h128N", "+p128N") for c in ("whole", "own", "own, faint third")}, "less bias by": three(b, "+p128N", "+h128N")}
    show = ["whole", "own", "own, faint third", "lesion load, T1", "lesion volume, FLAIR", "own size, four ventricles", "own size, six grey"]
    for n in names:
        out["sets"][n] = {f"{c}, {h}": float(r(n, c, h)[0]) for c in (*columns, *(["lesion volume, FLAIR"] if (n, "side") in flair else [])) for h in HOWS} | ({"bias, usual": float(b(n)[0]), "bias, gentler": float(b(n, "bias")[0])} if n in raw else {})
    out["scanner"] = json.loads((O / "scanner.json").read_text())
    lines = [json.dumps(far), "x: the 1 mm contrastive code; h: local detail at 1 mm; p: plain patterns at 1 mm; c, w: 2 mm contrastive, small matches; t, as: local detail, plain patterns at 2 mm; Rc0, Rc1: 16 regions, seeds 42 and 1; S: public network; g, gp, gt: 32 a region of local detail at 1 mm, plain at 1 mm, local detail at 2 mm", f"{ASK[0]} against {ASK[1]}:"]
    lines += [f"QUESTION {k} (line {v['line']}): {v['word']}: {f3(v['by'])}" for k, v in out["questions"].items()] + ["three copies, described: " + "; ".join(f"{k} {f3(v)}" for k, v in out["three copies of the 1 mm network, described"].items())]
    lines += [f"BY REGION, {ASK2[0]} against {ASK2[1]}:"] + [f"QUESTION {k} (line {v['line']}): {v['word']}: {f3(v['by'])}" for k, v in out["questions, by region"].items()]
    gone = out["scanner, age and sex taken out"]
    lines += ["", "scanner, protocol, mask, age and sex taken out: whole; own; own, faint third"] + [f"{k}: " + "; ".join(f3(v[c]) for c in three_) for k, v in gone["compared"].items()] + [f"{n} | " + " | ".join(", ".join(f"{v[f'{c}, {h}']:.3f}" for h in HOWS) for c in three_) for n, v in gone["sets"].items()]
    lines += ["", "above 0: the first is better; both scans. less bias by; gentler; " + "; ".join(show)] + [f"{k}: " + "; ".join(f3(v[c]) if c in v else "-" for c in ("less bias by", "gentler", *show)) for k, v in out["compared"].items()]
    lines += ["", "by tissue: whole / own variation   " + " | ".join(kinds)] + [f"{k}: " + " | ".join(f"{f3(v[f'whole, {g}'])} / {f3(v[f'own, {g}'])}" for g in kinds) for k, v in out["compared"].items()]
    lines += ["", "set | bias usual | gentler | " + " | ".join(show) + "   (R2 from T1, FLAIR, both)"]
    lines += [f"{n} | " + (f"{v['bias, usual']:.3f} | {v['bias, gentler']:.3f}" if "bias, usual" in v else "- | -") + " | " + " | ".join(", ".join(f"{v[f'{c}, {h}']:.3f}" if f"{c}, {h}" in v else "-" for h in HOWS) for c in show) for n, v in out["sets"].items()]
    lines += ["", "how well the scanner can be told, new people, balanced accuracy: T1, FLAIR, both (highest of 20 shuffles, both)"]
    lines += [f"{k}, {v['classes']} classes, {v['people']} people, chance {v['chance']:.2f}: " + "; ".join(f"{n} " + ", ".join(f"{w[h]:.2f}" for h in HOWS) + f" ({w['highest of 20 shuffles, both']:.2f})" for n, w in v["sets"].items()) for k, v in out["scanner"].items()]
    (O / "result.json").write_text(json.dumps(out, indent=1))
    (O / "result.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nRESULT DONE", flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("sets", "reads", "bias", "scanner", "result"))
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--old", type=Path)
    q.add_argument("--jobs", type=int, default=8)
    a = q.parse_args()
    K.free()
    a.o.mkdir(parents=True, exist_ok=True)
    import detail192   # so that workers load these functions by name

    getattr(detail192, a.what)(a)
