"""Stage 369 (rules: RULES.md, frozen before this code): do codes miss the APOE4 and amyloid differences because they don't hold the hippocampus's own part? Saved codes, nothing trained.

  python hip369.py load WORK --adni DIR ...      # cluster: stage 360's loader; per person, into the job's own temporary folder
  python hip369.py mock WORK --case even|shared|notspecial [--seed 0]    # made-up people in the same files
  python hip369.py run WORK RESULT.json --jobs 16 [--splits 10]   # readings (per person, stay in WORK), then differences, draws, resamples: totals only
  python hip369.py rule RESULT.json [--out TXT]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np

import adni360 as A
import core360 as M

SEEDS, HIP, NEAR = A.SEEDS, A.HIPPOCAMPUS, (3, 4)  # amygdala, entorhinal thickness
TUNED = "stage353/exports/adni_n4_96_uniform_lr3e4_predict0_c512_40k_j1p5_aerecon_scanonly_s{}_step40000.npz"
A.FILES["T2"] = {s: (TUNED.format(s), h) for s, h in zip(SEEDS, ("83002e4d6751", "216469a0f975", "7ffb52cc6255"))}
KINDS = ("C2", "R1", "C1", "A2", "T2", "A1", "P")
SAY = A.SAY | {"T2": "tuned autoencoder, 2 mm"}
DECIDE = {"C2|T1": "whole-brain contrastive, 2 mm, T1", "R1|both": "sixteen contrastive regions, 1 mm, both scans"}
MAIN, BESIDE = ("APOE4 carriers", "amyloid"), ("dementia", "older")
READERS, FOLDS, SPLITS, N = ("line", "curve"), 5, 10, 400
DRAWS, NOTHING, BOOT = 1000, 2000, 2000
D = A.D
NAMES, m = A.NAMES, len(A.NAMES)
TARGETS = NAMES + [f"own: {n}" for n in NAMES] + ["own and neighbours: hippocampus"]
OWN, NEIGH = m + HIP, 2 * m


def pack(work, table, names, trained, codes, scans, groups):
    """In place of adni360.save: the codes as they are, and their main components for stage 360's test of whole codes."""
    z, out = A.things(table, names), {}
    for (kind, s), code in codes.items():
        for scan, x in (("T1", code[0]), ("FLAIR", code[1]), ("both", np.hstack(code))):
            y, total, _ = M.turn(x)
            out[f"x_{kind}_{scan}_{s}"], out[f"y_{kind}_{scan}_{s}"], out[f"total_{kind}_{scan}_{s}"] = np.asarray(x, np.float32), y, total
    if scans is not None:
        for scan, parts in (("T1", ["T1"]), ("FLAIR", ["FLAIR"]), ("both", ["T1", "FLAIR"])):  # as adni360.save
            x = np.hstack([(scans[p][0] - scans[p][0].mean(0)) / np.sqrt(scans[p][0].var(0).sum() / 64) for p in parts])
            out[f"x_P_{scan}_0"], out[f"y_P_{scan}_0"], out[f"total_P_{scan}_0"] = x, x, float(x.shape[1])
    np.savez(Path(work) / "data.npz", z=z, own=A.own_parts(z), trained=trained, table=table, names=np.array(names), **{f"group_{k}": v for k, v in groups.items()}, **out)
    print("PACKED", len(z), "people,", len(names), "measures,", sum(k[:2] == "x_" for k in out), "codes", flush=True)


def load(a):
    A.save = pack
    A.load(a)


def mock(a):
    """Three made-up worlds with a known answer. The things are correlated about as on ADNI (the hippocampus's own part is about .3 of it)."""
    rng, n = np.random.default_rng([369, 9, a.seed]), 982
    deep = rng.normal(size=(n, 3))
    z = deep @ rng.normal(size=(3, m)) * 0.35 + rng.normal(size=(n, m))
    parts = {k: rng.normal(size=n) for k in ("own",)}
    z[:, HIP] = 0.45 * A.one_scale(z[:, [0, 1, 5, 6, 7, 8]].sum(1)) + 0.35 * A.one_scale(z[:, list(NEAR)].sum(1)) + 0.5 * parts["own"]
    cols = sorted({c.lstrip("-") for cs in A.THINGS.values() for c in cs})
    names, table = cols + [f"ST{900 + i}CV" for i in range(253 - len(cols))], rng.normal(size=(n, 253))
    for i, cs in enumerate(A.THINGS.values()):
        if i != m - 1:
            for c in cs:
                table[:, names.index(c)] = z[:, i]
    table[:, names.index("ST37SV")], table[:, names.index("ST96SV")] = z[:, 1] + 0.4 * z[:, m - 1], z[:, 1] - 0.4 * z[:, m - 1]
    table = A.one_scale(table)
    z = A.things(table, names)
    rest = z[:, HIP] - M.without(np.delete(z, (HIP, *NEAR), 1), z[:, HIP])[0]
    cause = A.one_scale(rest if a.case == "notspecial" else A.own_parts(z)[:, HIP])
    chance = lambda s, c: (rng.random(n) < 1 / (1 + np.exp(s * cause + c))).astype(float)  # noqa: E731
    s = 0.75 if a.case == "notspecial" else 1.25
    known = np.where(rng.random(n) < 0.81, 1.0, np.nan)
    age, male = 73 + 7 * rng.normal(size=n), (rng.random(n) < 0.5).astype(float)
    apoe, amyloid = chance(s, 0.4), chance(1.2 * s, 0.4)
    ill = np.where(rng.random(n) < 0.6, chance(s, 1.5), np.nan)
    codes = {}
    for kind in ("C2", "R1"):
        for r in SEEDS:
            two = []
            for _ in range(2):
                if a.case == "even":  # the volume, blurred, and things that have nothing to do with it
                    held = np.column_stack([A.one_scale(z[:, HIP] + (1.0 if kind == "C2" else 1.4) * rng.normal(size=n)), rng.normal(size=(n, 20))])
                else:  # everything but the hippocampus itself
                    held = np.delete(z, HIP, 1) + 0.5 * rng.normal(size=(n, m - 1))
                two.append(held @ rng.normal(size=(held.shape[1], 512)) + 0.3 * rng.normal(size=(n, 512)))
            codes[kind, r] = np.stack(two).astype(np.float32)
    pack(a.work, table, names, rng.random(n) < 0.72, codes, None, dict(age=age * known, male=male * known, apoe4=apoe * known, amyloid=amyloid * known, dementia=ill * known, protocol=male * known))


# --- the readings ------------------------------------------------------------------------------------------------------


def line(xf, xh, yf, turn):
    """Stage 360's straight line (core360.reads) on 128 main components; scale and components from the learning people only."""
    mean, sd = xf.mean(0), xf.std(0)
    if turn:
        keep = sd > 1e-9
        xf, xh = (xf[:, keep] - mean[keep]) / sd[keep], (xh[:, keep] - mean[keep]) / sd[keep]
        _, _, vt = np.linalg.svd(xf, full_matrices=False)
        xf, xh = xf @ vt[:M.KEEP].T, xh @ vt[:M.KEEP].T
    mx, my = xf.mean(0), yf.mean(0)
    u, s, vt = np.linalg.svd(xf - mx, full_matrices=False)
    c, best = u.T @ (yf - my), None
    for r in (s**2).sum() * M.RIDGES / 3:
        g = s**2 / (s**2 + r)
        loo = (((yf - my - u @ (g[:, None] * c)) / (1 - (u**2 @ g) - 1 / len(xf))[:, None]) ** 2).mean(0)
        coef = (s / (s**2 + r))[:, None] * c
        best = [loo, coef] if best is None else [np.where(loo < best[0], loo, best[0]), np.where(loo < best[0], coef, best[1])]
    return (xh - mx) @ (vt.T @ best[1]) + my


def curve(xf, xh, yf, widths):
    """The paper's usual curved reader, as stages 330 and 333 call it."""
    import code_to_code as T
    import plain317
    import score260
    import score305 as P

    P.block_kernel = plain317.block_kernel
    score260.CURRENT["label"] = "stage369"
    return P.predict_blocks(widths)(*T.standardize(xf, xh), yf)["kernel"]


def folds(split, n):
    return np.array_split(np.random.default_rng([369, 0, split]).permutation(n), FOLDS)


def targets():
    z, own = D["z"], D["own"]
    return np.column_stack([z, own, M.without(np.delete(z, (HIP, *NEAR), 1), z[:, HIP])[0]])


def reading(task):
    key, split, work = task
    x, y = np.asarray(D[f"x_{key}"], float), targets()
    n, plain = len(x), key[0] == "P"
    widths, out = [64 if plain else 32] * (x.shape[1] // (64 if plain else 32)), np.zeros((2, n, y.shape[1]))
    for h in folds(split, n):
        f = np.setdiff1d(np.arange(n), h)
        out[0][h], out[1][h] = line(x[f], x[h], y[f], not plain), curve(x[f], x[h], y[f], widths)
    np.save(Path(work) / f"read_{key}_{split}.npy", out)
    return key


# --- differences -------------------------------------------------------------------------------------------------------


def difference(y, t, cov):
    """(the group's coefficient, the spread left within the groups) of each column of y."""
    tt, yy = M.without(cov, t, y)
    b = tt @ yy / (tt @ tt)
    return b, np.sqrt(np.maximum((yy**2).sum(0) - b**2 * (tt @ tt), 0) / (len(t) - 2 - cov.shape[1]))


def split_up(z):
    """V in three parts that add up to it, and every measure's own part: columns rest, neighbours, own, then the twelve own parts. Lines fitted on the people given."""
    v = z[:, HIP] - z[:, HIP].mean()
    far, near = (M.without(np.delete(z, c, 1), v)[0] for c in ((HIP, *NEAR), HIP))
    return np.column_stack([v - far, far - near, near, A.own_parts(z)])


def noise_of(v, r):
    """The spread of the noise that gives V the reading's squared correlation: columns of r against the matching columns of v."""
    a, b = v - v.mean(0), r - r.mean(0)
    q = (a * b).sum(0) ** 2 / np.maximum((a**2).sum(0) * (b**2).sum(0), 1e-300)
    return np.sqrt(v.var(0) * (1 / np.clip(q, 1e-6, 1) - 1)), q


def keys():
    return [k[2:] for k in D if k.startswith("x_")]


def codes():
    out = {}
    for k in keys():
        kind, scan, r = k.split("_")
        out.setdefault(f"{kind}|{scan}", []).append(k)
    return out


def all_reads():
    """(keys, readers, people, targets)"""
    return D["reads"]


def group(name):
    rows, y, cov = A.group_of(name)
    return rows, y, cov


def picked(name):
    """Everything that is compared, per person: V's (12), the readings (keys x readers x 12), their own-part readings."""
    rows, y, cov = group(name)
    return rows, y, cov, D["reads"][:, :, rows]


def found_part(task):
    """Draws j0 to j1 of one comparison. shuffled: the groups shuffled among the people first, either direction counts."""
    name, j0, j1, shuffled = task
    rows, y, cov, r = picked(name)
    z, g = D["z"][rows], (MAIN + BESIDE).index(name)
    nk, nr = r.shape[:2]
    sign = np.sign(difference(z, y[rows], cov[rows])[0])
    sd = np.stack([np.stack([noise_of(z, r[k, q][:, :m])[0] for q in range(nr)]) for k in range(nk)])
    base = split_up(D["z"])[rows][:, :3]
    hit = {"V": np.zeros(m), "parts": np.zeros(3), "reading": np.zeros((nk, nr, m)), "copy": np.zeros((nk, nr, m)), "own reading": np.zeros((nk, nr, 2)), "whole": np.zeros(nk)}
    kept = []
    for j in range(j0, j1):
        rng = np.random.default_rng([369, 2 if shuffled else 1, g, j])
        t = y[rows]
        if shuffled:
            t = rng.permutation(t)
        k = rng.choice(len(rows), N, replace=False)
        c = cov[rows][k]
        labels = M.left_labels(rng, t[k], c)
        e = rng.normal(size=(N, m))
        kept.append((rows[k], e[:, HIP]))

        def test(x, way):
            q = labels @ M.without(c, x)[0]
            a = np.abs(q)
            yes = (a >= a[0] * (1 - 1e-9)).mean(0) <= M.LEVEL
            return yes if shuffled else yes & (np.sign(q[0]) == way)

        hit["V"] += test(z[k], sign)
        hit["parts"] += test(base[k], sign[HIP])
        x = r[:, :, k]
        hit["reading"] += test(x[..., :m].transpose(2, 0, 1, 3).reshape(N, -1), np.tile(sign, nk * nr)).reshape(nk, nr, m)
        hit["own reading"] += test(x[..., [OWN, NEIGH]].transpose(2, 0, 1, 3).reshape(N, -1), sign[HIP]).reshape(nk, nr, 2)
        hit["copy"] += test((z[k][:, None, None] + sd[None] * e[:, None, None]).reshape(N, -1), np.tile(sign, nk * nr)).reshape(nk, nr, m)
        if not shuffled:
            for i, key in enumerate(keys()):
                hit["whole"][i] += M.whole(M.without(c, D[f"y_{key}"][rows[k]])[0], labels, float(D[f"total_{key}"]))[0] <= M.LEVEL
    return name, shuffled, hit, kept


def measure(rows, y, cov, z, parts, r, sign):
    """Shares and sizes for the people in rows (a resample has some twice)."""
    t, c = y[rows], cov[rows]
    b, s = difference(z[rows], t, c)
    p, ps = difference(parts[rows], t, c)
    x = r[:, :, rows]
    nk, nr = x.shape[:2]
    rb, rs = difference(x.transpose(2, 0, 1, 3).reshape(len(rows), -1), t, c)
    d = (rb / rs).reshape(nk, nr, -1)
    noise, q = noise_of(np.broadcast_to(z[rows][:, None, None], (len(rows), nk, nr, m)), x[..., :m].transpose(2, 0, 1, 3))
    return {"share": p[:3] / b[HIP], "own share": p[3:] / b, "d V": sign * b / s, "d parts": sign[HIP] * p[:3] / ps[:3], "d reading": sign * d[..., :m], "d own reading": sign[HIP] * d[..., [OWN, NEIGH]],
            "d copy": sign * b / np.sqrt(s**2 + noise**2), "r2 corr": q}


def held(rows):
    """R2 of every target's reading, on the people in rows."""
    y, x = D["targets"][rows], D["reads"][:, :, rows]
    return 1 - ((y - x) ** 2).mean(2) / y.var(0)


def boot_part(task):
    """Resamples j0 to j1 (0 is everyone) of one comparison; None: how much the codes hold."""
    name, j0, j1, unseen = task
    n, out = len(D["z"]), []
    if name is not None:
        ok, y, cov = group(name)
        ok = np.isin(np.arange(n), ok) & (~D["trained"] if unseen else True)
        full = np.flatnonzero(np.isin(np.arange(n), group(name)[0]))
        sign = np.sign(difference(D["z"][full], y[full], cov[full])[0])
    for j in range(j0, j1):
        i = np.arange(n) if j == 0 else np.random.default_rng([369, 3, j]).integers(0, n, n)
        if name is None:
            out.append({"held": held(i[~D["trained"][i]] if unseen else i)})
            continue
        z = D["z"][i]
        use = np.flatnonzero(ok[i])
        out.append(measure(use, y[i], cov[i], z, split_up(z), D["reads"][:, :, i], sign))
    return name, unseen, j0, {k: np.array([o[k] for o in out]) for k in out[0]}


def pooled(work, tasks, jobs, what):
    from multiprocessing import get_context

    fn, t0, got = work, time.time(), []
    with get_context("fork").Pool(jobs) as pool:
        for i, x in enumerate(pool.imap_unordered(fn, tasks, chunksize=1)):
            got.append(x)
            if (i + 1) % 100 == 0 or i + 1 == len(tasks):
                print(f"  {what}: {i + 1} of {len(tasks)}, {time.time() - t0:.0f} s", flush=True)
    return got


def run(a):
    with np.load(Path(a.work) / "data.npz") as d:
        D.update({k: d[k] for k in d.files})
    splits, draws, nothing, boot = a.splits, DRAWS, NOTHING, BOOT
    ks, groups = keys(), MAIN + BESIDE
    todo = [(k, s, a.work) for k in ks for s in range(splits) if not (Path(a.work) / f"read_{k}_{s}.npy").exists()]
    todo.sort(key=lambda q: -D[f"x_{q[0]}"].shape[1])
    if todo:
        pooled(reading, todo, a.jobs, "readings")
    D["reads"] = np.stack([np.mean([np.load(Path(a.work) / f"read_{k}_{s}.npy") for s in range(splits)], 0) for k in ks])
    D["targets"] = targets()
    np.savez(Path(a.work) / "reads.npz", keys=ks, reads=D["reads"][..., HIP], splits=splits)
    step = lambda n, k: [(i, min(i + k, n)) for i in range(0, n, k)]  # noqa: E731
    out = {"people": len(D["z"]), "measures": len(D["names"]), "keys": ks, "codes": codes(), "splits": splits, "draws": draws, "unseen people": int((~D["trained"]).sum()), "groups": {}}
    hits = pooled(found_part, [(g, *q, False) for g in groups for q in step(draws, 20)] + [(g, *q, True) for g in MAIN for q in step(nothing, 100)], a.jobs, "draws")
    boots = pooled(boot_part, [(g, *q, u) for g in groups for u in (False, True) for q in step(boot + 1, 50)] + [(None, *q, u) for u in (False, True) for q in step(boot + 1, 50)], a.jobs, "resamples")
    by, draw = codes(), {}
    at = {c: [ks.index(k) for k in v] for c, v in by.items()}
    collect = lambda g, u: {k: np.concatenate([b[3][k] for b in sorted((b for b in boots if b[0] == g and b[1] == u), key=lambda b: b[2])]) for k in next(b for b in boots if b[0] == g)[3]}  # noqa: E731

    def ends(x):  # x[0]: everyone; the rest: resamples
        lo, hi = np.nanpercentile(x[1:], [2.5, 97.5], axis=0)
        return {"point": x[0].tolist(), "lo": lo.tolist(), "hi": hi.tolist()}

    hold = {u: collect(None, u)["held"] for u in (False, True)}  # (resamples, keys, readers, targets)
    out["held"] = {("unseen" if u else "all"): {c: ends(hold[u][:, i].mean(1)) for c, i in at.items()} for u in hold}
    out["held each run"] = {c: hold[False][0, i].tolist() for c, i in at.items()}
    reader = {c: hold[False][0, i][:, :, :m].mean(0).argmax(0) for c, i in at.items()}  # the one that reads the measure better in people left out
    out["reader"] = {c: [READERS[q] for q in v] for c, v in reader.items()}
    for g in groups:
        rows, y, _ = group(g)
        e = {"people": len(rows), "ones": int(y[rows].sum())}
        for shuffled in (False, True):
            part = [h for h in hits if h[0] == g and h[1] == shuffled]
            if not part:
                continue
            total = nothing if shuffled else draws
            f = {k: sum(h[2][k] for h in part) / total for k in part[0][2]}
            e["shuffled" if shuffled else "found"] = {"V": f["V"].tolist(), "parts": f["parts"].tolist()} | {k: {c: f[k][i].tolist() for c, i in at.items()} for k in ("reading", "copy", "own reading", "whole")}  # each run
            if not shuffled:
                kept = [q for h in sorted(part, key=lambda h: h[3][0][0][0]) for q in h[3]]
                draw[f"people_{g}"], draw[f"noise_{g}"] = np.array([q[0] for q in kept]), np.array([q[1] for q in kept])
        for u in (False, True):
            b = collect(g, u)
            s = {k: ends(b[k]) for k in ("share", "own share", "d V", "d parts")} | {k: {c: ends(b[k][:, i].mean(1)) for c, i in at.items()} for k in ("d reading", "d own reading", "d copy", "r2 corr")}
            s["gap"] = {c: ends((b["d copy"][:, i] - b["d reading"][:, i]).mean(1)) for c, i in at.items()}
            who = rows[~D["trained"][rows]] if u else rows
            e["unseen" if u else "all"] = s | {"people": len(who), "ones": int(y[who].sum())}
        out["groups"][g] = e
    np.savez(Path(a.work) / "draws.npz", **draw)
    Path(a.result).write_text(json.dumps(out, default=float))
    print("RUN DONE", flush=True)


# --- the rules ---------------------------------------------------------------------------------------------------------


def question1(d):
    own, both = [], []
    for g in MAIN:
        s = d["groups"][g]["all"]
        own.append((s["share"]["point"][2], s["share"]["lo"][2]))
        both.append((1 - s["share"]["point"][0], 1 - s["share"]["hi"][0]))  # own and neighbours: what is not rest
    good = lambda x: all(p >= 0.5 and lo > 0.25 for p, lo in x)  # noqa: E731
    return "SPECIAL TO THE HIPPOCAMPUS" if good(own) else "SPECIAL TO THE HIPPOCAMPUS AND ITS NEIGHBOURS" if good(both) else "NOT SPECIAL" if all(p < 0.25 for p, _ in both) else "MIXED"


def of_code(d, g, c, i=HIP):
    q, e = READERS.index(d["reader"][c][i]), d["groups"][g]
    pick = lambda x: tuple(x[k][q][i] for k in ("point", "lo", "hi"))  # noqa: E731
    f = lambda k: float(np.mean([r[q][i] for r in e["found"][k][c]]))  # noqa: E731
    return dict(reader=READERS[q], reading=pick(e["all"]["d reading"][c]), copy=pick(e["all"]["d copy"][c]), gap=pick(e["all"]["gap"][c]), corr=pick(e["all"]["r2 corr"][c]), found=f("reading"), found_copy=f("copy"),
                whole=float(np.mean(e["found"]["whole"][c])))


def question2(d, c):
    x = [of_code(d, g, c) for g in MAIN]
    if all(q["found"] < 0.5 and q["gap"][1] > 0 for q in x):
        return "NOT HELD"
    return "HELD BUT BURIED" if all(q["found"] >= q["found_copy"] - 0.10 - 1e-9 for q in x) else "PARTLY"


def checks(d):
    out = {f"1. {d['people']} people, {d['measures']} measures (code files: checked while loading)": (d["people"], d["measures"]) == (982, 253)}
    v = [d["groups"][g]["found"]["V"][HIP] for g in MAIN]
    out["2. V finds both in at least .97 of draws: " + ", ".join(f"{x:.3f}" for x in v)] = min(v) >= 0.97
    s = [r[READERS.index(d["reader"][c][HIP])][HIP] for g in MAIN for c in DECIDE for r in d["groups"][g]["shuffled"]["reading"][c]]
    out[f"3. groups shuffled: every reading that decides (each run) in .03 to .07: {min(s):.3f} to {max(s):.3f}"] = 0.03 <= min(s) and max(s) <= 0.07
    k = [of_code(d, g, c)["found_copy"] for c in DECIDE for g in MAIN]
    out["4. the noisy copies find both in at least .70: " + ", ".join(f"{x:.3f}" for x in k)] = min(k) >= 0.70
    p = max(abs(sum(d["groups"][g]["all"]["share"]["point"]) - 1) for g in MAIN)
    out[f"5. the parts add up (largest gap {p:.0e})"] = p < 1e-9
    return out


def rule(a):
    d, lines = json.loads(Path(a.result).read_text()), []
    say, span = lines.append, lambda x: f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]"
    three = lambda e, i: (e["point"][i], e["lo"][i], e["hi"][i])  # noqa: E731
    ch = checks(d)
    say("CHECKS (6: before the job; 7: the second count)")
    lines.extend(f"  {'passes' if v else 'FAILS '}  {k}" for k, v in ch.items())
    fine = all(ch.values())
    say("" if fine else "A CHECK FAILS: NO VERDICT")
    say("QUESTION 1. Where does the difference in hippocampus volume sit?" + (f"   VERDICT: {question1(d)}" if fine else ""))
    for g in MAIN:
        e = d["groups"][g]
        s = e["all"]["share"]
        say(f"  {g}: {e['people']} people, {e['ones']} in the group; V: d {span(three(e['all']['d V'], HIP))}, found {e['found']['V'][HIP]:.3f}")
        say("    share: " + "; ".join(f"{n} {span(three(s, i))}" for i, n in enumerate(("rest", "neighbours", "own"))) + f"; own and neighbours {span((1 - s['point'][0], 1 - s['hi'][0], 1 - s['lo'][0]))}")
        say("    each part alone: " + "; ".join(f"{n} d {e['all']['d parts']['point'][i]:+.3f} found {e['found']['parts'][i]:.3f}" for i, n in enumerate(("rest", "neighbours", "own"))))
    say("\nQUESTION 2. Does the code's own reading of the volume show it?")
    for c in list(DECIDE) + [c for c in d["codes"] if c not in DECIDE]:
        h, own = d["held"]["all"][c], d["reader"][c][HIP]
        q = READERS.index(own)
        kind, scan = c.split("|")
        say(f" {SAY[kind]}, {scan}{' (DECIDES)' if c in DECIDE else ''}: reads V at R2 line {h['point'][0][HIP]:.3f}, curve {h['point'][1][HIP]:.3f}; used: {own}" + (f"   VERDICT: {question2(d, c)}" if fine and c in DECIDE else ""))
        say("   holds " + "; ".join(f"{n}: line {h['point'][0][i]:+.3f} [{h['lo'][0][i]:+.3f}, {h['hi'][0][i]:+.3f}], curve {h['point'][1][i]:+.3f} [{h['lo'][1][i]:+.3f}, {h['hi'][1][i]:+.3f}]" for n, i in (("own", OWN), ("own and neighbours", NEIGH))))
        for g in MAIN:
            x, e = of_code(d, g, c), d["groups"][g]
            say(f"   {g:15s} reading d {span(x['reading'])} found {x['found']:.3f} | noisy copy (squared correlation {x['corr'][0]:.3f}) d {span(x['copy'])} found {x['found_copy']:.3f} | gap {span(x['gap'])} | whole code found {x['whole']:.3f}")
            say(f"   {'':15s} runs, found: " + " ".join(f"{r[q][HIP]:.3f}" for r in e["found"]["reading"][c]) + f" | other reader: d {e['all']['d reading'][c]['point'][1 - q][HIP]:+.3f} found {np.mean([r[1 - q][HIP] for r in e['found']['reading'][c]]):.3f}, copy {np.mean([r[1 - q][HIP] for r in e['found']['copy'][c]]):.3f}"
                f" | a reading learned on own: d {e['all']['d own reading'][c]['point'][q][0]:+.3f} found {np.mean([r[q][0] for r in e['found']['own reading'][c]]):.3f}; on own and neighbours: d {e['all']['d own reading'][c]['point'][q][1]:+.3f} found {np.mean([r[q][1] for r in e['found']['own reading'][c]]):.3f}")
    say(f"\nONLY PEOPLE NO NETWORK WAS TRAINED ON ({d['unseen people']})")
    for g in MAIN:
        e = d["groups"][g]["unseen"]
        say(f"  {g}: {e['people']} people, {e['ones']} in the group; V d {span(three(e['d V'], HIP))}; share own {span(three(e['share'], 2))}, neighbours {span(three(e['share'], 1))}")
        for c in DECIDE:
            if c in d["codes"]:
                q = READERS.index(d["reader"][c][HIP])
                p = lambda k: tuple(e[k][c][j][q][HIP] for j in ("point", "lo", "hi"))  # noqa: E731
                say(f"    {DECIDE[c]}: reading d {span(p('d reading'))}, copy d {span(p('d copy'))}, gap {span(p('gap'))}; holds own {d['held']['unseen'][c]['point'][q][OWN]:+.3f}, reads V {d['held']['unseen'][c]['point'][q][HIP]:.3f}")
    say("\nALL TWELVE MEASURES (the two codes that decide): V found | own part's share of the difference | then per code: R2, own part held, reading found / copy found, gap in d")
    for g in MAIN + BESIDE:
        e = d["groups"][g]
        say(f" {g} ({e['people']} people, {e['ones']} in the group)")
        for i, n in enumerate(NAMES):
            row = f"   {n:28s} d {e['all']['d V']['point'][i]:.2f} found {e['found']['V'][i]:.2f} | own {e['all']['own share']['point'][i]:+.2f}"
            for c in DECIDE:
                x, q = of_code(d, g, c, i), READERS.index(d["reader"][c][i])
                h = d["held"]["all"][c]["point"][q]
                row += f" | {c}: {h[i]:.2f}, {h[m + i]:+.2f}, {x['found']:.2f}/{x['found_copy']:.2f}, {span(x['gap'])}"
            say(row)
    text = "\n".join(lines) + "\n"
    if a.out:
        Path(a.out).write_text(text)
    print(text, end="", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("load")
    q.add_argument("work")
    for f in ("--adni", "--bank2", "--anchors", "--freesurfer", "--manifest"):
        q.add_argument(f, required=True)
    q = sub.add_parser("mock")
    q.add_argument("work"), q.add_argument("--case", choices=("even", "shared", "notspecial"), required=True), q.add_argument("--seed", type=int, default=0)
    q = sub.add_parser("run")
    q.add_argument("work"), q.add_argument("result"), q.add_argument("--jobs", type=int, default=16), q.add_argument("--splits", type=int, default=SPLITS)
    q = sub.add_parser("rule")
    q.add_argument("result"), q.add_argument("--out")
    a = p.parse_args()
    {"load": load, "mock": mock, "run": run, "rule": rule}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
