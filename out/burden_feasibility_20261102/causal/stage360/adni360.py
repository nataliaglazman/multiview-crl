"""Stage 360 on ADNI (rules: NOTES.md, written before any ADNI result): two groups of people differ in one thing. Does a whole code notice, and does it name the thing? Saved codes, nothing trained.

  python adni360.py load WORK --adni DIR [--freesurfer ...]   # cluster: codes, measures, groups and cubes of the scans, into the job's own temporary folder (per person; it goes with the job)
  python adni360.py mock WORK                                 # made-up people in the same files, for trying the program
  python adni360.py run WORK PARTS --jobs 16 [--quick]        # every part; a part that is there is kept. Counts and shares over people only
  python adni360.py join RESULT.json PARTS
  python adni360.py rule RESULT.json [--out TXT]
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np

import core360 as M

SEEDS, SCANS, REGIONS = ("42", "1", "2"), ("T1", "FLAIR", "both"), 16
TWO, ONE = "adni_n4_96_codebatch_predict0_c512_20k_j1p5_{}_scanonly_s{}_step20000.npz", "adni_n4_192_codebatch_predict0_c512_20k_j3_{}_scanonly_s{}_step{}.npz"
FILES = {  # under ADNI, with the first 12 characters of the checksum; every one at the end of its training
    "C2": {s: ("stage333/exports/" + TWO.format("aeenc", s), h) for s, h in zip(SEEDS, ("8f8d0ba8fc6c", "f0a165c58f89", "e36dc258eb2e"))},
    "A2": {s: ("stage344/exports/" + TWO.format("aerecon", s), h) for s, h in zip(SEEDS, ("803cb3936fd1", "3fd67c278a25", "09a1c980dd15"))},
    "C1": {s: ("stage276/exports/" + ONE.format("aeenc5", s, "20k"), h) for s, h in zip(SEEDS, ("e8bf61fdcb94", "6f381b40e77e", "b732de19d0fd"))},
    "A1": {s: ("stage344/exports/" + ONE.format("aerecon5", s, "20000"), h) for s, h in zip(SEEDS, ("5cc6881228cb", "87b7ac442339", "a7bf4a680348"))},
    "R1": {s: (f"stage330/joined/F16_s{s}.npz", h) for s, h in zip(SEEDS, ("8e14e1679c13", "728fb4f9e34c", "7fa6fdb5dec1"))},
}
SAY = {"C2": "contrastive, 2 mm", "A2": "autoencoder, 2 mm", "C1": "contrastive, 1 mm", "A1": "autoencoder, 1 mm", "R1": "16 regions together, 1 mm", "P": "plain main patterns of the scans", "L": "the twelve measures themselves",
       "U2": "contrastive, 2 mm, one unit at a time", "V2": "contrastive, 2 mm, one main component at a time", "X": "the scans, cube by cube", "F": "FreeSurfer's whole table", "H": "the hippocampus alone"}
both = lambda *n: [f"ST{i}" for i in n]  # noqa: E731
THINGS = {  # each the mean of these FreeSurfer measures, adjusted for head size and put on one scale; a minus sign: subtracted
    "brain volume": both("154SV", "152SV"), "ventricles": both("37SV", "96SV"), "hippocampus": both("29SV", "88SV"), "amygdala": both("12SV", "71SV"), "entorhinal thickness": both("24TA", "83TA"),
    "deep grey matter": both("61SV", "120SV", "53SV", "112SV", "16SV", "75SV", "42SV", "101SV"), "temporal thickness": both("32TA", "91TA", "40TA", "99TA", "58TA", "117TA", "26TA", "85TA"),
    "frontal thickness": both("56TA", "115TA", "55TA", "114TA", "15TA", "74TA"), "parietal thickness": both("57TA", "116TA", "31TA", "90TA", "59TA", "118TA", "52TA", "111TA"),
    "occipital thickness": both("35TA", "94TA", "23TA", "82TA", "38TA", "97TA", "48TA", "107TA"), "white matter lesions": both("128SV"), "left minus right ventricle": ["ST37SV", "-ST96SV"]}
NAMES, HIPPOCAMPUS = list(THINGS), 2
N, SIZES, TRIALS, NOTHING, SUBSETS, PART = 400, (200, 600), 400, 2000, 20, 0.8
FEW, UNSEEN = (50, 100, 200), {200: "people no network was trained on", 201: "people the networks were trained on"}
KINDS, MAIN = ("C2", "A2", "C1", "A1", "R1", "P"), ("C2", "A2", "P")
NEEDED, HALVES, FULL, FEWEST = (100, 150, 200, 300, 400), 200, 999, 40
SUBJECT = re.compile(rb"[0-9]{3}_S_[0-9]{3,5}")
SPLITS = ("train", "val", "test")


# --- what the test needs -----------------------------------------------------------------------------------------------


def one_scale(x):
    return (x - x.mean(0)) / (x.std(0) + 1e-12)


def things(table, names):
    at, z = {n: i for i, n in enumerate(names)}, one_scale(np.asarray(table, float))
    return one_scale(np.column_stack([np.mean([(-1 if c[0] == "-" else 1) * z[:, at[c.lstrip("-")]] for c in cs], axis=0) for cs in THINGS.values()]))


def own_parts(z):
    """Each thing minus its straight line on the other eleven."""
    return np.column_stack([M.without(np.delete(z, i, 1), z[:, i])[0] for i in range(z.shape[1])])


def export(adni, kind, seed):
    path, sha = FILES[kind][seed]
    f = Path(adni) / path
    if hashlib.sha256(f.read_bytes()).hexdigest()[:12] != sha:
        raise SystemExit(f"{path} is not the checked {sha}")
    with np.load(f) as d:
        return [d[f"ids_{s}"].astype(str) for s in SPLITS], np.concatenate([d[f"code_{s}"] for s in SPLITS], axis=1).astype(np.float32)


def scans_of(bank, rows):
    """For the people in rows (their place in train, val, test): each scan's 64 main patterns on the bank's stored basis, and its 8 mm cubes, both from stage 90's standardised scan."""
    import residual

    sample = np.asarray(np.load(f"{bank}/train_flair.npy", mmap_mode="r")[:200], dtype=np.float32)
    mask = (sample != 0).mean(0) >= 0.5
    part = np.add.reduceat(np.add.reduceat(np.add.reduceat(mask.astype(np.float32), range(0, 96, 4), 0), range(0, 96, 4), 1), range(0, 96, 4), 2)
    keep, out = part >= 32, {}
    for key, scan in (("t1", "T1"), ("flair", "FLAIR")):
        basis, comps, cubes = np.load(f"{bank}/basis_{key}.npz"), [], []
        mean, vectors = basis["mean"], basis["basis"]
        at, start = {}, 0
        images = [np.load(f"{bank}/{s}_{key}.npy", mmap_mode="r") for s in SPLITS]
        for im in images:
            at.update({start + i: (im, i) for i in range(len(im))})
            start += len(im)
        for r in rows:
            im, i = at[int(r)]
            x = residual.standard(np.asarray(im[i], dtype=np.float32), mask)
            comps.append(vectors.T @ (x - mean))
            full = np.zeros(mask.shape, np.float32)
            full[mask] = x
            cubes.append((np.add.reduceat(np.add.reduceat(np.add.reduceat(full, range(0, 96, 4), 0), range(0, 96, 4), 1), range(0, 96, 4), 2)[keep] / part[keep]))
        out[scan] = np.array(comps, dtype=float), np.array(cubes, dtype=np.float32)
        print(f"  scans: {len(rows)} {scan}, 64 main patterns and {int(keep.sum())} cubes each", flush=True)
    return out


def load(a):
    import adni_anchors as A
    import adni_audit as AU
    import adni_confounding as C
    import new_labels as NL
    import own_parts as O
    import shared_measures as SM

    adni, first, codes = Path(a.adni), None, {}
    for kind in FILES:
        for s in SEEDS:
            ids, code = export(adni, kind, s)
            first = first or ids
            if not all(np.array_equal(x, y) for x, y in zip(ids, first)):
                raise SystemExit(f"{kind}, run {s}: other people, or another order")
            if code.shape != (2, sum(map(len, ids)), 512) or not np.isfinite(code).all():
                raise SystemExit(f"{kind}, run {s}: {code.shape}")
            codes[kind, s] = code
    train, held = first[0], np.concatenate(first[1:])
    everyone = np.concatenate([train, held])
    values, near, _ = A.load_anchors(a.anchors, manifest=a.manifest)
    raw, cols, _ = SM.raw_measures(a.anchors, a.freesurfer)
    names, tr, he, x_tr, x_he, _, _ = O.table(raw, cols, train, held, {s for s in values if s in near})
    rows = np.concatenate([tr, len(train) + he])
    table = one_scale(np.vstack([x_tr, x_he]))
    if (len(rows), len(names)) != (982, 253):
        raise SystemExit(f"expected 982 people and 253 measures, got {len(rows)} and {len(names)}")
    who = everyone[rows]
    cov = C.covariates_tables(adni / "stage112b/demographics.csv", adni / "stage112b/apoe.csv", a.anchors)
    more, _, _ = NL.labels(adni / "stage173/tables", a.anchors, list(everyone), set(train))
    info, _ = AU.subjects(a.manifest, a.anchors)
    get = lambda f: np.array([f(s) for s in who], float)  # noqa: E731
    age, male, _, apoe = (get(lambda s, j=j: cov[s][j] if s in cov else np.nan) for j in range(4))
    group = np.array([(info.get(s, {}).get("diagnosis") or "").upper() for s in who])
    protocol = get(lambda s: float(info[s]["adni4_protocol"] == "ADNI4") if s in info else np.nan)
    amyloid = get(lambda s: more.get(s, {}).get("amyloid_positive", np.nan))
    ill = np.where(np.isin(group, ("AD", "DEMENTIA")), 1.0, np.where(group == "CN", 0.0, np.nan))
    scans = scans_of(a.bank2, rows)
    save(a.work, table, names, rows < len(train), {k: v[:, rows] for k, v in codes.items()}, scans, dict(age=age, male=male, apoe4=apoe, amyloid=amyloid, dementia=ill, protocol=protocol))
    kinds, n = np.unique(group, return_counts=True)
    print("LOADED", len(who), "people,", int((rows >= len(train)).sum()), "of them in no training; with age, sex and APOE4:", int(np.isfinite(age).sum()), "; APOE4 carriers:", int(np.nansum(apoe > 0)), "; amyloid known:",
          int(np.isfinite(amyloid).sum()), "positive:", int(np.nansum(amyloid)), "; diagnosis:", dict(zip(kinds.tolist(), n.tolist())), "; ADNI4 protocol:", int(np.nansum(protocol)), flush=True)


def save(work, table, names, trained, codes, scans, groups):
    """Codes as main components (no group used), and what the unit search and the regions need."""
    z, out = things(table, names), {}
    held = {}
    for (kind, s), code in codes.items():
        for scan, x in (("T1", code[0]), ("FLAIR", code[1]), ("both", np.hstack(code))):
            y, total, share = M.turn(x)
            out[f"y_{kind}_{scan}_{s}"], out[f"total_{kind}_{scan}_{s}"], held[f"{kind}_{scan}_{s}"] = y, total, share
        if kind == "C2":
            for scan, x in (("T1", code[0]), ("FLAIR", code[1]), ("both", np.hstack(code))):
                out[f"units_U2_{scan}_{s}"] = M.scale(x).astype(np.float32)
                out[f"units_V2_{scan}_{s}"] = M.scale(out[f"y_C2_{scan}_{s}"][:, :64]).astype(np.float32)
        if kind == "R1":
            for scan, x in (("T1", code[0]), ("FLAIR", code[1]), ("both", None)):
                blocks = [np.split(M.scale(c) if c.std(0).min() > 1e-9 else one_scale(c), REGIONS, 1) for c in (code if x is None else [x])]
                out[f"regions_{scan}_{s}"] = np.stack([np.hstack(b) for b in zip(*blocks)], 1).astype(np.float32)
    for scan, parts in (("T1", ["T1"]), ("FLAIR", ["FLAIR"]), ("both", ["T1", "FLAIR"])):
        x = np.hstack([(scans[p][0] - scans[p][0].mean(0)) / np.sqrt(scans[p][0].var(0).sum() / 64) for p in parts])  # their own spread within a scan (better than one scale in simulation), the two scans weigh the same
        out[f"y_P_{scan}_0"], out[f"total_P_{scan}_0"] = x, float(x.shape[1])
        out[f"cubes_{scan}"] = np.hstack([one_scale(scans[p][1]) for p in parts]).astype(np.float32)
    y, total, _ = M.turn(table)
    np.savez(Path(work) / "data.npz", z=z, own=own_parts(z), names=NAMES, trained=trained, table=table, y_L_T1_0=z, total_L_T1_0=float(z.shape[1]), y_F_T1_0=y, total_F_T1_0=total,
             **{f"group_{k}": v for k, v in groups.items()}, **out)
    (Path(work) / "kept.json").write_text(json.dumps(held))
    print("  each thing's own part, share of its spread:", dict(zip(NAMES, own_parts(z).var(0).round(2).tolist())), flush=True)
    print("  share of a code's spread in its first 128 components: lowest %.2f, highest %.2f" % (min(held.values()), max(held.values())), flush=True)


def mock(a):
    """Made-up people: twelve correlated things, codes that hold part of them, T1-only and FLAIR-only noise."""
    rng, n, cols = np.random.default_rng(360), 982, sorted({c.lstrip("-") for cs in THINGS.values() for c in cs})
    names = cols + [f"ST{900 + i}CV" for i in range(253 - len(cols))]
    deep = rng.normal(size=(n, 20))
    table = deep @ (rng.normal(size=(20, 253)) * np.r_[1.5, np.ones(19)][:, None]) / 5 + 0.6 * rng.normal(size=(n, 253))
    hidden = {k: rng.normal(size=(20, 512)) * np.r_[np.full(8, 1.0), np.full(12, {"C2": 0.5, "C1": 0.5, "R1": 0.6, "A2": 0.3, "A1": 0.3}[k])][:, None] for k in FILES}
    codes = {(k, s): np.stack([np.tanh(deep @ hidden[k] / 5 + 0.3 * rng.normal(size=(n, 30)) @ rng.normal(size=(30, 512)) / 5) + 0.3 * rng.normal(size=(n, 512)) for _ in range(2)]).astype(np.float32) for k in FILES for s in SEEDS}
    scans = {v: (deep @ rng.normal(size=(20, 64)) * np.linspace(2, 0.2, 64) + rng.normal(size=(n, 64)), (deep @ rng.normal(size=(20, 2500)) / 9 + rng.normal(size=(n, 2500))).astype(np.float32)) for v in ("T1", "FLAIR")}
    z = things(table, names)
    known = np.where(rng.random(n) < 0.8, 1.0, np.nan)
    age, male, apoe = 73 + 7 * rng.normal(size=n) - 2 * z[:, 0], (rng.random(n) < 0.5).astype(float), rng.binomial(2, 0.25, n).astype(float)
    amyloid = (rng.random(n) < 1 / (1 + np.exp(-(0.8 * own_parts(z)[:, HIPPOCAMPUS] + 0.05 * (age - 73))))).astype(float)
    ill = np.where(z[:, HIPPOCAMPUS] + rng.normal(size=n) < -0.8, 1.0, np.where(rng.random(n) < 0.6, 0.0, np.nan))
    save(a.work, one_scale(table), names, rng.random(n) < 0.72, codes, scans, dict(age=age * known, male=male * known, apoe4=apoe * known, amyloid=amyloid * known, dementia=ill * known, protocol=(rng.random(n) < 0.3).astype(float) * known))


# --- the parts ----------------------------------------------------------------------------------------------------------

D = {}


def runs(kind):
    return SEEDS if kind in FILES else ("0",)


def subset(s, n):
    return np.arange(n) if s == 0 else np.sort(np.random.default_rng([360, 1, s]).choice(n, round(PART * n), replace=False))


class Code:
    """One code of one run on a pool of people, with the sums that make its looks quick to learn for any trial."""

    def __init__(self, key, pool, z):
        self.y, self.total = D[f"y_{key}"], float(D[f"total_{key}"])
        self.a = np.column_stack([z, np.ones(len(z))])
        self.aa, self.ay = self.a[pool].T @ self.a[pool], self.a[pool].T @ self.y[pool]

    def looks(self, k):
        a = self.a[k]
        return np.linalg.solve(self.aa - a.T @ a, self.ay - a.T @ self.y[k])[:-1]


def trials(task):
    """One changed thing (or nothing, the last), on everyone or on 80% of the people. Counts for every code: found; found and named; beyond the list (the thing on it, the thing off it); the names given; the clearest region."""
    i, s, n, times, full = task
    z, own, m = D["z"], D["own"], len(NAMES)
    pool, nothing = subset(s if s not in UNSEEN else 0, len(z)), i == m
    who = pool if s not in UNSEEN else np.flatnonzero(D["trained"] == (s == 201))
    kinds = [(k, v) for k in (KINDS if full else MAIN) for v in SCANS] + [("L", "T1")]
    codes = {(k, v, r): Code(f"{k}_{v}_{r}", pool, z) for k, v in kinds for r in runs(k)}
    count = {c: np.zeros(4) for c in codes}
    said = {c: np.zeros(m + 1, int) for c in codes}
    single = {(k, v, r): np.zeros(2) for k in ("U2", "V2") for v in SCANS for r in SEEDS}
    cube, listed = {v: np.zeros(2) for v in SCANS}, np.zeros(2)
    few = {(k, "T1", r): np.zeros(len(FEW)) for k in MAIN for r in runs(k)} if full else {}
    where = {(v, r): np.zeros((2, REGIONS)) for v in SCANS for r in SEEDS}
    rest = [j for j in range(m) if j != i]
    for j in range(times):
        rng = np.random.default_rng([360, 2, i, s, n, j])
        k, t = M.draw(rng, own[:, i] if not nothing else rng.normal(size=len(z)), who, n, 0.0 if nothing else 1.0)
        labels, out = M.shuffled(rng, t), np.setdiff1d(pool, k)
        order = rng.permutation(len(out))
        left = {q: (z[k][:, cols], M.left_labels(rng, t, z[k][:, cols])) for q, cols in ((2, list(range(m))), (3, rest)) if full or q == 3}
        for c, code in codes.items():
            x, name = code.y[k], m
            p, w, v, d = M.whole(x, labels, code.total)
            if p <= M.LEVEL:
                name = int(np.abs(M.fits(code.looks(k), w, v, d)).argmax())
                for q, labelled in enumerate(FEW if c in few else ()):
                    few[c][q] += np.abs(M.fits(M.looks(z[out[order[:labelled]]], code.y[out[order[:labelled]]]), w, v, d)).argmax() == i
            said[c][name] += 1
            count[c][:2] += p <= M.LEVEL, name == i
            if c[0] != "L":
                for q, (cov, lab) in left.items():
                    count[c][q] += M.whole(M.without(cov, x)[0], lab, code.total)[0] <= M.LEVEL
        for (kind, v, r), got in single.items():
            u = D[f"units_{kind}_{v}_{r}"]
            e = M.unit(u[k], t)
            got += e is not None, e is not None and M.follows(z[out], u[out, e]) == i
        if full:
            for v in SCANS:
                p, e = M.cubes(D[f"cubes_{v}"][k], labels)
                cube[v] += p <= M.LEVEL, p <= M.LEVEL and M.follows(z[out], D[f"cubes_{v}"][out, e]) == i
                for r in SEEDS:
                    blocks = D[f"regions_{v}_{r}"]
                    z0, worst = regions(blocks[k], labels)
                    where[v, r][0, z0.argmax()] += 1
                    where[v, r][1] += z0 > worst
            for q, cols in ((0, list(range(m))), (1, rest)):
                e = M.unit(z[k][:, cols], t)
                listed[q] += e is not None
    f = lambda d: {"|".join(map(str, c)): (v / times).tolist() for c, v in d.items()}  # noqa: E731
    return dict(thing=i, subset=s, n=n, trials=times, count=f(count), said=f(said), single=f(single), few=f(few), cube=f({(v,): x for v, x in cube.items()}), where=f(where), listed=(listed / times).tolist())


def regions(blocks, labels):
    """(how far each region stands out, the 5% line for the clearest of 16 in shuffled groups)."""
    out = []
    for g in range(blocks.shape[1]):
        x = blocks[:, g].astype(float)
        x = x - x.mean(0)
        lam, v = np.linalg.eigh(x.T @ x / len(x))
        q = ((labels @ x) @ v) ** 2 @ (1 / (np.maximum(lam, 0) + 0.05))
        out.append((q - q.mean()) / q.std())
    out = np.array(out)
    return out[:, 0], float(np.sort(out.max(0))[-int(np.ceil(M.LEVEL * out.shape[1]))])


GROUPS = {"APOE4 carriers": ("apoe4", ("age", "male")), "amyloid": ("amyloid", ("age", "male", "apoe4")), "dementia": ("dementia", ("age", "male")), "older": ("age", ("male",)), "ADNI4 protocol": ("protocol", ("age", "male", "apoe4"))}


def group_of(name):
    """(people, group, what it is adjusted for)."""
    what, given = GROUPS[name]
    y, cov = D[f"group_{what}"].copy(), np.column_stack([D[f"group_{g}"] for g in given])
    ok = np.isfinite(y) & np.isfinite(cov).all(1)
    y = (y > np.median(y[ok])).astype(float) if what == "age" else (y > 0).astype(float)
    return np.flatnonzero(ok), y, cov


def nature(task):
    """Groups that nature or illness made. For one code: the chance of such a difference on everyone; what it is called and which way it goes; what is left beyond the list and beyond FreeSurfer's whole table;
    how often it is found with fewer people; and, with one half of the people looking and the other half naming, how often each name comes up."""
    name, kind, v, r, quick = task
    rows, y, cov = group_of(name)
    z, m = D["z"], len(NAMES)
    out, t = dict(group=name, code=f"{kind}|{v}|{r}", people=len(rows), ones=int(y[rows].sum())), y[rows]
    if min(t.sum(), (1 - t).sum()) < FEWEST:
        return out | {"too few": True}
    rng = np.random.default_rng([361, list(GROUPS).index(name)])
    hippo = kind == "H"
    if kind not in ("U2", "V2", "X"):
        x, total = (z[:, [HIPPOCAMPUS]], 1.0) if hippo else (D[f"y_{kind}_{v}_{r}"], float(D[f"total_{kind}_{v}_{r}"]))
    old, M.SHUFFLES = M.SHUFFLES, 199 if quick else FULL

    def test(k, given):
        if kind == "X":
            c, lab = M.without(given, D[f"cubes_{v}"][k])[0], M.left_labels(rng, y[k], given)
            return M.cubes(c, lab)[0], None
        if kind in ("U2", "V2"):
            u, tt = M.without(given, D[f"units_{kind}_{v}_{r}"][k])[0], y[k]
            return (0.0, None) if M.unit(u, tt) is not None else (1.0, None)
        p, w, b, d = M.whole(M.without(given, x[k])[0], M.left_labels(rng, y[k], given), total)
        return p, (w, b, d)

    out["p"], how = test(rows, cov[rows])
    if how is not None and not hippo:
        b = M.looks(z[rows], x[rows], np.column_stack([cov[rows], t]))
        fit = M.fits(b, *how)
        out["fits"], out["name"] = fit.tolist(), NAMES[int(np.abs(fit).argmax())]
        if kind not in ("L", "F"):
            out["beyond the list"] = test(rows, np.column_stack([cov[rows], z[rows]]))[0]
            out["beyond FreeSurfer"] = test(rows, np.column_stack([cov[rows], D["table"][rows]]))[0]
    M.SHUFFLES = 199
    draws = 20 if quick else HALVES
    needed = {}
    for n in [q for q in NEEDED if q <= 0.8 * len(rows)]:
        hit = 0
        for _ in range(draws):
            k = rng.choice(rows, n, replace=False)
            hit += test(k, cov[k])[0] <= M.LEVEL
        needed[str(n)] = hit / draws
    out["found with"] = needed
    if how is not None and not hippo:
        said = np.zeros(m + 1, int)
        for _ in range(draws):
            k = rng.choice(rows, len(rows) // 2, replace=False)
            rest = np.setdiff1d(rows, k)
            p, how = test(k, cov[k])
            said[int(np.abs(M.fits(M.looks(z[rest], x[rest], np.column_stack([cov[rest], y[rest]])), *how)).argmax()) if p <= M.LEVEL else m] += 1
        out["names in halves"] = (said / draws).tolist()
    M.SHUFFLES = old
    return out


def nature_where(task):
    """The 16 regions one at a time, on everyone: which stand out, after correcting for sixteen."""
    name, v, r, quick = task
    rows, y, cov = group_of(name)
    if min(y[rows].sum(), (1 - y[rows]).sum()) < FEWEST:
        return dict(group=name, scan=v, run=r, stands_out=[0.0] * REGIONS, line=0.0)
    rng = np.random.default_rng([362, list(GROUPS).index(name)])
    old, M.SHUFFLES = M.SHUFFLES, 199 if quick else FULL
    b = D[f"regions_{v}_{r}"][rows].astype(float)
    left = np.stack([M.without(cov[rows], b[:, g])[0] for g in range(REGIONS)], 1)
    z0, line = regions(left, M.left_labels(rng, y[rows], cov[rows]))
    M.SHUFFLES = old
    return dict(group=name, scan=v, run=r, stands_out=z0.tolist(), line=line)


def held(task):
    """How much of each thing's own part a straight line on the code explains, in people left out."""
    kind, v, r = task
    return dict(code=f"{kind}|{v}|{r}", own=M.reads(D[f"y_{kind}_{v}_{r}"], D["own"]).tolist(), whole=M.reads(D[f"y_{kind}_{v}_{r}"], D["z"]).tolist())


def tasks(quick):
    t, no, m = (8, 40, len(NAMES)) if quick else (TRIALS, NOTHING, len(NAMES))
    out = {}
    for i in range(m):
        out[f"trials_{i}_0_{N}"] = trials, (i, 0, N, t, True)
        for n in SIZES:
            out[f"trials_{i}_0_{n}"] = trials, (i, 0, n, t, False)
        for s in UNSEEN:
            out[f"trials_{i}_{s}_200"] = trials, (i, s, 200, t, False)
        for s in range(1, (2 if quick else SUBSETS) + 1):
            out[f"trials_{i}_{s}_{N}"] = trials, (i, s, N, t, False)
    for b in range(1 if quick else 10):  # nothing differs: ten parts, each with its own people
        out[f"trials_{m}_{100 + b}_{N}"] = nothing_part, (m, 100 + b, N, no // (1 if quick else 10), True)
    for g in GROUPS:
        for k in KINDS + ("L", "F", "H", "U2", "V2", "X"):
            for v in SCANS if k not in ("L", "F", "H") else ("T1",):
                for r in SEEDS if k in ("U2", "V2") else runs(k):
                    out[f"nature_{list(GROUPS).index(g)}_{k}_{v}_{r}"] = nature, (g, k, v, r, quick)
        for v in SCANS:
            for r in SEEDS:
                out[f"where_{list(GROUPS).index(g)}_{v}_{r}"] = nature_where, (g, v, r, quick)
    for k in KINDS:
        for v in SCANS:
            for r in runs(k):
                out[f"held_{k}_{v}_{r}"] = held, (k, v, r)
    return out


def nothing_part(task):
    i, b, n, times, full = task
    global subset
    keep, subset = subset, lambda s, size: np.arange(size)
    try:
        return trials((i, b, n, times, full))
    finally:
        subset = keep


def one(job):
    f, (work, args), parts = job
    path = Path(parts) / f"{f}.json"
    if path.exists():
        return f, 0.0
    t0 = time.time()
    got = work(args)
    tmp = path.with_name(f".{path.name}.{os.getpid()}")
    tmp.write_text(json.dumps(got, default=float))
    tmp.rename(path)
    return f, time.time() - t0


def run(a):
    from multiprocessing import get_context

    with np.load(Path(a.work) / "data.npz") as d:
        D.update({k: d[k] for k in d.files})
    Path(a.parts).mkdir(parents=True, exist_ok=True)
    jobs = [(f, w, a.parts) for f, w in tasks(a.quick).items()]
    jobs.sort(key=lambda j: (not j[0].startswith("trials_12"), not (j[0].startswith("trials") and j[0].split("_")[2] == "0"), j[0]))  # the checks first, then the main table
    print(f"{len(jobs)} parts, {a.jobs} at a time", flush=True)
    t0, done = time.time(), 0
    with get_context("fork").Pool(a.jobs) as pool:
        for f, sec in pool.imap_unordered(one, jobs):
            done += 1
            if done % 25 == 0 or done == len(jobs) or sec > 600:
                print(f"  {done} of {len(jobs)} parts, {time.time() - t0:.0f} s (the last: {f}, {sec:.0f} s)", flush=True)
    print("RUN DONE", flush=True)


# --- the result ----------------------------------------------------------------------------------------------------------


def join(a):
    parts = {p.stem: json.loads(p.read_text()) for p in sorted(Path(a.parts).glob("*.json"))}
    missing = [f for f in tasks(a.quick) if f not in parts]
    if missing:
        raise SystemExit(f"{len(missing)} parts are missing, the first: {missing[0]}")
    m, get = len(NAMES), {}
    for f, p in parts.items():
        if f.startswith("trials"):
            get.setdefault((p["subset"], p["n"]), {})[p["thing"], p["subset"]] = p
    out = {"things": NAMES, "quick": a.quick, "made up": {}, "nature": [p for f, p in parts.items() if f.startswith("nature")], "nature where": [p for f, p in parts.items() if f.startswith("where")],
           "held": {p["code"]: {"own": p["own"], "whole": p["whole"]} for f, p in parts.items() if f.startswith("held")}}
    none = [p for f, p in parts.items() if f.startswith(f"trials_{m}_")]
    out["nothing"] = {"trials": sum(p["trials"] for p in none)} | {k: {c: np.mean([p[k][c] for p in none], 0).tolist() for c in none[0][k]} for k in ("count", "single", "cube")} | {
        "where": {c: np.mean([p["where"][c] for p in none], 0).tolist() for c in none[0]["where"]}}
    for (s, n), ps in get.items():
        if s >= 100 and s not in UNSEEN:
            continue
        ps = [ps[i, s] for i in range(m)]
        out["made up"][f"{s}|{n}"] = {k: {c: [p[k][c] for p in ps] for c in ps[0][k]} for k in ("count", "single", "cube", "where", "said", "few")} | {"listed": [p["listed"] for p in ps]}
    Path(a.result).write_text(json.dumps(out, default=float))
    print("JOINED", len(parts), "parts", flush=True)


def per_run(block, code, what):
    """(runs,) mean over the twelve things of one column: 0 found, 1 found and named, 2 beyond the list with the thing on it, 3 with it off."""
    kind, scan = code
    table = block["single"] if kind in ("U2", "V2") else block["count"]
    return np.array([np.mean([row[what] for row in table[f"{kind}|{scan}|{r}"]]) for r in (SEEDS if kind in ("U2", "V2") else runs(kind))])


def interval(d, one_code, other=None, what=1):
    """The mean of the runs with a 95% interval: people from subsets of 80% (twice their spread), runs by their own spread, t by Satterthwaite (stage 344's ends_graph)."""
    from scipy.stats import t

    def value(s):
        x = per_run(d["made up"][f"{s}|{N}"], one_code, what)
        return x - per_run(d["made up"][f"{s}|{N}"], other, what) if other else x

    x, sub = value(0), np.array([value(s).mean() for s in range(1, SUBSETS + 1) if f"{s}|{N}" in d["made up"]])
    people, spread = (2 * sub.std()) ** 2, x.var(ddof=1) / len(x) if len(x) > 1 else 0.0
    df = (people + spread) ** 2 / (spread**2 / (len(x) - 1)) if spread > 0 else np.inf
    half = float(t.ppf(0.975, df) * np.sqrt(people + spread))
    return float(x.mean()), float(x.mean()) - half, float(x.mean()) + half


def chance(parts, key):
    return "/".join("%.3f" % p[key] for p in parts)


def rule(a):
    d = json.loads(Path(a.result).read_text())
    main, none, lines = d["made up"][f"0|{N}"], d["nothing"], []
    say = lines.append
    # the checks
    calls = {f"{SAY[c.split('|')[0]]}, {c.split('|')[1]}": [] for c in none["count"]}
    for c, v in none["count"].items():
        calls[f"{SAY[c.split('|')[0]]}, {c.split('|')[1]}"].append(v[0])
    calls = {k: float(np.mean(v)) for k, v in calls.items()}
    singles = max(np.mean([none["single"][f"{k}|{v}|{r}"][0] for r in SEEDS]) for k in ("U2", "V2") for v in SCANS)
    listed = float(np.mean([row[1] for row in main["count"]["L|T1|0"]]))
    on = {v: float(np.mean([per_run(main, (k, v), 2).mean() for k in ("C2", "A2")])) for v in SCANS}
    checks = {f"nothing differs, {none['trials']} trials: every whole code finds a change in 3 to 7% (lowest {min(calls.values()):.3f}, highest {max(calls.values()):.3f})": all(0.03 <= v <= 0.07 for v in calls.values()),
              f"the unit search and the cubes at most 7% (highest {max(singles, *(v[0] for v in none['cube'].values())):.3f})": max(singles, *(v[0] for v in none["cube"].values())) <= 0.07,
              f"the twelve measures themselves name the change in at least 90% ({listed:.3f})": listed >= 0.90}
    say("CHECKS")
    lines.extend(f"  {'passes' if v else 'FAILS '}  {k}" for k, v in checks.items())
    fine = all(checks.values())
    if not fine:
        say("A CHECK FAILS: NO VERDICT")
    say(f"\nQUESTION 1. Found AND named right, mean over the twelve things ({N} people a trial, {TRIALS} trials a thing)")
    best = max(("U2", "V2"), key=lambda k: per_run(main, (k, "T1"), 1).mean())
    for v in SCANS:
        for k in ("C2", "A2", "P", best):
            x = interval(d, (k, v))
            say(f"  {v:5s} {SAY[k]:52s} {x[0]:.3f} [{x[1]:.3f}, {x[2]:.3f}]   lowest thing {min(np.mean([[row[1] for row in (main['single'] if k in ('U2', 'V2') else main['count'])[f'{k}|{v}|{r}']] for r in (SEEDS if k in ('U2', 'V2') else runs(k))], 0)):.2f}")
        for k in ("A2", "P", best):
            x = interval(d, ("C2", v), (k, v))
            say(f"  {v:5s}   contrastive ahead of {SAY[k]:46s} {x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]")
    level = interval(d, ("C2", "T1"))[0]
    gaps = {k: interval(d, ("C2", "T1"), (k, "T1")) for k in ("A2", "P", best)}
    if fine:
        if level >= 0.5 and all(g[0] >= 0.10 and g[1] > 0 for g in gaps.values()):
            word = "WORTH BUILDING THE PAPER ON"
        elif level < 1 / 3 or any(g[0] <= 0 for g in gaps.values()):
            word = "NOT WORTH IT"
        else:
            word = "IN BETWEEN: a section, not the main story"
        say(f"  VERDICT (T1): {word}")
        two = interval(d, ("C2", "both"), ("A2", "both"))
        say(f"  With both scans the lead over the autoencoder {'holds' if two[1] > 0 else 'is NOT shown: the story must say it is for one scan'}")
    say("\nQUESTION 2. The changed thing is NOT on the list: how often is a difference beyond the list found?")
    for v in SCANS:
        for k in ("C2", "A2", "P"):
            x = interval(d, (k, v), None, 3)
            say(f"  {v:5s} {SAY[k]:52s} {x[0]:.3f} [{x[1]:.3f}, {x[2]:.3f}]   false alarms when it IS on the list {per_run(main, (k, v), 2).mean():.3f}")
        x = interval(d, ("C2", v), ("A2", v), 3)
        say(f"  {v:5s}   contrastive ahead of the autoencoder {x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]")
    say(f"  testing the other eleven measures instead: {np.mean([row[1] for row in main['listed']]):.3f}")
    if fine:
        x = interval(d, ("C2", "T1"), None, 3)[0]
        say(f"  QUESTION 2 (T1): {'YES' if x >= 0.5 and per_run(main, ('C2', 'T1'), 2).mean() <= 0.08 else 'NO'}")
    say("\nEACH THING (T1, mean of the runs): found / found and named right / beyond the list when it's off it")
    say(f"  {'':28s}" + "".join(f"{k:>18s}" for k in ("C2", "A2", "C1", "A1", "R1", "P", best, "cubes", "L")))
    for i, name in enumerate(NAMES):
        cells = []
        for k in ("C2", "A2", "C1", "A1", "R1", "P"):
            q = np.mean([main["count"][f"{k}|T1|{r}"][i] for r in runs(k)], 0)
            cells.append(f"{q[0]:.2f}/{q[1]:.2f}/{q[3]:.2f}")
        q = np.mean([main["single"][f"{best}|T1|{r}"][i] for r in SEEDS], 0)
        cells += [f"{q[0]:.2f}/{q[1]:.2f}", "{:.2f}/{:.2f}".format(*main["cube"]["T1"][i]), "{:.2f}/{:.2f}".format(*main["count"]["L|T1|0"][i][:2])]
        say(f"  {name:28s}" + "".join(f"{c:>18s}" for c in cells))
    say("\nMEAN OVER THE TWELVE: found / found and named right / beyond the list when it's off it")
    for v in SCANS:
        for k in KINDS + ("U2", "V2"):
            q = [per_run(main, (k, v), w).mean() for w in ((0, 1) if k in ("U2", "V2") else (0, 1, 3))]
            say(f"  {v:5s} {SAY[k]:52s} " + " / ".join(f"{x:.3f}" for x in q))
        q = np.mean(main["cube"][v], 0)
        say(f"  {v:5s} {SAY['X']:52s} {q[0]:.3f} / {q[1]:.3f}")
    say("\nOTHER TRIAL SIZES (T1): found and named right")
    for n in SIZES:
        say(f"  {n} people: " + "; ".join(f"{SAY[k]} {per_run(d['made up'][f'0|{n}'], (k, 'T1'), 1).mean():.3f}" for k in ("C2", "A2", "P", best)))
    for s, what in UNSEEN.items():
        say(f"  200 people, {what}: " + "; ".join(f"{SAY[k]} {per_run(d['made up'][f'{s}|200'], (k, 'T1'), 1).mean():.3f}" for k in ("C2", "A2", "P", best)))
    say(f"\nLOOKS LEARNED IN FEWER PEOPLE (T1, {N} people a trial): found and named right with {', '.join(map(str, FEW))} labelled people outside the trial, and with all of them")
    for k in MAIN:
        q = np.mean([np.mean(main["few"][f"{k}|T1|{r}"], 0) for r in runs(k)], 0)
        say(f"  {SAY[k]:52s} " + " / ".join(f"{x:.3f}" for x in q) + f" / {per_run(main, (k, 'T1'), 1).mean():.3f}")
    say("\nHOW MUCH OF A THING'S OWN PART A CODE HOLDS (straight line, people left out; mean of the runs), T1 / FLAIR / both")
    for i, name in enumerate(NAMES):
        say(f"  {name:28s}" + "".join(f"{k}: " + "/".join(f"{np.mean([d['held'][f'{k}|{v}|{r}']['own'][i] for r in runs(k)]):.2f}" for v in SCANS) + "   " for k in KINDS))
    say("\nQUESTION 3 (described). Groups that nature or illness made")
    for g in GROUPS:
        ps = {p["code"]: p for p in d["nature"] if p["group"] == g}
        first = next(iter(ps.values()))
        if first.get("too few"):
            say(f" {g}: too few people ({first['ones']} of {first['people']})")
            continue
        say(f" {g}: {first['people']} people, {first['ones']} in the group; adjusted for {', '.join(GROUPS[g][1])}")
        for k in KINDS + ("L", "F"):
            for v in SCANS if k not in ("L", "F") else ("T1",):
                q = [ps[f"{k}|{v}|{r}"] for r in runs(k)]
                half = np.mean([p["names in halves"] for p in q], 0)
                top = np.argsort(-half[:-1])[:3]
                ways = [p["name"] + (" up" if p["fits"][NAMES.index(p["name"])] > 0 else " down") if p["p"] <= M.LEVEL else "none" for p in q]
                row = f"   {SAY[k]:36s} {v:5s} p {chance(q, 'p')}; name {' / '.join(ways)}; in halves " + ", ".join(f"{NAMES[j]} {half[j]:.2f}" for j in top) + f", nothing {half[-1]:.2f}"
                if "beyond the list" in q[0]:
                    row += f"; beyond the list p {chance(q, 'beyond the list')}, beyond FreeSurfer p {chance(q, 'beyond FreeSurfer')}"
                say(row)
        for k in KINDS + ("L", "F", "H", "U2", "V2", "X"):
            for v in SCANS if k not in ("L", "F", "H") else ("T1",):
                q = [ps[f"{k}|{v}|{r}"]["found with"] for r in (SEEDS if k in ("U2", "V2") else runs(k))]
                say(f"   found with fewer people: {SAY[k]:44s} {v:5s} " + "  ".join(f"{n}: {np.mean([x[n] for x in q]):.2f}" for n in q[0]))
        w = [p for p in d["nature where"] if p["group"] == g]
        for v in SCANS:
            x = np.mean([p["stands_out"] for p in w if p["scan"] == v], 0)
            o = np.argsort(-x)[:4]
            say(f"   regions, {v:5s}: clearest " + ", ".join(f"g{j:02d} {x[j]:.1f}" for j in o) + f" (5% line {np.mean([p['line'] for p in w if p['scan'] == v]):.1f}; {np.mean([(np.array(p['stands_out']) > p['line']).sum() for p in w if p['scan'] == v]):.1f} of 16 above it)")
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
    sub.add_parser("mock").add_argument("work")
    q = sub.add_parser("run")
    q.add_argument("work"), q.add_argument("parts"), q.add_argument("--jobs", type=int, default=16), q.add_argument("--quick", action="store_true")
    q = sub.add_parser("join")
    q.add_argument("result"), q.add_argument("parts"), q.add_argument("--quick", action="store_true")
    q = sub.add_parser("rule")
    q.add_argument("result"), q.add_argument("--out")
    a = p.parse_args()
    {"load": load, "mock": mock, "run": run, "join": join, "rule": rule}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
