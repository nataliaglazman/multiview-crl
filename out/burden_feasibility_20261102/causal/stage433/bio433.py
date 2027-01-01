"""Stage 433 (rules: RULES.md): saved codes only, on stage 331's causal graph test and on blood markers and tau PET. Processor only, nothing is trained.

  python bio433.py codes|people|graph|reads|links|nodes|result O --adni A [--jobs J]

Files with one row a person (O/codes, O/local, O/people.npz, O/reads, O/seven) stay on the cluster. result.json, result.txt and record.json hold group numbers only.
"""
import argparse
import itertools
import json
import os
import time
from hashlib import sha256
from pathlib import Path

import numpy as np

import graph331 as G
import graph418 as G4
import levels_real418 as J
import pc331 as P
import read384 as Q

SEEDS, VIEWS, HOWS, N_TRAIN = (42, 1, 2), ("T1", "FLAIR"), ("T1", "FLAIR", "side"), 1121
two = "adni_n4_96_codebatch_predict0_{}c512_20k_j1p5_{}_scanonly_s{{}}_step20000.npz"
KINDS = {  # letter: (name, file by seed, the run's name without seed or None where the file holds only the code). No letter is "m": stage 384's program reads such names from T1 alone
    "c": ("contrastive", "stage333/exports/" + two.format("", "aeenc")),
    "e": ("autoencoder", "stage344/exports/" + two.format("", "aerecon")),
    "q": ("contrastive + fine detail", "stage418p/exports/" + two.format("aimlocal418_small256w0_", "aeenc")),
    "r": ("autoencoder + fine detail", "stage418p/exports/" + two.format("aimlocal418_small256w0_", "aerecon")),
    "a": ("contrastive + small matches, own scan", "stage420/exports/" + two.format("own256w4_", "aeenc")),
    "b": ("autoencoder + small matches, own scan", "stage420/exports/" + two.format("own256share_", "aerecon")),
    "w": ("contrastive + small matches, other scan", "stage415/exports/" + two.format("small256w4_", "aeenc")),
    "k": ("1 mm contrastive", "stage406/ce{}.npz"),
    "j": ("1 mm autoencoder", "stage406/ae{}.npz"),
    "h": ("1 mm contrastive + small matches, other scan", "stage421/exports/adni_n4_192_codebatch_predict0_small256w4_c512_20k_j3_aeenc5_scanonly_s{}_step20000.npz"),
    "f": ("1 mm, 16 regions", "stage330/joined/F16_s{}.npz"),
}
MAIN = "ceqrabw"  # the 2 mm networks; the rest is described only
ASK = [("q", "r"), ("a", "b"), ("r", "e"), ("b", "e")]  # the main comparisons
BESIDE = [("c", "e"), ("q", "c"), ("a", "c"), ("w", "c"), ("a", "w"), ("w", "b"), ("k", "j"), ("h", "k"), ("h", "j"), ("f", "k")]
OLD = {"c": "stage418l", "e": "stage418l", "w": "stage418l", "q": "stage418u"}  # products between people saved by stage 418
MARKERS = {"ptau217": "plasma p-tau217", "ab42_40": "plasma Abeta42/40", "nfl": "plasma NfL", "tau_ent": "tau PET, entorhinal", "tau_meta": "tau PET, meta-temporal"}
EXPECT = {"ptau217": (831, 593), "ab42_40": (831, 593), "nfl": (607, 430), "tau_meta": (607, 432)}  # stage 322's people: all, trained on
GROUPS = {"blood": ("ptau217", "ab42_40"), "nfl": ("nfl",), "tau": ("tau_ent", "tau_meta")}  # markers of the same people
NEAR = 365
SETTINGS = ("t1_protocol", "flair_protocol", "adni4_protocol", "phase", "field_strength")
LEVELS = {"base": (), "site": ("site",), "settings": SETTINGS, "both": ("site", *SETTINGS)}
SMALLEST = 8  # a class of site or settings with fewer people joins "other"
SHUFFLES, PERMS, PLANTS, DRAWS = 20, 20000, 400, 5000
PLANTED = (.02, .04, .06, .08, .10, .12, .16, .20, .24, .32, .40, .50, .65, .80)
LINE_READ = .02


def names(kinds=None):
    return [f"{k}{s}" for k in (kinds or KINDS) for s in SEEDS]


def put(path, **arrays):
    new = path.with_name(f".{path.stem}.{os.getpid()}.npz")
    np.savez(new, **arrays)
    os.replace(new, path)


def ids_of(A):
    return np.load(A / "stage384/ids.npy").astype(str)


# --- the codes -------------------------------------------------------------------------------------------------------


def codes(a):
    O, A, who, record = a.o, a.adni, ids_of(a.adni), {}
    for d in ("codes", "local", "parts", "reads", "seven"):
        (O / d).mkdir(exist_ok=True)
    if not (O / "local/people.npz").exists():
        (O / "local/people.npz").symlink_to((A / "stage384/local/people.npz").resolve())
    p = Q.people_of(O, "all")
    if int(np.load(O / "local/people.npz")["n_train"]) != N_TRAIN and not os.environ.get("S433_ANY"):
        raise SystemExit("another number of training people")
    for k, (label, file) in KINDS.items():
        for s in SEEDS:
            f, n = A / file.format(s), f"{k}{s}"
            with np.load(f) as d:
                if "code" in d.files:  # stage 406 checked people, order and step when it wrote these
                    x, ids, meta = d["code"], np.load(A / "stage406/ids.npy").astype(str), {}
                else:
                    x, ids = (np.concatenate([d[f"{w}_{t}"] for t in ("train", "val", "test")], axis=ax) for w, ax in (("code", 1), ("ids", 0)))
                    meta = json.loads(str(d["meta"])) if k != "f" else {}
            if x.shape != (2, len(who), 512) or not np.isfinite(x).all() or not np.array_equal(ids.astype(str), who):
                raise SystemExit(f"{n}: another size, not finite, other people or another order")
            if meta and (meta["step"] != 20000 or not f.name.startswith(str(meta["run"]))):
                raise SystemExit(f"{n}: another run or step")
            record[n] = {"what": label, "file": file.format(s), "sha256": sha256(f.read_bytes()).hexdigest()[:12], "step": meta.get("step", "as checked by its stage"), "seed": s, "people": len(who), "same people and order": True}
            if not (O / f"codes/{n}.npy").exists():
                np.save(O / f"codes/{n}.npy", x)
            gram = O / f"local/gram_{n}.npz"
            if not gram.exists():
                if k in OLD:
                    gram.symlink_to((A / OLD[k] / f"local/gram_{n}.npz").resolve())
                else:
                    J.save(O, n, list(x), p)
    (O / "record.json").write_text(json.dumps(record, indent=1))
    print("CODES", len(record), flush=True)


# --- the people ------------------------------------------------------------------------------------------------------


def people(a):
    """Everyone with both scans on one visit, age, sex and APOE4 (stage 322's people), their markers within a year of the scan, and site and scan settings."""
    import adni_audit as AU
    import adni_confounding as C
    import biomarker_graph as BG
    import graph322 as N
    import more_labels as ML

    A, who = a.adni, ids_of(a.adni)
    scans, manifest = A / "stage105/anchors.csv", A / "bank_n4_96/manifest.csv"
    main, cov = BG.main_subjects(scans, manifest), C.covariates_tables(A / "stage112b/demographics.csv", A / "stage112b/apoe.csv", scans)
    rows = np.array([i for i, s in enumerate(who) if s in main and s in cov])
    plasma = ML.rows_by_subject(A / "stage115/upenn_plasma.csv", ("EXAMDATE",))
    tau = ML.rows_by_subject(A / "stage146/tables/tau_pet.csv", ("SCANDATE",))
    log = lambda c: lambda row: ML.positive_log(row.get(c))  # noqa: E731
    read = {"ptau217": (plasma, log("pT217_F")), "ab42_40": (plasma, lambda row: ML.number(row.get("AB42_AB40_F")) or None), "nfl": (plasma, log("NfL_Q")),
            "tau_ent": (tau, ML.tau_value("CTX_ENTORHINAL_SUVR")), "tau_meta": (tau, ML.tau_value("META_TEMPORAL_SUVR"))}
    y = np.array([[N.nearest(t.get(s, []), main[s][0], -NEAR, NEAR, f)[0] for t, f in read.values()] for s in who[rows]], float)
    z, held = np.array([cov[s][:2] for s in who[rows]], float), rows >= N_TRAIN if not os.environ.get("S433_ANY") else rows >= len(np.load(A / "bank_n4_96/train_ids.npy"))
    info = AU.subjects(manifest, scans)[0]
    lab = {k: np.unique([str(info[s][k]) for s in who[rows]], return_inverse=True)[1] for k in ("site", *SETTINGS)}
    has = np.isfinite(y)
    count = {m: [int(has[:, j].sum()), int((has[:, j] & ~held).sum()), int((has[:, j] & held).sum())] for j, m in enumerate(MARKERS)}
    fs = np.isin(rows, Q.people_of(a.o, "all").rows)
    count_fs = {m: int((has[:, j] & held & fs).sum()) for j, m in enumerate(MARKERS)}
    for g, ms in GROUPS.items():
        at = [list(MARKERS).index(m) for m in ms]
        if not (has[:, at] == has[:, at[:1]]).all():
            raise SystemExit(f"the markers of {g} are not of the same people")
    if not os.environ.get("S433_ANY") and any(tuple(count[m][:2]) != v for m, v in EXPECT.items()):
        raise SystemExit(f"other numbers of people than stage 322's: {count}")
    put(a.o / "people.npz", rows=rows, z=z, held=held, y=y, fs=fs, **{f"lab_{k}": v for k, v in lab.items()})
    (a.o / "people.json").write_text(json.dumps({"people": len(rows), "no network saw": int(held.sum()), "all, trained on, unseen": count, "unseen with FreeSurfer": count_fs, "classes": {k: int(v.max() + 1) for k, v in lab.items()}}))
    print("PEOPLE", (a.o / "people.json").read_text(), flush=True)


def cohort(O):
    with np.load(O / "people.npz") as d:
        return {k: d[k] for k in d.files}


def normal(v):
    from scipy.stats import norm, rankdata

    x = norm.ppf((rankdata(v) - .5) / len(v))
    return (x - x.mean()) / x.std()


def design(c, use, level):
    """Ones, age, age squared, sex and the level's labels for the people `use`. Classes with fewer than SMALLEST of them become "other"; "other" itself, if small, joins the smallest class kept."""
    age = c["z"][use, 0]
    age = (age - age.mean()) / age.std()
    out = [np.ones(len(use)), age, age**2 - np.mean(age**2), c["z"][use, 1] - c["z"][use, 1].mean()]
    for k in LEVELS[level]:
        v = c[f"lab_{k}"][use]
        size = np.bincount(v)
        kept = [i for i in np.argsort(-size, kind="stable") if size[i] >= SMALLEST]
        v = np.where(np.isin(v, kept), v, -1)
        if 0 < (v == -1).sum() < SMALLEST and kept:
            v = np.where(v == -1, kept[-1], v)
        classes = [i for i in [*kept, -1] if (v == i).any()]
        out += [(v == i).astype(float) for i in classes[1:]]
    return np.column_stack(out)


def steady(cov, folds, most=.9):
    """AMENDMENT 1. The design without the label columns that, in some fold's fitting people, one person alone tells from the others (weight on the model above `most`), dropped one at a time: the one whose going lowers that weight most. Only labels are looked at."""
    top = lambda x: max(float((q**2).sum(1).max()) for fit, _ in folds for u, s, _ in [np.linalg.svd(x[fit], full_matrices=False)] for q in [u[:, s > s[0] * 1e-9]])  # noqa: E731
    on = list(range(cov.shape[1]))
    while top(cov[:, on]) > most and len(on) > 4:
        on.remove(min(on[4:], key=lambda j: top(cov[:, [i for i in on if i != j]])))
    return cov[:, on]


def sets_of(c, group):
    """{set: places in the cohort}. all: everyone with the marker; fs: those with FreeSurfer's measures too; new: only people no network saw."""
    has = np.isfinite(c["y"][:, list(MARKERS).index(GROUPS[group][0])])
    return {"all": np.flatnonzero(has), "fs": np.flatnonzero(has & c["fs"]), "new": np.flatnonzero(has & c["held"])}


# --- how well a marker is read ---------------------------------------------------------------------------------------


def views_of(O, name):
    """The code's two scans, or for "FreeSurfer" its 253 measures once, for everyone (rows of the bank)."""
    if name != "FreeSurfer":
        return list(np.load(O / f"codes/{name}.npy"))
    p = Q.people_of(O, "all")
    x = np.zeros((int(p.rows.max()) + 1, p.y.shape[1]))
    x[p.rows] = p.y
    return [x]


def read_one(O, name, group):
    """Each marker of the group (and SHUFFLES shuffled copies) read out of fold from one code, by the paper's reader; and with age, sex and labels in the model, by stage 384's repaired reader.
    Kept: the answers of the scored people (unseen by every network); of the shuffled copies only R2."""
    import code_to_code as T
    import cov418 as C
    import score260

    path = O / f"reads/{name}_{group}.npz"
    if path.exists():
        return
    os.sched_setaffinity(0, range(os.cpu_count()))
    t0, c, grid, keep, x = time.time(), cohort(O), score260.GRIDS["wide"], {}, views_of(O, name)
    for which, use in sets_of(c, group).items():
        if (name == "FreeSurfer") != (which == "fs") and name == "FreeSurfer":
            continue
        n, scored = len(use), c["held"][use]
        folds = [(np.setdiff1d(np.arange(n), h), h) for h in T.fold_list(n)]
        y = np.column_stack([normal(c["y"][use, list(MARKERS).index(m)]) for m in GROUPS[group]])
        rng = np.random.default_rng([433, list(GROUPS).index(group), len(which)])
        real, y = y.shape[1], np.column_stack([y, *(y[rng.permutation(n)] for _ in range(SHUFFLES))])
        got, steadied = [J.product(v[c["rows"][use]], folds, False) for v in x], {}
        for how in HOWS if len(x) == 2 else ("side",):
            k, wide = (sum(g[i] for g in got) for i in (0, 1)) if how == "side" else got[VIEWS.index(how)]
            for level in ("raw", *(LEVELS if which == "all" else ("base",))):
                pred, seen, low = np.zeros(y.shape), np.zeros(y.shape), []
                cov = None if level == "raw" else design(c, use, level)
                if level in ("site", "settings", "both"):
                    if level not in steadied:
                        steadied[level] = steady(cov, folds)
                        print(f"LABELS {group} {level}: {steadied[level].shape[1] - 4} of {cov.shape[1] - 4} columns kept", flush=True)
                    cov = steadied[level]
                for f, (fit, new) in enumerate(folds):
                    if cov is None:
                        pred[new], _, first = score260.kprime_columns(Q.kernel_of(k[f], wide[f], fit, new, grid), y[fit], grid["ridge"])
                        seen[new] = y[new]
                    else:
                        left, r = Q.without(cov, y, fit), C.Reader(k[f], wide[f], fit, new, cov)
                        if r.used.max() > .98:
                            raise SystemExit(f"{name} {group} {which} {level}: a person alone in a class")
                        first, best = r.choose(left[fit])
                        pred[new], seen[new] = r.guess(left[fit], first, best), left[new]
                    low.append(np.isclose(first, grid["ridge"][0]))
                q, s = pred[scored], seen[scored]
                if not np.isfinite(q).all():
                    raise SystemExit(f"{name} {group} {which} {how} {level}: not finite")
                r2 = 1 - ((s - q) ** 2).sum(0) / (((s - s.mean(0)) ** 2).sum(0) if cov is None else (s**2).sum(0))
                keep |= {f"{which}|{how}|{level}|{w}": v for w, v in (("seen", s[:, :real]), ("read", q[:, :real]), ("y", y[scored, :real]), ("shuffled", r2[real:].reshape(SHUFFLES, real)), ("smallest", np.array([np.mean([v[:real] for v in low]), np.mean([v[real:] for v in low])])))}
    put(path, **keep)
    print(f"READ {name} {group}: {time.time() - t0:.0f} s", flush=True)


def plain_one(O, group):
    """Age, age squared and sex alone, by least squares, in the same folds."""
    import code_to_code as T

    c, keep = cohort(O), {}
    for which, use in sets_of(c, group).items():
        y, cov, scored = np.column_stack([normal(c["y"][use, list(MARKERS).index(m)]) for m in GROUPS[group]]), design(c, use, "base"), c["held"][use]
        pred = np.zeros(y.shape)
        for h in T.fold_list(len(use)):
            fit = np.setdiff1d(np.arange(len(use)), h)
            pred[h] = y[h] - Q.without(cov, y, fit)[h]
        keep |= {f"{which}|side|raw|{w}": v[scored] for w, v in (("seen", y), ("read", pred), ("y", y))}
    put(O / f"reads/age and sex_{group}.npz", **keep)


def reads(a):
    from joblib import Parallel, delayed

    for g in GROUPS:
        plain_one(a.o, g)
    todo = [(n, g) for n in [*names(MAIN), "FreeSurfer", *names([k for k in KINDS if k not in MAIN])] for g in GROUPS]
    Parallel(n_jobs=a.jobs)(delayed(read_one)(a.o, *t) for t in todo)
    print("READS", len(todo), flush=True)


# --- is there a link beyond age and sex? -----------------------------------------------------------------------------


def similar(x):
    """How alike two people's codes are: products of the scaled code, average self-product 1."""
    sd = x.std(0)
    z = (x[:, sd > 1e-12] - x[:, sd > 1e-12].mean(0)) / sd[sd > 1e-12]
    return z @ z.T / z.size


def link_one(O, marker, level, which):
    """People no network saw. T: the share of the marker's leftover (age, sex, labels out) that lies along the code's differences between people, averaged over the three networks.
    p: 20,000 shuffles of the leftover in the space that the covariates leave free (Huh and Jhun), the same shuffles for every code. And how large a planted link is found 4 times in 5."""
    from scipy.linalg import null_space

    path = O / f"reads/link_{marker}_{level}_{which}.npz"
    if path.exists():
        return
    c, group = cohort(O), next(g for g, ms in GROUPS.items() if marker in ms)
    use = sets_of(c, group)["new"]
    use = use[c["fs"][use]] if which == "fs" else use
    y, free = normal(c["y"][use, list(MARKERS).index(marker)]), null_space(design(c, use, level).T)
    rng = np.random.default_rng([433, 5, list(MARKERS).index(marker), list(LEVELS).index(level), len(which)])
    u = free.T @ y
    u /= np.linalg.norm(u)
    mixed = np.column_stack([u, *(u[rng.permutation(len(u))] for _ in range(PERMS))])
    noise, out = rng.standard_normal((len(u), PLANTS)), {}
    noise /= np.linalg.norm(noise, axis=0)
    for k in [*KINDS, "FreeSurfer"]:
        if k == "FreeSurfer" and which != "fs":
            continue
        runs = [views_of(O, n) for n in ([f"{k}{s}" for s in SEEDS] if k in KINDS else [k])]
        for how in HOWS if k in KINDS else ("side",):
            near = np.mean([np.mean([similar(v[c["rows"][use]].astype(float)) for v in (r if how == "side" else [r[VIEWS.index(how)]])], axis=0) for r in runs], axis=0)
            m = free.T @ near @ free
            m /= np.trace(m)
            t = np.einsum("ij,ij->j", mixed, m @ mixed)
            bar = np.quantile(t[1:], 1 - .05 / (len(MARKERS) * len(MAIN)))
            root = np.linalg.cholesky(m + 1e-10 * np.eye(len(m)))
            pull = root @ rng.standard_normal((len(m), PLANTS))
            pull /= np.linalg.norm(pull, axis=0)
            found = [np.mean(np.einsum("ij,ij->j", v, m @ v) / (v**2).sum(0) > bar) for s in PLANTED for v in [np.sqrt(s) * pull + np.sqrt(1 - s) * noise]]
            out[f"{k}|{how}"] = np.array([t[0] * len(m), (1 + np.sum(t[1:] >= t[0] - 1e-15)) / (1 + PERMS), *found])
    put(path, n=len(use), free=len(u), **out)
    print(f"LINK {marker} {level} {which}", flush=True)


def links(a):
    from joblib import Parallel, delayed

    todo = [(m, lv, w) for m in MARKERS for lv, w in [*((lv, "new") for lv in LEVELS), ("base", "fs")]]
    Parallel(n_jobs=a.jobs)(delayed(link_one)(a.o, *t) for t in todo)
    print("LINKS", len(todo), flush=True)


# --- the graph test, and the marker as one more node -----------------------------------------------------------------


def seven_one(O, name):
    """The seven measures as graph418.one reads them from both scans, kept a person (they stay on the cluster)."""
    import score260

    path = O / f"seven/{name}.npy"
    if path.exists():
        return
    os.sched_setaffinity(0, range(os.cpu_count()))
    p, m = G4.measured(O)
    grid, pred = score260.GRIDS["wide"], np.zeros(m.shape)
    k, wide = Q.joined(O, [name], "side", "all")
    for f, (fit, out) in enumerate(p.folds):
        pred[out] = score260.kprime_columns(Q.kernel_of(k[f], wide[f], fit, out, grid), m[fit], grid["ridge"])[0]
    with np.load(O / f"parts/{name}_side.npz") as d:
        gap = np.abs(1 - ((m - pred)[p.held] ** 2).sum(0) / ((m[p.held] - m[p.held].mean(0)) ** 2).sum(0) - d["r2"]).max()
    if gap > 1e-9:
        raise SystemExit(f"{name}: the seven readings differ from the graph test's by {gap:.1e}")
    np.save(O / f"seven/{name}.npy", pred)
    print(f"SEVEN {name}", flush=True)


def graph(a):
    from joblib import Parallel, delayed

    jobs = [(n, h) for n in names() for h in HOWS] + [("true", "side")] + [(f"{k}{s}_X", "side") for k in "eb" for s in SEEDS]
    Parallel(n_jobs=a.jobs)(delayed(G4.one)(a.o, a.o, n, h) for n, h in jobs)
    Parallel(n_jobs=a.jobs)(delayed(seven_one)(a.o, n) for n in names())
    print("GRAPHS", len(jobs), flush=True)


def skeleton(x, w, given):
    """PC's links among the columns of x in each subset (rows of w); `given`: columns taken out first, or None."""
    out = []
    for row in w:
        v = x[row > 0]
        n = len(v)
        if given is not None:
            z = given[row > 0]
            v, n = v - z @ np.linalg.lstsq(z, v, rcond=None)[0], n - z.shape[1] + 1
        out.append(np.corrcoef(v.T))
    return P.skeletons(np.array(out), n)


def node_one(O, name, marker):
    path = O / f"seven/node_{name}_{marker}.npz"
    if path.exists():
        return
    os.sched_setaffinity(0, range(os.cpu_count()))
    c, (p, m), keep, i = cohort(O), G4.measured(O), {}, np.triu_indices(8, 1)
    read, j = m if name == "true" else np.load(O / f"seven/{name}.npy"), list(MARKERS).index(marker)
    place = {r: q for q, r in enumerate(c["rows"].tolist())}
    for which in ("new", "all"):
        at = np.array([q for q, r in enumerate(p.rows.tolist()) if r in place and np.isfinite(c["y"][place[r], j]) and (which == "all" or p.held[q])])
        mine = np.array([place[r] for r in p.rows[at].tolist()])
        y, n = normal(c["y"][mine, j]), len(at)
        w, rng = np.vstack([np.ones(n), P.subsets(n, round(G.KEEP * n), G.SUBSETS)]), np.random.default_rng([433, 7, j])
        for adjust, given in (("as in the paper", None), ("age and sex out", design(c, mine, "base"))):
            both = [np.concatenate([skeleton(np.column_stack([x[at], y]), v, given) for v in (w[:1], w[1:])]) for x in (read, m)]
            same = [(a[:, i[0], i[1]], b[:, i[0], i[1]]) for a, b in [both]][0]
            only = i[1] == 7
            f1 = lambda a, b: 2 * (a & b).sum(1) / np.maximum(a.sum(1) + b.sum(1), 1)  # noqa: E731
            shuffled = [skeleton(np.column_stack([read[at], y[rng.permutation(n)]]), w[:1], given)[0, :7, 7] for _ in range(100)]
            keep |= {f"{which}|{adjust}|{q}": v for q, v in (("n", n), ("links", both[0][0, :7, 7]), ("share", both[0][1:, :7, 7].mean(0)), ("true links", both[1][0, :7, 7]), ("true share", both[1][1:, :7, 7].mean(0)),
                                                              ("agree all", np.array([f1(*same)[0], f1(*same)[1:].mean()])), ("agree marker", np.array([f1(same[0][:, only], same[1][:, only])[0], f1(same[0][:, only], same[1][:, only])[1:].mean()])),
                                                              ("shuffled", np.mean(shuffled, 0)))}
    put(path, **keep)


def nodes(a):
    from joblib import Parallel, delayed

    todo = [(n, m) for n in [*names(), "true"] for m in MARKERS]
    Parallel(n_jobs=a.jobs)(delayed(node_one)(a.o, *t) for t in todo)
    print("NODES", len(todo), flush=True)


# --- what comes out --------------------------------------------------------------------------------------------------


def ends(x, level=95):
    return [float(x[0]), *(float(v) for v in np.percentile(x[1:], [(100 - level) / 2, (100 + level) / 2]))]


def read_word(v):
    return "REAL DIFFERENCE" if abs(v[0]) >= LINE_READ and (v[1] > 0 or v[2] < 0) else "NO DIFFERENCE THAT COUNTS" if -LINE_READ < v[1] and v[2] < LINE_READ else "CAN'T TELL"


def holm(p):
    p, order = np.asarray(p), np.argsort(p)
    out = np.empty(len(p))
    out[order] = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]))
    return out


def result(a):
    O, A = a.o, a.adni
    f3, record, gates, L = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]", json.loads((O / "record.json").read_text()), {}, []
    facts, label = json.loads((O / "people.json").read_text()), {k: v[0] for k, v in KINDS.items()}
    out = {"people": facts}

    # A: the graph test
    part = {tuple(f.stem.rsplit("_", 1)): dict(np.load(f)) for f in (O / "parts").glob("*.npz")}

    def runs(k, h, what="score"):
        return (runs(k, "T1", what) + runs(k, "FLAIR", what)) / 2 if h == "one" else np.stack([part[f"{k}{s}", h][what] for s in SEEDS])

    far = {}
    for k, folder in (("c", "stage418graph"), ("e", "stage418graph"), ("w", "stage418graph"), ("q", "stage418u")):
        for s, h in itertools.product(SEEDS, HOWS):
            with np.load(A / folder / f"parts/{k}{s}_{h}.npz") as d:
                far[k] = max(far.get(k, 0), float(np.abs(d["score"] - part[f"{k}{s}", h]["score"]).max()), float(np.abs(d["r2"] - part[f"{k}{s}", h]["r2"]).max()))
    with np.load(A / "stage331/parts/both_true.npz") as d:
        true = part["true", "side"]["score"]
        far["measured values"] = float(np.abs(true - d["score"][0]).max())
    useless = {k: float(np.mean([part[f"{k}{s}_X", "side"]["score"][0] for s in SEEDS])) for k in "eb"}
    gates["saved graph scores come out again within"] = far
    gates["shuffled people, graph score"] = useless
    ok = max(far.values()) <= 1e-6 and max(useless.values()) <= G.FLOOR and true[0] >= G.READABLE
    L += ["A. CAUSAL GRAPH (stage 331's test, 7 measures, 400 studies, 272 new people)", f"measured values {true[0]:.3f}; shuffled people {useless}", "network: F1 both scans (seeds) | one scan (seeds) | true links found of 2, false links, both scans"]
    out["graph"] = {"measured values": G.ends(true), "sets": {}, "gaps": {}}
    for k in KINDS:
        v = out["graph"]["sets"][label[k]] = {h: {"F1": G.ends(runs(k, h).mean(0)), "seeds": runs(k, h)[:, 0].tolist(), "found": float(runs(k, h, "hits").mean()), "false": float(runs(k, h, "false").mean()), "read": dict(zip(G.NODES, runs(k, h, "r2").mean(0).tolist())),
                                                  "link found": dict(zip(G.NODES, runs(k, h, "linked").mean(0).tolist()))} for h in ("side", "one")}
        L.append(f"  {label[k]}: " + " | ".join(f"{v[h]['F1'][0]:.3f} [{v[h]['F1'][1]:.3f}, {v[h]['F1'][2]:.3f}] ({', '.join(f'{x:.3f}' for x in v[h]['seeds'])})" for h in ("side", "one")) + f" | {v['side']['found']:.2f}, {v['side']['false']:.2f}")
    for what, pairs in (("MAIN", ASK), ("described", BESIDE)):
        L.append(f"{what}: gap, both scans | one scan (G.versus: people only; then stage 344's interval, people and seeds)")
        for x, y in pairs:
            row = {}
            for h in ("side", "one"):
                v = G.versus(runs(x, h), runs(y, h))
                row[h] = {**v, "people and seeds": G4.ends(runs(x, h) - runs(y, h)), "real difference": bool(abs(v["gap"][0]) >= G.LINE and (v["gap"][1] > 0 or v["gap"][2] < 0))}
            out["graph"]["gaps"][f"{label[x]} - {label[y]}"] = row
            L.append(f"  {label[x]} - {label[y]}: " + " | ".join(f"{f3(row[h]['gap'])} {'REAL DIFFERENCE' if row[h]['real difference'] else 'no clear difference'}, G.versus: {row[h]['word']}; pairs {min(row[h]['pairs']):+.3f} to {max(row[h]['pairs']):+.3f}; {f3(row[h]['people and seeds'])}" for h in ("side", "one")))

    # B1: how well each marker is read
    c = cohort(O)
    everyone = np.flatnonzero(c["held"])
    rng = np.random.default_rng(433)
    w = np.vstack([np.ones(len(everyone)), rng.multinomial(len(everyone), np.full(len(everyone), 1 / len(everyone)), DRAWS)]).astype(float)
    pick = np.vstack([np.arange(3), rng.integers(0, 3, (DRAWS, 3))])
    files = {f.stem: dict(np.load(f)) for f in (O / "reads").glob("*.npz") if not f.stem.startswith("link_")}

    def r2(name, marker, which, how, level):
        g = next(g for g, ms in GROUPS.items() if marker in ms)
        use = sets_of(c, g)[which]
        mine = w[:, np.searchsorted(everyone, use[c["held"][use]])]
        d, j = files[f"{name}_{g}"], GROUPS[g].index(marker)
        s, q = d[f"{which}|{how}|{level}|seen"][:, j], d[f"{which}|{how}|{level}|read"][:, j]
        return 1 - (mine @ (s - q) ** 2) / (mine @ s**2 - ((mine @ s) ** 2 / mine.sum(1) if level == "raw" else 0))

    kept = {}

    def score(k, marker, which, how, level):
        key = k, marker, which, how, level
        if key not in kept:
            if marker == "mean of the five":
                kept[key] = np.mean([score(k, m, which, how, level) for m in MARKERS], axis=0)
            elif how == "one":
                kept[key] = (score(k, marker, which, "T1", level) + score(k, marker, which, "FLAIR", level)) / 2
            else:
                x = np.stack([r2(n, marker, which, how, level) for n in ([f"{k}{s}" for s in SEEDS] if k in KINDS else [k])])
                kept[key] = x if len(x) == 3 else np.repeat(x, 3, 0)
        return kept[key]

    drawn = lambda x: x[pick, np.arange(1 + DRAWS)[:, None]].mean(1)  # noqa: E731  the seeds are drawn again too, the same ones for every network
    five = [*MARKERS, "mean of the five"]
    out["read"], shuffled, small = {}, {}, {}
    for n, d in files.items():
        for key, v in d.items():
            which, how, level, what = key.split("|")
            if what == "shuffled":
                shuffled.setdefault(f"{which}, {level}", []).append(v)
            elif what == "smallest":
                small.setdefault(f"{which}, {level}", []).append(v)
    gates["shuffled markers, R2: mean, lowest and highest of the networks' means"] = {k: [float(np.mean([x.mean() for x in v])), float(min(x.mean() for x in v)), float(max(x.mean() for x in v))] for k, v in shuffled.items()}
    gates["smallest ridge penalty chosen: share of fits, real markers and shuffled"] = {k: np.mean(v, 0).tolist() for k, v in small.items()}
    ok &= all(-.05 <= v[0] <= .01 for v in gates["shuffled markers, R2: mean, lowest and highest of the networks' means"].values())
    L += ["", "B1. HOW WELL EACH MARKER IS READ (R2 in people no network saw)", f"people: {json.dumps(facts)}"]
    said = {"raw": "the marker itself", "base": "what the code adds to age and sex", "site": "... to age, sex and site", "settings": "... to age, sex and scan settings", "both": "... to age, sex, site and scan settings"}
    for which, levels in (("all", said), ("new", ("raw", "base")), ("fs", ("raw", "base"))):
        for level, how in itertools.product(levels, ("side", "one")):
            title = f"{ {'all': 'reader fitted on everyone', 'new': 'reader fitted on unseen people only', 'fs': 'people with FreeSurfer'}[which] }; {said[level]}; {'both scans' if how == 'side' else 'one scan'}"
            L.append(f"{title}: " + ", ".join(five))
            block = out["read"][title] = {}
            for k in [*KINDS, *(["FreeSurfer"] if which == "fs" and how == "side" else []), *(["age and sex"] if level == "raw" and how == "side" else [])]:
                block[label.get(k, k)] = {m: ends(drawn(score(k, m, which, how, level))) for m in five}
                L.append(f"  {label.get(k, k)}: " + " | ".join(f3(v) for v in block[label.get(k, k)].values()))
    out["read gaps"] = {}
    for which, level, how in (("all", "raw", "side"), ("all", "raw", "one"), ("all", "base", "side"), ("all", "base", "one"), ("all", "both", "side"), ("new", "raw", "side"), ("new", "base", "side")):
        title = f"{which}; {level}; {how}"
        block = out["read gaps"][title] = {}
        L.append(f"GAPS ({title}): mean of the five, 95% interval and word | each marker, 95% interval, a word only from its 99% interval | size a test like this finds 4 times in 5 (2.8 standard errors), mean and each marker")
        for x, y in ASK + BESIDE:
            row = block[f"{label[x]} - {label[y]}"] = {}
            for m in five:
                v = drawn(score(x, m, which, how, level) - score(y, m, which, how, level))
                e = ends(v)
                row[m] = {"gap": e, "word": read_word(e if m == five[-1] else [e[0], *ends(v, 99)[1:]]), "found 4 times in 5": float(2.8 * v[1:].std()), "seeds": (score(x, m, which, how, level) - score(y, m, which, how, level))[:, 0].tolist()}
            L.append(f"  {label[x]} - {label[y]}: {f3(row[five[-1]]['gap'])} {row[five[-1]]['word']} (seeds {', '.join(f'{s:+.3f}' for s in row[five[-1]]['seeds'])}) | " + " | ".join(f3(row[m]["gap"]) + (" *" if row[m]["word"] == "REAL DIFFERENCE" else "") for m in MARKERS) + " | " + ", ".join(f"{row[m]['found 4 times in 5']:.3f}" for m in (five[-1], *MARKERS)))

    # B2: links
    out["links"] = {}
    L += ["", "B2. IS THERE A LINK BEYOND AGE AND SEX? (only people no network saw; p from 20,000 shuffles, Holm over 5 markers x 7 networks; T is 1 on average without a link)"]
    for (level, which), how in itertools.product([*((lv, "new") for lv in LEVELS), ("base", "fs")], HOWS[::-1]):
        d = {m: dict(np.load(O / f"reads/link_{m}_{level}_{which}.npz")) for m in MARKERS}
        family = [(k, m) for k in MAIN for m in MARKERS]
        fixed = dict(zip(family, holm([d[m][f"{k}|{how}"][1] for k, m in family])))
        title = f"{level}, {which}, {how}"
        block = out["links"][title] = {"people, free directions": {m: [int(d[m]["n"]), int(d[m]["free"])] for m in MARKERS}}
        L.append(f"{title}; people and free directions {json.dumps(block['people, free directions'])}: T, p, corrected p, smallest planted share found 4 times in 5")
        for k in [*KINDS, *(["FreeSurfer"] if which == "fs" and how == "side" else [])]:
            row = block[label.get(k, k)] = {}
            for m in MARKERS:
                t, p, *found = d[m][f"{k}|{how}"]
                row[m] = {"T": float(t), "p": float(p), "corrected": float(fixed[k, m]) if (k, m) in fixed else None, "found 4 times in 5": next((s for s, x in zip(PLANTED, found) if x >= .8), None)}
            L.append(f"  {label.get(k, k)}: " + " | ".join(f"{v['T']:.2f}, {v['p']:.5f}, {'-' if v['corrected'] is None else format(v['corrected'], '.4f')}{' LINKED' if (v['corrected'] or 1) < .05 else ''}, {v['found 4 times in 5']}" for v in row.values()))

    # C: the marker as an eighth node
    out["nodes"] = {}
    L += ["", "C. THE MARKER AS ONE MORE NODE (described; agreement with the graph from FreeSurfer's values, not accuracy)", "share of the 400 subsets with a link from the marker to: " + ", ".join(G.NODES)]
    for which, adjust, m in itertools.product(("new", "all"), ("as in the paper", "age and sex out"), MARKERS):
        key = f"{which}|{adjust}|"
        t = dict(np.load(O / f"seven/node_true_{m}.npz"))
        block = out["nodes"][f"{MARKERS[m]}; {which}; {adjust}"] = {"people": int(t[key + "n"]), "FreeSurfer": {"share": t[key + "share"].tolist(), "links": t[key + "links"].astype(int).tolist(), "shuffled": float(t[key + "shuffled"].sum())}}
        say = lambda v: " ".join(f"{x:.2f}" for x in v)  # noqa: E731
        L.append(f"{MARKERS[m]}; {which}; {adjust}; {block['people']} people. FreeSurfer: {say(t[key + 'share'])}")
        for k in KINDS:
            d = [dict(np.load(O / f"seven/node_{k}{s}_{m}.npz")) for s in SEEDS]
            v = block[label[k]] = {"share": np.mean([x[key + "share"] for x in d], 0).tolist(), "links, of 3 networks": np.sum([x[key + "links"] for x in d], 0).tolist(), "agreement, all 28": float(np.mean([x[key + "agree all"][1] for x in d])),
                                   "agreement, the marker's 7": float(np.mean([x[key + "agree marker"][1] for x in d])), "links of a shuffled marker": float(np.mean([x[key + "shuffled"].sum() for x in d]))}
            L.append(f"  {label[k]}: {say(v['share'])} | agreement all links {v['agreement, all 28']:.2f}, the marker's {v['agreement, the marker' + chr(39) + 's 7']:.2f} | links of a shuffled marker {v['links of a shuffled marker']:.2f}")
    out["gates"], out["gates pass"], out["networks"] = gates, bool(ok), record
    head = ["GATES " + ("PASS" if ok else "FAIL: NOTHING BELOW MAY BE READ"), *(f"  {k}: {json.dumps(v)}" for k, v in gates.items()), ""]
    (O / "result.json").write_text(json.dumps(out, indent=1))
    (O / "result.txt").write_text("\n".join(head + L) + "\n")
    print("\n".join(head) + "RESULT DONE", flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("codes", "people", "graph", "reads", "links", "nodes", "result"))
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--jobs", type=int, default=16)
    a = q.parse_args()
    a.o.mkdir(parents=True, exist_ok=True)
    import bio433  # so that workers load these functions by name

    getattr(bio433, a.what)(a)
