"""Stage 418 (rules: RULES_S.md, described only): local detail side by side with other codes, by kind of measure, with the scanner taken out, and with each protocol's average taken out. Processor only.
  python aside418.py sets|reads|bias|scanner|count|result O --adni A --old FOLDER_OF_RULES_LOCAL --fine FOLDER_OF_RULES_1MM [--jobs J]"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

import detail192 as F1
import layers409 as L
import levels_real418 as J
import local418 as D
import look418 as K
import read384 as Q
import read406 as V
import real_k418 as R

H, SEEDS, HOWS = Path(__file__).resolve().parent, J.SEEDS, J.HOWS
RUN = dict(zip(SEEDS, ("Rc0", "Rc1", "Rc2")))
per = lambda form: [form.replace("#", str(s)).replace("@", RUN[s]).split("+") for s in SEEDS]
OLD = {"contrastive": per("c#"), "small matches": per("w#"), "autoencoder": per("e#"), "local 512": [["t512N"]], "local 128": [["t128N"]], "contrastive + local 128": per("c#+t128N"), "contrastive + plain 128": per("c#+as128N"), "small matches + local 128": per("w#+t128N"), "small matches + plain 128": per("w#+as128N")}
ASIDE = {"contrastive + local 512": per("c#+t512N"), "small matches + local 512": per("w#+t512N"), "regions": per("@"), "regions + local 512": per("@+t512N"), "public": [["S"]], "public + local 512": [["S", "t512N"]], "everything": per("@+S+c#+w#+t512N"),
         "every local number, labels": [["allL"]], "every local number, 1 mm, labels": [["allF"]]}
# z: scanner, age and sex taken out
OUT = {f"{n}, scanner out": [["z" + b.replace("N", "") for b in run] for run in runs] for n, runs in {**OLD, "contrastive + local 512": ASIDE["contrastive + local 512"], "small matches + local 512": ASIDE["small matches + local 512"]}.items()}
cured = lambda x: {f"{n}, {'protocol' if x == 'P' else 'site'} average out": [[b.replace("N", "") + x for b in run] for run in (runs if x == "P" else runs[:1])] for n, runs in {**{k: v for k, v in OLD.items() if k not in ("autoencoder", "small matches + plain 128")}, "contrastive + local 512": ASIDE["contrastive + local 512"], "small matches + local 512": ASIDE["small matches + local 512"]}.items()}
CURE = cured("P") | cured("Y")   # Y: site
FINE = {f"{n}, {w} average out": [[b + x for b in blocks]] for x, w in (("P", "protocol"), ("Y", "site")) for n, blocks in {"1 mm local 512": ("h512",), "1 mm contrastive + 1 mm local 128": ("x42", "h128"), "1 mm local by region": ("g",)}.items()}
SHRINK = 5


def arms(O):
    return {**OLD, **ASIDE, **OUT, **CURE, **(FINE if (O / "local/gram_gY.npz").exists() else {})}


def sets_of(O):
    return {"+".join(b): b for runs in arms(O).values() for b in runs}


def new(O):
    old = {"+".join(b) for runs in OLD.values() for b in runs}
    return {n: b for n, b in sets_of(O).items() if n not in old}


def is_out(name):
    return name[0] == "z"


def store(O, block, both, folds, rows, cov=None):
    got, tag = {}, "all" if cov is None else "cov"
    for v, x in enumerate(both):
        if not np.isfinite(x).all():
            raise SystemExit(f"{block} is not finite")
        x = x[rows].astype(np.float64)
        if cov is None:
            got[f"all_{v}"], got[f"all_{v}_columns"] = J.product(x, folds, False)
        else:
            each = [J.product(Q.without(cov, x, fit), [(fit, out)], False) for fit, out in folds]
            got[f"cov_{v}"], got[f"cov_{v}_columns"] = np.stack([k[0] for k, _ in each]), np.array([w[0] for _, w in each])
    np.savez(O / f"local/.{block}.npz", **got)
    os.replace(O / f"local/.{block}.npz", O / f"local/gram_{block}.npz")
    L.say(f"products of {block}")


def average_out(x, group, n_train):
    """x (people, numbers) less its group's average over the training people, n/(n + 5) of it; group: a word a person, None if not known."""
    x, group = x.astype(np.float64), np.array([g or "" for g in group])
    out, whole = x.copy(), x[:n_train].mean(0)
    for g in set(group[:n_train]) - {""}:
        fit = np.flatnonzero(group[:n_train] == g)
        out[group == g] -= len(fit) / (len(fit) + SHRINK) * (x[fit].mean(0) - whole)
    return out


def info_of(A, ids):
    import adni_audit as AU

    info, _ = AU.subjects(A / "bank_n4_64/manifest.csv", A / "stage105/anchors.csv")
    return {k: [info[i][k] if i in info else None for i in ids] for k in ("t1_protocol", "flair_protocol", "site")}


def sets(a):
    O, A = a.o, a.adni
    for x in ("result.json", "logs/result.done"):
        if not (a.old / x).exists():
            raise SystemExit("the job of RULES_LOCAL.md has not ended well")
    for folder in ("local", "reads", "bias"):
        (O / folder).mkdir(exist_ok=True)
        for f in (a.old / folder).iterdir():
            if f.is_file() and f.name != "new_people.npz" and not (O / folder / f.name).exists():
                (O / folder / f.name).symlink_to(f.resolve())
    for b in (*RUN.values(), "S"):
        if not (O / f"local/gram_{b}.npz").exists():
            (O / f"local/gram_{b}.npz").symlink_to((A / f"stage384/local/gram_{b}.npz").resolve())
    p, pc, ids = Q.people_of(O, "all"), Q.people_of(O, "cov"), np.load(A / "stage384/ids.npy").astype(str)
    K.N_FIT, x, codes = L.N, J.scans(A, "bank_n4_96"), {}
    shape, vox, local, plain, whole = x[0].shape[1:], K.flat(x), [], [], []
    del x
    for at, y in vox:
        plain.append(D.numbers(y, 128))
        z = D.seven(at, y, shape, own=False)
        whole.append(R.natural([z[p.rows]], p.folds))
        local.append(D.numbers(z))
        del z
    del vox
    R.store(O, "allL", whole)
    codes = {"t512": L.turned(local), "t128": L.turned([y[:, :128] for y in local]), "as128": L.turned(plain)}
    far = 0.0
    for b in codes:
        with np.load(O / f"local/gram_{b}N.npz") as d:
            far = max(far, *(float(np.abs(J.product(y[p.rows], p.folds, False)[0] - d[f"all_{v}"]).max() / np.abs(d[f"all_{v}"]).max()) for v, y in enumerate(codes[b])))
    (O / "gate.json").write_text(json.dumps({"local detail again, largest gap": far}))
    if not far <= 1e-6:
        raise SystemExit(f"A CHECK FAILS: local detail comes out {far:.1e} away")
    for s in SEEDS:
        for c, f in (("c", A / J.CODES["c"][0] / "exports" / J.FILE.format(J.CODES["c"][1], s)), ("e", A / J.CODES["e"][0] / "exports" / J.FILE.format(J.CODES["e"][1], s)), ("w", A / R.SMALL.format(s))):
            code, who = Q.code_file(f)
            if not np.array_equal(np.concatenate(who), ids):
                raise SystemExit("a code of other people")
            codes[f"{c}{s}"] = list(code)
    for b, both in codes.items():
        store(O, f"z{b}", both, pc.folds, pc.rows, pc.cov)
    group = info_of(A, ids)
    keys = {"P": ("t1_protocol", "flair_protocol"), "Y": ("site", "site")}
    count = {k: {"groups with training people": len(set(v[:L.N]) - {None}), "training people of the middle group": float(np.median(np.unique([g for g in v[:L.N] if g], return_counts=True)[1])), "people without": sum(g is None for g in v)} for k, v in group.items()}
    (O / "groups_used.json").write_text(json.dumps(count))
    people = {b: both for b, both in codes.items() if b in ("c42", "w42", "t128", "t512")}
    save_new = lambda have, cure: {f"{b}{x}_{v}": np.asarray(y, np.float32)[L.N:] for (b, x), both in {**{(b, "N"): m for b, m in have.items()}, **cure}.items() for v, y in enumerate(both)}
    done = {}

    def cure(b, both):
        for x, (one, two) in keys.items():
            got = [average_out(np.asarray(y), group[k], L.N) for y, k in zip(both, (one, two))]
            store(O, f"{b}{x}", got, p.folds, p.rows)
            if b in people:
                done[b, x] = got

    for b, both in codes.items():
        if b[0] != "e":
            cure(b, both)
    t0 = time.time()
    while not all((a.fine / f"local/numbers_{v}.npz").exists() for v in L.VIEWS) and time.time() - t0 < a.wait:
        time.sleep(30)
    if all((a.fine / f"local/numbers_{v}.npz").exists() for v in L.VIEWS):
        d = [np.load(a.fine / f"local/numbers_{v}.npz") for v in L.VIEWS]
        code, who = Q.code_file(A / F1.FINE.format(42))
        if not np.array_equal(np.concatenate(who), ids):
            raise SystemExit("a code of other people")
        more = {"h512": L.turned([y["detail"][:, :512] for y in d]), "h128": L.turned([y["detail"][:, :128] for y in d]), "x42": list(code), "g": L.turned([y["regions"] for y in d])}
        people |= more
        for b, both in more.items():
            cure(b, both)
    else:
        L.say("the 1 mm numbers are not there: left out")
    np.savez(O / "local/new_people.npz", **save_new(people, done))   # one row a person: stays on the cluster
    got = []
    for v in L.VIEWS:
        files = [np.load(A / F1.BANK / f"{s}_{v}.npy", mmap_mode="r") for s in L.SPLITS]
        x, at = np.empty((sum(map(len, files)), *files[0].shape[1:]), files[0].dtype), 0
        for y in files:
            for i in range(0, len(y), 32):
                x[at:at + len(y[i:i + 32])] = y[i:i + 32]
                at += len(y[i:i + 32])
        z = F1.detail(x)
        del x
        got.append(R.natural([z[p.rows]], p.folds))
        del z
        L.say(f"every local number at 1 mm, {v}")
    R.store(O, "allF", got)
    print("SETS", len(new(O)), flush=True)


def read_one(O, name, how, blocks):
    if is_out(name):
        F1.SETS[name] = blocks
        F1.cov_one(O, name, how)
    else:
        D.SETS[name] = blocks
        D.read_one(O, name, how)


def lesion_one(O, name, how, blocks):
    D.SETS[name] = blocks
    D.lesion_one(O, name, how)


def bias_out(O, name, blocks):
    """read384.bias_part with scanner, protocol, mask, age and sex taken out of the code (in its products) and of the measures; both scans."""
    import all371 as X
    import bias304 as F
    import panel_check
    import score260
    import ways323 as M

    path = O / f"bias/{name}_0_side.npz"
    if path.exists():
        return
    t0, p = time.time(), Q.people_of(O, "cov")
    m = Q.without(p.cov, (p.y - p.y.mean(0)) / p.y.std(0), np.arange(len(p.y)))
    m = (m - m.mean(0)) / m.std(0)
    w, (ks, wide) = F.weights(int(p.held.sum()), p.seed), Q.joined(O, blocks, "side", "cov")
    ways, got = (M.GENTLE, "as now"), {k: np.zeros((len(w), 253)) for k in ("price", "bias", "usual")}
    chunks, drawn = np.array_split(np.arange(253), 18), [F.studies(m[:, j], X.NAMES[j], F.K) for j in range(253)]
    side = lambda i, c: np.hstack([drawn[j][i] for j in c])
    left = {(way, i): np.zeros((len(m), 253 * F.K), np.float32) for way in ways for i in (0, 1)}
    for f, (fit, out) in enumerate(p.folds):
        kern = Q.kernel_of(ks[f], wide[f], fit, out, score260.GRIDS["wide"])
        panel_check.LooKernel = lambda *_a, **_k: kern
        for c in chunks:
            t, y = side(0, c), side(1, c)
            _, fits = M.fold_fits(None, None, m[np.ix_(fit, c)], t[fit], y[fit])
            cols = slice(c[0] * F.K, (c[-1] + 1) * F.K)
            for way in ways:
                left[way, 0][out, cols], left[way, 1][out, cols] = t[out] - fits[way][0], y[out] - fits[way][1]
    for j in range(253):
        cols = slice(j * F.K, (j + 1) * F.K)
        t, y = (drawn[j][i][p.held] for i in (0, 1))
        got["price"][:, j] = F.price(w, t, y).mean(1)
        for key, way in (("bias", ways[0]), ("usual", ways[1])):
            got[key][:, j] = F.left(w, *(left[way, i][p.held][:, cols].astype(np.float64) for i in (0, 1))).mean(1)
    np.savez(path.with_name(f".{path.stem}.npz"), **got)
    os.replace(path.with_name(f".{path.stem}.npz"), path)
    print(f"BIAS, scanner out, {name}: {time.time() - t0:.0f} s", flush=True)


def bias_one(O, name, blocks):
    os.sched_setaffinity(0, range(os.cpu_count()))
    if is_out(name):
        return bias_out(O, name, blocks)
    D.SETS[name] = blocks
    D.bias_one(O, name)


def reads(a):
    from joblib import Parallel, delayed

    todo = new(a.o)
    Parallel(n_jobs=a.jobs)([delayed(read_one)(a.o, n, h, b) for n, b in todo.items() for h in HOWS] + [delayed(lesion_one)(a.o, n, h, b) for n, b in todo.items() if not is_out(n) for h in HOWS])
    print("READS", len(todo), flush=True)


def bias(a):
    from joblib import Parallel, delayed

    todo = new(a.o)
    order = sorted(todo, key=lambda n: (0 if is_out(n) else 1 if n[-1] == "P" else 2 if n[-1] != "Y" else 3))
    Parallel(n_jobs=a.jobs)(delayed(bias_one)(a.o, n, todo[n]) for n in order)
    print("BIAS", len(order), flush=True)


def tell(x, y, curved, seed=0):
    if not curved:
        return D.tell(x, y, seed)
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import GridSearchCV, StratifiedKFold
    from sklearn.svm import SVC

    x, y, pred = x[y >= 0], y[y >= 0], np.zeros((y >= 0).sum(), int)
    for fit, out in StratifiedKFold(5, shuffle=True, random_state=seed).split(x, y):
        z = (x - x[fit].mean(0)) / (x[fit].std(0) + 1e-12)
        m = GridSearchCV(SVC(class_weight="balanced"), {"C": (.1, 1, 10, 100), "gamma": [g / x.shape[1] for g in (.1, .3, 1)]}, cv=StratifiedKFold(3, shuffle=True, random_state=seed), scoring="balanced_accuracy").fit(z[fit], y[fit])
        pred[out] = m.predict(z[out])
    return float(balanced_accuracy_score(y, pred))


def scanner(a):
    import adni_audit as AU
    from joblib import Parallel, delayed

    O, ids = a.o, np.load(a.adni / "stage384/ids.npy").astype(str)[L.N:]
    info, _ = AU.subjects(a.adni / "bank_n4_64/manifest.csv", a.adni / "stage105/anchors.csv")
    there, lab = np.array([i in info for i in ids]), {}
    for k, (y, keep) in AU.label_codes(info, ids[there]).items():
        if k in ("t1_protocol", "flair_protocol", "site") and len(keep) >= 2:
            lab[k] = np.full(len(ids), -1), len(keep)
            lab[k][0][there] = y
    with np.load(O / "local/new_people.npz") as d:
        names = list(dict.fromkeys(k.rsplit("_", 1)[0] for k in d.files))
        x = {(n, h): np.hstack([d[f"{n}_{v}"] for v in on]) for n in names for h, on in zip(HOWS, ((0,), (1,), (0, 1)))}
    jobs = [(n, h, k, c) for n, h in x for k in lab for c in (False, True)]
    got = dict(zip(jobs, Parallel(n_jobs=a.jobs)(delayed(tell)(x[n, h], lab[k][0], c) for n, h, k, c in jobs)))
    (O / "scanner.json").write_text(json.dumps({k: {"classes": c, "people": int((y >= 0).sum()), "sets": {n: {h: [got[n, h, k, z] for z in (False, True)] for h in HOWS} for n in names}} for k, (y, c) in lab.items()}, indent=1))
    print("SCANNER", len(jobs), flush=True)


def count(a):
    """How many measured people lie outside the 982; none of their values is kept."""
    import csv

    import all371 as X
    import shared_measures as SM

    O, A = a.o, a.adni
    ids, p = np.load(A / "stage384/ids.npy").astype(str), Q.people_of(O, "all")
    raw, _, _ = SM.raw_measures(A / "stage105/anchors.csv", A / "stage138/freesurfer.csv")
    have = {i: sum(np.isfinite(v[1].get(n, np.nan)) for n in X.NAMES) for i, v in raw.items()}
    used, bank = set(ids[p.rows]), set(ids)
    at = {i: ("training" if k < L.N else "new") for k, i in enumerate(ids)}
    groups = {"the 982": used, "of our training people, not among the 982": {i for i in bank if at[i] == "training"} - used, "of our new people, not among the 982": {i for i in bank if at[i] == "new"} - used, "matched in the table, in none of our scans": set(raw) - bank}
    line = lambda g: {"people": len(g), "with a FreeSurfer row of the scan": sum(i in have for i in g), **{f"at least {n} of the 253": sum(have.get(i, 0) >= n for i in g) for n in (1, 100, 150, 200, 240, 253)}}
    out = {k: line(g) for k, g in groups.items()}
    with open(A / "stage138/freesurfer.csv", newline="") as f:
        out["people in the FreeSurfer table"] = len({r["PTID"] for r in csv.DictReader(f)})
    out = json.loads(json.dumps(out, default=int))   # sums over numpy values are numpy numbers, which json refuses
    (O / "count.json").write_text(json.dumps(out, indent=1))
    print("COUNT", json.dumps(out), flush=True)


def halved(O, A, runs, folder=None):
    """Stage 395's count: of the 245, the measures of which the middle run leaves at most half of the bias."""
    import all371 as X

    keep = np.array([X.NAMES.index(n) for n in json.loads((H / "kept245.json").read_text())])
    d = [np.load(f) for f in runs]
    b, price = np.stack([x["bias"][0] for x in d]), d[0]["price"][0]
    half = lambda v: int((v[keep] <= price[keep] / 2).sum())
    return [half(np.median(b, 0)), *([half(v) for v in b] if len(b) > 1 else [])]


def result(a):
    import all371 as X

    O, A, every = a.o, a.adni, arms(a.o)
    names = sets_of(O)
    raw = {n: dict(np.load(O / f"bias/{n}_0_side.npz")) for n in names}
    where = lambda n, h: O / f"reads/{'cov_' if is_out(n) else ''}{n}_{h}.npy"
    read = {(n, h): 1 - np.load(where(n, h)) for n in names for h in HOWS}
    flair = {(n, h): 1 - np.load(O / f"reads/wmh_{n}_{h}.npy")[:, 0] for n in names if not is_out(n) for h in HOWS}
    price = np.load(A / "stage384/bias/Rc_0_side.npz")["price"]
    far = {**json.loads((O / "gate.json").read_text()), "studies": max(float(np.abs(x["price"] - price).max()) for n, x in raw.items() if not is_out(n))}
    if not (far["studies"] <= 1e-9 and all(np.isfinite(x).all() for x in (*read.values(), *flair.values())) and all(np.isfinite(x[k]).all() for x in raw.values() for k in ("bias", "usual"))):
        raise SystemExit(f"A CHECK FAILS: {far}")
    groups, main, kinds = json.loads((H / "groups419.json").read_text())["groups"], X.weights(X.COUNTS), R.tissue()
    lesion, zero, ten = (np.array(X.NAMES) == D.LESION).astype(float), np.zeros(253), np.zeros(10)
    columns = {"whole": np.r_[main, zero, ten], "own": np.r_[zero, main, ten], "own, faint third": np.r_[zero, np.isin(X.NAMES, groups["faint"]) / len(groups["faint"]), ten], "lesion load, T1": np.r_[lesion, zero, ten],
               **{f"whole, {k}": np.r_[v, zero, ten] for k, v in kinds.items()}, **{f"own, {k}": np.r_[zero, v, ten] for k, v in kinds.items()}}
    weigh = {"all": main, "lesion load, T1": lesion, **kinds}
    key = lambda arm: ["+".join(b) for b in every[arm]]
    seen = {(arm, h, c): J.drawn(np.stack([read[n, h] @ w for n in key(arm)])) for arm in every for h in HOWS for c, w in columns.items()}
    seen |= {(arm, h, "lesion volume, FLAIR"): J.drawn(np.stack([flair[n, h] for n in key(arm)])) for arm in every if not is_out(key(arm)[0]) for h in HOWS}
    left = {(arm, how, g): J.drawn(np.stack([raw[n][how] @ w for n in key(arm)])) for arm in every for how in ("usual", "bias") for g, w in weigh.items()}
    five = ["whole", "own", "own, faint third", "lesion load, T1", "lesion volume, FLAIR"]

    def against(x, y):
        return {"less bias by": V.ends(left[y, "usual", "all"] - left[x, "usual", "all"]), "gentler": V.ends(left[y, "bias", "all"] - left[x, "bias", "all"]), **{c: V.ends(seen[x, "side", c] - seen[y, "side", c]) for c in [*five, *columns] if (x, "side", c) in seen and (y, "side", c) in seen},
                **{f"whole, {h}": V.ends(seen[x, h, "whole"] - seen[y, h, "whole"]) for h in HOWS[:2]}, **{f"less bias by, {g}": V.ends(left[y, "usual", g] - left[x, "usual", g]) for g in weigh}}

    pairs = [(f"{n} + local 512", n) for n in ("contrastive", "small matches", "regions", "public")] + [("everything", "regions + local 512"), ("local 512", "contrastive"), ("local 512", "small matches"), ("contrastive + local 128", "contrastive + plain 128"), ("contrastive + local 512", "local 512"), ("small matches + local 512", "local 512"),
             ("every local number, labels", "local 512"), ("every local number, 1 mm, labels", "every local number, labels")]
    basic = pairs[:2] + [("local 512", "contrastive"), ("local 512", "small matches"), ("contrastive + local 128", "contrastive + plain 128"), ("contrastive + local 128", "contrastive"), ("small matches", "contrastive")]
    for tail in (", scanner out", ", protocol average out", ", site average out"):
        pairs += [(x + tail, y + tail) for x, y in basic if x + tail in every and y + tail in every]
    pairs += [(n, n.rsplit(", ", 1)[0]) for n in CURE if n.rsplit(", ", 1)[0] in every and n.endswith("protocol average out")]
    out = {"checks": far, "groups used": json.loads((O / "groups_used.json").read_text()), "count of people": json.loads((O / "count.json").read_text()), "compared": {f"{x} against {y}": against(x, y) for x, y in pairs}, "arms": {}, "scanner": json.loads((O / "scanner.json").read_text())}
    gain = lambda tail: out["compared"][f"local 512{tail} against contrastive{tail}"]
    out["is it the scanner"] = {c: {"before": gain("")[c], "scanner out": gain(", scanner out")[c], "word": "STANDS" if gain(", scanner out")[c][0] >= gain("")[c][0] / 2 and gain(", scanner out")[c][1] > 0 else "MAY BE THE SCANNER"} for c in ("whole", "own", "less bias by", "gentler")}
    for arm in every:
        out["arms"][arm] = {f"{c}, {h}": V.ends(seen[arm, h, c]) for c in [*columns, "lesion volume, FLAIR"] for h in HOWS if (arm, h, c) in seen} | {f"bias, {how}, {g}": V.ends(left[arm, how, g]) for how in ("usual", "bias") for g in weigh}
    old = {"16 regions": halved(O, A, [A / f"stage384/bias/Rc_{i}_side.npz" for i in range(3)]), "whole-brain contrastive": halved(O, A, [O / f"bias/c{s}_0_side.npz" for s in SEEDS])}
    ok = [v[0] for v in old.values()] == json.loads(os.environ.get("S418_COUNT", "[52, 21]")) or "S418_ANY" in os.environ
    out["measures with half of the bias gone, of 245"] = {"check, 52 and 21": old, "passes": ok, "sets": {arm: halved(O, A, [O / f"bias/{n}_0_side.npz" for n in key(arm)]) for arm in every if not is_out(key(arm)[0])} if ok else {}}
    (O / "result.json").write_text(json.dumps(out, indent=1))
    f3 = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
    lines = [json.dumps(far), json.dumps(out["groups used"]), "", "IS IT THE SCANNER (local 512 against contrastive): " + "; ".join(f"{c}: {v['word']}, before {f3(v['before'])}, after {f3(v['scanner out'])}" for c, v in out["is it the scanner"].items())]
    c = out["measures with half of the bias gone, of 245"]
    lines += ["", f"HALF OF THE BIAS GONE, of 245 (middle run, then each run); check {'passes' if ok else 'FAILS'}: {json.dumps(old)}"] + [f"{k}: {v[0]}" + (f" ({', '.join(map(str, v[1:]))})" if len(v) > 1 else "") for k, v in c["sets"].items()]
    lines += ["", "set | bias usual | gentler | " + " | ".join(five) + "   (R2 from T1, FLAIR, both)"]
    lines += [f"{arm} | {v['bias, usual, all'][0]:.3f} | {v['bias, bias, all'][0]:.3f} | " + " | ".join(", ".join(f"{v[f'{x}, {h}'][0]:.3f}" for h in HOWS) if f"{x}, side" in v else "-" for x in five) for arm, v in out["arms"].items()]
    lines += ["", "above 0: the first is better, both scans: less bias by; gentler; " + "; ".join(five)] + [f"{k}: " + "; ".join(f3(v[x]) if x in v else "-" for x in ("less bias by", "gentler", *five)) for k, v in out["compared"].items()]
    lines += ["", "by kind of measure, both scans: whole / own / bias usual   " + " | ".join(["lesion load, T1", *kinds])]
    lines += [f"{arm}: " + " | ".join([f"{v['lesion load, T1, side'][0]:.3f} / - / {v['bias, usual, lesion load, T1'][0]:.3f}"] + [f"{v[f'whole, {g}, side'][0]:.3f} / {v[f'own, {g}, side'][0]:.3f} / {v[f'bias, usual, {g}'][0]:.3f}" for g in kinds]) for arm, v in out["arms"].items()]
    lines += ["", "how well it can be told in new people, balanced accuracy, straight line/curve: T1, FLAIR, both. N: as is, P: protocol average out, Y: site average out"]
    lines += [f"{k}, {v['classes']} classes, {v['people']} people, chance {1 / v['classes']:.2f}: " + "; ".join(f"{n} " + ", ".join(f"{w[h][0]:.2f}/{w[h][1]:.2f}" for h in HOWS) for n, w in v["sets"].items()) for k, v in out["scanner"].items()]
    lines += ["", "measured people: " + json.dumps(out["count of people"])]
    (O / "result.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nRESULT DONE", flush=True)


def main():
    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("sets", "reads", "bias", "scanner", "count", "result"))
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--old", type=Path)
    q.add_argument("--fine", type=Path)
    q.add_argument("--wait", type=float, default=2400)
    q.add_argument("--jobs", type=int, default=8)
    a = q.parse_args()
    K.free()
    a.o.mkdir(parents=True, exist_ok=True)
    globals()[a.what](a)


if __name__ == "__main__":
    import aside418  # so that workers load these functions by name

    aside418.main()
