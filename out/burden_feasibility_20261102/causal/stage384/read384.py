"""Stage 384, the two CPU jobs (rules in causal/stage384/NOTES.md, frozen before any score): how well 253 FreeSurfer measures are read from our region codes, the layer before them and
public networks' features, alone and side by side; and, for what passes, stage 376's bias test. Nothing is trained.

  python read384.py prepare O INPUT_FLAGS                     # G1; people, measures, covariates; the cuts (files with one row a person, kept in O on the cluster)
  python read384.py grams O --adni A [--part I/N]             # every block's products between people
  python read384.py arms O --set all|cov --which gate|rest|passed [--jobs J]
  python read384.py gates O --adni A                          # G4, G5; exit 1 if one fails
  python read384.py join O                                    # result.json
  python read384.py rule O [--again F]                        # rule.txt
  python read384.py bias O --adni A [--jobs J]                # the second job: the arms that passed, and their controls
  python read384.py biasrule O --adni A

The reader is stage 371's (score260.kprime_columns on panel_check.LooKernel): five folds of 982 people, ridge, then a Gaussian kernel on what is left. It sees a set of numbers only through
the products between people, so each block's products are saved once per scan and fold, and sets side by side are sums of them. Group results only leave the cluster.
"""
import argparse
import csv
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

SPLITS, VIEWS, HOWS = ("train", "val", "test"), ("T1", "FLAIR"), ("T1", "FLAIR", "side")
REGIONS = tuple(f"g{i:02d}" for i in range(16))
SHORT, LONG, FLAT, FAR = 512, 2048, 1e-6, 20.0
CODES = {"Rc0": "stage330/joined/F16_s42.npz", "Rc1": "stage330/joined/F16_s1.npz", "Rc2": "stage330/joined/F16_s2.npz", "Ra": "stage352/joined/Ap_s42.npz",
         "O": "stage375/joined/V_s0.npz", "Ks": "stage330/joined/F64at512_s42.npz", "Kl": "stage330/joined/F64_s42.npz"}
MORE = {f"{k}{i}": f"stage{n}/exports/adni_n4_96_codebatch_predict0_c512_20k_j3_{form}_scanonly_s{s}.npz" for k, n, form in (("Fi", 273, "cmapenc"), ("Co", 267, "aeenc")) for i, s in enumerate((42, 1, 2))}
LOOKED = {"Lc": "looks/Wc_s42", "La": "looks/Wa_s42", "Gc0": "averaged/Wc_s42", "Gc1": "averaged/Wc_s1", "Gc2": "averaged/Wc_s2", "Ga": "averaged/Wa_s42"}  # MORE and LOOKED: described only, added before any result; left out if a file is missing or holds other people
LAYERS = {"Wc0": "Wc_s42", "Wc1": "Wc_s1", "Wc2": "Wc_s2", "Wa": "Wa_s42", "Wu": "Wu_s42"}
PUBLIC = "SVMDU"
OTHERS = tuple(f"X{i}" for i in range(5))
BLOCKS = [*CODES, *MORE, *LOOKED, *PUBLIC, *(f"{k}f" for k in PUBLIC), *OTHERS, *(f"m{k}" for k in ("Rc0", "Rc1", "Rc2", "Ra")), *(f"{k}c" for k in LAYERS), *LAYERS]  # c: cut to 512; f: full length; m: both scans averaged

three = lambda form: [[p.replace("#", str(i)) for p in form.split("+")] for i in range(3)]
ARMS = {"Rc": three("Rc#"), "Rc+Rc": [["Rc0", "Rc1"], ["Rc0", "Rc2"], ["Rc1", "Rc2"]], "Ra": [["Ra"]], **{k: [[k]] for k in PUBLIC}, "O": [["O"]],
        **{f"Rc+{k}": three(f"Rc#+{k}") for k in (*PUBLIC, "O", "Ks", "Kl")}, **{f"Ra+{k}": [["Ra", k]] for k in (*PUBLIC, "O")}, "Rc+S+V": three("Rc#+S+V"), "Rc+Ra": [["Rc0", "Ra"]],
        **{f"{k}f": [[f"{k}f"]] for k in PUBLIC}, "Rc+Sf": three("Rc#+Sf"), "Rc+Vf": three("Rc#+Vf"), "Ra+Mf": [["Ra", "Mf"]], "Ra+Df": [["Ra", "Df"]],
        "Wc": three("Wc#"), "Wa": [["Wa"]], "Wu": [["Wu"]], "Wcc": three("Wc#c"), "Wac": [["Wac"]], "Wuc": [["Wuc"]], "Wc+S": three("Wc#+S"), "Wc+V": three("Wc#+V"), "Wa+M": [["Wa", "M"]],
        "Wa+D": [["Wa", "D"]], "mean of scans, Rc": three("mRc#"), "mean of scans, Ra": [["mRa"]], **{f"Rc+{x}": [["Rc0", x]] for x in OTHERS},
        "Fi": three("Fi#"), "Co": three("Co#"), "Fi+Fi": [["Fi0", "Fi1"], ["Fi0", "Fi2"], ["Fi1", "Fi2"]], "Co+Co": [["Co0", "Co1"], ["Co0", "Co2"], ["Co1", "Co2"]],
        **{f"{k}+{x}": three(f"{k}#+{x}") for k in ("Fi", "Co") for x in "SV"}, "Rc+Fi": three("Rc#+Fi#"), "Rc+Co": three("Rc#+Co#"),
        "Lc": [["Lc"]], "La": [["La"]], "Gc": three("Gc#"), "Ga": [["Ga"]], "Gc+S": three("Gc#+S"), "Lc+S": [["Lc", "S"]], "La+M": [["La", "M"]]}
GATE = ("Rc", "Ra", "Rc+O", *(f"Rc+{x}" for x in OTHERS))
MAIN_LEVEL, FOUR = 95.0, 98.75
BOTH = "both scans"
# question: (arms that gain, arms they are set against, seed 42 alone?, line, level)
ASK = {"S raises": (("Rc+S",), ("Rc+Rc",), False, .02, MAIN_LEVEL), "V raises": (("Rc+V",), ("Rc+Rc",), False, .02, FOUR),
       "EDGE": (("Rc+S", "Rc+V"), ("Ra+M", "Ra+D"), True, .02, FOUR), "PUBLIC ALONE": (("S", "V"), ("M", "D"), True, .01, FOUR), "LAYER": (("Wc",), ("Rc",), False, .02, FOUR)}
CUT = ("LAYER cut to 512", (("Wcc",), ("Rc",), False, .01, FOUR))
BESIDE = {**{f"Rc+{k} - Rc+Rc": ((f"Rc+{k}",), ("Rc+Rc",), False) for k in ("M", "D", "U", "O", "Ks", "Kl", "Sf", "Vf")}, "Rc+Ra - Rc+Rc (seed 42 with seed 1)": (("Rc+Ra",), ("Rc+Rc",), True),
          "Rc+S+V - Rc+S": (("Rc+S+V",), ("Rc+S",), False), **{f"Rc+{k} - Rc": ((f"Rc+{k}",), ("Rc",), True) for k in "SVMDU"}, **{f"Ra+{k} - Ra": ((f"Ra+{k}",), ("Ra",), True) for k in "SVMDU"},
          "Rc - Ra": (("Rc",), ("Ra",), True), "Rc+(M,D) - Ra+(M,D)": (("Rc+M", "Rc+D"), ("Ra+M", "Ra+D"), True), "Rc+(S,V) - Ra+(S,V)": (("Rc+S", "Rc+V"), ("Ra+S", "Ra+V"), True),
          "(S,V) - (M,D), full": (("Sf", "Vf"), ("Mf", "Df"), True), "(S,V) - random": (("S", "V"), ("U",), True), "Wa - Ra": (("Wa",), ("Ra",), True), "Wc - Wa": (("Wc",), ("Wa",), True),
          "Wc - Wu": (("Wc",), ("Wu",), True), "Wa - Wu": (("Wa",), ("Wu",), True), "Wcc - Rc": (("Wcc",), ("Rc",), False), "Wac - Ra": (("Wac",), ("Ra",), True), "Wcc - Wac": (("Wcc",), ("Wac",), True),
          "Wc+S - Rc+S": (("Wc+S",), ("Rc+S",), False), "Wc+V - Rc+V": (("Wc+V",), ("Rc+V",), False), "Wc+(S,V) - Wa+(M,D)": (("Wc+S", "Wc+V"), ("Wa+M", "Wa+D"), True),
          "finer whole-brain network: Fi - Co": (("Fi",), ("Co",), False), "Fi+S - Co+S": (("Fi+S",), ("Co+S",), False), "Fi+V - Co+V": (("Fi+V",), ("Co+V",), False), "Rc+Fi - Rc+Co": (("Rc+Fi",), ("Rc+Co",), False),
          "Rc+Fi - Rc+Rc": (("Rc+Fi",), ("Rc+Rc",), False), "Fi+S - Fi+Fi": (("Fi+S",), ("Fi+Fi",), False), "Co+S - Co+Co": (("Co+S",), ("Co+Co",), False),
          "averaged weights: Gc - Rc": (("Gc",), ("Rc",), False), "Ga - Ra": (("Ga",), ("Ra",), True), "Gc - Ga": (("Gc",), ("Ga",), True), "Gc+S - Rc+S": (("Gc+S",), ("Rc+S",), False),
          "eight looks averaged: Lc - Rc": (("Lc",), ("Rc",), True), "La - Ra": (("La",), ("Ra",), True), "Lc - La": (("Lc",), ("La",), True), "Lc+S - Rc+S": (("Lc+S",), ("Rc+S",), True)}
KEEP_G4, SHUFFLED, KEEP_BIAS = 1e-4, .01, 5e-4


# --- people, measures, covariates, cuts --------------------------------------------------------------------------------


def code_file(path, ids=None):
    """(2, 1552, units), checked against `ids`."""
    with np.load(path) as d:
        who = [d[f"ids_{s}"].astype(str) for s in SPLITS]
        if ids is not None and not all(np.array_equal(p, q) for p, q in zip(who, ids)):
            raise SystemExit(f"G1 FAILS: {path} holds other people, or another order")
        return np.concatenate([d[f"code_{s}"] for s in SPLITS], axis=1), who


def tidy(z):
    """Scaled values of a very long set, held within FAR."""
    return np.clip(z, -FAR, FAR)


def top(rows, n_train, k=32):
    """(2, people, columns) -> each scan's k strongest components, fitted on the 1,121 training people, turned so that every column has the same size (stage 375's `public`)."""
    from scipy.linalg import hadamard

    out = []
    for x in rows:
        x = x.astype(np.float64)
        mean, sd = x[:n_train].mean(0), x[:n_train].std(0)
        on = sd > FLAT
        z = tidy((x[:, on] - mean[on]) / sd[on])
        lam, vec = np.linalg.eigh(z[:n_train] @ z[:n_train].T)
        lam, vec = lam[::-1][:k], vec[:, ::-1][:, :k]
        out.append(z @ (z[:n_train].T @ vec) / np.sqrt(lam))
    return (np.stack(out) @ (hadamard(k) / np.sqrt(k))).astype(np.float32)


def covariates(a, ids, rows):
    """Stage 381's columns: scanner, field strength, site, protocol; the brain mask's five; age; sex. Returns them and which of the 982 have all."""
    import score281
    import swap_tests as SW

    every = np.concatenate(ids).astype(str)
    values, _, _, _ = score281.clinical_labels(a, every, list(ids[0]))
    acq, mask, who = SW.acquisition_table(a.manifest, a.anchors, every), {}, every[rows]
    for r in csv.DictReader(open(a.manifest)):
        try:
            mask[r["subject"]] = [float(r[k]) for k in ("mask_ml_t1", "mask_ml_flair", "mask_dice", "cut_ml_t1", "cut_ml_flair")]
        except ValueError:
            pass
    at = np.array([i for i, s in enumerate(who) if s in acq and s in mask and all(x in values[s] for x in ("age", "male"))])
    who = who[at]
    cov = np.hstack([np.array([acq[s] for s in who], dtype=float), [mask[s] for s in who], [[values[s]["age"], values[s]["male"]] for s in who]])
    cov = cov[:, (np.abs(cov - np.median(cov, 0)) > 1e-9).sum(0) >= 10]
    return cov, at


def prepare(a):
    import all371 as X
    import score375 as V

    O, A = Path(a.o), Path(a.adni)
    (O / "local").mkdir(parents=True, exist_ok=True)
    code, ids = code_file(A / CODES["Rc0"])
    for k, f in CODES.items():
        x, _ = code_file(A / f, ids)
        assert x.shape[2] == (LONG if k == "Kl" else SHORT), (k, x.shape)
    left_out = []
    for k, f in MORE.items():
        try:
            assert code_file(A / f, ids)[0].shape[2] == SHORT
        except (OSError, KeyError, AssertionError, SystemExit) as e:
            left_out.append(k[:2])
            print("left out:", k, type(e).__name__, flush=True)
    for k, run in LOOKED.items():
        files = [O / f"{run}_{g}.npz" for g in REGIONS]
        if all(f.exists() for f in files):
            np.save(O / f"local/{k}.npy", np.concatenate([np.load(f)["x"] for f in files], axis=2))
        else:
            left_out.append(k)
    (O / "local/left_out.json").write_text(json.dumps(sorted(set(left_out))))
    people = [ids[0], np.concatenate(ids[1:])]
    names, rows, y, held, seed = X.table(people, a)
    y = y[:, [names.index(x) for x in X.NAMES]]
    cov, at = covariates(a, ids, rows)
    everyone, n_train = np.concatenate(ids), len(ids[0])
    if not np.array_equal(np.load(O / "ids.npy").astype(str), everyone):
        raise SystemExit("G1 FAILS: the GPU job's people are others, or in another order")
    np.savez(O / "local/people.npz", y=y, rows=rows, held=held, seed=seed, cov=cov, at=at, n_train=n_train)
    region = V.region_of_box(Path(V.__file__).parent.parent / "stage330/maps330.npz", A / "stage212/parcels212.npz")
    for k in PUBLIC:
        f = O / f"features_{k}.npz"
        if f.exists() and not (O / f"local/{k}.npy").exists():
            x = V.public(f, region, dict(zip(SPLITS, ids)))
            np.save(O / f"local/{k}.npy", np.concatenate([x[s] for s in SPLITS], axis=1))
    from joblib import Parallel, delayed

    def one(k, g):
        with np.load(O / f"layers/{LAYERS[k]}_{g}.npz") as d:
            return top(d["x"], n_train)

    for k in LAYERS:
        if not (O / f"local/{k}c.npy").exists():
            np.save(O / f"local/{k}c.npy", np.concatenate(Parallel(n_jobs=a.jobs)(delayed(one)(k, g) for g in REGIONS), axis=2))
    print(f"PREPARED {len(rows)} people, {int(held.sum())} scored; {cov.shape[1]} covariates of {len(at)} people, {int(held[at].sum())} scored", flush=True)


# --- the products between people --------------------------------------------------------------------------------------


def chunks_of(O, A, block):
    """The block's numbers in pieces (2, 1552, columns)."""
    n_train = int(np.load(O / "local/people.npz")["n_train"])
    if block in CODES:
        yield code_file(A / CODES[block])[0]
    elif block in MORE:
        yield code_file(A / MORE[block])[0]
    elif block in OTHERS:  # S of other people, shuffled within the training people and within the scored ones (stage 376's check 4)
        with np.load(O / "local/people.npz") as d:
            rows, held = d["rows"], d["held"]
        r, order = np.random.default_rng([384, OTHERS.index(block)]), np.arange(len(rows))
        for group in (np.flatnonzero(~held), np.flatnonzero(held)):
            order[group] = r.permutation(group)
        x = np.load(O / "local/S.npy")
        y = x.copy()
        y[:, rows] = x[:, rows[order]]
        yield y
    elif block[0] == "m":
        x = code_file(A / CODES[block[1:]])[0].astype(np.float64)
        yield np.stack([sum((v - v[:n_train].mean(0)) / (v[:n_train].std(0) + 1e-12) for v in x) / 2] * 2)  # the same in both places: read as "T1"
    elif block in LAYERS:
        for g in REGIONS:
            with np.load(O / f"layers/{LAYERS[block]}_{g}.npz") as d:
                yield d["x"]
    elif block[0] in PUBLIC and block.endswith("f"):
        with np.load(O / f"features_{block[0]}.npz") as d:
            x = d["features"]
        for i in range(0, x.shape[1], 64):
            yield x[:, i : i + 64].transpose(0, 2, 1, 3).reshape(2, x.shape[2], -1)
    else:
        yield np.load(O / f"local/{block}.npy")


def exists(O, block):
    if block in MORE or block in LOOKED:
        return (block[:2] if block in MORE else block) not in json.loads((O / "local/left_out.json").read_text())
    return block[0] not in PUBLIC or len(block) > 2 or (O / f"features_{block[0]}.npz").exists()


def people_of(O, which):
    import code_to_code as T

    with np.load(O / "local/people.npz") as d:
        rows, y, held, cov, at, seed = (d[k] for k in ("rows", "y", "held", "cov", "at", "seed"))
    if which == "cov":
        rows, y, held = rows[at], y[at], held[at]
    folds = [(np.setdiff1d(np.arange(len(rows)), h), h) for h in T.fold_list(len(rows))]
    return SimpleNamespace(rows=rows, y=y, held=held, cov=np.column_stack([np.ones(len(rows)), (cov - cov.mean(0)) / cov.std(0)]) if which == "cov" else None, folds=folds, seed=int(seed))


def without(c, x, fit):
    """x with the covariates taken out, learned on `fit`."""
    return x if c is None else x - c @ np.linalg.lstsq(c[fit], x[fit], rcond=None)[0]


def gram(O, A, block):
    out = O / f"local/gram_{block}.npz"
    if out.exists():
        return
    t0, sets, very_long = time.time(), {w: people_of(O, w) for w in ("all", "cov")}, block in LAYERS or block.endswith("f")
    k = {(w, v): np.zeros((5, len(p.rows), len(p.rows))) for w, p in sets.items() for v in range(2)}
    wide = {key: np.zeros(5) for key in k}
    for piece in chunks_of(O, A, block):
        for (w, v), total in k.items():
            p, x = sets[w], np.asarray(piece[v], dtype=np.float64)[sets[w].rows]
            for f, (fit, _) in enumerate(p.folds):
                z = x
                if very_long:
                    sd = x[fit].std(0)
                    on = sd > FLAT
                    z = tidy((x[:, on] - x[fit][:, on].mean(0)) / sd[on])
                z = without(p.cov, z, fit)
                z = (z - z[fit].mean(0)) / (z[fit].std(0) + 1e-12)
                if very_long:
                    z = tidy(z)
                total[f] += z @ z.T
                wide[w, v][f] += z.shape[1]
    for key in k:
        for f in range(5):
            if wide[key][f] > LONG:
                k[key][f] *= SHORT / wide[key][f]
                wide[key][f] = SHORT
    new = out.with_name(f".{block}.{os.getpid()}.npz")
    np.savez(new, **{f"{w}_{v}": x for (w, v), x in k.items()}, **{f"{w}_{v}_columns": x for (w, v), x in wide.items()})
    os.replace(new, out)
    print(f"GRAM {block}: {time.time() - t0:.0f} s", flush=True)


def grams(a):
    from joblib import Parallel, delayed

    O, A = Path(a.o), Path(a.adni)
    todo = [b for b in BLOCKS if exists(O, b)]
    Parallel(n_jobs=a.jobs)(delayed(gram)(O, A, b) for b in reversed(todo))
    print("GRAMS", len(todo), flush=True)


# --- the reader on products ------------------------------------------------------------------------------------------


def joined(O, blocks, how, which):
    """(5, n, n) products of the blocks side by side, and the number of columns per fold."""
    k, wide = 0.0, 0.0
    for b in blocks:
        with np.load(O / f"local/gram_{b}.npz") as d:
            for v in {"T1": (0,), "FLAIR": (1,), "side": (0,) if b[0] == "m" else (0, 1)}[how]:
                k, wide = k + d[f"{which}_{v}"], wide + d[f"{which}_{v}_columns"]
    return k, wide


def kernel_of(k, wide, fit, out, grid):
    """What panel_check.LooKernel holds, from products between people: a design whose products are k's, and the Gaussian kernels."""
    k_ff, k_of, size = k[np.ix_(fit, fit)], k[np.ix_(out, fit)], np.diag(k)
    lam, u = np.linalg.eigh(k_ff)
    on = lam > lam[-1] * 1e-10
    lam, u = np.sqrt(lam[on]), u[:, on]
    design = lambda x: np.column_stack([np.ones(len(x)), x])
    kernels = {}
    far = np.maximum(size[fit][:, None] + size[fit][None] - 2 * k_ff, 0)
    away = np.maximum(size[out][:, None] + size[fit][None] - 2 * k_of, 0)
    for g in grid["gammas"]:
        w, vec = np.linalg.eigh(np.exp(-g / wide * far))
        kernels[g] = np.maximum(w, 0.0), vec, np.exp(-g / wide * away)
    return SimpleNamespace(design_train=design(u * lam), design_test=design(k_of @ u / lam), alphas=grid["alphas"], kernels=kernels)


def read_one(O, blocks, how, which):
    """1 - R2 of every measure, (1 + 1,000 resamples of the scored people, 253)."""
    import bias304 as F
    import score260

    p, grid = people_of(O, which), score260.GRIDS["wide"]
    m = (p.y - p.y.mean(0)) / p.y.std(0)
    k, wide = joined(O, blocks, how, which)
    pred, seen = np.zeros(m.shape), np.zeros(m.shape)
    for f, (fit, out) in enumerate(p.folds):
        y = without(p.cov, m, fit)
        pred[out] = score260.kprime_columns(kernel_of(k[f], wide[f], fit, out, grid), y[fit], grid["ridge"])[0]
        seen[out] = y[out]
    return F.unread(F.weights(int(p.held.sum()), p.seed), seen[p.held], pred[p.held])


def file_of(O, which, arm, run, how):
    return O / "parts" / f"{which}_{arm.replace(' ', '').replace(',', '_')}_{run}_{how}.npy"


def arm_part(O, which, arm, run, how):
    path = file_of(O, which, arm, run, how)
    if not path.exists():
        t0, x = time.time(), read_one(O, ARMS[arm][run], how, which)
        if not np.isfinite(x).all():
            raise SystemExit(f"{arm} {run} {how}: not finite")
        new = path.with_name(f".{path.name}.{os.getpid()}.npy")
        np.save(new, x)
        os.replace(new, path)
        print(f"ARM {which} {arm} {run} {how}: {time.time() - t0:.0f} s", flush=True)


def ready(O):
    return [k for k, runs in ARMS.items() if all(exists(O, b) for r in runs for b in r)]


def asked():
    return sorted({x for new, old, *_ in [*ASK.values(), CUT[1]] for x in (*new, *old)})


def arms(a):
    from joblib import Parallel, delayed

    O = Path(a.o)
    (O / "parts").mkdir(exist_ok=True)
    names = [k for k in ready(O) if a.which == "rest" or k in (GATE if a.which == "gate" else asked())]
    todo = [(k, r, h) for k in names for r in range(len(ARMS[k])) for h in (HOWS if not k.startswith("mean") else ("side",))]
    Parallel(n_jobs=a.jobs)(delayed(arm_part)(O, a.set, *t) for t in todo)
    print("ARMS", a.set, a.which, len(todo), "parts", flush=True)


# --- gates and results -----------------------------------------------------------------------------------------------


def reading(O, arm, scans, which="all"):
    """R2, (runs, 1 + resamples, 253)."""
    get = lambda h: 1 - np.stack([np.load(file_of(O, which, arm, r, h)) for r in range(len(ARMS[arm]))])
    return get("side") if scans == BOTH else (get("T1") + get("FLAIR")) / 2


def gates(a):
    import all371 as X

    O, A, out = Path(a.o), Path(a.adni), {}
    for arm, form in (("Rc", "stage371/parts/bias_F16_{h}_{i}.npz"), ("Ra", "stage371/parts/bias_Ap_{h}_{i}.npz"), ("Rc+O", "stage376/parts/bias_FV_{h}_{i}.npz")):
        far, all_draws, seen = 0.0, 0.0, 0
        for h in HOWS:
            mine = np.stack([np.load(file_of(O, "all", arm, r, h)) for r in range(len(ARMS[arm]))])
            for i in range(X.CHUNKS):
                with np.load(A / form.format(h=h, i=i)) as d:
                    at = [X.NAMES.index(x) for x in d["names"].astype(str)]
                    gap = np.abs(mine[:, :, at] - d["unread"])
                    far, all_draws, seen = max(far, float(gap[:, 0].max())), max(all_draws, float(gap.max())), seen + len(at)
        assert seen == 3 * 253
        out[f"G4 {arm}"] = {"largest distance": far, "over the resamples": all_draws, "passes": far <= KEEP_G4}
    w = X.weights(X.COUNTS)
    for scans in (BOTH, "one scan"):
        base = float(reading(O, "Rc", scans)[0, 0] @ w)
        v = [float(reading(O, f"Rc+{x}", scans)[0, 0] @ w) - base for x in OTHERS]
        out[f"G5 {scans}"] = {"five shuffles": v, "mean": float(np.mean(v)), "passes": float(np.mean(v)) < SHUFFLED}
    (O / "gates.json").write_text(json.dumps(out, indent=1))
    ok = all(v["passes"] for v in out.values())
    print("GATES", "PASS" if ok else "FAIL", json.dumps(out), flush=True)
    return ok


def ends(x, level):
    half = (100 - level) / 2
    return [float(x[0]), float(np.percentile(x[1:], half)), float(np.percentile(x[1:], 100 - half))]


def gain(O, spec, w, scans, which="all"):
    """The gain of the first arms over the second, (1 + draws,): seed 42 alone with people drawn again, or the middle of three copies with people and copies drawn again."""
    import fair344

    new, old, one = spec[:3]
    line = lambda k: (lambda x: x[0] if one else fair344.drawn(x) if len(x) == 3 else x[0])(reading(O, k, scans, which) @ w)
    return np.mean([line(k) for k in new], axis=0) - np.mean([line(k) for k in old], axis=0)


def word(v, line):
    return "PASSES" if v[0] >= line and v[1] > 0 else "no gain worth having" if v[2] < line else "can't tell"


def groups():
    import all371 as X
    import score376 as Y

    fam = {f: X.weights(f) for f in X.FAMILIES}
    return {X.COUNTS: X.weights(X.COUNTS), "without thickness": np.mean([v for k, v in fam.items() if k != "cortical thickness"], axis=0), **fam, **{g: Y.weights(g) for g in ("253, plain mean", "the 84", "the other 169", *Y.SINGLE)}}


def join(a):
    O, g = Path(a.o), groups()
    main, have = next(iter(g)), ready(O)
    if not all(v["passes"] for v in json.loads((O / "gates.json").read_text()).values()):
        raise SystemExit("a gate fails")
    out = {"questions": {}, "beside": {}, "codes": {}, "without U": "U" not in have}
    for name, spec in [*ASK.items(), CUT]:
        v = ends(gain(O, spec, g[main], BOTH), spec[4])
        out["questions"][name] = {"gain": v, "line": spec[3], "level": spec[4], "word": word(v, spec[3]), **{k: ends(gain(O, spec, w, s), spec[4]) for k, w, s in
                                  [("one scan", g[main], "one scan"), *((f"both scans, {n}", w, BOTH) for n, w in g.items() if n != main)]}}
    for name, spec in BESIDE.items():
        if all(k in have for k in (*spec[0], *spec[1])):
            out["beside"][name] = {f"{s}; {n}": ends(gain(O, spec, w, s), 95.0) for s in (BOTH, "one scan") for n, w in g.items()}
    for k in have:
        if k.startswith("Rc+X"):
            continue
        for s in (BOTH, "one scan"):
            if s != BOTH and k.startswith("mean"):
                continue
            x = reading(O, k, s)[:, 0]
            out["codes"][f"{k}; {s}"] = {n: float(np.median(x @ w)) for n, w in g.items()} | {"copies": (x @ g[main]).tolist()}
    passed = [k for k in ASK if out["questions"][k]["word"] == "PASSES"]
    cov_parts = all(file_of(O, "cov", k, r, "side").exists() for k in asked() for r in range(len(ARMS[k])))
    if cov_parts:
        out["scanner, age and sex taken out"] = {k: ends(gain(O, ASK[k], g[main], BOTH, "cov"), ASK[k][4]) for k in ASK}
    out["passed"] = passed
    (O / "result.json").write_text(json.dumps(out, indent=1))
    print("JOINED; passed:", passed, flush=True)


def said(q, name, d):
    """The words of the rules."""
    if q["word"] != "PASSES":
        return q["word"]
    adj = d.get("scanner, age and sex taken out", {}).get(name)
    more = "" if adj is None else "; MAY BE THE SCANNER" if adj[1] <= 0 else "; stands with scanner, age and sex taken out"
    if q["both scans, without thickness"][0] < q["gain"][0] / 2:
        more += "; the gain falls under half without cortical thickness"
    if name == "EDGE":
        return ("THE PUBLIC FEATURES WIDEN THE LEAD" if "PUBLIC ALONE" in d["passed"] else "THE LEAD OF OUR CODES STAYS; THE PUBLIC FEATURES HELP BOTH ALIKE") + more
    if name == "LAYER":
        c = d["questions"][CUT[0]]
        return ("THE LAYER HOLDS MORE" if c["word"] == "PASSES" else "THE LAYER HOLDS MORE, NEEDS THE FULL LENGTH") + more
    return {"PUBLIC ALONE": "CONTRASTIVE READS BETTER"}.get(name, "RAISES") + more


def rule(a):
    O = Path(a.o)
    d, g = json.loads((O / "result.json").read_text()), json.loads((O / "gates.json").read_text())
    f = lambda v: f"{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]"
    lines = ["GATES"] + [f"  {k}: {'passes' if v['passes'] else 'FAILS'} ({v.get('largest distance', v.get('mean')):.1e})" for k, v in g.items()]
    again = json.loads(Path(a.again).read_text()) if a.again else None
    if again:
        lines.append(f"  G6 counted again: {'passes' if again['agrees'] else 'FAILS'} (largest distance {again['largest distance']:.1e})")
    if not (all(v["passes"] for v in g.values()) and (again is None or again["agrees"])):
        lines.append("A GATE FAILS: NOTHING IS COMPARED")
    else:
        lines.append("\nQUESTIONS, both scans, 253 measures, families alike")
        for k, q in d["questions"].items():
            lines += [f"  {k}: {f(q['gain'])} (line {q['line']}, {q['level']}%): {said(q, k, d)}", f"     one scan {f(q['one scan'])}" + ("; scanner, age, sex out " + f(d["scanner, age and sex taken out"][k]) if k in d.get("scanner, age and sex taken out", {}) else "")]
            lines += [f"     {n[12:]:36s} {f(v)}" for n, v in q.items() if n.startswith("both scans, ")]
        lines += [f"  the layer beside the untrained layer, {k}: {f(v)}" for n in ("Wc - Wu", "Wa - Wu") if n in d["beside"] for k, v in ((n + "; " + x, y) for x, y in d["beside"][n].items() if x.endswith("alike"))]
        lines.append("\nDESCRIBED ONLY. both scans; one scan")
        for k, v in d["beside"].items():
            m = next(iter(v)).split("; ", 1)[1]
            lines.append(f"  {k:40s} {f(v[f'{BOTH}; {m}'])}; {f(v[f'one scan; {m}'])}")
        lines.append("\nR2 of each code")
        lines += [f"  {k:32s} " + " ".join(f"{x:.3f}" for n, x in v.items() if n != "copies") + "   copies " + " ".join(f"{x:.3f}" for x in v["copies"]) for k, v in d["codes"].items()]
        lines.append("  columns: " + "; ".join(n for n in next(iter(d["codes"].values())) if n != "copies"))
    text = "\n".join(lines) + "\n"
    (O / "rule.txt").write_text(text)
    print(text, flush=True)


# --- bias, for what passed -------------------------------------------------------------------------------------------


def bias_arms(O):
    passed = json.loads((O / "result.json").read_text())["passed"]
    return passed, sorted({x for q in passed for x in (*ASK[q][0], *ASK[q][1])} | {"Rc"}) if passed else []


def bias_part(O, arm, run, how):
    """ways323.estimate for the 253 measures, its fold's fits on this stage's kernels: price, unread, bias gentler and usual, (1,001, 253) each."""
    import all371 as X
    import bias304 as F
    import panel_check
    import score260
    import ways323 as M

    path = O / "bias" / f"{arm}_{run}_{how}.npz"
    if path.exists():
        return
    t0, p = time.time(), people_of(O, "all")
    m, w = (p.y - p.y.mean(0)) / p.y.std(0), F.weights(int(p.held.sum()), p.seed)
    ks, wide = joined(O, ARMS[arm][run], how, "all")
    ways, got = (M.GENTLE, "as now"), {k: np.zeros((len(w), 253)) for k in ("price", "bias", "usual")}
    chunks = np.array_split(np.arange(253), 18)
    drawn = [F.studies(m[:, j], X.NAMES[j], F.K) for j in range(253)]
    side = lambda i, c: np.hstack([drawn[j][i] for j in c])
    left = {(way, i): np.zeros((len(m), 253 * F.K), np.float32) for way in ways for i in (0, 1)}
    pm = np.zeros(m.shape)
    for f, (fit, out) in enumerate(p.folds):
        kern = kernel_of(ks[f], wide[f], fit, out, score260.GRIDS["wide"])
        panel_check.LooKernel = lambda *_a, **_k: kern  # fold_fits takes this stage's kernels
        for c in chunks:
            t, y = side(0, c), side(1, c)
            pm[np.ix_(out, c)], fits = M.fold_fits(None, None, m[np.ix_(fit, c)], t[fit], y[fit])
            cols = slice(c[0] * F.K, (c[-1] + 1) * F.K)
            for way in ways:
                left[way, 0][out, cols], left[way, 1][out, cols] = t[out] - fits[way][0], y[out] - fits[way][1]
    for j in range(253):
        cols = slice(j * F.K, (j + 1) * F.K)
        t, y = (drawn[j][i][p.held] for i in (0, 1))
        got["price"][:, j] = F.price(w, t, y).mean(1)
        for key, way in (("bias", ways[0]), ("usual", ways[1])):
            got[key][:, j] = F.left(w, *(left[way, i][p.held][:, cols].astype(np.float64) for i in (0, 1))).mean(1)
    new = path.with_name(f".{path.stem}.{os.getpid()}.npz")
    np.savez(new, unread=F.unread(w, m[p.held], pm[p.held]), **got)
    os.replace(new, path)
    print(f"BIAS {arm} {run} {how}: {time.time() - t0:.0f} s", flush=True)


def bias(a):
    from joblib import Parallel, delayed

    O = Path(a.o)
    passed, names = bias_arms(O)
    if not passed:
        print("BIAS: no question passed, nothing to run", flush=True)
        return
    (O / "bias").mkdir(exist_ok=True)
    todo = [(k, r, h) for h in ("side", "T1", "FLAIR") for k in names for r in range(len(ARMS[k]))]
    print(f"BIAS: {passed}; {len(todo)} parts", flush=True)
    bias_part(O, *("Rc", 0, "side"))
    gap = bias_gap(O, Path(a.adni), 1)
    if gap > KEEP_BIAS:
        raise SystemExit(f"the bias of Rc is not stage 371's: {gap:.1e}")
    Parallel(n_jobs=a.jobs)(delayed(bias_part)(O, *t) for t in todo)


def bias_gap(O, A, runs):
    import all371 as X
    import ways323 as M

    far = 0.0
    for h in HOWS if runs == 3 else ("side",):
        mine = np.stack([np.load(O / "bias" / f"Rc_{r}_{h}.npz")["bias"] for r in range(runs)])
        for i in range(X.CHUNKS):
            with np.load(A / f"stage371/parts/bias_F16_{h}_{i}.npz") as d:
                at = [X.NAMES.index(x) for x in d["names"].astype(str)]
                far = max(far, float(np.abs(mine[:, 0][:, at] - d["bias"][:runs, list(d["ways"].astype(str)).index(M.GENTLE), 0]).max()))
    return far


def biasrule(a):
    import fair344

    O, g = Path(a.o), groups()
    passed, names = bias_arms(O)
    out = {"passed": passed, "Rc against stage 371, largest distance of a measure": bias_gap(O, Path(a.adni), 3), "questions": {}, "codes": {}}
    if out["Rc against stage 371, largest distance of a measure"] > KEEP_BIAS:
        raise SystemExit(f"the bias of Rc is not stage 371's: {out}")

    def left(arm, scans, key):
        get = lambda h: np.stack([np.load(O / "bias" / f"{arm}_{r}_{h}.npz")[key] for r in range(len(ARMS[arm]))])
        return get("side") if scans == BOTH else (get("T1") + get("FLAIR")) / 2

    for scans in (BOTH, "one scan"):
        for key in ("bias", "usual"):
            for q in passed:
                new, old, one = ASK[q][:3]
                line = lambda k, w: (lambda x: x[0] if one or len(x) == 1 else fair344.drawn(x))(left(k, scans, key) @ w)
                for n, w in g.items():
                    v = ends(np.mean([line(k, w) for k in old], axis=0) - np.mean([line(k, w) for k in new], axis=0), 95.0)  # above 0: the new code leaves less
                    out["questions"][f"{q}; {scans}; {key}; {n}"] = {"less bias by": v, "word": "less bias" if v[0] >= .02 and v[1] > 0 else "no gain worth having" if v[2] < .02 else "can't tell"}
            for k in names:
                out["codes"][f"{k}; {scans}; {key}"] = float(np.median(left(k, scans, key)[:, 0] @ g[next(iter(g))]))
    out["codes"]["nothing adjusted"] = float(np.load(O / "bias/Rc_0_side.npz")["price"][0] @ g[next(iter(g))])
    (O / "bias.json").write_text(json.dumps(out, indent=1))
    print("BIAS RULE", {k: v for k, v in out["questions"].items() if k.endswith("alike")}, out["codes"], flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("prepare", "grams", "arms", "gates", "join", "rule", "bias", "biasrule"))
    p.add_argument("o")
    for flag in ("--adni", "--bank2", "--anchors", "--freesurfer", "--manifest", "--demographics", "--apoe", "--plasma", "--mmse", "--tables146", "--tables173", "--ashs", "--again"):
        p.add_argument(flag)
    p.add_argument("--set", default="all", choices=("all", "cov"))
    p.add_argument("--which", default="rest", choices=("gate", "rest", "passed"))
    p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args()
    good = {"prepare": prepare, "grams": grams, "arms": arms, "gates": gates, "join": join, "rule": rule, "bias": bias, "biasrule": biasrule}[a.cmd](a)
    return 1 if good is False else 0


if __name__ == "__main__":
    raise SystemExit(main())
