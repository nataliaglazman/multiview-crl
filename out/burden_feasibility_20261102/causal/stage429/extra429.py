"""Stage 429 (RULES.md, SETUP.md, frozen before this program ran): the parts of the contrastive and the autoencoder's codes that the other can't say, both trained with the fine-detail task.
Saved codes only; group numbers only leave the cluster.
  python extra429.py madeup OUT.txt [--jobs J] [--draws N]                 made-up codes (gate 2)
  python extra429.py gate O --adni A [--jobs J]                            stage 418's saved means again (gate 1)
  python extra429.py read O --adni A [--jobs J] INPUT_FLAGS                the tests
  python extra429.py result O                                              result.txt, result.json"""
import argparse
import json
import pickle
from itertools import permutations
from pathlib import Path

import numpy as np

SEEDS, HOWS, N_TRAIN, UNSEEN = (42, 1, 2), {"T1": (0,), "FLAIR": (1,), "side": (0, 1)}, 1121, 431
NAMES = {"q": "C+", "r": "A+", "c": "C", "e": "A"}
FULL = {"q": "contrastive + task", "r": "autoencoder + task", "c": "contrastive", "e": "autoencoder"}
FAMILIES = (("q", "r"), ("c", "e"))          # the main pair of kinds; the usual ones, described only
LINE, GATE, EQUAL = .015, .002, .01
LEADS, BOTH, SAME = "CONTRASTIVE'S EXTRA PART LEADS", "BOTH HOLD SOMETHING OF THEIR OWN", "ABOUT THE SAME"
GRID = np.logspace(-9, 1, 41)


# --- the line --------------------------------------------------------------------------------------------------------


def line(x, y, new):
    """stage 418's bend418.line (ridge, a penalty a column by leave-one-out), from products between people: faster, the same numbers."""
    m, s = x.mean(0), x.std(0)
    on = s > 1e-6 * max(s.max(), 1e-30)
    x, new = (np.clip((q[:, on] - m[on]) / s[on], -20, 20) for q in (x, new))
    m, c, n = x.mean(0), y.mean(0), len(x)
    x, new = x - m, new - m
    lam, u = np.linalg.eigh(x @ x.T)
    lam, r = np.where(lam > lam[-1] * 1e-12, lam, 0), y - c   # rounding in the empty direction would spoil the leave-one-out errors at the smallest penalties
    uy, u2, best, keep = u.T @ r, u**2, np.full(y.shape[1], np.inf), np.zeros((n, y.shape[1]))
    for p in lam[-1] * GRID:
        h = lam / (lam + p)
        err = (((r - u @ (h[:, None] * uy)) / (1 - 1 / n - u2 @ h)[:, None]) ** 2).mean(0)
        k = err < best
        best[k], keep[:, k] = err[k], uy[:, k] / (lam + p)[:, None]
    return c + (new @ x.T) @ (u @ keep)


def folds_of(n, key, k=5):
    return np.array_split(np.random.default_rng([429, *key]).permutation(n), k)


def crossed(x, y, folds):
    out = np.empty(y.shape)
    for out_ in folds:
        fit = np.setdiff1d(np.arange(len(y)), out_)
        out[out_] = line(x[fit], y[fit], x[out_])
    return out


def pooled(y, p, w):
    """R2 over all columns together, for every draw of people."""
    n = w.sum(1)
    return 1 - (w @ ((y - p) ** 2).sum(1)) / ((w @ y**2 - (w @ y) ** 2 / n[:, None]).sum(1))


def each_r2(y, p, w):
    n = w.sum(1)[:, None]
    total = w @ y**2 - (w @ y) ** 2 / n
    with np.errstate(divide="ignore", invalid="ignore"):
        r = 1 - (w @ (y - p) ** 2) / np.where(total > 1e-9, total, np.nan)
    return r


def draws(n, seed, b=1000):
    r = np.random.default_rng([429, seed])
    return np.vstack([np.ones(n), [np.bincount(r.integers(n, size=n), minlength=n) for _ in range(b)]]).astype(np.float64)


# --- parts -----------------------------------------------------------------------------------------------------------


def say(z, t, s, v):
    """Code t of scan v said by code s of the same scan."""
    return crossed(z[s][v], z[t][v], folds_of(z[t].shape[1], (1,)))


def parts(z, jobs):
    """{(target, source): (2, people, units)}: S; U is the code less S."""
    from joblib import Parallel, delayed

    keys = [(f"{a}{i}", f"{b}{j}", v) for fam in FAMILIES if fam[0] + "42" in z for a in fam for b in fam for i in SEEDS for j in SEEDS if (a, i) != (b, j) for v in (0, 1)]
    got = dict(zip(keys, Parallel(n_jobs=jobs)(delayed(say)(z, *k) for k in keys)))
    return {(t, s): np.stack([got[t, s, 0], got[t, s, 1]]) for t, s, v in keys if v == 0}


def alike(target, source, w, held, key, order=None):
    p = crossed(source if order is None else source[order], target, folds_of(len(target), key))
    return pooled(target[held], p[held], w)


# --- readings --------------------------------------------------------------------------------------------------------


def design(z, s, config, how):
    kind, names = config
    x = [z[n] for n in names] if kind == "codes" else [s[names]] if kind == "S" else [z[names[0]] - s[names]]
    return np.concatenate([b[v] for b in x for v in HOWS[how]], 1)


def configs(z, light=False):
    out = []
    for fam in FAMILIES:
        if fam[0] + "42" not in z:
            continue
        for a, b in (fam, fam[::-1]):
            out += [("codes", (f"{a}{i}",)) for i in SEEDS] + [("codes", (f"{a}{i}", f"{a}{j}")) for n, i in enumerate(SEEDS) for j in SEEDS[n + 1:]]
            if not light:
                out += [(k, (f"{a}{i}", f"{b}{j}")) for k in "SU" for i in SEEDS for j in SEEDS] + [("S", (f"{a}{i}", f"{a}{j}")) for i, j in permutations(SEEDS, 2)]
        out += [("codes", (f"{fam[0]}{i}", f"{fam[1]}{j}")) for i in SEEDS for j in SEEDS]
    return out


def curved(x, y, folds):
    """Stage 418's reader (ridge, then a Gaussian kernel on what is left), fitted on these people only."""
    import bias304 as F
    import code_to_code as T

    p = np.empty(y.shape)
    for out in folds:
        fit = np.setdiff1d(np.arange(len(y)), out)
        a, b = T.standardize(x[fit], x[out])
        c = y[fit].mean(0)
        p[out] = c + F.reader(a, b, y[fit] - c)["kernel"]
    return p


def read_one(z, s, config, how, tables, bend=False):
    """tables: {name: (rows, y, cov, draws of people, weights or None, divisions)} -> {name: (1 + draws, columns)}."""
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        x_all, out = design(z, s, config, how), {}
        for t, (name, (rows, y, cov, w, weigh, times)) in enumerate(tables.items()):
            total = 0
            for i in range(2 if bend else times):
                fs, x = folds_of(len(rows), (2, t, i)), x_all[rows]
                if bend:
                    seen, p = y, curved(x, y, fs)
                elif cov is None:
                    seen, p = y, crossed(x, y, fs)
                else:
                    seen, p = np.empty(y.shape), np.empty(y.shape)
                    one = np.column_stack([np.ones(len(rows)), cov])
                    for o in fs:
                        fit = np.setdiff1d(np.arange(len(rows)), o)
                        b = np.linalg.lstsq(one[fit], y[fit], rcond=None)[0]
                        seen[o] = y[o] - one[o] @ b
                        p[o] = line(x[fit], y[fit] - one[fit] @ b, x[o])
                r = each_r2(seen, p, w)
                total = total + (r if weigh is None else r @ weigh) / (2 if bend else times)
            out[name] = np.asarray(total, np.float32 if weigh is None else np.float64)
        return out


# --- the statistics --------------------------------------------------------------------------------------------------


def ends(v):
    return [float(v[0]), *(float(q) for q in np.nanpercentile(v[1:], [2.5, 97.5]))]


def side_by_side(get, a, b):
    """Test 4 for kinds a, b: X (b with a, less b with b) for each copy of a, and Y (a with b, less a with a) for each copy of b; get(names) -> values by draw."""
    pair = lambda m, n: get((m, n)) if get((m, n)) is not None else get((n, m))
    two = {k: {i: np.mean([pair(f"{k}{i}", f"{k}{j}") for j in SEEDS if j != i], 0) for i in SEEDS} for k in (a, b)}
    x = [np.mean([pair(f"{a}{i}", f"{b}{j}") - two[b][j] for j in SEEDS], 0) for i in SEEDS]
    y = [np.mean([pair(f"{a}{i}", f"{b}{j}") - two[a][i] for i in SEEDS], 0) for j in SEEDS]
    return x, y


def verdict(xs, ys):
    x, y = np.mean(xs, 0), np.mean(ys, 0)
    ex, ey, ed = ends(x), ends(y), ends(x - y)
    if ex[0] >= LINE and ex[1] > 0 and min(v[0] for v in xs) > 0 and ed[1] > 0:
        word = LEADS
    elif min(ex[0], ey[0]) >= LINE and min(ex[1], ey[1]) > 0 and ed[1] <= 0 <= ed[2]:
        word = BOTH
    else:
        word = SAME
    return {"X": ex, "X of each copy": [float(v[0]) for v in xs], "Y": ey, "Y of each copy": [float(v[0]) for v in ys], "X - Y": ed, "word": word,
            "beside": "two autoencoders read better than two contrastive codes" if ed[2] < 0 else ""}


# --- made-up codes ---------------------------------------------------------------------------------------------------


def world(seed, kind, n=UNSEEN, units=512, shared=30):
    """Factors of falling loudness; the measures are mixtures of a few. kind: more (C holds factor 0, A does not), less (the other way round), equal, own (factor 0 in C only, factor 1 in A only)."""
    r = np.random.default_rng([429, 77, seed])
    f = r.standard_normal((n, shared))
    loud = np.r_[1.0, 1.0, np.linspace(1.5, .4, shared - 2)]
    lacks = {"more": {"q": [], "r": [0]}, "less": {"q": [0], "r": []}, "equal": {"q": [], "r": []}, "own": {"q": [1], "r": [0]}}[kind]
    z = {}
    for k in "qr":
        on = loud.copy()
        on[lacks[k]] = 0
        for i in SEEDS:
            z[f"{k}{i}"] = np.stack([(f * on) @ r.standard_normal((shared, units)) / 5 + r.standard_normal((n, units)) for _ in range(2)])
    mix = r.standard_normal((shared, 60)) * (r.random((shared, 60)) < .15)
    mix[:2] = 0
    mix[:, 20:40] = mix[:, :20]   # the same company for factor 1's measures as for factor 0's, so that "own" is even
    mix[0, :20], mix[1, 20:40] = 1.0, 1.0
    return z, f @ mix + 1.2 * r.standard_normal((n, 60))


def standard(z):
    return {k: (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-12) for k, x in z.items()}


def one_world(kind, seed):
    z, y = world(seed, kind)
    z, rows = standard(z), np.arange(272)
    tables = {"253": (rows, y[rows], None, draws(272, 1, 300), np.full((60, 1), 1 / 60), 2)}
    got = {c[1]: read_one(z, {}, c, "side", tables)["253"][:, 0] for c in configs(z, light=True)}
    v = verdict(*side_by_side(got.get, "q", "r"))
    good = {"more": v["X"][1] > 0 and v["word"] == LEADS, "equal": abs(v["X"][0]) < EQUAL and v["word"] == SAME, "less": v["word"] != LEADS, "own": min(v["X"][1], v["Y"][1]) > 0}[kind]
    f3 = lambda e: f"{e[0]:+.3f} [{e[1]:+.3f}, {e[2]:+.3f}]"
    return bool(good), f"{kind} {seed}: C {np.mean([got[(f'q{i}',)][0] for i in SEEDS]):.3f} A {np.mean([got[(f'r{i}',)][0] for i in SEEDS]):.3f} X {f3(v['X'])} Y {f3(v['Y'])} X-Y {f3(v['X - Y'])}: {v['word']}: {'ok' if good else 'WRONG'}"


def madeup(a):
    from joblib import Parallel, delayed

    import bend418

    r = np.random.default_rng(0)
    x, y = r.standard_normal((150, 400)), r.standard_normal((150, 7))
    y[:, :5] += x[:, :5] * 2
    far = float(np.abs(line(x[:100], y[:100], x[100:]) - bend418.line(x[:100], y[:100], x[100:])).max())
    got = Parallel(n_jobs=a.jobs)(delayed(one_world)(k, s) for k in ("more", "equal", "less", "own") for s in range(a.draws * (4 if k == "own" else 1)))
    ok = far < 1e-6 and all(g for g, _ in got)
    text = "\n".join([f"the line against bend418.line, largest distance {far:.1e}", *(t for _, t in got), "MADEUP PASSES" if ok else "MADEUP FAILS"])
    Path(a.o).write_text(text + "\n")
    print(text, flush=True)


# --- the cluster's codes and tables ------------------------------------------------------------------------------------


def files(A):
    import score418u as U

    new = U.found(A)
    return {f"{k}{s}": new[f"{k}{s}"] if k in "qr" else U.base_file(A, f"{k}{s}") for k in NAMES for s in SEEDS}


def load(A):
    import read384 as Q

    want, out = np.load(A / "stage384/ids.npy").astype(str), {}
    for n, f in files(A).items():
        x, who = Q.code_file(f)
        if not np.array_equal(np.concatenate(who), want) or x.shape != (2, N_TRAIN + UNSEEN, 512) or not np.isfinite(x).all() or len(who[0]) != N_TRAIN:
            raise SystemExit(f"A CHECK FAILS: {n}")
        out[n] = x.astype(np.float64)
    return out, (who[0], np.concatenate(who[1:]))


def gate_one(O, name, how):
    import local418 as D

    D.SETS[name] = [name]
    D.read_one(O, name, how)


def gate(a):
    from joblib import Parallel, delayed

    import all371 as X
    import levels_real418 as J
    import read384 as Q

    O, A = Path(a.o), Path(a.adni)
    for d in ("local", "reads"):
        (O / d).mkdir(parents=True, exist_ok=True)
    for f in ("people.npz", "own.npz"):
        if not (O / "local" / f).exists():
            (O / "local" / f).symlink_to((A / "stage418three/local" / f).resolve())
    codes, _ = load(A)
    p = Q.people_of(O, "all")
    for n, x in codes.items():
        if not (O / f"local/gram_{n}.npz").exists():
            J.save(O, n, list(x), p)
    Parallel(n_jobs=a.jobs)(delayed(gate_one)(O, n, h) for n in codes for h in HOWS)
    old, w = json.loads((A / "stage418three/result.json").read_text()), np.r_[X.weights(X.COUNTS), np.zeros(263)]
    mean = {(k, h): float(np.mean([1 - np.load(O / f"reads/{k}{s}_{h}.npy")[0] @ w for s in SEEDS])) for k in NAMES for h in HOWS}
    word, out = {"T1": "T1 alone", "FLAIR": "FLAIR alone", "side": "both scans"}, {}
    for (k, h), v in mean.items():
        was = float(np.mean(old[f"{word[h]}, {FULL[k]}"]["R2"]))
        out[f"{NAMES[k]}, {word[h]}"] = {"now": v, "saved": was, "ok": abs(v - was) <= GATE}
    ok = all(v["ok"] for v in out.values())
    (O / "gate.json").write_text(json.dumps({"passes": ok, "rows": out}, indent=1))
    print("GATE PASSES" if ok else "GATE FAILS", f"largest distance {max(abs(v['now'] - v['saved']) for v in out.values()):.1e}", flush=True)


def tables_of(a, ids):
    import all371 as X
    import bias304 as F
    import extra377 as E
    import read384 as Q

    O = Path(a.o)
    p = Q.people_of(O, "all")
    held = np.asarray(p.held, bool)
    if held.sum() != 272 or (p.rows[held] < N_TRAIN).any() or p.y.shape[1] != 253:
        raise SystemExit("A CHECK FAILS: other people or measures")
    with np.load(O / "local/own.npz") as d:
        y = np.hstack([p.y, d["own"]])[held]
    faint = np.isin(X.NAMES, json.loads((Path(__file__).parent / "groups419.json").read_text())["groups"]["faint"])
    if faint.sum() != 64 or y.shape != (272, 506) or not np.isfinite(y).all():
        raise SystemExit("A CHECK FAILS: the measures")
    main_, zero = X.weights(X.COUNTS), np.zeros(253)
    weigh = np.stack([np.r_[main_, zero], np.r_[zero, main_], np.r_[zero, faint / 64]], 1)
    tables = {"253": (p.rows[held] - N_TRAIN, (y - y.mean(0)) / y.std(0), None, F.weights(272, p.seed), weigh, 10)}
    every, labels = draws(UNSEEN, 2), []
    for key, rows, v, cov, names, fams, _ in E.targets(a, ids, False):
        if key != "clinical":
            continue
        new = rows >= N_TRAIN
        at, v, cov = rows[new] - N_TRAIN, v[new], cov[new]
        sd = v.std(0)
        if (sd == 0).any() or not np.isfinite(v).all():
            raise SystemExit("A CHECK FAILS: a label that does not vary")
        tables[f"clinical {len(tables)}"] = (at, (v - v.mean(0)) / sd, cov, every[:, at], None, 5)
        labels += [{"name": n, "family": f, "people": int(new.sum())} for n, f in zip(names, fams)]
    if len(labels) != 155 or len({x["name"] for x in labels}) != 155:
        raise SystemExit(f"A CHECK FAILS: {len(labels)} labels, not 155")
    return tables, labels


def read(a):
    from joblib import Parallel, delayed

    O, A = Path(a.o), Path(a.adni)
    if json.loads((O / "gate.json").read_text())["passes"] is not True or not (O / "madeup.txt").read_text().rstrip().endswith("MADEUP PASSES"):
        raise SystemExit("A GATE FAILS: nothing is read")
    codes, ids = load(A)
    z = standard({k: x[:, N_TRAIN:] for k, x in codes.items()})
    del codes
    tables, labels = tables_of(a, ids)
    print("labels", len(labels), "in", len(tables) - 1, "groups of people", flush=True)
    held, w = tables["253"][0], tables["253"][3]
    s = parts(z, a.jobs)
    size = {(t, b, v): pooled(z[t][v][held], x[v][held], w) for (t, b), x in s.items() for v in (0, 1)}
    print("parts", len(s), flush=True)
    jobs, order = [], np.random.default_rng([429, 3]).permutation(UNSEEN)
    for fam in FAMILIES:
        for k, other in (fam, fam[::-1]):
            for i, j in permutations(SEEDS, 2):
                for v in (0, 1):
                    for u in (0, 1):
                        for shuffled in (False, True):
                            jobs.append(((k, "whole", u == v, shuffled), z[f"{k}{i}"][v], z[f"{k}{j}"][u]))
                            for m, n in permutations(SEEDS, 2):
                                jobs.append(((k, "extra", u == v, shuffled), (f"{k}{i}", f"{other}{m}", v), (f"{k}{j}", f"{other}{n}", u)))
    left = lambda q: q if isinstance(q, np.ndarray) else z[q[0]][q[2]] - s[q[0], q[1]][q[2]]
    got = Parallel(n_jobs=a.jobs, pre_dispatch="2*n_jobs")(delayed(alike)(left(t), left(b), w, held, (4,), order if key[3] else None) for key, t, b in jobs)
    agree = {}
    for (key, *_), v in zip(jobs, got):
        agree.setdefault(key, []).append(v)
    agree = {k: np.mean(v, 0) for k, v in agree.items()}
    print("agreement", len(jobs), flush=True)
    todo = [(c, h) for c in configs(z) for h in HOWS]
    need = lambda c: {n: z[n] for n in c[1]}
    mine = lambda c: {c[1]: s[c[1]]} if c[0] != "codes" else {}
    reads = dict(zip(todo, Parallel(n_jobs=a.jobs, pre_dispatch="2*n_jobs")(delayed(read_one)(need(c), mine(c), c, h, tables) for c, h in todo)))
    print("reads", len(todo), flush=True)
    light = [(c, h) for c in configs(z, light=True) for h in HOWS]
    first = {"253": tables["253"]}
    bends = dict(zip(light, Parallel(n_jobs=a.jobs, pre_dispatch="2*n_jobs")(delayed(read_one)(need(c), {}, c, h, first, True) for c, h in light)))
    with open(O / "numbers.pkl", "wb") as f:   # readings by draw, no person's value; stays on the cluster
        pickle.dump({"size": size, "agree": agree, "reads": reads, "bends": bends, "labels": labels}, f)
    print("READ DONE", flush=True)


# --- the report --------------------------------------------------------------------------------------------------------


def result(a):
    import extra377 as E

    O = Path(a.o)
    with open(O / "numbers.pkl", "rb") as f:
        d = pickle.load(f)
    labels, size, agree = d["labels"], d["size"], d["agree"]
    names = sorted((k for k in next(iter(d["reads"].values())) if k != "253"), key=lambda k: int(k.split()[1]))
    table = {}
    for (c, h), r in d["reads"].items():
        clin = np.concatenate([r[k] for k in names], 1).astype(np.float64)
        table[c, h] = {"253 measures": r["253"][:, 0], "own parts": r["253"][:, 1], "faintest third": r["253"][:, 2], "clinical labels": np.nanmean(clin, 1), "each label": clin}
    if not all(np.isfinite(v[t][0]).all() for v in table.values() for t in v):
        raise SystemExit("A CHECK FAILS: a reading is not a number")
    for c in {c for c, _ in table}:
        table[c, "one"] = {t: (table[c, "T1"][t] + table[c, "FLAIR"][t]) / 2 for t in table[c, "T1"]}
    SCANS = {"side": "both scans", "one": "one scan (mean)", "T1": "T1 alone", "FLAIR": "FLAIR alone"}
    TARGETS = ("253 measures", "own parts", "faintest third", "clinical labels")
    f3 = lambda e: f"{e[0]:+.3f} [{e[1]:+.3f}, {e[2]:+.3f}]"
    out, lines = {}, ["GATES: " + "; ".join([f"stage 418's means repeat, largest distance {max(abs(v['now'] - v['saved']) for v in json.loads((O / 'gate.json').read_text())['rows'].values()):.1e}", "made-up codes pass"])]

    def note(key, v, text):
        out[key] = v
        lines.append(text)

    mean = lambda f, a_, b_=None: np.mean([f(i, j) for i in SEEDS for j in SEEDS if b_ != a_ or i != j], 0)
    for a_, b_ in FAMILIES:
        tag = "" if a_ == "q" else " (DESCRIBED ONLY: the usual networks)"
        P, R = NAMES[a_], NAMES[b_]
        lines += ["", f"===== {P} against {R}{tag}", "TEST 1, size: pooled R2 of one code said by another of its kind, less by the other kind"]
        for x, y in ((a_, b_), (b_, a_)):
            for v, scan in enumerate(("T1", "FLAIR")):
                own, other = (mean(lambda i, j: size[f"{x}{i}", f"{k}{j}", v], x, k) for k in (x, y))
                note(f"1 {NAMES[x]} {scan}", {"by its own kind": ends(own), "by the other kind": ends(other), "difference": ends(own - other)}, f"  {NAMES[x]}, {scan}: by another {NAMES[x]} {own[0]:.3f}, by {NAMES[y]} {other[0]:.3f}, difference {f3(ends(own - other))}")
        lines.append("TEST 2, agreement of the extra part between two copies (pooled R2): same scan; across T1 and FLAIR; with people shuffled")
        for x in (a_, b_):
            for part in ("extra", "whole"):
                g = {(same, sh): agree[x, part, same, sh] for same in (True, False) for sh in (False, True)}
                note(f"2 {NAMES[x]} {part}", {"same scan": ends(g[True, False]), "across": ends(g[False, False]), "same scan, shuffled": ends(g[True, True]), "across, shuffled": ends(g[False, True]), "across over same": float(g[False, False][0] / g[True, False][0])},
                     f"  {NAMES[x]}, {'extra part' if part == 'extra' else 'whole code (described)'}: same {f3(ends(g[True, False]))}; across {f3(ends(g[False, False]))}; shuffled {g[True, True][0]:+.3f}, {g[False, True][0]:+.3f}; across / same {g[False, False][0] / g[True, False][0]:.2f}")
        lines.append("TEST 3, whole code, the part the other kind can say (S), the extra part alone (U), gain = whole less S; beside it the gain over what another copy of the SAME kind says (described)")
        for t in TARGETS:
            for h, scan in SCANS.items():
                gain = {}
                for x, y in ((a_, b_), (b_, a_)):
                    r = lambda kind, m, h=h, t=t: table[(kind, m), h][t]
                    whole = np.mean([r("codes", (f"{x}{i}",)) for i in SEEDS], 0)
                    S, U = (mean(lambda i, j: r(k, (f"{x}{i}", f"{y}{j}")), x, y) for k in "SU")
                    again = mean(lambda i, j: r("S", (f"{x}{i}", f"{x}{j}")), x, x)
                    gain[x] = whole - S
                    note(f"3 {NAMES[x]} {t} {scan}", {"whole": ends(whole), "S": ends(S), "U": ends(U), "gain": ends(whole - S), "gain over its own kind": ends(whole - again)},
                         f"  {t}, {scan}, {NAMES[x]}: whole {whole[0]:.3f}, S {S[0]:.3f}, U {f3(ends(U))}, gain {f3(ends(whole - S))}; over its own kind {f3(ends(whole - again))}")
                note(f"3 gains, {P} less {R} {t} {scan}", ends(gain[a_] - gain[b_]), f"     gain of {P} less gain of {R}: {f3(ends(gain[a_] - gain[b_]))}")
        lines.append(f"TEST 4, side by side. X: {R} with {P}, less {R} with a second {R}. Y: {P} with {R}, less {P} with a second {P}")
        for t in TARGETS:
            for h, scan in SCANS.items():
                get = lambda m: table[("codes", m), h][t] if (("codes", m), h) in table else None
                v = verdict(*side_by_side(get, a_, b_))
                v["levels"] = {k: float(np.mean([get((f"{x}{i}", f"{y}{j}"))[0] for n, i in enumerate(SEEDS) for j in (SEEDS if x != y else SEEDS[n + 1:])])) for k, x, y in ((f"{P} with {R}", a_, b_), (f"two {P}", a_, a_), (f"two {R}", b_, b_))}
                first = "MAIN VERDICT" if (a_, t, h) == ("q", "253 measures", "side") else "described" if a_ != "q" or h in ("T1", "FLAIR") or t == "own parts" else "second reading"
                note(f"4 {P} {R} {t} {scan}", {**v, "status": first}, f"  {first}: {t}, {scan}: {v['word']}. X {f3(v['X'])} (copies {', '.join(f'{q:+.3f}' for q in v['X of each copy'])}); Y {f3(v['Y'])} (copies {', '.join(f'{q:+.3f}' for q in v['Y of each copy'])}); X less Y {f3(v['X - Y'])}"
                     + "; R2 " + ", ".join(f"{k} {q:.3f}" for k, q in v["levels"].items()) + (f". {v['beside'].upper()}" if v["beside"] else ""))
        lines.append("TEST 4 with stage 418's curved reader, fitted on the same new people (described)")
        for n, t in enumerate(TARGETS[:3]):
            for h in HOWS:
                get = lambda m: d["bends"][("codes", m), h]["253"][:, n] if (("codes", m), h) in d["bends"] else None
                v = verdict(*side_by_side(get, a_, b_))
                note(f"4 curved {P} {R} {t} {SCANS[h]}", v, f"  {t}, {SCANS[h]}: X {f3(v['X'])}, Y {f3(v['Y'])}, X less Y {f3(v['X - Y'])} ({v['word']})")
        lines.append("SINGLE CLINICAL LABELS, named after correction over 155 (Benjamini-Hochberg, 5%)")
        for h in ("side", "one"):
            get = lambda m: table[("codes", m), h]["each label"] if (("codes", m), h) in table else None
            xs, ys = side_by_side(get, a_, b_)
            gains = [np.mean([table[("codes", (f"{x}{i}",)), h]["each label"] - table[("S", (f"{x}{i}", f"{y}{j}")), h]["each label"] for i in SEEDS for j in SEEDS], 0) for x, y in ((a_, b_), (b_, a_))]
            for what, one, two in (("side by side, X (mirror Y)", np.mean(xs, 0), np.mean(ys, 0)), ("gain over S (mirror gain)", *gains)):
                hit = [E.named(v[0], np.nanstd(v[1:], 0)) for v in (one, two)]
                show = lambda v, k: "; ".join(f"{labels[i]['name']} {v[0, i]:+.3f}" for i in sorted(np.flatnonzero(k), key=lambda i: -v[0, i])) or "none"
                note(f"labels {P} {R} {SCANS[h]} {what}", {k: {labels[i]["name"]: ends(v[:, i]) for i in np.flatnonzero(m)} for k, v, m in ((P, one, hit[0]), (R, two, hit[1]))},
                     f"  {SCANS[h]}, {what}: {P} {hit[0].sum()} of 155, {R} {hit[1].sum()}. {P}: {show(one, hit[0])}. {R}: {show(two, hit[1])}")
    (O / "result.json").write_text(json.dumps(out, indent=1))
    (O / "result.txt").write_text("\n".join(lines) + "\n")
    print("RESULT DONE", len(lines), "lines", flush=True)


def main():
    q = argparse.ArgumentParser()
    q.add_argument("cmd", choices=("madeup", "gate", "read", "result"))
    q.add_argument("o")
    q.add_argument("--jobs", type=int, default=4)
    q.add_argument("--draws", type=int, default=3)
    for flag in ("--adni", "--anchors", "--freesurfer", "--manifest", "--demographics", "--apoe", "--plasma", "--mmse", "--tables146", "--tables173", "--ashs"):
        q.add_argument(flag)
    a = q.parse_args()
    globals()[a.cmd](a)


if __name__ == "__main__":
    import extra429   # so that workers load these functions by name

    extra429.main()
