"""Stage 466 (rules: RULES.md): a third parcel size, and shares of the sizes per kind of measure. Stage 384's reader and bias; AMIGO through stages 425, 431 and 460. Nothing is trained; group results only.

  python read466.py prepare O ADNI --jobs J    gate 1, products between people
  python read466.py arms O ADNI --jobs J       plain readings
  python read466.py mix O ADNI --jobs J        every share of every size: the codes of rules 1 and 2, all of AMIGO; then the readers put together
  python read466.py numbers O ADNI             numbers.json: what the second program checks
  python read466.py early O ADNI               early.txt: rules 1, 2 and 4 with their gates, before the bias and the described codes are read
  python read466.py rest O ADNI --jobs J       every share, the described codes of ADNI
  python read466.py bias O ADNI --jobs J
  python read466.py result O ADNI              gates, result.json, rule.txt; exit 1 if a gate fails
"""
import argparse
import itertools
import json
import os
import shutil
from pathlib import Path

import numpy as np

import read384 as Q

SEEDS, NEXT = (42, 1, 2), {42: 1, 1: 2, 2: 42}
F16 = "stage330/exports/adni_n4_192_F16_g{:02d}_codebatch_predict0_c32_20k_j3_aeenc_scanonly_s{}_step20000.npz"
F64 = "stage330/exports/adni_n4_192_F64_g{:02d}_codebatch_predict0_c32_20k_j3_aeenc_scanonly_s42_step20000.npz"
OLD64 = "stage330/joined/F64_s42.npz"
FILES = {  # block: (files side by side, numbers a file, step 20,000?)
    **{f"W{s}": ([f"stage421/exports/adni_n4_192_codebatch_predict0_small256w4_c512_20k_j3_aeenc5_scanonly_s{s}_step20000.npz"], 512, True) for s in SEEDS},
    **{f"P{s}": ([F16.format(i, s) for i in range(16)], 32, True) for s in SEEDS},
    "Q": ([F64.format(i) for i in range(64)], 32, True),
    **{f"r{s}": ([f"stage330/joined/F16_s{s}.npz"], 512, False) for s in SEEDS},
    "E": ([f"stage352/exports/adni_n4_192_F16_g{i:02d}_codebatch_predict0_c32_20k_j3_aerecon_scanonly_s42_step20000.npz" for i in range(16)], 32, True),
    **{f"b{s}": ([f"stage427/exports/adni_n4_192_codebatch_predict0_own256share_c512_20k_j3_aerecon5_scanonly_s{s}_step20000.npz"], 512, True) for s in SEEDS},
}
SIZES = {  # code: its sizes, each a list of blocks
    **{f"Best{s}": [[f"W{s}"], [f"P{s}"]] for s in SEEDS}, **{f"Three{s}": [[f"W{s}"], [f"P{s}"], ["Q"]] for s in SEEDS},
    "Copies": [[f"W{s}" for s in SEEDS], [f"P{s}" for s in SEEDS]],
    **{f"WQ{s}": [[f"W{s}"], ["Q"]] for s in SEEDS}, **{f"AE{s}": [[f"b{s}"], ["E"]] for s in SEEDS}, **{f"Own{s}": [[f"W{s}"], [f"r{s}"]] for s in SEEDS},
}
EXCHANGED = {"XThree42": ("Three42", (0, 1, 2)), "XQ42": ("Three42", (2,))}  # code, the sizes whose people are exchanged
PLAIN = {**{k: sum(v, []) for k, v in SIZES.items()}, **{k: [k] for k in FILES}, **{f"{k * 2}{s}": [f"{k}{s}", f"{k}{NEXT[s]}"] for k in "Wr" for s in SEEDS}}
Q.CODES, Q.ARMS = {k: v[0][0] for k, v in FILES.items()}, {k: [v] for k, v in PLAIN.items()}
MIXED = [(k, "side") for k in (*SIZES, *EXCHANGED)] + [(k, h) for h in ("T1", "FLAIR") for k in SIZES if k[:4] in ("Best", "Thre", "Copi")]
FIRST = [(k, "side") for k in (*(f"Best{s}" for s in SEEDS), *(f"Three{s}" for s in SEEDS), "Copies", "XThree42")]  # what rules 1 and 2 and their gates need
BIAS = ["Best42", "Three42", "Three1", "Three2", "Copies"]
AMIGO = {**{f"Best{s}": [f"n{s}", f"r{s}"] for s in SEEDS}, **{f"Two{s}": [f"n{s}", f"n{NEXT[s]}"] for s in SEEDS}, **{f"Par{s}": [f"r{s}", f"r{NEXT[s]}"] for s in SEEDS}, **{f"n{s}": [f"n{s}"] for s in SEEDS}, **{f"r{s}": [f"r{s}"] for s in SEEDS},
         "XBest42": ["n42", "r42"], "XTwo42": ["n42", "n1"]}
AMIGO_MIXED = ["Best42", "Best1", "Best2", "XBest42"]
READERS = ("kind", "measure", "all")
LINE, KEEP, NEAR, SAME = .010, 1e-4, 1e-3, 5e-4
WAYS = {"bias": "gentler adjustment", "usual": "usual adjustment"}
SAID = {Q.BOTH: "side", "T1": "T1", "FLAIR": "FLAIR"}
OUT = ("ST147SV", "ST149SV", "ST148SV", "ST154SV", "ST28SA", "ST152SV", "ST153SV", "ST155SV")  # not among stage 395's 245
STUDIES = int(os.environ.get("S425_STUDIES", 0))  # fewer made-up studies, in the rehearsal only; the job refuses the setting


def shares(n):
    """Every way to share 1 among n sizes in quarters."""
    return [tuple(x / 4 for x in t) for t in itertools.product(range(5), repeat=n) if sum(t) == 4]


def save(path, **x):
    path.parent.mkdir(parents=True, exist_ok=True)
    new = path.with_name(f".{path.stem}.{os.getpid()}.npz")
    np.savez(new, **x)
    os.replace(new, path)


# --- codes ---------------------------------------------------------------------------------------------------------------


def block(adni, k, ids=None):
    """(2 scans, 1,552, numbers) of a block, its files side by side."""
    files, width, last = FILES[k]
    out = []
    for f in files:
        x, who = Q.code_file(Path(adni) / f, ids)
        ids = who if ids is None else ids
        if x.shape[2] != width or not np.isfinite(x).all():
            raise SystemExit(f"GATE 1 FAILS, {k}: {x.shape[2]} numbers, or one is not finite")
        if last:
            with np.load(Path(adni) / f) as d:
                if int(json.loads(str(d["meta"]))["step"]) != 20000:
                    raise SystemExit(f"GATE 1 FAILS, {k}: not step 20,000")
        out.append(x)
    return np.concatenate(out, axis=2), ids


def pieces(_o, adni, k):
    yield block(adni, k)[0]


Q.chunks_of = pieces


def likeness(a, b):
    """How alike two sets of numbers order the people (linear CKA)."""
    a, b = a - a.mean(0), b - b.mean(0)
    return float(((a.T @ b) ** 2).sum() / np.sqrt(((a.T @ a) ** 2).sum() * ((b.T @ b) ** 2).sum()))


def one_gram(o, adni, k):
    import read466  # noqa: F401  a worker gets this stage's codes

    Q.gram(o, adni, k)


def prepare(o, adni, jobs):
    from joblib import Parallel, delayed

    (o / "local").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(adni / "stage384/local/people.npz", o / "local/people.npz")
    with np.load(o / "local/people.npz") as d:
        if d["rows"][d["held"]].min() < int(d["n_train"]):
            raise SystemExit("GATE 1 FAILS: a scored person trained the networks")
        held = int(d["held"].sum())
    ids, codes = None, {}
    for k in FILES:
        codes[k], ids = block(adni, k, ids)
    for name, blocks in PLAIN.items():
        for a, b in itertools.combinations(blocks, 2):
            if codes[a].shape == codes[b].shape and any(np.allclose(x, y) for x in codes[a] for y in codes[b]):
                raise SystemExit(f"GATE 1 FAILS: {name} holds the same code twice, {a} and {b}")
    old, _ = Q.code_file(adni / OLD64, ids)
    stops = json.loads((adni / "stage330/joined.json").read_text())["F64_s42"]["stops"]
    alike, exact = {"own": [], "other": []}, 0
    for i in range(64):
        at = slice(32 * i, 32 * i + 32)
        new, was = codes["Q"][:, :, at].astype(np.float64), old[:, :, at].astype(np.float64)
        if int(stops[f"g{i:02d}"]) == 20000:
            exact += 1
            if not np.array_equal(new, was):
                raise SystemExit(f"GATE 1 FAILS: small parcel {i} is not stage 330's, or its scans or people are exchanged")
        alike["own"] += [likeness(new[v], was[v]) for v in (0, 1)]
        alike["other"] += [likeness(new[v], was[1 - v]) for v in (0, 1)]
    own, other = np.mean(alike["own"]), np.mean(alike["other"])
    if not (exact >= 1 and own > other):
        raise SystemExit(f"GATE 1 FAILS: the small parcels are no more like their own scan ({own:.3f}) than like the other ({other:.3f})")
    (o / "gate1.json").write_text(json.dumps({"small parcels equal to stage 330's": exact, "likeness, own scan": own, "other scan": other}))
    del codes
    Parallel(n_jobs=jobs)(delayed(one_gram)(o, adni, k) for k in FILES)
    print(f"PREPARED {len(FILES)} codes, {sum(len(i) for i in ids)} people, {held} scored; {exact} small parcels exact, likeness {own:.3f} against {other:.3f}; gate 1 passes", flush=True)


# --- ADNI ----------------------------------------------------------------------------------------------------------------


def arm(o, k, how):
    import read466

    read466.Q.arm_part(o, "all", k, 0, how)


def exchange(rows_held):
    """People exchanged within the fitting-only and within the scored ones."""
    r, order = np.random.default_rng(466), np.arange(len(rows_held))
    for g in (np.flatnonzero(~rows_held), np.flatnonzero(rows_held)):
        order[g] = r.permutation(g)
    return order


def of_size(o, blocks, how, f, order=None):
    """Products of a size's blocks in fold f, and its number of columns."""
    k, wide = 0.0, 0.0
    for b in blocks:
        with np.load(o / f"local/gram_{b}.npz") as d:
            for v in {"T1": (0,), "FLAIR": (1,), "side": (0, 1)}[how]:
                k, wide = k + d[f"all_{v}"][f], wide + d[f"all_{v}_columns"][f]
    return (k if order is None else k[np.ix_(order, order)]), wide


def mixture(sizes, share):
    """The sizes scaled to the same spread, then shared out; None: as they are."""
    wide = sum(w for _, w in sizes)
    if share is None:
        return sum(k for k, _ in sizes), wide
    return wide * sum(s / w * k for s, (k, w) in zip(share, sizes) if s), wide


def fifths(fit, fold):
    part = np.random.default_rng([466, fold]).permutation(len(fit)) % 5
    return [(fit[part != j], fit[part == j]) for j in range(5)]


def mix_part(o, name, how, f):
    """One fold: errors of every share on people kept apart inside the fitting people, and every share's prediction for the scored fold."""
    import score260

    path = o / f"mix/{name}_{how}_{f}.npz"
    if path.exists():
        return
    p, grid = Q.people_of(o, "all"), score260.GRIDS["wide"]
    code, swapped = EXCHANGED.get(name, (name, ()))
    m, (fit, out) = (p.y - p.y.mean(0)) / p.y.std(0), p.folds[f]
    sizes = [of_size(o, b, how, f, exchange(p.held) if i in swapped else None) for i, b in enumerate(SIZES[code])]

    def predict(k, wide, a, b):
        return score260.kprime_columns(Q.kernel_of(k, wide, a, b, grid), m[a], grid["ridge"])[0]

    ways, wrong, total, said = shares(len(sizes)), [], sum(((m[b] - m[a].mean(0)) ** 2).sum(0) for a, b in fifths(fit, f)), []
    for w in ways:
        k, wide = mixture(sizes, w)
        wrong.append(sum(((m[b] - predict(k, wide, a, b)) ** 2).sum(0) for a, b in fifths(fit, f)))
        said.append(predict(k, wide, fit, out))
    x = dict(shares=np.array(ways), inside=1 - np.array(wrong) / total, said=np.array(said), plain=predict(*mixture(sizes, None), fit, out))
    if not all(np.isfinite(v).all() for v in x.values()):
        raise SystemExit(f"{name} {how}: not finite")
    save(path, **x)


def choose(inside, kinds, main):
    """inside: (shares, measures), R2 on people kept apart -> each reader's share per measure. kinds: weights of each kind."""
    every = np.zeros(inside.shape[1], int)
    per = every.copy()
    for w in kinds:
        per[w > 0] = (inside @ w).argmax()
    return {"kind": per, "measure": inside.argmax(0), "all": every + (inside @ main).argmax()}


def kinds_of():
    import all371 as X

    return {f: X.weights(f) for f in X.FAMILIES}


def put_together(o, name, how):
    """1 - R2 of every reader, (1 + resamples, 253); and the shares chosen."""
    import all371 as X
    import bias304 as F

    p, kinds, main = Q.people_of(o, "all"), kinds_of(), X.weights(X.COUNTS)
    m = (p.y - p.y.mean(0)) / p.y.std(0)
    pred, took = {r: np.zeros(m.shape) for r in (*READERS, "plain", "half")}, {r: [] for r in READERS}
    for f, (_, out) in enumerate(p.folds):
        with np.load(o / f"mix/{name}_{how}_{f}.npz") as d:
            ways, inside, said, plain = (d[k] for k in ("shares", "inside", "said", "plain"))
        pred["plain"][out] = plain
        pred["half"][out] = said[ways.tolist().index([.5, .5])] if ways.shape[1] == 2 else plain
        for r, at in choose(inside, kinds.values(), main).items():
            pred[r][out] = said[at, :, np.arange(m.shape[1])].T
            took[r].append(ways[at])
    w = F.weights(int(p.held.sum()), p.seed)
    save(o / f"mixed/{name}_{how}.npz", **{r: F.unread(w, m[p.held], x[p.held]) for r, x in pred.items()}, **{f"shares_{r}": np.array(x) for r, x in took.items()})


# --- AMIGO ---------------------------------------------------------------------------------------------------------------


def amigo_code(adni, name):
    """(2 scans, people, numbers) of every block of an AMIGO code, stage 425's saved ones in the order of its volumes."""
    import score425 as S

    out, p = [S.load(adni / "stage425", b) for b in AMIGO[name]], S.People(adni / "stage425")
    for x in out:
        if x.shape != (2, len(p.study), 512) or not np.isfinite(x).all() or np.array_equal(x[0], x[1]):
            raise SystemExit(f"GATE 7 FAILS, {name}: {x.shape}, not finite, or the same for both scans")
    if len(out) == 2 and np.allclose(out[0], out[1]):
        raise SystemExit(f"GATE 7 FAILS: {name} holds the same code twice")
    if name[0] == "X":
        r, order = np.random.default_rng([425, 2]), np.arange(len(p.study))  # the people stage 425 exchanged
        for k in np.unique(p.study):
            i = np.flatnonzero(p.study == k)
            order[i] = r.permutation(i)
        out = [x[:, order] for x in out]
    return p, out


def amigo_kernel(p, codes, share, fit, out, way="left out"):
    import score260
    import score431 as M
    import score460 as V

    both = [[V.product(p, v.astype(np.float64), fit, False) for v in x] for x in codes]
    k, wide = mixture([(sum(b[0] for b in x), 1024) for x in both], share)
    return M.ready(Q.kernel_of(k, wide, fit, out, score260.GRIDS["wide"]), p, fit, float(np.max([b[1] for x in both for b in x])), way)


def amigo_read(o, adni, name):
    """A code read plainly, with both ways to choose the penalty."""
    import score260
    import score425 as S
    import score431 as M

    path = o / f"amigo/parts/{name}.npz"
    if path.exists():
        return
    p, codes = amigo_code(adni, name)
    y, pred, checks = np.zeros(p.y.shape), {w: np.zeros(p.y.shape) for w in M.WAYS}, [np.inf, 0.0]
    for fit, out in p.folds:
        kern, t = amigo_kernel(p, codes, None, fit, out), M.targets(p, fit)
        y[out] = t[out]
        for w in M.WAYS:
            kern.way = w
            pred[w][out] = M.two_steps(kern, t[fit], score260.GRIDS["wide"]["ridge"])[0]
        checks = [float(np.minimum(checks[0], kern.low)), float(np.maximum(checks[1], kern.left))]
    save(path, checks=np.array(checks), **{f"{c}all": 1 - S.share(p, y, pred[w]) for w, c in M.WAYS.items()})


def amigo_mix(o, adni, name, f):
    import score260
    import score431 as M

    path = o / f"amigo/mix/{name}_{f}.npz"
    if path.exists():
        return
    p, codes = amigo_code(adni, name)
    (fit, out), ridge = p.folds[f], score260.GRIDS["wide"]["ridge"]
    ways, wrong, total, said, low = shares(len(codes)), [], 0, [], np.inf
    for i, w in enumerate(ways):
        bad = 0
        for a, b in fifths(fit, f):
            t, kern = M.targets(p, a), amigo_kernel(p, codes, w, a, b)
            bad, total = bad + ((t[b] - M.two_steps(kern, t[a], ridge)[0]) ** 2).sum(0), total + ((t[b] ** 2).sum(0) if i == 0 else 0)
            low = float(np.minimum(low, kern.low))
        wrong.append(bad)
        t, kern = M.targets(p, fit), amigo_kernel(p, codes, w, fit, out)
        said.append(M.two_steps(kern, t[fit], ridge)[0])
        low = float(np.minimum(low, kern.low))
    save(path, shares=np.array(ways), inside=1 - np.array(wrong) / total, said=np.array(said), low=low)


def amigo_together(o, adni, name):
    import score425 as S
    import score431 as M

    p = S.People(adni / "stage425")
    g = S.weights(p)
    y, pred, took, low = np.zeros(p.y.shape), {r: np.zeros(p.y.shape) for r in READERS}, {r: [] for r in READERS}, np.inf
    for f, (fit, out) in enumerate(p.folds):
        y[out] = M.targets(p, fit)[out]
        with np.load(o / f"amigo/mix/{name}_{f}.npz") as d:
            low = float(np.minimum(low, d["low"]))
            for r, at in choose(d["inside"], [g[k] for k in S.GROUPS], g["both kinds"]).items():
                pred[r][out] = d["said"][at, :, np.arange(y.shape[1])].T
                took[r].append(d["shares"][at])
    save(o / f"amigo/mixed/{name}.npz", low=low, **{r: 1 - S.share(p, y, x) for r, x in pred.items()}, **{f"shares_{r}": np.array(x) for r, x in took.items()})


def amigo_bias(o, adni, name):
    """Stage 425's bias with the corrected reader, as stage 460 does it."""
    import score260
    import score425 as S
    import score431 as M

    def kernels(p, x, parts=None):
        for fit, out in p.folds:
            yield fit, out, amigo_kernel(p, x, None, fit, out)

    score260.kprime_columns = M.two_steps  # this worker reads nothing else afterwards that needs the old one: bias parts of ADNI set it back
    S.kernels, S.load = kernels, lambda _o, _n: CODES_HELD[0]
    here = o / "amigo"
    if not (here / "people.npz").exists():
        raise SystemExit("no people.npz for AMIGO")
    S.bias(here, name)


CODES_HELD = [None]


# --- steps ---------------------------------------------------------------------------------------------------------------


def one(o, adni, what, *t):
    """A worker's piece."""
    import score260
    import score425 as S

    import read466 as me

    if what == "mix":
        me.mix_part(o, *t)
    elif what == "amigo read":
        me.amigo_read(o, adni, *t)
    elif what == "amigo mix":
        me.amigo_mix(o, adni, *t)
    elif what == "bias":
        import bias304

        bias304.K = me.STUDIES or bias304.K
        me.Q.bias_part(o, *t, 0, "side")
    elif what == "amigo bias":
        kept = score260.kprime_columns, S.kernels, S.load
        try:
            me.CODES_HELD[0] = me.amigo_code(adni, t[0])[1]
            me.amigo_bias(o, adni, *t)
        finally:
            score260.kprime_columns, S.kernels, S.load = kept
    elif what == "arm":
        me.arm(o, *t)


def run(o, adni, jobs, todo):
    from joblib import Parallel, delayed

    Parallel(n_jobs=jobs, batch_size=1)(delayed(one)(o, adni, *t) for t in todo)


def arms(o, adni, jobs):
    (o / "parts").mkdir(exist_ok=True)
    run(o, adni, jobs, [("arm", k, h) for k in PLAIN for h in Q.HOWS])
    print("ARMS", len(PLAIN) * 3, flush=True)


def shares_of(o, adni, jobs, todo, more=()):
    longest = sorted(todo, key=lambda t: -len(SIZES[EXCHANGED.get(t[0], t)[0]]))
    run(o, adni, jobs, [*more, *(("mix", k, h, f) for k, h in longest for f in range(5))])
    for k, h in todo:
        put_together(o, k, h)


def mix(o, adni, jobs):
    here = o / "amigo"
    here.mkdir(exist_ok=True)
    if not (here / "people.npz").exists():
        (here / "people.npz").symlink_to((adni / "stage425/people.npz").resolve())
    shares_of(o, adni, jobs, FIRST, [("amigo mix", k, f) for k in AMIGO_MIXED for f in range(5)] + [("amigo read", k) for k in AMIGO])
    for k in AMIGO_MIXED:
        amigo_together(o, adni, k)
    print("MIX", len(FIRST), "ADNI,", len(AMIGO_MIXED), "AMIGO", flush=True)


def rest(o, adni, jobs):
    todo = [t for t in MIXED if t not in FIRST]
    shares_of(o, adni, jobs, todo)
    print("REST", len(todo), flush=True)


def bias(o, adni, jobs):
    (o / "bias").mkdir(exist_ok=True)
    run(o, adni, jobs, [("amigo bias", f"{k}{s}") for k in ("Best", "Two", "Par") for s in SEEDS] + [("bias", k) for k in BIAS])
    print("BIAS", len(BIAS) + 9, flush=True)


# --- answers -------------------------------------------------------------------------------------------------------------


def yes(v, each):
    return v[0] >= LINE and v[1] > 0 and min(each) > 0


def word(v, each, good, no):
    return good if yes(v, each) else no if v[2] < LINE else "CAN'T TELL"


def bias_word(counts):
    return {2: "LEAVES LESS", 1: "IN PART"}.get(sum(counts), "NO CLEAR DIFFERENCE")


class Numbers:
    """Every reading by name: R2 after the weights of a group, (1 + resamples,)."""

    def __init__(self, o, adni):
        import score425 as S
        import score431 as M

        self.o, self.g = o, Q.groups()
        self.main = next(iter(self.g))
        p = S.People(adni / "stage425")
        self.ag, self.pre = S.weights(p), M.WAYS["left out"]

    def r(self, k, how="side", reader="kind", n=None):
        x = np.load(Q.file_of(self.o, "all", k, 0, how)) if reader == "plain" else np.load(self.o / f"mixed/{k}_{how}.npz")[reader]
        return (1 - x) @ self.g[n or self.main]

    def three(self, k, *a, **b):
        return np.stack([self.r(f"{k}{s}", *a, **b) for s in SEEDS])

    def amigo(self, k, reader, n="both kinds"):
        if reader == "plain":
            return np.load(self.o / f"amigo/parts/{k}.npz")[f"{self.pre}all"] @ self.ag[n]
        return np.load(self.o / f"amigo/mixed/{k}.npz")[reader] @ self.ag[n]

    def rules(self):
        """The three reading rules: {name: (mean and interval, each s)}."""
        import score425 as S

        full = lambda d: (Q.ends(d.mean(0), 95.0), d[:, 0].tolist())
        a = {k: np.stack([self.amigo(f"Best{s}", "plain") - self.amigo(f"{k}{s}", "plain") for s in SEEDS]) for k in ("Two", "Par")}
        return {"1": full(self.three("Three") - self.r("Copies")), "2": full(self.three("Best") - self.three("Best", reader="plain")), "4, two whole-brain copies": (S.ends(a["Two"]), a["Two"][:, 0].tolist()),
                "4, two parcel copies": (S.ends(a["Par"]), a["Par"][:, 0].tolist())}

    def words(self, rules):
        return {"1": word(*rules["1"], "A THIRD SIZE ADDS", "NOTHING EXTRA"), "2": word(*rules["2"], "THE MIX HELPS", "NO GAIN WORTH HAVING"),
                "4": ("NOT SHOWN", "IN PART", "JOINING TWO SIZES HOLDS IN NEW PEOPLE")[sum(yes(*x) for k, x in rules.items() if k[0] == "4")]}


def numbers(o, adni):
    v = Numbers(o, adni)
    rules = v.rules()
    out = {"adni": {f"{k}; {r}": float(v.r(k, reader=r)[0]) for k in (*(f"Best{s}" for s in SEEDS), *(f"Three{s}" for s in SEEDS), "Copies") for r in ("plain", "kind")},
           "amigo": {f"{k}{s}; plain": float(v.amigo(f"{k}{s}", "plain")[0]) for k in ("Best", "Two", "Par") for s in SEEDS},
           "rules": rules, "words": v.words(rules)}
    (o / "numbers.json").write_text(json.dumps(out, indent=1))
    print("NUMBERS", len(out["adni"]) + len(out["amigo"]), flush=True)


def amigo_checks(o, adni, v):
    """Gate 7: what is wrong, and the numbers."""
    w, bad = v.ag["both kinds"], []
    far = max(abs(float(np.load(o / f"amigo/parts/n{s}.npz")[f"{v.pre}all"][0] @ w) - float(np.load(adni / f"stage460/parts/n{s}.npz")[f"{v.pre}all"][0] @ w)) for s in SEEDS)
    bad += [f"W is not stage 460's: {far:.1e}"] * (not far <= NEAR)
    import score431 as M

    apart, low, left, swapped = 0.0, np.inf, 0.0, {}
    for k in AMIGO:
        with np.load(o / f"amigo/parts/{k}.npz") as d:
            both = [float(d[f"{c}all"][0] @ w) for c in M.WAYS.values()]
            apart, low, left = max(apart, abs(both[0] - both[1])), float(np.minimum(low, d["checks"][0])), float(np.maximum(left, d["checks"][1]))
            if k[0] == "X":
                swapped[f"{k}, plain"] = both[list(M.WAYS).index("left out")]
    for k in AMIGO_MIXED:
        low = float(np.minimum(low, np.load(o / f"amigo/mixed/{k}.npz")["low"]))
    swapped["XBest42, b2"] = float(v.amigo("XBest42", "kind")[0])
    bad += ["a denominator is not above 0"] * (not low > 0) + ["study means are left"] * (not left < 1e-9) + ["the two ways are apart"] * (not apart <= .015)
    bad += [f"exchanged people read {x:+.3f}, {k}" for k, x in swapped.items() if not -.05 <= x <= .01]
    return bad, {"distance to stage 460's W": far, "two ways of choosing the penalty, largest distance": apart, "smallest denominator": low, "largest study mean left": left, "exchanged people read": swapped, "bad": bad}


def reading_checks(o, adni, v, which):
    """Gates 2, 3, 4 and 6: (name, value, limit). which: the mixes that are there."""
    main, mine = v.main, lambda k, h: np.load(Q.file_of(o, "all", k, 0, h))
    apart = lambda a, b: float(np.abs(a - b).max())
    names = {**{f"Best{s}": ("stage454", f"R{s}+n{s}") for s in SEEDS}, **{f"P{s}": ("stage454", f"R{s}") for s in SEEDS}, **{f"W{s}": ("stage454", f"n{s}") for s in SEEDS}}
    best = [float(v.r(f"Best{s}", reader="plain")[0]) for s in SEEDS]
    mixed, again = {(k, h): np.load(o / f"mixed/{k}_{h}.npz") for k, h in which}, json.loads((o / "again.json").read_text())
    return [
        ("2, Best(42) from .352", abs(best[0] - known(adni)[0]), NEAR), ("2, mean of Best from .348", abs(np.mean(best) - known(adni)[1]), NEAR),
        ("2, to stage 454's readings", max(apart(mine(k, h), np.load(Q.file_of(adni / d, "all", w, 0, h))) for k, (d, w) in names.items() for h in Q.HOWS), KEEP),
        ("2, to stage 457's autoencoder", max(apart(mine(f"AE{s}", h), np.load(Q.file_of(adni / "stage457", "all", f"E+b{s}", 0, h))) for s in SEEDS for h in Q.HOWS), KEEP),
        ("3, plain again through the sizes", max(apart(x["plain"], mine(k, h)) for (k, h), x in mixed.items() if k in SIZES), KEEP),
        ("3, halves against plain", max(apart(x["half"], mine(k, h)) for (k, h), x in mixed.items() if k[:4] in ("Best", "Copi")), KEEP),
        ("4, exchanged people read, plain", float((1 - mixed["XThree42", "side"]["plain"][0]) @ v.g[main]), .01), ("4, exchanged people read, b2", float(v.r("XThree42")[0]), .01),
        ("6, largest distance to the second program", again["largest distance"], SAME), ("6, words that differ", again["words that differ"], 0),
    ]


def gates_of(o, adni, v, checks):
    gates = {"1": json.loads((o / "gate1.json").read_text()), **{k: float(x) for k, x, _ in checks}}
    gates["pass"] = bool(all(x <= y for _, x, y in checks))
    bad, gates["7"] = amigo_checks(o, adni, v)
    if not gates["pass"]:
        print("RESULT A GATE FAILS", json.dumps({**gates, "over": [k for k, x, y in checks if not x <= y]}), flush=True)
    return gates, bad


def early(o, adni):
    """Rules 1, 2 and 4 as `result` writes them later, without the bias and what is only described."""
    v = Numbers(o, adni)
    gates, bad = gates_of(o, adni, v, reading_checks(o, adni, v, FIRST))
    if not gates["pass"]:
        return False
    rules = v.rules()
    words = v.words(rules)
    if bad:
        words["4"] = "CAN'T TELL (A CHECK FAILED)"
    f = lambda y: f"{y[0]:+.4f} [{y[1]:+.4f}, {y[2]:+.4f}]"
    lines = ["EARLY: rules 1, 2 and 4; gates 1 to 4, 6 and 7 looked at " + json.dumps(gates)]
    lines += [f"RULE {k[0]}{k[1:]}: {words[k[0]]}  {f(x[0])}; each " + " ".join(f"{y:+.4f}" for y in x[1]) for k, x in rules.items()]
    for k in ("Best", "Three"):
        for r in ("plain", "kind"):
            x = v.three(k, reader=r)
            lines.append(f"R2 {k}; both scans; {r}: {f(Q.ends(x.mean(0), 95.0))}; each " + " ".join(f"{y:+.4f}" for y in x[:, 0]))
    lines += [f"R2 Copies; both scans; {r}: {f(Q.ends(v.r('Copies', reader=r), 95.0))}" for r in ("plain", "kind")]
    (o / "early.txt").write_text("\n".join(lines) + "\n")
    print("EARLY the gates pass; " + json.dumps(words), flush=True)
    return True


def result(o, adni):
    import all371 as X
    import score425 as S

    v = Numbers(o, adni)
    main, mine = v.main, lambda k, h: np.load(Q.file_of(o, "all", k, 0, h))
    apart = lambda a, b: float(np.abs(a - b).max())
    raw = {k: dict(np.load(o / f"bias/{k}_0_side.npz")) for k in BIAS}
    b454 = {s: dict(np.load(adni / f"stage454/bias/R{s}+n{s}_0_side.npz")) for s in SEEDS}
    checks = reading_checks(o, adni, v, MIXED) + [
        ("5, bias of Best(42) to stage 454's", max(apart(raw["Best42"][w], b454[42][w]) for w in WAYS), Q.KEEP_BIAS),
        ("5, made-up studies", max(apart(x["price"], b454[42]["price"]) for x in raw.values()), 1e-9),
        ("5, readings beside the bias", max(apart(x["unread"], mine(k, "side")) for k, x in raw.items()), 1e-6),
    ]
    gates, bad = gates_of(o, adni, v, checks)
    if not gates["pass"]:
        return False
    rules, ends, full = v.rules(), lambda x: Q.ends(x, 95.0), lambda d: {"mean": Q.ends(d.mean(0), 95.0), "each": d[:, 0].tolist()}
    words = v.words(rules)
    if bad:
        words["4"] = "CAN'T TELL (A CHECK FAILED)"
    left = lambda x, w, n=main: x[w] @ v.g[n]
    less = {said: {n: full(np.stack([left(raw["Copies"], w, n) - left(raw[f"Three{s}"], w, n) for s in SEEDS])) for n in v.g} for w, said in WAYS.items()}
    words["3"] = bias_word([yes(x[main]["mean"], x[main]["each"]) for x in less.values()])
    price = b454[42]["price"][0]
    keep = np.array([i for i, n in enumerate(X.NAMES) if n not in OUT])
    count = lambda x: int((x["bias"][0][keep] <= price[keep] / 2).sum())
    out = {"gates": gates, "words": dict(sorted(words.items())), "rules": {k: {"mean": x[0], "each": x[1]} for k, x in rules.items()}, "3, bias, Copies less Three": less}
    out["bias left"] = {"nothing adjusted": float(price @ v.g[main]), **{said: {**{f"Best{s}": ends(left(b454[s], w)) for s in SEEDS}, **{k: ends(left(raw[k], w)) for k in BIAS[1:]}} for w, said in WAYS.items()}}
    out["halved, of 245"] = {**{f"Best{s}": count(b454[s]) for s in SEEDS}, **{k: count(raw[k]) for k in BIAS[1:]}}
    d = out["differences"] = {}
    for said, h in SAID.items():
        for r in ("kind", "plain", "measure", "all"):
            t, b, c = (v.three("Three", h, r), v.three("Best", h, r), v.r("Copies", h, r))
            for n in v.g if r in ("kind", "plain") else (main,):
                T, B, C = (t, b, c) if n == main else (v.three("Three", h, r, n), v.three("Best", h, r, n), v.r("Copies", h, r, n))
                d[f"Three less Copies; {said}; {r}; {n}"], d[f"Three less Best; {said}; {r}; {n}"] = full(T - C), full(T - B)
        for k in ("Best", "Three"):
            for r in READERS:
                for n in v.g if r == "kind" else (main,):
                    d[f"{k}, {r} less plain; {said}; {n}"] = full(v.three(k, h, r, n) - v.three(k, h, "plain", n))
        d[f"Copies, kind less plain; {said}; {main}"] = {"mean": ends(v.r("Copies", h) - v.r("Copies", h, "plain")), "each": []}
    for r in ("kind", "plain"):
        both = {k: v.three(k, reader=r) for k in ("WQ", "AE", "Own", "Best")}
        d[f"W+Q less Best; {Q.BOTH}; {r}"], d[f"Best less the autoencoder's; {Q.BOTH}; {r}"] = full(both["WQ"] - both["Best"]), full(both["Best"] - both["AE"])
        for k, t in (("WW", "whole-brain"), ("rr", "parcel")):
            d[f"as rule 4, in ADNI: Best' less two {t} copies; {Q.BOTH}; {r}"] = full(both["Own"] - v.three(k, reader="plain"))
    d[f"autoencoder's join, kind less plain; {Q.BOTH}"] = full(v.three("AE") - v.three("AE", reader="plain"))
    d[f"Best(42) with an exchanged Q less Best(42); {Q.BOTH}; kind"] = {"mean": ends(v.r("XQ42") - v.r("Best42")), "each": []}
    out["R2"] = {f"{k}; {said}; {r}": full(v.three(k, h, r)) for said, h in SAID.items() for k in ("Best", "Three") for r in ("plain", *READERS)}
    out["R2"] |= {f"Copies; {said}; {r}": {"mean": ends(v.r("Copies", h, r)), "each": []} for said, h in SAID.items() for r in ("plain", *READERS)}
    out["R2"] |= {f"{k}; {Q.BOTH}; {r}": full(v.three(k, reader=r)) for k in ("WQ", "AE", "Own") for r in ("plain", "kind")} | {f"{k}; {Q.BOTH}; plain": full(v.three(k, reader="plain")) for k in ("W", "P", "WW", "r", "rr")}
    out["R2"][f"Q; {Q.BOTH}; plain"] = {"mean": ends(v.r("Q", reader="plain")), "each": []}
    took, kinds = {}, kinds_of()
    for k, order in (("Best", "W P"), ("Three", "W P Q"), ("Copies", "W P"), ("AE", "whole brain, parcels")):
        runs = [np.load(o / f"mixed/{x}_side.npz") for x in (["Copies"] if k == "Copies" else [f"{k}{s}" for s in SEEDS])]
        for n, w in kinds.items():
            took[f"{k} ({order}); {n}"] = np.mean([x["shares_kind"][:, w > 0].mean((0, 1)) for x in runs], 0).round(3).tolist()
        took[f"{k} ({order}); one set for all"] = np.mean([x["shares_all"].mean((0, 1)) for x in runs], 0).round(3).tolist()
    out["mean shares chosen, both scans"] = took
    a, sf = {}, lambda x: {"mean": S.ends(x), "each": x[:, 0].tolist()}
    out["amigo"] = a
    three = lambda k, r, n: np.stack([v.amigo(f"{k}{s}", r, n) for s in SEEDS])
    for n in v.ag:
        for r in ("plain", "kind"):
            for k, t in (("Two", "whole-brain"), ("Par", "parcel")):
                a[f"Best' less two {t} copies; {r}; {n}"] = sf(three("Best", r, n) - three(k, "plain", n))
    for n in ("both kinds", *S.GROUPS):
        a |= {f"R2 {t}; {r}; {n}": sf(three(k, r, n)) for k, t, r in (("Best", "Best'", "kind"), ("Best", "Best'", "plain"), ("Two", "two whole-brain copies", "plain"), ("Par", "two parcel copies", "plain"), ("n", "W", "plain"), ("r", "16 parcels", "plain"))}
    for n in S.GROUPS:
        a[f"mean shares (W, parcels); {n}"] = np.mean([np.load(o / f"amigo/mixed/Best{s}.npz")["shares_kind"][:, v.ag[n] > 0].mean((0, 1)) for s in SEEDS], 0).round(3).tolist()
    ab = {f"{k}{s}": dict(np.load(o / f"amigo/bias/{k}{s}.npz")) for k in ("Best", "Two", "Par") for s in SEEDS}
    if max(apart(x["nothing"], ab["Two42"]["nothing"]) for x in ab.values()) > 1e-9:
        raise SystemExit("AMIGO: the codes met other made-up studies")
    w = v.ag["both kinds"]
    for how in ("gentler", "usual"):
        x = {k: np.stack([ab[f"{k}{s}"][how] @ w for s in SEEDS]) for k in ("Best", "Two", "Par")}
        for k, t in (("Two", "two whole-brain copies"), ("Par", "two parcel copies")):
            a |= {f"bias left, {how}, {t} less Best' (plain)": sf(x[k] - x["Best"]), f"bias left, {how}, {t}": sf(x[k])}
        a[f"bias left, {how}, Best'"] = sf(x["Best"])
    a["bias, nothing adjusted"] = float(ab["Two42"]["nothing"][0] @ w)
    (o / "result.json").write_text(json.dumps(out, indent=1))
    f = lambda y: f"{y[0]:+.4f} [{y[1]:+.4f}, {y[2]:+.4f}]"
    line = lambda k, x: f"  {k}: " + (f"{f(x['mean'])}" + ("; each " + " ".join(f"{y:+.4f}" for y in x["each"]) if x["each"] else "") if isinstance(x, dict) else str(x))
    lines = ["GATES PASS " + json.dumps(gates)]
    lines += [f"RULE 1 (Three less Copies): {words['1']}", line("", out["rules"]["1"]), f"RULE 2 (Best, shares per kind less plain): {words['2']}", line("", out["rules"]["2"]),
              f"RULE 3 (bias, Copies less Three): {words['3']}", *(line(s, x[main]) for s, x in less.items()), f"RULE 4 (AMIGO, Best' less each control, plain): {words['4']}", *(line(k[3:], x) for k, x in out["rules"].items() if k[0] == "4")]
    lines += ["bias left " + json.dumps(out["bias left"]), "halved, of 245 " + json.dumps(out["halved, of 245"])]
    for part in ("differences", "R2", "mean shares chosen, both scans", "amigo"):
        lines += [part] + [line(k, x) for k, x in out[part].items()]
    lines += ["bias by kind"] + [line(f"{s}; {n}", x) for s, y in less.items() for n, x in y.items()]
    (o / "rule.txt").write_text("\n".join(lines) + "\n")
    print("RESULT the gates pass; " + json.dumps(out["words"]), flush=True)
    return True


def known(adni):
    """What stage 454 told of Best: seed 42 and the mean. In the rehearsal the made-up world's own."""
    f = adni / "stage466_world.json"
    if f.exists() and STUDIES:
        return json.loads(f.read_text())
    return .3522, .3476


if __name__ == "__main__":
    import read466 as me  # one module, also for the workers

    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("prepare", "arms", "mix", "numbers", "early", "rest", "bias", "result"))
    q.add_argument("o", type=Path)
    q.add_argument("adni", type=Path)
    q.add_argument("--jobs", type=int, default=1)
    a = q.parse_args()
    if a.what in ("early", "result"):
        raise SystemExit(0 if getattr(me, a.what)(a.o, a.adni) else 1)
    if a.what == "numbers":
        me.numbers(a.o, a.adni)
    else:
        getattr(me, a.what)(a.o, a.adni, a.jobs)
