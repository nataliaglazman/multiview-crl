"""Stage 502, gate 5: the formula worked out and scored again. Numbers of a scan by scipy; the shared patterns by Cholesky and scipy's SVD, the falling line by sklearn; the seven measures and graphs by the second
reader and PC (stages 433, 488, 489), the 253 measures by stage 478's second reader; own intervals and words.
Shared with the first program: who the people are, their folds and measures, the made-up scenes, studies and draws of people, the readers of the landscapes and the simulated scans; S1's numbers of everybody (checked on six).
  python recount502.py numbers | real V1|S1 [jobs] | graphs [jobs] | measures [jobs] | vectors | scenes [jobs] | simulated [jobs] | compare"""
import json
import sys

import numpy as np

import free502 as F

O, N = F.O, F.N
AGAIN = [("Va", 1), ("Vb", 1), ("Sa", 1), ("Sb", 1)]
SCENES = [(q, d, k) for q in ("disc05", "stripes05") for d in (0, 1) for k in ("V", "P")]


def by_hand(x, brain, version):
    """One scan's numbers, from the words of RULES.md and stage 476's."""
    from scipy.ndimage import convolve, gaussian_filter

    draw, v = int(version[1:]), x.astype(np.float64)
    if version[0] == "P":
        w, gaps, wide = np.random.default_rng(draw).normal(size=(12, 3, 3, 3)), [1] * 4 + [2] * 4 + [3] * 4, [2.5] * 13
        blurs = [0] * 4 + [.7] * 4 + [1.4] * 4
    else:
        r = np.random.default_rng([502, 2, draw])
        w = r.normal(size=(12, 3, 3, 3))
        gaps = r.integers(1, 5, 12).tolist()
        wide, blurs = r.uniform(1, 4, 13).tolist(), [.7 * (g - 1) for g in gaps]
    mask = np.zeros(x.size, bool)
    mask[brain] = True
    mask = mask.reshape(x.shape)
    keep = np.zeros_like(mask)
    keep[::2, ::2, ::2] = mask[::2, ::2, ::2]
    v, out = np.where(mask, v, 0), []
    near = lambda y, sd: gaussian_filter(np.where(mask, y, 0), sd, mode="constant")[keep] / gaussian_filter(mask.astype(np.float64), sd, mode="constant")[keep]
    for f, g, b, sd in zip(w, gaps, blurs, wide):
        f = f - f.mean()
        full = np.zeros((2 * g + 1,) * 3)
        full[::g, ::g, ::g] = f / np.linalg.norm(f)
        out.append(near(np.abs(convolve(gaussian_filter(v, b, mode="constant") if b else v, full, mode="constant")), sd))
    return np.concatenate([*out, near(v, wide[12])])


def coordinates(raw, n, maps):
    """Scaled numbers as places on the training people's patterns."""
    from scipy.linalg import eigh

    k, gram = raw.shape[1] // maps, np.zeros((len(raw), n))
    for m in range(maps):
        x = np.asarray(raw[:, m * k:(m + 1) * k], np.float64)
        spread = x[:n].std(axis=0)
        x = (x - x[:n].mean(axis=0)) / np.clip(spread, np.percentile(spread, 5), None)
        x = np.minimum(np.maximum(x, -5), 5)
        x -= x[:n].mean(axis=0)
        for i in range(0, k, 20000):
            gram += np.dot(x[:, i:i + 20000], x[:n, i:i + 20000].T)
    lam, u = eigh(gram[:n])
    good = lam > lam.max() * 1e-9
    return np.dot(gram, u[:, good]) / np.sqrt(lam[good]), lam[good].mean() / n


def split(x):
    """scipy's decomposition; where its faster routine gives up, the slower steady one (added 31 Dec 21:15 GMT, before any result was opened: see frozen_at.txt)."""
    from scipy.linalg import svd

    try:
        return svd(x, full_matrices=False)
    except np.linalg.LinAlgError:
        return svd(x, full_matrices=False, lapack_driver="gesvd")


def pairs(a, b, ua, ub, alpha):
    """Directions of a and b that agree best, held back by alpha."""
    from scipy.linalg import cholesky, solve_triangular

    a, b = a - a.mean(0), b - b.mean(0)
    la, lb = (cholesky(x.T @ x / len(x) + alpha * u * np.eye(x.shape[1]), lower=True) for x, u in ((a, ua), (b, ub)))
    left, r, right = split(solve_triangular(lb, solve_triangular(la, a.T @ b / len(a), lower=True).T, lower=True).T)
    on = r > 1e-6 * r[0]
    return solve_triangular(la.T, left[:, on]), solve_triangular(lb.T, right[on].T)


def left_out(a, b, ua, ub, alpha, out):
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        inside = np.setdiff1d(np.arange(len(a)), out)
        wa, wb = pairs(a[inside], b[inside], ua, ub, alpha)
        x, y = a[out] @ wa, b[out] @ wb
        x, y = x - x.mean(0), y - y.mean(0)
        return (x * y).sum(0) / np.sqrt((x**2).sum(0) * (y**2).sum(0) + 1e-300)


def mean_line(five):
    return np.mean([x[:min(map(len, five))] for x in five], axis=0)


def falls(x):
    from sklearn.isotonic import IsotonicRegression

    return np.clip(IsotonicRegression(increasing=False).fit_transform(np.arange(len(x)), x), 0, None)


def formula(raw, n, maps, jobs=1):
    """[T1's, FLAIR's] numbers, training people first -> shared patterns at spread 1, strengths, chance level, penalty."""
    from joblib import Parallel, delayed

    import recount502 as me

    (a, ua), (b, ub) = (coordinates(x, n, maps) for x in raw)
    a_, b_, parts = a[:n], b[:n], np.array_split(np.random.default_rng(476).permutation(n), 5)
    run = lambda what: Parallel(n_jobs=jobs)(delayed(me.left_out)(*x) for x in what)
    for alphas in (np.logspace(-3, 2, 21), np.logspace(-3, 5, 33)):
        r = run([(a_, b_, ua, ub, q, o) for q in alphas for o in parts])
        lines = [mean_line(r[5 * i:5 * i + 5]) for i in range(len(alphas))]
        best = int(np.argmax([(np.clip(x, 0, None) ** 2).sum() for x in lines]))
        if best < len(alphas) - 1:
            break
    s = falls(lines[best])
    s = s[s > 0]
    wa, wb = pairs(a_, b_, ua, ub, alphas[best])
    unit = [x @ w[:, :len(s)] / (x[:n] @ w[:, :len(s)]).std(0) for x, w in ((a, wa), (b, wb))]
    way = np.sign(unit[0][0])
    r = run([(a_, b_[np.random.default_rng([502, d]).permutation(n)], ua, ub, alphas[best], o) for d in range(3) for o in parts])
    return [x * way for x in unit], s, max(falls(mean_line(r[5 * d:5 * d + 5]))[0] for d in range(3)), float(alphas[best])


def told(f, t, cut):
    unit, s, chance, _ = f
    holds = lambda y: int((np.cumsum(y**2) / (y**2).sum() < .99).sum()) + 1
    k = int((s > chance).sum()) if cut == "chance" else min(holds(s), 512, len(s))
    if cut == "share":
        k = min(k, holds((s[:k] / s[0]) ** (1 + 2 * t)))
    if not k:
        return None
    loud = (s[:k] / s[0]) ** (1 + 2 * t)
    turn = np.linalg.qr(np.random.default_rng(398).standard_normal((k, k)))[0]
    return [x[:, :k] * loud / np.sqrt(np.mean(loud**2)) @ turn for x in unit]


def numbers():
    """S1's numbers of six people by scipy, and what the first program saved."""
    from joblib import Parallel, delayed

    import recount502 as me

    both, n, _ = N.scans()
    rows, far = [0, n // 2, n - 1, n, (n + len(both[0])) // 2, len(both[0]) - 1], {}
    for x, view in zip(both, N.VIEWS):
        brain, theirs = N.brain_of(x, n), np.load(O / f"local/raw_S1_{view}.npy", mmap_mode="r")
        mine = np.stack(Parallel(n_jobs=6)(delayed(me.by_hand)(np.asarray(x[r]), brain, "S1") for r in rows))
        far[view] = float((np.abs(mine - theirs[rows]) / np.maximum(theirs[:n].std(0), 1e-12)).max())
    F.write(O / "again/numbers.json", far)
    print("NUMBERS", far, flush=True)


def real(version, jobs):
    both, n, at = N.scans()
    if version == "V1":  # straight from the scans
        raw = [np.stack([np.asarray(y).ravel()[brain] for y in x]) for x in both for brain in [np.flatnonzero((np.asarray(x[:n]).reshape(n, -1) != 0).mean(0) >= .5)]]
    else:
        raw = [np.load(O / f"local/raw_{version}_{v}.npy", mmap_mode="r") for v in N.VIEWS]
    f = formula(raw, n, 1 if version == "V1" else 13, jobs)
    ts, far = json.loads((O / f"parts1/code_{version}.json").read_text()), {}
    with np.load(O / f"local/fit_{version}.npz") as d:
        far["held back"], far["chance"] = abs(float(d["alpha"]) - f[3]), abs(float(d["chance"]) - f[2])
    for name, x in ts.items():
        z = np.stack([y[at] for y in told(f, x["t"], "chance" if name == "f" else "share")])
        with np.load(O / f"local/{version[0]}{name}_{version[1:]}.npz") as d:
            first = d["clean"]
        far[f"{name}, numbers kept"] = abs(first.shape[2] - z.shape[2])
        one, two = (sum(c @ c.T for c in y) for y in (first, z))
        far[f"{name}, products between people"] = float(np.abs(one - two).max() / np.abs(np.diag(one)).mean())
        np.savez(O / f"local/again{version[0]}{name}_{version[1:]}.npz", clean=z)
    F.write(O / f"again/real_{version}.json", far)
    print("REAL AGAIN", version, far, flush=True)


def graph(version, draw):
    import recount489 as R9

    R9.MAIN = {version: (f"again{version}", False, 0)}
    R9.one(version, draw)


def measures(version, draw):
    """The 253 measures by stage 478's second reader."""
    from threadpoolctl import threadpool_limits

    p = F.F1.people()
    N.older()
    sys.path.append(str(F.C / "stage478"))
    import read420 as A
    import recount478 as S

    groups, gw = A.P.groups_of()
    y, guess = (p.y - p.y.mean(0)) / p.y.std(0), np.zeros(p.y.shape)
    kind = {"c": "one"}.get(version, f"again{version}")
    with np.load(O / f"local/{kind}_{draw}.npz") as d:
        z = [S.alike(c.astype(np.float64), np.flatnonzero(~p.held)) for c in d["clean"]]
    with threadpool_limits(limits=1):
        for fit, out in p.folds:
            x = np.hstack([S.alike(c, fit) for c in z])
            guess[out] = S.reader(x, x[out], y, fit)
    got = S.explained(y[p.held], guess[p.held], np.arange(int(p.held.sum()))[None]) @ gw[:253, groups.index(A.MAIN)]
    F.write(O / f"again/measures_{version}_{draw}.json", float(got[0]))
    print("MEASURES AGAIN", version, draw, round(float(got[0]), 4), flush=True)


def vectors():
    from sklearn.linear_model import Ridge

    out = {}
    for d in range(F.DRAWS):
        x = F.drawn(d)
        f = formula([y.astype(np.float64) for y in x], F.PAIRS, 1)
        for name, how in (("F", (0., "chance")), ("O", (1.25, "share"))):
            z = told(f, *how)
            both = []
            for v in range(2):
                c, u = z[v][F.PAIRS:], x[v][F.PAIRS:]
                c = (c - c[:6000].mean(0)) / c[:6000].std(0)
                left = u[6000:] - Ridge(alpha=6).fit(c[:6000], u[:6000]).predict(c[6000:])
                both.append((1 - (left**2).mean(0) / u[6000:].var(0)).tolist())
            out[f"{name} {d}"] = both
    F.write(O / "again/vectors.json", out)
    print("VECTORS AGAIN", len(out), flush=True)


def scene(name, draw, kind):
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        x, own, _ = F.drawings(name, draw)
        f = formula([x[:, v].reshape(len(x), -1).astype(np.float64) if kind == "V" else F.flat_maps(x[:, v]) for v in range(2)], F.PAIRS, 1 if kind == "V" else 13)
        z = told(f, *((0., "chance") if kind == "V" else (1.25, "share")))
    return name, draw, kind, None if z is None else [c[F.PAIRS:] for c in z], own


def scenes(jobs):
    from joblib import Parallel, delayed

    import recount502 as me

    for name, draw, kind, z, own in Parallel(n_jobs=jobs)(delayed(me.scene)(*x) for x in SCENES):
        sys.path.append(str(F.C / "stage387"))
        import read332 as R

        F.write(O / f"again/scene_{name}_{draw}_{kind}.json", [y.tolist() for y in ([np.zeros(8)] * 2 if z is None else [R.read(c, own, "cuda") for c in z])])
    print("SCENES AGAIN", len(SCENES), flush=True)


def simulated(jobs):
    """V's one fit on the simulated scans, read as the free formula and as V with our cut and t."""
    raw = []
    for view in ("t1_04", "flair"):
        x = F.Bank(view)
        n = len(x.a)
        brain = np.flatnonzero((np.asarray(x.a).reshape(n, -1) != 0).mean(0) >= .5)
        raw.append(np.concatenate([np.asarray(y, np.float32).reshape(len(y), -1)[:, brain] for y in (x.a, x.b)]))
    f = formula(raw, n, 1, jobs)
    with np.load(O / "local/simulated_V1.npz") as d:
        first = {k: d[k] for k in ("unit", "s", "chance")}
    z, w = told(f, 0., "chance"), F.said(first, 0., "chance")
    mine, theirs = np.stack([y[n:] for y in z]), w
    far = {"numbers kept": abs(mine.shape[2] - theirs.shape[2])}
    if mine.shape == theirs.shape:
        one, two = (sum(c @ c.T for c in y) for y in (theirs, mine))
        far["products between people"] = float(np.abs(one - two).max() / np.abs(np.diag(one)).mean())
    F.write(O / "again/simulated.json", far)
    print("SIMULATED AGAIN", far, flush=True)


def ends(x, how):
    import recount489 as R9

    return [float(v) for v in (R9.graph_ends(x) if how == "graph" else R9.draw_ends(x))]


def words(get, part2):
    """get(version, what) -> (copies, 1 + draws). Every word of RULES.md, once more."""
    def gap(a, b, what, how):
        x, y = get(a, what), get(b, what)
        x, y = (np.repeat(v, 3, 0) if len(v) == 1 else v for v in (x, y))
        return ends(x - y, how)

    def well(v):
        return "DOES AS WELL" if v[0] >= -.005 and v[1] > -.015 else "COSTS" if v[0] < -.005 and v[2] < 0 else "CAN'T TELL"

    a, b, c, d = gap("Va", "Pa", "measures", "draws"), gap("Va", "c", "measures", "draws"), gap("Sa", "Pa", "measures", "draws"), gap("Vb", "Pb", "score", "graph")
    out = {"1": well(a), "2": "STILL AHEAD" if b[0] >= .015 and b[1] > 0 else "NOT AHEAD", "3": well(c), "4": "DOES AS WELL" if d[1] > -.05 else "WORSE GRAPH" if d[0] <= -.05 and d[2] < 0 else "CAN'T TELL"}
    for k, (kept, of) in part2.items():
        out[k] = "KEEPS IT" if kept >= (9 if of == 10 else of) else "SOMETIMES" if kept else "LOSES IT"
    out["in one line"] = "on real scans the lead hangs on the filters" if out["2"] == "NOT AHEAD" else "the filters can go: the scan's own voxels are enough" if out["1"] == "DOES AS WELL" else "the filters help on real scans, but the lead over the contrastive network doesn't hang on them"
    n = sum([out["F, vectors"] == "KEEPS IT", out["F, disc05"] == out["F, stripes05"] == "KEEPS IT", out["F, simulated"] == "KEEPS IT"])
    out["elsewhere"] = f"the formula with nothing set by hand keeps what the match leaves out in {n} of 3 other settings"
    return out


def kept_again():
    """How often F and O keep what the match leaves out, counted from the saved readings."""
    out, load = {}, lambda f: json.loads((O / "parts2" / f).read_text())
    how = {"F": ("V chance 0.0", "V chance 0.0"), "O": ("V share 1.25", "P share 1.25")}
    for w, (vec, pic) in how.items():
        out[f"{w}, vectors"] = sum(min(load(f"vectors_{d}.json")[vec]["weak"][0]) >= .4 for d in range(F.DRAWS)), F.DRAWS
        for name, n in F.SETS.items():
            j = 6 if name.startswith("disc") else 7
            out[f"{w}, {name}"] = sum(min(r[j] for r in load(f"scenes_{name}_{d}.json")[pic]["own parts"]) >= .4 for d in range(n)), n
        fits, cut = (["V1"], "chance 0.0") if w == "F" else (["P1", "P2", "P3"], "share 1.25")
        out[f"{w}, simulated"] = sum(min(load("simulated.json")[f"{q} {cut}"][v]["spot"] for v in ("T1", "FLAIR")) >= .4 for q in fits), len(fits)
    return out


def compare():
    load, far, z = lambda f: json.loads((O / f).read_text()), {}, {}
    for v, d in F.tasks():
        with np.load(O / f"parts/{v}_{d}_side.npz") as x:
            z.setdefault(v, []).append({k: x[k] for k in ("score", "measures") if k in x.files})
            if (v, d) in AGAIN:
                twice = load(f"again/{v}_{d}.json")
                far[f"F1 {v}"] = abs(twice["F1"] - float(x["score"][0]))
                far[f"seven {v}"] = float(np.abs(np.array(twice["whole"]) - x["whole"][0]).max())
    for v, d in [*AGAIN, *(("c", s) for s in N.SEEDS)]:
        far[f"253 {v} {d}"] = abs(load(f"again/measures_{v}_{d}.json") - float(z[v][{42: 0, 1: 0 if v != "c" else 1, 2: 2}[d]]["measures"][0]))
    for v in ("V1", "S1"):
        far |= {f"fit {v}, {k}": x for k, x in load(f"again/real_{v}.json").items()}
    far |= {f"fit simulated, {k}": x for k, x in load("again/simulated.json").items()} | {f"numbers {k}": x for k, x in load("again/numbers.json").items()}
    same = []
    for k, both in load("again/vectors.json").items():
        w, d = k.split()
        first = load(f"parts2/vectors_{d}.json")["V chance 0.0" if w == "F" else "V share 1.25"]["weak"]
        gap = max(abs(a - b) for x, y in zip(first, both) for a, b in zip(x, y[30:37]))
        far["R2 vectors"] = max(far.get("R2 vectors", 0), gap)
        same.append((min(first[0]) >= .4) == (min(both[0][30:37]) >= .4))
    for name, d, kind in SCENES:
        how, j = {"V": "V chance 0.0", "P": "P share 1.25"}[kind], 6 if name.startswith("disc") else 7
        first, twice = load(f"parts2/scenes_{name}_{d}.json")[how]["own parts"], load(f"again/scene_{name}_{d}_{kind}.json")
        far["R2 landscapes"] = max(far.get("R2 landscapes", 0), float(np.abs(np.array(first) - twice).max()))
        same.append((min(r[j] for r in first) >= .4) == (min(r[j] for r in twice) >= .4))
    mine, theirs = words(lambda v, k: np.stack([x[k] for x in z[v]]), kept_again()), load("answer.json")["words"]
    most = {"F1": .003, "seven": .003, "253": .003, "R2": .01, "numbers": .02, "fit": .002}
    top = {w: max(x for k, x in far.items() if k.startswith(w + " ")) for w in most}
    ok = bool(all(top[w] <= most[w] for w in most) and all(same) and mine == theirs)
    F.write(O / "again.json", {"largest distances": top, "every distance": far, "kept or not, same in": f"{sum(same)} of {len(same)}", "words, second program": mine, "same words": mine == theirs, "ok": ok})
    print("SECOND PROGRAM", "AGREES" if ok else "DIFFERS", json.dumps(top), f"kept or not the same in {sum(same)} of {len(same)}; same words:", mine == theirs, flush=True)


if __name__ == "__main__":
    from joblib import Parallel, delayed

    import recount502 as me

    (O / "again").mkdir(parents=True, exist_ok=True, mode=0o700)
    a = sys.argv[1:]
    jobs = int(a[-1]) if a[-1].isdigit() else 4
    {"numbers": me.numbers, "real": lambda: me.real(a[1], jobs), "vectors": me.vectors, "simulated": lambda: me.simulated(jobs), "compare": me.compare,
     "graphs": lambda: Parallel(n_jobs=jobs)(delayed(me.graph)(*t) for t in AGAIN) and print("GRAPHS AGAIN", flush=True),
     "measures": lambda: Parallel(n_jobs=jobs)(delayed(me.measures)(*t) for t in [*AGAIN, *(("c", s) for s in N.SEEDS)]) and print("MEASURES AGAIN DONE", flush=True),
     "scenes": lambda: me.scenes(jobs)}[a[0]]()
