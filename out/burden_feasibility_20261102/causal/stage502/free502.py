"""Stage 502 (RULES.md): how little can the formula be told? Lab PC, no training.
  python free502.py vectors [jobs] | scenes [jobs] | simulated V1|P1|P2|P3 | readings | fit V1|P1|..|S3 | usual | codes [jobs] | look [jobs]
The formula: stages 476 and 481's programs. People, reader, made-up studies and PC: stage 495's. Rows of people stay in this PC's memory (S502_PRIVATE)."""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
O = Path(os.environ.get("S502_PRIVATE", "/dev/shm/stage502_private"))
os.environ["S495_PRIVATE"] = str(O)  # stage 495's programs read and write there
sys.path[:0] = [str(HERE), str(HERE.parent / "stage495")]
import new495 as N  # noqa: E402

F1, N1, C, VIEWS = N.F1, N.N1, N.C, N.VIEWS
CUTS, TS, MOST = ("chance", "share"), (0., 1.25), 512
PAIRS, DRAWS = 1121, 10
RHO = np.r_[np.full(30, .98), .9, .8, .7, .6, .5, .4, .3, np.zeros(20)]  # Figure 1's vectors with 30 strong factors
SETS = {"disc05": 10, "stripes05": 10, "disc02": 3, "stripes02": 3}  # landscapes and their draws
BANK = C.parent / "bank_causal_nofield_fixedpos_s302a"
BUNDLE = C / "stage302/bundles/ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302a_nb1999_codebatch_predict0_c11_20k_s6.npz"
REAL = ("V1", "P1", "P2", "P3", "S1", "S2", "S3")
LEVELS = {"a": .605, "b": .514}  # the usual network's own agreement; the new network's code


def pairs476():
    N.older()
    import pairs476 as P

    return P


# --- the formula ----------------------------------------------------------------------------------------------------------


def equal(x, n, maps):
    """Stage 418's: equal spread over the training people, one map after the other (the 5% stillest places count as the 5% mark), cut at 5 spreads."""
    k = x.shape[1] // maps
    assert k * maps == x.shape[1]
    for i in range(0, x.shape[1], k):
        m = slice(i, i + k)
        s = x[:n, m].std(0, dtype=np.float64)
        x[:, m] = np.clip((x[:, m] - x[:n, m].mean(0, dtype=np.float64)) / np.maximum(s, np.percentile(s, 5)), -5, 5)
    return x


def fit(both, n):
    """both: places (stage 476's) of T1's and FLAIR's numbers, the n training people first. The shared patterns of everybody at spread 1, their strength in people left out, and the chance level."""
    P = pairs476()
    got, wide = P.choose(both, n), False
    if got["edge"] == "high":  # the grid of penalties goes on upwards
        old, P.ALPHAS, wide = P.ALPHAS, np.logspace(-3, 5, 33), True
        got = P.choose(both, n)
        P.ALPHAS = old
    s = got["strength"]
    w = P.Pairs(both, np.arange(n)).at(got["alpha"])
    k = min(int((s > 0).sum()), w[0].shape[1])
    unit = []
    for b, a in zip(both, w):
        x = b["z"] @ a[:, :k]
        unit.append(x / x[:n].std(0))
    way = np.where(unit[0][0] < 0, -1., 1.)  # which way round a pattern counts is free: the first training person's T1 is positive
    unit = [x * way for x in unit]
    top, parts = [], np.array_split(np.random.default_rng(476).permutation(n), P.FOLDS)
    for d in range(3):  # partners shuffled, same penalty, same folds
        order = np.random.default_rng([502, d]).permutation(n)
        z = [dict(both[0], z=both[0]["z"][:n]), dict(both[1], z=both[1]["z"][:n][order])]
        r = [P.alike(*(b["z"][o] @ a for b, a in zip(z, P.Pairs(z, np.setdiff1d(np.arange(n), o)).at(got["alpha"])))) for o in parts]
        top.append(float(P.falling(np.mean([x[:min(map(len, r))] for x in r], 0))[0]))
    return dict(unit=np.stack(unit), s=s[:k], chance=max(top), alpha=got["alpha"], note=json.dumps({"held back": got["alpha"], "at an end": got["edge"], "longer grid": wide, "shared": max(got["count"]), "chance": top}))


def said(f, t, cut):
    """[T1's, FLAIR's] numbers of everybody. share: 99% of the strength and at most 512, then turned down and 99% again (stages 476, 481); chance: every pattern above chance."""
    s, last = f["s"], lambda y: int(np.searchsorted(np.cumsum(y**2) / (y**2).sum(), .99) + 1)
    k = int((s > f["chance"]).sum()) if cut == "chance" else min(last(s), MOST, len(s))
    if k == 0:
        return None
    loud = (s[:k] / s[0]) ** (1 + 2 * t)
    if cut == "share":
        loud = loud[:min(last(loud), k)]
    k = len(loud)
    q = np.linalg.qr(np.random.default_rng(398).standard_normal((k, k)))[0]
    return np.stack([(x[:, :k] * (loud / np.sqrt((loud**2).mean()))) @ q for x in f["unit"]])


def write(path, x):
    tmp = path.with_name(f".{path.name}")
    tmp.write_text(json.dumps(x))
    os.replace(tmp, path)


# --- vectors ----------------------------------------------------------------------------------------------------------------


def straight(code, truth):
    """Figure 1's reader (toylook3.look): a straight line with a small penalty, fitted on 6,000 and scored on 3,000."""
    x = np.c_[(code - code[:6000].mean(0)) / (code[:6000].std(0, ddof=1) + 1e-6), np.ones(len(code))]
    w = np.linalg.solve(x[:6000].T @ x[:6000] + 6 * np.eye(x.shape[1]), x[:6000].T @ truth[:6000])
    return 1 - ((x[6000:] @ w - truth[6000:]) ** 2).mean(0) / truth[6000:].var(0, ddof=1)


def drawn(draw, mixed=False):
    """Training pairs and the 9,000 that are read, side by side."""
    rng, out = np.random.default_rng([502, 1, draw]), []
    for m in (PAIRS, 9000):
        u = rng.standard_normal((m, len(RHO)))
        out.append((u, RHO * u + np.sqrt(1 - RHO**2) * rng.standard_normal(u.shape)))
    if mixed:
        out[0] = out[0][0], out[0][1][rng.permutation(PAIRS)]
    return [np.concatenate([out[0][v], out[1][v]]) for v in range(2)]


def vector(draw, mixed=False):
    P, x = pairs476(), drawn(draw, mixed)
    f = fit([P.places(equal(y.astype(np.float32), PAIRS, 1), PAIRS) for y in x], PAIRS)
    out = {"note": f["note"]}
    for cut in CUTS:
        for t in TS:
            z = said(f, t, cut)
            r = [np.zeros(len(RHO)) if z is None else straight(z[v, PAIRS:], x[v][PAIRS:]) for v in range(2)]
            out[f"V {cut} {t}"] = {"numbers": 0 if z is None else z.shape[2], "strong": [float(y[:30].mean()) for y in r], "weak": [y[30:37].tolist() for y in r], "own": [float(y[37:].mean()) for y in r]}
    write(O / f"parts2/vectors_{'mixed' if mixed else draw}.json", out)


# --- landscapes --------------------------------------------------------------------------------------------------------------


def flat_maps(v):
    """The present numbers of pictures: twelve random 3 x 3 filters at three gaps, sign dropped, averaged nearby, and the brightness, at every second pixel."""
    from scipy.ndimage import convolve, gaussian_filter

    P = pairs476()
    f = np.random.default_rng(1).normal(size=(12, 3, 3))
    f -= f.mean((1, 2), keepdims=True)
    f /= np.sqrt((f**2).sum((1, 2), keepdims=True))
    v, near, out = v.astype(np.float32), lambda y: gaussian_filter(y, (0, 2.5, 2.5), mode="constant")[:, ::2, ::2], []
    norm = near(np.ones((1, *v.shape[1:]), np.float32))
    before = [v if b is None else gaussian_filter(v, (0, b, b), mode="constant") for _, b in P.SPACING]
    for m, w in enumerate(f):
        gap = P.SPACING[m // 4][0]
        wide = np.zeros((1, 2 * gap + 1, 2 * gap + 1), np.float32)
        wide[0, ::gap, ::gap] = w
        out.append(near(np.abs(convolve(before[m // 4], wide, mode="constant"))) / norm)
    out.append(near(v) / norm)
    return np.concatenate([y.reshape(len(v), -1) for y in out], 1)


def drawings(name, draw):
    """Pictures (training scenes first, then the 1,000 held-out ones), what is read, and the checksum."""
    for s in ("stage387",):
        if str(C / s) not in sys.path:
            sys.path.append(str(C / s))
    import scenes332 as S0
    import scenes387 as S

    new = S.compose(S.parts("train", 50200 + draw, 0, PAIRS, S.FACTORS), S.SETS[name]).numpy()
    h, p = S.held_out(name), S.held_out_parts(S.FACTORS)
    assert h["sha"] == S0.RECORDED[name], "the held-out scenes are not the recorded ones"
    return np.concatenate([new, h["pictures"].numpy()]), h["own"], np.stack([p["gain"], p["shift"]], 2)


def scene(name, draw):
    """The formula from 1,121 scenes; what it says about the 1,000 held-out ones (made-up scenes, no people)."""
    P = pairs476()
    x, _, _ = drawings(name, draw)
    out = {}
    for kind in ("V", "P"):
        y = [x[:, v].reshape(len(x), -1).copy() if kind == "V" else flat_maps(x[:, v]) for v in range(2)]
        f = fit([P.places(equal(a.astype(np.float32), PAIRS, 1 if kind == "V" else 13), PAIRS) for a in y], PAIRS)
        out |= {f"{kind} unit": f["unit"][:, PAIRS:], f"{kind} s": f["s"], f"{kind} chance": f["chance"], f"{kind} note": f["note"]}
    np.savez(O / f"local/scene_{name}_{draw}.npz", **out)
    print("SCENES", name, draw, flush=True)


def read_scene(name, draw, own, look):
    import read332 as R

    out = {}
    with np.load(O / f"local/scene_{name}_{draw}.npz") as d:
        for kind in ("V", "P"):
            f = {k: d[f"{kind} {k}"] for k in ("unit", "s", "chance")}
            out[f"{kind} note"] = str(d[f"{kind} note"])
            for cut in CUTS:
                for t in TS:
                    z = said(f, t, cut)
                    r = [np.zeros(10) if z is None else R.read(z[v], np.c_[own, look[:, v]], "cuda") for v in range(2)]
                    out[f"{kind} {cut} {t}"] = {"numbers": 0 if z is None else z.shape[2], "own parts": [a[:8].tolist() for a in r], "contrast, brightness": [a[8:].tolist() for a in r]}
    write(O / f"parts2/scenes_{name}_{draw}.json", out)


def readings():
    """Every reading of part 2 that takes a kernel, on the graphics card: the landscapes, the saved contrastive codes of the same scenes (stages 341 and 387, 50,000 steps), the simulated scans."""
    for name, draws in SETS.items():
        _, own, look = drawings(name, 0)
        import read332 as R

        for draw in range(draws):
            read_scene(name, draw, own, look)
        run = Path("/data/natalia/synthetic_banks") / {"disc05": "stage387/ALL-11_disc", "stripes05": "stage387/ALL-11_stripes"}.get(name, f"stage341/match_{name}")
        with np.load(run / "run.npz") as d:
            codes = d["codes"][d["steps"].tolist().index(50000)]
        write(O / f"parts2/networks_{name}.json", [[R.read(c[v], np.c_[own, look[:, v]], "cuda").tolist() for v in range(2)] for c in codes])
        print("READ", name, flush=True)
    spots()


# --- numbers of a scan -------------------------------------------------------------------------------------------------------


def sizes(version):
    """The filters (12, 3, 3, 3), the gap between their weights, the blur before them, and how wide each map is averaged (12, and the brightness)."""
    draw = int(version[1:])
    if version[0] == "P":  # stage 418's; draw 1 is the present formula
        f, gap, near = np.random.default_rng(draw).normal(size=(12, 3, 3, 3)), np.repeat([1, 2, 3], 4), np.full(13, 2.5)
        blur = np.repeat([0, .7, 1.4], 4)
    else:
        rng = np.random.default_rng([502, 2, draw])
        f, gap, near = rng.normal(size=(12, 3, 3, 3)), rng.integers(1, 5, 12), rng.uniform(1, 4, 13)
        blur = .7 * (gap - 1)
    f -= f.mean((1, 2, 3), keepdims=True)
    return (f / np.sqrt((f**2).sum((1, 2, 3), keepdims=True))).astype(np.float32), gap, blur, near


def numbers(x, brain, version, few=16):
    """(people, numbers), and how many maps they are. V: the voxels of the brain as they are. Otherwise stage 476's numbers with filters of these sizes, on the graphics card."""
    if version[0] == "V":
        out = np.empty((len(x), len(brain)), np.float32)
        for i in range(0, len(x), 64):
            out[i:i + 64] = np.asarray(x[i:i + 64], np.float32).reshape(-1, x[0].size)[:, brain]
        return out, 1
    P = pairs476()
    import fly418 as Y
    import torch

    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    f, gap, blur, near = sizes(version)
    mask, box = np.zeros(x.shape[1:], bool), []
    mask.ravel()[brain] = True
    for i, size in enumerate(mask.shape):  # room round the brain for the widest filter; even starts keep the grid of every second voxel
        on = np.flatnonzero(mask.any(tuple(j for j in range(3) if j != i)))
        box.append(slice(max(0, on[0] - 6) // 2 * 2, min(size, on[-1] + 7)))
    box = tuple(box)
    cut = mask[box]
    card = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device="cuda")
    inside, keep, table = card(cut)[None], torch.as_tensor(cut[::2, ::2, ::2].ravel().copy(), device="cuda"), {}

    def through(y, sd, every):
        for axis, size in enumerate(cut.shape):
            if (sd, axis, every) not in table:
                table[sd, axis, every] = Y.table(Y.tap(sd, 0), size, every).cuda()
            y = Y.along(y, table[sd, axis, every], axis)
        return y

    w = card(f[:, None, ::-1, ::-1, ::-1])
    norm = [through(inside, float(sd), 2).flatten()[keep] for sd in near]
    out, k = None, int(keep.sum())
    with torch.no_grad():
        for i in range(0, len(x), few):
            v = card(np.asarray(x[i:i + few], np.float32)[(slice(None), *box)]) * inside
            y = torch.empty(len(v), 13, k, device="cuda")
            for g in np.unique(gap):
                who = np.flatnonzero(gap == g)
                b = float(blur[who[0]])
                r = P.spaced(through(v, b, 1) if b else v, w[who], int(g)).abs()
                for j, m in enumerate(who):
                    y[:, m] = through(r[:, j] * inside, float(near[m]), 2).flatten(1)[:, keep] / norm[m]
            y[:, 12] = through(v, float(near[12]), 2).flatten(1)[:, keep] / norm[12]
            y = y.flatten(1).cpu().numpy()
            out = np.empty((len(x), y.shape[1]), np.float32) if out is None else out
            out[i:i + len(y)] = y
    assert np.isfinite(out).all()
    return out, 13


# --- simulated scans ---------------------------------------------------------------------------------------------------------


class Bank:
    """The training people of the simulated scans, then the 1,000 that are read."""

    def __init__(self, view):
        self.a, self.b = (np.load(BANK / f"{s}_{view}.npy", mmap_mode="r") for s in ("train", "test"))
        self.shape = (len(self.a) + len(self.b), *self.a.shape[1:])

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, i):
        if isinstance(i, (int, np.integer)):
            return self.a[i] if i < len(self.a) else self.b[i - len(self.a)]
        i, n = range(*i.indices(len(self))), len(self.a)
        return np.concatenate([self.a[[j for j in i if j < n]], self.b[[j - n for j in i if j >= n]]])


def simulated(version):
    P = pairs476()
    both, note = [], {}
    for view in ("t1_04", "flair"):
        x = Bank(view)
        n = len(x.a)
        brain = N.brain_of(x, n)
        y, maps = numbers(x, brain, version)
        note[view] = y.shape[1]
        both.append(P.places(equal(y, n, maps), n))
        del y
    f = fit(both, n)
    np.savez(O / f"local/simulated_{version}.npz", **{k: v for k, v in f.items() if k != "unit"}, unit=f["unit"][:, n:])
    print("SIMULATED", version, note, f["note"], flush=True)


def spots():
    """The own part of every simulated factor, read by stage 326's reader from one scan's numbers."""
    N.older()
    if str(C / "stage326") not in sys.path:
        sys.path.append(str(C / "stage326"))
    import read326 as W

    with np.load(BUNDLE, allow_pickle=True) as b:
        names, own = json.loads(str(b["meta"]))["content_factor_names"], b["z_own"].astype(float)
    assert abs(np.corrcoef(own[:, names.index("spot")], np.load(BANK / "test_zc.npy")[:, 3])[0, 1]) > .999999, "not the same people"
    out = {}
    for version in ("V1", "P1", "P2", "P3"):
        with np.load(O / f"local/simulated_{version}.npz") as d:
            f = {k: d[k] for k in ("unit", "s", "chance")}
        for cut in CUTS:
            for t in TS:
                z = said(f, t, cut)
                r = [np.zeros(len(names)) if z is None else W.read_gpu(z[v], own, [z.shape[2]]) for v in range(2)]
                out[f"{version} {cut} {t}"] = {"numbers": 0 if z is None else z.shape[2], **{w: dict(zip(names, map(float, x))) for w, x in zip(("T1", "FLAIR"), r)}}
    write(O / "parts2/simulated.json", out)
    print("SPOTS DONE", len(out), flush=True)


# --- real scans --------------------------------------------------------------------------------------------------------------


def real(version):
    P = pairs476()
    both, note = [], {}
    scans, n, at = N.scans()
    for x, view in zip(scans, VIEWS):
        brain = N.brain_of(x, n)
        y, maps = numbers(x, brain, version)
        note[view] = y.shape[1]
        if version == "S1":  # for the second program
            np.save(O / f"local/raw_{version}_{view}.npy", y)
        both.append(P.places(equal(y, n, maps), n))
        del y
    f = fit(both, n)
    np.savez(O / f"local/fit_{version}.npz", **{k: v for k, v in f.items() if k != "unit"}, unit=f["unit"][:, at], n=n)
    write(O / f"parts1/fit_{version}.json", {"training people": n, "numbers a scan": note, "note": json.loads(f["note"]), "above chance": int((f["s"] > f["chance"]).sum()), "strengths of the 1st, 50th, 100th, 200th, 400th": [float(f["s"][i]) for i in (0, 49, 99, 199, 399) if i < len(f["s"])]})
    print("FIT", version, note, f["note"], flush=True)


def usual():
    """The usual contrastive network's codes, three copies, as stage 495 made them."""
    import torch

    L = N.older()
    sys.path.append(str(C / "stage478"))
    import agree478 as S

    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    _, at = L.rows_of()
    out = {s: np.empty((2, len(at), 512), np.float32) for s in N.SEEDS}
    for v, view in enumerate(VIEWS):
        bank, nets = np.load(L.L / f"scan_{view}.npy", mmap_mode="r"), {s: S.network("one", s, view).cuda() for s in N.SEEDS}
        with torch.no_grad():
            for i in range(0, len(at), 16):
                x = torch.from_numpy(np.asarray(bank[at[i:i + 16]], np.float32)).cuda()[:, None]
                for s, net in nets.items():
                    out[s][v, i:i + 16] = net(x).cpu().numpy()
    for s, x in out.items():
        assert np.isfinite(x).all()
        np.savez(O / f"local/one_{s}.npz", clean=x)
    print("USUAL DONE", flush=True)


def code(version):
    """One fit at both levels of agreement, at t = 0, and the free formula; the first draw of P also at stage 495's t."""
    p = F1.people()
    N.older()
    with np.load(O / f"local/fit_{version}.npz") as d:
        f, out = {k: d[k] for k in ("unit", "s", "chance")}, {}
    made = {"0": (0., "share"), "f": (0., "chance")} | ({"k": (1.25, "share")} if version == "P1" else {})
    for name, aim in LEVELS.items():
        low, high, tried = -.5, 4., {}
        for _ in range(14):
            t = (low + high) / 2
            tried[t] = N.agree(said(f, t, "share"), p)
            low, high = (t, high) if tried[t] < aim else (low, t)
        made[name] = (min(tried, key=lambda t: abs(tried[t] - aim)), "share")
    for name, (t, cut) in made.items():
        z = said(f, t, cut)
        np.savez(O / f"local/{version[0]}{name}_{version[1:]}.npz", clean=z)
        out[name] = {"t": t, "numbers": z.shape[2], "agreement": N.agree(z, p)}
    write(O / f"parts1/code_{version}.json", out)
    print("CODES", version, out, flush=True)


def tasks():
    """(version and how it is turned down, draw)"""
    return [("true", 0), ("mixed", 42), ("Pk", 1), ("Vf", 1), *(("c", s) for s in N.SEEDS), *((f"{q[0]}{h}", int(q[1:])) for h in ("a", "b", "0") for q in REAL)]


def one(version, draw, p):
    F1.VERSIONS = {"c": ("one", 0, 0), version: (version, 0, 0)} if version not in ("c", "true", "mixed") else {"c": ("one", 0, 0)}
    if version not in ("c", "true", "mixed"):
        with np.load(O / f"local/{version}_{draw}.npz") as d:
            N1.WIDTH[version] = float(d["clean"].shape[2])
    N1.one(version, draw, "side", p)


def every(jobs, what, todo):
    from joblib import Parallel, delayed

    import free502 as me

    if what == "look":
        p = F1.people()
        (O / "parts").mkdir(exist_ok=True)
        Parallel(n_jobs=jobs)(delayed(me.one)(*t, p) for t in todo)
    else:
        Parallel(n_jobs=jobs)(delayed(getattr(me, what))(*t) for t in todo)
    print(what.upper(), "DONE", len(todo), flush=True)


if __name__ == "__main__":
    import free502 as me

    for folder in ("local", "parts1", "parts2"):
        (O / folder).mkdir(parents=True, exist_ok=True, mode=0o700)
    a = sys.argv[1:]
    jobs = int(a[1]) if len(a) > 1 and a[1].isdigit() else 4
    {"vectors": lambda: me.every(jobs, "vector", [(d,) for d in range(DRAWS)] + [(0, True)]),
     "scenes": lambda: me.every(jobs, "scene", [(q, d) for d in range(DRAWS) for q, n in SETS.items() if d < n]),
     "simulated": lambda: me.simulated(a[1]), "readings": me.readings, "fit": lambda: me.real(a[1]), "usual": me.usual,
     "codes": lambda: me.every(jobs, "code", [(q,) for q in REAL]), "look": lambda: me.every(jobs, "look", me.tasks())}[a[0]]()
