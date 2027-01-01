"""Stage 490 (RULES.md): what is in the part of a code on which T1 and FLAIR agree little? Saved networks, lab PC, no training.
  python labels490.py codes | scanner | split | look [jobs]
Codes and everything with a row a person stay in this PC's memory (S490_PRIVATE)."""
import json
import os
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
C = Path("/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal")  # older stages, only read
sys.path[:0] = [str(HERE), str(HERE.parent / "stage489")]
import steps489 as S9  # noqa: E402  (adds stage 478's folder and, through look471, the others)

O, SEEDS, VIEWS, HOWS = Path(os.environ.get("S490_PRIVATE", "/dev/shm/stage490_private")), (42, 1, 2), ("t1", "flair"), {"both": (0, 1), "T1": (0,), "FLAIR": (1,)}
NETS = [(k, s) for k in ("one", "detail") for s in SEEDS] + [("agnostic", 42), ("aligned", 42)]
WITNESSES = [(k, s) for k in ("plain", "auto", "small") for s in SEEDS]  # never saw a T1-FLAIR pair
POOL = NETS + WITNESSES
DRAWS = 400  # subsets of 80% of the new people; their spread is doubled, as for the graphs
SUMS = {"agnostic": None, "aligned": "067ace3d3d07ca268f5895afb457d310e3bbf6c1fa792a69cb5abac682eff77c"}
CUTS, NEAR = (.5, .3), 15
# part: from which scans it is read; and from which of them graphs are drawn
PARTS = {"left .5": ("both", "T1", "FLAIR"), "agree .5": ("both", "T1", "FLAIR"), "whole": ("both", "T1", "FLAIR"), "left .3": ("FLAIR",), "agree .3": ("FLAIR",)}
GRAPHS = {"left .5": ("FLAIR",), "agree .5": ("FLAIR",), "whole": ("FLAIR", "both")}


def setup():
    import look471  # noqa: F401  (adds the older stages' folders)

    for s in (473, 484, 483):
        if str(C / f"stage{s}") not in sys.path:
            sys.path.append(str(C / f"stage{s}"))


def people():
    """Stage 471's 982 people with the 253 measures, their own parts and the four families' weights."""
    setup()
    if os.environ.get("S490_TRIAL"):
        from types import SimpleNamespace

        import code_to_code as T

        d = np.load(O / "trial_people.npz")
        n = len(d["y"])
        p = SimpleNamespace(rows=np.arange(n), y=d["y"], held=d["held"], seed=3, folds=[(np.setdiff1d(np.arange(n), h), h) for h in T.fold_list(n)])
        p.targets, p.weight = np.hstack([d["y"], d["own"], less_scanner(d["own"], d["held"])]), np.full(253, 1 / 253)
        return p
    import look471 as L

    import data473 as D

    p, (held, y, w, *_) = L.people(), D.people()
    assert np.array_equal(held, p.held) and np.array_equal(y[:, :253], p.y.astype(float))
    p.targets, p.weight = np.hstack([y, less_scanner(y[:, 253:], p.held)]), w["all"]
    return p


def less_scanner(own, held):
    """Each own part less the mean of the training people on the same scanner model; models with under 10 training people go by their maker."""
    with np.load(O / "scanner.npz") as d:
        model = d["model"].copy()
    train, out = ~held, np.empty_like(own)
    few = [m for m in set(model) if (model[train] == m).sum() < 10]
    model = np.array([m.split(" ")[0] if m in few else m for m in model])
    for m in set(model):
        same = model == m
        out[same] = own[same] - (own[same & train].mean(0) if (same & train).sum() >= 10 else 0)
    return out


def scanner():
    """Maker and model of everyone's T1 scan, read from the scans on this PC as stage 471 did; stays in the private folder."""
    from collections import Counter
    from concurrent.futures import ProcessPoolExecutor

    setup()
    import look471 as L
    import adni439
    from scanners439 import person

    who, (p, _) = np.concatenate(adni439.ids()[0]), L.rows_of()
    with ProcessPoolExecutor(8) as pool:
        got = [o.get("t1", ("unknown", "", ""))[:2] for o, _ in pool.map(person, who[p["rows"]], chunksize=8)]
    model = np.array([" ".join(g) for g in got])
    np.savez(O / "scanner.npz", model=model)
    print("SCANNER DONE", dict(Counter(m.split(" ")[0] for m in model)), "models", len(set(model)), flush=True)


def codes():
    """Every network's codes of the 982 people, clean scans."""
    setup()
    import look471 as L
    import warm  # noqa: F401
    import align474 as M
    import analysis484 as A4
    import torch

    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    _, at = L.rows_of()
    out = np.empty((len(POOL), 2, len(at), 512), np.float32)
    new = {}
    for k, want in (("agnostic", A4.CHECKSUMS[1]), ("aligned", SUMS["aligned"])):
        path = Path(f"/data/natalia/stage486/{k}_42.pt")
        assert sha256(path.read_bytes()).hexdigest() == want, k
        new[k] = torch.load(path, map_location="cpu", weights_only=True)
        assert new[k]["step"] == 20000
    for v, view in enumerate(VIEWS):
        bank = np.load(L.L / f"scan_{view}.npy", mmap_mode="r")
        nets = [(A4.network(new[k]["model"], view) if k in new else M.network(k, s, view)).cuda() for k, s in POOL]
        with torch.no_grad():
            for i in range(0, len(at), 16):
                j = slice(i, min(i + 16, len(at)))
                x = torch.from_numpy(np.asarray(bank[at[j]], np.float32)).cuda()[:, None]
                for n, net in enumerate(nets):
                    out[n, v, j] = net(x).cpu().numpy()
        print(view, "done", flush=True)
    assert np.isfinite(out).all()
    np.save(O / "codes.npy", out)
    print("CODES DONE", out.shape, flush=True)


# ---- the two parts
def smoothed(r):
    half = NEAR // 2
    return np.array([r[max(i - half, 0): i + half + 1].mean() for i in range(len(r))])


def split(net):
    """Per fold: how many leading pairs agree, and the agreeing part of both codes, for both cuts."""
    setup()
    import align474 as M

    path = O / f"split/{net[0]}_{net[1]}.npz"
    if path.exists():
        return
    p, out = people(), {}
    code = np.load(O / "codes.npy", mmap_mode="r")[POOL.index(net)]
    train, new = np.flatnonzero(~p.held), np.flatnonzero(p.held)
    z = [M.scaled(np.asarray(c), train) for c in code]
    for f, (fit, o) in enumerate(p.folds):
        near, test = np.intersect1d(new, fit), np.intersect1d(new, o)
        s = M.Step(z, train, near)
        t = [a @ b for a, b in zip(z, s.scores)]
        r, there = (np.array([np.corrcoef(a, b)[0, 1] for a, b in zip(t[0][rows].T, t[1][rows].T)]) for rows in (near, test))
        loud = [(x[test] ** 2).mean(0) * (q**2).sum(1) for x, q in zip(t, s.patterns)]  # each pair's share of the code's variance, new people
        for cut in CUTS:
            low = np.flatnonzero(smoothed(r) < cut)
            k = int(low[0]) if len(low) else len(r)
            part = s.change("agree", k)
            trace = max(np.abs((a - b) @ q[:, :k]).max() if k else 0. for a, b, q in zip(z, part, s.scores))
            assert trace < 1e-8, trace
            name = f"{cut:.1f}"[1:]
            out[f"agree {name}|{f}"], out[f"k {name}|{f}"], out[f"scores {name}|{f}"] = np.stack(part), k, np.hstack([x[:, :k] for x in t])
            out[f"plain {name}|{f}"] = np.array([[(q[i] * there[i]).sum() / q[i].sum() for q in loud] for i in (slice(0, k), slice(k, None))])  # (agreeing, left-over) x scan type
        out[f"agreement|{f}"] = M.agreement(z, near, test)
    np.savez(path, **out)
    print("SPLIT", *net, [int(out[f"k .5|{f}"]) for f in range(5)], [int(out[f"k .3|{f}"]) for f in range(5)], flush=True)


def part_of(net, part, p):
    """Five times (a fold): that part of T1's and FLAIR's code of everyone."""
    import align474 as M

    z = [M.scaled(np.asarray(c), np.flatnonzero(~p.held)) for c in np.load(O / "codes.npy", mmap_mode="r")[POOL.index(net)]]
    if part == "whole":
        return [z] * 5
    name, cut = part.split(" ")
    with np.load(O / f"split/{net[0]}_{net[1]}.npz") as d:
        kept = [d[f"agree {cut}|{f}"] for f in range(5)]
    return [list(k) if name == "agree" else [a - b for a, b in zip(z, k)] for k in kept]


# ---- what the parts tell
def strength(k, l, w):
    """Sum of all squared covariances between two sets of numbers, without bias (Song et al. 2012), from their products between people; one value a row of w (who counts, 0 or 1)."""
    k, l, m = k - np.diag(np.diag(k)), l - np.diag(np.diag(l)), w.sum(1)
    a, b = w @ k, w @ l
    return (((w @ (k * l)) * w).sum(1) + (a * w).sum(1) * (b * w).sum(1) / (m - 1) / (m - 2) - 2 * (a * b * w).sum(1) / (m - 2)) / m / (m - 3)


def less(y, s, train):
    """y less its best ridge guess from s, fitted on the training people; one penalty for all numbers, by leaving one person out."""
    s, y = s - s[train].mean(0), y - y[train].mean(0)
    u, d, vt = np.linalg.svd(s[train], full_matrices=False)
    uy, best = u.T @ y[train], None
    for lam in d[0] ** 2 * np.logspace(-6, 0, 13):
        g = d**2 / (d**2 + lam)
        miss = (((y[train] - u @ (g[:, None] * uy)) / (1 - u**2 @ g)[:, None]) ** 2).sum()
        if best is None or miss < best[0]:
            best = miss, lam
    return y - s @ (vt.T * (d / (d**2 + best[1]))) @ uy


def draws(n):
    r, w = np.random.default_rng(490), np.zeros((1 + DRAWS, n))
    w[0] = 1
    for row in w[1:]:
        row[r.permutation(n)[: round(.8 * n)]] = 1
    return w


def strengths(net):
    """Question 2 for one network, all parts, summed over the folds: (T1's or FLAIR's part, T1's or FLAIR's witnesses, draws); between its own two codes; the leak."""
    setup()
    import align474 as M

    path = O / f"strength/{net[0]}_{net[1]}.npz"
    if path.exists():
        return
    p, code = people(), np.load(O / "codes.npy", mmap_mode="r")
    train, new, out = np.flatnonzero(~p.held), np.flatnonzero(p.held), {}
    w, mine = draws(len(new)), [q for q in WITNESSES if q != net]
    says = [np.hstack([M.scaled(np.asarray(code[POOL.index(q), v]), train) for q in mine]) for v in range(2)]
    products = lambda x: x[new] @ x[new].T
    plain = [products(x) for x in says]
    for part in PARTS if net in NETS else ("whole",):
        k = [[products(c[v]) for v in range(2)] for c in part_of(net, part, p)]
        seen = [plain] * 5
        if part.startswith("left"):  # what the agreeing directions tell of the witnesses is taken out of them
            with np.load(O / f"split/{net[0]}_{net[1]}.npz") as d:
                seen = [[products(less(x, d[f"scores {part.split(' ')[1]}|{f}"], train)) for x in says] for f in range(5)]
            out[f"uncorrected|{part}"] = np.array([[sum(strength(f[v], plain[u], w) for f in k) for u in range(2)] for v in range(2)])
        out[f"witnesses|{part}"] = np.array([[sum(strength(f[v], g[u], w) for f, g in zip(k, seen)) for u in range(2)] for v in range(2)])
        out[f"itself|{part}"] = np.array([[sum(strength(f[v], f[u], w) for f in k) for u in range(2)] for v in range(2)])
    np.savez(path, **out)
    print("STRENGTH", *net, flush=True)


def one(net, part, how):
    setup()
    import align474 as M
    import read420 as A

    import bias304 as F

    path = O / f"parts/{net[0]}_{net[1]}_{part.replace(' ', '_')}_{how}.npz"
    if path.exists():
        return
    os.sched_setaffinity(0, range(os.cpu_count()))
    p = people()
    big, seven = S9.measures(p)
    new, w, y, made, out, views = np.flatnonzero(p.held), F.weights(int(p.held.sum()), p.seed), p.targets, part_of(net, part, p), {}, HOWS[how]
    k = sum(np.stack([M.gram(c[v], fit) for (fit, _), c in zip(p.folds, made)]) for v in views)
    read = A.predicted(p, k, np.full(5, 512.0 * len(views)), np.hstack([y, big[:, seven]]))[new]
    r2 = 1 - F.unread(w, y[new], read[:, :759])
    out["read"], out["own"], out["own, no scanner"], out["each own"] = r2[:, :253] @ p.weight, r2[:, 253:506] @ p.weight, r2[:, 506:] @ p.weight, r2[0, 253:506]
    if how in GRAPHS.get(part, ()):
        out |= S9.graphs(big[:, seven], read[:, 759:], p.held)
    if part == "left .5" and how == "FLAIR":  # gate 2: the same with people shuffled
        order = np.random.default_rng(490).permutation(len(p.held))
        r2 = 1 - F.unread(w[:1], y[new], A.predicted(p, k[:, order][:, :, order], np.full(5, 512.0), y)[new])
        out["own, people shuffled"] = r2[:, 253:506] @ p.weight
    if how == "FLAIR":
        out["variance"] = np.array([np.mean([c[v][new].var(0).sum() for c in made]) for v in range(2)])
    tmp = path.with_name("." + path.name)
    np.savez(tmp, **out)
    os.replace(tmp, path)
    print("LOOKED", *net, part, how, flush=True)


def look(jobs):
    from joblib import Parallel, delayed

    import labels490 as me

    order = sorted(((n, q, h) for q, hows in PARTS.items() for h in hows for n in NETS), key=lambda x: x[2] not in GRAPHS.get(x[1], ()))  # the long ones first
    Parallel(n_jobs=jobs)(delayed(me.one)(*x) for x in order)
    print("LOOK DONE", len(order), flush=True)


def splits(jobs=8):
    from joblib import Parallel, delayed

    import labels490 as me

    Parallel(n_jobs=jobs)(delayed(me.split)(n) for n in NETS)
    Parallel(n_jobs=jobs)(delayed(me.strengths)(n) for n in NETS + [q for q in WITNESSES if q[0] == "plain"])
    print("SPLIT DONE", flush=True)


if __name__ == "__main__":
    import labels490 as me

    for d in ("split", "parts", "strength", "again"):
        (O / d).mkdir(parents=True, exist_ok=True)
    a = sys.argv[1:]
    {"codes": me.codes, "scanner": me.scanner, "split": me.splits, "look": lambda: me.look(int((a[1:] or [14])[0]))}[a[0]]()
