"""Stage 471, third part (RULES_PROXY.md).   python proxy471.py codes | read | answer     ADNI codes: /data/natalia/stage471/third, deleted after reading"""
import json
import sys

import numpy as np

import look471 as L

O, HERE, SEEDS, VIEWS, KINDS = L.O, L.HERE, L.SEEDS, L.VIEWS, L.KINDS
T, NETS, KEEP = O / "third", [(k, s) for k in L.KINDS for s in L.SEEDS], 64
STATS = ("skewness", "10th", "50th", "90th")


def shape_of(x):
    """Four numbers of a scan's brightness, brain only (the scan is standardised)."""
    v = x[x != 0].astype(np.float64)
    return [((v - v.mean()) ** 3).mean() / v.std() ** 3, *np.percentile(v, [10, 50, 90])]


def codes():
    import score439 as S
    import style420
    import warm  # before prep439 puts another folder first; the first part's file
    import torch

    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    (p, at), public = L.rows_of(), S.public()
    power = L.truths()["curve"][:, p["rows"]]
    T.mkdir(mode=0o700, exist_ok=True)
    out = {n: {"adni": np.empty((2, len(at), 512), np.float32)} for n in NETS}
    real, changed = np.empty((2, len(at), 4)), np.empty((2, len(at), 4))
    for v, view in enumerate(VIEWS):
        bank, nets = np.load(L.L / f"scan_{view}.npy", mmap_mode="r"), {n: L.network(*n, view).cuda() for n in NETS}
        files = [r["file"] for r in public if r["view"] == view]
        for n in NETS:
            out[n][f"public_{view}"] = np.empty((len(files), 512), np.float32)
        with torch.no_grad():
            for i in range(0, len(at), 16):
                j = slice(i, min(i + 16, len(at)))
                x = torch.from_numpy(np.asarray(bank[at[j]], np.float32)).cuda()[:, None]
                y = style420.curve(x, np.exp(power[v, j])).cpu().numpy()
                real[v, j], changed[v, j] = [shape_of(a) for a in x.cpu().numpy()], [shape_of(a) for a in y]
                for n, net in nets.items():
                    out[n]["adni"][v, j] = net(x).cpu().numpy()
            for i in range(0, len(files), 16):
                x = torch.from_numpy(np.stack([np.load(f)["x"].astype(np.float32) for f in files[i:i + 16]])).cuda()[:, None]
                for n, net in nets.items():
                    out[n][f"public_{view}"][i:i + 16] = net(x).cpu().numpy()
        print(view, "done", flush=True)
    for (k, s), x in out.items():
        np.savez(T / f"{k}_{s}.npz", **x)
    np.savez(T / "shape.npz", real=real, changed=changed)


def scaled(x, fit):
    x = x.astype(np.float64)
    return (x - x[fit].mean(0)) / (x[fit].std(0) + 1e-12)


def leading(z, fit):
    """Scores on the strongest directions among `fit`, each of the same size there."""
    _, s, vt = np.linalg.svd(z[fit] - z[fit].mean(0), full_matrices=False)
    return (z - z[fit].mean(0)) @ (vt[:KEEP].T / s[:KEEP]) * len(fit) ** .5


def errors(k, y, fit, new):
    """Squared misses and squared distances from the fitted mean, (new people, columns)."""
    import read420 as A

    return (y[new] - A.ridge(k, y, fit, new)) ** 2, (y[new] - y[fit].mean(0)) ** 2


def shared(kind, seed):
    """Test 2 for one network: per person, misses and spread, from the other scan and from the same scan."""
    p, _ = L.rows_of()
    held, new = p["held"], np.flatnonzero(p["held"])
    old, out = np.flatnonzero(~held), {}
    code = {n: np.load(T / f"{n[0]}_{n[1]}.npz")["adni"] for n in NETS}
    folds = [new[np.random.default_rng(471).permutation(len(new)) % 10 == f] for f in range(10)]
    # products of the 17 other networks' codes, scaled on the people that the map is fitted on
    for where, parts in (("inside the 272", [(np.setdiff1d(new, f), f) for f in folds]), ("fitted on the 710", [(old, new)])):
        for v in range(2):
            got = {}
            for fit, test in parts:
                y = scaled(code[kind, seed][v], fit)
                targets = {"64 directions": leading(y, fit), "512 numbers": y}
                for of, u in (("other", 1 - v), ("same", v)):
                    k = sum((lambda z: z @ z.T)(scaled(code[n][u], fit)) for n in NETS if n != (kind, seed))
                    for t, q in targets.items():
                        got.setdefault((t, of), []).append((test, *(e.mean(1) for e in errors(k, q, fit, test))))
            for (t, of), g in got.items():
                miss, spread = np.empty(len(p["rows"])), np.empty(len(p["rows"]))
                for test, a, b in g:
                    miss[test], spread[test] = a, b
                out[f"{where}|{t}|{of}|{v}"] = np.stack([miss[new], spread[new]])
    # the same network's own pair of codes
    for v in range(2):
        miss, spread = np.empty(len(held)), np.empty(len(held))
        for f in folds:
            fit = np.setdiff1d(new, f)
            z = scaled(code[kind, seed][1 - v], fit)
            a, b = errors(z @ z.T, leading(scaled(code[kind, seed][v], fit), fit), fit, f)
            miss[f], spread[f] = a.mean(1), b.mean(1)
        out[f"own pair|64 directions|other|{v}"] = np.stack([miss[new], spread[new]])
    np.savez(O / f"out/shared_{kind}_{seed}.npz", **out)


def maker(kind, seed):
    """Test 3: each new person's true and told maker, from each scan's code."""
    import warnings

    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.model_selection import StratifiedKFold

    warnings.simplefilter("ignore")
    p, _ = L.rows_of()
    h = np.load(O / "headers.npz")
    assert np.array_equal(h["rows"], p["rows"])
    y = np.array([a.split(" ")[0] for a in h["t1"][p["held"]]])
    y, out = np.array([("Siemens", "GE", "Philips").index(a) for a in y]), {}
    for v in range(2):
        x, told = np.load(T / f"{kind}_{seed}.npz")["adni"][v][p["held"]].astype(np.float64), np.zeros(len(y), int)
        for fit, new in StratifiedKFold(5, shuffle=True, random_state=0).split(x, y):  # stage 418's reader (local418.tell)
            z = (x - x[fit].mean(0)) / (x[fit].std(0) + 1e-12) / x.shape[1] ** .5
            told[new] = LogisticRegressionCV(Cs=np.logspace(-2, 4, 7), cv=StratifiedKFold(3, shuffle=True, random_state=0), scoring="balanced_accuracy", max_iter=2000, class_weight="balanced").fit(z[fit], y[fit]).predict(z[new])
        out[f"told_{v}"] = told
    np.savez(O / f"out/maker_{kind}_{seed}.npz", true=y, **out)


def real_shape(kind, seed, p):
    """Test 4: R2 of each number of the scan's real brightness, beyond the measures and the other scan's numbers, from the code; and of the numbers as they are."""
    import read420 as A

    import bias304 as F

    s, w, out = np.load(T / "shape.npz")["real"], F.weights(int(p.held.sum()), p.seed), {}
    fit = np.flatnonzero(~p.held)
    x = np.load(T / f"{kind}_{seed}.npz")["adni"]
    for v in range(2):
        known = scaled(np.hstack([p.y, s[1 - v]]), fit)
        whole = scaled(s[v], fit)
        left = whole - A.ridge(known @ known.T, whole, fit, np.arange(len(whole)))
        k = np.stack([(lambda z: z @ z.T)(scaled(x[v], f)) for f, _ in p.folds])
        for name, t in (("left", left), ("whole", whole)):
            t = (t - t.mean(0)) / t.std(0)
            out[f"{name}_{v}"] = 1 - F.unread(w, t[p.held], A.predicted(p, k, np.full(5, 512.0), t)[p.held])
        out[f"part_left_{v}"] = left[p.held].var(0) / whole[p.held].var(0)
    np.savez(O / f"out/shape_{kind}_{seed}.npz", **out)


def rescans(kind, seed):
    """Test 5: per volunteer, squared distance between two scans of theirs, over that between two of the 272."""
    import score439 as S

    p, _, rows = S.scans()
    c, out = np.load(T / f"{kind}_{seed}.npz"), {}
    for v, view in enumerate(VIEWS):
        a, x, at = c["adni"][v][p["held"]].astype(np.float64), c[f"public_{view}"].astype(np.float64), S.index(rows, view)
        sd2 = a.var(0) + 1e-12
        far = lambda i, j: ((x[i] - x[j]) ** 2 / sd2).mean() / 2
        people = {}
        for (s, who, where, repeat), i in at.items():
            if s == "A" and repeat == "1":
                people.setdefault(who, []).append(i)
        out[f"scanner_{v}"] = np.array([np.mean([far(i, j) for n, i in enumerate(q) for j in q[n + 1:]]) for _, q in sorted(people.items()) if len(q) > 1])
        if view == "t1":
            still = sorted(k[1] for k in at if k[0] == "B" and k[2] == "standard" and k[3] == "1" and ("B", k[1], "headmotion2", "1") in at)
            out["movement_0"] = np.array([far(at["B", k, "headmotion2", "1"], at["B", k, "standard", "1"]) for k in still])
    np.savez(O / f"out/rescans_{kind}_{seed}.npz", **out)


def read():
    from joblib import Parallel, delayed

    import proxy471 as me

    p = L.people()
    Parallel(n_jobs=6)([delayed(me.shared)(*n) for n in NETS] + [delayed(me.maker)(*n) for n in NETS] + [delayed(me.real_shape)(*n, p) for n in NETS] + [delayed(me.rescans)(*n) for n in NETS])
    print("READ DONE")


def answer():
    import bias304 as F
    import read420 as A
    import score439 as S

    p = L.people()
    w = F.weights(int(p.held.sum()), p.seed)
    f = lambda v: f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"
    g = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
    lines, out = [], {}

    def table(title, q):
        """q: {kind: (3 copies, 1 + 1000)}"""
        lines.append(title)
        out[title] = {k: dict(value=A.over(q[k]), copies=q[k][:, 0].tolist()) for k in q}
        lines.append("  " + "; ".join(f"{k} {f(A.over(q[k]))}" for k in q))
        for a, b in (("big", "small"), ("one", "plain"), ("big", "auto")):
            x = q[a] - q[b]
            out[title][f"{a} - {b}"] = dict(value=A.over(x), pairs=x[:, 0].tolist())
            lines.append(f"    {a} - {b}: {g(A.over(x))}, pairs " + " ".join(f"{y:+.3f}" for y in x[:, 0]))

    s = np.load(T / "shape.npz")
    a, b = s["real"], s["changed"]
    lines.append("1. SIZE CHECK: spread of the made-up change over the spread between people")
    for v, view in enumerate(("T1", "FLAIR")):
        r = (b[v] - a[v]).std(0) / a[v].std(0)
        out[f"size {view}"] = dict(zip(STATS, r.tolist()))
        lines.append(f"  {view}: " + "; ".join(f"{n} {x:.2f}" for n, x in zip(STATS, r)))
    get = {n: np.load(O / f"out/shared_{n[0]}_{n[1]}.npz") for n in NETS}
    r2 = lambda z: 1 - (w @ z[0]) / (w @ z[1])
    for where, t in (("inside the 272", "64 directions"), ("inside the 272", "512 numbers"), ("fitted on the 710", "64 directions"), ("fitted on the 710", "512 numbers")):
        both = {of: {k: np.stack([np.mean([r2(get[k, s][f"{where}|{t}|{of}|{v}"]) for v in range(2)], 0) for s in SEEDS]) for k in KINDS} for of in ("other", "same")}
        table(f"2. ONLY ONE SCAN SHOWS IT ({where}, {t}): 1 - other / same", {k: 1 - both["other"][k] / both["same"][k] for k in KINDS})
        lines.append("    R2 from the other scan: " + "; ".join(f"{k} {both['other'][k][:, 0].mean():.3f}" for k in KINDS))
        lines.append("    R2 from the same scan:  " + "; ".join(f"{k} {both['same'][k][:, 0].mean():.3f}" for k in KINDS))
    table("2b. OWN PAIR: R2 of a scan's 64 directions from the same network's code of the other scan", {k: np.stack([np.mean([r2(get[k, s][f"own pair|64 directions|other|{v}"]) for v in range(2)], 0) for s in SEEDS]) for k in KINDS})

    def right(n, v):
        z = np.load(O / f"out/maker_{n[0]}_{n[1]}.npz")
        y, t = z["true"], z[f"told_{v}"]
        return np.mean([w[:, y == c] @ (t[y == c] == c) / w[:, y == c].sum(1) for c in range(3)], 0)

    for v, view in enumerate(("T1", "FLAIR")):
        table(f"3. SCANNER MAKER told from the {view} code (balanced accuracy, chance .33)", {k: np.stack([right((k, s), v) for s in SEEDS]) for k in KINDS})
    shape = {n: np.load(O / f"out/shape_{n[0]}_{n[1]}.npz") for n in NETS}
    for name in ("left", "whole"):
        table(f"4. REAL BRIGHTNESS SHAPE, {name} (mean R2 of four numbers, both scans)", {k: np.stack([np.mean([shape[k, s][f"{name}_{v}"].mean(1) for v in range(2)], 0) for s in SEEDS]) for k in KINDS})
    lines.append("    part of each number's spread that is left: " + "; ".join(f"{view} " + " ".join(f"{x:.2f}" for x in shape["one", 42][f"part_left_{v}"]) for v, view in enumerate(("T1", "FLAIR"))))
    scan = {n: np.load(O / f"out/rescans_{n[0]}_{n[1]}.npz") for n in NETS}
    for t, parts in (("other scanner, T1 and FLAIR", ("scanner_0", "scanner_1")), ("moving, T1", ("movement_0",))):
        n = len(scan["one", 42][parts[0]])
        u = S.weights(n)[:1001]
        table(f"5. REAL RESCANS, {t} ({n} volunteers): size in the code", {k: np.stack([np.mean([u @ scan[k, s][q] / u.sum(1) for q in parts], 0) for s in SEEDS]) for k in KINDS})
    (HERE / "results/proxy.json").write_text(json.dumps(out, indent=1))
    (HERE / "results/proxy.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    import proxy471

    getattr(proxy471, sys.argv[1])()
