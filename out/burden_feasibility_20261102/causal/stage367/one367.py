"""Stage 367 (rules: causal/stage367/NOTES.md): is hippocampus and entorhinal detail in the saved region networks' maps, and can the 272 people show a gain?

    python -c 'import one367; one367.main()' reads|maps|repeats|report ADNI OUT --anchors CSV --freesurfer CSV --manifest CSV

Steps keep their results in OUT/parts, so a job that starts again goes on. Files with one row per person stay in OUT/parts on the cluster; report.json holds group results only.
Reused unchanged: stage 317's reader (stage 305's kernels, stage 330's choice of people and tables), stage 187's own parts, stage 330's region boxes.
"""
import argparse
import json
import os
import pickle
import time
from pathlib import Path

import numpy as np

SEEDS, SPLITS, REGIONS = (42, 1, 2), ("train", "val", "test"), ("g09", "g10")
SIX = {"left hippocampus volume": "ST29SV", "right hippocampus volume": "ST88SV", "left entorhinal volume": "ST24CV", "right entorhinal volume": "ST83CV",
       "left entorhinal thickness": "ST24TA", "right entorhinal thickness": "ST83TA"}
STORED = {"F16": (.121, .141, .050, .080, .030, .056), "F64": (.168, .120, .114, .115, .109, .080)}  # replaced by stage 330's report where it can be read
UNITS, EDGE, WINDOW = 32, 96, 96
ALPHAS = np.logspace(-5, 6, 23)
SETS = {"all": None, "64 components": 64, "256 components": 256}
BOOT, BOOT_SEED, SPLITS_N, LINE = 10000, 367, 10, .0143
RUN = "adni_n4_192_F16_{r}_codebatch_predict0_c32_20k_j3_aeenc_scanonly_s{s}"


def keep(path, make):
    """The saved result, or make() saved."""
    path = Path(path)
    if path.exists():
        return pickle.loads(path.read_bytes())
    t, out = time.time(), make()
    new = path.with_suffix(".new")
    new.write_bytes(pickle.dumps(out))
    os.replace(new, path)
    print(f"{path.stem}: {time.time() - t:.0f} s", flush=True)
    return out


# --- people and measures ---------------------------------------------------------------------------------------------


class People:
    """Stage 330's 982 people in its order (the 710 first), their row in the bank's order, and the eight targets: six own parts, whole hippocampus left and right."""

    def __init__(self, a):
        import adni_anchors as A
        import own_parts as O
        import shared_measures as SM

        with np.load(Path(a.adni) / "stage330" / "joined" / "F16_s42.npz") as d:
            self.ids = {s: d[f"ids_{s}"].astype(str) for s in SPLITS}
        values, near, _ = A.load_anchors(a.anchors, manifest=a.manifest)
        self.raw, self.cols, _ = SM.raw_measures(a.anchors, a.freesurfer)
        self.main, self.O = {s for s in values if s in near}, O
        train, held = self.ids["train"], np.concatenate([self.ids["val"], self.ids["test"]])
        self.names, tr, he, x_tr, x_he, _, _ = O.table(self.raw, self.cols, train, held, self.main)
        self.rows, self.n = np.concatenate([tr, len(train) + he]), len(tr)
        self.everyone = np.concatenate([train, held])
        self.subjects = self.everyone[self.rows]
        self.held = np.arange(len(self.rows)) >= self.n
        self.y = np.vstack(self.targets(x_tr, x_he))
        self.in_training = int(np.isin(self.subjects, train).sum()), int(np.isin(self.subjects[self.held], train).sum())

    def targets(self, x_tr, x_he):
        six, hip = [self.names.index(c) for c in SIX.values()], [self.names.index(c) for c in ("ST29SV", "ST88SV")]
        own, whole = self.O.own(x_tr, x_he, 5)[:2], self.O.own(x_tr, x_he, 0)[:2]
        return [np.hstack([o[:, six], w[:, hip]]) for o, w in zip(own, whole)]

    def fold(self, fit, out):
        """The targets with every adjustment fitted on `fit` only."""
        names, tr, he, x_tr, x_he, _, _ = self.O.table(self.raw, self.cols, self.subjects[fit], self.subjects[out], self.main)
        assert names == self.names and np.array_equal(tr, np.arange(len(fit))) and np.array_equal(he, np.arange(len(out)))
        return self.targets(x_tr, x_he)


def code_of(path, people, regions=None):
    """(2 scans, 982, units) of a saved code; `regions`: only these regions' 32 units."""
    with np.load(path) as d:
        assert all(np.array_equal(d[f"ids_{s}"].astype(str), people.ids[s]) for s in SPLITS), path
        x = np.concatenate([d[f"code_{s}"] for s in SPLITS], axis=1).astype(np.float64)
    if regions:
        x = x[:, :, np.concatenate([np.arange(UNITS * int(r[1:]), UNITS * (int(r[1:]) + 1)) for r in regions])]
    return x[:, people.rows]


def codes(adni, people):
    """name -> (code, widths of its parts)."""
    adni, out = Path(adni), {}
    for s in SEEDS:
        out[f"F16_s{s}"] = (code_of(adni / f"stage330/joined/F16_s{s}.npz", people), [UNITS] * 16)
        out[f"pair_s{s}"] = (code_of(adni / f"stage330/joined/F16_s{s}.npz", people, REGIONS), [UNITS] * 2)
        out[f"pair2mm_s{s}"] = (code_of(adni / f"stage305/joined/R512_s{s}.npz", people, REGIONS), [UNITS] * 2)
    out["F64_s42"] = (code_of(adni / "stage330/joined/F64_s42.npz", people), [UNITS] * 64)
    return out


# --- stage 330's reader ----------------------------------------------------------------------------------------------


def their_fit(x_fit, x_out, y_fit, widths):
    import code_to_code as T
    import plain317 as Q
    import score260
    import score305 as P

    P.block_kernel = Q.block_kernel
    score260.CURRENT["label"] = "stage367"
    a, b = T.standardize(x_fit, x_out)
    return P.predict_blocks(widths)(a, b, y_fit)["kernel"]


def their_folds(x, y, widths):
    """Stage 330's read of one scan: five folds over the 982, everything out of fold."""
    import code_to_code as T

    p = np.zeros(y.shape)
    for out in T.fold_list(len(y)):
        fit = np.setdiff1d(np.arange(len(y)), out)
        p[out] = their_fit(x[fit], x[out], y[fit], widths)
    return p


def r2(y, p):
    return 1 - ((y - p) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)


def reads(a, people, out):
    from joblib import Parallel, delayed

    c = codes(a.adni, people)
    todo = [(k, v) for k in c for v in (0, 1)]
    todo.sort(key=lambda t: -len(c[t[0]][1]))
    got = keep(out / "theirs.pkl", lambda: dict(zip(todo, Parallel(n_jobs=a.jobs, backend="loky")(
        delayed(their_folds)(c[k][0][v], people.y, c[k][1]) for k, v in todo))))
    h, stored = people.held, dict(STORED)
    sc = json.loads((Path(a.adni) / "stage330" / "score_r2.json").read_text())
    at = [sc["names"].index(x) for x in SIX.values()]
    stored = {k: [sc["tables"]["own"]["per_measure"][k][j] for j in at] for k in ("F16", "F64")}
    gate = {}
    for k, copies in (("F16", SEEDS), ("F64", (42,))):
        now = np.median([np.mean([r2(people.y[h], got[f"{k}_s{s}", v][h])[:6] for v in (0, 1)], axis=0) for s in copies], axis=0)
        gate[k] = {"stored": stored[k], "again": now.tolist(), "largest gap": float(np.abs(now - stored[k]).max())}
        print(f"gate R, {k}: again {np.round(now, 4).tolist()}, stored {np.round(stored[k], 4).tolist()}", flush=True)
    (out / "gate_r.pkl").unlink(missing_ok=True)  # never an earlier try's
    keep(out / "gate_r.pkl", lambda: gate)
    if max(g["largest gap"] for g in gate.values()) > .002:
        raise SystemExit("GATE R FAILS")
    pair = {s: their_fit(c[f"pair_s{s}"][0][0][~h], c[f"pair_s{s}"][0][0][h], people.y[~h], [UNITS] * 2) for s in SEEDS}
    keep(out / "a_theirs_710.pkl", lambda: pair)


# --- the maps --------------------------------------------------------------------------------------------------------


def network():
    from torch import nn

    return nn.Sequential(nn.Conv3d(1, 16, 4, stride=2, padding=1), nn.GELU(), nn.Conv3d(16, 32, 4, stride=2, padding=1), nn.GELU(),
                         nn.Conv3d(32, 64, 4, stride=2, padding=1), nn.GELU(), nn.Conv3d(64, 64, 4, stride=2, padding=1), nn.GELU(),
                         nn.Flatten(), nn.Linear(64 * (EDGE // 16) ** 3, UNITS))


def stop_of(adni, region, seed):
    return json.loads((Path(adni) / f"stage330/curves/F16_{region}_s{seed}.json").read_text())["stop"]


def scans(adni, region, people):
    """The 982 people's T1 boxes of one region (float32), and the box's place in the window and the region's voxels in the box."""
    import window330 as W

    _, mask = W.region_mask(16, region)
    box = W.box_of(mask)
    for s in SPLITS:
        assert np.array_equal(np.load(Path(adni) / f"bank_n4_192/{s}_ids.npy", allow_pickle=True).astype(str), people.ids[s]), "the scans' people"
    x = np.concatenate([np.load(W.cut_file(Path(adni) / "stage330" / "boxes", 16, region, s, "t1"), mmap_mode="r") for s in SPLITS])[people.rows].astype(np.float32)
    sides = x.shape[1:]
    assert sides == mask[box].shape
    place = tuple(slice((WINDOW - n) // 2, (WINDOW - n) // 2 + n) for n in sides)
    return x, place, mask[box]


def forward(adni, region, seed, trained, x, place, people, batch=16):
    """Layers b and c for every person, after gate F: the output is the saved code."""
    import torch

    torch.manual_seed(seed)
    net = network()
    step = stop_of(adni, region, seed) if trained else 0
    if trained:
        state = torch.load(Path(adni) / "runs" / RUN.format(r=region, s=seed) / f"model_{step:05d}.pt", map_location="cpu")["model"]
        net.load_state_dict({k.removeprefix("encoder.net."): v for k, v in state.items() if k.startswith("encoder.net.")})
    net.eval()
    b, c, code = [], [], []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            z = torch.zeros(len(x[i : i + batch]), 1, WINDOW, WINDOW, WINDOW)
            z[(slice(None), 0, *place)] = torch.from_numpy(x[i : i + batch])
            m = net[:6](z)
            n = net[6:8](m)
            c.append(m.flatten(1).numpy())
            b.append(n.flatten(1).numpy())
            code.append(net[8:](n).numpy())
    code = np.concatenate(code)
    saved = code_of(Path(adni) / f"stage330/exports/{RUN.format(r=region, s=seed)}_step{step:05d}.npz", people)[0]
    gap = float((np.abs(code - saved) / saved.std(0)).max())
    return np.concatenate(b), np.concatenate(c), code, gap


def gram(parts, fit, out):
    """Linear kernels fit x fit and out x fit over the parts' columns, each centred and scaled on `fit`; the number of columns."""
    k_ff, k_of, p = 0.0, 0.0, 0
    for x in parts:
        for j in range(0, x.shape[1], 16384):
            z = x[:, j : j + 16384].astype(np.float64)
            mean, sd = z[fit].mean(0), z[fit].std(0)
            on = sd > 1e-6
            z = (z[:, on] - mean[on]) / sd[on]
            k_ff, k_of, p = k_ff + z[fit] @ z[fit].T, k_of + z[out] @ z[fit].T, p + int(on.sum())
    return k_ff / p, k_of / p, p


def ridge(k_ff, k_of, y, top=None):
    """Kernel ridge with an intercept; its strength by leaving one out, per measure; `top`: only the strongest components. (predictions, index of the strength)"""
    lam, vec = np.linalg.eigh(k_ff)
    lam, vec = np.maximum(lam[::-1], 0), vec[:, ::-1]
    use = lam > lam[0] * 1e-9
    if top:
        use &= np.arange(len(lam)) < top
    lam, vec = lam[use], vec[:, use]
    mean = y.mean(0)
    proj, err, n = vec.T @ (y - mean), [], len(y)
    for a in ALPHAS:
        s = lam / (lam + a)
        err.append((((y - mean - vec @ (s[:, None] * proj)) / (1 - 1 / n - vec**2 @ s)[:, None]) ** 2).sum(0))
    best = np.argmin(err, axis=0)
    beta = proj / (lam[:, None] + ALPHAS[best][None])
    return mean + (k_of @ vec) @ beta, best


def score_parts(parts, people, folds=True):
    """One representation: the 710-to-272 predictions of each set of components, and the 272's from stage 330's five folds over the 982."""
    import code_to_code as T

    fit, out = np.flatnonzero(~people.held), np.flatnonzero(people.held)
    k_ff, k_of, p = gram(parts, fit, out)
    res = {"columns": p, "710": {}, "strength": {}}
    for name, top in SETS.items():
        if top is None or top < p:
            res["710"][name], best = ridge(k_ff, k_of, people.y[fit], top)
            res["strength"][name] = ALPHAS[best].tolist()
    if folds:
        pred = np.zeros(people.y.shape)
        for f in T.fold_list(len(people.y)):
            rest = np.setdiff1d(np.arange(len(people.y)), f)
            k_ff, k_of, _ = gram(parts, rest, f)
            pred[f] = ridge(k_ff, k_of, people.y[rest])[0]
        res["982 in turns"] = pred
    return res


def maps(a, people, out):
    import torch

    torch.set_num_threads(a.threads)
    x = {}

    def load():
        if not x:
            x.update({r: scans(a.adni, r, people) for r in REGIONS})
        return x

    keep(out / "e.pkl", lambda: score_parts([v[:, m] for v, _, m in load().values()], people))
    for trained in (True, False):
        for s in SEEDS:
            def one():
                got = {r: forward(a.adni, r, s, trained, *load()[r][:2], people) for r in REGIONS}
                gap = max(g[3] for g in got.values())
                print(f"gate F, {'trained' if trained else 'untrained'} s{s}: largest gap {gap:.2e} of a unit's spread", flush=True)
                if gap > 1e-3:
                    raise SystemExit("GATE F FAILS")
                if trained and s == 42:
                    np.savez(out / "b_s42.npz", x=np.hstack([got[r][0] for r in REGIONS]).astype(np.float32), y=people.y, held=people.held)
                return {"gap": gap, "a": score_parts([got[r][2] for r in REGIONS], people), "b": score_parts([got[r][0] for r in REGIONS], people),
                        "c": score_parts([got[r][1] for r in REGIONS], people)}
            keep(out / f"{'t' if trained else 'u'}_s{s}.pkl", one)


# --- check 2, all 982 taking turns -----------------------------------------------------------------------------------


def turn(folder, name, x, widths, split, folds):
    """One code, one split of the 982 into five: out-of-fold predictions, targets refitted in each fold."""
    def make():
        p, y = np.zeros((len(x), 8)), np.zeros((len(x), 8))
        for out, (y_fit, y_out) in folds:
            fit = np.setdiff1d(np.arange(len(x)), out)
            p[out], y[out] = their_fit(x[fit], x[out], y_fit, widths), y_out
        return y, p
    return keep(Path(folder) / f"turn_{name}_{split}.pkl", make)


def repeats(a, people, out):
    from joblib import Parallel, delayed

    n, plan = len(people.y), {}
    for split in range(SPLITS_N):
        parts = np.array_split(np.random.default_rng(3670 + split).permutation(n), 5)
        plan[split] = [(np.sort(f), people.fold(np.setdiff1d(np.arange(n), f), np.sort(f))) for f in parts]
    c = codes(a.adni, people)
    todo = sorted(((k, s) for k in c for s in plan), key=lambda t: (t[1], -len(c[t[0]][1])))
    Parallel(n_jobs=a.jobs, backend="loky")(delayed(turn)(out, k, c[k][0][0], c[k][1], s, plan[s]) for k, s in todo)


# --- the report ------------------------------------------------------------------------------------------------------


def draws(n):
    return np.random.default_rng(BOOT_SEED).multinomial(n, np.full(n, 1 / n), size=BOOT).astype(np.float64)


def marks(y, p, w=None):
    """R2 of each measure; with counts w (resamples, people): on every resample."""
    w = np.ones((1, len(y))) if w is None else w
    n = w.sum(1)[:, None]
    return 1 - (w @ (y - p) ** 2) / (w @ y**2 - (w @ y) ** 2 / n)


def two(m):
    """(resamples, 8 measures) -> the main score and whole hippocampus."""
    return np.stack([m[:, :6].mean(1), m[:, 6:].mean(1)])


def ci(point, boot):
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"point": float(point), "lo": float(lo), "hi": float(hi), "se": float(np.std(boot))}


def check1(people, out, w):
    h = people.held
    y = people.y[h]
    t = {s: keep(out / f"t_s{s}.pkl", None) for s in SEEDS}
    u = {s: keep(out / f"u_s{s}.pkl", None) for s in SEEDS}
    e, theirs, turns = keep(out / "e.pkl", None), keep(out / "a_theirs_710.pkl", None), keep(out / "theirs.pkl", None)
    res = {"gate F, largest gap": max(x["gap"] for x in [*t.values(), *u.values()]), "columns": {**{k: t[42][k]["columns"] for k in "abc"}, "e": e["columns"]}, "ways": {}}
    ways = [*SETS, "982 in turns"]
    for way in ways:
        def of(r):
            return r["982 in turns"][h] if way == "982 in turns" else r["710"].get(way)
        pred = {**{k: [of(t[s][k]) for s in SEEDS] for k in "abc"}, **{f"{k} untrained": [of(u[s][k]) for s in SEEDS] for k in "abc"}, "e": [of(e)]}
        if way in ("all", "982 in turns"):
            pred["a, stage 330's reader"] = [theirs[s] if way == "all" else turns[f"pair_s{s}", 0][h] for s in SEEDS]
        pred = {k: v for k, v in pred.items() if v[0] is not None}
        point = {k: np.array([two(marks(y, p))[:, 0] for p in v]) for k, v in pred.items()}  # (copies, 2)
        boot = {k: np.array([two(marks(y, p, w)) for p in v]) for k, v in pred.items()}  # (copies, 2, resamples)
        block = {"scores": {}, "differences": {}}
        for k in pred:
            block["scores"][k] = {m: {**ci(point[k][:, i].mean(), boot[k][:, i].mean(0)), "copies": point[k][:, i].tolist()} for i, m in enumerate(("main", "whole hippocampus"))}
            block["scores"][k]["measures"] = np.mean([marks(y, p)[0] for p in pred[k]], axis=0).tolist()
        for x, z in (("b", "a"), ("c", "a"), ("b", "b untrained"), ("c", "c untrained"), ("b", "e"), ("c", "e"), ("e", "a"), ("b", "a, stage 330's reader"), ("c", "a, stage 330's reader")):
            if x in pred and z in pred:
                block["differences"][f"{x} - {z}"] = {m: {**ci(point[x][:, i].mean() - point[z][:, i].mean(), boot[x][:, i].mean(0) - boot[z][:, i].mean(0)),
                                                          "copies": (point[x][:, i] - point[z][:, i]).tolist()} for i, m in enumerate(("main", "whole hippocampus"))}
        res["ways"][way] = block
    d = {k: v["main"] for k, v in res["ways"]["all"]["differences"].items()}
    passes = [k for k in "bc" if d[f"{k} - a"]["point"] >= .04 and d[f"{k} - a"]["lo"] > 0 and min(d[f"{k} - a"]["copies"]) > 0]
    word = "already there" if passes else "not there, as far as these readers can tell"
    if passes and not any(d[f"{k} - {k} untrained"]["lo"] > 0 and d[f"{k} - e"]["lo"] > 0 for k in passes):
        word += "; training did not put it there"
    return {**res, "layers that pass": passes, "verdict": word}


def compare(boot, point):
    """A, B and C from the main score's resamples and points of every code (copy)."""
    pairs = [(x, z) for i, x in enumerate(SEEDS) for z in SEEDS[i + 1 :]]
    each = [float(np.std(boot[f"pair_s{x}"] - boot[f"pair_s{z}"])) for x, z in pairs]
    mean = lambda k, q: np.mean([q[f"{k}_s{s}"] for s in SEEDS], axis=0)
    out = {"A": {"se": float(np.sqrt(np.mean(np.square(each)) / 3)), "each pair": each}}
    out["B"] = ci(point["F64_s42"] - mean("F16", point), boot["F64_s42"] - mean("F16", boot))
    out["C"] = ci(mean("pair", point) - mean("pair2mm", point), mean("pair", boot) - mean("pair2mm", boot))
    for v in out.values():
        v["smallest gain found 80%"] = 2.8 * v["se"]
        v["good enough"] = v["se"] <= LINE
    return out


def check2(people, out, w):
    h, y = people.held, people.y[people.held]
    names = [f"{k}_s{s}" for k in ("F16", "pair", "pair2mm") for s in SEEDS] + ["F64_s42"]
    theirs, res = keep(out / "theirs.pkl", None), {}
    boot = {k: two(marks(y, theirs[k, 0][h], w))[0] for k in names}
    point = {k: float(two(marks(y, theirs[k, 0][h]))[0, 0]) for k in names}
    res["stage 330's reader"] = {**compare(boot, point), "points": point, "spread between seeds": {k: float(np.std([point[f"{k}_s{s}"] for s in SEEDS], ddof=1)) for k in ("F16", "pair", "pair2mm")},
                                 "both scans, points": {k: float(np.mean([two(marks(y, theirs[k, v][h]))[0, 0] for v in (0, 1)])) for k in names}}
    t = {s: keep(out / f"t_s{s}.pkl", None)["a"]["710"]["all"] for s in SEEDS}
    b1 = {s: two(marks(y, t[s], w))[0] for s in SEEDS}
    each = [float(np.std(b1[x] - b1[z])) for x, z in ((42, 1), (42, 2), (1, 2))]
    res["check 1's ridge, A only"] = {"se": float(np.sqrt(np.mean(np.square(each)) / 3)), "each pair": each}
    ok = [res["stage 330's reader"][k]["good enough"] for k in "ABC"]
    res["verdict"] = "good enough" if all(ok) else "it depends" if any(ok) else "not good enough"
    turns = {(k, s): keep(out / f"turn_{k}_{s}.pkl", None) for k in names for s in range(SPLITS_N)}
    everyone = draws(len(people.y))
    for who, sel, ww in (("272", h, w), ("982", np.ones(len(h), bool), everyone)):
        boot, point, alone = {k: 0.0 for k in names}, {k: 0.0 for k in names}, []
        for s in range(SPLITS_N):
            b = {k: two(marks(turns[k, s][0][sel], turns[k, s][1][sel], ww))[0] for k in names}
            q = {k: float(two(marks(turns[k, s][0][sel], turns[k, s][1][sel]))[0, 0]) for k in names}
            alone.append({k: v["se"] for k, v in compare(b, q).items()})
            boot, point = {k: boot[k] + b[k] / SPLITS_N for k in names}, {k: point[k] + q[k] / SPLITS_N for k in names}
        res[f"ten splits, {who} scored"] = {**compare(boot, point), "points": point, "se of one split": {k: [x[k] for x in alone] for k in "ABC"}}
    return res


def report(a, people, out):
    w = draws(int(people.held.sum()))
    rep = {"people": {"read": len(people.y), "fitted on": people.n, "scored": int(people.held.sum()), "networks' training people": len(people.ids["train"]),
                      "of those read, in the networks' training": people.in_training[0], "of those scored, in the networks' training": people.in_training[1]},
           "measures": [*SIX, "whole left hippocampus", "whole right hippocampus"], "gate R": keep(out / "gate_r.pkl", None),
           "check 1": check1(people, out, w), "check 2": check2(people, out, w)}
    Path(a.out, "report.json").write_text(json.dumps(rep, indent=1))
    for s, name in ((people.ids["train"], "training"), (people.subjects, "read")):
        (out / f"ids_{name}.txt").write_text("\n".join(s) + "\n")
    print("REPORT", rep["check 1"]["verdict"], "|", rep["check 2"]["verdict"], flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("reads", "maps", "repeats", "report"))
    p.add_argument("adni")
    p.add_argument("out")
    for name in ("--anchors", "--freesurfer", "--manifest"):
        p.add_argument(name)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--threads", type=int, default=16)
    a = p.parse_args()
    out = Path(a.out) / "parts"
    out.mkdir(parents=True, exist_ok=True)
    people = People(a)
    print(f"{a.what}: {people.n} + {int(people.held.sum())} people", flush=True)
    {"reads": reads, "maps": maps, "repeats": repeats, "report": report}[a.what](a, people, out)
    print("STEP DONE", a.what, flush=True)
