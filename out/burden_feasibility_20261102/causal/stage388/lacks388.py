"""Stage 388: what do both scans show that a whole-brain code lacks? Rules: RULES.md; how: NOTES.md. Averages, counts and intervals only.

    python lacks388.py made OUT.json                  check 4, on made-up worlds
    python lacks388.py real OUT.json --adni DIR --made MADE.json --files FILES.json      only if check 4 passed

PYTHONPATH as in job388.template. The reader is stage 281's predict_k("wide") (ridge, then a Gaussian-kernel ridge on the rest, settings by leave-one-out for each target).
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

TRAIN, NEW, REGIONS, WIDTH = 1121, 431, 16, 32
KEEP, RIDGE, MIN_THINGS, MIN_SECOND, MAX_SHUFFLED = .90, .01, 30, .50, .02
CLEAR, SMALL, LOW = .07, .03, .03   # the rule: the gap's two marks, and the mark for its interval
RUNS, DRAWS = (42, 1, 2), 1000
KINDS = {"complete": (None, 1.), "complete, bent": (None, 3.), "lacks a fifth": (5, 1.), "lacks half": (2, 1.)}   # every which local factor is missing; how far the whole-brain code bends


# --- the things that both scans show

def directions(t1, flair, fit):
    """Ridge canonical correlation fitted on the rows `fit`. Returns both sides' values, standardised on those rows."""
    sides = []
    for x in (t1, flair):
        x = x - x[fit].mean(0)
        x = x / np.maximum(x[fit].std(0), 1e-12)
        c = x[fit].T @ x[fit] / len(x[fit])
        w, v = np.linalg.eigh(c + RIDGE * np.trace(c) / len(c) * np.eye(len(c)))
        sides.append((x, v / np.sqrt(w)))
    (a, ra), (b, rb) = sides
    u, _, vt = np.linalg.svd(ra.T @ (a[fit].T @ b[fit] / len(a[fit])) @ rb)
    out = a @ ra @ u, b @ rb @ vt.T
    return [(p - p[fit].mean(0)) / p[fit].std(0) for p in out]


def things(code, blocks, n_train):
    """code: 2 scans x people x units. The kept things (people x things) and the block each comes from."""
    fit, kept, where = np.arange(n_train), [], []
    for b, units in enumerate(np.array_split(np.arange(code.shape[2]), blocks)):
        p, q = directions(code[0][:, units], code[1][:, units], fit)
        new = [np.corrcoef(p[n_train:, j], q[n_train:, j])[0, 1] for j in range(p.shape[1])]
        good = np.flatnonzero(np.array(new) >= KEEP)
        kept.append((p[:, good] + q[:, good]) / 2)
        where += [b] * len(good)
    return np.concatenate(kept, 1), np.array(where)


# --- the reader

def predict(code, target):
    """Out-of-fold predictions of every column of target from both scans' numbers side by side."""
    import code_to_code as T
    import core281 as C
    x = np.concatenate([code[0], code[1]], 1).astype(np.float64)
    ys, pred = C.cross_predict(x, target, T.fold_list(len(target)), C.predict_k("wide"))
    assert np.array_equal(ys, target)
    return pred["kernel"]


COUNTS = None


def r2(target, pred, n_train):
    """R2 in the new people: row 0 everybody once, then the resamples (1 + draws) x things."""
    global COUNTS
    y, p = target[n_train:], pred[n_train:]
    if COUNTS is None or COUNTS.shape[1] != len(y):
        rng = np.random.default_rng(388)
        COUNTS = np.vstack([np.ones(len(y)), [np.bincount(rng.integers(len(y), size=len(y)), minlength=len(y)) for _ in range(DRAWS)]]).astype(float)
    return 1 - (COUNTS @ (y - p) ** 2) / (COUNTS @ y ** 2 - (COUNTS @ y) ** 2 / len(y))


def show(drawn):
    """drawn: (1 + draws,)."""
    return [float(drawn[0]), *map(float, np.percentile(drawn[1:], [2.5, 97.5]))]


# --- made-up worlds

def world(seed, factors, missing, bend, n=TRAIN + NEW):
    """Region codes and a whole-brain code (each 2 scans x people x units) of independent normal factors."""
    rng = np.random.default_rng([388, seed])
    f = rng.standard_normal((n, factors))
    home = np.array_split(np.arange(6, factors), REGIONS)

    def coded(seen, units, bend):
        x = f[:, seen]
        clean = x @ rng.standard_normal((len(seen), units)) + bend * np.tanh(x @ rng.standard_normal((len(seen), units)))
        clean = clean / clean.std(0)
        return np.stack([clean + .25 * rng.standard_normal(clean.shape) for _ in range(2)])

    regions = np.concatenate([coded(np.r_[0:6, home[r], home[(r + 1) % REGIONS][::2]], WIDTH, 1.) for r in range(REGIONS)], 2)
    local = np.arange(6, factors)
    if missing:
        local = np.delete(local, np.arange(missing - 1, len(local), missing))
    return regions, coded(np.r_[0:6, local], 512, bend)


def made(out):
    rows = []
    for kind, (missing, bend) in KINDS.items():
        for i, factors in enumerate((60, 120, 200)):
            t = time.time()
            regions, whole = world(10 * list(KINDS).index(kind) + i, factors, missing, bend)
            tr, tw = things(regions, REGIONS, TRAIN)[0], things(whole, 1, TRAIN)[0]
            a, b = r2(tr, predict(whole, tr), TRAIN)[0].mean(), r2(tw, predict(regions, tw), TRAIN)[0].mean()
            rows.append(dict(kind=kind, factors=factors, things=[tr.shape[1], tw.shape[1]], A=float(a), B=float(b), gap=float(b - a)))
            print(f"MADE {kind}, {factors} factors: things {tr.shape[1]} / {tw.shape[1]}, A {a:.3f}, B {b:.3f}, gap {b - a:+.3f} ({time.time() - t:.0f} s)", flush=True)
    ranges = {"complete": (-.03, .03), "complete, bent": (-.03, .03), "lacks a fifth": (.07, .14), "lacks half": (.19, .29)}
    ok = all(ranges[r["kind"]][0] <= round(r["gap"], 2) <= ranges[r["kind"]][1] for r in rows)
    Path(out).write_text(json.dumps(dict(rows=rows, passes=ok), indent=1))
    print("CHECK 4", "PASSES" if ok else "FAILS", flush=True)


# --- the real codes

def load(adni, files):
    codes, ids = {}, None
    for name, (path, sha) in files.items():
        p = Path(adni) / path
        assert hashlib.sha256(p.read_bytes()).hexdigest().startswith(sha), f"{name} is not the checked file"
        with np.load(p) as d:
            here = [d[f"ids_{s}"].astype(str) for s in ("train", "val", "test")]
            code = np.concatenate([d[f"code_{s}"] for s in ("train", "val", "test")], 1).astype(np.float64)
        ids = ids or here
        assert all(np.array_equal(x, y) for x, y in zip(ids, here)), f"{name}: other people or another order"
        assert code.shape[:2] == (2, TRAIN + NEW) and len(here[0]) == TRAIN and np.isfinite(code).all(), name
        codes[name] = code
    assert len(set(np.concatenate(ids))) == TRAIN + NEW
    return codes


def verdict(gaps):
    middle = float(np.median([g[0] for g in gaps]))
    if middle >= CLEAR and sum(g[1] > LOW for g in gaps) >= 2:
        return middle, "The whole-brain code lacks things that both scans show"
    return middle, "No sign of it" if middle < SMALL else "small or unclear"


def real(a):
    assert json.loads(Path(a.made).read_text())["passes"], "check 4 has not passed"
    codes = load(a.adni, json.loads(Path(a.files).read_text()))
    T = {k: things(c, REGIONS if k.startswith(("regions", "ae_regions")) else 1, TRAIN) for k, c in codes.items()}
    count = {k: int(v[0].shape[1]) for k, v in T.items()}
    print("THINGS", json.dumps(count), flush=True)
    score = lambda reader, of, order=None: r2(T[of][0], predict(codes[reader] if order is None else codes[reader][:, order], T[of][0]), TRAIN)
    out = dict(things=count, runs={}, second={}, shuffled={}, described={})
    order, after = np.random.default_rng(3881).permutation(TRAIN + NEW), {42: 1, 1: 2, 2: 42}   # run 1 is read by run 2, 2 by 3, 3 by 1
    # the checks first
    for s in RUNS:
        if min(count[f"regions_{s}"], count[f"whole_{s}"]) < MIN_THINGS:
            continue
        for key, kind in (("C", "regions"), ("D", "whole")):
            out["second"][f"{key}_{s}"] = show(score(f"{kind}_{after[s]}", f"{kind}_{s}").mean(1))
        for key, reader, of in (("A", "whole", "regions"), ("B", "regions", "whole")):
            out["shuffled"][f"{key}_{s}"] = show(score(f"{reader}_{s}", f"{of}_{s}", order).mean(1))
        print("CHECKED", s, json.dumps({k: round(v[0], 3) for g in ("second", "shuffled") for k, v in out[g].items() if k.endswith(f"_{s}")}), flush=True)
    enough = all(min(count[f"regions_{s}"], count[f"whole_{s}"]) >= MIN_THINGS for s in RUNS)
    out["checks"] = {"1 at least 30 things": enough, "2 a second run reads .50": enough and all(v[0] >= MIN_SECOND for v in out["second"].values()),
                     "3 shuffled below .02": enough and all(v[0] < MAX_SHUFFLED for v in out["shuffled"].values()), "4 made-up worlds": True}
    print("CHECKS", json.dumps(out["checks"]), flush=True)
    if not all(out["checks"].values()):
        out["verdict"] = "cannot tell"
    else:
        for s in RUNS:
            A, B = score(f"whole_{s}", f"regions_{s}"), score(f"regions_{s}", f"whole_{s}")
            where = T[f"regions_{s}"][1]
            out["runs"][s] = dict(A=show(A.mean(1)), B=show(B.mean(1)), gap=show(B.mean(1) - A.mean(1)), half_read=int((A[0] >= .5).sum()), half_read_B=int((B[0] >= .5).sum()),
                                  spread_A=[float(x) for x in np.percentile(A[0], [10, 25, 50, 75, 90])],
                                  by_region={int(b): [int((where == b).sum()), float(A[0][where == b].mean())] for b in np.unique(where)})
            print("RUN", s, json.dumps({k: v for k, v in out["runs"][s].items() if k != "by_region"}), flush=True)
        out["middle"], out["verdict"] = verdict([out["runs"][s]["gap"] for s in RUNS])
        for name, reader, of in (*((f"autoencoder {s} reads the regions' things", f"ae_whole_{s}", f"regions_{s}") for s in RUNS),
                                 ("region autoencoder reads the regions' things", "ae_regions_42", "regions_42"), ("region autoencoder reads the whole-brain things", "ae_regions_42", "whole_42"),
                                 ("A for autoencoders", "ae_whole_42", "ae_regions_42"), ("B for autoencoders", "ae_regions_42", "ae_whole_42")):
            if count[of]:
                r = score(reader, of)
                out["described"][name] = dict(mean=show(r.mean(1)), half_read=int((r[0] >= .5).sum()), of=count[of])
                print("DESCRIBED", name, json.dumps(out["described"][name]), flush=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print("VERDICT", out["verdict"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("made", "real"))
    p.add_argument("out")
    p.add_argument("--adni"); p.add_argument("--made"); p.add_argument("--files")
    a = p.parse_args()
    made(a.out) if a.what == "made" else real(a)
