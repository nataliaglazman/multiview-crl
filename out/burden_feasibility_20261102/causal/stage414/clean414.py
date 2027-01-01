"""Stage 414 (rules: RULES.md): the way without a deep network on new simulated brains, by stage 398's own functions (over398.py, unchanged). Processor only.

    python clean414.py old            stage 302's scans: the three 1,121-people draws of point 8 again, with their ceiling and strength -> old.json
    python clean414.py set 1|2|3      a new set, after its checks -> setN.json
    python clean414.py answer         the two answers -> answer.txt
"""
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent
sys.path[:0] = [str(S.parent / "stage398"), str(S)]
import made414 as M  # noqa: E402
import over398 as V  # noqa: E402
import quiet398 as Q  # noqa: E402

STORE, BAR, NEAR = Path("/data/natalia/stage414"), .40, 6
VIEWS, K, MORE = V.VIEWS, 128, 278


def say(*a, t0=time.time()):
    print(f"{time.time() - t0:5.0f} s", *a, flush=True)


def own_parts(root):
    import size302 as Z
    Z.S2.B.CAUSAL_FACTORS = dict(Z.S2.FACTORS8)
    (a, names), (b, _) = (Z.Z.readable.own_parts(root, s) for s in ("train", "test"))
    return names, a, b, Z.Z.readable


def scans_of(root):
    out = {}
    for v, (f, _) in VIEWS.items():
        at = np.flatnonzero((np.load(root / f"train_{f}.npy", mmap_mode="r") != 0).any(0).ravel())
        out[v] = Q.flat(root, "train", f, at), Q.flat(root, "test", f, at), at
    return out


def fitted_on_training(job):
    """Curved reader fitted on the training people (width and penalty by three folds within them), read in the new people."""
    import read326 as W
    from sklearn.model_selection import KFold
    from threadpoolctl import threadpool_limits
    x, own, x_new, own_new = job
    with threadpool_limits(limits=1):
        m, s = x.mean(0), x.std(0)
        both = np.r_[(x - m) / s, (x_new - m) / s]
        n, d = len(x), W.sqdist(both)
        ym, ys = own.mean(0), own.std(0)
        y, y_new = (own - ym) / ys, (own_new - ym) / ys
        ks = [np.exp(-c / x.shape[1] * d) for c in W.C_ALL]
        score = np.zeros((len(ks), len(W.ALPHAS), y.shape[1]))
        for i, k in enumerate(ks):
            for a, b in KFold(3, shuffle=True, random_state=0).split(x):
                lam, q = np.linalg.eigh(k[np.ix_(a, a)])
                turned, out = q.T @ y[a], k[np.ix_(b, a)] @ q
                for j, alpha in enumerate(W.ALPHAS):
                    score[i, j] -= ((y[b] - out @ (turned / (np.maximum(lam, 0) + alpha)[:, None])) ** 2).sum(0)
        best, r = score.reshape(-1, y.shape[1]).argmax(0), []
        for f, b in enumerate(best):
            k, alpha = ks[b // len(W.ALPHAS)], W.ALPHAS[b % len(W.ALPHAS)]
            p = k[n:, :n] @ np.linalg.solve(k[:n, :n] + alpha * np.eye(n), y[:, f])
            r.append(float(1 - ((y_new[:, f] - p) ** 2).sum() / ((y_new[:, f] - y_new[:, f].mean()) ** 2).sum()))
        return r


def cube_train(place):
    """The training people's own numbers for the recipe: the 2 loudest leftover patterns of a window, at the spread that the new people's have."""
    from threadpoolctl import threadpool_limits
    data = {}
    for v in VIEWS:
        a, b, at = V.LEFT[v]
        i, j, k = np.unravel_index(at, (64, 64, 64))
        on = np.flatnonzero((i >= place[0]) & (i < place[0] + 16) & (j >= place[1]) & (j < place[1] + 16) & (k >= place[2]) & (k < place[2] + 16))
        if len(on) < V.H.LEAST:
            return None
        data[v] = a[:, on], b[:, on]
    with threadpool_limits(limits=1):
        f = V.H.fit({v: d[0] for v, d in data.items()}, {v: d[1] for v, d in data.items()})
    return {v: (f[v][0][:, :2], f[v][2][:, :2]) for v in VIEWS}


def recipe(scans, k=K, people=slice(None)):
    notes, g = V.leftovers(scans, k=k, people=people)
    codes, match, n = V.windows()
    return {form: {v: np.concatenate([x[:, :2] for x in codes[form][v]], 1).astype(float) for v in VIEWS} for form in ("loudest", "pairs")}, g, {"prediction": notes, "cubes": n, "match of pairs 1, 2, 4: training, new": match}


def score(sets, own):
    jobs = [(n, v) for n in sets for v in VIEWS]
    with mp.get_context("fork").Pool(4) as pool:
        out = {}
        for (n, v), r in zip(jobs, pool.imap(V.one, [(sets[n][v], own) for n, v in jobs])):
            out.setdefault(n, {})[v] = r
    return out


def show(names, r):
    for n, x in r.items():
        for v, y in x.items():
            say(f"{n:44s} {v:5s} " + " ".join(f"{q} {z:.3f}" for q, z in zip(names, y)))


def base(root, people, scans):
    """The ceiling (stage 302's label reader on the whole scan) for these training people."""
    names, own, own_new, readable = own_parts(root)
    out = {"ceiling": {}}
    for v in VIEWS:
        x, x_new, _ = scans[v]
        m = x[people].mean(0, dtype=np.float64).astype(np.float32)
        a, b = x[people] - m, x_new - m
        out["ceiling"][v] = [float(q) for q in readable.read((a @ a.T).astype(float), (b @ a.T).astype(float), own[people], own_new)[0]]
    return names, own, own_new, out


def old():
    root, out = Q.OLD, {}
    scans, was = {v: (*[Q.flat(root, s, f, at) for s in ("train", "test")], at) for v, (f, _) in VIEWS.items() for at in [Q.voxels(f)]}, json.loads((S.parent / "stage398/few.json").read_text())
    for s in range(3):
        people = V.H.DRAWS[f"draw{s}"]
        names, _, own_new, b = base(root, people, scans)
        codes, _, notes = recipe(scans, people=people)
        r = score({"recipe": {v: [codes["loudest"][v]] for v in VIEWS}, "pairs": {v: [codes["pairs"][v]] for v in VIEWS}}, own_new)
        far = max(abs(x - y) for form in ("loudest", "pairs") for v in VIEWS for x, y in zip(r["recipe" if form == "loudest" else form][v], was["readings"][f"1,121 people, draw {s}, 128 out, 2 {form}"][v]))
        out[f"draw{s}"] = {**b, "readings": r, "against point 8": far}
        show(names, r), say(f"draw {s}: against point 8 {far:.1e}; the spot's ceiling", {v: round(x[names.index("spot")], 3) for v, x in b["ceiling"].items()})
        (S / "old.json").write_text(json.dumps({"names": names, **out}, indent=1) + "\n")
    say("OLD DONE")


def again():
    """How large the spot itself is in stage 302's people (made414.shown)."""
    out = json.loads((S / "old.json").read_text())
    for s in range(3):
        out[f"draw{s}"].pop("strength", None)
    out["the spot itself"] = M.shown(42, (35, 38, 38)).mean(0).tolist()
    print(out["the spot itself"])
    (S / "old.json").write_text(json.dumps(out, indent=1) + "\n")


def new(which):
    root, seen = STORE / f"set{which}", json.loads((S / "old.json").read_text())
    made, everyone = json.loads((root / "made.json").read_text()), slice(None)
    scans = scans_of(root)
    names, own, own_new, b = base(root, everyone, scans)
    i = names.index("spot")
    out = {"names": names, "made": made, **b, "checks": {}, "readings": {}}
    draws = [seen[f"draw{s}"] for s in range(3)]
    for q, v in enumerate(VIEWS):
        c, w, here = np.mean([d["ceiling"][v][i] for d in draws]), seen["the spot itself"][q], made["the spot itself, T1 and FLAIR"][q]
        out["checks"][v] = {"ceiling": [b["ceiling"][v][i], float(c), bool(abs(b["ceiling"][v][i] - c) <= .10 if which == 1 else b["ceiling"][v][i] >= BAR)], "strength": [here, w, bool(abs(here / w - 1) <= .15)]}
    sizes = [len(scans[v][q]) for v in VIEWS for q in (0, 1)]
    whole = sizes == [1121, 1000] * 2 and all(np.isfinite(scans[v][q]).all() for v in VIEWS for q in (0, 1))
    rows = lambda p: {r.tobytes() for r in np.load(p)}
    apart = not rows(root / "test_zc.npy") & set().union(*(rows(p) for p in (root / "train_zc.npy", Q.OLD / "train_zc.npy", Q.OLD / "test_zc.npy", *(q / f"{s}_zc.npy" for q in STORE.glob("set?") if q != root for s in ("train", "test")))))
    out["checks"]["people"] = {"whole": whole, "nobody seen before": bool(apart)}
    out["passes"] = bool(whole and apart and all(out["checks"][v][q][2] for v in VIEWS for q in ("ceiling", "strength")))
    say(f"set {which} checks:", json.dumps(out["checks"])), (S / f"set{which}.json").write_text(json.dumps(out, indent=1) + "\n")
    if not out["passes"]:
        raise SystemExit("A CHECK FAILS: NOTHING IS READ")
    codes, g, out["notes"] = recipe(scans)

    def add(sets):
        r = score(sets, own_new)
        out["readings"].update(r), show(names, r), (S / f"set{which}.json").write_text(json.dumps(out, indent=1) + "\n")
    add({"recipe": {v: [codes["loudest"][v]] for v in VIEWS}, "pairs": {v: [codes["pairs"][v]] for v in VIEWS}, "the 128 patterns": {v: [g[v]] for v in VIEWS}, "recipe and the 128 patterns": {v: [g[v], codes["loudest"][v]] for v in VIEWS}})
    places = [(p, q, r) for s in (0, 8) for p in range(s, 49, 16) for q in range(s, 49, 16) for r in range(s, 49, 16)]
    with mp.get_context("fork").Pool(4) as pool:
        rows = [r for r in pool.map(cube_train, places, chunksize=1) if r]
        jobs = [tuple(z for q, y in ((0, own), (1, own_new)) for z in (np.concatenate([r[v][q] for r in rows], 1), y)) for v in VIEWS]
        out["readings"]["recipe, reader fitted on the training people"] = r = dict(zip(VIEWS, pool.map(fitted_on_training, jobs)))
    show(names, {"recipe, reader fitted on the training people": r})
    more = {}
    for v in VIEWS:
        x, x_new, at = scans[v]
        m = x.mean(0, dtype=np.float64).astype(np.float32)
        more[v] = [V.loud(x - m, x_new - m, MORE)[2]]
        V.LEFT[v] = x - m, x_new - m, at
    raw, _, n = V.windows()
    add({f"{MORE} loudest patterns": more, "windows, nothing taken out": {v: [np.concatenate([x[:, :2] for x in raw["loudest"][v]], 1).astype(float)] for v in VIEWS}})
    say(f"SET {which} DONE")


def answer():
    sets = {w: json.loads((S / f"set{w}.json").read_text()) for w in (1, 2, 3)}
    if not all(s["passes"] for s in sets.values()):
        raise SystemExit("A CHECK FAILS: NOTHING IS READ")
    i, lines = sets[1]["names"].index("spot"), []
    for q, n in (("Main question, the 2 loudest leftover patterns", "recipe"), ("Second, the 2 best matched pairs", "pairs")):
        r = {w: [s["readings"][n][v][i] for v in VIEWS] for w, s in sets.items()}
        held = sum(min(x) >= BAR for x in r.values())
        lines.append(f"{q}: {'HOLDS' if held == 3 else 'IN PART' if held == 2 else 'NO'}; held in {held} of 3; T1/FLAIR " + ", ".join(f"set {w} {x[0]:.3f}/{x[1]:.3f}" for w, x in r.items()))
    (S / "answer.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    {"old": old, "again": again, "answer": answer}[sys.argv[1]]() if sys.argv[1] != "set" else new(int(sys.argv[2]))
