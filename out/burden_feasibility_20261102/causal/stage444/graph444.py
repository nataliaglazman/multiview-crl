"""Stage 444 (rules: RULES.md): stage 433's marker graphs for the 16-region codes.   python graph444.py O --adni A [--jobs J]
Files with one row a person stay in O/local; result.json holds group numbers only."""
import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

import bio433 as B
import read384 as Q

G, P, G4, J = B.G, B.P, B.G4, B.J
CODES = {**{f"f{s}": f"stage330/joined/F16_s{s}.npz" for s in B.SEEDS}, "Ap42": "stage352/joined/Ap_s42.npz", **{f"{k}{s}": f"stage406/{w}{s}.npz" for k, w in (("k", "ce"), ("j", "ae")) for s in B.SEEDS}}
ADJUST = (("unadjusted", "as in the paper", None), ("age and sex out", "age and sex out", "base"))
HOWS, PAIRS = ("side", "T1", "FLAIR"), np.triu_indices(8, 1)


def prepare(O, A):
    old, record = A / "stage433", {}
    (O / "local").mkdir(parents=True, exist_ok=True)
    for n in ("local/people.npz", "people.npz", *(f"local/gram_{c}.npz" for c in [*CODES, "c42"] if c != "Ap42")):
        if not (O / n).exists():
            (O / n).symlink_to((old / n).resolve())
    who, p = B.ids_of(A), Q.people_of(O, "all")
    with np.load(O / "local/people.npz") as d:
        n_train = int(d["n_train"])
    for n, f in CODES.items():
        with np.load(A / f) as d:
            if "code" in d.files:
                x, ids = d["code"], np.load(A / "stage406/ids.npy").astype(str)
            else:
                x, ids = np.concatenate([d[f"code_{t}"] for t in Q.SPLITS], axis=1), np.concatenate([d[f"ids_{t}"] for t in Q.SPLITS]).astype(str)
                if len(d["ids_train"]) != n_train:
                    raise SystemExit(f"{n}: other training people")
        if x.shape != (2, len(who), 512) or not np.isfinite(x).all() or not np.array_equal(ids, who):
            raise SystemExit(f"{n}: another size, not finite, other people or another order")
        if n[0] in "fkj" and not np.array_equal(x, np.load(old / f"codes/{n}.npy")):
            raise SystemExit(f"{n}: not the code stage 433 read")
        if n == "Ap42" and not (O / "local/gram_Ap42.npz").exists():
            J.save(O, n, list(x), p)
        record[n] = {"file": f, "sha256": sha256((A / f).read_bytes()).hexdigest()[:12], "seed": int(n[-2:] if n.endswith("42") else n[-1]), "step": "each region's own contrastive stop" if n[0] in "fA" else 20000, "people and order match": True}
    return record


def seven(O, name, how):
    """The seven measures read from one code, as stage 433's seven_one does."""
    import score260

    p, m = G4.measured(O)
    grid, pred = score260.GRIDS["wide"], np.zeros(m.shape)
    k, wide = Q.joined(O, [name], how, "all")
    for f, (fit, out) in enumerate(p.folds):
        pred[out] = score260.kprime_columns(Q.kernel_of(k[f], wide[f], fit, out, grid), m[fit], grid["ridge"])[0]
    return pred


def graphs(O, x, key, old=None):
    """For each marker and adjustment: shares of all pairs, the marker's links with everyone, shuffled people; agreement with the measured values' links in the same draws."""
    c, (p, m), out = B.cohort(O), G4.measured(O), {}
    place = {r: q for q, r in enumerate(c["rows"].tolist())}
    for j, marker in enumerate(B.MARKERS):
        at = np.array([q for q, r in enumerate(p.rows.tolist()) if r in place and np.isfinite(c["y"][place[r], j]) and p.held[q]])
        mine = np.array([place[r] for r in p.rows[at].tolist()])
        y, n = B.normal(c["y"][mine, j]), len(at)
        w, rng = np.vstack([np.ones(n), P.subsets(n, round(G.KEEP * n), G.SUBSETS)]), np.random.default_rng([433, 7, j])
        for name, title, level in ADJUST:
            given = None if level is None else B.design(c, mine, level)
            got, true = (np.concatenate([B.skeleton(np.column_stack([v[at], y]), q, given) for q in (w[:1], w[1:])])[:, :, 7][:, :7] for v in (x, m))
            every = B.skeleton(np.column_stack([x[at], y]), w[1:], given)[:, PAIRS[0], PAIRS[1]].mean(0)
            shuffled = np.mean([B.skeleton(np.column_stack([x[at], y[rng.permutation(n)]]), w[:1], given)[0, :7, 7] for _ in range(100)], 0)
            share, gap = got[1:].mean(0), None
            if old is not None:
                with np.load(old.format(marker)) as d:
                    gap = max(float(np.abs(share - d[f"new|{title}|share"]).max()), float(np.abs(true[1:].mean(0) - d[f"new|{title}|true share"]).max()), float(np.abs(got[0].astype(float) - d[f"new|{title}|links"]).max()))
            out[f"{marker}|{name}"] = {"people": n, "share": share, "everyone": got[0].astype(float), "pairs": every, "shuffled": shuffled, "same as measured": (2 * (got & true).sum(1) / np.maximum(got.sum(1) + true.sum(1), 1))[1:].mean(), "gap to stage 433": gap}
    return key, out


def one(O, A, name, how):
    old = str(A / f"stage433/seven/node_{name}_{{}}.npz") if how == "side" and name != "Ap42" else None
    p, m = G4.measured(O)
    x = m if name == "true" else seven(O, name, how)
    r2 = 1 - ((m[p.held] - x[p.held]) ** 2).sum(0) / ((m[p.held] - m[p.held].mean(0)) ** 2).sum(0)
    far = float(np.abs(x - np.load(A / f"stage433/seven/{name}.npy")).max()) if old and name != "true" else None
    score = None
    if name == "Ap42":
        z, truth = P.draw(m, p.held, range(G.STUDIES))
        score = float(P.f1(P.links_of(np.ones((1, int(p.held.sum()))), x[p.held], z), truth)["brain-table"][0].mean())
    return (*graphs(O, x, (name, how), old), r2, far, score)


def main():
    q = argparse.ArgumentParser()
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--jobs", type=int, default=8)
    a = q.parse_args()
    import graph444 as me

    O, A, record = a.o, a.adni, prepare(a.o, a.adni)
    todo = [("true", "side"), ("c42", "side"), *((n, h) for n in CODES for h in HOWS)]
    done = Parallel(n_jobs=a.jobs)(delayed(me.one)(O, A, *t) for t in todo)
    R = {k: (g, r2, far, score) for k, g, r2, far, score in done}
    far433 = max(v["gap to stage 433"] for g, *_ in R.values() for v in g.values() if v["gap to stage 433"] is not None)
    read433 = max(f for _, _, f, _ in R.values() if f is not None)
    far352 = {}
    for h, w in (("side", "both"), ("T1", "T1"), ("FLAIR", "FLAIR")):
        f = A / f"stage352/parts/graph_Ap_{w}_0of1.npz"
        if f.exists():
            with np.load(f) as d:
                at = [d["names"].astype(str).tolist().index(x) for x in G.NODES.values()]
                far352[h] = {"readings": float(np.abs(R["Ap42", h][1] - d["r2"].reshape(-1, d["r2"].shape[-1])[0][at]).max()), "graph score": abs(R["Ap42", h][3] - float(d["score"].reshape(-1, d["score"].shape[-1])[0, 0]))}
    f = lambda v: np.round(np.asarray(v, float), 3).tolist()  # noqa: E731
    groups = {"region contrastive, mean of 3": [f"f{s}" for s in B.SEEDS], **{f"region contrastive, seed {s}": [f"f{s}"] for s in B.SEEDS}, "region autoencoder, seed 42": ["Ap42"], "whole-brain contrastive, mean of 3": [f"k{s}" for s in B.SEEDS],
              "whole-brain autoencoder, mean of 3": [f"j{s}" for s in B.SEEDS], "measured values": ["true"]}
    names = [*G.NODES, "marker"]
    out = {"measures": list(G.NODES), "pairs": [f"{names[i]} - {names[j]}" for i, j in zip(*PAIRS)], "codes": record, "people": {m: R["true", "side"][0][f"{m}|unadjusted"]["people"] for m in B.MARKERS}, "graphs": {}, "read (R2)": {}}
    for title, ns in groups.items():
        for scans in ("both scans", "one scan"):
            hows = ("side",) if scans == "both scans" or ns == ["true"] else ("T1", "FLAIR")
            pick = lambda key, what: np.array([np.mean([R[n, h][0][key][what] for h in hows], 0) for n in ns])  # noqa: E731, B023
            out["read (R2)"][f"{title}|{scans}"] = f(np.mean([R[n, h][1] for n in ns for h in hows], 0))
            for m in B.MARKERS:
                for adj, *_ in ADJUST:
                    k = f"{m}|{adj}"
                    v = pick(k, "share")
                    out["graphs"][f"{title}|{scans}|{k}"] = {"share": f(v.mean(0)), **({"lowest": f(v.min(0)), "highest": f(v.max(0))} if len(ns) > 1 else {}), "everyone": f(pick(k, "everyone").mean(0)), "shuffled": f(pick(k, "shuffled").mean(0)),
                                                                "agreement with measured": round(float(pick(k, "same as measured").mean()), 3), "all pairs": f(pick(k, "pairs").mean(0))}
    out["checks"] = {"stage 433's shares again within": far433, "stage 433's readings again within": read433, "stage 352's region autoencoder again within": far352, "shuffled marker, mean share of links": round(float(np.mean([v["shuffled"] for g, *_ in R.values() for v in g.values()])), 4)}
    out["checks"]["ok"] = bool(far433 <= 1e-9 and read433 <= 1e-9 and "side" in far352 and all(v["readings"] <= .002 and v["graph score"] <= .01 for v in far352.values()))
    (O / "result.json").write_text(json.dumps(out, indent=1))
    print("RESULT" if out["checks"]["ok"] else "A CHECK FAILS", json.dumps(out["checks"]), flush=True)


if __name__ == "__main__":
    main()
