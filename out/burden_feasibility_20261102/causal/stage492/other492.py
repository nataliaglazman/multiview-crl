"""Stage 492 (RULES.md), part B: the new network's answers, the usual network, the 16 regions at 1 mm and their joins, read in the 1,354 people of four other studies (stage 425's). Nothing is trained. How a code is made of
two scans is learned from ADNI's 1,121 training people only, as in part A; only the reader is fitted to the new people. Files with one row a person stay in O on the cluster.
Beside them, described only: E, the numbers that the new network is asked for, made by formula from the same scans, without a network (stage 493 found that on ADNI they do as well as the network).
  python other492.py asked | codes | pieces | answer  O --adni A [--jobs J]"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

import score425 as S
import score431 as R
import score463 as K
import score492 as X

SEEDS, NEXT = X.SEEDS, X.NEXT
NEW = {"N": (None, "k"), "U": ("stage460", "p"), "P": ("stage425", "r")}   # where the new people's codes are: this stage's export, stages 460 and 425
WORDS = {"N": X.WORDS["N"], "U": X.WORDS["U"], "P": X.WORDS["P"], "NN": "new network, two copies", "NP": "new network + 16 regions, 1 mm", "PP": "16 regions, 1 mm, two copies", "E": "the numbers the new network is asked for, by formula"}
TODO = [f"{k}{s}" for k in ("NP", "NN", "PP", "N", "P", "U") for s in SEEDS] + ["N42_other", "NP42_other"]   # other: the people of each study exchanged, both scans alike
QUESTIONS = {"5": ("N", "U"), "6": ("NP", "NN")}
KNOWN, MIXED, ALIKE, LEFT, SAME = 1e-3, (-.05, .01), .1, 1e-9, .99


def todo(O):
    """E0: one set, the same for the three copies of the network; it is left out if its check failed."""
    return TODO + ["E0"] * (O / "local/set_E0.npz").exists()


def of(name):
    """(kind, seed, people exchanged?)"""
    a = name.split("_")[0]
    return a.rstrip("0123456789"), int(a.lstrip("NPUE")), "_" in name


def asked(a):
    """E for the new people, if 20 of ADNI's training people get the numbers that stage 481 saved (after the fixed turn, as they are scored). A failed check leaves out E and nothing else."""
    import pairs476
    import torch

    O, A, p = a.o, a.adni, S.People(a.o)
    nets = pairs476.load(A / "stage481/asked_B.npz")[0]

    def made(folder, rows):
        out = []
        for net, w in zip(nets, ("t1", "flair")):
            x = np.load(A / folder / f"train_{w}.npy", mmap_mode="r")
            out.append(np.vstack([net(torch.from_numpy(np.stack([np.asarray(x[r]) for r in rows[i:i + 16]]).astype(np.float32))[:, None]).numpy() for i in range(0, len(rows), 16)]))
        return X.L.turned([v.astype(np.float64) for v in out])

    (O / "local/set_E0.npz").unlink(missing_ok=True)
    few = np.linspace(0, X.W.N - 1, 20).astype(int)
    same = min(float(pairs476.alike(g, s[few]).min()) for g, s in zip(made("bank_n4_96", few), X.W.numbers(A / "stage481", "asked")))
    good = same >= SAME
    (O / "asked.json").write_text(json.dumps({"20 of ADNI's people, lowest correlation of a number with the saved one": same, "used": bool(good)}))
    if not good:
        X.W.stop(f"E is left out: a number made here goes with the saved one only at r = {same:.3f}")
    both = made("stage246/extra/bank", p.rows)
    if not all(np.isfinite(x).all() for x in both):
        X.W.stop("E is left out: not finite")
    np.savez(O / "local/set_E0.npz", t1=both[0], flair=both[1])
    print(f"ASKED for {len(p.study)} people; 20 of ADNI's get their saved numbers, r at least {same:.6f}", flush=True)


def order(old, new):
    """Does number j mean the same in both files? How the numbers go together in ADNI's people and in the new ones (all pairs' correlations, correlated), and the largest of 20 random orders. A mean or a shift says nothing here."""
    r, (one, two) = np.random.default_rng(492), (np.corrcoef(x.T) for x in (old, new))
    on, all_ = np.triu_indices(len(one), 1), np.arange(len(one))
    alike = lambda i: float(np.corrcoef(one[on], two[np.ix_(i, i)][on])[0, 1])
    return alike(all_), max(alike(r.permutation(all_)) for _ in range(20))


def codes(a):
    O, A, n = a.o, a.adni, X.W.N
    ids, p = np.load(A / "stage384/ids.npy").astype(str), S.People(O)
    code, like, everyone = {}, {}, np.arange(len(p.study))
    for s in SEEDS:
        run = X.V.RUN.format("aimalign481_", s)
        old = {"N": A / f"stage{481 if s == 42 else 487}/exports/{run}_step{X.STEP:05d}.npz", **{k: A / X.FILES[k].format(s) for k in "UP"}}
        for k, (folder, letter) in NEW.items():
            one, two = X.opened(old[k], ids), S.load(A / folder if folder else O, f"{letter}{s}").astype(np.float64)
            if two.shape != (2, len(p.study), 512) or not np.isfinite(two).all() or np.array_equal(two[0], two[1]):
                X.W.stop(f"{k}{s}: {two.shape}, not finite, or one code for both scan types")
            like |= {f"{k}{s}, {w}": order(one[v][:n], S.without(p.where, two[v], everyone)) for v, w in enumerate(("T1", "FLAIR"))}
            code[k, s] = [np.vstack(q) for q in zip(one, two)]   # ADNI's people first
        said = X.L.turned(X.E.answers([X.E.trainers(c, slice(0, n)) for c in code["N", s]], *X.V.layer_of(A / f"runs/{run}/model_{X.STEP:05d}.pt")))
        saved = X.W.numbers(A / ("stage486" if s == 42 else f"stage487/s{s}"), "said")
        far = max(float((np.abs(q[:len(ids)] - r) / r.std(0)).max()) for q, r in zip(said, saved))
        if not far <= X.KEEP:
            X.W.stop(f"the answers of seed {s} are not the ones that were scored: {far:.1e}")
        code["N", s] = said
    if not all(own > max(ALIKE, chance) for own, chance in like.values()):
        X.W.stop(f"a code of the new people has its numbers in another order than ADNI's: {like}")
    few = np.arange(0, len(p.study), 3)
    inside = {q: [S.without(p.where, v[len(ids):], everyone)[few] for v in x] for q, x in code.items()}
    alike = {f"{k}{s}": X.same_people(inside["U", s], inside[k, s]) for k in "NP" for s in SEEDS}   # the usual network's readings come back below, so its rows are the right people
    if not all(own > max(.05, chance) for own, chance in alike.values()):
        X.W.stop(f"a file's rows are not the people of its numbers: {alike}")
    blocks, size = {q: X.block(x, n, q[0] == "N") for q, x in code.items()}, {}
    for name in TODO:
        k, s, other = of(name)
        if other:
            continue
        both = code[k, s] if len(k) == 1 else X.joined(blocks[k[0], s], blocks[k[1], NEXT[s] if k[0] == k[1] else s])
        both = [x[len(ids):] for x in both]
        if not all(np.isfinite(x).all() for x in both):
            X.W.stop(f"{name} is not finite")
        np.savez(O / f"local/set_{name}.npz", t1=both[0], flair=both[1])
        size[name] = both[0].shape[1]
    (O / "made.json").write_text(json.dumps({"people": len(p.study), "numbers a scan type": size, "numbers in ADNI's order, correlation of their pairs, and in random orders": like, "people alike in the usual network and in this code, and in random orders": alike}, indent=1))
    print(f"CODES {len(size)} for {len(p.study)} people; numbers in ADNI's order, r at least {min(q[0] for q in like.values()):.2f}, random orders at most {max(q[1] for q in like.values()):.2f}", flush=True)


def exchanged(study):
    """Stage 425's exchange of the people inside each study."""
    r, order = np.random.default_rng([425, 2]), np.arange(len(study))
    for k in np.unique(study):
        i = np.flatnonzero(study == k)
        order[i] = r.permutation(i)
    return order


def crossed(x, y, where, fit, out):
    """Misses and spread of the numbers y guessed from x: align474's straight line with a mean for each study in place of one mean (already out of x and y). A person's own share in that mean counts in the left-out error."""
    s, u = np.linalg.eigh(x[fit] @ x[fit].T)
    s, t, own, best = np.maximum(s, 0), y[fit], where[fit] @ (1 / np.maximum(where[fit].sum(0), 1)), None
    ut, to = u.T @ t, x[out] @ x[fit].T @ u
    for lam in s.max() * np.logspace(-7, 1, 25):
        h = s / (s + lam)
        err, guess = (((t - u @ (h[:, None] * ut)) / (1 - own - u**2 @ h)[:, None]) ** 2).sum(0), to @ (ut / (s + lam)[:, None])
        if best is None:
            best = [err, guess]
        else:
            on = err < best[0]
            best[0][on], best[1][:, on] = err[on], guess[:, on]
    return ((y[out] - best[1]) ** 2).mean(1), (y[out] ** 2).mean(1)


def piece(O, name):
    """One code: the 146 volumes from both scans, from T1 alone and from FLAIR alone (stage 463's reading, with the true number of columns), and the agreement of the two scan types inside the studies."""
    import read384 as Q
    import score260

    path = O / f"local/parts/{name}.npz"
    if path.exists():
        return
    os.sched_setaffinity(0, range(os.cpu_count()))
    k, s, other = of(name)
    p, grid = S.People(O), score260.GRIDS["wide"]
    x = X.W.numbers(O, f"{k}{s}")
    if other:
        x = [v[exchanged(p.study)] for v in x]
    views = {"side": (0, 1)} | ({} if other else {"T1": (0,), "FLAIR": (1,)})
    y, pred, checks = np.zeros(p.y.shape), {h: np.zeros(p.y.shape) for h in views}, [np.inf, 0.0]
    far = np.empty((2, 2, len(p.study)))
    for fit, out in p.folds:
        made = [K.product(p, v, fit, False) for v in x]
        t = S.without(p.base, p.y, fit)
        t = t / t[fit].std(0)
        y[out] = t[out]
        for h, on in views.items():
            kern = R.ready(Q.kernel_of(sum(made[v][0] for v in on), x[0].shape[1] * len(on), fit, out, grid), p, fit, max(made[v][1] for v in on))
            pred[h][out] = R.two_steps(kern, t[fit], grid["ridge"])[0]
            checks = [float(np.minimum(checks[0], kern.low)), float(np.maximum(checks[1], kern.left))]
        z = [S.without(p.where, v, fit) for v in x]
        z = [v / (v[fit].std(0) + 1e-12) for v in z]
        for v in range(2):
            far[v][:, out] = crossed(z[1 - v], z[v], p.where, fit, out)
    if not checks[0] > 0 or not checks[1] < LEFT:
        X.W.stop(f"{name}: smallest denominator {checks[0]:.1e}, largest study mean left {checks[1]:.1e}")
    keep = {h: 1 - S.share(p, y, q) for h, q in pred.items()} | {f"study{j}": 1 - S.share(p, y, pred["side"], j) for j in np.unique(p.study)}
    keep["agree"] = np.mean([1 - (p.weight @ far[v, 0]) / (p.weight @ far[v, 1]) for v in range(2)], 0)
    if not all(np.isfinite(v).all() for v in keep.values()):
        X.W.stop(f"{name} is not finite")
    np.savez(path.with_name(f".{path.name}"), met=K.draws_met(p), **keep)
    os.replace(path.with_name(f".{path.name}"), path)
    print("PIECE", name, flush=True)


def pieces(a):
    from joblib import Parallel, delayed

    import other492 as me

    (a.o / "local/parts").mkdir(exist_ok=True)
    Parallel(n_jobs=a.jobs, batch_size=1)(delayed(me.piece)(a.o, n) for n in todo(a.o))
    print("PIECES", len(todo(a.o)), flush=True)


def holds(d):
    """Stage 479's words."""
    if d[1] > 0 and min(d[3]) > 0:
        return "HOLDS" if d[0] >= X.ADDS else "HOLDS, BUT SMALL"
    return "DOES NOT HOLD" if d[2] < X.ADDS else "CAN'T TELL"


def answer(a):
    O, A, p = a.o, a.adni, S.People(a.o)
    g = S.weights(p)
    main = g["both kinds"]
    raw = {n: dict(np.load(O / f"local/parts/{n}.npz")) for n in todo(O)}
    if {str(x["met"]) for x in raw.values()} != {K.draws_met(p)}:
        X.W.stop("the codes met other people, folds, draws or volumes")
    far = {}
    for s in SEEDS:
        with np.load(A / f"stage460/parts/p{s}.npz") as d:
            far[f"U{s}"] = float(np.abs((raw[f"U{s}"]["side"] - d["all"]) @ main).max())
    if not max(far.values()) <= KNOWN:
        X.W.stop(f"stage 460's readings of the usual network come back only within {max(far.values()):.1e}")
    mixed = {n: float(raw[n]["side"][0] @ main) for n in TODO if n.endswith("_other")}
    if not all(MIXED[0] <= x <= MIXED[1] for x in mixed.values()):
        X.W.stop(f"exchanged people do not read about 0: {mixed}")
    get = lambda k, key="side", w=main: np.stack([raw[f"{k}{s}"][key] @ w if key != "agree" else raw[f"{k}{s}"][key] for s in (SEEDS if k != "E" else (0,))])
    kinds = {"both kinds": ("side", main), "agreement": ("agree", None), "T1 alone": ("T1", main), "FLAIR alone": ("FLAIR", main), **{k: ("side", w) for k, w in g.items() if k != "both kinds"},
             **{S.STUDIES[j]: (f"study{j}", main) for j in np.unique(p.study)}}
    pairs = {**QUESTIONS, "described: N+P minus P+P'": ("NP", "PP"), "described: P minus N": ("P", "N"), **({"described: N minus the numbers it is asked for": ("N", "E")} if "E0" in raw else {})}
    gaps = {q: {k: X.V.over(get(i, *v) - get(j, *v)) for k, v in kinds.items()} for q, (i, j) in pairs.items()}
    level = {WORDS[k]: {n: X.V.over(get(k, *v)) for n, v in kinds.items()} for k in WORDS if k != "E" or "E0" in raw}
    words = {"5": holds(gaps["5"]["both kinds"]), "6": X.word(gaps["6"]["both kinds"])}
    f = lambda d: f"{d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}] ({', '.join(f'{c:+.3f}' for c in d[3])})"
    lines = [f"5. the new network minus the usual one: {words['5']}, {f(gaps['5']['both kinds'])}; agreement {f(gaps['5']['agreement'])}",
             f"6. N+P minus N+N', as they are: {words['6']}, {f(gaps['6']['both kinds'])}; agreement {f(gaps['6']['agreement'])}",
             *(f"{q}: {f(gaps[q]['both kinds'])}; agreement {f(gaps[q]['agreement'])}" for q in gaps if q.endswith("asked for")),
             f"people {len(p.study)}, volumes {len(p.names)}; stage 460's readings come back within {max(far.values()):.1e}; exchanged people read {', '.join(f'{v:+.3f}' for v in mixed.values())}", "",
             "code | " + " | ".join(kinds)] + [f"{k} | " + " | ".join(f"{v[0]:.3f} ({', '.join(f'{c:.3f}' for c in v[3])})" for v in d.values()) for k, d in level.items()]
    lines += [""] + [f"{q}; {k}: {f(v)}" for q, d in gaps.items() for k, v in d.items()]
    X.W.write(O, "answer", lines, {"words": words, "gaps": gaps, "readings": level, "values": {n: {k: float((x["side"][0] @ main) if k == "read" else x["agree"][0]) for k in ("read", "agree")} for n, x in raw.items()},
                                   "exchanged people": mixed, "stage 460 comes back within": far, "people": len(p.study), "volumes": len(p.names)})
    print("ANSWER DONE", flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("asked", "codes", "pieces", "answer"))
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--jobs", type=int, default=4)
    a = q.parse_args()
    (a.o / "local").mkdir(parents=True, exist_ok=True)
    if not (a.o / "people.npz").exists():
        (a.o / "people.npz").symlink_to((a.adni / "stage425/people.npz").resolve())
    X.W.K.free()
    {"asked": asked, "codes": codes, "pieces": pieces, "answer": answer}[a.what](a)
