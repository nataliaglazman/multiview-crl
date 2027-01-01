"""Stage 481, the main numbers counted again (RULES.md, gate 4). Written before any number of the stage was opened, without the code of score481.py or of the programs it calls: the straight lines, the agreement and
the paper's reader are those of stage 478's second program (recount478.py, byte for byte); a part of a trip is a power of the there-and-back matrix, from one symmetric-definite eigenproblem; the words are written again from the rules.
Shared: who the people are, their measures and folds, the weights of the measures, and the seeds of the draws.
  python recount481.py step|net O --adni A [--new FILE] [--jobs J]"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy.linalg import eigh, solve

import recount478 as S

T = (0, .1, .25, .5, 1, 2, 4)
RUN = "{}/exports/adni_n4_96_codebatch_predict0_{}c512_20k_j1p5_aeenc_scanonly_s42_step{:05d}.npz"
WHERE = {"old": ("stage476", "aimpairs476F_"), "detail": ("stage418p", "aimlocal418_small256w0_"), "plain": ("stage333", "")}


def shared(O):
    import adni_anchors
    import read384
    import read420

    p = read384.people_of(O, "all")
    groups, gw = read420.P.groups_of()
    n = int(p.held.sum())
    return p.rows, p.held, p.y, p.folds, gw[:253, groups.index(read420.MAIN)], np.vstack([np.arange(n), adni_anchors.boot_indices(n, seed=p.seed)])


def lines(z, train, ask):
    """Both ways: covariance with its penalty (the one whose line guesses the people in ask best), and the covariance between the scans."""
    x = [c[train] - c[train].mean(0) for c in z]
    y = [c[ask] - c[ask].mean(0) for c in z]
    c, got = x[0].T @ x[1] / len(train), []
    for v, across in ((0, c), (1, c.T)):
        own, best = x[v].T @ x[v] / len(train), None
        for q in 10.0 ** np.linspace(-4, 2, 25):
            miss = ((y[1 - v] - y[v] @ solve(own + q * np.eye(len(own)), across, assume_a="pos")) ** 2).sum()
            if best is None or miss < best[0]:
                best = miss, own + q * np.eye(len(own))
        got.append(best[1])
    return got, c


def there_and_back(own, other, across, t):
    """The matrix that takes a code there and back t times: own^-1 K with K = across other^-1 across', so its powers come from K v = e own v."""
    k = across @ solve(other, across.T, assume_a="pos")
    e, v = eigh((k + k.T) / 2, own)
    return v * np.maximum(e, 0) ** t @ v.T @ own


def one(O, name, file, t, rows, held, y, folds, gw, draws):
    path = O / f"local/recount/{name}_{t}.npz"
    if path.exists():
        return
    os.sched_setaffinity(0, range(os.cpu_count()))
    with np.load(file) as d:
        code = np.concatenate([d[f"code_{s}"] for s in ("train", "val", "test")], axis=1)[:, rows].astype(np.float64)
    train, new, y = np.flatnonzero(~held), np.flatnonzero(held), (y - y.mean(0)) / y.std(0)
    z, guess, miss = [S.alike(c, train) for c in code], np.zeros(y.shape), np.zeros((2, 2, len(held)))
    for fit, out in folds:
        a, b, c = np.intersect1d(new, fit), np.intersect1d(new, out), z
        if t:
            (s0, s1), between = lines(z, train, a)
            c = [z[0] @ there_and_back(s0, s1, between, t), z[1] @ there_and_back(s1, s0, between.T, t)]
        q = [S.alike(x, a) for x in c]
        for v in range(2):
            g, _ = S.straight(q[1 - v], q[v], a, b, lambda s: s[0] ** 2 * 10.0 ** np.linspace(-7, 1, 25))
            miss[0, v, b], miss[1, v, b] = ((q[v][b] - g) ** 2).sum(1), (q[v][b] ** 2).sum(1)
        w = np.hstack([S.alike(x, fit) for x in c])
        guess[out] = S.reader(w, w[out], y, fit)
    at = miss[:, :, new]
    agree = np.array([np.mean([1 - at[0, v, d].sum() / at[1, v, d].sum() for v in range(2)]) for d in draws])
    read = S.explained(y[new], guess[new], draws) @ gw
    assert np.isfinite(agree).all() and np.isfinite(read).all()
    np.savez(path.with_name(f".{path.name}"), agree=agree, read=read)
    os.replace(path.with_name(f".{path.name}"), path)
    print("COUNTED", name, t, flush=True)


# ---- from the rules again
def reach(goal, points):
    """Each draw by itself: walk along the trips until the agreement is there, then the share of the last piece."""
    out = []
    for b, g in enumerate(goal):
        last = None
        for x in points:
            a, r = x["agree"][b], x["read"][b]
            if a >= g:
                out.append(r if last is None else last[1] + (r - last[1]) * (g - last[0]) / (a - last[0]))
                break
            last = a, r
        else:
            out.append(np.nan)
    return np.array(out)


def between(x):
    return float(x[0]), float(np.percentile(x[1:], 2.5)), float(np.percentile(x[1:], 97.5))


def more(v, lo, hi):
    if v >= .015 and lo > 0:
        return "READS MORE"
    return "NOT MORE" if v < .015 and hi < .03 else "CAN'T TELL"


def beside(v, lo, hi):
    if v >= .015 and lo > 0:
        return "BETTER"
    if v < -.005:
        return "WORSE" if hi < 0 else "CAN'T TELL"
    return "NO WORSE" if lo > -.015 else "CAN'T TELL"


def agrees(v, lo, hi):
    if lo > -.03:
        return "KEPT"
    return "LOWER" if v <= -.03 and hi < 0 else "CAN'T TELL"


def main(a):
    from joblib import Parallel, delayed

    import recount481 as me

    O, step = a.o, int(os.environ.get("S476_STEP", 20000))
    (O / "local/recount").mkdir(exist_ok=True)
    files = {k: a.adni / RUN.format(folder, tag, step) for k, (folder, tag) in WHERE.items()} | ({"new": a.new} if a.what == "net" else {})
    todo = [("plain", 0), *(("old", t) for t in T), *((("detail", t) for t in T) if a.what == "step" else [("new", 0)])]
    s = shared(O)
    Parallel(n_jobs=a.jobs)(delayed(me.one)(O, n, files[n], t, *s) for n, t in todo)
    x = {(n, t): dict(np.load(O / f"local/recount/{n}_{t}.npz")) for n, t in todo}
    said = json.loads((O / f"{a.what}.json").read_text())
    usual, far, lines_ = x["plain", 0], {}, []
    for (n, t), q in x.items():
        first = said["values"][f"{n}|{t}"]
        far[f"{n}|{t}"] = max(abs(float(q[k][0]) - first[k]) for k in ("agree", "read"))
    old = [x["old", t] for t in T]
    if a.what == "step":
        mine, ld = reach(usual["agree"], old), reach(usual["agree"], [x["detail", t] for t in T])
        d, theirs, words = {}, {}, {}
        for k, other, word in (("1a", usual["read"], more), ("1b", ld, beside)):
            if np.isnan(mine - other).any():
                words[k] = "OUT OF REACH"
            else:
                d[k], theirs[k] = between(mine - other), said[k]["read"]
                words[k] = word(*d[k])
    else:
        new = x["new", 0]
        d = {"2a": between(new["agree"] - usual["agree"]), "2b": between(new["read"] - usual["read"])}
        theirs, words = {"2a": said["2"]["agree"], "2b": said["2"]["read"]}, {"2a": agrees(*d["2a"]), "2b": more(*d["2b"])}
        gone = reach(new["agree"], old)
        if new["agree"][0] <= old[0]["agree"][0]:
            words["3"] = "NOT ALIGNED"
        elif np.isnan(gone[0]) or np.isnan(gone).mean() > .01:
            words["3"] = "OUT OF REACH"
        else:
            gap = new["read"] - gone
            gap[np.isnan(gap)] = np.nanmax(gap)
            d["3"], theirs["3"] = between(gap), said["3"]["read"]
            words["3"] = beside(*d["3"])
        good = words["3"] in ("BETTER", "NO WORSE")
        words["what follows"] = ("BUILD IT IN" if words["2a"] == "KEPT" and words["2b"] == "READS MORE" else "NOT ENOUGH BY ITSELF") if good else "KEEP THE STEP AFTER TRAINING" if words["3"] in ("WORSE", "NOT ALIGNED") else "NO CHOICE FROM ONE COPY"
    apart = max((max(abs(p - q) for p, q in zip(d[k], theirs[k])) for k in d), default=0.0)
    for k, v in d.items():
        lines_.append(f"{k}: {v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}] {words[k]}; the first program {theirs[k][0]:+.4f} [{theirs[k][1]:+.4f}, {theirs[k][2]:+.4f}] {said['words'][k]}")
    good = max(far.values()) <= .002 and apart <= .002 and words == said["words"]
    lines_ += [f"words: {words}", f"largest distance, one value {max(far.values()):.1e}, differences and intervals {apart:.1e}", "RECOUNT AGREES" if good else f"RECOUNT DIFFERS: {said['words']}, {far}"]
    (O / f"recount_{a.what}.txt").write_text("\n".join(lines_) + "\n")
    print("\n".join(lines_), flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("step", "net"))
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--new", type=Path)
    q.add_argument("--jobs", type=int, default=16)
    main(q.parse_args())
