"""Stage 492, part A counted again (RULES.md, gate 4). Written before any number of the stage existed, without score492.py's code or that of the programs it calls. The answers come from torch's own layer; joining, levels,
copies and words are written again from the rules; straight lines, trips and the paper's reader are those of stages 478's and 481's second programs (recount478.py, recount481.py, as they are).
Shared: who the people are, their measures and folds, the weights of the measures, the fixed turn's seed and the seeds of the draws.
  python recount492.py count | compare  O --adni A [--jobs J]"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

import recount478 as S
import recount481 as C

STEP, AFTER = int(os.environ.get("S476_STEP", 20000)), {42: 1, 1: 2, 2: 42}
NEW = "adni_n4_96_codebatch_predict0_aimalign481_c512_20k_j1p5_aeenc_scanonly_s{}"
REGIONS = {"P": "stage330/joined/F16_s{}.npz", "Q": "stage305/joined/R512_s{}.npz"}
PAIRS = {"NP": "NP", "NN": "NN", "NQ": "NQ", "PP": "PP"}
QUESTIONS = {"2a": ("NQ", "NN"), "2b": ("NP", "NN"), "2c": ("NP", "NQ"), "4": ("NP", "PP")}


def whole(file, people, more=None):
    """(2, people, 512) and the number of training people; more: other people's codes, put behind ADNI's (part B)."""
    with np.load(file) as d:
        if [str(q) for s in ("train", "val", "test") for q in d[f"ids_{s}"]] != people:
            raise SystemExit(f"{file}: other people")
        parts = [d[f"code_{s}"] for s in ("train", "val", "test")] + ([] if more is None else [more])
        return np.concatenate(parts, axis=1).astype(np.float64), len(d["ids_train"])


def answers(A, s, people, more=None):
    import torch

    code, n = whole(A / f"stage{481 if s == 42 else 487}/exports/{NEW.format(s)}_step{STEP:05d}.npz", people, more)
    small = torch.load(A / f"runs/{NEW.format(s)}/model_{STEP:05d}.pt", map_location="cpu", weights_only=True)["small"]
    layer = torch.nn.Linear(*small["say.1.weight"].shape[::-1]).double()
    layer.load_state_dict({"weight": small["say.1.weight"], "bias": small["say.1.bias"]})
    x = torch.as_tensor(code)
    with torch.no_grad():
        return layer((x - x[:, :n].mean(1, keepdim=True)) / (x[:, :n].std(1, keepdim=True) + 1e-6)).numpy(), n


def turned(x):
    """The study's fixed turn: the same random directions for both scan types, so that loud patterns stay loud when every number is brought to one spread."""
    return x @ np.linalg.qr(np.random.default_rng(398).standard_normal((x.shape[2],) * 2))[0]


def side_by_side(A, name, people, more=lambda k, s: None):
    """Both scan types' numbers of a join, or of the regions alone, for everybody."""
    pair, s = name[:2] if name[1].isalpha() else name[0], int(name.lstrip("NPQ"))
    made = []
    for i, k in enumerate(pair):
        t = AFTER[s] if i and pair[0] == k else s
        x, n = answers(A, t, people, more(k, t)) if k == "N" else whole(A / REGIONS[k].format(t), people, more(k, t))
        if len(pair) == 1:
            return x
        x = turned(x) if k == "N" else x   # the answers as stage 486 scored them
        x = x - x[:, :n].mean(1, keepdims=True)
        spread = x[:, :n].std(1, keepdims=True)
        x = x if k == "N" else x / spread
        made.append(x / np.sqrt((x[:, :n] ** 2).mean(1).sum(1))[:, None, None])
    return turned(np.concatenate(made, axis=2))


def one(O, A, name, trips, rows, held, y, folds, gw, draws, people):
    left = [t for t in trips if not (O / f"local/recount/{name}_{t}.npz").exists()]
    if not left:
        return
    os.sched_setaffinity(0, range(os.cpu_count()))
    code = side_by_side(A, name, people)[:, rows]
    train, new, y = np.flatnonzero(~held), np.flatnonzero(held), (y - y.mean(0)) / y.std(0)
    z = [S.alike(c, train) for c in code]
    line = [C.lines(z, train, np.intersect1d(new, fit)) for fit, _ in folds] if any(left) else None
    for t in left:
        guess, miss, cross = np.zeros(y.shape), np.zeros((2, 2, len(held))), np.zeros((2, *y.shape))
        for i, (fit, out) in enumerate(folds):
            a, b, c = np.intersect1d(new, fit), np.intersect1d(new, out), z
            if t:
                (s0, s1), between = line[i]
                c = [z[0] @ C.there_and_back(s0, s1, between, t), z[1] @ C.there_and_back(s1, s0, between.T, t)]
            q = [S.alike(x, a) for x in c]
            for v in range(2):
                g, _ = S.straight(q[1 - v], q[v], a, b, lambda s: s[0] ** 2 * 10.0 ** np.linspace(-7, 1, 25))
                miss[0, v, b], miss[1, v, b] = ((q[v][b] - g) ** 2).sum(1), (q[v][b] ** 2).sum(1)
            w = np.hstack([S.alike(x, fit) for x in c])
            guess[out] = S.reader(w, w[out], y, fit)
            for v in range(2):   # learned on one scan type, asked about the other
                cross[v][out] = S.reader(S.alike(c[v], fit), S.alike(c[1 - v], fit)[out], y, fit)
        at = miss[:, :, new]
        agree = np.array([np.mean([1 - at[0, v, d].sum() / at[1, v, d].sum() for v in range(2)]) for d in draws])
        read = S.explained(y[new], guess[new], draws) @ gw
        swap = sum(S.explained(y[new], x[new], draws) @ gw for x in cross) / 2
        if not (np.isfinite(agree).all() and np.isfinite(read).all() and np.isfinite(swap).all()):
            raise SystemExit(f"{name}, {t}: not finite")
        path = O / f"local/recount/{name}_{t}.npz"
        np.savez(path.with_name(f".{path.name}"), agree=agree, read=read, swap=swap)
        os.replace(path.with_name(f".{path.name}"), path)
    print("COUNTED", name, len(left), flush=True)


def todo():
    return [(f"{k}{s}", C.T) for k in PAIRS for s in AFTER] + [(f"{k}{s}", (0,)) for k in REGIONS for s in AFTER]


def count(a):
    from joblib import Parallel, delayed

    import recount492 as me

    (a.o / "local/recount").mkdir(parents=True, exist_ok=True)
    people = np.load(a.adni / "stage384/ids.npy").astype(str).tolist()
    shared = C.shared(a.o)
    Parallel(n_jobs=a.jobs, batch_size=1)(delayed(me.one)(a.o, a.adni, *q, *shared, people) for q in todo())
    print("RECOUNTED", len(todo()), flush=True)


# ---- from the rules again
def three(x):
    """x: three lists of 1 + 1,000 numbers. Draw b takes three copies with replacement."""
    rows = np.random.default_rng([406, 3]).integers(0, 3, (len(x[0]) - 1, 3))
    again = [sum(x[c][b + 1] for c in r) / 3 for b, r in enumerate(rows)]
    return sum(q[0] for q in x) / 3, float(np.percentile(again, 2.5)), float(np.percentile(again, 97.5)), [float(q[0]) for q in x]


def same_agreement(p, q, what="read"):
    """p, q: one copy's points of two codes. In each draw the lower of the two walks up to the other's own agreement. The first's reading minus the second's; None: one doesn't get there."""
    goal = [max(i, j) for i, j in zip(p[0]["agree"], q[0]["agree"])]
    got = [C.reach(goal, [{"agree": i["agree"], "read": i[what]} for i in x]) for x in (p, q)]
    lost = [np.isnan(r) for r in got]
    if any(m[0] or m.sum() > .01 * len(m) for m in lost):
        return None
    d = got[0] - got[1]
    top, low = np.nanmax(d), np.nanmin(d)
    d[lost[1]], d[lost[0]] = top, low
    return d


def says(d):
    if d is None:
        return "OUT OF REACH"
    v, lo, hi, each = d
    if v >= .015 and lo > 0 and all(c > 0 for c in each):
        return "ADDS"
    return "NOTHING TO ADD" if v < .015 and hi < .015 else "CAN'T TELL"


def holds(d):
    """Question 5, part B: stage 479's words."""
    v, lo, hi, each = d
    if lo > 0 and all(c > 0 for c in each):
        return "HOLDS" if v >= .015 else "HOLDS, BUT SMALL"
    return "DOES NOT HOLD" if hi < .015 else "CAN'T TELL"


def said_of(d, other):
    """The words of RULES.md. d: {question: (mean, low, high, each copy) or None}; other: the same for the reader of the other scan type, questions 2 and 4 only."""
    w = {q: says(d[q]) for q in d}
    for q, x in other.items():
        if x is None:
            continue
        if x[0] >= .0075 and x[1] > 0 and all(c > 0 for c in x[3]):   # seen by the other scan type's reader: half the line is enough
            continue
        if x[0] < .0075 and x[2] < .015:
            w[q] = "NOTHING TO ADD"
        elif w[q] == "ADDS":
            w[q] = "CAN'T TELL"
    if w["2b"] == "ADDS":
        last = "PARCELS ADD SHARED DETAIL, TRAIN ONE NETWORK WITH IT"
        from_ = "THE REGIONS ADD AT 2 MM TOO" if w["2a"] == "ADDS" else "NOT SEEN AT 2 MM: IT CAN BE THE FINER SCANS" if w["2a"] == "NOTHING TO ADD" and w["2c"] == "ADDS" else "REGIONS OR FINER SCANS: CAN'T TELL"
    else:
        last, from_ = "CAN'T TELL", "-"
        if w["2b"] == "NOTHING TO ADD" and w["2a"] != "ADDS":
            if w["3"] == "ADDS":
                last = "PARCELS ADD, BUT NOT WHERE THE SCANS AGREE"
            if w["3"] == "NOTHING TO ADD":
                last = "NOTHING TO ADD"
    return w | {"what follows": last, "where it comes from": from_}


def compare(a):
    O = a.o
    first = json.loads((O / "answer.json").read_text())
    x = {n: [dict(np.load(O / f"local/recount/{n}_{t}.npz")) for t in trips] for n, trips in todo()}
    far = {f"{n}|{t}": max(abs(float(q[k][0]) - first["values"][f"{n}|{t}"][r]) for k, r in (("agree", "agree"), ("read", "read"), ("swap", "swap|read"))) for n, trips in todo() for t, q in zip(trips, x[n])}
    d, theirs, other = {}, {}, {}
    for q, (i, j) in QUESTIONS.items():
        for what, here, key in (("read", d, "read"), ("swap", other, "swap|read")):
            gaps = [same_agreement(x[f"{i}{s}"], x[f"{j}{s}"], what) for s in AFTER]
            here[q], theirs[q, what] = None if any(g is None for g in gaps) else three(gaps), (first["same agreement"][q] or {}).get(key)
    for q, k in (("3", "2b"), ("3, 2 mm regions", "2a")):
        i, j = QUESTIONS[k]
        d[q], theirs[q, "read"] = three([x[f"{i}{s}"][0]["read"] - x[f"{j}{s}"][0]["read"] for s in AFTER]), first["as they are"][k]["read"]
    w, apart = said_of(d, other), 0.0
    for q, what in theirs:
        mine, hers = (d if what == "read" else other)[q], theirs[q, what]
        if (mine is None) != (hers is None):
            apart = np.inf
        elif mine:
            apart = max(apart, *(abs(i - j) for i, j in zip((*mine[:3], *mine[3]), (*hers[:3], *hers[3]))))
    good = max(far.values()) <= .002 and apart <= .002 and w == first["words"]
    show = lambda v: "out of reach" if v is None else f"{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]"
    lines = [f"{q}: {show(v)}" + (f", the other scan type's reader {show(other[q])}" if q in other else "") + f" {w[q]}; the first program {first['words'][q]}" for q, v in d.items()]
    lines += [f"{w['what follows']}; {w['where it comes from']}", f"largest distance, one value {max(far.values()):.1e}, differences and intervals {apart:.1e}", "RECOUNT AGREES" if good else f"RECOUNT DIFFERS: {first['words']}, {far}"]
    (O / "recount.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("count", "compare"))
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--jobs", type=int, default=4)
    a = q.parse_args()
    {"count": count, "compare": compare}[a.what](a)
