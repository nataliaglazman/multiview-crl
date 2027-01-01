"""Stage 500 counted again (RULES.md, gate 5). Written before any number of the stage existed. The lists are built again from the regions' numbers by this file alone (singular values in place of lists500.py's
eigenvectors); agreement, step and both readers are those of stage 492's second program (recount492.py, as it is, but for the kernels' width: 512 numbers a scan type for every list, as the rules say); the words are written again from the rules.
  python recount500.py lists | count | compare  O --adni A [--jobs J]"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

import recount481 as C
import recount492 as Z

LISTS, TRAIN = ("E", "R", "ER", "EE"), int(os.environ.get("S409_TRAIN", 1121))
QUESTIONS = {"1": ("ER", "E"), "2": ("ER", "EE"), "3": ("R", "E")}
READER = Z.S.reader   # takes its kernels' width from the number of columns


def back(path):
    """A saved list without the study's fixed turn."""
    with np.load(path) as d:
        x = np.stack([d["t1"], d["flair"]]).astype(np.float64)
    return x @ np.linalg.qr(np.random.default_rng(398).standard_normal((x.shape[2],) * 2))[0].T


def strongest(x, most=int(os.environ.get("S500_MOST", 512))):
    """x (2, people, numbers): the mixtures along which the training people of both scan types differ most, each with its largest weight positive."""
    if x.shape[2] <= most:
        return x
    rows = np.vstack([q[:TRAIN] - q[:TRAIN].mean(0) for q in x])
    from scipy.linalg import svd

    _, size, along = svd(rows, full_matrices=False, lapack_driver="gesvd" if rows.size < 4e5 else "gesdd")
    along = along[: min(most, int((size > 1e-5 * size[0]).sum()))]
    top = np.take_along_axis(along, np.abs(along).argmax(1)[:, None], 1)
    return x @ np.where(top < 0, -along, along).T


def in_order(x):
    """From the loudest number to the quietest. A region's loudness comes in steps: equally loud numbers keep their region's order."""
    return x[:, :, np.argsort(-np.round(x[0, :TRAIN].std(0), 9), kind="stable")]


def quieter(x, t):
    """x: numbers from the best shared to the least, each as loud as it is shared. Loudness r becomes r^(1+2t); the ones that hold 99% of it stay; mean square 1."""
    r = x[0, :TRAIN].std(0)
    new = (r / r.max()) ** (1 + 2 * t)
    keep = min(1 + int((np.cumsum(new**2) < .99 * (new**2).sum()).sum()), len(r))
    return x[:, :, :keep] * (new[:keep] / r[:keep] / np.sqrt(np.mean(new[:keep] ** 2)))


def even(x):
    x = x - x[:, :TRAIN].mean(1, keepdims=True)
    return x / np.sqrt((x[:, :TRAIN] ** 2).mean(1).sum(1))[:, None, None]


def lists(a):
    O, A = a.o, a.adni
    made = json.loads((O / "made_lists.json").read_text())
    files = [np.load(O / f"local/regions/GEO16_{g}.npz") for g in range(16)]
    whole = np.stack([np.hstack([f[v] for f in files]) for v in ("t1", "flair")])
    whole = in_order(whole)
    now = {"E": back(A / "stage481/local/set_asked.npz"), "R": strongest(quieter(whole, made["R"]["t"]))}
    other = quieter(back(A / "stage476/local/set_F2.npz"), made["the same from other filters"]["t"])
    now |= {"ER": strongest(np.concatenate([even(now["E"]), even(now["R"])], 2)), "EE": strongest(np.concatenate([even(now["E"]), even(other)], 2))}
    (O / "local/recount").mkdir(exist_ok=True)
    far = {}
    for n, x in now.items():
        with np.load(O / f"local/set_{n}.npz") as d:
            first = np.stack([d["t1"], d["flair"]])
        few = np.linspace(0, x.shape[1] - 1, 60).astype(int)
        two = [q - q[:, :TRAIN].mean(1, keepdims=True) for q in (x, first)]   # products between people do not depend on the turn of the mixtures
        p, q = (np.einsum("vik,wjk->vwij", z[:, few], z[:, few]) for z in two)
        far[n] = float(np.abs(p - q).max() / np.abs(q).max())
        np.save(O / f"local/recount/code_{n}.npy", Z.turned(x))
    good = max(far.values()) < 1e-6
    (O / "recount_lists.json").write_text(json.dumps(far | {"good": good}, indent=1))
    print("LISTS AGREE" if good else "LISTS DIFFER", far, flush=True)
    if not good:
        raise SystemExit(1)


def one(O, name, t, shared):
    code = np.load(O / f"local/recount/code_{name}.npy")
    Z.side_by_side = lambda *_: code
    more = lambda x: np.hstack([x, np.zeros((len(x), (512 - code.shape[2]) * (x.shape[1] // code.shape[2])))])   # empty columns up to 512 a scan type
    Z.S.reader = lambda x, ask, y, fit: READER(more(x), more(ask), y, fit)
    Z.one(O, None, name, (t,), *shared, None)


def count(a):
    from joblib import Parallel, delayed

    import recount500 as me

    shared = C.shared(a.o)
    todo = [(n, t) for t in C.T[::-1] for n in LISTS]
    Parallel(n_jobs=a.jobs, batch_size=1)(delayed(me.one)(a.o, *q, shared) for q in todo)
    print("RECOUNTED", len(todo), flush=True)


def ends(x):
    return float(x[0]), float(np.percentile(x[1:], 2.5)), float(np.percentile(x[1:], 97.5))


def said_of(d):
    """The words of RULES.md. d: {(question, half): (value, low, high) or None}"""
    w = {}
    for q in "13":
        v = d[q, "read"]
        w[f"{q} (i)"] = "CAN'T TELL" if v is None else "MORE" if v[0] >= .015 and v[1] > 0 else "NOT MORE" if v[0] < .015 and v[2] < .03 else "CAN'T TELL"
        v = d[q, "swap"]
        w[f"{q} (ii)"] = "CAN'T TELL" if v is None else "SEEN" if v[0] >= .0075 and v[1] > 0 else "NOT SEEN" if v[0] < .0075 and v[2] < .015 else "CAN'T TELL"
    v = d["2", "read"]
    w["2"] = "THE REGIONS" if v and v[0] >= .005 and v[1] > 0 else "NOT SHOWN"
    end = "CAN'T TELL"
    if w["1 (i)"] == "NOT MORE":
        end = "TOO LITTLE"
    elif w["1 (i)"] == "MORE" and w["1 (ii)"] == "SEEN":
        end = {"THE REGIONS": "WORTH ONE TRAINING", "NOT SHOWN": "MORE FILTERS, NOT REGIONS"}[w["2"]]
    return w | {"what follows": end}


def compare(a):
    O = a.o
    first = json.loads((O / "answer.json").read_text())
    x = {n: [dict(np.load(O / f"local/recount/{n}_{t}.npz")) for t in C.T] for n in LISTS}
    theirs = {"agree": "agree", "read": "read", "swap": "swap|read"}
    far = max(abs(float(q[k][0]) - first["values"][f"{n}|{t}"][m]) for n, z in x.items() for t, q in zip(C.T, z) for k, m in theirs.items())
    d, gap = {}, 0.0
    for q, (i, j) in QUESTIONS.items():
        for k in ("read", "swap"):
            r = Z.same_agreement(x[i], x[j], k)
            d[q, k], other = None if r is None else ends(r), first["at the same agreement"][q][theirs[k]]
            gap = max(gap, np.inf if (d[q, k] is None) != (other is None) else 0 if other is None else max(abs(m - n) for m, n in zip(d[q, k], other)))
    w = said_of(d)
    good = far <= .002 and gap <= .002 and w == first["words"] and json.loads((O / "recount_lists.json").read_text())["good"]
    lines = [f"{q}, {'usual reader' if k == 'read' else 'the other scan type’s reader'}: " + ("out of reach" if v is None else f"{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]") for (q, k), v in d.items()]
    lines += [f"words: {w}", f"largest distance, one value {far:.1e}, differences and intervals {gap:.1e}", "RECOUNT AGREES" if good else f"RECOUNT DIFFERS: {first['words']}"]
    (O / "recount.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("lists", "count", "compare"))
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--jobs", type=int, default=4)
    a = q.parse_args()
    {"lists": lists, "count": count, "compare": compare}[a.what](a)
