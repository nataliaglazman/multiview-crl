"""Stage 476, looked at AFTER the check, described only (lab PC, no training): is what the pairs choose more than "more numbers" and more than the brain's edge?
The paper's 982 people; everything is fitted on the 710 training people among them (the check had 1,121). Prints group numbers only.   python look476.py"""
import sys

sys.argv = ["look"]
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

import align474 as M
import all371 as X
import bias304 as B
import check476 as W
import fly418 as Y
import look471 as L7
import pairs476 as P
import random418 as R
import read420 as A
import shared418 as S

p, (_, at) = L7.people(), L7.rows_of()
train, new = np.flatnonzero(~p.held), np.flatnonzero(p.held)
order, n = np.r_[train, new], len(train)
back = np.argsort(order)   # from "training people first" to the reader's order
w, m, main = B.weights(len(new), p.seed), A.scaled(p), X.weights(X.COUNTS)
faint = np.isin(X.NAMES, W.json.loads((W.HERE / "groups419.json").read_text())["groups"]["faint"])
torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False


def maps(view, kind, deep):
    """The kind's numbers of everybody, at equal spread and cut. deep: only voxels at least so many voxels inside the brain count, so that no filter sees its edge."""
    bank = np.load(L7.L / f"scan_{view}.npy", mmap_mode="r")
    some = np.asarray(bank[at[order[:n]]], np.float32)
    mask = (some != 0).mean(0) >= .5
    size = mask.shape
    fixed = dict(kind="random", shape=np.array(size), brain=np.flatnonzero(mask.ravel()), filters=R.filters(1), **{k: np.zeros(1) for k in ("average", "middle", "matrix")}, spread=np.ones(1))
    net = P.Random(fixed) if kind == "random" else Y.Fly(dict(kind="local", shape=np.array(size), brain=fixed["brain"], **{k: np.zeros(1) for k in ("matrix", "middle", "mean", "sd", "average", "spread")}))
    if deep:   # what lies nearer to the edge is seen by the filters but not averaged
        inner = distance_transform_edt(mask) >= deep
        cut = torch.as_tensor(inner[net.box], dtype=torch.float32)[None]
        net.keep = torch.as_tensor(inner[net.box][::2, ::2, ::2].ravel())
        near = cut
        for axis in range(3):
            near = Y.along(near, getattr(net, f"near{axis}"), axis)
        net.norm, whole = near.flatten()[net.keep], net.inside
        nearby = (lambda y: net.through(y * net.cut, "near").flatten(1)[:, net.keep] / net.norm) if kind == "random" else None
        net.register_buffer("cut", cut, persistent=False)
        if kind == "random":
            net.nearby = nearby
        else:
            inside = net.nearby
            net.nearby = lambda y: inside(y * net.cut)
    net, out = net.cuda(), []
    with torch.no_grad():
        for i in range(0, len(order), 32):
            x = torch.from_numpy(np.asarray(bank[at[order[i:i + 32]]], np.float32)).cuda()
            out.append((net.numbers(x[:, None]) if kind == "random" else net.maps(x)).cpu())
    x = torch.cat(out).numpy()
    del net
    mean, sd = x[:n].mean(0, dtype=np.float64), x[:n].std(0, dtype=np.float64)
    each = len(sd) // (13 if kind == "random" else 7)
    sd = np.concatenate([np.maximum(q, np.percentile(q, 5)) for q in sd.reshape(-1, each)])
    return np.clip((x - mean) / sd, -5, 5).astype(np.float32)


def score(name, both):
    both = [x[back] for x in W.L.turned(both)]
    c, _ = W.shared(both, p, w)
    k = sum(np.stack([M.gram(x, fit) for fit, _ in p.folds]) for x in both)
    r = 1 - M.reading(p, w, m, k, 2 * both[0].shape[1])
    q = np.percentile(r[1:] @ main, (2.5, 97.5))
    print(f"{name:58s} {both[0].shape[1]:4d} numbers | shared {c[0]:6.1f} | read {r[0] @ main:.3f} [{q[0]:.3f}, {q[1]:.3f}]", flush=True)
    return c, r @ main


def loud(both):
    x, told = [b["z"][:, :256] / b["z"][:n, :256].std(0) for b in both], []
    for v in range(2):
        q, b, *_ = S.line(x[v][:n], x[1 - v][:n])
        y = x[v] @ q + b
        told.append(y / np.sqrt(y[:n].var(0).mean()))
    return told


got = {}
for deep in (0, 5):
    where = "" if not deep else f", {2 * deep} mm and more inside"
    for kind, word in (("local", "edges and blobs"), ("random", "random filters")):
        both = [P.places(maps(v, kind, deep), n) for v in ("t1", "flair")]
        got[kind, deep, "loud"] = score(f"{word}, the 256 loudest{where}", loud(both))
        told, _ = P.ask(both, n, P.choose(both, n))
        for k in (256, 512):
            got[kind, deep, k] = score(f"{word}, the pairs choose{where}", [x[:, :k] for x in told])
f3 = lambda d: f"{d[0]:+.3f} [{np.percentile(d[1:], 2.5):+.3f}, {np.percentile(d[1:], 97.5):+.3f}]"
for deep in (0, 5):
    old = got["local", deep, "loud"]
    for k in (256, 512):
        c, r = got["random", deep, k]
        print(f"{'whole brain' if not deep else 'away from the edge'}: random filters, {k} the pairs chose, minus edges and blobs, 256 loudest: shared x{c[0] / old[0][0]:.2f}, read {f3(r - old[1])}")
