"""bends/RULES.md, parts C1 and C2, scans as they are and moved.   python cond_bends.py OUT A      Group numbers only. Opens no code of any network."""
import json
import sys
from pathlib import Path

import bend418 as B
import numpy as np

DRAWS, MOVE, K1 = 4, (1.5, 3.0), 300


def directions(a, b, n, m, k, ridge=.1):
    """a, b: patterns' scores, n fitting rows first, then draws of m new people. -> everybody's scores on the canonical directions of each scan, and the agreement (draw average) of each pair in the new people."""
    a, b = ((x[:, :k] - x[:n, :k].mean(0)) / x[:n, :k].std(0) for x in (a, b))
    root = []
    for x in (a, b):
        lam, u = np.linalg.eigh(x[:n].T @ x[:n] / n + ridge * np.eye(k))
        root.append((u / np.sqrt(lam)) @ u.T)
    u, _, vt = np.linalg.svd(root[0] @ (a[:n].T @ b[:n] / n) @ root[1])
    p, q = a @ root[0] @ u, b @ root[1] @ vt.T
    return p, q, agree(p[n:], q[n:], m)


def agree(p, q, m):
    return np.mean([[np.corrcoef(p[i:i + m, j], q[i:i + m, j])[0, 1] for j in range(p.shape[1])] for i in range(0, len(p), m)], 0)


def cut(r, total=10):
    r = np.sort(r)[::-1]
    if r.sum() < total:
        return None
    s = np.cumsum(r)
    c = (s - total) / np.arange(1, len(r) + 1)
    on = np.flatnonzero(c < r)[-1]
    return float(c[on])


def told(word, x, n, m):
    lines, top, js = [], None, {}
    for k in (K1, 100, 512):
        p, q, r = directions(*x, n, m, k)
        s = np.sort(r)[::-1]
        lines.append(f"C1 {word}, {k} patterns a scan{'' if k == K1 else ' (described)'}: ten highest " + " ".join(f"{e:.3f}" for e in s[:10]) + "; " + ", ".join(f"above {c}: {(r > c).sum()}" for c in (.95, .9, .8, .7, .5, .3)) + f"; square of the highest {s[0]**2:.3f}")
        if k != K1:
            continue
        top, ten = s[0], np.argsort(-r)[:10]
        pa, qa = (B.targets(w[:n, ten], w[n:, ten])[3] for w in (p, q))
        bend, (i, j) = agree(pa, qa, m), np.triu_indices(10)
        rule = r[ten][i] * r[ten][j]
        lines.append(f"   ten directions with the highest agreement: squares " + " ".join(f"{e:.3f}" for e in bend[i == j]) + f"; products of two: quartiles " + " ".join(f"{e:.3f}" for e in np.percentile(bend[i != j], [25, 50, 75])) + f", highest {bend[i != j].max():.3f}; the rule (product of the two agreements) gives squares " + " ".join(f"{e:.3f}" for e in rule[i == j]) + f"; measured minus rule, mean over 55: {np.mean(bend - rule):+.3f}, farthest {np.abs(bend - rule).max():.3f}")
        good = np.sort(np.maximum(r, 0))[::-1]
        a, b = np.triu_indices(len(good))
        lines.append("   cut-off c with sum of max(agreement - c, 0) = 10: " + "; ".join(f"{w} {'none, the sum is below 10' if cut(v) is None else f'{cut(v):.3f}'} ({(v > (cut(v) or 0)).sum()} above it)" for w, v in (("directions alone", good), ("with squares and products by the rule", np.r_[good, good[a] * good[b]]))) + f"; sum of all positive agreements {good.sum():.1f}")
        js[word] = {"agreements": [round(float(e), 4) for e in s], "bends": bend.tolist(), "rule": rule.tolist()}
    return lines, top, js


def main(out, A):
    import look418 as K
    import read384 as Q
    import read420 as R
    import real_k418 as W
    import torch
    import warm

    A, out = Path(A), Path(out)
    K.N_FIT = 1121
    p = Q.people_of(A / "stage418u", "all")
    y = R.scaled(p)[:, :253]
    with np.load(A / "stage418k/local/own.npz") as d:
        own = d["own"][:, :253].astype(float)
    assert own.shape == y.shape and np.isfinite(own).all() and p.held.sum() == 272
    m = np.c_[y, (own - own.mean(0)) / own.std(0)]
    x, said = {"as they are": [], "moved": []}, [[], []]
    for v, view in enumerate(("t1", "flair")):
        scans = np.concatenate([np.load(A / f"bank_n4_96/{s}_{view}.npy", mmap_mode="r") for s in ("train", "val", "test")]).astype(np.float32)
        assert len(scans) == 1552
        on = (scans.max(0) != scans.min(0)).ravel()      # voxels that any person fills; the moved scans stay close to them
        near = torch.nn.functional.max_pool3d(torch.from_numpy(on.reshape(scans.shape[1:]).astype(np.float32))[None, None], 7, 1, 3)[0, 0].numpy().ravel() > 0
        at = np.flatnonzero(near)
        flats = [scans.reshape(1552, -1)[:, at]]
        for d in range(DRAWS):
            rng, now = np.random.default_rng([418, 88, d + 1, v]), np.empty((1552, len(at)), np.float32)
            for i in range(0, 1552, 32):
                now[i:i + 32] = warm.jitter(torch.from_numpy(scans[i:i + 32])[:, None], *MOVE, rng).numpy().reshape(-1, scans[0].size)[:, at]
            flats.append(now)
            if d < 2:
                (_, f), = K.flat([now])
                said[v].append(R.predicted(p, *W.natural([K.equal(f)[p.rows]], p.folds), m)[p.held])
                del f
            print(view, "draw", d, flush=True)
        del scans
        for word, some in (("as they are", flats[:1]), ("moved", flats[1:])):
            fit = torch.from_numpy(np.concatenate([f[:1121] for f in some]))
            new = torch.from_numpy(np.concatenate([f[1121:] for f in some]))
            mean = fit.mean(0)
            n, g, c = len(fit), torch.zeros(len(fit), len(fit), dtype=torch.float64), torch.zeros(len(new), len(fit), dtype=torch.float64)
            for i in range(0, len(at), 32768):
                a, b = fit[:, i:i + 32768] - mean[i:i + 32768], new[:, i:i + 32768] - mean[i:i + 32768]
                g += (a @ a.T).double()
                c += (b @ a.T).double()
            lam, u = np.linalg.eigh(g.numpy())
            lam, u = lam[::-1][:512], u[:, ::-1][:, :512]
            x[word].append(np.concatenate([u * np.sqrt(lam), c.numpy() @ (u / np.sqrt(lam))]))
            del fit, new
        del flats
    lines, js, top = ["C1: 1,121 people fit, 431 that no network saw; C2: 272 new people with measures"], {}, {}
    for word, n in (("as they are", 1121), ("moved", 1121 * DRAWS)):
        q, top[word], j = told(word, x[word], n, 431)
        lines, js = lines + q, js | j
    with np.load(A / "stage418k/local/gram_scaneqN.npz") as d:
        lying = [[R.predicted(p, d[f"all_{i}"], d[f"all_{i}_columns"], m)[p.held]] for i in range(2)]
    for word, both in (("as they are", lying), ("moved", said)):
        r = np.mean([[np.corrcoef(a[:, j], b[:, j])[0, 1] for j in range(506)] for a, b in zip(*both)], 0)
        good = [np.mean([B.r2(m[p.held], a) for a in s], 0) for s in both]
        for name, some in (("own parts", slice(253, None)), ("whole measures", slice(253))):
            q = r[some]
            k = int((q > top[word]**2).sum())
            lines.append(f"C2 {word}, {name}: agreement quartiles " + " ".join(f"{e:.3f}" for e in np.percentile(q, [25, 50, 75])) + f", highest {q.max():.3f}; above {top[word]**2:.3f}: {k} of 253; middle R2 T1 {np.median(good[0][some]):.3f} FLAIR {np.median(good[1][some]):.3f}" + (f": PREDICTION {'HOLDS' if k <= 5 else 'FAILS'}" if name == "own parts" and word == "as they are" else ""))
    (out / "cond.json").write_text(json.dumps(js))
    (out / "cond.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nCOND DONE", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
