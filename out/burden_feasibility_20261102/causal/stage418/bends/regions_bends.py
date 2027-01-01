"""bends/RULES.md, part P, a second look after part N failed.   python regions_bends.py OUT A JOBS MAPS      Group numbers only; scans and saved codes.
Settled here before anything was read: 'the 300 whole-brain directions' are both sides of part F's directions, T1 and FLAIR, for the same draw of moved scans (600 columns); the line is fitted on the four moved draws of
the 1,121 training people and used as it is for the other people and for the scans as they are. The whole-brain networks at 1 mm that p2 pairs with the region networks are those of the same seeds, 42, 1 and 2."""
import json
import sys
from pathlib import Path

import bend418 as B
import cond_bends as C
import numpy as np

SEEDS, BINS = (42, 1, 2), ((.6, 2), (.4, .6), (.2, .4), (-2, .2))


def patterns(A, grid):
    """{name: [T1, FLAIR]}: scores on the 300 loudest patterns of the moved training scans, whole brain and each region: rows are the training people's draws, the new people's draws, then everybody's scan as it is."""
    import torch
    import warm

    out = {g: [] for g in ("whole", *range(16))}
    for v, view in enumerate(("t1", "flair")):
        scans = np.concatenate([np.load(A / f"bank_n4_96/{s}_{view}.npy", mmap_mode="r") for s in ("train", "val", "test")]).astype(np.float32)
        on = (scans.max(0) != scans.min(0)).ravel()
        near = torch.nn.functional.max_pool3d(torch.from_numpy(on.reshape(scans.shape[1:]).astype(np.float32))[None, None], 7, 1, 3)[0, 0].numpy().ravel() > 0
        at, flats = np.flatnonzero(near), []
        for d in range(C.DRAWS):            # part F's moves, the same draws
            rng, now = np.random.default_rng([418, 88, d + 1, v]), np.empty((1552, len(at)), np.float32)
            for i in range(0, 1552, 32):
                now[i:i + 32] = warm.jitter(torch.from_numpy(scans[i:i + 32])[:, None], *C.MOVE, rng).numpy().reshape(-1, scans[0].size)[:, at]
            flats.append(now)
        still = torch.from_numpy(scans.reshape(1552, -1)[:, at])
        del scans
        fit, new = torch.from_numpy(np.concatenate([f[:1121] for f in flats])), torch.from_numpy(np.concatenate([f[1121:] for f in flats]))
        del flats
        mean = fit.mean(0)
        for name in out:
            col = torch.arange(len(at)) if name == "whole" else torch.from_numpy(np.flatnonzero(grid[at] == name))
            g, c, s = (torch.zeros(k, len(fit), dtype=torch.float64) for k in (len(fit), len(new), 1552))
            for i in range(0, len(col), 32768):
                w = col[i:i + 32768]
                a = fit[:, w] - mean[w]
                g += (a @ a.T).double()
                c += ((new[:, w] - mean[w]) @ a.T).double()
                s += ((still[:, w] - mean[w]) @ a.T).double()
            lam, u = np.linalg.eigh(g.numpy())
            lam, u = lam[::-1][:C.K1], u[:, ::-1][:, :C.K1]
            if lam[-1] <= 1e-9 * lam[0]:
                raise SystemExit("A CHECK FAILS: fewer patterns than 300")
            out[name].append(np.concatenate([u * np.sqrt(lam), *(x.numpy() @ (u / np.sqrt(lam)) for x in (c, s))]))
        print(view, "read", flush=True)
        del fit, new, still
    return out


def shared(pair, n, m):
    """Part F's directions of a pair: agreement on the new people's moved scans, and everybody's two sides on the scans as they are (rows from m on)."""
    p, q, r = C.directions(*(x[:m] for x in pair), n, 431, C.K1)
    sides = []
    for x, d in zip(pair, (p, q)):
        z = (x - x[:n].mean(0)) / x[:n].std(0)
        w = np.linalg.lstsq(z[:n], d[:n], rcond=None)[0]
        if np.abs(z[n:m] @ w - d[n:]).max() > 1e-5 * np.abs(d).max():
            raise SystemExit("A CHECK FAILS: the directions' map")
        sides.append(z @ w)
    return r, sides


def one(x, y):
    import thrown3_bends as T
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        return np.mean([B.r2(y, q) for q in T.halves(x, y)], 0)


def main(out, A, jobs, maps):
    import adni_bends as P
    import back_things as N
    import read384 as Q
    from joblib import Parallel, delayed

    A, out = Path(A), Path(out)
    ids = tuple(np.load(A / "stage384/ids.npy").astype(str)[a:b] for a, b in ((0, 1121), (1121, 1396), (1396, 1552)))
    code = {}
    for s in SEEDS:
        for name in ("usual contrastive", "contrastive + task"):
            stage, tag, loss, step = P.KIND[name]
            code[name, s] = Q.code_file(A / stage / "exports" / (P.HEAD.format(tag, loss, s) + f"_step{step:05d}.npz"), ids)[0]
        code["small matches", s] = Q.code_file(A / N.SMALL.format(s), ids)[0]
        code["small matches within one scan", s] = Q.code_file(A / N.OWN.format(s), ids)[0]
        code["16 region networks, 1 mm", s] = np.concatenate([Q.code_file(A / N.REGION.format(g, s), ids)[0] for g in range(16)], 2)
    if not np.array_equal(np.load(A / "stage406/ids.npy").astype(str), np.concatenate(ids)):
        raise SystemExit("A CHECK FAILS: people of the 1 mm codes")
    for s in (*SEEDS, 3, 4, 5):
        with np.load(A / f"stage406/c{s}.npz") as d:
            code["1 mm contrastive", s] = d["code"]
    wide = {k: np.concatenate(list(x), 1)[1121:].astype(np.float64) for k, x in code.items()}
    if any(x.shape != (431, 1024) or not np.isfinite(x).all() for x in wide.values()):
        raise SystemExit("A CHECK FAILS: codes")
    wide["shuffled", 0] = wide["small matches", 42][np.random.default_rng(0).permutation(431)]
    grid = np.load(maps)["GEO16"].ravel()
    if sorted(np.unique(grid)) != list(range(-1, 16)):
        raise SystemExit("A CHECK FAILS: regions")
    scores, n, m = patterns(A, grid), 1121 * C.DRAWS, 1552 * C.DRAWS
    old = np.genfromtxt(out / "loud.csv", delimiter=",", names=True)
    r, sides = shared(scores["whole"], n, m)
    if np.abs(np.sort(r)[::-1] - old["whole_brain"]).max() > 1e-4:
        raise SystemExit("A CHECK FAILS: other whole-brain directions than in part M")
    whole = np.concatenate(sides, 1)
    one_ = lambda x: np.c_[np.ones(len(x)), x]
    agree, value, place, gone = [], [], [], []
    for g in range(16):
        if np.abs(np.sort(shared(scores[g], n, m)[0])[::-1] - old[f"region_{g}"]).max() > 1e-4:
            raise SystemExit(f"A CHECK FAILS: other directions than in part M, region {g}")
        left = []
        for x in scores[g]:
            w = np.linalg.lstsq(one_(whole[:n]), x[:n], rcond=None)[0]
            y = x - one_(whole) @ w
            gone.append(1 - (y[n:m] ** 2).sum() / ((x[n:m] - x[:n].mean(0)) ** 2).sum())
            left.append(y)
        q, two = shared(left, n, m)
        two = [z[m:] for z in two]
        v = np.mean([(z - z[:1121].mean(0)) / z[:1121].std(0) for z in two], 0)
        agree.append(q), value.append((v / v[:1121].std(0))[1121:]), place.append(np.full(len(q), g))
    agree, value, place = np.concatenate(agree), np.concatenate(value, 1), np.concatenate(place)
    keep = [np.flatnonzero((agree >= low) & (agree < high)) for low, high in BINS]
    few = np.random.default_rng([418, 16]).choice(keep[3], min(600, len(keep[3])), False)      # the group below .2 is only described
    use = np.concatenate([*keep[:3], few])
    got = dict(zip(wide, Parallel(n_jobs=jobs)(delayed(one)(x, value[:, use]) for x in wide.values())))
    if got["shuffled", 0].mean() > .02:
        raise SystemExit("A CHECK FAILS: shuffled people")
    a = agree[use]
    box = lambda h: np.array([h[(a >= low) & (a < high)].mean() if ((a >= low) & (a < high)).any() else np.nan for low, high in BINS])
    top = lambda h: float(h[a >= .4].mean())
    show = lambda x, sign="": " | ".join(f"{e:{sign}.3f}" for e in x)
    count = (agree >= .4).sum()
    lines = ["PART P, a second look after part N failed", f"share of the regions' patterns that the whole-brain directions already say, new people, moved scans: {np.mean(gone):.3f} (lowest {min(gone):.3f}, highest {max(gone):.3f})",
             "directions left over in the 16 regions: " + ", ".join(f"{len(k)} {w}" for k, w in zip(keep, ("above .6", ".4 to .6", ".2 to .4", "below .2 (600 of them read)"))), f"above .4 in each region: {[int(((agree >= .4) & (place == g)).sum()) for g in range(16)]}",
             "mean R2: above .6 | .4 to .6 | .2 to .4 | below .2; all above .4 (each copy)"]
    names = [k for k in dict.fromkeys(k for k, _ in wide) if k != "shuffled"]
    for k in names:
        h = [got[q] for q in got if q[0] == k]
        lines.append(f"{k}: {show(np.nanmean([box(x) for x in h], 0))}; {np.mean([top(x) for x in h]):.3f} ({', '.join(f'{top(x):.3f}' for x in h)})")
    for word, x, y in (("p1", "small matches", "usual contrastive"), ("p2", "16 region networks, 1 mm", "1 mm contrastive"), ("p3", "small matches within one scan", "usual contrastive"), ("p4", "contrastive + task", "usual contrastive")):
        d = [top(got[x, s]) - top(got[y, s]) for s in SEEDS]
        lines.append(f"{word} {'NO VERDICT, fewer than 20 directions' if count < 20 else 'HOLDS' if min(d) >= .05 else 'FAILS'}: {x} minus {y}: {', '.join(f'{e:+.3f}' for e in d)}")
    (out / "regions.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nBENDS P DONE", flush=True)


if __name__ == "__main__":
    import regions_bends
    regions_bends.main(sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4])
