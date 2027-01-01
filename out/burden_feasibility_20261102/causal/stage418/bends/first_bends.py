"""bends/RULES.md, part D.   python first_bends.py OUT A JOBS      Group numbers only; saved codes only."""
import json
import sys
from pathlib import Path

import bend418 as B
import cond_bends as C
import numpy as np

SEEDS, BINS = (42, 1, 2), ((.8, 2), (.6, .8), (.4, .6), (.2, .4), (-2, .2))


class Reader:
    """bend418.line with one penalty for a whole group of targets."""

    def __init__(self, x, new):
        m, s = x.mean(0), x.std(0)
        on = s > 1e-6 * s.max()
        x, new = (np.clip((q[:, on] - m[on]) / s[on], -20, 20) for q in (x, new))
        self.m = x.mean(0)
        self.u, self.s, vt = np.linalg.svd(x - self.m, full_matrices=False)
        self.new = (new - self.m) @ vt.T

    def read(self, y):
        c, uy, best = y.mean(0), self.u.T @ (y - y.mean(0)), (np.inf,)
        for lam in self.s[0]**2 * np.logspace(-9, 1, 41):
            h = self.s**2 / (self.s**2 + lam)
            e = ((y - c - self.u @ (h[:, None] * uy)) / (1 - 1 / len(y) - (self.u**2) @ h)[:, None]) ** 2
            if e.mean() < best[0]:
                best = e.mean(), lam
        return c + self.new @ ((self.s / (self.s**2 + best[1]))[:, None] * uy)


def one(x, groups):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        r = Reader(x[:1121], x[1121:])
        return {k: r.read(y[:1121]) for k, y in groups.items()}


def sides(A):
    """The 300 directions of C1 on moved scans: their agreement there, the ten bends' agreement, and everybody's two sides on the scans as they are; and the patterns of those scans."""
    import torch
    import warm
    moved, still, loud = [], [], []
    for v, view in enumerate(("t1", "flair")):
        scans = np.concatenate([np.load(A / f"bank_n4_96/{s}_{view}.npy", mmap_mode="r") for s in ("train", "val", "test")]).astype(np.float32)
        on = (scans.max(0) != scans.min(0)).ravel()
        near = torch.nn.functional.max_pool3d(torch.from_numpy(on.reshape(scans.shape[1:]).astype(np.float32))[None, None], 7, 1, 3)[0, 0].numpy().ravel() > 0
        at, flats = np.flatnonzero(near), []
        for d in range(C.DRAWS):
            rng, now = np.random.default_rng([418, 88, d + 1, v]), np.empty((1552, len(at)), np.float32)
            for i in range(0, 1552, 32):
                now[i:i + 32] = warm.jitter(torch.from_numpy(scans[i:i + 32])[:, None], *C.MOVE, rng).numpy().reshape(-1, scans[0].size)[:, at]
            flats.append(now)
        flat = torch.from_numpy(scans.reshape(1552, -1)[:, at])
        del scans
        fit, new = torch.from_numpy(np.concatenate([f[:1121] for f in flats])), torch.from_numpy(np.concatenate([f[1121:] for f in flats]))
        del flats
        mean, own = fit.mean(0), flat[:1121].mean(0)
        g, c, s, p = torch.zeros(len(fit), len(fit), dtype=torch.float64), torch.zeros(len(new), len(fit), dtype=torch.float64), torch.zeros(1552, len(fit), dtype=torch.float64), torch.zeros(1552, 1121, dtype=torch.float64)
        for i in range(0, len(at), 32768):
            w = slice(i, i + 32768)
            a = fit[:, w] - mean[w]
            g += (a @ a.T).double()
            c += ((new[:, w] - mean[w]) @ a.T).double()
            s += ((flat[:, w] - mean[w]) @ a.T).double()
            q = flat[:, w] - own[w]
            p += (q @ q[:1121].T).double()
        lam, u = np.linalg.eigh(g.numpy())
        lam, u = lam[::-1][:C.K1], u[:, ::-1][:, :C.K1]
        moved.append(np.concatenate([u * np.sqrt(lam), c.numpy() @ (u / np.sqrt(lam))]))
        still.append(s.numpy() @ (u / np.sqrt(lam)))
        lam, u = np.linalg.eigh(p.numpy()[:1121])
        loud.append(p.numpy() @ (u[:, ::-1][:, :512] / np.sqrt(lam[::-1][:512])))
        print(view, "read", flush=True)
        del fit, new, flat
    n = 1121 * C.DRAWS
    p_, q_, r = C.directions(*moved, n, 431, C.K1)
    ten = np.argsort(-r)[:10]
    bend = C.agree(*(B.targets(w[:n, ten], w[n:, ten])[3] for w in (p_, q_)), 431)
    out = []
    for z, m, d in ((still[0], moved[0], p_), (still[1], moved[1], q_)):      # the same straight map for the scans as they are
        w = np.linalg.lstsq((m[:n] - m[:n].mean(0)) / m[:n].std(0), d[:n], rcond=None)[0]
        if np.abs((m[n:] - m[:n].mean(0)) / m[:n].std(0) @ w - d[n:]).max() > 1e-5:
            raise SystemExit("A CHECK FAILS: the directions' map")
        out.append((z - m[:n].mean(0)) / m[:n].std(0) @ w)
    return r, ten, bend, out, np.stack(loud)


def main(out, A, jobs):
    import adni_bends as P
    import read384 as Q
    from joblib import Parallel, delayed

    A, out = Path(A), Path(out)
    ids = tuple(np.load(A / "stage384/ids.npy").astype(str)[a:b] for a, b in ((0, 1121), (1121, 1396), (1396, 1552)))
    r, ten, bend, side, loud = sides(A)
    before = json.loads((out / "cond.json").read_text())["moved"]
    if np.abs(np.sort(r)[::-1][:10] - before["agreements"][:10]).max() > 1e-3 or np.abs(bend - before["bends"]).max() > 1e-3:
        raise SystemExit("A CHECK FAILS: other directions than in C1")
    value = np.mean([(x - x[:1121].mean(0)) / x[:1121].std(0) for x in side], 0)
    _, _, b1, b2 = B.targets(value[:1121, ten], value[1121:, ten])
    bends, s = np.concatenate([b1, b2]), (r > .469) & (r < .705)
    groups = {"B": bends, "S": value[:, s]}
    for low, high in BINS:
        for kind, y, a in (("straight", value, r), ("bends", bends, bend)):
            on = (a >= low) & (a < high)
            if on.any():
                groups[f"{kind} {low} {high}"] = y[:, on]
    names = ("usual contrastive", "contrastive + task", "autoencoder", "autoencoder + task")
    code = {}
    for name in names:
        stage, tag, loss, step = P.KIND[name]
        for k in SEEDS:
            code[f"{name} | {k}"] = Q.code_file(A / stage / "exports" / (P.HEAD.format(tag, loss, k) + f"_step{step:05d}.npz"), ids)[0]
    code["512 loudest patterns of each scan"] = loud
    wide = {n: np.concatenate(list(x), 1).astype(np.float64) for n, x in code.items()}
    if not all(np.isfinite(x).all() for x in [*wide.values(), *groups.values()]):
        raise SystemExit("A CHECK FAILS: not finite")
    wide["shuffled"] = wide["usual contrastive | 42"][np.random.default_rng(0).permutation(1552)]
    got = dict(zip(wide, Parallel(n_jobs=jobs)(delayed(one)(x, groups) for x in wide.values())))
    score = {(n, k): float(B.r2(groups[k][1121:], q).mean()) for n, g in got.items() for k, q in g.items()}
    if max(score["shuffled", k] for k in "BS") > .02:
        raise SystemExit("A CHECK FAILS: shuffled people")
    draws = np.stack([np.bincount(np.random.default_rng([418, 431, i]).integers(431, size=431), minlength=431) for i in range(10000)]).astype(float)
    lean = {n: score[n, "B"] - score[n, "S"] for n in wide}
    boot = {n: B.r2(groups["B"][1121:], got[n]["B"], draws).mean(1) - B.r2(groups["S"][1121:], got[n]["S"], draws).mean(1) for n in wide}
    own = lambda n: [k for k in wide if k.split(" | ")[0] == n]
    ends = lambda x: "[" + ", ".join(f"{e:+.3f}" for e in np.percentile(x, [2.5, 97.5])) + "]"
    lines = [f"D: 55 bends of the ten strongest directions; {int(s.sum())} straight directions between .469 and .705; 1,121 people fit, 431 scored"]
    for n in (*names, "512 loudest patterns of each scan"):
        k = own(n)
        lines.append(f"{n}: B {np.mean([score[q, 'B'] for q in k]):.3f}, S {np.mean([score[q, 'S'] for q in k]):.3f}, B - S {np.mean([lean[q] for q in k]):+.3f} {ends(np.mean([boot[q] for q in k], 0))}; copies B/S " + ", ".join(f"{score[q, 'B']:.3f}/{score[q, 'S']:.3f}" for q in k))
    d1 = [lean[f"usual contrastive | {k}"] for k in SEEDS]
    d2 = [lean[f"usual contrastive | {k}"] - lean[f"autoencoder | {k}"] for k in SEEDS]
    a, b = min(d1) > 0, min(d2) > 0
    lines += [f"(d1) {'HOLDS' if a else 'FAILS'}: " + ", ".join(f"{x:+.3f}" for x in d1), f"(d2) {'HOLDS' if b else 'FAILS'}: " + ", ".join(f"{x:+.3f}" for x in d2) + f"; mean {np.mean(d2):+.3f} {ends(np.mean([boot[f'usual contrastive | {k}'] - boot[f'autoencoder | {k}'] for k in SEEDS], 0))}",
              "VERDICT: " + ("the match puts bends first on ADNI" if a and b else "contrastive leans more towards bends than the autoencoder" if b else "neither is said"),
              "described, mean R2 by agreement (number of targets): " + "; ".join(("above .8" if low == .8 else "below .2" if high == .2 else f"{low} to {high}") for low, high in BINS)]
    for n in (*names, "512 loudest patterns of each scan"):
        for kind in ("straight", "bends"):
            lines.append(f"  {n}, {kind}: " + "; ".join(f"{np.mean([score[q, k] for q in own(n)]):.3f} ({groups[k].shape[1]})" if (k := f"{kind} {low} {high}") in groups else "none" for low, high in BINS))
    (out / "first.json").write_text(json.dumps({f"{n} / {k}": v for (n, k), v in score.items()}, indent=1))
    (out / "first.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nBENDS D DONE", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
