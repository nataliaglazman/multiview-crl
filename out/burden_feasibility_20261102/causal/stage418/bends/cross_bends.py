"""bends/RULES_X.md: part R's program, one scan's layer against the other scan's side.   python cross_bends.py OUT A JOBS      Group averages only; saved networks and codes only."""
import json
import re
import sys
from pathlib import Path

import bend418 as B
import numpy as np

SEEDS, NAMES = (42, 1, 2), ("usual contrastive", "autoencoder")


def one(x, y, w=None, group=None):
    """bend418.line works through the singular values of people x numbers, so it is the kernel form for any width; its penalties are relative to the largest one."""
    import thrown3_bends as T
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        p = T.halves(x.astype(np.float64), y)
        return np.mean([B.r2(y, q) for q in p], 0), None if w is None else np.mean([B.r2(y[:, group], q[:, group], w).mean(1) for q in p], 0)


def main(out, A, jobs):
    from types import SimpleNamespace

    import adni_bends as P
    import first_bends as F
    import read384 as Q
    import score418u as U
    import torch
    import warm
    from joblib import Parallel, delayed

    A, out = Path(A), Path(out)
    ids = tuple(np.load(A / "stage384/ids.npy").astype(str)[a:b] for a, b in ((0, 1121), (1121, 1396), (1396, 1552)))
    labels = np.load(A / "stage212/parcels212.npz")["GEO256"]
    count, m, on, cell = labels.max() + 1, 24, labels >= 0, np.arange(96) // 4
    at = (cell[:, None, None] * m + cell[None, :, None]) * m + cell[None, None, :]
    share = np.bincount(labels[on].astype(np.int64) * m**3 + at[on], minlength=count * m**3).reshape(count, -1).astype(np.float64)
    share = torch.as_tensor(share / np.maximum(share.sum(1, keepdims=True), 1), dtype=torch.float32)
    nets, saved = {}, {}
    for name in NAMES:
        stage, tag, loss, step = P.KIND[name]
        for s in SEEDS:
            state = torch.load(A / "runs" / P.HEAD.format(tag, loss, s) / f"model_{step:05d}.pt", map_location="cpu")
            if state["step"] != step:
                raise SystemExit("A CHECK FAILS: a checkpoint of another step")
            nets[name, s] = [U.network({k.removeprefix(q): t for k, t in state["model"].items() if k.startswith(q)}) for q in ("encoder.net.", "encoder_v1.net.")]
            saved[name, s] = Q.code_file(A / stage / "exports" / (P.HEAD.format(tag, loss, s) + f"_step{step:05d}.npz"), ids)[0]
    for s in SEEDS:
        model = SimpleNamespace(encoder=None, encoder_v1=None)
        warm.ae_arm(model, s, 2, 96, 512)
        warm.cut_residual_channel(model)
        nets["untrained", s] = [U.network(q.net.state_dict()) for q in (model.encoder, model.encoder_v1)]
    code, inside = {n: [[], []] for n in nets}, {n: [[], []] for n in nets}
    for v, view in enumerate(("t1", "flair")):
        scans = np.concatenate([np.load(A / f"bank_n4_96/{s}_{view}.npy", mmap_mode="r") for s in ("val", "test")]).astype(np.float32)
        with torch.no_grad():
            for i in range(0, len(scans), 16):
                x = torch.from_numpy(scans[i:i + 16])[:, None]
                for n, pair in nets.items():
                    eight = pair[v][:4](x)
                    inside[n][v].append((eight.flatten(2) @ share.T).transpose(1, 2).flatten(1).numpy())
                    code[n][v].append(pair[v][4:](eight).numpy())
        del scans
        print(view, "through the networks", flush=True)
    code, inside = ({n: np.stack([np.concatenate(q) for q in x]) for n, x in d.items()} for d in (code, inside))
    for n, b in saved.items():
        if (np.abs(code[n] - b[:, 1121:]) / np.maximum(b[:, 1121:].std(1, keepdims=True), 1e-12)).max() > 1e-2:
            raise SystemExit(f"A CHECK FAILS: {n} gives other codes than the saved ones")
        code[n] = b[:, 1121:]
    for s in SEEDS:   # the rebuilt starts against what the trainer logged at step 0, on the 275 validation people
        a, b = (x[:275].astype(np.float64) for x in code["untrained", s])
        here = float(np.nanmean(np.abs(((a - a.mean(0)) * (b - b.mean(0))).mean(0) / (a.std(0) * b.std(0)))))
        log = json.loads((A / "runs" / P.HEAD.format("", "aeenc", s) / "report.json").read_text())["history"][0]
        if log["step"] != 0 or abs(here - log["heldout"]["cross_view_code_r"]) > 1e-3:
            raise SystemExit(f"A CHECK FAILS: the rebuilt start of seed {s}")
    r, _, _, side, _ = F.sides(A)
    each = [((x - x[:1121].mean(0)) / x[:1121].std(0))[1121:] for x in side]      # T1's side, FLAIR's side
    value = np.mean([(x - x[:1121].mean(0)) / x[:1121].std(0) for x in side], 0)
    value = (value / value[:1121].std(0))[1121:]
    table = np.genfromtxt(out / "fineness.csv", delimiter=",", names=True)
    if np.abs(table["agreement"] - r).max() > 1e-4:
        raise SystemExit("A CHECK FAILS: other directions than in part Q")
    WAYS, group = (("T1 to FLAIR", 0, 1), ("FLAIR to T1", 1, 0)), (r >= .4) & (r < .6)
    w = np.random.default_rng(4182).multinomial(431, np.full(431, 1 / 431), 2000).astype(np.float64)
    jobs_ = {(k, *n, way): (d[n][a].astype(np.float64), each[b], w, group) for k, d in (("inside", inside), ("code", code)) for n in d for way, a, b in WAYS}
    turn = np.random.default_rng(0).permutation(431)
    jobs_ |= {("shuffled", *q[1:]): (jobs_[q][0][turn], *jobs_[q][1:]) for q in [("inside", NAMES[0], 42, way) for way, _, _ in WAYS]}
    jobs_ |= {("both", n, s, "-"): (np.concatenate(list(inside[n, s]), 1), value) for n in NAMES for s in SEEDS}
    if any(len(x[0]) != 431 or not np.isfinite(x[0]).all() for x in jobs_.values()):
        raise SystemExit("A CHECK FAILS: people, or not finite")
    got = dict(zip(jobs_, Parallel(n_jobs=jobs)(delayed(one)(*x) for x in jobs_.values())))
    if max(x[0].mean() for q, x in got.items() if q[0] == "shuffled") > .02:
        raise SystemExit("A CHECK FAILS: shuffled people")
    box = lambda h: np.array([h[(r >= low) & (r < high)].mean() for low, high in F.BINS])
    old = {q: [float(x) for x in re.findall(r"[0-9.]+", next(k for k in (out / "inner.txt").read_text().splitlines() if k.startswith(f"{q}, inside")).split("; ")[-1])] for q in NAMES}
    gap = max(abs(box(got["both", n, s, "-"][0])[2] - old[n][i]) for n in NAMES for i, s in enumerate(SEEDS))
    if gap > 2e-3:
        raise SystemExit(f"A CHECK FAILS: part R's inside readings come out {gap} away")
    lines = [f"checks pass; part R's inside readings come out again within {gap:.1e} (they are printed to three places); directions in each group: {[int(((r >= a) & (r < b)).sum()) for a, b in F.BINS]}",
             f"mean of the agreement squared in each group: " + " | ".join(f"{x:.3f}" for x in box(r**2)), "mean R2 of the other scan's side, by agreement: above .8 | .6 to .8 | .4 to .6 | .2 to .4 | below .2; .4 to .6 in each copy"]
    for k in ("inside", "code"):
        for n in (*NAMES, "untrained"):
            for way in ("mean of both ways", *(q[0] for q in WAYS)):
                h = [np.mean([box(got[k, n, s, q][0]) for q in ([way] if way[0] != "m" else [q[0] for q in WAYS])], 0) for s in SEEDS]
                lines.append(f"{k}, {n}, {way}: " + " | ".join(f"{x:.3f}" for x in np.mean(h, 0)) + "; " + ", ".join(f"{x[2]:.3f}" for x in h))
    mid = {(k, n): np.array([[box(got[k, n, s, q[0]][0])[2] for q in WAYS] for s in SEEDS]).mean(1) for k in ("inside", "code") for n in (*NAMES, "untrained")}
    draw = {(k, n): np.array([np.mean([got[k, n, s, q[0]][1] for q in WAYS], 0) for s in SEEDS]) for k in ("inside", "code") for n in (*NAMES, "untrained")}
    ends = lambda x: "[{:+.3f}, {:+.3f}]".format(*np.percentile(x, (2.5, 97.5)))
    for word, a, b, rule in (("x1", ("inside", NAMES[0]), ("inside", "autoencoder"), True), ("x2", ("inside", NAMES[0]), ("inside", "untrained"), True), ("described, codes", ("code", NAMES[0]), ("code", "autoencoder"), False), ("described, autoencoder minus start", ("inside", "autoencoder"), ("inside", "untrained"), False)):
        d, e = mid[a] - mid[b], draw[a] - draw[b]
        lines.append(f"{word}{(' HOLDS' if d.min() >= .025 else ' FAILS') if rule else ''}: {a[1]} minus {b[1]}, {a[0]}: " + ", ".join(f"{x:+.3f} {ends(z)}" for x, z in zip(d, e)) + f"; mean {d.mean():+.3f} {ends(e.mean(0))}")
    lines.append("Known limits: the 8 mm layer was picked on 272 of these 431 people; the 300 directions come from the scans' loud patterns.")
    (out / "cross.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nBENDS X DONE", flush=True)


if __name__ == "__main__":
    import cross_bends
    cross_bends.main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
