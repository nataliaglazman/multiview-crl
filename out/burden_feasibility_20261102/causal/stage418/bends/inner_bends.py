"""bends/RULES_R.md.   python inner_bends.py OUT A JOBS      Group averages only; saved networks and codes only."""
import json
import sys
from pathlib import Path

import bend418 as B
import numpy as np

SEEDS, NAMES = (42, 1, 2), ("usual contrastive", "contrastive + task", "autoencoder", "autoencoder + task")


def one(x, y):
    """bend418.line works through the singular values of people x numbers, so it is the kernel form for any width; its penalties are relative to the largest one."""
    import thrown3_bends as T
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        return np.mean([B.r2(y, q) for q in T.halves(x.astype(np.float64), y)], 0)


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
    value = np.mean([(x - x[:1121].mean(0)) / x[:1121].std(0) for x in side], 0)
    value = (value / value[:1121].std(0))[1121:]
    table = np.genfromtxt(out / "fineness.csv", delimiter=",", names=True)
    if np.abs(table["agreement"] - r).max() > 1e-4:
        raise SystemExit("A CHECK FAILS: other directions than in part Q")
    third = np.digitize(np.argsort(np.argsort(table["fineness_8mm"])) + 1, [100.5, 200.5])
    wide = {(w, *n): np.concatenate(list(x), 1) for w, d in (("inside", inside), ("code", code)) for n, x in d.items()}
    if any(len(x) != 431 or not np.isfinite(x).all() for x in wide.values()):
        raise SystemExit("A CHECK FAILS: people, or not finite")
    turn = np.random.default_rng(0).permutation(431)
    wide |= {(w, "shuffled", 0): wide[w, "usual contrastive", 42][turn] for w in ("inside", "code")}
    got = dict(zip(wide, Parallel(n_jobs=jobs)(delayed(one)(x, value) for x in wide.values())))
    if max(got[w, "shuffled", 0].mean() for w in ("inside", "code")) > .02:
        raise SystemExit("A CHECK FAILS: shuffled people")
    box = lambda h: np.array([h[(r >= low) & (r < high)].mean() for low, high in F.BINS])
    was = json.loads((out / "level.json").read_text())
    far = {n: float(np.abs(np.mean([box(got["code", n, s]) for s in SEEDS], 0) - was[f"main reader | {n}"]["bins"]).max()) for n in NAMES}
    if max(far.values()) > .01:
        raise SystemExit(f"A CHECK FAILS: the codes' averages are {far} from part F's")
    lines = [f"the codes' averages of part F come out again within {max(far.values()):.1e}", "mean R2 by agreement: above .8 | .6 to .8 | .4 to .6 | .2 to .4 | below .2; thirds: coarse, middle, fine; .4 to .6 in each copy"]
    for n in (*NAMES, "untrained"):
        for w in ("inside", "code"):
            h = [got[w, n, s] for s in SEEDS]
            lines.append(f"{n}, {w}: " + " | ".join(f"{x:.3f}" for x in np.mean([box(x) for x in h], 0)) + "; " + ", ".join(f"{np.mean([x[third == t].mean() for x in h]):.3f}" for t in range(3)) + "; " + ", ".join(f"{box(x)[2]:.3f}" for x in h))
    g = {(w, n): np.array([box(got[w, n, s])[2] for s in SEEDS]) for w in ("inside", "code") for n in (*NAMES, "untrained")}
    a, b, c = g["inside", NAMES[0]] - g["code", NAMES[0]], g["inside", NAMES[0]] - g["inside", "autoencoder"], g["inside", "autoencoder"] - g["code", "autoencoder"]
    r1, r2, r3 = a.min() >= .08, b.min() >= .05, c.mean() < .04
    word = "the last step isn't where it is lost" if not r1 else "inside, the contrastive network holds what the two scans half agree on; its last step drops it, and an autoencoder holds less of it" if r2 else "both kinds hold more inside than in their codes"
    lines += [f"r1 {'HOLDS' if r1 else 'FAILS'}: contrastive, inside minus code: " + ", ".join(f"{x:+.3f}" for x in a), f"r2 {'HOLDS' if r2 else 'FAILS'}: inside, contrastive minus autoencoder: " + ", ".join(f"{x:+.3f}" for x in b),
              f"r3 {'HOLDS' if r3 else 'FAILS'}: autoencoder, inside minus code: mean {c.mean():+.3f} (" + ", ".join(f"{x:+.3f}" for x in c) + ")", f"VERDICT: {word}",
              "Known limits: the 8 mm layer was picked on 272 of these 431 people; the 300 directions come from the scans' loud patterns."]
    (out / "inner.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nBENDS R DONE", flush=True)


if __name__ == "__main__":
    import inner_bends
    inner_bends.main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
