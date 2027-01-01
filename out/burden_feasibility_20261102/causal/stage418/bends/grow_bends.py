"""bends/RULES.md, part L.   python grow_bends.py OUT A JOBS      Group numbers only; saved networks and codes only."""
import json
import sys
from pathlib import Path

import bend418 as B
import numpy as np

SEEDS, STEPS, NAME = (42, 1, 2), (2000, 8000, 20000), "usual contrastive"


def one(x, y):
    import thrown3_bends as T
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        return np.mean([B.r2(y, q) for q in T.halves(x.astype(np.float64), y)], 0)


def main(out, A, jobs):
    import adni_bends as P
    import all371 as X
    import first_bends as F
    import read384 as Q
    import score418u as U
    import torch
    from joblib import Parallel, delayed

    A, out = Path(A), Path(out)
    ids = tuple(np.load(A / "stage384/ids.npy").astype(str)[a:b] for a, b in ((0, 1121), (1121, 1396), (1396, 1552)))
    nets, made = {}, {}
    for s in SEEDS:
        for step in STEPS:
            state = torch.load(A / "runs" / P.HEAD.format("", "aeenc", s) / f"model_{step:05d}.pt", map_location="cpu")
            assert state["step"] == step
            nets[s, step] = [U.network({k.removeprefix(q): t for k, t in state["model"].items() if k.startswith(q)}) for q in ("encoder.net.", "encoder_v1.net.")]
            made[s, step] = np.empty((2, 1552, 512), np.float32)
    for v, view in enumerate(("t1", "flair")):
        scans = np.concatenate([np.load(A / f"bank_n4_96/{s}_{view}.npy", mmap_mode="r") for s in ("train", "val", "test")]).astype(np.float32)
        with torch.no_grad():
            for i in range(0, 1552, 32):
                x = torch.from_numpy(scans[i:i + 32])[:, None]
                for n, pair in nets.items():
                    made[n][v, i:i + 32] = pair[v](x).numpy()
        del scans
    del nets
    for s in SEEDS:
        a, b = made[s, 20000], Q.code_file(A / "stage333/exports" / (P.HEAD.format("", "aeenc", s) + "_step20000.npz"), ids)[0]
        if (np.abs(a - b) / np.maximum(b.std(1, keepdims=True), 1e-12)).max() > 1e-2:
            raise SystemExit("A CHECK FAILS: other codes than the saved ones")
        made[s, 20000] = b
    print("codes made", flush=True)
    r, _, _, side, _ = F.sides(A)
    value = np.mean([(x - x[:1121].mean(0)) / x[:1121].std(0) for x in side], 0)
    value = value / value[:1121].std(0)
    with np.load(A / "stage418three/local/people.npz") as d, np.load(A / "stage418three/local/own.npz") as e:
        held = d["held"].astype(bool)
        rows, own = d["rows"][held], e["own"][held][:, np.isin(X.NAMES, json.loads((Path(__file__).parent / "groups419.json").read_text())["groups"]["faint"])]
    if held.sum() != 272 or (rows < 1121).any() or own.shape[1] != 64:
        raise SystemExit("A CHECK FAILS: the faintest 64")
    own = (own - own.mean(0)) / own.std(0)
    wide = {k: np.concatenate(list(x), 1)[1121:] for k, x in made.items()}
    wide["shuffled"] = wide[42, 20000][np.random.default_rng(0).permutation(431)]
    todo = [(x, value[1121:]) for x in wide.values()] + [(value[rows][:, r >= .4], own), (value[rows], own)] + [(np.concatenate(list(x), 1)[rows], own) for x in made.values()]
    got = Parallel(n_jobs=jobs)(delayed(one)(*t) for t in todo)
    held_, two, faint = dict(zip(wide, got)), got[len(wide):len(wide) + 2], dict(zip(made, got[len(wide) + 2:]))
    if held_["shuffled"].mean() > .02:
        raise SystemExit("A CHECK FAILS: shuffled people")
    box = lambda h: np.array([h[(r >= low) & (r < high)].mean() for low, high in F.BINS])
    was = json.loads((out / "level.json").read_text())[f"main reader | {NAME}"]["bins"]
    if np.abs(np.mean([box(held_[s, 20000]) for s in SEEDS], 0) - was).max() > 1e-6:
        raise SystemExit("A CHECK FAILS: other numbers than in F")
    lines = ["mean R2 by agreement: above .8 | .6 to .8 | .4 to .6 | .2 to .4 | below .2; own part of the faintest 64"]
    for step in STEPS:
        for s in SEEDS:
            lines.append(f"step {step:>6,}, seed {s}: " + " | ".join(f"{x:.3f}" for x in box(held_[s, step])) + f"; {faint[s, step].mean():+.3f}")
    rise = np.array([box(held_[s, 20000]) - box(held_[s, 2000]) for s in SEEDS])
    lines += ["rise from 2,000 to 20,000: " + "; ".join(f"seed {s} " + " | ".join(f"{x:+.3f}" for x in q) for s, q in zip(SEEDS, rise)),
              f"l1 {'HOLDS' if rise[:, 1:3].min() >= .05 else 'FAILS'}", f"l2 {'HOLDS' if rise[:, 4].max() <= .02 else 'FAILS'}",
              f"own part of the faintest 64 from the directions with agreement above .4 ({(r >= .4).sum()}): {two[0].mean():+.3f}; from all 300: {two[1].mean():+.3f}"]
    (out / "grow.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nBENDS L DONE", flush=True)


if __name__ == "__main__":
    import grow_bends
    grow_bends.main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
