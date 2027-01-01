"""Stage 441's made-up worlds, in the layout and file format of the real ones (stage 384's and 418's lists, stage 305's export writer). No real person, scan or code.   python world441.py ADNI WORLD
clean: nobody memorised. harmless: a contrastive network gives its own training people an extra personal part that both scans share; new people get one as strong that differs between the scans.
harmful: the same, and the anatomy in its training people's codes is distorted. In every world who was trained on differs by split, as in the real lists.
Stage 440's saved readings are made with stage 440's own plan and reader (mem440.py)."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

adni, kind = Path(sys.argv[1]), sys.argv[2]
CAUSAL = Path(__file__).resolve().parent.parent
ALL, N, NEW, MEASURED = 1552, 1121, 272, 982
IDS = np.array([f"{100 + i % 60:03d}_S_{9000 + i}" for i in np.random.default_rng(3).permutation(ALL)])  # made up, in the real pattern, so that the check for IDs is tried
w = np.random.default_rng(441)
rows = np.concatenate([np.sort(w.choice(N, MEASURED - NEW, replace=False)), N + np.sort(w.choice(ALL - N, NEW, replace=False))])
held = rows >= N
z = w.standard_normal((ALL, 40)) * np.linspace(1.5, .4, 40)
y = z[rows] @ w.standard_normal((40, 253)) + 6 * w.standard_normal((MEASURED, 253))


def lists(folder, order, mine, seed):
    (folder / "local").mkdir(parents=True)
    at = np.empty(ALL, int)
    at[order] = np.arange(ALL)
    np.save(folder / "ids.npy", IDS[order])
    np.savez(folder / "local/people.npz", y=y, rows=at[rows], held=mine, seed=seed, n_train=N)


def code(path, side, split, seed, order, step):
    q, trained = np.random.default_rng([7, len(side), "Pab".index(split), seed]), np.zeros(ALL, bool)
    trained[order[:N]] = True
    a, b, bent = q.standard_normal((40, 512)) / 6, q.standard_normal((60, 512)) / 6, q.standard_normal((40, 512)) / 6
    pers, views = q.standard_normal((ALL, 60)), []
    for _ in (0, 1):
        c = z @ a
        if side == "T" and kind != "clean":
            c = c + .5 * np.where(trained[:, None], pers, q.standard_normal((ALL, 60))) @ b
            if kind == "harmful":
                c[trained] += 1.2 * z[trained] @ bent
        views.append(c + (.3 if side == "T" else .42) * q.standard_normal(c.shape))
    x, cut = np.array(views)[:, order].astype(np.float32), {"train": slice(0, N), "val": slice(N, ALL - NEW), "test": slice(ALL - NEW, ALL)}
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{f"code_{k}": x[:, v] for k, v in cut.items()}, **{f"ids_{k}": IDS[order][v] for k, v in cut.items()}, meta=json.dumps({"step": step}))
    return np.array(views).astype(np.float32).astype(float)


first = rows[held]
orders = {"P": np.arange(ALL)}
lists(adni / "stage384", orders["P"], held, 181)
drawn = w.permutation(rows[~held])[: 2 * NEW].reshape(2, NEW)
for s, new in zip("ab", np.sort(drawn, 1)):
    orders[s] = np.concatenate([np.setdiff1d(np.arange(N), new), first, np.setdiff1d(np.arange(N, ALL), first), new])
    lists(adni / f"stage418n2/{s}", orders[s], np.isin(rows, new), 181 + "ab".index(s))
paper = {}
for s, order in orders.items():
    for side, stage, step in (("T", 404, 20000), ("AE", 353, 40000)):
        for seed in (42, 1):
            f = f"stage{stage}/exports/final_s{seed}_{step}.npz" if s == "P" else f"stage438/exports/{side}_{s}_s{seed}.npz"
            x = code(adni / f, side, s, seed, order, step)
            if s == "P":
                paper[side, seed] = x
spec = importlib.util.spec_from_file_location("mem440", CAUSAL / "stage440/mem440.py")
M = importlib.util.module_from_spec(spec)
sys.modules["mem440"] = M
spec.loader.exec_module(M)
import combine386 as X  # noqa: E402

jobs = [j for j in M.plan() if j[0] != "T"]
line = {k: x[:, rows] for k, x in paper.items()}  # the 710, then the 272
draws, out = np.vstack([np.ones(NEW), [np.bincount(i, minlength=NEW) for i in np.random.default_rng(181).integers(0, NEW, (1000, NEW))]]), {}
for (side, seed), x in line.items():
    for how in M.HOWS:
        p = {"N": np.zeros((NEW, 253)), "all": np.zeros((NEW, 253))}
        for t, _, fit, out_ in jobs:
            p[t][out_ - M.TRAINED] = M.ridge(M.shape(x, how), y, fit, out_)
        for t, v in p.items():
            out[f"{side}|{seed}|{how}|{t}"] = X.kinds(X.r2_of(y[held], v, draws))[X.ALIKE].tolist()
(adni / "stage440").mkdir()
(adni / "stage440/read.json").write_text(json.dumps({"r2": out}))
print("made", kind)
