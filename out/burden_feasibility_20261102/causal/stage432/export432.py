"""Stage 432, inside the scoring job, no graphics card (rules: causal/stage432/NOTES.md): the layer with 8 mm cells (averages in 256 boxes) and the codes of 18 saved 2 mm networks for ADNI's 1,552 people.

  python export432.py --adni A --out O --jobs J [--steps 20000]
O/{kind}{seed}.npz: p8 (2 scans, people, 8,192), code (512). Kinds: s contrastive (stage 333), q autoencoder (344), t tuned autoencoder (353, step 40,000), w paired autoencoder, v the same after half its
steps, u their untrained start. Check R1: saved codes come back within .01 of a unit's spread (the saved one is then kept); u gives the matching number both older trainers logged at step 0. Rows of people stay on the cluster.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import warm

SEEDS, VIEWS, SPLITS = (42, 1, 2), ("t1", "flair"), ("train", "val", "test")
HEAD = "adni_n4_96_codebatch_predict0_{}c512_20k_j1p5_{}_scanonly_s{}"
RUNS = {"s": (HEAD.format("", "aeenc", "{}"), 1), "q": (HEAD.format("", "aerecon", "{}"), 1), "t": ("adni_n4_96_uniform_lr3e4_predict0_c512_40k_j1p5_aerecon_scanonly_s{}", 2),
        "w": (HEAD.format("drawsother_", "aerecon", "{}"), 1), "v": (HEAD.format("drawsother_", "aerecon", "{}"), .5)}  # the step, in units of --steps
SAVED = {"s": "stage333", "q": "stage344", "t": "stage353"}
TOL, START, BATCH = 1e-2, 1e-3, 16


def shares(labels, edge=4):
    """(boxes, cells): the weight of each 8 mm cell in each box's mean, from the 2 mm voxels the two share."""
    n = len(labels) // edge
    cell = np.arange(len(labels)) // edge
    at, on = (cell[:, None, None] * n + cell[None, :, None]) * n + cell[None, None, :], labels >= 0
    w = np.bincount(labels[on].astype(np.int64) * n**3 + at[on], minlength=(labels.max() + 1) * n**3).reshape(-1, n**3).astype(np.float64)
    return torch.as_tensor(w / w.sum(1, keepdims=True), dtype=torch.float32)


def weights(A, kind, seed, steps, edge):
    if kind == "u":
        from types import SimpleNamespace

        m = SimpleNamespace(encoder=None, encoder_v1=None)
        warm.ae_arm(m, seed, 2, edge, 512)
        warm.cut_residual_channel(m)
        return [x.net.state_dict() for x in (m.encoder, m.encoder_v1)]
    run, part = RUNS[kind]
    step = int(steps * part)
    s = torch.load(A / "runs" / run.format(seed) / f"model_{step:05d}.pt", map_location="cpu")
    if s["step"] != step:
        raise SystemExit(f"R1 FAILS: {kind}{seed}: a checkpoint of step {s['step']}")
    return [{k.removeprefix(p): v for k, v in s["model"].items() if k.startswith(p)} for p in ("encoder.net.", "encoder_v1.net.")]


def one(A, O, kind, seed, steps):
    torch.set_num_threads(2)
    path = O / f"{kind}{seed}.npz"
    if path.exists():
        return f"{kind}{seed} there"
    ids = [np.load(A / f"bank_n4_96/{s}_ids.npy", allow_pickle=True).astype(str) for s in SPLITS]
    if not np.array_equal(np.load(O / "ids.npy").astype(str), np.concatenate(ids)):
        raise SystemExit("R1 FAILS: other people than stage 384's, or another order")
    banks = [[np.load(A / f"bank_n4_96/{s}_{v}.npy", mmap_mode="r") for s in SPLITS] for v in VIEWS]
    edge, w8 = banks[0][0].shape[-1], shares(np.load(A / "stage212/parcels212.npz")["GEO256"])
    p8, code = [], []
    for v, w in enumerate(weights(A, kind, seed, steps, edge)):
        net = warm.FlatEncoder(1, edge, 512).net.eval()
        net.load_state_dict(w)
        a, b = [], []
        with torch.no_grad():
            for x in banks[v]:
                for i in range(0, len(x), BATCH):
                    eight = net[:4](torch.from_numpy(np.asarray(x[i : i + BATCH], np.float32))[:, None])
                    a.append((eight.flatten(2) @ w8.T).transpose(1, 2).flatten(1).numpy()), b.append(net[4:](eight).numpy())
        p8.append(np.concatenate(a)), code.append(np.concatenate(b))
    p8, code = np.stack(p8), np.stack(code)
    if not (np.isfinite(p8).all() and np.isfinite(code).all()) or np.array_equal(p8[0], p8[1]):
        raise SystemExit(f"R1 FAILS: {kind}{seed} is not finite, or the same for both scans")
    said = ""
    if kind in SAVED:
        run, part = RUNS[kind]
        with np.load(A / SAVED[kind] / "exports" / f"{run.format(seed)}_step{int(steps * part):05d}.npz") as d:
            if not np.array_equal(np.concatenate([d[f"ids_{s}"].astype(str) for s in SPLITS]), np.concatenate(ids)):
                raise SystemExit(f"R1 FAILS: the saved code of {kind}{seed} is of other people")
            old = np.concatenate([d[f"code_{s}"] for s in SPLITS], axis=1)
        gap = float((np.abs(code - old) / np.maximum(old.std(1, keepdims=True), 1e-12)).max())
        if not gap <= TOL:
            raise SystemExit(f"R1 FAILS: {kind}{seed} gives its saved code only within {gap:.1e} of a unit's spread")
        code, said = old, f"saved code within {gap:.1e}"
    if kind == "u":
        n = len(ids[0])
        x, y = (z[n : n + len(ids[1])].astype(np.float64) for z in code)
        r = float(np.nanmean(np.abs(((x - x.mean(0)) * (y - y.mean(0))).mean(0) / (x.std(0) * y.std(0)))))
        logged = [json.loads((A / "runs" / RUNS[k][0].format(seed) / "report.json").read_text())["history"][0] for k in "sq"]
        off = max(abs(r - h["heldout"]["cross_view_code_r"]) for h in logged)
        if any(h["step"] != 0 for h in logged) or not off <= START:
            raise SystemExit(f"R1 FAILS: the rebuilt start of seed {seed} matches its scans at {r:.4f}, {off:.1e} from the logged number")
        said = f"start's match within {off:.1e}"
    new = path.with_name(f".{path.name}.new.npz")
    np.savez(new, p8=p8, code=code)
    new.rename(path)
    return f"{kind}{seed} {said}"


if __name__ == "__main__":
    from joblib import Parallel, delayed

    import export432 as me

    q = argparse.ArgumentParser()
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--out", type=Path, required=True)
    q.add_argument("--jobs", type=int, default=8)
    q.add_argument("--steps", type=int, default=20000)
    a = q.parse_args()
    if not (a.out / "ids.npy").exists():
        np.save(a.out / "ids.npy", np.load(a.adni / "stage384/ids.npy").astype(str))
    for line in Parallel(n_jobs=a.jobs)(delayed(me.one)(a.adni, a.out, k, s, a.steps) for k in (*RUNS, "u") for s in SEEDS):
        print(line, flush=True)
    print("EXPORT COMPLETE", flush=True)
