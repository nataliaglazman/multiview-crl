"""Stage 398, part C: the drawn landscapes with the quiet parts turned up (rules: RULES.md).

    python land398.py zero | sizes       checks on the processor
    python land398.py dry DIR            60 steps... a rehearsal on the processor: 2 seeds, 500 steps, codes and reads written
    python land398.py train              the four settings on the card, ten runs each; only with TRAIN398=yes in the environment (Natalia's yes)
    python land398.py answer             counts and words, beside stage 341's runs of the same seeds
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

import read332 as Rd
import scenes332 as S
import scenes398 as Q
import train332 as T

H = Path(__file__).resolve().parent
RUNS, OLD = Path("/data/natalia/stage398/landscapes"), Path("/data/natalia/synthetic_banks/stage341")
SETTINGS = ("disc05", "stripes05", "disc02", "stripes02")
KEEP, PASS, STEPS = .40, 8, 50_000
READS = (0, 2000, 5000, 10000, 15000, 20000, 25000, 30000, 40000, 50000)


def zero():
    Q.EXPONENT, Q.BACK = 0., True
    ok = True
    for name in SETTINGS:
        p = S.scenes("train", 1, 0, 2000, S.SETS[name])["pictures"]
        Q.NAME["now"] = name
        q, h = Q.scenes("train", 1, 0, 2000, S.SETS[name])["pictures"], Q.held_out(name)["pictures"]
        same = torch.equal(p, q), torch.equal(h, S.held_out(name)["pictures"])
        ok &= all(same)
        print(name, "one training pool and the held-out scenes, number for number the old ones:", same, flush=True)
    print("CHECK (i), landscapes", "PASSES" if ok else "FAILS")


def sizes():
    out = {}
    for name in SETTINGS:
        faint = name[:-2]
        Q.NAME["now"] = name
        n = S.parts("example", 398, 0, 4000, dtype=torch.float64)
        x, own = S.compose(n, S.SETS[name]), (n["own"] - n["own"].mean(0)) / n["own"].std(0)
        d = x - S.compose(n, {faint: 0.})                                     # the faint layer itself: the same scene with and without it
        o, r = torch.as_tensor(own), {}
        inv = torch.linalg.inv(o.T @ o)
        for when, pics, layer in (("before", x, d), ("after", Q.linear(name, x), Q.linear(name, d, mean=False))):
            y = pics.flatten(2) - pics.flatten(2).mean(0)
            for l, look in enumerate(S.LOOKS):
                b = inv @ o.T @ y[:, l]
                rest = ((y[:, l] - o @ b) ** 2).sum() / (len(o) - 9)
                size = ((b ** 2).sum(1) - inv.diagonal() * rest).clamp_min(0).sqrt().numpy()
                k = S.FACTORS.index(faint)
                size[k] = float((inv @ o.T @ (layer[:, l].flatten(1) - layer[:, l].flatten(1).mean(0)))[k].norm())
                loud = int(np.argmax(np.where(np.arange(8) == S.FACTORS.index(faint), 0, size)))
                r[f"{look}, {when}"] = {"loudest": S.FACTORS[loud], "faint over loudest": float(size[S.FACTORS.index(faint)] / size[loud]), "faint over total": float(size[S.FACTORS.index(faint)] / (y[:, l] ** 2).sum(1).mean().sqrt())}
        out[name] = r
        print(name, json.dumps(r), flush=True)
    (H / "sizes_landscapes.json").write_text(json.dumps(out, indent=1) + "\n")


def run(root, name, seeds, steps, device):
    """train332.train with the changed pictures, then stage 332's reader and the matching of held-out scenes and training scenes."""
    T.S, T.READS, Q.NAME["now"] = Q, tuple(s for s in READS if s <= steps), name
    f = root / name
    if not (f / "run.json").exists():
        T.train(name, "match", "random", seeds, steps, f, device=device)
    if not (f / "reads.npz").exists():
        got, own = np.load(f / "run.npz"), S.held_out_parts()["own"]
        r2 = np.array([[[Rd.read(look, own, device) for look in one] for one in step] for step in got["codes"]])
        np.savez(f / "reads.npz", steps=got["steps"], r2=r2, loss=np.array([held_loss(c) for c in got["codes"]]))


def held_loss(codes):
    """The held-out loss and the share of right partners of 32: run x (loss, right), over 620 fixed groups of 32 held-out scenes (stage 387's groups)."""
    rng = np.random.default_rng(387)
    groups = np.concatenate([rng.permutation(S.HELD_OUT)[:992].reshape(31, 32) for _ in range(20)])
    c, loss, right, me = torch.as_tensor(codes), 0, 0, torch.arange(32)
    for g in groups:
        z = T.F.normalize(T.level(c[:, :, g]), dim=-1)
        alike = z[:, 0] @ z[:, 1].transpose(1, 2)
        right = right + ((alike.argmax(1) == me).float().mean(1) + (alike.argmax(2) == me).float().mean(1)) / 2
        loss = loss + T.match_loss(c[:, :, g])
    return np.c_[(loss / len(groups)).numpy(), (right / len(groups)).numpy()]


def train():
    if os.environ.get("TRAIN398") != "yes":
        sys.exit("not without Natalia's yes")
    assert "FROZEN" in (H / "frozen_at.txt").read_text() and subprocess.run(["sha256sum", "-c", "--quiet", "rules.sha256"], cwd=H).returncode == 0
    for name in SETTINGS:
        used = set(subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True, text=True).stdout.split())
        assert used <= {str(os.getpid())}, f"someone else uses the card: {used}"
        t = time.time()
        run(RUNS, name, range(1, 11), STEPS, "cuda")
        print(f"DONE {name} {time.time() - t:.0f} s", flush=True)


def answer():
    out = {}
    for name in SETTINGS:
        j = S.FACTORS.index(name[:-2])
        new, old, new_codes, old_codes = (np.load(p / g) for g in ("reads.npz", "run.npz") for p in (RUNS / name, OLD / f"match_{name}"))
        lower = lambda d, step: d["r2"][d["steps"].tolist().index(step)].min(1)             # run x factor, the lower look
        kept = lambda d, step: (lower(d, step) >= KEEP).sum(0)
        at = [s for s in READS if s in new["steps"] and s in old["steps"]]
        o = out[name] = {"kept of 10": int(kept(new, STEPS)[j]), "stage 341, as drawn": int(kept(old, STEPS)[j]), "word": "passes" if kept(new, STEPS)[j] >= PASS else "does not pass",
                         "median by step": {s: [float(np.median(lower(d, s)[:, j])) for d in (new, old)] for s in at},
                         "all factors kept of 10": {f: [int(kept(d, STEPS)[k]) for d in (new, old)] for k, f in enumerate(S.FACTORS)},
                         "all factors, median": {f: [float(np.median(lower(d, STEPS)[:, k])) for d in (new, old)] for k, f in enumerate(S.FACTORS)},
                         "held-out loss, right of 32": [np.median(held_loss(d["codes"][d["steps"].tolist().index(STEPS)]), 0).tolist() for d in (new_codes, old_codes)],
                         "training loss at the end": [float(np.median(d["losses"][:, STEPS // T.MEAN - 20:STEPS // T.MEAN].mean(1))) for d in (new_codes, old_codes)],
                         "loss at the end over at first": [float((d["losses"][:, STEPS // T.MEAN - 1] / d["losses"][:, 0]).max()) for d in (new_codes, old_codes)]}
        print(name, json.dumps(o), flush=True)
    (H / "answer_landscapes.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 3)))
    if sys.argv[1] == "dry":
        run(Path(sys.argv[2]), "disc05", range(101, 103), 500, "cpu")
        print({k: np.load(Path(sys.argv[2]) / "disc05" / k).files for k in ("run.npz", "reads.npz")}, np.load(Path(sys.argv[2]) / "disc05/run.npz")["losses"][:, [0, -1]])
    else:
        {"zero": zero, "sizes": sizes, "train": train, "answer": answer}[sys.argv[1]]()
