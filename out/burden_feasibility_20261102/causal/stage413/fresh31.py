"""Attempt 31a's confirmation in the new people of attempt 30 (RULES_fresh31.md).   py26.sh fresh31.py codes | read"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import fresh30 as F   # sets the paths by the same first argument

S, C, D = F.S, F.C, F.D
TASK, NONE = "_still31_secondown418_nb1999_codebatch_predict0_c512", "_nb1999_codebatch_predict0_c512"
NETS = {**{f"31a {s}": (F.RUN.format(TASK, s), C / f"stage418/m31/still_{s}_course.npz") for s in (6, 7, 8)}, **{f"none {s}": (F.RUN.format(NONE, s), S / f"codes/old_512_{s}_course.npz") for s in (6, 7)}}


def codes():
    import bundle277
    import torch

    warm, out = F.warm, {}
    device = warm.pick_device()
    for name, (run, saved) in NETS.items():
        _, model, pool, _, _ = bundle277.load(D / "runs" / run, device)
        state = torch.load(D / "runs" / run / "model_20000.pt", map_location="cpu")
        model.load_state_dict(state["model"]), pool.load_state_dict(state["pool"])
        made = lambda root: np.stack(warm.features(model, warm.Bank(str(root), "test", "t1_04", 1000), device, pool=pool)["code"]).astype(np.float32)
        out[name] = made(F.STORE / "old")
        with np.load(saved) as h:
            was = h["test_20000"]
        gap = float(np.abs(made(F.BANK) - was).max() / was.std())
        print(name, "old people's code against the saved one, largest gap in SD", gap, flush=True)
        if not gap < 1e-2 or not np.isfinite(out[name]).all():
            raise SystemExit("A CHECK FAILS: another network than the one that was read")
    np.savez(S / "codes/fresh31.npz", **out)
    print("CODES DONE", flush=True)


def read():
    import wide413 as W

    names, was = W.truth()
    i, own, old = names.index("spot"), F.own_parts(F.STORE / "old"), json.loads((S / "fresh30.json").read_text())["reads"]
    if not np.allclose(F.own_parts(F.BANK), was, atol=1e-4):
        raise SystemExit("A CHECK FAILS: the own parts")
    with np.load(S / "codes/fresh31.npz") as h:
        jobs = {(n, t): (h[n][v], own) for n in NETS for v, t in enumerate(F.SCANS)}
    with ProcessPoolExecutor(4) as pool:
        got = {k: np.array(r) for k, r in zip(jobs, pool.map(F.one, jobs.values()))}
    far = max(np.abs(got["31a 6", t] - old[f"attempt 31a 6 {t}"]).max() for t in F.SCANS)
    if far > 1e-3:
        raise SystemExit(f"A CHECK FAILS: seed 6 reads {far} away from before")
    got |= {("512 loudest patterns", t): np.array(old[f"512 loudest patterns {t}"]) for t in F.SCANS}
    lines = [f"seed 6 again within {far:.1e}"] + [f"{n:22s} {t:5s} " + " ".join(f"{q} {x:.3f}" for q, x in zip(names, r)) for (n, t), r in got.items()]
    mean = lambda n: (got[n, "T1"] + got[n, "FLAIR"]) / 2
    ok = []
    for s in (6, 7, 8):
        partner = np.mean([mean(f"none {k}") for k in ((6, 7) if s == 8 else (s,))], 0)
        fall, weak = np.delete(partner - mean(f"31a {s}"), i), min(got[f"31a {s}", t][i] for t in F.SCANS)
        ok.append(weak >= .40 and fall.max() <= .05)
        lines.append(f"seed {s}: weaker scan {weak:.3f}; falls of the other factors " + " ".join(f"{q} {x:+.3f}" for q, x in zip(np.delete(names, i), fall)) + (": passes" if ok[-1] else ": FAILS"))
    lines += [f"mean spot T1 {np.mean([got[f'31a {s}', 'T1'][i] for s in (6, 7, 8)]):.3f}, FLAIR {np.mean([got[f'31a {s}', 'FLAIR'][i] for s in (6, 7, 8)]):.3f}", "CONFIRMED" if all(ok) else "NOT CONFIRMED"]
    (S / "fresh31.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nREAD DONE", flush=True)


if __name__ == "__main__":
    {"codes": codes, "read": read}[sys.argv[1]]()
