"""Attempt 30's confirmation in newly drawn simulated people (RULES_fresh30.md).
  python fresh30.py gate            renders the first 12 old test people again and turns up the old test scans again: both must be the saved ones
  python fresh30.py draw [WORKERS]  1,000 new people, scans as drawn and turned up -> /data/natalia/stage413_fresh/{old,new}
  py26.sh fresh30.py codes          (card) the six networks at step 20,000 and, described, attempt 31a's
  py26.sh fresh30.py read           -> fresh30.txt, fresh30.json"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent
C, D = S.parent, S.parents[1]
WHAT = sys.argv[1]
if WHAT == "codes":
    sys.path.insert(0, str(C / "stage267"))
    import warm

    assert Path(warm.__file__).parent.name == "stage267"
sys.path[:0] = [str(C / f"stage{k}") for k in ((302, 398) if WHAT in ("gate", "draw") else (277, 413, 398, 302, 296, 414, 326))]
STORE, SEED, SPOT = Path("/data/natalia/stage413_fresh"), 413030, {"gain": .4, "radius": .06, "centre": [35, 38, 38]}
OPTIONS = dict(sizes={"train": 2000, "val": 400, "test": 1000}, t1_values=[0.4], radius=None, sigma=None, nuisance=False, causal=True, field="off", gain="on", position="fixed", spot=SPOT)
VIEWS, SCANS = {"T1": "t1_04", "FLAIR": "flair"}, ("T1", "FLAIR")
BANK = D / "bank_causal_nofield_fixedpos_s302a"
RUN = "ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302a{}_20k_s{}"
NETS = {**{f"look-alikes {s}": (RUN.format("_quiet398_alike413_nb31_codebatch_predict0_c512", s), "new") for s in (6, 7, 8)}, **{f"random {s}": (RUN.format("_quiet398_nb1999_codebatch_predict0_c512", s), "new") for s in (6, 7, 8)},
        "attempt 31a 6": (RUN.format("_still31_secondown418_nb1999_codebatch_predict0_c512", 6), "old")}


def job(j):
    """As stage 385's render385.py, with stage 302's spot: only the seed of the test split's people changes, after everything else is built as for the bank."""
    import spot302 as S2

    root, start, stop, n, seed = j
    S2.configure(SPOT)
    B = S2.B
    make = B.T.make_dataset

    def patched(args, split, k):
        ds = make(args, split, 1000 if split == "test" else k)
        if split == "test" and seed is not None:
            ds._inner.seed = seed
        return ds

    B.T.make_dataset = patched
    return B.chunk((root, "test", start, stop, {**OPTIONS, "sizes": {**OPTIONS["sizes"], "test": n}}))


def render(root, n, seed, workers):
    import spot302 as S2

    root = Path(root)
    root.mkdir(parents=True)
    (root / "causal_adj.npy").write_bytes((BANK / "causal_adj.npy").read_bytes())
    S2.B.arrays(str(root), "test", n, [0.4], "w+")
    step = max(1, n // (workers * 4))
    with ProcessPoolExecutor(workers) as pool:
        for d in pool.map(job, [(str(root), s, min(s + step, n), n, seed) for s in range(0, n, step)]):
            print("done", d, flush=True)


def turn_up(root, view):
    """Stage 398's step with the patterns of the training people, nothing refitted."""
    import quiet398 as Q

    with np.load(Q.STORE / f"fit_{view}.npz") as z:
        f = {k: z[k] for k in z.files}
    raw = np.load(Path(root) / f"test_{view}.npy", mmap_mode="r")
    out = np.zeros((len(raw), 64**3), np.float16)
    for i in range(0, len(raw), 200):
        y = np.asarray(raw[i:i + 200]).reshape(-1, 64**3)
        out[i:i + 200, f["at"]] = Q.linear(f, (y[:, f["at"]].astype(np.float64) - f["mean"]).astype(np.float32))
    return out.reshape(-1, 64, 64, 64)


def gate():
    import shutil

    r = STORE / "gate"
    render(r, 12, None, 2)
    ok = {}
    for k in ("t1_04", "flair", "zc", "vox", "cells"):
        ok[k] = bool(np.array_equal(np.load(r / f"test_{k}.npy"), np.load(BANK / f"test_{k}.npy", mmap_mode="r")[:12]))
    for v in VIEWS.values():
        ok[f"turned up {v}"] = bool(np.array_equal(turn_up(BANK, v), np.load(f"{BANK}_quiet398/test_{v}.npy")))
    shutil.rmtree(r)
    print("GATE", "PASSES" if all(ok.values()) else "FAILS", ok, flush=True)


def draw(workers=3):
    render(STORE / "old", 1000, SEED, int(workers))
    (STORE / "new").mkdir()
    for v in VIEWS.values():
        np.save(STORE / f"new/test_{v}.npy", turn_up(STORE / "old", v))
    for k in ("causal_adj.npy", "test_zc.npy", "test_vox.npy", "test_cells.npy"):
        (STORE / "new" / k).write_bytes((STORE / "old" / k).read_bytes())
    old, new = (np.load(p) for p in (BANK / "test_zc.npy", STORE / "old/test_zc.npy"))
    if any(np.isin(new[:, j].round(5), np.load(BANK / f"{s}_zc.npy")[:, j].round(5)).mean() > .5 for s in ("train", "val", "test") for j in range(3)):
        raise SystemExit("these are old people")
    print("spread of the hidden factors, old and new people:", old.std(0).round(2).tolist(), new.std(0).round(2).tolist(), "\nDRAWN", flush=True)


def codes():
    import bundle277
    import torch

    device, out = warm.pick_device(), {}
    for name, (run, kind) in NETS.items():
        report, model, pool, _, _ = bundle277.load(D / "runs" / run, device)
        state = torch.load(D / "runs" / run / "model_20000.pt", map_location="cpu")
        model.load_state_dict(state["model"]), pool.load_state_dict(state["pool"])
        made = lambda root: np.stack(warm.features(model, warm.Bank(str(root), "test", "t1_04", 1000), device, pool=pool)["code"]).astype(np.float32)
        out[name] = made(STORE / kind)
        saved = {"look-alikes": S / f"codes/alikeA_512_{name[-1]}_course.npz", "random": S / f"codes/new_512_{name[-1]}_course.npz"}.get(name.split()[0], C / "stage418/m31/still_6_course.npz")
        with np.load(saved) as h:
            was = h["test_20000"]
        gap = float(np.abs(made(str(BANK) + ("_quiet398" if kind == "new" else "")) - was).max() / was.std())
        print(name, "old people's code against the saved one, largest gap in SD", gap, flush=True)
        if not gap < 1e-2 or not np.isfinite(out[name]).all():
            raise SystemExit("A CHECK FAILS: another network than the one that was read")
    np.savez(S / "codes/fresh30.npz", **out)
    print("CODES DONE", flush=True)


def one(j):
    os.sched_setaffinity(0, range(os.cpu_count()))
    import wide413 as W

    return W.read(j)


def own_parts(root):
    import causal_bundle

    z = np.load(Path(root) / "test_zc.npy").astype(np.float64)
    return np.insert(np.asarray(causal_bundle.own_noise(z, str(root), [0, 1, 2, 5, 6, 7, 8]), float), 3, z[:, 3], 1)


def read():
    import quiet398 as Q
    import wide413 as W

    names, was = W.truth()
    i, fro = names.index("spot"), own_parts(BANK)
    if not np.allclose(fro, was, atol=1e-4):
        raise SystemExit("A CHECK FAILS: the own parts are made in another way than the bundles'")
    own, jobs = own_parts(STORE / "old"), {}
    with np.load(S / "codes/fresh30.npz") as h:
        jobs |= {(n, t): (h[n][v], own) for n in NETS for v, t in enumerate(SCANS)}
    for t, view in VIEWS.items():
        with np.load(Q.STORE / f"fit_{view}.npz") as f:
            at, patterns = f["at"], f["patterns"][:512]
        y = Q.flat(STORE / "new", "test", view, at)
        x = (y - y.mean(0)) @ patterns.T
        jobs |= {(f"{k} loudest patterns", t): (x[:, :k], own) for k in (512, 128)}
    jobs["shuffled people", "T1"] = jobs["look-alikes 6", "T1"][0], own[np.random.default_rng(1).permutation(len(own))]
    with ProcessPoolExecutor(4) as pool:
        got = dict(zip(jobs, pool.map(one, jobs.values())))
    if max(got["shuffled people", "T1"]) > .05:
        raise SystemExit(f"A CHECK FAILS: shuffled people read {got['shuffled people', 'T1']}")
    lines = [f"{n:24s} {t:5s} " + " ".join(f"{q} {x:.3f}" for q, x in zip(names, r)) for (n, t), r in got.items()]
    spot = lambda n: min(got[n, t][i] for t in SCANS)
    a = [spot(f"look-alikes {s}") for s in (6, 7, 8)]
    b = [spot(f"look-alikes {s}") - spot(f"random {s}") for s in (6, 7, 8)]
    good = min(a) >= .40 and min(b) >= .10
    lines += [f"weaker scan, look-alikes {np.round(a, 3).tolist()} (.40 needed in 3 of 3); above its random-batch partner {np.round(b, 3).tolist()} (.10 needed in 3 of 3)", "CONFIRMED" if good else "NOT CONFIRMED"]
    (S / "fresh30.txt").write_text("\n".join(lines) + "\n")
    (S / "fresh30.json").write_text(json.dumps({"names": names, "reads": {" ".join(k): v for k, v in got.items()}, "confirmed": bool(good)}, indent=1))
    print("\n".join(lines) + "\nREAD DONE", flush=True)


if __name__ == "__main__":
    {"gate": gate, "draw": draw, "codes": codes, "read": read}[WHAT](*sys.argv[2:])
