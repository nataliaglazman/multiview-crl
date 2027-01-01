"""Stage 353 (rules: causal/stage353/NOTES.md): the tuning scans, the check of each new run, and the choice of a set-up. Prints and writes group numbers only; the list of
the 180 people stays in the cluster folder of the tuning scans.

  python tune353.py prep BANK OUT_BANK INPUT_FLAGS                                                    # cluster, CPU
  python tune353.py run REPORT LOG Q_REPORT ROUND ARM SEED STEPS EVERY OUT.json                       # inside the training job
  python tune353.py people EXPORT.npz ROUND BANK                                                      # inside the training job
  python tune353.py choose OUT.json --curves DIR --exports A.npz B.npz C.npz --measures F INPUT_FLAGS # cluster, CPU
"""
import argparse
import json
import math
import re
import shutil
import sys
from pathlib import Path

import numpy as np

DRAW, SEED, INTO, NEAR, TIE, START, HALF = 180, 353, {"val": 120, "test": 60}, 0.80, 0.002, 0.002, 0.5
WANT = {"people": 710, "train": 1121}  # the people with usable FreeSurfer rows, and all training people
ARMS = {"A": {}, "B": {"uniform": "True", "code_batches": "0", "code_neighbours": "None"}, "C": {"uniform": "True", "code_batches": "0", "code_neighbours": "None", "lr": "0.0003"}}
HOWS = ("T1", "FLAIR", "both")


def ids_of(bank, split):
    return np.load(Path(bank) / f"{split}_ids.npy", allow_pickle=True).astype(str)


def flagged(p):
    import both304 as B

    for flag in B.FLAGS:
        p.add_argument(flag, required=True)
    return p


# --- the tuning scans ------------------------------------------------------------------------------------------------


def draw(rows, n):
    """Which rows of the training people are left out: DRAW of `rows`, put in the new bank's validation and test parts."""
    order = np.random.default_rng(SEED).permutation(rows)[:DRAW]
    val, test = np.sort(order[: INTO["val"]]), np.sort(order[INTO["val"] :])
    return np.setdiff1d(np.arange(n), order), val, test


def closest(bank, left):
    """Pairs of training people whose T1s correlate at NEAR or more (stage 276's rule): how many, how many the draw splits, and the largest r."""
    x = np.load(Path(bank) / "train_t1.npy", mmap_mode="r")
    mask = sum((np.asarray(x[s : s + 64]) != 0).sum(0) for s in range(0, len(x), 64)) >= 0.5 * len(x)
    z = np.empty((len(x), int(mask.sum())), np.float32)
    for i in range(len(x)):
        v = np.asarray(x[i], np.float32)[mask]
        v -= v.mean()
        z[i] = v / max(float(np.linalg.norm(v)), 1e-12)
    r = z @ z.T
    np.fill_diagonal(r, -np.inf)
    i, j = np.nonzero(np.triu(r >= NEAR, 1))
    side = np.zeros(len(x), bool)
    side[left] = True
    return len(i), int((side[i] != side[j]).sum()), float(r.max())


def prep(argv):
    import both304 as B

    p = argparse.ArgumentParser()
    p.add_argument("bank"), p.add_argument("out")
    a = flagged(p).parse_args(argv)
    bank, out = Path(a.bank), Path(a.out)
    ids = {s: ids_of(bank, s) for s in ("train", "val", "test")}
    everyone = np.concatenate(list(ids.values()))
    if len(set(everyone.tolist())) != len(everyone):
        sys.exit("a person has several rows")
    n = len(ids["train"])
    names, rows, *_ = B.table("whole", (ids["train"], np.concatenate([ids["val"], ids["test"]])), a)
    rows = np.sort(rows[rows < n])
    if (n, len(rows)) != (WANT["train"], WANT["people"]):
        sys.exit(f"{n} training people, {len(rows)} with usable FreeSurfer rows")
    keep, val, test = draw(rows, n)
    left = np.concatenate([val, test])
    pairs, split, largest = closest(bank, left)
    if split:
        sys.exit(f"the draw splits {split} of {pairs} near-twin pairs")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for name, take in (("train", keep), ("val", val), ("test", test)):
        for view in ("t1", "flair"):
            src = np.load(bank / f"train_{view}.npy", mmap_mode="r")
            dst = np.lib.format.open_memmap(out / f"{name}_{view}.npy", "w+", src.dtype, (len(take), *src.shape[1:]))
            for i, k in enumerate(take):
                dst[i] = src[k]
            dst.flush()
            back = np.load(out / f"{name}_{view}.npy", mmap_mode="r")
            if not all(np.array_equal(back[i], src[take[i]]) for i in range(len(take))):
                sys.exit(f"{name} {view}: the copy differs")
        np.save(out / f"{name}_ids.npy", np.load(bank / "train_ids.npy", allow_pickle=True)[take])
    # the measures of the choice, on the new bank's people
    t = [ids_of(out, s) for s in ("train", "val", "test")]
    got = B.table("whole", (t[0], np.concatenate(t[1:])), a)
    held = int((got[1] >= len(t[0])).sum())
    if (len(got[1]), held) != (len(rows), DRAW) or not set(got[0]) >= set(names) or set(np.concatenate(t)) != set(ids["train"]):
        sys.exit(f"the choice's table has {len(got[1])} people, {held} of them left out")
    others = set(ids["val"]) | set(ids["test"])
    if others & set(np.concatenate(t).tolist()):
        sys.exit("a test person is in the tuning scans")
    (out / "bank_meta.json").write_text(json.dumps({"made by": "stage 353, tune353.py prep", "from": str(bank), "seed": SEED, "parts": {s: len(x) for s, x in zip(("train", "val", "test"), t)}}))
    print(f"PREP trained on {len(t[0])}, left out {len(t[1])} + {len(t[2])}; near-twin pairs among the training people {pairs}, split {split}, largest r {largest:.3f}")


# --- the check of a run ----------------------------------------------------------------------------------------------


def run(report, log, partner, turn, arm, seed, steps, every, out):
    steps, every = int(steps), int(every)
    mine, q = (json.loads(Path(f).read_text()) for f in (report, partner))
    a, b = mine["args"], q["args"]
    want = {**b, **ARMS[arm], "out": a["out"], "steps": str(steps), "every": str(every), "bank": a["bank"]}
    wrong = {k: (a.get(k), want.get(k)) for k in sorted(set(a) | set(want)) if a.get(k) != want.get(k)}
    bank = "s353_tune" if turn == "tune" else Path(b["bank"]).name
    if wrong or b["recon_only"] != "True" or a["seed"] != seed or Path(a["bank"]).name != bank:
        sys.exit(f"the run differs from Q in more than its set-up: {wrong}, seed {a['seed']}, {a['bank']}")
    rows = mine["history"]
    if [r["step"] for r in rows] != list(range(0, steps + 1, every)) or not all(math.isfinite(r["heldout_recon"]) for r in rows):
        sys.exit(f"evaluations at {[r['step'] for r in rows]}, or a loss that is not finite")
    start = [x["history"][0]["heldout"]["heldout_loss"] for x in (mine, q)]
    if turn == "final" and abs(start[0] - start[1]) > START:
        sys.exit(f"the run does not start as Q does: held-out matching loss {start[0]:.4f} and {start[1]:.4f}")
    text = Path(log).read_text(errors="replace")
    train = {int(m[1]): float(m[2]) for m in re.finditer(r"^step +(\d+) global [0-9.eE+-]+ recon ([0-9.eE+-]+)", text, re.M)}
    if 50 not in train or steps not in train:
        sys.exit("a line of the training loss is missing")
    if not train[steps] <= train[50] * HALF:
        sys.exit(f"the training loss does not halve: {train[50]:.3f} at step 50, {train[steps]:.3f} at the end")
    if ("learning rate 0.0003 (stage 353)" in text) != (arm == "C"):
        sys.exit("the learning rate is not the set-up's")
    Path(out).write_text(json.dumps({"arm": arm, "seed": int(seed), "curve": {str(r["step"]): r["heldout_recon"] for r in rows}, "training": {"first": train[50], "last": train[steps]},
                                     "trained": {str(k): v for k, v in train.items() if k % every == 0}, "start": start}, indent=1))
    print(f"set-up {arm}, seed {seed}: rebuild loss in training {train[50]:.3f} -> {train[steps]:.3f}, held out {rows[-1]['heldout_recon']:.3f} at the end")


def people(export, turn, bank):
    """The code's people are the bank's, in its order; a tuning run trained on none of the people it left out."""
    with np.load(export) as d:
        got = {s: d[f"ids_{s}"].astype(str) for s in ("train", "val", "test")}
    if not all(np.array_equal(got[s], ids_of(bank, s)) for s in got):
        sys.exit("the code has other people than the scans")
    if turn == "tune":
        left = set(got["val"]) | set(got["test"])
        if len(left) != sum(INTO.values()) or left & set(got["train"].tolist()):
            sys.exit("a left-out person was trained on")


# --- the choice ------------------------------------------------------------------------------------------------------


def score_of(rep, rows, y, held, folds_reader):
    """One set-up's mean reading of the measures on the left-out people: {how: value}."""
    import both304 as B

    out = {}
    for h in HOWS:
        p = folds_reader(B.block(rep, h)[rows], y)
        out[h] = (1 - ((y - p)[held] ** 2).sum(0) / ((y[held] - y[held].mean(0)) ** 2).sum(0)).tolist()
    return out


def pick(scores):
    top = max(scores.values())
    return next(k for k in sorted(scores) if scores[k] >= top - TIE)


def choose(argv):
    import adni_anchors as A
    import bias304 as F
    import both304 as B
    import graph331 as G

    p = argparse.ArgumentParser()
    p.add_argument("out"), p.add_argument("--curves", required=True), p.add_argument("--exports", nargs=3, required=True), p.add_argument("--measures", required=True)
    a = flagged(p).parse_args(argv)
    curves = {k: json.loads((Path(a.curves) / f"tune_{k}.json").read_text()) for k in ARMS}
    starts = [c["start"][0] for c in curves.values()]
    if any(c["arm"] != k for k, c in curves.items()) or max(starts) - min(starts) > START:
        sys.exit(f"the three tuning runs do not start as the same network: {starts}")
    reps, ids = A.representations(dict(zip(ARMS, a.exports)), {}, [], None)
    names, rows, y, *_ = B.table("whole", ids, a)
    held, want = rows >= len(ids[0]), F.measures_of(a.measures)
    if (len(rows), int(held.sum())) != (WANT["people"], DRAW):
        sys.exit(f"{len(rows)} people, {int(held.sum())} left out")
    y = y[:, [names.index(x) for x in want]]
    y = (y - y.mean(0)) / y.std(0)
    out = {"people": [len(rows), int(held.sum())], "measures": want, "each": {k: score_of(reps[k], rows, y, held, G.read) for k in ARMS}, "curves": curves}
    mean = {k: {h: float(np.mean(v[h])) for h in HOWS} for k, v in out["each"].items()}
    out["scans"] = {k: {"one scan": (v["T1"] + v["FLAIR"]) / 2, "both scans": v["both"]} for k, v in mean.items()}
    out["score"] = {k: (v["one scan"] + v["both scans"]) / 2 for k, v in out["scans"].items()}
    if not all(math.isfinite(v) for v in out["score"].values()):
        sys.exit("a score is not finite")
    out["choice"] = pick(out["score"])
    Path(a.out).write_text(json.dumps(out))
    for k, v in out["scans"].items():
        print(f"SCORE {k}: one scan {v['one scan']:.4f}, both scans {v['both scans']:.4f}, mean {out['score'][k]:.4f}")
    print("CHOICE", out["choice"])


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    {"prep": lambda *r: prep(list(r)), "run": run, "people": people, "choose": lambda *r: choose(list(r))}[what](*rest)
