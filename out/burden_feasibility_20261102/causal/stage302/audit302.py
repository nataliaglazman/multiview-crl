"""Stage 302: are the test's 30 runs, the added arm's 10 and their readings in order? A check from the raw files; no rule
reads it.

    ~/miniconda3/envs/monai_env/bin/python causal/stage302/audit302.py        (from anywhere; read-only; about a minute)

(1) Each run's recorded arguments differ from stage 277's E10 run only in the bank, width, seed, neighbours, kept
checkpoints and output, with the values its name says; (2) its log holds 400 loss lines and 11 evaluations in order, all
finite, and DONE; the batches are what the arm says (the neighbourhoods' spread is 1 for random batches, below 1 else);
(3) the 40 models differ from each other and each equals its own checkpoint at step 20,000; (4) each bundle comes from
its run, with rung A's test subjects, and no unit is dead; the two region arms start from the same untrained codes, and
so do the two whole-brain arms;
(5) the spot's own part read again with a reader written here (kernel ridge, own folds and settings, no code of the
study's); (6) rule R3's numbers again from the raw fits. Exits 1 on a fault.
"""

import hashlib
import json
import math
import os
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent
D = S.parents[1]
ROOT = D.parents[1]
STEM = "ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302a"
ARMS = {"w": (f"{STEM}_codebatch_predict0_c11_20k", "11", "31", ""),
        "rn": (f"{STEM}_cube_codebatch_predict0_c8_20k", "8", "31", "_cube"),
        "rr": (f"{STEM}_cube_nb1999_codebatch_predict0_c8_20k", "8", "1999", "_cube"),
        "wr": (f"{STEM}_nb1999_codebatch_predict0_c11_20k", "11", "1999", "")}
RANDOM = ("rr", "wr")
SEEDS = range(6, 16)
RUNS = {(arm, s): f"{ARMS[arm][0]}_s{s}" for arm in ARMS for s in SEEDS}
LOSS = re.compile(r"step +(\d+) global (\S+) [0-9.]+s/step$")
SPREAD = re.compile(r"step +(\d+) code neighbourhoods rebuilt, spread \{'anatomy': ([0-9.]+), 'lesion_position': ([0-9.]+), 'burden': ([0-9.]+)\}")
BAD = Counter()


def say(what, faults, note=""):
    BAD[what] = len(faults)
    print(f"{'ok   ' if not faults else 'FAULT'} {what}{note}" + ("" if not faults else ": " + ", ".join(map(str, faults[:4]))), flush=True)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def arguments():
    reference = json.loads((D / "runs" / "ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_codebatch_predict0_c10_20k_s66" / "report.json").read_text())["args"]
    faults, differ = [], Counter()
    for (arm, seed), name in RUNS.items():
        got = json.loads((D / "runs" / name / "report.json").read_text())["args"]
        keys = {k for k in set(got) | set(reference) if got.get(k) != reference.get(k)}
        differ.update(f"{arm}:{k}" for k in keys)
        _, units, neighbours, masked = ARMS[arm]
        want = {"content_units": units, "code_neighbours": neighbours, "seed": str(seed),
                "bank": f"{D.relative_to(ROOT)}/bank_causal_nofield_fixedpos_s302a{masked}"}
        if any(str(got.get(k)) != v for k, v in want.items()):
            faults.append(name)
    allowed = {"content_units", "code_neighbours", "seed", "bank", "out", "keep_checkpoints"}
    extra = sorted({k for k in differ if k.split(":")[1] not in allowed})
    say("arguments: bank, width, seed and neighbours are what the name says", faults)
    say("arguments: nothing else differs from stage 277's E10 run", extra)


def logs():
    faults, wrong, ends = [], [], {}
    for (arm, seed), name in RUNS.items():
        lines = (D / "logs" / f"{name}.log").read_bytes().replace(b"\0", b"").decode().splitlines()
        loss = [(int(m[1]), float(m[2])) for m in map(LOSS.match, lines) if m]
        evals = [int(m[1]) for m in (re.match(r"step +(\d+) code volume ", line) for line in lines) if m]
        if not ([s for s, _ in loss] == list(range(50, 20001, 50)) and evals == list(range(0, 20001, 2000))
                and all(math.isfinite(v) for _, v in loss) and lines[-1] == "DONE" and sum(l == "DONE" for l in lines) == 1):
            faults.append(name)
            continue
        ends.setdefault(arm, []).append((loss[0][1], loss[-1][1]))
        spread = [min(map(float, m.groups()[1:])) for m in map(SPREAD.match, lines) if m]
        if len(spread) != 40 or (min(spread) == 1.0) != (arm in RANDOM):
            wrong.append(f"{name} ({len(spread)}, {min(spread)})")
    say("training logs: 400 loss lines, 11 evaluations, in order, finite, one DONE", faults)
    say("batches: random in Rr and Wr, neighbours in W and Rn (40 rebuilds each)", wrong)
    for arm, v in ends.items():
        ratio = [b / a for a, b in v]
        print(f"      {arm}: loss at step 50 {np.mean([a for a, _ in v]):.2f}, at step 20,000 {np.mean([b for _, b in v]):.2f}; ratio {min(ratio):.2f}-{max(ratio):.2f}")


def models():
    import torch

    seen, faults = {}, []
    for name in RUNS.values():
        path = D / "runs" / name
        a, b = (torch.load(path / f, map_location="cpu", weights_only=False) for f in ("model.pt", "model_20000.pt"))
        a, b = (x.get("model", x) if isinstance(x, dict) else x for x in (a, b))
        flat = {k: v for k, v in a.items() if hasattr(v, "shape")}
        if not flat or any(k not in b or not torch.equal(v, b[k]) for k, v in flat.items()):
            faults.append(name)
        if any(not torch.isfinite(v).all() for v in flat.values() if v.is_floating_point()):
            faults.append(name + " (not finite)")
        seen.setdefault(sha(path / "model.pt"), []).append(name)
    say("models: each equals its checkpoint at step 20,000, all finite", faults)
    say(f"models: {len(RUNS)} different ones", [v for v in seen.values() if len(v) > 1], f" ({len(seen)})")


def load(name, floor=False):
    with np.load(S / "bundles" / f"{name}{'.floor' if floor else ''}.npz", allow_pickle=True) as d:
        return {k: d[k] for k in d.files}


def bundles():
    test = D / "bank_causal_nofield_fixedpos_s302a"
    faults, first = [], None
    for (arm, seed), name in RUNS.items():
        d = load(name)
        meta = json.loads(str(d["meta"]))
        first = first or d
        if not (Path(meta["source_run"]).name == name and meta["step"] == 20000 and not meta["untrained"]
                and np.array_equal(d["z_own"], first["z_own"]) and np.array_equal(d["causal_adj"], first["causal_adj"])
                and all(d[k].shape == (1000, int(ARMS[arm][1])) and np.isfinite(d[k]).all() and d[k].std(0).min() > 1e-4 for k in ("emb_view1", "emb_view2"))):
            faults.append(name)
    say("bundles: own run, step 20,000, the same subjects, no dead unit", faults)
    z, own = first["z_content"], first["z_own"]
    say("the spot's value is 0.6 brain + 0.8 own part; the graph has brain -> spot",
        [] if np.allclose(z[:, 3], 0.6 * z[:, 0] + 0.8 * own[:, 3], atol=1e-5) and first["causal_adj"][0, 3] else ["no"], f" (bank files: {len(list(test.iterdir()))})")
    for a, b in (("rn", "rr"), ("w", "wr")):
        say(f"{a.capitalize()} and {b.capitalize()} start from the same untrained codes",
            [s for s in SEEDS if not all(np.array_equal(load(RUNS[a, s], True)[k], load(RUNS[b, s], True)[k]) for k in ("emb_view1", "emb_view2"))])


def ridge(x, y, folds=5):
    """Kernel ridge, five folds drawn here, bandwidth and penalty chosen on a fifth of each training part."""
    x = (x - x.mean(0)) / x.std(0)
    d = np.square(x[:, None] - x[None]).sum(-1) if len(x) <= 1000 else None
    base, order, pred = np.median(d), np.random.default_rng(11).permutation(len(y)), np.zeros(len(y))
    for part in np.array_split(order, folds):
        train = np.setdiff1d(order, part)
        rng = np.random.default_rng(len(part)).permutation(train)
        val, fit = rng[:len(rng) // 5], rng[len(rng) // 5:]
        best = (np.inf,)
        for width in (0.5, 1.0, 2.0, 4.0):
            k = np.exp(-d / (width * base))
            for lam in (1e-3, 1e-2, 1e-1, 1.0):
                w = np.linalg.solve(k[np.ix_(fit, fit)] + lam * np.eye(len(fit)), y[fit] - y[fit].mean())
                err = np.mean((y[val] - y[fit].mean() - k[np.ix_(val, fit)] @ w) ** 2)
                best = min(best, (err, width, lam))
        k = np.exp(-d / (best[1] * base))
        w = np.linalg.solve(k[np.ix_(train, train)] + best[2] * np.eye(len(train)), y[train] - y[train].mean())
        pred[part] = y[train].mean() + k[np.ix_(part, train)] @ w
    return 1 - np.mean((y - pred) ** 2) / np.var(y)


def free():
    """A pool's workers can start pinned to one or two CPUs on this machine; let each run anywhere."""
    os.sched_setaffinity(0, range(os.cpu_count()))


def _read(job):
    label, x, y = job
    return label, ridge(x, y)


def second_reader():
    from concurrent.futures import ProcessPoolExecutor

    rows = {k: v for f in ("scores.json", "scores_wr.json") for k, v in json.loads((S / "run" / f).read_text())["rows"].items()}
    jobs = []
    for (arm, seed), name in RUNS.items():
        d = load(name)
        y = d["z_own"][:, 3].astype(float)
        for view in ("emb_view1", "emb_view2"):
            x = d[view].astype(float)
            jobs.append(((arm, seed), x, y))
            if arm in RANDOM:
                jobs.append(((f"{arm} + true brain", seed), np.c_[x, d["z_content"][:, 0]], y))
    out = {}
    with ProcessPoolExecutor(6, initializer=free) as pool:
        for label, r in pool.map(_read, jobs):
            out[label] = min(r, out.get(label, np.inf))
    differ = []
    for arm in ARMS:
        mine = np.array([out[arm, s] for s in SEEDS])
        theirs = np.array([min(rows[f"{arm}_s{s}"][view]["r2"][rows[f"{arm}_s{s}"]["names"].index("spot")] for view in ("T1", "FLAIR")) for s in SEEDS])
        print(f"      {arm}: the spot's own part, my reader {' '.join(f'{v:.2f}' for v in mine)}; at .40 or more {int((mine >= .4).sum())}")
        print(f"          the study's reader, same seeds           {' '.join(f'{v:.2f}' for v in theirs)}; largest gap {np.abs(mine - theirs).max():.2f}")
        if int((mine >= .4).sum()) != int((theirs >= .4).sum()):
            differ.append(f"{arm} {int((mine >= .4).sum())} against {int((theirs >= .4).sum())}")
    for arm in RANDOM:
        beside = np.array([out[f"{arm} + true brain", s] for s in SEEDS])
        print(f"      {arm} with the true brain value beside it: {' '.join(f'{v:.2f}' for v in beside)}; at .40 or more {int((beside >= .4).sum())}")
    print("ok    a second reader counts the same codes" if not differ else "note  a second reader counts otherwise: " + "; ".join(differ))


def effect():
    raw = {partner: fits(folder, partner) for partner, folder in (("Rr", S / "run"), ("Wr", S / "run" / "wr"))}
    say("R3: W alone is the same fits in both files",
        [k for k in raw["Rr"] if k[1] == "alone" and np.abs(raw["Rr"][k] - raw["Wr"][k]).max() > 1e-9])
    for view in ("T1", "FLAIR"):
        gap = raw["Wr"]["on", "joined", view] - raw["Rr"]["on", "joined", view]
        print(f"      {view}: bias of W + Wr minus bias of W + Rr, by seed {' '.join(f'{v:+.3f}' for v in gap.mean(1))}; mean {gap.mean():+.4f}")


def fits(folder, partner):
    import csv

    errors = {}
    with (folder / "effect_fits.csv").open() as f:
        for r in csv.DictReader(f):
            errors.setdefault((r["condition"], r["kind"], r["view"]), {})[int(r["seed"]), int(r["task"])] = float(r["error"])
    grid = {k: np.array([[v[s, t] for t in range(100)] for s in SEEDS]) for k, v in errors.items()}
    report = json.loads((folder / "effect.json").read_text())["views"]
    faults = []
    for view in ("T1", "FLAIR"):
        for kind in ("joined", "shuffled", "given"):
            on, off = (grid[c, "alone", view] - grid[c, kind, view] for c in ("on", "off"))
            for key, x in (("C_on", on), ("C_off", off), ("D", on - off)):
                if abs(x.mean() - report[view][kind][key][0]) > 1e-9:
                    faults.append(f"{view} {kind} {key}")
            if kind == "joined":
                d = (on - off).mean(1)
                top = (grid["on", "alone", view] - grid["on", "given", view] - grid["off", "alone", view] + grid["off", "given", view]).mean()
                print(f"      W + {partner}, {view}: D by seed {' '.join(f'{v:+.3f}' for v in d)}; mean {d.mean():+.4f}, {d.mean() / top:.0%} of what the true spot removes")
    say(f"R3 with {partner}: every mean again from the raw fits", faults, f" ({sum(v.size for v in grid.values())} fits, all finite: {all(np.isfinite(v).all() for v in grid.values())})")
    return grid


if __name__ == "__main__":
    for step in (arguments, logs, models, bundles, effect, second_reader):
        step()
    sys.exit(1 if sum(BAD.values()) else 0)
