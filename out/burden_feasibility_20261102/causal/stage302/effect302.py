"""Stage 302, rule R3 (rules in causal/stage302/NOTES.md, written 21 Dec 23:58): does adding the region's code to the
whole-brain code remove the treatment-effect bias that the missed spot causes?

Stage 298's task, estimator and folds, unchanged (score298.paired_task, score298.fit): 100 tasks, true effect 1, the
spot on (a confounder) and off, on this bank's eight factors with the spot's VALUE as the fourth. For each seed and
view the adjustment set is the task's own covariates plus one of

    alone     the W code
    joined    the W code and the same seed's region code
    shuffled  the same, with the region code's subject rows shuffled (R3's control; one fixed shuffle a seed)
    given     the W code with the true spot value beside it (diagnostic; stage 298's "given")

Bias is the mean estimate minus 1. Per view: C_on = bias(alone) - bias(joined) with the spot on, C_off with it off,
D = C_on - C_off, each with stage 298's paired bootstrap (10,000 draws over the seeds and the tasks), seed 302.
The gate is stage 298's sensitivity check on the true factors (score298.sensitivity).

One thing the rules left open is fixed here, before any test run finished: the estimator gives every code column
one shared scale, so two codes set side by side would be weighted by their raw sizes. Each code is therefore first
divided by its own root-mean-square column SD (a single number per code, from all 1,000 test subjects, no labels).
For the W code alone this changes nothing.

test302.py calls run(); nothing here names a verdict. Needs the repository root on the path.
"""

import csv
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent
D = S.parents[1]
ROOT = D.parents[1]

VIEWS = (("T1", "emb_view1"), ("FLAIR", "emb_view2"))
KINDS = ("alone", "joined", "shuffled", "given")
CONDITIONS = ("on", "off")
BOOT_SEED, DRAWS = 302, 10000


def stage298():
    for path in (str(ROOT), str(D / "causal" / "stage298")):
        if path not in sys.path:
            sys.path.insert(0, path)
    import score298

    return score298


def weights(n_seeds, n_tasks, seed=BOOT_SEED, draws=DRAWS):
    """score298.weights with this stage's seed: per draw, how often each seed and each task is drawn (as shares)."""
    rng = np.random.default_rng(seed)
    pairs = [(rng.integers(n_seeds, size=n_seeds), rng.integers(n_tasks, size=n_tasks)) for _ in range(draws)]
    return tuple(np.array([np.bincount(p[i], minlength=n) for p in pairs]) / n for i, n in enumerate((n_seeds, n_tasks)))


def interval(x, boot):
    """score298.interval for any size: the mean and the 2.5 and 97.5 percentiles over the paired draws."""
    runs, tasks = boot
    x = np.asarray(x, dtype=float)
    draws = tasks @ x if x.ndim == 1 else ((runs @ x) * tasks).sum(axis=1)
    return [float(x.mean()), *(float(v) for v in np.percentile(draws, [2.5, 97.5]))]


def block(code):
    """A code divided by its root-mean-square column SD: one number, so its columns keep their relative sizes."""
    code = np.asarray(code, dtype=float)
    scale = float(np.sqrt(np.mean(code.std(axis=0) ** 2)))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("a code without spread")
    return code / scale


def load(whole, region, names):
    """whole, region: seed -> bundle path. Returns the factors (the spot's value in its column) and each seed's and
    view's two codes. Every bundle must hold the same test subjects."""
    z = own = None
    codes = {}
    for seed in sorted(whole):
        pair = []
        for path in (whole[seed], region[seed]):
            with np.load(path, allow_pickle=True) as b:
                meta = json.loads(str(b["meta"]))
                if meta["content_factor_names"] != names or meta.get("untrained"):
                    raise ValueError(f"{path}: not a trained bundle of this stage's eight factors")
                if z is None:
                    z, own = np.asarray(b["z_content"], dtype=float), np.asarray(b["z_own"], dtype=float)
                if not (np.array_equal(b["z_content"], z.astype(np.float32)) and np.array_equal(b["z_own"], own.astype(np.float32))):
                    raise ValueError(f"{path}: other test subjects")
                pair.append({view: np.asarray(b[key], dtype=float) for view, key in VIEWS})
        for view, _ in VIEWS:
            codes[seed, view] = pair[0][view], pair[1][view]
    return z, codes


def designs(z, codes, j):
    """(seed, view) -> kind -> (columns that follow the task's covariates, how many of them are tabular)."""
    out = {}
    for (seed, view), (w, r) in codes.items():
        bw, br = block(w), block(r)
        order = np.random.default_rng(BOOT_SEED + seed).permutation(len(br))
        out[seed, view] = {"alone": (bw, 0), "joined": (np.c_[bw, br], 0), "shuffled": (np.c_[bw, br[order]], 0),
                           "given": (np.c_[z[:, j], bw], 1)}
    return out


def _task(task):
    rows = []
    for key, (w, a, y) in STUDIES[task].items():
        for (seed, view), cell in DESIGNS.items():
            for kind, (x, tabular) in cell.items():
                error, clipped = S8.fit(a, y, np.c_[w, x], FOLDS, w.shape[1] + tabular)
                rows.append((key, kind, seed, view, task, error, clipped))
    return rows


def summary(errors, boot, views=tuple(v for v, _ in VIEWS)):
    """errors: (condition, kind, view) -> seeds x tasks. Per view: each bias, and C_on, C_off and D for the joined,
    the shuffled and the given set, each as [mean, low, high]."""
    out = {}
    for view in views:
        cell = {"bias": {c: {k: float(errors[c, k, view].mean()) for k in KINDS} for c in CONDITIONS}}
        for kind in KINDS[1:]:
            gain = {c: errors[c, "alone", view] - errors[c, kind, view] for c in CONDITIONS}
            cell[kind] = {"C_on": interval(gain["on"], boot), "C_off": interval(gain["off"], boot),
                          "D": interval(gain["on"] - gain["off"], boot)}
        out[view] = cell
    return out


def _pool(z, workers):
    """The workers, forked after stage 298's globals are set: they read them as its own ("controls" mode is its
    sensitivity gate on the true factors)."""
    S8.z, S8.folds, S8.studies, S8.mode = z, FOLDS, STUDIES, "controls"
    return mp.get_context("fork").Pool(workers)


def _gate(pool, tasks, out):
    """Stage 298's sensitivity gate on the true factors, with this stage's bootstrap seed."""
    controls = {}
    with (out / "effect_controls.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["condition", "arm", "task", "error", "clipped"])
        for rows in pool.imap(S8.score_task, range(tasks)):
            writer.writerows(rows)
            for key, arm, _, error, clipped in rows:
                controls.setdefault((key, arm), []).append((error, clipped))
    controls = {k: np.asarray(v) for k, v in controls.items()}
    if tasks != 100:
        return {"passes": None, "text": f"not read: {tasks} tasks, the gate needs 100\n"}
    passed, text = S8.sensitivity(controls, weights(10, 100))
    return {"passes": bool(passed), "text": text}


def gate_only(bundle, out, workers=6):
    """The gate alone, from one bundle's factors (no code is read)."""
    from sklearn.model_selection import KFold
    from threadpoolctl import threadpool_limits

    global S8, STUDIES, FOLDS
    S8 = stage298()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with np.load(bundle, allow_pickle=True) as b:
        if json.loads(str(b["meta"]))["content_factor_names"] != S8.NAMES:
            raise ValueError(f"{bundle}: not this stage's eight factors")
        z = np.asarray(b["z_content"], dtype=float)
    FOLDS = tuple(KFold(5, shuffle=True, random_state=0).split(z))
    STUDIES = [S8.paired_task(z, task, FOLDS) for task in range(100)]
    with threadpool_limits(limits=1), _pool(z, workers) as pool:
        return _gate(pool, 100, out)


def run(whole, region, out, workers=6, tasks=100):
    """Runs stage 298's sensitivity gate and the four adjustment sets. Returns the report and writes
    out/effect_controls.csv, effect_fits.csv and effect.json."""
    from sklearn.model_selection import KFold
    from threadpoolctl import threadpool_limits

    global S8, STUDIES, FOLDS, DESIGNS
    S8 = stage298()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    z, codes = load(whole, region, S8.NAMES)
    j, seeds = S8.J, sorted(whole)
    link = float(np.corrcoef(z[:, j], z[:, 0])[0, 1])
    if not 0.5 < link < 0.7:
        raise ValueError(f"the spot's column correlates {link:.2f} with brain: not this stage's value")
    FOLDS = tuple(KFold(5, shuffle=True, random_state=0).split(z))
    STUDIES = [S8.paired_task(z, task, FOLDS) for task in range(tasks)]
    DESIGNS = designs(z, codes, j)
    start = time.monotonic()
    report = {"tasks": tasks, "seeds": seeds, "spot_brain_correlation": link, "boot_seed": BOOT_SEED,
              "units": {"whole": int(codes[seeds[0], "T1"][0].shape[1]), "region": int(codes[seeds[0], "T1"][1].shape[1])}}
    with threadpool_limits(limits=1), _pool(z, workers) as pool:
        report["gate"] = _gate(pool, tasks, out)
        print(report["gate"]["text"], flush=True)
        values = {}
        with (out / "effect_fits.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["condition", "kind", "seed", "view", "task", "error", "clipped"])
            for count, rows in enumerate(pool.imap(_task, range(tasks)), 1):
                writer.writerows(rows)
                for key, kind, seed, view, task, error, _ in rows:
                    values.setdefault((key, kind, view), {})[seed, task] = error
                if count % 10 == 0:
                    print(f"effect {count} / {tasks} tasks {time.monotonic() - start:.0f} s", flush=True)
    errors = {k: np.array([[cell[seed, task] for task in range(tasks)] for seed in seeds]) for k, cell in values.items()}
    report["views"] = summary(errors, weights(len(seeds), tasks))
    report["seconds"] = round(time.monotonic() - start, 1)
    (out / "effect.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


if __name__ == "__main__":
    # python causal/stage302/effect302.py gate BUNDLE OUT   (the sensitivity gate alone, on the bundle's factors)
    if len(sys.argv) != 4 or sys.argv[1] != "gate":
        raise SystemExit("usage: effect302.py gate BUNDLE OUT")
    cell = gate_only(sys.argv[2], sys.argv[3])
    print(cell["text"] + ("the gate passes" if cell["passes"] else "THE GATE FAILS"))
