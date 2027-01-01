"""Stage 326, rule 4 (causal/stage326/NOTES.md): does the regional code, set beside the whole-brain code, remove the bias that a
lost feature causes in a treatment-effect estimate? Stage 302's rule R3 (effect302.py: its kinds, bootstrap and intervals) for
either feature and for a regional code of 16 networks; the task and the joined code are power326.py's, checked before the
rules (task() equals stage 298's for the spot: test_effect326.py). Each network's code is divided by its own spread first.
"""

import csv
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import power326 as P  # noqa: E402  (puts stages 298 and 302 on the path)

E, S8 = P.E, P.S8


def designs(z, codes, j):
    """codes: (seed, view) -> (whole-brain code, the 16 regional codes). (seed, view) -> kind -> (columns, tabular ones)."""
    out = {}
    for (seed, view), (w, parts) in codes.items():
        order = np.random.default_rng(E.BOOT_SEED + seed).permutation(len(w))
        out[seed, view] = {"alone": (E.block(w), 0), "joined": (P.joined(w, parts), 0),
                           "shuffled": (P.joined(w, [p[order] for p in parts]), 0), "given": (np.c_[z[:, j], E.block(w)], 1)}
    return out


def _task(task):
    rows = []
    for key, (w, a, y) in STUDIES[task].items():
        for (seed, view), cell in DESIGNS.items():
            for kind, (x, tabular) in cell.items():
                rows.append((key, kind, seed, view, task, S8.fit(a, y, np.c_[w, x], FOLDS, w.shape[1] + tabular)[0]))
    return rows


def prepare(z, j, tasks):
    """The simulated studies in which factor j confounds or not, set as this module's and stage 298's own."""
    from sklearn.model_selection import KFold

    global STUDIES, FOLDS
    FOLDS = tuple(KFold(5, shuffle=True, random_state=0).split(z))
    STUDIES = [P.task(z, task, FOLDS, j) for task in range(tasks)]
    S8.z, S8.folds, S8.studies, S8.mode, S8.J = z, FOLDS, STUDIES, "controls", j


def check(pool, tasks):
    """Stage 298's sensitivity check on the true factors: does leaving factor j out show, and giving all eight not?"""
    controls = {}
    for rows in pool.imap(S8.score_task, range(tasks)):
        for key, arm, _, error, clipped in rows:
            controls.setdefault((key, arm), []).append((error, clipped))
    controls = {k: np.asarray(v) for k, v in controls.items()}
    passed, text = S8.sensitivity(controls, E.weights(10, 100)) if tasks == 100 else (None, f"not read: {tasks} tasks, the check needs 100\n")
    return {"passes": None if passed is None else bool(passed), "text": text}, {arm: float(controls["on", arm][:, 0].mean()) for arm in ("seven", "eight")}


def run(z, j, codes, out, workers=6, tasks=100):
    """z: people x eight factors' values; j: the lost feature. Returns effect302's report (the check, and per view the biases,
    C_on, C_off and D of the joined, shuffled and given sets); writes the fits and the report into out."""
    from threadpoolctl import threadpool_limits

    global DESIGNS
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    prepare(z, j, tasks)
    DESIGNS = designs(z, codes, j)
    seeds, values = sorted({seed for seed, _ in codes}), {}
    with threadpool_limits(limits=1), mp.get_context("fork").Pool(workers) as pool:
        gate, true = check(pool, tasks)
        with (out / "fits.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["condition", "kind", "seed", "view", "task", "error"])
            for rows in pool.imap(_task, range(tasks)):
                writer.writerows(rows)
                for key, kind, seed, view, task, error in rows:
                    values.setdefault((key, kind, view), {})[seed, task] = error
    errors = {k: np.array([[cell[s, t] for t in range(tasks)] for s in seeds]) for k, cell in values.items()}
    report = {"tasks": tasks, "seeds": seeds, "gate": gate, "true factors, all eight confound": true,
              "views": E.summary(errors, E.weights(len(seeds), tasks))}
    (out / "effect.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


if __name__ == "__main__":
    # the check alone, for both features, from the bank's true factors (no code is read): effect326.py check BANK OUT.txt [WORKERS]
    import score326 as Q

    names, _, value = Q.people(Path(sys.argv[2]))
    lines = []
    for f in Q.FEATURES:
        prepare(value, names.index(f), 100)
        with mp.get_context("fork").Pool(int(sys.argv[4]) if len(sys.argv) > 4 else 4) as pool:
            gate, true = check(pool, 100)
        lines += [f"== {Q.FEATURES[f]}: stage 298's check on the true factors: {'passes' if gate['passes'] else 'FAILS'}", gate["text"]]
    Path(sys.argv[3]).write_text("\n".join(lines))
    print("\n".join(lines))
