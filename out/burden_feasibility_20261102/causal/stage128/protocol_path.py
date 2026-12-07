"""Stage 128 (rules in HANDOFF section 6, written 4 Dec about 15:30, before any result): stage 112b's confounding
benchmark with a protocol path.

Everything is stage 122's: adni_confounding.py (9f8a919) and adni_anchors.py (0965ed0) run unchanged, and
confounding_ae.py adds the autoencoders' adjustment sets. All are pinned beside this file. This file adds:
  - task P: G's image score S and covariate score C, with G's signs and G's random draws at each seed. Treatment's
    propensity adds the protocol score Q, .1 + .8 logistic(S + C + Q); the outcome is G's (S + C + treatment +
    noise), so Q, an instrument, does not enter it. Q is a seeded-sign, equal-weight sum of the standardized one-hot
    T1 protocol family (stage 106's six commonest, from adni_audit.subjects, 0965ed0; the rest and unlabelled
    subjects pooled), restandardized;
  - two adjustment sets read in every task: W+P (W and the protocol one-hot) and anchors+P.

    python protocol_path.py score OUT.json --anchors CSV --tables DEMOGRAPHICS APOE --manifest CSV \\
        --codes LABEL=EXPORT... --floors LABEL=EXPORT... --charts DIR... [--bank DIR] \\
        --autoencoders NAME=TRAINED,UNTRAINED... [--seeds 20] [--jobs 8]

Nothing per subject is written or printed: score.json holds biases, shares and counts, and the protocol classes'
names (series descriptions) and counts.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

import adni_anchors as A
import adni_audit as AU
import adni_confounding as C
import confounding_ae as CA

PROTOCOL = "t1_protocol"
GAMMA = 1.0  # Q's weight in the propensity, the scale of S and C
TASK = "P"
PROTOCOLS = {}  # subset -> the protocol one-hot rows (filled before the pool forks)
ORIGINAL = {}  # adni_confounding's own job, kept for every other task


def onehot(labels, keep):
    """One column per kept class and one pooled column (the rest and the unlabelled)."""
    index = {v: i for i, v in enumerate(keep)}
    x = np.zeros((len(labels), len(keep) + 1))
    for row, value in enumerate(labels):
        x[row, index.get(value, len(keep))] = 1.0
    return x


def protocol_score(block, seed):
    """Q: a seeded-sign, equal-weight sum of the standardized one-hot columns present here, restandardized."""
    block = block[:, block.std(0) > 0]
    signs = np.random.default_rng(np.random.SeedSequence([seed, 128])).choice((-1.0, 1.0), size=block.shape[1])
    return C.score_of(block, signs)


def simulate(image, cov, q, seed):
    """adni_confounding.simulate with Q in the propensity only: the same generator and draws as G's at this seed."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 112]))
    index = C.CONFOUNDING * (image + cov)
    logit = np.clip(index + GAMMA * q, -700, 700)
    propensity = C.OVERLAP + (1 - 2 * C.OVERLAP) / (1 + np.exp(-logit))
    treatment = (rng.random(len(index)) < propensity).astype(int)
    return treatment, index + C.EFFECT * treatment + rng.standard_normal(len(index))


def job(task_key):
    subset, task, seed = task_key
    if task != TASK:
        return ORIGINAL["job"](task_key)
    d = C.STATE[subset]
    image, cov = C.scores("G", seed, d["z"], d["u"], d["w"])  # G's scores and signs
    treatment, outcome = simulate(image, cov, protocol_score(PROTOCOLS[subset], seed), seed)
    folds = C.make_folds(treatment, C.FOLDS, seed)
    out = {}
    for learner in C.LEARNERS[subset]:
        for label, block in d["sets"].items():
            x = d["w"] if block is None else np.column_stack([d["w"], block])
            e = C.estimate_ate(treatment, outcome, x, folds, learner=learner, seed=seed, tabular_width=d["w"].shape[1])
            out[f"{learner}|{label}"] = (float(e["ate"]), float(e["ci_low"]), float(e["ci_high"]))
    return subset, task, seed, int(treatment.sum()), out


def wrap(original, train_block, held_block):
    """The given adjustment sets plus W+P and anchors+P; it also keeps each subset's protocol rows for task P."""

    def sets(reps, rows_train, rows_held, subset, z):
        out = original(reps, rows_train, rows_held, subset, z)
        block = held_block[rows_held] if subset == "heldout" else np.concatenate([train_block[rows_train],
                                                                                 held_block[rows_held]])
        block = block[:, block.std(0) > 0]
        PROTOCOLS[subset] = block
        for key in ("W+P", "anchors+P"):
            if key in out:
                raise SystemExit(f"{key} would replace one of stage 112b's sets")
        out["W+P"] = block.astype(np.float64)
        out["anchors+P"] = np.column_stack([C.standardize(z), block])
        return out

    return sets


def score(out, anchors, tables, manifest, codes, floors, charts, bank, autoencoders, seeds=C.SEEDS, jobs=8,
          adnimerge=None, info=None):
    codes, floors = dict(codes), dict(floors)
    for name, (trained, untrained) in autoencoders.items():
        if name in codes or any(name == pick for pick, _ in A.PICKS.values()):
            raise SystemExit(f"{name}: the name of an autoencoder must differ from every code's")
        codes[name], floors[name] = trained, untrained
    _, (ids_train, ids_held) = A.representations(codes, floors, [], None)  # the subjects' order, as score reads it
    if info is None:
        info, _ = AU.subjects(manifest, anchors)
    labels = [[info.get(s, {}).get(PROTOCOL) for s in ids] for ids in (ids_train, ids_held)]
    keep = AU.classes(labels[0] + labels[1], PROTOCOL)
    blocks = [onehot(values, keep) for values in labels]
    saved = C.adjustment_sets, C.job, C.TASKS
    ORIGINAL["job"] = C.job
    C.adjustment_sets = wrap(CA.wrap(list(autoencoders), saved[0]), *blocks)
    C.job, C.TASKS = job, saved[2] + (TASK,)
    try:
        C.score(out, anchors, adnimerge, codes, floors, charts, bank, manifest, seeds=seeds, jobs=jobs, tables=tables)
    finally:
        C.adjustment_sets, C.job, C.TASKS = saved
    report = json.loads(Path(out).read_text())
    counts = Counter(v if v in keep else "pooled" for v in labels[0] + labels[1])
    report["protocol_task"] = {"label": PROTOCOL, "gamma": GAMMA, "classes": keep, "counts": dict(counts),
                               "note": "task P: G's scores and draws, with the protocol score in the propensity only"}
    Path(out).write_text(json.dumps(report, indent=1))


def named(items):
    return {label: Path(path) for label, path in (item.split("=", 1) for item in items)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("out", type=Path)
    s.add_argument("--anchors", type=Path, required=True)
    s.add_argument("--tables", nargs=2, type=Path, metavar=("DEMOGRAPHICS", "APOE"), required=True)
    s.add_argument("--manifest", type=Path, required=True)
    s.add_argument("--codes", nargs="+", required=True)
    s.add_argument("--floors", nargs="+", required=True)
    s.add_argument("--charts", nargs="+", type=Path, default=[])
    s.add_argument("--bank", type=Path)
    s.add_argument("--autoencoders", nargs="+", required=True, metavar="NAME=TRAINED,UNTRAINED")
    s.add_argument("--seeds", type=int, default=C.SEEDS)
    s.add_argument("--jobs", type=int, default=8)
    a = p.parse_args()
    autoencoders = {}
    for item in a.autoencoders:
        name, paths = item.split("=", 1)
        trained, untrained = paths.split(",")
        autoencoders[name] = (Path(trained), Path(untrained))
    score(a.out, a.anchors, tuple(a.tables), a.manifest, named(a.codes), named(a.floors), a.charts, a.bank,
          autoencoders, seeds=a.seeds, jobs=a.jobs)


if __name__ == "__main__":
    main()
