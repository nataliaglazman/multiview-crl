"""Stage 122 (rules in HANDOFF section 6, written 4 Dec about 11:30, before any result): stage 112b's confounding
benchmark with autoencoders' codes added as adjustment sets.

adni_confounding.py (as committed in 9f8a919) and adni_anchors.py (as committed in 0965ed0) run unchanged: their copies
sit beside this file, pinned by checksum, and are imported read-only. Only adni_confounding.adjustment_sets is wrapped: beside stage 112b's sets, each named
autoencoder's code and its untrained version enter per view as NAME/code/VIEW and NAME/twin/VIEW. Everything else
(subjects, covariates, anatomy, tasks, seeds, folds, learners, the share removed) is stage 112b's.

    python confounding_ae.py score OUT.json --anchors CSV --tables DEMOGRAPHICS APOE --manifest CSV \\
        --codes LABEL=EXPORT... --floors LABEL=EXPORT... --charts DIR... [--bank DIR] \\
        --autoencoders NAME=TRAINED,UNTRAINED... [--seeds 20] [--jobs 8]
"""

import argparse
from pathlib import Path

import numpy as np

import adni_anchors as A
import adni_confounding as C

KINDS = ("code", "twin")


def wrap(names, original=None):
    """adni_confounding.adjustment_sets plus each named autoencoder's code and untrained version, per view."""
    original = original or C.adjustment_sets

    def sets(reps, rows_train, rows_held, subset, z):
        out = original(reps, rows_train, rows_held, subset, z)

        def rows(train, held, v):  # a block exactly as adni_confounding.adjustment_sets builds one
            block = held[v][rows_held] if subset == "heldout" else np.concatenate([train[v][rows_train],
                                                                                   held[v][rows_held]])
            return block.astype(np.float64)

        for name in names:
            for kind, label in zip(KINDS, (name, name + A.UNTRAINED)):
                if label not in reps:
                    raise SystemExit(f"{label} was not loaded")
                _, _, _, train, held = reps[label]
                for v, view in enumerate(A.VIEWS):
                    key = f"{name}/{kind}/{view}"
                    if key in out:
                        raise SystemExit(f"{key} would replace one of stage 112b's sets")
                    out[key] = rows(train, held, v)
        return out

    return sets


def score(out, anchors, tables, manifest, codes, floors, charts, bank, autoencoders, seeds=C.SEEDS, jobs=8,
          adnimerge=None):
    codes, floors = dict(codes), dict(floors)
    for name, (trained, untrained) in autoencoders.items():
        if name in codes or any(name == pick for pick, _ in A.PICKS.values()):
            raise SystemExit(f"{name}: the name of an autoencoder must differ from every code's")
        codes[name], floors[name] = trained, untrained
    original = C.adjustment_sets
    C.adjustment_sets = wrap(list(autoencoders), original)
    try:
        C.score(out, anchors, adnimerge, codes, floors, charts, bank, manifest, seeds=seeds, jobs=jobs, tables=tables)
    finally:
        C.adjustment_sets = original


def named(items):
    return {label: Path(path) for label, path in (item.split("=", 1) for item in items)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("out", type=Path)
    s.add_argument("--anchors", type=Path, required=True)
    s.add_argument("--tables", nargs=2, type=Path, metavar=("DEMOGRAPHICS", "APOE"), required=True)
    s.add_argument("--manifest", type=Path)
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
