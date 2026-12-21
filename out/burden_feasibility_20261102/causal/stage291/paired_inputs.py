"""Inputs and aggregate output checks shared by experiments 291 and 292."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import core281 as reader
import numpy as np
import score281 as labels


@dataclass
class Targets:
    rows: np.ndarray
    names: list
    families: list
    y: np.ndarray
    cov: np.ndarray | None = None


def require(ok, message):
    if not ok:
        raise ValueError(message)


def components(x, train, width, whiten=False):
    """x is (views, subjects, units). Keep test people out of every fitted transform."""
    blocks = []
    for view in x:
        fit = view[:train]
        z = (view - fit.mean(0)) / (fit.std(0) + 1e-12)
        _, singular, vt = np.linalg.svd(z[:train], full_matrices=False)
        require(len(singular) >= width and singular[width - 1] > singular[0] * 1e-10, "insufficient rank")
        block = z @ vt[:width].T
        if whiten:
            block /= block[:train].std(0)
        blocks.append(block)
    return np.stack(blocks)


def as_rep(x, train):
    return ("code", x.shape[-1], None, x[:, :train], x[:, train:])


def arguments():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--adni", type=Path, required=True)
    a = p.parse_args()
    for key, path in dict(
        bank2="bank_n4_96",
        anchors="stage105/anchors.csv",
        freesurfer="stage138/freesurfer.csv",
        manifest="bank_n4_64/manifest.csv",
        demographics="stage112b/demographics.csv",
        apoe="stage112b/apoe.csv",
        plasma="stage115/upenn_plasma.csv",
        mmse="stage115/mmse.csv",
        tables146="stage146/tables",
        tables173="stage173/tables",
        ashs="stage208/tables/ADNI_PICSLASHS_14Dec2026.csv",
    ).items():
        setattr(a, key, str(a.adni / path))
    return a


def check_groups(groups, reference, train):
    expected = sorted(
        (f["family"], f["name"], f["n"], f["held"]) for f in labels.all_features(reference) if f["in_rules"]
    )
    observed = []
    for g in groups:
        require(np.all(np.diff(g.rows) > 0) and len(g.rows) == len(g.y), "invalid target rows")
        require(len(g.names) == len(g.families) == g.y.shape[1], "target width")
        require(np.isfinite(g.y).all() and (g.cov is None or np.isfinite(g.cov).all()), "invalid target")
        observed.extend((f, k, len(g.rows), int(sum(g.rows >= train))) for f, k in zip(g.families, g.names))
    require(
        len(observed) == len(set(observed)) == 661 and sorted(observed) == expected, "stage 281 inventory mismatch"
    )
    for g in groups[:2]:
        require(g.y.shape == (982, 253) and sum(g.rows < train) == 710, "FreeSurfer counts")


def targets(a, ids):
    import new_labels as clinical
    import score287
    import swap_tests

    fs = score287.freesurfer_targets(a, ids)
    groups = [
        Targets(fs["rows"], fs["names"], [labels.FS_FAMILY[key]] * len(fs["names"]), fs[key])
        for key in labels.TABLES
    ]
    people = np.concatenate(ids).astype(str)
    values, family, tracer, _ = labels.clinical_labels(a, people, list(ids[0].astype(str)))
    acq = swap_tests.acquisition_table(a.manifest, a.anchors, people)
    for rows, needs_tracer, names in labels.groups_of(values, people, acq, sorted(family)):
        if len(rows) < reader.MIN_PEOPLE or sum(rows >= len(ids[0])) < reader.MIN_HELD:
            continue
        sub = people[rows]
        y = np.array([[values[s][k] for k in names] for s in sub], dtype=float)
        cov = np.array([acq[s] for s in sub], dtype=float)
        if needs_tracer:
            cov = np.column_stack([cov, [clinical.tracer_onehot(tracer, s) for s in sub]])
        groups.append(Targets(rows, names, [family[k] for k in names], y, cov))
    reference = json.loads((a.adni / "stage281/score.json").read_text())
    check_groups(groups, reference, len(ids[0]))
    rows = np.array([i for i, s in enumerate(people) if i >= len(ids[0]) and s in acq])
    require(len(rows) >= 50, "missing acquisition rows")
    return groups, (rows - len(ids[0]), np.asarray([acq[people[i]] for i in rows], dtype=float))


def load(a, image=False):
    import adni_anchors

    paths, _ = labels.code_paths(a.adni)
    reps, ids = adni_anchors.representations(paths, {}, [], a.bank2 if image else None)
    stops = json.loads((a.adni / "stage272/score.json").read_text())["stops"]
    meta = dict(
        codes=sorted(paths),
        steps=labels.export_steps(paths),
        stage272_stops=stops,
        subjects=dict(train=len(ids[0]), heldout=len(ids[1])),
    )
    require(labels.gate_t(meta)[1], "export step or counts")
    require(len(np.unique(np.concatenate(ids))) == 1552, "repeated IDs")
    for split, count in (("train", 1121), ("val", 275), ("test", 156)):
        bank = np.load(Path(a.bank2) / f"{split}_ids.npy", allow_pickle=True).astype(str)
        require(bank.shape == (count,), "bank size")
        for path in paths.values():
            with np.load(path) as d:
                require(np.array_equal(bank, d[f"ids_{split}"].astype(str)), "bank order")
                require(d[f"code_{split}"].shape == (2, count, 512), "export shape")
    codes = {key: np.concatenate(reps[key][3:5], axis=1).astype(float) for key in paths}
    require(all(np.isfinite(x).all() for x in codes.values()), "invalid code")
    groups, acq = targets(a, ids)
    return codes, groups, acq, reps.get("image"), meta


def save(a, meta, report):
    require(len(report["features"]) == 661, "incomplete output")
    data = json.dumps(dict(inputs=meta, **report), allow_nan=False, indent=1)
    require(not labels.SUBJECT_ID.search(data), "subject ID in output")
    a.out.mkdir(parents=True, exist_ok=True)
    temp = a.out / "score.tmp"
    temp.write_text(data)
    temp.replace(a.out / "score.json")
    print("SCORE", report["verdict"], flush=True)
