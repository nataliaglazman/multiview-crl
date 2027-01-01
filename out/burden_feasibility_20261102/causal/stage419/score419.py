"""Read fixed ADNI exports. Only R² summaries over people leave the job."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

import both304 as B
import core281 as C
import plain317 as Q
import score305 as P

ROOT = Path(__file__).resolve().parent
ARMS = ("P1t", "R1", "Ap", "F16")
DIFFS = {"R1-P1t": ( -1, 1, 0, 0), "F16-Ap": (0, 0, -1, 1),
         "Ap-P1t": (-1, 0, 1, 0), "F16-R1": (0, -1, 0, 1),
         "difference_in_gains": (1, -1, -1, 1)}


def inputs(adni, design):
    import width
    import code_to_code

    assert width.RULE_K == 5 and code_to_code.FOLDS == 5
    assert C.VIEWS == ("T1", "FLAIR") and P.SPLITS == ("train", "val", "test")
    reps, ids = {}, None
    for label, spec in design["models"].items():
        path = adni / spec["file"]
        assert sha256(path.read_bytes()).hexdigest().startswith(spec["sha"]), label
        code, theirs, meta = P.export_of(path)
        if ids is None:
            ids = theirs
            assert len(ids["train"]) == 1121
            assert sum(map(len, ids.values())) == len(np.unique(np.concatenate(list(ids.values())))) == 1552
        for s in P.SPLITS:
            assert np.array_equal(ids[s], theirs[s]), label
            assert code[s].shape == (2, len(ids[s]), 512) and np.isfinite(code[s]).all(), label
        if "step" in spec:
            assert int(meta["step"]) == spec["step"], label
        else:
            assert meta["parts"] == [32] * 16, label
            if label == "Ap_s42":
                assert meta["steps"] == [spec["stops"][g] for g in P.PARCELS], label
        reps[label] = ("code", 512, None, code["train"], np.concatenate([code["val"], code["test"]], axis=1))

    args = SimpleNamespace(manifest=adni / "bank_n4_64/manifest.csv", anchors=adni / "stage105/anchors.csv",
                           freesurfer=adni / "stage138/freesurfer.csv")
    bank = (ids["train"], np.concatenate([ids["val"], ids["test"]]))
    names, rows, y, cov, seed = B.table("own", bank, args)
    assert cov is None and seed == C.BOOT_SEED_FS == 181
    assert y.shape == (982, 253) and len(set(names)) == 253 and np.isfinite(y).all()
    assert len(rows) == 982 and (rows >= 1121).sum() == 272
    wanted = sum(design["groups"].values(), [])
    assert len(set(wanted)) == len(wanted) == 192
    return reps, rows, y[:, [names.index(name) for name in wanted]]


def shuffled(rep, rows):
    x = np.concatenate(rep[3:], axis=1)
    x[:, rows] = x[:, np.random.default_rng(419).permutation(rows)]
    n = rep[3].shape[1]
    return (*rep[:3], x[:, :n], x[:, n:])


def read(label, rep, rows, y):
    P.block_kernel = Q.block_kernel
    got = C.read_group({label: rep}, rows, rep[3].shape[1], y, P.predict_blocks([32] * 16), boot_seed=C.BOOT_SEED_FS)
    point = np.array([got["r2h"][label][v]["kernel"] for v in C.VIEWS])
    boot = np.mean([got["boot"][(label, v)] for v in C.VIEWS], axis=0)
    assert point.shape == (2, y.shape[1]) and boot.shape == (1000, y.shape[1])
    assert np.isfinite(point).all() and np.isfinite(boot).all()
    print("Scored", label, flush=True)
    return point, boot


def summary(results, design):
    points = {lab: p.mean(0) for lab, (p, b) in results.items()}
    repeats = {a: np.median([points[f"{a}_s{s}"] for s in (42, 1, 2)], axis=0) for a in ARMS if a != "Ap"}
    keys = [a + "_s42" for a in ARMS]
    scores = np.stack([np.vstack([points[k], results[k][1]]) for k in keys])
    groups = {g: slice(i * 64, (i + 1) * 64) for i, g in enumerate(design["groups"])}
    groups["all"] = slice(None)
    by_group, errors = {}, []
    for g, ix in groups.items():
        avg = scores[:, :, ix].mean(axis=2)
        three = {a: float(x[ix].mean()) for a, x in repeats.items()}
        errors.extend(abs(three[a] - ref[g]) for a, ref in design["reference"].items())
        gaps = {}
        for diff, weights in DIFFS.items():
            delta = np.array(weights) @ avg
            lo, hi = np.percentile(delta[1:], [2.5, 97.5])
            wins = int((np.array(weights) @ scores[:, 0, ix] > 0).sum())
            gaps[diff] = dict(gap=float(delta[0]), lo=float(lo), hi=float(hi), positive=wins)
        by_group[g] = dict(seed42=dict(zip(ARMS, avg[:, 0].tolist())), gaps=gaps, median3=three)
    control = float(points["shuffled"].mean())
    report = dict(labelled=982, held=272, draws=1000, shuffled=control, max_reference_error=max(errors), groups=by_group,
                  r2_by_measure={lab: dict(zip(C.VIEWS, p.tolist())) for lab, (p, _) in results.items() if lab != "shuffled"})
    return report


def main(adni):
    design = json.loads((ROOT / "design.json").read_text())
    reps, rows, y = inputs(adni, design)
    print("Verified model files, people, matched steps and target table", flush=True)
    reps["shuffled"] = shuffled(reps["Ap_s42"], rows)
    with ProcessPoolExecutor(max_workers=4) as pool:
        future = {k: pool.submit(read, k, rep, rows, y) for k, rep in reps.items()}
        report = summary({k: f.result() for k, f in future.items()}, design)
    dest = adni / "stage419/result.json"
    dest.write_text(json.dumps(report, allow_nan=False) + "\n")
    assert report["max_reference_error"] <= .002 and report["shuffled"] < .02, "Control or reference failed"


if __name__ == "__main__":
    main(Path(sys.argv[1]))
