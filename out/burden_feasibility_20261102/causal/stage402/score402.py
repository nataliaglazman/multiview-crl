"""Run on cluster only. Predictions and subject data never leave the process."""

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SEEDS = (42, 1, 2)
METHODS = ("detail", "plain", "auto")
VIEWS = ("T1", "FLAIR")
CHECKS = {
    "plain": ("e8bf61fdcb94", "6f381b40e77e", "b732de19d0fd"),
    "auto": ("5cc6881228cb", "87b7ac442339", "a7bf4a680348"),
}
PLAIN = "adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly_s{}"
AUTO = "adni_n4_192_codebatch_predict0_c512_20k_j3_aerecon5_scanonly_s{}"
DRAWS = np.random.default_rng(344).integers(3, size=(1000, 3))


def files(adni):
    paths, previous = {}, None
    for i, seed in enumerate(SEEDS):
        runs = {
            "plain": adni / "stage276/exports" / (PLAIN.format(seed) + "_step20k.npz"),
            "auto": adni / "stage344/exports" / (AUTO.format(seed) + "_step20000.npz"),
            "detail": adni / f"stage402/exports/local402_s{seed}.npz",
        }
        for method, file in runs.items():
            if method in CHECKS and hashlib.sha256(file.read_bytes()).hexdigest()[:12] != CHECKS[method][i]:
                raise ValueError("baseline changed")
            with np.load(file) as data:
                if int(json.loads(str(data["meta"]))["step"]) != 20000:
                    raise ValueError("wrong checkpoint")
                ids = []
                for part, n in zip(("train", "val", "test"), (1121, 275, 156)):
                    z = data[f"code_{part}"]
                    if z.shape != (2, n, 512) or not np.isfinite(z).all():
                        raise ValueError("bad code matrix")
                    ids.append(data[f"ids_{part}"].astype(str).tolist())
                if previous is not None and ids != previous:
                    raise ValueError("different subjects or order")
                previous = ids
            paths[f"{method}{seed}"] = str(file)
    return paths


def training_checks(adni):
    info = []
    for seed in SEEDS:
        run = adni / "stage402" / f"local402_s{seed}"
        report = json.loads((run / "report.json").read_text())
        base = json.loads((adni / "runs" / PLAIN.format(seed) / "report.json").read_text())
        keys = (
            "bank",
            "seed",
            "content_units",
            "steps",
            "code_batches",
            "code_neighbours",
            "cut_residual",
            "fifth_conv",
            "jitter",
            "rotate",
            "backbone",
            "t1key",
        )
        if any(report["args"][k] != base["args"][k] for k in keys):
            raise ValueError("unmatched training recipe")
        if report["detail402"] != {"weight": 4.0, "draws": 64}:
            raise ValueError("unexpected detail settings")
        history = report["history"]
        if [r["step"] for r in history] != list(range(0, 20001, 2000)):
            raise ValueError("incomplete run")
        delta = abs(history[0]["heldout"]["heldout_loss"] - base["history"][0]["heldout"]["heldout_loss"])
        log = (run.parent / f"train_s{seed}.log").read_text(errors="replace")
        first = re.findall(r"^step +50 global ([\d.eE+-]+) detail402 ([\d.eE+-]+)", log, re.M)
        if not first:
            raise ValueError("missing first training loss")
        start = np.asarray(first[-1], float)
        end = np.array([history[-1]["loss"][k] for k in ("global", "detail402")])
        ok = bool(delta <= 0.002 and np.all(end < start) and np.isfinite([start, end]).all())
        info.append(dict(seed=seed, start_gap=delta, first=start.tolist(), last=end.tolist(), passed=ok))
    return info


def groups(names):
    with (HERE / "size_reading.csv").open() as f:
        rows = {r["code"]: r for r in csv.DictReader(f)}
    if set(names) != set(rows) or len(names) != 253:
        raise ValueError("measurement list changed")
    family = np.array([rows[n]["family"] for n in names])
    volume = np.array([float(rows[n]["mm3"]) for n in names])
    masks = {}
    for f in np.unique(family):
        keep = family == f
        small = volume <= np.median(volume[keep])
        masks[f] = np.stack([keep & small, keep & ~small])
    if len(masks) != 4 or list(np.sum(list(masks.values()), axis=(0, 2))) != [127, 126]:
        raise ValueError("size counts changed")
    return masks


def paired_median(scores):
    """Seeds x (point then 1,000 resamples) x 2 sizes. Share draws across arms."""
    indices = np.arange(1, 1001)[:, None]
    medians = np.median(scores[DRAWS, indices], axis=1)
    return np.vstack([np.median(scores[:, 0], axis=0), medians])


def interval(x):
    return [float(x[0]), *np.quantile(x[1:], [0.025, 0.975]).tolist()]


def summarize(values, masks, passed):
    # method x seed x view x (point then draws) x measurement
    families = {f: values @ (mask / mask.sum(1, keepdims=True)).T for f, mask in masks.items()}
    scores = np.mean(list(families.values()), axis=0)
    by_seed = scores.mean(axis=2)
    point = np.stack([paired_median(x) for x in by_seed])
    out = dict(
        means=dict(zip(METHODS, point[:, 0].tolist())),
        comparisons={},
        by_seed=dict(zip(METHODS, by_seed[:, :, 0].tolist())),
        by_scan=dict(zip(METHODS, scores[:, :, :, 0].mean(1).tolist())),
        by_family={
            k: dict(zip(METHODS, np.median(x[:, :, :, 0].mean(2), axis=1).tolist())) for k, x in families.items()
        },
    )
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        gap = point[i] - point[j]
        seeds = by_seed[i, :, 0] - by_seed[j, :, 0]
        scans = (scores[i, :, :, 0] - scores[j, :, :, 0]).mean(0)
        small, large = interval(gap[:, 0]), interval(gap[:, 1])
        contrast = interval(gap[:, 0] - gap[:, 1])
        win = bool(small[0] >= 0.01 and small[1] > 0 and (scans[:, 0] > 0).all() and (seeds[:, 0] > 0).sum() >= 2)
        out["comparisons"][METHODS[i] + "-" + METHODS[j]] = dict(
            small=small,
            large=large,
            small_minus_large=contrast,
            seeds=seeds.tolist(),
            scans=scans.tolist(),
            lead=win if passed else None,
        )
    if passed:
        plain = out["comparisons"]["detail-plain"]
        auto = out["comparisons"]["detail-auto"]
        out["credit_added_task"] = plain["lead"] and auto["lead"] and plain["large"][0] >= -0.01
        c = auto["small_minus_large"]
        out["preferential"] = out["credit_added_task"] and c[0] >= 0.01 and c[1] > 0
    return out


def reference_gap(adni, names, values):
    """Require reproduction of each run, scan and measure at the final step."""
    gaps = []
    for method, part in ((1, "R1e"), (2, "P1e")):
        for v, view in enumerate(VIEWS):
            old = {}
            for chunk in range(18):
                with np.load(adni / f"stage371/parts/bias_{part}_{view}_{chunk}.npz") as data:
                    for n, x in zip(data["names"].astype(str), 1 - data["unread"][:, 0].T):
                        old[n] = x
            want = np.stack([old[n] for n in names], axis=1)
            gaps.append(np.max(np.abs(values[method, :, v, 0] - want)))
    return float(max(gaps))


def measure(adni):
    import adni_anchors as anchors
    import both304 as reader

    reps, ids = anchors.representations(files(adni), {}, [], None)
    args = argparse.Namespace(
        manifest=adni / "bank_n4_64/manifest.csv",
        anchors=adni / "stage105/anchors.csv",
        freesurfer=adni / "stage138/freesurfer.csv",
    )
    names, rows, y, cov, seed = reader.table("whole", ids, args)
    labels, other, own, _, same = reader.table("own", ids, args)
    if (
        labels != names
        or not np.array_equal(rows, other)
        or seed != same
        or len(rows) != 982
        or (rows >= 1121).sum() != 272
    ):
        raise ValueError("invalid evaluation population")
    masks = groups(names)
    targets = np.column_stack([y, own])
    scores = np.empty((3, 3, 2, 1001, 506))
    shuffled = np.empty((3, 2, 253))
    order = np.arange(sum(map(len, ids)))
    order[rows] = np.random.default_rng(402).permutation(rows)
    scrambled = {}
    for key, rep in reps.items():
        if key.startswith("detail"):
            x = np.concatenate(rep[3:5], axis=1)[:, order]
            scrambled[key] = (*rep[:3], x[:, :1121], x[:, 1121:])
    for i, method in enumerate(METHODS):
        keys = [f"{method}{s}" for s in SEEDS]
        for v, view in enumerate(VIEWS):
            point, draws, held = reader.read(reps, rows, 1121, targets, cov, seed, view, keys)
            if held != 272:
                raise ValueError("wrong test count")
            scores[i, :, v] = np.concatenate([point[:, None], draws], axis=1)
            if method == "detail":
                shuffled[:, v] = reader.read(scrambled, rows, 1121, y, cov, seed, view, keys)[0]
            print("read", method, view, flush=True)
    if not np.isfinite(scores).all() or not np.isfinite(shuffled).all():
        raise ValueError("nonfinite scores")
    return names, masks, scores, shuffled


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("adni", type=Path)
    adni = parser.parse_args().adni
    out = adni / "stage402"
    train = training_checks(adni)
    names, masks, scores, shuffled = measure(adni)
    raw, own = np.split(scores, 2, axis=-1)
    ref = reference_gap(adni, names, raw)
    control = np.mean([shuffled @ (m / m.sum(1, keepdims=True)).T for m in masks.values()], axis=(0, 1, 2))
    passed = bool(all(r["passed"] for r in train) and ref <= 0.001 and (control <= 0.02).all())
    results = dict(
        training=train,
        ref_gap=ref,
        shuffle=control.tolist(),
        passed=passed,
        whole=summarize(raw, masks, passed),
        own=summarize(own, masks, False),
    )
    with (out / "by_measure.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["table", "code", "method", "seed", "scan", "r2"])
        for table, values in (("whole", raw), ("own", own)):
            for i, m in enumerate(METHODS):
                for j, s in enumerate(SEEDS):
                    for v, h in enumerate(VIEWS):
                        writer.writerows((table, n, m, s, h, x) for n, x in zip(names, values[i, j, v, 0]))
    (out / "result.json").write_text(json.dumps(results, allow_nan=False, indent=2))
    print("Checks", passed, "reference gap", ref, "shuffle", control, flush=True)


if __name__ == "__main__":
    main()
