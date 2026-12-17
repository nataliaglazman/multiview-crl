"""Stage 242's scorer and reader on stand-ins (no ADNI data).

1. score242 reproduces stage 107's AP.code on the pooled set (TwoNN, Levina-Bickel, noise ratio, counts), its held-out
   and training subsets have the held-out size and are drawn as documented, it resumes, two workers give one worker's
   numbers, and nothing ID-like is written (the stand-in IDs have ADNI's form).
2. Direction: a training-only shared fingerprint makes the training subsets read wider and the held-out views disagree
   more; swapping the two subject sets would flip both signs. The TwoNN gap is small (held-out fingerprints are view
   noise that also widens the held-out reading, as in the simulation), so only its sign is tested.
3. The reader: gate G against stage 150's own reports, gate C against its stored calibration, the inverse and gate R,
   rules M and H at and beyond the cuts, H incomplete with one readable wide width, the range over readable widths.
4. The cuts equal the simulation's (noise242.py margins on sim/).
5. The held-out calibration on a reduced grid reads a held-out code of known width near that width.
6. End to end: a stand-in score.json whose pooled numbers are stage 150's, read with injected calibrations; the summary
   prints both verdicts and holds nothing ID-like.

    python test_score242.py OUT_DIR > test_score242.log
"""

import csv
import json
import random
import re
import statistics
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import noise242  # noqa: E402
import read242 as R  # noqa: E402
import score242 as S  # noqa: E402

AP = S.AP
ID = re.compile(r"[0-9]{3}_S_[0-9]{3,5}")


def fake_bank(folder, n=90, units=8, latents=3, seed=0, fingerprint=0.0, k=4):
    """An export of n subjects with ADNI-form IDs (train 0-59, val 60-74, test 75-89 when n = 90; else two thirds
    train), a manifest and an anchor table as stage 109's test builds them: subjects 0-4 excluded, 5-9 with views more
    than 30 days apart, 10-14 naming other scans. ``fingerprint`` adds a k-dimensional part that both views share on
    training rows and that each view draws on its own on the other rows."""
    rng = np.random.default_rng(seed)
    ids = np.array([f"{100 + i % 900:03d}_S_{1000 + i:04d}" for i in range(n)])
    c = rng.standard_normal((n, latents)) @ rng.standard_normal((latents, units))
    codes = np.stack([c + 0.05 * rng.standard_normal((n, units)) for _ in range(2)])
    n_train = 60 if n == 90 else (2 * n) // 3
    if fingerprint:
        proj = rng.standard_normal((k, units))
        shared = rng.standard_normal((n_train, k)) @ proj
        for v in range(2):
            codes[v, :n_train] += fingerprint * shared
            codes[v, n_train:] += fingerprint * (rng.standard_normal((n - n_train, k)) @ proj)
    codes = codes.astype(np.float32)
    rest = n - n_train
    splits = {"train": slice(0, n_train), "val": slice(n_train, n_train + rest // 2), "test": slice(n_train + rest // 2, n)}
    export = folder / f"export_{seed}_{units}.npz"
    np.savez(export, **{f"code_{k_}": codes[:, s] for k_, s in splits.items()},
             **{f"ids_{k_}": ids[s] for k_, s in splits.items()})
    manifest, anchors = folder / "manifest.csv", folder / "anchors.csv"
    with open(manifest, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["subject", "t1_file", "flair_file", "excluded"])
        for i, sid in enumerate(ids):
            w.writerow([sid, f"{sid}_t1_brain.nii.gz", f"{sid}_flair.nii.gz", int(i < 5)])
    with open(anchors, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["subject", "t1_file", "flair_file", "pair_gap_days"])
        for i, sid in enumerate(ids):
            t1 = f"{sid}_other.nii.gz" if 10 <= i < 15 else f"{sid}_t1.nii.gz"
            w.writerow([sid, t1, f"{sid}_flair.nii.gz", 45 if 5 <= i < 10 else 3])
    return export, manifest, anchors


def test_score(out):
    export, manifest, anchors = fake_bank(out)
    path = out / "score.json"
    report = S.score(path, manifest, anchors, [f"2mm_c8_s42={export}"])
    row = report["codes"]["2mm_c8_s42"]
    keep = AP.same_visit_subjects(manifest, anchors)
    ref = AP.code(export, keep)
    assert row["counts"] == ref["counts"] == {"export": 90, "fit": 45, "read": 30}, (row["counts"], ref["counts"])
    for key in ("twonn", "levina_bickel", "noise_ratio"):
        assert abs(row["pool"][key] - ref[key]) < 1e-12, (key, row["pool"][key], ref[key])
    assert row["pool"]["subjects"] == ref["subjects"] == 75
    assert row["held"]["subjects"] == row["train_sub"]["subjects"] == 30 and row["train_sub"]["draws"] == 20
    assert row["train_all"]["subjects"] == 45
    units, counts, m, e = S.load(export, keep)
    dist = AP.distances(m)
    rng = random.Random(242)
    draws = [rng.sample(range(45), 30) for _ in range(20)]
    expect = statistics.fmean(AP.twonn(dist, 75, list(d)) for d in draws)
    assert abs(row["train_sub"]["twonn"] - expect) < 1e-12, (row["train_sub"]["twonn"], expect)
    assert abs(row["held"]["twonn"] - AP.twonn(dist, 75, list(range(45, 75)))) < 1e-12
    assert all(f"twonn_{f}" in row["held"] for f in S.FRACTIONS)
    text = path.read_text()
    assert not ID.search(text), "an ID-like string in score.json"
    again = S.score(path, manifest, anchors, [f"2mm_c8_s42={out / 'missing.npz'}"])  # resumes: not re-read
    assert again["codes"]["2mm_c8_s42"] == row
    export2, _, _ = fake_bank(out, units=12, seed=1)
    one = S.score(out / "one.json", manifest, anchors, [f"a={export}", f"b={export2}"], jobs=1)["codes"]
    two = S.score(out / "two.json", manifest, anchors, [f"a={export}", f"b={export2}"], jobs=2)["codes"]
    assert one == two, "two workers differ from one"
    print(f"score: pooled reading equals AP.code (TwoNN {row['pool']['twonn']:.3f}); held {row['held']['twonn']:.3f}, "
          f"training subsets {row['train_sub']['twonn']:.3f}; resumes; jobs 1 = jobs 2; no ID-like string")


def test_direction(out):
    folder = out / "direction"
    folder.mkdir(exist_ok=True)
    export, manifest, anchors = fake_bank(folder, n=330, units=16, latents=3, seed=3, fingerprint=0.8, k=6)
    row = S.score(folder / "score.json", manifest, anchors, [f"x={export}"], jobs=1)["codes"]["x"]
    d_m = row["train_sub"]["twonn"] - row["held"]["twonn"]
    d_nu = row["held"]["noise_ratio"] - row["train_sub"]["noise_ratio"]
    assert d_m > 0.3 and d_nu > 0.1 and row["train_sub"]["noise_ratio"] < 0.01, (d_m, d_nu)
    print(f"direction: a training-only shared fingerprint gives T_tr - T_ho {d_m:+.2f}, noise held - training "
          f"{d_nu:+.3f}")


def linear_calibration(units, slope=1.0, noise=0.1, readable=True):
    dims = [d for d in R.A150.ALL_DIMS if d <= units]
    return {"dimensions": dims, "curves": {"a": [slope * d for d in dims], "b": [slope * d + 0.2 for d in dims]},
            "readable": readable, "input_noise_ratio": noise}


def test_reader_parts():
    stored = json.loads((R.STAGE150 / "calibration_s150.json").read_text())
    codes = {}
    for units in R.WIDTHS:
        for seed in R.SEEDS:
            key = R.label(units, seed)
            ref = json.loads((R.STAGE150 / f"{key}.json").read_text())[key]
            codes[key] = {"units": units, "counts": ref["counts"],
                          "pool": {"twonn": ref["twonn"], "noise_ratio": ref["noise_ratio"], "subjects": ref["subjects"]},
                          "held": {"subjects": 396}, "train_sub": {"subjects": 396}}
    assert R.gate_g(codes) == []
    codes["2mm_c64_s1"]["pool"]["twonn"] += 1e-4
    assert len(R.gate_g(codes)) == 1
    pool_cal = {u: {"estimated_dimensions": dict(stored[f"2mm_c{u}"]["estimated_dimensions"])} for u in R.WIDTHS}
    assert R.gate_c(pool_cal) == []
    pool_cal[512]["estimated_dimensions"]["2"] += 0.02
    assert len(R.gate_c(pool_cal)) == 1
    cal = linear_calibration(128)
    assert abs(R.invert(cal, 13.0) - 12.9) < 1e-9  # median of 13.0 and 12.8
    assert R.invert(cal, 5.0) is None and R.invert(cal, 50.0) is None
    table = {u: {"d_m": 1.2, "d_nu": 0.05, "d_h": -1.5, "w_ho_median": 13.0, "w_pool_median": 15.0} for u in R.WIDTHS}
    r = R.rules(table)
    assert r["rule_m"] == "training reads wider" and r["rule_h"] == "the pooled width reads high", r
    assert r["range"] == [13.0, 15.0] and r["readable_wide"] == [128, 512, 1024]
    for u in R.WIDTHS:
        table[u]["d_m"] = 1.0
    table[128]["d_h"] = None
    table[512]["d_h"], table[1024]["d_h"] = -1.0, 0.5
    r = R.rules(table)
    assert r["rule_m"] == "not shown" and r["rule_h"] == "it stands" and r["readable_wide"] == [512, 1024], r
    table[512]["d_h"] = None
    assert R.rules(table)["rule_h"] == "incomplete"
    table[512]["d_h"], table[1024]["d_h"] = 2.4, 2.5
    assert R.rules(table)["rule_h"] == "it reads low"
    for u in R.WIDTHS:
        table[u]["d_m"] = -1.1
    assert R.rules(table)["rule_m"] == "held-out reads wider"
    print("reader: gates G and C catch a 1e-4 and a .02 change; inverse and range; rules M and H at and beyond the cuts; "
          "H incomplete with one readable wide width")


def test_cuts():
    cuts = noise242.margins(HERE / "sim")
    assert all(abs(a - b) < 5e-4 for a, b in zip(R.CUTS_M, cuts["s_m"])), (R.CUTS_M, cuts["s_m"])
    assert all(abs(a - b) < 5e-4 for a, b in zip(R.CUTS_H, cuts["s_h"])), (R.CUTS_H, cuts["s_h"])
    print(f"cuts equal the simulation's: S_M {cuts['s_m']}, S_H {cuts['s_h']}")


def test_held_calibration():
    cal = R.held_calibration(32, 0.05, draws=1)
    assert cal["dimensions"] == [7, 10, 12, 14, 16, 18, 20, 24, 28, 32] and len(cal["curves"]) == 4
    assert isinstance(cal["readable"], bool)
    sys.path.insert(0, str(R.CAUSAL / "stage113"))
    import calibration as C113

    T = C113.T
    readings = []
    for draw in range(3):
        x = T.codes(T.N, [T.SD] * 12, 32, "gaussian", 0.75, 0.05, np.random.default_rng([9242, draw]))
        _, read = T.WE.standardize(x[:, : T.N_FIT], x[:, T.N_FIT :])
        readings.append(T.WE.twonn((read[0] + read[1]) / 2))
    w = R.invert(cal, statistics.mean(readings))
    assert w is not None and abs(w - 12) <= 2.5, (w, readings)
    print(f"held-out calibration (32 units, 1 draw): a 12-latent held-out code reads {w:.2f}")


def test_end_to_end(out):
    stored = json.loads((R.STAGE150 / "calibration_s150.json").read_text())
    codes, held = {}, {}
    for units in R.WIDTHS:
        held[units] = linear_calibration(units)
        for seed in R.SEEDS:
            key = R.label(units, seed)
            ref = json.loads((R.STAGE150 / f"{key}.json").read_text())[key]
            w_pool = stored[f"2mm_c{units}"]["estimated_dimensions"][seed]
            t_ho = w_pool - 2.0 + 0.1  # W_ho = t_ho - 0.1 under the linear curves (median of t_ho and t_ho - 0.2)
            pool = {"twonn": ref["twonn"], "noise_ratio": ref["noise_ratio"], "subjects": ref["subjects"],
                    "levina_bickel": 1.0}
            codes[key] = {
                "units": units, "counts": ref["counts"], "pool": pool,
                "held": {"twonn": t_ho, "noise_ratio": 0.12, "levina_bickel": 1.0, "subjects": 396,
                         "twonn_0.5": 1.0, "twonn_0.25": 1.0},
                "train_sub": {"twonn": t_ho + 1.5, "noise_ratio": 0.06, "levina_bickel": 1.0, "subjects": 396,
                              "twonn_sd": 0.1, "draws": 20},
                "train_all": {"twonn": 1.0, "noise_ratio": 0.06, "levina_bickel": 1.0, "subjects": 1016},
            }
    path = out / "score_stand_in.json"
    path.write_text(json.dumps({"meta": {}, "codes": codes}))
    pool_cal = {u: {"estimated_dimensions": stored[f"2mm_c{u}"]["estimated_dimensions"]} for u in R.WIDTHS}
    report = R.read(path, out / "read.json", out / "summary.txt", calibrations={"pool": pool_cal, "held": held})
    r = report["rules"]
    assert r["rule_m"] == "training reads wider" and abs(r["s_m"] - 1.5) < 1e-9, r
    assert r["rule_h"] == "the pooled width reads high" and abs(r["s_h"] + 2.0) < 1e-9, r
    text = (out / "summary.txt").read_text() + (out / "read.json").read_text()
    assert "VERDICT M: training reads wider" in text and "VERDICT H: the pooled width reads high" in text
    assert not ID.search(text), "an ID-like string in the reader's output"
    print(f"end to end (stand-in): {r['rule_m']}, S_M {r['s_m']:+.2f}; {r['rule_h']}, S_H {r['s_h']:+.2f}; range "
          f"{r['range'][0]:.2f} to {r['range'][1]:.2f}")


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    test_score(out)
    test_direction(out)
    test_reader_parts()
    test_cuts()
    test_held_calibration()
    test_end_to_end(out)
    print("TEST SCORE242 PASSES")
