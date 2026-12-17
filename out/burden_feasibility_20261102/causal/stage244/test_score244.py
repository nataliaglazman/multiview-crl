"""Stage 244's scorer and reader on stand-ins (no ADNI data).

1. score244's copies of the statistics equal noise244's and noise242's (the cuts' own code) to the last digit.
2. Gate G's route: score244's held-out TwoNN and noise ratio equal stage 242's scorer (stage 107's pure-Python AP) on
   the same stand-in export.
3. The scorer on stand-in exports (two widths, three seeds): counts as documented; two workers give one worker's
   numbers; it resumes; nothing ID-like is written (the stand-in IDs have ADNI's form).
4. The cross-seed size correlation matches subjects by ID: an export with its held-out rows shuffled gives the same
   numbers.
5. Direction: views that differ by even noise give a large single-view excess and R_N near -.1; views that differ by
   a smooth function of the latents give an excess near 0 and R_N above 0.
6. The reader: the cuts equal the simulation's; gate G catches a change of 1e-4; the rules at and beyond each cut.
7. End to end: a stand-in score.json and a stage 242 stand-in, read with injected calibrations; the summary prints
   the three verdicts and holds nothing ID-like.
8. The no-noise calibrations: the reader's pooled loop gives stage 150's own calibrate_group curves at noise 0
   (32 units, one draw), and stage 242's held-out loop runs at noise 0 with curves that rise with D.

    python test_score244.py OUT_DIR > test_score244.log
"""

import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CAUSAL = HERE.parent
sys.path[:0] = [str(HERE), str(CAUSAL / "stage242")]
import noise244 as N  # noqa: E402
import read244 as R  # noqa: E402
import score242 as S242  # noqa: E402
import score244 as S  # noqa: E402
import test_score242 as T242  # noqa: E402

AP = S.AP
ID = re.compile(r"[0-9]{3}_S_[0-9]{3,5}")


def test_copies():
    rng = np.random.default_rng(244)
    m, e = rng.standard_normal((120, 30)), rng.standard_normal((120, 30)) * 0.3 + 0.1 * rng.standard_normal((120, 1))
    dist = S.distance_matrix(m)
    assert np.array_equal(dist, N.N242.distance_matrix(m))
    rows = np.arange(120)
    assert S.twonn_rows(dist, rows) == N.N242.twonn_rows(dist, rows)
    assert S.ratio(m, e) == N.N242.ratio(m, e)
    for f in ("participation", "components_90"):
        assert getattr(S, f)(e) == getattr(N, f)(e), f
    for k in (5, 10, 20):
        assert S.neighbour_r2(dist, e, k) == N.neighbour_r2(dist, e, k)
    assert S.gain_share(m, e) == N.gain_share(m, e)
    a, b = rng.standard_normal(200), rng.standard_normal(200)
    assert S.spearman(a, b) == N.spearman(a, b)
    print("copies: score244's statistics equal noise244's and noise242's exactly")


def bank(out, n=150, units=24, seed=0):
    return T242.fake_bank(out, n=n, units=units, latents=5, seed=seed)


def test_route(out):
    folder = out / "route"
    folder.mkdir(exist_ok=True)
    export, manifest, anchors = bank(folder)
    keep = AP.same_visit_subjects(manifest, anchors)
    _, ref = S242.code(("x", str(export), keep))
    units, counts, m, e, held_ids = S.load(str(export), keep)
    h = S.set_stats(m[counts["fit"]:], e[counts["fit"]:])
    assert abs(h["t_m"] - ref["held"]["twonn"]) < 1e-9, (h["t_m"], ref["held"]["twonn"])
    assert abs(h["nu"] - ref["held"]["noise_ratio"]) < 1e-12, (h["nu"], ref["held"]["noise_ratio"])
    assert counts == ref["counts"] and len(held_ids) == counts["read"] == h["subjects"]
    print(f"route: held-out TwoNN {h['t_m']:.6f} and noise ratio {h['nu']:.6f} equal stage 242's scorer "
          f"(fit / read {counts['fit']} / {counts['read']})")


def stand_in_codes(folder, widths, seeds=("42", "1", "2"), n=150):
    pairs = []
    for units in widths:
        for s in seeds:
            export, manifest, anchors = bank(folder, n=n, units=units, seed=int(s))
            pairs.append(f"2mm_c{units}_s{s}={export}")
    return pairs, manifest, anchors


def test_score(out):
    folder = out / "score"
    folder.mkdir(exist_ok=True)
    pairs, manifest, anchors = stand_in_codes(folder, (16, 24))
    one, two = folder / "one.json", folder / "two.json"
    for p in (one, two):
        p.unlink(missing_ok=True)
    a = S.score(str(one), manifest, anchors, pairs, jobs=1)
    b = S.score(str(two), manifest, anchors, pairs, jobs=2)
    assert a["codes"] == b["codes"] and a["widths"] == b["widths"], "two workers differ from one"
    before = one.read_text()
    S.score(str(one), manifest, anchors, pairs, jobs=1)
    assert one.read_text() == before, "a resumed run changed the report"
    row = a["codes"]["2mm_c16_s42"]
    assert row["counts"] == {"export": 150, "fit": 85, "read": 50}, row["counts"]
    assert row["held"]["subjects"] == 50 and row["train_sets"]["subjects"] == 50 and row["train_sets"]["draws"] == 5
    assert set(a["widths"]["2mm_c16"]["size_spearman"]) == {"42-1", "42-2", "1-2"}
    assert a["widths"]["2mm_c16"]["subjects"] == 50
    for p in (one, two):
        assert not ID.search(p.read_text()), f"an ID-like string in {p.name}"
    print("score: counts as documented, one worker = two workers, resumes, no ID-like string")


def shuffled_copy(export, out_path, seed=7):
    d = dict(np.load(export))
    rng = np.random.default_rng(seed)
    for split in ("val", "test"):
        order = rng.permutation(len(d[f"ids_{split}"]))
        d[f"ids_{split}"] = d[f"ids_{split}"][order]
        d[f"code_{split}"] = d[f"code_{split}"][:, order]
    np.savez(out_path, **d)


def test_id_alignment(out):
    folder = out / "align"
    folder.mkdir(exist_ok=True)
    pairs, manifest, anchors = stand_in_codes(folder, (16,))
    label, path = pairs[1].split("=", 1)
    shuffled = folder / "shuffled.npz"
    shuffled_copy(path, shuffled)
    a = S.score(str(folder / "a.json"), manifest, anchors, pairs, jobs=1)
    b = S.score(str(folder / "b.json"), manifest, anchors, [pairs[0], f"{label}={shuffled}", pairs[2]], jobs=1)
    for k, v in a["widths"]["2mm_c16"]["size_spearman"].items():
        assert abs(v - b["widths"]["2mm_c16"]["size_spearman"][k]) < 1e-12, (k, v)
    for key in ("t_m", "t_1", "t_2", "pr_e", "rn10", "k90_e"):
        assert abs(a["codes"][label]["held"][key] - b["codes"][label]["held"][key]) < 1e-9, key
    keep = AP.same_visit_subjects(manifest, anchors)
    fit = a["codes"][label]["counts"]["fit"]
    e_a, e_b = S.load(pairs[0].split("=", 1)[1], keep)[3][fit:], S.load(str(shuffled), keep)[3][fit:]
    naive = S.spearman(np.sqrt((e_a * e_a).sum(1)), np.sqrt((e_b * e_b).sum(1)))
    print(f"ID alignment: shuffled held-out rows give the same size correlations "
          f"({a['widths']['2mm_c16']['size_spearman']['42-1']:+.3f}); unmatched rows would give {naive:+.3f}")


def export_from(folder, name, codes, n):
    ids = np.array([f"{100 + i % 900:03d}_S_{1000 + i:04d}" for i in range(n)])
    n_train = 60 if n == 90 else (2 * n) // 3
    rest = n - n_train
    splits = {"train": slice(0, n_train), "val": slice(n_train, n_train + rest // 2), "test": slice(n_train + rest // 2, n)}
    path = folder / name
    np.savez(path, **{f"code_{k}": codes[:, s].astype(np.float32) for k, s in splits.items()},
             **{f"ids_{k}": ids[s] for k, s in splits.items()})
    return path


def test_direction(out):
    folder = out / "direction"
    folder.mkdir(exist_ok=True)
    n, units, d = 600, 64, 6
    _, manifest, anchors = bank(folder, n=n, units=8, seed=99)  # the manifest and anchors for n subjects
    rng = np.random.default_rng(5)
    c = rng.uniform(-1, 1, (n, d))
    f = np.sin(c @ rng.normal(0, 1.5, (d, units)) + rng.uniform(0, 2 * np.pi, units))
    noisy = np.stack([f + 0.35 * rng.standard_normal((n, units)) for _ in range(2)])
    smooth = np.stack([f + 0.6 * np.sin(c @ rng.normal(0, 1.5, (d, units)) + rng.uniform(0, 2 * np.pi, units))
                       for _ in range(2)])
    pairs = [f"2mm_c{units}_s42={export_from(folder, 'noisy.npz', noisy, n)}",
             f"2mm_c{units + 1}_s42={export_from(folder, 'smooth.npz', smooth, n)}"]
    r = S.score(str(folder / "dir.json"), manifest, anchors, pairs, jobs=1)["codes"]
    hn, hs = r[f"2mm_c{units}_s42"]["held"], r[f"2mm_c{units + 1}_s42"]["held"]
    assert hn["dv"] > 2 and hn["rn10"] < -0.05, hn
    assert abs(hs["dv"]) < 1.5 and hs["rn10"] > 0.1, hs
    assert hs["pr_e"] < hn["pr_e"], (hs["pr_e"], hn["pr_e"])
    print(f"direction: even noise dv {hn['dv']:+.2f}, R_N {hn['rn10']:+.3f}, PR(e) {hn['pr_e']:.1f}; smooth dv "
          f"{hs['dv']:+.2f}, R_N {hs['rn10']:+.3f}, PR(e) {hs['pr_e']:.1f} (noise ratios {hn['nu']:.3f} / {hs['nu']:.3f})")


def test_reader_parts():
    R.sim_cuts()
    held = {"t_m": 15.0, "nu": 0.2, "subjects": 396}
    codes = {R.label(u, s): {"held": dict(held), "counts": {"fit": 1016, "read": 396}} for u in R.WIDTHS for s in R.SEEDS}
    ref = {R.label(u, s): {"held": {"twonn": 15.0, "noise_ratio": 0.2}, "counts": {"fit": 1016, "read": 396}}
           for u in R.WIDTHS for s in R.SEEDS}
    assert R.gate_g(codes, ref) == []
    codes["2mm_c128_s1"]["held"]["t_m"] += 1e-4
    assert len(R.gate_g(codes, ref)) == 1
    codes["2mm_c128_s1"]["held"]["t_m"] -= 1e-4
    codes["2mm_c512_s2"]["held"]["nu"] += 1e-4
    assert len(R.gate_g(codes, ref)) == 1
    codes["2mm_c512_s2"]["held"]["nu"] -= 1e-4
    codes["2mm_c32_s42"]["counts"] = {"fit": 1015, "read": 396}
    assert len(R.gate_g(codes, ref)) == 1

    def table(dv, p, rn):
        return {u: {"dv": dv, "p": p, "rn": rn} for u in R.WIDTHS}

    cases = [((5.516, 0.870, 0.0), ("not even noise", "fewer directions", "tied to the person")),
             ((5.517, 0.871, -0.001), ("as even noise", "as spread as even noise", "not shown")),
             ((8.157, 1.0, -0.1), ("more than even noise", "as spread as even noise", "not shown")),
             ((8.156, 0.5, 0.3), ("as even noise", "fewer directions", "tied to the person"))]
    for (dv, p, rn), want in cases:
        r = R.rules(table(dv, p, rn))
        assert (r["rule1"], r["rule2"], r["rule3"]) == want, ((dv, p, rn), r)
    print("reader: the cuts equal the simulation's, gate G catches 1e-4, the rules at and beyond each cut")


def test_end_to_end(out):
    folder = out / "e2e"
    folder.mkdir(exist_ok=True)
    pairs, manifest, anchors = stand_in_codes(folder, R.WIDTHS, n=120)
    score_path = folder / "score.json"
    score_path.unlink(missing_ok=True)
    blob = S.score(str(score_path), manifest, anchors, pairs, jobs=2)
    keep = AP.same_visit_subjects(manifest, anchors)
    ref = {}
    for pair in pairs:
        label, path = pair.split("=", 1)
        units, counts, m, e, _ = S.load(path, keep)
        rows = np.arange(len(m))
        ref[label] = {"held": {"twonn": blob["codes"][label]["held"]["t_m"], "noise_ratio": blob["codes"][label]["held"]["nu"]},
                      "pool": {"twonn": S.twonn_rows(S.distance_matrix(m), rows)}, "counts": counts}
    ref_path = folder / "score242.json"
    ref_path.write_text(json.dumps({"codes": ref}))
    cal = {"pool0": {u: T242.linear_calibration(u) for u in R.WIDTHS},
           "held0": {u: T242.linear_calibration(u) for u in R.WIDTHS}}
    report = R.read(score_path, folder / "read.json", folder / "summary.txt", calibrations=cal, score242=ref_path)
    assert report["gate_g"] == [], report["gate_g"]
    text = (folder / "summary.txt").read_text() + (folder / "read.json").read_text()
    for needle in ("gate G passes", "VERDICT 1:", "VERDICT 2:", "VERDICT 3:", "S_V among the simulated worlds",
                   "no-noise calibration"):
        assert needle in text, needle
    assert not ID.search(text), "an ID-like string in the reader's output"
    r = report["rules"]
    print(f"end to end (stand-in): {r['rule1']} (S_V {r['s_v']:+.2f}), {r['rule2']} (S_P {r['s_p']:.3f}), "
          f"{r['rule3']} (S_N {r['s_n']:+.3f})")


def test_noise_free():
    rows = {"a": {"noise_ratio": 0.0, "twonn": 9.0}, "b": {"noise_ratio": 0.0, "twonn": 11.0}}
    ref = R.A150.calibrate_group(32, rows, "2mm", draws=1)
    mine = R.pooled_curves0(32, draws=1)
    assert mine["dimensions"] == ref["dimensions"] and mine["curves"] == ref["curves"], "pooled curves differ"
    held = R.R242.held_calibration(32, 0.0, 1)
    for curve in held["curves"].values():
        assert curve[-1] > curve[0] + 3, curve
    first = next(iter(mine["curves"]))
    print(f"no-noise calibrations: the pooled loop equals stage 150's calibrate_group at noise 0 (32 units, {first}: "
          f"{mine['curves'][first][0]:.2f} at D 7 to {mine['curves'][first][-1]:.2f} at D 32); the held-out loop runs "
          f"({held['curves'][first][0]:.2f} to {held['curves'][first][-1]:.2f})")


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    test_copies()
    test_route(out)
    test_score(out)
    test_id_alignment(out)
    test_direction(out)
    test_reader_parts()
    test_end_to_end(out)
    test_noise_free()
    print("TEST SCORE244 PASSES")
