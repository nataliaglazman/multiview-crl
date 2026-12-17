"""Stage 243's scorer on stand-ins (stage 190's stand-in banks, built by adni_bank.py's own functions; no ADNI data).

Stand-in worlds have ADNI's 1,019 subjects (amendment A1: at stage 190's 112, the readout's loss to noise differs
between the sizes enough to call a null "more").
1. Helpers: the grid offsets on the real and the stand-in grid are adni_bank.py's (stage 190's geometry test); to_1mm
   splits each 2 mm voxel into eight on the 1 mm grid and stops when a domain voxel would wrap; wide_pcs at 64
   components is stage 156's pcs exactly; the rule calls at .035 and .02 and what follows.
2. End to end, run as a script, on stand-in banks with no fine detail: every gate passes; the 2 mm reads reproduce a
   stage 235 report made by stage 235's own functions exactly; every 1 mm box holds 8 times its 2 mm voxels; no call is
   "more"; the verdicts are the rule functions of the stored comparisons; no ID-like string; the rules print.
3. Positive control: a one-voxel checkerboard whose amplitude follows the DGM own parts, planted in one box of the T1
   scans only (2 mm block means cancel it): R243b calls DGM "more", R243a does not.
4. The checks bite: a stopped stage 235 report, a moved stage 235 read, 1 mm ids out of order and a 2 mm bank cut one
   voxel off each stop the job.

    python test_score243.py OUT_DIR [--reuse-null]   (--reuse-null: check a finished null world's saved report again
                                                      instead of rerunning it)
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
C = HERE.parent
sys.path[:0] = [str(HERE)] + [str(C / f"stage{s}") for s in (235, 225, 223, 221, 218, 214, 213, 212, 190, 179, 156,
                                                             90)] + [
    str(D), str(D.parent / "regional_pilot_20261028" / "shim"), str(D.parents[1])]
import adni_bank as B  # noqa: E402
import core235 as K  # noqa: E402
import crop_gate as G  # noqa: E402
import region_adni as R  # noqa: E402
import score190 as S90  # noqa: E402
import score212 as SC2  # noqa: E402
import score223 as SC3  # noqa: E402
import score235 as S35  # noqa: E402
import score243 as SC  # noqa: E402
import test_score190 as T90  # noqa: E402

T0 = time.time()
JOBS = 6
GRID, RES1, RES2 = T90.GRID, T90.RES1, T90.RES2
SPLITS = {"train": 815, "val": 102, "test": 102}  # ADNI's 1,019 subjects (amendment A1; stage 190's 112 called a null
T90.SPLITS = SPLITS  # "more"): write_bank reads its module's splits
BOXES = 12
ENV = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p), OMP_NUM_THREADS="1",
           MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")


def say(text):
    print(f"[{time.time() - T0:5.0f} s] {text}", flush=True)


# --- 1. helpers ------------------------------------------------------------------------------------------------------


def test_helpers():
    T90.test_geometry()
    lab = np.full((4, 5, 4), -1)
    lab[1:3, 1:4, 1:3] = 7
    up = SC.to_1mm(lab, (-1, 0, -1), -1)
    assert up.shape == (8, 10, 8) and (up == 7).sum() == 8 * (lab == 7).sum()
    assert (up[1:5, 2:8, 1:5] == 7).all() and up[0].max() == -1, "the split is not moved by one 1 mm voxel"
    edge = lab.copy()
    edge[0, 2, 2] = 3
    try:
        SC.to_1mm(edge, (-1, 0, -1), -1)
        raise AssertionError("a box touching the wrapped edge was accepted")
    except ValueError:
        pass
    rng = np.random.default_rng(0)
    tr, rows = rng.standard_normal((90, 300)), rng.standard_normal((50, 300))
    assert np.array_equal(SC.wide_pcs(tr, rows, 64), R.pcs(tr, rows)), "wide_pcs(64) is not stage 156's pcs"
    assert SC.wide_pcs(tr, rows).shape == (50, 90)
    assert SC.call(0.035, [0.001, 0.07]) == "more" and SC.call(0.034, [0.001, 0.07]) == "no different"
    assert SC.call(0.05, [-0.001, 0.1]) == "no different" and SC.call(-0.035, [-0.07, -0.001]) == "less"
    assert SC.call(0.025, [0.01, 0.04], SC.DESCRIBED_MARGIN) == "more"
    none = {r: {g: "no different" for g in SC.RULE_GROUPS} for r in SC.RULES}
    assert SC.follows(none).startswith("this check gives no reason")
    some = json.loads(json.dumps(none))
    some["R243b"]["DGM"] = "more"
    assert "R243b DGM" in SC.follows(some) and "worth proposing" in SC.follows(some)
    say("helpers: offsets (-1, 0, -1) as adni_bank.py; to_1mm splits, moves and guards; wide_pcs(64) = pcs; calls")


# --- the stand-in world ----------------------------------------------------------------------------------------------


def scans(rng, n, latent, plant=None):
    """Stage 190's stand-in scans without its fine detail: a ball of tissue whose smooth patterns follow the latents,
    plus voxel noise. `plant` = (slab masks on the input grid, amplitudes (n, slabs)) adds a one-voxel checkerboard to
    the T1 scans only."""
    c = (np.indices(GRID) - (np.array(GRID)[:, None, None, None] - 1) / 2) / 20
    ball = (c ** 2).sum(0) < 0.8 ** 2
    smooth = np.stack([np.cos(np.pi * (k + 1) * c[k % 3] + k) for k in range(6)])
    checker = (-1.0) ** np.indices(GRID).sum(0)
    out = {}
    for view in ("t1", "flair"):
        mix = rng.standard_normal((6, 6))
        x = np.einsum("nk,kxyz->nxyz", latent @ mix, smooth) + 3.0
        x += 0.3 * rng.standard_normal((n,) + GRID)
        if plant is not None and view == "t1":
            slabs, amp = plant
            for j, m in enumerate(slabs):
                x += amp[:, j, None, None, None] * (checker * m)[None]
        out[view] = (x * ball).astype(np.float32)
    return out, ball


def input_cells():
    """Per input voxel, its 2 mm voxel (ii, jj, kk) and whether it lies in the 2 mm box: input voxel x lies in 2 mm
    voxel (x - start) // 2 (adni_bank.py's geometry through stage 190's bank_start)."""
    idx = []
    for n in GRID:
        i = (np.arange(n) - S90.bank_start(n, 2, RES2)) // 2
        idx.append(np.where((i >= 0) & (i < RES2), i, -1))
    ii, jj, kk = np.meshgrid(*idx, indexing="ij")
    return ii, jj, kk, (ii >= 0) & (jj >= 0) & (kk >= 0)


def input_labels(labels2):
    """The 2 mm label map on the input grid."""
    ii, jj, kk, ok = input_cells()
    out = np.full(GRID, -1)
    out[ok] = labels2[ii[ok], jj[ok], kk[ok]]
    return out


def whole_cells(ball):
    """The 2 mm voxels whose input voxels all lie in the brain: only there do 2 mm block means cancel a checkerboard
    (block_mean averages a part-brain block over its brain voxels alone)."""
    ii, jj, kk, ok = input_cells()
    edge = np.zeros((RES2,) * 3, bool)
    m = ok & ~ball
    edge[ii[m], jj[m], kk[m]] = True
    return ~edge


def published_235(out, work, bank2, parcels, name="stage235_score.json"):
    """A stand-in stage 235 report: pass A's box reads (T1 and FLAIR) by stage 235's own path (box_tasks: stacked rows,
    family, the published R223a fields)."""
    z, _, _, _ = R.load_work(work)
    groups = R.column_groups()
    lay = S35.Layout(z, R.unique_parts(z, groups, JOBS), groups, K.outer_splits(len(z)))
    p = np.load(parcels)
    labels, domain = p[SC.SET], p["domain"].astype(bool)
    named = SC2.parcel_names(SC.SET, labels)
    flat = labels[domain]
    where = R.bank_index(bank2)
    subjects = list(where)
    from joblib import Parallel, delayed

    tasks = []
    for key, prefix in (("t1", "T1"), ("flair", "FLAIR")):
        dom = SC3.masked_voxels(bank2, domain, key)
        rows = np.stack([dom[where[s][0]][where[s][1]] for s in subjects])
        for c, v in named.items():
            cols = np.flatnonzero(flat == v)
            tasks.append((f"{prefix}|{c}", dom["train"][:, cols], rows[:, cols]))
    res = {r["name"]: r for r in Parallel(n_jobs=JOBS, backend="loky", max_nbytes=None)(
        delayed(S35.read_both)(name, tr, rows, lay.targets, lay.u, lay.honest, lay.splits) for name, tr, rows in tasks)}
    comp = {}
    for d in SC.DESIGNS:
        comp[d] = {"R223a": {}}
        for g in SC.GROUPS:
            rt = S35.family(lay, [f"T1|{c}" for c in named], res, d, g)[0]
            rf = S35.family(lay, [f"FLAIR|{c}" for c in named], res, d, g)[0]
            comp[d]["R223a"][g] = {"x": "T1", "y": "FLAIR", "read": rt, "against_read": rf, "gain": rt - rf}
    (out / name).write_text(json.dumps({"stage": 235, "comparisons": comp}))


def build(out, plant=False, shifted=False):
    """Stand-in banks (1 mm and 2 mm from the same input scans), a stage 156 work folder (z only), stand-in GEO256 boxes
    and a stage 235 report. With `plant`, the T1 scans carry a one-voxel checkerboard in the most central box, one slab
    per DGM column, its amplitude that column's own part. With `shifted`, the 2 mm bank is cut from scans moved by one
    voxel."""
    out.mkdir(parents=True, exist_ok=True)
    n = sum(SPLITS.values())
    ids = [f"stand{i:04d}" for i in range(n)]
    groups = R.column_groups()
    k = sum(len(c) for c in groups.values())

    def draw():
        rng = np.random.default_rng(243)
        latent = rng.standard_normal((n, 6))
        z = G.standardized(latent @ rng.standard_normal((6, k)) + 0.7 * rng.standard_normal((n, k)))
        return rng, latent, z

    rng, latent, z = draw()
    x, ball = scans(rng, n, latent)
    scans2 = {v: T90.bank_scans(s, ball, 2, RES2) for v, s in x.items()}
    domain = (scans2["t1"] != 0).all(0)
    labels = R.geometric(domain, BOXES)
    named = SC2.parcel_names(SC.SET, labels)
    centre = np.argwhere(domain).mean(0)
    box = min(named, key=lambda c: np.linalg.norm(np.argwhere(labels == named[c]).mean(0) - centre))
    if plant:
        u = R.unique_parts(z, groups, JOBS)[:, groups["DGM"]]
        amp = (u - u.mean(0)) / u.std(0)
        region = input_labels(np.where((labels == named[box]) & whole_cells(ball), 1, -1)) == 1
        assert region.any() and ball[region].all(), "no planted cell lies wholly inside the ball"
        xs = np.argwhere(region)[:, 0]
        cuts = np.quantile(xs, np.linspace(0, 1, amp.shape[1] + 1))
        coord = np.indices(GRID)[0]
        slabs = [region & (coord >= lo) & ((coord < hi) if j < amp.shape[1] - 1 else (coord <= hi))
                 for j, (lo, hi) in enumerate(zip(cuts[:-1], cuts[1:]))]
        rng, latent, z = draw()
        x, ball = scans(rng, n, latent, (slabs, amp))
        again = {v: T90.bank_scans(s, ball, 2, RES2) for v, s in x.items()}
        assert all(np.abs(again[v].astype(np.float32) - scans2[v].astype(np.float32)).max() < 0.01 for v in again), \
            "the planted checkerboard does not cancel in the 2 mm block means"
    T90.write_bank(out / "bank1", ids, {v: T90.bank_scans(s, ball, 1, RES1) for v, s in x.items()}, 1, RES1)
    if shifted:
        x, ball = {v: np.roll(s, 1, axis=2) for v, s in x.items()}, np.roll(ball, 1, axis=2)
    T90.write_bank(out / "bank2", ids, {v: T90.bank_scans(s, ball, 2, RES2) for v, s in x.items()}, 2, RES2)
    work = out / "work"
    work.mkdir(exist_ok=True)
    np.savez(work / "inputs.npz", z=z)
    np.savez_compressed(out / "parcels212.npz", **{SC.SET: labels, "domain": domain})
    if not shifted:
        published_235(out, work, out / "bank2", out / "parcels212.npz")
    return work, box


def run(out, work, box, name="score.json", bank1="bank1", c235="stage235_score.json"):
    argv = [sys.executable, str(HERE / "score243.py"), str(out / name), "--bank", str(out / "bank2"), "--bank1",
            str(out / bank1), "--work", str(work), "--parcels", str(out / "parcels212.npz"), "--cached235",
            str(out / c235), "--anchor-boxes", box, "--jobs", str(JOBS), "--subjects-from-bank"]
    return subprocess.run(argv, env=ENV, capture_output=True, text=True)


def finished(out, work, box, tag):
    res = run(out, work, box)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    rules = subprocess.run([sys.executable, str(HERE / "score243.py"), "rules", str(out / "score.json"), "--summary",
                            str(out / "rules.txt")], env=ENV, capture_output=True, text=True)
    assert rules.returncode == 0, rules.stderr[-3000:]
    return checked(out, tag)


def checked(out, tag):
    rep = json.loads((out / "score.json").read_text())
    assert "stopped" not in rep, rep.get("stopped")
    for part in ("offsets", "alignment", "subjects", "base_check", "voxels", "read_check", "reads", "picks", "anchors",
                 "comparisons", "verdicts", "verdicts_described_margin", "verdicts_original", "follows"):
        assert part in rep, f"{tag}: the report lacks {part}"
    assert rep["offsets"] == [-1, 0, -1] and rep["voxels"]["eight_times"], (rep["offsets"], rep["voxels"])
    assert min(min(v["r"]) for v in rep["alignment"].values()) > 0.999, rep["alignment"]
    assert rep["read_check"]["reads"] == 12 and rep["read_check"]["max_diff"] < 1e-9, rep["read_check"]
    for d in SC.DESIGNS:
        assert rep["verdicts" if d == "corrected" else "verdicts_original"] == SC.verdicts(rep["comparisons"][d])
        for view in SC.VIEWS:
            for g in SC.GROUPS:
                c = rep["comparisons"][d][view][g]
                assert abs(c["gain"] - (rep["reads"][d][f"{view}_1mm"][g] - rep["reads"][d][f"{view}_2mm"][g])) < 1e-12
    assert rep["verdicts_described_margin"] == SC.verdicts(rep["comparisons"]["corrected"], SC.DESCRIBED_MARGIN)
    assert rep["follows"] == SC.follows(rep["verdicts"])
    assert len(rep["anchors"]["corrected"]) == 8, sorted(rep["anchors"]["corrected"])
    assert "_S_" not in json.dumps(rep), "an ID-like string in the report"
    text = (out / "rules.txt").read_text()
    assert "VERDICTS:" in text and "rule R243a FLAIR DGM" in text and "rule R243b T1 MTL" in text
    return rep, text


# --- 2-4 -------------------------------------------------------------------------------------------------------------


def test_end_to_end(out, reuse=False):
    if reuse:  # a finished null world's saved report, checked again (its code path is unchanged since it ran)
        work = out / "work"
        box = next(iter(json.loads((out / "score.json").read_text())["voxels"]["anchors"]))
        rep, text = checked(out, "no fine detail (reused)")
        say(f"null world reused from the previous run ({out}), its saved report checked again")
    else:
        work, box = build(out)
        rep, text = finished(out, work, box, "no fine detail")
    calls = [rep[k][r][g] for k in ("verdicts", "verdicts_original") for r in SC.RULES for g in SC.RULE_GROUPS]
    gaps = {f"{d} {v} {g}": rep["comparisons"][d][v][g]["gain"] for d in SC.DESIGNS for v in SC.VIEWS for g in SC.GROUPS}
    big = max(gaps, key=lambda k: abs(gaps[k]))
    say(f"null world: 1 mm minus 2 mm gaps " + ", ".join(f"{k} {x:+.3f}" for k, x in gaps.items()))
    assert "more" not in calls, rep["verdicts"]
    say(f"end to end (no fine detail, {rep['subjects']} subjects): every gate passes (12 published reads exact); no "
        f"call is more; largest gap {big} {gaps[big]:+.3f}; {text.strip().splitlines()[-1]}")
    return work, box


def test_positive_control(out):
    work, box = build(out, plant=True)
    rep, text = finished(out, work, box, "planted")
    v = rep["verdicts"]
    c = rep["comparisons"]["corrected"]
    assert v["R243b"]["DGM"] == "more", (v, c["T1"]["DGM"])
    assert v["R243a"]["DGM"] != "more", (v, c["FLAIR"]["DGM"])
    assert rep["follows"].startswith("a 1 mm box model is worth proposing")
    say(f"positive control: T1 DGM 1 mm minus 2 mm {c['T1']['DGM']['gain']:+.3f} "
        f"[{c['T1']['DGM']['interval'][0]:+.3f}, {c['T1']['DGM']['interval'][1]:+.3f}] -> more; FLAIR DGM "
        f"{c['FLAIR']['DGM']['gain']:+.3f} -> {v['R243a']['DGM']}")


def expect_stop(out, work, box, words, **kw):
    res = run(out, work, box, name="stop.json", **kw)
    text = res.stdout + res.stderr
    assert res.returncode != 0 and words in text, (words, text[-2000:])
    rep = json.loads((out / "stop.json").read_text())
    assert words in rep["stopped"], rep["stopped"]
    (out / "stop.json").unlink()


def test_checks_bite(out, work, box):
    (out / "stopped_235.json").write_text(json.dumps({"stopped": "a stand-in failure"}))
    expect_stop(out, work, box, "stopped report", c235="stopped_235.json")
    moved = json.loads((out / "stage235_score.json").read_text())
    moved["comparisons"]["corrected"]["R223a"]["MTL"]["read"] += 0.01
    (out / "moved_235.json").write_text(json.dumps(moved))
    expect_stop(out, work, box, "G1", c235="moved_235.json")
    shutil.copytree(out / "bank1", out / "bank1_reordered", dirs_exist_ok=True)
    ids = np.load(out / "bank1_reordered" / "train_ids.npy", allow_pickle=True)
    ids[[0, 1]] = ids[[1, 0]]
    np.save(out / "bank1_reordered" / "train_ids.npy", ids, allow_pickle=True)
    expect_stop(out, work, box, "G2", bank1="bank1_reordered")
    shifted = out / "shifted"
    work_s, box_s = build(shifted, shifted=True)
    shutil.copy(out / "stage235_score.json", shifted / "stage235_score.json")
    expect_stop(shifted, work_s, box_s, "G3: alignment fails")
    say("checks bite: a stopped stage 235 report, a moved stage 235 read, 1 mm ids out of order and a 2 mm bank cut "
        "one voxel off each stop the job")


def main(out, reuse_null=False):
    out = Path(out)
    if reuse_null:
        assert (out / "null" / "score.json").exists(), "no null world to reuse"
        for p in out.iterdir():
            if p.name != "null":
                shutil.rmtree(p)
        for p in ("shifted", "bank1_reordered"):
            shutil.rmtree(out / "null" / p, ignore_errors=True)
    elif out.exists():
        shutil.rmtree(out)
    test_helpers()
    work, box = test_end_to_end(out / "null", reuse_null)
    test_positive_control(out / "planted")
    test_checks_bite(out / "null", work, box)
    say("TEST SCORE243 PASSES")


if __name__ == "__main__":
    args = [x for x in sys.argv[1:] if x != "--reuse-null"]
    main(args[0] if args else "/tmp/test_score243", "--reuse-null" in sys.argv[1:])
