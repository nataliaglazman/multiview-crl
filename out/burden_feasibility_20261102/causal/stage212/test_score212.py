"""Stage 212's scorer on stand-ins (no ADNI data).

1. Helpers:
   - the fast readout equals crop_gate.kernel_r2 column by column, and its predictions equal kernel_r2's
     cross_val_predict, on targets from strong signal to pure noise;
   - the tree cut gives scikit-learn's Ward clusters (AgglomerativeClustering, same connectivity) at each size;
   - the chosen parcel follows the training-fold scores, fold by fold;
   - the tissue split, the parcel names, the overlaps and R212's verdicts on either side of .02.
2. Selection at the real n (1,019), stand-in parcels: ten carry the same signal, thirty none. The plain best parcel's
   read is lifted above the shared true read; the parcel chosen on training folds is not. Printed, loosely asserted.
3. End to end on stage 197's stand-in builder (a fake 2 mm bank on a 40^3 grid, 112 subjects, a fake stage 156 work
   folder) with stage 200's grid parcels and a stage 200 GEO64 T1 report made by stage 156's own readout: every check
   passes, every part of the report is there, no ID-like string appears and the rules print. The reads at n = 112 mean
   nothing.
4. The checks bite: a changed GEO16 label, a stage 200 read moved by .01, and a fast readout with the wrong ridge
   each stop the job.

    python test_score212.py OUT_DIR
"""

import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stage197")]
import test_score197 as T7  # noqa: E402  (puts stage197, stage179, stage156 and the repo's folder on sys.path)
import crop_gate as G  # noqa: E402
import region_adni as R  # noqa: E402
import score212 as SC  # noqa: E402

SPLITS = ("train", "val", "test")


def kernel_pred(features, target, seed=0):
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.model_selection import GridSearchCV, KFold, cross_val_predict

    t = G.standardized(target.reshape(-1, 1))[:, 0]
    folds = KFold(5, shuffle=True, random_state=seed)
    return cross_val_predict(GridSearchCV(KernelRidge(kernel="rbf"), G.GRID, cv=3), G.standardized(features), t,
                             cv=folds)


def test_fast_readout():
    rng = np.random.default_rng(0)
    n, p = 160, 12
    x = rng.standard_normal((n, p))
    s = np.sin(x[:, 0]) + x[:, 1] * x[:, 2]
    targets = np.column_stack([s + e * rng.standard_normal(n) for e in (0.1, 1.0, 3.0)]
                              + [rng.standard_normal(n), 5 + 0 * s + 1e-3 * rng.standard_normal(n)])
    t, pred, inner = SC.fast_reads(x, targets)
    assert pred.shape == targets.shape and inner.shape == (SC.OUTER, targets.shape[1])
    worst = 0.0
    for j in range(targets.shape[1]):
        slow = G.kernel_r2(x, targets[:, j])
        assert abs(slow - SC.r2(t[:, j], pred[:, j])) < 1e-9, (j, slow, SC.r2(t[:, j], pred[:, j]))
        worst = max(worst, float(np.abs(kernel_pred(x, targets[:, j]) - pred[:, j]).max()))
    assert worst < 1e-8, worst
    print(f"fast readout: equals kernel_r2 on 5 targets, strong signal to pure noise (largest prediction difference "
          f"{worst:.1e})")


def test_cut():
    from sklearn.cluster import AgglomerativeClustering, ward_tree
    from sklearn.feature_extraction.image import grid_to_graph

    rng = np.random.default_rng(1)
    domain = np.zeros((9, 8, 7), bool)
    domain[1:8, 1:7, 1:6] = True
    domain[0, 0, 0] = True  # an island, joined by the completion
    x = rng.standard_normal((domain.sum(), 5))
    conn = grid_to_graph(*domain.shape, mask=domain)
    children, _, n_leaves, _ = ward_tree(x, connectivity=conn)
    for k in (2, 5, 17, 40):
        ours = SC.cut(children, n_leaves, k)
        theirs = AgglomerativeClustering(k, linkage="ward", connectivity=conn).fit(x).labels_
        pairs = set(zip(ours.tolist(), theirs.tolist()))
        assert len(pairs) == k == len(set(ours)) == len(set(theirs)), (k, len(pairs))
        assert ours[0] == 0 and (np.diff(np.unique(ours, return_index=True)[1]) > 0).all()
    print("tree cut: scikit-learn's Ward clusters at 2, 5, 17 and 40 (an island included), numbered by first voxel")


def test_chosen_and_verdicts():
    n = 50
    folds = SC.folds_of(n)
    preds = {f"P{i}": np.full((n, 2), float(i)) for i in range(3)}
    inners = {"P0": np.array([[0.3, 0.0]] * 5), "P1": np.array([[0.1, 0.5]] * 5), "P2": np.array([[0.2, 0.2]] * 5)}
    inners["P2"][3] = [0.9, 0.9]
    p, picks = SC.chosen(list(preds), preds, inners, folds, [0], np.ones(1))
    assert picks == ["P0", "P0", "P0", "P2", "P0"], picks
    assert (p[folds[3], 0] == 2).all() and (p[folds[0], 0] == 0).all() and (p[:, 1] == 0).all()
    p, picks = SC.chosen(list(preds), preds, inners, folds, [0, 1], np.array([1.0, 3.0]))
    assert picks == ["P1", "P1", "P1", "P2", "P1"], picks  # weighted: P1 .4, P2 .2 (fold 3: .9), P0 .075

    def v(w, geo, lo, hi, g="MTL"):
        bar = {"MTL": 0.0832, "DGM": 0.1372}
        return SC.verdicts({h: {"WARD": w, "GEO": geo, "interval": [lo, hi]} for h in SC.RULE_GROUPS}, bar)[
            "groups"][g]["verdict"]

    assert v(0.09, 0.06, 0.01, 0.05) == "learned parcels beat boxes and reach the mask"
    assert v(0.06, 0.03, 0.01, 0.05) == "beat boxes, short of the mask"  # .06 < .0632
    assert v(0.075, 0.065, 0.001, 0.03) == "no better than boxes (both reach the mask)"  # gain .01
    assert v(0.09, 0.065, -0.001, 0.06) == "no better than boxes (both reach the mask)"  # interval crosses zero
    assert v(0.05, 0.06, -0.03, 0.01) == "no better than boxes"
    assert v(0.03, 0.06, -0.05, -0.01) == "worse than boxes"
    assert v(0.13, 0.10, 0.01, 0.05, "DGM") == "learned parcels beat boxes and reach the mask"  # need .1172
    assert v(0.11, 0.08, 0.01, 0.05, "DGM") == "beat boxes, short of the mask"

    domain = np.zeros((4, 4, 4), bool)
    domain[:, :, :2] = True
    boxes = np.full(domain.shape, -1, np.int16)
    boxes[domain] = 0
    boxes[2:, :, :2] = 1
    mean = np.where(domain, np.indices(domain.shape)[1] - 1.5, 0)[domain]  # dark, middle, bright along y
    lab, centres = SC.tissue_parcels(mean, domain, boxes)
    assert centres == sorted(centres) and (lab[~domain] == -1).all()
    assert set(SC.parcel_names("TIS64", lab)) <= {f"TIS64_{b:02d}{c}" for b in (0, 1) for c in "dmb"}
    assert lab[0, 0, 0] == 0 and lab[0, 3, 0] == 2 and lab[3, 0, 0] == 3
    assert list(SC.parcel_names("GEO128", np.arange(120).reshape(2, 3, 20)))[:2] == ["GEO128_000", "GEO128_001"]
    crop = np.zeros(domain.shape, bool)
    crop[0, 0, :] = True
    o = SC.overlap(lab == 0, {"MT": crop})["MT"]
    assert o["of_crop"] == 0.5 and 0 < o["of_parcel"] <= 1
    print("chosen parcel, fold by fold (columns weighted); tissue split; names; overlaps; R212 on either side of .02")


def test_selection(jobs=8):
    """Stand-in parcels at n = 1,019: ten share one signal (true R2 about .08 each), thirty carry none."""
    from joblib import Parallel, delayed

    rng = np.random.default_rng(212)
    n, shared, empty = 1019, 10, 30
    y = rng.standard_normal(n)
    feats = [np.column_stack([y + 3.3 * rng.standard_normal(n)] + [rng.standard_normal(n) for _ in range(7)])
             for _ in range(shared)] + [rng.standard_normal((n, 8)) for _ in range(empty)]
    targets = y.reshape(-1, 1) + 0.0 * rng.standard_normal((n, 1))
    res = Parallel(n_jobs=jobs, backend="loky")(delayed(SC.fast_reads)(f, targets) for f in feats)
    t = res[0][0]
    preds = {f"P{i:02d}": r[1] for i, r in enumerate(res)}
    inners = {f"P{i:02d}": r[2] for i, r in enumerate(res)}
    reads = {c: SC.r2(t[:, 0], p[:, 0]) for c, p in preds.items()}
    plain = max(reads.values())
    true = float(np.mean([reads[f"P{i:02d}"] for i in range(shared)]))
    p, picks = SC.chosen(list(preds), preds, inners, SC.folds_of(n), [0], np.ones(1))
    ch = SC.r2(t[:, 0], p[:, 0])
    empty_best = max(reads[f"P{i:02d}"] for i in range(shared, shared + empty))
    print(f"selection at n = 1,019: the ten signal parcels read {true:.3f} on average; the plain best of forty "
          f"{plain:.3f}; chosen on training folds {ch:.3f} (picks {sorted(set(picks))}); the best empty parcel "
          f"{empty_best:.3f}")
    assert plain > true + 0.005 and ch < plain + 0.01 and abs(ch - true) < 0.03 and empty_best < 0.02
    assert all(int(c[1:]) < shared for c in picks)


def build(out):
    bank, work = T7.build(out)
    x = np.load(bank / "train_t1.npy").astype(np.float32)
    fl = np.load(bank / "train_flair.npy").astype(np.float32)
    sd = np.maximum(x.std(0), fl.std(0))
    domain = sd > R.DOMAIN * sd.max()
    np.savez_compressed(work / "parcels.npz", GEO8=R.geometric(domain, 8), GEO16=R.geometric(domain, 16),
                        domain=domain)
    # stage 200's GEO64 T1 reads, as score200 made them: crop_voxels, pcs, read_crop
    z, _, ff, _ = R.load_work(work)
    groups = R.column_groups()
    unique = R.unique_parts(z, groups, 8)
    geo = R.geometric(domain, 64)
    masks = {f"GEO64_{i:02d}": geo == i for i in range(64)}
    vox, _ = R.crop_voxels(bank, masks)
    where = R.bank_index(bank)
    ids = list(where)
    from joblib import Parallel, delayed

    feats = {}
    for c in masks:
        per = {sp: vox[(sp, "T1")][c] for sp in SPLITS}
        feats[c] = R.pcs(per["train"], np.stack([per[where[s][0]][where[s][1]] for s in ids]))
    rows = Parallel(n_jobs=8, backend="loky")(
        delayed(R.read_crop)(c, "t1", feats[c], z, unique, groups, int(masks[c].sum())) for c in masks)
    (out / "stage200_score.json").write_text(json.dumps({"t1": {"GEO64": {c: row for c, _, row in rows}}}))
    return bank, work


def args(out, work, name, cached200="stage200_score.json"):
    return [str(out / name), "--work", str(work), "--bank", str(out / "bank"), "--crops", str(out / "crops_anat.npz"),
            "--cached156", str(out / "stage156_score.json"), "--cached200", str(out / cached200), "--jobs", "8",
            "--parcels-out", str(out / f"{name}.parcels.npz"), "--subjects-from-bank"]


def test_end_to_end(out):
    bank, work = build(out)
    SC.MIN_VOXELS, SC.VENT_RAW_CHECK = 8, -1.0  # the stand-in's domain is small and its reads mean nothing
    start = time.time()
    SC.main(args(out, work, "score.json"))
    SC.main(["rules", str(out / "score.json"), "--summary", str(out / "rules.txt")])
    rep = json.loads((out / "score.json").read_text())
    assert "stopped" not in rep, rep.get("stopped")
    for part in ("fast_check", "mask", "ward", "sizes", "skipped", "sets", "stage200_check", "families", "null",
                 "best_described", "vent_check", "differences", "r212"):
        assert part in rep, f"the report lacks {part}"
    assert set(rep["sets"]) == set(SC.set_names())
    # the stand-in stage 200 report was read in this process; score212 reads in workers, where a different BLAS
    # thread count moves the components' last digits (the cluster job pins every library to one thread)
    assert rep["fast_check"]["max_diff"] < 1e-9 and rep["stage200_check"]["max_diff"] < 1e-5, (
        rep["fast_check"], rep["stage200_check"])
    for s in SC.set_names():
        k = int(s[3:] if s.startswith("GEO") else s[4:]) if s != SC.TISSUE else None
        if k:
            assert rep["sizes"][s]["parcels"] + len(rep["skipped"][s]) == k, (s, rep["sizes"][s])
    for fam in SC.FAMILIES:
        for g in SC.RULE_GROUPS:
            f = rep["families"][fam]["unique"][g]
            assert len(f["picks"]) == SC.OUTER and all(c.startswith(fam) for c in f["picks"])
            assert f["interval"][0] <= f["interval"][1]
    lab = np.load(out / "score.json.parcels.npz")
    domain = lab["domain"]
    for s in SC.set_names():
        assert ((lab[s] >= 0) == domain).all(), s
    assert np.array_equal(lab["GEO64"], R.geometric(domain, 64))
    assert "_S_" not in json.dumps(rep), "an ID-like string in the report"
    assert "rule R212:" in (out / "rules.txt").read_text()
    print(f"end to end: passes in {time.time() - start:.0f} s; {rep['r212']['verdict']} (stand-in, n = 112)")
    return work


def expect_stop(out, work, name, words, cached200="stage200_score.json"):
    try:
        SC.main(args(out, work, name, cached200))
    except SystemExit as e:
        assert words in str(e), e
    else:
        raise AssertionError(f"not caught: {words}")
    rep = json.loads((out / name).read_text())
    assert words in rep["stopped"], rep["stopped"]
    return rep


def test_checks_bite(out, work):
    bad = out / "work_bad"
    shutil.copytree(work, bad, dirs_exist_ok=True)
    p = dict(np.load(bad / "parcels.npz"))
    g = p["GEO16"].copy()
    g[p["GEO16"] == 0], g[p["GEO16"] == 1] = 1, 0
    p["GEO16"] = g
    np.savez_compressed(bad / "parcels.npz", **p)
    rep = expect_stop(out, bad, "score_bad16.json", "reproduce stage 156's GEO16")
    assert "sets" not in rep

    c200 = json.loads((out / "stage200_score.json").read_text())
    c200["t1"]["GEO64"]["GEO64_05"]["unique"]["MTL"] += 0.01
    (out / "stage200_moved.json").write_text(json.dumps(c200))
    rep = expect_stop(out, work, "score_bad200.json", "does not reproduce stage 200", "stage200_moved.json")
    assert "GEO64_05" in rep["stage200_check"]["worst"] and "families" not in rep

    solve = SC.solve_pos
    SC.solve_pos = lambda k, y, alpha: solve(k, y, alpha * 2)
    try:
        rep = expect_stop(out, work, "score_badfast.json", "the fast readout differs")
    finally:
        SC.solve_pos = solve
    assert "sets" not in rep
    print("checks bite: a changed GEO16 label, a stage 200 read moved by .01 and a wrong ridge each stop the job")


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    test_fast_readout()
    test_cut()
    test_chosen_and_verdicts()
    test_selection()
    work = test_end_to_end(out)
    test_checks_bite(out, work)
    print("TEST SCORE212 PASSES")
