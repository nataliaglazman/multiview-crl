"""Stage 256's re-read on stand-ins: no ADNI data.

basics   the outcome's words at their thresholds; a cross-fitted code read fold by fold is the plain read when every fold
         has one code, under O, W and W held to O's settings, and a fold's code moves only its own held people; W held to
         O's settings is O; the kept half-precision features and heads give the training run's codes again, and a head
         of another fold or seed is told apart by its input means. Then made-up boxes at ADNI's 1,019 people:
           same    the code alone holds MTL, the T1 components hold DGM as well as the code does: kept and not kept
                   under both readers, and both stand;
           curved  the T1 components hold both groups as a curve that only W reads, the code holds them plainly but
                   weaker: kept under O, not kept under W, and both change clearly;
           fine    one dominant T1 component holds both groups as a wave so short that W sits at its largest gamma in
                   every fit and still reads it: grid-limited, not ruled.
end      test_score256's mixed world (1,019 stand-in people, 4 boxes, a random network for SimCLR): the first job, then
         the re-read run as a script on what that job kept. O must give the first job's reads and words again and both
         verdicts must stand. Then every gate stops the re-read with no reads and no verdict.

    python test_reread256.py basics|end OUT_DIR       (OUT_DIR must not exist; it is removed at the end)
Each part's last line names it and the checksums of the code it ran; submit_s256w.sh wants both.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stage257"), str(HERE.parent / "stage254"), str(HERE.parent / "stage252")]
import test_score256 as T  # noqa: E402  (sets the study's paths; the mixed world, its first job and its helpers)
import torch  # noqa: E402
import core235 as K  # noqa: E402
import core257 as W  # noqa: E402
import heads256 as H  # noqa: E402
import nets252 as N  # noqa: E402
import region_adni as R  # noqa: E402
import reread256 as RR  # noqa: E402
import score235 as S35  # noqa: E402
import score256 as SC  # noqa: E402

say, SPLITS = T.say, T.SPLITS
JOBS = int(os.environ.get("JOBS", T.T2.JOBS))
ENV = dict(T.ENV, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
CODE = ("reread256.py", "score256.py", "heads256.py", "../stage257/core257.py", "../stage257/score257.py",
        "../stage254/core254.py")


# --- basics ----------------------------------------------------------------------------------------------------------


def gains(o, w, clear=True):
    """One comparison: the gain under O and under W, tight intervals, and a shift that is clear of zero or not."""
    half = 0.005 if clear else abs(w - o) + 0.01
    return {"O": (o, o - 0.01, o + 0.01), "W": (w, w - 0.01, w + 0.01), "shift": (w - o, w - o - half, w - o + half)}


def test_words():
    good = gains(0.08, 0.08)

    def run(per_seed, ends=None):
        """per_seed: three (own, t1) pairs of comparisons, the same for both groups."""
        comp = {str(s): {k: {g: c for g in RR.GROUPS} for k, c in zip(("own", "t1"), pair)} for s, pair in zip(RR.SEEDS, per_seed)}
        won = {r: RR.under(comp, r) for r in RR.READERS}
        ends = ends or {s: 0.0 for s in RR.RULED}
        return [RR.outcome(g, won, comp, ends)[:2] for g in RR.RULE_GROUPS], won, comp

    def one(per_seed, ends=None):
        out, won, _ = run(per_seed, ends)
        assert out[0] == out[1]
        return (*out[0], won["O"]["MTL"]["kept"], won["W"]["MTL"]["kept"])

    assert one([(good, good)] * 3) == ("stands", 0, True, True)
    assert one([(good, gains(0.08, 0.0299))] * 2 + [(good, good)]) == ("changes clearly", 2, True, False)
    assert one([(good, gains(0.08, 0.0299, clear=False))] * 2 + [(good, good)]) == ("changes at the margin", 0, True, False)
    assert one([(good, gains(0.08, 0.01)), (good, gains(0.08, 0.01, clear=False)), (good, good)]) == (
        "changes at the margin", 1, True, False)
    assert one([(good, gains(0.08, 0.03))] * 3) == ("stands", 0, True, True)  # .03 itself still clears
    low = {"O": (0.08, 0.01, 0.2), "W": (0.08, -0.001, 0.2), "shift": (0.0, -0.05, 0.05)}  # W's interval reaches zero
    assert one([(good, low)] * 2 + [(good, good)]) == ("changes at the margin", 0, True, False)
    # a pass gained: every comparison that rose must be clear
    up, vague = gains(0.01, 0.06), gains(0.01, 0.06, clear=False)
    assert one([(up, up)] * 2 + [(good, good)]) == ("changes clearly", 2, False, True)
    assert one([(up, vague)] * 2 + [(good, good)]) == ("changes at the margin", 0, False, True)
    assert one([(good, up)] * 2 + [(up, good)]) == ("changes clearly", 3, False, True)
    # only a seed whose own pass changed the verdict's way counts, and only a comparison that cleared the margin can flip
    fall, soft = gains(0.08, 0.01), gains(0.08, 0.01, clear=False)
    assert one([(good, fall), (good, soft), (fall, gains(0.01, 0.01))]) == ("changes at the margin", 1, True, False)
    assert one([(good, fall), (good, soft), (good, gains(0.01, -0.06))]) == ("changes at the margin", 1, True, False)
    assert one([(good, fall), (good, fall), (good, gains(0.01, -0.06))]) == ("changes clearly", 2, True, False)
    assert one([(good, up), (good, vague), (fall, up)]) == ("changes at the margin", 1, False, True)
    assert one([(good, up), (up, vague), (up, up)]) == ("changes clearly", 2, False, True)
    _, won, comp = run([(good, fall), (good, soft), (good, good)])
    seeds = RR.outcome("MTL", won, comp, {s: 0.0 for s in RR.RULED})[2]
    assert [(v["O"], v["W"]) for v in seeds.values()] == [(True, False), (True, False), (True, True)]
    assert seeds["42"]["calls"]["t1"] == {"O": "above", "W": "level", "flips": True, "clear": True}
    # the grid's end: one ruled representation past a tenth blocks the ruling; a tenth itself, or "not judged", does not
    ends = {s: 0.0 for s in RR.RULED}
    assert one([(good, good)] * 3, dict(ends, **{RR.T1: 0.11}))[0] == "grid-limited"
    assert one([(good, gains(0.08, 0.0))] * 3, dict(ends, **{"code s1": 0.5}))[0] == "grid-limited"
    assert one([(good, good)] * 3, dict(ends, **{RR.T1: 0.10, "own s1": None}))[0] == "stands"
    _, won, comp = run([(good, gains(0.08, 0.0))] * 3)
    v = {g: {"outcome": RR.outcome(g, won, comp, ends)[0]} for g in RR.RULE_GROUPS}
    assert RR.follows(v, won) == SC.follows(won["W"]) and "used as they are" in RR.follows(v, won)
    assert "never firm" in RR.follows({"MTL": {"outcome": "changes at the margin"}}, won)
    assert "nothing follows yet" in RR.follows({"MTL": {"outcome": "grid-limited"}}, won)
    assert RR.word(won["O"]["MTL"]) == "kept (3 of 3 seeds)" and RR.word(won["W"]["DGM"]) == "not kept (0 of 3 seeds)"
    say("words: R256 at its thresholds under each reader; stands, changes clearly (two seeds whose own pass changed with a "
        "clear shift; a pass gained needs every risen comparison clear; a seed whose pass did not change and a move from "
        "level to below do not count), changes at the margin, grid-limited; what follows")


def test_reader():
    rng = np.random.default_rng(0)
    n = 300
    f, base = rng.standard_normal((n, 32)), rng.standard_normal((n, 5))
    y = f[:, :3] @ rng.standard_normal((3, 4)) + base[:, :1] + rng.standard_normal((n, 4))
    splits = K.outer_splits(n)
    lay = SimpleNamespace(honest=K.honest_targets(base, y, splits), u=K.base_oof(base, y, splits), splits=splits)
    other = [f if k != 2 else rng.standard_normal((n, 32)) for k in range(5)]
    for reader in ("O", "W", "held"):
        one, cross = RR.read_set(f, lay, reader), RR.read_set([f] * 5, lay, reader)
        assert max(np.abs(a - b).max() for a, b in zip(one[:2], cross[:2])) < 1e-9, reader
        assert reader != "W" or one[2] == cross[2], "the settings differ"
        moved = np.abs(RR.read_set(other, lay, reader)[0] - one[0]).max(1) > 1e-9
        assert set(np.flatnonzero(moved)) == set(splits[2][1]), f"{reader}: a fold's code moved another fold's predictions"
    for x in (f, other):
        assert np.abs(RR.read_set(x, lay, "held")[0] - RR.read_set(x, lay, "O")[0]).max() < RR.SAME_TOL
    old = SC.read_cross("x", other, lay.honest, lay.u, splits)[SC.DESIGN]
    assert np.array_equal(RR.read_set(other, lay, "O")[0], old[0])
    box = RR.read_box("b", {"plain": f, "cross": other}, lay, "W", True)
    assert max(box["same"].values()) < RR.SAME_TOL and set(box["reads"]) == {"plain", "cross"}
    bad = f.copy()
    bad[3, 3] = np.nan
    assert RR.read_box("b", {"plain": bad}, lay, "W", False) == {"box": "b", "bad": "plain is not finite"}
    say("reader: fold by fold is the plain read when every fold has one code (O, W, W held to O's settings); each fold's "
        "code moves only its own held people; W held to O's settings is O; O is the first job's read_cross")


def test_codes():
    x, _, _ = T.made_up(people=600, boxes=3)
    x = x + 5 * torch.randn(1, 3, 1, 128, generator=torch.Generator().manual_seed(3))  # means far from zero, as SimCLR's
    folds = [np.arange(i, 500, 5) for i in range(5)]
    made = {s: H.crossfit(x, folds, s, T.DEVICE, steps=300) for s in (42, 1)}
    kept = x.numpy().astype(np.float16).astype(np.float32)
    row = np.arange(0, 600, 2)
    states = [state for _, state, _ in made[42]]
    exact, rounded = RR.codes_of(x.numpy(), states, row), RR.codes_of(kept, states, row)
    for (codes, _, _), a, b in zip(made[42], exact, rounded):
        assert np.abs(a - codes[:, :, row]).max() < 1e-4 * codes.std(), "the kept head does not give its codes again"
        rel = float(np.sqrt(((b - a) ** 2).mean() / a.var()))
        assert 0 < rel < 0.01, rel
    gaps = {"own": [], "other fold": [], "other seed": []}
    for f, fold in enumerate(folds):
        fit = H.people_of(fold, x.shape[2], 4200 + f)[0]
        gaps["own"].append(RR.mean_gap(kept, states[f], fit))
        gaps["other fold"].append(RR.mean_gap(kept, states[(f + 1) % 5], fit))
        gaps["other seed"].append(RR.mean_gap(kept, made[1][f][1], fit))
    assert max(gaps["own"]) < RR.MEAN_TOL / 3 and min(gaps["other fold"] + gaps["other seed"]) > 3 * RR.MEAN_TOL, gaps
    say(f"codes: the kept heads give the training run's codes again; from half-precision features they move by {rel:.4f} "
        f"of their spread; a head's input means sit {max(gaps['own']):.1e} SD from its own fold's people and "
        f"{min(gaps['other fold'] + gaps['other seed']):.1e} or more from another fold's or seed's")


SIZES = np.r_[8.0, 8.0, np.linspace(2, 0.5, 62)]
BOXES = ("b0", "b1")


def made_up(mode, n=1019, seed=1):
    """Two boxes (only b0 holds anything) of T1 components, stage 218's codes (which hold nothing) and this stage's
    cross-fitted codes. The MTL and DGM own parts each follow one latent."""
    rng = np.random.default_rng([256, seed])
    groups = R.column_groups()
    z = rng.standard_normal((n, sum(len(c) for c in groups.values())))
    s = rng.standard_normal((n, 2))
    shape = {"same": lambda v: v, "curved": lambda v: (v ** 2 - 1) / np.sqrt(2),
             "fine": lambda v: np.sqrt(2) * np.sin(2 * np.pi * v / 0.5)}[mode]
    share = {"same": 0.3, "curved": 0.4, "fine": 0.9}[mode]
    if mode == "fine":  # both groups ride on one component, a quarter of a wave apart
        s[:, 1] = s[:, 0] + 0.125
    for i, g in enumerate(RR.RULE_GROUPS):
        z[:, groups[g]] = np.sqrt(share) * shape(s[:, [i]]) + np.sqrt(1 - share) * z[:, groups[g]]

    def block(k, first=None, sizes=SIZES):
        v = rng.standard_normal((n, k))
        if first is not None:
            v[:, :first.shape[1]] = first
        return v * sizes[:k]

    def code(first):
        """Five folds' codes: one code, each fold's own small noise."""
        v = block(32, first)
        return [v + 0.05 * rng.standard_normal(v.shape) * SIZES[:32] for _ in range(5)]

    boxes = {}
    for b in BOXES:
        if b != "b0":
            t1, held = block(64), None
        elif mode == "same":  # T1 holds DGM's latent exactly; the code holds both, noisily
            t1, held = block(64, s[:, 1:]), s + np.array([0.5, 1.0]) * rng.standard_normal((n, 2))
        elif mode == "curved":  # T1 holds the latents, of which the own parts are a curve; the code holds the curve, noisily
            t1, held = block(64, s), None
        else:
            t1, held = block(64, s[:, :1], np.r_[30.0, np.linspace(0.5, 0.1, 63)]), None
        sets = {RR.T1: t1, **{RR.OWN.format(k): block(32) for k in RR.SEEDS}}
        for k in RR.SEEDS:
            first = held if mode != "curved" or b != "b0" else shape(s) + 1.0 * rng.standard_normal((n, 2))
            sets[RR.CODE.format(k)] = code(first if b == "b0" else None)
        boxes[b] = sets
    return z, groups, boxes


def test_worlds():
    from joblib import Parallel, delayed

    want = {"same": {"MTL": ("stands", True, True), "DGM": ("stands", False, False)},
            "curved": {"MTL": ("changes clearly", True, False), "DGM": ("changes clearly", True, False)},
            "fine": {"MTL": ("grid-limited", False, False), "DGM": ("grid-limited", False, False)}}
    for mode in want:
        z, groups, boxes = made_up(mode)
        splits, u = K.outer_splits(len(z)), np.zeros(z.shape)
        for g in RR.GROUPS:
            others = [j for j in range(z.shape[1]) if j not in groups[g]]
            u[:, groups[g]] = K.base_oof(z[:, others], z[:, groups[g]], splits)
        lay = S35.Layout(z, u, groups, splits)
        old, new = (Parallel(n_jobs=min(JOBS, len(boxes)))(delayed(RR.read_box)(b, sets, lay, r, r == "W" and b == "b0")
                                                           for b, sets in boxes.items()) for r in RR.READERS)
        assert max(new[0]["same"].values()) < RR.SAME_TOL
        fam = RR.families(old, new, lay)
        comp, described, won, verdicts = RR.judge(fam, lay)
        assert described == {}
        for k in (RR.T1, "own s42", "code s42"):
            f = fam[k].report(lay, RR.S57.measure_names(groups))
            say(f"   {mode}, {k}: " + ", ".join(f"{g} {f['reads']['O'][g]:.3f} -> {f['reads']['W'][g]:.3f} (grid end "
                                                f"{f['at the grid' + chr(39) + 's end'][g]})" for g in RR.RULE_GROUPS))
        say(f"   {mode}: {RR.text_of(verdicts)}")
        for g, (out, o, w) in want[mode].items():
            got = (verdicts[g]["outcome"], won["O"][g]["kept"], won["W"][g]["kept"])
            assert got == (out, o, w), (mode, g, got, verdicts[g])
        if mode == "curved":
            assert all(v["clear seeds"] == 3 for v in verdicts.values()), verdicts
            assert all(comp[s]["t1"][g]["shift"][2] < 0 for s in comp for g in RR.RULE_GROUPS)
        if mode == "fine":
            f = fam[RR.T1].report(lay, RR.S57.measure_names(groups))
            assert min(f["reads"]["W"][g] for g in RR.RULE_GROUPS) > 0.5 and all(
                v["at the grid's end"][RR.T1] > 0.9 for v in verdicts.values()), f["reads"]
    say("worlds: what the code alone holds is kept under both readers and stands; a curve in the T1 components that only W "
        "reads changes the verdict clearly; a wave too short for the grid is not ruled")


# --- end to end ------------------------------------------------------------------------------------------------------


def rerun(out, name="reread.json", bank1="bank1", work="work", kept="keep", first="score.json"):
    argv = [sys.executable, str(HERE / "reread256.py"), str(out / name)]
    for k, v in (("bank", "bank2"), ("bank1", bank1), ("work", work), ("parcels", "parcels212.npz"), ("codes218", "codes218"),
                 ("kept", kept), ("cached256", first)):
        argv += [f"--{k}", str(out / v)]
    return subprocess.run([*argv, "--jobs", str(JOBS), "--subjects-from-bank"], env=ENV, capture_output=True, text=True)


def expect_stop(out, text, **kw):
    res = rerun(out, name="stop.json", **kw)
    rep = json.loads((out / "stop.json").read_text())
    assert res.returncode != 0 and text in rep.get("stopped", ""), (text, rep.get("stopped"), res.stderr[-1500:])
    assert not {"verdict", "verdicts", "sets", "comparisons", "follows"} & set(rep), sorted(rep)
    (out / "stop.json").unlink()
    say(f"   stops: {rep['stopped'][:150]}")


def kept_like(out, name, change):
    """A copy of the kept folder with one thing changed by `change(folder)`."""
    shutil.copytree(out / "keep", out / name)
    change(out / name)
    return name


def first_like(out, name, change):
    rep = json.loads((out / "score.json").read_text())
    change(rep)
    (out / name).write_text(json.dumps(rep))
    return name


def test_end(out):
    out.mkdir(parents=True)
    T.build(out)
    res = T.run(out)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    first = json.loads((out / "score.json").read_text())
    say(f"the mixed world and its first job: {first['verdict']} ({first['seconds']} s)")
    res = rerun(out)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    text = subprocess.run([sys.executable, str(HERE / "reread256.py"), "rules", str(out / "reread.json"), "--summary",
                           str(out / "rules.txt")], env=ENV, capture_output=True, text=True, check=True).stdout
    rep = json.loads((out / "reread.json").read_text())
    assert "stopped" not in rep and rep["people"] == 1019 and rep["margin"] == SC.MARGIN and rep["seed"] == SC.SEED
    assert rep["reader W"]["gammas"] == list(W.GAMMAS) and max(W.GAMMAS) == 0.3
    assert rep["go"]["ruled"] < 1e-3 and rep["go"]["gains"] < 1e-3 and rep["gw"]["max_diff"] < RR.SAME_TOL, (rep["go"], rep["gw"])
    assert set(rep["sets"]) == {*RR.RULED, *RR.DESCRIBED} and rep["gw"]["sets"] == 11
    for s in map(str, SC.SEEDS):  # O's gains and intervals are the first job's, to the kept features' rounding
        for g in SC.GROUPS:
            for k in ("own", "t1"):
                a, b = rep["comparisons"][s][k][g]["O"], first["comparisons"][s][g][k]
                assert max(abs(a[0] - b["gain"]), abs(a[1] - b["interval"][0]), abs(a[2] - b["interval"][1])) < 2e-3, (s, g, k)
                for r in RR.READERS:  # each gain is the difference of the two reads in the report
                    x, y = (rep["sets"][n]["reads"][r][g] for n in (f"code s{s}", f"own s{s}" if k == "own" else RR.T1))
                    assert abs(rep["comparisons"][s][k][g][r][0] - (x - y)) < 1e-12
    for t, x in rep["sets"].items():
        say(f"   {t:24s} " + ", ".join(f"{g} {x['reads']['O'][g]:+.3f} -> {x['reads']['W'][g]:+.3f}" for g in SC.GROUPS))
    v = rep["verdicts"]
    assert (v["MTL"]["outcome"], v["MTL"]["O"], v["MTL"]["W"]) == ("stands", "kept (3 of 3 seeds)", "kept (3 of 3 seeds)"), v["MTL"]
    assert (v["DGM"]["outcome"], v["DGM"]["O"], v["DGM"]["W"]) == ("stands", "not kept (0 of 3 seeds)", "not kept (0 of 3 seeds)"), v["DGM"]
    assert rep["follows"] == SC.follows({"MTL": {"kept": True}}) and "_S_" not in json.dumps(rep) + text
    assert f"VERDICT R256 read again (margin 0.03): {rep['verdict']}; what follows" in text
    say(f"end to end, mixed world: {rep['verdict']} ({rep['seconds']} s); O gives the first job's reads within "
        f"{rep['go']['ruled']:.1e} and its gains within {rep['go']['gains']:.1e}")

    # the gates
    expect_stop(out, "stopped report", first=first_like(out, "stopped.json", lambda r: r.update(stopped="a stand-in failure")))
    order = T.linked(out, "bank1_order", "bank1")
    ids = np.load(out / "bank1" / "train_ids.npy", allow_pickle=True)
    ids[[0, 1]] = ids[[1, 0]]
    (order / "train_ids.npy").unlink()
    np.save(order / "train_ids.npy", ids, allow_pickle=True)
    expect_stop(out, "G3: the 1 mm and 2 mm banks do not hold the same people", bank1="bank1_order")

    def features(change):
        def edit(folder):
            k = dict(np.load(folder / "simclr_box_features.npz"))
            change(k)
            np.savez(folder / "simclr_box_features.npz", **k)
        return edit

    def swap_ids(k):
        k["ids"][[0, 1]] = k["ids"][[1, 0]]

    def spoil(k):
        k["features"][0, 1, 5, 7] = np.nan

    expect_stop(out, "G3: the kept features are not for the bank's people", kept=kept_like(out, "keep_ids", features(swap_ids)))
    expect_stop(out, "G3: the kept features have shape", kept=kept_like(out, "keep_nan", features(spoil)))
    z = np.load(out / "work" / "inputs.npz")["z"]
    (out / "work_short").mkdir()
    np.savez(out / "work_short" / "inputs.npz", z=z[:-1])
    expect_stop(out, "G1: stage 156's people could not be rebuilt", work="work_short")
    expect_stop(out, "G3: seed 1's head 0 was not fitted on its fold's people",
                kept=kept_like(out, "keep_seed", lambda d: shutil.copy(d / "heads_s2.pt", d / "heads_s1.pt")))

    def rotate(d):
        states = torch.load(d / "heads_s42.pt", weights_only=True)
        torch.save(states[1:] + states[:1], d / "heads_s42.pt")

    def other_weights(d):
        states = torch.load(d / "heads_s42.pt", weights_only=True)
        for st in states:
            st["w"] = st["w"] + 0.5 * torch.randn(st["w"].shape, generator=torch.Generator().manual_seed(0))
        torch.save(states, d / "heads_s42.pt")

    expect_stop(out, "G3: seed 42's head 0 was not fitted on its fold's people", kept=kept_like(out, "keep_fold", rotate))
    expect_stop(out, "GO: O does not reproduce the first job's reads (code s42", kept=kept_like(out, "keep_w", other_weights))

    def moved(r):
        r["reads"][RR.T1]["MTL"] += 0.003

    def other_words(r):
        r["verdict"] = "MTL not kept (1 of 3 seeds); DGM not kept (0 of 3 seeds)"

    expect_stop(out, "GO: O does not reproduce the first job's reads (T1 components", first=first_like(out, "moved.json", moved))
    expect_stop(out, "GO: O gives", first=first_like(out, "words.json", other_words))
    say("gates: each of ten spoilt inputs stops the re-read with no reads and no verdict")


def main(argv):
    part, out = argv[0], Path(argv[1])
    if out.exists():
        raise SystemExit(f"{out} exists: give a new folder")
    if part == "basics":
        test_words()
        test_reader()
        test_codes()
        test_worlds()
    elif part == "end":
        test_end(out)
        shutil.rmtree(out)
    else:
        raise SystemExit(__doc__)
    say(f"TEST256W {part} PASSES with " + ", ".join(f"{Path(f).name} {N.sha256(HERE / f)[:12]}" for f in CODE))


if __name__ == "__main__":
    main(sys.argv[1:])
