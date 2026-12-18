"""Stage 256's width control on stand-ins: no ADNI data.

basics   R256b's words at their thresholds; the 32 are the leading 32 of the 64; the untrained heads rebuilt on the CPU from
         half-precision features are the first job's. Then made-up boxes at ADNI's 1,019 people, read by both readers:
           training  the features' two largest components hold both groups and the code holds them noisily: the code
                     reads below the 32 in every seed, the training's;
           width     half of each group sits in a small component past the 32nd, and the code holds the other half as
                     the 32 do: the 32 read below the 64, the width's;
           split     a little of each group sits past the 32nd component and the code is a little noisy: the code reads
                     below the 64, but neither part reaches .03, not separated;
           same      the code holds what the 32 and the 64 hold: no shortfall.
end      test_score256's mixed world (1,019 stand-in people, 4 boxes, a random network for SimCLR): the first job, the
         re-read, then the control run as a script on what they left. O and W must give the re-read's reads again and O
         the first job's untrained heads; the two gains of the rule must add up to the code minus the 64. In that world
         training drops DGM (only T1 shows it): the training's. It keeps MTL: no shortfall. Then every gate stops the
         control with no reads and no verdict.

    python test_width256.py basics|end OUT_DIR       (OUT_DIR must not exist; it is removed at the end)
    python test_width256.py end-kept OUT_DIR         (the control and its gates again, on a folder that `end` left when a
                                                      check of the control failed: the world, its first job and its
                                                      re-read are kept, about 13 minutes of the part's work)
Each part's last line names it and the checksums of the code it ran; submit_s256c.sh wants both.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stage252")]
import test_reread256 as TR  # noqa: E402  (sets the study's paths; the mixed world, its first job and its re-read)
import torch  # noqa: E402
import core235 as K  # noqa: E402
import core257 as W  # noqa: E402
import heads256 as H  # noqa: E402
import nets252 as N  # noqa: E402
import region_adni as R  # noqa: E402
import reread256 as RR  # noqa: E402
import score235 as S35  # noqa: E402
import score252 as Z  # noqa: E402
import score256 as SC  # noqa: E402
import width256 as WD  # noqa: E402

T, say = TR.T, TR.say
JOBS = int(os.environ.get("JOBS", T.T2.JOBS))
ENV = dict(T.ENV, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
CODE = ("width256.py", "reread256.py", "score256.py", "heads256.py", "core257.py", "score257.py", "core254.py")
PINNED = {"core257.py": "e73cb208a9ed", "score257.py": "748f213df99b", "core254.py": "0bb232f0c30d"}  # the re-read's


def pinned():
    """The reader is the one the re-read ran with, taken from this folder (stage 257's own files have changed since)."""
    for m in (W, RR.S57, W.C):
        f = Path(m.__file__)
        assert f.parent == HERE and N.sha256(f)[:12] == PINNED[f.name], (m.__name__, f, N.sha256(f)[:12])


# --- basics ----------------------------------------------------------------------------------------------------------


def gain(v, clear=True):
    """One comparison under W: a gain with a tight interval, or one whose interval spans zero."""
    half = 0.01 if clear else abs(v) + 0.01
    return {"W": (v, v - half, v + half), "O": (0.0, -0.01, 0.01), "shift": (v, v - 0.02, v + 0.02)}


def test_words():
    ends = {s: 0.0 for s in WD.RULED}
    low, flat, short = gain(-0.05), gain(0.0), [gain(-0.06)] * 3

    def one(narrow, width, e=ends, total=None):
        """Three seeds' code-minus-the-32 and the 32-minus-the-64; the code minus the 64 is their sum unless given."""
        if total is None:
            total = [gain(a["W"][0] + width["W"][0], a["W"][2] < 0 or width["W"][2] < 0) for a in narrow]
        seeds = list(map(str, WD.SEEDS))
        return WD.outcome(dict(zip(seeds, narrow)), width, dict(zip(seeds, total)), e)[:2]

    assert one([low, low, flat], flat) == ("the training's", 2)
    assert one([low, flat, flat], flat, total=short) == ("not separated", 1)
    assert one([low, flat, flat], low) == ("the width's", 1)
    assert one([flat] * 3, low) == ("the width's", 0)
    assert one([low] * 3, low) == ("the training's", 3)  # the first line is read first
    assert one([gain(-0.03)] * 3, flat)[0] == "the training's" and one([flat] * 3, gain(-0.03))[0] == "the width's"  # .03 counts
    assert one([gain(-0.0299)] * 3, gain(-0.0299))[0] == "not separated"  # each part short of .03, their sum past it
    assert one([gain(-0.05, clear=False)] * 3, gain(-0.05, clear=False), total=short)[0] == "not separated"  # intervals reach zero
    # no shortfall: the code must read below the 64 in two of the three seeds before anything is attributed
    assert one([flat] * 3, flat) == ("no shortfall", 0) and one([gain(0.05)] * 3, gain(0.05)) == ("no shortfall", 0)
    assert one([low] * 3, flat, total=[gain(-0.05), flat, flat]) == ("no shortfall", 3)
    assert one([low] * 3, flat, total=[gain(-0.05), gain(-0.05), flat]) == ("the training's", 3)
    assert one([low] * 3, low, total=[gain(-0.0299)] * 3)[0] == "no shortfall"
    assert one([low] * 3, low, total=[gain(-0.2, clear=False)] * 3)[0] == "no shortfall"
    word, below, calls, wide, lacking = WD.outcome({"42": low, "1": flat, "2": gain(0.05)}, low, dict(zip(("42", "1", "2"), short)), ends)
    assert (word, below, calls, wide, lacking) == ("the width's", 1, {"42": "below", "1": "level", "2": "above"}, "below", 3)
    # the grid's end: one ruled representation past a tenth blocks the ruling; a tenth itself, or "not judged", does not
    assert one([low] * 3, flat, dict(ends, **{WD.SLIM: 0.11}))[0] == "grid-limited"
    assert one([flat] * 3, low, dict(ends, **{"code s1": 0.5}))[0] == "grid-limited"
    assert one([flat] * 3, flat, dict(ends, **{WD.WIDE: 0.5}))[0] == "grid-limited"  # even where there is no shortfall
    assert one([low] * 3, flat, dict(ends, **{WD.WIDE: 0.10, WD.SLIM: None}))[0] == "the training's"
    assert set(WD.RULED) == {WD.WIDE, WD.SLIM, "code s42", "code s1", "code s2"} and not set(WD.STARTS) & set(WD.RULED)
    texts = {w: WD.follows({"MTL": {"outcome": w}, "DGM": {"outcome": "not separated"}}) for w in WD.FOLLOWS}
    assert "does not propose training SimCLR itself" in texts["the training's"] and "wider head" in texts["the width's"]
    assert "not attributed" in texts["not separated"] and "nothing follows yet" in texts["grid-limited"]
    assert "nothing to attribute" in texts["no shortfall"]
    assert all("do not change" in t and t.endswith("the user decides") for t in texts.values()) and len(set(texts.values())) == 5
    assert (WD.MARGIN, WD.NEED, WD.SEED, WD.RESAMPLES, WD.NARROW) == (0.03, 2, 256, 1000, H.UNITS)
    say("words: no shortfall (the code below the 64 in fewer than two seeds), the training's (two of three seeds below the "
        "32, at .03 with the interval below zero), the width's (else, the 32 below the 64), not separated, grid-limited; "
        "what follows from each")


def test_sets():
    rng = np.random.default_rng(0)
    sizes = np.linspace(3, 0.2, 128)
    train, rows = (rng.standard_normal((n, 128)) * sizes + 5 for n in (500, 300))
    wide, _ = Z.components(train, rows)
    fitted = Z.components(train, train)[0]
    var = fitted.var(0)
    assert wide.shape == (300, Z.COMPONENTS) and Z.COMPONENTS == 2 * WD.NARROW
    assert np.all(np.diff(var) < 0), "the 64 are not in order of variance"
    vals = np.sort(np.linalg.eigvalsh(np.cov(train.T, bias=True)))[::-1]
    for k in (WD.NARROW, Z.COMPONENTS):  # the first k columns are the k largest components of the training people
        assert abs(var[:k].sum() - vals[:k].sum()) < 1e-4 * vals[:k].sum(), k
    off = np.abs(np.corrcoef(fitted.T) - np.eye(Z.COMPONENTS)).max()
    assert off < 1e-3, off
    say(f"sets: the first 32 columns of score252.components are the 32 largest components of the training people "
        f"({var[:32].sum() / vals.sum():.0%} of the variance; the 64 keep {var.sum() / vals.sum():.0%})")


def test_untrained():
    x, _, _ = T.made_up(people=600, boxes=3)
    x = x + 5 * torch.randn(1, 3, 1, 128, generator=torch.Generator().manual_seed(3))  # means far from zero, as SimCLR's
    fit = np.arange(400)
    theirs = {s: H.untrained(x, fit, s, T.DEVICE) for s in (42, 1)}  # the first job's way: full precision, its device
    kept = torch.from_numpy(x.numpy().astype(np.float16).astype(np.float32))
    mine = {s: H.untrained(kept, fit, s, "cpu") for s in (42, 1)}  # the control's way

    def rel(a, b):
        return float(np.sqrt(((a - b) ** 2).mean() / b.var()))

    same, other = max(rel(mine[s], theirs[s]) for s in mine), rel(mine[42], theirs[1])
    assert theirs[42].shape == (2, 3, 600, WD.NARROW) and 0 < same < 0.01 < 0.5 < other, (same, other)
    assert rel(H.untrained(kept, fit, 42, "cpu"), mine[42]) == 0
    say(f"untrained: rebuilt on the CPU from half-precision features, the first job's untrained codes move by {same:.4f} of "
        f"their spread; another seed's are {other:.2f} away")


SIZES = np.r_[8.0, 8.0, np.linspace(2, 0.5, 62)]
BOXES = ("b0", "b1")
SMALL = (40, 41)  # where the "width" world keeps half of each group: past the 32nd component, at about an eighth of the
#                   leading components' size
# the "split" world, per group (MTL, DGM; DGM's eight measures need more of each for the same loss): each part costs
# about .02, short of the margin, and the two together about .04 (sized on this made-up world, 18 Dec)
Q_SPLIT, NOISE_SPLIT = (0.10, 0.14), (0.225, 0.245)


def made_up(mode, n=1019, seed=1):
    """Two boxes (only b0 holds anything) of the 64, their leading 32, the cross-fitted codes and the untrained heads.
    The MTL and DGM own parts each follow one latent, or (width) the mean of two."""
    rng = np.random.default_rng([2560, seed])
    groups = R.column_groups()
    z = rng.standard_normal((n, sum(len(c) for c in groups.values())))
    lead, small = rng.standard_normal((n, 2)), rng.standard_normal((n, 2))
    share = 0.4
    # how much of each group's latent sits in the small component, and the noise on the code's copy of it
    q = np.asarray({"width": (0.5, 0.5), "split": Q_SPLIT}.get(mode, (0.0, 0.0)))
    noise = np.asarray({"training": (1.0, 1.0), "split": NOISE_SPLIT}.get(mode, (0.0, 0.0)))
    for i, g in enumerate(WD.RULE_GROUPS):
        s = np.sqrt(1 - q[i]) * lead[:, [i]] + np.sqrt(q[i]) * small[:, [i]]
        z[:, groups[g]] = np.sqrt(share) * s + np.sqrt(1 - share) * z[:, groups[g]]

    def block(k, first=None, later=None):
        v = rng.standard_normal((n, k))
        if first is not None:
            v[:, :2] = first
        if later is not None:
            v[:, list(SMALL)] = later
        return v * SIZES[:k]

    def code(first):
        """Five folds' codes: one code, each fold's own small noise."""
        v = block(WD.NARROW, first)
        return [v + 0.05 * rng.standard_normal(v.shape) * SIZES[:WD.NARROW] for _ in range(5)]

    boxes = {}
    for b in BOXES:
        full = b == "b0"
        wide = block(Z.COMPONENTS, lead if full else None, small if full and q.any() else None)
        sets = {WD.WIDE: wide, WD.SLIM: wide[:, :WD.NARROW]}
        for k in WD.SEEDS:
            sets[WD.CODE.format(k)] = code(lead + noise * rng.standard_normal((n, 2)) if full else None)
            sets[WD.START.format(k)] = block(WD.NARROW, lead + 2.0 * rng.standard_normal((n, 2)) if full else None)
        boxes[b] = sets
    return z, groups, boxes


def read_boxes(boxes, lay, reader, same_box=None):
    """reread256.read_box for every box, one representation per worker; the pieces are put back together per box."""
    from joblib import Parallel, delayed

    tasks = [(b, k) for b, sets in boxes.items() for k in sets]
    got = Parallel(n_jobs=min(JOBS, len(tasks)))(
        delayed(RR.read_box)(b, {k: boxes[b][k]}, lay, reader, b == same_box) for b, k in tasks)
    out = {b: {"box": b, "reads": {}, "same": {}} for b in boxes}
    for (b, k), r in zip(tasks, got):
        assert "bad" not in r, r
        out[b]["reads"].update(r["reads"])
        out[b]["same"].update(r["same"])
    return list(out.values())


def world(mode):
    """One made-up world read by both readers and judged: (the rule's comparisons, the described ones, the verdicts)."""
    z, groups, boxes = made_up(mode)
    splits, u = K.outer_splits(len(z)), np.zeros(z.shape)
    for g in WD.GROUPS:
        others = [j for j in range(z.shape[1]) if j not in groups[g]]
        u[:, groups[g]] = K.base_oof(z[:, others], z[:, groups[g]], splits)
    lay = S35.Layout(z, u, groups, splits)
    old, new = read_boxes(boxes, lay, "O"), read_boxes(boxes, lay, "W", "b0")
    assert max(new[0]["same"].values()) < WD.SAME_TOL and len(new[0]["same"]) == 8
    fam = RR.families(old, new, lay)
    comp, described, verdicts = WD.judge(fam, lay)
    reads = {k: fam[k].report(lay, RR.S57.measure_names(groups))["reads"] for k in (WD.WIDE, WD.SLIM, "code s42", "untrained head s42")}
    for k, f in reads.items():
        say(f"   {mode}, {k}: " + ", ".join(f"{g} {f['O'][g]:.3f} -> {f['W'][g]:.3f}" for g in WD.RULE_GROUPS))
    say(f"   {mode}: {WD.text_of(verdicts)}")
    for g in WD.RULE_GROUPS:
        say(f"   {mode}, {g}: the code minus the 32 " + ", ".join(RR.fmt(c[g]["W"]) for c in comp[WD.A].values())
            + f"; the 32 minus the 64 {RR.fmt(comp[WD.B]['-'][g]['W'])}; the code minus the 64 "
            + ", ".join(RR.fmt(c[g]["W"]) for c in comp[WD.TOTAL].values()))
    return comp, described, verdicts


def test_worlds():
    want = {"training": ("the training's", 3, "level", 3), "width": ("the width's", 0, "below", 3),
            "split": ("not separated", 0, "level", 3), "same": ("no shortfall", 0, "level", 0)}
    for mode, (word, below, wide, short) in want.items():
        comp, described, verdicts = world(mode)
        for g in WD.RULE_GROUPS:
            v = verdicts[g]
            assert (v["outcome"], v["seeds below"], v["width"], v["seeds short"]) == (word, below, wide, short), (mode, g, v)
            assert all(x == 0.0 for x in v["at the grid's end"].values()), v
            for s in map(str, WD.SEEDS):  # the rule's two gains add up to the code minus the 64, under each reader
                for r in WD.READERS:
                    parts = comp[WD.A][s][g][r][0] + comp[WD.B]["-"][g][r][0]
                    assert abs(parts - comp[WD.TOTAL][s][g][r][0]) < 1e-12, (mode, g, s, r)
        if mode == "same":  # nothing differs: every gain of the rule is within .03 of zero
            assert all(abs(c[g]["W"][0]) < WD.MARGIN for per in (comp[WD.A], comp[WD.B]) for c in per.values() for g in WD.RULE_GROUPS)
        assert set(described) == {"code minus the untrained head", "untrained head minus the 32"}
    say("worlds: a code that holds the groups noisily reads below the 32 (the training's); half of each group past the "
        "32nd component is lost by the 32 and by the code alike (the width's); a little of each is not separated; a code "
        "that holds what the 64 hold has no shortfall")


# --- end to end ------------------------------------------------------------------------------------------------------


def control(out, name="width.json", bank1="bank1", work="work", kept="keep", first="score.json", reread="reread.json"):
    argv = [sys.executable, str(HERE / "width256.py"), str(out / name)]
    for k, v in (("bank", "bank2"), ("bank1", bank1), ("work", work), ("parcels", "parcels212.npz"), ("kept", kept),
                 ("cached256", first), ("reread", reread)):
        argv += [f"--{k}", str(out / v)]
    return subprocess.run([*argv, "--jobs", str(JOBS), "--subjects-from-bank"], env=ENV, capture_output=True, text=True)


def expect_stop(out, text, **kw):
    res = control(out, name="stop.json", **kw)
    rep = json.loads((out / "stop.json").read_text())
    assert res.returncode != 0 and text in rep.get("stopped", ""), (text, rep.get("stopped"), res.stderr[-1500:])
    assert not {"verdict", "verdicts", "sets", "comparisons", "described", "follows"} & set(rep), sorted(rep)
    assert not any(WD.SLIM in rep.get(k, {}) for k in ("old reads", "new reads")), "a stopped report reads the 32"
    (out / "stop.json").unlink()
    say(f"   stops: {rep['stopped'][:150]}")


def again_like(out, name, change):
    rep = json.loads((out / "reread.json").read_text())
    change(rep)
    (out / name).write_text(json.dumps(rep))
    return name


def prepare(out):
    out.mkdir(parents=True)
    T.build(out)
    res = T.run(out)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    first = json.loads((out / "score.json").read_text())
    say(f"the mixed world and its first job: {first['verdict']} ({first['seconds']} s)")
    res = TR.rerun(out)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    again = json.loads((out / "reread.json").read_text())
    say(f"its re-read: {again['verdict']} ({again['seconds']} s)")
    (out / "prepared.json").write_text(json.dumps({f: N.sha256(HERE / f)[:12] for f in CODE[1:]}))


def test_end(out):
    made = json.loads((out / "prepared.json").read_text())
    now = {f: N.sha256(HERE / f)[:12] for f in CODE[1:]}
    assert made == now, f"the kept world was made by other code: {made} against {now}"
    for f in ("width.json", "rules.txt", "stop.json"):
        (out / f).unlink(missing_ok=True)
    shutil.rmtree(out / "gates", ignore_errors=True)
    (out / "gates").mkdir()
    again = json.loads((out / "reread.json").read_text())
    res = control(out)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    text = subprocess.run([sys.executable, str(HERE / "width256.py"), "rules", str(out / "width.json"), "--summary",
                           str(out / "rules.txt")], env=ENV, capture_output=True, text=True, check=True).stdout
    rep = json.loads((out / "width.json").read_text())
    assert "stopped" not in rep and rep["people"] == 1019 and rep["margin"] == SC.MARGIN and rep["seed"] == SC.SEED
    assert rep["narrow"] == 32 and rep["reader W"]["gammas"] == list(W.GAMMAS) and max(W.GAMMAS) == 0.3
    assert list(rep["sets"]) == [WD.WIDE, WD.SLIM, *WD.CODES, *WD.STARTS] and rep["gw"]["sets"] == 8
    assert rep["gw"]["max_diff"] < WD.SAME_TOL and set(rep["gw"]["each"]) == set(rep["sets"]), rep["gw"]
    # the same code on the same kept files: the re-read's reads and gains come back, and the first job's untrained heads
    assert max(rep["gr"].values()) < 1e-9 and set(rep["gr"]) == {"O", "W", "gains"} and rep["gu"] < 1e-3, (rep["gr"], rep["gu"])
    for k in WD.REPEATED:
        for g in SC.GROUPS:
            for r in WD.READERS:
                assert abs(rep["sets"][k]["reads"][r][g] - again["sets"][k]["reads"][r][g]) < 1e-9, (k, g, r)
    names = {WD.A: (WD.CODE, WD.SLIM), WD.B: (WD.SLIM, WD.WIDE), WD.TOTAL: (WD.CODE, WD.WIDE),
             "code minus the untrained head": (WD.CODE, WD.START), "untrained head minus the 32": (WD.START, WD.SLIM)}
    for title, per in (*rep["comparisons"].items(), *rep["described"].items()):
        for s, c in per.items():
            for g in SC.GROUPS:
                for r in WD.READERS:  # each gain is the difference of the two reads in the report
                    x, y = (rep["sets"][n.format(s)]["reads"][r][g] for n in names[title])
                    assert abs(c[g][r][0] - (x - y)) < 1e-12 and c[g][r][1] <= c[g][r][0] <= c[g][r][2], (title, s, g, r)
    for s in map(str, SC.SEEDS):
        for g in SC.GROUPS:
            for r in WD.READERS:
                parts = rep["comparisons"][WD.A][s][g][r][0] + rep["comparisons"][WD.B]["-"][g][r][0]
                assert abs(parts - rep["comparisons"][WD.TOTAL][s][g][r][0]) < 1e-12
    for t, x in rep["sets"].items():
        say(f"   {t:34s} " + ", ".join(f"{g} {x['reads']['O'][g]:+.3f} -> {x['reads']['W'][g]:+.3f}" for g in SC.GROUPS))
    for g, v in rep["verdicts"].items():  # the report's words are the rule's on the report's own gains
        word, below, calls, wide, short = WD.outcome({s: c[g] for s, c in rep["comparisons"][WD.A].items()},
                                                     rep["comparisons"][WD.B]["-"][g],
                                                     {s: c[g] for s, c in rep["comparisons"][WD.TOTAL].items()}, v["at the grid's end"])
        assert (v["outcome"], v["seeds below"], v["calls"], v["width"], v["seeds short"]) == (word, below, calls, wide, short), (g, v)
        say(f"   {g}: {v['outcome']}; the code minus the 32 under W "
            + ", ".join(f"{c[g]['W'][0]:+.3f}" for c in rep["comparisons"][WD.A].values())
            + f"; the 32 minus the 64 {rep['comparisons'][WD.B]['-'][g]['W'][0]:+.3f}")
    v = rep["verdicts"]
    # the mixed world: training drops DGM, which only T1 shows, and keeps MTL, which both scans show
    assert (v["DGM"]["outcome"], v["DGM"]["seeds below"], v["DGM"]["seeds short"]) == ("the training's", 3, 3), v["DGM"]
    assert (v["MTL"]["outcome"], v["MTL"]["seeds short"]) == ("no shortfall", 0), v["MTL"]
    assert rep["follows"] == WD.follows(v) and "nothing to attribute" in rep["follows"]
    assert "_S_" not in json.dumps(rep) + text and f"VERDICT R256b (margin 0.03, under W): {rep['verdict']}; what follows" in text
    say(f"end to end, mixed world: {rep['verdict']} ({rep['seconds']} s); the re-read's reads again within "
        f"{max(rep['gr'].values()):.1e}, the first job's untrained heads within {rep['gu']:.1e}, W held to O within "
        f"{rep['gw']['max_diff']:.1e}")

    # the gates
    expect_stop(out, "stopped report", reread=again_like(out, "gates/stopped.json", lambda r: r.update(stopped="a stand-in failure")))
    expect_stop(out, "an earlier report lacks a read", first=TR.first_like(out, "gates/lacks.json", lambda r: r["reads"].pop(WD.STARTS[0])))
    order = T.linked(out, "gates/bank1_order", "bank1")
    ids = np.load(out / "bank1" / "train_ids.npy", allow_pickle=True)
    ids[[0, 1]] = ids[[1, 0]]
    (order / "train_ids.npy").unlink()
    np.save(order / "train_ids.npy", ids, allow_pickle=True)
    expect_stop(out, "G3: the 1 mm and 2 mm banks do not hold the same people", bank1="gates/bank1_order")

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

    expect_stop(out, "G3: the kept features are not for the bank's people", kept=TR.kept_like(out, "gates/keep_ids", features(swap_ids)))
    expect_stop(out, "G3: the kept features have shape", kept=TR.kept_like(out, "gates/keep_nan", features(spoil)))
    z = np.load(out / "work" / "inputs.npz")["z"]
    (out / "gates" / "work_short").mkdir()
    np.savez(out / "gates" / "work_short" / "inputs.npz", z=z[:-1])
    expect_stop(out, "G1: stage 156's people could not be rebuilt", work="gates/work_short")
    expect_stop(out, "G3: seed 1's head 0 was not fitted on its fold's people",
                kept=TR.kept_like(out, "gates/keep_seed", lambda d: shutil.copy(d / "heads_s2.pt", d / "heads_s1.pt")))

    def other_weights(d):
        states = torch.load(d / "heads_s42.pt", weights_only=True)
        for st in states:
            st["w"] = st["w"] + 0.5 * torch.randn(st["w"].shape, generator=torch.Generator().manual_seed(0))
        torch.save(states, d / "heads_s42.pt")

    expect_stop(out, "GR: O does not reproduce the re-read's reads (code s42", kept=TR.kept_like(out, "gates/keep_w", other_weights))

    def moved(reader, name):
        def change(r):
            r["sets"][name]["reads"][reader]["MTL"] += 0.003
        return change

    def start_moved(r):
        r["reads"][WD.STARTS[1]]["DGM"] -= 0.003

    def gain_moved(r):
        x = r["described"]["code minus its input features"]["2"]["DGM"]["W"]
        x[0] += 0.003

    expect_stop(out, f"GR: O does not reproduce the re-read's reads ({WD.WIDE}", reread=again_like(out, "gates/moved_o.json", moved("O", WD.WIDE)))
    expect_stop(out, f"GU: O does not reproduce the first job's reads ({WD.STARTS[1]}", first=TR.first_like(out, "gates/moved_u.json", start_moved))
    expect_stop(out, "GR: W does not reproduce the re-read's reads (code s1", reread=again_like(out, "gates/moved_w.json", moved("W", "code s1")))
    expect_stop(out, "GR: the code minus the 64 is not the re-read's", reread=again_like(out, "gates/moved_g.json", gain_moved))
    say("gates: each of twelve spoilt inputs stops the control with no reads and no verdict")


def main(argv):
    part, out = argv[0], Path(argv[1])
    if out.exists() != (part == "end-kept"):
        raise SystemExit(f"{out} exists: give a new folder" if out.exists() else f"{out} is not there")
    pinned()
    if part == "basics":
        test_words()
        test_sets()
        test_untrained()
        test_worlds()
    elif part in ("end", "end-kept"):
        if part == "end":
            prepare(out)
        test_end(out)
        shutil.rmtree(out)
    else:
        raise SystemExit(__doc__)
    say("TEST256C " + part.split("-")[0] + " PASSES with " + ", ".join(f"{f} {N.sha256(HERE / f)[:12]}" for f in CODE)
        + ("" if part != "end-kept" else " (the world, its first job and its re-read kept from an earlier run of this code)"))


if __name__ == "__main__":
    main(sys.argv[1:])
