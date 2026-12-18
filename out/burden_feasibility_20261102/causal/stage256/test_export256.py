"""Stage 256's export on stand-ins: no ADNI data.

basics   R256x's words at their thresholds; the first job's and the re-read's reports, as they are on the PC, are read
         where the export expects its numbers; a written file passes gate GX's check and loads through
         score218.load_view, and a file with its scans swapped, its people shifted, its boxes swapped or its form broken
         does not; the files take their final names only when the export is accepted.
end      two made-up banks of box features (500 stand-in people, 4 boxes, 128 channels), each with stand-ins of what the
         first job and the re-read left: the kept half-precision features, the cross-fitted heads and both reports.
           shared   both scans show every group. The export, run as a script, must read level with the cross-fitted
                    code: accepted, six files under their final names, each still its head's code. Then every gate
                    stops the job with no verdict and no file under a final name.
           t1only   one box shows DGM in T1 alone, which the two-view training drops. The export's heads are cut short
                    (--steps), so they still hold it: the export reads above the code, not accepted, files pending.

    python test_export256.py basics|end OUT_DIR       (OUT_DIR must not exist; it is removed at the end)
Each part's last line names it and the checksums of the code it ran; submit_s256x.sh wants both.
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
import test_reread256 as TR  # noqa: E402  (sets the study's paths)
import torch  # noqa: E402
import core235 as K  # noqa: E402
import core257 as W  # noqa: E402
import crop_gate as G  # noqa: E402
import export256 as X  # noqa: E402
import heads256 as H  # noqa: E402
import nets252 as N  # noqa: E402
import region_adni as R  # noqa: E402
import reread256 as RR  # noqa: E402
import score212 as SC2  # noqa: E402
import score218 as S8  # noqa: E402
import score235 as S35  # noqa: E402
import score256 as SC  # noqa: E402

T, say = TR.T, TR.say
JOBS = int(os.environ.get("JOBS", T.T2.JOBS))
ENV = dict(T.ENV, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
CODE = ("export256.py", "reread256.py", "score256.py", "heads256.py", "core257.py", "score257.py", "core254.py")
PINNED = {"core257.py": "e73cb208a9ed", "score257.py": "748f213df99b", "core254.py": "0bb232f0c30d"}  # the re-read's
SIZES = {"train": 400, "val": 50, "test": 50}
BOXES, CHANNELS = 4, 128
SHORT = 25  # the t1only world's cut-short training: the two scans' codes match by then (about .75), and box 1 still holds
#             what T1 alone shows (DGM .62 against the trained codes' .47)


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
    flat = {k: {g: 0.0 for g in X.GROUPS} for k in (*X.EXPORTS, *X.CODES)}

    def one(ends=flat, **moved):
        comp = {str(s): {g: gain(0.004) for g in X.GROUPS} for s in X.SEEDS}
        comp["1"].update(moved)
        return X.outcome(comp, ends)

    word, calls = one()
    assert word == "accepted" and all(v == "level" for c in calls.values() for v in c.values()), (word, calls)
    word, calls = one(MTL=gain(-0.05))
    assert word == "not accepted" and calls["1"]["MTL"] == "below" and calls["42"]["MTL"] == "level", (word, calls)
    word, calls = one(VENT=gain(0.05))  # above counts, and so does VENT
    assert word == "not accepted" and calls["1"]["VENT"] == "above", (word, calls)
    assert one(DGM=gain(-0.05, clear=False))[0] == "accepted"  # the interval spans zero
    assert one(DGM=gain(-0.029))[0] == "accepted"  # clear of zero, short of the margin
    assert one(DGM=gain(-0.03))[0] == "not accepted"  # at the margin
    for k in (X.EXPORTS[0], X.CODES[2]):
        for g in X.GROUPS:
            ends = {**flat, k: {**flat[k], g: W.GRID_END + 0.01}}
            assert one(ends)[0] == "not judged" and one(ends, MTL=gain(-0.05))[0] == "not judged", (k, g)
            ends[k][g] = W.GRID_END
            assert one(ends)[0] == "accepted"
            ends[k][g] = None  # too few readable fits to judge the grid: the reads are still compared
            assert one(ends)[0] == "accepted" and one(ends, MTL=gain(-0.05))[0] == "not accepted"
    assert set(X.FOLLOWS) == {"accepted", "not accepted", "not judged"} and X.MARGIN == 0.03 and X.MATCH == 10.0
    say("R256x's words: level in every seed and group is accepted; one seed below or above in any group is not; an interval "
        "across zero or a gain short of .03 is level; W at its grid's end is not judged")


def test_earlier():
    """The real reports on the PC (aggregates): the numbers are where the export looks for them."""
    first, again = (json.loads((HERE / d / "score.json").read_text()) for d in ("run", "run_w"))
    then, same, heads = X.earlier(first, again)
    assert first["people"] == again["people"] == 1019 and "stopped" not in first and "stopped" not in again
    got = {g: [round(same[k][g], 3) for k in X.EXPORTS] for g in X.GROUPS}
    assert got == {"VENT": [0.216, 0.202, 0.210], "MTL": [0.188, 0.182, 0.185], "DGM": [0.169, 0.158, 0.166]}, got
    assert [round(then[k]["W"]["MTL"], 3) for k in X.CODES] == [0.224, 0.225, 0.220], then
    assert [round(then[k]["O"]["MTL"], 3) for k in X.CODES] == [0.183, 0.181, 0.179], then
    assert [round(then[k]["W"]["DGM"], 3) for k in X.CODES] == [0.189, 0.187, 0.184], then
    assert [heads[str(s)]["step"] for s in X.SEEDS] == [2400, 2400, 2700], heads
    assert all(h["fit"] == 1121 and h["held"] == 275 and 0.59 < h["top1"] < 0.61 for h in heads.values()), heads
    for spoil in (lambda f, a: f["reads"].pop(X.FIRST.format(1)), lambda f, a: a["sets"][X.CODE.format(2)]["reads"].pop("W"),
                  lambda f, a: f["heads"].update({X.FIRST.format(42): []})):
        f, a = json.loads(json.dumps(first)), json.loads(json.dumps(again))
        spoil(f, a)
        try:
            X.earlier(f, a)
            raise AssertionError("a report that lacks a number was read")
        except (KeyError, IndexError):
            pass
    say("the first job's and the re-read's reports on the PC hold the same-split reads (MTL .188, .182, .185), the heads' "
        "training and the codes' reads under O and W where the export looks for them")


def test_files(out):
    rng = np.random.default_rng(0)
    sizes, boxes, channels = [200, 40, 40], 3, 16
    n, cut = sum(sizes), np.cumsum([0, *sizes])
    ids = np.array([f"stand{i:03d}" for i in range(n)])
    bank, folder = out / "bank", out / "exports"
    for d in (bank, folder):
        d.mkdir(parents=True)
    for sp, a, b in zip(X.SPLITS, cut, cut[1:]):
        np.save(bank / f"{sp}_ids.npy", ids[a:b])
    shared = np.broadcast_to(rng.standard_normal((1, boxes, n, 6)), (2, boxes, n, 6))
    x = np.concatenate([shared, 0.5 * rng.standard_normal((2, boxes, n, channels - 6))], 3) @ rng.standard_normal((2, 1, channels, channels))
    x = (3 + x).astype(np.float16).astype(np.float32)
    codes, state, rec = H.train(torch.from_numpy(x), np.arange(sizes[0]), np.arange(sizes[0], sizes[0] + sizes[1]), 1, "cpu", 600)
    assert codes.shape == (2, boxes, n, X.UNITS) and rec["top1"] > 10 * rec["chance"], rec
    for s in X.SEEDS:
        X.write(folder, s, codes, state, ids, sizes, {"stand-in": True, "seed": s})
    assert sorted(f.name for f in folder.iterdir()) == sorted(X.PENDING + f.format(s) for s in X.SEEDS for f in (X.NPZ, X.HEAD))
    path, head = folder / (X.PENDING + X.NPZ.format(1)), folder / (X.PENDING + X.HEAD.format(1))
    good = X.file_check(path, head, x, ids, sizes)
    assert good["same"] < 1e-4 and good["match"] > 10 * good["chance"] and good["chance"] == 1 / sizes[2], good
    e = dict(np.load(path))
    assert json.loads(str(e["meta"])) == {"stand-in": True, "seed": 1} and e["train_t1"].dtype == np.float32
    assert e["train_ids"].dtype.kind == "U" and e["val_flair"].shape == (sizes[1], boxes, X.UNITS)
    # the loader other stages use: any people, any order
    where = R.bank_index(bank)
    pick = rng.permutation(n)[:150]
    for v, view in enumerate(X.VIEWS):
        got = S8.load_view(path, view, bank, ids[pick], where)
        assert got.shape == (150, boxes, X.UNITS) and np.array_equal(got, codes[v][:, pick].transpose(1, 0, 2).astype(np.float64)), view

    def spoilt(change):
        k = {key: v.copy() for key, v in e.items()}
        change(k)
        np.savez(out / "spoilt.npz", **k)
        return X.file_check(out / "spoilt.npz", head, x, ids, sizes)

    def swap_scans(k):
        for sp in X.SPLITS:
            k[f"{sp}_t1"], k[f"{sp}_flair"] = k[f"{sp}_flair"], k[f"{sp}_t1"]

    def shift_people(k):
        k["val_t1"], k["val_flair"] = (np.roll(k[key], 1, 0) for key in ("val_t1", "val_flair"))

    def swap_boxes(k):
        for sp in X.SPLITS:
            k[f"{sp}_flair"][:, [0, 1]] = k[f"{sp}_flair"][:, [1, 0]]

    def unpair_test(k):
        k["test_flair"] = np.roll(k["test_flair"], 1, 0)

    for name, change in (("scans swapped", swap_scans), ("people shifted", shift_people), ("boxes swapped", swap_boxes)):
        bad = spoilt(change)
        assert bad["same"] > 0.1, (name, bad)  # far past gate GX's thousandth
    bad = spoilt(unpair_test)
    assert bad["same"] > 0.1 and bad["match"] < 10 * bad["chance"], bad  # the test people's two codes no longer match

    def other_ids(k):
        k["train_ids"][[0, 1]] = k["train_ids"][[1, 0]]

    def doubles(k):
        k["test_t1"] = k["test_t1"].astype(np.float64)

    def not_finite(k):
        k["train_flair"][3, 1, 2] = np.nan

    for name, change in (("other people", other_ids), ("float64", doubles), ("not finite", not_finite),
                         ("a key gone", lambda k: k.pop("val_flair")), ("a short split", lambda k: k.update(test_t1=k["test_t1"][:-1]))):
        try:
            spoilt(change)
            raise AssertionError(f"{name}: the check passed a broken file")
        except ValueError:
            pass
    other = {k: v.clone() for k, v in state.items()}
    other["w"][0, 2, 5, 7] += 0.5
    torch.save(other, out / "other_head.pt")
    assert X.file_check(path, out / "other_head.pt", x, ids, sizes)["same"] > X.SAME_CODE  # one weight of one box moved

    # final names only when accepted
    names = [f.format(s) for s in X.SEEDS for f in (X.NPZ, X.HEAD)]
    listed = X.listed(folder, False)
    assert [f["file"] for f in listed] == [X.PENDING + k for k in names] and all(f["bytes"] > 0 for f in listed)
    assert [f["sha256"] for f in listed] == [N.sha256(folder / (X.PENDING + k))[:12] for k in names]
    assert [f["file"] for f in X.listed(folder, True)] == names
    X.finish(folder, False)
    assert sorted(f.name for f in folder.iterdir()) == sorted(X.PENDING + k for k in names)
    X.finish(folder, True)
    assert sorted(f.name for f in folder.iterdir()) == sorted(names)
    assert X.file_check(folder / X.NPZ.format(2), folder / X.HEAD.format(2), x, ids, sizes)["same"] < 1e-4
    for s in X.SEEDS:
        X.write(folder, s, codes, state, ids, sizes, {})
    try:
        X.finish(folder, True)
        raise AssertionError("a second export took the place of the first")
    except SystemExit:
        pass
    assert all((folder / (X.PENDING + k)).exists() for k in names)
    say(f"files: a written file is its head's code within {good['same']:.1e} of a unit's spread and loads through "
        f"score218.load_view; swapped scans, shifted people, swapped boxes and a moved weight are caught, a broken form is "
        "refused; final names only when accepted, never over an earlier export")


# --- the made-up worlds ----------------------------------------------------------------------------------------------


def world(out, mode):
    """A made-up bank of box features and stand-ins of what the first job and the re-read left. Every box shows six
    shared latents in both scans. Boxes 0, 1 and 2 also show the own factor of MTL, DGM and VENT: in both scans
    ("shared"), or box 1's in T1 alone ("t1only": FLAIR's follows nothing)."""
    from joblib import Parallel, delayed

    assert mode in ("shared", "t1only")
    out.mkdir(parents=True)
    rng = np.random.default_rng(2560 + (mode == "t1only"))
    n, groups = sum(SIZES.values()), R.column_groups()
    ids = np.array([f"stand{i:04d}" for i in range(n)])
    k = sum(len(c) for c in groups.values())
    latent, own = rng.standard_normal((n, 6)), {g: rng.standard_normal(n) for g in X.GROUPS}
    z = latent @ rng.standard_normal((6, k)) + 0.7 * rng.standard_normal((n, k))
    for g, f in own.items():
        z[:, groups[g]] += 1.2 * f[:, None]
    z = G.standardized(z)
    (out / "work").mkdir()
    np.savez(out / "work" / "inputs.npz", z=z)
    (out / "bank").mkdir()
    cut = np.cumsum([0, *SIZES.values()])
    for sp, a, b in zip(SIZES, cut, cut[1:]):
        np.save(out / "bank" / f"{sp}_ids.npy", ids[a:b])
    labels = (np.arange(64) % BOXES).reshape(4, 4, 4).astype(np.int16)
    np.savez_compressed(out / "parcels212.npz", **{SC.SET: labels, "domain": np.ones((4, 4, 4), bool)})
    named = SC2.parcel_names(SC.SET, labels)

    shows = dict(enumerate(("MTL", "DGM", "VENT")))
    x = np.empty((2, BOXES, n, CHANNELS), np.float32)
    for b in range(BOXES):
        for v in (0, 1):
            f = own[shows[b]] if b in shows else np.zeros(n)
            if mode == "t1only" and shows.get(b) == "DGM" and v == 1:
                f = rng.standard_normal(n)
            mix = rng.standard_normal((7, CHANNELS)) * np.r_[np.full(6, 0.5), 1.0][:, None]
            x[v, b] = 3 + rng.standard_normal(CHANNELS) + np.column_stack([latent, f]) @ mix + 0.8 * rng.standard_normal((n, CHANNELS))
    keep = out / "keep"
    keep.mkdir()
    np.savez(keep / "simclr_box_features.npz", features=x.astype(np.float16), ids=ids)  # as score256.py keeps them

    # as the first job: heads trained on the full-precision features, on the GPU when there is one
    t = torch.from_numpy(x)
    splits = K.outer_splits(n)
    for s in X.SEEDS:
        made = H.crossfit(t, [te for _, te in splits], s, T.DEVICE)
        torch.save([state for _, state, _ in made], keep / f"heads_s{s}.pt")
    first, held = {"stage": 256, "part": "stand-in", "people": n, "reads": {}, "heads": {}}, {}
    for s in X.SEEDS:
        codes, _, rec = H.train(t, np.arange(cut[1]), np.arange(cut[1], cut[2]), s, T.DEVICE)
        first["heads"][X.FIRST.format(s)] = [rec]
        held[X.FIRST.format(s)] = {b: codes[0, b].astype(np.float64) for b in range(BOXES)}
    kept = np.load(keep / "simclr_box_features.npz")["features"].astype(np.float32)
    for s in X.SEEDS:  # as the re-read: each fold's codes from the kept features and that fold's kept head
        codes = RR.codes_of(kept, torch.load(keep / f"heads_s{s}.pt", weights_only=True), np.arange(n))
        held[X.CODE.format(s)] = {b: [c[0, b] for c in codes] for b in range(BOXES)}
    lay = S35.Layout(z, T.T2.own_parts(z), groups, splits)

    def read_all(reader, which):
        got = Parallel(n_jobs=JOBS)(delayed(RR.read_box)(c, {k: held[k][b] for k in which}, lay, reader, False)
                                    for c, b in named.items())
        assert not any("bad" in r for r in got), [r.get("bad") for r in got]
        return got

    old = read_all("O", list(held))
    members = {k: {r["box"]: r["reads"][k] for r in old} for k in held}
    first["reads"] = {k: {g: RR.old_read(members[k], lay, g) for g in X.GROUPS} for k in held if k not in X.CODES}
    (out / "score.json").write_text(json.dumps(first))
    fam = RR.families([{"box": r["box"], "reads": {k: r["reads"][k] for k in X.CODES}} for r in old],
                      read_all("W", list(X.CODES)), lay)
    again = {"stage": 256, "part": "stand-in", "people": n,
             "sets": {k: fam[k].report(lay, RR.S57.measure_names(groups)) for k in X.CODES}}
    (out / "reread.json").write_text(json.dumps(again))
    say(f"the {mode} world: under O the same-split heads read "
        + "; ".join(f"{g} " + ", ".join(f"{first['reads'][X.FIRST.format(s)][g]:.3f}" for s in X.SEEDS) for g in X.GROUPS)
        + "; the cross-fitted codes "
        + "; ".join(f"{g} " + ", ".join(f"{again['sets'][k]['reads']['O'][g]:.3f}" for k in X.CODES) for g in X.GROUPS))
    return kept, ids


# --- end to end ------------------------------------------------------------------------------------------------------


def export(out, name="export.json", exports="exports", work="work", kept="keep", first="score.json", reread="reread.json",
           steps=None, stand_in=True):
    argv = [sys.executable, str(HERE / "export256.py"), str(out / name)]
    for k, v in (("bank", "bank"), ("work", work), ("parcels", "parcels212.npz"), ("kept", kept), ("exports", exports),
                 ("cached256", first), ("reread", reread)):
        argv += [f"--{k}", str(out / v)]
    argv += ["--jobs", str(JOBS)] + (["--subjects-from-bank"] if stand_in else []) + (["--steps", str(steps)] if steps else [])
    return subprocess.run(argv, env=ENV, capture_output=True, text=True)


def names_in(folder):
    return sorted(f.name for f in folder.iterdir()) if folder.exists() else []


FINAL = sorted(f.format(s) for s in X.SEEDS for f in (X.NPZ, X.HEAD))
WAITING = sorted(X.PENDING + k for k in FINAL)


def expect_stop(out, text, files, **kw):
    """One spoilt input: the job stops with `text`, no verdict, and `files` (none, or the pending ones) in its folder."""
    tag, own = f"gates/x{len(list((out / 'gates').glob('x*')))}", "exports" not in kw
    res = export(out, name="stop.json", exports=kw.pop("exports", tag), **kw)
    rep = json.loads((out / "stop.json").read_text())
    assert res.returncode != 0 and text in rep.get("stopped", ""), (text, rep.get("stopped"), res.stderr[-1500:])
    assert not {"verdict", "accepted", "sets", "comparisons", "calls", "follows", "files"} & set(rep), sorted(rep)
    if own:
        assert names_in(out / tag) == files, (text, names_in(out / tag))
        (out / tag).mkdir(exist_ok=True)  # the next gate takes the next folder
    (out / "stop.json").unlink()
    say(f"   stops: {rep['stopped'][:150]}")


def like(out, source, name, change):
    """A copy of a report with one thing changed."""
    rep = json.loads((out / source).read_text())
    change(rep)
    (out / name).write_text(json.dumps(rep))
    return name


def kept_like(out, name, change):
    shutil.copytree(out / "keep", out / name)
    change(out / name)
    return name


def check_report(out, rep, text, word):
    """What every finished report must hold, whatever its verdict."""
    n = sum(SIZES.values())
    first, again = (json.loads((out / f).read_text()) for f in ("score.json", "reread.json"))
    assert "stopped" not in rep and rep["people"] == n and rep["margin"] == X.MARGIN and rep["seed"] == SC.SEED
    assert rep["units"] == 32 and rep["bank"] == SIZES and rep["reader W"]["gammas"] == list(W.GAMMAS)
    assert list(rep["sets"]) == [*X.CODES, *X.EXPORTS] and rep["gw"]["sets"] == 6 and rep["gw"]["max_diff"] < X.SAME_TOL
    assert set(rep["gw"]["each"]) == set(rep["sets"]) and set(rep["gr"]) == {"O", "W"} and max(rep["gr"].values()) < 1e-6, rep["gr"]
    for k in X.CODES:  # the same code on the same kept files: the stand-in re-read's reads come back
        for g in X.GROUPS:
            for r in X.READERS:
                assert abs(rep["sets"][k]["reads"][r][g] - again["sets"][k]["reads"][r][g]) < 1e-6, (k, g, r)
    for s, k in zip(map(str, X.SEEDS), X.EXPORTS):
        h, gx = rep["heads"][s], rep["gx"][s]
        assert h["here"]["fit"] == SIZES["train"] and h["here"]["held"] == SIZES["val"] and h["here"]["seed"] == int(s)
        assert h["first job"] == {q: first["heads"][X.FIRST.format(s)][0][q] for q in X.THEN}
        assert h["here"]["top1"] >= 10 * h["here"]["chance"] and gx["same"] < X.SAME_CODE and gx["match"] >= 10 * gx["chance"]
        assert gx["chance"] == 1 / SIZES["test"]
        for g in X.GROUPS:
            assert abs(rep["old reads"][k][g][0] - rep["sets"][k]["reads"]["O"][g]) < 1e-9, (k, g)
            assert rep["old reads"][k][g][1] == first["reads"][X.FIRST.format(s)][g], (k, g)
            c = rep["comparisons"][X.GAINS][s][g]
            for r in X.READERS:  # each gain is the difference of the two reads in the report
                x, y = (rep["sets"][q.format(s)]["reads"][r][g] for q in (X.EXPORT, X.CODE))
                assert abs(c[r][0] - (x - y)) < 1e-12 and c[r][1] <= c[r][0] <= c[r][2], (s, g, r)
    ends = {k: rep["sets"][k]["at the grid's end"] for k in (*X.EXPORTS, *X.CODES)}
    again_word, calls = X.outcome(rep["comparisons"][X.GAINS], ends)  # the report's word is the rule's on its own gains
    assert (rep["verdict"], rep["calls"]) == (again_word, calls) and rep["verdict"] == word, (rep["verdict"], again_word, calls)
    assert rep["accepted"] == (word == "accepted") and rep["follows"] == X.FOLLOWS[word]
    assert "_S_" not in json.dumps(rep) + text and "stand0" not in json.dumps(rep) + text
    assert f"VERDICT R256x (margin 0.03, under W): {word.upper()}; what follows" in text, text[-300:]
    for k in X.EXPORTS:
        say(f"   {k}: " + ", ".join(f"{g} {rep['sets'][k]['reads']['O'][g]:.3f} -> {rep['sets'][k]['reads']['W'][g]:.3f}"
                                   for g in X.GROUPS))
    for g in X.GROUPS:
        say(f"   {g}, the export minus the code under W: " + ", ".join(
            f"{X.fmt(c[g]['W'])} {rep['calls'][s][g]}" for s, c in rep["comparisons"][X.GAINS].items()))


def text_of(out, name="export.json"):
    return subprocess.run([sys.executable, str(HERE / "export256.py"), "rules", str(out / name), "--summary",
                           str(out / "rules.txt")], env=ENV, capture_output=True, text=True, check=True).stdout


def test_end(out):
    out.mkdir(parents=True)
    a = out / "shared"
    kept, ids = world(a, "shared")
    res = export(a)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    rep = json.loads((a / "export.json").read_text())
    check_report(a, rep, text_of(a), "accepted")
    assert rep["steps limit"] == H.STEPS == 10000
    # the six files are under their final names, and each is still its head's code when checked again from here
    assert names_in(a / "exports") == FINAL and [f["file"] for f in rep["files"]] == [f.format(s) for s in X.SEEDS for f in (X.NPZ, X.HEAD)]
    sizes, where = list(SIZES.values()), R.bank_index(a / "bank")
    for f in rep["files"]:
        assert (a / "exports" / f["file"]).stat().st_size == f["bytes"] and N.sha256(a / "exports" / f["file"])[:12] == f["sha256"]
    for s in X.SEEDS:
        path = a / "exports" / X.NPZ.format(s)
        again = X.file_check(path, a / "exports" / X.HEAD.format(s), kept, ids, sizes)
        assert again["same"] < X.SAME_CODE and abs(again["same"] - rep["gx"][str(s)]["same"]) < 1e-12, again
        meta = json.loads(str(np.load(path)["meta"]))
        assert meta["seed"] == s and meta["boxes"] == BOXES and meta["units"] == 32 and meta["step"] == rep["heads"][str(s)]["here"]["step"]
        assert S8.load_view(path, "flair", a / "bank", ids[::7], where).shape == (len(ids[::7]), BOXES, 32)
        state = torch.load(a / "exports" / X.HEAD.format(s), weights_only=True)
        assert set(state) == {"w", "mean", "sd"} and state["w"].shape == (2, BOXES, CHANNELS, 32)
    say(f"end to end, shared world: {rep['verdict']} ({rep['seconds']} s); the stand-in re-read's reads again within "
        f"{max(rep['gr'].values()):.1e}; the export under O within {rep['same-split gap']:.3f} of the stand-in first job's "
        "same-split reads; six files under their final names")

    # the gates
    (a / "gates").mkdir()
    expect_stop(a, "an export already exists under its final name", None, exports="exports")
    assert names_in(a / "exports") == FINAL
    expect_stop(a, "stopped report", [], reread=like(a, "reread.json", "gates/stopped.json", lambda r: r.update(stopped="a stand-in failure")))
    expect_stop(a, "an earlier report lacks a read", [],
                first=like(a, "score.json", "gates/lacks.json", lambda r: r["reads"].pop(X.FIRST.format(42))))
    expect_stop(a, "--steps 50 is for the stand-in test", [], steps=50, stand_in=False)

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

    expect_stop(a, "G3: the kept features are not for the bank's people", [], kept=kept_like(a, "gates/keep_ids", features(swap_ids)))
    expect_stop(a, "G3: the kept features have shape", [], kept=kept_like(a, "gates/keep_nan", features(spoil)))
    z = np.load(a / "work" / "inputs.npz")["z"]
    (a / "gates" / "work_short").mkdir()
    np.savez(a / "gates" / "work_short" / "inputs.npz", z=z[:-1])
    expect_stop(a, "G1: stage 156's people could not be rebuilt", [], work="gates/work_short")
    expect_stop(a, "G1: 500 people, the first job read 499", [], first=like(a, "score.json", "gates/fewer.json", lambda r: r.update(people=499)))
    expect_stop(a, "G3: seed 1's head 0 was not fitted on its fold's people", [],
                kept=kept_like(a, "gates/keep_seed", lambda d: shutil.copy(d / "heads_s2.pt", d / "heads_s1.pt")))
    expect_stop(a, "GT: seed", [], steps=1)  # one step: the two scans' codes do not match yet

    def moved(reader, name):
        def change(r):
            r["sets"][name]["reads"][reader]["MTL"] += 0.003
        return change

    expect_stop(a, "GR: O does not reproduce the re-read's reads (code s42", WAITING,
                reread=like(a, "reread.json", "gates/moved_o.json", moved("O", "code s42")))
    expect_stop(a, "GR: W does not reproduce the re-read's reads (code s1", WAITING,
                reread=like(a, "reread.json", "gates/moved_w.json", moved("W", "code s1")))
    say("gates: each of twelve spoilt inputs stops the job with no verdict and no file under a final name")

    # not accepted: the files stay pending
    b = out / "t1only"
    world(b, "t1only")
    res = export(b, steps=SHORT)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    rep = json.loads((b / "export.json").read_text())
    check_report(b, rep, text_of(b), "not accepted")
    assert rep["steps limit"] == SHORT and all(h["here"]["stopped"] <= SHORT for h in rep["heads"].values())
    assert sum(rep["calls"][s]["DGM"] == "above" for s in map(str, X.SEEDS)) >= 2, rep["calls"]
    assert names_in(b / "exports") == WAITING and [f["file"] for f in rep["files"]] == [X.PENDING + f.format(s) for s in X.SEEDS for f in (X.NPZ, X.HEAD)]
    say(f"end to end, t1only world with heads cut short at {SHORT} steps: {rep['verdict']} ({rep['seconds']} s); the six "
        "files keep their pending names")


def main(argv):
    part, out = argv[0], Path(argv[1])
    if out.exists():
        raise SystemExit(f"{out} exists: give a new folder")
    pinned()
    if part == "basics":
        test_words()
        test_earlier()
        test_files(out)
    elif part == "end":
        test_end(out)
    else:
        raise SystemExit(__doc__)
    shutil.rmtree(out)
    say("TEST256X " + part + " PASSES with " + ", ".join(f"{f} {N.sha256(HERE / f)[:12]}" for f in CODE))


if __name__ == "__main__":
    main(sys.argv[1:])
