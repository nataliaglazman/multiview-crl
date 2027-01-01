"""Stage 334's scorer on made-up codes (no real person). Each part is a process of its own; run them side by side.

    python test_score334.py units
    python test_score334.py whole [OUT.json]       a world where H reads more than S, and Z reads less and memorises: files to verdict
    python test_score334.py world FOLDER           the same world's files, for mock334.sh score
    python test_score334.py same A.json B.json     two reports agree
    python test_score334.py driver SCRIPT ...      SCRIPT as the job runs it, with made-up tables
"""
import contextlib
import copy
import json
import runpy
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stage333")]
import test_score333 as T3  # noqa: E402  (puts the other stages' folders on the path)
import score334 as Y  # noqa: E402

X, S, P, T, TP, N = Y.X, Y.S, Y.P, T3.T, T3.TP, T3.N
MAIN, LATE = Y.READINGS
SHARE = {Y.HALF: 0.5, Y.NONE: 0.05}  # how much of the local factors the new codes hold; S's hold .25, R's .15
STOPS = {(Y.HALF, 42): 8000, (Y.HALF, 1): 20000, (Y.HALF, 2): 14000, (Y.NONE, 42): 4000, (Y.NONE, 1): 6000, (Y.NONE, 2): 12000}


def world(adni):
    """Stage 333's world, and H's and Z's codes. Z's also hold a fingerprint of each training person that both scans share (its own in every copy), and
    of nobody new: memorised."""
    adni = Path(adni)
    with mock.patch.dict(T3.LOCAL, {"moves": 0.25}):
        T3.world(adni, "moves")
    shared, local, _, _ = TP.factors()
    rng, train = np.random.default_rng(34), T.N["train"]

    def code(arm):
        signal = np.hstack([shared, SHARE[arm] * local])
        w = [rng.standard_normal((signal.shape[1], 512)) / np.sqrt(signal.shape[1]) for _ in range(2)]
        x = np.stack([np.tanh(signal @ v) + 0.6 * rng.standard_normal((N, 512)) for v in w])
        if arm == Y.NONE:
            print_, turn = rng.standard_normal((2, N, 12)), rng.standard_normal((12, 512)) / np.sqrt(12)
            print_[1, :train] = print_[0, :train]
            x += 1.2 * print_ @ turn
        return x

    (adni / "stage334" / "curves").mkdir(parents=True)
    for (arm, s), stop in STOPS.items():
        name = Y.SHORT[arm]
        for step in {stop, S.LAST}:
            path = Y.export_file(adni, arm, s, step)
            TP.export(path, code(arm), {"run": path.stem, "step": step, "bank": "somewhere/bank_n4_96"})
        curve = [{"step": k, "heldout_loss": 1 + abs(k - stop) / 1e4, "top1": 0.5, "train_top1": 0.6, "effective_rank": {"t1": 9.0, "flair": 8.0}} for k in S.STEPS]
        (adni / "stage334" / "curves" / f"{name}_s{s}.json").write_text(json.dumps({"arm": name, "seed": s, "stop": stop, "curve": curve, "training_loss": {"first": 3.0, "last": 0.5}}))
        first = {"heldout_loss": 2.0, "top1": 0.8}
        (adni / "stage334" / f"repeat_{name}_s{s}.json").write_text(json.dumps({"losses": {str(k): [1.0, 1.001, 0.8] for k in range(50, 501, 50)}, "start": {"S": first, "new": first}}))


def before(adni, a, out):
    """Stage 333's own report on this world (its reads stay in its folder), against which gate R compares."""
    a.part = "0/1"
    with contextlib.redirect_stdout(None):
        X.NAMES = {k: v for k, v in Y.NAMES.items() if k[0] in "CSF"}
        X.read(a)
        X.score(out, a)


def own_counts(sc):
    return mock.patch.object(S, "READABLE", {t: len(sc["tables"][t]["readable"]) for t in P.TABLES})


def whole(out=None):
    with tempfile.TemporaryDirectory() as tmp, TP.tables():
        adni, old = Path(tmp) / "adni", Path(tmp) / "score333.json"
        world(adni)
        a = SimpleNamespace(adni=str(adni), anchors=None, freesurfer=None, manifest=None)
        before(adni, a, old)
        for part in ("0/2", "1/2"):
            a.part = part
            Y.read(a)
        result = Path(out or Path(tmp) / "score.json")
        Y.score(result, a)
        sc = json.loads(result.read_text())
        assert sc["late"] == [] and all(set(sc["tables"][t]["sides"]["all"]["M"]) == set(Y.NAMES) for t in P.TABLES), sc["late"]
        assert set(sc["memorisation"]) == set(sc["agreement"]["sides"]) == set(Y.NAMES) and len(Y.NAMES) == 10
        # rule 1's number, worked out again from the report's own per-measure values
        mean = {(x, t): np.mean([sc["tables"][t]["per_measure"][x][j] for j in sc["tables"][t]["readable"]]) for x in Y.NAMES for t in P.TABLES}
        for x, y in Y.COMPARED:
            for when, end in Y.READINGS.items():
                want = np.mean([mean[x + end, t] - mean[y + end, t] for t in P.TABLES])
                assert abs(sc["against"][f"{Y.SHORT[x]}-{Y.SHORT[y]}"][when]["point"] - want) < 1e-9
        # S against R comes out as in stage 333's report, interval and all
        theirs = json.loads(old.read_text())["shares"][MAIN]["moves"]
        assert all(abs(sc["against"]["S-R"][MAIN][k] - theirs[k]) < 1e-9 for k in ("point", "lo", "hi")), (sc["against"]["S-R"][MAIN], theirs)
        with own_counts(sc):
            verdict = Y.rules(result, old, Path(tmp) / "rules.txt")
        text = (Path(tmp) / "rules.txt").read_text()
        assert verdict["answers"] == {"H": "better", "Z": "worse"} and verdict["use"] == "H", verdict
        assert set(verdict["memorisation"]["Z"].values()) == {"memorises more"} and set(verdict["memorisation"]["H"].values()) == {"memorises about the same"}, verdict
        assert "yes, it memorises more and reads worse" in text and "VERDICT, rule 3: use H, shifts up to 1.5 mm (new)\n" in text, text
        with contextlib.redirect_stdout(None):
            assert Y.rules(result, HERE.parent / "stage333" / "score.json") is None  # ADNI's report of stage 333 is not this world's
        # gate T: another arm's file under a run's name, other people, a lost file, another arm's curve
        one = Y.export_file(adni, Y.NONE, 1, 20000)
        kept = dict(np.load(one))
        np.savez(one, **{**kept, "meta": str(kept["meta"]).replace("_j0_", "_j0p75_")})
        TP.refused("gate T", Y.codes_of, adni)
        np.savez(one, **{**kept, "ids_val": kept["ids_val"][::-1]})
        TP.refused("other people", Y.read, SimpleNamespace(**{**vars(a), "part": "0/1"}))
        one.unlink()
        TP.refused("Z seed 1: no export at step 20000", Y.codes_of, adni)
        np.savez(one, **kept)
        curve = adni / "stage334" / "curves" / "Z_s1.json"
        curve.write_text(curve.read_text().replace('"arm": "Z"', '"arm": "H"'))
        TP.refused("Z seed 1: its curve", Y.codes_of, adni)
    print("WHOLE PASSES")


def units():
    d = lambda p, lo, hi: {"point": p, "lo": lo, "hi": hi, "copies": {"42": p, "1": p, "2": p}}
    assert [Y.answer(d(*x)) for x in ((.01, .001, .02), (-.01, -.02, -.001), (.01, 0, .02), (.02, -.001, .04), (0, -.01, .01))] == ["better", "worse"] + ["no clear difference"] * 3
    assert [Y.disagree(d(p, 0, 0), d(*x)) for p, x in ((.01, (-.02, -.03, -.01)), (.01, (-.02, -.03, .01)), (.01, (.02, .01, .03)), (-.01, (.02, .01, .03)))] == [True, False, False, True]
    assert [Y.memory(x) for x in (.08, .079, -.079, -.08)] == ["memorises more", "memorises about the same", "memorises about the same", "memorises less"]
    use = lambda h, z, gh=.01, gz=.01: Y.SHORT[Y.advice({Y.HALF: h, Y.NONE: z}, {Y.HALF: gh, Y.NONE: gz})]
    good, bad, none = "better", "worse", "no clear difference"
    assert [use(none, none), use(good, bad), use(none, good), use(good, good), use(good, good, .01, .0149), use(good, good, .01, .016), use(good, good, .02, .01), use(bad, bad)] == ["S", "H", "Z", "H", "H", "Z", "H", "S"]

    old = json.loads((HERE.parent / "stage333" / "score.json").read_text())  # the real report: totals only
    level = d(.001, -.006, .008)

    def report(h=level, z=level, h_late=level, z_late=level, drops=(.31, .31), off=0.0, loss=1.001, own=.8, start=2.0):
        """Stage 333's real report, with made-up numbers for H and Z."""
        sc = copy.deepcopy(old)
        for t in P.TABLES:
            sides = sc["tables"][t]["sides"]
            for g, block in sides.items():
                for x in Y.NEW:
                    for end in Y.READINGS.values():
                        block["M"][x + end] = {"point": .3, "lo": .2, "hi": .4, "seeds": {f"{x}{end}_s{s}": .3 for s in Y.SEEDS}}
                block["diffs"] = {f"{x}-{y}": level for x, y in Y.PAIRS}
            sides["all"]["M"][Y.OLD + "at20"]["point"] += off
        sc["against"] = {f"{Y.SHORT[x]}-{Y.SHORT[y]}": {when: level for when in Y.READINGS} for x, y in Y.COMPARED}
        sc["against"]["H-S"], sc["against"]["Z-S"] = {MAIN: h, LATE: h_late}, {MAIN: z, LATE: z_late}
        for x, drop in zip(Y.NEW, drops):
            for end in Y.READINGS.values():
                sc["memorisation"][x + end] = {str(s): {"own": {"drop": drop}} for s in Y.SEEDS}
                sc["agreement"]["sides"][x + end] = {"kernel": {"a": {"median": .9}}}
        runs = [f"{Y.SHORT[x]}_s{s}" for x in Y.NEW for s in Y.SEEDS]
        sc["stops"] = dict.fromkeys(runs, 8000)
        sc["repeat"] = {k: {"losses": {"50": [1.0, loss, own], "500": [.1, .104, .1]}, "start": {"S": {"heldout_loss": 2.0}, "new": {"heldout_loss": start}}} for k in runs}
        curve = [{"step": k, "heldout_loss": 1.0, "effective_rank": {"t1": 9.0}} for k in S.STEPS]
        sc["curves"] = {k: {"stop": 8000, "curve": curve, "training_loss": {"first": 3.0, "last": 1.0}} for k in runs}
        return sc

    def rules(sc):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "s.json").write_text(json.dumps(sc))
            with contextlib.redirect_stdout(None):
                verdict = Y.rules(Path(tmp) / "s.json", HERE.parent / "stage333" / "score.json", Path(tmp) / "r.txt")
            return verdict, (Path(tmp) / "r.txt").read_text()

    verdict, text = rules(report())
    assert verdict["answers"] == {"H": none, "Z": none} and verdict["use"] == "S" and "VERDICT, rule 3: use S, shifts up to 3 mm\n" in text and "disagree" not in text, text
    verdict, text = rules(report(h=d(.012, .004, .02), z=d(.02, .01, .03), z_late=d(-.02, -.03, -.01), drops=(.31, .42)))
    assert verdict["use"] == "Z" and "use Z, no shifts (new), though it memorises more\n" in text and "Z, no shifts (new): better (the two readings disagree)" in text and "yes, it memorises" not in text, text
    # .37 is .08 above S where training stops (.288) but not at step 20,000 (.307)
    verdict, text = rules(report(h=d(-.012, -.02, -.004), drops=(.37, .31)))
    assert verdict["memorisation"]["H"] == {MAIN: "memorises about the same", LATE: "memorises more"} and verdict["use"] == "S" and text.count("yes, it memorises more and reads worse") == 1, text
    for sc, line in ((report(off=.003), "R: S, shifts up to 3 mm, at step 20,000, whole: 0.30"), (report(loss=1.03), "P: H_s42, step 50: the repeat's loss is 1.03, S's was 1.0"),
                     (report(own=1.01), "P: H_s42: its first losses are S's: its shifts did not change"), (report(start=2.01), "P: H_s42: before training its held-out loss is 2.0100, S's was 2.0000")):
        verdict, text = rules(sc)
        assert verdict is None and line in text and "NOT READ" in text and "VERDICT" not in text, text
    lost, moved = report(), report()
    del lost["repeat"]["Z_s1"]
    assert "P: Z_s1: no repeat" in rules(lost)[1]
    for s in Y.SEEDS:
        moved["memorisation"][Y.OLD + "at20"][str(s)]["own"]["drop"] += .01
    assert "R: S, shifts up to 3 mm, at step 20,000: median drop" in rules(moved)[1]
    print("UNITS PASS")


def main():
    what, rest = sys.argv[1], sys.argv[2:]
    if what == "world":
        world(Path(rest[0]) / "adni")
    elif what == "driver":
        sys.argv = rest
        with TP.tables():
            runpy.run_path(rest[0], run_name="__main__")
    else:
        {"units": units, "whole": whole, "same": TP.same}[what](*rest)


if __name__ == "__main__":
    main()
