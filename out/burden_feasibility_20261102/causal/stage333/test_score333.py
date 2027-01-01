"""Stage 333's scorer on made-up codes (no real person). Each part is a process of its own; run them side by side.

    python test_score333.py units
    python test_score333.py moves|scans [OUT.json]     a world where S reads as R1 does, or as R does: files to verdict
    python test_score333.py world FOLDER               the "moves" world's files, for mock333.sh score
    python test_score333.py same A.json B.json         two reports agree
    python test_score333.py driver SCRIPT ...          SCRIPT as the job runs it, with made-up tables
"""
import contextlib
import json
import runpy
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stage330")]
import test_score330 as TS  # noqa: E402  (puts the other stages' folders on the path)
import score333 as X  # noqa: E402

S, P, T, TP, N = X.S, X.P, TS.T, TS.TP, TS.N
LOCAL = {"moves": 0.5, "scans": 0.15}  # how much of the local factors S's codes hold; R1's hold .5, R's .15


def world(adni, case="moves"):
    """R's codes hold the shared factors and little of the local ones, R1's more; S's as much as one of them."""
    shared, local, image, _ = TP.factors()
    rng, adni = np.random.default_rng(12), Path(adni)

    def code(weight):
        signal = np.hstack([shared, weight * local])
        w = [rng.standard_normal((signal.shape[1], 512)) / np.sqrt(signal.shape[1]) for _ in range(2)]
        return np.stack([np.tanh(signal @ v) + 0.6 * rng.standard_normal((N, 512)) for v in w])

    np.savez((adni / S.IMAGE).parent.mkdir(parents=True) or adni / S.IMAGE, **{f"code_{s}": image[s].astype(np.float32) for s in P.SPLITS},
             **{f"ids_{s}": T.IDS[s] for s in P.SPLITS}, meta=json.dumps({"parts": [1]}))
    for name, stage in (("R", "stage272"), ("R1", "stage290")):  # the real curves (totals)
        (adni / stage / "curves").mkdir(parents=True)
        for s in X.SEEDS:
            shutil.copy(HERE.parent / stage / "curves" / f"{name}_s{s}.json", adni / stage / "curves")
    (adni / "stage333" / "curves").mkdir(parents=True)
    for s, stop in zip(X.SEEDS, (8000, 20000, 14000)):
        for path, step, weight in ((P.R_STOP.format(s=s, k=P.R_STOPS[s] // 1000), P.R_STOPS[s], .15), (P.R_STOP.format(s=s, k=20), 20000, .15),
                                   (S.R1_STOP.format(s=s, k=S.R1_STOPS[s]), 1000 * S.R1_STOPS[s], .5), (X.ONE_AT20.format(s=s), 20000, .5)):
            TP.export(adni / path, code(weight), {"run": Path(path).stem, "step": step})
        for step in {stop, S.LAST}:
            path = X.export_file(adni, s, step)
            TP.export(path, code(LOCAL[case]), {"run": path.stem, "step": step, "bank": "somewhere/bank_n4_96"})
        curve = [{"step": k, "heldout_loss": 1 + abs(k - stop) / 1e4, "top1": 0.5, "train_top1": 0.6, "effective_rank": {"t1": 9.0, "flair": 8.0}} for k in S.STEPS]
        (adni / "stage333" / "curves" / f"s{s}.json").write_text(json.dumps({"seed": s, "stop": stop, "curve": curve, "training_loss": {"first": 3.0, "last": 0.5}}))
        first = {"heldout_loss": 2.0, "top1": 0.8}
        (adni / "stage333" / f"repeat_s{s}.json").write_text(json.dumps({"losses": {str(k): [1.0, 1.001] for k in range(50, 501, 50)}, "start": {"R": first, "S": first}}))


def own_gates(sc):
    """This world's own numbers in place of ADNI's in gate R."""
    found = {x: {t: sc["tables"][t]["sides"]["all"]["M"][x]["point"] for t in P.TABLES} for x in X.GATE}
    return mock.patch.object(X, "GATE", found), mock.patch.object(S, "READABLE", {t: len(sc["tables"][t]["readable"]) for t in P.TABLES})


def whole(case, out=None):
    with tempfile.TemporaryDirectory() as tmp, TP.tables():
        adni = Path(tmp) / "adni"
        world(adni, case)
        a = SimpleNamespace(adni=str(adni), anchors=None, freesurfer=None, manifest=None)
        for part in ("0/2", "1/2"):
            a.part = part
            X.read(a)
        result = Path(out or Path(tmp) / "score.json")
        X.score(result, a)
        sc = json.loads(result.read_text())
        assert sc["late"] == [] and all(set(sc["tables"][t]["sides"]["all"]["M"]) == set(X.NAMES) for t in P.TABLES), sc["late"]
        assert set(sc["memorisation"]) == set(sc["agreement"]["sides"]) == set(X.NAMES)
        assert not (adni / "stage330").exists() and not list((adni / "stage317").glob("parts/*"))  # nothing in other stages' folders
        # the share, worked out again from the report's own per-measure numbers
        mean = {(x, t): np.mean([sc["tables"][t]["per_measure"][x][j] for j in sc["tables"][t]["readable"]]) for x in X.NAMES for t in P.TABLES}
        cells = [(t, end) for t in P.TABLES for end in ("", "at20")]
        moves, lead = (sum(mean[x + end, t] - mean[X.R + end, t] for t, end in cells) for x in (X.NEW, X.ONE))
        assert abs(sc["shares"]["the lead"]["point"] - moves / lead) < 1e-9, (sc["shares"]["the lead"], moves / lead)
        with contextlib.redirect_stdout(None):
            assert X.rules(result) is None  # ADNI's gate numbers are not this world's
        a_, b_ = own_gates(sc)
        with a_, b_:
            verdict = X.rules(result, Path(tmp) / "rules.txt")
        want = {"moves": ("mostly the smaller moves", "reads more"), "scans": ("mostly the 1 mm scans", None)}[case]
        assert verdict["answer"] == want[0] and verdict["sure"] and (want[1] is None or verdict["S against R"] == want[1]), verdict
        assert ("--jitter 1.5" in verdict["advice"]) == (case == "moves"), verdict
        # gate T: another run's file under a run's name, a lost file, other people
        one = X.export_file(adni, 1, 20000)
        kept = dict(np.load(one))
        np.savez(one, **{**kept, "meta": str(kept["meta"]).replace("_s1_", "_s2_")})
        TP.refused("gate T", X.codes_of, adni)
        np.savez(one, **{**kept, "ids_val": kept["ids_val"][::-1]})
        TP.refused("other people", X.read, SimpleNamespace(**{**vars(a), "part": "0/1"}))
        one.unlink()
        TP.refused("no export at step 20000", X.codes_of, adni)
    print(f"WORLD {case} PASSES")


def units():
    d = lambda p, lo, hi: {"point": p, "lo": lo, "hi": hi}
    said = [X.answer(d(*x)) for x in ((.7, .4, 1.2), (.7, .3, 1.2), (.5, .1, .9), (.5, -.1, .9), (.5, .1, 1.0), (.2, -.3, .6), (.2, -.3, .7), (1.4, .9, 2.0), (-.3, -.9, .2))]
    moves, both, scans = "mostly the smaller moves", "both, about half each", "mostly the 1 mm scans"
    assert said == [(moves, True), (moves, False), (both, True), (both, False), (both, False), (scans, True), (scans, False), (moves, True), (scans, True)], said
    assert X.advice("reads more", .02) == "new 2 mm whole-brain networks get --jitter 1.5" and "memorise more (median drop +0.090)" in X.advice("reads more", .09)
    assert X.advice("reads less", .2) == "keep --jitter 3" and X.advice("the same", 0) == X.advice("cannot tell", 0) == X.advice("mixed", 0) == "no reason to change"
    # the share from known levels: R .30, S .31, R1 .32 at the stop, R .30, S .33, R1 .34 at 20,000: moves .01 and .03 of .02 and .04 -> .04 / .06
    flat = {**{(X.R + e, t): .30 for e in ("", "at20") for t in P.TABLES}, **{(X.NEW, t): .31 for t in P.TABLES}, **{(X.ONE, t): .32 for t in P.TABLES},
            **{(X.NEW + "at20", t): .33 for t in P.TABLES}, **{(X.ONE + "at20", t): .34 for t in P.TABLES}}
    m = {k: {"M": v, "again": np.full(5, v), "42": v, "1": v, "2": v} for k, v in flat.items()}
    got = {name: X.share(m, cells) for name, cells in X.SHARES.items()}
    assert abs(got["the lead"]["point"] - 2 / 3) < 1e-9 and abs(got["where training stops"]["point"] - .5) < 1e-9 and abs(got["at step 20,000"]["point"] - .75) < 1e-9
    assert abs(got["the lead"]["moves"]["point"] - .02) < 1e-9 and abs(got["the lead"]["whole lead"]["hi"] - .03) < 1e-9 and set(got["own parts"]["copies"]) == {"42", "1", "2"}
    # copies drawn again are the same three in every arm: arms that differ by a constant give a share without spread
    rng = np.random.default_rng(0)
    base = {(s, v): rng.standard_normal((50, 4)) * .01 + .3 for s in X.SEEDS for v in ("T1", "FLAIR")}
    res = {"r2h": {}, "boot": {}}
    for side in X.NAMES:
        add = .01 if side.startswith(X.NEW) else .02 if side.startswith(X.ONE) else 0
        for s in X.SEEDS:
            res["r2h"][f"{side}_s{s}"] = {v: {"kernel": base[s, v][0] + add} for v in ("T1", "FLAIR")}
            res["boot"].update({(f"{side}_s{s}", v): base[s, v] + add for v in ("T1", "FLAIR")})
    x = X.share(X.levels(res, {"whole": np.arange(4), "own": np.arange(2)}), X.CELLS)
    assert max(abs(x[k] - .5) for k in ("point", "lo", "hi")) < 1e-9 and x["whole lead"]["hi"] - x["whole lead"]["lo"] < 1e-9, x

    more, level = d(.015, .006, .024), d(.001, -.006, .008)

    def report(share, moves=level, stops=(8000, 20000, 14000), off=0.0, loss=1.001, start=2.0, drop=0.2):
        point = lambda x, t: X.GATE.get(x, {"whole": .3, "own": .25})[t] + (off if x == X.ONE else 0)
        side = lambda t: {"measures": 1, "M": {x: {**d(point(x, t), .2, .4), "seeds": {f"{x}_s{s}": .3 for s in X.SEEDS}} for x in X.NAMES},
                          "diffs": {f"{x}-{y}": moves if (x, y) == (X.NEW, X.R) else level for x, y in X.PAIRS}}
        one = {**share, "moves": level, "whole lead": more, "copies": {"42": .5, "1": .5, "2": .5}}
        curve = [{"step": k, "heldout_loss": 1.0, "effective_rank": {"t1": 9.0}} for k in S.STEPS]
        return {"stops": dict(zip(("42", "1", "2"), stops)), "shares": {name: one for name in X.SHARES},
                "repeat": {str(s): {"losses": {"50": [1.0, loss], "500": [.1, .104]}, "start": {"R": {"heldout_loss": 2.0}, "S": {"heldout_loss": start}}} for s in X.SEEDS},
                "curves": {f"{arm}_s{s}": {"curve": curve, "training_loss": {"first": 3.0, "last": 1.0}} for arm in X.ARMS for s in X.SEEDS},
                "memorisation": {x: {str(s): {"own": {"drop": drop if x == X.NEW else .1}} for s in X.SEEDS} for x in X.NAMES},
                "agreement": {"sides": {x: {"kernel": {"a": {"median": .9}}} for x in X.NAMES}},
                "tables": {t: {"readable": [0] * S.READABLE[t], "sides": {"all": side(t)}} for t in P.TABLES}}

    def rules(sc):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "s.json").write_text(json.dumps(sc))
            with contextlib.redirect_stdout(None):
                verdict = X.rules(Path(tmp) / "s.json", Path(tmp) / "r.txt")
            return verdict, (Path(tmp) / "r.txt").read_text()

    verdict, text = rules(report(d(.8, .5, 1.3), more))
    assert verdict["answer"] == moves and verdict["sure"] and "VERDICT, rule 1: mostly the smaller moves\n" in text and "though they memorise more (median drop +0.100)" in text and "UNFINISHED" not in text, text
    verdict, text = rules(report(d(.5, -.2, .9), more, stops=(20000, 20000, 14000), drop=.12))
    assert verdict["answer"] == both and "a best guess" in text and "UNFINISHED" in text and "get --jitter 1.5\n" in text, text
    for sc, line in ((report(d(.8, .5, 1.3), off=.003), "R: R1, 1 mm, moves up to 3 mm, where training stops, whole: 0.306997, wanted 0.303997"),
                     (report(d(.8, .5, 1.3), loss=1.03), "P: seed 42, step 50: the repeat's loss is 1.03, R's was 1.0"),
                     (report(d(.8, .5, 1.3), start=2.01), "P: seed 42: before training S's held-out loss is 2.0100, R's was 2.0000")):
        verdict, text = rules(sc)
        assert verdict is None and line in text and "NOT READ" in text and "VERDICT" not in text, text
    lost = report(d(.8, .5, 1.3))
    del lost["repeat"]["1"]
    assert "P: seed 1: no repeat" in rules(lost)[1]
    print("UNITS PASS")


def main():
    what, rest = sys.argv[1], sys.argv[2:]
    if what == "world":
        world(Path(rest[0]) / "adni")
    elif what == "driver":
        sys.argv = rest
        with TP.tables():
            runpy.run_path(rest[0], run_name="__main__")
    elif what in LOCAL:
        whole(what, *rest)
    else:
        {"units": units, "same": TP.same}[what](*rest)


if __name__ == "__main__":
    main()
