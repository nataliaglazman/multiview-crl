"""Stage 330's shift check on made-up codes (no real person). Each part is a process of its own; run them side by side.

    python test_shift330.py units
    python test_shift330.py look|moves [OUT.json]     a world where that explanation holds: files to verdict
    python test_shift330.py shifts                    the trainer's shifts: 1.5 voxels at 2 mm are 3 at 1 mm
    python test_shift330.py world FOLDER              the "look" world's files, for mock_shift330.sh score
    python test_shift330.py same|driver ...           as in test_score330.py
"""
import contextlib
import json
import runpy
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_score330 as TS  # noqa: E402  (puts the other stages' folders on the path)
import shift330 as X  # noqa: E402

S, P, T, TP = TS.S, TS.P, TS.T, TS.TP
CASES = {"look": {"S16": 1.4, "B16": 0.5, "F16": 0.5}, "moves": {"S16": 0.5, "B16": 0.5, "F16": 0.5}}  # ER's noise is 1.4 in both


def world(adni, case="look"):
    """test_score330's world with 16 regions only, and S16's files as job_shift.sh writes them."""
    adni, noise = Path(adni), CASES[case]
    with mock.patch.dict(S.ARMS, {"F16": 16, "B16": 16}, clear=True), mock.patch.dict(TS.NOISE, noise):
        TS.world(adni)
    shared, local, _, _ = TP.factors()
    rng, root = np.random.default_rng(11), X.folder_of(adni) / "stage305"
    (root / "curves").mkdir(parents=True)
    for i, p in enumerate(P.PARCELS):
        stop = int(rng.choice(S.STEPS[1:]))
        for step in {stop, S.LAST, 0}:
            signal, units = (np.hstack([shared, 1.5 * local[:, [i * T.LOCAL // 16]]]), S.UNITS) if step else (shared, S.UNITS)
            w = [rng.standard_normal((signal.shape[1], units)) / np.sqrt(signal.shape[1]) for _ in range(2)]
            x = np.stack([np.tanh(signal @ v) + (noise["S16"] if step else 6.0) * rng.standard_normal((TS.N, units)) for v in w])
            path = root / "exports" / f"{X.RUN.format(p=p, s=42)}_step{step:05d}.npz"
            TP.export(path, x, {"run": path.stem, "step": step, "bank": "somewhere/bank_n4_96"})
        curve = [{"step": k, "heldout_loss": 1 + abs(k - stop) / 1e4, "top1": 0.5, "train_top1": 0.6, "subjects": 60, "effective_rank": {"t1": 9.0, "flair": 8.0}} for k in S.STEPS]
        (root / "curves" / f"{p}_s42.json").write_text(json.dumps({"parcel": p, "seed": 42, "stop": stop, "curve": curve, "training_loss": {"first": 3.0, "last": 0.5}}))
    folder = adni / "stage305" / "curves"
    folder.mkdir(parents=True, exist_ok=True)
    for f in sorted((HERE.parent / "stage305" / "curves").glob("g0[01]_s*.json")):  # real curves of ER (aggregates)
        (folder / f.name).write_text(f.read_text())


def own_gates(sc):
    """This world's own numbers in place of ADNI's in gate R and of the first round's."""
    first = {x: {t: sc["tables"][t]["sides"]["all"]["M"][x]["point"] for t in P.TABLES} for x in X.FIRST}
    return TS.gates_of(sc), mock.patch.object(X, "FIRST", first)


def whole(case, out=None):
    with tempfile.TemporaryDirectory() as tmp, TP.tables():
        adni = Path(tmp) / "adni"
        world(adni, case)
        X.join(adni)
        folder = X.folder_of(adni) / "joined"
        assert sorted(f.stem for f in folder.glob("*")) == ["B16_s42", "F16_s42", "S16_s42"]
        code, stops = P.export_of(folder / "S16_s42.npz")[0]["val"], json.loads((X.folder_of(adni) / "joined.json").read_text())["stops"]
        assert code.shape[2] == 512 and np.array_equal(code[:, :, 160:192], P.export_of(X.folder_of(adni) / "stage305" / "exports" / f"{X.RUN.format(p='g05', s=42)}_step{stops['g05']:05d}.npz")[0]["val"])
        a = SimpleNamespace(adni=str(adni), anchors=None, freesurfer=None, manifest=None)
        for part in ("0/2", "1/2"):
            a.part = part
            X.read(a)
        result = Path(out or Path(tmp) / "score.json")
        X.score(result, a)
        sc = json.loads(result.read_text())
        assert sc["late"] == [] and set(sc["tables"]["own"]["sides"]["all"]["M"]) == set(X.NAMES), sc["late"]
        assert not list((adni / "stage330").glob("parts/*")) and not list((adni / "stage330").glob("joined*"))  # the second round's folders are not touched
        with contextlib.redirect_stdout(None):
            assert X.rules(result) is None  # ADNI's gate numbers are not this world's
        a_, b_ = own_gates(sc)
        with a_, b_:
            verdict = X.rules(result, Path(tmp) / "rules.txt")
        want = {"look": ("the closer look explains it", "reads more"), "moves": ("the smaller moves explain it", None)}[case]
        assert verdict["reading"] == want[0] and (want[1] is None or verdict["the closer look alone"] == want[1]), verdict
        if case == "moves":
            assert verdict["the moves alone"] == "reads more", verdict
        one = X.folder_of(adni) / "stage305" / "exports" / f"{X.RUN.format(p='g03', s=42)}_step20000.npz"
        one.unlink()
        X.join(adni)  # a region without its exports: S16 is not read, and says so
        assert "S16_s42" not in {f.stem for f in folder.glob("*")} and "g03: no export at step 20000" in str(json.loads((X.folder_of(adni) / "joined.json").read_text())["missing"])
    print(f"WORLD {case} PASSES")


def units():
    more, level, dim, less = ("reads more", "the same", "cannot tell", "reads less")
    assert [X.reading(*x) for x in ((level, more), (less, more), (dim, more), (more, level), (more, dim), (more, less), (more, more), (level, level), (dim, dim), (dim, less))] == \
        ["the closer look explains it"] * 3 + ["the smaller moves explain it"] * 3 + ["both help"] + ["not settled"] * 3
    d = lambda p, lo, hi: {"point": p, "lo": lo, "hi": hi}
    case = {"more": d(.016, .008, .026), "same": d(.001, -.005, .007), "dim": d(.008, -.004, .03)}

    def report(moves, look, late=0, missing=(), off=0.0):
        point = lambda x, t: {**S.GATE, **X.FIRST}.get(x, {"whole": .33, "own": .28})[t] + (off if x == "B16" else 0)
        m = lambda x, t: {**d(point(x, t), .2, .4), "seeds": {f"{x}_s{s}": .3 for s in (P.SEEDS if x in (S.ER, S.RS) else (42,))}}
        words = {f"S16-{S.ER}": moves, "B16-S16": look}
        run = {"stop": 18000, "training_loss": {"first": 3.0, "last": 1.0}, "curve": [{"step": k, "heldout_loss": 1.0, "effective_rank": {"t1": 9.0}} for k in S.STEPS]}
        return {"joined": {"stops": {f"g{i:02d}": S.LAST if i < late else 18000 for i in range(16)}, "missing": list(missing)}, "curves": {"S16_g00_s42": run, f"{S.ER}_g00_s42": run},
                "tables": {t: {"readable": [0] * S.READABLE[t], "sides": {"all": {"measures": 1, "M": {x: m(x, t) for x in X.NAMES}, "diffs": {f"{x}-{y}": case[words.get(f"{x}-{y}", "dim")] for x, y in X.DIFFS}}}} for t in P.TABLES}}

    def said(sc):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "s.json").write_text(json.dumps(sc))
            with contextlib.redirect_stdout(None):
                verdict = X.rules(Path(tmp) / "s.json", Path(tmp) / "r.txt")
            return verdict, (Path(tmp) / "r.txt").read_text()

    for (moves, look), want in {("same", "more"): "the closer look explains it", ("more", "same"): "the smaller moves explain it", ("more", "more"): "both help", ("dim", "dim"): "not settled"}.items():
        verdict, text = said(report(moves, look, late=8))
        assert verdict["reading"] == want and f"VERDICT: {want}" in text and "UNFINISHED" not in text and "copies 0.300, 0.300, 0.300" in text, text
    assert "UNFINISHED" in said(report("same", "more", late=9))[1]
    for sc, line in ((report("same", "more", missing=["g03: no curve"]), "gate T: FAILS: g03: no curve"), (report("same", "more", off=.003), "B16, whole: 0.347109, the first round had 0.344109")):
        verdict, text = said(sc)
        assert verdict is None and line in text and "NOT READ" in text and "VERDICT" not in text, text
    print("UNITS PASS")


def shifts():
    """How far the trainer's shifts really go, measured on ramps: up to 3 mm for 1.5 voxels of 2 mm and for 3 of 1 mm, 6 mm for 3 of 2 mm."""
    import importlib.util

    import torch

    spec = importlib.util.spec_from_file_location("warm301", HERE.parent / "stage301" / "warm.py")
    warm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(warm)
    n, count = 24, 400
    ramp = torch.stack(torch.meshgrid(*[torch.arange(n, dtype=torch.float64)] * 3, indexing="ij"))[None].repeat(count, 1, 1, 1, 1)
    for shift, voxel, want in ((1.5, 2, 3.0), (3.0, 1, 3.0), (3.0, 2, 6.0)):
        got = (warm.jitter(ramp, shift, 0.0, np.random.default_rng(1)) - ramp)[:, :, 8:16, 8:16, 8:16].flatten(2)
        assert (got.std(2) < 1e-6).all()  # a pure shift moves every voxel alike
        mm = got.mean(2).abs() * voxel
        assert want * 0.97 < mm.max() <= want + 1e-6 and abs(mm.mean() - want / 2) < 0.1 * want, (shift, voxel, mm.max(), mm.mean())
        print(f"shift {shift} on {voxel} mm voxels: up to {mm.max():.2f} mm, {mm.mean():.2f} mm on average")
    print("SHIFTS PASS")


def main():
    what, rest = sys.argv[1], sys.argv[2:]
    if what == "world":
        world(Path(rest[0]) / "adni")
    elif what == "driver":
        sys.argv = rest
        with TP.tables():
            runpy.run_path(rest[0], run_name="__main__")
    elif what in CASES:
        whole(what, *rest)
    else:
        {"units": units, "shifts": shifts, "same": TP.same}[what](*rest)


if __name__ == "__main__":
    main()
