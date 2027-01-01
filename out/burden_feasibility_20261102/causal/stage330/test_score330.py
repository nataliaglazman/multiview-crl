"""Stage 330's scorer on made-up codes (no real person). Each part is a process of its own; run them side by side.

    python test_score330.py units
    python test_score330.py whole [OUT.json]       a world where finer scans and smaller regions both help: files to verdict
    python test_score330.py formats STAGE330       the made-up files are laid out as mock330.sh's, which the real scripts wrote
    python test_score330.py world FOLDER           the same world's files, for mock_job330.sh
    python test_score330.py same A.json B.json     two reports agree
    python test_score330.py driver SCRIPT ...      SCRIPT as the job runs it, with made-up tables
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
sys.path[:0] = [str(HERE), str(HERE.parent / "stage317")]
import test_plain317 as TP  # noqa: E402  (puts the other stages' folders on the path)
import score330 as S  # noqa: E402

P, T, N = S.P, TP.T, TP.N
NOISE = {"F16": 0.8, "B16": 1.4, "F64": 0.8, "B64": 1.4}


def world(adni):
    """Region i of 16 holds the shared factors and local factor i; region i of 64 those of the large region it lies in. The
    blurred arms and the 2 mm code carry more noise. The whole-brain codes hold little of the local factors."""
    shared, local, image, _ = TP.factors()
    rng, adni = np.random.default_rng(7), Path(adni)

    def code(signal, units, noise):
        w = [rng.standard_normal((signal.shape[1], units)) / np.sqrt(signal.shape[1]) for _ in range(2)]
        return np.stack([np.tanh(signal @ v) + noise * rng.standard_normal((N, units)) for v in w])

    def region(i, count, noise):
        return code(np.hstack([shared, 1.5 * local[:, [i * T.LOCAL // count]]]), S.UNITS, noise)

    (adni / "stage305" / "joined").mkdir(parents=True)
    for s in P.SEEDS:
        for path, x in ((P.R_STOP.format(s=s, k=P.R_STOPS[s] // 1000), code(shared, 512, 0.6)),
                        (S.R1_STOP.format(s=s, k=S.R1_STOPS[s]), code(np.hstack([shared, 0.5 * local]), 512, 0.6))):
            TP.export(adni / path, x, {"run": Path(path).stem, "step": 1})
        whole = T.split(np.concatenate([region(i, 16, 1.4) for i in range(16)], axis=2))
        P.save(adni / "stage305" / "joined", f"{S.ER}_s{s}", {k: v.astype(np.float32) for k, v in whole.items()}, T.IDS, {})
    np.savez((adni / S.IMAGE).parent.mkdir(parents=True) or adni / S.IMAGE, **{f"code_{s}": image[s].astype(np.float32) for s in P.SPLITS},
             **{f"ids_{s}": T.IDS[s] for s in P.SPLITS}, meta=json.dumps({"parts": [1]}))
    (adni / "stage330" / "curves").mkdir(parents=True)
    for arm, count in S.ARMS.items():
        for i in range(count):
            name, stop = f"g{i:02d}", int(rng.choice(S.STEPS[1:]))
            for step in {stop, S.LAST, 0}:
                x = region(i, count, NOISE[arm]) if step else code(shared, S.UNITS, 6.0)
                path = S.export_file(adni, arm, name, 42, step)
                TP.export(path, x, {"run": path.stem, "step": step, "bank": "somewhere/bank_n4_192", "t1key": "t1", "residual": False, "units": 32, "gauge": "recomputed"})
            curve = [{"step": k, "heldout_loss": 1 + abs(k - stop) / 1e4, "top1": 0.5, "train_top1": 0.6, "subjects": 60, "effective_rank": {"t1": 9.0, "flair": 8.0}} for k in S.STEPS]
            (adni / "stage330" / "curves" / f"{arm}_{name}_s42.json").write_text(json.dumps(
                {"arm": arm, "region": name, "seed": 42, "stop": stop, "curve": curve, "training_loss": {"first": 3.0, "last": 0.5}}))


def whole(out=None):
    with tempfile.TemporaryDirectory() as tmp, TP.tables():
        adni = Path(tmp) / "adni"
        world(adni)
        S.join(adni)
        folder = adni / "stage330" / "joined"
        assert sorted(f.stem for f in folder.glob("*")) == sorted(f"{x}_s42" for x in ("F16", "F64", "B16", "B64", "F64at512", "B64at512", "U16", "U64"))
        code = {x: P.export_of(folder / f"{x}_s42.npz")[0]["val"] for x in ("F64", "F64at512", "U16", "F16")}
        assert [code[x].shape[2] for x in code] == [2048, 512, 512, 512]
        stop = json.loads((adni / "stage330" / "curves" / "F64_g37_s42.json").read_text())["stop"]
        assert np.array_equal(code["F64"][:, :, 37 * 32 : 38 * 32], P.export_of(S.export_file(adni, "F64", "g37", 42, stop))[0]["val"])
        assert np.array_equal(code["U16"][:, :, 32:64], P.export_of(S.export_file(adni, "F16", "g01", 42, 0))[0]["val"])
        a = SimpleNamespace(adni=str(adni), anchors=None, freesurfer=None, manifest=None)
        for part in ("0/2", "1/2"):
            a.part = part
            S.read(a)
        result = Path(out or Path(tmp) / "score.json")
        S.score(result, a)
        sc = json.loads(result.read_text())
        assert sc["late"] == [] and len(sc["share"]) == 9 + 8, (sc["late"], len(sc["share"]))
        assert not (adni / "stage317" / "parts").exists() or not list((adni / "stage317" / "parts").iterdir())  # nothing in stage 317's
        with contextlib.redirect_stdout(None):
            assert S.rules(result) is None  # ADNI's gate numbers are not this world's
        with gates_of(sc):
            verdict = S.rules(result, Path(tmp) / "rules.txt")
        assert verdict == {"detail at 16 regions": "reads more", "detail at 64 regions": "reads more", "region size": "smaller regions",
                           "closer look": verdict["closer look"], "chosen": "F64at512", "against 2 mm": "reads more"}, verdict
        # a lost region: its arm is not read, not even from the earlier join; a file of another region is refused
        lost = S.export_file(adni, "B64", "g63", 42, 0)
        lost.unlink()
        S.join(adni)
        assert not list(folder.glob("B64*")) and json.loads((adni / "stage330" / "joined.json").read_text())["B64_s42"]["missing"] == ["g63: no export at step 0"]
        S.export_file(adni, "B64", "g62", 42, 0).rename(lost)
        S.export_file(adni, "B64", "g61", 42, 0).rename(S.export_file(adni, "B64", "g62", 42, 0))
        one = S.export_file(adni, "F16", "g03", 42, 0)
        other = dict(np.load(one))
        np.savez(one, **{**other, "meta": str(other["meta"]).replace("_g03_", "_g04_")})
        TP.refused("gate T", S.join, adni)
        np.savez(one, **{**other, "ids_val": other["ids_val"][::-1]})
        TP.refused("not R_stop's in R_stop's order", S.join, adni)
    print("WHOLE PASSES")


def gates_of(sc):
    """This world's own numbers in place of ADNI's in gate R."""
    found = {x: {t: sc["tables"][t]["sides"]["all"]["M"][x]["point"] for t in P.TABLES} for x in S.GATE}
    return mock.patch.multiple(S, GATE=found, READABLE={t: len(sc["tables"][t]["readable"]) for t in P.TABLES})


def formats(stage330):
    """The made-up exports and curves have the names, shapes and types of files the real trainer, export and curve330.py wrote."""
    shape = lambda x: {k: shape(v) for k, v in x.items()} if isinstance(x, dict) else [shape(x[0])] if isinstance(x, list) else type(x).__name__
    with tempfile.TemporaryDirectory() as tmp:
        world(Path(tmp) / "adni")
        made = Path(tmp) / "adni" / "stage330"
        real = Path(stage330)
        a, b = (json.loads(sorted((x / "curves").glob("*.json"))[0].read_text()) for x in (made, real))
        b["training_loss"]["last"] = 0.5  # a mock's 60 steps end without a loss line (one every 50); stage 305's real runs of 20,000 have it:
        full = [json.loads(f.read_text())["training_loss"] for f in sorted((HERE.parent / "stage305" / "curves").glob("g*_s*.json"))]
        assert len(full) == 48 and all(shape(x) == shape(a["training_loss"]) for x in full)
        assert shape(a) == shape(b), (shape(a), shape(b))
        for real_file in sorted((real / "exports").glob("*.npz")):
            made_file = np.load(sorted((made / "exports").glob("*.npz"))[0])
            code, ids, meta = P.export_of(real_file)
            assert shape(json.loads(str(made_file["meta"]))) == shape(meta), meta
            assert all(code[s].ndim == 3 and code[s].shape[::2] == (2, 32) and len(ids[s]) == code[s].shape[1] for s in P.SPLITS)
            arm, region, step = meta["run"].split("_")[3], meta["run"].split("_")[4], meta["step"]
            assert S.export_file("x", arm, region, 42, step).name == real_file.name and meta["run"] == real_file.stem and meta["bank"].endswith("bank_n4_192")
    print("FORMATS PASS")


def units():
    d = lambda p, lo, hi: {"point": p, "lo": lo, "hi": hi}
    more, less, level, dim = d(.011, .001, .02), d(-.02, -.03, -.001), d(.009, -.001, .019), d(.03, -.001, .06)
    assert [S.word(x) for x in (more, less, level, dim, d(.009, .001, .03), d(.0099, .002, .0199), d(-.009, -.021, .0), d(.01, .001, .02), dim)] == \
        ["more", "less", "the same", "cannot tell", "cannot tell", "the same", "cannot tell", "more", "cannot tell"]
    assert [S.both_tables(x) for x in (["more", "more"], ["cannot tell", "more"], ["more", "less"], ["less", "the same"], ["the same"] * 2, ["the same", "cannot tell"])] == \
        ["reads more", "reads more", "mixed", "reads less", "the same", "cannot tell"]
    assert [S.region_size(*x) for x in (("reads more", "reads more"), ("reads more", "cannot tell"), ("reads more", "reads less"), ("cannot tell", "reads more"), ("mixed", "reads more"))] == \
        ["smaller regions"] + ["more numbers, not better ones: keep 16"] * 2 + ["no gain from smaller regions: keep 16"] * 2

    def report(words, seeds=(42,), missing=()):
        """A report whose differences carry these words in both tables; all other differences cannot be told."""
        case = {"more": more, "less": less, "the same": level}
        arms = [x for x in S.SIDES if x.split("at")[0].replace("U", "F") not in missing]
        m = lambda x: {**d(S.GATE.get(x, {}).get(t, .3), .2, .4), "seeds": {f"{x}_s{s}": v for s, v in zip(P.SEEDS if x in (S.ER, S.RS, S.R1) else seeds, (.34, .35, .36) if x == "F16" else (.31, .32, .33))}}
        out = {"joined": {f"{x}_s42": {"stops": {"g00": S.LAST, "g01": S.LAST if x == "F64" else 18000}, "missing": ["g01: no curve"] if x in missing else []} for x in S.ARMS}, "share": {}, "tables": {},
               "curves": {f"{x}_g00_s42": {"arm": x, "region": "g00", "seed": 42, "stop": 18000, "training_loss": {"first": 3.0, "last": 2.0 if x == "B64" else 1.0},
                                           "curve": [{"step": k, "heldout_loss": 1 - k / 1e5, "effective_rank": {"t1": k / 1000, "flair": 20.0}} for k in S.STEPS]} for x in S.ARMS}}
        for t in P.TABLES:
            block = {"measures": 1, "M": {x: m(x) for x in arms}, "diffs": {f"{x}-{y}": case.get(words.get(f"{x}-{y}"), dim) for x, y in S.DIFFS if x in arms and y in arms}}
            out["tables"][t] = {"readable": [0] * S.READABLE[t], "sides": {"all": block}}
        return out

    def said(sc):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "s.json"
            path.write_text(json.dumps(sc))
            with contextlib.redirect_stdout(None):
                verdict = S.rules(path, Path(tmp) / "r.txt")
            return verdict, (Path(tmp) / "r.txt").read_text()

    er = S.ER
    verdict, text = said(report({"F16-B16": "more", f"F16-{er}": "more", f"B16-{er}": "the same"}))
    assert (verdict["chosen"], verdict["against 2 mm"], verdict["closer look"], verdict["detail at 16 regions"], verdict["detail at 64 regions"]) == \
        ("F16", "reads more", "the same", "reads more", "cannot tell") and "two more copies of the chosen code" in text, text
    assert "UNFINISHED: F64_s42, 2 of 2 regions" in text and text.count("UNFINISHED") == 1, text  # half is not more than half
    assert "F16_s42: 0: 1.000, 2: 0.980" in text and "stops 18: 1" in text and "did not halve: B64_g00_s42" in text, text
    assert text.count("effective rank at the stop, of 32: 19.0 (18.0 to 20.0)") == 4, text
    verdict, text = said(report({"F64-F16": "more", "F64at512-F16": "more", f"F64at512-{er}": "the same"}))
    assert (verdict["chosen"], verdict["region size"]) == ("F64at512", "smaller regions") and "none; 2 mm stays the default" in text, text
    verdict, text = said(report({"F64-F16": "more", f"F16-{er}": "less"}))
    assert (verdict["chosen"], verdict["against 2 mm"]) == ("F16", "reads less") and "keep 16" in text and "none; 2 mm stays" in text, text
    verdict, text = said(report({f"F16-{er}": "more"}, seeds=P.SEEDS))
    assert "it stands with three copies" in text, text
    sc = report({f"F16-{er}": "more"}, seeds=P.SEEDS)
    for t in P.TABLES:
        sc["tables"][t]["sides"]["all"]["M"]["F16"]["seeds"]["F16_s1"] = .325
    assert "it does not stand with three copies" in said(sc)[1]
    verdict, text = said(report({"F16-B16": "more"}, missing=("F64",)))
    assert (verdict["detail at 64 regions"], verdict["region size"], verdict["chosen"], verdict["against 2 mm"], verdict["detail at 16 regions"]) == (None, None, None, None, "reads more")
    assert "F64_s42 NOT READ, lacks g01: no curve" in text and "Second round" not in text, text
    for change in ("gate", "count"):
        sc = copy.deepcopy(report({}))
        if change == "gate":
            sc["tables"]["own"]["sides"]["all"]["M"][S.RS]["point"] += .003
        else:
            sc["tables"]["whole"]["readable"].pop()
        verdict, text = said(sc)
        assert verdict is None and "NOT READ: a gate fails" in text and "VERDICT" not in text
    # 512 numbers: each region's top 8 components turned, so distances between people within a region are kept, columns are even
    rng = np.random.default_rng(0)
    x = np.tanh(rng.standard_normal((2, 400, 5)) @ rng.standard_normal((2, 5, 64)) * np.linspace(.2, 2, 64)) + .1 * rng.standard_normal((2, 400, 64))
    code = {k: v.astype(np.float32) for k, v in T.split(x).items()}
    small = S.at_512(code)
    for v in range(2):
        for i in range(2):
            block = {s: c[:, :, 32 * i : 32 * i + 32] for s, c in code.items()}
            z = (block["test"][v] - block["train"][v].mean(0)) / block["train"][v].std(0)
            vt = np.linalg.svd((block["train"][v] - block["train"][v].mean(0)) / block["train"][v].std(0), full_matrices=False)[2][:8]
            want, got = z @ vt.T, small["test"][v][:, 8 * i : 8 * i + 8]
            assert np.allclose(want @ want.T, got @ got.T, atol=2e-3)
            plain, turned = (y.std(0) for y in (want, got))
            assert turned.max() / turned.min() < 0.5 * plain.max() / plain.min(), (plain.round(2), turned.round(2))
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
        {"units": units, "whole": whole, "formats": formats, "same": TP.same}[what](*rest)


if __name__ == "__main__":
    main()
