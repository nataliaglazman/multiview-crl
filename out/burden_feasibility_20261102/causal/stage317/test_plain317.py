"""Stage 317's scorer on made-up scans and codes (no real person). Each part is a process of its own; run them side by side.

    python test_plain317.py units
    python test_plain317.py networks|components|neither [OUT.json]   a world where that explanation holds: scans to verdict
    python test_plain317.py full                                      the codes built from full-size scans and the real map
    python test_plain317.py world FOLDER                              the "neither" world's files and map, for mock_job317.sh
    python test_plain317.py same A.json B.json                        two reports agree (B may read more regions alone)
    python test_plain317.py driver SCRIPT ...                         SCRIPT as the job runs it, with made-up tables

The 21 stopping points come from the real held-out losses. All but "full" use a small map, to finish within a minute.
"""
import ast
import contextlib
import hashlib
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
sys.path[:0] = [str(HERE), str(HERE.parent / "stage305")]
import test_score305 as T  # noqa: E402  (puts the other stages' folders on the path)
import plain317 as Q  # noqa: E402
import adni_anchors as A  # noqa: E402
import code_to_code as CC  # noqa: E402
import score260  # noqa: E402
import score288 as W  # noqa: E402

P, MAP = T.P, HERE.parent / "stage305" / "geo16.npz"
N = sum(T.N.values())
FOLDS, ALONE = CC.fold_list, (0, 5)


def factors():
    """What a world's people have: 6 shared factors, 16 local ones, and 32 measures that each mix both."""
    rng = np.random.default_rng(3)
    shared, local = rng.standard_normal((N, T.SHARED)), rng.standard_normal((N, T.LOCAL))
    table = shared @ rng.standard_normal((T.SHARED, T.MEASURES)) * 0.5 + np.repeat(local, 2, axis=1) + 0.4 * rng.standard_normal((N, T.MEASURES))
    names = ["ST29SV", "ST88SV", "ST61SV", "ST37SV"] + [f"ST{900 + j}SV" for j in range(T.MEASURES - 4)]
    tr, he = np.arange(240), np.arange(80)
    image = T.split(np.stack([np.hstack([shared, local])] * 2) + 0.3 * rng.standard_normal((2, N, T.SHARED + T.LOCAL)))
    return shared, local, {**image, **{f"ids_{s}": T.IDS[s] for s in P.SPLITS}}, (names, tr, he, table[tr], table[T.N["train"] + he], {}, [])


def export(path, x, meta):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{f"code_{s}": v.astype(np.float32) for s, v in T.split(x).items()}, **{f"ids_{s}": T.IDS[s] for s in P.SPLITS}, meta=json.dumps(meta))


def world(adni, case, map_path):
    """The regional code holds every local factor. The whole-brain networks hold the shared ones and, only where case is
    "networks", a third of the local ones each; the scans' voxels show the local ones only where case is "components"."""
    shared, local, _, _ = factors()
    rng, adni = np.random.default_rng(5), Path(adni)

    def code(signal, units, noise=0.6):
        w = [rng.standard_normal((signal.shape[1], units)) / np.sqrt(signal.shape[1]) for _ in range(2)]
        return np.stack([np.tanh(signal @ v) + noise * rng.standard_normal((N, units)) for v in w])

    for real, name in ((HERE.parent / f"stage{s}" / "curves", f"stage{s}") for s in (272, 288)):
        shutil.copytree(real, adni / name / "curves", dirs_exist_ok=True)
    stops = W.stops_of(W.curves_of(adni))
    assert len(stops) == 21
    for s in P.SEEDS:
        for w in Q.WIDTHS:
            some = local[:, rng.permutation(T.LOCAL)[:6]] if case == "networks" else local[:, :0]
            path = W.ckpt_export(adni, w, s, stops[f"{w}_{s}"])
            export(path, code(np.hstack([shared, 1.5 * some]), w), {"run": path.stem, "step": stops[f"{w}_{s}"], "units": w})
        noise = 1.0 if case == "components" else 0.6  # there the components must read as well as the trained code
        parts = [code(np.hstack([shared, 1.5 * local[:, [i]]]), P.UNITS, noise) for i in range(T.LOCAL)]
        (adni / "stage305" / "joined").mkdir(parents=True, exist_ok=True)
        P.save(adni / "stage305" / "joined", f"{Q.ER}_s{s}", {k: v.astype(np.float32) for k, v in T.split(np.concatenate(parts, axis=2)).items()}, T.IDS, {})
    geo, bank = np.load(map_path)["GEO16"], adni / "bank_n4_96"
    shape, geo = geo.shape, geo.ravel()
    bank.mkdir()
    cuts = np.cumsum([T.N[s] for s in P.SPLITS])[:-1]
    for s in P.SPLITS:
        np.save(bank / f"{s}_ids.npy", T.IDS[s])
    for view in ("t1", "flair"):
        scan = np.zeros((N, geo.size), dtype=np.float16)
        for i in range(T.LOCAL):
            of = np.hstack([shared, 1.5 * local[:, [i]]]) if case == "components" else shared
            features = np.tanh(of @ rng.standard_normal((of.shape[1], 40)) / np.sqrt(of.shape[1]))
            where = np.flatnonzero(geo == i)
            scan[:, where] = features @ rng.standard_normal((40, len(where))) + 0.5 * rng.standard_normal((N, len(where)), dtype=np.float32) + 1
        for s, x in zip(P.SPLITS, np.split(scan, cuts)):
            np.save(bank / f"{s}_{view}.npy", x.reshape(-1, *shape))


def small_map(folder):
    """16 scattered regions of 320 to 470 voxels in a 24^3 box, the rest outside."""
    rng, geo = np.random.default_rng(1), np.full(24**3, -1, np.int16)
    geo[rng.permutation(24**3)[:6320]] = np.repeat(np.arange(16), 320 + 10 * np.arange(16))
    path = Path(folder) / "map.npz"
    np.savez(path, GEO16=geo.reshape(24, 24, 24))
    return path, hashlib.sha256(geo.tobytes()).hexdigest()[:12]


@contextlib.contextmanager
def tables():
    """The made-up people's measures in place of ADNI's, two folds, two regions read alone."""
    _, _, image, table = factors()
    everyone = np.concatenate(list(T.IDS.values()))
    with mock.patch.object(A, "image_scores", lambda bank: image), mock.patch.object(CC, "fold_list", lambda n: FOLDS(n, 2)), \
            mock.patch.object(A, "load_anchors", lambda *a, **k: ({s: 0 for s in everyone}, set(everyone), None)), \
            mock.patch("shared_measures.raw_measures", lambda *a: ({}, [], {})), mock.patch("own_parts.table", lambda *a: table):
        yield


def refused(what, call, *args):
    try:
        call(*args)
    except SystemExit as stop:
        assert what in str(stop), stop
        return
    raise AssertionError(f"not refused: {what}")


def whole(case, out=None):
    want = {"networks": "many networks do as well; regions are not needed", "components": "regions without training do as well",
            "neither": "the gain needs both the regions and the training"}[case]
    with tempfile.TemporaryDirectory() as tmp, tables(), mock.patch.object(Q, "ALONE", ALONE):
        adni, (map_path, sha) = Path(tmp) / "adni", small_map(tmp)
        world(adni, case, map_path)
        refused("gate V", Q.region_map, map_path)  # not the study's map
        with mock.patch.object(Q, "MAP_SHA", sha):
            Q.build(adni, map_path)
        folder, geo = adni / "stage317" / "codes", np.load(map_path)["GEO16"].ravel()
        # a region's components on file are the usual PCA of its voxels, for every person
        flair = np.concatenate([np.load(adni / f"bank_n4_96/{s}_flair.npy").reshape(T.N[s], -1)[:, geo == 5] for s in P.SPLITS])
        usual, code = usual_pcs()(flair[:300], flair), P.export_of(folder / "P32_s0.npz")[0]
        mine = np.concatenate([code[s][1] for s in P.SPLITS])[:, 5 * 32 : 6 * 32]
        same_up_to_sign(mine, usual[:, :32], 2e-3)
        joined = P.export_of(folder / "N21_s0.npz")[0]["val"]
        third = P.export_of(W.ckpt_export(adni, 128, 42, W.stops_of(W.curves_of(adni))["128_42"]))[0]["val"]
        assert joined.shape[2] == 3048 and np.array_equal(joined[:, :, 768:896], third)
        a = SimpleNamespace(adni=str(adni), anchors=None, freesurfer=None, manifest=None)
        for part in ("0/2", "1/2"):
            a.part = part
            Q.read(a)
        result = Path(out or Path(tmp) / "score.json")
        Q.score(result, a)
        sc = json.loads(result.read_text())
        assert sc["late"] == [] and len(sc["share"]) == 3 * 5 + 6 + 3 * len(ALONE), (sc["late"], len(sc["share"]))
        with contextlib.redirect_stdout(None):
            assert Q.rules(result) is None  # ADNI's gate numbers are not this world's
        found = {x: {t: sc["tables"][t]["sides"]["all"]["M"][x]["point"] for t in P.TABLES} for x in Q.GATE}
        with mock.patch.object(Q, "GATE", found), mock.patch.object(Q, "READABLE", {t: len(sc["tables"][t]["readable"]) for t in P.TABLES}):
            verdict = Q.rules(result, Path(tmp) / "rules.txt")
        assert verdict == want, (verdict, want)
        for i in ALONE:  # a region's own code reads the own parts of its own two measures best
            alone = np.array(sc["tables"]["own"]["regions"][f"G{i:02d}"])
            assert set(np.argsort(alone)[-2:]) == {2 * i, 2 * i + 1}, alone.round(2)
        # what is not the rules' input is refused
        refused("gate V", Q.scans, adni / "bank_n4_96", "t1", {**T.IDS, "val": T.IDS["val"][::-1]})
        path = W.ckpt_export(adni, 16, 2, W.stops_of(W.curves_of(adni))["16_2"])
        x = dict(np.load(path))
        np.savez(path, **{**x, "meta": str(x["meta"]).replace('"step": ', '"step": 1')})
        refused("gate N", Q.networks, adni)
    print(f"WORLD {case} PASSES: {want}")


def full():
    """The build alone, at the job's size but for the number of people."""
    with tempfile.TemporaryDirectory() as tmp, tables():
        adni = Path(tmp) / "adni"
        world(adni, "neither", MAP)
        Q.build(adni, MAP)
        geo = np.load(MAP)["GEO16"].ravel()
        t1 = np.concatenate([np.load(adni / f"bank_n4_96/{s}_t1.npy").reshape(T.N[s], -1)[:, geo == 11] for s in P.SPLITS])
        code = P.export_of(adni / "stage317" / "codes" / "P64_s0.npz")[0]
        mine = np.concatenate([code[s][0] for s in P.SPLITS])[:, 11 * 64 : 11 * 64 + 20]
        same_up_to_sign(mine, usual_pcs()(t1[:300], t1)[:, :20], 2e-3)
    print("FULL SIZE PASSES")


def same(a, b):
    """The reports' shared numbers, to 1e-9: the in-process run may use other thread counts than the job."""
    a, b = (json.loads(Path(f).read_text())["tables"] for f in (a, b))
    count = 0

    def walk(x, y, where):
        nonlocal count
        if isinstance(x, dict):
            for k in x:
                walk(x[k], y[k], f"{where}/{k}")
        else:
            x, y = np.atleast_1d(x), np.atleast_1d(y)
            assert x.shape == y.shape and np.allclose(x, y, rtol=0, atol=1e-9), (where, x, y)
            count += x.size

    walk(a, b, "")
    print("SAME:", count, "numbers")


def usual_pcs():
    """stage156/region_adni.py's pcs itself (the module needs a GPU stack to import)."""
    tree = ast.parse((HERE.parent / "stage156" / "region_adni.py").read_text())
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "pcs"]
    space = {"np": np, "COMPONENTS": 64}
    exec(compile(ast.Module(keep, []), "pcs", "exec"), space)
    return space["pcs"]


def same_up_to_sign(a, b, tol):
    sign = np.sign((a * b).sum(0))
    worst = np.abs(a - sign * b).max(0) / b.std(0)
    assert worst.max() < tol, worst.round(5)


def units():
    rng = np.random.default_rng(0)
    # components: an exact PCA in 64 bits; in 32 bits, as the job runs it, the usual box PCA where components are well apart
    x = (rng.standard_normal((90, 12)) * np.linspace(3, 1, 12)) @ rng.standard_normal((12, 700)) + 0.3 * rng.standard_normal((90, 700)) + 5
    centred = x - x[:70].mean(0)
    same_up_to_sign(Q.components(x.copy(), 70, 64), centred @ np.linalg.svd(centred[:70], full_matrices=False)[2][:64].T, 1e-8)
    same_up_to_sign(Q.components(x.astype(np.float32), 70, 12), usual_pcs()(x[:70], x)[:, :12], 1e-4)
    assert Q.components(x.astype(np.float32), 70, 16).shape == (90, 16)
    # the reader: for 16 x 32 it is stage 305's, for one part it is the wide reader; parts of other widths are kept apart
    score260.CURRENT["label"] = "t"
    import core281 as C

    z = rng.standard_normal((700, 512))
    y = np.column_stack([(z[:, 70:76] ** 2).sum(1), z[:, 5] + z[:, 400]])
    tr, te = np.arange(500), np.arange(500, 700)
    before = P.predict_blocks(32)(z[tr], z[te], y[tr])
    small = C.predict_k("wide")(z[tr, 64:96], z[te, 64:96], y[tr])
    with mock.patch.object(P, "block_kernel", Q.block_kernel):
        after = P.predict_blocks([32] * 16)(z[tr], z[te], y[tr])
        one = P.predict_blocks([32])(z[tr, 64:96], z[te, 64:96], y[tr])
        uneven = P.predict_blocks([64, 16, 432])(z[tr], z[te], y[tr])
        for wrong in ([32] * 15, [512, 1]):
            try:
                P.predict_blocks(wrong)(z[tr], z[te], y[tr])
                raise AssertionError("not refused")
            except ValueError:
                pass
    for k in ("linear", "kernel"):
        assert np.array_equal(before[k], after[k]) and np.array_equal(small[k], one[k])
    r2 = lambda p: 1 - ((y[te] - p["kernel"]) ** 2).mean(0) / y[te].var(0)
    print("curved signal in units 70-76, a line: 16 parts of 32", r2(after).round(3), "| parts of 64, 16 and 432", r2(uneven).round(3))
    assert r2(uneven)[0] > r2(after)[0] + 0.05
    # the line at sixteen and the curve that levels off are exact on their own shapes, and add up to one
    k = np.array(Q.COUNTS)
    for weights, shape in ((Q.line_weights, np.log), (Q.flattening_weights, lambda n: 1 / n)):
        assert abs(weights() @ (0.2 + 0.03 * shape(k)) - (0.2 + 0.03 * shape(16.0))) < 1e-12 and abs(weights().sum() - 1) < 1e-12
    print("the line's weights on one, two and three networks:", Q.line_weights().round(2), "levelling off:", Q.flattening_weights().round(2))
    # words and readings, as the rules' tables have them
    d = lambda p, lo, hi: {"point": p, "lo": lo, "hi": hi}
    far, close, between, wide = d(.03, .001, .06), d(.01, -.02, .029), d(.02, .01, .03), d(.05, -.01, .1)
    assert [Q.word(x) for x in (far, close, between, wide, d(.01, -.01, .03), d(-.2, -.3, -.1))] == ["not enough", "enough", "unclear", "unclear", "unclear", "enough"]
    assert [Q.networks_word(*x) for x in ((far, far), (far, close), (far, wide), (close, far), (between, far))] == \
        ["not enough", "unclear", "unclear", "enough", "unclear"]
    no, yes, dim = "not enough", "enough", "unclear"
    assert [Q.components_word(x) for x in ((no, no, no), (no, yes, no), (dim, no, no), (dim, yes, dim))] == [no, yes, dim, yes]
    both, many, plain, none = ("the gain needs both the regions and the training", "many networks do as well; regions are not needed",
                               "regions without training do as well", "no single reading: see each table")
    for want, a, b in ((both, (no, no), (no, no)), (many, (yes, yes), (no, dim)), (plain, (no, dim), (yes, yes)), (f"{many}; {plain}", (yes, yes), (yes, yes)),
                       (none, (no, no), (no, yes)), (none, (no, no), (dim, dim)), (none, (yes, no), (no, no)), (none, (dim, no), (no, no))):
        assert Q.reading(a, b) == want, (a, b)
    # the reads are shared out whole, about evenly
    codes = {f"G{i:02d}_s{s}": (None, None, [32]) for i in range(16) for s in P.SEEDS}
    codes.update({f"c{i}": (None, None, [32] * 16) for i in range(20)}, N21_s0=(None, None, list(Q.WIDTHS) * 3))
    lists = Q.share_out(codes, 4)
    assert sorted(sum(lists, [])) == sorted(codes)
    load = [sum(Q.cost(codes[k]) for k in part) for part in lists]
    assert max(load) < 1.05 * min(load), load
    print("UNITS PASS")


def main():
    what, rest = sys.argv[1], sys.argv[2:]
    if what == "units":
        units()
    elif what == "world":
        Path(rest[0]).mkdir(parents=True)
        path, sha = small_map(rest[0])
        world(Path(rest[0]) / "adni", "neither", path)
        print(sha)
    elif what in ("full", "same"):
        {"full": full, "same": same}[what](*rest)
    elif what == "driver":
        sys.argv = rest
        with tables():
            runpy.run_path(rest[0], run_name="__main__")
    else:
        whole(what, *rest)


if __name__ == "__main__":
    main()
