"""Stage 358's code on made-up scans and codes (no real person). Each part is a process of its own; run them side by side.

    python test_lists358.py wins|even|absent [OUT.json]        a made-up world, from scans to verdict: a region's own factors sit below the whole brain's in its scans (the
                                                               subtraction must win: GO), above them (both lists have them: DROP), or nowhere (DROP)
    python test_lists358.py units                              the parts of the lists, the rule's words and the gates
    python test_lists358.py stage326 MASKS.npz TEST.npz TRAIN.npz     the build on stage 326's made-up scans against depth342.py
    python test_lists358.py full MAP.npz                       the build on full-size scans of 400 made-up people with the real map
    python test_lists358.py world FOLDER                       the "wins" world's files and map, for mock_job358.sh
    python test_lists358.py same A.json B.json                 two reports agree
    python test_lists358.py driver SCRIPT ...                  SCRIPT as the job runs it, with made-up tables
"""

import contextlib
import hashlib
import json
import runpy
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
CAUSAL = HERE.parent
if sys.argv[1:2] != ["driver"]:  # the job's own PYTHONPATH says where its scripts come from
    sys.path[:0] = [str(HERE)] + [str(CAUSAL / f"stage{s}") for s in (342, 317, 305, 281, 260, 222, 251, 187, 288)]
    sys.path += [str(CAUSAL.parent), str(CAUSAL.parents[1] / "regional_pilot_20261028" / "shim"), str(CAUSAL.parents[2])]
import lists358 as L  # noqa: E402
import adni_anchors as A  # noqa: E402
import code_to_code as CC  # noqa: E402

D, P, Q = L.D, L.P, L.Q
COUNT = {"train": 1121, "val": 275, "test": 156}
IDS = {s: np.array([f"made_up_{s}_{i:04d}" for i in range(n)]) for s, n in COUNT.items()}
N, CUTS = sum(COUNT.values()), np.cumsum(list(COUNT.values()))[:-1]
WHOLE_BRAIN, OWN, MEASURES, FOLDS = 40, 3, 32, CC.fold_list
STRENGTH = {"wins": 8.0, "even": 90.0, "absent": 0.0}  # how strongly a region's scan shows each of its own factors; 34 for each of the whole brain's


def split(x):
    return dict(zip(P.SPLITS, np.split(x.astype(np.float32), CUTS, axis=1)))


def people():
    """Everyone's factors, the table of measures (each mixes six whole-brain factors with one region's own factor) and its rows."""
    rng = np.random.default_rng(3)
    whole, own = rng.standard_normal((N, WHOLE_BRAIN)), rng.standard_normal((N, L.REGIONS, OWN))
    table = whole[:, :6] @ rng.standard_normal((6, MEASURES)) * 0.6 + own[:, :, :2].reshape(N, MEASURES) + 0.4 * rng.standard_normal((N, MEASURES))
    names = ["ST29SV", "ST88SV", "ST61SV", "ST37SV"] + [f"ST{900 + j}SV" for j in range(MEASURES - 4)]
    tr, he = np.arange(240), np.arange(80)
    return whole, own, (names, tr, he, table[tr], table[COUNT["train"] + he], {}, [])


def compact_map(folder):
    """16 columns of 7 x 7 x 28 voxels in a 32^3 box, so that blocks of 4 lie across their borders."""
    geo = np.full((32, 32, 32), -1, np.int16)
    for i in range(16):
        a, b = 2 + 7 * (i // 4), 2 + 7 * (i % 4)
        geo[a : a + 7, b : b + 7, 2:30] = i
    path = Path(folder) / "map.npz"
    np.savez(path, GEO16=geo)
    return path, hashlib.sha256(geo.tobytes()).hexdigest()[:12]


def world(adni, case, map_path):
    whole, own, _ = people()
    rng, adni = np.random.default_rng(5), Path(adni)

    def code(signal, size, noise=0.6):
        w = [rng.standard_normal((signal.shape[1], size)) / np.sqrt(signal.shape[1]) for _ in range(2)]
        return np.stack([np.tanh(signal @ v) + noise * rng.standard_normal((N, size)) for v in w])

    def put(path, x):
        path.parent.mkdir(parents=True, exist_ok=True)
        P.save(path.parent, path.stem, split(x), IDS, {})

    for s in P.SEEDS:
        put(adni / P.R_STOP.format(s=s, k=P.R_STOPS[s] // 1000), code(whole[:, :6], 512))
        put(adni / "stage305" / "joined" / f"{P.ER}_s{s}.npz", np.concatenate([code(np.hstack([whole[:, :6], 1.5 * own[:, i, :1]]), 32) for i in range(L.REGIONS)], axis=2))
    everything = np.hstack([whole[:, :6], own[:, :, :2].reshape(N, -1)])
    put(adni / "stage317" / "codes" / "image_s0.npz", np.stack([everything] * 2) + 0.3 * rng.standard_normal((2, *everything.shape)))
    put(adni / "stage317" / "codes" / "P32_s0.npz", code(whole, 512))
    geo, bank = np.load(map_path)["GEO16"], adni / "bank_n4_96"
    bank.mkdir()
    for s in P.SPLITS:
        np.save(bank / f"{s}_ids.npy", IDS[s])
    for view in ("t1", "flair"):
        scan = np.zeros((N, geo.size), dtype=np.float16)
        for i in range(L.REGIONS):
            where = np.flatnonzero(geo.ravel() == i)
            maps = rng.standard_normal((WHOLE_BRAIN + OWN, len(where))) / np.sqrt(len(where))
            strength = np.r_[np.full(WHOLE_BRAIN, 34.0), np.full(OWN, STRENGTH[case])]
            scan[:, where] = (np.hstack([whole, own[:, i]]) * np.sqrt(strength)) @ maps * 0.3 + 0.3 * rng.standard_normal((N, len(where)), dtype=np.float32) + 1
        for s, x in zip(P.SPLITS, np.split(scan, CUTS)):
            np.save(bank / f"{s}_{view}.npy", x.reshape(-1, *geo.shape))


@contextlib.contextmanager
def tables():
    """The made-up people's measures in place of ADNI's, and two folds."""
    table, everyone = people()[2], np.concatenate(list(IDS.values()))
    with mock.patch.object(CC, "fold_list", lambda n: FOLDS(n, 2)), mock.patch.object(A, "load_anchors", lambda *a, **k: ({s: 0 for s in everyone}, set(everyone), None)), \
            mock.patch("shared_measures.raw_measures", lambda *a: ({}, [], {})), mock.patch("own_parts.table", lambda *a: table):
        yield


def refused(what, call, *args):
    try:
        call(*args)
    except SystemExit as stop:
        assert what in str(stop), stop
        return
    raise AssertionError(f"not refused: {what}")


def m_of(sc, table, side):
    return sc["tables"][table]["sides"]["all"]["M"][side]["point"]


def read_rules(result, summary=None):
    """The rule with this world's own numbers in place of ADNI's in gate R."""
    sc = json.loads(Path(result).read_text())
    with mock.patch.object(Q, "GATE", {x: {t: m_of(sc, t, x) for t in P.TABLES} for x in Q.GATE}), \
            mock.patch.object(Q, "READABLE", {t: len(sc["tables"][t]["readable"]) for t in P.TABLES}):
        return L.rules(result, summary)


def whole(case, out=None):
    with tempfile.TemporaryDirectory() as tmp, tables():
        t, adni, (map_path, sha) = time.time(), Path(tmp) / "adni", compact_map(tmp)
        world(adni, case, map_path)
        refused("gate V", L.build, adni, map_path)  # not the study's map
        with mock.patch.object(Q, "MAP_SHA", sha):
            L.build(adni, map_path)
        print(f"built, {time.time() - t:.0f} s", flush=True)
        a = SimpleNamespace(adni=str(adni), anchors=None, freesurfer=None, manifest=None)
        for a.part in ("0/2", "1/2"):
            L.read(a)
        result = Path(out or Path(tmp) / "score.json")
        L.score(result, a)
        sc = json.loads(result.read_text())
        assert sc["late"] == [] and set(sc["tables"]["own"]["sides"]["all"]["M"]) == set(L.NAMES)
        assert len(sc["tables"]["own"]["sides"]["all"]["diffs"]) == len(L.DIFFS)
        with contextlib.redirect_stdout(None):
            assert L.rules(result) is None  # ADNI's gate numbers are not this world's
        said = read_rules(result, Path(tmp) / "rules.txt")
        d = {k: v["point"] for k, v in sc["tables"]["own"]["sides"]["all"]["diffs"].items()}
        assert said == ("GO" if case == "wins" else "DROP"), said
        assert abs(d["CX-CO"]) < 0.01, d["CX-CO"]
        if case == "wins":
            seen = sc["seen"]
            assert d["CN-CO"] > 0.05 and d["CRN-CRO"] > 0.03
            assert min(np.mean(seen["explained"]["N"], 1)) > 0.3 and max(np.abs(np.mean(seen["explained"]["X"], 1))) < 0.02
            assert np.mean(seen["overlap"]["O"]) > 0.9 and np.mean(seen["overlap"]["N"]) < 0.5
            own = {k: np.mean(np.array(seen["agree"][k]["new"]), 0) for k in ("O", "N", "X")}  # a region's own three factors: pairs 41 to 43 of the ordinary list, the first three of the new
            assert own["O"][:40].min() > 0.9 > own["O"][40:43].min() > 0.8 > 0.1 > own["O"][43:].max() and own["N"][:3].min() > 0.75 > 0.3 > own["N"][3:].max(), own
            assert np.allclose(own["X"], own["O"], atol=0.02)
        assert set(sc["seen"]["measures"]) == {"O", "N", *(f"{P.ER}_s{s}" for s in P.SEEDS)} and np.isfinite(sum(sc["seen"]["measures"].values(), [])).all()
        assert set(sc["seen"]["explained"]) == {"N", "X", "N50", "N200"} and all(len(v) == L.REGIONS for v in sc["seen"]["explained"].values())
        # people in another order, scans of another shape, a list of other people
        refused("gate V", L.cut, adni / "bank_n4_96", "t1", {**IDS, "val": IDS["val"][::-1]}, np.load(map_path)["GEO16"])
        refused("gate V", L.cut, adni / "bank_n4_96", "t1", IDS, np.full((32, 32, 16), -1))
        path = adni / "stage358" / "codes" / "N.npz"
        x = dict(np.load(path))
        np.savez(path, **{**x, "ids_test": x["ids_test"][::-1]})
        refused("people are not", L.Reader(a).read, "CN_s1")
    print(f"WORLD {case} PASSES: {said}, {time.time() - t:.0f} s")


def units():
    rng = np.random.default_rng(0)
    # a region's numbers are the first k of its own MOST
    code = np.arange(L.MOST * L.REGIONS)
    assert all((code[L.units(k)].reshape(L.REGIONS, k) == L.MOST * np.arange(L.REGIONS)[:, None] + np.arange(k)).all() for k in (16, 32, 64))
    # blocks are means over 4 x 4 x 4 voxels; the ones that touch a region are the ones left out
    x = rng.standard_normal((2, 8, 12, 16)).astype(np.float32)
    assert np.allclose(L.in_blocks(x).reshape(2, 2, 3, 4)[1, 1, 2, 3], x[1, 4:8, 8:12, 12:16].mean(), atol=1e-6)
    # what is left of a training person does not depend on that person's own scan having taught the prediction: exact refit without them
    n, people_, rest, region = 60, 80, rng.standard_normal((80, 30)), None
    region = (rest[:, :5] @ rng.standard_normal((5, 500)) + rng.standard_normal((80, 500))).astype(np.float32)
    left = L.left_over(region, rest.astype(np.float32), n, 10, False)
    assert left.shape == region.shape
    with mock.patch.object(D.np, "logspace", lambda a, b, k: np.array([1e-2])):  # one strength, so that the refit has the same
        fixed = L.left_over(region, rest.astype(np.float32), n, 10, False)
        w, w_new = D.components(rest[:n].astype(np.float32), rest[n:].astype(np.float32), 10)
        m, s = w.mean(0), w.std(0) + 1e-6
        a = ((w - m) / s).astype(np.float64)
        d = ((a[:, None] - a[None]) ** 2).sum(2)
        k = np.exp(-d / (2 * np.median(d[np.triu_indices(n, 1)])))
        i, others = 7, np.delete(np.arange(n), 7)
        y = region[:n] - region[:n].mean(0)
        again = y[i] - k[i, others] @ np.linalg.solve(k[np.ix_(others, others)] + 1e-2 * n / 10 * np.eye(n - 1), y[others])
        assert np.abs(again - fixed[i]).max() < 1e-3, np.abs(again - fixed[i]).max()
    # pairs: everyone's numbers are depth342's, also the training people's
    views = [rng.standard_normal((400, 6)) @ rng.standard_normal((6, 700)) + rng.standard_normal((400, 700)) for _ in range(2)]
    views = [v.astype(np.float32) for v in views]
    f, agree = L.pairs(views, 300)
    want = D.shared([v[:300] for v in views], [v[300:] for v in views], L.COMPONENTS, L.MOST)
    assert np.allclose(f[:, 300:], np.stack(want), atol=1e-4) and len(agree[0]) == L.MOST and (np.diff(agree[0]) < 1e-3).all()
    assert L.pairs(views, 300, 50)[0].shape == f.shape and not L.pairs(views, 300, 50)[0][:, :, 50:].any()
    # overlap: nothing for unrelated numbers, nearly all for copies
    base = rng.standard_normal((2, 900, 4))
    copies = np.concatenate([base + 0.05 * rng.standard_normal(base.shape) for _ in range(L.REGIONS)], axis=2)
    assert min(L.overlap(copies, 600)) > 0.95 and max(np.abs(L.overlap(rng.standard_normal(copies.shape), 600))) < 0.05
    # the ridge with labels gives the same from the people's products as from the voxels
    signal, y = rng.standard_normal((200, 5)), rng.standard_normal((200, 3))
    voxels = signal @ rng.standard_normal((5, 900)) + rng.standard_normal((200, 900))
    y[:, 0] += signal.sum(1)
    reader = SimpleNamespace(rows=np.arange(200), n_train=120, y=y)
    r2, boot = L.with_labels(voxels @ voxels.T, reader)
    p = np.empty_like(y)
    for out in FOLDS(200):
        fit = np.setdiff1d(np.arange(200), out)
        p[out] = D.predict(voxels[fit], voxels[out], y[fit])
    assert np.allclose(r2, A.r2(y[120:], p[120:]), atol=1e-6) and r2[0] > 0.6 and abs(r2[1:]).max() < 0.1 and boot.shape == (1000, 3), r2
    # what FreeSurfer's measures explain: a region whose numbers are the measures, and one whose numbers are noise
    fake = rng.standard_normal((2, 200, 2 * L.REGIONS))
    fake[:, :, :2] = y[:, :2] + 0.05 * rng.standard_normal((2, 200, 2))
    with mock.patch.object(P, "export_of", lambda files: (dict(zip(P.SPLITS, np.split(fake, [120, 150], axis=1))), None, {})):
        explained = L.in_measures(None, SimpleNamespace(rows=np.arange(200), n_train=120, y=y, names=["a", "b", "c"]))
    assert explained[0] > 0.95 and np.abs(explained[1:]).max() < 0.15, explained
    # the rule's words
    d = lambda point, lo=None: {"point": point, "lo": point - 0.01 if lo is None else lo, "hi": point + 0.01}
    for want, own, all_ in (("GO", d(.02), d(0)), ("GO", d(.05), d(-.019)), ("NOT DECIDED", d(.05), d(-.02)), ("NOT DECIDED", d(.05, -.001), d(0)), ("NOT DECIDED", d(.0199), d(0)),
                            ("NOT DECIDED", d(.01), d(0)), ("DROP", d(.0099), d(0)), ("DROP", d(-.1), d(.1))):
        assert L.verdict(own, all_) == want, (want, own, all_)
    # the gates
    m = {t: {x: {"point": Q.GATE.get(x, {}).get(t, 0.2)} for x in L.NAMES} for t in P.TABLES}
    sc = {"tables": {t: {"readable": list(range(Q.READABLE[t])), "sides": {"all": {"M": m[t]}}} for t in P.TABLES}}
    assert L.gates(sc) == []
    for change, letter in (((P.RS, "own", 0.003), "R"), ((P.ER, "whole", -0.003), "R"), (("CX", "own", 0.0101), "X"), (("O", "own", -0.021), "S")):
        x, t, by = change
        m[t][x]["point"] += by
        wrong = L.gates(sc)
        assert len(wrong) == 1 and wrong[0][0] == letter, wrong
        m[t][x]["point"] -= by
    sc["tables"]["own"]["readable"].pop()
    assert L.gates(sc)[0][0] == "R"
    print("UNITS PASS")


def stage326(masks, test, train):
    """build() itself on stage 326's scans of regions g01 and g09, put together from depth342's extracts, against depth342's own route."""
    where = [np.load(masks)[r] for r in ("g01", "g09")]
    t_, l_ = np.load(test), np.load(train)
    counts = {"train": len(l_["train_g01_flair"]), "val": 600, "test": len(t_["g01_flair"]) - 600}
    ids = {s: np.array([f"made_up_{s}_{i:04d}" for i in range(k)]) for s, k in counts.items()}
    geo = np.full((64, 64, 64), -1, np.int16)
    for i, mask in enumerate(where):
        geo[mask] = i
    assert not (where[0] & where[1]).any()
    with tempfile.TemporaryDirectory() as tmp, mock.patch.object(L, "REGIONS", 2), mock.patch.object(L, "LISTS", {k: L.LISTS[k] for k in ("O", "N")}):
        adni = Path(tmp)
        bank = adni / "bank_n4_96"
        bank.mkdir()
        for s in P.SPLITS:
            np.save(bank / f"{s}_ids.npy", ids[s])
        for view, key in (("t1", "t1_04"), ("flair", "flair")):
            for source, name, splits in ((l_, "train_{}", ("train",)), (t_, "{}", ("val", "test"))):
                blocks = source[name.format(f"blocks_{key}")].astype(np.float32)
                full, known = np.zeros((len(blocks), 64**3), np.float32), np.zeros(64**3, bool)
                for i, r in enumerate(("g01", "g09")):
                    full[:, where[i].ravel()] = source[name.format(f"{r}_{key}")]
                    known |= where[i].ravel()
                share = L.in_blocks(known.reshape(1, 64, 64, 64).astype(np.float32))[0]
                fill = (blocks - L.in_blocks(full.reshape(-1, 64, 64, 64))) / np.maximum(1 - share, 1 / 64) * (share < 1)  # so that each block keeps its mean
                rest = np.repeat(np.repeat(np.repeat(fill.reshape(-1, 16, 16, 16), 4, 1), 4, 2), 4, 3).reshape(len(blocks), -1)
                full[:, ~known] = rest[:, ~known]
                at = 0
                for s in splits:
                    np.save(bank / f"{s}_{view}.npy", full[at : at + counts[s]].reshape(-1, 64, 64, 64))
                    at += counts[s]
        rng, sizes = np.random.default_rng(0), np.cumsum(list(counts.values()))[:-1]
        some = dict(zip(P.SPLITS, np.split(rng.standard_normal((2, sum(counts.values()), 64)).astype(np.float32), sizes, axis=1)))
        for path in [adni / P.R_STOP.format(s=42, k=8)] + [adni / "stage305" / "joined" / f"{P.ER}_s{s}.npz" for s in P.SEEDS]:
            path.parent.mkdir(parents=True, exist_ok=True)
            P.save(path.parent, path.stem, some, ids, {})
        np.savez(adni / "map.npz", GEO16=geo)
        with mock.patch.object(Q, "MAP_SHA", hashlib.sha256(geo.tobytes()).hexdigest()[:12]):
            L.build(adni, adni / "map.npz")
        mine = {}
        for name in ("O", "N"):
            code = P.export_of(adni / "stage358" / "codes" / f"{name}.npz")[0]
            mine[name] = np.concatenate([code["val"], code["test"]], axis=1)
    y, spot = t_["y"], [str(s) for s in t_["names"]].index("spot")
    for i, r in enumerate(("g01", "g09")):
        away = t_[f"block_{r}"] == 0
        for name in ("O", "N"):
            x = [(l_[f"train_{r}_{v}"].astype(np.float32), t_[f"{r}_{v}"].astype(np.float32)) for v in D.VIEWS]
            if name == "N":
                w = [D.components(l_[f"train_blocks_{v}"][:, away].astype(np.float32), t_[f"blocks_{v}"][:, away].astype(np.float32), 100) for v in D.VIEWS]
                x = [D.leftover(*a, *(q.astype(np.float64) for q in b)) for a, b in zip(x, w)]
            theirs = D.shared(*zip(*x))
            ours = [mine[name][v][:, 64 * i : 64 * i + 64] for v in range(2)]
            z = lambda a: np.linalg.qr(a - a.mean(0))[0]
            same = {k: [np.linalg.svd(z(ours[v][:, :k]).T @ z(theirs[v][:, :k]))[1] for v in range(2)] for k in (16, 32, 64)}
            read = [[D.read([q[:, :k] for q in f], y)[spot] for k in (16, 32, 64)] for f in (ours, theirs)]
            print(f"{r} {name}: the spot from the first 16, 32, 64: build " + " ".join(f"{q:+.2f}" for q in read[0]) + ", depth342 " + " ".join(f"{q:+.2f}" for q in read[1])
                  + "; shared directions (mean, lowest) " + ", ".join(f"{k}: {np.mean(q):.3f} {np.min(q):.3f}" for k, q in same.items()), flush=True)
            assert min(np.mean(q) for q in same.values()) > 0.97
    print("STAGE 326 PASSES")


def full(map_path):
    """The build alone with the study's map and 96^3 scans, 400 people."""
    count = {"train": 300, "val": 60, "test": 40}
    ids, rng = {s: np.array([f"made_up_{s}_{i:04d}" for i in range(k)]) for s, k in count.items()}, np.random.default_rng(1)
    geo = np.load(map_path)["GEO16"]
    with tempfile.TemporaryDirectory() as tmp:
        adni, t = Path(tmp), time.time()
        (adni / "bank_n4_96").mkdir()
        f = rng.standard_normal((400, 20)).astype(np.float32)
        inside, at = geo.ravel() >= 0, np.cumsum(list(count.values()))[:-1]
        for s in P.SPLITS:
            np.save(adni / "bank_n4_96" / f"{s}_ids.npy", ids[s])
        for view in ("t1", "flair"):
            maps = rng.standard_normal((20, int(inside.sum()))).astype(np.float32)
            for s, part in zip(P.SPLITS, np.split(f, at)):
                x = np.zeros((len(part), geo.size), np.float16)
                x[:, inside] = part @ maps * 0.2 + rng.standard_normal((len(part), maps.shape[1]), dtype=np.float32)
                np.save(adni / "bank_n4_96" / f"{s}_{view}.npy", x.reshape(-1, *geo.shape))
        some = dict(zip(P.SPLITS, np.split(rng.standard_normal((2, 400, 512)).astype(np.float32), at, axis=1)))
        for path in [adni / P.R_STOP.format(s=42, k=8)] + [adni / "stage305" / "joined" / f"{P.ER}_s{s}.npz" for s in P.SEEDS]:
            path.parent.mkdir(parents=True, exist_ok=True)
            P.save(path.parent, path.stem, some, ids, {})
        print(f"scans made, {time.time() - t:.0f} s", flush=True)
        L.build(adni, map_path)
        code = P.export_of(adni / "stage358" / "codes" / "N.npz")[0]
        assert code["train"].shape == (2, 300, 1024) and all(np.isfinite(x).all() for x in code.values())
    print("FULL SIZE PASSES")


def same(a, b):
    """Two reports' numbers, to 1e-6: the job may use other thread counts than the in-process run."""
    a, b = (json.loads(Path(f).read_text()) for f in (a, b))
    count = 0

    def walk(x, y, where):
        nonlocal count
        if isinstance(x, dict):
            assert x.keys() == y.keys(), where
            for k in x:
                walk(x[k], y[k], f"{where}/{k}")
        elif x and isinstance(x, list) and isinstance(x[0], str):
            assert x == y, where
        else:
            x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
            assert x.shape == y.shape and np.allclose(x, y, rtol=0, atol=TOLERANCE), (where, np.abs(x - y).max())
            count += x.size

    walk({k: v for k, v in a.items() if k != "late"}, {k: v for k, v in b.items() if k != "late"}, "")
    print("SAME:", count, "numbers")


TOLERANCE = 1e-6


def main():
    what, rest = sys.argv[1], sys.argv[2:]
    if what == "world":
        Path(rest[0]).mkdir(parents=True)
        path, sha = compact_map(rest[0])
        world(Path(rest[0]) / "adni", "wins", path)
        print(sha)
    elif what == "driver":
        sys.argv = rest
        with tables():
            runpy.run_path(rest[0], run_name="__main__")
    elif what in STRENGTH:
        whole(what, *rest)
    else:
        {"units": units, "stage326": stage326, "full": full, "same": same}[what](*rest)


if __name__ == "__main__":
    main()
