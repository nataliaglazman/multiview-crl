"""Stage 320's scorer on made-up people (no real person). Each part is a process of its own.

    python test_graph320.py rule            the fast rule equals a plain one built on stage 263's test
    python test_graph320.py package         the links among regions equal causal-learn's own PC
    python test_graph320.py verdicts        every word of the rules, on made-up shares
    python test_graph320.py world FOLDER [CASE]   writes a made-up cluster folder (adni/ and the answer key); CASE clear or leaky
"""
import csv
import itertools
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
from scipy.stats import chi2

HERE = Path(__file__).resolve().parent
CAUSAL, D = HERE.parent, HERE.parents[1]
OLD = [f"stage{s}" for s in (263, 237, 232, 226, 225, 221, 179, 156, 90)]
sys.path[:0] = [str(HERE), *(str(CAUSAL / s) for s in OLD), str(D), str(D.parent / "regional_pilot_20261028" / "shim"), str(D.parents[1])]
import graph320 as G  # noqa: E402
import score263 as S263  # noqa: E402


def people(rng, n, regions, k, pull=1.0):
    """Regions that overlap (two shared factors and one shared with the next region), three adjusted columns, and outcomes."""
    z, shared, own = rng.standard_normal((n, 3)), rng.standard_normal((n, 2)), rng.standard_normal((n, regions, k))
    x = np.hstack([own[:, r] + 0.7 * own[:, (r + 1) % regions] + pull * shared @ rng.standard_normal((2, k)) + 0.3 * z @ rng.standard_normal((3, k)) for r in range(regions)])
    y = np.column_stack([x @ (rng.standard_normal(regions * k) * np.repeat(rng.random(regions) < 0.3, k)) + z @ rng.standard_normal(3)
                         + shared @ rng.standard_normal(2) + s * np.sqrt(k) * rng.standard_normal(n) for s in (1, 3, 6, 12)] + [rng.standard_normal(n)])
    return x, y, z


def plain_direct(x, y, z, k):
    """The rule as written in the notes, one test at a time, with stage 263's test."""
    regions, block = x.shape[1] // k, lambda r: x[:, r * k : (r + 1) * k]
    now = list(range(regions))
    for d in range(G.DEPTH + 1):
        now = [r for r in now if not any(S263.linear_p(block(r), y[:, None], np.column_stack([z, *(block(q) for q in s)])) > G.ALPHA
                                         for s in itertools.combinations([q for q in now if q != r], d))]
    return now


def plain_skeleton(x, z, k):
    regions, block = x.shape[1] // k, lambda r: x[:, r * k : (r + 1) * k]
    links = ~np.eye(regions, dtype=bool)
    for d in range(G.DEPTH + 1):
        then = links.copy()
        for a, b in itertools.combinations(range(regions), 2):
            if then[a, b]:
                sets = {s for c, e in ((a, b), (b, a)) for s in itertools.combinations([q for q in np.flatnonzero(then[c]) if q != e], d)}
                if any(S263.linear_p(block(a), block(b), np.column_stack([z, *(block(q) for q in s)])) > G.ALPHA for s in sets):
                    links[a, b] = links[b, a] = False
    return links


def rule():
    kept = lost = drawn = 0
    for seed in range(12):
        rng = np.random.default_rng(seed)
        n, regions, k = int(rng.integers(150, 400)), int(rng.integers(5, 8)), int(rng.integers(1, 4))
        x, y, z = people(rng, n, regions, k)
        rows = np.sort(rng.choice(n, round(0.8 * n), replace=False))
        (first, last, strongest, links), = G.one(x, y, z, [rows], k, True)
        for j in range(y.shape[1]):
            want = plain_direct(x[rows], y[rows, j], z[rows], k)
            assert np.flatnonzero(last[j]).tolist() == want, (seed, j, np.flatnonzero(last[j]), want)
            alone = [S263.linear_p(x[rows][:, r * k : (r + 1) * k], y[rows, j][:, None], z[rows]) for r in range(regions)]
            assert (np.array(alone) < G.ALPHA).tolist() == first[j].tolist() and int(np.argmin(alone)) == strongest[j] or min(alone) == 0
            kept, lost = kept + len(want), lost + int(first[j].sum()) - len(want)
        want = plain_skeleton(x[rows], z[rows], k)
        assert np.array_equal(links, want), seed
        drawn += int(want.sum()) // 2
        repeated = np.column_stack([z, z[:, :1] * 2, np.ones(n), rng.integers(0, 2, n)])  # columns that repeat others add no rank
        same = np.column_stack([z, repeated[:, -1]])
        assert np.array_equal(G.one(x, y, repeated, [rows], k, False)[0][1], G.one(x, y, same, [rows], k, False)[0][1])
        (each, every), = G.one(x, y, z, [None], k, False)
        from sklearn.linear_model import LinearRegression
        rss = lambda c: ((y - LinearRegression().fit(c, y).predict(c)) ** 2).sum(0) / (n - 1 - c.shape[1])  # noqa: E731
        want = np.array([1 - rss(np.column_stack([z, x[:, r * k : (r + 1) * k]])) / rss(z) for r in range(regions)]).T
        assert np.allclose(each, want) and np.allclose(every, 1 - rss(np.column_stack([z, x])) / rss(z))
    assert kept > 20 and lost > 20 and drawn > 20, (kept, lost, drawn)
    print(f"rule: 60 outcomes and 12 region graphs equal the plain version ({kept} links kept, {lost} explained away, {drawn} among regions)")


def package():
    """Five regions, nothing adjusted for: no test needs more than three others, so causal-learn's PC gives the same links."""
    total = 0
    for seed in range(8):
        rng = np.random.default_rng(100 + seed)
        k = int(rng.integers(1, 4))
        x, _, _ = people(rng, 300, 5, k, pull=0.4)
        bx, _ = G.residual(x, np.zeros((300, 0)))
        _, logdet = G.explained(bx, bx[:, :1], k, G.DEPTH + 2)
        mine = G.skeleton(logdet, 300, 0, k, 5)
        names = [f"region{r}" for r in range(5)]
        groups = [np.arange(r * k, r * k + k) for r in range(5)]
        theirs, _, _ = S263.run_block_pc(x, groups, names)
        want = {frozenset((names[a], names[b])) for a, b in zip(*np.nonzero(np.triu(mine)))}
        assert want == theirs, (seed, want ^ theirs)
        total += len(want)
    assert 10 < total < 80, total
    print(f"package: causal-learn's PC gives the same links on 8 sets of made-up people ({total} links of 80)")


def verdicts():
    rng, m = np.random.default_rng(0), 60
    right = np.zeros((m, 16), int)
    right[np.arange(m), np.arange(m) % 16] = 1
    wrong = 1 - right - np.roll(right, 1, 1)

    def report(hit, door, miss, h=(0.6, 0.4, 0.55), cognition=(9, 10), shuffled=0, seeds=3):
        """hit, door and miss: how many of the measures have a link of each kind."""
        share = np.zeros((seeds, m + 1, 16))
        for kind, count in ((right, hit), (np.roll(right, 1, 1), door), (np.roll(right, 5, 1), miss)):
            share[:2, :count] += 0.8 * kind[:count]
        share[1:, m, list(cognition)] = 0.7
        share[0, m, 3] = 1.0  # one seed only: not a link
        noise = np.zeros((seeds, G.SHUFFLES, 16))
        noise[:, :shuffled, 4] = 0.9
        plant = np.zeros((seeds, 3, 16, 3, 16))
        plant[:, 2, np.arange(16), :, np.arange(16)] = 0.9
        plant[:, 1, :8, 0, 2] = 0.9
        base = {"seeds": list(range(seeds)), "share": share.tolist(), "share_alone": np.ones_like(share).tolist(), "strongest": (np.ones_like(share) / 16).tolist(),
                "skeleton": np.ones((seeds, 16, 16)).tolist(), "right_kept": [0.8] * 100, "door_kept": [0.1] * 100, "wrong_kept": [0.1] * 100,
                "explains": np.full((seeds, m + 1, 16), 0.1).tolist(), "together": np.full((seeds, m + 1), 0.2).tolist()}
        wiggle = 0.01 * rng.standard_normal((4, 100))
        variants = {a: {**base, "H": (v + w).tolist()} for a, v, w in zip("RUP", h, wiggle)}
        variants["P"] = {**variants["P"], **{key: np.array(variants["P"][key])[:1].tolist() for key in ("share", "share_alone", "strongest", "skeleton", "explains", "together")}, "seeds": [0]}
        variants["R"].update(share_shuffled=noise.tolist(), share_planted=plant.reshape(seeds, -1, 16).tolist())
        return {"people": {"used": 700, "trained on": 500, "clinical": 730, "readable measures": [192, 192]}, "test": 1e-12, "measures": ["LeftA vol", "LeftA", "LeftA thick"] * (m // 3), "structures": ["a"] * m, "right": right.tolist(),
                "wrong": wrong.tolist(), "variants": variants}

    v = G.verdicts(report(40, 5, 5))
    assert v["G"] == "trusted" and v["C"] == "linked directly to: g09, g10" and v["N"] == 0, v
    assert v["links"]["R"] == {"right": 40, "door": 5, "wrong": 5, "found": 40, "missed": 20, "of": 60}, v["links"]["R"]
    assert v["links"]["P"]["right"] == 40 and v["cognition"]["P"] == [3]  # one code: its own shares count
    assert [p["found"] * 48 for p in v["planted"]] == [0, 1, 48] and [p["wrong"] * 48 for p in v["planted"]] == [0, 7, 0], v["planted"]  # g02 is right for its own
    assert v["T"]["U"]["word"] == "helps" and v["T"]["P"]["word"] in ("helps", "unclear")
    assert G.verdicts(report(40, 5, 12))["G"] == "mixed" and "with caution" in G.verdicts(report(40, 5, 12))["C"]
    assert G.verdicts(report(40, 5, 25))["G"] == "not trusted" and "only described" in G.verdicts(report(40, 5, 25))["C"]
    assert G.verdicts(report(20, 30, 0))["G"] == "not trusted" and G.verdicts(report(10, 5, 4))["G"] == "too few links"
    assert G.verdicts(report(40, 5, 5, cognition=()))["C"] == "no region keeps a direct link"
    assert "not read" in G.verdicts(report(40, 5, 5, shuffled=6))["C"] and G.verdicts(report(40, 5, 5, shuffled=5))["C"].startswith("linked")
    assert G.helps([0.5] * 100, [0.5] * 100)["word"] == "no help"
    wide = 0.5 + 0.05 * rng.standard_normal(100)
    assert G.helps(wide + 0.06, [0.5] * 100)["word"] == "unclear" and G.helps(wide, [0.5] * 100)["word"] == "unclear"
    with tempfile.TemporaryDirectory() as t:
        (Path(t) / "s.json").write_text(json.dumps(report(40, 5, 5)))
        G.rules(Path(t) / "s.json", HERE / "homes.json", Path(t) / "r.txt")
        assert "g09 (left, bottom), g10 (right, bottom)" in (Path(t) / "r.txt").read_text()
    print("verdicts: every word appears where it should")


SIZES = {"train": 1121, "val": 275, "test": 156}


def world(folder, case="clear"):
    """1,552 made-up people in the cluster's file formats. Each region has six factors of its own; a structure's measures follow the own
    factors of the regions that hold it, and all follow head size, ageing and ventricles. Cognition follows g09 and g10. In the clear
    case a region's code holds its own factors; in the leaky one it holds those of the region five further on."""
    import adni_anchors as A
    import region_adni as R
    import score179 as SX
    import score225 as S225

    adni, rng = Path(folder) / "adni", np.random.default_rng(320)
    n, cuts = sum(SIZES.values()), np.cumsum(list(SIZES.values()))[:-1]
    who = np.array([f"{100 + i % 40}_S_{4000 + i}" for i in range(n)])
    ids = dict(zip(SIZES, np.split(who, cuts)))
    bank = adni / "bank_n4_96"
    bank.mkdir(parents=True)
    for s in SIZES:
        np.save(bank / f"{s}_ids.npy", ids[s])

    age, male = rng.standard_normal(n), rng.integers(0, 2, n).astype(float)
    shared = np.column_stack([0.6 * male + 0.8 * rng.standard_normal(n), 0.5 * age + 0.87 * rng.standard_normal(n), 0.4 * age + 0.9 * rng.standard_normal(n)])
    own = rng.standard_normal((n, 16, 6))

    # the codes, written as the real ones are
    def code(strength, width, views=2):
        out = []
        for _ in range(views):
            regions = []
            for r in range(16):
                mine = own[:, (r + 5) % 16 if case == "leaky" else r]
                f = np.hstack([1.3 * shared, strength * mine])
                regions.append(np.tanh(0.7 * f @ rng.standard_normal((9, width)) / 3) * 3 + 0.35 * rng.standard_normal((n, width)))
            out.append(np.hstack(regions))
        return {s: x.astype(np.float32) for s, x in zip(SIZES, np.split(np.stack(out), cuts, axis=1))}

    def save(path, codes, units):
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **{f"code_{s}": codes[s] for s in SIZES}, **{f"ids_{s}": ids[s] for s in SIZES}, meta=json.dumps({"units": units}))

    for arm, (path, seeds) in G.CODES.items():
        for s in seeds:
            save(adni / path.format(s), code({"R": 1.0, "U": 0.25, "P": 0.5}[arm], 16 if arm == "P" else 32), 0)

    # the tables: FreeSurfer, the scans' table and the bank's list
    words = json.loads((CAUSAL / "stage138" / "measure_names.json").read_text())
    before = json.loads((CAUSAL / "stage317" / "score.json").read_text())
    names, homes = before["names"], json.loads((HERE / "homes.json").read_text())["structures"]
    icv = 1.45e6 * np.exp(0.09 * shared[:, 0])
    signal = np.zeros((n, len(names)))
    for j, code_ in enumerate(names):
        kind = np.random.default_rng([7, sum(words[code_].encode())])
        held = homes.get(words[code_].split(" ")[0])
        weights = np.array(held["share"]) if held else np.full(16, 1 / 16)
        signal[:, j] = sum(w * own[:, r] @ kind.standard_normal(6) / 2.4 for r, w in enumerate(weights)) * 1.3 - 0.4 * shared[:, 1] + 0.7 * rng.standard_normal(n)
    unmeasured, failed, late = rng.random(n) < 0.12, rng.random(n) < 0.05, rng.random(n) < 0.14
    qc = ("OVERALLQC", "TEMPQC", "FRONTQC", "PARQC", "INSULAQC", "OCCQC", "HIPPOQC", "VENTQC", "BGQC", "CWMQC")
    (adni / "stage138").mkdir()
    with open(adni / "stage138" / "freesurfer.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["PTID", "IMAGEUID", "RUNDATE", "FSVER", *qc, "ST10CV", *names])
        for i in range(n):
            values = [2.5 + 0.12 * x if c.endswith("TA") else np.exp(8 + 0.15 * x) * (icv[i] / 1.45e6) for c, x in zip(names, signal[i])]
            out.writerow([who[i], 500000 + i, "2024-05-01", "7.1.1", *("Fail" if failed[i] and q == "TEMPQC" else "Pass" for q in qc), icv[i], *values])
    kinds = [("MPRAGE", "Sagittal_3D_FLAIR"), ("Accelerated_MPRAGE", "Axial_FLAIR"), ("IR-FSPGR", "3D_FLAIR_msv22")]
    scans = [[f"{s}_{d}_20190102030405_{4 + j}_RAS.nii.gz" for j, d in enumerate(kinds[i % 3])] for i, s in enumerate(who)]
    (adni / "stage105").mkdir()
    with open(adni / "stage105" / "anchors.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["subject", "t1_file", "flair_file", "pair_gap_days", "fs_imageuid", "phase", "field_strength", *A.ANCHORS])
        for i, s in enumerate(who):
            out.writerow([s, *scans[i], 90 if late[i] else 0, "" if unmeasured[i] else 500000 + i, ("ADNI2", "ADNI3", "ADNI4")[i % 3], 3.0 if i % 5 else 1.5, icv[i], *rng.standard_normal(6)])
    with open(bank / "manifest.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["subject", "t1_file", "flair_file", "excluded", "group"])
        out.writerows([s, *(x.replace(".nii.gz", "_brain_stripped.nii.gz") for x in scans[i]), 0, ("CN", "MCI", "AD")[i % 3]] for i, s in enumerate(who))

    # stage 156's own files, made by its own code from small codes of its own
    small = Path(folder) / "small"
    for path in (*(small / f"{R.EXPORT.format(s)}.npz" for s in G.SEEDS), small / "ae.npz"):
        save(path, {s: np.zeros((2, SIZES[s], 2)) for s in SIZES}, 2)
    a = SimpleNamespace(bank=str(bank), anchors=str(adni / "stage105" / "anchors.csv"), manifest=str(bank / "manifest.csv"), freesurfer=str(adni / "stage138" / "freesurfer.csv"),
                        exports156=str(small), ae96=str(small / "ae.npz"), ae96_untrained=str(small / "ae.npz"), floors=str(small / "none"), stage150=str(small / "none"))
    image = {**{s: np.zeros((2, SIZES[s], 1)) for s in SIZES}, **{f"ids_{s}": ids[s] for s in SIZES}}
    with mock.patch.object(A, "image_scores", lambda _: image):
        subjects, table, protocol = SX.subjects_156(a)
    at = {s: i for i, s in enumerate(who)}
    of = np.array([at[s] for s in subjects])
    m, lab = len(of), list(R.STEP_C_LABELS)
    labels = np.full((m, len(lab)), np.nan)
    ill = 0.4 * age + (own[:, 9] @ rng.standard_normal(6) + own[:, 10] @ rng.standard_normal(6)) / 5 + 0.3 * shared[:, 1] + 0.7 * rng.standard_normal(n)
    unknown, untested = rng.random(m) < 0.17, rng.random(m) < 0.13
    for c in S225.TIER2:
        labels[:, lab.index(c)] = np.where(untested, np.nan, (1 if c in ("adas13", "cdrsb", "faq", "trails_b") else -1) * ill[of] + 0.7 * rng.standard_normal(m))
    labels[:, lab.index("apoe4")] = np.where(unknown, np.nan, rng.integers(0, 3, m))
    labels[:, lab.index("nfl")] = np.where(rng.random(m) < 0.6, np.nan, rng.standard_normal(m))
    base = np.column_stack([np.where(unknown, np.nan, 73 + 7 * age[of]), np.where(unknown, np.nan, male[of])])
    work = adni / "stage156" / "work"
    work.mkdir(parents=True)
    np.savez(work / "inputs.npz", z=table, acq=protocol, labels=labels, base=base)
    kept, complete, _, _ = S225.clinical_table(labels, lab, base)
    for stage, what in (("stage225", {"clinical": {"kept": list(kept), "subjects": int(complete.sum())}}),
                        ("stage317", {"names": names, "tables": {"whole": {"readable": before["tables"]["whole"]["readable"]}}})):
        (adni / stage).mkdir(exist_ok=True)
        (adni / stage / "score.json").write_text(json.dumps(what))
    print(f"WORLD {case}: {n} people, {m} as stage 156 keeps them, {int(complete.sum())} with the clinical variables")


if __name__ == "__main__":
    {"rule": rule, "package": package, "verdicts": verdicts, "world": world}[sys.argv[1]](*sys.argv[2:])
