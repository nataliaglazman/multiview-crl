"""Stage 325's scorer on made-up people (no real person). Each part is a process of its own.

    python test_graph325.py parts                    every step equals a plain version of it
    python test_graph325.py words                    every word of the rules, on made-up reports
    python test_graph325.py world BASE FOLDER        from stage 322's made-up cluster folder (test_graph322.py world), one folder a case
    python test_graph325.py run FOLDER CASE OUT.json JOBS     the scorer on a case, what must come out, and a recount written separately
"""
import csv
import json
import os
import sys
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.integrate import quad
from scipy.stats import beta, f as fisher

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stage322"), str(HERE.parent / "stage320")]
import test_graph320 as T  # noqa: E402  (puts the earlier stages on the path)

import graph325 as M  # noqa: E402

HOMES, WORDS = HERE.parent / "stage320" / "homes.json", HERE.parent / "stage138" / "measure_names.json"
CASES = {"own": {"tau": "direct", "ptau217": "direct", "nfl": "direct", "gfap": "direct", "amyloid": "no link even alone", "ab42_40": "no link even alone"},
         "explained": {"tau": "perhaps direct", "ptau217": "explained", "nfl": "direct", "gfap": "direct", "amyloid": "no link even alone", "ab42_40": "no link even alone"}}
# (in the second case p-tau217 follows tau PET closely, and 259 people cannot settle tau PET's own link)
PEOPLE = {"own": {"tau": {9, 10}, "ptau217": {6}, "nfl": {2}}, "explained": {"tau": {9, 10}, "nfl": {2}}}


def imhof(a):
    """P(sum a_i z_i^2 > 0) by numerical integration."""
    def g(u):
        return np.sin(0.5 * np.arctan(a * u).sum()) / (u * np.exp(0.25 * np.log1p((a * u) ** 2).sum()))
    return 0.5 + sum(quad(g, lo, hi, limit=400)[0] for lo, hi in ((1e-12, 1), (1, 10), (10, 100), (100, 5000))) / np.pi


def maker(*columns):
    c = np.column_stack([np.ones(len(columns[0])), *columns])
    return np.eye(len(c)) - c @ np.linalg.pinv(c)


def parts():
    rng = np.random.default_rng(3250)
    # the tail of a ratio of squares: exact where all weights are 1, by integration otherwise
    for k, free in ((1, 60), (10, 400), (3, 25)):
        q = beta.isf([0.5, 0.1, 0.01, 1e-4, 1e-8], k / 2, (free - k) / 2)
        assert np.allclose(M.tail(np.ones(k), q, free) / beta.sf(q, k / 2, (free - k) / 2), 1, atol=0.12), M.tail(np.ones(k), q, free)  # worst for one weight; codes have 160
    kappa = np.sort(rng.random(30) ** 2)
    for q in (0.05, 0.12, 0.16, 0.2):
        assert np.isclose(M.tail(kappa, np.array([q]), 90)[0], imhof(np.r_[kappa - q, np.full(60, -q)]), rtol=0.02, atol=1e-6)

    # one brain test, with every matrix written out; the strength, by refitting without each person
    n = 90
    base, v = rng.standard_normal((n, 2)), rng.standard_normal((n, 9))
    v[:, 0] = rng.binomial(2, 0.3, n)
    v[:, 4] += 0.6 * v[:, 1] + 0.3 * base[:, 0]
    x = rng.standard_normal((n, 60)) + 0.5 * v[:, [4]] * rng.standard_normal(60) + 0.4 * v[:, [1]]
    nodes, cog = v[:, :7], v[:, 7]
    p, r, _ = M.code_tests(np.column_stack([nodes, cog]), x, base)
    pc, _, _ = M.code_tests(np.column_stack([nodes, cog]), x, base, curved=True)
    first = maker(base) @ x
    d = np.linalg.eigvalsh(first.T @ first)
    lam = M.penalty(first, M.WHOLE)
    assert np.isclose((d / (d + lam)).sum(), M.WHOLE, atol=1e-6)
    for a, on in ((4, ()), (4, (1,)), (3, (0, 1, 2, 4, 5, 6)), (7, (3, 4)), (0, (6,))):
        s, y = sum(1 << j for j in on), np.column_stack([nodes, cog])[:, a]
        for curved, got in ((False, p), (True, pc)):
            m = maker(base, nodes[:, on], *([nodes[:, on] ** 2] if curved else []))
            left = m @ x
            k = left @ np.linalg.inv(left.T @ left + lam * np.eye(60)) @ left.T
            q, free = (y @ k @ y) / (y @ m @ y), int(round(np.trace(m)))
            w = np.linalg.eigvalsh(k)[::-1][:free]
            assert np.isclose(got[a, s], imhof(w - q), rtol=0.03, atol=1e-6), (a, on, curved, got[a, s], imhof(w - q))
        c = np.column_stack([np.ones(n), base, nodes[:, on]])
        whole, some = np.block([[c.T @ c, c.T @ x], [x.T @ c, x.T @ x + lam * np.eye(60)]]), c.T @ c
        both, guess, alone = np.column_stack([c, x]), np.empty(n), np.empty(n)
        for i in range(n):
            keep = np.arange(n) != i
            w1 = np.linalg.solve(whole - np.outer(both[i], both[i]), both[keep].T @ y[keep])
            w0 = np.linalg.solve(some - np.outer(c[i], c[i]), c[keep].T @ y[keep])
            alone[i], guess[i] = y[i] - c[i] @ w0, both[i] @ w1 - c[i] @ w0
        assert np.isclose(r[a, s], np.corrcoef(guess, alone)[0, 1], atol=1e-8)
        assert all(np.isnan(p[j, s]) for j in on)

    # one region's test is the F test of a plain regression; a region without columns gives nothing
    blocks = [x[:, :5], x[:, 5:15], x[:, :0]]
    for curved in (False, True):
        got = M.place_tests(np.column_stack([nodes, cog]), blocks, base, curved)[0]
        for a, on in ((4, ()), (2, (0, 1, 3, 4, 5, 6)), (7, (2,))):
            y, m0 = np.column_stack([nodes, cog])[:, a], [base, nodes[:, on]] + ([nodes[:, on] ** 2] if curved else [])
            for g in (0, 1):
                k, m1, m2 = blocks[g].shape[1], maker(*m0), maker(*m0, blocks[g])
                free = int(round(np.trace(m2)))
                assert np.isclose(got[a, g, sum(1 << j for j in on)], fisher.sf((y @ m1 @ y - y @ m2 @ y) / k / (y @ m2 @ y / free), k, free), rtol=1e-6)
        assert np.isnan(got[:, 2]).all()

    # two single nodes: stage 263's test
    import score263 as S263
    two = M.pair_tests(nodes, x[:, :3], base)
    for a, b, on in ((0, 1, ()), (1, 4, (2,)), (3, 5, (0, 1, 2, 4, 6)), (2, 6, (1, 4))):
        for brain in (0, 1):
            given = np.column_stack([base, nodes[:, on]] + ([x[:, :3]] if brain else []))
            assert np.isclose(two[a, b][brain, sum(1 << j for j in on)], S263.linear_p(nodes[:, [a]], nodes[:, [b]], given), rtol=1e-6)
    assert np.isnan(two[0, 1][0, 1]) and np.isnan(two[0, 1][0, 2])

    # the graph: the largest p over every set, cognition with the people who have it, and never cognition in a set
    who = rng.random(n) < 0.8
    d = SimpleNamespace(nodes=nodes, base=base, cognition=np.where(who, cog, np.nan), tested=who)
    links, code, pairs = M.graph(d, x)
    assert len(pairs) == 28 and np.allclose(pairs[0, 1][0], two[0, 1][0], equal_nan=True)
    assert len(links) == 36 and np.isclose(links[4, 7][1], np.nanmax(p[4])) and links[4, 7][0] == p[4, 0] and links[4, 7][2] == np.nanargmax(p[4])
    pc = M.code_tests(np.column_stack([nodes[who], cog[who]]), x[who], base[who])[0][7]
    assert np.isclose(links[7, 8][1], pc.max()) and np.allclose(code[0][7], pc) and not np.isnan(pc).any() and links[7, 8][2] == pc.argmax()
    lead = M.components(x[who], M.WHOLE)
    worst = max((S263.linear_p(nodes[who][:, [3]], cog[who][:, None], np.column_stack([base[who], nodes[who][:, on]] + ([lead] if brain else []))), sum(1 << j for j in on) | brain << 7)
                for s in range(128) if not s >> 3 & 1 for on in [[j for j in range(7) if s >> j & 1]] for brain in (0, 1))
    assert np.isclose(links[3, 8][1], worst[0], rtol=1e-6) and links[3, 8][2] == worst[1]
    place = M.places(d, blocks)
    assert place.shape == (8, 3, 2) and (place[:, 2] == 1).all() and np.isclose(place[4, 1, 1], np.nanmax(M.place_tests(nodes, blocks, base)[0][4, 1]))
    graphs = [{(0, 1): [0.5, q, i]} for i, q in enumerate((0.3, 0.001, 0.02))]
    assert M.middle(graphs) == {(0, 1): [0.5, 0.02, 2]}
    assert M.middle(graphs[:1]) == {(0, 1): [0.5, 0.3, 0]}

    # squares: a marker tied to the brain only through the square of another is freed by curved relations
    t = rng.standard_normal(400)
    nodes2, brain = rng.standard_normal((400, 7)), rng.standard_normal((400, 60))
    nodes2[:, 4], nodes2[:, 3], brain[:, 0] = t, (t**2 - 1) + 0.5 * rng.standard_normal(400), 3 * (t**2 - 1) + rng.standard_normal(400)
    assert M.code_tests(nodes2, brain, np.empty((400, 0)))[0][3, 16] < 1e-6 < 0.01 < M.code_tests(nodes2, brain, np.empty((400, 0)), curved=True)[0][3, 16]

    # made-up markers: nothing of their own at share 0 (p values even over all others), the share asked for otherwise
    made = M.imitate(nodes, x, base, (0.0, 0.3), 400, 5)
    assert [m for m, _ in made] == list(M.MARKS) and made[2][1].shape == (n, 800)
    p0 = M.code_tests(nodes, x, base, made=made[:3], only=[])[2]
    for m in (1, 2, 3):
        rest = 127 ^ 1 << m
        even = p0[m - 1][:400, rest]
        assert abs((even < 0.1).mean() - 0.1) < 0.05 and abs(even.mean() - 0.5) < 0.05 and (p0[m - 1][400:, rest] < 0.1).mean() > 0.5
        assert np.isnan(p0[m - 1][:, 1 << m]).all()
        others = maker(base, np.delete(nodes, m, 1))
        size = np.linalg.norm(others @ nodes[:, m])
        assert np.allclose(np.linalg.norm(others @ made[m - 1][1], axis=0) / size, 1, atol=0.45) and np.allclose((np.eye(n) - others) @ (made[m - 1][1][:, 0] - nodes[:, m]), 0, atol=1e-8)
    want = {"LeftHippocampus": "LEFT_HIPPOCAMPUS_VOLUME", "RightThalamus": "RIGHT_THALAMUS_PROPER_VOLUME", "LeftInferiorLateralVentricle": "LEFT_INF_LAT_VENT_VOLUME", "RightCerebellumWM": "RIGHT_CEREBELLUM_WHITE_MATTER_VOLUME",
            "LeftAccumbensArea": "LEFT_ACCUMBENS_AREA_VOLUME", "RightVentralDC": "RIGHT_VENTRALDC_VOLUME", "LeftEntorhinal": "CTX_LH_ENTORHINAL_VOLUME", "RightRostralMiddleFrontal": "CTX_RH_ROSTRALMIDDLEFRONTAL_VOLUME", "Brainstem": None}
    assert {k: M.column(k) for k in want} == want
    print("parts: the tests, the search over sets, the strength, the graph and the made-up markers equal plain versions")


def made(change=None, planted0=(0.01, 0.05), sets=None):
    """A report with tau and NfL direct, p-tau217 explained by tau, GFAP lost only to several together, no link for the amyloid pair.
    change: {(variant, link): [p alone, largest p, set] or one a network}; sets: {(link, set): p} in the T1 networks."""
    links = {f"{a} {b}": [0.5, 0.6, 0] for a in range(9) for b in range(a + 1, 9)}
    links |= {"0 1": [1e-9, 1e-4, 0], "1 2": [1e-20, 1e-9, 0], "1 3": [1e-30, 1e-9, 0], "3 4": [1e-30, 1e-8, 0], "4 7": [1e-9, 1e-4, 8], "5 7": [1e-9, 1e-5, 8], "3 7": [1e-6, 0.3, 16], "6 7": [1e-4, 0.2, 48], "4 8": [1e-9, 1e-5, 0], "7 8": [1e-12, 1e-6, 16], "3 8": [1e-9, 0.4, 144]}
    p = [[None if a < 7 and s >> a & 1 else 1e-6 for s in range(128)] for a in range(8)]
    pairs = {k: [[1e-6] * 128, [1e-6] * 128] for k in links if " 7" not in k and "7 " not in k}
    for (link, s), value in ({("3 7", 16): 0.3, ("3 8", 16): 0.2, ("3 8", 128): 0.4} | (sets or {})).items():
        a, b = map(int, link.split())
        if 7 in (a, b):
            p[a][s] = value
        else:
            pairs[link][s >> 7][s & 127] = value
    place = [[[0.5, 0.6] for _ in range(16)] for _ in range(8)]
    place[4][9] = place[5][2] = place[7][4] = [1e-6, 1e-3]
    r = {"network": 0, "links": links, "place": place, "p": p, "strength": [[None if a < 7 and s >> a & 1 else 0.2 for s in range(128)] for a in range(8)], "pairs": pairs}
    out = {"people": {}, "variants": {k: [json.loads(json.dumps(r)) for _ in range(1 if k in ("plain components", "FreeSurfer") else 3)] for k in M.TOLD}, "subsets": np.full((9, 9), 0.9).tolist(),
           "planted": {"shares": list(M.PLANTED), "brain": [[[planted0[0], 0.5, 0.9, 1.0], [planted0[1], 0.6, 0.95, 1.0]]] * 6, "region": [[0.0, 0.2, 0.5, 0.8]] * 6}}
    for (variant, ends), value in (change or {}).items():
        for i, g in enumerate(out["variants"][variant]):
            g["links"][ends] = value[i] if isinstance(value[0], list) else value
    return out


def words():
    say = lambda *a, **k: M.rules(made(*a, **k), json.loads(HOMES.read_text())["place"])  # noqa: E731
    lines, w = say()
    assert w["markers"] == {"amyloid": "no link even alone", "ab42_40": "no link even alone", "ptau217": "explained", "tau": "direct", "nfl": "direct", "gfap": "cannot tell"}
    assert w["regions"] == {"tau": [9], "nfl": [2]} and w["known links"] == 4 and w["caution"]["tau"] == []
    assert w["cognition"] == {"APOE4": "no link even alone", "amyloid": "no link even alone", "ab42_40": "no link even alone", "ptau217": "explained", "tau": "direct", "nfl": "no link even alone", "gfap": "no link even alone", "brain": "direct"}
    text = "\n".join(lines)
    assert "plasma p-tau217: EXPLAINED BY tau PET. p alone 1.0e-06, largest 0.3 (given tau PET); the codes" in text and "plasma GFAP: CANNOT TELL, only several together take it away. p alone 1.0e-04, largest 0.2 (given tau PET + plasma NfL)" in text and "g09 (left, bottom)" in text
    assert "plasma p-tau217: EXPLAINED BY tau PET, the brain. p alone 1.0e-09, largest 0.4 (given tau PET + the brain)" in text and "plasma p-tau217 - cognition: gone given tau PET + the brain" in text and "in 3 of 3 T1 networks" in text and "5% 0.50/0.60 and 10% 0.90/0.95 and 15% 1.00/1.00" in text
    assert say(planted0=(0.04, 0.05))[1] == say(planted0=(0.01, 0.08))[1] == {"read": "no"} and say(planted0=(0.03, 0.07))[1]["markers"]["tau"] == "direct"
    # the middle network decides
    assert say({("T1", "4 7"): [[1e-9, 0.2, 8], [1e-9, 1e-4, 8], [1e-9, 1e-4, 8]]})[1]["markers"]["tau"] == "direct"
    # between .01 and .05: perhaps, with its regions; a link that is only that strong alone, too
    weak = say({("T1", "4 7"): [1e-9, 0.02, 8]})
    assert weak[1]["markers"]["tau"] == "perhaps direct" and weak[1]["regions"]["tau"] == [9] and "tau PET: PERHAPS DIRECT. p alone 1.0e-09, largest 2.0e-02; the codes" in "\n".join(weak[0]) and "tau PET - the brain: perhaps, 1.0e-09, 2.0e-02" in "\n".join(weak[0])
    assert say({("T1", "4 7"): [0.02, 0.03, 8]})[1]["markers"]["tau"] == "perhaps direct" and say({("T1", "4 7"): [0.05, 0.06, 8]})[1]["markers"]["tau"] == "no link even alone"
    # two that take each other's link away: neither is explained by the other; one that keeps its own is an explanation, and so is a second one
    lost = {("T1", "4 7"): [[1e-9, 0.2, 8], [1e-9, 0.06, 8], [1e-9, 1e-4, 8]]}
    both = say(lost, sets={("4 7", 8): 0.06})
    assert both[1]["markers"]["tau"] == both[1]["markers"]["ptau217"] == "cannot tell" and "tau PET: CANNOT TELL, plasma p-tau217 and it take each other's link away" in "\n".join(both[0]) and "tau" not in both[1]["regions"]
    assert say(lost)[1]["markers"]["tau"] == "cannot tell" and say(lost)[1]["markers"]["ptau217"] == "explained"  # no single one takes tau's link away
    assert say(lost, sets={("4 7", 8): 0.04})[1]["markers"]["tau"] == "cannot tell" and say(lost, sets={("4 7", 8): 0.04})[1]["markers"]["ptau217"] == "explained"  # weaker is not gone
    assert say(lost, sets={("4 7", 8): 0.06, ("4 7", 32): 0.3})[1]["markers"]["tau"] == "explained"  # by NfL, which keeps its own beside tau
    for k in M.CHECKS:
        assert say({(k, "4 7"): [1e-9, 0.06, 8]})[1]["caution"]["tau"] == [M.CHECKS[k]] and say({(k, "4 7"): [1e-9, 0.04, 8]})[1]["caution"]["tau"] == []
    assert say({("scanner", "3 7"): [1e-9, 0.9, 8]})[1]["caution"]["ptau217"] == []  # nothing to warn about without a direct link
    for other in ("FLAIR", "untrained", "plain components", "one year", "FreeSurfer"):
        assert say({(other, "4 7"): [0.9, 0.9, 0]})[1] == w  # told, never deciding
    assert say({("T1", "0 1"): [0.5, 0.5, 0]})[1]["known links"] == 3 and say({("T1", "0 1"): [0.5, 0.5, 0], ("T1", "0 2"): [1e-9, 1e-5, 0]})[1]["known links"] == 4
    gone = {("T1", "7 8"): [1e-9, 0.2, 16]}
    assert say(gone)[1]["cognition"]["brain"] == "cannot tell" and say(gone, sets={("7 8", 16): 0.2})[1]["cognition"]["brain"] == "explained" and say(gone, sets={("7 8", 16): 0.2, ("4 8", 128): 0.2})[1]["cognition"]["brain"] == "cannot tell"
    print("words: every word appears where it should")


def world(base, folder):
    base, folder = Path(base).resolve() / "adni", Path(folder)
    who = np.concatenate([np.load(base / "bank_n4_96" / f"{s}_ids.npy", allow_pickle=True) for s in T.SIZES]).astype(str)
    n = len(who)
    rng = np.random.default_rng(320)  # as T.world draws them
    rng.standard_normal(n), rng.integers(0, 2, n), [rng.standard_normal(n) for _ in range(3)]
    own = rng.standard_normal((n, 16, 6))
    pull = own[:, 2] @ np.random.default_rng([9, 2]).standard_normal(6) / np.sqrt(6)
    scan = {r["subject"]: date.fromisoformat(r["t1_date"]) for r in csv.DictReader(open(base / "stage105" / "anchors.csv", newline=""))}
    code = {v: k for k, v in json.loads(WORDS.read_text()).items()}
    sizes = {r["PTID"]: r for r in csv.DictReader(open(base / "stage138" / "freesurfer.csv", newline=""))}
    columns = [(M.column(s), code.get(f"{s} vol") or code[s]) for s in json.loads(HOMES.read_text())["structures"] if M.column(s)]
    tau = list(csv.DictReader(open(base / "stage146" / "tables" / "tau_pet.csv", newline="")))
    plasma = list(csv.DictReader(open(base / "stage115" / "upenn_plasma.csv", newline="")))
    level = {r["PTID"]: np.log(float(r["META_TEMPORAL_SUVR"])) for r in tau}
    mean, sd = np.mean(list(level.values())), np.std(list(level.values()))
    for number, case in enumerate(CASES):
        rng, adni = np.random.default_rng([325, 50 + number]), folder / case / "adni"
        for path in base.rglob("*"):
            to = adni / path.relative_to(base)
            if path.is_file() and path.name not in ("tau_pet.csv", "upenn_plasma.csv"):
                to.parent.mkdir(parents=True, exist_ok=True)
                to.symlink_to(path)

        def write(path, rows):
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w", newline="") as f:
                csv.writer(f).writerows(rows)

        def moved(i, day, every):  # noqa: E306
            """The dates of a person's true row and of a wrong one further from the scan."""
            true = 800 if i % 50 == 7 else (400 + i % 300) * (1 if i % 2 else -1) if i % every == 3 else day
            return true, (abs(true) + 1 + i % 90) * (-1 if i % 2 else 1)

        wrong = lambda r, **values: {k: v for k, v in values.items() if r[k] and float(r[k]) > 0}  # noqa: E731  (what was never measured stays so)

        rows = [[*tau[0], *(c for c, _ in columns)]]
        for i, r in enumerate(tau):
            held = [f"{float(sizes[r['PTID']][k]):.6f}" for _, k in columns]
            if i % 40 == 0:
                held[7] = ""  # one volume missing: this person leaves FreeSurfer's graph only
            day = (date.fromisoformat(r["SCANDATE"]) - scan[r["PTID"]]).days
            for when, change in zip(moved(i, day, 7), ({}, wrong(r, META_TEMPORAL_SUVR="3.9"))):
                rows.append([*{**r, "SCANDATE": (scan[r["PTID"]] + timedelta(days=when)).isoformat(), **change}.values(), *held])
        write(adni / "stage146" / "tables" / "tau_pet.csv", rows)
        body = 27 + 4 * (pull if case == "explained" else rng.standard_normal(n)) + 0.3 * rng.standard_normal(n)
        rows = [["PTID", "VISDATE", "VSWEIGHT", "VSWTUNIT", "VSHEIGHT", "VSHTUNIT", "USERDATE"]]
        for i, s in enumerate(who):
            tall, pounds = 1.7 + 0.08 * rng.standard_normal(), i % 2 == 0
            kilos = np.clip(body[i], 14, 60) * tall**2
            weight, unit = (kilos / 0.45359237, "1") if pounds else (kilos, "2")
            height = (tall / 0.0254, "1") if i % 3 else (tall * 100, "2")
            when = lambda days: (scan[s] + timedelta(days=int(days))).isoformat()  # noqa: E731, B023
            rows += [[s, when(-900), f"{weight * 1.4:.3f}", unit, f"{height[0]:.4f}", height[1], ""], [s, when(rng.integers(-200, 200)), f"{weight:.4f}", unit, "", "", ""], [s, when(320), f"{weight * 0.7:.3f}", unit, "", "", ""], [s, "", "88", "2", "", "", when(-330)]]
            if i % 23 == 5:
                rows[-3][2] = rows[-2][2] = rows[-1][2] = ""  # no weight within the year
        write(adni / "stage173" / "tables" / "VITALS_10Dec2026.csv", rows)
        rows = [list(plasma[0])]
        for i, r in enumerate(plasma):
            if case == "explained":  # p-tau217 follows tau PET and nothing else
                z = (level[r["PTID"]] - mean) / sd if r["PTID"] in level else rng.standard_normal()
                r = {**r, "pT217_F": np.exp(-1.6 + 0.4 * (0.7 * z + 0.71 * rng.standard_normal()))}
            if r["PTID"] in scan and r["EXAMDATE"]:
                for when, change in zip(moved(i, (date.fromisoformat(r["EXAMDATE"]) - scan[r["PTID"]]).days, 9), ({}, wrong(r, pT217_F="9", NfL_Q="99", GFAP_Q="999", AB42_AB40_F="0.5"))):
                    rows.append(list({**r, "EXAMDATE": (scan[r["PTID"]] + timedelta(days=when)).isoformat(), **change}.values()))
        write(adni / "stage115" / "upenn_plasma.csv", rows)
    print(f"WORLD: {n} people, cases {list(CASES)}")


def recount(a, report):
    """The main numbers again, written apart from the scorer: the csv module, one table at a time, and plain regressions."""
    from scipy.stats import norm, rankdata

    adni = Path(a.adni)
    who = np.concatenate([np.load(adni / "bank_n4_96" / f"{s}_ids.npy", allow_pickle=True) for s in T.SIZES]).astype(str)
    cohort = M.B.cohort(a)
    people, z = list(who[cohort.rows]), dict(zip(who[cohort.rows], cohort.z))
    scan = {r["subject"]: date.fromisoformat(r["t1_date"]) for r in csv.DictReader(open(a.anchors, newline=""))}

    def nearest(path, when, value, most=730):
        best = {}
        for r in csv.DictReader(open(path, newline="")):
            day = next((r[c] for c in when if r.get(c)), "")
            if r["PTID"] not in scan or not day or (v := value(r)) is None:
                continue
            days = abs((date.fromisoformat(day) - scan[r["PTID"]]).days)
            if days <= most and (r["PTID"] not in best or days < best[r["PTID"]][0]):
                best[r["PTID"]] = (days, v)
        near.append({s for s, (days, _) in best.items() if days <= 365})
        return {s: v for s, (_, v) in best.items()}

    near = []
    more = lambda c: lambda r: float(r[c]) if float(r[c]) > 0 else None  # noqa: E731
    good = lambda r: r["qc_flag"] == "2" and r["TRACER"] == "FTP"  # noqa: E731
    pet, blood = adni / "stage146" / "tables" / "tau_pet.csv", adni / "stage115" / "upenn_plasma.csv"
    tables = [nearest(adni / "stage173" / "tables" / "UCBERKELEY_AMY_6MM_10Dec2026.csv", ("SCANDATE",), lambda r: float(r["CENTILOIDS"]) if r["qc_flag"] == "2" else None),
              *(nearest(blood, ("EXAMDATE",), more(c)) for c in ("AB42_AB40_F", "pT217_F")), nearest(pet, ("SCANDATE",), lambda r: float(r["META_TEMPORAL_SUVR"]) if good(r) else None),
              *(nearest(blood, ("EXAMDATE",), more(c)) for c in ("NfL_Q", "GFAP_Q"))]
    six = [s for s in people if all(s in t for t in tables)]
    year = sum(all(s in t for t in near) for s in six)
    assert report["people"]["all six biomarkers"] == len(six) and report["people"]["all six within one year"] == year < len(six), (report["people"], len(six), year)
    rank = lambda y: norm.ppf((rankdata(y) - 0.5) / len(y))  # noqa: E731
    nodes = np.column_stack([[z[s][2] for s in six], *(rank([t[s] for s in six]) for t in tables)])
    age, male = np.array([z[s][0] for s in six]), np.array([z[s][1] for s in six])
    age = (age - age.mean()) / age.std()
    base = np.column_stack([age, age**2, male, age * male])
    at = {s: i for i, s in enumerate(who)}
    rows, trained = [at[s] for s in six], len(np.load(adni / "bank_n4_96" / "train_ids.npy", allow_pickle=True))
    worst = 0.0
    for net, g in zip((42, 1, 2), report["variants"]["T1"]):
        with np.load(adni / f"stage305/joined/R512_s{net}.npz", allow_pickle=True) as d:
            c = np.concatenate([d[f"code_{k}"] for k in ("train", "val", "test")], 1)[0].astype(float)
        x = []
        for r in range(16):
            part = c[:, 32 * r : 32 * r + 32] - c[:trained, 32 * r : 32 * r + 32].mean(0)
            part = (part @ np.linalg.svd(part[:trained], full_matrices=False)[2][:10].T)[rows]
            x.append(part / np.sqrt(part.var(0).mean()))
        every = np.column_stack(x)
        left = maker(base) @ every
        lam = M.penalty(left, 40)
        for m, on in ((4, []), (4, [0, 1, 2, 3, 5, 6]), (3, [4]), (5, [0, 1, 2, 3, 4, 6]), (1, [])):
            y, keep, s = nodes[:, m], maker(base, nodes[:, on]), sum(1 << j for j in on)
            left = keep @ every
            k = left @ np.linalg.solve(left.T @ left + lam * np.eye(160), left.T)
            q, free = (y @ k @ y) / (y @ keep @ y), int(round(np.trace(keep)))
            true, got = imhof(np.linalg.eigvalsh(k)[::-1][:free] - q), g["p"][m][s]
            worst = max(worst, abs(np.log10(max(true, 1e-6)) - np.log10(max(got, 1e-6))))
        for m, r in ((4, 9), (3, 6), (5, 2), (6, 12), (1, 0)):
            y, best = nodes[:, m], 0.0
            for s in range(128):
                if s >> m & 1:
                    continue
                on = [j for j in range(7) if s >> j & 1]
                m1, m2 = maker(base, nodes[:, on]), maker(base, nodes[:, on], x[r])
                free, rss = int(round(np.trace(m2))), y @ m2 @ y
                best = max(best, fisher.sf((y @ m1 @ y - rss) / 10 / (rss / free), 10, free))
            assert np.isclose(best, g["place"][m][r][1], rtol=2e-3), (net, m, r, best, g["place"][m][r])
    assert worst < 0.02, worst
    print(f"recount: {len(six)} people; brain tests within {10**worst - 1:.1%} of the integrated ones, region tests equal")


def run(folder, case, out, jobs):
    adni = Path(folder) / case / "adni"
    a = SimpleNamespace(adni=str(adni), anchors=str(adni / "stage105" / "anchors.csv"), manifest=str(adni / "bank_n4_96" / "manifest.csv"), freesurfer=str(adni / "stage138" / "freesurfer.csv"), homes=str(HOMES),
                        jobs=int(jobs), subsets=int(os.environ.get("SUBSETS", 6)), draws=int(os.environ.get("DRAWS", 20)))
    if not (os.environ.get("REUSE") and Path(out).exists()):  # REUSE=1: only check a report made before
        M.score(out, a)
    report = json.loads(Path(out).read_text())
    lines, w = M.rules(report, json.loads(HOMES.read_text())["place"])
    print("\n".join(lines))
    assert w["markers"] == CASES[case], w
    for marker, want in PEOPLE[case].items():
        assert want <= set(w["regions"][marker]) and len(w["regions"][marker]) <= len(want) + 2, (marker, w["regions"])
    assert 12 in w["regions"]["gfap"] and any("site" in c for c in w["caution"]["gfap"]) and not w["caution"]["tau"], w["caution"]
    assert (w["caution"]["nfl"] == ["body mass"]) == (case == "explained"), w["caution"]
    if case == "explained":
        assert any(x.startswith("   plasma p-tau217: EXPLAINED BY") and "tau PET." in x for x in lines)
    assert w["cognition"]["tau"] == "direct" and w["cognition"]["amyloid"] != "direct" and M.read(report["variants"]["T1"]).place[7, 9, 1] < M.ALPHA
    people = report["people"]
    assert people["with volumes"] < people["all six biomarkers"] and people["with body mass"] < people["all six biomarkers"] and "_S_" not in Path(out).read_text()
    recount(a, report)
    print(f"RUN {case} PASSES")


if __name__ == "__main__":
    {"parts": parts, "words": words, "world": world, "run": run}[sys.argv[1]](*sys.argv[2:])
