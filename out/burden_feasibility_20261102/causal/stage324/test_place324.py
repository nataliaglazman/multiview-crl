"""Stage 324's scorer on made-up people (no real person). Each part is a process of its own.

    python test_place324.py parts                    every step equals a plain version of it
    python test_place324.py words                    every word of the rules, on made-up reports
    python test_place324.py world BASE FOLDER        from stage 322's made-up cluster folder (test_graph322.py world), one folder a case with PET by area
    python test_place324.py run FOLDER CASE OUT.json JOBS     the scorer on a case, what must come out, and a recount written separately
"""
import copy
import csv
import json
import os
import sys
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stage322"), str(HERE.parent / "stage320")]
import test_graph320 as T  # noqa: E402  (puts the earlier stages on the path)

import place324 as P  # noqa: E402

CASES = {"place": ("yes", "yes", "yes"), "side": ("yes", "yes", "not yes"), "amyloid": ("yes", "not yes", "yes"), "nothing": ("not yes", "not yes", "not yes")}
HOMES, WORDS = HERE.parent / "stage320" / "homes.json", HERE.parent / "stage138" / "measure_names.json"


def plain_partial(x, y, z):
    base = np.column_stack([np.ones(len(z)), z])
    a, b = (v - base @ np.linalg.lstsq(base, v, rcond=None)[0] for v in (x, y))
    return -float(a @ b / np.sqrt((a @ a) * (b @ b)))


def parts():
    rng = np.random.default_rng(3240)
    # the reading: leave-one-out and the held-out fold, by refitting without each person
    x, fold = rng.standard_normal((60, 6)) * rng.uniform(0.1, 9, 6) + 3, np.arange(60) % 3
    y = x @ rng.standard_normal(6) * 0.2 + 2 * rng.standard_normal(60) + 5
    y[[4, 17, 40]] = np.nan
    want = np.full(60, np.nan)
    for f in range(3):
        learn = np.flatnonzero((fold != f) & np.isfinite(y))
        a = (x - x[learn].mean(0)) / x[learn].std(0)

        def fit(rows, lam):
            m, t = a[rows].mean(0), y[rows].mean()
            w = np.linalg.solve((a[rows] - m).T @ (a[rows] - m) + lam * np.eye(6), (a[rows] - m).T @ (y[rows] - t))
            return m, t, w

        # leaving one person out exactly, with the intercept refitted
        errors = []
        for lam in P.PENALTY:
            e = 0
            for i in learn:
                m, t, w = fit(learn[learn != i], lam)
                e += (y[i] - t - (a[i] - m) @ w) ** 2
            errors.append(e)
        w = fit(learn, P.PENALTY[int(np.argmin(errors))])[2]
        want[fold == f] = a[fold == f] @ w
    assert np.allclose(P.read(x, y, fold), want, atol=1e-9)
    assert abs(np.corrcoef(P.read(x, np.where(np.isfinite(y), rng.standard_normal(60), np.nan), fold), rng.standard_normal(60))[0, 1]) < 0.5

    # the links, in a resample written out person by person
    n = 90
    z = rng.standard_normal((n, 3))
    tau = rng.standard_normal((n, 5)) + z[:, :1]
    amyloid = 0.5 * tau + rng.standard_normal((n, 5))
    tissue = -0.4 * tau + rng.standard_normal((n, 5)) - 0.3 * z[:, 1:2]
    counts = P.resamples(n, 3, 1)
    assert (counts[0] == 1).all() and (counts.sum(1) == n).all() and not np.array_equal(counts[1], counts[2])
    got = P.links(tissue, tau, counts, z, amyloid)
    clean = lambda v: v - np.column_stack([np.ones(n), z]) @ np.linalg.lstsq(np.column_stack([np.ones(n), z]), v, rcond=None)[0]  # noqa: E731
    e = [clean(v) for v in (tissue, tau, amyloid)]
    for b, times in enumerate(counts):
        who = np.repeat(np.arange(n), times.astype(int))
        t, m, a = (v[who] for v in e)
        none = np.empty((len(who), 0))
        for i in range(5):
            assert np.isclose(got["tau"][b, i], plain_partial(t[:, i], m[:, i], none)) and np.isclose(got["amyloid"][b, i], plain_partial(t[:, i], a[:, i], none))
            assert np.isclose(got["tau beside amyloid"][b, i], plain_partial(t[:, i], m[:, i], a[:, i : i + 1])) and np.isclose(got["amyloid beside tau"][b, i], plain_partial(t[:, i], a[:, i], m[:, i : i + 1]))
        table = np.array([[plain_partial(t[:, i], m[:, j], none) for j in range(5)] for i in range(5)])
        assert np.isclose(got["place"][b], P.beyond(table[None])[0])
    assert np.allclose(got["difference"], got["tau"] - got["amyloid"])

    # beyond one cause: nothing on row x column tables, whatever their signs; the two products' roots, cell by cell; a local link alone
    for _ in range(20):
        t = np.outer(rng.uniform(0.2, 0.7, 5), rng.uniform(0.2, 0.7, 5))
        assert abs(P.beyond(t[None])[0]) < 1e-9 and abs(P.beyond(-t[None])[0]) < 1e-9 and np.isclose(P.beyond((2 * t + 0.1 * np.eye(5))[None])[0], 2 * P.beyond((t + 0.05 * np.eye(5))[None])[0])
        assert 0.04 < P.beyond((np.full((5, 5), 0.3) + 0.05 * np.eye(5))[None])[0] <= 0.05 + 1e-12
        t = t + 0.02 * rng.standard_normal((5, 5))
        same = np.mean([t[p, p] * t[q, q] for p in range(5) for q in range(p)])
        crossed = np.mean([t[p, q] * t[q, p] for p in range(5) for q in range(p)])
        assert np.isclose(P.beyond(t[None])[0], np.sqrt(same) - np.sqrt(crossed))
    assert np.isclose(P.beyond(0.4 * np.eye(5)[None])[0], 0.4)

    # cortex and marker, left against right; a cause that hits both sides alike moves neither, whatever the areas' weights
    homes, stems = json.loads(HOMES.read_text()), ["Entorhinal", "Precentral", "Precuneus"]
    w = P.pairs(homes, stems)
    share = lambda s, r: homes["structures"][s]["share"][r]  # noqa: E731
    assert np.isclose(w[3, 0], (share("LeftEntorhinal", 9) + share("RightEntorhinal", 10)) / 2) and w[3, 0] > 0.9 > 0.1 > w[3, 1]
    v, sizes = np.exp(rng.standard_normal((4, 2, 3))), np.array([1.0, 2.0, 5.0])
    diff, level = P.more_marker(np.log(v), w, sizes)
    for i in range(4):
        sides = np.zeros((5, 2))
        for p in range(5):
            left, right = (sum(w[p, a] * v[i, s, a] for a in range(3)) for s in (0, 1))
            assert np.isclose(P.less_cortex(v, w)[i, p], np.log(left / right))
            sides[p] = [sum(w[p, a] * sizes[a] * np.log(v[i, s, a]) for a in range(3)) / sum(w[p] * sizes) for s in (0, 1)]
            assert np.isclose(diff[i, p], sides[p, 0] - sides[p, 1])
        assert np.isclose(level[i], sides.mean())
    pull = np.array([0.3, 1.7, 0.9])  # each area hit by its own amount, the same on both sides
    assert np.allclose(P.more_marker(np.log(v) + np.log(pull), w, sizes)[0], diff) and np.allclose(P.less_cortex(np.stack([v[:, 0], v[:, 0]], 1) * pull, w), 0)
    print("parts: the reading, the links in each resample, the part beyond one cause and the left-right measures equal plain versions")


def words():
    def link(x, se=0.02):
        return {"link": x, "low": x - 1.96 * se, "high": x + 1.96 * se, "se": se, "pairs": [x] * 5}

    def groups(side=0.14, difference=0.1, place=0.04, se=0.02):
        g = {"tau": link(side, se), "amyloid": link(0.03), "difference": link(difference, se), "place": link(place, se / 2), "tau beside amyloid": link(side), "amyloid beside tau": link(0.0)}
        return {k: g for k in ("tau", "both", "with amyloid", "without amyloid")}

    def made(false=(0.02, 0.0), reads=0.4, **change):
        v = {n: {str(s): {"reads": [reads] * 5, "groups": groups()} for s in ("together", *P.SEEDS)} for n in P.TOLD}
        v["FreeSurfer"] = {"together": {"reads": [1.0] * 5, "groups": groups(0.35, 0.26, 0.043)}}
        for n, g in change.items():
            for s in v[n.replace("_", " ")]:
                v[n.replace("_", " ")][s] = {"reads": [reads] * 5, "groups": g}
        return {"people": {}, "false": list(false), "variants": v}

    say = lambda **c: P.rules(made(**c))[1]  # noqa: E731
    assert say() == {"side": "yes", "marker": "yes", "place": "yes", "caution": "none"}
    assert say(false=(0.07, 0.0)) == {"read": "no"} and say(false=(0.0, 0.07)) == {"read": "no"} and say(false=(0.06, 0.06))["side"] == "yes"
    low = say(T1=groups(0.01, 0.01, 0.0))
    assert low["side"].startswith("no, though") and low["marker"].startswith("no, though") and low["place"].startswith("cannot tell"), low  # expected .14, .104, .017 against .056, .056, .028
    assert say(T1=groups(0.01, 0.01, 0.0), reads=0.1)["side"].startswith("cannot tell")
    assert say(T1=groups(-0.14, -0.1, -0.04)) == {"side": "reversed", "marker": "reversed", "place": "reversed", "caution": "none"}
    assert say(protocol=groups(0.01))["caution"] == P.TOLD["protocol"] and say(ranks=groups(0.01), protocol=groups(0.01))["caution"].count(";") == 1
    assert say(T1=groups(0.01), ranks=groups(0.01))["caution"] == "none"  # nothing to warn about without a link
    for other in ("FLAIR", "untrained", "plain_components", "no_FreeSurfer"):
        assert say(**{other: groups(0, 0, 0)}) == say(), other  # told, never deciding
    edge = made()
    edge["variants"]["T1"]["together"]["groups"] = copy.deepcopy(groups())
    edge["variants"]["T1"]["together"]["groups"]["tau"]["tau"] |= {"low": 0.0}
    assert P.rules(edge)[1]["side"] != "yes"
    text = "\n".join(P.rules(made(T1=groups(0.01, 0.01, 0.0)))[0])
    assert "yes in 0 of 3 T1 networks alone, 3 of 3 FLAIR" in text and "1. Does the side with more tau hold less tissue? NO, THOUGH" in text
    print("words: every word appears where it should")


def tables(adni):
    """FreeSurfer's cortex volumes in the made-up world: people x 2 sides x areas, in the order of the bank; the areas; the people."""
    code = {v: k for k, v in json.loads(WORDS.read_text()).items()}
    stems = [s[4:] for s in json.loads(HOMES.read_text())["structures"] if s.startswith("Left") and f"{s} thick" in code]
    rows = {r["PTID"]: r for r in csv.DictReader(open(adni / "stage138" / "freesurfer.csv", newline=""))}
    who = np.concatenate([np.load(adni / "bank_n4_96" / f"{s}_ids.npy", allow_pickle=True) for s in T.SIZES]).astype(str)
    return np.array([[[float(rows[s][code[f"{side}{x} vol"]]) for x in stems] for side in ("Left", "Right")] for s in who]), stems, who


def world(base, folder):
    base, folder = Path(base).resolve() / "adni", Path(folder)
    volumes, stems, who = tables(base)
    n, w = len(who), P.pairs(json.loads(HOMES.read_text()), stems)
    every = ["BANKSSTS", "FRONTALPOLE", *(s.upper() for s in stems)]
    names = [f"CTX_{side}_{s}_SUVR" for side in ("LH", "RH") for s in every]
    scan = {r["subject"]: date.fromisoformat(r["t1_date"]) for r in csv.DictReader(open(base / "stage105" / "anchors.csv", newline=""))}
    thin = -np.log(volumes / np.exp(np.log(volumes).mean(1, keepdims=True)))  # each area's lack of cortex against its twin
    thin = (thin - thin.mean(0)) / thin.std()
    tissue = P.less_cortex(volumes, w)
    whole = ((tissue - tissue.mean(0)) / tissue.std(0)).mean(1)  # how much more cortex the whole left side holds
    for number, case in enumerate(CASES):
        rng, adni = np.random.default_rng([324, 50 + number]), folder / case / "adni"
        for path in base.rglob("*"):
            to = adni / path.relative_to(base)
            if path.is_file() and path.name not in ("tau_pet.csv", "UCBERKELEY_AMY_6MM_10Dec2026.csv"):
                to.parent.mkdir(parents=True, exist_ok=True)
                to.symlink_to(path)
        level = {m: rng.standard_normal(n) for m in ("tau", "amyloid")}

        def pet(marker):
            local = 0.05 if (case in ("place", "amyloid") and marker == "tau") or (case == "amyloid" and marker == "amyloid") else 0.0
            side = -0.05 * whole if case == "side" and marker == "tau" else np.zeros(n)
            side = side + 0.04 * rng.standard_normal(n)
            logs = 0.15 + 0.1 * level[marker][:, None, None] * rng.uniform(0.5, 1.5, len(stems)) + local * thin + 0.05 * rng.standard_normal((n, 2, len(stems)))
            return logs + np.stack([side, -side], 1)[:, :, None] / 2

        def write(path, head, marker, extra):
            logs, out = pet(marker), []
            comes = rng.random(n) < (0.62 if marker == "tau" else 0.85)
            for i in np.flatnonzero(comes):
                def row(days, flag, spoil=False, lost=False, tracer=None):  # noqa: B023
                    values = np.exp(rng.standard_normal(logs[i].shape) if spoil else logs[i])  # noqa: B023
                    text = [[f"{x:.9f}" for x in side] for side in values]
                    if lost:
                        text[1][3] = ""
                    out.append([who[i], (scan[who[i]] + timedelta(days=int(days))).isoformat(), flag, *extra(i, tracer), *(x for side in text for x in ("9", "9", *side))])  # noqa: B023
                kind = i % 6
                if kind == 1:
                    row(3, 1, spoil=True)  # nearer, but fails the quality check
                if kind == 2:
                    row(-2, 2, lost=True, spoil=True)  # nearer, but an area is missing
                if kind == 3:
                    row(500, 2, spoil=True)  # another year
                if kind == 4 and marker == "tau":
                    row(1, 2, spoil=True, tracer="MK6240")
                if kind == 5 and i % 4 == 0:
                    row(-480, 2)  # only outside the year
                    continue
                row(rng.integers(20, 360) * rng.choice([-1, 1]), 2)
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w", newline="") as f:
                csv.writer(f).writerows([["PTID", "SCANDATE", "qc_flag", *head, *names], *out])

        write(adni / "stage146" / "tables" / "tau_pet.csv", ["TRACER", "META_TEMPORAL_SUVR", "CTX_ENTORHINAL_SUVR"], "tau", lambda i, tracer: [tracer or "FTP", "1.3", "1.2"])
        write(adni / "stage173" / "tables" / "UCBERKELEY_AMY_6MM_10Dec2026.csv", ["CENTILOIDS", "AMYLOID_STATUS"], "amyloid",
              lambda i, _: [f"{20 + 35 * level['amyloid'][i]:.3f}", "" if i % 50 == 0 else int(level["amyloid"][i] > 0.1)])  # noqa: B023
    print(f"WORLD: {n} people, cases {list(CASES)}")


def recount(a, report):
    """The main numbers again, written apart from the scorer: the csv module, sklearn's ridge, one person and one pair at a time."""
    from sklearn.linear_model import RidgeCV

    adni = Path(a.adni)
    volumes, stems, who = tables(adni)
    anchors = {r["subject"]: r for r in csv.DictReader(open(a.anchors, newline=""))}
    quality = {r["PTID"]: r for r in csv.DictReader(open(a.freesurfer, newline=""))}
    homes = json.loads(HOMES.read_text())["structures"]
    known = np.array([anchors[s]["fs_imageuid"] != "" and quality[s]["TEMPQC"] == "Pass" for s in who])
    cohort = P.B.cohort(a)
    people = list(who[cohort.rows])
    at = {s: i for i, s in enumerate(who)}
    size = np.mean([volumes[at[s]] for s in people if known[at[s]]], (0, 1))

    def nearest(path, tracer):
        best = {}
        for r in csv.DictReader(open(path, newline="")):
            values = [r[f"CTX_{h}_{s.upper()}_SUVR"] for h in ("LH", "RH") for s in stems]
            if r["qc_flag"] != "2" or (tracer and r["TRACER"] != tracer) or "" in values:
                continue
            days = abs((date.fromisoformat(r["SCANDATE"]) - date.fromisoformat(anchors[r["PTID"]]["t1_date"])).days)
            if days <= 365 and (r["PTID"] not in best or days < best[r["PTID"]][0]):
                best[r["PTID"]] = (days, np.log(np.array(values, float)).reshape(2, -1))
        return {s: v for s, (_, v) in best.items()}

    pet = {"tau": nearest(adni / "stage146" / "tables" / "tau_pet.csv", "FTP"), "amyloid": nearest(adni / "stage173" / "tables" / "UCBERKELEY_AMY_6MM_10Dec2026.csv", None)}
    fold = np.random.default_rng([324, 1]).permutation(len(people)) % 10
    codes = []
    for s in (42, 1, 2):
        with np.load(adni / f"stage305/joined/R512_s{s}.npz", allow_pickle=True) as d:
            codes.append(np.concatenate([d[f"code_{k}"] for k in ("train", "val", "test")], 1)[0].astype(float))
    numbers = {}
    for p, (left, right) in enumerate(P.PAIRS):
        w = np.array([(homes["Left" + s]["share"][left] + homes["Right" + s]["share"][right]) / 2 for s in stems])
        cortex = {s: np.log((w * volumes[at[s], 0]).sum() / (w * volumes[at[s], 1]).sum()) if known[at[s]] else np.nan for s in people}
        y = np.array([cortex[s] for s in people])
        reads = np.zeros(len(people))
        for c in codes:
            x = np.column_stack([c[:, left * 32 : (left + 1) * 32], c[:, right * 32 : (right + 1) * 32]])[cohort.rows]
            for f in range(10):
                learn = (fold != f) & np.isfinite(y)
                m, sd = x[learn].mean(0), x[learn].std(0)
                fit = RidgeCV(alphas=[0.1, 1, 10, 100, 1000, 10000, 100000]).fit((x[learn] - m) / sd, y[learn])
                reads[fold == f] += (fit.predict((x[fold == f] - m) / sd) - fit.intercept_) / 3
        side = {k: {s: [(w * size * v[h]).sum() / (w * size).sum() for h in (0, 1)] for s, v in table.items()} for k, table in pet.items()}
        numbers[p] = (cortex, dict(zip(people, reads)), side)
    level = {k: {s: np.mean([numbers[p][2][k][s] for p in numbers]) for s in pet[k]} for k in pet}
    use = {"tau": [s for s in people if s in pet["tau"]], "both": [s for s in people if s in pet["tau"] and s in pet["amyloid"]]}
    assert report["people"]["tau"] == len(use["tau"]) and report["people"]["both"] == len(use["both"]), (report["people"], len(use["tau"]), len(use["both"]))
    z = dict(zip(people, cohort.z))
    worst = 0
    for name, k in (("FreeSurfer", 0), ("T1", 1)):
        for group, marker in (("tau", "tau"), ("both", "tau"), ("both", "amyloid")):
            got, want = report["variants"][name]["together"]["groups"][group][marker], []
            for p in numbers:
                s = [q for q in use[group] if np.isfinite(numbers[p][k][q])]
                cov = np.column_stack([[z[q] for q in s], [level["tau"][q] for q in s]] + ([[level["amyloid"][q] for q in s]] if group == "both" else []))
                want.append(plain_partial(np.array([numbers[p][k][q] for q in s]), np.array([numbers[p][2][marker][q][0] - numbers[p][2][marker][q][1] for q in s]), cov))
            worst = max(worst, np.abs(np.array(got["pairs"]) - want).max(), abs(got["link"] - np.mean(want)))
    assert worst < 2e-4, worst
    return worst


def run(folder, case, out, jobs):
    adni = Path(folder) / case / "adni"
    a = SimpleNamespace(adni=str(adni), anchors=str(adni / "stage105" / "anchors.csv"), manifest=str(adni / "bank_n4_96" / "manifest.csv"), freesurfer=str(adni / "stage138" / "freesurfer.csv"), jobs=int(jobs),
                        homes=str(HOMES), measure_names=str(WORDS), resamples=1000, shuffles=60)
    os.environ["PYTHONPATH"] = os.pathsep.join(sys.path)  # for the workers
    P.score(out, a)
    report = json.loads(Path(out).read_text())
    lines, got = P.rules(report)
    Path(out.replace(".json", ".txt")).write_text("\n".join(lines) + "\n")
    for want, key in zip(CASES[case], ("side", "marker", "place")):
        assert (got[key] == "yes") == (want == "yes"), (case, key, got[key], lines[2:6])
    g = report["variants"]["T1"]["together"]["groups"]
    if case == "place":
        assert P.found(g["both"]["tau beside amyloid"]) == "yes" and P.found(g["both"]["amyloid beside tau"]) == "no" and P.found(report["variants"]["no FreeSurfer"]["together"]["groups"]["tau"]["tau"]) == "yes"
    text = Path(out).read_text()
    assert "_S_" not in text and report["people"]["areas a side"] == 28
    print(f"run, {case}: {got}; the recount agrees to {recount(a, report):.0e}")


if __name__ == "__main__":
    {"parts": parts, "words": words, "world": world, "run": run}[sys.argv[1]](*sys.argv[2:])
