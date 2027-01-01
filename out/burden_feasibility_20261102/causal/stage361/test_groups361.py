"""Stage 361's scorer on made-up people (no real person). Each part is a process of its own.

    python test_groups361.py method             the group rule itself (group_regions.py's own checks)
    python test_groups361.py verdicts [OUT]     every word of the rules, on made-up groups
    python test_groups361.py run FOLDER OUT.json JOBS DRAWS     the scorer on stage 322's made-up cluster folder, and what must come out
    python test_groups361.py check OUT.json     the last part again, on a report that is there
"""
import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stage322"), str(HERE.parent / "stage320")]
import test_graph320 as T  # noqa: E402, F401  (puts the earlier stages on the path)

import graph320 as G  # noqa: E402
import graph322 as N  # noqa: E402
import group_regions as M  # noqa: E402
import groups361 as Q  # noqa: E402

SHOWN = ("T1", "FLAIR", "scanner")


def made(plain=(100, 0, 0), sensitive=(100, 0, 0), lobe=(8, 0), weak=(100, 0, 0), group=(0, 1, 2), flair=(0, 1, 2), scanner=(0, 1, 2), strength=0.05, alarms=0.03, current=0):
    """A report. plain, sensitive, weak: how many of the 150 measures get a small group that holds a right region (r), one next door
    (r + 1) and one with only wrong regions (r + 8), as they are and made weaker; the others get a large one. lobe: the right and wrong
    regions named for a weakened lobe; current: how many of the 220 weakened lobes stage 320's rule names."""
    m, everything = 150, list(range(16))
    right, near = np.eye(16, dtype=int)[np.arange(m) % 16], np.roll(np.eye(16, dtype=int), 1, 1)[np.arange(m) % 16]
    names, lobes = [f"Left{j} thick" for j in range(m)], {f"lobe {i}": list(range(i, i + 8)) for i in range(8)}  # a lobe shows in 8 regions
    kinds = lambda c, of: [[j % 16] if i < c[0] else [(j + 1) % 16] if i < sum(c[:2]) else [(j + 8) % 16] if i < sum(c) else everything for i, j in enumerate(of)]  # noqa: E731
    of = {"measures": list(range(m)), "lobes": list(range(8))}
    for part in Q.PARTS:
        of[f"measures {part:.0%}"], of[f"lobes {part:.0%}"] = list(range(m)), [i for i in range(8) for _ in range(25)]
    lobe_group = lambda i: [(i + r) % 16 for r in range(lobe[0])] + [(i + 8 + r) % 16 for r in range(lobe[1])]  # noqa: E731
    found = {test: {what: kinds(c if what == "measures" else weak, rows) if what.startswith("measures") else [lobe_group(i) for i in rows] for what, rows in of.items()} for test, c in (("plain", plain), ("sensitive", sensitive))}
    old = {what: [[j % 16] if i < (105 if what == "measures" else current) else [] for i, j in enumerate(rows)] for what, rows in of.items()}
    one = {label: {"each": [0.01] * 16, "all": strength, **{test: {"group": list(g), "p": 0.001} for test in Q.TESTS}} for label, g in zip(SHOWN, (group, flair, scanner))}
    one.update({f"{label} subsets": {test: {"each": [0.5] * 16, "a place": 0.5} for test in Q.TESTS} for label in ("T1", "FLAIR")})
    return {"people": {"ptau217": 831, "ten scores": 1000}, "test": 0.0, "measures": names, "right": right.tolist(), "wrong": (1 - right - near).tolist(), "lobes": lobes, "of": of,
            "strength": {"measures": [0.3] * m, "lobes": [0.4] * 8}, "current": old, "groups": {test: {"R": v} for test, v in found.items()},
            "noise": {test: {what: {"named": alarms, "a place": 0.0} for what in ("cognition", "ptau217")} for test in Q.TESTS}, "markers": {"ptau217": one, "cognition": copy.deepcopy(one)}}


def verdicts(out=None):
    v = Q.verdicts(made())
    assert v["A"]["plain"] == {"word": "trusted", "finds": 100, "against": "as many"} and v["B"]["word"] == "fixes it" and v["B"]["gain"] == 1, (v["A"], v["B"])
    c = v["C"]
    assert (c["word"], c["read"], c["test"], c["judged at"], c["FLAIR"], c["scanner"]) == ("a place", "read", "sensitive", 0.04, True, False), c
    first = v["quality"]["measures", 4]["plain R"]
    assert (first["small"], first["finds"], first["silent"], first["size"]) == (100, 100, 0, 1) and abs(first["by chance"] - 1 / 16) < 1e-12 and first["regions right"] == 1, first
    for counts, word, against in (((115, 5, 5), "trusted", "more"), ((95, 0, 0), "trusted", "fewer"), ((79, 21, 0), "mixed", "fewer"), ((85, 0, 15), "mixed", "fewer"), ((59, 41, 0), "not trusted", "fewer"),
                                  ((70, 0, 30), "not trusted", "fewer"), ((29, 0, 0), "too few small groups", "fewer")):
        a = Q.verdicts(made(plain=counts))["A"]["plain"]
        assert (a["word"], a["against"]) == (word, against), (counts, a)
    for change, word in ((dict(current=150), "helps"), (dict(current=190), "no help"), (dict(lobe=(4, 3)), "no help"), (dict(lobe=(5, 3)), "no help"), (dict(lobe=(6, 2)), "fixes it"), (dict(lobe=(8, 1)), "no help")):
        assert Q.verdicts(made(**change))["B"]["word"] == word, (change, word, Q.verdicts(made(**change))["B"])
    for change, read in ((dict(weak=(79, 21, 0)), "described only: at this strength"), (dict(weak=(29, 0, 0)), "read"), (dict(weak=(29, 0, 0), lobe=(8, 1)), "described only: too few"), (dict(lobe=(4, 3)), "described only: at this strength"),
                         (dict(alarms=0.066), "not read"), (dict(alarms=0.065), "read")):
        assert Q.verdicts(made(**change))["C"]["read"].startswith(read), (change, read, Q.verdicts(made(**change))["C"]["read"])
    for change, want in ((dict(group=()), ("no link", False, False)), (dict(group=range(9)), ("can't say where", False, False)), (dict(group=range(8), flair=range(4), scanner=range(4)), ("a place", False, True)),
                         (dict(scanner=()), ("a place", True, True)), (dict(scanner=range(9), flair=range(9)), ("a place", True, False)), (dict(flair=(5, 6, 7)), ("a place", False, False))):
        c = Q.verdicts(made(**change))["C"]
        assert (c["word"], c["scanner"], c["FLAIR"]) == want, (change, c)
    assert [(c["test"], c["judged at"]) for c in (Q.verdicts(made(strength=s))["C"] for s in (0.0, 0.07, 0.13, 0.159, 0.16, 0.4))] == [("sensitive", 0.04), ("sensitive", 0.08), ("sensitive", 0.16), ("sensitive", 0.16), ("plain", 0.16), ("plain", 0.16)]
    path = Path(out or "/tmp/groups361_made.json")
    path.write_text(json.dumps(made()))
    Q.rules(path, HERE.parent / "stage320" / "homes.json")
    names = json.loads((HERE.parent / "stage320" / "score.json").read_text())["measures"]
    lobes = {k: [names[j] for j in v] for k, v in Q.lobe_members(names).items()}
    assert len(names) == 156 and len(lobes) == 11 and "occipital thick" not in lobes and all(n.startswith(("Left", "Right")) for v in lobes.values() for n in v), {k: len(v) for k, v in lobes.items()}
    print("lobes:", {k: len(v) for k, v in lobes.items()})
    print("verdicts: every word appears where it should")


def run(folder, out, jobs, draws, shuffles=200):
    G.DRAWS = N.DRAWS = int(draws)
    Q.SHUFFLES, Q.COPIES = int(shuffles), {"measures": 1, "lobes": 4}
    adni = Path(folder) / "adni"
    a = SimpleNamespace(adni=str(adni), anchors=str(adni / "stage105" / "anchors.csv"), manifest=str(adni / "bank_n4_96" / "manifest.csv"), freesurfer=str(adni / "stage138" / "freesurfer.csv"), jobs=int(jobs),
                        homes=str(HERE.parent / "stage320" / "homes.json"), measure_names=str(HERE.parent / "stage138" / "measure_names.json"))
    ref = adni / "stage320" / "score.json"
    if not ref.exists():
        ref.parent.mkdir(exist_ok=True)
        every, G.VARIANTS = G.VARIANTS, {k: G.VARIANTS[k] for k in ("R", "FLAIR")}
        G.score(str(ref), a)
        G.VARIANTS = every
    Q.score(out, a)
    Q.rules(out, a.homes, out.replace(".json", ".txt"))
    check(out)


def check(out):
    """What must come out of run's report. Two regions with a cause of their own (tau's) leave the stronger one: a group is a place, not every place."""
    sc = json.loads(Path(out).read_text())
    v, marked = Q.verdicts(sc), sc["markers"]
    first = v["quality"]["measures", 4]
    assert first["plain R"]["right one"] >= 0.9 and first["plain R"]["only wrong"] <= 0.05, first["plain R"]
    assert all(marked["ptau217"][label]["plain"]["group"] == [6] for label in SHOWN) and marked["nfl"]["T1"]["plain"]["group"] == [2] and marked["tau"]["T1"]["plain"]["group"] in ([9], [10], [9, 10]), {k: m["T1"]["plain"] for k, m in marked.items()}
    assert marked["gfap"]["T1"]["plain"]["group"] == [12] and 12 not in marked["gfap"]["scanner"]["plain"]["group"], (marked["gfap"]["T1"]["plain"], marked["gfap"]["scanner"]["plain"])
    assert all(not 0 < len(marked[k][label][test]["group"]) <= Q.PLACE for k in ("amyloid", "ab42_40") for label in SHOWN for test in Q.TESTS), {k: marked[k]["T1"] for k in ("amyloid", "ab42_40")}
    assert max(x["named"] for by in sc["noise"].values() for x in by.values()) <= 0.09, sc["noise"]
    print("run: the regions that drive something in the made-up world are named, the outcomes no region drives get no place, and the scanner's link goes when it is adjusted for")


if __name__ == "__main__":
    {"method": M.self_test, "verdicts": verdicts, "run": run, "check": check}[sys.argv[1]](*sys.argv[2:])
