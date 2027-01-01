"""Stage 326: scorelong326.py's live path (the gates on scans, regions, runs, training and the reader; the pilot's two reads), which a
rehearsal on stand-in codes skips. Builds a scratch study folder: mocklong326.py's codes and reads, and for every run the real log and report
of a run of the same trainer copy (stage 316's, cut at step 50,000) under this stage's names and settings. All gates must pass; then one
fault at a time must be found. Rule 4's numbers are the rehearsal's stored ones.

    python causal/stage326/test_livelong326.py MOCK SCRATCH TAG      (from the repository root; MOCK: mocklong326.py's folder, read and
                                                                      judged; TAG: the bank whose gate is on file, as in the mock)"""

import contextlib
import io
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scorelong326 as L  # noqa: E402

Q, R = L.Q, L.R
mock, root, TAG = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), sys.argv[3]
real, D = Q.D, root / "out" / "burden_feasibility_20261102"
S = D / "causal" / "stage326"
for folder in (D / "logs", D / "runs", S / "run", S / "gates" / TAG, S / "logs", S / "banks", S / "sizing", S / "bundles"):
    folder.mkdir(parents=True)
(D / "causal" / "stage301").symlink_to(real / "causal" / "stage301")
(D / f"bank_causal_nofield_fixedpos_{TAG}").symlink_to((real / f"bank_causal_nofield_fixedpos_{TAG}").resolve())
(D / "runs" / Q.S6.REFERENCE).symlink_to((real / "runs" / Q.S6.REFERENCE).resolve())
for f in (mock / "bundles").iterdir():
    (S / "bundles" / f.name).symlink_to(f)
shutil.copy(mock / "run" / "reads.json", S / "run")
shutil.copy(HERE / "gates" / TAG / "gates.json", S / "gates" / TAG)
known = [p for f in ("w", "wr", "rn", "rr", "a", "b") for p in [HERE / "sizing" / f"known_{f}.txt"] if p.exists()]
for p in known:
    shutil.copy(p, S / "sizing")
(S / "run" / "known_now.txt").write_text("".join(p.read_text() for p in known))
(S / "logs" / f"banks_{TAG}.log").write_text("".join(f"2026-12-23 11:00:00 {g}: cut (the gate passes), copied, checksums equal\n" for g in Q.REGIONS))
for g in Q.REGIONS:
    (S / "banks" / f"manifest_{TAG}_{g}.json").write_text("{}")

sources = sorted((real / "causal" / "stage316" / "reports").glob("*_c8_80k_s*.json"))
cut = re.compile(r"\A.*?^step 50000 code [^\n]*\n", re.M | re.S)


def stand_in(name, bank, kind, units, seed, k):
    """The log (to step 50,000, then DONE) and the report of a finished run of the same trainer, with this run's settings."""
    source = sources[k % len(sources)]
    text = (real / "logs" / f"{source.stem}.log").read_text(errors="replace")
    (D / "logs" / f"{name}.log").write_text(cut.match(text).group(0) + "DONE\n")
    report = json.loads(source.read_text())
    report["args"] |= {"bank": f"out/burden_feasibility_20261102/bank_causal_nofield_fixedpos_{bank}", "code_neighbours": str(Q.NEIGHBOURS[kind]),
                       "seed": str(seed), "content_units": str(units), "steps": "50000", "out": f"runs/{name}"}
    (D / "runs" / name).mkdir()
    (D / "runs" / name / "report.json").write_text(json.dumps(report))


for k, (name, (arm, kind, seed, bank)) in enumerate(L.all_runs(TAG).items()):
    stand_in(name, bank, kind, Q.UNITS[arm], seed, k)
for k, s in enumerate(L.PILOT):
    stand_in(L.run_name(TAG, "alike", 11, s), TAG, "alike", 11, s, k)

L.D, L.HERE, L.ROOT, L.SLOW, Q.D, Q.HERE, Q.ROOT, Q.S6.D = D, S, root, D / "no", D, S, root, D
import effect326 as F  # noqa: E402

stored = json.loads((mock / "run" / "scores.json").read_text())["features"]
F.run = lambda z, j, *_: next(v["effect"] for k, v in stored.items() if j == {"spot": 3, "sulcal": 7}[k])  # computed by the rehearsal


def quiet(f, *a):
    with contextlib.redirect_stdout(io.StringIO()) as text:
        f(*a)
    return text.getvalue()


read = lambda: quiet(L.verdict, TAG, S, 3, 5)
gate_lines = lambda text: {m.group(1): m.group(2) for m in re.finditer(r"^gate, (.+?): (passes|FAILS)", text, re.M)}
GATES = ("scans", "regions", "runs", "the reader", "training worked, alike batches", "training worked, random batches")
text = read()
print("\n".join(line[:200] for line in text.splitlines()[:14]))
assert "REHEARSAL" not in text and gate_lines(text) == dict.fromkeys(GATES, "passes"), gate_lines(text)
assert f"11 units: {R.LOST}\n" in text and f"16 regions: {R.BACK}\n" in text and f"the better reading: {R.REGIONS}\n" in text
assert "random 5 of 5 at 50,000 steps; reads at 20k" in text, "the regions with random batches count at 50,000 steps"


def fault(label, path, change, fails, words):
    before = path.read_bytes()
    changed = change(before.decode(errors="replace")).encode()
    assert changed != before, f"{label}: nothing was changed"
    path.write_bytes(changed)
    got = read()
    path.write_bytes(before)
    failed = [g for g, w in gate_lines(got).items() if w == "FAILS"]
    assert failed == [fails], (label, failed)
    assert all(w in got for w in words), (label, words)
    print(f"found: {label}: {next(line for line in got.splitlines() if 'FAILS' in line)[:200]}")


region = L.run_name(f"{TAG}_g05", "random", 8, 8)
log, report = D / "logs" / f"{region}.log", D / "runs" / region / "report.json"
last = re.compile(r"^(step 50000 global )([0-9.]+)", re.M)
stop = "THE ANSWER: not read: a gate fails"
fault("a run whose loss stays high", log, lambda t: last.sub(lambda m: m.group(1) + "9.000", t), "training worked, random batches", ["random batches: FAILS: this kind takes no part"])
fault("a run with another number of neighbours", report, lambda t: t.replace('"code_neighbours": "1999"', '"code_neighbours": "31"'), "runs", ["code_neighbours", stop])
fault("a run on another region's scans", report, lambda t: t.replace("_g05", "_g06"), "runs", ["other arguments (bank", stop])
fault("a run of 20,000 steps", report, lambda t: t.replace('"steps": "50000"', '"steps": "20000"'), "runs", ["other arguments (steps)", stop])
fault("a run by another trainer", log, lambda t: t.replace("74919e5963e4", "cee2a4d38d02", 1), "runs", ["the trainer named in the log", stop])
fault("a run that did not end", D / "logs" / f"{L.run_name(TAG, 'alike', 128, 7)}.log", lambda t: t.replace("\nDONE", "\n"), "runs", ["not finished", stop])
fault("a region whose copy was not checked", S / "logs" / f"banks_{TAG}.log", lambda t: t.replace(" g07: cut", " g07: not cut"), "regions", ["g07", stop])
fault("a reader that reads known codes otherwise", S / "run" / "known_now.txt", lambda t: t.replace("held in 8 of 10", "held in 7 of 10"), "the reader", [stop])
assert gate_lines(read()) == dict.fromkeys(GATES, "passes")
print("the test: all gates pass on finished runs, and each of the eight faults is found by its own gate")

# the pilot: made-up reads (the reader itself is checked above), so every branch of its rule is seen
names = Q.people(D / f"bank_causal_nofield_fixedpos_{TAG}")[0]
OUT = S / "pilot" / TAG.removeprefix("s326a")
OUT.mkdir(parents=True)


def planted(sulcal, spot):
    """step -> the five codes' reads of the two features (0.6 for what is not given)."""
    out = {}
    for step in (0, 10000, 20000, 30000, 40000, 50000):
        for k, s in enumerate(L.PILOT):
            r = [0.6] * 8
            r[names.index("sulcal")], r[names.index("spot")] = sulcal.get(step, [0.1] * 5)[k], spot.get(step, [0.0] * 5)[k]
            out[f"s{s} @{step}"] = [r, [x + 0.01 for x in r]]
    (OUT / "reads.json").write_text(json.dumps(out))


def pilot(when, sulcal, spot):
    planted(sulcal, spot)
    return quiet(L.pilot, TAG, when)


for when, sulcal, spot, words in (
    ("early", {20000: [0.5, 0.41, 0.1, 0.1, 0.1]}, {}, ["RULE: too strong: the runs are stopped"]),
    ("early", {20000: [0.5, 0.39, 0.1, 0.1, 0.1]}, {}, ["RULE: go on to 50,000 steps"]),
    ("end", {}, {}, ["THE TEST MAY START: yes", "RULE: the strength stays; the spot is still missed"]),
    ("end", {50000: [0.5, 0.5, 0.1, 0.1, 0.1]}, {}, ["THE TEST MAY START: no", "sulcal width is learned: the next lower strength follows"]),
    ("end", {40000: [0.1] * 5, 50000: [0.16] * 5}, {}, ["THE TEST MAY START: no", f"sulcal width is {R.CLIMBING}"]),
    ("end", {}, {20000: [0.5, 0.5, 0.0, 0.0, 0.0]}, ["THE TEST MAY START: no", "the spot is learned: the region runs wait for the user"]),
):
    got = pilot(when, sulcal, spot)
    assert all(w in got for w in words), (words, got)
print(got)
one = D / "logs" / f"{L.run_name(TAG, 'alike', 11, 18)}.log"
before = one.read_bytes()
one.write_bytes(last.sub(lambda m: m.group(1) + "9.000", before.decode()).encode())
got = pilot("end", {}, {})
assert "THE TEST MAY START: no" in got and "RULE: not read: a gate fails" in got, got
one.write_bytes(before.replace(b"\nDONE", b"\n"))
got = pilot("end", {}, {})
assert "THE TEST MAY START: no" in got and "not finished" in got, got
got = pilot("early", {}, {})
assert "RULE: go on" in got, got  # at step 20,000 the runs need not have ended
one.write_bytes(before)
print("the pilot: every branch of its rule as written; a run that did not learn or did not end stops the reading")
