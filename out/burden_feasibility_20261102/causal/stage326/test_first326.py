"""Stage 326: first326.py on finished stand-in runs. Builds a scratch study folder with the 20 runs of the first part: mocklong326.py's codes (the
spot is held by "random" pairs from step 40,000 on, never by "look-alike" ones) and, for each run, the real log and report of a run of the same
trainer copy under this stage's name and settings. The gates must pass and the other 14 regions must follow; then made-up reads and one fault at a
time go through every branch of the rule.

    python causal/stage326/test_first326.py MOCK SCRATCH TAG [READS]   (from the repository root; MOCK: mocklong326.py's folder for TAG;
                                                                        READS: an earlier test's first_reads_TAG.json, to skip the reading)"""

import contextlib
import io
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import first326 as F  # noqa: E402

L, Q, R = F.L, F.Q, F.R
mock, root, TAG = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), sys.argv[3]
real, D = Q.D, root / "out" / "burden_feasibility_20261102"
S = D / "causal" / "stage326"
for folder in (D / "logs", D / "runs", S / "run", S / "bundles"):
    folder.mkdir(parents=True)
(D / "causal" / "stage301").symlink_to(real / "causal" / "stage301")
(D / f"bank_causal_nofield_fixedpos_{TAG}").symlink_to((real / f"bank_causal_nofield_fixedpos_{TAG}").resolve())
(D / "runs" / Q.S6.REFERENCE).symlink_to((real / "runs" / Q.S6.REFERENCE).resolve())
sources = sorted((real / "causal" / "stage316" / "reports").glob("*_c8_80k_s*.json"))
cut = re.compile(r"\A.*?^step 50000 code [^\n]*\n", re.M | re.S)
names = [(n, f"{TAG}_{g}", kind, s) for kind in R.KINDS for s in L.FIVE for g, n in zip(F.PAIR, F.runs(TAG, kind, s))]
assert len(names) == 20
for k, (name, bank, kind, seed) in enumerate(names):
    source = sources[k % len(sources)]
    (D / "logs" / f"{name}.log").write_text(cut.match((real / "logs" / f"{source.stem}.log").read_text(errors="replace")).group(0) + "DONE\n")
    report = json.loads(source.read_text())
    report["args"] |= {"bank": f"out/burden_feasibility_20261102/bank_causal_nofield_fixedpos_{bank}", "code_neighbours": str(Q.NEIGHBOURS[kind]),
                       "seed": str(seed), "content_units": "8", "steps": "50000", "out": f"runs/{name}"}
    (D / "runs" / name).mkdir()
    (D / "runs" / name / "report.json").write_text(json.dumps(report))
    for f in (mock / "bundles").glob(f"{name}.*"):
        (S / "bundles" / f.name).symlink_to(f)
L.D, L.HERE, L.ROOT, L.SLOW, Q.D, Q.HERE, Q.ROOT, Q.S6.D, F.HERE = D, S, root, D / "no", D, S, root, D, S
stored = S / "run" / f"first_reads_{TAG}.json"
if len(sys.argv) > 4:
    stored.write_text(Path(sys.argv[4]).read_text())


def read():
    with contextlib.redirect_stdout(io.StringIO()) as text:
        F.main(TAG, S)
    return text.getvalue()


text = read()
print(text)
word = lambda text: re.search(r"^  THE FIRST PART: (.*)$", text, re.M).group(1)
kinds = lambda text: re.search(r"^  KINDS THAT FOLLOW: (.*)$", text, re.M).group(1)
assert "REHEARSAL" not in text and "FAIL" not in text and text.count("passes") == 3, "the gates pass on finished runs"
assert word(text) == R.FOLLOW and re.search(r"the spot, alike .*: ruled out$", text, re.M) and re.search(r"the spot, random.*: not ruled out", text, re.M)
before, spot, brain = stored.read_text(), 3, 0


def planted(cells):
    """(kind, step, factor) -> the five pairs' reads."""
    d = json.loads(before)
    for (kind, step, i), reads in cells.items():
        for s, x in zip(L.FIVE, reads):
            d[f"pair {kind} s{s} @{step}"][0][i], d[f"pair {kind} s{s} @{step}"][1][i] = x, x + 0.01
    stored.write_text(json.dumps(d))
    got = read()
    stored.write_text(before)
    return got


flat = lambda x: {("random", step, spot): x for step in L.READ_AT}
assert kinds(text) == "random"
assert word(planted(flat([0.0] * 5))) == R.STOP and kinds(planted(flat([0.0] * 5))) == "none"
assert word(planted(flat([0.24] * 4 + [0.9]))) == R.STOP
assert word(planted(flat([0.24] * 3 + [0.25, 0.9]))) == R.FOLLOW
assert word(planted(flat([0.0] * 5) | {("random", 20000, spot): [0.25, 0.25, 0, 0, 0]})) == R.FOLLOW
assert word(planted(flat([0.0] * 5) | {("random", 50000, spot): [0.05] * 5})) == R.FOLLOW, "climbing"
assert word(planted({("alike", step, brain): [0.9, 0.9, 0.9, 0.3, 0.3] for step in L.READ_AT})).startswith(R.UNREAD)
both = planted({("alike", step, spot): [0.3] * 5 for step in L.READ_AT})
assert word(both) == R.FOLLOW and kinds(both) == "alike random"
assert kinds(planted({("alike", step, brain): [0.9, 0.9, 0.9, 0.3, 0.3] for step in L.READ_AT})) == "none"
print("the rule: every branch as written")


def fault(label, path, change, words):
    was = path.read_text(errors="replace")
    assert change(was) != was, label
    path.write_text(change(was))
    got = read()
    path.write_text(was)
    assert all(w in got for w in words) and word(got).startswith(R.UNREAD), (label, got)
    print(f"found: {label}: {word(got)}")


run = F.runs(TAG, "random", 8)[1]
log, report = D / "logs" / f"{run}.log", D / "runs" / run / "report.json"
fault("a run whose loss stays high", log, lambda t: re.sub(r"^(step 50000 global )([0-9.]+)", r"\g<1>9.000", t, flags=re.M), ["training worked, random batches: FAILS"])
fault("a run that did not end", log, lambda t: t.replace("\nDONE", "\n"), ["runs: FAILS", "not finished"])
fault("a run on the other region's scans", report, lambda t: t.replace("_g09", "_g01"), ["other arguments (bank"])
fault("a run by another trainer", log, lambda t: t.replace("74919e5963e4", "cee2a4d38d02", 1), ["the trainer named in the log"])
assert word(read()) == R.FOLLOW
print("the first part's test: all as written")
