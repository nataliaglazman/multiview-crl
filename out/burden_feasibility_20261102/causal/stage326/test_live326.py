"""Stage 326: score326.py's live path (the gates on scans, regions, runs, training and the reader), which a rehearsal on stand-in
codes skips. Builds a scratch study folder: mock326.py's codes and reads, with real logs and reports of finished runs (stage 302's
for 11 units, stage 300's for the regions, stage 286's for 128 units) under this stage's names. All gates must pass; then one
fault at a time must be found. Rule 4's numbers are the rehearsal's stored ones.

    python causal/stage326/test_live326.py MOCK SCRATCH      (from the repository root; MOCK: mock326.py's folder, read and judged)"""

import contextlib
import io
import json
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score326 as Q  # noqa: E402

TAG, mock, root = "s326a40", Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
real, D = Q.D, root / "out" / "burden_feasibility_20261102"
S = D / "causal" / "stage326"
for folder in (D / "logs", D / "runs", S / "run", S / "gates" / TAG, S / "logs", S / "banks", S / "sizing"):
    folder.mkdir(parents=True)
(D / "causal" / "stage267").symlink_to(real / "causal" / "stage267")
(D / f"bank_causal_nofield_fixedpos_{TAG}").symlink_to((real / f"bank_causal_nofield_fixedpos_{TAG}").resolve())
(D / "runs" / Q.S6.REFERENCE).symlink_to((real / "runs" / Q.S6.REFERENCE).resolve())
(S / "bundles").symlink_to(mock / "bundles")
shutil.copy(mock / "run" / "reads.json", S / "run")
shutil.copy(HERE / "gates" / TAG / "gates.json", S / "gates" / TAG)
known = [p for f in ("w", "wr", "rn", "rr", "a", "b") for p in [HERE / "sizing" / f"known_{f}.txt"] if p.exists()]
for p in known:
    shutil.copy(p, S / "sizing")
known_now = "".join(p.read_text() for p in known)
(S / "run" / "known_now.txt").write_text(known_now)
banks = "".join(f"2026-12-23 11:00:00 {g}: cut (the gate passes), copied, checksums equal\n" for g in Q.REGIONS)
(S / "logs" / f"banks_{TAG}.log").write_text(banks)
for g in Q.REGIONS:
    (S / "banks" / f"manifest_{TAG}_{g}.json").write_text("{}")

old = Q.P + "{}_codebatch_predict0_c{}_20k_s{}"
for name, (arm, kind, seed, bank) in Q.all_runs(TAG).items():
    if arm == "regions":  # stage 300's run of the same region (g09's were trained with random batches, the others with look-alike)
        source = next(p.stem for p in (real / "logs").glob(old.format(f"_{bank[-3:]}*", 8, 160 + seed) + ".log") if (real / "runs" / p.stem).exists())
    else:
        source = old.format("_s302a" + ("_nb1999" if kind == "random" else ""), 11, seed) if arm == "whole" else old.format("", 128, 160 + seed)
    log = (real / "logs" / f"{source}.log").read_bytes()
    (D / "logs" / f"{name}.log").write_bytes(log)
    report = json.loads((real / "runs" / source / "report.json").read_text())
    report["args"] |= {"bank": f"out/burden_feasibility_20261102/bank_causal_nofield_fixedpos_{bank}", "code_neighbours": str(Q.NEIGHBOURS[kind]), "seed": str(seed)}
    (D / "runs" / name).mkdir()
    (D / "runs" / name / "report.json").write_text(json.dumps(report))

Q.D, Q.HERE, Q.ROOT, Q.S6.D = D, S, root, D
import effect326 as F  # noqa: E402

stored = json.loads((mock / "run" / "scores.json").read_text())["features"]
F.run = lambda z, j, *_: next(v["effect"] for k, v in stored.items() if j == {"spot": 3, "sulcal": 7}[k])  # computed by the rehearsal


def read():
    with contextlib.redirect_stdout(io.StringIO()) as text:
        Q.verdict(TAG, S, 3, 5)
    return text.getvalue()


def gate_lines(text):
    return {m.group(1): m.group(2) for m in re.finditer(r"^gate, (.+?): (passes|FAILS)", text, re.M)}


GATES = ("scans", "regions", "runs", "the reader", "training worked, alike batches", "training worked, random batches")
text = read()
print("\n".join(text.splitlines()[:14]))
assert "REHEARSAL" not in text and gate_lines(text) == dict.fromkeys(GATES, "passes"), gate_lines(text)
assert "): lost\n" in text and "given back" in text and "it is the regions" in text


def fault(label, path, change, fails, words):
    before = path.read_bytes()
    path.write_bytes(change(before.decode(errors="replace")).encode())
    got = read()
    path.write_bytes(before)
    failed = [g for g, w in gate_lines(got).items() if w == "FAILS"]
    assert failed == [fails], (label, failed)
    assert all(w in got for w in words), (label, words)
    print(f"found: {label}: {next(l for l in got.splitlines() if 'FAILS' in l)[:230]}")


region = Q.run_name(f"{TAG}_g05", "random", 8, 8)
last = re.compile(r"^(step 20000 global )([0-9.]+)", re.M)
fault("a run whose loss stays high", D / "logs" / f"{region}.log", lambda t: last.sub(lambda m: m.group(1) + "9.000", t), "training worked, random batches", ["random batches: FAILS: this kind takes no part", "not decided yet"])
fault("a run with another number of neighbours", D / "runs" / region / "report.json", lambda t: t.replace('"code_neighbours": "1999"', '"code_neighbours": "31"'), "runs", ["code_neighbours", "THE ANSWER: not read: a gate fails"])
fault("a run on another region's scans", D / "runs" / region / "report.json", lambda t: t.replace("_g05", "_g06"), "runs", ["other arguments (bank)"])
fault("a run that did not end", D / "logs" / f"{Q.run_name(TAG, 'alike', 128, 7)}.log", lambda t: t.replace("\nDONE", "\n"), "runs", ["not finished"])
fault("a region whose copy was not checked", S / "logs" / f"banks_{TAG}.log", lambda t: t.replace(" g07: cut", " g07: not cut"), "regions", ["g07"])
fault("a reader that reads known codes otherwise", S / "run" / "known_now.txt", lambda t: t.replace("held in 8 of 10", "held in 7 of 10"), "the reader", ["not read: a gate fails"])
assert gate_lines(read()) == dict.fromkeys(GATES, "passes")
print("test_live326: all gates pass on finished runs, and each of the six faults is found by its own gate")
